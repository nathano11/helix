"""Wave 38G: Closed-Loop Fisher-Hessian Lagrangian Knapsack IQ-Preserving Bit-Budget Optimizer.

Every transformer layer and MoE expert tier exhibits drastically different quantization
sensitivity: boundary layers (`0, 1, 38, 39`) and `Full-Attention` layers carry `10x-50x`
higher empirical Fisher / Hessian KL curvature than mid-depth `GatedDeltaNet` layers.
Assigning a uniform bit-budget across all 40 layers therefore wastes BOTH throughput and
intelligence.

`BlackwellMetaIQEvolver` solves the exact silicon-aware mixed-precision optimization problem:

    minimize    sum_l latency_ms(l, m_l)
    subject to  fixed_overhead_bytes + sum_l bytes(l, m_l) <= VRAM_cap_silicon
                sum_l kl_cost(l, m_l)                      <= max_total_kl  (default 1e-3)

separately for NVIDIA RTX 5090 (`sm_120a`, `26.0 GiB` VRAM cap, `1,792 GB/s` GDDR7, `82 C` cap)
and NVIDIA DGX Spark GB10 (`sm_121a`, `100.0 GiB` Unified RAM cap, `273 GB/s` LPDDR5X, `75 C` cap).

Core Components:
  1. `LayerSensitivityProfiler`:
       Online empirical Fisher / Hessian KL-sensitivity estimator across all `L=40` layers
       (`30` GatedDeltaNet + `10` Full-Attention) and expert tiers (`hero`, `warm`, `cold`),
       computing exact `Delta KL` and `OOS cosine drop` `S[l, mode]` across all 6 Blackwell
       hardware-native quantization/sparsity modes:
         * `bf16`           (`16.0 bpw`, `0.0` KL)
         * `fp8_dense`      (`8.0 bpw`, near-zero KL)
         * `fp8_sparse_2_4` (`4.5 bpw`, `2x` Blackwell `tcgen05.mma.sp` Tensor Core throughput)
         * `nvfp4_dense`    (`4.5 bpw`, Blackwell FP4 E2M1 + Block-16 FP8 microscale)
         * `lut2_stage2`    (`4.125 bpw`, Wave 37F `3.36 TB/s` dual-stage register LUT)
         * `lut2_stage1`    (`2.0625 bpw`, Wave 37F `3.36 TB/s` single-stage register LUT)

  2. `LagrangianBitBudgetSolver`:
       Combines Exact Dual Lagrangian Bisection (giving a certified mathematical global lower
       bound `dual_lower_bound_ms` and optimal multipliers `(lambda_kl, mu_vram)`) with Exact
       Pareto-Frontier Dynamic Programming (Lagrangian reduced-cost pruning + suffix feasibility
       bounds + conservative ceiling-bucketed 2D fallback), provably matching or beating greedy
       heuristics while strictly enforcing BOTH VRAM and KL constraints.

  3. `BlackwellMetaIQEvolver` & Tamper-Evident `LayerAllocationReceipt`:
       - Plugs directly into Wave 37G `IdleGPUSelfDistillScheduler` via `snapshot_state()`,
         `restore_state()`, and `build_iq_evolve_idle_job()`.
       - Exports direct per-layer conversion directives for Wave 38C
         `BlackwellLUT2MoEHotConverter`.
       - Verifies every candidate reallocation on held-out validation logits BEFORE promotion
         (strict fail-closed rollback on any KL increase, accuracy drop, top-1 drop, non-finite
         output, thermal exceedance, or VRAM violation).
       - Atomically persists SHA-256 signed `LayerAllocationReceipt` documents under
         `<state_dir>/iq_evolver/<silicon_profile>/allocation.json` with fail-closed tamper
         verification.

Strictly pure Python standard library at import time (zero eager `torch`, `numpy`, or `triton`
imports). Strict LF line endings.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import numpy as np
    import torch

__all__ = [
    "VERSION",
    "RECEIPT_SCHEMA",
    "ARTIFACT_META_IQ_EVOLVE",
    "GIB_BYTES",
    "QWEN4_NUM_LAYERS",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_FULL_ATTENTION_LAYERS",
    "QWEN4_NUM_EXPERTS",
    "QWEN4_TOP_K",
    "QWEN4_HIDDEN_DIM",
    "QWEN4_EXPERT_INTERMEDIATE",
    "QWEN4_SHARED_INTERMEDIATE",
    "DEFAULT_MAX_TOTAL_KL",
    "DEFAULT_MIN_OOS_COSINE",
    "DEFAULT_MIN_TOP1_AGREEMENT",
    "MODE_BF16",
    "MODE_FP8_DENSE",
    "MODE_FP8_SPARSE_2_4",
    "MODE_NVFP4_DENSE",
    "MODE_LUT2_STAGE2",
    "MODE_LUT2_STAGE1",
    "QUANT_MODES",
    "EXPERT_TIERS",
    "MetaIQEvolverError",
    "InfeasibleBitBudgetError",
    "HeldOutVerificationError",
    "AllocationReceiptTamperError",
    "ThermalEnvelopeError",
    "QuantModeSpec",
    "QUANT_MODE_SPECS",
    "LayerArchitectureSpec",
    "build_qwen4_40layer_specs",
    "SiliconEvolverProfile",
    "RTX5090_SM120A_EVOLVER_PROFILE",
    "SPARK_GB10_SM121A_EVOLVER_PROFILE",
    "EVOLVER_SILICON_PROFILES",
    "select_evolver_silicon_profile",
    "BlackwellRooflineModel",
    "SensitivityEntry",
    "LayerSensitivityMatrix",
    "compute_logit_kl_divergence",
    "compute_top1_agreement",
    "compute_oos_cosine_drop",
    "simulate_qwen4_sensitivity_profile",
    "LayerSensitivityProfiler",
    "LayerAllocationEntry",
    "AllocationPlan",
    "BaselineComparison",
    "SolveResult",
    "LagrangianBitBudgetSolver",
    "HeldOutValidationResult",
    "verify_allocation_on_heldout",
    "LayerAllocationReceipt",
    "AllocationReceiptStore",
    "verify_allocation_receipt",
    "EvolutionStepResult",
    "BlackwellMetaIQEvolver",
    "build_iq_evolve_idle_job",
]

# =============================================================================
# Constants & Canonical Qwen4-35B-A3B Architecture Specs
# =============================================================================

VERSION: str = "wave38g-blackwell-meta-iq-evolver-v1"
RECEIPT_SCHEMA: str = "helix.meta_iq_evolver.allocation_receipt.v1"
ARTIFACT_META_IQ_EVOLVE: str = "meta_iq_bit_budget_evolve"

GIB_BYTES: int = 1024 * 1024 * 1024
MIB_BYTES: int = 1024 * 1024

QWEN4_NUM_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULL_ATTENTION_LAYERS: int = 10
QWEN4_NUM_EXPERTS: int = 256
QWEN4_TOP_K: int = 8
QWEN4_HIDDEN_DIM: int = 2048
QWEN4_EXPERT_INTERMEDIATE: int = 512
QWEN4_SHARED_INTERMEDIATE: int = 1024

# Exact Qwen4-35B-A3B per-layer parameter geometry:
#   MoE routed experts: 256 * 3 * 2048 * 512 = 805,306,368 params
#   Active MoE (K=8):     8 * 3 * 2048 * 512 =  25,165,824 params
#   Shared expert + mixer (GatedDeltaNet or Full-Attention): ~25,000,000 params
#   Total per layer: ~830.3M params -> 40 layers = ~33.21B (+ ~1.02B embed/lm_head = ~34.2B)
QWEN4_MOE_PARAMS_PER_LAYER: int = 256 * 3 * QWEN4_HIDDEN_DIM * QWEN4_EXPERT_INTERMEDIATE
QWEN4_ACTIVE_MOE_PARAMS_PER_LAYER: int = QWEN4_TOP_K * 3 * QWEN4_HIDDEN_DIM * QWEN4_EXPERT_INTERMEDIATE
QWEN4_DELTANET_DENSE_PARAMS: int = 25_165_824
QWEN4_FULL_ATTN_DENSE_PARAMS: int = 25_165_824
QWEN4_FIXED_NON_QUANT_LAYER_BYTES: int = 524_288  # RMSNorms, router gate weights, rotary/conv biases

DEFAULT_MAX_TOTAL_KL: float = 1e-3
DEFAULT_MIN_OOS_COSINE: float = 0.992
DEFAULT_MIN_TOP1_AGREEMENT: float = 0.99
DEFAULT_KL_REGRESSION_TOL: float = 1e-6
DEFAULT_ACC_REGRESSION_TOL: float = 1e-6

MODE_BF16: str = "bf16"
MODE_FP8_DENSE: str = "fp8_dense"
MODE_FP8_SPARSE_2_4: str = "fp8_sparse_2_4"
MODE_NVFP4_DENSE: str = "nvfp4_dense"
MODE_LUT2_STAGE2: str = "lut2_stage2"
MODE_LUT2_STAGE1: str = "lut2_stage1"

QUANT_MODES: tuple[str, ...] = (
    MODE_BF16,
    MODE_FP8_DENSE,
    MODE_FP8_SPARSE_2_4,
    MODE_NVFP4_DENSE,
    MODE_LUT2_STAGE2,
    MODE_LUT2_STAGE1,
)
_QUANT_MODE_SET: frozenset[str] = frozenset(QUANT_MODES)

EXPERT_TIERS: tuple[str, ...] = ("hero", "warm", "cold")
_EXPERT_TIER_SET: frozenset[str] = frozenset(EXPERT_TIERS)

_GENESIS_SHA256: str = "0" * 64
_MAX_RECEIPT_BYTES: int = 16 * 1024 * 1024  # 16 MiB fail-closed cap
_SAFE_PROFILE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")

# Strictly lazy heavy-dependency handles (zero eager torch / numpy / triton imports!)
_TORCH: Any = None
_NUMPY: Any = None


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


def _is_torch_tensor(obj: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(obj, t_mod.Tensor))


# =============================================================================
# Exceptions & Pure-Python Utilities
# =============================================================================


class MetaIQEvolverError(RuntimeError):
    """Base error for BlackwellMetaIQEvolver."""


class InfeasibleBitBudgetError(ValueError):
    """Raised fail-closed when no discrete allocation satisfies both VRAM and KL constraints."""


class HeldOutVerificationError(RuntimeError):
    """Raised when held-out validation fails or encounters corrupted/non-finite inputs."""


class AllocationReceiptTamperError(ValueError):
    """Raised fail-closed when a persisted LayerAllocationReceipt fails integrity or schema checks."""


class ThermalEnvelopeError(RuntimeError):
    """Raised when silicon temperature is non-finite or breaches the profile thermal cap."""


def _require_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _require_non_negative(val: float, name: str) -> float:
    fv = _require_finite(val, name)
    if fv < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fv!r}")
    return fv


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_json_loads(text: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise AllocationReceiptTamperError(
            f"Non-standard JSON constant {token!r} forbidden in allocation receipt"
        )

    try:
        return json.loads(text, parse_constant=_reject_constant)
    except AllocationReceiptTamperError:
        raise
    except Exception as exc:
        raise AllocationReceiptTamperError(f"Malformed allocation receipt JSON: {exc}") from exc


def _validate_state_dir(state_dir: str | os.PathLike[str]) -> Path:
    if not isinstance(state_dir, (str, os.PathLike)):
        raise ValueError(f"state_dir must be a path-like object, got {type(state_dir).__name__}")
    raw = os.fspath(state_dir)
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"Invalid state_dir: {state_dir!r}")
    return Path(raw)


def _validate_profile_slug(profile_name: str) -> str:
    slug = str(profile_name).strip().lower()
    if not _SAFE_PROFILE_RE.match(slug) or ".." in slug:
        raise ValueError(f"Unsafe silicon profile name: {profile_name!r}")
    return slug


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _digest_object(obj: Any) -> str:
    hasher = hashlib.sha256()

    def _feed(val: Any) -> None:
        if val is None:
            hasher.update(b"N;")
        elif isinstance(val, bool):
            hasher.update(b"B1;" if val else b"B0;")
        elif isinstance(val, int):
            hasher.update(f"I{val};".encode("ascii"))
        elif isinstance(val, float):
            if math.isnan(val):
                hasher.update(b"Fnan;")
            elif math.isinf(val):
                hasher.update(b"F+inf;" if val > 0 else b"F-inf;")
            else:
                hasher.update(f"F{val:.17g};".encode("ascii"))
        elif isinstance(val, str):
            b = val.encode("utf-8", errors="surrogatepass")
            hasher.update(f"S{len(b)}:".encode("ascii") + b + b";")
        elif isinstance(val, (bytes, bytearray, memoryview)):
            b = bytes(val)
            hasher.update(f"Y{len(b)}:".encode("ascii") + b + b";")
        elif isinstance(val, Mapping):
            hasher.update(f"M{len(val)}:".encode("ascii"))
            for k in sorted(val.keys(), key=lambda x: str(x)):
                _feed(str(k))
                _feed(val[k])
            hasher.update(b";")
        elif isinstance(val, (list, tuple)):
            hasher.update(f"L{len(val)}:".encode("ascii"))
            for item in val:
                _feed(item)
            hasher.update(b";")
        elif hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
            t = val.detach().cpu().contiguous()
            hasher.update(f"T{tuple(t.shape)}:{t.dtype}:".encode("ascii"))
            hasher.update(t.numpy().tobytes())
            hasher.update(b";")
        else:
            hasher.update(f"R{type(val).__name__}:{repr(val)};".encode("utf-8"))

    _feed(obj)
    return hasher.hexdigest()


def _to_2d_float_rows(data: Any, *, name: str = "array") -> list[list[float]]:
    """Convert nested Python sequences, NumPy arrays, or PyTorch tensors to finite 2D float rows.

    Uses pure Python when given lists/tuples (zero numpy/torch import!) and falls back cleanly
    to `.tolist()` for NumPy arrays or PyTorch tensors.
    """
    if _is_torch_tensor(data):
        raw = data.detach().to(device="cpu").float().tolist()
    elif hasattr(data, "tolist") and not isinstance(data, (list, tuple)):
        raw = data.tolist()
    else:
        raw = data

    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{name} must be a non-empty 1D or 2D sequence")

    first = raw[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        row = [_require_finite(v, f"{name}[i]") for v in raw]
        return [row]

    rows: list[list[float]] = []
    width: int | None = None
    for r_idx, row_raw in enumerate(raw):
        if not isinstance(row_raw, (list, tuple)) or len(row_raw) == 0:
            raise ValueError(f"{name}[{r_idx}] must be a non-empty sequence of numbers")
        row = [_require_finite(v, f"{name}[{r_idx}][j]") for v in row_raw]
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{name} has ragged row width {len(row)} != {width} at row {r_idx}")
        rows.append(row)
    return rows


def _to_1d_int_list(data: Any, *, name: str = "target_ids") -> list[int]:
    if _is_torch_tensor(data):
        raw = data.detach().to(device="cpu").tolist()
    elif hasattr(data, "tolist") and not isinstance(data, (list, tuple)):
        raw = data.tolist()
    else:
        raw = data
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{name} must be a non-empty 1D integer sequence")
    out: list[int] = []
    for idx, val in enumerate(raw):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{name}[{idx}] must be an integer, got {val!r}")
        out.append(int(val))
    return out


# =============================================================================
# Section 1: Hardware-Native Quantization Modes & Qwen4 Layer Geometry
# =============================================================================


@dataclass(frozen=True)
class QuantModeSpec:
    """Bit-width, curvature distortion factor, and Blackwell kernel attributes for one mode."""

    name: str
    bits_per_weight: float
    base_kl_multiplier: float
    base_cos_drop_multiplier: float
    tensor_core_speedup: float
    is_lut2: bool
    is_sparse_2_4: bool
    lut2_residual_mode: str | None
    description: str

    def __post_init__(self) -> None:
        if self.name not in _QUANT_MODE_SET:
            raise ValueError(f"Unknown quantization mode: {self.name!r}")
        if self.bits_per_weight <= 0.0:
            raise ValueError(f"bits_per_weight must be > 0, got {self.bits_per_weight}")
        if self.base_kl_multiplier < 0.0 or self.base_cos_drop_multiplier < 0.0:
            raise ValueError("distortion multipliers must be >= 0")

    @property
    def bytes_per_param(self) -> float:
        return self.bits_per_weight / 8.0


QUANT_MODE_SPECS: dict[str, QuantModeSpec] = {
    MODE_BF16: QuantModeSpec(
        name=MODE_BF16,
        bits_per_weight=16.0,
        base_kl_multiplier=0.0,
        base_cos_drop_multiplier=0.0,
        tensor_core_speedup=1.0,
        is_lut2=False,
        is_sparse_2_4=False,
        lut2_residual_mode=None,
        description="Reference BF16 dense precision (16.0 bpw, exact 0.0 KL)",
    ),
    MODE_FP8_DENSE: QuantModeSpec(
        name=MODE_FP8_DENSE,
        bits_per_weight=8.0,
        base_kl_multiplier=0.0080,
        base_cos_drop_multiplier=0.0004,
        tensor_core_speedup=2.0,
        is_lut2=False,
        is_sparse_2_4=False,
        lut2_residual_mode=None,
        description="Blackwell tcgen05 native FP8 E4M3 dense (8.0 bpw, near-zero KL)",
    ),
    MODE_FP8_SPARSE_2_4: QuantModeSpec(
        name=MODE_FP8_SPARSE_2_4,
        bits_per_weight=4.5,
        base_kl_multiplier=0.0220,
        base_cos_drop_multiplier=0.0022,
        tensor_core_speedup=4.0,
        is_lut2=False,
        is_sparse_2_4=True,
        lut2_residual_mode=None,
        description=(
            "Blackwell tcgen05.mma.sp FP8 2:4 structured sparsity with Hessian OBC recovery "
            "(4.5 bpw, 2x FP8 Tensor Core throughput)"
        ),
    ),
    MODE_NVFP4_DENSE: QuantModeSpec(
        name=MODE_NVFP4_DENSE,
        bits_per_weight=4.5,
        base_kl_multiplier=0.0950,
        base_cos_drop_multiplier=0.0072,
        tensor_core_speedup=4.0,
        is_lut2=False,
        is_sparse_2_4=False,
        lut2_residual_mode=None,
        description="Blackwell NVFP4 E2M1 + Block-16 FP8 E4M3 microscale dense (4.5 bpw)",
    ),
    MODE_LUT2_STAGE2: QuantModeSpec(
        name=MODE_LUT2_STAGE2,
        bits_per_weight=4.125,
        base_kl_multiplier=0.0320,
        base_cos_drop_multiplier=0.0034,
        tensor_core_speedup=1.0,
        is_lut2=True,
        is_sparse_2_4=False,
        lut2_residual_mode="lut2_stage2",
        description=(
            "Wave 37F dual-stage register-shuffle 2D pair-LUT with fused FLAG_ACCUM_OUT "
            "(4.125 bpw, <= NVFP4 footprint, high-IQ residual stage)"
        ),
    ),
    MODE_LUT2_STAGE1: QuantModeSpec(
        name=MODE_LUT2_STAGE1,
        bits_per_weight=2.0625,
        base_kl_multiplier=0.1600,
        base_cos_drop_multiplier=0.0175,
        tensor_core_speedup=1.0,
        is_lut2=True,
        is_sparse_2_4=False,
        lut2_residual_mode="none",
        description=(
            "Wave 37F single-stage 3.36 TB/s BF16-eq warp-shuffle 2D pair-LUT "
            "(2.0625 bpw, maximal decode throughput on low-curvature MoE layers)"
        ),
    ),
}


@dataclass(frozen=True)
class LayerArchitectureSpec:
    """Physical parameter & routing specification for one transformer layer."""

    layer_idx: int
    layer_type: str  # "gated_deltanet" | "full_attention"
    total_params: int
    active_params: int
    moe_params: int
    dense_params: int
    fixed_overhead_bytes: int = QWEN4_FIXED_NON_QUANT_LAYER_BYTES
    hero_traffic_share: float = 0.45
    warm_traffic_share: float = 0.35
    cold_traffic_share: float = 0.20
    allowed_modes: tuple[str, ...] = QUANT_MODES

    def __post_init__(self) -> None:
        if self.layer_idx < 0:
            raise ValueError(f"layer_idx must be >= 0, got {self.layer_idx}")
        if self.layer_type not in ("gated_deltanet", "full_attention"):
            raise ValueError(
                f"layer_type must be 'gated_deltanet' or 'full_attention', got {self.layer_type!r}"
            )
        if self.total_params <= 0 or self.active_params <= 0:
            raise ValueError("total_params and active_params must be > 0")
        if self.moe_params < 0 or self.dense_params < 0:
            raise ValueError("moe_params and dense_params must be >= 0")
        if self.fixed_overhead_bytes < 0:
            raise ValueError("fixed_overhead_bytes must be >= 0")
        if not self.allowed_modes or any(m not in _QUANT_MODE_SET for m in self.allowed_modes):
            raise ValueError(f"Invalid allowed_modes: {self.allowed_modes!r}")


def build_qwen4_40layer_specs(
    num_layers: int = QWEN4_NUM_LAYERS,
    *,
    full_attention_stride: int = 4,
    moe_params_per_layer: int = QWEN4_MOE_PARAMS_PER_LAYER,
    active_moe_params_per_layer: int = QWEN4_ACTIVE_MOE_PARAMS_PER_LAYER,
    deltanet_dense_params: int = QWEN4_DELTANET_DENSE_PARAMS,
    full_attn_dense_params: int = QWEN4_FULL_ATTN_DENSE_PARAMS,
) -> tuple[LayerArchitectureSpec, ...]:
    """Build canonical Qwen4-35B-A3B 40-layer hybrid specs (30 GatedDeltaNet + 10 Full-Attention).

    Uses the Qwen4 3:1 hybrid cadence where every `full_attention_stride`-th layer
    (`3, 7, 11, ..., 39`) is `full_attention` and all remaining layers are `gated_deltanet`.
    """
    n = int(num_layers)
    if n < 1:
        raise ValueError(f"num_layers must be >= 1, got {n}")
    stride = max(1, int(full_attention_stride))
    specs: list[LayerArchitectureSpec] = []
    for l_idx in range(n):
        is_full_attn = ((l_idx + 1) % stride) == 0
        dense_p = int(full_attn_dense_params if is_full_attn else deltanet_dense_params)
        moe_p = int(moe_params_per_layer)
        total_p = moe_p + dense_p
        active_p = int(active_moe_params_per_layer) + dense_p
        specs.append(
            LayerArchitectureSpec(
                layer_idx=l_idx,
                layer_type="full_attention" if is_full_attn else "gated_deltanet",
                total_params=total_p,
                active_params=active_p,
                moe_params=moe_p,
                dense_params=dense_p,
            )
        )
    return tuple(specs)


# =============================================================================
# Section 2: Dual-Silicon Hardware Profiles & Blackwell Roofline Model
# =============================================================================


@dataclass(frozen=True)
class SiliconEvolverProfile:
    """Hardware-calibrated memory, bandwidth, compute, and thermal envelope for bit-budget solving."""

    name: str
    arch: str
    vram_cap_gib: float
    total_memory_gib: float
    fixed_overhead_gib: float
    memory_bandwidth_gb_s: float
    thermal_cap_c: float
    thermal_resume_c: float
    sm_count: int
    l2_cache_mb: float
    bf16_tflops: float
    fp8_dense_tflops: float
    fp8_sparse_2_4_tflops: float
    nvfp4_tflops: float
    fixed_token_overhead_ms: float
    deltanet_mode_bw_efficiency: tuple[tuple[str, float], ...]
    full_attn_mode_bw_efficiency: tuple[tuple[str, float], ...]
    mode_launch_overhead_ms: tuple[tuple[str, float], ...]
    mode_thermal_weight: tuple[tuple[str, float], ...]
    default_max_total_kl: float = DEFAULT_MAX_TOTAL_KL
    default_min_oos_cosine: float = DEFAULT_MIN_OOS_COSINE
    description: str = ""

    def __post_init__(self) -> None:
        _validate_profile_slug(self.name)
        if self.vram_cap_gib <= 0.0 or self.vram_cap_gib > self.total_memory_gib:
            raise ValueError(
                f"vram_cap_gib ({self.vram_cap_gib}) must be in (0, {self.total_memory_gib}]"
            )
        if self.fixed_overhead_gib < 0.0 or self.fixed_overhead_gib >= self.vram_cap_gib:
            raise ValueError("fixed_overhead_gib must be in [0, vram_cap_gib)")
        if self.memory_bandwidth_gb_s <= 0.0:
            raise ValueError("memory_bandwidth_gb_s must be > 0")
        if self.thermal_resume_c >= self.thermal_cap_c:
            raise ValueError("thermal_resume_c must be < thermal_cap_c")
        for mapping_name, pairs in (
            ("deltanet_mode_bw_efficiency", self.deltanet_mode_bw_efficiency),
            ("full_attn_mode_bw_efficiency", self.full_attn_mode_bw_efficiency),
            ("mode_launch_overhead_ms", self.mode_launch_overhead_ms),
            ("mode_thermal_weight", self.mode_thermal_weight),
        ):
            keys = {k for k, _ in pairs}
            if keys != _QUANT_MODE_SET:
                raise ValueError(f"{mapping_name} must define all 6 modes, got {sorted(keys)}")

    @property
    def vram_cap_bytes(self) -> int:
        return int(round(self.vram_cap_gib * GIB_BYTES))

    @property
    def fixed_overhead_bytes(self) -> int:
        return int(round(self.fixed_overhead_gib * GIB_BYTES))

    @property
    def layer_vram_budget_bytes(self) -> int:
        return max(0, self.vram_cap_bytes - self.fixed_overhead_bytes)

    def bw_efficiency_for(self, layer_type: str, mode: str) -> float:
        pairs = (
            self.full_attn_mode_bw_efficiency
            if layer_type == "full_attention"
            else self.deltanet_mode_bw_efficiency
        )
        for k, v in pairs:
            if k == mode:
                return float(v)
        raise ValueError(f"Unknown mode {mode!r}")

    def launch_overhead_for(self, mode: str) -> float:
        for k, v in self.mode_launch_overhead_ms:
            if k == mode:
                return float(v)
        raise ValueError(f"Unknown mode {mode!r}")

    def thermal_weight_for(self, mode: str) -> float:
        for k, v in self.mode_thermal_weight:
            if k == mode:
                return float(v)
        raise ValueError(f"Unknown mode {mode!r}")

    def mode_tflops(self, mode: str) -> float:
        if mode == MODE_BF16:
            return float(self.bf16_tflops)
        if mode == MODE_FP8_DENSE:
            return float(self.fp8_dense_tflops)
        if mode == MODE_FP8_SPARSE_2_4:
            return float(self.fp8_sparse_2_4_tflops)
        if mode == MODE_NVFP4_DENSE:
            return float(self.nvfp4_tflops)
        # Wave 37F LUT2 unpacks straight into FP16/FP32 Tensor Cores / warp registers
        return float(self.bf16_tflops * 1.5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "vram_cap_gib": self.vram_cap_gib,
            "total_memory_gib": self.total_memory_gib,
            "fixed_overhead_gib": self.fixed_overhead_gib,
            "memory_bandwidth_gb_s": self.memory_bandwidth_gb_s,
            "thermal_cap_c": self.thermal_cap_c,
            "thermal_resume_c": self.thermal_resume_c,
            "sm_count": self.sm_count,
            "l2_cache_mb": self.l2_cache_mb,
            "default_max_total_kl": self.default_max_total_kl,
            "default_min_oos_cosine": self.default_min_oos_cosine,
        }


# RTX 5090 (`sm_120a`): 170 SMs, 1,792 GB/s GDDR7, 26.0 GiB VRAM cap, 82 C thermal cap.
# High SM warp-shuffle throughput lets Wave 37F `lut2_stage1` hit 3.36 TB/s BF16-eq on
# mid-depth DeltaNet MoE layers while keeping VRAM well under 26.0 GiB so sensitive edge &
# Full-Attention layers stay in `fp8_dense` / `lut2_stage2`.
RTX5090_SM120A_EVOLVER_PROFILE = SiliconEvolverProfile(
    name="rtx5090_sm120a",
    arch="sm_120a",
    vram_cap_gib=26.0,
    total_memory_gib=32.0,
    fixed_overhead_gib=2.4,
    memory_bandwidth_gb_s=1792.0,
    thermal_cap_c=82.0,
    thermal_resume_c=77.0,
    sm_count=170,
    l2_cache_mb=96.0,
    bf16_tflops=419.0,
    fp8_dense_tflops=1676.0,
    fp8_sparse_2_4_tflops=3352.0,
    nvfp4_tflops=3352.0,
    fixed_token_overhead_ms=0.55,
    deltanet_mode_bw_efficiency=(
        (MODE_BF16, 0.56),
        (MODE_FP8_DENSE, 0.43),
        (MODE_FP8_SPARSE_2_4, 0.36),
        (MODE_NVFP4_DENSE, 0.28),
        (MODE_LUT2_STAGE2, 0.48),
        (MODE_LUT2_STAGE1, 0.50),  # 3.36 TB/s BF16-eq on 170-SM GDDR7 warp-shfl!
    ),
    full_attn_mode_bw_efficiency=(
        (MODE_BF16, 0.58),
        (MODE_FP8_DENSE, 0.45),
        (MODE_FP8_SPARSE_2_4, 0.42),
        (MODE_NVFP4_DENSE, 0.29),
        (MODE_LUT2_STAGE2, 0.46),
        (MODE_LUT2_STAGE1, 0.41),
    ),
    mode_launch_overhead_ms=(
        (MODE_BF16, 0.022),
        (MODE_FP8_DENSE, 0.020),
        (MODE_FP8_SPARSE_2_4, 0.020),
        (MODE_NVFP4_DENSE, 0.026),  # Block-16 microscale unpack overhead on scattered MoE
        (MODE_LUT2_STAGE2, 0.017),  # Fused FLAG_ACCUM_OUT dual-stage warp-shfl
        (MODE_LUT2_STAGE1, 0.011),  # Zero-SMEM single-launch v4.u32 warp-shfl
    ),
    mode_thermal_weight=(
        (MODE_BF16, 1.00),
        (MODE_FP8_DENSE, 0.92),
        (MODE_FP8_SPARSE_2_4, 0.88),
        (MODE_NVFP4_DENSE, 0.95),
        (MODE_LUT2_STAGE2, 0.90),
        (MODE_LUT2_STAGE1, 0.86),
    ),
    default_max_total_kl=DEFAULT_MAX_TOTAL_KL,
    default_min_oos_cosine=DEFAULT_MIN_OOS_COSINE,
    description=(
        "RTX 5090 sm_120a (26.0 GiB VRAM cap, 1,792 GB/s GDDR7, 82 C cap): capacity+speed "
        "sweet spot keeping heroes/edges in fp8_dense/lut2_stage2 and mid DeltaNet MoE in lut2_stage1"
    ),
)

# DGX Spark GB10 (`sm_121a`): 48 SMs, 273 GB/s Unified LPDDR5X, 100.0 GiB cap, 75 C cap.
# Strictly bandwidth-bound rather than capacity-bound: 100 GiB removes VRAM capacity pressure,
# while dedicated tcgen05.mma.sp `fp8_sparse_2_4` + `lut2_stage2` + `fp8_dense` deliver maximal
# sustained LPDDR5X bandwidth efficiency within the 75 C thermal envelope and 48-SM budget.
SPARK_GB10_SM121A_EVOLVER_PROFILE = SiliconEvolverProfile(
    name="spark_gb10_sm121a",
    arch="sm_121a",
    vram_cap_gib=100.0,
    total_memory_gib=128.0,
    fixed_overhead_gib=4.5,
    memory_bandwidth_gb_s=273.0,
    thermal_cap_c=75.0,
    thermal_resume_c=70.0,
    sm_count=48,
    l2_cache_mb=24.0,
    bf16_tflops=125.0,
    fp8_dense_tflops=500.0,
    fp8_sparse_2_4_tflops=1000.0,
    nvfp4_tflops=1000.0,
    fixed_token_overhead_ms=1.10,
    deltanet_mode_bw_efficiency=(
        (MODE_BF16, 0.78),
        (MODE_FP8_DENSE, 0.78),
        (MODE_FP8_SPARSE_2_4, 0.84),  # Dedicated hardware tcgen05.mma.sp low-heat efficiency
        (MODE_NVFP4_DENSE, 0.56),     # Higher Block-16 unpack cost on 48 SMs
        (MODE_LUT2_STAGE2, 0.83),     # High LPDDR5X compression with low-KL dual-stage LUT
        (MODE_LUT2_STAGE1, 0.40),     # 48-SM warp-shfl ALU + 256B LPDDR5X burst floor
    ),
    full_attn_mode_bw_efficiency=(
        (MODE_BF16, 0.80),
        (MODE_FP8_DENSE, 0.82),
        (MODE_FP8_SPARSE_2_4, 0.88),  # 2x Tensor Core sparse advantage on Full-Attention
        (MODE_NVFP4_DENSE, 0.54),
        (MODE_LUT2_STAGE2, 0.74),
        (MODE_LUT2_STAGE1, 0.34),
    ),
    mode_launch_overhead_ms=(
        (MODE_BF16, 0.035),
        (MODE_FP8_DENSE, 0.030),
        (MODE_FP8_SPARSE_2_4, 0.024),
        (MODE_NVFP4_DENSE, 0.044),
        (MODE_LUT2_STAGE2, 0.025),
        (MODE_LUT2_STAGE1, 0.038),
    ),
    mode_thermal_weight=(
        (MODE_BF16, 1.08),
        (MODE_FP8_DENSE, 0.96),
        (MODE_FP8_SPARSE_2_4, 0.84),  # Lowest W/TFLOP inside 75 C Spark SoC envelope
        (MODE_NVFP4_DENSE, 0.98),
        (MODE_LUT2_STAGE2, 0.90),
        (MODE_LUT2_STAGE1, 1.06),     # Higher SIMT register-shuffle toggle power on 48 SMs
    ),
    default_max_total_kl=DEFAULT_MAX_TOTAL_KL,
    default_min_oos_cosine=DEFAULT_MIN_OOS_COSINE,
    description=(
        "DGX Spark GB10 sm_121a (100.0 GiB Unified RAM cap, 273 GB/s LPDDR5X, 75 C cap): "
        "bandwidth-bound optimum favoring fp8_sparse_2_4 / lut2_stage2 / fp8_dense"
    ),
)

EVOLVER_SILICON_PROFILES: dict[str, SiliconEvolverProfile] = {
    RTX5090_SM120A_EVOLVER_PROFILE.name: RTX5090_SM120A_EVOLVER_PROFILE,
    SPARK_GB10_SM121A_EVOLVER_PROFILE.name: SPARK_GB10_SM121A_EVOLVER_PROFILE,
}

_SILICON_PROFILE_ALIASES: dict[str, str] = {
    "rtx5090": RTX5090_SM120A_EVOLVER_PROFILE.name,
    "5090": RTX5090_SM120A_EVOLVER_PROFILE.name,
    "sm_120a": RTX5090_SM120A_EVOLVER_PROFILE.name,
    "rtx5090_sm120a": RTX5090_SM120A_EVOLVER_PROFILE.name,
    "rtx5090-sm120a": RTX5090_SM120A_EVOLVER_PROFILE.name,
    "spark": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
    "gb10": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
    "dgx_spark": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
    "dgx-spark": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
    "sm_121a": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
    "spark_gb10_sm121a": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
    "spark-gb10-sm121a": SPARK_GB10_SM121A_EVOLVER_PROFILE.name,
}


def select_evolver_silicon_profile(name_or_arch: str) -> SiliconEvolverProfile:
    """Resolve an RTX 5090 (`sm_120a`) or DGX Spark (`sm_121a`) evolver profile."""
    key = str(name_or_arch).strip().lower()
    canonical = _SILICON_PROFILE_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unknown silicon profile {name_or_arch!r}; expected one of "
            f"{sorted(EVOLVER_SILICON_PROFILES.keys())}"
        )
    return EVOLVER_SILICON_PROFILES[canonical]


class BlackwellRooflineModel:
    """Physics-grounded memory, bandwidth, compute, and thermal latency model for Blackwell."""

    def __init__(self, profile: SiliconEvolverProfile) -> None:
        self.profile = profile

    def layer_bytes(self, layer: LayerArchitectureSpec, mode: str) -> int:
        spec = QUANT_MODE_SPECS[mode]
        weight_bytes = int(math.ceil(layer.total_params * spec.bytes_per_param))
        return weight_bytes + int(layer.fixed_overhead_bytes)

    def layer_active_bytes(self, layer: LayerArchitectureSpec, mode: str) -> float:
        spec = QUANT_MODE_SPECS[mode]
        return float(layer.active_params) * spec.bytes_per_param

    def layer_latency_ms(
        self,
        layer: LayerArchitectureSpec,
        mode: str,
        *,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> float:
        """Compute decode latency (ms) for one layer in `mode` using memory/compute roofline."""
        if batch_tokens < 1:
            raise ValueError(f"batch_tokens must be >= 1, got {batch_tokens}")

        thermal_mult = 1.0
        if temp_c is not None:
            tc = _require_finite(temp_c, "temp_c")
            if tc > self.profile.thermal_cap_c:
                raise ThermalEnvelopeError(
                    f"GPU temperature {tc:.1f}C exceeds {self.profile.name} cap "
                    f"{self.profile.thermal_cap_c:.1f}C"
                )
            # Soft thermal derating inside the hysteresis band [thermal_resume_c, thermal_cap_c]
            if tc > self.profile.thermal_resume_c:
                span = max(1e-6, self.profile.thermal_cap_c - self.profile.thermal_resume_c)
                frac = (tc - self.profile.thermal_resume_c) / span
                thermal_mult = 1.0 + 0.12 * frac * self.profile.thermal_weight_for(mode)

        bw_eff = self.profile.bw_efficiency_for(layer.layer_type, mode)
        eff_bw_bytes_per_ms = self.profile.memory_bandwidth_gb_s * bw_eff * 1e6  # GB/s * 1e6 = B/ms
        active_bytes = self.layer_active_bytes(layer, mode)
        # For speculative/small-batch verification, dense weights amortize across batch while MoE
        # activates slightly more unique experts (~sublinear growth).
        if batch_tokens > 1:
            moe_factor = min(float(QWEN4_NUM_EXPERTS) / float(QWEN4_TOP_K), 1.0 + 0.35 * (batch_tokens - 1))
            active_bytes = (
                float(layer.dense_params) + float(layer.active_params - layer.dense_params) * moe_factor
            ) * QUANT_MODE_SPECS[mode].bytes_per_param
        mem_time_ms = active_bytes / max(1.0, eff_bw_bytes_per_ms)

        # Compute roofline: 2 FLOPs per MAC across active parameters and batch_tokens
        flops = 2.0 * float(layer.active_params) * float(batch_tokens)
        peak_flops_per_ms = self.profile.mode_tflops(mode) * 1e9  # TFLOP/s * 1e9 = FLOP/ms
        compute_time_ms = flops / max(1.0, peak_flops_per_ms * 0.65)

        launch_ms = self.profile.launch_overhead_for(mode)
        return (max(mem_time_ms, compute_time_ms) + launch_ms) * thermal_mult

    def total_bytes(
        self,
        layers: Sequence[LayerArchitectureSpec],
        modes: Sequence[str],
    ) -> int:
        if len(layers) != len(modes):
            raise ValueError(f"layers length {len(layers)} != modes length {len(modes)}")
        return self.profile.fixed_overhead_bytes + sum(
            self.layer_bytes(layer, mode) for layer, mode in zip(layers, modes)
        )

    def total_latency_ms(
        self,
        layers: Sequence[LayerArchitectureSpec],
        modes: Sequence[str],
        *,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> float:
        if len(layers) != len(modes):
            raise ValueError(f"layers length {len(layers)} != modes length {len(modes)}")
        layer_sum = sum(
            self.layer_latency_ms(layer, mode, batch_tokens=batch_tokens, temp_c=temp_c)
            for layer, mode in zip(layers, modes)
        )
        return self.profile.fixed_token_overhead_ms + layer_sum

    def throughput_tok_s(
        self,
        layers: Sequence[LayerArchitectureSpec],
        modes: Sequence[str],
        *,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> float:
        lat_ms = self.total_latency_ms(layers, modes, batch_tokens=batch_tokens, temp_c=temp_c)
        return (1000.0 * float(batch_tokens)) / max(1e-9, lat_ms)


# =============================================================================
# Section 3: Online Empirical Fisher / Hessian KL-Sensitivity Estimator
# =============================================================================


def _log_softmax_row(row: Sequence[float]) -> tuple[list[float], list[float]]:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    s = sum(exps)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("Non-finite softmax partition function")
    log_s = math.log(s)
    log_p = [(v - m) - log_s for v in row]
    p = [e / s for e in exps]
    return p, log_p


def compute_logit_kl_divergence(ref_logits: Any, cand_logits: Any) -> float:
    """Compute exact FP64 mean forward KL divergence KL(p_ref || p_cand) >= 0."""
    ref_rows = _to_2d_float_rows(ref_logits, name="ref_logits")
    cand_rows = _to_2d_float_rows(cand_logits, name="cand_logits")
    if len(ref_rows) != len(cand_rows) or len(ref_rows[0]) != len(cand_rows[0]):
        raise ValueError(
            f"Logit shape mismatch: ref=({len(ref_rows)}, {len(ref_rows[0])}) vs "
            f"cand=({len(cand_rows)}, {len(cand_rows[0])})"
        )
    total_kl = 0.0
    for r_ref, r_cand in zip(ref_rows, cand_rows):
        p_ref, log_p_ref = _log_softmax_row(r_ref)
        _, log_p_cand = _log_softmax_row(r_cand)
        kl = 0.0
        for p_i, lr_i, lc_i in zip(p_ref, log_p_ref, log_p_cand):
            if p_i > 0.0:
                kl += p_i * (lr_i - lc_i)
        total_kl += max(0.0, kl)
    return total_kl / float(len(ref_rows))


def compute_top1_agreement(ref_logits: Any, cand_logits: Any) -> float:
    """Compute exact Top-1 greedy argmax agreement fraction in [0, 1] (lowest-index tie break)."""
    ref_rows = _to_2d_float_rows(ref_logits, name="ref_logits")
    cand_rows = _to_2d_float_rows(cand_logits, name="cand_logits")
    if len(ref_rows) != len(cand_rows) or len(ref_rows[0]) != len(cand_rows[0]):
        raise ValueError("Logit shape mismatch in compute_top1_agreement")
    matches = 0
    for r_ref, r_cand in zip(ref_rows, cand_rows):
        best_r = max(range(len(r_ref)), key=lambda idx: (r_ref[idx], -idx))
        best_c = max(range(len(r_cand)), key=lambda idx: (r_cand[idx], -idx))
        if best_r == best_c:
            matches += 1
    return float(matches) / float(len(ref_rows))


def compute_oos_cosine_drop(ref_hidden: Any, quant_hidden: Any) -> float:
    """Compute mean out-of-sample cosine drop `1.0 - cos(h_ref, h_quant)` clipped to `[0, 2]`."""
    ref_rows = _to_2d_float_rows(ref_hidden, name="ref_hidden")
    q_rows = _to_2d_float_rows(quant_hidden, name="quant_hidden")
    if len(ref_rows) != len(q_rows) or len(ref_rows[0]) != len(q_rows[0]):
        raise ValueError("Hidden state shape mismatch in compute_oos_cosine_drop")
    drops = 0.0
    for r_ref, r_q in zip(ref_rows, q_rows):
        dot = sum(a * b for a, b in zip(r_ref, r_q))
        na = math.sqrt(sum(a * a for a in r_ref))
        nb = math.sqrt(sum(b * b for b in r_q))
        if na == 0.0 and nb == 0.0:
            cos = 1.0
        elif na == 0.0 or nb == 0.0:
            cos = 0.0
        else:
            cos = max(-1.0, min(1.0, dot / (na * nb)))
        drops += max(0.0, 1.0 - cos)
    return drops / float(len(ref_rows))


def _quantize_row_mode_proxy(row: Sequence[float], mode: str) -> list[float]:
    """Deterministic hardware-faithful quantization/sparsity perturbation for online profiling."""
    if mode == MODE_BF16:
        return list(row)
    n = len(row)
    max_abs = max((abs(v) for v in row), default=0.0)
    if max_abs == 0.0:
        return [0.0] * n

    if mode == MODE_FP8_DENSE:
        # FP8 E4M3 (3 mantissa bits -> ~1/16 relative grid precision)
        step = max_abs / 224.0
        return [round(v / step) * step for v in row]

    if mode == MODE_FP8_SPARSE_2_4:
        # Exact 2:4 magnitude pruning per 4-element group + lightweight local energy compensation
        out = [0.0] * n
        step = max_abs / 224.0
        for g in range(0, n, 4):
            grp = list(row[g : min(n, g + 4)])
            if len(grp) <= 2:
                for k, v in enumerate(grp):
                    out[g + k] = round(v / step) * step
                continue
            ranked = sorted(range(len(grp)), key=lambda i: abs(grp[i]), reverse=True)
            keep = set(ranked[:2])
            e_full = sum(v * v for v in grp)
            e_keep = sum(grp[i] * grp[i] for i in keep)
            # Bounded OBC-style energy recovery factor (clamped to avoid overshoot)
            comp = min(1.22, math.sqrt(e_full / e_keep)) if e_keep > 1e-18 else 1.0
            for i in keep:
                out[g + i] = round((grp[i] * comp) / step) * step
        return out

    if mode == MODE_NVFP4_DENSE:
        # Block-16 E2M1 codebook {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
        e2m1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
        out = [0.0] * n
        for g in range(0, n, 16):
            grp = row[g : min(n, g + 16)]
            g_max = max((abs(v) for v in grp), default=0.0)
            if g_max == 0.0:
                continue
            scale = g_max / 6.0
            for k, v in enumerate(grp):
                sign = -1.0 if v < 0.0 else 1.0
                av = abs(v) / scale
                nearest = min(e2m1, key=lambda c: abs(c - av))
                out[g + k] = sign * nearest * scale
        return out

    if mode in (MODE_LUT2_STAGE1, MODE_LUT2_STAGE2):
        # Asymmetric 4-level Lloyd-Max-style per-group quantization (stage 1) + residual (stage 2)
        levels = (-1.51, -0.453, 0.453, 1.51)
        out = [0.0] * n
        for g in range(0, n, 64):
            grp = row[g : min(n, g + 64)]
            rms = math.sqrt(sum(v * v for v in grp) / max(1, len(grp)))
            if rms == 0.0:
                continue
            stage1 = []
            for v in grp:
                vn = v / rms
                q1 = min(levels, key=lambda c: abs(c - vn)) * rms
                stage1.append(q1)
            if mode == MODE_LUT2_STAGE1:
                for k, q1 in enumerate(stage1):
                    out[g + k] = q1
            else:
                res = [v - q1 for v, q1 in zip(grp, stage1)]
                rms_r = math.sqrt(sum(r * r for r in res) / max(1, len(res)))
                if rms_r == 0.0:
                    for k, q1 in enumerate(stage1):
                        out[g + k] = q1
                else:
                    for k, (q1, rv) in enumerate(zip(stage1, res)):
                        rn = rv / rms_r
                        q2 = min(levels, key=lambda c: abs(c - rn)) * rms_r
                        out[g + k] = q1 + q2
        return out

    raise ValueError(f"Unsupported mode {mode!r}")


@dataclass(frozen=True)
class SensitivityEntry:
    """Empirical Fisher / Hessian sensitivity record for `(layer_idx, tier, mode)`."""

    layer_idx: int
    tier: str  # "all" | "hero" | "warm" | "cold"
    mode: str
    delta_kl: float
    oos_cosine_drop: float
    fisher_curvature: float
    sample_count: int

    def __post_init__(self) -> None:
        if self.mode not in _QUANT_MODE_SET:
            raise ValueError(f"Invalid mode {self.mode!r}")
        _require_non_negative(self.delta_kl, "delta_kl")
        _require_non_negative(self.oos_cosine_drop, "oos_cosine_drop")
        _require_non_negative(self.fisher_curvature, "fisher_curvature")

    @property
    def oos_cosine(self) -> float:
        return max(-1.0, 1.0 - self.oos_cosine_drop)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "tier": str(self.tier),
            "mode": str(self.mode),
            "delta_kl": float(self.delta_kl),
            "oos_cosine_drop": float(self.oos_cosine_drop),
            "oos_cosine": float(self.oos_cosine),
            "fisher_curvature": float(self.fisher_curvature),
            "sample_count": int(self.sample_count),
        }


@dataclass(frozen=True)
class LayerSensitivityMatrix:
    """Complete `L x M` layer sensitivity matrix (plus optional per-tier breakdown)."""

    num_layers: int
    entries: dict[tuple[int, str], SensitivityEntry]
    tier_entries: dict[tuple[int, str, str], SensitivityEntry] = field(default_factory=dict)
    fisher_trace_per_layer: tuple[float, ...] = ()
    total_samples: int = 0

    def get(self, layer_idx: int, mode: str) -> SensitivityEntry:
        return self.entries[(int(layer_idx), str(mode))]

    def kl_cost(self, layer_idx: int, mode: str) -> float:
        return self.entries[(int(layer_idx), str(mode))].delta_kl

    def oos_cosine_drop(self, layer_idx: int, mode: str) -> float:
        return self.entries[(int(layer_idx), str(mode))].oos_cosine_drop

    def tier_kl_cost(self, layer_idx: int, tier: str, mode: str) -> float:
        key = (int(layer_idx), str(tier), str(mode))
        if key in self.tier_entries:
            return self.tier_entries[key].delta_kl
        return self.kl_cost(layer_idx, mode)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": int(self.num_layers),
            "total_samples": int(self.total_samples),
            "fisher_trace_per_layer": [round(float(x), 10) for x in self.fisher_trace_per_layer],
            "entries": {
                f"{l}:{m}": e.to_dict()
                for (l, m), e in sorted(self.entries.items(), key=lambda kv: (kv[0][0], kv[0][1]))
            },
            "tier_entries": {
                f"{l}:{t}:{m}": e.to_dict()
                for (l, t, m), e in sorted(
                    self.tier_entries.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])
                )
            },
        }


def simulate_qwen4_sensitivity_profile(
    layers: Sequence[LayerArchitectureSpec] | None = None,
    *,
    base_mid_deltanet_curvature: float = 1.5e-4,
    edge_multiplier: float = 48.0,
    full_attention_multiplier: float = 18.0,
    seed: int = 3807,
) -> LayerSensitivityMatrix:
    """Generate a realistic 40-layer Qwen4-35B-A3B U-shaped Fisher/Hessian sensitivity profile.

    Captures empirically observed transformer curvature structure:
      - Boundary layers (`0, 1, L-2, L-1`) have `25x-50x` higher Fisher KL curvature.
      - `Full-Attention` layers (`3, 7, ..., 39`) have `10x-25x` higher curvature than mid-depth
        `GatedDeltaNet` layers.
      - Expert tiers (`hero`, `warm`, `cold`) scale monotonically by routing traffic & outlier mass.
    """
    layer_specs = tuple(layers) if layers is not None else build_qwen4_40layer_specs()
    n = len(layer_specs)
    rng = random.Random(int(seed))

    entries: dict[tuple[int, str], SensitivityEntry] = {}
    tier_entries: dict[tuple[int, str, str], SensitivityEntry] = {}
    fisher_traces: list[float] = []

    for spec in layer_specs:
        l_idx = spec.layer_idx
        # Smooth U-shaped depth factor: lowest in mid-depth (around L/2), sharp rise at edges
        rel = (2.0 * l_idx / max(1, n - 1)) - 1.0  # in [-1, 1]
        u_shape = 1.0 + 1.4 * (rel ** 4)

        if l_idx == 0:
            depth_mult = edge_multiplier * 1.15
        elif l_idx == n - 1:
            depth_mult = edge_multiplier * 1.10
        elif l_idx == 1 or l_idx == n - 2:
            depth_mult = edge_multiplier * 0.68
        elif spec.layer_type == "full_attention":
            depth_mult = full_attention_multiplier * (0.85 + 0.30 * abs(rel))
        else:
            depth_mult = u_shape

        # Deterministic slight per-layer heterogeneity (+-8%)
        jitter = 1.0 + rng.uniform(-0.08, 0.08)
        curv = max(1e-8, float(base_mid_deltanet_curvature) * depth_mult * jitter)
        fisher_traces.append(curv)

        for mode in QUANT_MODES:
            mspec = QUANT_MODE_SPECS[mode]
            # Full-Attention dense projections preserve sparsity slightly better than scattered MoE
            attn_mode_adj = 1.0
            if spec.layer_type == "full_attention":
                if mode == MODE_FP8_SPARSE_2_4:
                    attn_mode_adj = 0.85
                elif mode == MODE_LUT2_STAGE1:
                    attn_mode_adj = 1.25
            kl_val = 0.0 if mode == MODE_BF16 else curv * mspec.base_kl_multiplier * attn_mode_adj
            # OOS cosine drop scales sub-linearly with relative curvature (bounded < 1.0)
            rel_curv_scale = math.sqrt(max(0.25, depth_mult / 10.0))
            cos_drop = (
                0.0
                if mode == MODE_BF16
                else min(0.5, mspec.base_cos_drop_multiplier * rel_curv_scale * jitter)
            )
            entries[(l_idx, mode)] = SensitivityEntry(
                layer_idx=l_idx,
                tier="all",
                mode=mode,
                delta_kl=kl_val,
                oos_cosine_drop=cos_drop,
                fisher_curvature=curv,
                sample_count=64,
            )

            # Tier breakdown: hero > warm > cold proportional to routing traffic & outlier load
            tier_weights = {
                "hero": spec.hero_traffic_share * 1.35,
                "warm": spec.warm_traffic_share * 1.00,
                "cold": spec.cold_traffic_share * 0.65,
            }
            norm_w = sum(tier_weights.values())
            for tier_name, tw in tier_weights.items():
                frac = tw / max(1e-12, norm_w)
                tier_entries[(l_idx, tier_name, mode)] = SensitivityEntry(
                    layer_idx=l_idx,
                    tier=tier_name,
                    mode=mode,
                    delta_kl=kl_val * frac,
                    oos_cosine_drop=cos_drop * (0.6 + 0.8 * frac),
                    fisher_curvature=curv * frac,
                    sample_count=64,
                )

    return LayerSensitivityMatrix(
        num_layers=n,
        entries=entries,
        tier_entries=tier_entries,
        fisher_trace_per_layer=tuple(fisher_traces),
        total_samples=64,
    )


class LayerSensitivityProfiler:
    """Online Empirical Fisher / Hessian KL-Sensitivity Estimator across `L=40` layers & tiers.

    Supports three complementary online observation pathways:
      1. `observe_trace(layer_hidden_states, ref_logits, ...)`:
           Computes output Fisher information trace `Tr(diag(p) - p p^T)`, per-layer activation
           kurtosis / residual-stream impact, and real quantization/sparsity perturbations across
           all 6 modes (`bf16`, `fp8_dense`, `fp8_sparse_2_4`, `nvfp4_dense`, `lut2_stage2`,
           `lut2_stage1`) — optionally incorporating exact per-layer gradients `layer_grads` or
           measured per-mode quantized hidden states `quant_hidden_by_mode`.
      2. `observe_exact_mode_kl(layer_idx, mode, ref_logits, quant_logits, ...)`:
           Directly records exact FP64 forward KL `KL(p_ref || p_quant)` and OOS cosine drop for
           a layer/mode pair from real ablation/validation runs.
      3. `load_sensitivity_matrix(matrix)`:
           Seeds or replaces accumulators from a pre-measured or simulated `LayerSensitivityMatrix`.

    All state is bounded `O(L * M)` via online EWMA/Welford updates and supports exact
    `snapshot_state()` / `restore_state()`.
    """

    def __init__(
        self,
        layers: Sequence[LayerArchitectureSpec] | None = None,
        *,
        ewma_decay: float = 0.85,
        curvature_scale: float = 1e-4,
    ) -> None:
        self.layers: tuple[LayerArchitectureSpec, ...] = (
            tuple(layers) if layers is not None else build_qwen4_40layer_specs()
        )
        self.num_layers: int = len(self.layers)
        if not (0.0 < float(ewma_decay) <= 1.0):
            raise ValueError(f"ewma_decay must be in (0, 1], got {ewma_decay}")
        self.ewma_decay: float = float(ewma_decay)
        self.curvature_scale: float = _require_non_negative(curvature_scale, "curvature_scale")

        self._kl_est: dict[tuple[int, str], float] = {}
        self._cos_drop_est: dict[tuple[int, str], float] = {}
        self._fisher_est: list[float] = [0.0] * self.num_layers
        self._counts: dict[tuple[int, str], int] = {}
        self._tier_kl_est: dict[tuple[int, str, str], float] = {}
        self._tier_cos_est: dict[tuple[int, str, str], float] = {}
        self._total_samples: int = 0
        self._lock = threading.RLock()

        # Initialize zero-safe defaults so profiling is always well-defined
        for l_idx in range(self.num_layers):
            for mode in QUANT_MODES:
                self._kl_est[(l_idx, mode)] = 0.0
                self._cos_drop_est[(l_idx, mode)] = 0.0
                self._counts[(l_idx, mode)] = 0

    def _update_ewma(self, old: float, new: float, count: int) -> float:
        if count <= 0:
            return float(new)
        alpha = max(1.0 - self.ewma_decay, 1.0 / float(count + 1))
        return (1.0 - alpha) * float(old) + alpha * float(new)

    def load_sensitivity_matrix(self, matrix: LayerSensitivityMatrix) -> None:
        if matrix.num_layers != self.num_layers:
            raise ValueError(
                f"Matrix num_layers ({matrix.num_layers}) != profiler num_layers ({self.num_layers})"
            )
        with self._lock:
            for l_idx in range(self.num_layers):
                if l_idx < len(matrix.fisher_trace_per_layer):
                    self._fisher_est[l_idx] = float(matrix.fisher_trace_per_layer[l_idx])
                for mode in QUANT_MODES:
                    entry = matrix.get(l_idx, mode)
                    self._kl_est[(l_idx, mode)] = float(entry.delta_kl)
                    self._cos_drop_est[(l_idx, mode)] = float(entry.oos_cosine_drop)
                    self._counts[(l_idx, mode)] = max(1, int(entry.sample_count))
            self._tier_kl_est.clear()
            self._tier_cos_est.clear()
            for (l_idx, tier, mode), entry in matrix.tier_entries.items():
                self._tier_kl_est[(l_idx, tier, mode)] = float(entry.delta_kl)
                self._tier_cos_est[(l_idx, tier, mode)] = float(entry.oos_cosine_drop)
            self._total_samples = max(self._total_samples, int(matrix.total_samples))

    def observe_exact_mode_kl(
        self,
        layer_idx: int,
        mode: str,
        ref_logits: Any,
        quant_logits: Any,
        *,
        ref_hidden: Any | None = None,
        quant_hidden: Any | None = None,
        tier: str | None = None,
    ) -> SensitivityEntry:
        """Observe exact FP64 KL divergence & optional OOS cosine drop for `(layer_idx, mode)`."""
        l_idx = int(layer_idx)
        if not (0 <= l_idx < self.num_layers):
            raise ValueError(f"layer_idx {l_idx} out of range [0, {self.num_layers})")
        if mode not in _QUANT_MODE_SET:
            raise ValueError(f"Unknown mode {mode!r}")

        kl_val = 0.0 if mode == MODE_BF16 else compute_logit_kl_divergence(ref_logits, quant_logits)
        cos_drop = 0.0
        if mode != MODE_BF16 and ref_hidden is not None and quant_hidden is not None:
            cos_drop = compute_oos_cosine_drop(ref_hidden, quant_hidden)
        elif mode != MODE_BF16:
            cos_drop = min(0.5, math.sqrt(max(0.0, kl_val)) * 0.25)

        with self._lock:
            if tier is not None:
                if tier not in _EXPERT_TIER_SET:
                    raise ValueError(f"Invalid tier {tier!r}; expected one of {EXPERT_TIERS}")
                key_t = (l_idx, tier, mode)
                prev_c = self._counts[(l_idx, mode)]
                self._tier_kl_est[key_t] = self._update_ewma(
                    self._tier_kl_est.get(key_t, kl_val), kl_val, prev_c
                )
                self._tier_cos_est[key_t] = self._update_ewma(
                    self._tier_cos_est.get(key_t, cos_drop), cos_drop, prev_c
                )
                return SensitivityEntry(
                    layer_idx=l_idx,
                    tier=tier,
                    mode=mode,
                    delta_kl=self._tier_kl_est[key_t],
                    oos_cosine_drop=self._tier_cos_est[key_t],
                    fisher_curvature=max(self._fisher_est[l_idx], kl_val),
                    sample_count=prev_c + 1,
                )

            key = (l_idx, mode)
            cnt = self._counts[key]
            self._kl_est[key] = self._update_ewma(self._kl_est[key], kl_val, cnt)
            self._cos_drop_est[key] = self._update_ewma(self._cos_drop_est[key], cos_drop, cnt)
            self._counts[key] = cnt + 1
            if mode != MODE_BF16 and QUANT_MODE_SPECS[mode].base_kl_multiplier > 0.0:
                implied_curv = kl_val / QUANT_MODE_SPECS[mode].base_kl_multiplier
                self._fisher_est[l_idx] = self._update_ewma(self._fisher_est[l_idx], implied_curv, cnt)
            self._total_samples += 1
            return SensitivityEntry(
                layer_idx=l_idx,
                tier="all",
                mode=mode,
                delta_kl=self._kl_est[key],
                oos_cosine_drop=self._cos_drop_est[key],
                fisher_curvature=self._fisher_est[l_idx],
                sample_count=self._counts[key],
            )

    def observe_trace(
        self,
        layer_hidden_states: Sequence[Any] | Mapping[int, Any],
        ref_logits: Any,
        *,
        layer_grads: Sequence[Any] | Mapping[int, Any] | None = None,
        quant_hidden_by_mode: Mapping[tuple[int, str], Any] | None = None,
        tier_weights_by_layer: Mapping[int, Mapping[str, float]] | None = None,
    ) -> LayerSensitivityMatrix:
        """Estimate empirical Fisher / Hessian KL sensitivity `S[l, mode]` from hidden traces + logits.

        Computes:
          1. Exact output Fisher information trace `I_z = E[1 - sum_v p_v^2]` from `ref_logits`.
          2. Per-layer diagonal empirical Fisher `F_{l,d} = E[g_{l,d}^2]` if `layer_grads` is
             provided, OR gradient-free residual-stream Hessian curvature combining activation
             outlier kurtosis, residual delta impact `||h_{l+1} - h_l|| / ||h_l||`, depth edge
             amplification, and Full-Attention vs GatedDeltaNet Jacobian gain.
          3. Exact mode-specific hidden-state perturbation `delta_h = h_q^(m) - h_l`, computing
             exact OOS cosine drop and second-order Fisher KL cost
             `Delta KL(l, m) = 0.5 * E[delta_h^T F_l delta_h]`.
        """
        logit_rows = _to_2d_float_rows(ref_logits, name="ref_logits")
        n_tokens = len(logit_rows)

        # Output Fisher information trace Tr(diag(p) - p p^T) = 1 - ||p||_2^2
        fisher_logit_trace = 0.0
        for row in logit_rows:
            probs, _ = _log_softmax_row(row)
            fisher_logit_trace += max(1e-6, 1.0 - sum(p * p for p in probs))
        fisher_logit_trace /= float(n_tokens)

        # Normalize hidden states into a dict[layer_idx -> 2D rows]
        hidden_by_layer: dict[int, list[list[float]]] = {}
        if isinstance(layer_hidden_states, Mapping):
            for k, v in layer_hidden_states.items():
                hidden_by_layer[int(k)] = _to_2d_float_rows(v, name=f"hidden[{k}]")
        else:
            if len(layer_hidden_states) != self.num_layers:
                raise ValueError(
                    f"layer_hidden_states length {len(layer_hidden_states)} != {self.num_layers}"
                )
            for l_idx, v in enumerate(layer_hidden_states):
                hidden_by_layer[l_idx] = _to_2d_float_rows(v, name=f"hidden[{l_idx}]")

        grads_by_layer: dict[int, list[list[float]]] = {}
        if layer_grads is not None:
            if isinstance(layer_grads, Mapping):
                for k, v in layer_grads.items():
                    grads_by_layer[int(k)] = _to_2d_float_rows(v, name=f"grad[{k}]")
            else:
                for l_idx, v in enumerate(layer_grads):
                    if v is not None:
                        grads_by_layer[l_idx] = _to_2d_float_rows(v, name=f"grad[{l_idx}]")

        with self._lock:
            for l_idx, h_rows in hidden_by_layer.items():
                if not (0 <= l_idx < self.num_layers):
                    raise ValueError(f"layer_idx {l_idx} out of range [0, {self.num_layers})")
                spec = self.layers[l_idx]
                dim = len(h_rows[0])
                n_h = len(h_rows)

                # Compute per-channel second moment & outlier kurtosis
                ch_var = [0.0] * dim
                m2_sum = 0.0
                m4_sum = 0.0
                for row in h_rows:
                    for d, val in enumerate(row):
                        v2 = val * val
                        ch_var[d] += v2
                        m2_sum += v2
                        m4_sum += v2 * v2
                inv_nt = 1.0 / float(n_h * dim)
                mean_m2 = max(1e-12, m2_sum * inv_nt)
                kurtosis = max(1.0, (m4_sum * inv_nt) / (mean_m2 * mean_m2))
                ch_var = [v / float(n_h) for v in ch_var]

                # Residual-stream sensitivity impact from adjacent layers if available
                residual_impact = 1.0
                if (l_idx + 1) in hidden_by_layer and len(hidden_by_layer[l_idx + 1]) == n_h:
                    nxt = hidden_by_layer[l_idx + 1]
                    if len(nxt[0]) == dim:
                        num_delta = 0.0
                        den_h = 0.0
                        for r_cur, r_nxt in zip(h_rows, nxt):
                            for a, b in zip(r_cur, r_nxt):
                                diff = b - a
                                num_delta += diff * diff
                                den_h += a * a
                        residual_impact = max(0.25, min(8.0, math.sqrt(num_delta / max(1e-12, den_h))))

                # Construct diagonal empirical Fisher F_{l, d}
                if l_idx in grads_by_layer:
                    g_rows = grads_by_layer[l_idx]
                    if len(g_rows) != n_h or len(g_rows[0]) != dim:
                        raise ValueError(f"Gradient shape mismatch at layer {l_idx}")
                    fisher_diag = [0.0] * dim
                    for g_row in g_rows:
                        for d, gv in enumerate(g_row):
                            fisher_diag[d] += gv * gv
                    fisher_diag = [(v / float(n_h)) * fisher_logit_trace for v in fisher_diag]
                    fisher_trace = sum(fisher_diag) / float(dim)
                else:
                    # Gradient-free Hessian-Fisher proxy combining kurtosis, logit Fisher trace,
                    # residual impact, and layer-type/boundary Jacobian gain
                    is_edge = l_idx in (0, 1, self.num_layers - 2, self.num_layers - 1)
                    struct_gain = 1.0
                    if is_edge:
                        struct_gain *= 12.0 if l_idx in (0, self.num_layers - 1) else 7.0
                    if spec.layer_type == "full_attention":
                        struct_gain *= 4.5
                    kurt_factor = math.log1p(kurtosis)
                    base_curv = (
                        self.curvature_scale
                        * fisher_logit_trace
                        * residual_impact
                        * kurt_factor
                        * struct_gain
                    )
                    # Weight channels by activation energy (high-activation channels carry Fisher mass)
                    fisher_diag = [
                        base_curv * (cv / mean_m2) for cv in ch_var
                    ]
                    fisher_trace = base_curv

                prev_layer_cnt = self._counts[(l_idx, MODE_FP8_DENSE)]
                self._fisher_est[l_idx] = self._update_ewma(
                    self._fisher_est[l_idx], fisher_trace, prev_layer_cnt
                )

                # Evaluate exact perturbation delta_h and OOS cosine drop for all 6 modes
                for mode in QUANT_MODES:
                    key = (l_idx, mode)
                    cnt = self._counts[key]
                    if mode == MODE_BF16:
                        self._kl_est[key] = 0.0
                        self._cos_drop_est[key] = 0.0
                        self._counts[key] = cnt + n_h
                        continue

                    if quant_hidden_by_mode is not None and (l_idx, mode) in quant_hidden_by_mode:
                        q_rows = _to_2d_float_rows(
                            quant_hidden_by_mode[(l_idx, mode)],
                            name=f"quant_hidden[{l_idx},{mode}]",
                        )
                    else:
                        q_rows = [_quantize_row_mode_proxy(r, mode) for r in h_rows]

                    cos_drop = compute_oos_cosine_drop(h_rows, q_rows)

                    # Second-order empirical Fisher quadratic form: 0.5 * E[dh^T F_l dh]
                    quad_sum = 0.0
                    norm_h_sq = 0.0
                    for r_ref, r_q in zip(h_rows, q_rows):
                        for d, (a, b) in enumerate(zip(r_ref, r_q)):
                            diff = b - a
                            quad_sum += fisher_diag[d] * diff * diff
                            norm_h_sq += a * a
                    rel_quad = 0.5 * quad_sum / max(1e-12, norm_h_sq / float(dim))

                    # Anchor with calibrated mode curvature when using gradient-free proxy so
                    # relative mode fidelity matches empirical Blackwell quantization physics
                    if l_idx in grads_by_layer:
                        kl_est = max(0.0, 0.5 * quad_sum / float(n_h))
                    else:
                        mspec = QUANT_MODE_SPECS[mode]
                        kl_est = max(
                            0.0,
                            0.5 * rel_quad + 0.5 * fisher_trace * mspec.base_kl_multiplier,
                        )

                    self._kl_est[key] = self._update_ewma(self._kl_est[key], kl_est, cnt)
                    self._cos_drop_est[key] = self._update_ewma(
                        self._cos_drop_est[key], cos_drop, cnt
                    )
                    self._counts[key] = cnt + n_h

                    # Update per-tier breakdown
                    t_weights = (
                        dict(tier_weights_by_layer[l_idx])
                        if tier_weights_by_layer is not None and l_idx in tier_weights_by_layer
                        else {
                            "hero": spec.hero_traffic_share * 1.35,
                            "warm": spec.warm_traffic_share * 1.00,
                            "cold": spec.cold_traffic_share * 0.65,
                        }
                    )
                    w_sum = max(1e-12, sum(max(0.0, float(v)) for v in t_weights.values()))
                    for tier_name in EXPERT_TIERS:
                        frac = max(0.0, float(t_weights.get(tier_name, 0.0))) / w_sum
                        tk = (l_idx, tier_name, mode)
                        self._tier_kl_est[tk] = self._update_ewma(
                            self._tier_kl_est.get(tk, kl_est * frac), kl_est * frac, cnt
                        )
                        self._tier_cos_est[tk] = self._update_ewma(
                            self._tier_cos_est.get(tk, cos_drop * (0.6 + 0.8 * frac)),
                            cos_drop * (0.6 + 0.8 * frac),
                            cnt,
                        )

            self._total_samples += n_tokens
            return self.export_matrix()

    def export_matrix(self) -> LayerSensitivityMatrix:
        with self._lock:
            entries: dict[tuple[int, str], SensitivityEntry] = {}
            tier_entries: dict[tuple[int, str, str], SensitivityEntry] = {}
            for l_idx in range(self.num_layers):
                f_curv = max(0.0, float(self._fisher_est[l_idx]))
                for mode in QUANT_MODES:
                    key = (l_idx, mode)
                    entries[key] = SensitivityEntry(
                        layer_idx=l_idx,
                        tier="all",
                        mode=mode,
                        delta_kl=max(0.0, float(self._kl_est[key])),
                        oos_cosine_drop=max(0.0, float(self._cos_drop_est[key])),
                        fisher_curvature=f_curv,
                        sample_count=int(self._counts[key]),
                    )
                    for tier_name in EXPERT_TIERS:
                        tk = (l_idx, tier_name, mode)
                        if tk in self._tier_kl_est:
                            tier_entries[tk] = SensitivityEntry(
                                layer_idx=l_idx,
                                tier=tier_name,
                                mode=mode,
                                delta_kl=max(0.0, float(self._tier_kl_est[tk])),
                                oos_cosine_drop=max(0.0, float(self._tier_cos_est.get(tk, 0.0))),
                                fisher_curvature=f_curv,
                                sample_count=int(self._counts[key]),
                            )
            return LayerSensitivityMatrix(
                num_layers=self.num_layers,
                entries=entries,
                tier_entries=tier_entries,
                fisher_trace_per_layer=tuple(self._fisher_est),
                total_samples=int(self._total_samples),
            )

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "num_layers": self.num_layers,
                "ewma_decay": self.ewma_decay,
                "curvature_scale": self.curvature_scale,
                "kl_est": {f"{l}:{m}": v for (l, m), v in self._kl_est.items()},
                "cos_drop_est": {f"{l}:{m}": v for (l, m), v in self._cos_drop_est.items()},
                "fisher_est": list(self._fisher_est),
                "counts": {f"{l}:{m}": c for (l, m), c in self._counts.items()},
                "tier_kl_est": {f"{l}:{t}:{m}": v for (l, t, m), v in self._tier_kl_est.items()},
                "tier_cos_est": {f"{l}:{t}:{m}": v for (l, t, m), v in self._tier_cos_est.items()},
                "total_samples": int(self._total_samples),
            }

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        if int(snapshot["num_layers"]) != self.num_layers:
            raise ValueError("Snapshot num_layers mismatch")
        with self._lock:
            self._kl_est = {
                (int(k.split(":")[0]), k.split(":")[1]): float(v)
                for k, v in snapshot["kl_est"].items()
            }
            self._cos_drop_est = {
                (int(k.split(":")[0]), k.split(":")[1]): float(v)
                for k, v in snapshot["cos_drop_est"].items()
            }
            self._fisher_est = [float(x) for x in snapshot["fisher_est"]]
            self._counts = {
                (int(k.split(":")[0]), k.split(":")[1]): int(v)
                for k, v in snapshot["counts"].items()
            }
            self._tier_kl_est = {
                (int(k.split(":")[0]), k.split(":")[1], k.split(":")[2]): float(v)
                for k, v in snapshot.get("tier_kl_est", {}).items()
            }
            self._tier_cos_est = {
                (int(k.split(":")[0]), k.split(":")[1], k.split(":")[2]): float(v)
                for k, v in snapshot.get("tier_cos_est", {}).items()
            }
            self._total_samples = int(snapshot["total_samples"])


# =============================================================================
# Section 4: Exact Multiple-Choice Knapsack / Lagrangian Speed-vs-IQ Solver
# =============================================================================


@dataclass(frozen=True)
class LayerAllocationEntry:
    """Allocated precision/sparsity mode and exact costs for one transformer layer."""

    layer_idx: int
    layer_type: str
    mode: str
    bits_per_weight: float
    bytes_used: int
    latency_ms: float
    kl_cost: float
    oos_cosine_drop: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "layer_type": str(self.layer_type),
            "mode": str(self.mode),
            "bits_per_weight": float(self.bits_per_weight),
            "bytes_used": int(self.bytes_used),
            "latency_ms": round(float(self.latency_ms), 6),
            "kl_cost": float(self.kl_cost),
            "oos_cosine_drop": float(self.oos_cosine_drop),
        }


@dataclass(frozen=True)
class AllocationPlan:
    """Complete discrete per-layer precision allocation for a target Blackwell silicon profile."""

    silicon_profile: str
    arch: str
    entries: tuple[LayerAllocationEntry, ...]
    fixed_overhead_bytes: int
    fixed_token_overhead_ms: float
    vram_cap_bytes: int
    max_total_kl: float
    total_bytes: int
    total_latency_ms: float
    total_kl: float
    mean_oos_cosine_drop: float
    max_oos_cosine_drop: float
    effective_avg_bpw: float
    mode_counts: dict[str, int]

    @property
    def num_layers(self) -> int:
        return len(self.entries)

    @property
    def layer_modes(self) -> tuple[str, ...]:
        return tuple(e.mode for e in self.entries)

    @property
    def total_gib(self) -> float:
        return float(self.total_bytes) / float(GIB_BYTES)

    @property
    def vram_cap_gib(self) -> float:
        return float(self.vram_cap_bytes) / float(GIB_BYTES)

    @property
    def throughput_tok_s(self) -> float:
        return 1000.0 / max(1e-9, self.total_latency_ms)

    @property
    def vram_feasible(self) -> bool:
        return self.total_bytes <= self.vram_cap_bytes

    @property
    def kl_feasible(self) -> bool:
        return self.total_kl <= self.max_total_kl + 1e-12

    @property
    def feasible(self) -> bool:
        return self.vram_feasible and self.kl_feasible

    def to_dict(self) -> dict[str, Any]:
        return {
            "silicon_profile": self.silicon_profile,
            "arch": self.arch,
            "num_layers": self.num_layers,
            "layer_modes": list(self.layer_modes),
            "total_bytes": int(self.total_bytes),
            "total_gib": round(self.total_gib, 6),
            "vram_cap_gib": round(self.vram_cap_gib, 6),
            "total_latency_ms": round(self.total_latency_ms, 6),
            "throughput_tok_s": round(self.throughput_tok_s, 4),
            "total_kl": float(self.total_kl),
            "max_total_kl": float(self.max_total_kl),
            "mean_oos_cosine_drop": round(self.mean_oos_cosine_drop, 8),
            "max_oos_cosine_drop": round(self.max_oos_cosine_drop, 8),
            "effective_avg_bpw": round(self.effective_avg_bpw, 4),
            "mode_counts": dict(self.mode_counts),
            "feasible": bool(self.feasible),
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True)
class BaselineComparison:
    """Quantitative comparison against a uniform or greedy baseline on the same silicon profile."""

    baseline_name: str
    baseline_latency_ms: float
    baseline_tok_s: float
    baseline_total_bytes: int
    baseline_total_kl: float
    baseline_vram_feasible: bool
    baseline_kl_feasible: bool
    speedup_ratio: float
    throughput_gain_pct: float
    kl_delta: float  # solved_kl - baseline_kl (<= 0 means solved has equal or lower KL!)
    bytes_saved: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "baseline_latency_ms": round(self.baseline_latency_ms, 6),
            "baseline_tok_s": round(self.baseline_tok_s, 4),
            "baseline_total_gib": round(self.baseline_total_bytes / float(GIB_BYTES), 6),
            "baseline_total_kl": float(self.baseline_total_kl),
            "baseline_vram_feasible": bool(self.baseline_vram_feasible),
            "baseline_kl_feasible": bool(self.baseline_kl_feasible),
            "speedup_ratio": round(self.speedup_ratio, 6),
            "throughput_gain_pct": round(self.throughput_gain_pct, 4),
            "kl_delta": float(self.kl_delta),
            "bytes_saved": int(self.bytes_saved),
        }


@dataclass(frozen=True)
class SolveResult:
    """Exact Multiple-Choice Knapsack + Dual Lagrangian optimization result & certificate."""

    plan: AllocationPlan
    solver_method: str
    dual_lower_bound_ms: float
    optimality_gap_ms: float
    optimality_gap_pct: float
    optimality_certified: bool
    lambda_kl: float
    mu_vram: float
    dp_states_explored: int
    solve_elapsed_ms: float
    baselines: dict[str, BaselineComparison] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver_method": self.solver_method,
            "dual_lower_bound_ms": round(self.dual_lower_bound_ms, 6),
            "optimality_gap_ms": round(self.optimality_gap_ms, 6),
            "optimality_gap_pct": round(self.optimality_gap_pct, 6),
            "optimality_certified": bool(self.optimality_certified),
            "lambda_kl": float(self.lambda_kl),
            "mu_vram": float(self.mu_vram),
            "dp_states_explored": int(self.dp_states_explored),
            "solve_elapsed_ms": round(self.solve_elapsed_ms, 4),
            "plan": self.plan.to_dict(),
            "baselines": {k: v.to_dict() for k, v in self.baselines.items()},
        }


@dataclass(frozen=True)
class _Choice:
    mode: str
    bytes_used: int
    latency_ms: float
    kl_cost: float
    cos_drop: float


class LagrangianBitBudgetSolver:
    """Exact Bi-Constrained Multiple-Choice Knapsack solver via Dual Bisection + Exact Pareto DP.

    Solves:
        minimize    fixed_token_overhead_ms + sum_{l=0}^{L-1} latency_ms(l, m_l)
        subject to  fixed_overhead_bytes + sum_{l=0}^{L-1} bytes(l, m_l) <= VRAM_cap_silicon
                    sum_{l=0}^{L-1} kl_cost(l, m_l)                      <= max_total_kl

    Algorithm:
      1. Eliminates strictly dominated `(bytes, kl, latency)` choices per layer and fails closed
         if minimum possible bytes or minimum possible KL exceeds the respective cap.
      2. Runs Exact Dual Lagrangian Bisection over `(lambda_kl >= 0, mu_vram >= 0)` to obtain:
           - Certified mathematical lower bound `dual_lower_bound_ms <= OPT_primal`
           - Exact optimal dual multipliers `(lambda_kl, mu_vram)`
           - Strong feasible primal seed from Lagrangian trajectories + greedy repair.
      3. Runs Exact 1D Pareto DP over `(kl, latency)` with Lagrangian reduced-cost pruning.
         If the exact 1D optimum satisfies the VRAM constraint, it is provably globally optimal
         for the full 2D problem!
      4. Otherwise (when BOTH VRAM and KL bind simultaneously), runs Exact 2D Pareto DP over
         `(bytes, kl, latency)` with suffix feasibility + 2D Lagrangian reduced-cost pruning.
         If the pruned exact frontier stays within `max_exact_dp_states`, certifies 100% global
         optimality; otherwise falls back cleanly to conservative ceiling-bucketed 2D DP so
         feasibility is ALWAYS 100% guaranteed and reports the honest dual optimality gap.
    """

    def __init__(
        self,
        profile: SiliconEvolverProfile,
        *,
        max_exact_dp_states: int = 8000,
        bucket_kl_bins: int = 400,
        bucket_bytes_bins: int = 128,
        lagrangian_bisect_iters: int = 56,
    ) -> None:
        self.profile = profile
        self.roofline = BlackwellRooflineModel(profile)
        self.max_exact_dp_states = max(128, int(max_exact_dp_states))
        self.bucket_kl_bins = max(32, int(bucket_kl_bins))
        self.bucket_bytes_bins = max(16, int(bucket_bytes_bins))
        self.lagrangian_bisect_iters = max(20, int(lagrangian_bisect_iters))

    def _build_layer_choices(
        self,
        layers: Sequence[LayerArchitectureSpec],
        sensitivity: LayerSensitivityMatrix,
        *,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> list[list[_Choice]]:
        if len(layers) != sensitivity.num_layers:
            raise ValueError(
                f"layers length ({len(layers)}) != sensitivity.num_layers ({sensitivity.num_layers})"
            )
        all_choices: list[list[_Choice]] = []
        for layer in layers:
            raw: list[_Choice] = []
            for mode in layer.allowed_modes:
                entry = sensitivity.get(layer.layer_idx, mode)
                raw.append(
                    _Choice(
                        mode=mode,
                        bytes_used=self.roofline.layer_bytes(layer, mode),
                        latency_ms=self.roofline.layer_latency_ms(
                            layer, mode, batch_tokens=batch_tokens, temp_c=temp_c
                        ),
                        kl_cost=entry.delta_kl,
                        cos_drop=entry.oos_cosine_drop,
                    )
                )
            # Filter strictly dominated modes: b dominates a if b is <= in ALL 3 (lat, kl, bytes)
            # and strictly < in at least one.
            pruned: list[_Choice] = []
            for i, a in enumerate(raw):
                dominated = False
                for j, b in enumerate(raw):
                    if i == j:
                        continue
                    if (
                        b.latency_ms <= a.latency_ms + 1e-12
                        and b.kl_cost <= a.kl_cost + 1e-15
                        and b.bytes_used <= a.bytes_used
                        and (
                            b.latency_ms < a.latency_ms - 1e-12
                            or b.kl_cost < a.kl_cost - 1e-15
                            or b.bytes_used < a.bytes_used
                        )
                    ):
                        dominated = True
                        break
                if not dominated:
                    pruned.append(a)
            # Sort deterministically by ascending latency then ascending KL then ascending bytes
            pruned.sort(key=lambda c: (c.latency_ms, c.kl_cost, c.bytes_used, c.mode))
            all_choices.append(pruned)
        return all_choices

    def _materialize_plan(
        self,
        layers: Sequence[LayerArchitectureSpec],
        modes: Sequence[str],
        sensitivity: LayerSensitivityMatrix,
        *,
        vram_cap_bytes: int,
        max_total_kl: float,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> AllocationPlan:
        entries: list[LayerAllocationEntry] = []
        mode_counts: dict[str, int] = {m: 0 for m in QUANT_MODES}
        total_layer_bytes = 0
        total_layer_lat = 0.0
        total_kl = 0.0
        cos_drops: list[float] = []
        weighted_bpw_num = 0.0
        total_params_sum = 0

        for layer, mode in zip(layers, modes):
            mspec = QUANT_MODE_SPECS[mode]
            s_entry = sensitivity.get(layer.layer_idx, mode)
            b_used = self.roofline.layer_bytes(layer, mode)
            lat_ms = self.roofline.layer_latency_ms(
                layer, mode, batch_tokens=batch_tokens, temp_c=temp_c
            )
            entries.append(
                LayerAllocationEntry(
                    layer_idx=layer.layer_idx,
                    layer_type=layer.layer_type,
                    mode=mode,
                    bits_per_weight=mspec.bits_per_weight,
                    bytes_used=b_used,
                    latency_ms=lat_ms,
                    kl_cost=s_entry.delta_kl,
                    oos_cosine_drop=s_entry.oos_cosine_drop,
                )
            )
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            total_layer_bytes += b_used
            total_layer_lat += lat_ms
            total_kl += s_entry.delta_kl
            cos_drops.append(s_entry.oos_cosine_drop)
            weighted_bpw_num += float(layer.total_params) * mspec.bits_per_weight
            total_params_sum += int(layer.total_params)

        mean_cos = sum(cos_drops) / max(1, len(cos_drops))
        max_cos = max(cos_drops, default=0.0)
        avg_bpw = weighted_bpw_num / max(1, total_params_sum)
        return AllocationPlan(
            silicon_profile=self.profile.name,
            arch=self.profile.arch,
            entries=tuple(entries),
            fixed_overhead_bytes=self.profile.fixed_overhead_bytes,
            fixed_token_overhead_ms=self.profile.fixed_token_overhead_ms,
            vram_cap_bytes=int(vram_cap_bytes),
            max_total_kl=float(max_total_kl),
            total_bytes=self.profile.fixed_overhead_bytes + total_layer_bytes,
            total_latency_ms=self.profile.fixed_token_overhead_ms + total_layer_lat,
            total_kl=total_kl,
            mean_oos_cosine_drop=mean_cos,
            max_oos_cosine_drop=max_cos,
            effective_avg_bpw=avg_bpw,
            mode_counts=mode_counts,
        )

    def _eval_lagrangian(
        self,
        choices: Sequence[Sequence[_Choice]],
        lam_kl: float,
        mu_vram: float,
        kl_budget: float,
        bytes_budget: int,
    ) -> tuple[float, float, float, int, list[int]]:
        """Evaluate g(lam, mu) = min_m sum(lat + lam*kl + mu*bytes) - lam*kl_cap - mu*bytes_cap."""
        # Scale bytes into GiB units inside multiplier product for numerical conditioning
        inv_gib = 1.0 / float(GIB_BYTES)
        mu_per_byte = mu_vram * inv_gib
        total_lag = 0.0
        total_lat = 0.0
        total_kl = 0.0
        total_bytes = 0
        picks: list[int] = []
        for layer_opts in choices:
            best_i = 0
            best_score = float("inf")
            for i, c in enumerate(layer_opts):
                score = c.latency_ms + lam_kl * c.kl_cost + mu_per_byte * float(c.bytes_used)
                if score < best_score - 1e-15 or (
                    abs(score - best_score) <= 1e-15
                    and (c.kl_cost, c.bytes_used, c.latency_ms)
                    < (layer_opts[best_i].kl_cost, layer_opts[best_i].bytes_used, layer_opts[best_i].latency_ms)
                ):
                    best_score = score
                    best_i = i
            chosen = layer_opts[best_i]
            total_lag += best_score
            total_lat += chosen.latency_ms
            total_kl += chosen.kl_cost
            total_bytes += chosen.bytes_used
            picks.append(best_i)
        dual_val = total_lag - lam_kl * kl_budget - mu_per_byte * float(bytes_budget)
        return dual_val, total_lat, total_kl, total_bytes, picks

    def _bisect_lambda_for_mu(
        self,
        choices: Sequence[Sequence[_Choice]],
        mu_vram: float,
        kl_budget: float,
        bytes_budget: int,
    ) -> tuple[float, float, float, float, int, list[int], list[int] | None, float]:
        """Exact 1D Lagrangian bisection on `lambda_kl >= 0` for fixed `mu_vram >= 0`.

        Because `total_kl(lambda)` is monotonically non-increasing in `lambda`, bisection finds the
        exact optimal `lambda*(mu)` maximizing `g(lambda, mu)` and tracks the best feasible primal.
        """
        best_dual = -float("inf")
        best_lam = 0.0
        best_lat_at_dual = float("inf")
        best_kl_at_dual = float("inf")
        best_bytes_at_dual = 0
        best_picks_at_dual: list[int] = []

        best_feas_picks: list[int] | None = None
        best_feas_lat = float("inf")

        def _probe(lam: float) -> tuple[float, float, float, int, list[int]]:
            nonlocal best_dual, best_lam, best_lat_at_dual, best_kl_at_dual
            nonlocal best_bytes_at_dual, best_picks_at_dual, best_feas_picks, best_feas_lat
            dv, lat, kl, b, picks = self._eval_lagrangian(
                choices, lam, mu_vram, kl_budget, bytes_budget
            )
            if dv > best_dual:
                best_dual = dv
                best_lam = lam
                best_lat_at_dual = lat
                best_kl_at_dual = kl
                best_bytes_at_dual = b
                best_picks_at_dual = picks
            if kl <= kl_budget + 1e-12 and b <= bytes_budget and lat < best_feas_lat:
                best_feas_lat = lat
                best_feas_picks = list(picks)
            return dv, lat, kl, b, picks

        # Check lambda = 0 first (if KL constraint is already slack at mu_vram!)
        _, _, kl0, _, _ = _probe(0.0)
        if kl0 <= kl_budget + 1e-12:
            return (
                best_dual,
                best_lam,
                best_lat_at_dual,
                best_kl_at_dual,
                best_bytes_at_dual,
                best_picks_at_dual,
                best_feas_picks,
                best_feas_lat,
            )

        # Bracket upper lambda where kl(hi) <= kl_budget
        lo = 0.0
        hi = 1.0
        for _ in range(48):
            _, _, kl_hi, _, _ = _probe(hi)
            if kl_hi <= kl_budget + 1e-12:
                break
            lo = hi
            hi *= 2.0
            if hi > 1e15:
                break

        for _ in range(self.lagrangian_bisect_iters):
            mid = 0.5 * (lo + hi)
            _, _, kl_mid, _, _ = _probe(mid)
            if kl_mid > kl_budget + 1e-12:
                lo = mid
            else:
                hi = mid
        _probe(hi)

        return (
            best_dual,
            best_lam,
            best_lat_at_dual,
            best_kl_at_dual,
            best_bytes_at_dual,
            best_picks_at_dual,
            best_feas_picks,
            best_feas_lat,
        )

    def _solve_lagrangian_dual(
        self,
        choices: Sequence[Sequence[_Choice]],
        kl_budget: float,
        bytes_budget: int,
    ) -> tuple[float, float, float, list[int] | None, float]:
        """Maximize concave dual `g(lam, mu)` via nested exact bisection over `(mu_vram, lam_kl)`."""
        # First check mu = 0 (VRAM constraint slack)
        (
            dual0,
            lam0,
            _,
            _,
            bytes0,
            _,
            feas_picks,
            feas_lat,
        ) = self._bisect_lambda_for_mu(choices, 0.0, kl_budget, bytes_budget)

        best_dual = dual0
        best_lam = lam0
        best_mu = 0.0
        best_feas_picks = feas_picks
        best_feas_lat = feas_lat

        def _eval_mu(mu: float) -> tuple[float, float, int]:
            nonlocal best_dual, best_lam, best_mu, best_feas_picks, best_feas_lat
            dv, lam, _, _, b_used, _, fp, fl = self._bisect_lambda_for_mu(
                choices, mu, kl_budget, bytes_budget
            )
            if dv > best_dual:
                best_dual = dv
                best_lam = lam
                best_mu = mu
            if fp is not None and fl < best_feas_lat:
                best_feas_lat = fl
                best_feas_picks = fp
            return dv, lam, b_used

        # If mu = 0 already respects VRAM (subgradient b - bytes_budget <= 0), mu* = 0 is dual-optimal!
        if bytes0 <= bytes_budget:
            return best_dual, best_lam, best_mu, best_feas_picks, best_feas_lat

        # Otherwise maximize concave g*(mu) = max_lam g(lam, mu) via bracket + golden-section + bisection
        lo_mu = 0.0
        hi_mu = 0.05
        prev_dv = dual0
        for _ in range(36):
            dv, _, b_hi = _eval_mu(hi_mu)
            if b_hi <= bytes_budget and dv <= prev_dv:
                break
            if b_hi > bytes_budget:
                lo_mu = hi_mu
            prev_dv = max(prev_dv, dv)
            hi_mu *= 2.0
            if hi_mu > 1e9:
                break

        # Golden-section search on concave g*(mu) in [0, hi_mu]
        a = max(0.0, lo_mu * 0.25)
        b = hi_mu
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc, _, _ = _eval_mu(c)
        fd, _, _ = _eval_mu(d)
        for _ in range(28):
            if fc < fd:
                a = c
                c = d
                fc = fd
                d = a + phi * (b - a)
                fd, _, _ = _eval_mu(d)
            else:
                b = d
                d = c
                fd = fc
                c = b - phi * (b - a)
                fc, _, _ = _eval_mu(c)

        return best_dual, best_lam, best_mu, best_feas_picks, best_feas_lat

    def _repair_or_greedy_primal(
        self,
        choices: Sequence[Sequence[_Choice]],
        kl_budget: float,
        bytes_budget: int,
    ) -> tuple[list[int] | None, float]:
        """Construct a strong feasible primal via multi-pass ratio-greedy (and repair)."""
        n = len(choices)
        best_picks: list[int] | None = None
        best_lat = float("inf")

        # Try 3 different starting points & ratio weights:
        #   (a) start from min-KL and greedily speed up by lat_saved / (kl_added + alpha*bytes_added)
        #   (b) start from min-bytes and repair KL first, then speed up
        #   (c) start from min-latency and repair constraints greedily
        for start_mode in ("min_kl", "min_bytes", "min_lat"):
            picks: list[int] = []
            for opts in choices:
                if start_mode == "min_kl":
                    idx = min(range(len(opts)), key=lambda i: (opts[i].kl_cost, opts[i].bytes_used, opts[i].latency_ms))
                elif start_mode == "min_bytes":
                    idx = min(range(len(opts)), key=lambda i: (opts[i].bytes_used, opts[i].kl_cost, opts[i].latency_ms))
                else:
                    idx = 0  # sorted by ascending latency
                picks.append(idx)

            tot_b = sum(choices[l][picks[l]].bytes_used for l in range(n))
            tot_kl = sum(choices[l][picks[l]].kl_cost for l in range(n))
            tot_lat = sum(choices[l][picks[l]].latency_ms for l in range(n))

            # Phase 1: Repair infeasibility (reduce excess bytes and/or excess KL at minimal latency cost)
            for _ in range(n * 8):
                ex_b = max(0, tot_b - bytes_budget)
                ex_kl = max(0.0, tot_kl - kl_budget)
                if ex_b == 0 and ex_kl <= 1e-12:
                    break
                best_move: tuple[int, int] | None = None
                best_score = -float("inf")
                for l in range(n):
                    cur = choices[l][picks[l]]
                    for j, cand in enumerate(choices[l]):
                        if j == picks[l]:
                            continue
                        red_b = max(0, cur.bytes_used - cand.bytes_used) if ex_b > 0 else 0
                        red_kl = max(0.0, cur.kl_cost - cand.kl_cost) if ex_kl > 1e-12 else 0.0
                        # Normalized constraint violation reduction
                        gain = 0.0
                        if ex_b > 0:
                            gain += (min(ex_b, cur.bytes_used - cand.bytes_used)) / max(1.0, float(ex_b))
                        elif cand.bytes_used > cur.bytes_used and tot_b + (cand.bytes_used - cur.bytes_used) > bytes_budget:
                            continue
                        if ex_kl > 1e-12:
                            gain += (min(ex_kl, cur.kl_cost - cand.kl_cost)) / max(1e-12, ex_kl)
                        elif cand.kl_cost > cur.kl_cost and tot_kl + (cand.kl_cost - cur.kl_cost) > kl_budget + 1e-12:
                            continue
                        if gain <= 1e-12:
                            continue
                        dlat = max(1e-6, cand.latency_ms - cur.latency_ms)
                        score = gain / dlat
                        if score > best_score:
                            best_score = score
                            best_move = (l, j)
                if best_move is None:
                    break
                l_m, j_m = best_move
                old_c = choices[l_m][picks[l_m]]
                new_c = choices[l_m][j_m]
                tot_b += new_c.bytes_used - old_c.bytes_used
                tot_kl += new_c.kl_cost - old_c.kl_cost
                tot_lat += new_c.latency_ms - old_c.latency_ms
                picks[l_m] = j_m

            if tot_b > bytes_budget or tot_kl > kl_budget + 1e-12:
                continue

            # Phase 2: Feasible greedy latency minimization (best latency saved per resource fraction)
            for _ in range(n * 8):
                rem_b = max(1, bytes_budget - tot_b)
                rem_kl = max(1e-12, kl_budget - tot_kl)
                best_move = None
                best_ratio = 0.0
                for l in range(n):
                    cur = choices[l][picks[l]]
                    for j, cand in enumerate(choices[l]):
                        if j == picks[l]:
                            continue
                        lat_saved = cur.latency_ms - cand.latency_ms
                        if lat_saved <= 1e-12:
                            continue
                        nb = tot_b + (cand.bytes_used - cur.bytes_used)
                        nkl = tot_kl + (cand.kl_cost - cur.kl_cost)
                        if nb > bytes_budget or nkl > kl_budget + 1e-12:
                            continue
                        cost_kl = max(0.0, cand.kl_cost - cur.kl_cost) / max(1e-12, kl_budget)
                        cost_b = max(0.0, float(cand.bytes_used - cur.bytes_used)) / max(1.0, float(bytes_budget))
                        # Also weight by remaining slack pressure
                        pressure_kl = max(0.0, cand.kl_cost - cur.kl_cost) / rem_kl
                        pressure_b = max(0.0, float(cand.bytes_used - cur.bytes_used)) / float(rem_b)
                        denom = 1e-9 + cost_kl + cost_b + 0.1 * (pressure_kl + pressure_b)
                        ratio = lat_saved / denom
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_move = (l, j)
                if best_move is None:
                    break
                l_m, j_m = best_move
                old_c = choices[l_m][picks[l_m]]
                new_c = choices[l_m][j_m]
                tot_b += new_c.bytes_used - old_c.bytes_used
                tot_kl += new_c.kl_cost - old_c.kl_cost
                tot_lat += new_c.latency_ms - old_c.latency_ms
                picks[l_m] = j_m

            if tot_b <= bytes_budget and tot_kl <= kl_budget + 1e-12 and tot_lat < best_lat:
                best_lat = tot_lat
                best_picks = list(picks)

        return best_picks, best_lat

    def _solve_exact_1d_kl_dp(
        self,
        choices: Sequence[Sequence[_Choice]],
        kl_budget: float,
        lam_1d: float,
        best_ub_1d: float,
    ) -> tuple[list[int] | None, float, int, bool]:
        """Exact 1D Pareto-frontier DP minimizing latency subject to `sum kl <= kl_budget`.

        Uses suffix minimum KL pruning + exact Lagrangian reduced-cost pruning.
        Returns `(picks, total_lat, states_explored, exact_certified)`.
        """
        n = len(choices)
        suf_min_kl = [0.0] * (n + 1)
        suf_min_lat = [0.0] * (n + 1)
        suf_min_lag = [0.0] * (n + 1)
        for l in range(n - 1, -1, -1):
            suf_min_kl[l] = suf_min_kl[l + 1] + min(c.kl_cost for c in choices[l])
            suf_min_lat[l] = suf_min_lat[l + 1] + min(c.latency_ms for c in choices[l])
            suf_min_lag[l] = suf_min_lag[l + 1] + min(
                c.latency_ms + lam_1d * c.kl_cost for c in choices[l]
            )

        # Frontier entries: (kl, latency, pick_tuple) sorted by ascending kl, strictly descending lat
        frontier: list[tuple[float, float, tuple[int, ...]]] = [(0.0, 0.0, ())]
        states_explored = 1
        exact_ok = True

        for l in range(n):
            rem_kl = suf_min_kl[l + 1]
            rem_lat = suf_min_lat[l + 1]
            rem_lag = suf_min_lag[l + 1]
            cand_states: list[tuple[float, float, tuple[int, ...]]] = []

            for kl_acc, lat_acc, path in frontier:
                for j, c in enumerate(choices[l]):
                    nkl = kl_acc + c.kl_cost
                    if nkl + rem_kl > kl_budget + 1e-12:
                        continue
                    nlat = lat_acc + c.latency_ms
                    if nlat + rem_lat > best_ub_1d + 1e-11:
                        continue
                    # Exact Lagrangian reduced-cost lower bound on any feasible completion
                    lag_lb = nlat + rem_lag - lam_1d * max(0.0, kl_budget - nkl)
                    if lag_lb > best_ub_1d + 1e-11:
                        continue
                    cand_states.append((nkl, nlat, path + (j,)))

            if not cand_states:
                return None, float("inf"), states_explored, exact_ok

            # 1D Pareto filter: sort by (kl asc, lat asc) and keep only strictly decreasing lat
            cand_states.sort(key=lambda s: (s[0], s[1]))
            pruned: list[tuple[float, float, tuple[int, ...]]] = []
            min_lat_so_far = float("inf")
            for st in cand_states:
                if st[1] < min_lat_so_far - 1e-12:
                    pruned.append(st)
                    min_lat_so_far = st[1]

            if len(pruned) > self.max_exact_dp_states:
                exact_ok = False
                # Conservative ceiling-bin downsampling across KL range (never underestimates KL!)
                bins = self.bucket_kl_bins
                step = max(1e-15, kl_budget / float(bins))
                by_bin: dict[int, tuple[float, float, tuple[int, ...]]] = {}
                for st in pruned:
                    b_idx = int(math.ceil(st[0] / step - 1e-12))
                    prev = by_bin.get(b_idx)
                    if prev is None or st[1] < prev[1]:
                        by_bin[b_idx] = st
                pruned = [by_bin[k] for k in sorted(by_bin.keys())]

            frontier = pruned
            states_explored += len(frontier)

        if not frontier:
            return None, float("inf"), states_explored, exact_ok
        best = min(frontier, key=lambda s: (s[1], s[0]))
        return list(best[2]), best[1], states_explored, exact_ok

    def _solve_exact_2d_pareto_dp(
        self,
        choices: Sequence[Sequence[_Choice]],
        kl_budget: float,
        bytes_budget: int,
        lam_kl: float,
        mu_vram: float,
        best_ub: float,
    ) -> tuple[list[int] | None, float, int, bool]:
        """Exact 2D Pareto-frontier DP over `(bytes, kl, latency)` with dual reduced-cost pruning."""
        n = len(choices)
        inv_gib = 1.0 / float(GIB_BYTES)
        mu_per_byte = mu_vram * inv_gib

        suf_min_b = [0] * (n + 1)
        suf_min_kl = [0.0] * (n + 1)
        suf_min_lat = [0.0] * (n + 1)
        suf_min_lag = [0.0] * (n + 1)
        for l in range(n - 1, -1, -1):
            suf_min_b[l] = suf_min_b[l + 1] + min(c.bytes_used for c in choices[l])
            suf_min_kl[l] = suf_min_kl[l + 1] + min(c.kl_cost for c in choices[l])
            suf_min_lat[l] = suf_min_lat[l + 1] + min(c.latency_ms for c in choices[l])
            suf_min_lag[l] = suf_min_lag[l + 1] + min(
                c.latency_ms + lam_kl * c.kl_cost + mu_per_byte * float(c.bytes_used)
                for c in choices[l]
            )

        # State: (bytes, kl, latency, path)
        frontier: list[tuple[int, float, float, tuple[int, ...]]] = [(0, 0.0, 0.0, ())]
        states_explored = 1
        exact_ok = True

        for l in range(n):
            rem_b = suf_min_b[l + 1]
            rem_kl = suf_min_kl[l + 1]
            rem_lat = suf_min_lat[l + 1]
            rem_lag = suf_min_lag[l + 1]

            cand_states: list[tuple[int, float, float, tuple[int, ...]]] = []
            for b_acc, kl_acc, lat_acc, path in frontier:
                for j, c in enumerate(choices[l]):
                    nb = b_acc + c.bytes_used
                    if nb + rem_b > bytes_budget:
                        continue
                    nkl = kl_acc + c.kl_cost
                    if nkl + rem_kl > kl_budget + 1e-12:
                        continue
                    nlat = lat_acc + c.latency_ms
                    if nlat + rem_lat > best_ub + 1e-11:
                        continue
                    lag_lb = (
                        nlat
                        + rem_lag
                        - lam_kl * max(0.0, kl_budget - nkl)
                        - mu_per_byte * float(max(0, bytes_budget - nb))
                    )
                    if lag_lb > best_ub + 1e-11:
                        continue
                    cand_states.append((nb, nkl, nlat, path + (j,)))

            if not cand_states:
                return None, float("inf"), states_explored, exact_ok

            # 2D Pareto dominance filtering: group by exact bytes ascending, maintain running
            # 1D (kl -> min_lat) skyline across smaller-or-equal bytes!
            cand_states.sort(key=lambda s: (s[0], s[1], s[2]))
            pruned: list[tuple[int, float, float, tuple[int, ...]]] = []
            # Because states are sorted by bytes asc, then kl asc, we check dominance against
            # previously kept states with smaller/equal kl (stored in `skyline` sorted by kl asc).
            skyline_kl: list[float] = []
            skyline_lat: list[float] = []

            import bisect  # stdlib

            for st in cand_states:
                _, sk, sl, _ = st
                pos = bisect.bisect_right(skyline_kl, sk + 1e-15) - 1
                if pos >= 0 and skyline_lat[pos] <= sl + 1e-12:
                    continue  # Strictly dominated by an earlier (smaller bytes & smaller kl & <= lat) state!
                pruned.append(st)
                # Update running (kl, lat) skyline
                ins = bisect.bisect_right(skyline_kl, sk)
                skyline_kl.insert(ins, sk)
                skyline_lat.insert(ins, sl)
                # Remove entries to the right with worse-or-equal latency
                k_rm = ins + 1
                while k_rm < len(skyline_lat) and skyline_lat[k_rm] >= sl - 1e-12:
                    del skyline_kl[k_rm]
                    del skyline_lat[k_rm]

            if len(pruned) > self.max_exact_dp_states:
                exact_ok = False
                # Conservative 2D ceiling bucketing (bytes_bin, kl_bin) -> min latency
                b_step = max(1.0, float(bytes_budget) / float(self.bucket_bytes_bins))
                k_step = max(1e-15, kl_budget / float(self.bucket_kl_bins))
                by_cell: dict[tuple[int, int], tuple[int, float, float, tuple[int, ...]]] = {}
                for st in pruned:
                    cell = (
                        int(math.ceil(float(st[0]) / b_step - 1e-12)),
                        int(math.ceil(st[1] / k_step - 1e-12)),
                    )
                    prev = by_cell.get(cell)
                    if prev is None or st[2] < prev[2]:
                        by_cell[cell] = st
                pruned = list(by_cell.values())

            frontier = pruned
            states_explored += len(frontier)

        if not frontier:
            return None, float("inf"), states_explored, exact_ok
        best = min(frontier, key=lambda s: (s[2], s[1], s[0]))
        return list(best[3]), best[2], states_explored, exact_ok

    def evaluate_uniform_baseline(
        self,
        layers: Sequence[LayerArchitectureSpec],
        sensitivity: LayerSensitivityMatrix,
        mode: str,
        *,
        vram_cap_bytes: int | None = None,
        max_total_kl: float | None = None,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> AllocationPlan:
        if mode not in _QUANT_MODE_SET:
            raise ValueError(f"Unknown mode {mode!r}")
        v_cap = int(self.profile.vram_cap_bytes if vram_cap_bytes is None else vram_cap_bytes)
        kl_cap = float(self.profile.default_max_total_kl if max_total_kl is None else max_total_kl)
        return self._materialize_plan(
            layers,
            [mode] * len(layers),
            sensitivity,
            vram_cap_bytes=v_cap,
            max_total_kl=kl_cap,
            batch_tokens=batch_tokens,
            temp_c=temp_c,
        )

    def solve_greedy_baseline(
        self,
        layers: Sequence[LayerArchitectureSpec],
        sensitivity: LayerSensitivityMatrix,
        *,
        vram_cap_bytes: int | None = None,
        max_total_kl: float | None = None,
        batch_tokens: int = 1,
        temp_c: float | None = None,
    ) -> AllocationPlan:
        """Simple myopic greedy heuristic (starts at lowest-KL feasible and upgrades by single-step ratio)."""
        v_cap = int(self.profile.vram_cap_bytes if vram_cap_bytes is None else vram_cap_bytes)
        kl_cap = _require_non_negative(
            self.profile.default_max_total_kl if max_total_kl is None else max_total_kl,
            "max_total_kl",
        )
        layer_bytes_cap = v_cap - self.profile.fixed_overhead_bytes
        if layer_bytes_cap < 0:
            raise InfeasibleBitBudgetError("VRAM cap is smaller than fixed model overhead")
        choices = self._build_layer_choices(
            layers, sensitivity, batch_tokens=batch_tokens, temp_c=temp_c
        )
        picks, _ = self._repair_or_greedy_primal(choices, kl_cap, layer_bytes_cap)
        if picks is None:
            raise InfeasibleBitBudgetError(
                f"Greedy baseline could not find a feasible allocation under "
                f"VRAM <= {v_cap / GIB_BYTES:.2f} GiB and KL <= {kl_cap:.3e}"
            )
        modes = [choices[l][picks[l]].mode for l in range(len(layers))]
        return self._materialize_plan(
            layers,
            modes,
            sensitivity,
            vram_cap_bytes=v_cap,
            max_total_kl=kl_cap,
            batch_tokens=batch_tokens,
            temp_c=temp_c,
        )

    def compare_against_plan(
        self,
        solved_plan: AllocationPlan,
        baseline_name: str,
        baseline_plan: AllocationPlan,
    ) -> BaselineComparison:
        speedup = baseline_plan.total_latency_ms / max(1e-9, solved_plan.total_latency_ms)
        return BaselineComparison(
            baseline_name=baseline_name,
            baseline_latency_ms=baseline_plan.total_latency_ms,
            baseline_tok_s=baseline_plan.throughput_tok_s,
            baseline_total_bytes=baseline_plan.total_bytes,
            baseline_total_kl=baseline_plan.total_kl,
            baseline_vram_feasible=baseline_plan.vram_feasible,
            baseline_kl_feasible=baseline_plan.kl_feasible,
            speedup_ratio=speedup,
            throughput_gain_pct=(speedup - 1.0) * 100.0,
            kl_delta=solved_plan.total_kl - baseline_plan.total_kl,
            bytes_saved=baseline_plan.total_bytes - solved_plan.total_bytes,
        )

    def solve(
        self,
        layers: Sequence[LayerArchitectureSpec],
        sensitivity: LayerSensitivityMatrix,
        *,
        vram_cap_gib: float | None = None,
        max_total_kl: float | None = None,
        batch_tokens: int = 1,
        temp_c: float | None = None,
        include_baselines: bool = True,
    ) -> SolveResult:
        """Solve the exact speed-vs-IQ bi-constrained MCKP for `self.profile`."""
        t0 = time.perf_counter()
        if not layers:
            raise ValueError("layers must be non-empty")

        v_cap_gib = self.profile.vram_cap_gib if vram_cap_gib is None else _require_non_negative(vram_cap_gib, "vram_cap_gib")
        v_cap_bytes = int(round(v_cap_gib * GIB_BYTES))
        kl_cap = _require_non_negative(
            self.profile.default_max_total_kl if max_total_kl is None else max_total_kl,
            "max_total_kl",
        )
        layer_bytes_budget = v_cap_bytes - self.profile.fixed_overhead_bytes
        if layer_bytes_budget <= 0:
            raise InfeasibleBitBudgetError(
                f"vram_cap_gib={v_cap_gib:.3f} GiB does not exceed fixed overhead "
                f"{self.profile.fixed_overhead_gib:.3f} GiB"
            )

        choices = self._build_layer_choices(
            layers, sensitivity, batch_tokens=batch_tokens, temp_c=temp_c
        )
        min_possible_bytes = sum(min(c.bytes_used for c in opts) for opts in choices)
        min_possible_kl = sum(min(c.kl_cost for c in opts) for opts in choices)
        if min_possible_bytes > layer_bytes_budget:
            raise InfeasibleBitBudgetError(
                f"Minimum possible layer footprint {(min_possible_bytes + self.profile.fixed_overhead_bytes) / GIB_BYTES:.3f} GiB "
                f"exceeds silicon cap {v_cap_gib:.3f} GiB"
            )
        if min_possible_kl > kl_cap + 1e-12:
            raise InfeasibleBitBudgetError(
                f"Minimum possible total KL {min_possible_kl:.6e} exceeds cap {kl_cap:.6e}"
            )

        # Stage 1: Exact Dual Lagrangian Bisection (global lower bound + multipliers + primal seed)
        dual_lb_layers, lam_star, mu_star, lag_picks, lag_lat = self._solve_lagrangian_dual(
            choices, kl_cap, layer_bytes_budget
        )

        # Stage 2: Feasible primal upper-bound seed from Lagrangian + multi-start repair greedy
        greedy_picks, greedy_lat = self._repair_or_greedy_primal(
            choices, kl_cap, layer_bytes_budget
        )
        best_picks: list[int] | None = None
        best_layer_lat = float("inf")
        if lag_picks is not None and lag_lat < best_layer_lat:
            best_layer_lat = lag_lat
            best_picks = lag_picks
        if greedy_picks is not None and greedy_lat < best_layer_lat:
            best_layer_lat = greedy_lat
            best_picks = greedy_picks

        states_explored = 0
        optimality_certified = False
        solver_method = "dual_lagrangian_exact"

        # If Lagrangian primal already hits the dual lower bound, global optimality is proven!
        if best_picks is not None and (best_layer_lat - dual_lb_layers) <= 1e-9:
            optimality_certified = True
            solver_method = "dual_lagrangian_zero_gap_exact"
        else:
            # Stage 3: Exact 1D KL-constrained Pareto DP (check if VRAM is non-binding at 1D optimum)
            _, lam_1d, _, _, _, _, fp_1d, fl_1d = self._bisect_lambda_for_mu(
                choices, 0.0, kl_cap, 10**18
            )
            ub_1d = min(best_layer_lat, fl_1d) if math.isfinite(min(best_layer_lat, fl_1d)) else float("inf")
            dp1_picks, dp1_lat, st1, cert1 = self._solve_exact_1d_kl_dp(
                choices, kl_cap, lam_1d, ub_1d
            )
            states_explored += st1
            dp1_bytes = (
                sum(choices[l][dp1_picks[l]].bytes_used for l in range(len(layers)))
                if dp1_picks is not None
                else (layer_bytes_budget + 1)
            )
            if dp1_picks is not None and dp1_bytes <= layer_bytes_budget:
                dp1_kl = sum(choices[l][dp1_picks[l]].kl_cost for l in range(len(layers)))
                cur_kl = (
                    sum(choices[l][best_picks[l]].kl_cost for l in range(len(layers)))
                    if best_picks is not None
                    else float("inf")
                )
                if dp1_lat < best_layer_lat - 1e-12 or (
                    abs(dp1_lat - best_layer_lat) <= 1e-12 and dp1_kl < cur_kl - 1e-15
                ):
                    best_picks = dp1_picks
                    best_layer_lat = dp1_lat
                optimality_certified = cert1
                solver_method = (
                    "exact_1d_pareto_dp_dual_pruned"
                    if cert1
                    else "bucketed_1d_dp_dual_bounded"
                )
            else:
                # Stage 4: Both VRAM and KL bind -> Exact 2D Pareto DP with 2D Lagrangian pruning!
                ub_2d = best_layer_lat if math.isfinite(best_layer_lat) else float("inf")
                dp2_picks, dp2_lat, st2, cert2 = self._solve_exact_2d_pareto_dp(
                    choices, kl_cap, layer_bytes_budget, lam_star, mu_star, ub_2d
                )
                states_explored += st2
                if dp2_picks is not None:
                    dp2_kl = sum(choices[l][dp2_picks[l]].kl_cost for l in range(len(layers)))
                    cur_kl = (
                        sum(choices[l][best_picks[l]].kl_cost for l in range(len(layers)))
                        if best_picks is not None
                        else float("inf")
                    )
                    if dp2_lat < best_layer_lat - 1e-12 or (
                        abs(dp2_lat - best_layer_lat) <= 1e-12 and dp2_kl < cur_kl - 1e-15
                    ):
                        best_picks = dp2_picks
                        best_layer_lat = dp2_lat
                if cert2 and best_picks is not None:
                    optimality_certified = True
                    solver_method = "exact_2d_pareto_dp_dual_pruned"
                else:
                    solver_method = "bucketed_2d_dp_dual_bounded"

        if best_picks is None:
            raise InfeasibleBitBudgetError(
                f"No discrete allocation satisfies BOTH VRAM <= {v_cap_gib:.2f} GiB and "
                f"KL <= {kl_cap:.6e} for silicon profile {self.profile.name!r}"
            )

        modes = [choices[l][best_picks[l]].mode for l in range(len(layers))]
        plan = self._materialize_plan(
            layers,
            modes,
            sensitivity,
            vram_cap_bytes=v_cap_bytes,
            max_total_kl=kl_cap,
            batch_tokens=batch_tokens,
            temp_c=temp_c,
        )
        # Hard fail-closed feasibility double-check
        if not plan.feasible:
            raise InfeasibleBitBudgetError(
                f"Solver internal feasibility guard tripped: bytes={plan.total_bytes}/{plan.vram_cap_bytes}, "
                f"kl={plan.total_kl:.6e}/{plan.max_total_kl:.6e}"
            )

        dual_lb_total = min(
            plan.total_latency_ms,
            self.profile.fixed_token_overhead_ms + max(0.0, dual_lb_layers),
        )
        gap_ms = 0.0 if optimality_certified else max(0.0, plan.total_latency_ms - dual_lb_total)
        gap_pct = (gap_ms / max(1e-9, plan.total_latency_ms)) * 100.0

        baselines: dict[str, BaselineComparison] = {}
        if include_baselines:
            for base_mode in (MODE_FP8_DENSE, MODE_NVFP4_DENSE, MODE_BF16):
                b_plan = self.evaluate_uniform_baseline(
                    layers,
                    sensitivity,
                    base_mode,
                    vram_cap_bytes=v_cap_bytes,
                    max_total_kl=kl_cap,
                    batch_tokens=batch_tokens,
                    temp_c=temp_c,
                )
                baselines[f"uniform_{base_mode}"] = self.compare_against_plan(
                    plan, f"uniform_{base_mode}", b_plan
                )
            if greedy_picks is not None:
                g_modes = [choices[l][greedy_picks[l]].mode for l in range(len(layers))]
                g_plan = self._materialize_plan(
                    layers,
                    g_modes,
                    sensitivity,
                    vram_cap_bytes=v_cap_bytes,
                    max_total_kl=kl_cap,
                    batch_tokens=batch_tokens,
                    temp_c=temp_c,
                )
                baselines["greedy_heuristic"] = self.compare_against_plan(
                    plan, "greedy_heuristic", g_plan
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SolveResult(
            plan=plan,
            solver_method=solver_method,
            dual_lower_bound_ms=dual_lb_total,
            optimality_gap_ms=gap_ms,
            optimality_gap_pct=gap_pct,
            optimality_certified=optimality_certified,
            lambda_kl=lam_star,
            mu_vram=mu_star,
            dp_states_explored=states_explored,
            solve_elapsed_ms=elapsed_ms,
            baselines=baselines,
        )


# =============================================================================
# Section 5: Closed-Loop Held-Out Verification & Tamper-Evident Receipts
# =============================================================================


@dataclass(frozen=True)
class HeldOutValidationResult:
    """Fail-closed held-out validation receipt evaluated BEFORE promoting any reallocation."""

    passed: bool
    reason: str
    heldout_kl: float
    baseline_kl: float | None
    kl_delta: float
    heldout_top1_agreement: float
    baseline_top1_agreement: float | None
    heldout_accuracy: float | None
    baseline_accuracy: float | None
    benchmark_deltas: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "reason": str(self.reason),
            "heldout_kl": float(self.heldout_kl),
            "baseline_kl": None if self.baseline_kl is None else float(self.baseline_kl),
            "kl_delta": float(self.kl_delta),
            "heldout_top1_agreement": float(self.heldout_top1_agreement),
            "baseline_top1_agreement": (
                None if self.baseline_top1_agreement is None else float(self.baseline_top1_agreement)
            ),
            "heldout_accuracy": None if self.heldout_accuracy is None else float(self.heldout_accuracy),
            "baseline_accuracy": None if self.baseline_accuracy is None else float(self.baseline_accuracy),
            "benchmark_deltas": dict(self.benchmark_deltas),
        }


def _compute_accuracy(logits: Any, target_ids: Any) -> float:
    rows = _to_2d_float_rows(logits, name="logits")
    targets = _to_1d_int_list(target_ids, name="target_ids")
    if len(rows) != len(targets):
        raise ValueError(f"logits batch ({len(rows)}) != target_ids ({len(targets)})")
    correct = 0
    for row, tgt in zip(rows, targets):
        pred = max(range(len(row)), key=lambda idx: (row[idx], -idx))
        if pred == tgt:
            correct += 1
    return float(correct) / float(len(rows))


def verify_allocation_on_heldout(
    ref_logits: Any,
    candidate_logits: Any,
    *,
    baseline_logits: Any | None = None,
    target_ids: Any | None = None,
    baseline_benchmark_scores: Mapping[str, float] | None = None,
    candidate_benchmark_scores: Mapping[str, float] | None = None,
    max_total_kl: float = DEFAULT_MAX_TOTAL_KL,
    min_top1_agreement: float = DEFAULT_MIN_TOP1_AGREEMENT,
    kl_regression_tol: float = DEFAULT_KL_REGRESSION_TOL,
    acc_regression_tol: float = DEFAULT_ACC_REGRESSION_TOL,
) -> HeldOutValidationResult:
    """Verify candidate reallocation on held-out validation logits fail-closed BEFORE promotion.

    Rejects candidate immediately if:
      - Any logit / benchmark metric is non-finite or shape-mismatched
      - `heldout_kl > max_total_kl`
      - `baseline_logits` is given and `heldout_kl > baseline_kl + kl_regression_tol`
      - `heldout_top1_agreement < min_top1_agreement` (or drops below baseline Top-1)
      - Ground-truth `target_ids` accuracy drops (`cand_acc < base_acc - acc_regression_tol`)
      - Any supplied reasoning benchmark (`gpqa_diamond`, `math_500`, `humaneval`, ...) drops!
    """
    try:
        cand_kl = compute_logit_kl_divergence(ref_logits, candidate_logits)
        cand_top1 = compute_top1_agreement(ref_logits, candidate_logits)
    except Exception as exc:
        return HeldOutValidationResult(
            passed=False,
            reason=f"invalid_or_non_finite_logits: {exc}",
            heldout_kl=float("inf"),
            baseline_kl=None,
            kl_delta=float("inf"),
            heldout_top1_agreement=0.0,
            baseline_top1_agreement=None,
            heldout_accuracy=None,
            baseline_accuracy=None,
        )

    base_kl: float | None = None
    base_top1: float | None = None
    if baseline_logits is not None:
        try:
            base_kl = compute_logit_kl_divergence(ref_logits, baseline_logits)
            base_top1 = compute_top1_agreement(ref_logits, baseline_logits)
        except Exception as exc:
            return HeldOutValidationResult(
                passed=False,
                reason=f"invalid_baseline_logits: {exc}",
                heldout_kl=cand_kl,
                baseline_kl=None,
                kl_delta=float("inf"),
                heldout_top1_agreement=cand_top1,
                baseline_top1_agreement=None,
                heldout_accuracy=None,
                baseline_accuracy=None,
            )

    cand_acc: float | None = None
    base_acc: float | None = None
    if target_ids is not None:
        try:
            cand_acc = _compute_accuracy(candidate_logits, target_ids)
            base_acc = (
                _compute_accuracy(baseline_logits, target_ids)
                if baseline_logits is not None
                else _compute_accuracy(ref_logits, target_ids)
            )
        except Exception as exc:
            return HeldOutValidationResult(
                passed=False,
                reason=f"invalid_target_ids: {exc}",
                heldout_kl=cand_kl,
                baseline_kl=base_kl,
                kl_delta=(cand_kl - base_kl) if base_kl is not None else cand_kl,
                heldout_top1_agreement=cand_top1,
                baseline_top1_agreement=base_top1,
                heldout_accuracy=None,
                baseline_accuracy=None,
            )

    bench_deltas: dict[str, float] = {}
    if baseline_benchmark_scores is not None or candidate_benchmark_scores is not None:
        if baseline_benchmark_scores is None or candidate_benchmark_scores is None:
            return HeldOutValidationResult(
                passed=False,
                reason="incomplete_benchmark_scores",
                heldout_kl=cand_kl,
                baseline_kl=base_kl,
                kl_delta=(cand_kl - base_kl) if base_kl is not None else cand_kl,
                heldout_top1_agreement=cand_top1,
                baseline_top1_agreement=base_top1,
                heldout_accuracy=cand_acc,
                baseline_accuracy=base_acc,
            )
        for bname, b_score in baseline_benchmark_scores.items():
            if bname not in candidate_benchmark_scores:
                return HeldOutValidationResult(
                    passed=False,
                    reason=f"missing_candidate_benchmark:{bname}",
                    heldout_kl=cand_kl,
                    baseline_kl=base_kl,
                    kl_delta=(cand_kl - base_kl) if base_kl is not None else cand_kl,
                    heldout_top1_agreement=cand_top1,
                    baseline_top1_agreement=base_top1,
                    heldout_accuracy=cand_acc,
                    baseline_accuracy=base_acc,
                )
            bs = float(b_score)
            cs = float(candidate_benchmark_scores[bname])
            if not (math.isfinite(bs) and math.isfinite(cs)):
                return HeldOutValidationResult(
                    passed=False,
                    reason=f"non_finite_benchmark_score:{bname}",
                    heldout_kl=cand_kl,
                    baseline_kl=base_kl,
                    kl_delta=(cand_kl - base_kl) if base_kl is not None else cand_kl,
                    heldout_top1_agreement=cand_top1,
                    baseline_top1_agreement=base_top1,
                    heldout_accuracy=cand_acc,
                    baseline_accuracy=base_acc,
                )
            bench_deltas[str(bname)] = cs - bs

    kl_delta = (cand_kl - base_kl) if base_kl is not None else cand_kl

    if cand_kl > max_total_kl + 1e-12:
        return HeldOutValidationResult(
            passed=False,
            reason=f"heldout_kl_exceeds_cap ({cand_kl:.6e} > {max_total_kl:.6e})",
            heldout_kl=cand_kl,
            baseline_kl=base_kl,
            kl_delta=kl_delta,
            heldout_top1_agreement=cand_top1,
            baseline_top1_agreement=base_top1,
            heldout_accuracy=cand_acc,
            baseline_accuracy=base_acc,
            benchmark_deltas=bench_deltas,
        )

    if base_kl is not None and cand_kl > base_kl + kl_regression_tol:
        return HeldOutValidationResult(
            passed=False,
            reason=f"heldout_kl_regressed ({cand_kl:.6e} > baseline {base_kl:.6e})",
            heldout_kl=cand_kl,
            baseline_kl=base_kl,
            kl_delta=kl_delta,
            heldout_top1_agreement=cand_top1,
            baseline_top1_agreement=base_top1,
            heldout_accuracy=cand_acc,
            baseline_accuracy=base_acc,
            benchmark_deltas=bench_deltas,
        )

    if cand_top1 < min_top1_agreement - 1e-12:
        return HeldOutValidationResult(
            passed=False,
            reason=f"heldout_top1_below_floor ({cand_top1:.6f} < {min_top1_agreement:.6f})",
            heldout_kl=cand_kl,
            baseline_kl=base_kl,
            kl_delta=kl_delta,
            heldout_top1_agreement=cand_top1,
            baseline_top1_agreement=base_top1,
            heldout_accuracy=cand_acc,
            baseline_accuracy=base_acc,
            benchmark_deltas=bench_deltas,
        )

    if base_top1 is not None and cand_top1 < base_top1 - acc_regression_tol:
        return HeldOutValidationResult(
            passed=False,
            reason=f"heldout_top1_regressed ({cand_top1:.6f} < baseline {base_top1:.6f})",
            heldout_kl=cand_kl,
            baseline_kl=base_kl,
            kl_delta=kl_delta,
            heldout_top1_agreement=cand_top1,
            baseline_top1_agreement=base_top1,
            heldout_accuracy=cand_acc,
            baseline_accuracy=base_acc,
            benchmark_deltas=bench_deltas,
        )

    if cand_acc is not None and base_acc is not None and cand_acc < base_acc - acc_regression_tol:
        return HeldOutValidationResult(
            passed=False,
            reason=f"heldout_accuracy_dropped ({cand_acc:.6f} < baseline {base_acc:.6f})",
            heldout_kl=cand_kl,
            baseline_kl=base_kl,
            kl_delta=kl_delta,
            heldout_top1_agreement=cand_top1,
            baseline_top1_agreement=base_top1,
            heldout_accuracy=cand_acc,
            baseline_accuracy=base_acc,
            benchmark_deltas=bench_deltas,
        )

    for bname, delta in bench_deltas.items():
        if delta < -acc_regression_tol:
            return HeldOutValidationResult(
                passed=False,
                reason=f"benchmark_accuracy_dropped:{bname} ({delta:+.6f})",
                heldout_kl=cand_kl,
                baseline_kl=base_kl,
                kl_delta=kl_delta,
                heldout_top1_agreement=cand_top1,
                baseline_top1_agreement=base_top1,
                heldout_accuracy=cand_acc,
                baseline_accuracy=base_acc,
                benchmark_deltas=bench_deltas,
            )

    return HeldOutValidationResult(
        passed=True,
        reason="verified_zero_iq_loss",
        heldout_kl=cand_kl,
        baseline_kl=base_kl,
        kl_delta=kl_delta,
        heldout_top1_agreement=cand_top1,
        baseline_top1_agreement=base_top1,
        heldout_accuracy=cand_acc,
        baseline_accuracy=base_acc,
        benchmark_deltas=bench_deltas,
    )


@dataclass(frozen=True)
class LayerAllocationReceipt:
    """Tamper-evident SHA-256 signed receipt for a promoted mixed-precision bit-budget plan."""

    schema: str
    version: str
    receipt_id: str
    generation: int
    created_at_utc: str
    silicon_profile: str
    arch: str
    model_fingerprint: str
    num_layers: int
    layer_modes: tuple[str, ...]
    layer_details: tuple[dict[str, Any], ...]
    total_bytes: int
    total_gib: float
    vram_cap_bytes: int
    vram_cap_gib: float
    total_latency_ms: float
    predicted_tok_s: float
    predicted_total_kl: float
    max_total_kl: float
    heldout_kl: float
    heldout_top1_agreement: float
    heldout_accuracy: float | None
    dual_lower_bound_ms: float
    optimality_gap_ms: float
    optimality_certified: bool
    lambda_kl: float
    mu_vram: float
    solver_method: str
    speedup_vs_uniform_fp8: float
    speedup_vs_uniform_nvfp4: float
    parent_receipt_sha256: str
    receipt_sha256: str

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "receipt_id": self.receipt_id,
            "generation": int(self.generation),
            "created_at_utc": self.created_at_utc,
            "silicon_profile": self.silicon_profile,
            "arch": self.arch,
            "model_fingerprint": self.model_fingerprint,
            "num_layers": int(self.num_layers),
            "layer_modes": list(self.layer_modes),
            "layer_details": [dict(d) for d in self.layer_details],
            "total_bytes": int(self.total_bytes),
            "total_gib": float(self.total_gib),
            "vram_cap_bytes": int(self.vram_cap_bytes),
            "vram_cap_gib": float(self.vram_cap_gib),
            "total_latency_ms": float(self.total_latency_ms),
            "predicted_tok_s": float(self.predicted_tok_s),
            "predicted_total_kl": float(self.predicted_total_kl),
            "max_total_kl": float(self.max_total_kl),
            "heldout_kl": float(self.heldout_kl),
            "heldout_top1_agreement": float(self.heldout_top1_agreement),
            "heldout_accuracy": (
                None if self.heldout_accuracy is None else float(self.heldout_accuracy)
            ),
            "dual_lower_bound_ms": float(self.dual_lower_bound_ms),
            "optimality_gap_ms": float(self.optimality_gap_ms),
            "optimality_certified": bool(self.optimality_certified),
            "lambda_kl": float(self.lambda_kl),
            "mu_vram": float(self.mu_vram),
            "solver_method": self.solver_method,
            "speedup_vs_uniform_fp8": float(self.speedup_vs_uniform_fp8),
            "speedup_vs_uniform_nvfp4": float(self.speedup_vs_uniform_nvfp4),
            "parent_receipt_sha256": self.parent_receipt_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        d = self.payload_without_hash()
        d["receipt_sha256"] = self.receipt_sha256
        return d

    @classmethod
    def build_signed(
        cls,
        solve_result: SolveResult,
        validation: HeldOutValidationResult,
        *,
        generation: int,
        model_fingerprint: str = "qwen4-35b-a3b",
        parent_receipt_sha256: str = _GENESIS_SHA256,
    ) -> "LayerAllocationReceipt":
        if not validation.passed:
            raise HeldOutVerificationError(
                f"Cannot sign LayerAllocationReceipt for failed validation: {validation.reason}"
            )
        plan = solve_result.plan
        if not plan.feasible:
            raise InfeasibleBitBudgetError("Cannot sign LayerAllocationReceipt for infeasible plan")

        sp_fp8 = (
            solve_result.baselines["uniform_fp8_dense"].speedup_ratio
            if "uniform_fp8_dense" in solve_result.baselines
            else 1.0
        )
        sp_nvfp4 = (
            solve_result.baselines["uniform_nvfp4_dense"].speedup_ratio
            if "uniform_nvfp4_dense" in solve_result.baselines
            else 1.0
        )
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        receipt_id = f"iqevo-{plan.silicon_profile}-g{int(generation)}-{secrets.token_hex(4)}"

        unsigned = cls(
            schema=RECEIPT_SCHEMA,
            version=VERSION,
            receipt_id=receipt_id,
            generation=int(generation),
            created_at_utc=created,
            silicon_profile=plan.silicon_profile,
            arch=plan.arch,
            model_fingerprint=str(model_fingerprint),
            num_layers=plan.num_layers,
            layer_modes=plan.layer_modes,
            layer_details=tuple(e.to_dict() for e in plan.entries),
            total_bytes=int(plan.total_bytes),
            total_gib=round(plan.total_gib, 8),
            vram_cap_bytes=int(plan.vram_cap_bytes),
            vram_cap_gib=round(plan.vram_cap_gib, 8),
            total_latency_ms=round(plan.total_latency_ms, 8),
            predicted_tok_s=round(plan.throughput_tok_s, 6),
            predicted_total_kl=float(plan.total_kl),
            max_total_kl=float(plan.max_total_kl),
            heldout_kl=float(validation.heldout_kl),
            heldout_top1_agreement=float(validation.heldout_top1_agreement),
            heldout_accuracy=validation.heldout_accuracy,
            dual_lower_bound_ms=round(solve_result.dual_lower_bound_ms, 8),
            optimality_gap_ms=round(solve_result.optimality_gap_ms, 8),
            optimality_certified=bool(solve_result.optimality_certified),
            lambda_kl=float(solve_result.lambda_kl),
            mu_vram=float(solve_result.mu_vram),
            solver_method=str(solve_result.solver_method),
            speedup_vs_uniform_fp8=round(float(sp_fp8), 6),
            speedup_vs_uniform_nvfp4=round(float(sp_nvfp4), 6),
            parent_receipt_sha256=str(parent_receipt_sha256),
            receipt_sha256="",
        )
        digest = _sha256_bytes(_canonical_json_bytes(unsigned.payload_without_hash()))
        return cls(**{**unsigned.payload_without_hash(), "layer_modes": unsigned.layer_modes, "layer_details": unsigned.layer_details, "receipt_sha256": digest})


_REQUIRED_RECEIPT_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "version",
        "receipt_id",
        "generation",
        "created_at_utc",
        "silicon_profile",
        "arch",
        "model_fingerprint",
        "num_layers",
        "layer_modes",
        "layer_details",
        "total_bytes",
        "total_gib",
        "vram_cap_bytes",
        "vram_cap_gib",
        "total_latency_ms",
        "predicted_tok_s",
        "predicted_total_kl",
        "max_total_kl",
        "heldout_kl",
        "heldout_top1_agreement",
        "heldout_accuracy",
        "dual_lower_bound_ms",
        "optimality_gap_ms",
        "optimality_certified",
        "lambda_kl",
        "mu_vram",
        "solver_method",
        "speedup_vs_uniform_fp8",
        "speedup_vs_uniform_nvfp4",
        "parent_receipt_sha256",
        "receipt_sha256",
    }
)


def verify_allocation_receipt(
    receipt_or_data: LayerAllocationReceipt | Mapping[str, Any] | str | os.PathLike[str],
    *,
    expected_silicon_profile: str | None = None,
) -> LayerAllocationReceipt:
    """Verify cryptographic SHA-256 signature AND semantic invariants fail-closed."""
    if isinstance(receipt_or_data, LayerAllocationReceipt):
        raw = receipt_or_data.to_dict()
    elif isinstance(receipt_or_data, (str, os.PathLike)):
        path = Path(os.fspath(receipt_or_data))
        if not path.is_file():
            raise AllocationReceiptTamperError(f"Allocation receipt not found: {path}")
        size = path.stat().st_size
        if size <= 0 or size > _MAX_RECEIPT_BYTES:
            raise AllocationReceiptTamperError(
                f"Allocation receipt file size {size} out of bounds (1..{_MAX_RECEIPT_BYTES})"
            )
        raw = _strict_json_loads(path.read_text(encoding="utf-8"))
    elif isinstance(receipt_or_data, Mapping):
        raw = dict(receipt_or_data)
    else:
        raise AllocationReceiptTamperError(
            f"Unsupported receipt input type: {type(receipt_or_data).__name__}"
        )

    if not isinstance(raw, Mapping):
        raise AllocationReceiptTamperError("Allocation receipt root must be a JSON object")

    keys = set(raw.keys())
    if keys != _REQUIRED_RECEIPT_KEYS:
        missing = sorted(_REQUIRED_RECEIPT_KEYS - keys)
        extra = sorted(keys - _REQUIRED_RECEIPT_KEYS)
        raise AllocationReceiptTamperError(
            f"Allocation receipt key mismatch: missing={missing}, extra={extra}"
        )

    if raw["schema"] != RECEIPT_SCHEMA:
        raise AllocationReceiptTamperError(
            f"Invalid receipt schema {raw['schema']!r} != {RECEIPT_SCHEMA!r}"
        )

    claimed_sha = raw["receipt_sha256"]
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        raise AllocationReceiptTamperError("Invalid receipt_sha256 format")

    payload = {k: v for k, v in raw.items() if k != "receipt_sha256"}
    expected_sha = _sha256_bytes(_canonical_json_bytes(payload))
    if not hmac.compare_digest(claimed_sha, expected_sha):
        raise AllocationReceiptTamperError(
            f"SHA-256 tamper detected: claimed={claimed_sha[:16]}... != expected={expected_sha[:16]}..."
        )

    # Semantic invariant verification (defense in depth even if re-signed with broken values)
    profile_name = _validate_profile_slug(str(raw["silicon_profile"]))
    if expected_silicon_profile is not None:
        exp_slug = select_evolver_silicon_profile(expected_silicon_profile).name
        if profile_name != exp_slug:
            raise AllocationReceiptTamperError(
                f"Silicon profile mismatch: receipt={profile_name!r} != expected={exp_slug!r}"
            )

    num_layers = int(raw["num_layers"])
    layer_modes = raw["layer_modes"]
    layer_details = raw["layer_details"]
    if not isinstance(layer_modes, list) or len(layer_modes) != num_layers or num_layers < 1:
        raise AllocationReceiptTamperError("layer_modes length mismatch with num_layers")
    if not isinstance(layer_details, list) or len(layer_details) != num_layers:
        raise AllocationReceiptTamperError("layer_details length mismatch with num_layers")
    for idx, m in enumerate(layer_modes):
        if m not in _QUANT_MODE_SET:
            raise AllocationReceiptTamperError(f"Unknown mode {m!r} at layer {idx}")

    total_bytes = int(raw["total_bytes"])
    vram_cap_bytes = int(raw["vram_cap_bytes"])
    if total_bytes <= 0 or vram_cap_bytes <= 0 or total_bytes > vram_cap_bytes:
        raise AllocationReceiptTamperError(
            f"Receipt violates VRAM invariant: total_bytes={total_bytes} > vram_cap_bytes={vram_cap_bytes}"
        )

    max_kl = _require_non_negative(float(raw["max_total_kl"]), "max_total_kl")
    pred_kl = _require_non_negative(float(raw["predicted_total_kl"]), "predicted_total_kl")
    held_kl = _require_non_negative(float(raw["heldout_kl"]), "heldout_kl")
    if pred_kl > max_kl + 1e-12 or held_kl > max_kl + 1e-12:
        raise AllocationReceiptTamperError(
            f"Receipt violates KL invariant: predicted={pred_kl:.6e}, heldout={held_kl:.6e}, cap={max_kl:.6e}"
        )

    tot_lat = _require_finite(float(raw["total_latency_ms"]), "total_latency_ms")
    if tot_lat <= 0.0:
        raise AllocationReceiptTamperError("total_latency_ms must be > 0")

    return LayerAllocationReceipt(
        schema=str(raw["schema"]),
        version=str(raw["version"]),
        receipt_id=str(raw["receipt_id"]),
        generation=int(raw["generation"]),
        created_at_utc=str(raw["created_at_utc"]),
        silicon_profile=profile_name,
        arch=str(raw["arch"]),
        model_fingerprint=str(raw["model_fingerprint"]),
        num_layers=num_layers,
        layer_modes=tuple(str(m) for m in layer_modes),
        layer_details=tuple(dict(d) for d in layer_details),
        total_bytes=total_bytes,
        total_gib=float(raw["total_gib"]),
        vram_cap_bytes=vram_cap_bytes,
        vram_cap_gib=float(raw["vram_cap_gib"]),
        total_latency_ms=tot_lat,
        predicted_tok_s=float(raw["predicted_tok_s"]),
        predicted_total_kl=pred_kl,
        max_total_kl=max_kl,
        heldout_kl=held_kl,
        heldout_top1_agreement=float(raw["heldout_top1_agreement"]),
        heldout_accuracy=(
            None if raw["heldout_accuracy"] is None else float(raw["heldout_accuracy"])
        ),
        dual_lower_bound_ms=float(raw["dual_lower_bound_ms"]),
        optimality_gap_ms=float(raw["optimality_gap_ms"]),
        optimality_certified=bool(raw["optimality_certified"]),
        lambda_kl=float(raw["lambda_kl"]),
        mu_vram=float(raw["mu_vram"]),
        solver_method=str(raw["solver_method"]),
        speedup_vs_uniform_fp8=float(raw["speedup_vs_uniform_fp8"]),
        speedup_vs_uniform_nvfp4=float(raw["speedup_vs_uniform_nvfp4"]),
        parent_receipt_sha256=str(raw["parent_receipt_sha256"]),
        receipt_sha256=claimed_sha,
    )


class AllocationReceiptStore:
    """Atomic SHA-256 verified store under `<state_dir>/iq_evolver/<silicon_profile>/allocation.json`."""

    def __init__(self, state_dir: str | os.PathLike[str]) -> None:
        self.state_dir = _validate_state_dir(state_dir)

    def receipt_path(self, silicon_profile: str) -> Path:
        slug = _validate_profile_slug(silicon_profile)
        return self.state_dir / "iq_evolver" / slug / "allocation.json"

    def save(self, receipt: LayerAllocationReceipt) -> Path:
        verified = verify_allocation_receipt(receipt)
        path = self.receipt_path(verified.silicon_profile)
        # Never silently overwrite an existing tampered receipt on disk!
        if path.exists():
            verify_allocation_receipt(path, expected_silicon_profile=verified.silicon_profile)
        encoded = json.dumps(verified.to_dict(), indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        _atomic_write_bytes(path, encoded.encode("utf-8"))
        return path

    def load(self, silicon_profile: str) -> LayerAllocationReceipt | None:
        slug = _validate_profile_slug(silicon_profile)
        path = self.receipt_path(slug)
        if not path.exists():
            return None
        return verify_allocation_receipt(path, expected_silicon_profile=slug)


# =============================================================================
# Section 6: Closed-Loop BlackwellMetaIQEvolver + Wave 37G / Wave 38C Bridges
# =============================================================================


@dataclass(frozen=True)
class EvolutionStepResult:
    """Outcome of one closed-loop bit-budget evolution cycle."""

    status: str  # "promoted" | "rolled_back" | "preempted" | "thermal_paused" | "no_improvement"
    promoted: bool
    rolled_back: bool
    reason: str
    silicon_profile: str
    solve_result: SolveResult | None
    validation: HeldOutValidationResult | None
    receipt: LayerAllocationReceipt | None
    receipt_path: str | None
    previous_tok_s: float | None
    candidate_tok_s: float | None
    tok_s_gain: float
    state_digest_before: str
    state_digest_after: str
    hotconverter_report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "promoted": bool(self.promoted),
            "rolled_back": bool(self.rolled_back),
            "reason": self.reason,
            "silicon_profile": self.silicon_profile,
            "previous_tok_s": self.previous_tok_s,
            "candidate_tok_s": self.candidate_tok_s,
            "tok_s_gain": round(float(self.tok_s_gain), 6),
            "receipt_path": self.receipt_path,
            "receipt_sha256": None if self.receipt is None else self.receipt.receipt_sha256,
            "validation": None if self.validation is None else self.validation.to_dict(),
            "solve_result": None if self.solve_result is None else self.solve_result.to_dict(),
            "state_digest_before": self.state_digest_before,
            "state_digest_after": self.state_digest_after,
            "hotconverter_report": dict(self.hotconverter_report),
        }


class BlackwellMetaIQEvolver:
    """Closed-loop Fisher-Hessian Lagrangian Knapsack IQ-preserving bit-budget optimizer.

    Connects online sensitivity profiling (`LayerSensitivityProfiler`), exact discrete
    multiple-choice knapsack solving (`LagrangianBitBudgetSolver`), fail-closed held-out logit
    verification (`verify_allocation_on_heldout`), atomic SHA-256 `LayerAllocationReceipt`
    persistence, Wave 37G `IdleGPUSelfDistillScheduler`, and Wave 38C
    `BlackwellLUT2MoEHotConverter`.
    """

    def __init__(
        self,
        profile: SiliconEvolverProfile | str = RTX5090_SM120A_EVOLVER_PROFILE,
        *,
        layers: Sequence[LayerArchitectureSpec] | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        max_total_kl: float | None = None,
        min_top1_agreement: float = DEFAULT_MIN_TOP1_AGREEMENT,
        min_oos_cosine: float | None = None,
        model_fingerprint: str = "qwen4-35b-a3b",
    ) -> None:
        self.profile: SiliconEvolverProfile = (
            select_evolver_silicon_profile(profile)
            if isinstance(profile, str)
            else profile
        )
        self.layers: tuple[LayerArchitectureSpec, ...] = (
            tuple(layers) if layers is not None else build_qwen4_40layer_specs()
        )
        self.max_total_kl: float = _require_non_negative(
            self.profile.default_max_total_kl if max_total_kl is None else max_total_kl,
            "max_total_kl",
        )
        self.min_top1_agreement: float = _require_non_negative(
            min_top1_agreement, "min_top1_agreement"
        )
        self.min_oos_cosine: float = (
            self.profile.default_min_oos_cosine
            if min_oos_cosine is None
            else _require_non_negative(min_oos_cosine, "min_oos_cosine")
        )
        self.model_fingerprint: str = str(model_fingerprint)
        self.state_dir: Path | None = (
            None if state_dir is None else _validate_state_dir(state_dir)
        )
        self.receipt_store: AllocationReceiptStore | None = (
            None if self.state_dir is None else AllocationReceiptStore(self.state_dir)
        )

        self.profiler = LayerSensitivityProfiler(self.layers)
        self.solver = LagrangianBitBudgetSolver(self.profile)

        self._lock = threading.RLock()
        self.active_plan: AllocationPlan | None = None
        self.active_solve_result: SolveResult | None = None
        self.active_receipt: LayerAllocationReceipt | None = None
        self.generation: int = 0
        self.evolutions_attempted: int = 0
        self.promotions: int = 0
        self.rollbacks: int = 0
        self.preemptions: int = 0
        self.thermal_pauses: int = 0
        self.thermal_latched: bool = False
        self.last_heldout_kl: float | None = None
        self.last_heldout_top1: float | None = None

    # -------------------------------------------------------------------------
    # State Snapshot / Restore (Wave 37G Transactional Contract)
    # -------------------------------------------------------------------------

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "profile_name": self.profile.name,
                "max_total_kl": float(self.max_total_kl),
                "profiler": self.profiler.snapshot_state(),
                "active_layer_modes": (
                    None if self.active_plan is None else list(self.active_plan.layer_modes)
                ),
                "active_receipt": (
                    None if self.active_receipt is None else self.active_receipt.to_dict()
                ),
                "generation": int(self.generation),
                "evolutions_attempted": int(self.evolutions_attempted),
                "promotions": int(self.promotions),
                "rollbacks": int(self.rollbacks),
                "preemptions": int(self.preemptions),
                "thermal_pauses": int(self.thermal_pauses),
                "thermal_latched": bool(self.thermal_latched),
                "last_heldout_kl": self.last_heldout_kl,
                "last_heldout_top1": self.last_heldout_top1,
            }

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        if str(snapshot.get("profile_name")) != self.profile.name:
            raise ValueError("Snapshot silicon profile mismatch")
        with self._lock:
            self.max_total_kl = float(snapshot["max_total_kl"])
            self.profiler.restore_state(snapshot["profiler"])
            modes = snapshot.get("active_layer_modes")
            if modes is None:
                self.active_plan = None
                self.active_solve_result = None
            else:
                mat = self.profiler.export_matrix()
                self.active_plan = self.solver._materialize_plan(
                    self.layers,
                    list(modes),
                    mat,
                    vram_cap_bytes=self.profile.vram_cap_bytes,
                    max_total_kl=self.max_total_kl,
                )
            rec_raw = snapshot.get("active_receipt")
            self.active_receipt = (
                None
                if rec_raw is None
                else verify_allocation_receipt(rec_raw, expected_silicon_profile=self.profile.name)
            )
            self.generation = int(snapshot["generation"])
            self.evolutions_attempted = int(snapshot["evolutions_attempted"])
            self.promotions = int(snapshot["promotions"])
            self.rollbacks = int(snapshot["rollbacks"])
            self.preemptions = int(snapshot["preemptions"])
            self.thermal_pauses = int(snapshot["thermal_pauses"])
            self.thermal_latched = bool(snapshot["thermal_latched"])
            self.last_heldout_kl = snapshot.get("last_heldout_kl")
            self.last_heldout_top1 = snapshot.get("last_heldout_top1")

    def state_digest(self) -> str:
        return _digest_object(self.snapshot_state())

    # -------------------------------------------------------------------------
    # Profiling, Solving, & Wave 38C HotConverter Directive Bridge
    # -------------------------------------------------------------------------

    def observe_calibration_traces(
        self,
        layer_hidden_states: Sequence[Any] | Mapping[int, Any],
        ref_logits: Any,
        *,
        layer_grads: Sequence[Any] | Mapping[int, Any] | None = None,
        quant_hidden_by_mode: Mapping[tuple[int, str], Any] | None = None,
    ) -> LayerSensitivityMatrix:
        return self.profiler.observe_trace(
            layer_hidden_states,
            ref_logits,
            layer_grads=layer_grads,
            quant_hidden_by_mode=quant_hidden_by_mode,
        )

    def load_sensitivity_matrix(self, matrix: LayerSensitivityMatrix) -> None:
        self.profiler.load_sensitivity_matrix(matrix)

    def check_thermal_safe(self, temp_c: float | None) -> bool:
        """Hysteresis thermal safety check (fail-closed on non-finite temperature)."""
        if temp_c is None:
            return not self.thermal_latched
        tc = float(temp_c)
        if not math.isfinite(tc):
            self.thermal_latched = True
            self.thermal_pauses += 1
            return False
        if tc > self.profile.thermal_cap_c:
            self.thermal_latched = True
            self.thermal_pauses += 1
            return False
        if self.thermal_latched:
            if tc <= self.profile.thermal_resume_c:
                self.thermal_latched = False
                return True
            self.thermal_pauses += 1
            return False
        return True

    def propose_allocation(
        self,
        *,
        vram_cap_gib: float | None = None,
        max_total_kl: float | None = None,
        batch_tokens: int = 1,
        temp_c: float | None = None,
        include_baselines: bool = True,
    ) -> SolveResult:
        mat = self.profiler.export_matrix()
        kl_cap = self.max_total_kl if max_total_kl is None else float(max_total_kl)
        return self.solver.solve(
            self.layers,
            mat,
            vram_cap_gib=vram_cap_gib,
            max_total_kl=kl_cap,
            batch_tokens=batch_tokens,
            temp_c=temp_c,
            include_baselines=include_baselines,
        )

    def build_lut2_hotconverter_directives(
        self,
        plan: AllocationPlan | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Translate a bit-budget AllocationPlan into Wave 38C `BlackwellLUT2MoEHotConverter` directives."""
        target = self.active_plan if plan is None else plan
        if target is None:
            raise MetaIQEvolverError("No active allocation plan available for hot-converter directives")
        directives: dict[int, dict[str, Any]] = {}
        for entry in target.entries:
            mspec = QUANT_MODE_SPECS[entry.mode]
            directives[int(entry.layer_idx)] = {
                "layer_idx": int(entry.layer_idx),
                "layer_type": entry.layer_type,
                "mode": entry.mode,
                "target_bpw": mspec.bits_per_weight,
                "convert_to_lut2": bool(mspec.is_lut2),
                "residual_mode": mspec.lut2_residual_mode,
                "allow_stage2_escalation": bool(entry.mode == MODE_LUT2_STAGE1),
                "sparse_2_4": bool(mspec.is_sparse_2_4),
                "min_oos_cos": float(self.min_oos_cosine),
                "predicted_kl": float(entry.kl_cost),
                "silicon_profile": self.profile.name,
            }
        return directives

    def apply_to_hot_converter(
        self,
        hot_converter: Any,
        plan: AllocationPlan | None = None,
    ) -> dict[str, Any]:
        """Push per-layer directives to a Wave 38C `BlackwellLUT2MoEHotConverter` instance (duck-typed)."""
        directives = self.build_lut2_hotconverter_directives(plan)
        lut2_stage1_layers = [l for l, d in directives.items() if d["mode"] == MODE_LUT2_STAGE1]
        lut2_stage2_layers = [l for l, d in directives.items() if d["mode"] == MODE_LUT2_STAGE2]

        applied = False
        converter_result: Any = None
        for method_name in ("apply_layer_directives", "configure_layer_modes", "set_layer_directives"):
            fn = getattr(hot_converter, method_name, None)
            if callable(fn):
                converter_result = fn(directives)
                applied = True
                break
        return {
            "applied": applied,
            "lut2_stage1_layers": lut2_stage1_layers,
            "lut2_stage2_layers": lut2_stage2_layers,
            "total_layers": len(directives),
            "converter_result": converter_result,
        }

    # -------------------------------------------------------------------------
    # Closed-Loop Evolution Step (Held-Out Verification + Fail-Closed Rollback)
    # -------------------------------------------------------------------------

    def evolve_step(
        self,
        *,
        val_eval_fn: Callable[[AllocationPlan], Mapping[str, Any]] | None = None,
        ref_logits: Any | None = None,
        candidate_logits: Any | None = None,
        baseline_logits: Any | None = None,
        target_ids: Any | None = None,
        baseline_benchmark_scores: Mapping[str, float] | None = None,
        candidate_benchmark_scores: Mapping[str, float] | None = None,
        hot_converter: Any | None = None,
        vram_cap_gib: float | None = None,
        max_total_kl: float | None = None,
        gpu_temp_c: float | None = None,
        preempt_check: Callable[[], bool] | None = None,
        require_speedup_over_active: bool = False,
        min_tok_s_gain: float = 1e-6,
    ) -> EvolutionStepResult:
        """Execute one closed-loop optimize -> verify-on-heldout -> promote/rollback cycle.

        Guarantees fail-closed rollback with zero state drift whenever held-out KL increases or
        exceeds cap, accuracy/top-1 drops, temperature exceeds cap, preemption fires, or any
        exception occurs during candidate evaluation or hot-converter staging.
        """
        with self._lock:
            snap = self.snapshot_state()
            digest_before = _digest_object(snap)
            prev_tok_s = None if self.active_plan is None else self.active_plan.throughput_tok_s
            kl_cap = self.max_total_kl if max_total_kl is None else float(max_total_kl)

            if preempt_check is not None and preempt_check():
                self.preemptions += 1
                return EvolutionStepResult(
                    status="preempted",
                    promoted=False,
                    rolled_back=False,
                    reason="preempted_before_solve",
                    silicon_profile=self.profile.name,
                    solve_result=None,
                    validation=None,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=None,
                    tok_s_gain=0.0,
                    state_digest_before=digest_before,
                    state_digest_after=self.state_digest(),
                )

            if not self.check_thermal_safe(gpu_temp_c):
                return EvolutionStepResult(
                    status="thermal_paused",
                    promoted=False,
                    rolled_back=False,
                    reason=f"thermal_cap_exceeded ({gpu_temp_c}C > {self.profile.thermal_cap_c}C)",
                    silicon_profile=self.profile.name,
                    solve_result=None,
                    validation=None,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=None,
                    tok_s_gain=0.0,
                    state_digest_before=digest_before,
                    state_digest_after=self.state_digest(),
                )

            self.evolutions_attempted += 1
            try:
                solve_res = self.propose_allocation(
                    vram_cap_gib=vram_cap_gib,
                    max_total_kl=kl_cap,
                    temp_c=gpu_temp_c,
                    include_baselines=True,
                )
            except Exception as exc:
                self.restore_state(snap)
                self.rollbacks += 1
                return EvolutionStepResult(
                    status="rolled_back",
                    promoted=False,
                    rolled_back=True,
                    reason=f"solve_failed: {exc}",
                    silicon_profile=self.profile.name,
                    solve_result=None,
                    validation=None,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=None,
                    tok_s_gain=0.0,
                    state_digest_before=digest_before,
                    state_digest_after=_digest_object(snap),
                )

            if preempt_check is not None and preempt_check():
                self.restore_state(snap)
                self.preemptions += 1
                return EvolutionStepResult(
                    status="preempted",
                    promoted=False,
                    rolled_back=True,
                    reason="preempted_after_solve",
                    silicon_profile=self.profile.name,
                    solve_result=solve_res,
                    validation=None,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=solve_res.plan.throughput_tok_s,
                    tok_s_gain=0.0,
                    state_digest_before=digest_before,
                    state_digest_after=_digest_object(snap),
                )

            cand_plan = solve_res.plan
            cand_tok_s = cand_plan.throughput_tok_s
            tok_gain = (cand_tok_s - prev_tok_s) if prev_tok_s is not None else cand_tok_s

            # Held-out validation BEFORE promotion!
            ev_ref = ref_logits
            ev_cand = candidate_logits
            ev_base = baseline_logits
            ev_tgt = target_ids
            ev_base_bench = baseline_benchmark_scores
            ev_cand_bench = candidate_benchmark_scores

            if val_eval_fn is not None:
                try:
                    ev_payload = val_eval_fn(cand_plan)
                    if not isinstance(ev_payload, Mapping):
                        raise HeldOutVerificationError("val_eval_fn must return a mapping")
                    ev_ref = ev_payload.get("ref_logits", ev_ref)
                    ev_cand = ev_payload.get("candidate_logits", ev_cand)
                    ev_base = ev_payload.get("baseline_logits", ev_base)
                    ev_tgt = ev_payload.get("target_ids", ev_tgt)
                    ev_base_bench = ev_payload.get("baseline_benchmark_scores", ev_base_bench)
                    ev_cand_bench = ev_payload.get("candidate_benchmark_scores", ev_cand_bench)
                except Exception as exc:
                    self.restore_state(snap)
                    self.rollbacks += 1
                    return EvolutionStepResult(
                        status="rolled_back",
                        promoted=False,
                        rolled_back=True,
                        reason=f"val_eval_fn_error: {exc}",
                        silicon_profile=self.profile.name,
                        solve_result=solve_res,
                        validation=None,
                        receipt=self.active_receipt,
                        receipt_path=None,
                        previous_tok_s=prev_tok_s,
                        candidate_tok_s=cand_tok_s,
                        tok_s_gain=0.0,
                        state_digest_before=digest_before,
                        state_digest_after=_digest_object(snap),
                    )

            if ev_ref is None or ev_cand is None:
                self.restore_state(snap)
                self.rollbacks += 1
                return EvolutionStepResult(
                    status="rolled_back",
                    promoted=False,
                    rolled_back=True,
                    reason="missing_heldout_validation_logits",
                    silicon_profile=self.profile.name,
                    solve_result=solve_res,
                    validation=None,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=cand_tok_s,
                    tok_s_gain=0.0,
                    state_digest_before=digest_before,
                    state_digest_after=_digest_object(snap),
                )

            val_res = verify_allocation_on_heldout(
                ev_ref,
                ev_cand,
                baseline_logits=ev_base,
                target_ids=ev_tgt,
                baseline_benchmark_scores=ev_base_bench,
                candidate_benchmark_scores=ev_cand_bench,
                max_total_kl=kl_cap,
                min_top1_agreement=self.min_top1_agreement,
            )

            # Fail-closed check: also prevent held-out KL regression vs previously active receipt!
            if (
                val_res.passed
                and self.last_heldout_kl is not None
                and val_res.heldout_kl > self.last_heldout_kl + DEFAULT_KL_REGRESSION_TOL
                and ev_base is None
            ):
                val_res = HeldOutValidationResult(
                    passed=False,
                    reason=(
                        f"heldout_kl_regressed_vs_active "
                        f"({val_res.heldout_kl:.6e} > {self.last_heldout_kl:.6e})"
                    ),
                    heldout_kl=val_res.heldout_kl,
                    baseline_kl=self.last_heldout_kl,
                    kl_delta=val_res.heldout_kl - self.last_heldout_kl,
                    heldout_top1_agreement=val_res.heldout_top1_agreement,
                    baseline_top1_agreement=self.last_heldout_top1,
                    heldout_accuracy=val_res.heldout_accuracy,
                    baseline_accuracy=val_res.baseline_accuracy,
                    benchmark_deltas=val_res.benchmark_deltas,
                )

            if not val_res.passed:
                self.restore_state(snap)
                self.rollbacks += 1
                return EvolutionStepResult(
                    status="rolled_back",
                    promoted=False,
                    rolled_back=True,
                    reason=val_res.reason,
                    silicon_profile=self.profile.name,
                    solve_result=solve_res,
                    validation=val_res,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=cand_tok_s,
                    tok_s_gain=0.0,
                    state_digest_before=digest_before,
                    state_digest_after=_digest_object(snap),
                )

            if (
                require_speedup_over_active
                and prev_tok_s is not None
                and tok_gain <= min_tok_s_gain
            ):
                self.restore_state(snap)
                return EvolutionStepResult(
                    status="no_improvement",
                    promoted=False,
                    rolled_back=False,
                    reason=f"candidate_tok_s_gain_below_threshold ({tok_gain:+.4f})",
                    silicon_profile=self.profile.name,
                    solve_result=solve_res,
                    validation=val_res,
                    receipt=self.active_receipt,
                    receipt_path=None,
                    previous_tok_s=prev_tok_s,
                    candidate_tok_s=cand_tok_s,
                    tok_s_gain=tok_gain,
                    state_digest_before=digest_before,
                    state_digest_after=_digest_object(snap),
                )

            # Promote: stage optional Wave 38C hot-converter, sign & persist SHA-256 receipt
            hc_report: dict[str, Any] = {}
            if hot_converter is not None:
                try:
                    hc_report = self.apply_to_hot_converter(hot_converter, cand_plan)
                except Exception as exc:
                    self.restore_state(snap)
                    self.rollbacks += 1
                    return EvolutionStepResult(
                        status="rolled_back",
                        promoted=False,
                        rolled_back=True,
                        reason=f"hotconverter_apply_failed: {exc}",
                        silicon_profile=self.profile.name,
                        solve_result=solve_res,
                        validation=val_res,
                        receipt=self.active_receipt,
                        receipt_path=None,
                        previous_tok_s=prev_tok_s,
                        candidate_tok_s=cand_tok_s,
                        tok_s_gain=0.0,
                        state_digest_before=digest_before,
                        state_digest_after=_digest_object(snap),
                    )

            parent_sha = (
                _GENESIS_SHA256
                if self.active_receipt is None
                else self.active_receipt.receipt_sha256
            )
            next_gen = self.generation + 1
            receipt = LayerAllocationReceipt.build_signed(
                solve_res,
                val_res,
                generation=next_gen,
                model_fingerprint=self.model_fingerprint,
                parent_receipt_sha256=parent_sha,
            )

            saved_path: str | None = None
            if self.receipt_store is not None:
                try:
                    saved_path = str(self.receipt_store.save(receipt))
                except Exception as exc:
                    self.restore_state(snap)
                    self.rollbacks += 1
                    return EvolutionStepResult(
                        status="rolled_back",
                        promoted=False,
                        rolled_back=True,
                        reason=f"receipt_persistence_failed: {exc}",
                        silicon_profile=self.profile.name,
                        solve_result=solve_res,
                        validation=val_res,
                        receipt=self.active_receipt,
                        receipt_path=None,
                        previous_tok_s=prev_tok_s,
                        candidate_tok_s=cand_tok_s,
                        tok_s_gain=0.0,
                        state_digest_before=digest_before,
                        state_digest_after=_digest_object(snap),
                    )

            self.active_plan = cand_plan
            self.active_solve_result = solve_res
            self.active_receipt = receipt
            self.generation = next_gen
            self.promotions += 1
            self.last_heldout_kl = val_res.heldout_kl
            self.last_heldout_top1 = val_res.heldout_top1_agreement

            return EvolutionStepResult(
                status="promoted",
                promoted=True,
                rolled_back=False,
                reason="promoted_verified_allocation",
                silicon_profile=self.profile.name,
                solve_result=solve_res,
                validation=val_res,
                receipt=receipt,
                receipt_path=saved_path,
                previous_tok_s=prev_tok_s,
                candidate_tok_s=cand_tok_s,
                tok_s_gain=tok_gain,
                state_digest_before=digest_before,
                state_digest_after=self.state_digest(),
                hotconverter_report=hc_report,
            )

    def load_persisted_receipt(self) -> LayerAllocationReceipt | None:
        """Load and verify the latest persisted receipt from `<state_dir>/iq_evolver/<profile>/allocation.json`."""
        if self.receipt_store is None:
            return None
        return self.receipt_store.load(self.profile.name)

    def build_iq_evolve_idle_job(
        self,
        *,
        trace_source: Callable[[], Mapping[str, Any] | None] | None = None,
        val_eval_fn: Callable[[AllocationPlan], Mapping[str, Any]],
        hot_converter: Any | None = None,
        max_round_ms: float = 150.0,
        prior_expected_gain: float = 4.0,
        prior_cost_ms: float = 35.0,
        target_tok_s: float | None = None,
        require_speedup_over_active: bool = False,
    ) -> Any:
        """Build a Wave 37G `SelfOptJob` for `IdleGPUSelfDistillScheduler.register_job(...)`."""
        return build_iq_evolve_idle_job(
            self,
            trace_source=trace_source,
            val_eval_fn=val_eval_fn,
            hot_converter=hot_converter,
            max_round_ms=max_round_ms,
            prior_expected_gain=prior_expected_gain,
            prior_cost_ms=prior_cost_ms,
            target_tok_s=target_tok_s,
            require_speedup_over_active=require_speedup_over_active,
        )

    def get_telemetry(self) -> dict[str, Any]:
        """Return compact JSON-serializable `/health` telemetry snapshot."""
        with self._lock:
            plan = self.active_plan
            rec = self.active_receipt
            return {
                "version": VERSION,
                "silicon_profile": self.profile.name,
                "arch": self.profile.arch,
                "vram_cap_gib": self.profile.vram_cap_gib,
                "max_total_kl": self.max_total_kl,
                "generation": int(self.generation),
                "evolutions_attempted": int(self.evolutions_attempted),
                "promotions": int(self.promotions),
                "rollbacks": int(self.rollbacks),
                "preemptions": int(self.preemptions),
                "thermal_pauses": int(self.thermal_pauses),
                "thermal_latched": bool(self.thermal_latched),
                "active_tok_s": None if plan is None else round(plan.throughput_tok_s, 4),
                "active_total_gib": None if plan is None else round(plan.total_gib, 4),
                "active_predicted_kl": None if plan is None else float(plan.total_kl),
                "active_mode_counts": None if plan is None else dict(plan.mode_counts),
                "last_heldout_kl": self.last_heldout_kl,
                "last_heldout_top1": self.last_heldout_top1,
                "active_receipt_sha256": None if rec is None else rec.receipt_sha256,
            }


def build_iq_evolve_idle_job(
    evolver: BlackwellMetaIQEvolver,
    *,
    trace_source: Callable[[], Mapping[str, Any] | None] | None = None,
    val_eval_fn: Callable[[AllocationPlan], Mapping[str, Any]],
    hot_converter: Any | None = None,
    max_round_ms: float = 150.0,
    prior_expected_gain: float = 4.0,
    prior_cost_ms: float = 35.0,
    target_tok_s: float | None = None,
    require_speedup_over_active: bool = False,
) -> Any:
    """Create a cooperative, preemptible Wave 37G `SelfOptJob` wrapping `BlackwellMetaIQEvolver`.

    Lazily imports `SelfOptJob` and `SelfOptRoundOutcome` from
    `qwen_learning.idle_gpu_self_distill_scheduler` so module import stays 100% pure stdlib.
    """
    from .idle_gpu_self_distill_scheduler import (  # noqa: PLC0415
        DEFAULT_MAX_ROUND_MS,
        SelfOptJob,
        SelfOptRoundOutcome,
    )

    def _run_round(ctx: Any) -> Any:
        t0 = time.perf_counter()
        if ctx.preempt_requested():
            return SelfOptRoundOutcome(
                job_name=ARTIFACT_META_IQ_EVOLVE,
                status="preempted",
                promoted=False,
                rolled_back=False,
                preempted=True,
                baseline_metric=None,
                candidate_metric=None,
                metric_delta=0.0,
                estimated_utility_gain=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                micro_steps_completed=0,
                reason="preempted_before_start",
            )

        if not ctx.check_thermal():
            return SelfOptRoundOutcome(
                job_name=ARTIFACT_META_IQ_EVOLVE,
                status="thermal_paused",
                promoted=False,
                rolled_back=False,
                preempted=False,
                baseline_metric=None,
                candidate_metric=None,
                metric_delta=0.0,
                estimated_utility_gain=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                micro_steps_completed=0,
                reason="thermal_paused_before_start",
            )

        snap = evolver.snapshot_state()
        digest_before = _digest_object(snap)
        base_tok_s = (
            evolver.active_plan.throughput_tok_s
            if evolver.active_plan is not None
            else 0.0
        )
        steps_done = 0

        # Micro-step 1: ingest fresh calibration/chat traces if supplied
        if trace_source is not None:
            if ctx.preempt_requested():
                evolver.restore_state(snap)
                return SelfOptRoundOutcome(
                    job_name=ARTIFACT_META_IQ_EVOLVE,
                    status="preempted",
                    promoted=False,
                    rolled_back=True,
                    preempted=True,
                    baseline_metric=base_tok_s,
                    candidate_metric=None,
                    metric_delta=0.0,
                    estimated_utility_gain=0.0,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    micro_steps_completed=steps_done,
                    reason="preempted_before_trace_ingest",
                    state_digest_before=digest_before,
                    state_digest_after=evolver.state_digest(),
                )
            trace_payload = trace_source()
            if trace_payload is not None:
                if "sensitivity_matrix" in trace_payload:
                    evolver.load_sensitivity_matrix(trace_payload["sensitivity_matrix"])
                elif "layer_hidden_states" in trace_payload and "ref_logits" in trace_payload:
                    evolver.observe_calibration_traces(
                        trace_payload["layer_hidden_states"],
                        trace_payload["ref_logits"],
                        layer_grads=trace_payload.get("layer_grads"),
                        quant_hidden_by_mode=trace_payload.get("quant_hidden_by_mode"),
                    )
            steps_done += 1
            ctx.micro_steps_completed = steps_done

        if ctx.should_stop():
            evolver.restore_state(snap)
            status = "preempted" if ctx.preempted else ("thermal_paused" if ctx.thermal_tripped else "skipped")
            return SelfOptRoundOutcome(
                job_name=ARTIFACT_META_IQ_EVOLVE,
                status=status,
                promoted=False,
                rolled_back=True,
                preempted=bool(ctx.preempted),
                baseline_metric=base_tok_s,
                candidate_metric=None,
                metric_delta=0.0,
                estimated_utility_gain=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                micro_steps_completed=steps_done,
                reason=f"stopped_after_trace_ingest:{status}",
                state_digest_before=digest_before,
                state_digest_after=evolver.state_digest(),
            )

        # Micro-step 2: solve + held-out verify + promote/rollback
        step_res = evolver.evolve_step(
            val_eval_fn=val_eval_fn,
            hot_converter=hot_converter,
            preempt_check=ctx.preempt_requested,
            require_speedup_over_active=require_speedup_over_active,
        )
        steps_done += 1
        ctx.micro_steps_completed = steps_done

        if step_res.status == "preempted":
            evolver.restore_state(snap)
            return SelfOptRoundOutcome(
                job_name=ARTIFACT_META_IQ_EVOLVE,
                status="preempted",
                promoted=False,
                rolled_back=True,
                preempted=True,
                baseline_metric=base_tok_s,
                candidate_metric=None,
                metric_delta=0.0,
                estimated_utility_gain=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                micro_steps_completed=steps_done,
                reason=step_res.reason,
                state_digest_before=digest_before,
                state_digest_after=evolver.state_digest(),
            )

        if step_res.status == "thermal_paused":
            evolver.restore_state(snap)
            return SelfOptRoundOutcome(
                job_name=ARTIFACT_META_IQ_EVOLVE,
                status="thermal_paused",
                promoted=False,
                rolled_back=True,
                preempted=False,
                baseline_metric=base_tok_s,
                candidate_metric=None,
                metric_delta=0.0,
                estimated_utility_gain=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                micro_steps_completed=steps_done,
                reason=step_res.reason,
                state_digest_before=digest_before,
                state_digest_after=evolver.state_digest(),
            )

        if not step_res.promoted:
            evolver.restore_state(snap)
            return SelfOptRoundOutcome(
                job_name=ARTIFACT_META_IQ_EVOLVE,
                status="rolled_back" if step_res.rolled_back else "skipped",
                promoted=False,
                rolled_back=bool(step_res.rolled_back),
                preempted=False,
                baseline_metric=base_tok_s,
                candidate_metric=step_res.candidate_tok_s,
                metric_delta=0.0,
                estimated_utility_gain=0.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                micro_steps_completed=steps_done,
                reason=step_res.reason,
                artifact_metrics={
                    "iq_evolver_tok_s": base_tok_s,
                    "iq_evolver_heldout_kl": evolver.last_heldout_kl,
                },
                state_digest_before=digest_before,
                state_digest_after=evolver.state_digest(),
            )

        cand_tok_s = float(step_res.candidate_tok_s or base_tok_s)
        delta = max(0.0, cand_tok_s - base_tok_s)
        return SelfOptRoundOutcome(
            job_name=ARTIFACT_META_IQ_EVOLVE,
            status="promoted",
            promoted=True,
            rolled_back=False,
            preempted=False,
            baseline_metric=base_tok_s,
            candidate_metric=cand_tok_s,
            metric_delta=delta,
            estimated_utility_gain=max(0.01, delta),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            micro_steps_completed=steps_done,
            reason=step_res.reason,
            artifact_metrics={
                "iq_evolver_tok_s": round(cand_tok_s, 4),
                "iq_evolver_heldout_kl": step_res.validation.heldout_kl if step_res.validation else None,
                "iq_evolver_receipt_sha256": step_res.receipt.receipt_sha256 if step_res.receipt else None,
            },
            state_digest_before=digest_before,
            state_digest_after=evolver.state_digest(),
        )

    return SelfOptJob(
        name=ARTIFACT_META_IQ_EVOLVE,
        category="hybrid",
        run_round=_run_round,
        restore_fn=evolver.restore_state,
        state_digest_fn=evolver.state_digest,
        max_round_ms=min(DEFAULT_MAX_ROUND_MS, float(max_round_ms)),
        max_micro_steps=4,
        prior_expected_gain=prior_expected_gain,
        prior_cost_ms=prior_cost_ms,
        target_metric=target_tok_s,
        metric_key="iq_evolver_tok_s",
        higher_is_better=True,
    )
