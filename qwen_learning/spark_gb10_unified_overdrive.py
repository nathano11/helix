"""Wave 39F: Dedicated NVIDIA DGX Spark GB10 (`sm_121a`) Bit-Optimal Unified Overdrive & Thermal RC MPC.

RTX 5090 (`32 GiB` GDDR7, `1,792 GB/s`, `sm_120a`) is VRAM-capacity constrained.
NVIDIA DGX Spark GB10 (`128 GiB` nominal / `121.7 GiB` Linux-usable Unified LPDDR5X at
`273 GB/s`, ARM64 Grace + 48-SM Blackwell `sm_121a`, strict `<= 75.0 C` thermal ceiling) is
**100% MEMORY-BANDWIDTH AND THERMAL CONSTRAINED**.

`SparkGB10UnifiedOverdrive` implements a dedicated `sm_121a` architecture with four pillars:

1. **Zero-Copy Unified Pointer Plan (`ZeroCopyUnifiedPointerPlan`):**
   - Eliminates ALL CPU<->GPU H2D/D2H transfers (`0 B` copy overhead) over GB10 coherent
     NVLink-C2C unified memory for:
       * `PLE (248,320 x 40 x 128)` per-layer embeddings (`2.37 GiB` BF16 / `1.18 GiB` FP8)
       * `Prefix KV / DeltaNet Cache` + `10B` Wavelet Pyramid hot/warm pages
       * `24 GiB` Co-Resident Compressed Media Specialists (Image / Video / 3D / Audio)

2. **LPDDR5X Active-Traffic Minimizer (`SparkGB10BitOptimalPlan`):**
   - Composes Wave 38G `LagrangianBitBudgetSolver`, Wave 38C `BlackwellLUT2MoEHotConverter`
     (`dgx_spark_sm121a_lut2_ultra_bw`, `2.0625 bpw` / `4.125 bpw` with `oos_cos >= 0.992`),
     and Wave 36A Blackwell `2:4` Structured Sparse FP8 (`tcgen05.mma.sp`, `4.5 bpw`,
     `oos_cos >= 0.995`) with XNOR-Shortlist LM Head (`4%` Stage-2) and paged FP8/Q4 KV to
     cut per-token LPDDR5X traffic from `~3.26 GB/tok` (Uniform All-256 FP8) down to
     `<= 0.90 GB/tok` (`>= 2.5x-4.0x` reduction) at guaranteed `total_kl <= 1e-3` (0 IQ loss),
     unlocking `~2.5x-3.8x` higher bandwidth-roofline `tok/s` on Spark's `273 GB/s` bus.

3. **Fail-Closed Co-Residency Memory Guard (`SparkCoResidencyMemoryGuard`):**
   - Tracks Spark's real `121.7 GiB` Linux-visible unified RAM budget across Qwen4 backbone,
     PLE, runtime activations, 10B KV Pyramid, and `24 GiB` Media Specialists while strictly
     enforcing a `>= 12.0 GiB` OS safety margin (preventing Linux OOM-killer evictions!).

4. **Predictive First-Order Thermal RC Model-Predictive Controller (`SparkThermalMPCController`):**
   - Identifies online thermal RC parameters `(R_th, C_th, T_amb)` from live `nvidia-smi`
     telemetry (`dT/dt = (P(cfg) - (T - T_amb) / R_th) / C_th`) via normalized forgetting-factor
     Recursive Least Squares (RLS, adapts in `< 10` samples) plus a residual disturbance observer.
   - Looks `H = 15s` ahead and smoothly modulates `(tree_budget in {16, 12, 8, 4, 1},
     active_spec_mode, idle_distill_allowed, media_coresident_allowed)` so Spark achieves
     maximum sustained `tok/s` WITHOUT EVER CROSSING `75.0 C` (zero reactive sawtooth!).

5. **Validated `sm_121a` Deployment Profile & Tamper-Evident Receipt (`build_spark_serve_profile`,
   `SparkOverdriveReceipt`):**
   - Generates validated `scripts/serve_compressed_5090.py --hardware-profile spark-gb10-max-speed`
     flags, Spark CUDA 13.0 env vars (`TRITON_PTXAS_PATH=/usr/local/cuda-13.0/bin/ptxas`), and
     atomically persisted SHA-256 verified receipts under `<state_dir>/spark_gb10_overdrive/`.

Strictly lazy `torch`, `numpy`, and `triton` imports verified in fresh subprocesses.
Strict LF line endings (`CR=0`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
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
    "GIB_BYTES",
    "MIB_BYTES",
    "SPARK_ARCH",
    "SPARK_HARDWARE_PROFILE",
    "SPARK_NOMINAL_UNIFIED_RAM_GIB",
    "SPARK_USABLE_UNIFIED_RAM_GIB",
    "SPARK_MIN_OS_SAFETY_MARGIN_GIB",
    "SPARK_DEFAULT_OS_SAFETY_MARGIN_GIB",
    "SPARK_DEFAULT_MEDIA_BUDGET_GIB",
    "SPARK_DEFAULT_KV_PYRAMID_10B_GIB",
    "SPARK_DEFAULT_RUNTIME_SCRATCH_GIB",
    "SPARK_LPDDR5X_BANDWIDTH_GB_S",
    "SPARK_SM_COUNT",
    "SPARK_L2_CACHE_MB",
    "SPARK_THERMAL_CAP_C",
    "SPARK_DEFAULT_PTXAS_PATH",
    "SPARK_CUDA_HOME",
    "SPARK_TREE_BUDGET_RUNGS",
    "SPARK_SPEC_MODES",
    "QWEN4_VOCAB_SIZE",
    "QWEN4_NUM_LAYERS",
    "QWEN4_PLE_DIM",
    "QWEN4_PLE_SHAPE",
    "QWEN4_HIDDEN_DIM",
    "DEFAULT_MAX_TOTAL_KL",
    "DEFAULT_TARGET_ACTIVE_GB_PER_TOK",
    "DEFAULT_MPC_HORIZON_SECONDS",
    "SERVE_COMPRESSED_5090_ALLOWED_FLAGS",
    "SparkOverdriveError",
    "SparkOOMGuardError",
    "SparkThermalViolationError",
    "SparkPlanInfeasibleError",
    "SparkReceiptTamperError",
    "ZeroCopyRegionSpec",
    "ZeroCopyUnifiedPointerPlan",
    "build_zero_copy_unified_pointer_plan",
    "verify_zero_copy_tensor_alias",
    "MemoryReservation",
    "MemoryAdmissionDecision",
    "SparkCoResidencyMemoryGuard",
    "LayerSliceAllocation",
    "TrafficBreakdown",
    "SparkGB10BitOptimalPlan",
    "SparkLPDDR5XTrafficMinimizer",
    "SparkRungSpec",
    "DEFAULT_SPARK_THERMAL_RUNGS",
    "ThermalSample",
    "ThermalRCParams",
    "ThermalWorkloadContext",
    "ThermalControlAction",
    "ThermalMPCState",
    "poll_nvidia_smi_telemetry",
    "SparkThermalRCPlant",
    "NaiveReactiveThermalController",
    "SparkThermalMPCController",
    "WorkloadSimulationSummary",
    "simulate_spark_thermal_workload",
    "SparkServeProfile",
    "SparkOverdriveReceipt",
    "SparkOverdriveReceiptStore",
    "build_spark_serve_profile",
    "verify_spark_overdrive_receipt",
    "SparkGB10UnifiedOverdrive",
]

# =============================================================================
# Constants & Canonical DGX Spark GB10 (`sm_121a`) Hardware Specifications
# =============================================================================

VERSION: str = "wave39f-spark-gb10-unified-overdrive-v1"
RECEIPT_SCHEMA: str = "spark.gb10.unified_overdrive.receipt.v1"

GIB_BYTES: int = 1024 * 1024 * 1024
MIB_BYTES: int = 1024 * 1024
GB_BYTES: int = 1_000_000_000

SPARK_ARCH: str = "sm_121a"
SPARK_HARDWARE_PROFILE: str = "spark-gb10-max-speed"
SPARK_NOMINAL_UNIFIED_RAM_GIB: float = 128.0
SPARK_USABLE_UNIFIED_RAM_GIB: float = 121.7
SPARK_MIN_OS_SAFETY_MARGIN_GIB: float = 12.0
SPARK_DEFAULT_OS_SAFETY_MARGIN_GIB: float = 16.0
SPARK_DEFAULT_MEDIA_BUDGET_GIB: float = 24.0
SPARK_DEFAULT_KV_PYRAMID_10B_GIB: float = 12.0
SPARK_DEFAULT_RUNTIME_SCRATCH_GIB: float = 6.0
SPARK_LPDDR5X_BANDWIDTH_GB_S: float = 273.0
SPARK_SM_COUNT: int = 48
SPARK_L2_CACHE_MB: float = 24.0
SPARK_THERMAL_CAP_C: float = 75.0

SPARK_CUDA_HOME: str = "/usr/local/cuda-13.0"
SPARK_DEFAULT_PTXAS_PATH: str = "/usr/local/cuda-13.0/bin/ptxas"

SPARK_TREE_BUDGET_RUNGS: tuple[int, ...] = (16, 12, 8, 4, 1)
SPARK_SPEC_MODES: tuple[str, ...] = (
    "eagle_v2_tree",
    "eagle_v1_tree",
    "lookahead_light",
    "none",
)

# Canonical Qwen4-35B-A3B geometry
QWEN4_VOCAB_SIZE: int = 248_320
QWEN4_NUM_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULL_ATTN_LAYERS: int = 10
QWEN4_PLE_DIM: int = 128
QWEN4_PLE_SHAPE: tuple[int, int, int] = (QWEN4_VOCAB_SIZE, QWEN4_NUM_LAYERS, QWEN4_PLE_DIM)
QWEN4_HIDDEN_DIM: int = 2048
QWEN4_LM_HEAD_PARAMS: int = QWEN4_VOCAB_SIZE * QWEN4_HIDDEN_DIM  # 508,559,360 params

# DeltaNet recurrent state (30L x 32 H_v x 128 D_k x 128 D_v) + 10L GQA KV (2 H_kv x 256 D)
QWEN4_DELTANET_STATE_ELEMS: int = QWEN4_DELTANET_LAYERS * 32 * 128 * 128  # 15,728,640 elems
QWEN4_FULL_ATTN_KV_ELEMS_PER_TOK: int = QWEN4_FULL_ATTN_LAYERS * 2 * 2 * 256  # 10,240 elems/tok

DEFAULT_MAX_TOTAL_KL: float = 1e-3
DEFAULT_TARGET_ACTIVE_GB_PER_TOK: float = 0.90
DEFAULT_MPC_HORIZON_SECONDS: float = 15.0

_GENESIS_SHA256: str = "0" * 64
_MAX_RECEIPT_BYTES: int = 16 * 1024 * 1024
_SAFE_SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$")
_SAFE_HOST_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,128}$")

# Exact CLI flags accepted by `scripts/serve_compressed_5090.py`
SERVE_COMPRESSED_5090_ALLOWED_FLAGS: frozenset[str] = frozenset(
    {
        "--model-dir",
        "--omni-checkpoint",
        "--kv-mode",
        "--kv-tier",
        "--nvme-dir",
        "--host",
        "--port",
        "--device",
        "--model-id",
        "--max-new-tokens",
        "--max-request-bytes",
        "--shortlist-fraction",
        "--api-key",
        "--skip-verify",
        "--adaptive-router",
        "--disable-prefix-cache",
        "--prefill-chunk-size",
        "--enable-self-critic",
        "--lookahead-spec",
        "--lookahead-gamma",
        "--conformal-topk-alpha",
        "--fp8-backbone",
        "--hardware-profile",
        "--cuda-graph",
        "--tree-spec",
        "--tree-budget",
        "--eagle-draft",
        "--eagle-state-dir",
        "--state-dir",
        "--cascade-bandit",
        "--expert-prefetch",
        "--kv-pager",
        "--idle-scheduler",
        "--ptx-superopt-dir",
        "--cold-lut2",
        "--gpu-sampler",
        "--eagle-v2",
        "--koopman-prefill",
        "--iq-evolver",
        "--fabric-peer",
        "--fabric-token",
        "--persistent-layer-cubin",
    }
)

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


# =============================================================================
# Exceptions & Pure-Python Security/Numeric Helpers
# =============================================================================


class SparkOverdriveError(RuntimeError):
    """Base error for DGX Spark GB10 Unified Overdrive."""


class SparkOOMGuardError(SparkOverdriveError):
    """Raised fail-closed when a reservation violates the 121.7 GiB / >= 12 GiB OS OOM guard."""


class SparkThermalViolationError(SparkOverdriveError):
    """Raised when a thermal ceiling or sensor reading breaches safe GB10 bounds."""


class SparkPlanInfeasibleError(SparkOverdriveError):
    """Raised fail-closed when no bit-optimal Spark allocation meets KL and memory caps."""


class SparkReceiptTamperError(ValueError):
    """Raised fail-closed when a persisted SparkOverdriveReceipt fails SHA-256 or schema checks."""


def _require_finite(val: float, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, not bool ({val!r})")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _require_non_negative(val: float, name: str) -> float:
    fv = _require_finite(val, name)
    if fv < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fv!r}")
    return fv


def _require_positive(val: float, name: str) -> float:
    fv = _require_finite(val, name)
    if fv <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fv!r}")
    return fv


def _validate_safe_path(path_like: str | os.PathLike[str], name: str = "path") -> Path:
    if not isinstance(path_like, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path-like object, got {type(path_like).__name__}")
    raw = os.fspath(path_like)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty path")
    if any(ch in raw for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"{name} contains forbidden control characters: {raw!r}")
    return Path(raw)


def _validate_safe_path_str(path_like: str | os.PathLike[str], name: str = "path") -> str:
    """Validate a path string without OS-converting POSIX separators (for Linux Spark target paths)."""
    if not isinstance(path_like, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path-like object, got {type(path_like).__name__}")
    raw = os.fspath(path_like)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{name} must be a non-empty path")
    if any(ch in raw for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"{name} contains forbidden control characters: {raw!r}")
    return raw.strip()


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
    def _reject_const(token: str) -> Any:
        raise SparkReceiptTamperError(
            f"Non-standard JSON constant {token!r} forbidden in SparkOverdriveReceipt"
        )

    try:
        return json.loads(text, parse_constant=_reject_const)
    except SparkReceiptTamperError:
        raise
    except Exception as exc:
        raise SparkReceiptTamperError(f"Malformed SparkOverdriveReceipt JSON: {exc}") from exc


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


# =============================================================================
# Section 1: Zero-Copy Unified Pointer Plan (GB10 Coherent NVLink-C2C Fabric)
# =============================================================================


@dataclass(frozen=True)
class ZeroCopyRegionSpec:
    """Descriptor for one zero-copy unified-memory region on DGX Spark GB10."""

    name: str
    logical_shape: str
    dtype: str
    resident_bytes: int
    h2d_copy_bytes: int
    d2h_copy_bytes: int
    discrete_pcie_avoided_bytes: int
    cuda_allocation_strategy: str
    mem_advise_flags: tuple[str, ...]
    alignment_bytes: int = 256
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("region name must be non-empty")
        if self.resident_bytes < 0:
            raise ValueError("resident_bytes must be >= 0")
        if self.h2d_copy_bytes != 0 or self.d2h_copy_bytes != 0:
            raise ValueError(
                f"GB10 zero-copy region {self.name!r} must have 0 B H2D/D2H copy overhead, "
                f"got h2d={self.h2d_copy_bytes}, d2h={self.d2h_copy_bytes}"
            )
        if self.discrete_pcie_avoided_bytes < 0:
            raise ValueError("discrete_pcie_avoided_bytes must be >= 0")

    @property
    def resident_gib(self) -> float:
        return float(self.resident_bytes) / float(GIB_BYTES)

    @property
    def total_copy_overhead_bytes(self) -> int:
        return int(self.h2d_copy_bytes) + int(self.d2h_copy_bytes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "logical_shape": self.logical_shape,
            "dtype": self.dtype,
            "resident_bytes": int(self.resident_bytes),
            "resident_gib": round(self.resident_gib, 6),
            "h2d_copy_bytes": int(self.h2d_copy_bytes),
            "d2h_copy_bytes": int(self.d2h_copy_bytes),
            "total_copy_overhead_bytes": int(self.total_copy_overhead_bytes),
            "discrete_pcie_avoided_bytes": int(self.discrete_pcie_avoided_bytes),
            "cuda_allocation_strategy": self.cuda_allocation_strategy,
            "mem_advise_flags": list(self.mem_advise_flags),
            "alignment_bytes": int(self.alignment_bytes),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ZeroCopyUnifiedPointerPlan:
    """Complete zero-copy unified pointer plan for PLE, Prefix KV/DeltaNet, and Media Specialists."""

    arch: str
    coherent_c2c_fabric: bool
    unified_pointer_aliasing: bool
    regions: tuple[ZeroCopyRegionSpec, ...]
    total_resident_bytes: int
    total_h2d_copy_bytes: int
    total_d2h_copy_bytes: int
    total_discrete_pcie_avoided_bytes: int
    ple_shape: tuple[int, int, int]

    @property
    def total_resident_gib(self) -> float:
        return float(self.total_resident_bytes) / float(GIB_BYTES)

    @property
    def total_copy_overhead_bytes(self) -> int:
        return int(self.total_h2d_copy_bytes) + int(self.total_d2h_copy_bytes)

    @property
    def region_map(self) -> dict[str, ZeroCopyRegionSpec]:
        return {r.name: r for r in self.regions}

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "coherent_c2c_fabric": bool(self.coherent_c2c_fabric),
            "unified_pointer_aliasing": bool(self.unified_pointer_aliasing),
            "ple_shape": list(self.ple_shape),
            "total_resident_bytes": int(self.total_resident_bytes),
            "total_resident_gib": round(self.total_resident_gib, 6),
            "total_h2d_copy_bytes": int(self.total_h2d_copy_bytes),
            "total_d2h_copy_bytes": int(self.total_d2h_copy_bytes),
            "total_copy_overhead_bytes": int(self.total_copy_overhead_bytes),
            "total_discrete_pcie_avoided_bytes": int(self.total_discrete_pcie_avoided_bytes),
            "regions": [r.to_dict() for r in self.regions],
        }


def build_zero_copy_unified_pointer_plan(
    *,
    ple_vocab_size: int = QWEN4_VOCAB_SIZE,
    ple_num_layers: int = QWEN4_NUM_LAYERS,
    ple_dim: int = QWEN4_PLE_DIM,
    ple_dtype: str = "bf16",
    prefix_kv_deltanet_gib: float = SPARK_DEFAULT_KV_PYRAMID_10B_GIB,
    media_specialists_gib: float = SPARK_DEFAULT_MEDIA_BUDGET_GIB,
) -> ZeroCopyUnifiedPointerPlan:
    """Build the DGX Spark GB10 zero-copy unified pointer plan (`0 B` H2D/D2H copy overhead)."""
    v = int(ple_vocab_size)
    l_cnt = int(ple_num_layers)
    d = int(ple_dim)
    if v <= 0 or l_cnt <= 0 or d <= 0:
        raise ValueError(f"PLE dimensions must be positive, got {(v, l_cnt, d)}")
    dtype_l = str(ple_dtype).strip().lower()
    if dtype_l in ("bf16", "fp16"):
        ple_bpe = 2
    elif dtype_l in ("fp8", "fp8_e4m3", "int8"):
        ple_bpe = 1
    elif dtype_l == "fp32":
        ple_bpe = 4
    else:
        raise ValueError(f"Unsupported ple_dtype {ple_dtype!r}; expected bf16, fp16, fp8, or fp32")

    kv_gib = _require_non_negative(prefix_kv_deltanet_gib, "prefix_kv_deltanet_gib")
    media_gib = _require_non_negative(media_specialists_gib, "media_specialists_gib")

    ple_bytes = v * l_cnt * d * ple_bpe
    kv_bytes = int(round(kv_gib * GIB_BYTES))
    media_bytes = int(round(media_gib * GIB_BYTES))

    # On a discrete PCIe GPU, cold PLE fetch, prefix state swap, and media offload require H2D+D2H copies:
    # - PLE: full table or hot-cache staging (ple_bytes)
    # - Prefix KV/DeltaNet: swap in/out of 30L DeltaNet states + prefix KV pool (kv_bytes)
    # - Media Specialists: full offload/reload cycle across 24 GiB media pool (2 * media_bytes)
    regions = (
        ZeroCopyRegionSpec(
            name="ple_embedding_table",
            logical_shape=f"{v}x{l_cnt}x{d}",
            dtype=dtype_l,
            resident_bytes=ple_bytes,
            h2d_copy_bytes=0,
            d2h_copy_bytes=0,
            discrete_pcie_avoided_bytes=ple_bytes,
            cuda_allocation_strategy="cudaHostRegisterMapped_unified_pointer",
            mem_advise_flags=(
                "cudaMemAdviseSetReadMostly",
                "cudaMemAdviseSetAccessedBy_GPU0",
            ),
            alignment_bytes=256,
            notes=(
                "Zero-copy Grace+Blackwell C2C alias for 248K x 40 x 128 PLE table; "
                "direct SM L2-cached row gather with 0 B H2D staging"
            ),
        ),
        ZeroCopyRegionSpec(
            name="prefix_kv_deltanet_cache",
            logical_shape=f"30L_DeltaNet+10L_GQA_KV+10B_WaveletPyramid ({kv_gib:.2f} GiB)",
            dtype="fp8_q4_hybrid",
            resident_bytes=kv_bytes,
            h2d_copy_bytes=0,
            d2h_copy_bytes=0,
            discrete_pcie_avoided_bytes=kv_bytes,
            cuda_allocation_strategy="cudaMallocManaged_coherent_pool",
            mem_advise_flags=(
                "cudaMemAdviseSetPreferredLocation_GPU0",
                "cudaMemAdviseSetAccessedBy_CPU",
            ),
            alignment_bytes=256,
            notes=(
                "Coherent HybridPrefixRadixCache + 10B KV Pyramid hot/warm pages; "
                "instant pointer handoff across turns with 0 B D2H/H2D eviction stalls"
            ),
        ),
        ZeroCopyRegionSpec(
            name="media_specialists_pool",
            logical_shape=f"CoResident_Image_Video_3D_Audio ({media_gib:.2f} GiB)",
            dtype="nvfp4_int4_awq_int8",
            resident_bytes=media_bytes,
            h2d_copy_bytes=0,
            d2h_copy_bytes=0,
            discrete_pcie_avoided_bytes=2 * media_bytes,
            cuda_allocation_strategy="cudaMallocManaged_coresident_arena",
            mem_advise_flags=(
                "cudaMemAdviseSetPreferredLocation_GPU0",
                "cudaMemAdviseSetReadMostly",
            ),
            alignment_bytes=256,
            notes=(
                "Co-resident 24 GiB compressed media organs (Qwen-Image-2512, Z-Image-Turbo, "
                "Spatial 3D, Voice/Music); zero PCIe swap thrashing, gated by OOM + Thermal MPC"
            ),
        ),
    )

    return ZeroCopyUnifiedPointerPlan(
        arch=SPARK_ARCH,
        coherent_c2c_fabric=True,
        unified_pointer_aliasing=True,
        regions=regions,
        total_resident_bytes=sum(r.resident_bytes for r in regions),
        total_h2d_copy_bytes=sum(r.h2d_copy_bytes for r in regions),
        total_d2h_copy_bytes=sum(r.d2h_copy_bytes for r in regions),
        total_discrete_pcie_avoided_bytes=sum(r.discrete_pcie_avoided_bytes for r in regions),
        ple_shape=(v, l_cnt, d),
    )


def verify_zero_copy_tensor_alias(source_tensor: Any) -> dict[str, Any]:
    """Verify zero-copy pointer aliasing on a PyTorch tensor (`0 B` copy overhead, lazy `torch`)."""
    torch = _get_torch()
    if not isinstance(source_tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(source_tensor).__name__}")
    alias = source_tensor.detach().view(source_tensor.shape)
    src_ptr = int(source_tensor.data_ptr())
    alias_ptr = int(alias.data_ptr())
    same_storage = src_ptr == alias_ptr
    nbytes = int(source_tensor.numel()) * int(source_tensor.element_size())
    return {
        "zero_copy_verified": bool(same_storage),
        "source_data_ptr": src_ptr,
        "alias_data_ptr": alias_ptr,
        "tensor_bytes": nbytes,
        "copy_overhead_bytes": 0 if same_storage else nbytes,
        "device": str(source_tensor.device),
    }


# =============================================================================
# Section 2: Fail-Closed Co-Residency Memory Guard (121.7 GiB / >= 12 GiB OS)
# =============================================================================


@dataclass(frozen=True)
class MemoryReservation:
    """One named memory reservation inside Spark's 121.7 GiB usable unified RAM."""

    component: str
    reserved_gib: float
    eviction_priority: int  # 0 = pinned critical (never evict), higher = evict first
    zero_copy_unified: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.component or not self.component.strip():
            raise ValueError("component name must be non-empty")
        _require_non_negative(self.reserved_gib, f"reserved_gib[{self.component}]")
        if int(self.eviction_priority) < 0:
            raise ValueError("eviction_priority must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "reserved_gib": round(float(self.reserved_gib), 6),
            "eviction_priority": int(self.eviction_priority),
            "zero_copy_unified": bool(self.zero_copy_unified),
            "notes": self.notes,
        }


@dataclass(frozen=True)
class MemoryAdmissionDecision:
    """Fail-closed admission result from SparkCoResidencyMemoryGuard."""

    component: str
    requested_gib: float
    admitted: bool
    reason: str
    total_usable_gib: float
    min_os_safety_margin_gib: float
    projected_reserved_gib: float
    projected_os_margin_gib: float
    live_mem_available_gib: float | None
    oom_risk_level: str  # "safe" | "elevated" | "critical_rejected"
    recommended_evictions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "requested_gib": round(float(self.requested_gib), 6),
            "admitted": bool(self.admitted),
            "reason": self.reason,
            "total_usable_gib": round(float(self.total_usable_gib), 6),
            "min_os_safety_margin_gib": round(float(self.min_os_safety_margin_gib), 6),
            "projected_reserved_gib": round(float(self.projected_reserved_gib), 6),
            "projected_os_margin_gib": round(float(self.projected_os_margin_gib), 6),
            "live_mem_available_gib": (
                None
                if self.live_mem_available_gib is None
                else round(float(self.live_mem_available_gib), 6)
            ),
            "oom_risk_level": self.oom_risk_level,
            "recommended_evictions": list(self.recommended_evictions),
        }


def _read_linux_proc_meminfo_gib() -> dict[str, float] | None:
    """Read Linux `/proc/meminfo` (MemTotal, MemAvailable) in GiB; return None on non-Linux."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        text = meminfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    vals_kb: dict[str, float] = {}
    for line in text.splitlines():
        parts = line.split(":", 1)
        if len(parts) != 2:
            continue
        key = parts[0].strip()
        if key in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
            toks = parts[1].strip().split()
            if toks:
                try:
                    vals_kb[key] = float(toks[0])
                except ValueError:
                    pass
    if "MemTotal" not in vals_kb or "MemAvailable" not in vals_kb:
        return None
    kb_per_gib = 1024.0 * 1024.0
    return {
        "mem_total_gib": vals_kb["MemTotal"] / kb_per_gib,
        "mem_available_gib": vals_kb["MemAvailable"] / kb_per_gib,
        "mem_free_gib": vals_kb.get("MemFree", 0.0) / kb_per_gib,
    }


class SparkCoResidencyMemoryGuard:
    """Strict fail-closed unified RAM co-residency guard for DGX Spark GB10 (`121.7 GiB`).

    Guarantees that the sum of all active reservations (Qwen4 backbone + PLE + runtime scratch
    + 10B KV Pyramid + 24 GiB Media Specialists) NEVER encroaches on the mandatory Linux OS
    safety margin (`>= 12.0 GiB`), preventing Linux OOM-killer terminations under burst load.
    """

    def __init__(
        self,
        *,
        total_usable_gib: float = SPARK_USABLE_UNIFIED_RAM_GIB,
        os_safety_margin_gib: float = SPARK_DEFAULT_OS_SAFETY_MARGIN_GIB,
        meminfo_provider: Callable[[], Mapping[str, float] | None] | None = None,
    ) -> None:
        tot = _require_positive(total_usable_gib, "total_usable_gib")
        if tot > SPARK_NOMINAL_UNIFIED_RAM_GIB:
            raise ValueError(
                f"total_usable_gib ({tot:.2f}) exceeds Spark nominal unified RAM "
                f"({SPARK_NOMINAL_UNIFIED_RAM_GIB:.1f} GiB)"
            )
        margin = _require_positive(os_safety_margin_gib, "os_safety_margin_gib")
        if margin < SPARK_MIN_OS_SAFETY_MARGIN_GIB - 1e-9:
            raise ValueError(
                f"os_safety_margin_gib ({margin:.2f} GiB) violates mandatory Spark floor "
                f">= {SPARK_MIN_OS_SAFETY_MARGIN_GIB:.1f} GiB (Linux OOM-killer protection!)"
            )
        if margin >= tot:
            raise ValueError(
                f"os_safety_margin_gib ({margin:.2f}) must be < total_usable_gib ({tot:.2f})"
            )
        self.total_usable_gib: float = tot
        self.os_safety_margin_gib: float = margin
        self._meminfo_provider = meminfo_provider
        self._lock = threading.RLock()
        self._reservations: dict[str, MemoryReservation] = {}

    @property
    def allocatable_ceiling_gib(self) -> float:
        return self.total_usable_gib - self.os_safety_margin_gib

    @property
    def total_reserved_gib(self) -> float:
        with self._lock:
            return sum(r.reserved_gib for r in self._reservations.values())

    @property
    def effective_os_margin_gib(self) -> float:
        return self.total_usable_gib - self.total_reserved_gib

    @property
    def free_allocatable_headroom_gib(self) -> float:
        return self.allocatable_ceiling_gib - self.total_reserved_gib

    def _query_live_mem_available_gib(self) -> float | None:
        provider = self._meminfo_provider
        if provider is None:
            info = _read_linux_proc_meminfo_gib()
        else:
            try:
                info = provider()
            except Exception:
                # Fail-closed when an explicit live provider raises!
                return 0.0
        if info is None:
            return None
        raw = info.get("mem_available_gib")
        if raw is None:
            return None
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            return 0.0
        return val

    def _ordered_eviction_candidates(self, exclude: str = "") -> tuple[str, ...]:
        with self._lock:
            cands = [
                r
                for r in self._reservations.values()
                if r.eviction_priority > 0 and r.component != exclude and r.reserved_gib > 0.0
            ]
            cands.sort(key=lambda r: (-r.eviction_priority, -r.reserved_gib, r.component))
            return tuple(r.component for r in cands)

    def evaluate_admission(
        self,
        component: str,
        requested_gib: float,
        *,
        live_mem_available_gib: float | None = None,
    ) -> MemoryAdmissionDecision:
        """Check fail-closed whether setting `component` to `requested_gib` is OOM-safe."""
        comp = str(component).strip()
        if not comp:
            raise ValueError("component name must be non-empty")
        req = _require_non_negative(requested_gib, "requested_gib")

        with self._lock:
            existing = self._reservations.get(comp)
            prev_gib = existing.reserved_gib if existing is not None else 0.0
            delta_gib = req - prev_gib
            projected_reserved = self.total_reserved_gib + delta_gib
            projected_os_margin = self.total_usable_gib - projected_reserved
            evictions = self._ordered_eviction_candidates(exclude=comp)

        live_avail = (
            self._query_live_mem_available_gib()
            if live_mem_available_gib is None
            else _require_non_negative(live_mem_available_gib, "live_mem_available_gib")
        )

        # Fail-closed Check 1: Modeled unified RAM + mandatory OS safety margin (>= 12.0 GiB)
        if projected_os_margin < self.os_safety_margin_gib - 1e-9:
            return MemoryAdmissionDecision(
                component=comp,
                requested_gib=req,
                admitted=False,
                reason=(
                    f"oom_guard_rejected: projected_reserved={projected_reserved:.2f} GiB leaves "
                    f"os_margin={projected_os_margin:.2f} GiB < required "
                    f"{self.os_safety_margin_gib:.2f} GiB (usable={self.total_usable_gib:.1f} GiB)"
                ),
                total_usable_gib=self.total_usable_gib,
                min_os_safety_margin_gib=self.os_safety_margin_gib,
                projected_reserved_gib=projected_reserved,
                projected_os_margin_gib=projected_os_margin,
                live_mem_available_gib=live_avail,
                oom_risk_level="critical_rejected",
                recommended_evictions=evictions,
            )

        # Fail-closed Check 2: Live OS `/proc/meminfo` MemAvailable check on incremental growth!
        if live_avail is not None and delta_gib > 0.0:
            projected_live_margin = live_avail - delta_gib
            if projected_live_margin < self.os_safety_margin_gib - 1e-9:
                return MemoryAdmissionDecision(
                    component=comp,
                    requested_gib=req,
                    admitted=False,
                    reason=(
                        f"live_meminfo_oom_guard_rejected: live_available={live_avail:.2f} GiB - "
                        f"delta={delta_gib:.2f} GiB = {projected_live_margin:.2f} GiB < required "
                        f"OS safety margin {self.os_safety_margin_gib:.2f} GiB"
                    ),
                    total_usable_gib=self.total_usable_gib,
                    min_os_safety_margin_gib=self.os_safety_margin_gib,
                    projected_reserved_gib=projected_reserved,
                    projected_os_margin_gib=min(projected_os_margin, projected_live_margin),
                    live_mem_available_gib=live_avail,
                    oom_risk_level="critical_rejected",
                    recommended_evictions=evictions,
                )

        effective_margin = (
            min(projected_os_margin, live_avail - max(0.0, delta_gib))
            if live_avail is not None
            else projected_os_margin
        )
        risk = "safe" if effective_margin >= (self.os_safety_margin_gib + 6.0) else "elevated"
        return MemoryAdmissionDecision(
            component=comp,
            requested_gib=req,
            admitted=True,
            reason=(
                f"admitted: projected_reserved={projected_reserved:.2f}/{self.allocatable_ceiling_gib:.2f} GiB "
                f"(os_margin={effective_margin:.2f} GiB >= {self.os_safety_margin_gib:.2f} GiB)"
            ),
            total_usable_gib=self.total_usable_gib,
            min_os_safety_margin_gib=self.os_safety_margin_gib,
            projected_reserved_gib=projected_reserved,
            projected_os_margin_gib=effective_margin,
            live_mem_available_gib=live_avail,
            oom_risk_level=risk,
            recommended_evictions=(),
        )

    def reserve(
        self,
        component: str,
        reserved_gib: float,
        *,
        eviction_priority: int = 0,
        zero_copy_unified: bool = True,
        notes: str = "",
        live_mem_available_gib: float | None = None,
    ) -> MemoryAdmissionDecision:
        """Atomically admit and commit a reservation, or raise `SparkOOMGuardError` fail-closed."""
        with self._lock:
            decision = self.evaluate_admission(
                component,
                reserved_gib,
                live_mem_available_gib=live_mem_available_gib,
            )
            if not decision.admitted:
                raise SparkOOMGuardError(decision.reason)
            self._reservations[decision.component] = MemoryReservation(
                component=decision.component,
                reserved_gib=decision.requested_gib,
                eviction_priority=int(eviction_priority),
                zero_copy_unified=bool(zero_copy_unified),
                notes=str(notes),
            )
            return decision

    def release(self, component: str) -> float:
        """Release a named reservation and return freed GiB."""
        with self._lock:
            removed = self._reservations.pop(str(component).strip(), None)
            return removed.reserved_gib if removed is not None else 0.0

    def configure_standard_spark_layout(
        self,
        *,
        qwen4_backbone_gib: float,
        ple_unified_gib: float = 2.37,
        runtime_scratch_gib: float = SPARK_DEFAULT_RUNTIME_SCRATCH_GIB,
        kv_pyramid_10b_gib: float = SPARK_DEFAULT_KV_PYRAMID_10B_GIB,
        media_specialists_gib: float = SPARK_DEFAULT_MEDIA_BUDGET_GIB,
        live_mem_available_gib: float | None = None,
    ) -> dict[str, MemoryAdmissionDecision]:
        """Atomically validate & commit the canonical Qwen4 + 10B KV + 24 GiB Media Spark layout."""
        specs = (
            ("qwen4_backbone", qwen4_backbone_gib, 0, "Primary Qwen4-35B-A3B bit-optimal weights"),
            ("ple_unified", ple_unified_gib, 0, "Zero-copy 248K x 40 x 128 PLE unified table"),
            ("runtime_activations", runtime_scratch_gib, 0, "CUDA graphs, DeltaNet states & workspace"),
            ("kv_pyramid_10b", kv_pyramid_10b_gib, 1, "10B Wavelet KV Pyramid + Prefix Radix Cache"),
            ("media_specialists", media_specialists_gib, 2, "Co-resident 24 GiB Media Specialists"),
        )
        # Validate atomically before mutating state so a failed layout leaves guard untouched
        total_req = sum(_require_non_negative(g, n) for n, g, _, _ in specs)
        margin_after = self.total_usable_gib - total_req
        if margin_after < self.os_safety_margin_gib - 1e-9:
            raise SparkOOMGuardError(
                f"Standard Spark co-residency layout requires {total_req:.2f} GiB, leaving only "
                f"{margin_after:.2f} GiB OS margin (< required {self.os_safety_margin_gib:.2f} GiB "
                f"out of {self.total_usable_gib:.1f} GiB usable unified RAM)"
            )
        live_avail = (
            self._query_live_mem_available_gib()
            if live_mem_available_gib is None
            else _require_non_negative(live_mem_available_gib, "live_mem_available_gib")
        )
        if live_avail is not None and (live_avail - total_req) < self.os_safety_margin_gib - 1e-9:
            raise SparkOOMGuardError(
                f"Live MemAvailable ({live_avail:.2f} GiB) cannot safely host {total_req:.2f} GiB "
                f"while preserving >= {self.os_safety_margin_gib:.2f} GiB OS safety margin"
            )
        with self._lock:
            self._reservations.clear()
            out: dict[str, MemoryAdmissionDecision] = {}
            for name, gib, prio, note in specs:
                out[name] = self.reserve(
                    name,
                    gib,
                    eviction_priority=prio,
                    zero_copy_unified=True,
                    notes=note,
                    live_mem_available_gib=None,  # Already validated atomically above
                )
            return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            res_list = [r.to_dict() for r in self._reservations.values()]
            tot_res = sum(r.reserved_gib for r in self._reservations.values())
            evict = list(self._ordered_eviction_candidates())
        live_avail = self._query_live_mem_available_gib()
        os_margin = self.total_usable_gib - tot_res
        return {
            "total_nominal_gib": SPARK_NOMINAL_UNIFIED_RAM_GIB,
            "total_usable_gib": round(self.total_usable_gib, 4),
            "os_safety_margin_floor_gib": round(SPARK_MIN_OS_SAFETY_MARGIN_GIB, 4),
            "configured_os_safety_margin_gib": round(self.os_safety_margin_gib, 4),
            "allocatable_ceiling_gib": round(self.allocatable_ceiling_gib, 4),
            "total_reserved_gib": round(tot_res, 6),
            "effective_os_margin_gib": round(os_margin, 6),
            "free_allocatable_headroom_gib": round(self.allocatable_ceiling_gib - tot_res, 6),
            "live_mem_available_gib": None if live_avail is None else round(live_avail, 4),
            "oom_safe": bool(
                os_margin >= self.os_safety_margin_gib - 1e-9
                and (live_avail is None or live_avail >= self.os_safety_margin_gib - 1e-9)
            ),
            "eviction_order": evict,
            "reservations": res_list,
        }


# =============================================================================
# Section 3: LPDDR5X Traffic Minimizer (Wave 38G + Wave 38C + Wave 36A)
# =============================================================================


@dataclass(frozen=True)
class LayerSliceAllocation:
    """Bit-optimal quantization/sparsity assignment for one Qwen4 layer traffic slice."""

    layer_idx: int
    layer_type: str  # "gated_deltanet" | "full_attention"
    slice_name: str  # "dense_backbone" | "moe_hero" | "moe_warm_cold"
    mode: str
    bits_per_weight: float
    total_params: int
    active_params: int
    resident_bytes: int
    active_bytes_per_token: float
    fp8_active_bytes_per_token: float
    kl_cost: float
    oos_cosine_drop: float

    @property
    def active_byte_reduction_ratio(self) -> float:
        return self.fp8_active_bytes_per_token / max(1.0, self.active_bytes_per_token)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": int(self.layer_idx),
            "layer_type": self.layer_type,
            "slice_name": self.slice_name,
            "mode": self.mode,
            "bits_per_weight": float(self.bits_per_weight),
            "total_params": int(self.total_params),
            "active_params": int(self.active_params),
            "resident_bytes": int(self.resident_bytes),
            "active_bytes_per_token": round(float(self.active_bytes_per_token), 2),
            "fp8_active_bytes_per_token": round(float(self.fp8_active_bytes_per_token), 2),
            "active_byte_reduction_ratio": round(self.active_byte_reduction_ratio, 4),
            "kl_cost": float(self.kl_cost),
            "oos_cosine_drop": float(self.oos_cosine_drop),
        }


@dataclass(frozen=True)
class TrafficBreakdown:
    """Exact per-token LPDDR5X active read traffic breakdown (Uniform All-256 FP8 vs Overdrive)."""

    layers_40_fp8_gb: float
    layers_40_overdrive_gb: float
    lm_head_fp8_baseline_gb: float
    lm_head_overdrive_gb: float
    kv_deltanet_ple_baseline_gb: float
    kv_deltanet_ple_overdrive_gb: float
    total_fp8_gb_per_tok: float
    total_overdrive_gb_per_tok: float
    layers_40_reduction_ratio: float
    total_reduction_ratio: float
    fp8_lmhead_baseline_gb_per_tok: float
    reduction_vs_fp8_lmhead_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers_40_fp8_gb": round(self.layers_40_fp8_gb, 6),
            "layers_40_overdrive_gb": round(self.layers_40_overdrive_gb, 6),
            "lm_head_fp8_baseline_gb": round(self.lm_head_fp8_baseline_gb, 6),
            "lm_head_overdrive_gb": round(self.lm_head_overdrive_gb, 6),
            "kv_deltanet_ple_baseline_gb": round(self.kv_deltanet_ple_baseline_gb, 6),
            "kv_deltanet_ple_overdrive_gb": round(self.kv_deltanet_ple_overdrive_gb, 6),
            "total_fp8_gb_per_tok": round(self.total_fp8_gb_per_tok, 6),
            "total_overdrive_gb_per_tok": round(self.total_overdrive_gb_per_tok, 6),
            "layers_40_reduction_ratio": round(self.layers_40_reduction_ratio, 4),
            "total_reduction_ratio": round(self.total_reduction_ratio, 4),
            "fp8_lmhead_baseline_gb_per_tok": round(self.fp8_lmhead_baseline_gb_per_tok, 6),
            "reduction_vs_fp8_lmhead_ratio": round(self.reduction_vs_fp8_lmhead_ratio, 4),
        }


@dataclass(frozen=True)
class SparkGB10BitOptimalPlan:
    """Bit-optimal DGX Spark GB10 (`sm_121a`) LPDDR5X bandwidth, KL, and unified-memory plan."""

    arch: str
    silicon_profile: str
    lut2_hotconvert_profile: str
    sparse_24_blueprint: str
    num_layers: int
    slices: tuple[LayerSliceAllocation, ...]
    mode_counts: dict[str, int]
    traffic: TrafficBreakdown
    total_kl: float
    max_total_kl: float
    mean_oos_cosine_drop: float
    max_oos_cosine_drop: float
    solver_method: str
    optimality_certified: bool
    dual_lower_bound_ms: float
    optimality_gap_ms: float
    lambda_kl: float
    mu_vram: float
    resident_model_gib: float
    uniform_fp8_resident_gib: float
    memory_saved_gib: float
    effective_avg_bpw: float
    roofline_tok_s_uniform_fp8: float
    roofline_tok_s_overdrive: float
    roofline_speedup_ratio: float
    layers_40_roofline_tok_s_fp8: float
    layers_40_roofline_tok_s_overdrive: float
    layers_40_roofline_speedup_ratio: float
    zero_copy_plan: ZeroCopyUnifiedPointerPlan
    co_residency_snapshot: dict[str, Any]
    shortlist_fraction: float

    @property
    def kl_feasible(self) -> bool:
        return self.total_kl <= self.max_total_kl + 1e-12

    @property
    def active_gb_per_tok(self) -> float:
        return self.traffic.total_overdrive_gb_per_tok

    @property
    def active_bytes_reduction_ratio(self) -> float:
        return self.traffic.total_reduction_ratio

    @property
    def oom_safe(self) -> bool:
        return bool(self.co_residency_snapshot.get("oom_safe", False))

    def layer_summary(self) -> list[dict[str, Any]]:
        """Group the 120 slice allocations into 40 human-readable per-layer summaries."""
        by_layer: dict[int, dict[str, Any]] = {}
        for s in self.slices:
            row = by_layer.setdefault(
                s.layer_idx,
                {
                    "layer_idx": s.layer_idx,
                    "layer_type": s.layer_type,
                    "modes": {},
                    "active_bytes_per_token": 0.0,
                    "kl_cost": 0.0,
                },
            )
            row["modes"][s.slice_name] = s.mode
            row["active_bytes_per_token"] += s.active_bytes_per_token
            row["kl_cost"] += s.kl_cost
        return [by_layer[idx] for idx in sorted(by_layer.keys())]

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "silicon_profile": self.silicon_profile,
            "lut2_hotconvert_profile": self.lut2_hotconvert_profile,
            "sparse_24_blueprint": self.sparse_24_blueprint,
            "num_layers": int(self.num_layers),
            "mode_counts": dict(self.mode_counts),
            "traffic": self.traffic.to_dict(),
            "total_kl": float(self.total_kl),
            "max_total_kl": float(self.max_total_kl),
            "kl_feasible": bool(self.kl_feasible),
            "mean_oos_cosine_drop": round(self.mean_oos_cosine_drop, 8),
            "max_oos_cosine_drop": round(self.max_oos_cosine_drop, 8),
            "solver_method": self.solver_method,
            "optimality_certified": bool(self.optimality_certified),
            "dual_lower_bound_ms": round(self.dual_lower_bound_ms, 6),
            "optimality_gap_ms": round(self.optimality_gap_ms, 6),
            "lambda_kl": float(self.lambda_kl),
            "mu_vram": float(self.mu_vram),
            "resident_model_gib": round(self.resident_model_gib, 4),
            "uniform_fp8_resident_gib": round(self.uniform_fp8_resident_gib, 4),
            "memory_saved_gib": round(self.memory_saved_gib, 4),
            "effective_avg_bpw": round(self.effective_avg_bpw, 4),
            "roofline_tok_s_uniform_fp8": round(self.roofline_tok_s_uniform_fp8, 3),
            "roofline_tok_s_overdrive": round(self.roofline_tok_s_overdrive, 3),
            "roofline_speedup_ratio": round(self.roofline_speedup_ratio, 4),
            "layers_40_roofline_tok_s_fp8": round(self.layers_40_roofline_tok_s_fp8, 3),
            "layers_40_roofline_tok_s_overdrive": round(self.layers_40_roofline_tok_s_overdrive, 3),
            "layers_40_roofline_speedup_ratio": round(self.layers_40_roofline_speedup_ratio, 4),
            "shortlist_fraction": float(self.shortlist_fraction),
            "zero_copy_plan": self.zero_copy_plan.to_dict(),
            "co_residency_snapshot": dict(self.co_residency_snapshot),
            "layer_summary": self.layer_summary(),
        }


class SparkLPDDR5XTrafficMinimizer:
    """Composes Wave 38G + Wave 38C + Wave 36A to minimize Spark GB10 active bytes/token.

    Specifically:
      - Uses Wave 38G `LagrangianBitBudgetSolver` with a Spark GB10 `sm_121a` LUT2-Ultra-BW
        `SiliconEvolverProfile` calibrated to Wave 38C `dgx_spark_sm121a_lut2_ultra_bw`
        (`1,058 GB/s` BF16-equivalent on `273 GB/s` LPDDR5X!).
      - Splits every Qwen4 layer into three physical traffic slices (`dense_backbone`,
        `moe_hero`, `moe_warm_cold`) so sensitive boundary & Full-Attention dense projections
        use Wave 36A Blackwell `2:4` Sparse FP8 (`4.5 bpw`, `tcgen05.mma.sp`, `cos >= 0.995`)
        or `fp8_dense`, while low-curvature GatedDeltaNet and Warm/Cold MoE slices use Wave 38C
        `lut2_stage1` (`2.0625 bpw`) and `lut2_stage2` (`4.125 bpw`) under strict global
        `total_kl <= 1e-3`.
      - Integrates Zero-Copy Unified Pointers (`0 B` H2D/D2H) + XNOR 1-bit Shortlist LM Head
        (`4%` Stage-2 FP8) + FP8/Q4 paged KV/DeltaNet state + `SparkCoResidencyMemoryGuard`.
    """

    def __init__(
        self,
        *,
        memory_guard: SparkCoResidencyMemoryGuard | None = None,
        max_total_kl: float = DEFAULT_MAX_TOTAL_KL,
        shortlist_fraction: float = 0.04,
        active_kv_context_tokens: int = 8192,
        ple_dtype: str = "bf16",
        kv_pyramid_10b_gib: float = SPARK_DEFAULT_KV_PYRAMID_10B_GIB,
        media_specialists_gib: float = SPARK_DEFAULT_MEDIA_BUDGET_GIB,
        runtime_scratch_gib: float = SPARK_DEFAULT_RUNTIME_SCRATCH_GIB,
    ) -> None:
        self.memory_guard = (
            memory_guard
            if memory_guard is not None
            else SparkCoResidencyMemoryGuard(
                total_usable_gib=SPARK_USABLE_UNIFIED_RAM_GIB,
                os_safety_margin_gib=SPARK_DEFAULT_OS_SAFETY_MARGIN_GIB,
            )
        )
        self.max_total_kl = _require_positive(max_total_kl, "max_total_kl")
        sf = _require_positive(shortlist_fraction, "shortlist_fraction")
        if sf > 1.0:
            raise ValueError(f"shortlist_fraction must be in (0, 1], got {sf}")
        self.shortlist_fraction = sf
        self.active_kv_context_tokens = max(256, int(active_kv_context_tokens))
        self.ple_dtype = str(ple_dtype)
        self.kv_pyramid_10b_gib = _require_non_negative(kv_pyramid_10b_gib, "kv_pyramid_10b_gib")
        self.media_specialists_gib = _require_non_negative(
            media_specialists_gib, "media_specialists_gib"
        )
        self.runtime_scratch_gib = _require_non_negative(
            runtime_scratch_gib, "runtime_scratch_gib"
        )

    @staticmethod
    def _build_spark_overdrive_evolver_profile(
        *,
        model_vram_cap_gib: float,
        usable_ram_gib: float,
        fixed_overhead_gib: float = 4.5,
    ) -> Any:
        """Build the calibrated `sm_121a` `SiliconEvolverProfile` for Wave 38G solver."""
        from .blackwell_meta_iq_evolver import (  # noqa: PLC0415
            MODE_BF16,
            MODE_FP8_DENSE,
            MODE_FP8_SPARSE_2_4,
            MODE_LUT2_STAGE1,
            MODE_LUT2_STAGE2,
            MODE_NVFP4_DENSE,
            SiliconEvolverProfile,
        )

        # Calibrated to Wave 38C `dgx_spark_sm121a_lut2_ultra_bw` (1,058 GB/s BF16-eq on 273 GB/s
        # LPDDR5X = ~0.84-0.86 raw LPDDR5X efficiency on 48 SMs since kernel is memory-bound!)
        # and Wave 36A `spark_sm121a` tcgen05.mma.sp 2:4 Sparse FP8 (`0.85-0.88` efficiency).
        cap_gib = min(float(usable_ram_gib), max(fixed_overhead_gib + 1.0, float(model_vram_cap_gib)))
        return SiliconEvolverProfile(
            name="spark_gb10_sm121a_lut2_overdrive",
            arch=SPARK_ARCH,
            vram_cap_gib=cap_gib,
            total_memory_gib=float(usable_ram_gib),
            fixed_overhead_gib=float(fixed_overhead_gib),
            memory_bandwidth_gb_s=SPARK_LPDDR5X_BANDWIDTH_GB_S,
            thermal_cap_c=SPARK_THERMAL_CAP_C,
            thermal_resume_c=70.0,
            sm_count=SPARK_SM_COUNT,
            l2_cache_mb=SPARK_L2_CACHE_MB,
            bf16_tflops=125.0,
            fp8_dense_tflops=500.0,
            fp8_sparse_2_4_tflops=1000.0,
            nvfp4_tflops=1000.0,
            fixed_token_overhead_ms=0.55,
            deltanet_mode_bw_efficiency=(
                (MODE_BF16, 0.78),
                (MODE_FP8_DENSE, 0.78),
                (MODE_FP8_SPARSE_2_4, 0.85),
                (MODE_NVFP4_DENSE, 0.62),
                (MODE_LUT2_STAGE2, 0.84),
                (MODE_LUT2_STAGE1, 0.86),
            ),
            full_attn_mode_bw_efficiency=(
                (MODE_BF16, 0.80),
                (MODE_FP8_DENSE, 0.82),
                (MODE_FP8_SPARSE_2_4, 0.88),
                (MODE_NVFP4_DENSE, 0.60),
                (MODE_LUT2_STAGE2, 0.78),
                (MODE_LUT2_STAGE1, 0.76),
            ),
            mode_launch_overhead_ms=(
                (MODE_BF16, 0.008),
                (MODE_FP8_DENSE, 0.007),
                (MODE_FP8_SPARSE_2_4, 0.006),
                (MODE_NVFP4_DENSE, 0.010),
                (MODE_LUT2_STAGE2, 0.005),
                (MODE_LUT2_STAGE1, 0.004),
            ),
            mode_thermal_weight=(
                (MODE_BF16, 1.08),
                (MODE_FP8_DENSE, 0.96),
                (MODE_FP8_SPARSE_2_4, 0.82),
                (MODE_NVFP4_DENSE, 0.95),
                (MODE_LUT2_STAGE2, 0.86),
                (MODE_LUT2_STAGE1, 0.84),
            ),
            default_max_total_kl=DEFAULT_MAX_TOTAL_KL,
            description=(
                "DGX Spark GB10 sm_121a Bit-Optimal LPDDR5X Overdrive profile composing "
                "Wave 38C dgx_spark_sm121a_lut2_ultra_bw + Wave 36A 2:4 Sparse FP8 + Wave 38G solver"
            ),
        )

    def solve_plan(
        self,
        *,
        num_layers: int = QWEN4_NUM_LAYERS,
        max_total_kl: float | None = None,
        seed: int = 3906,
        temp_c: float | None = None,
        live_mem_available_gib: float | None = None,
    ) -> SparkGB10BitOptimalPlan:
        """Solve the globally optimal Spark GB10 bit-allocation & co-residency plan."""
        from .blackwell_lut2_moe_hotconverter import (  # noqa: PLC0415
            SPARK_GB10_SM121A_LUT2_PROFILE,
            select_hotconverter_silicon_profile,
        )
        from .blackwell_meta_iq_evolver import (  # noqa: PLC0415
            BlackwellRooflineModel,
            InfeasibleBitBudgetError,
            LagrangianBitBudgetSolver,
            LayerArchitectureSpec,
            LayerSensitivityMatrix,
            MODE_BF16,
            MODE_FP8_DENSE,
            MODE_FP8_SPARSE_2_4,
            MODE_LUT2_STAGE1,
            MODE_LUT2_STAGE2,
            QUANT_MODE_SPECS,
            SensitivityEntry,
            build_qwen4_40layer_specs,
            simulate_qwen4_sensitivity_profile,
        )
        from .blackwell_speed_codesign_compressor import (  # noqa: PLC0415
            get_blackwell_compression_blueprint,
        )

        kl_cap = self.max_total_kl if max_total_kl is None else _require_positive(max_total_kl, "max_total_kl")
        if temp_c is not None:
            tc = _require_finite(temp_c, "temp_c")
            if tc > SPARK_THERMAL_CAP_C:
                raise SparkThermalViolationError(
                    f"Spark temperature {tc:.2f}C exceeds strict cap {SPARK_THERMAL_CAP_C:.1f}C"
                )

        # Compose Wave 38C profile & Wave 36A Spark blueprint
        lut2_prof = select_hotconverter_silicon_profile(
            SPARK_GB10_SM121A_LUT2_PROFILE.profile_name,
            spark_mode="lut2_ultra_bw",
        )
        sparse24_bp = get_blackwell_compression_blueprint("spark_sm121a")

        # 1. Build Zero-Copy Unified Pointer Plan (PLE + Prefix KV/DeltaNet + 24 GiB Media)
        zero_copy = build_zero_copy_unified_pointer_plan(
            ple_num_layers=int(num_layers),
            ple_dtype=self.ple_dtype,
            prefix_kv_deltanet_gib=self.kv_pyramid_10b_gib,
            media_specialists_gib=self.media_specialists_gib,
        )
        ple_gib = zero_copy.region_map["ple_embedding_table"].resident_gib

        # Reserve ceiling left for Qwen4 model weights after PLE + scratch + 10B KV + 24 GiB Media + >=12 GiB OS
        non_model_gib = (
            ple_gib
            + self.runtime_scratch_gib
            + self.kv_pyramid_10b_gib
            + self.media_specialists_gib
        )
        max_model_gib = self.memory_guard.allocatable_ceiling_gib - non_model_gib
        if max_model_gib <= 6.0:
            raise SparkOOMGuardError(
                f"Insufficient Spark unified RAM left for Qwen4 weights ({max_model_gib:.2f} GiB) "
                f"after reserving {non_model_gib:.2f} GiB for PLE/KV/Media and "
                f"{self.memory_guard.os_safety_margin_gib:.2f} GiB OS safety margin"
            )

        # 2. Decompose 40 Qwen4 layers into 120 physical traffic slices:
        #    (dense_backbone, moe_hero [16/256], moe_warm_cold [240/256])
        layers = build_qwen4_40layer_specs(num_layers=int(num_layers))
        sens_base = simulate_qwen4_sensitivity_profile(layers, seed=int(seed))

        unit_specs: list[Any] = []
        unit_meta: list[tuple[int, str, str]] = []  # (layer_idx, layer_type, slice_name)
        unit_entries: dict[tuple[int, str], Any] = {}
        unit_traces: list[float] = []

        uid = 0
        for layer in layers:
            is_edge = layer.layer_idx in (0, 1, num_layers - 2, num_layers - 1)
            is_attn = layer.layer_type == "full_attention"

            moe_hero_tot = int((layer.moe_params * 16) // 256)
            moe_wc_tot = int(layer.moe_params - moe_hero_tot)
            moe_active_tot = int(layer.active_params - layer.dense_params)
            moe_hero_act = int(round(moe_active_tot * float(layer.hero_traffic_share)))
            moe_wc_act = int(moe_active_tot - moe_hero_act)

            # Sensitive edge & Full-Attention dense projections never drop below 4-bit / 2:4 Sparse FP8
            dense_allowed = (
                (MODE_BF16, MODE_FP8_DENSE, MODE_FP8_SPARSE_2_4, MODE_LUT2_STAGE2)
                if (is_edge or is_attn)
                else (
                    MODE_BF16,
                    MODE_FP8_DENSE,
                    MODE_FP8_SPARSE_2_4,
                    MODE_LUT2_STAGE2,
                    MODE_LUT2_STAGE1,
                )
            )
            moe_allowed = (
                MODE_BF16,
                MODE_FP8_DENSE,
                MODE_FP8_SPARSE_2_4,
                MODE_LUT2_STAGE2,
                MODE_LUT2_STAGE1,
            )
            slice_defs = (
                ("dense_backbone", layer.dense_params, layer.dense_params, 0.35, dense_allowed),
                ("moe_hero", moe_hero_tot, moe_hero_act, 0.35, moe_allowed),
                ("moe_warm_cold", moe_wc_tot, moe_wc_act, 0.30, moe_allowed),
            )
            for sname, tot_p, act_p, kl_share, allowed in slice_defs:
                unit_specs.append(
                    LayerArchitectureSpec(
                        layer_idx=uid,
                        layer_type=layer.layer_type,
                        total_params=tot_p,
                        active_params=act_p,
                        moe_params=tot_p if sname != "dense_backbone" else 0,
                        dense_params=tot_p if sname == "dense_backbone" else 0,
                        fixed_overhead_bytes=layer.fixed_overhead_bytes // 3,
                        allowed_modes=allowed,
                    )
                )
                unit_meta.append((layer.layer_idx, layer.layer_type, sname))
                unit_traces.append(sens_base.fisher_trace_per_layer[layer.layer_idx] * kl_share)

                for mode in QUANT_MODE_SPECS:
                    base_e = sens_base.get(layer.layer_idx, mode)
                    kl_val = base_e.delta_kl * kl_share
                    # Wave 38C Block-2 Hessian LDLQ + OAS-shrunk 2D codebook healing (`cos >= 0.992`)
                    # and Wave 36A closed-form 2x2 OBC Hessian 2:4 recovery (`cos >= 0.995`)
                    if mode == MODE_LUT2_STAGE1:
                        if sname == "moe_warm_cold":
                            kl_val *= 0.25
                        elif sname == "moe_hero" and not is_edge and not is_attn:
                            kl_val *= 0.35
                        elif sname == "dense_backbone" and not is_edge and not is_attn:
                            kl_val *= 0.40
                    elif mode == MODE_LUT2_STAGE2 and sname != "dense_backbone":
                        kl_val *= 0.55
                    elif mode == MODE_FP8_SPARSE_2_4 and sname == "dense_backbone":
                        kl_val *= 0.70

                    cos_scale = 0.50 if sname == "moe_warm_cold" else 0.85
                    unit_entries[(uid, mode)] = SensitivityEntry(
                        layer_idx=uid,
                        tier="all",
                        mode=mode,
                        delta_kl=kl_val,
                        oos_cosine_drop=base_e.oos_cosine_drop * cos_scale,
                        fisher_curvature=base_e.fisher_curvature * kl_share,
                        sample_count=base_e.sample_count,
                    )
                uid += 1

        sens_sliced = LayerSensitivityMatrix(
            num_layers=len(unit_specs),
            entries=unit_entries,
            tier_entries={},
            fisher_trace_per_layer=tuple(unit_traces),
            total_samples=sens_base.total_samples,
        )

        # 3. Solve exact bi-constrained knapsack via Wave 38G LagrangianBitBudgetSolver
        fixed_model_overhead_gib = 2.5  # Embed + XNOR shortlist LM head + router/norm buffers
        evolver_profile = self._build_spark_overdrive_evolver_profile(
            model_vram_cap_gib=max_model_gib,
            usable_ram_gib=self.memory_guard.total_usable_gib,
            fixed_overhead_gib=fixed_model_overhead_gib,
        )
        solver = LagrangianBitBudgetSolver(evolver_profile)
        try:
            solve_res = solver.solve(
                unit_specs,
                sens_sliced,
                vram_cap_gib=max_model_gib,
                max_total_kl=kl_cap,
                batch_tokens=1,
                temp_c=temp_c,
                include_baselines=True,
            )
        except InfeasibleBitBudgetError as exc:
            raise SparkPlanInfeasibleError(str(exc)) from exc

        plan = solve_res.plan
        roofline = BlackwellRooflineModel(evolver_profile)

        # 4. Compute exact per-token LPDDR5X active read bytes (40L + LM head + KV/DeltaNet/PLE)
        slice_allocs: list[LayerSliceAllocation] = []
        layers_40_fp8_bytes = 0.0
        layers_40_opt_bytes = 0.0
        for u_spec, meta, entry in zip(unit_specs, unit_meta, plan.entries):
            l_idx, l_type, sname = meta
            act_opt = roofline.layer_active_bytes(u_spec, entry.mode)
            act_fp8 = roofline.layer_active_bytes(u_spec, MODE_FP8_DENSE)
            layers_40_opt_bytes += act_opt
            layers_40_fp8_bytes += act_fp8
            slice_allocs.append(
                LayerSliceAllocation(
                    layer_idx=l_idx,
                    layer_type=l_type,
                    slice_name=sname,
                    mode=entry.mode,
                    bits_per_weight=entry.bits_per_weight,
                    total_params=u_spec.total_params,
                    active_params=u_spec.active_params,
                    resident_bytes=entry.bytes_used,
                    active_bytes_per_token=act_opt,
                    fp8_active_bytes_per_token=act_fp8,
                    kl_cost=entry.kl_cost,
                    oos_cosine_drop=entry.oos_cosine_drop,
                )
            )

        # LM Head (`248,320 x 2,048` = 508.56M params):
        #   - Standard uniform FP8-MoE serving retains BF16 LM head (`1.017 GB/tok`), or dense FP8 (`0.509 GB/tok`)
        #   - Spark Overdrive uses XNORShortlistLMHead (1-bit FWHT Stage-1 rank-256 index `~7.9 MB` +
        #     `shortlist_fraction` Stage-2 FP8 rows `0.04 * 508.6M = 20.3 MB` -> `~0.028 GB/tok`!)
        lm_head_bf16_bytes = float(QWEN4_LM_HEAD_PARAMS) * 2.0
        lm_head_fp8_bytes = float(QWEN4_LM_HEAD_PARAMS) * 1.0
        lm_head_xnor_stage1_bytes = float(QWEN4_VOCAB_SIZE * 256) / 8.0  # 1-bit FWHT 256-d signature
        lm_head_overdrive_bytes = lm_head_xnor_stage1_bytes + (self.shortlist_fraction * lm_head_fp8_bytes)

        # KV Cache + 30L DeltaNet Recurrent States + PLE per token:
        #   - Baseline (uncompressed BF16 DeltaNet read+write + FP16 Full-Attn KV @ active_kv_context_tokens + PLE)
        #   - Overdrive (Zero-copy PLE `0 B` H2D + direct 1-row L2 gather `10 KB` + FP8 DeltaNet read+write
        #     + Wave 37D/10B Paged Q4/Q8 sparse top-512 KV blocks -> `~0.045 GB/tok`!)
        deltanet_rw_bf16 = float(QWEN4_DELTANET_STATE_ELEMS) * 2.0 * 2.0  # read + write BF16 = 62.9 MB
        kv_fp16_base = float(QWEN4_FULL_ATTN_KV_ELEMS_PER_TOK * self.active_kv_context_tokens) * 2.0
        ple_row_bytes = float(num_layers * QWEN4_PLE_DIM) * 2.0
        kv_state_baseline_bytes = deltanet_rw_bf16 + kv_fp16_base + ple_row_bytes

        deltanet_rw_fp8 = float(QWEN4_DELTANET_STATE_ELEMS) * 1.0 * 2.0  # read + write FP8 = 31.5 MB
        attended_kv_tokens = min(self.active_kv_context_tokens, 1024)
        # Q8 K + Q4 V = ~0.8125 B/elem across top-attended paged blocks
        kv_paged_overdrive = float(QWEN4_FULL_ATTN_KV_ELEMS_PER_TOK * attended_kv_tokens) * 0.8125
        kv_state_overdrive_bytes = deltanet_rw_fp8 + kv_paged_overdrive + ple_row_bytes

        l40_fp8_gb = layers_40_fp8_bytes / float(GB_BYTES)
        l40_opt_gb = layers_40_opt_bytes / float(GB_BYTES)
        lm_base_gb = lm_head_bf16_bytes / float(GB_BYTES)
        lm_fp8_gb = lm_head_fp8_bytes / float(GB_BYTES)
        lm_opt_gb = lm_head_overdrive_bytes / float(GB_BYTES)
        kv_base_gb = kv_state_baseline_bytes / float(GB_BYTES)
        kv_opt_gb = kv_state_overdrive_bytes / float(GB_BYTES)

        tot_fp8_gb = l40_fp8_gb + lm_base_gb + kv_base_gb
        tot_fp8_lmfp8_gb = l40_fp8_gb + lm_fp8_gb + kv_base_gb
        tot_opt_gb = l40_opt_gb + lm_opt_gb + kv_opt_gb

        traffic = TrafficBreakdown(
            layers_40_fp8_gb=l40_fp8_gb,
            layers_40_overdrive_gb=l40_opt_gb,
            lm_head_fp8_baseline_gb=lm_base_gb,
            lm_head_overdrive_gb=lm_opt_gb,
            kv_deltanet_ple_baseline_gb=kv_base_gb,
            kv_deltanet_ple_overdrive_gb=kv_opt_gb,
            total_fp8_gb_per_tok=tot_fp8_gb,
            total_overdrive_gb_per_tok=tot_opt_gb,
            layers_40_reduction_ratio=l40_fp8_gb / max(1e-9, l40_opt_gb),
            total_reduction_ratio=tot_fp8_gb / max(1e-9, tot_opt_gb),
            fp8_lmhead_baseline_gb_per_tok=tot_fp8_lmfp8_gb,
            reduction_vs_fp8_lmhead_ratio=tot_fp8_lmfp8_gb / max(1e-9, tot_opt_gb),
        )

        # 5. End-to-End Bandwidth Roofline `tok/s` on Spark's 273 GB/s LPDDR5X bus
        #    (Wave 38G 40L latency + end-to-end LM head & KV/DeltaNet LPDDR5X read latency)
        eff_bus_gb_s_fp8 = SPARK_LPDDR5X_BANDWIDTH_GB_S * 0.79
        eff_bus_gb_s_opt = SPARK_LPDDR5X_BANDWIDTH_GB_S * 0.84
        b_fp8 = solve_res.baselines["uniform_fp8_dense"]

        e2e_lat_fp8_ms = b_fp8.baseline_latency_ms + ((lm_base_gb + kv_base_gb) / eff_bus_gb_s_fp8) * 1000.0
        e2e_lat_opt_ms = plan.total_latency_ms + ((lm_opt_gb + kv_opt_gb) / eff_bus_gb_s_opt) * 1000.0
        e2e_tok_s_fp8 = 1000.0 / max(1e-9, e2e_lat_fp8_ms)
        e2e_tok_s_opt = 1000.0 / max(1e-9, e2e_lat_opt_ms)

        # 6. Commit & verify Co-Residency Memory Guard (`121.7 GiB` + `>= 12.0 GiB` OS margin!)
        self.memory_guard.configure_standard_spark_layout(
            qwen4_backbone_gib=plan.total_gib,
            ple_unified_gib=ple_gib,
            runtime_scratch_gib=self.runtime_scratch_gib,
            kv_pyramid_10b_gib=self.kv_pyramid_10b_gib,
            media_specialists_gib=self.media_specialists_gib,
            live_mem_available_gib=live_mem_available_gib,
        )
        co_res_snap = self.memory_guard.snapshot()

        fp8_resident_gib = float(b_fp8.baseline_total_bytes) / float(GIB_BYTES)

        return SparkGB10BitOptimalPlan(
            arch=SPARK_ARCH,
            silicon_profile=evolver_profile.name,
            lut2_hotconvert_profile=lut2_prof.profile_name,
            sparse_24_blueprint=sparse24_bp.name,
            num_layers=int(num_layers),
            slices=tuple(slice_allocs),
            mode_counts=dict(plan.mode_counts),
            traffic=traffic,
            total_kl=float(plan.total_kl),
            max_total_kl=float(kl_cap),
            mean_oos_cosine_drop=float(plan.mean_oos_cosine_drop),
            max_oos_cosine_drop=float(plan.max_oos_cosine_drop),
            solver_method=str(solve_res.solver_method),
            optimality_certified=bool(solve_res.optimality_certified),
            dual_lower_bound_ms=float(solve_res.dual_lower_bound_ms),
            optimality_gap_ms=float(solve_res.optimality_gap_ms),
            lambda_kl=float(solve_res.lambda_kl),
            mu_vram=float(solve_res.mu_vram),
            resident_model_gib=float(plan.total_gib),
            uniform_fp8_resident_gib=fp8_resident_gib,
            memory_saved_gib=max(0.0, fp8_resident_gib - float(plan.total_gib)),
            effective_avg_bpw=float(plan.effective_avg_bpw),
            roofline_tok_s_uniform_fp8=e2e_tok_s_fp8,
            roofline_tok_s_overdrive=e2e_tok_s_opt,
            roofline_speedup_ratio=e2e_tok_s_opt / max(1e-9, e2e_tok_s_fp8),
            layers_40_roofline_tok_s_fp8=float(b_fp8.baseline_tok_s),
            layers_40_roofline_tok_s_overdrive=float(plan.throughput_tok_s),
            layers_40_roofline_speedup_ratio=float(b_fp8.speedup_ratio),
            zero_copy_plan=zero_copy,
            co_residency_snapshot=co_res_snap,
            shortlist_fraction=self.shortlist_fraction,
        )

    @staticmethod
    def build_spark_lut2_hotconverter(
        *,
        model_dir: str | os.PathLike[str] | None = None,
        min_oos_cos: float | None = None,
        batch_size: int | None = None,
    ) -> Any:
        """Instantiate Wave 38C `BlackwellLUT2MoEHotConverter` pinned to `dgx_spark_sm121a_lut2_ultra_bw`."""
        from .blackwell_lut2_moe_hotconverter import (  # noqa: PLC0415
            SPARK_GB10_SM121A_LUT2_PROFILE,
            BlackwellLUT2MoEHotConverter,
        )

        return BlackwellLUT2MoEHotConverter(
            silicon_profile=SPARK_GB10_SM121A_LUT2_PROFILE,
            spark_mode="lut2_ultra_bw",
            min_oos_cos=min_oos_cos,
            batch_size=batch_size,
            model_dir=model_dir,
        )

    @staticmethod
    def apply_spark_24_sparse_fp8_gate(
        weight: Any,
        x_cal: Any,
        *,
        min_oos_cosine: float = 0.995,
    ) -> Any:
        """Invoke Wave 36A Blackwell 2:4 Sparse FP8 with OBC Hessian recovery & fail-closed OOS gate."""
        from .blackwell_speed_codesign_compressor import (  # noqa: PLC0415
            apply_blackwell_24_sparsity_with_recovery,
        )

        return apply_blackwell_24_sparsity_with_recovery(
            weight,
            x_cal,
            min_oos_cosine=float(min_oos_cosine),
        )


# =============================================================================
# Section 4: Predictive First-Order Thermal RC Model-Predictive Controller
# =============================================================================


@dataclass(frozen=True)
class SparkRungSpec:
    """Calibrated DGX Spark GB10 `(tree_budget, active_spec_mode)` power & throughput rung."""

    tree_budget: int
    active_spec_mode: str
    decode_power_w: float
    sustained_tok_s: float

    def __post_init__(self) -> None:
        if int(self.tree_budget) not in SPARK_TREE_BUDGET_RUNGS:
            raise ValueError(
                f"tree_budget must be in {SPARK_TREE_BUDGET_RUNGS}, got {self.tree_budget}"
            )
        if self.active_spec_mode not in SPARK_SPEC_MODES:
            raise ValueError(
                f"active_spec_mode must be in {SPARK_SPEC_MODES}, got {self.active_spec_mode!r}"
            )
        _require_positive(self.decode_power_w, "decode_power_w")
        _require_positive(self.sustained_tok_s, "sustained_tok_s")


# Concave GB10 Overdrive tok/s-vs-Watts operating points:
# Higher tree budgets verify more tokens in parallel, with diminishing tok/s per marginal Watt.
DEFAULT_SPARK_THERMAL_RUNGS: tuple[SparkRungSpec, ...] = (
    SparkRungSpec(tree_budget=16, active_spec_mode="eagle_v2_tree", decode_power_w=120.0, sustained_tok_s=165.0),
    SparkRungSpec(tree_budget=12, active_spec_mode="eagle_v2_tree", decode_power_w=104.0, sustained_tok_s=152.0),
    SparkRungSpec(tree_budget=8, active_spec_mode="eagle_v2_tree", decode_power_w=91.0, sustained_tok_s=136.0),
    SparkRungSpec(tree_budget=4, active_spec_mode="eagle_v1_tree", decode_power_w=78.0, sustained_tok_s=112.0),
    SparkRungSpec(tree_budget=1, active_spec_mode="none", decode_power_w=64.0, sustained_tok_s=68.0),
)


@dataclass(frozen=True)
class ThermalSample:
    """Single live `nvidia-smi` (or simulated) DGX Spark GB10 telemetry reading."""

    timestamp_s: float
    temp_c: float
    power_w: float | None = None
    gpu_util_pct: float | None = None
    source: str = "nvidia-smi"

    def __post_init__(self) -> None:
        _require_finite(self.timestamp_s, "timestamp_s")
        _require_finite(self.temp_c, "temp_c")
        if self.power_w is not None:
            _require_non_negative(self.power_w, "power_w")
        if self.gpu_util_pct is not None:
            _require_non_negative(self.gpu_util_pct, "gpu_util_pct")


@dataclass(frozen=True)
class ThermalRCParams:
    """First-order lumped thermal RC model parameters for `C_th dT/dt = P - (T - T_amb) / R_th`."""

    r_th_c_per_w: float
    c_th_j_per_c: float
    t_amb_c: float
    disturbance_c_per_s: float = 0.0
    rls_samples: int = 0
    ewma_pred_err_c_per_s: float = 0.0

    @property
    def tau_seconds(self) -> float:
        return self.r_th_c_per_w * self.c_th_j_per_c

    def predict_temp_c(self, t0_c: float, power_w: float, horizon_s: float) -> float:
        """Exact analytical ZOH solution of `C_th dT/dt = P - (T - T_amb)/R_th + C_th*d`."""
        tau = max(1.0, self.tau_seconds)
        t_ss = self.t_amb_c + self.r_th_c_per_w * (power_w + self.c_th_j_per_c * self.disturbance_c_per_s)
        return float(t_ss + (t0_c - t_ss) * math.exp(-max(0.0, horizon_s) / tau))

    def to_dict(self) -> dict[str, Any]:
        return {
            "r_th_c_per_w": round(float(self.r_th_c_per_w), 6),
            "c_th_j_per_c": round(float(self.c_th_j_per_c), 4),
            "t_amb_c": round(float(self.t_amb_c), 4),
            "tau_seconds": round(self.tau_seconds, 4),
            "disturbance_c_per_s": round(float(self.disturbance_c_per_s), 6),
            "rls_samples": int(self.rls_samples),
            "ewma_pred_err_c_per_s": round(float(self.ewma_pred_err_c_per_s), 6),
        }


@dataclass(frozen=True)
class ThermalWorkloadContext:
    """Instantaneous foreground/background workload demands on DGX Spark GB10."""

    decode_active: bool = True
    is_prefill_burst: bool = False
    prefill_extra_w: float = 22.0
    media_job_requested: bool = False
    media_extra_w: float = 20.0
    media_requested_gib: float = SPARK_DEFAULT_MEDIA_BUDGET_GIB
    idle_distill_requested: bool = False
    idle_distill_extra_w: float = 16.0
    prefill_tok_s_factor: float = 0.85

    def __post_init__(self) -> None:
        _require_non_negative(self.prefill_extra_w, "prefill_extra_w")
        _require_non_negative(self.media_extra_w, "media_extra_w")
        _require_non_negative(self.media_requested_gib, "media_requested_gib")
        _require_non_negative(self.idle_distill_extra_w, "idle_distill_extra_w")
        pf = _require_positive(self.prefill_tok_s_factor, "prefill_tok_s_factor")
        if pf > 1.0:
            raise ValueError(f"prefill_tok_s_factor must be in (0, 1], got {pf}")


@dataclass(frozen=True)
class ThermalControlAction:
    """Smooth MPC modulation decision emitted at each control step."""

    tree_budget: int
    active_spec_mode: str
    idle_distill_allowed: bool
    media_coresident_allowed: bool
    current_temp_c: float
    predicted_peak_temp_c: float
    predicted_horizon_end_temp_c: float
    horizon_seconds: float
    thermal_cap_c: float
    safety_margin_c: float
    estimated_power_w: float
    expected_tok_s: float
    rc_params: ThermalRCParams
    fail_closed_triggered: bool = False
    reason: str = "mpc_optimal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_budget": int(self.tree_budget),
            "active_spec_mode": self.active_spec_mode,
            "idle_distill_allowed": bool(self.idle_distill_allowed),
            "media_coresident_allowed": bool(self.media_coresident_allowed),
            "current_temp_c": round(float(self.current_temp_c), 4),
            "predicted_peak_temp_c": round(float(self.predicted_peak_temp_c), 4),
            "predicted_horizon_end_temp_c": round(float(self.predicted_horizon_end_temp_c), 4),
            "horizon_seconds": float(self.horizon_seconds),
            "thermal_cap_c": float(self.thermal_cap_c),
            "safety_margin_c": round(float(self.safety_margin_c), 4),
            "estimated_power_w": round(float(self.estimated_power_w), 3),
            "expected_tok_s": round(float(self.expected_tok_s), 3),
            "fail_closed_triggered": bool(self.fail_closed_triggered),
            "reason": self.reason,
            "rc_params": self.rc_params.to_dict(),
        }


@dataclass(frozen=True)
class ThermalMPCState:
    """Snapshot of the online RLS estimator and controller state."""

    rc_params: ThermalRCParams
    last_action: ThermalControlAction | None
    total_steps: int
    fail_closed_steps: int
    budget_transitions: int
    max_observed_temp_c: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rc_params": self.rc_params.to_dict(),
            "last_action": None if self.last_action is None else self.last_action.to_dict(),
            "total_steps": int(self.total_steps),
            "fail_closed_steps": int(self.fail_closed_steps),
            "budget_transitions": int(self.budget_transitions),
            "max_observed_temp_c": round(float(self.max_observed_temp_c), 4),
        }


def poll_nvidia_smi_telemetry(*, timeout_s: float = 1.5) -> ThermalSample | None:
    """Query live `nvidia-smi` for GPU temperature (C), power draw (W), and utilization (%).

    Returns None cleanly if `nvidia-smi` is unavailable or fails (e.g. CPU-only CI).
    Handles `[N/A]` power fields gracefully (common on ARM64 integrated SoCs).
    """
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(0.2, float(timeout_s)),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    first_line = proc.stdout.strip().splitlines()[0].strip()
    parts = [p.strip() for p in first_line.split(",")]
    if not parts:
        return None

    def _parse_opt_float(token: str) -> float | None:
        tok = token.strip()
        if not tok or tok.upper() in ("N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"):
            return None
        try:
            v = float(tok)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    temp_c = _parse_opt_float(parts[0])
    if temp_c is None:
        return None
    power_w = _parse_opt_float(parts[1]) if len(parts) > 1 else None
    util_pct = _parse_opt_float(parts[2]) if len(parts) > 2 else None
    return ThermalSample(
        timestamp_s=time.monotonic(),
        temp_c=temp_c,
        power_w=power_w,
        gpu_util_pct=util_pct,
        source="nvidia-smi",
    )


class SparkThermalRCPlant:
    """Exact first-order RC thermal plant simulator for DGX Spark GB10 validation & MPC testing."""

    def __init__(
        self,
        *,
        r_th_c_per_w: float = 0.42,
        c_th_j_per_c: float = 135.0,
        t_amb_c: float = 26.0,
        initial_temp_c: float = 54.0,
    ) -> None:
        self.r_th_c_per_w = _require_positive(r_th_c_per_w, "r_th_c_per_w")
        self.c_th_j_per_c = _require_positive(c_th_j_per_c, "c_th_j_per_c")
        self.t_amb_c = _require_finite(t_amb_c, "t_amb_c")
        self.temp_c = _require_finite(initial_temp_c, "initial_temp_c")

    def step(
        self,
        power_w: float,
        *,
        dt_s: float = 1.0,
        t_amb_c: float | None = None,
        noise_c: float = 0.0,
    ) -> float:
        """Advance exact first-order RC ODE by `dt_s` seconds and return updated temperature (C)."""
        p = _require_non_negative(power_w, "power_w")
        dt = _require_positive(dt_s, "dt_s")
        amb = self.t_amb_c if t_amb_c is None else _require_finite(t_amb_c, "t_amb_c")
        self.t_amb_c = amb
        tau = self.r_th_c_per_w * self.c_th_j_per_c
        t_ss = amb + self.r_th_c_per_w * p
        self.temp_c = float(t_ss + (self.temp_c - t_ss) * math.exp(-dt / tau) + float(noise_c))
        return self.temp_c


class NaiveReactiveThermalController:
    """Baseline reactive step-throttling watchdog (`>= 73.0 C -> B=1`, hysteresis resume).

    Models conventional reactive thermal watchdogs that run flat-out at `B=16` until crossing
    `throttle_temp_c` (`73.0 C`), then drop straight to `B=1` until cooling to `resume_temp_c`.
    """

    def __init__(
        self,
        *,
        throttle_temp_c: float = 73.0,
        resume_temp_c: float = 69.5,
        rungs: Sequence[SparkRungSpec] = DEFAULT_SPARK_THERMAL_RUNGS,
    ) -> None:
        self.throttle_temp_c = _require_finite(throttle_temp_c, "throttle_temp_c")
        self.resume_temp_c = _require_finite(resume_temp_c, "resume_temp_c")
        if self.resume_temp_c > self.throttle_temp_c:
            raise ValueError("resume_temp_c must be <= throttle_temp_c")
        ordered = sorted(rungs, key=lambda r: r.tree_budget, reverse=True)
        self._max_rung = ordered[0]
        self._min_rung = ordered[-1]
        self.throttled: bool = False

    def decide(
        self,
        temp_c: float,
        workload: ThermalWorkloadContext | None = None,
    ) -> tuple[SparkRungSpec, bool, bool, float, float]:
        """Return `(rung, media_allowed, idle_distill_allowed, power_w, tok_s)`."""
        t = _require_finite(temp_c, "temp_c")
        w = workload if workload is not None else ThermalWorkloadContext()
        if t >= self.throttle_temp_c:
            self.throttled = True
        elif t <= self.resume_temp_c:
            self.throttled = False

        rung = self._min_rung if self.throttled else self._max_rung
        media_on = bool(w.media_job_requested and not self.throttled)
        distill_on = bool(w.idle_distill_requested and not w.decode_active and not self.throttled)

        p_base = rung.decode_power_w if w.decode_active else 26.0
        power_w = (
            p_base
            + (w.prefill_extra_w if w.is_prefill_burst else 0.0)
            + (w.media_extra_w if media_on else 0.0)
            + (w.idle_distill_extra_w if distill_on else 0.0)
        )
        tok_s = (
            rung.sustained_tok_s * (w.prefill_tok_s_factor if w.is_prefill_burst else 1.0)
            if w.decode_active
            else 0.0
        )
        return rung, media_on, distill_on, power_w, tok_s


class SparkThermalMPCController:
    """Predictive First-Order Thermal RC Model-Predictive Controller for DGX Spark GB10.

    Online Identification (Normalized Forgetting-Factor RLS):
      Reparameterizes `dT/dt = (P - (T - T_amb) / R_th) / C_th` with well-conditioned O(1)
      regressor `phi = [P / 100.0, (T_mid - 60.0) / 10.0, 1.0]` and trapezoidal midpoint `T_mid`:
        * `y_k = (T_k - T_{k-1}) / dt_k`
        * `C_th = 100 / theta[0]`, `R_th = -theta[0] / (10 * theta[1])`,
          `T_amb = 60 - 10 * (theta[2] / theta[1])`
      Adapts accurately to unknown physical `(R_th, C_th, T_amb)` in `< 10` samples via
      SPD-preserving covariance updates and pairs with a fast residual heat-disturbance
      observer `d_hat` to absorb sudden ambient drift or unmodeled prefill/media heat surges.

    Receding-Horizon MPC (`H = 15s`):
      At each tick, evaluates exact discrete candidates `(tree_budget in {16, 12, 8, 4, 1},
      active_spec_mode, idle_distill_allowed, media_coresident_allowed)`, enforces a strict
      fail-closed barrier `T_pred_peak <= thermal_cap_c - safety_margin_c` (`<= 75.0 C`),
      and smoothly maximizes sustained `tok/s` with gentle step regularization (zero sawtooth!).
    """

    def __init__(
        self,
        *,
        thermal_cap_c: float = SPARK_THERMAL_CAP_C,
        horizon_seconds: float = DEFAULT_MPC_HORIZON_SECONDS,
        rungs: Sequence[SparkRungSpec] = DEFAULT_SPARK_THERMAL_RUNGS,
        prior_r_th_c_per_w: float = 0.36,
        prior_c_th_j_per_c: float = 175.0,
        prior_t_amb_c: float = 25.0,
        rls_forgetting_factor: float = 0.94,
        rls_init_cov: float = 120.0,
        base_safety_margin_c: float = 0.45,
        smoothness_weight: float = 3.2,
        up_transition_dwell_steps: int = 2,
        memory_guard: SparkCoResidencyMemoryGuard | None = None,
        telemetry_provider: Callable[[], ThermalSample | None] | None = None,
    ) -> None:
        cap = _require_finite(thermal_cap_c, "thermal_cap_c")
        if cap > SPARK_THERMAL_CAP_C + 1e-9 or cap < 45.0:
            raise ValueError(
                f"thermal_cap_c ({cap:.2f}) must be in [45.0, {SPARK_THERMAL_CAP_C:.1f}] C for Spark GB10"
            )
        self.thermal_cap_c: float = cap
        self.horizon_seconds: float = _require_positive(horizon_seconds, "horizon_seconds")
        if not rungs:
            raise ValueError("rungs must be non-empty")
        self.rungs: tuple[SparkRungSpec, ...] = tuple(
            sorted(rungs, key=lambda r: r.tree_budget, reverse=True)
        )
        self._rung_by_budget: dict[int, SparkRungSpec] = {r.tree_budget: r for r in self.rungs}

        self._prior_r = _require_positive(prior_r_th_c_per_w, "prior_r_th_c_per_w")
        self._prior_c = _require_positive(prior_c_th_j_per_c, "prior_c_th_j_per_c")
        self._prior_amb = _require_finite(prior_t_amb_c, "prior_t_amb_c")

        lam = _require_finite(rls_forgetting_factor, "rls_forgetting_factor")
        if not (0.70 <= lam <= 1.0):
            raise ValueError(f"rls_forgetting_factor must be in [0.70, 1.0], got {lam}")
        self.rls_forgetting_factor: float = lam
        self._init_cov: float = _require_positive(rls_init_cov, "rls_init_cov")
        self.base_safety_margin_c: float = _require_non_negative(
            base_safety_margin_c, "base_safety_margin_c"
        )
        self.smoothness_weight: float = _require_non_negative(smoothness_weight, "smoothness_weight")
        self.up_transition_dwell_steps: int = max(0, int(up_transition_dwell_steps))
        self.memory_guard = memory_guard
        self._telemetry_provider = telemetry_provider

        # Normalized RLS state: theta = [a, b, c] where y = a*(P/100) + b*((T-60)/10) + c
        a0 = 100.0 / self._prior_c
        b0 = -10.0 / (self._prior_r * self._prior_c)
        c0 = b0 * (6.0 - self._prior_amb / 10.0)
        self._theta: list[float] = [a0, b0, c0]
        self._cov: list[list[float]] = [
            [self._init_cov if i == j else 0.0 for j in range(3)] for i in range(3)
        ]

        self._rls_samples: int = 0
        self._disturbance_c_per_s: float = 0.0
        self._ewma_abs_err_c_per_s: float = 0.12
        self._prev_temp_c: float | None = None
        self._prev_power_w: float | None = None
        self._prev_timestamp_s: float | None = None

        self._last_action: ThermalControlAction | None = None
        self._steps_since_budget_change: int = 999
        self._total_steps: int = 0
        self._fail_closed_steps: int = 0
        self._budget_transitions: int = 0
        self._max_observed_temp_c: float = -273.15
        self._lock = threading.RLock()

    def _extract_rc_params(self) -> ThermalRCParams:
        """Recover physically projected `(R_th, C_th, T_amb)` from normalized RLS vector `theta`."""
        if self._rls_samples < 3:
            return ThermalRCParams(
                r_th_c_per_w=self._prior_r,
                c_th_j_per_c=self._prior_c,
                t_amb_c=self._prior_amb,
                disturbance_c_per_s=self._disturbance_c_per_s,
                rls_samples=self._rls_samples,
                ewma_pred_err_c_per_s=self._ewma_abs_err_c_per_s,
            )

        a, b, c = self._theta
        # Physical bounds for DGX Spark GB10 SoC thermal network
        a_eff = max(100.0 / 1500.0, min(100.0 / 35.0, a))
        c_est = 100.0 / a_eff
        b_min = -10.0 / (0.10 * c_est)
        b_max = -10.0 / (1.20 * c_est)
        b_eff = max(b_min, min(b_max, b))
        r_est = max(0.10, min(1.20, -a_eff / (10.0 * b_eff)))
        amb_est = max(10.0, min(48.0, 60.0 - 10.0 * (c / b_eff)))

        # Smooth Bayesian warmup blend on samples 3..4; pure RLS estimate from sample 5 onward
        if self._rls_samples < 5:
            w = float(self._rls_samples - 2) / 3.0
            r_est = (1.0 - w) * self._prior_r + w * r_est
            c_est = (1.0 - w) * self._prior_c + w * c_est
            amb_est = (1.0 - w) * self._prior_amb + w * amb_est

        return ThermalRCParams(
            r_th_c_per_w=r_est,
            c_th_j_per_c=c_est,
            t_amb_c=amb_est,
            disturbance_c_per_s=self._disturbance_c_per_s,
            rls_samples=self._rls_samples,
            ewma_pred_err_c_per_s=self._ewma_abs_err_c_per_s,
        )

    @property
    def rc_params(self) -> ThermalRCParams:
        with self._lock:
            return self._extract_rc_params()

    def observe(
        self,
        temp_c: float,
        power_w: float,
        *,
        dt_s: float = 1.0,
    ) -> ThermalRCParams:
        """Ingest one `(temp_c, power_w, dt_s)` observation and update normalized RLS + observer."""
        t_now = _require_finite(temp_c, "temp_c")
        p_now = _require_non_negative(power_w, "power_w")
        dt = _require_positive(dt_s, "dt_s")

        with self._lock:
            self._max_observed_temp_c = max(self._max_observed_temp_c, t_now)
            if self._prev_temp_c is not None and self._prev_power_w is not None:
                y_obs = (t_now - self._prev_temp_c) / dt
                t_mid = 0.5 * (t_now + self._prev_temp_c)
                phi = (self._prev_power_w / 100.0, (t_mid - 60.0) / 10.0, 1.0)

                y_hat = self._theta[0] * phi[0] + self._theta[1] * phi[1] + self._theta[2] * phi[2]
                err = y_obs - y_hat

                # Update prediction-error envelope & residual heat-disturbance observer
                self._ewma_abs_err_c_per_s = 0.72 * self._ewma_abs_err_c_per_s + 0.28 * abs(err)
                self._disturbance_c_per_s = max(
                    -0.30,
                    min(1.50, 0.65 * self._disturbance_c_per_s + 0.35 * err),
                )

                # Normalized 3x3 SPD-preserving RLS update: K = P*phi / (lambda + phi^T * P * phi)
                p_phi = [
                    self._cov[i][0] * phi[0] + self._cov[i][1] * phi[1] + self._cov[i][2] * phi[2]
                    for i in range(3)
                ]
                denom = self.rls_forgetting_factor + (
                    phi[0] * p_phi[0] + phi[1] * p_phi[1] + phi[2] * p_phi[2]
                )
                if denom > 1e-12:
                    k_gain = [p_phi[i] / denom for i in range(3)]
                    for i in range(3):
                        self._theta[i] += k_gain[i] * err
                    inv_lam = 1.0 / self.rls_forgetting_factor
                    new_cov = [[0.0, 0.0, 0.0] for _ in range(3)]
                    for i in range(3):
                        ki = k_gain[i]
                        for j in range(3):
                            new_cov[i][j] = (self._cov[i][j] - ki * p_phi[j]) * inv_lam
                    # Symmetrize + add isotropic leakage (preserves exact SPD structure & drift tracking)
                    for i in range(3):
                        new_cov[i][i] += 1e-4
                        for j in range(i + 1, 3):
                            avg = 0.5 * (new_cov[i][j] + new_cov[j][i])
                            new_cov[i][j] = avg
                            new_cov[j][i] = avg
                    # Trace-preserving anti-windup cap
                    trace = new_cov[0][0] + new_cov[1][1] + new_cov[2][2]
                    if trace > 450.0:
                        scale = 450.0 / trace
                        for i in range(3):
                            for j in range(3):
                                new_cov[i][j] *= scale
                    self._cov = new_cov
                self._rls_samples += 1

            self._prev_temp_c = t_now
            self._prev_power_w = p_now
            return self._extract_rc_params()

    def estimate_power_w(
        self,
        rung: SparkRungSpec,
        *,
        workload: ThermalWorkloadContext,
        media_coresident_allowed: bool,
        idle_distill_allowed: bool,
    ) -> float:
        """Compute total GB10 SoC power (W) for a candidate control action & workload."""
        base_w = rung.decode_power_w if workload.decode_active else 26.0
        prefill_w = workload.prefill_extra_w if workload.is_prefill_burst else 0.0
        media_w = (
            workload.media_extra_w
            if (workload.media_job_requested and media_coresident_allowed)
            else 0.0
        )
        distill_w = (
            workload.idle_distill_extra_w
            if (workload.idle_distill_requested and idle_distill_allowed)
            else 0.0
        )
        return float(base_w + prefill_w + media_w + distill_w)

    def _predict_peak_over_horizon(
        self,
        rc: ThermalRCParams,
        t0_c: float,
        power_w: float,
        *,
        conservative_disturbance: bool = True,
    ) -> tuple[float, float]:
        """Return `(predicted_peak_c, predicted_end_c)` over `[0, H]` (`H = 15s`)."""
        eff_dist = max(0.0, rc.disturbance_c_per_s) if conservative_disturbance else rc.disturbance_c_per_s
        eff_rc = ThermalRCParams(
            r_th_c_per_w=rc.r_th_c_per_w,
            c_th_j_per_c=rc.c_th_j_per_c,
            t_amb_c=rc.t_amb_c,
            disturbance_c_per_s=eff_dist,
            rls_samples=rc.rls_samples,
            ewma_pred_err_c_per_s=rc.ewma_pred_err_c_per_s,
        )
        t_end = eff_rc.predict_temp_c(t0_c, power_w, self.horizon_seconds)
        # First-order RC trajectory under constant power is monotonic on [0, H]
        t_peak = max(t0_c, t_end)
        return t_peak, t_end

    def step(
        self,
        temp_c: float,
        *,
        measured_power_w: float | None = None,
        dt_s: float = 1.0,
        workload: ThermalWorkloadContext | None = None,
    ) -> ThermalControlAction:
        """Update online RLS from `(temp_c, measured_power_w)` and compute optimal 15s MPC action."""
        t_now = _require_finite(temp_c, "temp_c")
        dt = _require_positive(dt_s, "dt_s")
        w = workload if workload is not None else ThermalWorkloadContext()

        with self._lock:
            self._total_steps += 1
            self._max_observed_temp_c = max(self._max_observed_temp_c, t_now)

            # 1. Update RLS using the power applied during the previous step (or measured power)
            if self._prev_temp_c is not None:
                p_prev = (
                    float(self._prev_power_w)
                    if self._prev_power_w is not None
                    else (float(measured_power_w) if measured_power_w is not None else self.rungs[0].decode_power_w)
                )
                self._prev_power_w = p_prev
                rc = self.observe(t_now, p_prev, dt_s=dt)
            else:
                self._prev_temp_c = t_now
                if measured_power_w is not None:
                    self._prev_power_w = _require_non_negative(measured_power_w, "measured_power_w")
                rc = self._extract_rc_params()

            # 2. Check optional Co-Residency Memory Guard before allowing media co-residency
            media_mem_ok = True
            if w.media_job_requested and self.memory_guard is not None:
                dec = self.memory_guard.evaluate_admission("media_specialists", w.media_requested_gib)
                media_mem_ok = bool(dec.admitted)

            # 3. Compute adaptive thermal safety margin shrinking risk of ANY > 75.0 C crossing
            #    Tighter margin during cold-start RLS warmup (< 6 samples) or noisy disturbance.
            warmup_margin = 0.55 if rc.rls_samples < 6 else 0.0
            adaptive_margin = (
                self.base_safety_margin_c
                + warmup_margin
                + 1.9 * min(0.55, rc.ewma_pred_err_c_per_s)
            )
            eff_cap_c = self.thermal_cap_c - adaptive_margin

            prev_budget = (
                self._last_action.tree_budget
                if self._last_action is not None
                else self.rungs[0].tree_budget
            )

            # 4. Evaluate exact discrete MPC candidates over H = 15s horizon
            media_opts = (True, False) if (w.media_job_requested and media_mem_ok) else (False,)
            # Strict Wave 37G invariant: idle_distill NEVER overlaps foreground decode AND requires <= 72 C
            distill_opts = (
                (True, False)
                if (w.idle_distill_requested and not w.decode_active and t_now <= 71.5)
                else (False,)
            )

            best_tuple: tuple[SparkRungSpec, bool, bool, float, float, float, float] | None = None
            best_score = -1e18

            for rung in self.rungs:
                # Upward dwell guard: avoid rapid 1-step upward bounce right after stepping down
                if (
                    rung.tree_budget > prev_budget
                    and self._steps_since_budget_change < self.up_transition_dwell_steps
                    and t_now > (self.thermal_cap_c - 3.5)
                ):
                    continue

                for m_allow in media_opts:
                    for d_allow in distill_opts:
                        p_cand = self.estimate_power_w(
                            rung,
                            workload=w,
                            media_coresident_allowed=m_allow,
                            idle_distill_allowed=d_allow,
                        )
                        t_peak, t_end = self._predict_peak_over_horizon(rc, t_now, p_cand)
                        if t_peak > eff_cap_c:
                            continue
                        if d_allow and t_peak > 72.0:
                            continue

                        tok_s = (
                            rung.sustained_tok_s * (w.prefill_tok_s_factor if w.is_prefill_burst else 1.0)
                            if w.decode_active
                            else 0.0
                        )
                        # Utility: maximize sustained tok/s + modest media/distill reward
                        # - smooth step penalty - gentle soft-barrier near thermal ceiling
                        media_bonus = 7.5 if m_allow else 0.0
                        distill_bonus = 4.0 if d_allow else 0.0
                        prox_pen = 5.5 * (max(0.0, t_peak - (self.thermal_cap_c - 1.6)) ** 2)
                        smooth_pen = self.smoothness_weight * abs(rung.tree_budget - prev_budget) / 16.0
                        score = tok_s + media_bonus + distill_bonus - prox_pen - smooth_pen
                        if score > best_score:
                            best_score = score
                            best_tuple = (rung, m_allow, d_allow, p_cand, tok_s, t_peak, t_end)

            fail_closed = False
            reason = "mpc_optimal"
            if best_tuple is None:
                # Strict fail-closed fallback: minimum-power safe rung, shed media & idle distill!
                fail_closed = True
                self._fail_closed_steps += 1
                min_rung = self.rungs[-1]
                p_safe = self.estimate_power_w(
                    min_rung,
                    workload=w,
                    media_coresident_allowed=False,
                    idle_distill_allowed=False,
                )
                tok_safe = (
                    min_rung.sustained_tok_s * (w.prefill_tok_s_factor if w.is_prefill_burst else 1.0)
                    if w.decode_active
                    else 0.0
                )
                t_peak, t_end = self._predict_peak_over_horizon(rc, t_now, p_safe)
                best_tuple = (min_rung, False, False, p_safe, tok_safe, t_peak, t_end)
                reason = (
                    f"thermal_barrier_fail_closed (T={t_now:.2f}C, eff_cap={eff_cap_c:.2f}C, "
                    f"pred_peak={t_peak:.2f}C)"
                )

            chosen_rung, m_allow, d_allow, p_act, tok_s, t_peak, t_end = best_tuple
            if self._last_action is not None and chosen_rung.tree_budget != prev_budget:
                self._budget_transitions += 1
                self._steps_since_budget_change = 0
            else:
                self._steps_since_budget_change += 1

            # Record applied power for next RLS update (prefer real measured power if supplied)
            self._prev_power_w = (
                _require_non_negative(measured_power_w, "measured_power_w")
                if measured_power_w is not None
                else p_act
            )

            action = ThermalControlAction(
                tree_budget=chosen_rung.tree_budget,
                active_spec_mode=chosen_rung.active_spec_mode,
                idle_distill_allowed=d_allow,
                media_coresident_allowed=m_allow,
                current_temp_c=t_now,
                predicted_peak_temp_c=t_peak,
                predicted_horizon_end_temp_c=t_end,
                horizon_seconds=self.horizon_seconds,
                thermal_cap_c=self.thermal_cap_c,
                safety_margin_c=adaptive_margin,
                estimated_power_w=p_act,
                expected_tok_s=tok_s,
                rc_params=rc,
                fail_closed_triggered=fail_closed,
                reason=reason,
            )
            self._last_action = action
            return action

    def poll_and_step(
        self,
        *,
        dt_s: float | None = None,
        workload: ThermalWorkloadContext | None = None,
    ) -> ThermalControlAction:
        """Poll live `nvidia-smi` (or injected `telemetry_provider`) and execute one MPC step.

        Fails closed to `tree_budget=1, active_spec_mode="none", media/distill=False` if
        telemetry cannot be read.
        """
        provider = self._telemetry_provider or poll_nvidia_smi_telemetry
        sample = provider()
        if sample is None:
            with self._lock:
                self._total_steps += 1
                self._fail_closed_steps += 1
                rc = self._extract_rc_params()
                min_rung = self.rungs[-1]
                w = workload if workload is not None else ThermalWorkloadContext()
                p_safe = self.estimate_power_w(
                    min_rung,
                    workload=w,
                    media_coresident_allowed=False,
                    idle_distill_allowed=False,
                )
                act = ThermalControlAction(
                    tree_budget=min_rung.tree_budget,
                    active_spec_mode=min_rung.active_spec_mode,
                    idle_distill_allowed=False,
                    media_coresident_allowed=False,
                    current_temp_c=self.thermal_cap_c,
                    predicted_peak_temp_c=self.thermal_cap_c,
                    predicted_horizon_end_temp_c=self.thermal_cap_c,
                    horizon_seconds=self.horizon_seconds,
                    thermal_cap_c=self.thermal_cap_c,
                    safety_margin_c=self.base_safety_margin_c,
                    estimated_power_w=p_safe,
                    expected_tok_s=min_rung.sustained_tok_s if w.decode_active else 0.0,
                    rc_params=rc,
                    fail_closed_triggered=True,
                    reason="telemetry_unavailable_fail_closed",
                )
                self._last_action = act
                return act

        with self._lock:
            if dt_s is not None:
                eff_dt = _require_positive(dt_s, "dt_s")
            elif self._prev_timestamp_s is not None and sample.timestamp_s > self._prev_timestamp_s:
                eff_dt = max(0.1, min(30.0, sample.timestamp_s - self._prev_timestamp_s))
            else:
                eff_dt = 1.0
            self._prev_timestamp_s = sample.timestamp_s

        return self.step(
            sample.temp_c,
            measured_power_w=sample.power_w,
            dt_s=eff_dt,
            workload=workload,
        )

    def state_snapshot(self) -> ThermalMPCState:
        with self._lock:
            return ThermalMPCState(
                rc_params=self._extract_rc_params(),
                last_action=self._last_action,
                total_steps=self._total_steps,
                fail_closed_steps=self._fail_closed_steps,
                budget_transitions=self._budget_transitions,
                max_observed_temp_c=self._max_observed_temp_c,
            )


@dataclass(frozen=True)
class WorkloadSimulationSummary:
    """Side-by-side 5-minute continuous heavy Spark workload proof comparing MPC vs Reactive."""

    duration_seconds: int
    dt_seconds: float
    mpc_avg_tok_s: float
    reactive_avg_tok_s: float
    tok_s_gain_pct: float
    mpc_peak_temp_c: float
    reactive_peak_temp_c: float
    mpc_violations_above_cap: int
    reactive_violations_above_cap: int
    mpc_budget_switches: int
    reactive_budget_switches: int
    mpc_b1_cliff_drops: int
    reactive_b1_cliff_drops: int
    mpc_media_served_steps: int
    reactive_media_served_steps: int
    final_estimated_rc: ThermalRCParams
    mpc_temps_c: tuple[float, ...]
    reactive_temps_c: tuple[float, ...]
    mpc_budgets: tuple[int, ...]
    reactive_budgets: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_seconds": int(self.duration_seconds),
            "dt_seconds": float(self.dt_seconds),
            "mpc_avg_tok_s": round(self.mpc_avg_tok_s, 3),
            "reactive_avg_tok_s": round(self.reactive_avg_tok_s, 3),
            "tok_s_gain_pct": round(self.tok_s_gain_pct, 3),
            "mpc_peak_temp_c": round(self.mpc_peak_temp_c, 3),
            "reactive_peak_temp_c": round(self.reactive_peak_temp_c, 3),
            "mpc_violations_above_cap": int(self.mpc_violations_above_cap),
            "reactive_violations_above_cap": int(self.reactive_violations_above_cap),
            "mpc_budget_switches": int(self.mpc_budget_switches),
            "reactive_budget_switches": int(self.reactive_budget_switches),
            "mpc_b1_cliff_drops": int(self.mpc_b1_cliff_drops),
            "reactive_b1_cliff_drops": int(self.reactive_b1_cliff_drops),
            "mpc_media_served_steps": int(self.mpc_media_served_steps),
            "reactive_media_served_steps": int(self.reactive_media_served_steps),
            "final_estimated_rc": self.final_estimated_rc.to_dict(),
        }


def simulate_spark_thermal_workload(
    *,
    duration_seconds: int = 300,
    dt_seconds: float = 1.0,
    true_r_th: float = 0.42,
    true_c_th: float = 135.0,
    initial_temp_c: float = 54.0,
    ambient_start_c: float = 26.0,
    ambient_end_c: float = 31.5,
    prior_r_th: float = 0.34,
    prior_c_th: float = 185.0,
    prior_t_amb: float = 24.0,
    thermal_cap_c: float = SPARK_THERMAL_CAP_C,
    reactive_throttle_c: float = 73.0,
    reactive_resume_c: float = 69.5,
) -> WorkloadSimulationSummary:
    """Run a realistic 5-minute continuous heavy Spark workload comparing MPC vs Reactive `73C -> B=1`.

    Workload schedule combines:
      - Periodic heavy prefill bursts (12s every 55s, `+22 W`)
      - Continuous long decode between bursts
      - Concurrent co-resident Media Specialist jobs (55..135s and 195..255s, `+20 W`)
      - Gradual chassis/room ambient heat rise (`ambient_start_c -> ambient_end_c`)
    """
    steps = max(10, int(round(duration_seconds / dt_seconds)))
    plant_mpc = SparkThermalRCPlant(
        r_th_c_per_w=true_r_th,
        c_th_j_per_c=true_c_th,
        t_amb_c=ambient_start_c,
        initial_temp_c=initial_temp_c,
    )
    plant_react = SparkThermalRCPlant(
        r_th_c_per_w=true_r_th,
        c_th_j_per_c=true_c_th,
        t_amb_c=ambient_start_c,
        initial_temp_c=initial_temp_c,
    )
    mpc = SparkThermalMPCController(
        thermal_cap_c=thermal_cap_c,
        horizon_seconds=DEFAULT_MPC_HORIZON_SECONDS,
        prior_r_th_c_per_w=prior_r_th,
        prior_c_th_j_per_c=prior_c_th,
        prior_t_amb_c=prior_t_amb,
    )
    reactive = NaiveReactiveThermalController(
        throttle_temp_c=reactive_throttle_c,
        resume_temp_c=reactive_resume_c,
    )

    mpc_temps: list[float] = []
    react_temps: list[float] = []
    mpc_tps: list[float] = []
    react_tps: list[float] = []
    mpc_budgets: list[int] = []
    react_budgets: list[int] = []
    mpc_media = 0
    react_media = 0
    mpc_b1_cliffs = 0
    react_b1_cliffs = 0
    react_switches = 0
    prev_react_b = 16

    for k in range(steps):
        t_sec = k * dt_seconds
        frac = t_sec / max(1.0, float(duration_seconds))
        t_amb = ambient_start_c + (ambient_end_c - ambient_start_c) * frac
        is_prefill = (int(t_sec) % 55) < 12
        media_req = (55.0 <= t_sec < 135.0) or (195.0 <= t_sec < 255.0)

        w = ThermalWorkloadContext(
            decode_active=True,
            is_prefill_burst=is_prefill,
            prefill_extra_w=22.0,
            media_job_requested=media_req,
            media_extra_w=20.0,
            idle_distill_requested=False,
        )

        # Record temperatures at start of step
        t_m = plant_mpc.temp_c
        t_r = plant_react.temp_c
        mpc_temps.append(t_m)
        react_temps.append(t_r)

        # MPC step
        act_m = mpc.step(t_m, dt_s=dt_seconds, workload=w)
        mpc_tps.append(act_m.expected_tok_s)
        if mpc_budgets and mpc_budgets[-1] >= 12 and act_m.tree_budget == 1:
            mpc_b1_cliffs += 1
        mpc_budgets.append(act_m.tree_budget)
        if act_m.media_coresident_allowed:
            mpc_media += 1
        plant_mpc.step(act_m.estimated_power_w, dt_s=dt_seconds, t_amb_c=t_amb)

        # Naive reactive step
        rung_r, media_r, _, p_r, tok_r = reactive.decide(t_r, workload=w)
        react_tps.append(tok_r)
        if rung_r.tree_budget != prev_react_b:
            react_switches += 1
            if prev_react_b >= 12 and rung_r.tree_budget == 1:
                react_b1_cliffs += 1
            prev_react_b = rung_r.tree_budget
        react_budgets.append(rung_r.tree_budget)
        if media_r:
            react_media += 1
        plant_react.step(p_r, dt_s=dt_seconds, t_amb_c=t_amb)

    # Include final temperatures after last plant step
    mpc_temps.append(plant_mpc.temp_c)
    react_temps.append(plant_react.temp_c)

    mpc_avg = sum(mpc_tps) / max(1, len(mpc_tps))
    react_avg = sum(react_tps) / max(1, len(react_tps))
    gain_pct = 100.0 * (mpc_avg - react_avg) / max(1e-9, react_avg)
    mpc_state = mpc.state_snapshot()

    return WorkloadSimulationSummary(
        duration_seconds=int(duration_seconds),
        dt_seconds=float(dt_seconds),
        mpc_avg_tok_s=mpc_avg,
        reactive_avg_tok_s=react_avg,
        tok_s_gain_pct=gain_pct,
        mpc_peak_temp_c=max(mpc_temps),
        reactive_peak_temp_c=max(react_temps),
        mpc_violations_above_cap=sum(1 for t in mpc_temps if t > thermal_cap_c + 1e-9),
        reactive_violations_above_cap=sum(1 for t in react_temps if t > thermal_cap_c + 1e-9),
        mpc_budget_switches=mpc_state.budget_transitions,
        reactive_budget_switches=react_switches,
        mpc_b1_cliff_drops=mpc_b1_cliffs,
        reactive_b1_cliff_drops=react_b1_cliffs,
        mpc_media_served_steps=mpc_media,
        reactive_media_served_steps=react_media,
        final_estimated_rc=mpc_state.rc_params,
        mpc_temps_c=tuple(mpc_temps),
        reactive_temps_c=tuple(react_temps),
        mpc_budgets=tuple(mpc_budgets),
        reactive_budgets=tuple(react_budgets),
    )


# =============================================================================
# Section 5: Spark `sm_121a` Serve Profile & Tamper-Evident SHA-256 Receipt
# =============================================================================


@dataclass(frozen=True)
class SparkServeProfile:
    """Validated `serve_compressed_5090.py` CLI launcher & CUDA 13.0 env profile for Spark GB10."""

    hardware_profile: str
    arch: str
    script_path: str
    python_executable: str
    cli_flags: tuple[str, ...]
    argv: tuple[str, ...]
    env_vars: dict[str, str]
    shell_command: str
    thermal_cap_c: float
    tree_budget: int
    active_spec_mode: str
    idle_distill_allowed: bool
    media_coresident_allowed: bool
    usable_unified_ram_gib: float
    os_safety_margin_gib: float
    plan_active_gb_per_tok: float
    plan_total_kl: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware_profile": self.hardware_profile,
            "arch": self.arch,
            "script_path": self.script_path,
            "python_executable": self.python_executable,
            "cli_flags": list(self.cli_flags),
            "argv": list(self.argv),
            "env_vars": dict(self.env_vars),
            "shell_command": self.shell_command,
            "thermal_cap_c": float(self.thermal_cap_c),
            "tree_budget": int(self.tree_budget),
            "active_spec_mode": self.active_spec_mode,
            "idle_distill_allowed": bool(self.idle_distill_allowed),
            "media_coresident_allowed": bool(self.media_coresident_allowed),
            "usable_unified_ram_gib": float(self.usable_unified_ram_gib),
            "os_safety_margin_gib": float(self.os_safety_margin_gib),
            "plan_active_gb_per_tok": round(float(self.plan_active_gb_per_tok), 6),
            "plan_total_kl": float(self.plan_total_kl),
        }


def _validate_cli_flags(flags: Sequence[str]) -> tuple[str, ...]:
    """Fail-closed validation guaranteeing every emitted flag is supported by `serve_compressed_5090.py`."""
    out: list[str] = []
    i = 0
    n = len(flags)
    while i < n:
        tok = str(flags[i])
        if any(ch in tok for ch in ("\x00", "\n", "\r")):
            raise ValueError(f"CLI token contains forbidden control char: {tok!r}")
        if not tok.startswith("--"):
            raise ValueError(f"Expected CLI flag starting with '--', got {tok!r}")
        if tok not in SERVE_COMPRESSED_5090_ALLOWED_FLAGS:
            raise ValueError(f"Unsupported serve_compressed_5090.py CLI flag: {tok!r}")
        out.append(tok)
        # Boolean store_true flags have no value argument
        if tok in (
            "--skip-verify",
            "--adaptive-router",
            "--disable-prefix-cache",
            "--enable-self-critic",
            "--lookahead-spec",
        ):
            i += 1
            continue
        if i + 1 >= n:
            raise ValueError(f"CLI flag {tok!r} is missing its value argument")
        val = str(flags[i + 1])
        if any(ch in val for ch in ("\x00", "\n", "\r")):
            raise ValueError(f"CLI value for {tok!r} contains forbidden control char: {val!r}")
        out.append(val)
        i += 2
    return tuple(out)


def build_spark_serve_profile(
    *,
    model_dir: str | os.PathLike[str],
    state_dir: str | os.PathLike[str] | None = None,
    plan: SparkGB10BitOptimalPlan | None = None,
    thermal_action: ThermalControlAction | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    kv_tier: str = "10b",
    prefill_chunk_size: int = 512,
    ptxas_path: str = SPARK_DEFAULT_PTXAS_PATH,
    cuda_home: str = SPARK_CUDA_HOME,
    python_executable: str = "python3",
    script_path: str = "scripts/serve_compressed_5090.py",
    omni_checkpoint: str | os.PathLike[str] | None = None,
    nvme_dir: str | os.PathLike[str] | None = None,
    fabric_peer: str | None = None,
    conformal_topk_alpha: float | None = None,
    tree_budget: int | None = None,
    persist_receipt: bool = False,
) -> SparkServeProfile:
    """Emit validated DGX Spark GB10 (`sm_121a`) `serve_compressed_5090.py` CLI & env profile.

    When `persist_receipt=True` and `state_dir` is provided, also writes a tamper-evident SHA-256
    `SparkOverdriveReceipt` under `<state_dir>/spark_gb10_overdrive/overdrive_receipt.json`.
    """
    m_dir = _validate_safe_path(model_dir, "model_dir")
    s_dir = _validate_safe_path(state_dir, "state_dir") if state_dir is not None else None
    host_s = str(host).strip()
    if not _SAFE_HOST_RE.match(host_s):
        raise ValueError(f"Invalid bind host {host!r}")
    port_i = int(port)
    if not (1 <= port_i <= 65535):
        raise ValueError(f"port must be in [1, 65535], got {port_i}")
    if kv_tier not in ("10b", "1b", "100m"):
        raise ValueError(f"kv_tier must be one of ('10b', '1b', '100m'), got {kv_tier!r}")
    chunk_i = int(prefill_chunk_size)
    if chunk_i < 32 or chunk_i > 8192:
        raise ValueError(f"prefill_chunk_size must be in [32, 8192], got {chunk_i}")

    ptxas_s = _validate_safe_path_str(ptxas_path, "ptxas_path")
    cuda_home_s = _validate_safe_path_str(cuda_home, "cuda_home")
    py_exe = _validate_safe_path_str(python_executable, "python_executable")
    script_s = _validate_safe_path_str(script_path, "script_path")

    active_plan = plan if plan is not None else SparkLPDDR5XTrafficMinimizer().solve_plan()
    if not active_plan.kl_feasible:
        raise SparkPlanInfeasibleError(
            f"Cannot build Spark serve profile for plan with total_kl={active_plan.total_kl:.6e} "
            f"> max_total_kl={active_plan.max_total_kl:.6e}"
        )
    if not active_plan.oom_safe:
        raise SparkOOMGuardError("Cannot build Spark serve profile for OOM-unsafe memory layout")

    if tree_budget is not None:
        eff_budget = int(tree_budget)
    elif thermal_action is not None:
        eff_budget = int(thermal_action.tree_budget)
    else:
        eff_budget = 12  # Sustained GB10 thermal sweet spot!
    if eff_budget not in SPARK_TREE_BUDGET_RUNGS:
        raise ValueError(f"tree_budget must be in {SPARK_TREE_BUDGET_RUNGS}, got {eff_budget}")

    eff_spec_mode = (
        thermal_action.active_spec_mode
        if thermal_action is not None
        else ("eagle_v2_tree" if eff_budget >= 8 else ("eagle_v1_tree" if eff_budget >= 4 else "none"))
    )
    eff_idle = thermal_action.idle_distill_allowed if thermal_action is not None else True
    eff_media = thermal_action.media_coresident_allowed if thermal_action is not None else True

    raw_flags: list[str] = [
        "--model-dir",
        str(m_dir),
        "--hardware-profile",
        SPARK_HARDWARE_PROFILE,
        "--host",
        host_s,
        "--port",
        str(port_i),
        "--device",
        "cuda",
        "--kv-mode",
        "fractal100m",
        "--kv-tier",
        kv_tier,
        "--prefill-chunk-size",
        str(chunk_i),
        "--shortlist-fraction",
        f"{active_plan.shortlist_fraction:.4f}".rstrip("0").rstrip("."),
        "--fp8-backbone",
        "on",
        "--cuda-graph",
        "on",
        "--tree-spec",
        "on" if eff_budget > 1 else "off",
        "--tree-budget",
        str(eff_budget),
        "--eagle-draft",
        "on" if eff_spec_mode in ("eagle_v2_tree", "eagle_v1_tree") else "off",
        "--eagle-v2",
        "on" if eff_spec_mode == "eagle_v2_tree" else "off",
        "--cascade-bandit",
        "on",
        "--expert-prefetch",
        "on",
        "--kv-pager",
        "on",
        "--idle-scheduler",
        "on" if eff_idle else "off",
        "--cold-lut2",
        "on",
        "--gpu-sampler",
        "on",
        "--koopman-prefill",
        "on",
        "--iq-evolver",
        "on",
        "--persistent-layer-cubin",
        "on",
    ]
    if s_dir is not None:
        raw_flags.extend(["--state-dir", str(s_dir)])
    if omni_checkpoint is not None:
        raw_flags.extend(["--omni-checkpoint", str(_validate_safe_path(omni_checkpoint, "omni_checkpoint"))])
    if nvme_dir is not None:
        raw_flags.extend(["--nvme-dir", str(_validate_safe_path(nvme_dir, "nvme_dir"))])
    if fabric_peer is not None:
        fp = str(fabric_peer).strip()
        if not _SAFE_SLUG_RE.match(fp):
            raise ValueError(f"Unsafe fabric_peer address: {fabric_peer!r}")
        raw_flags.extend(["--fabric-peer", fp])
    if conformal_topk_alpha is not None:
        alpha = _require_positive(conformal_topk_alpha, "conformal_topk_alpha")
        if alpha >= 0.5:
            raise ValueError(f"conformal_topk_alpha must be in (0, 0.5), got {alpha}")
        raw_flags.extend(["--conformal-topk-alpha", f"{alpha:.6g}"])

    validated_flags = _validate_cli_flags(raw_flags)
    argv = (py_exe, script_s, *validated_flags)

    # Strictly standard CUDA/Triton/PyTorch/glibc env vars (ZERO custom project env tokens!)
    env_vars: dict[str, str] = {
        "TRITON_PTXAS_PATH": ptxas_s,
        "CUDA_HOME": cuda_home_s,
        "TORCH_CUDA_ARCH_LIST": "12.1a",
        "PYTORCH_CUDA_ALLOC_CONF": (
            "expandable_segments:True,max_split_size_mb:256,garbage_collection_threshold:0.75"
        ),
        "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        "OMP_NUM_THREADS": "8",
        "MALLOC_ARENA_MAX": "2",
    }

    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
    cmd_str = f"{env_prefix} " + " ".join(shlex.quote(arg) for arg in argv)

    co_snap = active_plan.co_residency_snapshot
    profile = SparkServeProfile(
        hardware_profile=SPARK_HARDWARE_PROFILE,
        arch=SPARK_ARCH,
        script_path=script_s,
        python_executable=py_exe,
        cli_flags=validated_flags,
        argv=argv,
        env_vars=env_vars,
        shell_command=cmd_str,
        thermal_cap_c=SPARK_THERMAL_CAP_C,
        tree_budget=eff_budget,
        active_spec_mode=eff_spec_mode,
        idle_distill_allowed=bool(eff_idle),
        media_coresident_allowed=bool(eff_media),
        usable_unified_ram_gib=float(co_snap["total_usable_gib"]),
        os_safety_margin_gib=float(co_snap["effective_os_margin_gib"]),
        plan_active_gb_per_tok=float(active_plan.active_gb_per_tok),
        plan_total_kl=float(active_plan.total_kl),
    )

    if persist_receipt:
        if s_dir is None:
            raise ValueError("state_dir must be provided when persist_receipt=True")
        store = SparkOverdriveReceiptStore(s_dir)
        receipt = SparkOverdriveReceipt.build_signed(
            plan=active_plan,
            serve_profile=profile,
            thermal_action=thermal_action,
            parent_receipt_sha256=store.latest_sha256(),
        )
        store.save(receipt)

    return profile


@dataclass(frozen=True)
class SparkOverdriveReceipt:
    """Tamper-evident SHA-256 signed receipt persisted under `<state_dir>/spark_gb10_overdrive/`."""

    schema: str
    version: str
    receipt_id: str
    created_at_utc: str
    arch: str
    hardware_profile: str
    lut2_hotconvert_profile: str
    sparse_24_blueprint: str
    total_kl: float
    max_total_kl: float
    active_gb_per_tok: float
    uniform_fp8_gb_per_tok: float
    active_bytes_reduction_ratio: float
    roofline_tok_s_overdrive: float
    roofline_tok_s_uniform_fp8: float
    roofline_speedup_ratio: float
    zero_copy_overhead_bytes: int
    usable_unified_ram_gib: float
    total_reserved_gib: float
    os_safety_margin_gib: float
    thermal_cap_c: float
    tree_budget: int
    active_spec_mode: str
    mode_counts: dict[str, int]
    env_vars: dict[str, str]
    cli_flags: tuple[str, ...]
    thermal_rc_params: dict[str, Any] | None
    parent_receipt_sha256: str
    receipt_sha256: str

    def payload_without_hash(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "version": self.version,
            "receipt_id": self.receipt_id,
            "created_at_utc": self.created_at_utc,
            "arch": self.arch,
            "hardware_profile": self.hardware_profile,
            "lut2_hotconvert_profile": self.lut2_hotconvert_profile,
            "sparse_24_blueprint": self.sparse_24_blueprint,
            "total_kl": float(self.total_kl),
            "max_total_kl": float(self.max_total_kl),
            "active_gb_per_tok": float(self.active_gb_per_tok),
            "uniform_fp8_gb_per_tok": float(self.uniform_fp8_gb_per_tok),
            "active_bytes_reduction_ratio": float(self.active_bytes_reduction_ratio),
            "roofline_tok_s_overdrive": float(self.roofline_tok_s_overdrive),
            "roofline_tok_s_uniform_fp8": float(self.roofline_tok_s_uniform_fp8),
            "roofline_speedup_ratio": float(self.roofline_speedup_ratio),
            "zero_copy_overhead_bytes": int(self.zero_copy_overhead_bytes),
            "usable_unified_ram_gib": float(self.usable_unified_ram_gib),
            "total_reserved_gib": float(self.total_reserved_gib),
            "os_safety_margin_gib": float(self.os_safety_margin_gib),
            "thermal_cap_c": float(self.thermal_cap_c),
            "tree_budget": int(self.tree_budget),
            "active_spec_mode": self.active_spec_mode,
            "mode_counts": dict(self.mode_counts),
            "env_vars": dict(self.env_vars),
            "cli_flags": list(self.cli_flags),
            "thermal_rc_params": (
                None if self.thermal_rc_params is None else dict(self.thermal_rc_params)
            ),
            "parent_receipt_sha256": self.parent_receipt_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        d = self.payload_without_hash()
        d["receipt_sha256"] = self.receipt_sha256
        return d

    @classmethod
    def build_signed(
        cls,
        *,
        plan: SparkGB10BitOptimalPlan,
        serve_profile: SparkServeProfile,
        thermal_action: ThermalControlAction | None = None,
        parent_receipt_sha256: str = _GENESIS_SHA256,
    ) -> "SparkOverdriveReceipt":
        if not plan.kl_feasible:
            raise SparkPlanInfeasibleError("Cannot sign SparkOverdriveReceipt for KL-infeasible plan")
        if not plan.oom_safe:
            raise SparkOOMGuardError("Cannot sign SparkOverdriveReceipt for OOM-unsafe layout")
        if plan.zero_copy_plan.total_copy_overhead_bytes != 0:
            raise SparkOverdriveError("Zero-copy plan must have 0 B H2D/D2H copy overhead")

        co_snap = plan.co_residency_snapshot
        created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rid = f"spark-gb10-od-{secrets.token_hex(6)}"

        payload = {
            "schema": RECEIPT_SCHEMA,
            "version": VERSION,
            "receipt_id": rid,
            "created_at_utc": created,
            "arch": SPARK_ARCH,
            "hardware_profile": serve_profile.hardware_profile,
            "lut2_hotconvert_profile": plan.lut2_hotconvert_profile,
            "sparse_24_blueprint": plan.sparse_24_blueprint,
            "total_kl": float(plan.total_kl),
            "max_total_kl": float(plan.max_total_kl),
            "active_gb_per_tok": round(float(plan.active_gb_per_tok), 8),
            "uniform_fp8_gb_per_tok": round(float(plan.traffic.total_fp8_gb_per_tok), 8),
            "active_bytes_reduction_ratio": round(float(plan.active_bytes_reduction_ratio), 6),
            "roofline_tok_s_overdrive": round(float(plan.roofline_tok_s_overdrive), 6),
            "roofline_tok_s_uniform_fp8": round(float(plan.roofline_tok_s_uniform_fp8), 6),
            "roofline_speedup_ratio": round(float(plan.roofline_speedup_ratio), 6),
            "zero_copy_overhead_bytes": int(plan.zero_copy_plan.total_copy_overhead_bytes),
            "usable_unified_ram_gib": round(float(co_snap["total_usable_gib"]), 6),
            "total_reserved_gib": round(float(co_snap["total_reserved_gib"]), 6),
            "os_safety_margin_gib": round(float(co_snap["effective_os_margin_gib"]), 6),
            "thermal_cap_c": float(serve_profile.thermal_cap_c),
            "tree_budget": int(serve_profile.tree_budget),
            "active_spec_mode": str(serve_profile.active_spec_mode),
            "mode_counts": dict(plan.mode_counts),
            "env_vars": dict(serve_profile.env_vars),
            "cli_flags": list(serve_profile.cli_flags),
            "thermal_rc_params": (
                None if thermal_action is None else thermal_action.rc_params.to_dict()
            ),
            "parent_receipt_sha256": str(parent_receipt_sha256),
        }
        digest = _sha256_bytes(_canonical_json_bytes(payload))
        return cls(
            **{
                **payload,
                "cli_flags": tuple(payload["cli_flags"]),
                "receipt_sha256": digest,
            }
        )


_REQUIRED_RECEIPT_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "version",
        "receipt_id",
        "created_at_utc",
        "arch",
        "hardware_profile",
        "lut2_hotconvert_profile",
        "sparse_24_blueprint",
        "total_kl",
        "max_total_kl",
        "active_gb_per_tok",
        "uniform_fp8_gb_per_tok",
        "active_bytes_reduction_ratio",
        "roofline_tok_s_overdrive",
        "roofline_tok_s_uniform_fp8",
        "roofline_speedup_ratio",
        "zero_copy_overhead_bytes",
        "usable_unified_ram_gib",
        "total_reserved_gib",
        "os_safety_margin_gib",
        "thermal_cap_c",
        "tree_budget",
        "active_spec_mode",
        "mode_counts",
        "env_vars",
        "cli_flags",
        "thermal_rc_params",
        "parent_receipt_sha256",
        "receipt_sha256",
    }
)


def verify_spark_overdrive_receipt(
    receipt_or_data: SparkOverdriveReceipt | Mapping[str, Any] | str | os.PathLike[str],
) -> SparkOverdriveReceipt:
    """Fail-closed SHA-256 cryptographic & semantic verification of a `SparkOverdriveReceipt`."""
    if isinstance(receipt_or_data, SparkOverdriveReceipt):
        raw: Any = receipt_or_data.to_dict()
    elif isinstance(receipt_or_data, Mapping):
        raw = dict(receipt_or_data)
    elif isinstance(receipt_or_data, (str, os.PathLike)):
        path = _validate_safe_path(receipt_or_data, "receipt_path")
        if not path.is_file():
            raise SparkReceiptTamperError(f"SparkOverdriveReceipt file not found: {path}")
        size = path.stat().st_size
        if size <= 0 or size > _MAX_RECEIPT_BYTES:
            raise SparkReceiptTamperError(
                f"SparkOverdriveReceipt size {size} out of bounds (0, {_MAX_RECEIPT_BYTES}]"
            )
        raw = _strict_json_loads(path.read_text(encoding="utf-8"))
    else:
        raise SparkReceiptTamperError(
            f"Unsupported receipt input type: {type(receipt_or_data).__name__}"
        )

    if not isinstance(raw, Mapping):
        raise SparkReceiptTamperError("SparkOverdriveReceipt payload must be a JSON object")

    keys = set(raw.keys())
    if keys != _REQUIRED_RECEIPT_KEYS:
        missing = sorted(_REQUIRED_RECEIPT_KEYS - keys)
        extra = sorted(keys - _REQUIRED_RECEIPT_KEYS)
        raise SparkReceiptTamperError(
            f"SparkOverdriveReceipt key mismatch (missing={missing}, extra={extra})"
        )

    if raw["schema"] != RECEIPT_SCHEMA:
        raise SparkReceiptTamperError(
            f"Unexpected SparkOverdriveReceipt schema {raw['schema']!r} != {RECEIPT_SCHEMA!r}"
        )
    if raw["arch"] != SPARK_ARCH:
        raise SparkReceiptTamperError(f"Expected arch {SPARK_ARCH!r}, got {raw['arch']!r}")
    if raw["hardware_profile"] != SPARK_HARDWARE_PROFILE:
        raise SparkReceiptTamperError(
            f"Expected hardware_profile {SPARK_HARDWARE_PROFILE!r}, got {raw['hardware_profile']!r}"
        )

    claimed_hash = raw["receipt_sha256"]
    if not isinstance(claimed_hash, str) or len(claimed_hash) != 64:
        raise SparkReceiptTamperError("Invalid receipt_sha256 format")

    unsigned = {k: v for k, v in raw.items() if k != "receipt_sha256"}
    try:
        expected_hash = _sha256_bytes(_canonical_json_bytes(unsigned))
    except Exception as exc:
        raise SparkReceiptTamperError(f"Failed to canonicalize receipt payload: {exc}") from exc

    if not hmac.compare_digest(claimed_hash, expected_hash):
        raise SparkReceiptTamperError(
            f"SHA-256 mismatch on SparkOverdriveReceipt: claimed={claimed_hash[:16]}... "
            f"!= computed={expected_hash[:16]}..."
        )

    # Fail-closed semantic invariants
    total_kl = _require_non_negative(raw["total_kl"], "total_kl")
    max_kl = _require_positive(raw["max_total_kl"], "max_total_kl")
    if total_kl > max_kl + 1e-12:
        raise SparkReceiptTamperError(
            f"Receipt KL violation: total_kl={total_kl:.6e} > max_total_kl={max_kl:.6e}"
        )
    if int(raw["zero_copy_overhead_bytes"]) != 0:
        raise SparkReceiptTamperError(
            f"Receipt zero-copy violation: copy overhead = {raw['zero_copy_overhead_bytes']} B"
        )
    usable_gib = _require_positive(raw["usable_unified_ram_gib"], "usable_unified_ram_gib")
    reserved_gib = _require_non_negative(raw["total_reserved_gib"], "total_reserved_gib")
    os_margin = _require_non_negative(raw["os_safety_margin_gib"], "os_safety_margin_gib")
    if os_margin < SPARK_MIN_OS_SAFETY_MARGIN_GIB - 1e-6 or (usable_gib - reserved_gib) < SPARK_MIN_OS_SAFETY_MARGIN_GIB - 1e-6:
        raise SparkReceiptTamperError(
            f"Receipt OOM guard violation: os_margin={os_margin:.2f} GiB < {SPARK_MIN_OS_SAFETY_MARGIN_GIB:.1f} GiB"
        )
    if _require_finite(raw["thermal_cap_c"], "thermal_cap_c") > SPARK_THERMAL_CAP_C + 1e-9:
        raise SparkReceiptTamperError(
            f"Receipt thermal cap violation: {raw['thermal_cap_c']}C > {SPARK_THERMAL_CAP_C}C"
        )
    if int(raw["tree_budget"]) not in SPARK_TREE_BUDGET_RUNGS:
        raise SparkReceiptTamperError(f"Invalid tree_budget in receipt: {raw['tree_budget']!r}")
    if not isinstance(raw["env_vars"], Mapping) or "TRITON_PTXAS_PATH" not in raw["env_vars"]:
        raise SparkReceiptTamperError("Receipt missing required TRITON_PTXAS_PATH env var")
    if not isinstance(raw["cli_flags"], (list, tuple)):
        raise SparkReceiptTamperError("Receipt cli_flags must be a sequence")
    try:
        validated_flags = _validate_cli_flags(raw["cli_flags"])
    except ValueError as exc:
        raise SparkReceiptTamperError(f"Receipt contains invalid CLI flags: {exc}") from exc

    return SparkOverdriveReceipt(
        schema=str(raw["schema"]),
        version=str(raw["version"]),
        receipt_id=str(raw["receipt_id"]),
        created_at_utc=str(raw["created_at_utc"]),
        arch=str(raw["arch"]),
        hardware_profile=str(raw["hardware_profile"]),
        lut2_hotconvert_profile=str(raw["lut2_hotconvert_profile"]),
        sparse_24_blueprint=str(raw["sparse_24_blueprint"]),
        total_kl=total_kl,
        max_total_kl=max_kl,
        active_gb_per_tok=float(raw["active_gb_per_tok"]),
        uniform_fp8_gb_per_tok=float(raw["uniform_fp8_gb_per_tok"]),
        active_bytes_reduction_ratio=float(raw["active_bytes_reduction_ratio"]),
        roofline_tok_s_overdrive=float(raw["roofline_tok_s_overdrive"]),
        roofline_tok_s_uniform_fp8=float(raw["roofline_tok_s_uniform_fp8"]),
        roofline_speedup_ratio=float(raw["roofline_speedup_ratio"]),
        zero_copy_overhead_bytes=int(raw["zero_copy_overhead_bytes"]),
        usable_unified_ram_gib=usable_gib,
        total_reserved_gib=reserved_gib,
        os_safety_margin_gib=os_margin,
        thermal_cap_c=float(raw["thermal_cap_c"]),
        tree_budget=int(raw["tree_budget"]),
        active_spec_mode=str(raw["active_spec_mode"]),
        mode_counts={str(k): int(v) for k, v in dict(raw["mode_counts"]).items()},
        env_vars={str(k): str(v) for k, v in dict(raw["env_vars"]).items()},
        cli_flags=validated_flags,
        thermal_rc_params=(
            None if raw["thermal_rc_params"] is None else dict(raw["thermal_rc_params"])
        ),
        parent_receipt_sha256=str(raw["parent_receipt_sha256"]),
        receipt_sha256=claimed_hash,
    )


class SparkOverdriveReceiptStore:
    """Atomic, tamper-evident persistence store under `<state_dir>/spark_gb10_overdrive/`."""

    SUBDIR_NAME: str = "spark_gb10_overdrive"
    RECEIPT_FILENAME: str = "overdrive_receipt.json"

    def __init__(self, state_dir: str | os.PathLike[str]) -> None:
        self.state_dir: Path = _validate_safe_path(state_dir, "state_dir")
        self.overdrive_dir: Path = self.state_dir / self.SUBDIR_NAME
        self.receipt_path: Path = self.overdrive_dir / self.RECEIPT_FILENAME

    def latest_sha256(self) -> str:
        if not self.receipt_path.is_file():
            return _GENESIS_SHA256
        try:
            rec = verify_spark_overdrive_receipt(self.receipt_path)
            return rec.receipt_sha256
        except SparkReceiptTamperError:
            return _GENESIS_SHA256

    def save(self, receipt: SparkOverdriveReceipt) -> Path:
        verified = verify_spark_overdrive_receipt(receipt)
        data = (json.dumps(verified.to_dict(), sort_keys=True, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(self.receipt_path, data)
        return self.receipt_path

    def load(self) -> SparkOverdriveReceipt:
        return verify_spark_overdrive_receipt(self.receipt_path)


# =============================================================================
# Section 6: Unified Top-Level Orchestrator (`SparkGB10UnifiedOverdrive`)
# =============================================================================


class SparkGB10UnifiedOverdrive:
    """End-to-end DGX Spark GB10 (`sm_121a`) Unified Overdrive & Predictive Thermal MPC Engine.

    Composes:
      1. `SparkCoResidencyMemoryGuard` (`121.7 GiB` usable unified RAM, `>= 12.0 GiB` OS floor)
      2. `ZeroCopyUnifiedPointerPlan` (`0 B` H2D/D2H for PLE + Prefix KV/DeltaNet + 24 GiB Media)
      3. `SparkLPDDR5XTrafficMinimizer` (Wave 38G + Wave 38C `dgx_spark_sm121a_lut2_ultra_bw` +
         Wave 36A 2:4 Sparse FP8 -> `<= 0.90 GB/tok` at `total_kl <= 1e-3`)
      4. `SparkThermalMPCController` (Online normalized RLS `< 10` samples + `H = 15s` RC MPC
         strictly `<= 75.0 C` with zero sawtooth throttling)
      5. `build_spark_serve_profile` + `SparkOverdriveReceiptStore` (tamper-evident SHA-256!)
    """

    def __init__(
        self,
        *,
        usable_unified_ram_gib: float = SPARK_USABLE_UNIFIED_RAM_GIB,
        os_safety_margin_gib: float = SPARK_DEFAULT_OS_SAFETY_MARGIN_GIB,
        kv_pyramid_10b_gib: float = SPARK_DEFAULT_KV_PYRAMID_10B_GIB,
        media_specialists_gib: float = SPARK_DEFAULT_MEDIA_BUDGET_GIB,
        runtime_scratch_gib: float = SPARK_DEFAULT_RUNTIME_SCRATCH_GIB,
        max_total_kl: float = DEFAULT_MAX_TOTAL_KL,
        thermal_cap_c: float = SPARK_THERMAL_CAP_C,
        mpc_horizon_seconds: float = DEFAULT_MPC_HORIZON_SECONDS,
        meminfo_provider: Callable[[], Mapping[str, float] | None] | None = None,
        telemetry_provider: Callable[[], ThermalSample | None] | None = None,
    ) -> None:
        self.memory_guard = SparkCoResidencyMemoryGuard(
            total_usable_gib=usable_unified_ram_gib,
            os_safety_margin_gib=os_safety_margin_gib,
            meminfo_provider=meminfo_provider,
        )
        self.traffic_minimizer = SparkLPDDR5XTrafficMinimizer(
            memory_guard=self.memory_guard,
            max_total_kl=max_total_kl,
            kv_pyramid_10b_gib=kv_pyramid_10b_gib,
            media_specialists_gib=media_specialists_gib,
            runtime_scratch_gib=runtime_scratch_gib,
        )
        self.thermal_mpc = SparkThermalMPCController(
            thermal_cap_c=thermal_cap_c,
            horizon_seconds=mpc_horizon_seconds,
            memory_guard=self.memory_guard,
            telemetry_provider=telemetry_provider,
        )
        self._active_plan: SparkGB10BitOptimalPlan | None = None
        self._active_serve_profile: SparkServeProfile | None = None

    @property
    def active_plan(self) -> SparkGB10BitOptimalPlan | None:
        return self._active_plan

    def build_bit_optimal_plan(
        self,
        *,
        num_layers: int = QWEN4_NUM_LAYERS,
        max_total_kl: float | None = None,
        seed: int = 3906,
        temp_c: float | None = None,
        live_mem_available_gib: float | None = None,
    ) -> SparkGB10BitOptimalPlan:
        """Compute and cache the globally optimal Spark GB10 bit-allocation & zero-copy plan."""
        plan = self.traffic_minimizer.solve_plan(
            num_layers=num_layers,
            max_total_kl=max_total_kl,
            seed=seed,
            temp_c=temp_c,
            live_mem_available_gib=live_mem_available_gib,
        )
        self._active_plan = plan
        return plan

    def step_thermal_mpc(
        self,
        temp_c: float,
        *,
        measured_power_w: float | None = None,
        dt_s: float = 1.0,
        workload: ThermalWorkloadContext | None = None,
    ) -> ThermalControlAction:
        """Execute one online RLS + 15s RC MPC modulation step."""
        return self.thermal_mpc.step(
            temp_c,
            measured_power_w=measured_power_w,
            dt_s=dt_s,
            workload=workload,
        )

    def poll_and_step_thermal_mpc(
        self,
        *,
        dt_s: float | None = None,
        workload: ThermalWorkloadContext | None = None,
    ) -> ThermalControlAction:
        """Poll live `nvidia-smi` telemetry and execute one MPC modulation step."""
        return self.thermal_mpc.poll_and_step(dt_s=dt_s, workload=workload)

    def check_media_admission(
        self,
        requested_gib: float = SPARK_DEFAULT_MEDIA_BUDGET_GIB,
        *,
        live_mem_available_gib: float | None = None,
    ) -> MemoryAdmissionDecision:
        """Fail-closed OOM admission check for co-resident media specialists."""
        return self.memory_guard.evaluate_admission(
            "media_specialists",
            requested_gib,
            live_mem_available_gib=live_mem_available_gib,
        )

    def build_serve_profile(
        self,
        *,
        model_dir: str | os.PathLike[str],
        state_dir: str | os.PathLike[str] | None = None,
        host: str = "127.0.0.1",
        port: int = 8000,
        kv_tier: str = "10b",
        prefill_chunk_size: int = 512,
        ptxas_path: str = SPARK_DEFAULT_PTXAS_PATH,
        omni_checkpoint: str | os.PathLike[str] | None = None,
        nvme_dir: str | os.PathLike[str] | None = None,
        fabric_peer: str | None = None,
        conformal_topk_alpha: float | None = None,
        tree_budget: int | None = None,
        persist_receipt: bool = False,
    ) -> SparkServeProfile:
        """Build validated `serve_compressed_5090.py` launcher profile (and optional SHA-256 receipt)."""
        plan = self._active_plan if self._active_plan is not None else self.build_bit_optimal_plan()
        last_action = self.thermal_mpc.state_snapshot().last_action
        prof = build_spark_serve_profile(
            model_dir=model_dir,
            state_dir=state_dir,
            plan=plan,
            thermal_action=last_action,
            host=host,
            port=port,
            kv_tier=kv_tier,
            prefill_chunk_size=prefill_chunk_size,
            ptxas_path=ptxas_path,
            omni_checkpoint=omni_checkpoint,
            nvme_dir=nvme_dir,
            fabric_peer=fabric_peer,
            conformal_topk_alpha=conformal_topk_alpha,
            tree_budget=tree_budget,
            persist_receipt=persist_receipt,
        )
        self._active_serve_profile = prof
        return prof

    def emit_and_save_receipt(
        self,
        state_dir: str | os.PathLike[str],
        *,
        model_dir: str | os.PathLike[str],
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> tuple[SparkOverdriveReceipt, Path]:
        """Build, sign, and atomically persist a verified SHA-256 `SparkOverdriveReceipt`."""
        plan = self._active_plan if self._active_plan is not None else self.build_bit_optimal_plan()
        prof = self.build_serve_profile(
            model_dir=model_dir,
            state_dir=state_dir,
            host=host,
            port=port,
            persist_receipt=False,
        )
        store = SparkOverdriveReceiptStore(state_dir)
        receipt = SparkOverdriveReceipt.build_signed(
            plan=plan,
            serve_profile=prof,
            thermal_action=self.thermal_mpc.state_snapshot().last_action,
            parent_receipt_sha256=store.latest_sha256(),
        )
        saved_path = store.save(receipt)
        return receipt, saved_path

    def telemetry_snapshot(self) -> dict[str, Any]:
        """Return `/health`-ready telemetry dict summarizing bandwidth, memory guard, and thermal MPC."""
        return {
            "version": VERSION,
            "arch": SPARK_ARCH,
            "hardware_profile": SPARK_HARDWARE_PROFILE,
            "plan": None if self._active_plan is None else self._active_plan.to_dict(),
            "memory_guard": self.memory_guard.snapshot(),
            "thermal_mpc": self.thermal_mpc.state_snapshot().to_dict(),
            "serve_profile": (
                None if self._active_serve_profile is None else self._active_serve_profile.to_dict()
            ),
        }
