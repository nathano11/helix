"""Wave 38D: O(log L) Exact Associative Parallel-Scan GatedDeltaNet Prefill &
Composable Prefix Merkle-Tree Operator Memoization for 100K-10B Context Libraries.

Qwen4-35B-A3B has 30 GatedDeltaNet (`linear_attention`) layers out of 40. Standard
prefill steps sequentially chunk-by-chunk across L tokens (O(L) serial depth), and
whenever a user reorders or toggles books/sections in the context library, every
token after the first divergence is recomputed from scratch.

Because GatedDeltaNet's state recurrence on `S in R^{D_k x D_v}`:
    S_t = alpha_t * (I - beta_t k_t k_t^T) @ S_{t-1} + beta_t k_t v_t^T
        = A_t @ S_{t-1} + B_t
is an EXACT AFFINE OPERATOR, every chunk of C tokens collapses via batched Compact-WY
block-Householder inversion into a single exact affine transition `(A_c, B_c)`:
    S_out = A_c @ S_in + B_c
which obeys EXACT ASSOCIATIVITY under left composition:
    (A_2, B_2) o (A_1, B_1) = (A_2 @ A_1, A_2 @ B_1 + B_2).

Core Architecture:
  1. `AssociativeDeltaNetChunkScanner`:
       - Compresses ALL N_chunks chunks of length C (default C=64) into exact
         `(A_c [H, D_k, D_k], B_c [H, D_k, D_v])` in ONE parallel batched Compact-WY
         triangular-solve + GEMM stage (zero serial token loops inside chunks).
       - Composes N_chunks via work-efficient Blelloch parallel prefix scan in
         EXACT `ceil(log2(N_chunks))` parallel tree depth (10 levels for 1024 chunks =
         65,536 tokens) with strictly `N_chunks - 1` up-sweep compositions and
         `N_chunks - 1` down-sweep state applications.
       - Matches exact FP64 sequential token-by-token GatedDeltaNet recurrence to
         `max_abs_err < 1e-4` (typically `< 1e-5` in FP32, `< 1e-12` in FP64).

  2. `LibraryChunkOperatorCache` & `OnlineSpectralOperatorCompressor`:
       - Content-addressed SHA-256 Merkle operator cache keyed by
         `(book_id, chunk_tokens, layer_idx, model_fingerprint)`.
       - Pre-computes and caches `(A_book, B_book)` independently per book/section so
         reordering `[A, B, C] -> [A, C, B]` or toggling sections composes cached book
         operators directly onto prefix state `S_A` in ONE batched matmul (`< 0.5 ms`),
         skipping 100% of cached book token prefill FLOPs with exact mathematical parity.
       - Fast-learning online spectral low-rank compressor for cold `> 1M`-token books
         with strict spectral-energy gate `>= 0.999` and exact full-rank preservation
         for active needles.

  3. Dual-Silicon Budget, Thermal Guard & Atomic SHA-256 Persistence:
       - RTX 5090 (`sm_120a`): `<= 1.5 GiB` GPU operator cache + NVMe spill (`<= 82 C`).
       - DGX Spark (`sm_121a`): `<= 12.0 GiB` Unified RAM cache + NVMe spill (`<= 75 C`).
       - Tamper-evident atomic disk store under `<state_dir>/koopman_prefill_cache/`
         verified by SHA-256 manifest, file digest, and raw tensor byte digest.

Strictly lazy `torch` / `triton` imports: importing this module loads only the Python
standard library (zero top-level torch, triton, numpy, scipy, or transformers imports).
"""
from __future__ import annotations

from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import struct
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import torch

__all__ = [
    "VERSION",
    "MANIFEST_SCHEMA",
    "CACHE_SUBDIR_NAME",
    "QWEN4_TOTAL_LAYERS",
    "QWEN4_DELTANET_LAYERS",
    "QWEN4_FULL_ATTN_LAYERS",
    "QWEN4_DELTANET_LAYER_INDICES",
    "QWEN4_DELTANET_H_K",
    "QWEN4_DELTANET_H_V",
    "QWEN4_DELTANET_D_K",
    "QWEN4_DELTANET_D_V",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_L2_EPS",
    "MIN_SPECTRAL_ENERGY_THRESHOLD",
    "RTX5090_MAX_CACHE_BYTES",
    "SPARK_GB10_MAX_CACHE_BYTES",
    "KoopmanPrefillError",
    "KoopmanCacheBudgetError",
    "KoopmanIntegrityError",
    "KoopmanThermalGuardError",
    "KoopmanSpectralGateError",
    "is_triton_available",
    "triton_version",
    "KoopmanSiliconProfile",
    "RTX5090_KOOPMAN_PROFILE",
    "SPARK_GB10_KOOPMAN_PROFILE",
    "KOOPMAN_SILICON_PROFILES",
    "select_koopman_silicon_profile",
    "KoopmanRooflineEstimate",
    "estimate_koopman_prefill_roofline",
    "convert_deltanet_state_layout",
    "compose_affine_operators",
    "apply_affine_operator",
    "AffineChunkOperator",
    "ChunkScanTelemetry",
    "ChunkScanResult",
    "AssociativeDeltaNetChunkScanner",
    "SpectralCompressionConfig",
    "SpectralLowRankFactor",
    "CompressedAffineOperator",
    "OnlineSpectralRankStats",
    "OnlineSpectralOperatorCompressor",
    "compute_token_digest",
    "compute_merkle_root",
    "compute_chunk_operator_key",
    "compute_book_merkle_key",
    "compute_prefix_merkle_key",
    "CachedBookOperator",
    "PrefixStateEntry",
    "KoopmanDiskOperatorStore",
    "LibraryChunkOperatorCache",
    "BookSpec",
    "BookCompositionStep",
    "LibraryCompositionResult",
    "MultiLayerLibraryCompositionResult",
    "BlackwellKoopmanChunkPrefillEngine",
]

# =============================================================================
# Constants & Canonical Qwen4-35B-A3B Dimensions (Zero Heavy Imports)
# =============================================================================

VERSION: str = "wave38d-blackwell-koopman-chunk-prefill-v1"
MANIFEST_SCHEMA: str = "helix.koopman_prefill_operator.v1"
CACHE_SUBDIR_NAME: str = "koopman_prefill_cache"

QWEN4_TOTAL_LAYERS: int = 40
QWEN4_DELTANET_LAYERS: int = 30
QWEN4_FULL_ATTN_LAYERS: int = 10
QWEN4_DELTANET_LAYER_INDICES: tuple[int, ...] = tuple(
    i for i in range(QWEN4_TOTAL_LAYERS) if (i + 1) % 4 != 0
)
QWEN4_DELTANET_H_K: int = 16
QWEN4_DELTANET_H_V: int = 32
QWEN4_DELTANET_D_K: int = 128
QWEN4_DELTANET_D_V: int = 128

DEFAULT_CHUNK_SIZE: int = 64
DEFAULT_L2_EPS: float = 1e-6
MIN_SPECTRAL_ENERGY_THRESHOLD: float = 0.999

RTX5090_MAX_CACHE_BYTES: int = int(1.5 * (1024 ** 3))   # 1.5 GiB strict GPU cap
SPARK_GB10_MAX_CACHE_BYTES: int = 12 * (1024 ** 3)      # 12.0 GiB Unified RAM cap

# =============================================================================
# Strictly Lazy PyTorch & Triton Handles
# =============================================================================

_TORCH: Any = None
_TRITON: Any = None
_TL: Any = None
_TRITON_PROBED: bool = False
_TRITON_AVAILABLE: bool = False
_TRITON_VERSION: str | None = None
_TRITON_KERNELS: dict[str, Any] = {}


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


def _get_triton() -> tuple[Any, Any]:
    """Lazily probe and cache Triton + triton.language when installed."""
    global _TRITON, _TL, _TRITON_PROBED, _TRITON_AVAILABLE, _TRITON_VERSION
    if not _TRITON_PROBED:
        _TRITON_PROBED = True
        try:
            import triton as _tr  # type: ignore[import-not-found]  # noqa: PLC0415
            import triton.language as _tr_tl  # type: ignore[import-not-found]  # noqa: PLC0415

            _TRITON = _tr
            _TL = _tr_tl
            _TRITON_AVAILABLE = True
            _TRITON_VERSION = str(getattr(_tr, "__version__", "unknown"))
        except Exception:
            _TRITON = None
            _TL = None
            _TRITON_AVAILABLE = False
            _TRITON_VERSION = None
    return _TRITON, _TL


def is_triton_available() -> bool:
    """Return True iff Triton is installed and importable."""
    _get_triton()
    return _TRITON_AVAILABLE


def triton_version() -> str | None:
    """Return Triton version string if available, else None."""
    _get_triton()
    return _TRITON_VERSION


# =============================================================================
# Fail-Closed Exceptions
# =============================================================================


class KoopmanPrefillError(ValueError):
    """Base exception for Koopman associative chunk-prefill errors."""


class KoopmanCacheBudgetError(KoopmanPrefillError):
    """Raised when an operator cache request violates its strict silicon memory budget."""


class KoopmanIntegrityError(KoopmanPrefillError):
    """Raised when a persisted operator fails SHA-256, schema, path, or tensor checks."""


class KoopmanThermalGuardError(KoopmanPrefillError):
    """Raised when silicon temperature exceeds the fail-closed thermal ceiling."""


class KoopmanSpectralGateError(KoopmanPrefillError):
    """Raised when spectral low-rank compression violates the >= 0.999 energy gate."""


# =============================================================================
# Section 1: Dual-Silicon Profiles & Roofline Model (Zero Heavy Imports)
# =============================================================================


@dataclass(frozen=True)
class KoopmanSiliconProfile:
    """Dual-silicon budget, chunking, and thermal profile for Koopman prefill."""

    name: str
    arch: str
    device_label: str
    max_cache_gib: float
    nvme_spill_enabled: bool
    nvme_spill_max_gib: float
    chunk_size: int
    thermal_throttle_c: float
    thermal_cap_c: float
    is_unified_memory: bool
    memory_bandwidth_gb_s: float
    bf16_tensor_tflops: float
    fp32_tflops: float
    launch_overhead_us: float = 4.0

    def __post_init__(self) -> None:
        if not self.name or not self.arch:
            raise ValueError("name and arch must be non-empty")
        if self.max_cache_gib <= 0.0 or not math.isfinite(self.max_cache_gib):
            raise ValueError(f"max_cache_gib must be positive & finite, got {self.max_cache_gib!r}")
        if self.nvme_spill_max_gib < 0.0 or not math.isfinite(self.nvme_spill_max_gib):
            raise ValueError(f"nvme_spill_max_gib must be >= 0 & finite, got {self.nvme_spill_max_gib!r}")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size!r}")
        if not math.isfinite(self.thermal_throttle_c) or not math.isfinite(self.thermal_cap_c):
            raise ValueError("thermal thresholds must be finite")
        if self.thermal_throttle_c > self.thermal_cap_c:
            raise ValueError(
                f"thermal_throttle_c ({self.thermal_throttle_c}) > thermal_cap_c ({self.thermal_cap_c})"
            )
        if self.memory_bandwidth_gb_s <= 0.0 or self.bf16_tensor_tflops <= 0.0 or self.fp32_tflops <= 0.0:
            raise ValueError("Roofline bandwidth and TFLOP/s values must be > 0")

    @property
    def max_cache_bytes(self) -> int:
        return int(round(self.max_cache_gib * float(1024 ** 3)))

    @property
    def nvme_spill_max_bytes(self) -> int:
        return int(round(self.nvme_spill_max_gib * float(1024 ** 3)))

    def thermal_state(self, temp_c: float | None = None) -> dict[str, Any]:
        """Evaluate fail-closed thermal guard status for the active silicon."""
        if temp_c is None:
            return {
                "temp_c": None,
                "status": "nominal",
                "effective_chunk_size": self.chunk_size,
                "background_compression_allowed": True,
                "prefill_allowed": True,
            }
        t = float(temp_c)
        if not math.isfinite(t):
            raise ValueError(f"temp_c must be finite, got {temp_c!r}")
        if t < self.thermal_throttle_c:
            return {
                "temp_c": t,
                "status": "nominal",
                "effective_chunk_size": self.chunk_size,
                "background_compression_allowed": True,
                "prefill_allowed": True,
            }
        if t <= self.thermal_cap_c:
            return {
                "temp_c": t,
                "status": "throttled",
                "effective_chunk_size": max(16, self.chunk_size // 2),
                "background_compression_allowed": False,
                "prefill_allowed": True,
            }
        return {
            "temp_c": t,
            "status": "over_cap",
            "effective_chunk_size": max(16, self.chunk_size // 4),
            "background_compression_allowed": False,
            "prefill_allowed": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "device_label": self.device_label,
            "max_cache_gib": self.max_cache_gib,
            "max_cache_bytes": self.max_cache_bytes,
            "nvme_spill_enabled": self.nvme_spill_enabled,
            "nvme_spill_max_gib": self.nvme_spill_max_gib,
            "chunk_size": self.chunk_size,
            "thermal_throttle_c": self.thermal_throttle_c,
            "thermal_cap_c": self.thermal_cap_c,
            "is_unified_memory": self.is_unified_memory,
            "memory_bandwidth_gb_s": self.memory_bandwidth_gb_s,
            "bf16_tensor_tflops": self.bf16_tensor_tflops,
            "fp32_tflops": self.fp32_tflops,
        }


RTX5090_KOOPMAN_PROFILE = KoopmanSiliconProfile(
    name="rtx5090-sm120a-koopman-prefill",
    arch="sm_120a",
    device_label="RTX 5090 (Blackwell sm_120a, 32 GiB GDDR7)",
    max_cache_gib=1.5,
    nvme_spill_enabled=True,
    nvme_spill_max_gib=64.0,
    chunk_size=64,
    thermal_throttle_c=79.0,
    thermal_cap_c=82.0,
    is_unified_memory=False,
    memory_bandwidth_gb_s=1792.0,
    bf16_tensor_tflops=419.0,
    fp32_tflops=104.8,
    launch_overhead_us=3.5,
)

SPARK_GB10_KOOPMAN_PROFILE = KoopmanSiliconProfile(
    name="spark-gb10-sm121a-koopman-prefill",
    arch="sm_121a",
    device_label="DGX Spark GB10 (Blackwell sm_121a, 128 GiB Unified LPDDR5X)",
    max_cache_gib=12.0,
    nvme_spill_enabled=True,
    nvme_spill_max_gib=128.0,
    chunk_size=64,
    thermal_throttle_c=72.0,
    thermal_cap_c=75.0,
    is_unified_memory=True,
    memory_bandwidth_gb_s=273.0,
    bf16_tensor_tflops=125.0,
    fp32_tflops=31.0,
    launch_overhead_us=4.5,
)

KOOPMAN_SILICON_PROFILES: dict[str, KoopmanSiliconProfile] = {
    "sm_120a": RTX5090_KOOPMAN_PROFILE,
    "rtx5090": RTX5090_KOOPMAN_PROFILE,
    RTX5090_KOOPMAN_PROFILE.name: RTX5090_KOOPMAN_PROFILE,
    "sm_121a": SPARK_GB10_KOOPMAN_PROFILE,
    "spark_gb10": SPARK_GB10_KOOPMAN_PROFILE,
    "dgx-spark": SPARK_GB10_KOOPMAN_PROFILE,
    SPARK_GB10_KOOPMAN_PROFILE.name: SPARK_GB10_KOOPMAN_PROFILE,
}


def _parse_compute_capability(cc: tuple[int, int] | str | float | int) -> tuple[int, int]:
    if isinstance(cc, tuple) and len(cc) == 2:
        return int(cc[0]), int(cc[1])
    if isinstance(cc, str):
        raw = cc.strip().lower().replace("sm_", "").rstrip("af")
        if "." in raw:
            parts = raw.split(".", 1)
            return int(parts[0]), int(parts[1])
        if raw.isdigit():
            val = int(raw)
            if val >= 100:
                return val // 10, val % 10
            return val, 0
    if isinstance(cc, float):
        major = int(cc)
        minor = int(round((cc - major) * 10))
        return major, minor
    if isinstance(cc, int):
        if cc >= 100:
            return cc // 10, cc % 10
        return cc, 0
    raise ValueError(f"Unsupported compute_capability: {cc!r}")


def select_koopman_silicon_profile(
    compute_capability: tuple[int, int] | str | float | int,
    total_mem_gib: float,
    *,
    os_name: str = "linux",
) -> KoopmanSiliconProfile:
    """Auto-select the optimal dual-silicon Koopman prefill profile."""
    major, minor = _parse_compute_capability(compute_capability)
    mem = float(total_mem_gib)
    if major == 12 and minor == 0:
        return RTX5090_KOOPMAN_PROFILE
    if major == 12 and minor == 1:
        return SPARK_GB10_KOOPMAN_PROFILE
    is_unified = mem >= 96.0 and os_name.lower() == "linux"
    if is_unified:
        return SPARK_GB10_KOOPMAN_PROFILE
    return KoopmanSiliconProfile(
        name=f"generic-sm{major}{minor}-koopman-prefill",
        arch=f"sm_{major}{minor}",
        device_label=f"Generic GPU sm_{major}{minor} ({mem:.1f} GiB)",
        max_cache_gib=max(0.25, min(1.5, mem * 0.05)),
        nvme_spill_enabled=True,
        nvme_spill_max_gib=32.0,
        chunk_size=64,
        thermal_throttle_c=78.0,
        thermal_cap_c=82.0,
        is_unified_memory=False,
        memory_bandwidth_gb_s=900.0,
        bf16_tensor_tflops=150.0,
        fp32_tflops=40.0,
        launch_overhead_us=5.0,
    )


@dataclass(frozen=True)
class KoopmanRooflineEstimate:
    """First-principles Blackwell roofline comparison for Koopman prefill & book compose."""

    profile_name: str
    seq_len: int
    chunk_size: int
    num_chunks: int
    num_layers: int
    num_heads: int
    head_dim: int
    parallel_tree_depth: int
    depth_reduction_vs_chunks_x: float
    depth_reduction_vs_tokens_x: float
    operator_pair_bytes_per_layer_bf16: int
    operator_pair_bytes_all_layers_bf16: int
    max_resident_fullrank_books: int
    serial_chunk_est_ms: float
    parallel_scan_est_ms: float
    cached_book_compose_est_ms: float
    compose_speedup_vs_prefill_x: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "seq_len": self.seq_len,
            "chunk_size": self.chunk_size,
            "num_chunks": self.num_chunks,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "parallel_tree_depth": self.parallel_tree_depth,
            "depth_reduction_vs_chunks_x": self.depth_reduction_vs_chunks_x,
            "depth_reduction_vs_tokens_x": self.depth_reduction_vs_tokens_x,
            "operator_pair_bytes_per_layer_bf16": self.operator_pair_bytes_per_layer_bf16,
            "operator_pair_bytes_all_layers_bf16": self.operator_pair_bytes_all_layers_bf16,
            "max_resident_fullrank_books": self.max_resident_fullrank_books,
            "serial_chunk_est_ms": self.serial_chunk_est_ms,
            "parallel_scan_est_ms": self.parallel_scan_est_ms,
            "cached_book_compose_est_ms": self.cached_book_compose_est_ms,
            "compose_speedup_vs_prefill_x": self.compose_speedup_vs_prefill_x,
        }


def estimate_koopman_prefill_roofline(
    seq_len: int,
    *,
    profile: KoopmanSiliconProfile = RTX5090_KOOPMAN_PROFILE,
    chunk_size: int | None = None,
    num_layers: int = QWEN4_DELTANET_LAYERS,
    num_heads: int = QWEN4_DELTANET_H_V,
    head_dim: int = QWEN4_DELTANET_D_K,
) -> KoopmanRooflineEstimate:
    """Estimate serial vs O(log N) parallel-scan vs cached-book compose latency on Blackwell."""
    L = max(1, int(seq_len))
    C = max(1, int(profile.chunk_size if chunk_size is None else chunk_size))
    N = max(1, math.ceil(L / C))
    depth = 0 if N <= 1 else math.ceil(math.log2(N))

    # One book operator pair (A [H, D, D], B [H, D, D]) in BF16 = 2 * H * D^2 * 2 bytes
    op_bytes_layer = 2 * num_heads * head_dim * head_dim * 2
    op_bytes_all = op_bytes_layer * num_layers
    max_books = max(1, profile.max_cache_bytes // max(1, op_bytes_all))

    bw_bytes_s = profile.memory_bandwidth_gb_s * 1e9
    compute_flops_s = profile.bf16_tensor_tflops * 1e12
    launch_s = profile.launch_overhead_us * 1e-6

    # Serial chunk prefill: N sequential steps per layer, reading/writing state S each chunk
    # plus chunk WY GEMMs (~8 * C * D^2 * H FLOPs/chunk)
    chunk_flops_layer = 8.0 * C * head_dim * head_dim * num_heads
    chunk_bytes_layer = 2.0 * num_heads * head_dim * head_dim * 4.0  # FP32 state read+write
    serial_step_s = max(chunk_flops_layer / compute_flops_s, chunk_bytes_layer / bw_bytes_s) + launch_s
    serial_total_ms = serial_step_s * N * num_layers * 1e3

    # Parallel Blelloch scan:
    #   Stage 1 (all N chunks in parallel): N * chunk_flops + 1 launch
    #   Stage 2 (2 * depth parallel tree levels): 3 * (N - 1) * 2 * H * D^3 FLOPs across depth stages
    stage1_flops = N * chunk_flops_layer
    stage1_bytes = N * (2.0 * num_heads * C * head_dim * 2.0 + 2.0 * num_heads * head_dim * head_dim * 4.0)
    stage1_s = max(stage1_flops / compute_flops_s, stage1_bytes / bw_bytes_s) + launch_s
    tree_flops = max(0, N - 1) * 6.0 * num_heads * (head_dim ** 3)
    tree_bytes = max(0, N - 1) * 6.0 * num_heads * (head_dim ** 2) * 4.0
    tree_s = max(tree_flops / compute_flops_s, tree_bytes / bw_bytes_s) + (2 * max(1, depth)) * launch_s
    parallel_total_ms = (stage1_s + tree_s) * num_layers * 1e3

    # Cached book composition: ONE batched matmul A_book @ S_in + B_book per layer
    compose_flops_layer = 2.0 * num_heads * (head_dim ** 3)
    compose_bytes_layer = 4.0 * num_heads * (head_dim ** 2) * 2.0  # read A, B, S_in, write S_out (BF16)
    compose_layer_s = max(compose_flops_layer / compute_flops_s, compose_bytes_layer / bw_bytes_s) + launch_s
    compose_total_ms = compose_layer_s * num_layers * 1e3

    return KoopmanRooflineEstimate(
        profile_name=profile.name,
        seq_len=L,
        chunk_size=C,
        num_chunks=N,
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        parallel_tree_depth=depth,
        depth_reduction_vs_chunks_x=round(float(N) / float(max(1, depth)), 2),
        depth_reduction_vs_tokens_x=round(float(L) / float(max(1, depth)), 2),
        operator_pair_bytes_per_layer_bf16=op_bytes_layer,
        operator_pair_bytes_all_layers_bf16=op_bytes_all,
        max_resident_fullrank_books=max_books,
        serial_chunk_est_ms=round(serial_total_ms, 4),
        parallel_scan_est_ms=round(parallel_total_ms, 4),
        cached_book_compose_est_ms=round(compose_total_ms, 4),
        compose_speedup_vs_prefill_x=round(serial_total_ms / max(1e-6, compose_total_ms), 2),
    )


# =============================================================================
# Section 2: Exact Affine Operator Algebra & Input Validation Helpers
# =============================================================================


def _tensor_nbytes(t: Any) -> int:
    return int(t.numel() * t.element_size())


def _validate_finite_tensor(t: Any, name: str) -> None:
    torch = _get_torch()
    if not isinstance(t, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.numel() > 0 and not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"{name} contains non-finite (NaN or Inf) values")


def _validate_deltanet_stability(g: "torch.Tensor", beta: "torch.Tensor") -> None:
    """Fail-closed spectral stability guard: g <= 0 (exp(g) in (0, 1]) and 0 <= beta <= 2."""
    _validate_finite_tensor(g, "g")
    _validate_finite_tensor(beta, "beta")
    if g.numel() > 0 and bool((g > 1e-6).any().item()):
        max_g = float(g.max().item())
        raise ValueError(
            f"Unstable positive log-decay g > 0 detected (max g={max_g:.6g}); "
            "GatedDeltaNet requires g <= 0 so alpha = exp(g) <= 1"
        )
    if beta.numel() > 0 and bool((beta < -1e-6).any().item()):
        min_b = float(beta.min().item())
        raise ValueError(
            f"Unstable negative step beta < 0 detected (min beta={min_b:.6g}); "
            "GatedDeltaNet requires 0 <= beta <= 2"
        )
    if beta.numel() > 0 and bool((beta > 2.0 + 1e-6).any().item()):
        max_b = float(beta.max().item())
        raise ValueError(
            f"Unstable Householder step beta > 2 detected (max beta={max_b:.6g}); "
            "GatedDeltaNet requires 0 <= beta <= 2 for spectral contractivity"
        )


def _resolve_log_decay(
    g: "torch.Tensor | None",
    alpha: "torch.Tensor | None",
    *,
    work_dtype: Any,
) -> "torch.Tensor":
    """Accept either log-decay `g <= 0` or decay `alpha in (0, 1]`, returning `g`."""
    torch = _get_torch()
    if g is not None and alpha is not None:
        raise ValueError("Provide either `g` (log-decay) or `alpha` (decay), not both")
    if g is None and alpha is None:
        raise ValueError("One of `g` (log-decay <= 0) or `alpha` (decay in (0, 1]) is required")
    if g is not None:
        _validate_finite_tensor(g, "g")
        g_w = g.to(dtype=work_dtype)
        if g_w.numel() > 0 and bool((g_w > 1e-6).any().item()):
            raise ValueError(f"g must be <= 0, got max={float(g_w.max().item()):.6g}")
        return g_w.clamp_max(0.0)
    assert alpha is not None
    _validate_finite_tensor(alpha, "alpha")
    a_w = alpha.to(dtype=work_dtype)
    if a_w.numel() > 0:
        min_a = float(a_w.min().item())
        max_a = float(a_w.max().item())
        if min_a <= 0.0 or max_a > 1.0 + 1e-6:
            raise ValueError(f"alpha must be in (0, 1], got range [{min_a:.6g}, {max_a:.6g}]")
    return torch.log(a_w.clamp(min=1e-30, max=1.0))


def convert_deltanet_state_layout(
    state: "torch.Tensor",
    src_layout: str,
    dst_layout: str,
) -> "torch.Tensor":
    """Convert GatedDeltaNet recurrent state between `'kv'` (`[..., D_k, D_v]`) and
    `'vk'` (`[..., D_v, D_k]`, used by `qwen4_e8_native_runtime.py`)."""
    src = src_layout.strip().lower()
    dst = dst_layout.strip().lower()
    if src not in ("kv", "vk") or dst not in ("kv", "vk"):
        raise ValueError(f"Layouts must be 'kv' or 'vk', got src={src_layout!r}, dst={dst_layout!r}")
    if src == dst:
        return state
    return state.transpose(-1, -2).contiguous()


def compose_affine_operators(
    a2: "torch.Tensor",
    b2: "torch.Tensor",
    a1: "torch.Tensor",
    b1: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Exact associative composition `(A_2, B_2) o (A_1, B_1) = (A_2 @ A_1, A_2 @ B_1 + B_2)`.

    Applies operator 1 FIRST, then operator 2:
        (op2 o op1)(S) = A_2 @ (A_1 @ S + B_1) + B_2 = (A_2 @ A_1) @ S + (A_2 @ B_1 + B_2).
    """
    torch = _get_torch()
    a_comp = torch.matmul(a2, a1)
    b_comp = torch.matmul(a2, b1) + b2
    return a_comp, b_comp


def apply_affine_operator(
    a: "torch.Tensor",
    b: "torch.Tensor",
    s_in: "torch.Tensor | None",
) -> "torch.Tensor":
    """Apply exact affine state transition `S_out = A @ S_in + B`."""
    torch = _get_torch()
    if s_in is None:
        return b.clone()
    return torch.matmul(a, s_in.to(dtype=a.dtype, device=a.device)) + b


def _ensure_triton_compose_kernel() -> Any:
    """Lazily define optional Blackwell Triton affine-composition kernel when available."""
    if "compose_affine" in _TRITON_KERNELS:
        return _TRITON_KERNELS["compose_affine"]
    triton, tl = _get_triton()
    if triton is None or tl is None:
        return None

    @triton.jit
    def _triton_affine_compose_kernel(
        a2_ptr, b2_ptr, a1_ptr, b1_ptr, a_out_ptr, b_out_ptr,
        D_K: tl.constexpr, D_V: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Fused `(A_2 @ A_1, A_2 @ B_1 + B_2)` tile kernel for Blackwell sm_120a/sm_121a."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        pid_n = tl.program_id(2).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)

        d_k64 = tl.full((), D_K, dtype=tl.int64)
        d_v64 = tl.full((), D_V, dtype=tl.int64)
        a_base = pid_bh * d_k64 * d_k64
        b_base = pid_bh * d_k64 * d_v64

        acc_a = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_b = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        mask_m = offs_m < d_k64
        mask_nk = offs_n < d_k64
        mask_nv = offs_n < d_v64

        for k0 in range(0, D_K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < d_k64
            a2_tile = tl.load(
                a2_ptr + a_base + offs_m[:, None] * d_k64 + k_idx[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            a1_tile = tl.load(
                a1_ptr + a_base + k_idx[:, None] * d_k64 + offs_n[None, :],
                mask=mask_k[:, None] & mask_nk[None, :],
                other=0.0,
            ).to(tl.float32)
            b1_tile = tl.load(
                b1_ptr + b_base + k_idx[:, None] * d_v64 + offs_n[None, :],
                mask=mask_k[:, None] & mask_nv[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_a += tl.dot(a2_tile, a1_tile)
            acc_b += tl.dot(a2_tile, b1_tile)

        b2_tile = tl.load(
            b2_ptr + b_base + offs_m[:, None] * d_v64 + offs_n[None, :],
            mask=mask_m[:, None] & mask_nv[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.store(
            a_out_ptr + a_base + offs_m[:, None] * d_k64 + offs_n[None, :],
            acc_a,
            mask=mask_m[:, None] & mask_nk[None, :],
        )
        tl.store(
            b_out_ptr + b_base + offs_m[:, None] * d_v64 + offs_n[None, :],
            acc_b + b2_tile,
            mask=mask_m[:, None] & mask_nv[None, :],
        )

    _TRITON_KERNELS["compose_affine"] = _triton_affine_compose_kernel
    return _triton_affine_compose_kernel


# =============================================================================
# Section 3: Exact Affine Chunk-Operator Blelloch Parallel Prefix Scanner
# =============================================================================


@dataclass
class AffineChunkOperator:
    """Exact affine state transition `(A, B)` acting as `S_out = A @ S_in + B`."""

    a: Any  # Tensor `[..., H_v, D_k, D_k]`
    b: Any  # Tensor `[..., H_v, D_k, D_v]`
    num_tokens: int
    chunk_size: int = DEFAULT_CHUNK_SIZE
    num_chunks: int = 1
    parallel_tree_depth: int = 0
    alpha_total: Any | None = None  # Exact scalar product `exp(sum_t g_t)` `[..., H_v]`

    @property
    def nbytes(self) -> int:
        return _tensor_nbytes(self.a) + _tensor_nbytes(self.b)

    @property
    def head_shape(self) -> tuple[int, int, int]:
        return int(self.b.shape[-3]), int(self.b.shape[-2]), int(self.b.shape[-1])

    def apply(self, s_in: Any | None) -> Any:
        return apply_affine_operator(self.a, self.b, s_in)

    def compose_after(self, earlier: "AffineChunkOperator") -> "AffineChunkOperator":
        """Return `self o earlier` (apply `earlier` FIRST, then `self`)."""
        a_c, b_c = compose_affine_operators(self.a, self.b, earlier.a, earlier.b)
        alpha_c = (
            self.alpha_total * earlier.alpha_total
            if (self.alpha_total is not None and earlier.alpha_total is not None)
            else None
        )
        return AffineChunkOperator(
            a=a_c,
            b=b_c,
            num_tokens=earlier.num_tokens + self.num_tokens,
            chunk_size=self.chunk_size,
            num_chunks=earlier.num_chunks + self.num_chunks,
            parallel_tree_depth=max(earlier.parallel_tree_depth, self.parallel_tree_depth) + 1,
            alpha_total=alpha_c,
        )

    def clone(self) -> "AffineChunkOperator":
        return AffineChunkOperator(
            a=self.a.clone(),
            b=self.b.clone(),
            num_tokens=self.num_tokens,
            chunk_size=self.chunk_size,
            num_chunks=self.num_chunks,
            parallel_tree_depth=self.parallel_tree_depth,
            alpha_total=self.alpha_total.clone() if self.alpha_total is not None else None,
        )


@dataclass(frozen=True)
class ChunkScanTelemetry:
    """Execution telemetry proving O(log N) Blelloch parallel depth & exactness."""

    seq_len: int
    chunk_size: int
    num_chunks: int
    parallel_tree_depth: int
    serial_chunk_depth: int
    depth_reduction_vs_chunks_x: float
    depth_reduction_vs_tokens_x: float
    upsweep_compositions: int
    downsweep_applications: int
    accumulate_dtype: str
    used_triton: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "chunk_size": self.chunk_size,
            "num_chunks": self.num_chunks,
            "parallel_tree_depth": self.parallel_tree_depth,
            "serial_chunk_depth": self.serial_chunk_depth,
            "depth_reduction_vs_chunks_x": self.depth_reduction_vs_chunks_x,
            "depth_reduction_vs_tokens_x": self.depth_reduction_vs_tokens_x,
            "upsweep_compositions": self.upsweep_compositions,
            "downsweep_applications": self.downsweep_applications,
            "accumulate_dtype": self.accumulate_dtype,
            "used_triton": self.used_triton,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class ChunkScanResult:
    """Outputs, final recurrent state, total affine operator, and telemetry."""

    outputs: Any | None
    final_state: Any
    total_operator: AffineChunkOperator
    telemetry: ChunkScanTelemetry
    chunk_entry_states: Any | None = None


class AssociativeDeltaNetChunkScanner:
    """Exact Affine Chunk-Operator Blelloch Parallel Prefix Scanner for GatedDeltaNet.

    Compresses each chunk of `C` tokens into `(A_c [H, D_k, D_k], B_c [H, D_k, D_v])`
    independently in parallel via Compact-WY block-Householder inversion, then scans
    all `N_chunks` chunks in exact `ceil(log2(N_chunks))` parallel tree depth.
    """

    def __init__(
        self,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        l2_normalize: bool = True,
        l2_eps: float = DEFAULT_L2_EPS,
        use_triton_if_available: bool = True,
    ) -> None:
        if int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
        if float(l2_eps) <= 0.0 or not math.isfinite(float(l2_eps)):
            raise ValueError(f"l2_eps must be positive & finite, got {l2_eps!r}")
        self.chunk_size = int(chunk_size)
        self.l2_normalize = bool(l2_normalize)
        self.l2_eps = float(l2_eps)
        self.use_triton_if_available = bool(use_triton_if_available)

    @staticmethod
    def _normalize_inputs(
        q: "torch.Tensor | None",
        k: "torch.Tensor",
        v: "torch.Tensor",
        g: "torch.Tensor | None",
        alpha: "torch.Tensor | None",
        beta: "torch.Tensor",
        s0: "torch.Tensor | None",
        z: "torch.Tensor | None",
        *,
        l2_normalize: bool,
        l2_eps: float,
        q_scale: float | None,
        work_dtype: Any,
        state_layout: str = "kv",
    ) -> tuple[
        bool,
        "torch.Tensor | None",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor | None",
        "torch.Tensor | None",
        Any,
    ]:
        """Validate & normalize shapes into batched `(B, T, H_v, D)` + `s0 (B, H_v, D_k, D_v)`."""
        torch = _get_torch()
        _validate_finite_tensor(k, "k")
        _validate_finite_tensor(v, "v")
        _validate_finite_tensor(beta, "beta")
        if q is not None:
            _validate_finite_tensor(q, "q")
        if z is not None:
            _validate_finite_tensor(z, "z")
        if s0 is not None:
            _validate_finite_tensor(s0, "s0")

        if k.ndim not in (3, 4):
            raise ValueError(f"k must have shape (T, H_k, D_k) or (B, T, H_k, D_k), got {tuple(k.shape)}")
        was_unbatched = k.ndim == 3
        orig_dtype = v.dtype

        if was_unbatched:
            k_b = k.unsqueeze(0)
            v_b = v.unsqueeze(0)
            beta_b = beta.unsqueeze(0)
            q_b = q.unsqueeze(0) if q is not None else None
            z_b = z.unsqueeze(0) if z is not None else None
            g_in = g.unsqueeze(0) if g is not None else None
            a_in = alpha.unsqueeze(0) if alpha is not None else None
            s0_b = s0.unsqueeze(0) if s0 is not None else None
        else:
            k_b = k
            v_b = v
            beta_b = beta
            q_b = q
            z_b = z
            g_in = g
            a_in = alpha
            s0_b = s0

        if v_b.ndim != 4:
            raise ValueError(f"v shape {tuple(v.shape)} inconsistent with k shape {tuple(k.shape)}")
        b_sz, t_len, h_k, d_k = (int(x) for x in k_b.shape)
        vb, vt, h_v, d_v = (int(x) for x in v_b.shape)
        if vb != b_sz or vt != t_len:
            raise ValueError(f"k batch/seq {(b_sz, t_len)} != v batch/seq {(vb, vt)}")
        if h_v % h_k != 0:
            raise ValueError(f"GQA mismatch: H_v={h_v} must be divisible by H_k={h_k}")
        gqa = h_v // h_k

        if q_b is not None:
            if tuple(int(x) for x in q_b.shape) != (b_sz, t_len, h_k, d_k):
                raise ValueError(f"q shape {tuple(q.shape)} must match k shape {tuple(k.shape)}")
        if z_b is not None:
            if tuple(int(x) for x in z_b.shape) != (b_sz, t_len, h_v, d_v):
                raise ValueError(f"z shape {tuple(z.shape)} must match v shape {tuple(v.shape)}")

        g_b = _resolve_log_decay(g_in, a_in, work_dtype=work_dtype)
        beta_w = beta_b.to(dtype=work_dtype)
        if tuple(int(x) for x in g_b.shape) != (b_sz, t_len, h_v):
            raise ValueError(f"g/alpha shape {tuple(g_b.shape)} must be {(b_sz, t_len, h_v)}")
        if tuple(int(x) for x in beta_w.shape) != (b_sz, t_len, h_v):
            raise ValueError(f"beta shape {tuple(beta_w.shape)} must be {(b_sz, t_len, h_v)}")
        _validate_deltanet_stability(g_b, beta_w)
        beta_w = beta_w.clamp(0.0, 2.0)

        k_w = k_b.to(dtype=work_dtype)
        v_w = v_b.to(dtype=work_dtype)
        q_w = q_b.to(dtype=work_dtype) if q_b is not None else None
        z_w = z_b.to(dtype=work_dtype) if z_b is not None else None

        scale = (1.0 / math.sqrt(float(d_k))) if q_scale is None else float(q_scale)
        if l2_normalize:
            eps_sq = float(l2_eps) * float(l2_eps)
            k_w = k_w * torch.rsqrt((k_w * k_w).sum(dim=-1, keepdim=True) + eps_sq)
            if q_w is not None:
                q_w = q_w * (torch.rsqrt((q_w * q_w).sum(dim=-1, keepdim=True) + eps_sq) * scale)
        elif q_w is not None and scale != 1.0:
            q_w = q_w * scale

        if gqa > 1:
            k_w = k_w.repeat_interleave(gqa, dim=2)
            if q_w is not None:
                q_w = q_w.repeat_interleave(gqa, dim=2)

        if s0_b is not None:
            s0_w = convert_deltanet_state_layout(s0_b.to(dtype=work_dtype), state_layout, "kv")
            if tuple(int(x) for x in s0_w.shape) != (b_sz, h_v, d_k, d_v):
                raise ValueError(
                    f"s0 shape {tuple(s0.shape)} (layout={state_layout!r}) incompatible with "
                    f"(B={b_sz}, H_v={h_v}, D_k={d_k}, D_v={d_v})"
                )
        else:
            s0_w = None

        return was_unbatched, q_w, k_w, v_w, g_b, beta_w, s0_w, z_w, orig_dtype

    @classmethod
    def forward_sequential_reference_fp64(
        cls,
        q: "torch.Tensor | None",
        k: "torch.Tensor",
        v: "torch.Tensor",
        *,
        g: "torch.Tensor | None" = None,
        alpha: "torch.Tensor | None" = None,
        beta: "torch.Tensor",
        s0: "torch.Tensor | None" = None,
        z: "torch.Tensor | None" = None,
        l2_normalize: bool = True,
        l2_eps: float = DEFAULT_L2_EPS,
        q_scale: float | None = None,
        state_layout: str = "kv",
    ) -> tuple["torch.Tensor | None", "torch.Tensor"]:
        """Exact token-by-token FP64 ground-truth GatedDeltaNet recurrence.

        Computes:
            S_t = exp(g_t) * (I - beta_t k_t k_t^T) @ S_{t-1} + beta_t k_t v_t^T
            o_t = q_t^T @ S_t  (optionally gated by sigmoid(z_t))
        strictly in float64 for falsifiable mathematical verification.
        """
        torch = _get_torch()
        was_unbatched, q_w, k_w, v_w, g_w, beta_w, s0_w, z_w, _ = cls._normalize_inputs(
            q,
            k,
            v,
            g,
            alpha,
            beta,
            s0,
            z,
            l2_normalize=l2_normalize,
            l2_eps=l2_eps,
            q_scale=q_scale,
            work_dtype=torch.float64,
            state_layout=state_layout,
        )
        b_sz, t_len, h_v, d_k = (int(x) for x in k_w.shape)
        d_v = int(v_w.shape[-1])
        dev = k_w.device

        state = (
            torch.zeros((b_sz, h_v, d_k, d_v), dtype=torch.float64, device=dev)
            if s0_w is None
            else s0_w.clone()
        )
        outs = (
            torch.empty((b_sz, t_len, h_v, d_v), dtype=torch.float64, device=dev)
            if q_w is not None
            else None
        )

        for t in range(t_len):
            kt = k_w[:, t, :, :]          # (B, H_v, D_k)
            vt = v_w[:, t, :, :]          # (B, H_v, D_v)
            at = torch.exp(g_w[:, t, :])  # (B, H_v)
            bt = beta_w[:, t, :]          # (B, H_v)

            state = state * at.unsqueeze(-1).unsqueeze(-1)
            # v_pred = k_t^T @ S -> (B, H_v, D_v)
            v_pred = torch.einsum("bhk,bhkv->bhv", kt, state)
            err = (vt - v_pred) * bt.unsqueeze(-1)
            state = state + kt.unsqueeze(-1) * err.unsqueeze(-2)
            if outs is not None and q_w is not None:
                qt = q_w[:, t, :, :]
                y_t = torch.einsum("bhk,bhkv->bhv", qt, state)
                if z_w is not None:
                    y_t = y_t * torch.sigmoid(z_w[:, t, :, :])
                outs[:, t, :, :] = y_t

        state_out = convert_deltanet_state_layout(state, "kv", state_layout)
        if was_unbatched:
            return (outs.squeeze(0) if outs is not None else None), state_out.squeeze(0)
        return outs, state_out

    def compute_chunk_operators_batched(
        self,
        k_w: "torch.Tensor",
        v_w: "torch.Tensor",
        g_w: "torch.Tensor",
        beta_w: "torch.Tensor",
        *,
        chunk_size: int | None = None,
    ) -> tuple["torch.Tensor", "torch.Tensor", dict[str, Any]]:
        """Compress ALL `N_chunks` chunks simultaneously into exact `(A_c, B_c)` operators.

        Uses batched Compact-WY block-Householder triangular solve across all chunks in ONE
        vectorized call (ZERO serial token loops inside any chunk!).

        Inputs (already validated/L2-normalized/GQA-expanded):
            k_w: `(B, T, H_v, D_k)`, v_w: `(B, T, H_v, D_v)`,
            g_w: `(B, T, H_v)`, beta_w: `(B, T, H_v)`.

        Returns:
            a_chunks: `(B, N_chunks, H_v, D_k, D_k)`
            b_chunks: `(B, N_chunks, H_v, D_k, D_v)`
            wy_cache: auxiliary `(w_a, w_b, gamma_prev, gamma_mat, k_c, pad, n_chunks, c)`
                      so Pass 3 computes exact token outputs without re-solving `L`.
        """
        torch = _get_torch()
        b_sz, t_len, h_v, d_k = (int(x) for x in k_w.shape)
        d_v = int(v_w.shape[-1])
        dev = k_w.device
        dt = k_w.dtype
        c = max(1, int(self.chunk_size if chunk_size is None else chunk_size))

        if t_len == 0:
            a_empty = torch.empty((b_sz, 0, h_v, d_k, d_k), dtype=dt, device=dev)
            b_empty = torch.empty((b_sz, 0, h_v, d_k, d_v), dtype=dt, device=dev)
            return a_empty, b_empty, {"num_chunks": 0, "chunk_size": c, "pad": 0}

        n_chunks = math.ceil(t_len / c)
        t_pad = n_chunks * c
        pad = t_pad - t_len

        if pad > 0:
            # Identity padding: g=0 (alpha=1), beta=0, k=0, v=0 -> exact S_t = S_{t-1}
            k_p = torch.cat([k_w, torch.zeros((b_sz, pad, h_v, d_k), dtype=dt, device=dev)], dim=1)
            v_p = torch.cat([v_w, torch.zeros((b_sz, pad, h_v, d_v), dtype=dt, device=dev)], dim=1)
            g_p = torch.cat([g_w, torch.zeros((b_sz, pad, h_v), dtype=dt, device=dev)], dim=1)
            beta_p = torch.cat([beta_w, torch.zeros((b_sz, pad, h_v), dtype=dt, device=dev)], dim=1)
        else:
            k_p, v_p, g_p, beta_p = k_w, v_w, g_w, beta_w

        # Reshape to (M, C, D) where M = B * N_chunks * H_v for single-call batched GEMM/solve
        m_tot = b_sz * n_chunks * h_v
        k_c = k_p.view(b_sz, n_chunks, c, h_v, d_k).permute(0, 1, 3, 2, 4).reshape(m_tot, c, d_k)
        v_c = v_p.view(b_sz, n_chunks, c, h_v, d_v).permute(0, 1, 3, 2, 4).reshape(m_tot, c, d_v)
        g_c = g_p.view(b_sz, n_chunks, c, h_v).permute(0, 1, 3, 2).reshape(m_tot, c)
        beta_c = beta_p.view(b_sz, n_chunks, c, h_v).permute(0, 1, 3, 2).reshape(m_tot, c)

        # Cumulative log-decay g_cum[i] = sum_{r=0}^i g_r <= 0
        g_cum = torch.cumsum(g_c, dim=-1)                # (M, C)
        gamma_prev = torch.exp(g_cum)                    # (M, C), in (0, 1]

        idx = torch.arange(c, device=dev)
        lower_eq = idx.unsqueeze(1) >= idx.unsqueeze(0)      # (C, C) j <= i
        strict_lower = idx.unsqueeze(1) > idx.unsqueeze(0)   # (C, C) j < i
        zero_s = torch.zeros((), dtype=dt, device=dev)

        # Mask BEFORE exp so upper differences never overflow!
        g_diff_raw = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # (M, C, C)
        g_diff_safe = torch.where(lower_eq, g_diff_raw.clamp_min(-80.0), zero_s)
        gamma_mat = torch.where(lower_eq, torch.exp(g_diff_safe), zero_s)  # (M, C, C)

        # Build unit lower-triangular system L = I + strict_tril(beta_i * gamma_{i,j} * (k_i^T k_j))
        kk = torch.bmm(k_c, k_c.transpose(-1, -2))  # (M, C, C)
        m_strict = torch.where(strict_lower, beta_c.unsqueeze(-1) * gamma_mat * kk, zero_s)
        eye_c = torch.eye(c, dtype=dt, device=dev).unsqueeze(0)
        lhs = eye_c + m_strict  # (M, C, C), det == 1 identically!

        # Solve L [W_A, W_B] = [diag(beta * gamma_{-1}) K, diag(beta) V] in ONE triangular solve
        rhs_a = (beta_c * gamma_prev).unsqueeze(-1) * k_c  # (M, C, D_k)
        rhs_b = beta_c.unsqueeze(-1) * v_c                 # (M, C, D_v)
        rhs_ab = torch.cat([rhs_a, rhs_b], dim=-1)         # (M, C, D_k + D_v)
        w_ab = torch.linalg.solve_triangular(lhs, rhs_ab, upper=False, unitriangular=True)
        w_a = w_ab[..., :d_k]
        w_b = w_ab[..., d_k:]

        # Exact affine operator:
        #   A_c = exp(g_end) * I - (diag(exp(g_end - g_cum)) K)^T @ W_A
        #   B_c = (diag(exp(g_end - g_cum)) K)^T @ W_B
        g_end = g_cum[:, -1]                                          # (M,)
        alpha_chunk = torch.exp(g_end)                                # (M,)
        decay_end = torch.exp((g_end.unsqueeze(-1) - g_cum).clamp_min(-80.0))  # (M, C)
        k_tilde_t = (k_c * decay_end.unsqueeze(-1)).transpose(-1, -2)  # (M, D_k, C)

        eye_dk = torch.eye(d_k, dtype=dt, device=dev).unsqueeze(0)
        a_m = alpha_chunk.view(m_tot, 1, 1) * eye_dk - torch.bmm(k_tilde_t, w_a)  # (M, D_k, D_k)
        b_m = torch.bmm(k_tilde_t, w_b)                                           # (M, D_k, D_v)

        a_chunks = a_m.view(b_sz, n_chunks, h_v, d_k, d_k)
        b_chunks = b_m.view(b_sz, n_chunks, h_v, d_k, d_v)
        wy_cache = {
            "num_chunks": n_chunks,
            "chunk_size": c,
            "pad": pad,
            "k_c": k_c,
            "w_a": w_a,
            "w_b": w_b,
            "gamma_prev": gamma_prev,
            "gamma_mat": gamma_mat,
        }
        return a_chunks, b_chunks, wy_cache

    def _compose_pairs(
        self,
        a2: "torch.Tensor",
        b2: "torch.Tensor",
        a1: "torch.Tensor",
        b1: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor", bool]:
        """Compose batched affine pairs `(a2, b2) o (a1, b1)` (Triton on CUDA when enabled)."""
        torch = _get_torch()
        if (
            self.use_triton_if_available
            and a2.is_cuda
            and a2.dtype == torch.float32
            and a2.shape[-1] == a2.shape[-2]
            and b2.shape[-1] == a2.shape[-1]
        ):
            kernel = _ensure_triton_compose_kernel()
            if kernel is not None:
                orig_prefix = a2.shape[:-2]
                d_k = int(a2.shape[-1])
                d_v = int(b2.shape[-1])
                n_mat = 1
                for s in orig_prefix:
                    n_mat *= int(s)
                if n_mat > 0:
                    a2_f = a2.contiguous().view(n_mat, d_k, d_k)
                    b2_f = b2.contiguous().view(n_mat, d_k, d_v)
                    a1_f = a1.contiguous().view(n_mat, d_k, d_k)
                    b1_f = b1.contiguous().view(n_mat, d_k, d_v)
                    a_out = torch.empty_like(a2_f)
                    b_out = torch.empty_like(b2_f)
                    bm = 32 if d_k >= 32 else 16
                    bn = 32 if d_v >= 32 else 16
                    bk = 32 if d_k >= 32 else 16
                    grid = (n_mat, math.ceil(d_k / bm), math.ceil(max(d_k, d_v) / bn))
                    kernel[grid](
                        a2_f, b2_f, a1_f, b1_f, a_out, b_out,
                        D_K=d_k, D_V=d_v, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                    )
                    return (
                        a_out.view(*orig_prefix, d_k, d_k),
                        b_out.view(*orig_prefix, d_k, d_v),
                        True,
                    )
        ac, bc = compose_affine_operators(a2, b2, a1, b1)
        return ac, bc, False

    def blelloch_reduce_operators(
        self,
        a_chunks: "torch.Tensor",
        b_chunks: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor", dict[str, Any]]:
        """Exact Blelloch parallel up-sweep reduction of `N_chunks` affine operators.

        Input shapes:
            a_chunks: `(B, N_chunks, H_v, D_k, D_k)`
            b_chunks: `(B, N_chunks, H_v, D_k, D_v)`

        Returns `(a_total [B, H_v, D_k, D_k], b_total [B, H_v, D_k, D_v], meta)` in
        exact `ceil(log2(N_chunks))` parallel tree depth with strictly `N_chunks - 1`
        batched compositions (zero wasted identity padding for non-power-of-two N!).
        """
        torch = _get_torch()
        b_sz, n_chunks, h_v, d_k, _ = (int(x) for x in a_chunks.shape)
        d_v = int(b_chunks.shape[-1])
        dev = a_chunks.device
        dt = a_chunks.dtype

        if n_chunks == 0:
            eye = torch.eye(d_k, dtype=dt, device=dev).view(1, 1, d_k, d_k).expand(b_sz, h_v, d_k, d_k).clone()
            zeros = torch.zeros((b_sz, h_v, d_k, d_v), dtype=dt, device=dev)
            return eye, zeros, {
                "parallel_tree_depth": 0,
                "upsweep_compositions": 0,
                "used_triton": False,
                "stack": [],
            }

        # Put N on dim 0 so even/odd pair slicing is contiguous along batch/head dims
        cur_a = a_chunks.permute(1, 0, 2, 3, 4).contiguous()  # (N, B, H, D_k, D_k)
        cur_b = b_chunks.permute(1, 0, 2, 3, 4).contiguous()  # (N, B, H, D_k, D_v)

        stack: list[tuple[int, int, Any, Any]] = []
        levels = 0
        total_compositions = 0
        used_triton = False

        while cur_a.shape[0] > 1:
            m = int(cur_a.shape[0])
            pairs = m // 2
            even_a = cur_a[0 : 2 * pairs : 2]   # (pairs, B, H, D_k, D_k) -> earlier
            even_b = cur_b[0 : 2 * pairs : 2]
            odd_a = cur_a[1 : 2 * pairs : 2]    # (pairs, B, H, D_k, D_k) -> later
            odd_b = cur_b[1 : 2 * pairs : 2]

            # Save left (earlier) children for exact O(log N) Blelloch down-sweep
            stack.append((m, pairs, even_a, even_b))

            # Non-commutative associative composition: later o earlier!
            comb_a, comb_b, tri = self._compose_pairs(odd_a, odd_b, even_a, even_b)
            used_triton = used_triton or tri
            total_compositions += pairs

            if m % 2 == 1:
                cur_a = torch.cat([comb_a, cur_a[-1:]], dim=0)
                cur_b = torch.cat([comb_b, cur_b[-1:]], dim=0)
            else:
                cur_a = comb_a
                cur_b = comb_b
            levels += 1

        return cur_a[0], cur_b[0], {
            "parallel_tree_depth": levels,
            "upsweep_compositions": total_compositions,
            "used_triton": used_triton,
            "stack": stack,
        }

    def blelloch_scan_exclusive_states(
        self,
        a_chunks: "torch.Tensor",
        b_chunks: "torch.Tensor",
        s0: "torch.Tensor | None" = None,
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", dict[str, Any]]:
        """Exact work-efficient Blelloch parallel prefix scan producing ALL `N_chunks` entry states.

        Runs:
          1. Up-sweep in `ceil(log2(N))` levels (`N - 1` compositions) -> `(A_total, B_total)`
          2. State down-sweep in `ceil(log2(N))` levels (`N - 1` single `A @ S + B` GEMMs!)
             -> exact `S_in[0..N-1]` entering every chunk + exact `S_final`.
        """
        torch = _get_torch()
        b_sz, n_chunks, h_v, d_k, _ = (int(x) for x in a_chunks.shape)
        d_v = int(b_chunks.shape[-1])
        dev = a_chunks.device
        dt = a_chunks.dtype

        s_init = (
            torch.zeros((b_sz, h_v, d_k, d_v), dtype=dt, device=dev)
            if s0 is None
            else s0.to(dtype=dt, device=dev)
        )

        a_total, b_total, meta = self.blelloch_reduce_operators(a_chunks, b_chunks)
        s_final = apply_affine_operator(a_total, b_total, s_init)

        if n_chunks == 0:
            s_empty = torch.empty((b_sz, 0, h_v, d_k, d_v), dtype=dt, device=dev)
            return s_empty, s_final, a_total, b_total, {
                "parallel_tree_depth": 0,
                "upsweep_compositions": 0,
                "downsweep_applications": 0,
                "used_triton": False,
            }

        # State down-sweep: propagate entry state from root back down to all N leaves!
        cur_s = s_init.unsqueeze(0)  # (1, B, H, D_k, D_v)
        downsweep_apps = 0
        for m, pairs, left_a, left_b in reversed(meta["stack"]):
            s_parent = cur_s[:pairs]                          # (pairs, B, H, D_k, D_v)
            s_even = s_parent                                 # entry state for left child
            s_odd = torch.matmul(left_a, s_parent) + left_b   # entry state for right child
            downsweep_apps += pairs

            # Interleave [s_even[0], s_odd[0], s_even[1], s_odd[1], ...]
            interleaved = torch.stack([s_even, s_odd], dim=1).reshape(2 * pairs, b_sz, h_v, d_k, d_v)
            if m % 2 == 1:
                cur_s = torch.cat([interleaved, cur_s[pairs : pairs + 1]], dim=0)
            else:
                cur_s = interleaved

        entry_states = cur_s.permute(1, 0, 2, 3, 4).contiguous()  # (B, N, H, D_k, D_v)
        return entry_states, s_final, a_total, b_total, {
            "parallel_tree_depth": int(meta["parallel_tree_depth"]),
            "upsweep_compositions": int(meta["upsweep_compositions"]),
            "downsweep_applications": downsweep_apps,
            "used_triton": bool(meta["used_triton"]),
        }

    def blelloch_scan_exclusive_operators(
        self,
        a_chunks: "torch.Tensor",
        b_chunks: "torch.Tensor",
    ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor", dict[str, Any]]:
        """Exact Blelloch parallel prefix scan returning exclusive prefix operators `(A_pref, B_pref)`."""
        torch = _get_torch()
        b_sz, n_chunks, h_v, d_k, _ = (int(x) for x in a_chunks.shape)
        d_v = int(b_chunks.shape[-1])
        dev = a_chunks.device
        dt = a_chunks.dtype

        a_total, b_total, meta = self.blelloch_reduce_operators(a_chunks, b_chunks)
        if n_chunks == 0:
            return (
                torch.empty((b_sz, 0, h_v, d_k, d_k), dtype=dt, device=dev),
                torch.empty((b_sz, 0, h_v, d_k, d_v), dtype=dt, device=dev),
                a_total,
                b_total,
                {"parallel_tree_depth": 0, "upsweep_compositions": 0, "downsweep_compositions": 0},
            )

        eye = torch.eye(d_k, dtype=dt, device=dev).view(1, 1, 1, d_k, d_k).expand(1, b_sz, h_v, d_k, d_k).clone()
        zeros = torch.zeros((1, b_sz, h_v, d_k, d_v), dtype=dt, device=dev)
        cur_a, cur_b = eye, zeros
        down_comps = 0
        used_triton = bool(meta["used_triton"])

        for m, pairs, left_a, left_b in reversed(meta["stack"]):
            par_a = cur_a[:pairs]
            par_b = cur_b[:pairs]
            odd_a, odd_b, tri = self._compose_pairs(left_a, left_b, par_a, par_b)
            used_triton = used_triton or tri
            down_comps += pairs

            inter_a = torch.stack([par_a, odd_a], dim=1).reshape(2 * pairs, b_sz, h_v, d_k, d_k)
            inter_b = torch.stack([par_b, odd_b], dim=1).reshape(2 * pairs, b_sz, h_v, d_k, d_v)
            if m % 2 == 1:
                cur_a = torch.cat([inter_a, cur_a[pairs : pairs + 1]], dim=0)
                cur_b = torch.cat([inter_b, cur_b[pairs : pairs + 1]], dim=0)
            else:
                cur_a = inter_a
                cur_b = inter_b

        return (
            cur_a.permute(1, 0, 2, 3, 4).contiguous(),
            cur_b.permute(1, 0, 2, 3, 4).contiguous(),
            a_total,
            b_total,
            {
                "parallel_tree_depth": int(meta["parallel_tree_depth"]),
                "upsweep_compositions": int(meta["upsweep_compositions"]),
                "downsweep_compositions": down_comps,
                "used_triton": used_triton,
            },
        )

    def compile_operator(
        self,
        k: "torch.Tensor",
        v: "torch.Tensor",
        *,
        g: "torch.Tensor | None" = None,
        alpha: "torch.Tensor | None" = None,
        beta: "torch.Tensor",
        chunk_size: int | None = None,
        accumulate_dtype: Any | None = None,
    ) -> tuple[AffineChunkOperator, ChunkScanTelemetry]:
        """Compile a token sequence directly into its exact affine operator `(A, B)` in O(log N) depth.

        Skips the down-sweep and query readout completely — ideal for offline/cached Library
        Book compilation where only `(A_book, B_book)` is needed!
        """
        torch = _get_torch()
        t0 = time.perf_counter()
        c = max(1, int(self.chunk_size if chunk_size is None else chunk_size))
        work_dtype = (
            accumulate_dtype
            if accumulate_dtype is not None
            else (torch.float64 if k.dtype == torch.float64 else torch.float32)
        )
        was_unbatched, _, k_w, v_w, g_w, beta_w, _, _, _ = self._normalize_inputs(
            None,
            k,
            v,
            g,
            alpha,
            beta,
            None,
            None,
            l2_normalize=self.l2_normalize,
            l2_eps=self.l2_eps,
            q_scale=None,
            work_dtype=work_dtype,
        )
        t_len = int(k_w.shape[1])
        a_chunks, b_chunks, wy = self.compute_chunk_operators_batched(k_w, v_w, g_w, beta_w, chunk_size=c)
        a_total, b_total, meta = self.blelloch_reduce_operators(a_chunks, b_chunks)
        alpha_total = torch.exp(g_w.sum(dim=1)) if t_len > 0 else torch.ones(
            (int(k_w.shape[0]), int(k_w.shape[2])), dtype=work_dtype, device=k_w.device
        )

        n_chunks = int(wy["num_chunks"])
        depth = int(meta["parallel_tree_depth"])
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        if was_unbatched:
            a_total = a_total.squeeze(0)
            b_total = b_total.squeeze(0)
            alpha_total = alpha_total.squeeze(0)

        op = AffineChunkOperator(
            a=a_total,
            b=b_total,
            num_tokens=t_len,
            chunk_size=c,
            num_chunks=n_chunks,
            parallel_tree_depth=depth,
            alpha_total=alpha_total,
        )
        tel = ChunkScanTelemetry(
            seq_len=t_len,
            chunk_size=c,
            num_chunks=n_chunks,
            parallel_tree_depth=depth,
            serial_chunk_depth=n_chunks,
            depth_reduction_vs_chunks_x=round(float(n_chunks) / float(max(1, depth)), 2) if n_chunks else 1.0,
            depth_reduction_vs_tokens_x=round(float(t_len) / float(max(1, depth)), 2) if t_len else 1.0,
            upsweep_compositions=int(meta["upsweep_compositions"]),
            downsweep_applications=0,
            accumulate_dtype=str(work_dtype).replace("torch.", ""),
            used_triton=bool(meta["used_triton"]),
            elapsed_ms=round(elapsed_ms, 4),
        )
        return op, tel

    def forward_parallel_scan(
        self,
        q: "torch.Tensor | None",
        k: "torch.Tensor",
        v: "torch.Tensor",
        *,
        g: "torch.Tensor | None" = None,
        alpha: "torch.Tensor | None" = None,
        beta: "torch.Tensor",
        s0: "torch.Tensor | None" = None,
        z: "torch.Tensor | None" = None,
        chunk_size: int | None = None,
        q_scale: float | None = None,
        accumulate_dtype: Any | None = None,
        state_layout: str = "kv",
        return_chunk_entry_states: bool = False,
    ) -> ChunkScanResult:
        """Run full O(log N) exact affine chunk-operator Blelloch parallel-scan prefill."""
        torch = _get_torch()
        t0 = time.perf_counter()
        c = max(1, int(self.chunk_size if chunk_size is None else chunk_size))
        work_dtype = (
            accumulate_dtype
            if accumulate_dtype is not None
            else (torch.float64 if k.dtype == torch.float64 else torch.float32)
        )
        was_unbatched, q_w, k_w, v_w, g_w, beta_w, s0_w, z_w, orig_dtype = self._normalize_inputs(
            q,
            k,
            v,
            g,
            alpha,
            beta,
            s0,
            z,
            l2_normalize=self.l2_normalize,
            l2_eps=self.l2_eps,
            q_scale=q_scale,
            work_dtype=work_dtype,
            state_layout=state_layout,
        )
        b_sz, t_len, h_v, d_k = (int(x) for x in k_w.shape)
        d_v = int(v_w.shape[-1])
        dev = k_w.device

        # Pass 1: Parallel Compact-WY exact chunk operator compilation across ALL chunks
        a_chunks, b_chunks, wy = self.compute_chunk_operators_batched(k_w, v_w, g_w, beta_w, chunk_size=c)
        n_chunks = int(wy["num_chunks"])

        # Pass 2: Work-efficient Blelloch parallel prefix scan in ceil(log2(N)) depth
        entry_states, s_final, a_total, b_total, scan_meta = self.blelloch_scan_exclusive_states(
            a_chunks, b_chunks, s0=s0_w
        )

        # Pass 3: Embarrassingly parallel intra-chunk output readout across ALL chunks
        outputs: Any | None = None
        if q_w is not None:
            if t_len == 0:
                outputs = torch.empty((b_sz, 0, h_v, d_v), dtype=orig_dtype, device=dev)
            else:
                pad = int(wy["pad"])
                q_p = (
                    torch.cat([q_w, torch.zeros((b_sz, pad, h_v, d_k), dtype=work_dtype, device=dev)], dim=1)
                    if pad > 0
                    else q_w
                )
                m_tot = b_sz * n_chunks * h_v
                q_c = q_p.view(b_sz, n_chunks, c, h_v, d_k).permute(0, 1, 3, 2, 4).reshape(m_tot, c, d_k)
                s_in_m = entry_states.reshape(m_tot, d_k, d_v)

                w_a = wy["w_a"]
                w_b = wy["w_b"]
                k_c = wy["k_c"]
                gamma_prev = wy["gamma_prev"]
                gamma_mat = wy["gamma_mat"]

                u_c = w_b - torch.bmm(w_a, s_in_m)                                    # (M, C, D_v)
                qk = torch.bmm(q_c, k_c.transpose(-1, -2))                            # (M, C, C)
                attn_intra = qk * gamma_mat                                           # strictly causal
                o_m = gamma_prev.unsqueeze(-1) * torch.bmm(q_c, s_in_m) + torch.bmm(attn_intra, u_c)
                outputs_w = (
                    o_m.view(b_sz, n_chunks, h_v, c, d_v)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(b_sz, n_chunks * c, h_v, d_v)[:, :t_len, :, :]
                )
                if z_w is not None:
                    outputs_w = outputs_w * torch.sigmoid(z_w)
                outputs = outputs_w.to(dtype=orig_dtype)

        depth = int(scan_meta["parallel_tree_depth"])
        elapsed_ms = (time.perf_counter() - t0) * 1e3

        s_final_out = convert_deltanet_state_layout(s_final, "kv", state_layout)
        entry_out = (
            convert_deltanet_state_layout(entry_states, "kv", state_layout)
            if return_chunk_entry_states
            else None
        )

        alpha_total = (
            torch.exp(g_w.sum(dim=1))
            if t_len > 0
            else torch.ones((b_sz, h_v), dtype=work_dtype, device=dev)
        )

        if was_unbatched:
            if outputs is not None:
                outputs = outputs.squeeze(0)
            s_final_out = s_final_out.squeeze(0)
            a_total = a_total.squeeze(0)
            b_total = b_total.squeeze(0)
            alpha_total = alpha_total.squeeze(0)
            if entry_out is not None:
                entry_out = entry_out.squeeze(0)

        op = AffineChunkOperator(
            a=a_total,
            b=b_total,
            num_tokens=t_len,
            chunk_size=c,
            num_chunks=n_chunks,
            parallel_tree_depth=depth,
            alpha_total=alpha_total,
        )
        tel = ChunkScanTelemetry(
            seq_len=t_len,
            chunk_size=c,
            num_chunks=n_chunks,
            parallel_tree_depth=depth,
            serial_chunk_depth=n_chunks,
            depth_reduction_vs_chunks_x=round(float(n_chunks) / float(max(1, depth)), 2) if n_chunks else 1.0,
            depth_reduction_vs_tokens_x=round(float(t_len) / float(max(1, depth)), 2) if t_len else 1.0,
            upsweep_compositions=int(scan_meta["upsweep_compositions"]),
            downsweep_applications=int(scan_meta["downsweep_applications"]),
            accumulate_dtype=str(work_dtype).replace("torch.", ""),
            used_triton=bool(scan_meta["used_triton"]),
            elapsed_ms=round(elapsed_ms, 4),
        )
        return ChunkScanResult(
            outputs=outputs,
            final_state=s_final_out,
            total_operator=op,
            telemetry=tel,
            chunk_entry_states=entry_out,
        )


# =============================================================================
# Section 4: Online Spectral Low-Rank Operator Compressor (Cold > 1M Books)
# =============================================================================


@dataclass(frozen=True)
class SpectralCompressionConfig:
    """Configuration for online spectral low-rank compression of cold library operators."""

    energy_threshold: float = MIN_SPECTRAL_ENERGY_THRESHOLD
    max_rank: int | None = None
    oversampling: int = 8
    power_iters: int = 2
    ema_decay: float = 0.80
    max_storage_ratio: float = 0.85
    enable_online_sketch: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.energy_threshold) or not (
            MIN_SPECTRAL_ENERGY_THRESHOLD <= self.energy_threshold <= 1.0
        ):
            raise KoopmanSpectralGateError(
                f"energy_threshold must be in [{MIN_SPECTRAL_ENERGY_THRESHOLD}, 1.0], "
                f"got {self.energy_threshold!r}"
            )
        if self.max_rank is not None and int(self.max_rank) < 1:
            raise ValueError(f"max_rank must be >= 1 or None, got {self.max_rank!r}")
        if int(self.oversampling) < 0 or int(self.power_iters) < 0:
            raise ValueError("oversampling and power_iters must be >= 0")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay!r}")
        if not (0.0 < self.max_storage_ratio <= 1.0):
            raise ValueError(f"max_storage_ratio must be in (0, 1], got {self.max_storage_ratio!r}")


@dataclass
class SpectralLowRankFactor:
    """Factored spectral representation `M = mu * I + U @ diag(S) @ Vh` (or dense fallback)."""

    is_low_rank: bool
    full_shape: tuple[int, ...]
    rank: int
    spectral_energy_retained: float
    min_head_spectral_energy: float
    dense_bytes: int
    compressed_bytes: int
    mu: Any | None = None     # `(..., H)` isotropic shift (only for square A)
    u: Any | None = None      # `(..., H, D_out, r)`
    s: Any | None = None      # `(..., H, r)`
    vh: Any | None = None     # `(..., H, r, D_in)`
    dense: Any | None = None  # `(..., H, D_out, D_in)` when kept exact full-rank

    @property
    def nbytes(self) -> int:
        if not self.is_low_rank:
            assert self.dense is not None
            return _tensor_nbytes(self.dense)
        tot = _tensor_nbytes(self.u) + _tensor_nbytes(self.s) + _tensor_nbytes(self.vh)
        if self.mu is not None:
            tot += _tensor_nbytes(self.mu)
        return tot

    def reconstruct(self) -> Any:
        """Materialize full dense tensor `(..., H, D_out, D_in)`."""
        torch = _get_torch()
        if not self.is_low_rank:
            assert self.dense is not None
            return self.dense.clone()
        assert self.u is not None and self.s is not None and self.vh is not None
        out = torch.matmul(self.u * self.s.unsqueeze(-2), self.vh)
        if self.mu is not None:
            d = int(out.shape[-1])
            eye = torch.eye(d, dtype=out.dtype, device=out.device)
            out = out + self.mu.unsqueeze(-1).unsqueeze(-1) * eye
        return out

    def matmul_right(self, x: Any) -> Any:
        """Compute `M @ x` in factored `O(r * D^2)` time without materializing dense `M`."""
        torch = _get_torch()
        if not self.is_low_rank:
            assert self.dense is not None
            return torch.matmul(self.dense, x)
        assert self.u is not None and self.s is not None and self.vh is not None
        x_d = x.to(dtype=self.u.dtype, device=self.u.device)
        # (..., H, r, D_in) @ (..., H, D_in, D_v) -> (..., H, r, D_v)
        proj = torch.matmul(self.vh, x_d)
        proj = proj * self.s.unsqueeze(-1)
        out = torch.matmul(self.u, proj)
        if self.mu is not None:
            out = out + self.mu.unsqueeze(-1).unsqueeze(-1) * x_d
        return out

    def clone(self) -> "SpectralLowRankFactor":
        return SpectralLowRankFactor(
            is_low_rank=self.is_low_rank,
            full_shape=self.full_shape,
            rank=self.rank,
            spectral_energy_retained=self.spectral_energy_retained,
            min_head_spectral_energy=self.min_head_spectral_energy,
            dense_bytes=self.dense_bytes,
            compressed_bytes=self.compressed_bytes,
            mu=self.mu.clone() if self.mu is not None else None,
            u=self.u.clone() if self.u is not None else None,
            s=self.s.clone() if self.s is not None else None,
            vh=self.vh.clone() if self.vh is not None else None,
            dense=self.dense.clone() if self.dense is not None else None,
        )


@dataclass
class CompressedAffineOperator:
    """Operator stored either as exact full-rank or >=0.999 spectral-energy low-rank factors."""

    a_factor: SpectralLowRankFactor
    b_factor: SpectralLowRankFactor
    num_tokens: int
    chunk_size: int
    num_chunks: int
    is_needle: bool = False
    used_online_sketch: bool = False

    @property
    def is_compressed(self) -> bool:
        return bool(self.a_factor.is_low_rank or self.b_factor.is_low_rank)

    @property
    def dense_bytes(self) -> int:
        return self.a_factor.dense_bytes + self.b_factor.dense_bytes

    @property
    def nbytes(self) -> int:
        return self.a_factor.nbytes + self.b_factor.nbytes

    @property
    def compression_ratio(self) -> float:
        return float(self.dense_bytes) / float(max(1, self.nbytes))

    @property
    def min_spectral_energy(self) -> float:
        return min(self.a_factor.min_head_spectral_energy, self.b_factor.min_head_spectral_energy)

    def reconstruct(self) -> AffineChunkOperator:
        return AffineChunkOperator(
            a=self.a_factor.reconstruct(),
            b=self.b_factor.reconstruct(),
            num_tokens=self.num_tokens,
            chunk_size=self.chunk_size,
            num_chunks=self.num_chunks,
        )

    def apply(self, s_in: Any | None) -> Any:
        """Apply `(A, B)` to `s_in`, exploiting factored `O(r * D^2)` matmul when compressed."""
        b_full = self.b_factor.reconstruct()
        if s_in is None:
            return b_full
        return self.a_factor.matmul_right(s_in) + b_full

    def clone(self) -> "CompressedAffineOperator":
        return CompressedAffineOperator(
            a_factor=self.a_factor.clone(),
            b_factor=self.b_factor.clone(),
            num_tokens=self.num_tokens,
            chunk_size=self.chunk_size,
            num_chunks=self.num_chunks,
            is_needle=self.is_needle,
            used_online_sketch=self.used_online_sketch,
        )


@dataclass
class OnlineSpectralRankStats:
    """Fast-learning online rank tracker per `(layer_idx, matrix_kind)`."""

    observations: int = 0
    ema_rank: float = 0.0
    last_rank: int = 0
    sketch_hits: int = 0
    exact_fallbacks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "observations": self.observations,
            "ema_rank": round(self.ema_rank, 3),
            "last_rank": self.last_rank,
            "sketch_hits": self.sketch_hits,
            "exact_fallbacks": self.exact_fallbacks,
        }


class OnlineSpectralOperatorCompressor:
    """Fast-learning online spectral low-rank compressor for cold library book operators.

    Enforces:
      - Exact full-rank preservation (`0.0` compression error) for active needles
        (`is_needle=True` or `preserve_exact=True`).
      - Strict `>= 0.999` per-head spectral energy retention gate on every compressed
        cold operator (fail-closed fallback to exact full-rank if low-rank cannot satisfy
        both the energy gate and storage savings!).
      - Online EMA rank learning per `(layer_idx, matrix_kind)` enabling fast randomized
        subspace iteration with exact Pythagorean energy verification.
    """

    def __init__(self, config: SpectralCompressionConfig | None = None) -> None:
        self.config = config or SpectralCompressionConfig()
        self._lock = threading.Lock()
        self._rank_stats: dict[tuple[int, str], OnlineSpectralRankStats] = {}

    def _get_stats(self, layer_idx: int, kind: str) -> OnlineSpectralRankStats:
        key = (int(layer_idx), kind)
        st = self._rank_stats.get(key)
        if st is None:
            st = OnlineSpectralRankStats()
            self._rank_stats[key] = st
        return st

    def _update_rank_ema(self, layer_idx: int, kind: str, observed_rank: int, *, sketch_hit: bool) -> None:
        with self._lock:
            st = self._get_stats(layer_idx, kind)
            st.observations += 1
            st.last_rank = int(observed_rank)
            if st.observations == 1:
                st.ema_rank = float(observed_rank)
            else:
                dec = self.config.ema_decay
                st.ema_rank = dec * st.ema_rank + (1.0 - dec) * float(observed_rank)
            if sketch_hit:
                st.sketch_hits += 1
            else:
                st.exact_fallbacks += 1

    def _predict_rank(self, layer_idx: int, kind: str) -> int | None:
        with self._lock:
            st = self._rank_stats.get((int(layer_idx), kind))
            if st is None or st.observations == 0:
                return None
            return max(1, int(math.ceil(st.ema_rank)))

    @staticmethod
    def _choose_rank_from_sv(
        s_vals: "torch.Tensor",
        total_energy_per_head: "torch.Tensor",
        threshold: float,
    ) -> tuple[int, float, float]:
        """Select smallest uniform rank `r` ensuring EVERY head retains >= `threshold` energy."""
        torch = _get_torch()
        # s_vals: (..., H, K), total_energy_per_head: (..., H)
        s2 = s_vals * s_vals
        cum_e = torch.cumsum(s2, dim=-1)
        eps = 1e-30
        zero_mask = total_energy_per_head <= eps
        safe_tot = torch.where(zero_mask, torch.ones_like(total_energy_per_head), total_energy_per_head)
        ratios = torch.where(
            zero_mask.unsqueeze(-1),
            torch.ones_like(cum_e),
            (cum_e / safe_tot.unsqueeze(-1)).clamp(0.0, 1.0),
        )
        # Minimum across all batch/head dims at each candidate rank k
        flat_ratios = ratios.reshape(-1, int(ratios.shape[-1]))
        min_ratios = flat_ratios.min(dim=0).values  # (K,)
        mean_ratios = flat_ratios.mean(dim=0)       # (K,)

        meets = torch.nonzero(min_ratios >= threshold, as_tuple=False)
        if meets.numel() == 0:
            k_max = int(ratios.shape[-1])
            return k_max, float(mean_ratios[-1].item()), float(min_ratios[-1].item())
        r = int(meets[0].item()) + 1
        return r, float(mean_ratios[r - 1].item()), float(min_ratios[r - 1].item())

    def _compress_matrix(
        self,
        mat: "torch.Tensor",
        *,
        layer_idx: int,
        kind: str,
        remove_isotropic_diag: bool,
        known_isotropic_shift: "torch.Tensor | None" = None,
        seed: int,
    ) -> tuple[SpectralLowRankFactor, bool]:
        """Compress one operator tensor `[..., H, D_out, D_in]` with strict >= 0.999 gate."""
        torch = _get_torch()
        orig_dtype = mat.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        m_w = mat.to(dtype=work_dtype)
        d_out, d_in = int(m_w.shape[-2]), int(m_w.shape[-1])
        min_dim = min(d_out, d_in)
        dense_bytes = _tensor_nbytes(mat)

        mu: Any | None = None
        if remove_isotropic_diag and d_out == d_in:
            if known_isotropic_shift is not None:
                # Exact analytical decay shift `alpha_total = exp(sum g_t)`:
                # makes `A - alpha_total * I` strictly rank <= span(K)!
                mu = known_isotropic_shift.to(dtype=work_dtype, device=m_w.device)
            else:
                diag_sum = torch.diagonal(m_w, dim1=-2, dim2=-1).sum(dim=-1)
                mu = diag_sum / float(d_out)
            eye = torch.eye(d_out, dtype=work_dtype, device=m_w.device)
            res = m_w - mu.unsqueeze(-1).unsqueeze(-1) * eye
        else:
            res = m_w

        total_e = (res * res).sum(dim=(-2, -1))  # (..., H)
        if bool((total_e <= 1e-24).all().item()):
            # Pure scalar multiple of identity (or exact zero)! Rank-0 exact compression!
            r = 1
            prefix = m_w.shape[:-2]
            u_z = torch.zeros((*prefix, d_out, r), dtype=orig_dtype, device=mat.device)
            s_z = torch.zeros((*prefix, r), dtype=orig_dtype, device=mat.device)
            vh_z = torch.zeros((*prefix, r, d_in), dtype=orig_dtype, device=mat.device)
            mu_out = mu.to(dtype=orig_dtype) if mu is not None else None
            comp_bytes = _tensor_nbytes(u_z) + _tensor_nbytes(s_z) + _tensor_nbytes(vh_z) + (
                _tensor_nbytes(mu_out) if mu_out is not None else 0
            )
            self._update_rank_ema(layer_idx, kind, 1, sketch_hit=True)
            return (
                SpectralLowRankFactor(
                    is_low_rank=True,
                    full_shape=tuple(int(x) for x in mat.shape),
                    rank=1,
                    spectral_energy_retained=1.0,
                    min_head_spectral_energy=1.0,
                    dense_bytes=dense_bytes,
                    compressed_bytes=comp_bytes,
                    mu=mu_out,
                    u=u_z,
                    s=s_z,
                    vh=vh_z,
                ),
                True,
            )

        cfg = self.config
        max_useful_rank = max(
            1,
            int(math.floor(cfg.max_storage_ratio * float(d_out * d_in) / float(d_out + d_in + 1))),
        )
        if cfg.max_rank is not None:
            max_useful_rank = min(max_useful_rank, int(cfg.max_rank))

        # Fast-learning online randomized subspace iteration path
        pred_r = self._predict_rank(layer_idx, kind)
        used_sketch = False
        u_sel = s_sel = vh_sel = None
        mean_e = min_e = 0.0
        r_sel = min_dim

        if cfg.enable_online_sketch and pred_r is not None:
            k_probe = min(min_dim, pred_r + cfg.oversampling)
            if k_probe < min_dim - 2 and pred_r <= max_useful_rank:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed) & 0x7FFFFFFF)
                omega = torch.randn((*res.shape[:-2], d_in, k_probe), generator=gen, dtype=work_dtype).to(
                    device=res.device
                )
                y = torch.matmul(res, omega)
                for _ in range(cfg.power_iters):
                    q_orth, _ = torch.linalg.qr(y, mode="reduced")
                    z_orth, _ = torch.linalg.qr(torch.matmul(res.transpose(-1, -2), q_orth), mode="reduced")
                    y = torch.matmul(res, z_orth)
                q_orth, _ = torch.linalg.qr(y, mode="reduced")  # (..., H, D_out, k_probe)
                b_proj = torch.matmul(q_orth.transpose(-1, -2), res)  # (..., H, k_probe, D_in)
                u_b, s_b, vh_b = torch.linalg.svd(b_proj, full_matrices=False)
                r_cand, mean_cand, min_cand = self._choose_rank_from_sv(s_b, total_e, cfg.energy_threshold)
                if min_cand >= cfg.energy_threshold:
                    u_sel = torch.matmul(q_orth, u_b[..., :r_cand])
                    s_sel = s_b[..., :r_cand]
                    vh_sel = vh_b[..., :r_cand, :]
                    r_sel, mean_e, min_e = r_cand, mean_cand, min_cand
                    used_sketch = True

        # Exact SVD fallback when no sketch prediction yet or sketch missed >= 0.999 gate
        if not used_sketch:
            u_f, s_f, vh_f = torch.linalg.svd(res, full_matrices=False)
            r_sel, mean_e, min_e = self._choose_rank_from_sv(s_f, total_e, cfg.energy_threshold)
            u_sel = u_f[..., :r_sel]
            s_sel = s_f[..., :r_sel]
            vh_sel = vh_f[..., :r_sel, :]

        self._update_rank_ema(layer_idx, kind, r_sel, sketch_hit=used_sketch)

        # Fail-closed check: only keep low-rank if it meets BOTH >= 0.999 gate AND storage savings!
        if min_e < cfg.energy_threshold or r_sel > max_useful_rank:
            return (
                SpectralLowRankFactor(
                    is_low_rank=False,
                    full_shape=tuple(int(x) for x in mat.shape),
                    rank=min_dim,
                    spectral_energy_retained=1.0,
                    min_head_spectral_energy=1.0,
                    dense_bytes=dense_bytes,
                    compressed_bytes=dense_bytes,
                    dense=mat.clone(),
                ),
                used_sketch,
            )

        assert u_sel is not None and s_sel is not None and vh_sel is not None
        u_out = u_sel.to(dtype=orig_dtype).contiguous()
        s_out = s_sel.to(dtype=orig_dtype).contiguous()
        vh_out = vh_sel.to(dtype=orig_dtype).contiguous()
        mu_out = mu.to(dtype=orig_dtype).contiguous() if mu is not None else None
        comp_bytes = _tensor_nbytes(u_out) + _tensor_nbytes(s_out) + _tensor_nbytes(vh_out) + (
            _tensor_nbytes(mu_out) if mu_out is not None else 0
        )

        # Verify actual post-cast reconstructed energy (fail-closed for fp16/bf16 rounding!)
        recon_res = torch.matmul(u_out.to(work_dtype) * s_out.to(work_dtype).unsqueeze(-2), vh_out.to(work_dtype))
        err_e = ((res - recon_res) ** 2).sum(dim=(-2, -1))
        zero_mask = total_e <= 1e-30
        safe_tot = torch.where(zero_mask, torch.ones_like(total_e), total_e)
        actual_retained = torch.where(
            zero_mask,
            torch.ones_like(total_e),
            (1.0 - err_e / safe_tot).clamp(0.0, 1.0),
        )
        actual_min_e = float(actual_retained.min().item())
        actual_mean_e = float(actual_retained.mean().item())
        if actual_min_e < cfg.energy_threshold or comp_bytes >= int(dense_bytes * cfg.max_storage_ratio):
            return (
                SpectralLowRankFactor(
                    is_low_rank=False,
                    full_shape=tuple(int(x) for x in mat.shape),
                    rank=min_dim,
                    spectral_energy_retained=1.0,
                    min_head_spectral_energy=1.0,
                    dense_bytes=dense_bytes,
                    compressed_bytes=dense_bytes,
                    dense=mat.clone(),
                ),
                used_sketch,
            )

        return (
            SpectralLowRankFactor(
                is_low_rank=True,
                full_shape=tuple(int(x) for x in mat.shape),
                rank=r_sel,
                spectral_energy_retained=actual_mean_e,
                min_head_spectral_energy=actual_min_e,
                dense_bytes=dense_bytes,
                compressed_bytes=comp_bytes,
                mu=mu_out,
                u=u_out,
                s=s_out,
                vh=vh_out,
            ),
            used_sketch,
        )

    def compress(
        self,
        op: AffineChunkOperator,
        *,
        layer_idx: int = 0,
        is_needle: bool = False,
        preserve_exact: bool = False,
        seed: int = 1337,
    ) -> CompressedAffineOperator:
        """Compress a cold operator with strict >= 0.999 gate; needles ALWAYS stay exact full-rank."""
        _validate_finite_tensor(op.a, "op.a")
        _validate_finite_tensor(op.b, "op.b")
        a_bytes = _tensor_nbytes(op.a)
        b_bytes = _tensor_nbytes(op.b)

        if is_needle or preserve_exact:
            a_fac = SpectralLowRankFactor(
                is_low_rank=False,
                full_shape=tuple(int(x) for x in op.a.shape),
                rank=min(int(op.a.shape[-2]), int(op.a.shape[-1])),
                spectral_energy_retained=1.0,
                min_head_spectral_energy=1.0,
                dense_bytes=a_bytes,
                compressed_bytes=a_bytes,
                dense=op.a.clone(),
            )
            b_fac = SpectralLowRankFactor(
                is_low_rank=False,
                full_shape=tuple(int(x) for x in op.b.shape),
                rank=min(int(op.b.shape[-2]), int(op.b.shape[-1])),
                spectral_energy_retained=1.0,
                min_head_spectral_energy=1.0,
                dense_bytes=b_bytes,
                compressed_bytes=b_bytes,
                dense=op.b.clone(),
            )
            return CompressedAffineOperator(
                a_factor=a_fac,
                b_factor=b_fac,
                num_tokens=op.num_tokens,
                chunk_size=op.chunk_size,
                num_chunks=op.num_chunks,
                is_needle=bool(is_needle),
                used_online_sketch=False,
            )

        a_fac, sk_a = self._compress_matrix(
            op.a,
            layer_idx=layer_idx,
            kind="A",
            remove_isotropic_diag=True,
            known_isotropic_shift=op.alpha_total,
            seed=seed,
        )
        b_fac, sk_b = self._compress_matrix(
            op.b,
            layer_idx=layer_idx,
            kind="B",
            remove_isotropic_diag=False,
            known_isotropic_shift=None,
            seed=seed ^ 0x5A5A5A,
        )
        return CompressedAffineOperator(
            a_factor=a_fac,
            b_factor=b_fac,
            num_tokens=op.num_tokens,
            chunk_size=op.chunk_size,
            num_chunks=op.num_chunks,
            is_needle=False,
            used_online_sketch=bool(sk_a or sk_b),
        )

    def get_learned_rank_stats(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                f"L{layer}_{kind}": st.to_dict()
                for (layer, kind), st in sorted(self._rank_stats.items())
            }


# =============================================================================
# Section 5: Merkle Hashing & Tamper-Evident Atomic Disk Store
# =============================================================================


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(65536)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    """Atomically write bytes via hidden temp file + flush + fsync + `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        with tmp_path.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _resolve_inside(base_dir: Path, filename: str) -> Path:
    """Fail-closed path traversal check ensuring `filename` resolves strictly inside `base_dir`."""
    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or "\x00" in filename
    ):
        raise KoopmanIntegrityError(f"Illegal cache filename: {filename!r}")
    base_res = base_dir.resolve()
    cand = (base_dir / filename).resolve()
    try:
        cand.relative_to(base_res)
    except ValueError as exc:
        raise KoopmanIntegrityError(f"Cache path escapes store root: {filename!r}") from exc
    return cand


def _tensor_content_digest(hasher: "hashlib._Hash", label: str, t: Any) -> None:
    """Update SHA-256 hasher with exact shape, dtype, and raw byte contents of tensor `t`."""
    torch = _get_torch()
    cpu_t = t.detach().to("cpu").contiguous()
    header = f"{label}:{tuple(int(x) for x in cpu_t.shape)}:{cpu_t.dtype}:".encode("utf-8")
    hasher.update(header)
    if cpu_t.numel() == 0:
        hasher.update(b"<empty>")
        return
    byte_view = cpu_t.view(torch.uint8).reshape(-1)
    if byte_view.numel() <= 4096:
        hasher.update(bytes(byte_view.tolist()))
    else:
        hasher.update(byte_view.numpy().tobytes())


def _compute_operator_tensor_digest(payload_tensors: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 across all named tensors of an operator payload."""
    h = hashlib.sha256()
    h.update(f"ver={VERSION}|".encode("utf-8"))
    for k in sorted(payload_tensors.keys()):
        _tensor_content_digest(h, k, payload_tensors[k])
    return h.hexdigest()


_IS_BIG_ENDIAN: bool = struct.pack("=h", 1) != struct.pack("<h", 1)


def _pack_token_ids_le(token_ids: Sequence[int]) -> bytes:
    """Fast C-level little-endian int64 packing of token IDs."""
    arr = array("q", token_ids)
    if _IS_BIG_ENDIAN:
        arr.byteswap()
    return arr.tobytes()


def _len_prefixed_utf8(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def compute_token_digest(token_ids: Sequence[int]) -> str:
    """Fast deterministic SHA-256 over a sequence of integer token IDs."""
    raw = _pack_token_ids_le(token_ids)
    h = hashlib.sha256()
    h.update(struct.pack("<Q", len(token_ids)))
    h.update(raw)
    return h.hexdigest()


def compute_merkle_root(leaf_hashes: Sequence[str]) -> str:
    """Compute canonical binary Merkle tree root over hex leaf hashes."""
    if not leaf_hashes:
        return _sha256_bytes(b"koopman-merkle-empty")
    level = [hashlib.sha256(b"leaf:" + h.encode("ascii")).hexdigest() for h in leaf_hashes]
    while len(level) > 1:
        nxt: list[str] = []
        n = len(level)
        for i in range(0, n, 2):
            left = level[i]
            right = level[i + 1] if (i + 1) < n else left
            nxt.append(hashlib.sha256(f"node:{left}:{right}".encode("ascii")).hexdigest())
        level = nxt
    return level[0]


def _chunk_key_prefix_hasher(
    book_id: str,
    layer_idx: int,
    model_fingerprint: str,
    extra_tag: str = "",
) -> "hashlib._Hash":
    """Build reusable SHA-256 prefix state for `(book_id, layer_idx, model_fingerprint, extra_tag)`."""
    h = hashlib.sha256()
    h.update(b"koopman_chunk_op:v1:")
    h.update(_len_prefixed_utf8(VERSION))
    h.update(_len_prefixed_utf8(book_id))
    h.update(_len_prefixed_utf8(model_fingerprint))
    h.update(_len_prefixed_utf8(extra_tag))
    h.update(struct.pack("<q", int(layer_idx)))
    return h


def compute_chunk_operator_key(
    book_id: str,
    chunk_tokens: Sequence[int],
    layer_idx: int,
    model_fingerprint: str,
    *,
    chunk_idx: int = 0,
    extra_tag: str = "",
) -> str:
    """SHA-256 content-addressed key for `(book_id, chunk_tokens, layer_idx, model_fingerprint)`."""
    if not book_id or not isinstance(book_id, str):
        raise ValueError("book_id must be a non-empty string")
    if not model_fingerprint or not isinstance(model_fingerprint, str):
        raise ValueError("model_fingerprint must be a non-empty string")
    raw = _pack_token_ids_le(chunk_tokens)
    h = _chunk_key_prefix_hasher(book_id, layer_idx, model_fingerprint, extra_tag)
    h.update(struct.pack("<QQ", int(chunk_idx), len(chunk_tokens)))
    h.update(raw)
    return h.hexdigest()


def compute_book_merkle_key(
    book_id: str,
    token_ids: Sequence[int],
    layer_idx: int,
    model_fingerprint: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    section_id: str | None = None,
) -> tuple[str, str, tuple[str, ...]]:
    """Compute `(book_cache_key, merkle_root, chunk_leaf_keys)` for a Book/Section."""
    if not book_id or not isinstance(book_id, str):
        raise ValueError("book_id must be a non-empty string")
    if not model_fingerprint or not isinstance(model_fingerprint, str):
        raise ValueError("model_fingerprint must be a non-empty string")
    c = max(1, int(chunk_size))
    n_tok = len(token_ids)
    extra = f"sec:{section_id}" if section_id else ""
    base_h = _chunk_key_prefix_hasher(book_id, layer_idx, model_fingerprint, extra)
    if n_tok == 0:
        h0 = base_h.copy()
        h0.update(struct.pack("<QQ", 0, 0))
        leaf_keys: tuple[str, ...] = (h0.hexdigest(),)
    else:
        raw_mv = memoryview(_pack_token_ids_le(token_ids))
        leaves: list[str] = []
        for idx, start in enumerate(range(0, n_tok, c)):
            end = min(n_tok, start + c)
            hc = base_h.copy()
            hc.update(struct.pack("<QQ", idx, end - start))
            hc.update(raw_mv[start * 8 : end * 8])
            leaves.append(hc.hexdigest())
        leaf_keys = tuple(leaves)
    merkle_root = compute_merkle_root(leaf_keys)
    hb = hashlib.sha256()
    hb.update(b"koopman_book_op:v1:")
    hb.update(_len_prefixed_utf8(VERSION))
    hb.update(_len_prefixed_utf8(book_id))
    hb.update(_len_prefixed_utf8(section_id or ""))
    hb.update(_len_prefixed_utf8(model_fingerprint))
    hb.update(struct.pack("<qQQ", int(layer_idx), c, n_tok))
    hb.update(merkle_root.encode("ascii"))
    return hb.hexdigest(), merkle_root, leaf_keys


def compute_prefix_merkle_key(
    ordered_book_keys: Sequence[str],
    layer_idx: int,
    model_fingerprint: str,
) -> str:
    """Deterministic Merkle chain key for an ordered prefix of composed books `[B_1, ..., B_k]`."""
    hb = hashlib.sha256()
    hb.update(b"koopman_prefix_state:v1:")
    hb.update(_len_prefixed_utf8(VERSION))
    hb.update(_len_prefixed_utf8(model_fingerprint))
    hb.update(struct.pack("<qQ", int(layer_idx), len(ordered_book_keys)))
    for bk in ordered_book_keys:
        hb.update(bk.encode("ascii"))
    return hb.hexdigest()


@dataclass
class CachedBookOperator:
    """Cached composable `(A_book, B_book)` operator entry (exact or spectral low-rank)."""

    cache_key: str
    book_id: str
    section_id: str | None
    layer_idx: int
    model_fingerprint: str
    merkle_root: str
    chunk_leaf_keys: tuple[str, ...]
    num_tokens: int
    num_chunks: int
    chunk_size: int
    operator: CompressedAffineOperator
    is_needle: bool = False
    storage_tier: str = "hot"  # "hot" | "cold_spectral" | "spilled_nvme"
    tensor_digest_sha256: str = ""
    created_at_s: float = field(default_factory=time.time)
    last_access_step: int = 0
    hit_count: int = 0

    @property
    def nbytes(self) -> int:
        return self.operator.nbytes

    @property
    def is_compressed(self) -> bool:
        return self.operator.is_compressed

    def apply(self, s_in: Any | None) -> Any:
        return self.operator.apply(s_in)

    def to_dense_operator(self) -> AffineChunkOperator:
        return self.operator.reconstruct()

    def to_serializable_tensors(self) -> dict[str, Any]:
        """Pack raw CPU tensors only (100% compatible with `torch.load(..., weights_only=True)`)."""
        out: dict[str, Any] = {}
        for prefix, fac in (("a", self.operator.a_factor), ("b", self.operator.b_factor)):
            if not fac.is_low_rank:
                assert fac.dense is not None
                out[f"{prefix}_dense"] = fac.dense.detach().to("cpu").contiguous()
            else:
                assert fac.u is not None and fac.s is not None and fac.vh is not None
                out[f"{prefix}_u"] = fac.u.detach().to("cpu").contiguous()
                out[f"{prefix}_s"] = fac.s.detach().to("cpu").contiguous()
                out[f"{prefix}_vh"] = fac.vh.detach().to("cpu").contiguous()
                if fac.mu is not None:
                    out[f"{prefix}_mu"] = fac.mu.detach().to("cpu").contiguous()
        return out


@dataclass
class PrefixStateEntry:
    """Cached cumulative recurrent state `S` after an ordered sequence of books."""

    prefix_key: str
    ordered_book_keys: tuple[str, ...]
    layer_idx: int
    model_fingerprint: str
    state: Any  # Tensor `[H_v, D_k, D_v]`
    total_tokens: int
    state_sha256: str
    created_at_s: float = field(default_factory=time.time)
    last_access_step: int = 0

    @property
    def nbytes(self) -> int:
        return _tensor_nbytes(self.state)


class KoopmanDiskOperatorStore:
    """Atomic, SHA-256 tamper-evident disk store under `<state_dir>/koopman_prefill_cache/`."""

    def __init__(self, state_dir: str | os.PathLike[str], *, max_disk_bytes: int | None = None) -> None:
        if not isinstance(state_dir, (str, os.PathLike)):
            raise KoopmanIntegrityError(f"Invalid state_dir type: {type(state_dir).__name__}")
        raw = str(state_dir)
        if not raw.strip() or "\x00" in raw:
            raise KoopmanIntegrityError("state_dir must be a non-empty valid filesystem path")
        self.state_dir = Path(raw)
        self.root_dir = self.state_dir / CACHE_SUBDIR_NAME
        self.max_disk_bytes = None if max_disk_bytes is None else max(1, int(max_disk_bytes))
        self._lock = threading.Lock()

    def _validate_cache_key(self, cache_key: str) -> str:
        if (
            not isinstance(cache_key, str)
            or len(cache_key) != 64
            or any(ch not in "0123456789abcdef" for ch in cache_key)
        ):
            raise KoopmanIntegrityError(f"Invalid SHA-256 cache_key: {cache_key!r}")
        return cache_key

    def _entry_paths(self, cache_key: str) -> tuple[Path, Path]:
        k = self._validate_cache_key(cache_key)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        pt_path = _resolve_inside(self.root_dir, f"{k}.pt")
        mf_path = _resolve_inside(self.root_dir, f"{k}.manifest.json")
        return pt_path, mf_path

    def save_operator(self, entry: CachedBookOperator) -> Path:
        """Atomically persist `entry` with SHA-256 payload, tensor, and manifest digests."""
        torch = _get_torch()
        with self._lock:
            pt_path, mf_path = self._entry_paths(entry.cache_key)
            tensors = entry.to_serializable_tensors()
            for name, t in tensors.items():
                _validate_finite_tensor(t, f"disk_save.{name}")
            tensor_digest = _compute_operator_tensor_digest(tensors)

            # 1. Atomically write raw tensor dict via hidden temp file + fsync + os.replace
            tmp_pt = self.root_dir / f".{pt_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
            try:
                with tmp_pt.open("wb") as f:
                    torch.save(tensors, f)
                    f.flush()
                    os.fsync(f.fileno())
                payload_sha = _sha256_file(tmp_pt)
                payload_size = int(tmp_pt.stat().st_size)
                if self.max_disk_bytes is not None and payload_size > self.max_disk_bytes:
                    raise KoopmanCacheBudgetError(
                        f"Operator payload ({payload_size} B) exceeds disk cap ({self.max_disk_bytes} B)"
                    )
                os.replace(tmp_pt, pt_path)
            finally:
                if tmp_pt.exists():
                    try:
                        tmp_pt.unlink()
                    except OSError:
                        pass

            # 2. Build self-authenticated manifest JSON
            manifest_body: dict[str, Any] = {
                "schema": MANIFEST_SCHEMA,
                "version": VERSION,
                "cache_key": entry.cache_key,
                "book_id": entry.book_id,
                "section_id": entry.section_id,
                "layer_idx": int(entry.layer_idx),
                "model_fingerprint": entry.model_fingerprint,
                "merkle_root": entry.merkle_root,
                "chunk_leaf_keys": list(entry.chunk_leaf_keys),
                "num_tokens": int(entry.num_tokens),
                "num_chunks": int(entry.num_chunks),
                "chunk_size": int(entry.chunk_size),
                "is_needle": bool(entry.is_needle),
                "storage_tier": entry.storage_tier,
                "a_low_rank": bool(entry.operator.a_factor.is_low_rank),
                "a_full_shape": list(entry.operator.a_factor.full_shape),
                "a_rank": int(entry.operator.a_factor.rank),
                "a_energy": float(entry.operator.a_factor.spectral_energy_retained),
                "a_min_energy": float(entry.operator.a_factor.min_head_spectral_energy),
                "a_dense_bytes": int(entry.operator.a_factor.dense_bytes),
                "b_low_rank": bool(entry.operator.b_factor.is_low_rank),
                "b_full_shape": list(entry.operator.b_factor.full_shape),
                "b_rank": int(entry.operator.b_factor.rank),
                "b_energy": float(entry.operator.b_factor.spectral_energy_retained),
                "b_min_energy": float(entry.operator.b_factor.min_head_spectral_energy),
                "b_dense_bytes": int(entry.operator.b_factor.dense_bytes),
                "used_online_sketch": bool(entry.operator.used_online_sketch),
                "payload_file": pt_path.name,
                "payload_size_bytes": payload_size,
                "payload_sha256": payload_sha,
                "tensor_digest_sha256": tensor_digest,
                "created_at_s": float(entry.created_at_s),
            }
            manifest_sha = _sha256_bytes(_canonical_json_bytes(manifest_body))
            manifest_doc = dict(manifest_body)
            manifest_doc["manifest_sha256"] = manifest_sha
            _atomic_write_bytes(mf_path, _canonical_json_bytes(manifest_doc))
            entry.tensor_digest_sha256 = tensor_digest
            return mf_path

    def verify_entry(
        self,
        cache_key: str,
        *,
        expected_model_fingerprint: str | None = None,
        expected_layer_idx: int | None = None,
    ) -> dict[str, Any]:
        """Verify manifest signature, payload size, and payload SHA-256 WITHOUT loading torch."""
        pt_path, mf_path = self._entry_paths(cache_key)
        if not mf_path.is_file():
            raise KoopmanIntegrityError(f"Missing operator manifest: {mf_path.name}")
        try:
            doc = json.loads(mf_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KoopmanIntegrityError(f"Corrupt manifest JSON ({mf_path.name}): {exc}") from exc

        if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
            raise KoopmanIntegrityError(f"Invalid manifest schema in {mf_path.name}")
        claimed_msha = doc.get("manifest_sha256")
        if not isinstance(claimed_msha, str):
            raise KoopmanIntegrityError(f"Missing manifest_sha256 in {mf_path.name}")
        body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
        actual_msha = _sha256_bytes(_canonical_json_bytes(body))
        if actual_msha != claimed_msha:
            raise KoopmanIntegrityError(
                f"Manifest SHA-256 tamper detected for {cache_key}: expected {claimed_msha}, got {actual_msha}"
            )
        if doc.get("cache_key") != cache_key:
            raise KoopmanIntegrityError(f"Manifest cache_key mismatch for {cache_key}")
        if expected_model_fingerprint is not None and doc.get("model_fingerprint") != expected_model_fingerprint:
            raise KoopmanIntegrityError(
                f"Model fingerprint mismatch: expected {expected_model_fingerprint!r}, got {doc.get('model_fingerprint')!r}"
            )
        if expected_layer_idx is not None and int(doc.get("layer_idx", -1)) != int(expected_layer_idx):
            raise KoopmanIntegrityError(
                f"Layer index mismatch: expected {expected_layer_idx}, got {doc.get('layer_idx')!r}"
            )

        payload_file = doc.get("payload_file")
        if not isinstance(payload_file, str):
            raise KoopmanIntegrityError("Missing payload_file in manifest")
        resolved_pt = _resolve_inside(self.root_dir, payload_file)
        if resolved_pt != pt_path or not resolved_pt.is_file():
            raise KoopmanIntegrityError(f"Missing or mismatched payload file: {payload_file!r}")

        actual_size = int(resolved_pt.stat().st_size)
        if actual_size != int(doc.get("payload_size_bytes", -1)):
            raise KoopmanIntegrityError(
                f"Payload size mismatch for {cache_key}: expected {doc.get('payload_size_bytes')}, got {actual_size}"
            )
        actual_psha = _sha256_file(resolved_pt)
        if actual_psha != doc.get("payload_sha256"):
            raise KoopmanIntegrityError(
                f"Payload SHA-256 tamper detected for {cache_key}: "
                f"expected {doc.get('payload_sha256')}, got {actual_psha}"
            )
        return doc

    def load_operator(
        self,
        cache_key: str,
        *,
        expected_model_fingerprint: str | None = None,
        expected_layer_idx: int | None = None,
        device: Any | None = None,
    ) -> CachedBookOperator:
        """Load and strictly verify a persisted operator (`weights_only=True`, fail-closed)."""
        torch = _get_torch()
        with self._lock:
            doc = self.verify_entry(
                cache_key,
                expected_model_fingerprint=expected_model_fingerprint,
                expected_layer_idx=expected_layer_idx,
            )
            pt_path, _ = self._entry_paths(cache_key)
            try:
                tensors = torch.load(pt_path, map_location="cpu", weights_only=True)
            except Exception as exc:
                raise KoopmanIntegrityError(f"Failed to load tensor payload {pt_path.name}: {exc}") from exc
            if not isinstance(tensors, dict):
                raise KoopmanIntegrityError("Persisted payload must be a tensor dict")
            for name, t in tensors.items():
                try:
                    _validate_finite_tensor(t, f"disk_load.{name}")
                except ValueError as exc:
                    raise KoopmanIntegrityError(str(exc)) from exc

            actual_tdigest = _compute_operator_tensor_digest(tensors)
            if actual_tdigest != doc.get("tensor_digest_sha256"):
                raise KoopmanIntegrityError(
                    f"Tensor digest tamper detected for {cache_key}: "
                    f"expected {doc.get('tensor_digest_sha256')}, got {actual_tdigest}"
                )

            def _rebuild_factor(prefix: str) -> SpectralLowRankFactor:
                low_rank = bool(doc[f"{prefix}_low_rank"])
                full_shape = tuple(int(x) for x in doc[f"{prefix}_full_shape"])
                dense_bytes = int(doc[f"{prefix}_dense_bytes"])
                if not low_rank:
                    dense = tensors.get(f"{prefix}_dense")
                    if dense is None or tuple(int(x) for x in dense.shape) != full_shape:
                        raise KoopmanIntegrityError(f"Missing or shape-mismatched {prefix}_dense tensor")
                    if device is not None:
                        dense = dense.to(device=device)
                    return SpectralLowRankFactor(
                        is_low_rank=False,
                        full_shape=full_shape,
                        rank=int(doc[f"{prefix}_rank"]),
                        spectral_energy_retained=float(doc[f"{prefix}_energy"]),
                        min_head_spectral_energy=float(doc[f"{prefix}_min_energy"]),
                        dense_bytes=dense_bytes,
                        compressed_bytes=_tensor_nbytes(dense),
                        dense=dense,
                    )
                u = tensors.get(f"{prefix}_u")
                s = tensors.get(f"{prefix}_s")
                vh = tensors.get(f"{prefix}_vh")
                mu = tensors.get(f"{prefix}_mu")
                if u is None or s is None or vh is None:
                    raise KoopmanIntegrityError(f"Incomplete low-rank tensors for {prefix}")
                if device is not None:
                    u = u.to(device=device)
                    s = s.to(device=device)
                    vh = vh.to(device=device)
                    if mu is not None:
                        mu = mu.to(device=device)
                c_bytes = _tensor_nbytes(u) + _tensor_nbytes(s) + _tensor_nbytes(vh) + (
                    _tensor_nbytes(mu) if mu is not None else 0
                )
                return SpectralLowRankFactor(
                    is_low_rank=True,
                    full_shape=full_shape,
                    rank=int(doc[f"{prefix}_rank"]),
                    spectral_energy_retained=float(doc[f"{prefix}_energy"]),
                    min_head_spectral_energy=float(doc[f"{prefix}_min_energy"]),
                    dense_bytes=dense_bytes,
                    compressed_bytes=c_bytes,
                    mu=mu,
                    u=u,
                    s=s,
                    vh=vh,
                )

            a_fac = _rebuild_factor("a")
            b_fac = _rebuild_factor("b")
            comp_op = CompressedAffineOperator(
                a_factor=a_fac,
                b_factor=b_fac,
                num_tokens=int(doc["num_tokens"]),
                chunk_size=int(doc["chunk_size"]),
                num_chunks=int(doc["num_chunks"]),
                is_needle=bool(doc["is_needle"]),
                used_online_sketch=bool(doc.get("used_online_sketch", False)),
            )
            return CachedBookOperator(
                cache_key=cache_key,
                book_id=str(doc["book_id"]),
                section_id=doc.get("section_id"),
                layer_idx=int(doc["layer_idx"]),
                model_fingerprint=str(doc["model_fingerprint"]),
                merkle_root=str(doc["merkle_root"]),
                chunk_leaf_keys=tuple(str(x) for x in doc.get("chunk_leaf_keys", ())),
                num_tokens=int(doc["num_tokens"]),
                num_chunks=int(doc["num_chunks"]),
                chunk_size=int(doc["chunk_size"]),
                operator=comp_op,
                is_needle=bool(doc["is_needle"]),
                storage_tier=str(doc.get("storage_tier", "hot")),
                tensor_digest_sha256=actual_tdigest,
                created_at_s=float(doc.get("created_at_s", time.time())),
            )

    def has_entry(self, cache_key: str) -> bool:
        """Return True if either payload or manifest exists (so partial deletion triggers tamper check)."""
        try:
            pt_path, mf_path = self._entry_paths(cache_key)
        except KoopmanIntegrityError:
            return False
        return pt_path.is_file() or mf_path.is_file()

    def delete_operator(self, cache_key: str) -> bool:
        with self._lock:
            pt_path, mf_path = self._entry_paths(cache_key)
            removed = False
            for p in (pt_path, mf_path):
                if p.exists():
                    p.unlink()
                    removed = True
            return removed

    def list_keys(self) -> list[str]:
        if not self.root_dir.is_dir():
            return []
        keys: list[str] = []
        for p in sorted(self.root_dir.glob("*.manifest.json")):
            stem = p.name[: -len(".manifest.json")]
            if len(stem) == 64:
                keys.append(stem)
        return keys

    def disk_usage_bytes(self) -> int:
        if not self.root_dir.is_dir():
            return 0
        return sum(int(p.stat().st_size) for p in self.root_dir.iterdir() if p.is_file())


# =============================================================================
# Section 6: Composable Book/Section Merkle Operator Cache with LRU & NVMe Spill
# =============================================================================


class LibraryChunkOperatorCache:
    """Content-addressed Merkle cache of composable Book/Section `(A, B)` operators & Prefix States.

    Features:
      - Keyed by SHA-256 of `(book_id, chunk_tokens, layer_idx, model_fingerprint)`.
      - Strict dual-silicon memory budget (`<= 1.5 GiB` RTX 5090, `<= 12.0 GiB` DGX Spark,
        or custom smaller budget) with deterministic LRU eviction.
      - Optional NVMe spill & reload under `<state_dir>/koopman_prefill_cache/` with
        fail-closed SHA-256 tamper rejection.
      - Optional online spectral low-rank compression (`>= 0.999` energy gate) for cold
        library books, while preserving active needles at exact full-rank.
    """

    def __init__(
        self,
        *,
        model_fingerprint: str = "Qwen/Qwen4-35B-A3B",
        profile: KoopmanSiliconProfile = RTX5090_KOOPMAN_PROFILE,
        max_memory_bytes: int | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        nvme_spill: bool | None = None,
        compressor: OnlineSpectralOperatorCompressor | None = None,
        compress_cold_books: bool = False,
    ) -> None:
        if not model_fingerprint or not model_fingerprint.strip():
            raise ValueError("model_fingerprint must be non-empty")
        self.model_fingerprint = model_fingerprint
        self.profile = profile
        cap = profile.max_cache_bytes if max_memory_bytes is None else int(max_memory_bytes)
        if cap <= 0:
            raise ValueError(f"max_memory_bytes must be > 0, got {cap!r}")
        if cap > profile.max_cache_bytes:
            raise KoopmanCacheBudgetError(
                f"Requested max_memory_bytes={cap} exceeds {profile.name} ceiling {profile.max_cache_bytes}"
            )
        self.max_memory_bytes = cap
        self.nvme_spill_enabled = bool(profile.nvme_spill_enabled if nvme_spill is None else nvme_spill)
        self.disk_store = (
            KoopmanDiskOperatorStore(state_dir, max_disk_bytes=profile.nvme_spill_max_bytes)
            if state_dir is not None
            else None
        )
        self.compressor = compressor or OnlineSpectralOperatorCompressor()
        self.compress_cold_books = bool(compress_cold_books)

        self._lock = threading.Lock()
        self._book_ops: OrderedDict[str, CachedBookOperator] = OrderedDict()
        self._prefix_states: OrderedDict[str, PrefixStateEntry] = OrderedDict()
        self._current_bytes: int = 0
        self._step: int = 0

        # Accounting counters
        self.hits: int = 0
        self.misses: int = 0
        self.disk_reloads: int = 0
        self.spills_to_disk: int = 0
        self.evictions: int = 0
        self.prefix_hits: int = 0
        self.tamper_rejections: int = 0

    @property
    def current_memory_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    def _evict_if_needed_locked(self, incoming_bytes: int, *, protect_key: str | None = None) -> None:
        """Evict LRU entries (prefix states first if older, then book operators) until within cap."""
        if incoming_bytes > self.max_memory_bytes:
            raise KoopmanCacheBudgetError(
                f"Single entry ({incoming_bytes} B) exceeds cache memory budget ({self.max_memory_bytes} B)"
            )
        while self._current_bytes + incoming_bytes > self.max_memory_bytes:
            # Choose the globally least-recently-used entry across book ops & prefix states
            oldest_book_key: str | None = None
            oldest_book_step: int | None = None
            for k, entry in self._book_ops.items():
                if k == protect_key:
                    continue
                oldest_book_key = k
                oldest_book_step = entry.last_access_step
                break

            oldest_pref_key: str | None = None
            oldest_pref_step: int | None = None
            for k, entry in self._prefix_states.items():
                if k == protect_key:
                    continue
                oldest_pref_key = k
                oldest_pref_step = entry.last_access_step
                break

            if oldest_book_key is None and oldest_pref_key is None:
                raise KoopmanCacheBudgetError("Unable to evict sufficient memory to satisfy cache budget")

            evict_prefix = (
                oldest_pref_key is not None
                and (oldest_book_step is None or int(oldest_pref_step or 0) <= oldest_book_step)
            )
            if evict_prefix:
                assert oldest_pref_key is not None
                popped_p = self._prefix_states.pop(oldest_pref_key)
                self._current_bytes -= popped_p.nbytes
                self.evictions += 1
            else:
                assert oldest_book_key is not None
                popped_b = self._book_ops.pop(oldest_book_key)
                self._current_bytes -= popped_b.nbytes
                self.evictions += 1
                if self.nvme_spill_enabled and self.disk_store is not None:
                    try:
                        popped_b.storage_tier = "spilled_nvme"
                        self.disk_store.save_operator(popped_b)
                        self.spills_to_disk += 1
                    except KoopmanCacheBudgetError:
                        # Spill failed disk cap; entry remains safely evicted from RAM
                        pass

    def put_book_operator(
        self,
        *,
        book_id: str,
        token_ids: Sequence[int],
        layer_idx: int,
        operator: AffineChunkOperator,
        section_id: str | None = None,
        is_needle: bool = False,
        compress: bool | None = None,
        persist_to_disk: bool = False,
        temp_c: float | None = None,
    ) -> CachedBookOperator:
        """Store a composable book/section `(A, B)` operator under its SHA-256 Merkle key."""
        _validate_finite_tensor(operator.a, "operator.a")
        _validate_finite_tensor(operator.b, "operator.b")

        cache_key, merkle_root, leaf_keys = compute_book_merkle_key(
            book_id=book_id,
            token_ids=token_ids,
            layer_idx=layer_idx,
            model_fingerprint=self.model_fingerprint,
            chunk_size=operator.chunk_size,
            section_id=section_id,
        )

        thermal = self.profile.thermal_state(temp_c)
        want_compress = self.compress_cold_books if compress is None else bool(compress)
        # Needles ALWAYS stay exact full-rank; background compression pauses under thermal throttle!
        do_compress = want_compress and (not is_needle) and bool(thermal["background_compression_allowed"])

        comp_op = self.compressor.compress(
            operator,
            layer_idx=layer_idx,
            is_needle=is_needle,
            preserve_exact=(not do_compress),
            seed=int(cache_key[:8], 16),
        )
        tier = "cold_spectral" if comp_op.is_compressed else "hot"
        entry = CachedBookOperator(
            cache_key=cache_key,
            book_id=book_id,
            section_id=section_id,
            layer_idx=int(layer_idx),
            model_fingerprint=self.model_fingerprint,
            merkle_root=merkle_root,
            chunk_leaf_keys=leaf_keys,
            num_tokens=len(token_ids),
            num_chunks=operator.num_chunks,
            chunk_size=operator.chunk_size,
            operator=comp_op,
            is_needle=bool(is_needle),
            storage_tier=tier,
        )
        entry.tensor_digest_sha256 = _compute_operator_tensor_digest(entry.to_serializable_tensors())

        with self._lock:
            self._step += 1
            entry.last_access_step = self._step
            if cache_key in self._book_ops:
                old = self._book_ops.pop(cache_key)
                self._current_bytes -= old.nbytes
            self._evict_if_needed_locked(entry.nbytes, protect_key=cache_key)
            self._book_ops[cache_key] = entry
            self._current_bytes += entry.nbytes

        if persist_to_disk and self.disk_store is not None:
            self.disk_store.save_operator(entry)

        return entry

    def get_book_operator_by_key(
        self,
        cache_key: str,
        *,
        layer_idx: int | None = None,
        raise_on_tamper: bool = False,
        device: Any | None = None,
    ) -> CachedBookOperator | None:
        """Retrieve a cached book operator from RAM/VRAM or tamper-verified NVMe spill."""
        with self._lock:
            entry = self._book_ops.get(cache_key)
            if entry is not None:
                if layer_idx is not None and entry.layer_idx != int(layer_idx):
                    self.misses += 1
                    return None
                self._step += 1
                entry.last_access_step = self._step
                entry.hit_count += 1
                self._book_ops.move_to_end(cache_key)
                self.hits += 1
                return entry

        # Try tamper-evident NVMe spill reload
        if self.disk_store is not None and self.disk_store.has_entry(cache_key):
            try:
                loaded = self.disk_store.load_operator(
                    cache_key,
                    expected_model_fingerprint=self.model_fingerprint,
                    expected_layer_idx=layer_idx,
                    device=device,
                )
            except KoopmanIntegrityError:
                with self._lock:
                    self.tamper_rejections += 1
                    self.misses += 1
                if raise_on_tamper:
                    raise
                return None

            with self._lock:
                self._step += 1
                loaded.last_access_step = self._step
                loaded.hit_count += 1
                loaded.storage_tier = "cold_spectral" if loaded.is_compressed else "hot"
                self._evict_if_needed_locked(loaded.nbytes, protect_key=cache_key)
                self._book_ops[cache_key] = loaded
                self._current_bytes += loaded.nbytes
                self.hits += 1
                self.disk_reloads += 1
            return loaded

        with self._lock:
            self.misses += 1
        return None

    def get_book_operator(
        self,
        *,
        book_id: str,
        token_ids: Sequence[int],
        layer_idx: int,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        section_id: str | None = None,
        raise_on_tamper: bool = False,
        device: Any | None = None,
    ) -> CachedBookOperator | None:
        """Look up a cached book/section operator by its content-addressed Merkle key."""
        cache_key, _, _ = compute_book_merkle_key(
            book_id=book_id,
            token_ids=token_ids,
            layer_idx=layer_idx,
            model_fingerprint=self.model_fingerprint,
            chunk_size=chunk_size,
            section_id=section_id,
        )
        return self.get_book_operator_by_key(
            cache_key,
            layer_idx=layer_idx,
            raise_on_tamper=raise_on_tamper,
            device=device,
        )

    def put_chunk_operator(
        self,
        *,
        book_id: str,
        chunk_tokens: Sequence[int],
        layer_idx: int,
        operator: AffineChunkOperator,
        chunk_idx: int = 0,
        is_needle: bool = False,
        compress: bool | None = None,
        persist_to_disk: bool = False,
        temp_c: float | None = None,
    ) -> CachedBookOperator:
        """Store a single chunk operator keyed by `(book_id, chunk_tokens, layer_idx, model_fingerprint)`."""
        return self.put_book_operator(
            book_id=book_id,
            token_ids=chunk_tokens,
            layer_idx=layer_idx,
            operator=operator,
            section_id=f"chunk:{int(chunk_idx)}",
            is_needle=is_needle,
            compress=compress,
            persist_to_disk=persist_to_disk,
            temp_c=temp_c,
        )

    def get_chunk_operator(
        self,
        *,
        book_id: str,
        chunk_tokens: Sequence[int],
        layer_idx: int,
        chunk_idx: int = 0,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        raise_on_tamper: bool = False,
        device: Any | None = None,
    ) -> CachedBookOperator | None:
        """Retrieve a single chunk operator keyed by `(book_id, chunk_tokens, layer_idx, model_fingerprint)`."""
        return self.get_book_operator(
            book_id=book_id,
            token_ids=chunk_tokens,
            layer_idx=layer_idx,
            chunk_size=chunk_size,
            section_id=f"chunk:{int(chunk_idx)}",
            raise_on_tamper=raise_on_tamper,
            device=device,
        )

    def put_prefix_state(
        self,
        ordered_book_keys: Sequence[str],
        layer_idx: int,
        state: Any,
        total_tokens: int,
    ) -> PrefixStateEntry:
        """Memoize an exact prefix state `S` after an ordered sequence of books."""
        _validate_finite_tensor(state, "prefix_state")
        keys_t = tuple(ordered_book_keys)
        pkey = compute_prefix_merkle_key(keys_t, layer_idx, self.model_fingerprint)
        s_clone = state.detach().clone()
        sha = _compute_operator_tensor_digest({"state": s_clone})
        entry = PrefixStateEntry(
            prefix_key=pkey,
            ordered_book_keys=keys_t,
            layer_idx=int(layer_idx),
            model_fingerprint=self.model_fingerprint,
            state=s_clone,
            total_tokens=int(total_tokens),
            state_sha256=sha,
        )
        with self._lock:
            self._step += 1
            entry.last_access_step = self._step
            if pkey in self._prefix_states:
                old = self._prefix_states.pop(pkey)
                self._current_bytes -= old.nbytes
            self._evict_if_needed_locked(entry.nbytes, protect_key=pkey)
            self._prefix_states[pkey] = entry
            self._current_bytes += entry.nbytes
        return entry

    def match_longest_prefix_state(
        self,
        ordered_book_keys: Sequence[str],
        layer_idx: int,
    ) -> tuple[int, Any | None]:
        """Find longest cached prefix `[0..k)` in the Merkle tree, returning `(k, cloned_state)`."""
        n = len(ordered_book_keys)
        for k in range(n, 0, -1):
            pkey = compute_prefix_merkle_key(ordered_book_keys[:k], layer_idx, self.model_fingerprint)
            with self._lock:
                entry = self._prefix_states.get(pkey)
                if entry is not None:
                    self._step += 1
                    entry.last_access_step = self._step
                    self._prefix_states.move_to_end(pkey)
                    self.prefix_hits += 1
                    # Clone-safe restoration so downstream mutation never corrupts cache!
                    return k, entry.state.clone()
        return 0, None

    def contains_in_memory(self, cache_key: str) -> bool:
        with self._lock:
            return cache_key in self._book_ops

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_lookups = self.hits + self.misses
            return {
                "profile": self.profile.name,
                "model_fingerprint": self.model_fingerprint,
                "resident_book_operators": len(self._book_ops),
                "resident_prefix_states": len(self._prefix_states),
                "current_memory_bytes": self._current_bytes,
                "max_memory_bytes": self.max_memory_bytes,
                "memory_utilization": round(float(self._current_bytes) / float(self.max_memory_bytes), 4),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(float(self.hits) / float(max(1, total_lookups)), 4),
                "prefix_hits": self.prefix_hits,
                "disk_reloads": self.disk_reloads,
                "spills_to_disk": self.spills_to_disk,
                "evictions": self.evictions,
                "tamper_rejections": self.tamper_rejections,
                "disk_usage_bytes": self.disk_store.disk_usage_bytes() if self.disk_store is not None else 0,
                "learned_spectral_ranks": self.compressor.get_learned_rank_stats(),
            }


# =============================================================================
# Section 7: Unified BlackwellKoopmanChunkPrefillEngine
# =============================================================================


@dataclass
class BookSpec:
    """Descriptor for a Library Book or Section participating in composable prefill."""

    book_id: str
    token_ids: Sequence[int]
    k: Any | None = None       # Optional `(T, H_k, D_k)` when compiling on cache miss
    v: Any | None = None       # Optional `(T, H_v, D_v)`
    g: Any | None = None       # Optional `(T, H_v)` log-decay <= 0
    alpha: Any | None = None   # Optional `(T, H_v)` decay in (0, 1]
    beta: Any | None = None    # Optional `(T, H_v)` step size in [0, 2]
    section_id: str | None = None
    is_needle: bool = False
    compress_if_cold: bool | None = None
    persist_to_disk: bool = False


@dataclass(frozen=True)
class BookCompositionStep:
    """Audit record for one book/section during composable library assembly."""

    book_id: str
    section_id: str | None
    cache_key: str
    num_tokens: int
    source: str  # "prefix_state_hit" | "operator_cache_hit" | "compiled_parallel_scan"
    flops_skipped: bool
    is_compressed: bool
    is_needle: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "section_id": self.section_id,
            "cache_key": self.cache_key,
            "num_tokens": self.num_tokens,
            "source": self.source,
            "flops_skipped": self.flops_skipped,
            "is_compressed": self.is_compressed,
            "is_needle": self.is_needle,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class LibraryCompositionResult:
    """Result of composing an ordered library of books/sections onto a DeltaNet layer state."""

    layer_idx: int
    final_state: Any
    merkle_root: str
    steps: tuple[BookCompositionStep, ...]
    tokens_total: int
    tokens_skipped: int
    flop_skip_ratio: float
    books_from_prefix_state: int
    books_composed_from_cache: int
    books_compiled_fresh: int
    elapsed_ms: float
    thermal_status: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "merkle_root": self.merkle_root,
            "steps": [s.to_dict() for s in self.steps],
            "tokens_total": self.tokens_total,
            "tokens_skipped": self.tokens_skipped,
            "flop_skip_ratio": self.flop_skip_ratio,
            "books_from_prefix_state": self.books_from_prefix_state,
            "books_composed_from_cache": self.books_composed_from_cache,
            "books_compiled_fresh": self.books_compiled_fresh,
            "elapsed_ms": self.elapsed_ms,
            "thermal_status": self.thermal_status,
        }


@dataclass
class MultiLayerLibraryCompositionResult:
    """Aggregated composition result across multiple (e.g. all 30 Qwen4) GatedDeltaNet layers."""

    layer_states: dict[int, Any]
    layer_results: dict[int, LibraryCompositionResult]
    tokens_total: int
    tokens_skipped: int
    flop_skip_ratio: float
    elapsed_ms: float


class BlackwellKoopmanChunkPrefillEngine:
    """Unified O(log L) Associative Prefill + Composable Library Merkle Operator Engine.

    Coordinates:
      - `AssociativeDeltaNetChunkScanner` for exact O(log N) chunk-parallel Blelloch prefill,
      - `LibraryChunkOperatorCache` for instant `< 0.5 ms` composable book reordering &
        section toggling with SHA-256 tamper-evident NVMe spill,
      - `OnlineSpectralOperatorCompressor` for cold `> 1M`-token library books (`>= 0.999`
        spectral gate, exact full-rank needles),
      - Dual-silicon budget & thermal guards (`RTX5090_KOOPMAN_PROFILE` `sm_120a` `<= 1.5 GiB`
        vs `SPARK_GB10_KOOPMAN_PROFILE` `sm_121a` `<= 12 GiB`, `<= 75 C`).
    """

    def __init__(
        self,
        *,
        model_fingerprint: str = "Qwen/Qwen4-35B-A3B",
        profile: KoopmanSiliconProfile = RTX5090_KOOPMAN_PROFILE,
        chunk_size: int | None = None,
        l2_normalize: bool = True,
        l2_eps: float = DEFAULT_L2_EPS,
        max_memory_bytes: int | None = None,
        state_dir: str | os.PathLike[str] | None = None,
        nvme_spill: bool | None = None,
        spectral_config: SpectralCompressionConfig | None = None,
        compress_cold_books: bool = False,
        deltanet_layer_indices: Sequence[int] = QWEN4_DELTANET_LAYER_INDICES,
    ) -> None:
        self.model_fingerprint = model_fingerprint
        self.profile = profile
        self.chunk_size = int(profile.chunk_size if chunk_size is None else chunk_size)
        self.deltanet_layer_indices = tuple(int(i) for i in deltanet_layer_indices)

        self.scanner = AssociativeDeltaNetChunkScanner(
            chunk_size=self.chunk_size,
            l2_normalize=l2_normalize,
            l2_eps=l2_eps,
        )
        self.compressor = OnlineSpectralOperatorCompressor(spectral_config)
        self.cache = LibraryChunkOperatorCache(
            model_fingerprint=model_fingerprint,
            profile=profile,
            max_memory_bytes=max_memory_bytes,
            state_dir=state_dir,
            nvme_spill=nvme_spill,
            compressor=self.compressor,
            compress_cold_books=compress_cold_books,
        )

    def check_thermal_status(
        self,
        temp_c: float | None = None,
        *,
        enforce: bool = False,
    ) -> dict[str, Any]:
        """Inspect silicon thermal status; raise `KoopmanThermalGuardError` if over cap & enforce=True."""
        st = self.profile.thermal_state(temp_c)
        if enforce and not st["prefill_allowed"]:
            raise KoopmanThermalGuardError(
                f"{self.profile.name} temperature {st['temp_c']} C exceeds fail-closed "
                f"thermal cap {self.profile.thermal_cap_c} C"
            )
        return st

    def prefill_sequence(
        self,
        q: "torch.Tensor | None",
        k: "torch.Tensor",
        v: "torch.Tensor",
        *,
        g: "torch.Tensor | None" = None,
        alpha: "torch.Tensor | None" = None,
        beta: "torch.Tensor",
        s0: "torch.Tensor | None" = None,
        z: "torch.Tensor | None" = None,
        chunk_size: int | None = None,
        q_scale: float | None = None,
        accumulate_dtype: Any | None = None,
        state_layout: str = "kv",
        temp_c: float | None = None,
    ) -> ChunkScanResult:
        """Prefill an arbitrary sequence in exact O(log N_chunks) parallel Blelloch depth."""
        thermal = self.check_thermal_status(temp_c, enforce=True)
        eff_c = int(chunk_size) if chunk_size is not None else int(thermal["effective_chunk_size"])
        return self.scanner.forward_parallel_scan(
            q,
            k,
            v,
            g=g,
            alpha=alpha,
            beta=beta,
            s0=s0,
            z=z,
            chunk_size=eff_c,
            q_scale=q_scale,
            accumulate_dtype=accumulate_dtype,
            state_layout=state_layout,
        )

    def compile_book_operator(
        self,
        book: BookSpec,
        *,
        layer_idx: int = 0,
        accumulate_dtype: Any | None = None,
        temp_c: float | None = None,
    ) -> tuple[CachedBookOperator, ChunkScanTelemetry]:
        """Compile a Book/Section into its exact `(A_book, B_book)` operator and cache it."""
        self.check_thermal_status(temp_c, enforce=True)
        if book.k is None or book.v is None or book.beta is None or (book.g is None and book.alpha is None):
            raise ValueError(
                f"BookSpec {book.book_id!r} missing required (k, v, g/alpha, beta) tensors for compilation"
            )
        op, tel = self.scanner.compile_operator(
            book.k,
            book.v,
            g=book.g,
            alpha=book.alpha,
            beta=book.beta,
            chunk_size=self.chunk_size,
            accumulate_dtype=accumulate_dtype,
        )
        entry = self.cache.put_book_operator(
            book_id=book.book_id,
            token_ids=book.token_ids,
            layer_idx=layer_idx,
            operator=op,
            section_id=book.section_id,
            is_needle=book.is_needle,
            compress=book.compress_if_cold,
            persist_to_disk=book.persist_to_disk,
            temp_c=temp_c,
        )
        return entry, tel

    def compose_library_books(
        self,
        books: Sequence[BookSpec],
        *,
        layer_idx: int = 0,
        s0: Any | None = None,
        state_layout: str = "kv",
        cache_prefix_states: bool = True,
        accumulate_dtype: Any | None = None,
        compile_missing_fn: Callable[[BookSpec, int], BookSpec] | None = None,
        raise_on_tamper: bool = False,
        temp_c: float | None = None,
    ) -> LibraryCompositionResult:
        """Compose an ordered list of Library Books/Sections `[B_1, B_2, ...]` onto state `s0`.

        1. Checks the Prefix Merkle Tree for the longest cached prefix state `S_{1..k}` (only when
           `s0 is None`, so custom non-zero initial states stay 100% exact).
        2. For each remaining book `B_i`:
           - On cache hit (RAM/VRAM or verified NVMe spill): skips 100% of token prefill FLOPs
             and applies ONE batched matmul `S = A_i @ S + B_i`!
           - On cache miss: compiles `(A_i, B_i)` in O(log N) Blelloch depth, caches it, and applies!
        """
        t0 = time.perf_counter()
        thermal = self.check_thermal_status(temp_c, enforce=True)
        if not books:
            return LibraryCompositionResult(
                layer_idx=int(layer_idx),
                final_state=s0.clone() if s0 is not None else None,
                merkle_root=compute_merkle_root(()),
                steps=(),
                tokens_total=0,
                tokens_skipped=0,
                flop_skip_ratio=1.0,
                books_from_prefix_state=0,
                books_composed_from_cache=0,
                books_compiled_fresh=0,
                elapsed_ms=0.0,
                thermal_status=thermal,
            )

        book_keys: list[str] = []
        for b in books:
            bk, _, _ = compute_book_merkle_key(
                book_id=b.book_id,
                token_ids=b.token_ids,
                layer_idx=layer_idx,
                model_fingerprint=self.model_fingerprint,
                chunk_size=self.chunk_size,
                section_id=b.section_id,
            )
            book_keys.append(bk)

        merkle_root = compute_merkle_root(book_keys)

        # Longest prefix state match (valid when starting from zero initial state `s0 is None`)
        matched_prefix = 0
        cur_state: Any | None = (
            convert_deltanet_state_layout(s0.clone(), state_layout, "kv") if s0 is not None else None
        )
        if s0 is None:
            matched_prefix, cur_state = self.cache.match_longest_prefix_state(book_keys, layer_idx)

        steps: list[BookCompositionStep] = []
        tokens_total = sum(len(b.token_ids) for b in books)
        tokens_skipped = 0
        books_prefix = 0
        books_cached = 0
        books_fresh = 0
        cumulative_tokens = 0

        for idx, (book, bk) in enumerate(zip(books, book_keys)):
            step_t0 = time.perf_counter()
            n_tok = len(book.token_ids)
            cumulative_tokens += n_tok

            if idx < matched_prefix:
                tokens_skipped += n_tok
                books_prefix += 1
                steps.append(
                    BookCompositionStep(
                        book_id=book.book_id,
                        section_id=book.section_id,
                        cache_key=bk,
                        num_tokens=n_tok,
                        source="prefix_state_hit",
                        flops_skipped=True,
                        is_compressed=False,
                        is_needle=book.is_needle,
                        elapsed_ms=round((time.perf_counter() - step_t0) * 1e3, 4),
                    )
                )
                continue

            entry = self.cache.get_book_operator_by_key(
                bk,
                layer_idx=layer_idx,
                raise_on_tamper=raise_on_tamper,
            )
            if entry is not None:
                cur_state = entry.apply(cur_state)
                tokens_skipped += n_tok
                books_cached += 1
                src = "operator_cache_hit"
                skipped = True
            else:
                spec_to_compile = book
                if (
                    (spec_to_compile.k is None or spec_to_compile.v is None or spec_to_compile.beta is None)
                    and compile_missing_fn is not None
                ):
                    spec_to_compile = compile_missing_fn(book, int(layer_idx))
                entry, _ = self.compile_book_operator(
                    spec_to_compile,
                    layer_idx=layer_idx,
                    accumulate_dtype=accumulate_dtype,
                    temp_c=temp_c,
                )
                cur_state = entry.apply(cur_state)
                books_fresh += 1
                src = "compiled_parallel_scan"
                skipped = False

            if cache_prefix_states and s0 is None and cur_state is not None:
                try:
                    self.cache.put_prefix_state(book_keys[: idx + 1], layer_idx, cur_state, cumulative_tokens)
                except KoopmanCacheBudgetError:
                    # Prefix memoization is an optional acceleration; never fail composition on tight cap
                    pass

            steps.append(
                BookCompositionStep(
                    book_id=book.book_id,
                    section_id=book.section_id,
                    cache_key=bk,
                    num_tokens=n_tok,
                    source=src,
                    flops_skipped=skipped,
                    is_compressed=entry.is_compressed,
                    is_needle=entry.is_needle,
                    elapsed_ms=round((time.perf_counter() - step_t0) * 1e3, 4),
                )
            )

        out_state = (
            convert_deltanet_state_layout(cur_state, "kv", state_layout)
            if cur_state is not None
            else None
        )
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return LibraryCompositionResult(
            layer_idx=int(layer_idx),
            final_state=out_state,
            merkle_root=merkle_root,
            steps=tuple(steps),
            tokens_total=tokens_total,
            tokens_skipped=tokens_skipped,
            flop_skip_ratio=round(float(tokens_skipped) / float(max(1, tokens_total)), 6),
            books_from_prefix_state=books_prefix,
            books_composed_from_cache=books_cached,
            books_compiled_fresh=books_fresh,
            elapsed_ms=round(elapsed_ms, 4),
            thermal_status=thermal,
        )

    def compose_multi_layer_library(
        self,
        per_layer_books: Mapping[int, Sequence[BookSpec]],
        *,
        s0_per_layer: Mapping[int, Any] | None = None,
        state_layout: str = "kv",
        cache_prefix_states: bool = True,
        accumulate_dtype: Any | None = None,
        raise_on_tamper: bool = False,
        temp_c: float | None = None,
    ) -> MultiLayerLibraryCompositionResult:
        """Compose a multi-book library across all specified GatedDeltaNet layers."""
        t0 = time.perf_counter()
        layer_states: dict[int, Any] = {}
        layer_results: dict[int, LibraryCompositionResult] = {}
        tot_tok = 0
        skip_tok = 0
        for l_idx in sorted(per_layer_books.keys()):
            s0 = None if s0_per_layer is None else s0_per_layer.get(l_idx)
            res = self.compose_library_books(
                per_layer_books[l_idx],
                layer_idx=l_idx,
                s0=s0,
                state_layout=state_layout,
                cache_prefix_states=cache_prefix_states,
                accumulate_dtype=accumulate_dtype,
                raise_on_tamper=raise_on_tamper,
                temp_c=temp_c,
            )
            layer_states[l_idx] = res.final_state
            layer_results[l_idx] = res
            tot_tok += res.tokens_total
            skip_tok += res.tokens_skipped
        return MultiLayerLibraryCompositionResult(
            layer_states=layer_states,
            layer_results=layer_results,
            tokens_total=tot_tok,
            tokens_skipped=skip_tok,
            flop_skip_ratio=round(float(skip_tok) / float(max(1, tot_tok)), 6),
            elapsed_ms=round((time.perf_counter() - t0) * 1e3, 4),
        )

    def prefill_tail_on_composed_state(
        self,
        composed_state: Any,
        q_tail: "torch.Tensor",
        k_tail: "torch.Tensor",
        v_tail: "torch.Tensor",
        *,
        g_tail: "torch.Tensor | None" = None,
        alpha_tail: "torch.Tensor | None" = None,
        beta_tail: "torch.Tensor",
        z_tail: "torch.Tensor | None" = None,
        q_scale: float | None = None,
        accumulate_dtype: Any | None = None,
        state_layout: str = "kv",
        temp_c: float | None = None,
    ) -> ChunkScanResult:
        """Prefill live user prompt tail tokens starting from an exact composed Library state."""
        return self.prefill_sequence(
            q_tail,
            k_tail,
            v_tail,
            g=g_tail,
            alpha=alpha_tail,
            beta=beta_tail,
            s0=composed_state,
            z=z_tail,
            q_scale=q_scale,
            accumulate_dtype=accumulate_dtype,
            state_layout=state_layout,
            temp_c=temp_c,
        )

    def estimate_roofline(
        self,
        seq_len: int,
        *,
        num_layers: int | None = None,
        num_heads: int = QWEN4_DELTANET_H_V,
        head_dim: int = QWEN4_DELTANET_D_K,
    ) -> KoopmanRooflineEstimate:
        return estimate_koopman_prefill_roofline(
            seq_len,
            profile=self.profile,
            chunk_size=self.chunk_size,
            num_layers=len(self.deltanet_layer_indices) if num_layers is None else int(num_layers),
            num_heads=num_heads,
            head_dim=head_dim,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "version": VERSION,
            "model_fingerprint": self.model_fingerprint,
            "profile": self.profile.to_dict(),
            "chunk_size": self.chunk_size,
            "deltanet_layers": len(self.deltanet_layer_indices),
            "triton_available": is_triton_available(),
            "cache": self.cache.stats(),
        }
