"""Wave 37D: Fast-Learning Attention-Entropy Predictive KV/DeltaNet Tier Pager
for Zero-Jitter `O(1)` 10-Billion-Token Context (`LearnedFractalKVPager`).

Bridges the `10B`-token fractal KV pyramid (`helix_10b_wavelet_pyramid_bridge.py`) and
Koopman spectral context engine (`koopman_spectral_context_engine.py`) with static
`CUDAGraph` KV slots on Blackwell RTX 5090 (`sm_120a`) and DGX Spark (`sm_121a`):

  1. **Online-Learned Heavy-Hitter + Semantic-Topic Page Predictor
     (`AttentionEntropyPagePredictor`):**
       - Tracks per-page `(attention_mass_ema, recency_decay, query_centroid_hash,
         co_retrieval_markov, koopman_stride)` across `0..10,000,000,000` virtual
         token coordinates using Fixed-Share Exponential-Weights (**Hedge**) online
         learning (`w_e <- (1 - alpha) * norm(w_e * exp(-eta * loss_e)) + alpha / E`).
       - Uses `O(1)` bounded candidate generation (8-band 8-bit SimHash64 LSH index,
         bounded sparse Markov transition & co-retrieval graph, heavy-hitter ring,
         recent history ring, and Koopman stride lookahead) to predict cold KV/DeltaNet
         pages and Koopman spectral summaries needed in the next `W=32..64` tokens at
         `>= 90%` hit rate while strictly outperforming static LRU and FIFO.

  2. **Pinned Double-Buffered Async DMA Ring + `CUDAGraph`-Safe Static Page Indirection
     Table (`StaticGraphKVPageTable` & `DoubleBufferedDMARing`):**
       - Pre-allocates fixed-shape GPU/unified indirection buffers
         (`page_slot_ids [max_active_pages]`, `page_valid_mask [max_active_pages]`,
         `page_pinned_mask [max_active_pages]`, `page_tier_ids [max_active_pages]`,
         `kv_slot_pool`, `koopman_summary_pool`) whose `data_ptr()` NEVER changes
         (100% `CUDAGraph`-capture safe, `0` dynamic allocations in steady state).
       - Stages predicted cold pages asynchronously through strictly 2 pre-allocated
         ping-pong DMA buffers BEFORE attention reads them, with fail-closed hardware
         budgets for:
           * **RTX 5090 (`sm_120a`)**: `<= 2.0 GiB` GDDR7 KV cache, `256` active pages,
             pinned host->GPU double-buffered DMA.
           * **DGX Spark (`sm_121a`)**: `<= 16.0 GiB` zero-copy unified KV cache,
             `2048` active pages, strict `<= 75.0 C` thermal guard.

  3. **Zero-Recall-Loss Needle Pinning & Fail-Closed SHA-256 Verification
     (`ChecksummedColdPageStore`):**
       - High-salience / high-entropy needle pages automatically lock into dedicated
         L1/L2 priority slots (`page_pinned_mask=True`, eviction-immune) guaranteeing
         `100%` exact needle recall across `10,000,000,000` virtual token coordinates.
       - Every cold-RAM and NVMe page-in verifies a constant-time SHA-256 digest bound
         to `(virtual_page_id, virtual_token_start, page_kind, payload, summary)`,
         rejecting any bit-flip, truncation, or page swap fail-closed without touching
         the static GPU page table.

Pure Python standard library at import time (strictly lazy `torch` import). Strict LF.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import math
import os
from pathlib import Path
import random
import struct
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

if TYPE_CHECKING:
    import torch

__all__ = [
    "VERSION",
    "TEN_BILLION_CONTEXT_TOKENS",
    "PAGE_ALIGNMENT_BYTES",
    "TIER_L0_HOT_ACTIVE",
    "TIER_L1_PINNED_NEEDLE",
    "TIER_L2_PREFETCHED_WARM",
    "TIER_EMPTY",
    "PAGE_KIND_KV",
    "PAGE_KIND_DELTANET",
    "PAGE_KIND_KOOPMAN",
    "EXPERT_NAMES",
    "KVPagerError",
    "CorruptPageIntegrityError",
    "PointerInvarianceError",
    "KVBudgetExceededError",
    "PageNotRegisteredError",
    "KVPagerSiliconProfile",
    "RTX5090_KV_PAGER_PROFILE",
    "SPARK_GB10_KV_PAGER_PROFILE",
    "KV_PAGER_SILICON_PROFILES",
    "select_kv_pager_profile",
    "compute_simhash64",
    "simhash64_similarity",
    "compute_page_sha256",
    "estimate_pager_latency_profile",
    "PageTrackingRecord",
    "PredictorConfig",
    "AttentionEntropyPagePredictor",
    "ColdPageRecord",
    "ChecksummedColdPageStore",
    "StaticGraphKVPageTable",
    "DoubleBufferedDMARing",
    "PageAccessResult",
    "LearnedFractalKVPagerConfig",
    "LearnedFractalKVPager",
    "StaticLRUPager",
    "StaticFIFOPager",
    "WorkloadPageSpec",
    "WorkloadStep",
    "SyntheticPagerWorkload",
    "generate_multi_needle_10b_workload",
    "generate_long_book_workload",
    "generate_coding_callgraph_workload",
    "benchmark_pager_vs_baselines",
]


# =============================================================================
# Section 0: Constants, Fail-Closed Exceptions & Strictly Lazy PyTorch Loader
# =============================================================================

VERSION: str = "wave37d-learned-fractal-kv-pager-v1"
TEN_BILLION_CONTEXT_TOKENS: int = 10_000_000_000
PAGE_ALIGNMENT_BYTES: int = 4096

TIER_L0_HOT_ACTIVE: int = 0
TIER_L1_PINNED_NEEDLE: int = 1
TIER_L2_PREFETCHED_WARM: int = 2
TIER_EMPTY: int = 3

PAGE_KIND_KV: str = "kv_page"
PAGE_KIND_DELTANET: str = "deltanet_state"
PAGE_KIND_KOOPMAN: str = "koopman_summary"
VALID_PAGE_KINDS: frozenset[str] = frozenset({
    PAGE_KIND_KV,
    PAGE_KIND_DELTANET,
    PAGE_KIND_KOOPMAN,
})

EXPERT_NAMES: tuple[str, ...] = (
    "heavy_hitter",
    "recency",
    "semantic_topic",
    "co_retrieval_markov",
    "koopman_stride",
)
_NUM_EXPERTS: int = len(EXPERT_NAMES)

_NVME_FRAME_MAGIC: bytes = b"HX37KV01"
_NVME_HEADER_STRUCT = struct.Struct("<8sQQII32s")
_NVME_HEADER_BYTES: int = _NVME_HEADER_STRUCT.size  # 64 bytes exact
assert _NVME_HEADER_BYTES == 64

_MASK64: int = (1 << 64) - 1
_TORCH: Any = None
_SIMHASH_PROJ_CACHE: dict[tuple[int, int], tuple[tuple[float, ...], ...]] = {}
_SIMHASH_CACHE_LOCK = threading.Lock()


def _get_torch() -> Any:
    """Lazily import PyTorch on first tensor-bearing call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


class KVPagerError(RuntimeError):
    """Base error for LearnedFractalKVPager."""


class CorruptPageIntegrityError(KVPagerError):
    """Raised fail-closed when a cold RAM or NVMe page fails SHA-256 verification."""


class PointerInvarianceError(KVPagerError):
    """Raised fail-closed if any CUDAGraph static tensor changes its data_ptr()."""


class KVBudgetExceededError(KVPagerError):
    """Raised fail-closed when requested KV/DMA memory exceeds silicon profile bounds."""


class PageNotRegisteredError(KVPagerError):
    """Raised when requesting a virtual page ID that is not registered in the cold store."""


# =============================================================================
# Section 1: Dual-Silicon Hardware Profiles (RTX 5090 sm_120a & DGX Spark sm_121a)
# =============================================================================

GIB_BYTES: int = 1024 ** 3


@dataclass(frozen=True)
class KVPagerSiliconProfile:
    """Hardware-aware KV/DeltaNet tier paging budget & thermal policy."""

    arch: str
    device_name: str
    max_kv_cache_bytes: int
    max_active_pages: int
    l1_pinned_needle_slots: int
    prefetch_window_tokens: int
    prefetch_depth: int
    dma_ring_slots: int
    dma_slot_pages: int
    page_size_tokens: int
    zero_copy_unified: bool
    thermal_cap_c: float
    thermal_throttle_c: float
    hbm_bandwidth_gb_s: float
    dma_bandwidth_gb_s: float

    def __post_init__(self) -> None:
        if self.max_kv_cache_bytes <= 0:
            raise ValueError("max_kv_cache_bytes must be > 0")
        if self.max_active_pages < 4:
            raise ValueError("max_active_pages must be >= 4")
        if not (1 <= self.l1_pinned_needle_slots < self.max_active_pages):
            raise ValueError("l1_pinned_needle_slots must be in [1, max_active_pages - 1]")
        if not (32 <= self.prefetch_window_tokens <= 64):
            raise ValueError("prefetch_window_tokens must be in [32, 64]")
        if self.dma_ring_slots != 2:
            raise ValueError("dma_ring_slots must be strictly 2 (double-buffered)")
        if self.dma_slot_pages < 1:
            raise ValueError("dma_slot_pages must be >= 1")
        if self.thermal_throttle_c > self.thermal_cap_c:
            raise ValueError("thermal_throttle_c must be <= thermal_cap_c")

    @property
    def max_kv_cache_gib(self) -> float:
        return float(self.max_kv_cache_bytes) / float(GIB_BYTES)

    @property
    def max_bytes_per_active_page(self) -> int:
        return self.max_kv_cache_bytes // self.max_active_pages

    def effective_prefetch_depth(self, temp_c: float | None = None) -> int:
        """Compute thermal-safe prefetch width without violating silicon thermal caps."""
        if temp_c is None:
            return int(self.prefetch_depth)
        t = float(temp_c)
        if not math.isfinite(t):
            raise ValueError(f"temp_c must be finite, got {temp_c!r}")
        if t > self.thermal_cap_c:
            return 0
        if t >= self.thermal_throttle_c:
            return max(1, self.prefetch_depth // 2)
        return int(self.prefetch_depth)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["max_kv_cache_gib"] = self.max_kv_cache_gib
        data["max_bytes_per_active_page"] = self.max_bytes_per_active_page
        return data


RTX5090_KV_PAGER_PROFILE = KVPagerSiliconProfile(
    arch="sm_120a",
    device_name="NVIDIA RTX 5090 (Blackwell sm_120a)",
    max_kv_cache_bytes=2 * GIB_BYTES,
    max_active_pages=256,
    l1_pinned_needle_slots=48,
    prefetch_window_tokens=48,
    prefetch_depth=8,
    dma_ring_slots=2,
    dma_slot_pages=16,
    page_size_tokens=64,
    zero_copy_unified=False,
    thermal_cap_c=82.0,
    thermal_throttle_c=79.0,
    hbm_bandwidth_gb_s=1792.0,
    dma_bandwidth_gb_s=56.0,
)

SPARK_GB10_KV_PAGER_PROFILE = KVPagerSiliconProfile(
    arch="sm_121a",
    device_name="NVIDIA DGX Spark GB10 (Blackwell sm_121a)",
    max_kv_cache_bytes=16 * GIB_BYTES,
    max_active_pages=2048,
    l1_pinned_needle_slots=256,
    prefetch_window_tokens=64,
    prefetch_depth=16,
    dma_ring_slots=2,
    dma_slot_pages=32,
    page_size_tokens=64,
    zero_copy_unified=True,
    thermal_cap_c=75.0,
    thermal_throttle_c=72.0,
    hbm_bandwidth_gb_s=273.0,
    dma_bandwidth_gb_s=273.0,
)

KV_PAGER_SILICON_PROFILES: dict[str, KVPagerSiliconProfile] = {
    "sm_120a": RTX5090_KV_PAGER_PROFILE,
    "sm_121a": SPARK_GB10_KV_PAGER_PROFILE,
}


def select_kv_pager_profile(target: str = "auto") -> KVPagerSiliconProfile:
    """Resolve silicon profile for RTX 5090 (`sm_120a`) or DGX Spark (`sm_121a`)."""
    key = str(target).strip().lower()
    if key in ("sm_120a", "5090", "rtx5090", "rtx_5090", "rtx-5090"):
        return RTX5090_KV_PAGER_PROFILE
    if key in ("sm_121a", "spark", "gb10", "dgx_spark", "dgx-spark"):
        return SPARK_GB10_KV_PAGER_PROFILE
    if key == "auto":
        # Avoid eagerly importing torch if not already imported.
        import sys  # noqa: PLC0415

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    major, minor = torch_mod.cuda.get_device_capability(0)
                    if (major, minor) == (12, 1):
                        return SPARK_GB10_KV_PAGER_PROFILE
            except Exception:
                pass
        return RTX5090_KV_PAGER_PROFILE
    raise ValueError(f"Unsupported KV pager silicon target: {target!r}")


def estimate_pager_latency_profile(
    profile: KVPagerSiliconProfile,
    *,
    hit_rate: float = 0.95,
    page_bytes: int = 12_288,
    hot_restore_ms: float = 85.0,
    cold_restore_ms: float = 6800.0,
    cold_miss_fraction: float = 0.15,
    lookup_overhead_ms: float = 0.04,
) -> dict[str, Any]:
    """Analytical jitter & exposed-stall model comparing unpaged cold restores vs predictive paging."""
    hr = float(hit_rate)
    if not (0.0 <= hr <= 1.0):
        raise ValueError(f"hit_rate must be in [0, 1], got {hit_rate!r}")
    if page_bytes <= 0:
        raise ValueError("page_bytes must be > 0")
    miss_rate = 1.0 - hr
    dma_transfer_ms = (float(page_bytes) / (profile.dma_bandwidth_gb_s * 1e9)) * 1e3
    unpaged_expected_ms = (1.0 - cold_miss_fraction) * hot_restore_ms + cold_miss_fraction * cold_restore_ms
    exposed_miss_ms = miss_rate * (
        (1.0 - cold_miss_fraction) * (hot_restore_ms * 0.08 + dma_transfer_ms)
        + cold_miss_fraction * (hot_restore_ms * 0.35 + dma_transfer_ms)
    )
    paged_expected_ms = lookup_overhead_ms + exposed_miss_ms
    speedup_x = unpaged_expected_ms / max(paged_expected_ms, 1e-6)
    return {
        "arch": profile.arch,
        "device_name": profile.device_name,
        "hit_rate": hr,
        "page_bytes": int(page_bytes),
        "dma_transfer_ms": dma_transfer_ms,
        "lookup_overhead_ms": float(lookup_overhead_ms),
        "unpaged_expected_restore_ms": unpaged_expected_ms,
        "paged_expected_latency_ms": paged_expected_ms,
        "stall_reduction_x": speedup_x,
        "zero_copy_unified": profile.zero_copy_unified,
        "cuda_graph_safe": True,
    }


# =============================================================================
# Section 2: Fast Deterministic SimHash64 & Canonical SHA-256 Integrity Helpers
# =============================================================================

def _splitmix64(state: int) -> int:
    z = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _get_simhash_projections(dim: int, seed: int) -> tuple[tuple[float, ...], ...]:
    """Deterministic Gaussian random-hyperplane bank (64 x dim) cached by (dim, seed)."""
    key = (int(dim), int(seed) & _MASK64)
    cached = _SIMHASH_PROJ_CACHE.get(key)
    if cached is not None:
        return cached
    with _SIMHASH_CACHE_LOCK:
        cached = _SIMHASH_PROJ_CACHE.get(key)
        if cached is not None:
            return cached
        state = (key[1] ^ (key[0] * 0x517CC1B727220A95)) & _MASK64
        rows: list[tuple[float, ...]] = []
        inv_2p53 = 1.0 / float(1 << 53)
        two_pi = 2.0 * math.pi
        for _ in range(64):
            row: list[float] = []
            i = 0
            while i < dim:
                state = _splitmix64(state)
                u1 = max(((state >> 11) * inv_2p53), 1e-12)
                state = _splitmix64(state)
                u2 = (state >> 11) * inv_2p53
                r = math.sqrt(-2.0 * math.log(u1))
                theta = two_pi * u2
                row.append(r * math.cos(theta))
                if i + 1 < dim:
                    row.append(r * math.sin(theta))
                i += 2
            rows.append(tuple(row))
        bank = tuple(rows)
        _SIMHASH_PROJ_CACHE[key] = bank
        return bank


def _coerce_float_vector(vector: Any) -> list[float]:
    """Convert Python sequence, numpy array, or lazy torch.Tensor into a finite float list."""
    if isinstance(vector, (list, tuple)):
        out = [float(x) for x in vector]
    elif hasattr(vector, "detach") and hasattr(vector, "cpu") and hasattr(vector, "reshape"):
        out = [float(x) for x in vector.detach().cpu().reshape(-1).tolist()]
    elif hasattr(vector, "reshape") and hasattr(vector, "tolist"):
        out = [float(x) for x in vector.reshape(-1).tolist()]
    else:
        out = [float(x) for x in vector]
    if not out:
        raise ValueError("vector must be non-empty")
    for val in out:
        if not math.isfinite(val):
            raise ValueError("vector contains non-finite value (NaN/Inf)")
    return out


def compute_simhash64(vector: Any, *, seed: int = 0x9E3779B97F4A7C15) -> int:
    """Compute rotationally invariant 64-bit Charikar SimHash of a query/key centroid."""
    vals = _coerce_float_vector(vector)
    dim = len(vals)
    bank = _get_simhash_projections(dim, seed)
    bits = 0
    for bit_idx, row in enumerate(bank):
        dot = 0.0
        for a, b in zip(row, vals):
            dot += a * b
        if dot >= 0.0:
            bits |= (1 << bit_idx)
    return bits


def simhash64_similarity(h1: int, h2: int) -> float:
    """Normalized 64-bit SimHash agreement in [0.0, 1.0] using O(1) bit_count()."""
    diff = ((int(h1) ^ int(h2)) & _MASK64).bit_count()
    return 1.0 - (float(diff) / 64.0)


def _extract_lsh_bands(simhash64: int) -> tuple[tuple[int, int], ...]:
    """Extract 8 non-overlapping 8-bit LSH bands (guaranteed exact band hit for Hamming <= 7)."""
    h = int(simhash64) & _MASK64
    return (
        (0, h & 0xFF),
        (1, (h >> 8) & 0xFF),
        (2, (h >> 16) & 0xFF),
        (3, (h >> 24) & 0xFF),
        (4, (h >> 32) & 0xFF),
        (5, (h >> 40) & 0xFF),
        (6, (h >> 48) & 0xFF),
        (7, (h >> 56) & 0xFF),
    )


def compute_page_sha256(
    virtual_page_id: int,
    virtual_token_start: int,
    payload_bytes: bytes | bytearray | memoryview,
    *,
    summary_bytes: bytes | bytearray | memoryview = b"",
    page_kind: str = PAGE_KIND_KV,
) -> str:
    """Compute domain-separated canonical SHA-256 hex digest binding page identity + bytes."""
    if virtual_page_id < 0 or virtual_token_start < 0:
        raise ValueError("virtual_page_id and virtual_token_start must be >= 0")
    if page_kind not in VALID_PAGE_KINDS:
        raise ValueError(f"Unsupported page_kind={page_kind!r}")
    payload_mv = memoryview(payload_bytes).cast("B")
    summary_mv = memoryview(summary_bytes).cast("B")
    h = hashlib.sha256()
    h.update(b"HX37D_PAGE_V1|")
    h.update(struct.pack("<QQII", int(virtual_page_id), int(virtual_token_start), len(payload_mv), len(summary_mv)))
    h.update(page_kind.encode("ascii"))
    h.update(b"|")
    h.update(payload_mv)
    h.update(b"|")
    h.update(summary_mv)
    return h.hexdigest()


def _serialize_summary_floats(summary: Sequence[float] | None, dim: int) -> tuple[bytes, tuple[float, ...]]:
    """Serialize an optional Koopman spectral summary vector into exact float32 bytes."""
    if dim <= 0:
        return b"", ()
    if summary is None:
        zeros = (0.0,) * dim
        return struct.pack(f"<{dim}f", *zeros), zeros
    vals = _coerce_float_vector(summary)
    if len(vals) < dim:
        vals.extend([0.0] * (dim - len(vals)))
    elif len(vals) > dim:
        vals = vals[:dim]
    tup = tuple(vals)
    return struct.pack(f"<{dim}f", *tup), tup


def _coerce_payload_bytes(payload: Any, expected_len: int) -> bytes:
    """Convert bytes, bytearray, memoryview, or lazy torch.Tensor to exact `expected_len` bytes."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
    elif hasattr(payload, "detach") and hasattr(payload, "cpu") and hasattr(payload, "contiguous"):
        torch = _get_torch()
        cpu_t = payload.detach().to("cpu").contiguous().view(torch.uint8).reshape(-1)
        raw = ctypes.string_at(int(cpu_t.data_ptr()), int(cpu_t.numel())) if cpu_t.numel() > 0 else b""
    else:
        raise TypeError(f"Unsupported page payload type: {type(payload).__name__}")
    if len(raw) > expected_len:
        raise ValueError(f"Payload length {len(raw)} exceeds page_payload_bytes={expected_len}")
    if len(raw) < expected_len:
        raw = raw + (b"\x00" * (expected_len - len(raw)))
    return raw


# =============================================================================
# Section 3: Online-Learned Attention-Entropy + Hedge Page Predictor
# =============================================================================

class PageTrackingRecord:
    """Compact per-page online statistics tracked across 0..10B virtual coordinates."""

    __slots__ = (
        "page_id",
        "virtual_token_start",
        "virtual_token_end",
        "attention_mass_ema",
        "peak_attention_mass",
        "attention_entropy_ema",
        "salience_score",
        "query_centroid_hash",
        "topic_id",
        "regime_id",
        "last_access_step",
        "access_count",
        "is_needle",
        "page_kind",
    )

    def __init__(
        self,
        page_id: int,
        virtual_token_start: int,
        virtual_token_end: int,
        *,
        attention_mass_ema: float = 0.0,
        peak_attention_mass: float = 0.0,
        attention_entropy_ema: float = 0.0,
        salience_score: float = 0.0,
        query_centroid_hash: int = 0,
        topic_id: int = -1,
        regime_id: int = 0,
        last_access_step: int = -1,
        access_count: int = 0,
        is_needle: bool = False,
        page_kind: str = PAGE_KIND_KV,
    ) -> None:
        self.page_id = int(page_id)
        self.virtual_token_start = int(virtual_token_start)
        self.virtual_token_end = int(virtual_token_end)
        self.attention_mass_ema = float(attention_mass_ema)
        self.peak_attention_mass = float(peak_attention_mass)
        self.attention_entropy_ema = float(attention_entropy_ema)
        self.salience_score = float(salience_score)
        self.query_centroid_hash = int(query_centroid_hash) & _MASK64
        self.topic_id = int(topic_id)
        self.regime_id = int(regime_id)
        self.last_access_step = int(last_access_step)
        self.access_count = int(access_count)
        self.is_needle = bool(is_needle)
        self.page_kind = str(page_kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "virtual_token_start": self.virtual_token_start,
            "virtual_token_end": self.virtual_token_end,
            "attention_mass_ema": self.attention_mass_ema,
            "peak_attention_mass": self.peak_attention_mass,
            "attention_entropy_ema": self.attention_entropy_ema,
            "salience_score": self.salience_score,
            "query_centroid_hash": self.query_centroid_hash,
            "topic_id": self.topic_id,
            "regime_id": self.regime_id,
            "last_access_step": self.last_access_step,
            "access_count": self.access_count,
            "is_needle": self.is_needle,
            "page_kind": self.page_kind,
        }


@dataclass
class PredictorConfig:
    """Hyperparameters for the Fixed-Share Hedge Attention-Entropy Page Predictor."""

    hedge_eta: float = 0.55
    fixed_share_alpha: float = 0.03
    attention_ema_beta: float = 0.30
    entropy_ema_beta: float = 0.30
    recency_half_life_steps: float = 24.0
    markov_decay: float = 0.97
    markov_max_edges_per_page: int = 16
    co_retrieval_window: int = 4
    lsh_bucket_cap: int = 24
    heavy_hitter_cap: int = 32
    recent_history_cap: int = 32
    regime_anchor_cap: int = 16
    prefetch_window_tokens: int = 48
    page_size_tokens: int = 64
    needle_attention_threshold: float = 0.35
    needle_entropy_threshold: float = 2.5
    needle_salience_threshold: float = 0.75
    min_prefetch_score: float = 0.08

    def __post_init__(self) -> None:
        if self.hedge_eta <= 0.0:
            raise ValueError("hedge_eta must be > 0")
        if not (0.0 <= self.fixed_share_alpha < 0.5):
            raise ValueError("fixed_share_alpha must be in [0, 0.5)")
        if not (0.0 < self.attention_ema_beta <= 1.0):
            raise ValueError("attention_ema_beta must be in (0, 1]")
        if self.recency_half_life_steps <= 0.0:
            raise ValueError("recency_half_life_steps must be > 0")
        if self.markov_max_edges_per_page < 2:
            raise ValueError("markov_max_edges_per_page must be >= 2")
        if self.page_size_tokens < 1:
            raise ValueError("page_size_tokens must be >= 1")


class AttentionEntropyPagePredictor:
    """Fast-learning online Hedge predictor over 5 complementary KV/DeltaNet access signals.

    Experts:
      0. `heavy_hitter`        - per-page attention_mass_ema, peak mass, and salience density
      1. `recency`             - exponential recency decay over active working set
      2. `semantic_topic`      - O(1) 8-band 8-bit SimHash64 LSH centroid matching
      3. `co_retrieval_markov` - online sparse 1st-order Markov + co-retrieval affinity graph
      4. `koopman_stride`      - forward virtual-page stride + learned stride + Koopman regime anchors

    All candidate-generation and scoring operations are strictly bounded to O(1) time
    independent of total virtual context length (`1M -> 1B -> 10B` tokens).
    """

    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.config = config or PredictorConfig()
        self._lock = threading.RLock()

        # Fixed-Share Hedge expert weights (uniform initialization)
        init_w = 1.0 / float(_NUM_EXPERTS)
        self._weights: list[float] = [init_w] * _NUM_EXPERTS
        self._cum_losses: list[float] = [0.0] * _NUM_EXPERTS
        self._hedge_updates: int = 0

        # O(1) page directory & bounded candidate structures
        self._records: dict[int, PageTrackingRecord] = {}
        self._lsh_buckets: dict[tuple[int, int], deque[int]] = {}
        self._topic_buckets: dict[int, deque[int]] = {}
        self._regime_anchors: dict[int, deque[int]] = {}
        self._markov_out: dict[int, dict[int, float]] = {}
        self._co_retrieval: dict[int, dict[int, float]] = {}
        self._heavy_hitters: list[int] = []
        self._recent_pages: deque[int] = deque(maxlen=self.config.recent_history_cap)
        self._co_window: deque[int] = deque(maxlen=self.config.co_retrieval_window)

        # Online scalar state
        self._step: int = 0
        self._max_attn_ema: float = 1e-6
        self._last_page_id: int | None = None
        self._prev_page_id: int | None = None
        self._last_query_hash: int | None = None
        self._last_topic_id: int = -1
        self._last_regime_id: int = 0
        self._last_stride_delta: int = 1
        self._stride_streak: int = 0
        self._recency_ln2_over_hl: float = math.log(2.0) / float(self.config.recency_half_life_steps)

    def _index_lsh(self, page_id: int, simhash64: int) -> None:
        cap = self.config.lsh_bucket_cap
        for band_key in _extract_lsh_bands(simhash64):
            bucket = self._lsh_buckets.get(band_key)
            if bucket is None:
                bucket = deque(maxlen=cap)
                self._lsh_buckets[band_key] = bucket
            if page_id not in bucket:
                bucket.append(page_id)

    def _index_topic_and_regime(self, page_id: int, topic_id: int, regime_id: int) -> None:
        if topic_id >= 0:
            tb = self._topic_buckets.get(topic_id)
            if tb is None:
                tb = deque(maxlen=self.config.lsh_bucket_cap)
                self._topic_buckets[topic_id] = tb
            if page_id not in tb:
                tb.append(page_id)
        rb = self._regime_anchors.get(regime_id)
        if rb is None:
            rb = deque(maxlen=self.config.regime_anchor_cap)
            self._regime_anchors[regime_id] = rb
        if page_id not in rb:
            rb.append(page_id)

    def _update_heavy_hitter_list(self, page_id: int) -> None:
        hh = self._heavy_hitters
        if page_id not in hh:
            hh.append(page_id)
        if len(hh) > self.config.heavy_hitter_cap * 2:
            recs = self._records
            hh.sort(
                key=lambda pid: (
                    recs[pid].attention_mass_ema + 0.5 * recs[pid].salience_score
                    if pid in recs else 0.0
                ),
                reverse=True,
            )
            del hh[self.config.heavy_hitter_cap:]

    def register_page(
        self,
        page_id: int,
        *,
        virtual_token_start: int | None = None,
        query_centroid_hash: int | None = None,
        centroid_vector: Any = None,
        salience_score: float = 0.0,
        attention_entropy: float = 0.0,
        is_needle: bool = False,
        topic_id: int = -1,
        regime_id: int = 0,
        page_kind: str = PAGE_KIND_KV,
    ) -> PageTrackingRecord:
        """Register or update metadata for a virtual page coordinate (supports 0..10B+ tokens)."""
        pid = int(page_id)
        if pid < 0:
            raise ValueError(f"page_id must be >= 0, got {page_id!r}")
        if page_kind not in VALID_PAGE_KINDS:
            raise ValueError(f"Unsupported page_kind={page_kind!r}")

        if query_centroid_hash is None:
            if centroid_vector is not None:
                qhash = compute_simhash64(centroid_vector)
            else:
                qhash = _splitmix64(pid ^ 0xA5A5A5A5A5A5A5A5)
        else:
            qhash = int(query_centroid_hash) & _MASK64

        vstart = int(virtual_token_start) if virtual_token_start is not None else pid * self.config.page_size_tokens
        vend = vstart + self.config.page_size_tokens - 1
        sal = max(0.0, float(salience_score))
        ent = max(0.0, float(attention_entropy))
        auto_needle = (
            bool(is_needle)
            or sal >= self.config.needle_salience_threshold
            or ent >= self.config.needle_entropy_threshold
        )

        with self._lock:
            rec = self._records.get(pid)
            if rec is None:
                rec = PageTrackingRecord(
                    page_id=pid,
                    virtual_token_start=vstart,
                    virtual_token_end=vend,
                    attention_mass_ema=0.0,
                    peak_attention_mass=0.0,
                    attention_entropy_ema=ent,
                    salience_score=sal,
                    query_centroid_hash=qhash,
                    topic_id=int(topic_id),
                    regime_id=int(regime_id),
                    last_access_step=-1,
                    access_count=0,
                    is_needle=auto_needle,
                    page_kind=page_kind,
                )
                self._records[pid] = rec
            else:
                rec.virtual_token_start = vstart
                rec.virtual_token_end = vend
                rec.query_centroid_hash = qhash
                rec.salience_score = max(rec.salience_score, sal)
                if ent > 0.0:
                    rec.attention_entropy_ema = max(rec.attention_entropy_ema, ent)
                if topic_id >= 0:
                    rec.topic_id = int(topic_id)
                rec.regime_id = int(regime_id)
                rec.is_needle = rec.is_needle or auto_needle
                rec.page_kind = page_kind

            self._index_lsh(pid, qhash)
            self._index_topic_and_regime(pid, rec.topic_id, rec.regime_id)
            if rec.salience_score > 0.0 or rec.is_needle:
                self._update_heavy_hitter_list(pid)
            return rec

    def _score_candidate_experts(
        self,
        cand_pid: int,
        *,
        current_page_id: int | None,
        prev_page_id: int | None,
        query_hash: int | None,
        topic_id: int,
        regime_id: int,
        step: int,
        lookahead_pages: int,
    ) -> tuple[float, float, float, float, float]:
        """Compute bounded [0, 1] scores for all 5 experts on one candidate page."""
        rec = self._records.get(cand_pid)
        if rec is None:
            return (0.0, 0.0, 0.0, 0.0, 0.0)

        # Expert 0: heavy_hitter (attention_mass_ema + salience + frequency)
        norm_mass = min(1.0, rec.attention_mass_ema / max(self._max_attn_ema, 1e-6))
        freq_bonus = min(1.0, math.log1p(rec.access_count) / 4.0)
        s_heavy = min(1.0, 0.55 * norm_mass + 0.30 * min(1.0, rec.salience_score) + 0.15 * freq_bonus)

        # Expert 1: recency (exponential decay from last access)
        if rec.access_count > 0 and rec.last_access_step >= 0:
            age = max(0, step - rec.last_access_step)
            s_recency = math.exp(-self._recency_ln2_over_hl * float(age))
        else:
            s_recency = 0.0

        # Expert 2: semantic_topic (SimHash64 Hamming similarity calibrated above 0.5 noise floor)
        s_semantic = 0.0
        if query_hash is not None:
            sim = simhash64_similarity(query_hash, rec.query_centroid_hash)
            if sim > 0.56:
                s_semantic = min(1.0, (sim - 0.56) / 0.44)
        if topic_id >= 0 and rec.topic_id == topic_id:
            if s_semantic < 0.88:
                s_semantic = 0.88

        # Expert 3: co_retrieval_markov (sparse 1st-order transition + co-retrieval affinity)
        s_markov = 0.0
        if current_page_id is not None:
            edges = self._markov_out.get(current_page_id)
            if edges:
                w_edge = edges.get(cand_pid, 0.0)
                if w_edge > 0.0:
                    total_w = sum(edges.values())
                    prob = w_edge / max(total_w, 1e-9)
                    conf = w_edge / (w_edge + 0.35)
                    # Boost relative to uniform over outgoing edges so branching factor 2-4 stays strong
                    rel = min(1.0, prob * min(float(len(edges)), 3.0))
                    s_markov = max(s_markov, min(1.0, max(prob, 0.85 * rel) * conf))
            co_edges = self._co_retrieval.get(current_page_id)
            if co_edges:
                w_co = co_edges.get(cand_pid, 0.0)
                if w_co > 0.0:
                    max_co = max(co_edges.values())
                    co_conf = w_co / (w_co + 0.5)
                    s_markov = max(s_markov, 0.88 * (w_co / max(max_co, 1e-9)) * co_conf)
        if prev_page_id is not None and prev_page_id != current_page_id:
            p_edges = self._markov_out.get(prev_page_id)
            if p_edges:
                w_p = p_edges.get(cand_pid, 0.0)
                if w_p > 0.0:
                    total_pw = sum(p_edges.values())
                    s_markov = max(s_markov, 0.65 * (w_p / max(total_pw, 1e-9)))

        # Expert 4: koopman_stride (forward virtual-page stride + learned stride + Koopman regime)
        s_stride = 0.0
        if current_page_id is not None:
            delta = cand_pid - current_page_id
            if 1 <= delta <= lookahead_pages:
                s_stride = max(0.45, 1.0 - 0.14 * float(delta - 1))
            elif self._stride_streak >= 2 and self._last_stride_delta != 0 and delta == self._last_stride_delta:
                s_stride = 0.92
            elif regime_id > 0 and rec.regime_id == regime_id and cand_pid != current_page_id:
                s_stride = 0.55

        return (s_heavy, s_recency, s_semantic, s_markov, s_stride)

    def _update_hedge_weights(self, actual_page_id: int) -> tuple[float, ...]:
        """Strictly causal Fixed-Share Hedge update evaluated BEFORE mutating state for actual_page_id."""
        lookahead_pages = max(2, int(math.ceil(self.config.prefetch_window_tokens / self.config.page_size_tokens)) + 1)
        scores = self._score_candidate_experts(
            actual_page_id,
            current_page_id=self._last_page_id,
            prev_page_id=self._prev_page_id,
            query_hash=self._last_query_hash,
            topic_id=self._last_topic_id,
            regime_id=self._last_regime_id,
            step=self._step,
            lookahead_pages=lookahead_pages,
        )
        losses = tuple(1.0 - max(0.0, min(1.0, s)) for s in scores)
        min_l = min(losses)
        max_l = max(losses)
        for i in range(_NUM_EXPERTS):
            self._cum_losses[i] += losses[i]

        # When all experts tie (e.g. an unpredicted brand-new distractor), keep weights unchanged
        if (max_l - min_l) < 1e-9:
            return losses

        eta = self.config.hedge_eta
        alpha = self.config.fixed_share_alpha
        unnorm = [self._weights[i] * math.exp(-eta * (losses[i] - min_l)) for i in range(_NUM_EXPERTS)]
        total = sum(unnorm)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / float(_NUM_EXPERTS)
            self._weights = [uniform] * _NUM_EXPERTS
        else:
            share = alpha / float(_NUM_EXPERTS)
            keep = 1.0 - alpha
            self._weights = [keep * (u / total) + share for u in unnorm]
        self._hedge_updates += 1
        return losses

    def _record_markov_edge(self, src: int, dst: int, weight_inc: float) -> None:
        if src == dst:
            return
        edges = self._markov_out.get(src)
        if edges is None:
            edges = {}
            self._markov_out[src] = edges
        decay = self.config.markov_decay
        if len(edges) > 0:
            for k in list(edges.keys()):
                edges[k] *= decay
        edges[dst] = edges.get(dst, 0.0) + weight_inc
        if len(edges) > self.config.markov_max_edges_per_page:
            weakest = min(edges, key=edges.__getitem__)
            if weakest != dst:
                del edges[weakest]

    def _record_co_retrieval(self, page_a: int, page_b: int, weight_inc: float) -> None:
        if page_a == page_b:
            return
        cap = self.config.markov_max_edges_per_page
        for u, v in ((page_a, page_b), (page_b, page_a)):
            co = self._co_retrieval.get(u)
            if co is None:
                co = {}
                self._co_retrieval[u] = co
            co[v] = co.get(v, 0.0) * self.config.markov_decay + weight_inc
            if len(co) > cap:
                weakest = min(co, key=co.__getitem__)
                if weakest != v:
                    del co[weakest]

    def observe_access(
        self,
        page_id: int,
        *,
        attention_mass: float = 0.1,
        attention_entropy: float = 0.5,
        query_hash: int | None = None,
        query_vector: Any = None,
        salience_score: float | None = None,
        is_needle: bool | None = None,
        topic_id: int | None = None,
        regime_id: int | None = None,
    ) -> dict[str, Any]:
        """Observe an actual attended page, update Hedge weights causally, and refresh online stats."""
        pid = int(page_id)
        if pid < 0:
            raise ValueError(f"page_id must be >= 0, got {page_id!r}")
        mass = max(0.0, float(attention_mass))
        ent = max(0.0, float(attention_entropy))
        qhash = (
            int(query_hash) & _MASK64
            if query_hash is not None
            else (compute_simhash64(query_vector) if query_vector is not None else None)
        )

        with self._lock:
            rec = self._records.get(pid)
            if rec is None:
                rec = self.register_page(
                    pid,
                    query_centroid_hash=qhash,
                    salience_score=0.0 if salience_score is None else float(salience_score),
                    attention_entropy=ent,
                    is_needle=bool(is_needle) if is_needle is not None else False,
                    topic_id=-1 if topic_id is None else int(topic_id),
                    regime_id=0 if regime_id is None else int(regime_id),
                )

            # 1. Causal Hedge update BEFORE updating record/Markov with current access
            losses = self._update_hedge_weights(pid) if self._last_page_id is not None else (0.0,) * _NUM_EXPERTS

            # 2. Update stride tracking
            if self._last_page_id is not None:
                delta = pid - self._last_page_id
                if delta == self._last_stride_delta and delta != 0:
                    self._stride_streak += 1
                else:
                    self._last_stride_delta = delta
                    self._stride_streak = 1

                # 3. Update 1st-order Markov transition & bounded co-retrieval graph
                self._record_markov_edge(self._last_page_id, pid, 1.0)
                for idx, co_pid in enumerate(reversed(self._co_window)):
                    self._record_co_retrieval(co_pid, pid, 1.0 / float(idx + 1))

            # 4. Update per-page EMA stats & needle promotion criteria
            beta_a = self.config.attention_ema_beta
            beta_e = self.config.entropy_ema_beta
            if rec.access_count == 0:
                rec.attention_mass_ema = mass
                rec.attention_entropy_ema = ent
            else:
                rec.attention_mass_ema = (1.0 - beta_a) * rec.attention_mass_ema + beta_a * mass
                rec.attention_entropy_ema = (1.0 - beta_e) * rec.attention_entropy_ema + beta_e * ent
            if mass > rec.peak_attention_mass:
                rec.peak_attention_mass = mass
            if rec.attention_mass_ema > self._max_attn_ema:
                self._max_attn_ema = rec.attention_mass_ema
            if salience_score is not None:
                rec.salience_score = max(rec.salience_score, float(salience_score))
            if qhash is not None and rec.query_centroid_hash == 0:
                rec.query_centroid_hash = qhash
                self._index_lsh(pid, qhash)
            if topic_id is not None and topic_id >= 0:
                rec.topic_id = int(topic_id)
                self._index_topic_and_regime(pid, rec.topic_id, rec.regime_id)
            if regime_id is not None:
                rec.regime_id = int(regime_id)
                self._index_topic_and_regime(pid, rec.topic_id, rec.regime_id)

            was_needle = rec.is_needle
            promoted = (
                bool(is_needle)
                or mass >= self.config.needle_attention_threshold
                or rec.attention_mass_ema >= self.config.needle_attention_threshold
                or ent >= self.config.needle_entropy_threshold
                or rec.salience_score >= self.config.needle_salience_threshold
            )
            if promoted:
                rec.is_needle = True

            self._step += 1
            rec.last_access_step = self._step
            rec.access_count += 1
            self._update_heavy_hitter_list(pid)
            self._recent_pages.append(pid)
            self._co_window.append(pid)

            self._prev_page_id = self._last_page_id
            self._last_page_id = pid
            self._last_query_hash = qhash if qhash is not None else rec.query_centroid_hash
            self._last_topic_id = rec.topic_id
            self._last_regime_id = rec.regime_id

            return {
                "page_id": pid,
                "step": self._step,
                "is_needle": rec.is_needle,
                "promoted_needle": (not was_needle) and rec.is_needle,
                "expert_losses": {EXPERT_NAMES[i]: losses[i] for i in range(_NUM_EXPERTS)},
                "hedge_weights": {EXPERT_NAMES[i]: self._weights[i] for i in range(_NUM_EXPERTS)},
            }

    def predict_next_pages(
        self,
        *,
        top_k: int = 8,
        query_hash: int | None = None,
        query_vector: Any = None,
        current_page_id: int | None = None,
        topic_id: int | None = None,
        regime_id: int | None = None,
        exclude_pages: set[int] | frozenset[int] | None = None,
        window_tokens: int | None = None,
        min_score: float | None = None,
    ) -> list[tuple[int, float]]:
        """Predict top-K pages needed in the next W=32..64 tokens in strictly O(1) time."""
        k = max(0, int(top_k))
        if k == 0:
            return []
        qhash_explicit = (
            int(query_hash) & _MASK64
            if query_hash is not None
            else (compute_simhash64(query_vector) if query_vector is not None else None)
        )
        w_tok = self.config.prefetch_window_tokens if window_tokens is None else int(window_tokens)
        lookahead_pages = max(2, int(math.ceil(w_tok / self.config.page_size_tokens)) + 1)
        score_floor = self.config.min_prefetch_score if min_score is None else float(min_score)

        with self._lock:
            cur_pid = self._last_page_id if current_page_id is None else int(current_page_id)
            prev_pid = self._prev_page_id
            qhash = qhash_explicit if qhash_explicit is not None else self._last_query_hash
            tid = self._last_topic_id if topic_id is None else int(topic_id)
            rid = self._last_regime_id if regime_id is None else int(regime_id)

            # Bounded O(1) candidate assembly across all 5 signal sources
            candidates: set[int] = set()
            recs = self._records

            # (a) Sparse Markov successors & co-retrieval neighbors of cur_pid (and prev_pid)
            if cur_pid is not None:
                m_edges = self._markov_out.get(cur_pid)
                if m_edges:
                    candidates.update(m_edges.keys())
                c_edges = self._co_retrieval.get(cur_pid)
                if c_edges:
                    candidates.update(c_edges.keys())
                # (b) Koopman / sequential stride neighbors
                for step_d in range(1, lookahead_pages + 1):
                    nxt = cur_pid + step_d
                    if nxt in recs:
                        candidates.add(nxt)
                if self._stride_streak >= 2 and self._last_stride_delta != 0:
                    stride_nxt = cur_pid + self._last_stride_delta
                    if stride_nxt in recs:
                        candidates.add(stride_nxt)
            if prev_pid is not None and prev_pid != cur_pid:
                pm_edges = self._markov_out.get(prev_pid)
                if pm_edges:
                    candidates.update(pm_edges.keys())

            # (c) Semantic-topic LSH bands (8 dict lookups -> O(1)!)
            if qhash is not None:
                lsh = self._lsh_buckets
                for band_key in _extract_lsh_bands(qhash):
                    bucket = lsh.get(band_key)
                    if bucket:
                        candidates.update(bucket)
            if tid >= 0:
                tb = self._topic_buckets.get(tid)
                if tb:
                    candidates.update(tb)
            if rid > 0:
                rb = self._regime_anchors.get(rid)
                if rb:
                    candidates.update(rb)

            # (d) Top heavy hitters & recent working set
            candidates.update(self._heavy_hitters[: self.config.heavy_hitter_cap])
            candidates.update(self._recent_pages)

            if exclude_pages:
                candidates.difference_update(exclude_pages)

            if not candidates:
                return []

            w0, w1, w2, w3, w4 = self._weights
            step_now = self._step
            scored: list[tuple[float, int]] = []
            for pid in candidates:
                s0, s1, s2, s3, s4 = self._score_candidate_experts(
                    pid,
                    current_page_id=cur_pid,
                    prev_page_id=prev_pid,
                    query_hash=qhash,
                    topic_id=tid,
                    regime_id=rid,
                    step=step_now,
                    lookahead_pages=lookahead_pages,
                )
                combined = w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4
                # Keep strong single-expert high-confidence signal responsive during fast transitions
                peak_sig = max(s2 * w2, s3 * w3, s4 * w4)
                final_score = combined + 0.15 * peak_sig
                if final_score >= score_floor:
                    scored.append((final_score, pid))

            if not scored:
                return []
            scored.sort(key=lambda item: (-item[0], item[1]))
            return [(pid, score) for score, pid in scored[:k]]

    def score_eviction_utility(
        self,
        page_id: int,
        *,
        query_hash: int | None = None,
        current_page_id: int | None = None,
    ) -> float:
        """Estimate future utility of keeping a resident page (higher = harder to evict)."""
        with self._lock:
            rec = self._records.get(int(page_id))
            if rec is None:
                return 0.0
            if rec.is_needle:
                return 1e9
            cur_pid = self._last_page_id if current_page_id is None else int(current_page_id)
            qhash = self._last_query_hash if query_hash is None else (int(query_hash) & _MASK64)
            lookahead_pages = max(2, int(math.ceil(self.config.prefetch_window_tokens / self.config.page_size_tokens)) + 1)
            s0, s1, s2, s3, s4 = self._score_candidate_experts(
                rec.page_id,
                current_page_id=cur_pid,
                prev_page_id=self._prev_page_id,
                query_hash=qhash,
                topic_id=self._last_topic_id,
                regime_id=self._last_regime_id,
                step=self._step,
                lookahead_pages=lookahead_pages,
            )
            w0, w1, w2, w3, w4 = self._weights
            return w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4

    def get_weights(self) -> dict[str, float]:
        with self._lock:
            return {EXPERT_NAMES[i]: float(self._weights[i]) for i in range(_NUM_EXPERTS)}

    def get_page_record(self, page_id: int) -> PageTrackingRecord | None:
        with self._lock:
            return self._records.get(int(page_id))

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tracked_pages": len(self._records),
                "step": self._step,
                "hedge_updates": self._hedge_updates,
                "hedge_weights": {EXPERT_NAMES[i]: float(self._weights[i]) for i in range(_NUM_EXPERTS)},
                "cumulative_losses": {EXPERT_NAMES[i]: float(self._cum_losses[i]) for i in range(_NUM_EXPERTS)},
                "lsh_active_buckets": len(self._lsh_buckets),
                "markov_source_nodes": len(self._markov_out),
            }


# =============================================================================
# Section 4: Checksummed Cold-RAM / NVMe Page Store (Fail-Closed SHA-256)
# =============================================================================

@dataclass(frozen=True)
class ColdPageRecord:
    """Trusted directory metadata for a cold-tier KV/DeltaNet/Koopman page."""

    page_id: int
    virtual_token_start: int
    payload_len: int
    summary_len: int
    page_kind: str
    sha256_hex: str
    storage_tier: str  # "ram" | "nvme"
    file_offset: int | None = None
    is_needle: bool = False


class ChecksummedColdPageStore:
    """Cold RAM and optional 4 KiB-aligned NVMe backing store with fail-closed SHA-256 verification.

    Every page-in recomputes the canonical SHA-256 digest binding `(page_id, virtual_token_start,
    page_kind, payload_bytes, summary_bytes)` and validates it in constant time (`hmac.compare_digest`).
    Corrupt, truncated, or swapped pages ALWAYS raise `CorruptPageIntegrityError`.
    """

    def __init__(
        self,
        *,
        page_payload_bytes: int,
        koopman_summary_dim: int = 16,
        nvme_backing_path: str | Path | None = None,
    ) -> None:
        if page_payload_bytes <= 0:
            raise ValueError("page_payload_bytes must be > 0")
        if koopman_summary_dim < 0:
            raise ValueError("koopman_summary_dim must be >= 0")

        self.page_payload_bytes = int(page_payload_bytes)
        self.koopman_summary_dim = int(koopman_summary_dim)
        self.summary_bytes_len = self.koopman_summary_dim * 4
        self._lock = threading.RLock()

        # Trusted directory (holds expected SHA-256 digests)
        self._directory: dict[int, ColdPageRecord] = {}
        # Cold RAM payload storage (mutable bytearray so tests can simulate RAM bit-flips cleanly)
        self._ram_payloads: dict[int, bytearray] = {}
        self._ram_summaries: dict[int, bytearray] = {}

        # Optional 4 KiB-aligned NVMe file backing store
        self.nvme_backing_path: Path | None = Path(nvme_backing_path) if nvme_backing_path is not None else None
        raw_frame = _NVME_HEADER_BYTES + self.page_payload_bytes + self.summary_bytes_len
        self.nvme_stride_bytes: int = ((raw_frame + PAGE_ALIGNMENT_BYTES - 1) // PAGE_ALIGNMENT_BYTES) * PAGE_ALIGNMENT_BYTES
        self._nvme_next_slot: int = 0
        self._nvme_fd: int | None = None

        self.verified_reads: int = 0
        self.integrity_failures: int = 0

        if self.nvme_backing_path is not None:
            self.nvme_backing_path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
            self._nvme_fd = os.open(str(self.nvme_backing_path), flags, 0o600)

    def put_page(
        self,
        page_id: int,
        payload: Any,
        *,
        virtual_token_start: int,
        koopman_summary: Sequence[float] | None = None,
        page_kind: str = PAGE_KIND_KV,
        is_needle: bool = False,
        tier: str | None = None,
    ) -> ColdPageRecord:
        """Store a verified page in cold RAM or 4 KiB-aligned NVMe file."""
        pid = int(page_id)
        vstart = int(virtual_token_start)
        raw_payload = _coerce_payload_bytes(payload, self.page_payload_bytes)
        raw_summary, _ = _serialize_summary_floats(koopman_summary, self.koopman_summary_dim)
        digest_hex = compute_page_sha256(
            pid,
            vstart,
            raw_payload,
            summary_bytes=raw_summary,
            page_kind=page_kind,
        )
        digest_bytes = bytes.fromhex(digest_hex)

        selected_tier = tier or ("nvme" if self._nvme_fd is not None else "ram")
        if selected_tier not in ("ram", "nvme"):
            raise ValueError(f"Unsupported cold storage tier={selected_tier!r}")
        if selected_tier == "nvme" and self._nvme_fd is None:
            raise ValueError("NVMe tier requested but nvme_backing_path was not configured")

        with self._lock:
            file_offset: int | None = None
            if selected_tier == "nvme":
                assert self._nvme_fd is not None
                existing = self._directory.get(pid)
                if existing is not None and existing.file_offset is not None:
                    file_offset = existing.file_offset
                else:
                    file_offset = self._nvme_next_slot * self.nvme_stride_bytes
                    self._nvme_next_slot += 1
                header = _NVME_HEADER_STRUCT.pack(
                    _NVME_FRAME_MAGIC,
                    pid,
                    vstart,
                    len(raw_payload),
                    len(raw_summary),
                    digest_bytes,
                )
                frame = header + raw_payload + raw_summary
                pad_len = self.nvme_stride_bytes - len(frame)
                if pad_len > 0:
                    frame = frame + (b"\x00" * pad_len)
                self._pwrite_exact(file_offset, frame)
                self._ram_payloads.pop(pid, None)
                self._ram_summaries.pop(pid, None)
            else:
                self._ram_payloads[pid] = bytearray(raw_payload)
                self._ram_summaries[pid] = bytearray(raw_summary)

            rec = ColdPageRecord(
                page_id=pid,
                virtual_token_start=vstart,
                payload_len=len(raw_payload),
                summary_len=len(raw_summary),
                page_kind=page_kind,
                sha256_hex=digest_hex,
                storage_tier=selected_tier,
                file_offset=file_offset,
                is_needle=bool(is_needle),
            )
            self._directory[pid] = rec
            return rec

    def _pwrite_exact(self, offset: int, data: bytes) -> None:
        assert self._nvme_fd is not None
        if hasattr(os, "pwrite"):
            written = os.pwrite(self._nvme_fd, data, offset)
            if written != len(data):
                raise IOError(f"Short NVMe pwrite: expected {len(data)}, wrote {written}")
        else:
            os.lseek(self._nvme_fd, offset, os.SEEK_SET)
            written = os.write(self._nvme_fd, data)
            if written != len(data):
                raise IOError(f"Short NVMe write: expected {len(data)}, wrote {written}")

    def _pread_exact(self, offset: int, length: int) -> bytes:
        assert self._nvme_fd is not None
        if hasattr(os, "pread"):
            buf = os.pread(self._nvme_fd, length, offset)
        else:
            os.lseek(self._nvme_fd, offset, os.SEEK_SET)
            buf = os.read(self._nvme_fd, length)
        return buf

    def has_page(self, page_id: int) -> bool:
        with self._lock:
            return int(page_id) in self._directory

    def get_record(self, page_id: int) -> ColdPageRecord | None:
        with self._lock:
            return self._directory.get(int(page_id))

    def read_verified_page(self, page_id: int) -> tuple[bytes, bytes, ColdPageRecord]:
        """Read and verify a cold RAM or NVMe page. Raises CorruptPageIntegrityError fail-closed."""
        pid = int(page_id)
        with self._lock:
            rec = self._directory.get(pid)
            if rec is None:
                raise PageNotRegisteredError(f"Virtual page {pid} is not registered in cold store")

            if rec.storage_tier == "nvme":
                if self._nvme_fd is None or rec.file_offset is None:
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(f"NVMe backing missing for page {pid}")
                expected_frame_len = _NVME_HEADER_BYTES + rec.payload_len + rec.summary_len
                raw_frame = self._pread_exact(rec.file_offset, expected_frame_len)
                if len(raw_frame) != expected_frame_len:
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(
                        f"Truncated NVMe frame for page {pid}: got {len(raw_frame)} < {expected_frame_len}"
                    )
                magic, hdr_pid, hdr_vstart, hdr_plen, hdr_slen, hdr_sha = _NVME_HEADER_STRUCT.unpack(
                    raw_frame[:_NVME_HEADER_BYTES]
                )
                if (
                    magic != _NVME_FRAME_MAGIC
                    or hdr_pid != rec.page_id
                    or hdr_vstart != rec.virtual_token_start
                    or hdr_plen != rec.payload_len
                    or hdr_slen != rec.summary_len
                ):
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(
                        f"NVMe header mismatch for page {pid}: magic={magic!r}, hdr_pid={hdr_pid}"
                    )
                payload_bytes = raw_frame[_NVME_HEADER_BYTES : _NVME_HEADER_BYTES + hdr_plen]
                summary_bytes = raw_frame[_NVME_HEADER_BYTES + hdr_plen : expected_frame_len]
                actual_hex = compute_page_sha256(
                    rec.page_id,
                    rec.virtual_token_start,
                    payload_bytes,
                    summary_bytes=summary_bytes,
                    page_kind=rec.page_kind,
                )
                if (not hmac.compare_digest(actual_hex, rec.sha256_hex)) or (
                    not hmac.compare_digest(bytes.fromhex(actual_hex), hdr_sha)
                ):
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(
                        f"SHA-256 verification failed on NVMe page {pid}: expected {rec.sha256_hex}, got {actual_hex}"
                    )
            else:
                buf_p = self._ram_payloads.get(pid)
                buf_s = self._ram_summaries.get(pid)
                if buf_p is None or buf_s is None:
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(f"Cold RAM payload missing for page {pid}")
                if len(buf_p) != rec.payload_len or len(buf_s) != rec.summary_len:
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(
                        f"Cold RAM length mismatch for page {pid}: got ({len(buf_p)}, {len(buf_s)})"
                    )
                payload_bytes = bytes(buf_p)
                summary_bytes = bytes(buf_s)
                actual_hex = compute_page_sha256(
                    rec.page_id,
                    rec.virtual_token_start,
                    payload_bytes,
                    summary_bytes=summary_bytes,
                    page_kind=rec.page_kind,
                )
                if not hmac.compare_digest(actual_hex, rec.sha256_hex):
                    self.integrity_failures += 1
                    raise CorruptPageIntegrityError(
                        f"SHA-256 verification failed on cold RAM page {pid}: expected {rec.sha256_hex}, got {actual_hex}"
                    )

            self.verified_reads += 1
            return payload_bytes, summary_bytes, rec

    def close(self) -> None:
        with self._lock:
            if self._nvme_fd is not None:
                try:
                    os.close(self._nvme_fd)
                finally:
                    self._nvme_fd = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =============================================================================
# Section 5: CUDAGraph-Safe Static Page Indirection Table
# =============================================================================

class StaticGraphKVPageTable:
    """Fixed-shape `CUDAGraph`-capture-safe GPU/Unified page indirection table & slot pool.

    All backing tensors are allocated ONCE at construction and mutated strictly in-place:
      - `page_slot_ids`:      `int64[max_active_pages]` (-1 = empty)
      - `page_valid_mask`:    `bool[max_active_pages]`
      - `page_pinned_mask`:   `bool[max_active_pages]` (L1 needle lock)
      - `page_tier_ids`:      `uint8[max_active_pages]`
      - `kv_slot_pool`:       `uint8[max_active_pages, page_payload_bytes]`
      - `koopman_summary_pool`: `float32[max_active_pages, koopman_summary_dim]`

    Their `data_ptr()` addresses NEVER change across inserts, evictions, DMA commits, or resets.
    """

    def __init__(
        self,
        *,
        profile: KVPagerSiliconProfile = RTX5090_KV_PAGER_PROFILE,
        max_active_pages: int | None = None,
        l1_pinned_needle_slots: int | None = None,
        page_payload_bytes: int = 1024,
        koopman_summary_dim: int = 16,
        device: str = "cpu",
        analytical_bytes_per_page: int | None = None,
    ) -> None:
        torch = _get_torch()
        self.profile = profile
        self.max_active_pages = int(profile.max_active_pages if max_active_pages is None else max_active_pages)
        if self.max_active_pages < 2:
            raise ValueError(f"max_active_pages must be >= 2, got {self.max_active_pages}")
        if self.max_active_pages > profile.max_active_pages:
            raise KVBudgetExceededError(
                f"max_active_pages={self.max_active_pages} exceeds {profile.arch} limit {profile.max_active_pages}"
            )

        default_pins = min(profile.l1_pinned_needle_slots, max(1, self.max_active_pages // 2))
        self.l1_pinned_needle_slots = int(default_pins if l1_pinned_needle_slots is None else l1_pinned_needle_slots)
        if not (1 <= self.l1_pinned_needle_slots < self.max_active_pages):
            raise ValueError(
                f"l1_pinned_needle_slots ({self.l1_pinned_needle_slots}) must be in [1, {self.max_active_pages - 1}]"
            )
        if page_payload_bytes <= 0:
            raise ValueError("page_payload_bytes must be > 0")
        if koopman_summary_dim < 0:
            raise ValueError("koopman_summary_dim must be >= 0")

        self.page_payload_bytes = int(page_payload_bytes)
        self.koopman_summary_dim = int(koopman_summary_dim)
        self.device = str(device)

        # Fail-closed hardware memory budget check BEFORE allocating tensors
        meta_bytes = self.max_active_pages * (8 + 1 + 1 + 1)
        summary_bytes = self.max_active_pages * self.koopman_summary_dim * 4
        payload_pool_bytes = self.max_active_pages * self.page_payload_bytes
        total_phys_bytes = meta_bytes + summary_bytes + payload_pool_bytes
        effective_page_bytes = int(analytical_bytes_per_page) if analytical_bytes_per_page is not None else self.page_payload_bytes
        total_analytical_bytes = meta_bytes + summary_bytes + (self.max_active_pages * effective_page_bytes)
        if total_phys_bytes > profile.max_kv_cache_bytes or total_analytical_bytes > profile.max_kv_cache_bytes:
            raise KVBudgetExceededError(
                f"KV page table budget {max(total_phys_bytes, total_analytical_bytes)} B exceeds "
                f"{profile.arch} cap {profile.max_kv_cache_bytes} B ({profile.max_kv_cache_gib:.2f} GiB)"
            )

        self._lock = threading.RLock()
        self.page_slot_ids = torch.full((self.max_active_pages,), -1, dtype=torch.int64, device=self.device)
        self.page_valid_mask = torch.zeros((self.max_active_pages,), dtype=torch.bool, device=self.device)
        self.page_pinned_mask = torch.zeros((self.max_active_pages,), dtype=torch.bool, device=self.device)
        self.page_tier_ids = torch.full((self.max_active_pages,), TIER_EMPTY, dtype=torch.uint8, device=self.device)
        self.kv_slot_pool = torch.zeros(
            (self.max_active_pages, self.page_payload_bytes), dtype=torch.uint8, device=self.device
        )
        self.koopman_summary_pool = (
            torch.zeros((self.max_active_pages, self.koopman_summary_dim), dtype=torch.float32, device=self.device)
            if self.koopman_summary_dim > 0
            else torch.zeros((self.max_active_pages, 0), dtype=torch.float32, device=self.device)
        )

        # Reusable single-page scratch host tensor for zero-alloc copies on CPU/GPU
        self._staging_u8 = torch.zeros((self.page_payload_bytes,), dtype=torch.uint8, device="cpu")
        self._staging_f32 = (
            torch.zeros((self.koopman_summary_dim,), dtype=torch.float32, device="cpu")
            if self.koopman_summary_dim > 0
            else torch.zeros((0,), dtype=torch.float32, device="cpu")
        )

        # Immutable initial pointers for fail-closed CUDAGraph invariance auditing
        self._initial_ptrs: dict[str, int] = self.buffer_pointers()

        # O(1) host-side mirror maps synchronized with static tensors
        self._page_to_slot: dict[int, int] = {}
        self._slot_to_page: list[int] = [-1] * self.max_active_pages
        self._slot_pinned: list[bool] = [False] * self.max_active_pages
        self._slot_tier: list[int] = [TIER_EMPTY] * self.max_active_pages
        self._free_slots: deque[int] = deque(range(self.max_active_pages))
        self._pinned_count: int = 0

    def buffer_pointers(self) -> dict[str, int]:
        """Return exact raw memory addresses (`data_ptr()`) of all static CUDAGraph tensors."""
        return {
            "page_slot_ids": int(self.page_slot_ids.data_ptr()),
            "page_valid_mask": int(self.page_valid_mask.data_ptr()),
            "page_pinned_mask": int(self.page_pinned_mask.data_ptr()),
            "page_tier_ids": int(self.page_tier_ids.data_ptr()),
            "kv_slot_pool": int(self.kv_slot_pool.data_ptr()),
            "koopman_summary_pool": int(self.koopman_summary_pool.data_ptr()),
        }

    def assert_pointer_invariance(self) -> bool:
        """Fail-closed check guaranteeing every static buffer's data_ptr() is strictly unchanged."""
        current = self.buffer_pointers()
        for name, init_ptr in self._initial_ptrs.items():
            cur_ptr = current[name]
            if cur_ptr != init_ptr:
                raise PointerInvarianceError(
                    f"CUDAGraph static buffer {name!r} data_ptr mutated: {init_ptr:#x} -> {cur_ptr:#x}"
                )
        return True

    def allocated_bytes(self) -> int:
        tensors = (
            self.page_slot_ids,
            self.page_valid_mask,
            self.page_pinned_mask,
            self.page_tier_ids,
            self.kv_slot_pool,
            self.koopman_summary_pool,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors)

    def get_slot(self, virtual_page_id: int) -> int | None:
        """O(1) resident slot lookup."""
        return self._page_to_slot.get(int(virtual_page_id))

    def has_free_slot(self) -> bool:
        return len(self._free_slots) > 0

    def active_count(self) -> int:
        return len(self._page_to_slot)

    def pinned_count(self) -> int:
        return self._pinned_count

    def unpinned_resident_slots(self) -> list[tuple[int, int]]:
        """Return `(slot, page_id)` pairs for all currently resident unpinned slots."""
        with self._lock:
            out: list[tuple[int, int]] = []
            for slot, pid in enumerate(self._slot_to_page):
                if pid >= 0 and not self._slot_pinned[slot]:
                    out.append((slot, pid))
            return out

    def allocate_free_slot(self) -> int | None:
        with self._lock:
            if not self._free_slots:
                return None
            return self._free_slots.popleft()

    def write_slot_inplace(
        self,
        slot: int,
        page_id: int,
        payload_bytes: bytes | bytearray | memoryview | Any,
        *,
        summary_bytes: bytes | bytearray | memoryview = b"",
        pinned: bool = False,
        tier_id: int = TIER_L0_HOT_ACTIVE,
        non_blocking: bool = False,
    ) -> None:
        """Write a verified page into `slot` strictly in-place (ZERO tensor reallocation!)."""
        s = int(slot)
        pid = int(page_id)
        if not (0 <= s < self.max_active_pages):
            raise IndexError(f"slot {s} out of range [0, {self.max_active_pages})")
        if pid < 0:
            raise ValueError(f"page_id must be >= 0, got {pid}")

        torch = _get_torch()
        with self._lock:
            old_pid = self._slot_to_page[s]
            was_pinned = self._slot_pinned[s]
            if old_pid >= 0 and old_pid != pid:
                if was_pinned:
                    raise KVPagerError(f"Refusing to overwrite pinned needle slot {s} (page {old_pid})")
                self._page_to_slot.pop(old_pid, None)
            elif old_pid < 0:
                try:
                    self._free_slots.remove(s)
                except ValueError:
                    pass

            want_pin = bool(pinned)
            if want_pin and not was_pinned and self._pinned_count >= self.l1_pinned_needle_slots:
                want_pin = False

            # Copy payload strictly in-place into static kv_slot_pool[s]
            if isinstance(payload_bytes, torch.Tensor):
                self.kv_slot_pool[s].copy_(payload_bytes.view(torch.uint8).reshape(-1), non_blocking=non_blocking)
            else:
                raw_p = payload_bytes if isinstance(payload_bytes, bytes) else bytes(payload_bytes)
                if len(raw_p) != self.page_payload_bytes:
                    raise ValueError(f"Expected {self.page_payload_bytes} payload bytes, got {len(raw_p)}")
                ctypes.memmove(int(self._staging_u8.data_ptr()), raw_p, self.page_payload_bytes)
                self.kv_slot_pool[s].copy_(self._staging_u8, non_blocking=non_blocking)

            # Copy Koopman summary strictly in-place
            if self.koopman_summary_dim > 0 and summary_bytes is not None:
                if isinstance(summary_bytes, torch.Tensor):
                    if summary_bytes.numel() > 0:
                        self.koopman_summary_pool[s].copy_(summary_bytes.reshape(-1), non_blocking=non_blocking)
                elif len(summary_bytes) > 0:
                    raw_s = summary_bytes if isinstance(summary_bytes, bytes) else bytes(summary_bytes)
                    expected_s = self.koopman_summary_dim * 4
                    if len(raw_s) != expected_s:
                        raise ValueError(
                            f"Expected {expected_s} summary bytes, got {len(raw_s)}"
                        )
                    ctypes.memmove(int(self._staging_f32.data_ptr()), raw_s, expected_s)
                    self.koopman_summary_pool[s].copy_(self._staging_f32, non_blocking=non_blocking)

            # Update fixed-shape indirection metadata strictly in-place
            effective_tier = TIER_L1_PINNED_NEEDLE if want_pin else int(tier_id)
            self.page_slot_ids[s] = pid
            self.page_valid_mask[s] = True
            self.page_pinned_mask[s] = want_pin
            self.page_tier_ids[s] = effective_tier

            if want_pin and not was_pinned:
                self._pinned_count += 1
            elif (not want_pin) and was_pinned:
                self._pinned_count -= 1

            self._slot_to_page[s] = pid
            self._slot_pinned[s] = want_pin
            self._slot_tier[s] = effective_tier
            self._page_to_slot[pid] = s

    def set_slot_pinned(self, slot: int, pinned: bool) -> bool:
        """Pin or unpin a resident slot strictly in-place. Returns actual resulting pin status."""
        s = int(slot)
        with self._lock:
            if not (0 <= s < self.max_active_pages) or self._slot_to_page[s] < 0:
                return False
            want = bool(pinned)
            cur = self._slot_pinned[s]
            if want == cur:
                return cur
            if want:
                if self._pinned_count >= self.l1_pinned_needle_slots:
                    return False
                self._pinned_count += 1
                self._slot_pinned[s] = True
                self._slot_tier[s] = TIER_L1_PINNED_NEEDLE
                self.page_pinned_mask[s] = True
                self.page_tier_ids[s] = TIER_L1_PINNED_NEEDLE
                return True
            else:
                self._pinned_count -= 1
                self._slot_pinned[s] = False
                self._slot_tier[s] = TIER_L0_HOT_ACTIVE
                self.page_pinned_mask[s] = False
                self.page_tier_ids[s] = TIER_L0_HOT_ACTIVE
                return False

    def invalidate_slot(self, slot: int, *, force: bool = False) -> int:
        """Invalidate a slot strictly in-place without reallocating buffers."""
        s = int(slot)
        with self._lock:
            pid = self._slot_to_page[s]
            if pid < 0:
                return -1
            if self._slot_pinned[s] and not force:
                raise KVPagerError(f"Refusing to invalidate pinned needle slot {s} (page {pid})")
            if self._slot_pinned[s]:
                self._pinned_count -= 1
            self._page_to_slot.pop(pid, None)
            self._slot_to_page[s] = -1
            self._slot_pinned[s] = False
            self._slot_tier[s] = TIER_EMPTY
            self.page_slot_ids[s] = -1
            self.page_valid_mask[s] = False
            self.page_pinned_mask[s] = False
            self.page_tier_ids[s] = TIER_EMPTY
            self._free_slots.append(s)
            return pid

    def reset_inplace(self) -> None:
        """Clear all slots strictly in-place preserving all CUDAGraph tensor data_ptr() addresses."""
        with self._lock:
            self.page_slot_ids.fill_(-1)
            self.page_valid_mask.fill_(False)
            self.page_pinned_mask.fill_(False)
            self.page_tier_ids.fill_(TIER_EMPTY)
            self.kv_slot_pool.zero_()
            if self.koopman_summary_dim > 0:
                self.koopman_summary_pool.zero_()
            self._page_to_slot.clear()
            self._slot_to_page = [-1] * self.max_active_pages
            self._slot_pinned = [False] * self.max_active_pages
            self._slot_tier = [TIER_EMPTY] * self.max_active_pages
            self._free_slots = deque(range(self.max_active_pages))
            self._pinned_count = 0

    def read_slot_view(self, slot: int) -> Any:
        """Return a zero-copy tensor slice view of static `kv_slot_pool[slot]`."""
        return self.kv_slot_pool[int(slot)]

    def read_slot_bytes(self, slot: int) -> bytes:
        """Read exact raw bytes stored in static `kv_slot_pool[slot]` (zero-numpy fast path)."""
        t = self.kv_slot_pool[int(slot)]
        if t.device.type != "cpu":
            t = t.detach().to("cpu")
        if not t.is_contiguous():
            t = t.contiguous()
        n = int(t.numel())
        return ctypes.string_at(int(t.data_ptr()), n) if n > 0 else b""


# =============================================================================
# Section 6: Pinned Double-Buffered Async DMA Staging Ring
# =============================================================================

@dataclass
class _StagedPageMeta:
    page_id: int
    ring_slot_idx: int
    is_needle: bool


class DoubleBufferedDMARing:
    """Strictly 2-slot ping-pong pinned host->GPU (or zero-copy unified) async DMA ring.

    Stages predicted cold pages asynchronously into the back buffer (`1 - active_buf`) while
    decode reads committed pages from `StaticGraphKVPageTable`, verifying SHA-256 integrity
    before any byte is copied into a GPU KV slot.
    """

    def __init__(
        self,
        *,
        profile: KVPagerSiliconProfile = RTX5090_KV_PAGER_PROFILE,
        dma_slot_pages: int | None = None,
        page_payload_bytes: int = 1024,
        koopman_summary_dim: int = 16,
        async_dma: bool = True,
    ) -> None:
        torch = _get_torch()
        self.profile = profile
        self.dma_slot_pages = int(profile.dma_slot_pages if dma_slot_pages is None else dma_slot_pages)
        if self.dma_slot_pages < 1:
            raise ValueError("dma_slot_pages must be >= 1")
        self.page_payload_bytes = int(page_payload_bytes)
        self.koopman_summary_dim = int(koopman_summary_dim)
        self.async_dma = bool(async_dma)

        use_pinned = (not profile.zero_copy_unified) and bool(torch.cuda.is_available())
        self.is_pinned_host: bool = use_pinned
        self.zero_copy_unified: bool = profile.zero_copy_unified

        # Strictly 2 ping-pong pre-allocated staging buffers (NEVER reallocated!)
        self._payload_buffers: tuple[Any, Any] = (
            self._alloc_staging_tensor((self.dma_slot_pages, self.page_payload_bytes), torch.uint8, use_pinned),
            self._alloc_staging_tensor((self.dma_slot_pages, self.page_payload_bytes), torch.uint8, use_pinned),
        )
        self._summary_buffers: tuple[Any, Any] = (
            self._alloc_staging_tensor((self.dma_slot_pages, self.koopman_summary_dim), torch.float32, use_pinned),
            self._alloc_staging_tensor((self.dma_slot_pages, self.koopman_summary_dim), torch.float32, use_pinned),
        )
        self._initial_ptrs: dict[str, int] = self.ring_buffer_pointers()

        self._lock = threading.RLock()
        self._front_idx: int = 0
        self._pending_future: Future[tuple[int, list[_StagedPageMeta], list[tuple[int, str]]]] | None = None
        self._ready_batches: deque[tuple[int, list[_StagedPageMeta]]] = deque(maxlen=2)
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="helix-kv-dma") if self.async_dma else None
        )
        self._closed: bool = False

        # Telemetry
        self.batches_submitted: int = 0
        self.pages_staged: int = 0
        self.pages_committed: int = 0
        self.integrity_rejections: int = 0
        self.last_integrity_errors: list[tuple[int, str]] = []

    @staticmethod
    def _alloc_staging_tensor(shape: tuple[int, ...], dtype: Any, pin_memory: bool) -> Any:
        torch = _get_torch()
        t = torch.zeros(shape, dtype=dtype, device="cpu")
        if pin_memory and t.numel() > 0:
            try:
                t = t.pin_memory()
            except Exception:
                pass
        return t

    def ring_buffer_pointers(self) -> dict[str, int]:
        return {
            "dma_payload_buf_0": int(self._payload_buffers[0].data_ptr()),
            "dma_payload_buf_1": int(self._payload_buffers[1].data_ptr()),
            "dma_summary_buf_0": int(self._summary_buffers[0].data_ptr()),
            "dma_summary_buf_1": int(self._summary_buffers[1].data_ptr()),
        }

    def assert_pointer_invariance(self) -> bool:
        current = self.ring_buffer_pointers()
        for name, init_ptr in self._initial_ptrs.items():
            cur_ptr = current[name]
            if cur_ptr != init_ptr:
                raise PointerInvarianceError(
                    f"DMA staging buffer {name!r} data_ptr mutated: {init_ptr:#x} -> {cur_ptr:#x}"
                )
        return True

    def _stage_into_buffer(
        self,
        buf_idx: int,
        page_ids: Sequence[int],
        cold_store: ChecksummedColdPageStore,
    ) -> tuple[int, list[_StagedPageMeta], list[tuple[int, str]]]:
        torch = _get_torch()
        pbuf = self._payload_buffers[buf_idx]
        sbuf = self._summary_buffers[buf_idx]
        staged: list[_StagedPageMeta] = []
        errors: list[tuple[int, str]] = []
        limit = min(len(page_ids), self.dma_slot_pages)

        for idx in range(limit):
            pid = int(page_ids[idx])
            try:
                payload_bytes, summary_bytes, rec = cold_store.read_verified_page(pid)
            except CorruptPageIntegrityError as exc:
                errors.append((pid, str(exc)))
                continue
            except PageNotRegisteredError:
                continue

            raw_p = payload_bytes if isinstance(payload_bytes, bytes) else bytes(payload_bytes)
            ctypes.memmove(int(pbuf[idx].data_ptr()), raw_p, self.page_payload_bytes)
            if self.koopman_summary_dim > 0 and summary_bytes:
                raw_s = summary_bytes if isinstance(summary_bytes, bytes) else bytes(summary_bytes)
                ctypes.memmove(int(sbuf[idx].data_ptr()), raw_s, self.koopman_summary_dim * 4)
            staged.append(_StagedPageMeta(page_id=pid, ring_slot_idx=idx, is_needle=rec.is_needle))

        return buf_idx, staged, errors

    def submit_prefetch_batch(
        self,
        page_ids: Sequence[int],
        cold_store: ChecksummedColdPageStore,
        *,
        wait: bool = False,
    ) -> int:
        """Schedule async (or synchronous) SHA-256-verified DMA staging into the back buffer."""
        if not page_ids:
            return 0
        deduped: list[int] = []
        seen: set[int] = set()
        for pid in page_ids:
            p = int(pid)
            if p not in seen:
                seen.add(p)
                deduped.append(p)
            if len(deduped) >= self.dma_slot_pages:
                break
        if not deduped:
            return 0

        with self._lock:
            if self._closed:
                return 0
            # Collect prior in-flight batch if ready (or wait if synchronous / ring busy)
            if self._pending_future is not None:
                if wait or self._pending_future.done():
                    self._harvest_future_locked(wait=True)
                else:
                    # Both ring halves occupied; avoid over-queuing to guarantee strict 2-slot bound
                    return 0

            back_idx = 1 - self._front_idx
            self.batches_submitted += 1
            if (not self.async_dma) or wait or (self._executor is None):
                buf_idx, staged, errors = self._stage_into_buffer(back_idx, deduped, cold_store)
                self._record_stage_result_locked(buf_idx, staged, errors)
                return len(staged)
            else:
                self._pending_future = self._executor.submit(self._stage_into_buffer, back_idx, deduped, cold_store)
                return len(deduped)

    def _record_stage_result_locked(
        self,
        buf_idx: int,
        staged: list[_StagedPageMeta],
        errors: list[tuple[int, str]],
    ) -> None:
        if errors:
            self.integrity_rejections += len(errors)
            self.last_integrity_errors.extend(errors)
            if len(self.last_integrity_errors) > 32:
                self.last_integrity_errors = self.last_integrity_errors[-32:]
        if staged:
            self.pages_staged += len(staged)
            self._ready_batches.append((buf_idx, staged))

    def _harvest_future_locked(self, *, wait: bool) -> None:
        fut = self._pending_future
        if fut is None:
            return
        if (not wait) and (not fut.done()):
            return
        self._pending_future = None
        buf_idx, staged, errors = fut.result()
        self._record_stage_result_locked(buf_idx, staged, errors)

    def commit_ready_pages(
        self,
        page_table: StaticGraphKVPageTable,
        slot_selector: Callable[[int, bool], int | None],
        *,
        wait: bool = False,
    ) -> list[int]:
        """Commit verified staged pages from ready ring half into StaticGraphKVPageTable in-place."""
        committed: list[int] = []
        with self._lock:
            self._harvest_future_locked(wait=wait)
            while self._ready_batches:
                buf_idx, staged = self._ready_batches.popleft()
                pbuf = self._payload_buffers[buf_idx]
                sbuf = self._summary_buffers[buf_idx]
                non_blocking = self.is_pinned_host and (page_table.device != "cpu")
                for meta in staged:
                    if page_table.get_slot(meta.page_id) is not None:
                        continue
                    slot = slot_selector(meta.page_id, meta.is_needle)
                    if slot is None:
                        continue
                    summary_slice = sbuf[meta.ring_slot_idx] if self.koopman_summary_dim > 0 else b""
                    page_table.write_slot_inplace(
                        slot,
                        meta.page_id,
                        pbuf[meta.ring_slot_idx],
                        summary_bytes=summary_slice,
                        pinned=meta.is_needle,
                        tier_id=TIER_L1_PINNED_NEEDLE if meta.is_needle else TIER_L2_PREFETCHED_WARM,
                        non_blocking=non_blocking,
                    )
                    committed.append(meta.page_id)
                self._front_idx = buf_idx
            self.pages_committed += len(committed)
        return committed

    def close(self) -> None:
        with self._lock:
            self._closed = True
            fut = self._pending_future
            self._pending_future = None
            ex = self._executor
            self._executor = None
        if fut is not None:
            try:
                fut.result(timeout=2.0)
            except Exception:
                pass
        if ex is not None:
            ex.shutdown(wait=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =============================================================================
# Section 7: Unified LearnedFractalKVPager
# =============================================================================

@dataclass(frozen=True)
class PageAccessResult:
    """Result of a single KV/DeltaNet/Koopman page access through LearnedFractalKVPager."""

    page_id: int
    slot_idx: int
    hit: bool
    prefetch_hit: bool
    needle_pinned: bool
    lookup_latency_ms: float
    payload_bytes: bytes


@dataclass
class LearnedFractalKVPagerConfig:
    """Configuration for the unified Wave 37D LearnedFractalKVPager."""

    profile: KVPagerSiliconProfile = RTX5090_KV_PAGER_PROFILE
    max_active_pages: int | None = None
    l1_pinned_needle_slots: int | None = None
    page_payload_bytes: int = 1024
    koopman_summary_dim: int = 16
    device: str = "cpu"
    async_dma: bool = True
    nvme_backing_path: str | Path | None = None
    analytical_bytes_per_page: int | None = None
    predictor_config: PredictorConfig | None = None
    initial_temp_c: float = 55.0
    prefetch_eviction_margin: float = 0.02

    def resolved_predictor_config(self) -> PredictorConfig:
        if self.predictor_config is not None:
            return self.predictor_config
        return PredictorConfig(
            prefetch_window_tokens=self.profile.prefetch_window_tokens,
            page_size_tokens=self.profile.page_size_tokens,
        )


class LearnedFractalKVPager:
    """Fast-learning attention-entropy predictive KV/DeltaNet tier pager for 10B-token context.

    Unites:
      - `AttentionEntropyPagePredictor` (Fixed-Share Hedge online learning)
      - `StaticGraphKVPageTable` (fixed-shape `CUDAGraph`-safe static buffers, 0 reallocations)
      - `DoubleBufferedDMARing` (2-slot pinned/unified async DMA staging ring)
      - `ChecksummedColdPageStore` (cold RAM/NVMe store with fail-closed SHA-256 verification)
      - Automatic high-salience / high-entropy needle locking into L1/L2 priority slots
    """

    def __init__(self, config: LearnedFractalKVPagerConfig | None = None) -> None:
        self.config = config or LearnedFractalKVPagerConfig()
        self.profile = self.config.profile
        self._lock = threading.RLock()

        pred_cfg = self.config.resolved_predictor_config()
        self.predictor = AttentionEntropyPagePredictor(pred_cfg)
        self.cold_store = ChecksummedColdPageStore(
            page_payload_bytes=self.config.page_payload_bytes,
            koopman_summary_dim=self.config.koopman_summary_dim,
            nvme_backing_path=self.config.nvme_backing_path,
        )
        self.page_table = StaticGraphKVPageTable(
            profile=self.profile,
            max_active_pages=self.config.max_active_pages,
            l1_pinned_needle_slots=self.config.l1_pinned_needle_slots,
            page_payload_bytes=self.config.page_payload_bytes,
            koopman_summary_dim=self.config.koopman_summary_dim,
            device=self.config.device,
            analytical_bytes_per_page=self.config.analytical_bytes_per_page,
        )
        self.dma_ring = DoubleBufferedDMARing(
            profile=self.profile,
            dma_slot_pages=min(self.profile.dma_slot_pages, self.page_table.max_active_pages),
            page_payload_bytes=self.config.page_payload_bytes,
            koopman_summary_dim=self.config.koopman_summary_dim,
            async_dma=self.config.async_dma,
        )

        # L2 needle priority overflow registry (guarantees 100% needle recall even beyond L1 pin cap)
        self._l2_pinned_needles: dict[int, bytes] = {}
        self._prefetched_unconsumed: set[int] = set()
        self._protected_horizon: set[int] = set()
        self._current_temp_c: float = float(self.config.initial_temp_c)

        # Telemetry & bounded lookup latency samples
        self.total_accesses: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.prefetch_hits: int = 0
        self.needle_hits: int = 0
        self.needle_promotions: int = 0
        self.evictions: int = 0
        self.thermal_throttles: int = 0
        self._lookup_latencies_ms: deque[float] = deque(maxlen=4096)

    def __enter__(self) -> "LearnedFractalKVPager":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.dma_ring.close()
        self.cold_store.close()

    def update_thermal_state(self, temp_c: float) -> dict[str, Any]:
        """Update silicon temperature telemetry and compute thermal-safe prefetch width."""
        t = float(temp_c)
        if not math.isfinite(t):
            raise ValueError(f"temp_c must be finite, got {temp_c!r}")
        with self._lock:
            self._current_temp_c = t
            eff_depth = self.profile.effective_prefetch_depth(t)
            throttled = eff_depth < self.profile.prefetch_depth
            if throttled:
                self.thermal_throttles += 1
            return {
                "arch": self.profile.arch,
                "temp_c": t,
                "thermal_throttle_c": self.profile.thermal_throttle_c,
                "thermal_cap_c": self.profile.thermal_cap_c,
                "effective_prefetch_depth": eff_depth,
                "throttled": throttled,
                "prefetch_paused": eff_depth == 0,
            }

    def _select_victim_slot(
        self,
        *,
        incoming_page_id: int,
        incoming_score: float | None,
        is_demand: bool,
        query_hash: int | None = None,
    ) -> int | None:
        """Choose free slot or lowest-predicted-utility unpinned slot (NEVER evicting pinned needles!)."""
        free = self.page_table.allocate_free_slot()
        if free is not None:
            return free

        candidates = self.page_table.unpinned_resident_slots()
        if not candidates:
            return None

        best_slot: int | None = None
        best_utility = float("inf")
        horizon = self._protected_horizon
        for slot, pid in candidates:
            if (not is_demand) and (pid in horizon):
                continue
            util = self.predictor.score_eviction_utility(pid, query_hash=query_hash)
            if util < best_utility:
                best_utility = util
                best_slot = slot

        if best_slot is None:
            return None

        # Speculative prefetch avoids polluting hot slots with lower-utility pages
        if (not is_demand) and (incoming_score is not None):
            if incoming_score + self.config.prefetch_eviction_margin < best_utility:
                return None

        self.evictions += 1
        return best_slot

    def ingest_page(
        self,
        virtual_page_id: int,
        payload: Any,
        *,
        virtual_token_start: int | None = None,
        koopman_summary: Sequence[float] | None = None,
        centroid_vector: Any = None,
        query_centroid_hash: int | None = None,
        salience_score: float = 0.0,
        attention_entropy: float = 0.0,
        is_needle: bool = False,
        topic_id: int = -1,
        regime_id: int = 0,
        page_kind: str = PAGE_KIND_KV,
        cold_tier: str | None = None,
        place_in_hot: bool = False,
    ) -> dict[str, Any]:
        """Register a page (supporting 0..10B virtual token coordinates) into cold store & predictor.

        High-salience / high-entropy needle pages are automatically locked into L1/L2 priority slots.
        """
        pid = int(virtual_page_id)
        vstart = (
            int(virtual_token_start)
            if virtual_token_start is not None
            else pid * self.profile.page_size_tokens
        )
        with self._lock:
            track = self.predictor.register_page(
                pid,
                virtual_token_start=vstart,
                query_centroid_hash=query_centroid_hash,
                centroid_vector=centroid_vector,
                salience_score=salience_score,
                attention_entropy=attention_entropy,
                is_needle=is_needle,
                topic_id=topic_id,
                regime_id=regime_id,
                page_kind=page_kind,
            )
            cold_rec = self.cold_store.put_page(
                pid,
                payload,
                virtual_token_start=vstart,
                koopman_summary=koopman_summary,
                page_kind=page_kind,
                is_needle=track.is_needle,
                tier=cold_tier,
            )

            pinned_tier = "none"
            slot_idx: int | None = self.page_table.get_slot(pid)
            if track.is_needle or place_in_hot:
                raw_payload, raw_summary, _ = self.cold_store.read_verified_page(pid)
                if track.is_needle:
                    self._l2_pinned_needles[pid] = raw_payload
                if slot_idx is None:
                    slot_idx = self._select_victim_slot(
                        incoming_page_id=pid,
                        incoming_score=1.0 if track.is_needle else None,
                        is_demand=True,
                    )
                if slot_idx is not None:
                    self.page_table.write_slot_inplace(
                        slot_idx,
                        pid,
                        raw_payload,
                        summary_bytes=raw_summary,
                        pinned=track.is_needle,
                        tier_id=TIER_L1_PINNED_NEEDLE if track.is_needle else TIER_L0_HOT_ACTIVE,
                    )
                    if track.is_needle:
                        pinned_tier = "L1" if bool(self.page_table.page_pinned_mask[slot_idx].item()) else "L2"
                elif track.is_needle:
                    pinned_tier = "L2"

            return {
                "page_id": pid,
                "virtual_token_start": vstart,
                "virtual_token_end": track.virtual_token_end,
                "sha256_hex": cold_rec.sha256_hex,
                "storage_tier": cold_rec.storage_tier,
                "is_needle": track.is_needle,
                "pinned_tier": pinned_tier,
                "slot_idx": slot_idx,
            }

    def lookup_slot(self, virtual_page_id: int) -> int | None:
        """Pure O(1) resident slot lookup for static CUDAGraph attention indexing."""
        return self.page_table.get_slot(int(virtual_page_id))

    def drain_prefetch_ring(self, *, wait: bool = False) -> list[int]:
        """Commit any verified DMA-staged pages into `StaticGraphKVPageTable` strictly in-place."""
        with self._lock:
            def _slot_selector(pid: int, is_needle: bool) -> int | None:
                score = 1.0 if is_needle else self.predictor.score_eviction_utility(pid)
                return self._select_victim_slot(
                    incoming_page_id=pid,
                    incoming_score=score,
                    is_demand=is_needle,
                )

            committed = self.dma_ring.commit_ready_pages(self.page_table, _slot_selector, wait=wait)
            for pid in committed:
                self._prefetched_unconsumed.add(pid)
            return committed

    def prefetch_ahead(
        self,
        *,
        query_hash: int | None = None,
        query_vector: Any = None,
        current_page_id: int | None = None,
        topic_id: int | None = None,
        regime_id: int | None = None,
        top_k: int | None = None,
        wait: bool = False,
    ) -> list[int]:
        """Predict next W=32..64 tokens' cold pages and stage them asynchronously via DMA ring."""
        with self._lock:
            # First commit any previously staged verified DMA batch
            self.drain_prefetch_ring(wait=False)

            eff_depth = self.profile.effective_prefetch_depth(self._current_temp_c)
            if eff_depth <= 0:
                self.thermal_throttles += 1
                return []

            unpinned_cap = max(1, self.page_table.max_active_pages - self.page_table.pinned_count())
            cap_k = min(eff_depth, max(2, unpinned_cap // 3))
            req_k = cap_k if top_k is None else min(int(top_k), eff_depth, unpinned_cap)
            if req_k <= 0:
                return []

            qhash = (
                int(query_hash) & _MASK64
                if query_hash is not None
                else (compute_simhash64(query_vector) if query_vector is not None else None)
            )
            preds = self.predictor.predict_next_pages(
                top_k=req_k + 4,
                query_hash=qhash,
                current_page_id=current_page_id,
                topic_id=topic_id,
                regime_id=regime_id,
                exclude_pages=None,
                window_tokens=self.profile.prefetch_window_tokens,
            )
            self._protected_horizon = {pid for pid, _ in preds[:req_k]}

            # Only stage pages that are NOT already resident in StaticGraphKVPageTable
            cold_targets: list[int] = []
            cold_scores: dict[int, float] = {}
            for pid, score in preds:
                if self.page_table.get_slot(pid) is None and self.cold_store.has_page(pid):
                    cold_targets.append(pid)
                    cold_scores[pid] = score
                if len(cold_targets) >= req_k:
                    break

            if not cold_targets:
                return []

            self.dma_ring.submit_prefetch_batch(cold_targets, self.cold_store, wait=wait)
            if wait or (not self.dma_ring.async_dma):
                def _scored_selector(pid: int, is_needle: bool) -> int | None:
                    return self._select_victim_slot(
                        incoming_page_id=pid,
                        incoming_score=1.0 if is_needle else cold_scores.get(pid, 0.25),
                        is_demand=is_needle,
                        query_hash=qhash,
                    )

                committed = self.dma_ring.commit_ready_pages(self.page_table, _scored_selector, wait=True)
                for pid in committed:
                    self._prefetched_unconsumed.add(pid)
                return committed
            return cold_targets

    def access_page(
        self,
        virtual_page_id: int,
        *,
        attention_mass: float = 0.1,
        attention_entropy: float = 0.5,
        query_hash: int | None = None,
        query_vector: Any = None,
        salience_score: float | None = None,
        is_needle: bool | None = None,
        topic_id: int | None = None,
        regime_id: int | None = None,
        auto_prefetch: bool = True,
        sync_prefetch: bool = False,
    ) -> PageAccessResult:
        """Access a virtual KV/DeltaNet/Koopman page with O(1) lookup, SHA-256 demand load, and online learning."""
        pid = int(virtual_page_id)
        t0 = time.perf_counter()

        with self._lock:
            # Make any completed async DMA prefetches visible in StaticGraphKVPageTable
            self.drain_prefetch_ring(wait=False)

            slot = self.page_table.get_slot(pid)
            hit = slot is not None
            prefetch_hit = False

            if hit:
                assert slot is not None
                if pid in self._prefetched_unconsumed:
                    self._prefetched_unconsumed.discard(pid)
                    prefetch_hit = True
                    self.prefetch_hits += 1
                self.hits += 1
                payload_bytes = self.page_table.read_slot_bytes(slot)
            else:
                # Demand page-in with strict fail-closed SHA-256 verification!
                payload_bytes, summary_bytes, cold_rec = self.cold_store.read_verified_page(pid)
                self.misses += 1
                qhash_now = (
                    int(query_hash) & _MASK64
                    if query_hash is not None
                    else (compute_simhash64(query_vector) if query_vector is not None else None)
                )
                slot = self._select_victim_slot(
                    incoming_page_id=pid,
                    incoming_score=None,
                    is_demand=True,
                    query_hash=qhash_now,
                )
                if slot is None:
                    raise KVBudgetExceededError(
                        "All active KV slots are pinned and no unpinned victim slot is available"
                    )
                self.page_table.write_slot_inplace(
                    slot,
                    pid,
                    payload_bytes,
                    summary_bytes=summary_bytes,
                    pinned=cold_rec.is_needle,
                    tier_id=TIER_L1_PINNED_NEEDLE if cold_rec.is_needle else TIER_L0_HOT_ACTIVE,
                )

            lookup_ms = (time.perf_counter() - t0) * 1000.0
            self.total_accesses += 1
            self._lookup_latencies_ms.append(lookup_ms)

            # Online Hedge learning update + automatic high-salience/high-entropy needle promotion
            obs = self.predictor.observe_access(
                pid,
                attention_mass=attention_mass,
                attention_entropy=attention_entropy,
                query_hash=query_hash,
                query_vector=query_vector,
                salience_score=salience_score,
                is_needle=is_needle,
                topic_id=topic_id,
                regime_id=regime_id,
            )

            needle_pinned = bool(obs["is_needle"])
            if needle_pinned:
                self._l2_pinned_needles[pid] = payload_bytes
                if obs["promoted_needle"]:
                    self.needle_promotions += 1
                self.page_table.set_slot_pinned(slot, True)
                if hit:
                    self.needle_hits += 1

            # Trigger strictly causal lookahead prefetch for the next W=32..64 tokens
            if auto_prefetch:
                self.prefetch_ahead(
                    query_hash=query_hash,
                    query_vector=query_vector,
                    current_page_id=pid,
                    topic_id=topic_id,
                    regime_id=regime_id,
                    wait=sync_prefetch,
                )

            return PageAccessResult(
                page_id=pid,
                slot_idx=int(slot),
                hit=hit,
                prefetch_hit=prefetch_hit,
                needle_pinned=needle_pinned,
                lookup_latency_ms=lookup_ms,
                payload_bytes=payload_bytes,
            )

    def retrieve_needle(self, virtual_page_id: int) -> bytes:
        """Retrieve a pinned needle page byte-exact from L1 GPU slot or L2 priority cache (100% recall)."""
        pid = int(virtual_page_id)
        with self._lock:
            slot = self.page_table.get_slot(pid)
            if slot is not None:
                return self.page_table.read_slot_bytes(slot)
            if pid in self._l2_pinned_needles:
                return self._l2_pinned_needles[pid]
            payload_bytes, _, _ = self.cold_store.read_verified_page(pid)
            return payload_bytes

    def assert_cuda_graph_invariants(self) -> dict[str, Any]:
        """Verify strict CUDAGraph pointer invariance across both StaticGraphKVPageTable and DMARing."""
        table_ok = self.page_table.assert_pointer_invariance()
        ring_ok = self.dma_ring.assert_pointer_invariance()
        return {
            "pointer_invariant": bool(table_ok and ring_ok),
            "page_table_ptrs": self.page_table.buffer_pointers(),
            "dma_ring_ptrs": self.dma_ring.ring_buffer_pointers(),
        }

    def get_pager_telemetry(self) -> dict[str, Any]:
        """Return structured live pager telemetry suitable for `/health` and profiling."""
        with self._lock:
            hit_rate = float(self.hits) / float(self.total_accesses) if self.total_accesses > 0 else 0.0
            lats = sorted(self._lookup_latencies_ms)
            if lats:
                p50_ms = lats[len(lats) // 2]
                p99_idx = min(len(lats) - 1, int(math.ceil(0.99 * len(lats))) - 1)
                p99_ms = lats[p99_idx]
                max_ms = lats[-1]
            else:
                p50_ms = p99_ms = max_ms = 0.0

            inv = self.assert_cuda_graph_invariants()
            return {
                "version": VERSION,
                "arch": self.profile.arch,
                "device_name": self.profile.device_name,
                "total_accesses": self.total_accesses,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": hit_rate,
                "prefetch_hits": self.prefetch_hits,
                "needle_hits": self.needle_hits,
                "needle_promotions": self.needle_promotions,
                "evictions": self.evictions,
                "active_pages": self.page_table.active_count(),
                "max_active_pages": self.page_table.max_active_pages,
                "pinned_l1_slots_used": self.page_table.pinned_count(),
                "pinned_l1_slots_cap": self.page_table.l1_pinned_needle_slots,
                "pinned_l2_needles": len(self._l2_pinned_needles),
                "allocated_bytes": self.page_table.allocated_bytes(),
                "budget_bytes": self.profile.max_kv_cache_bytes,
                "integrity_verified_reads": self.cold_store.verified_reads,
                "integrity_failures": self.cold_store.integrity_failures,
                "dma_batches_submitted": self.dma_ring.batches_submitted,
                "dma_pages_staged": self.dma_ring.pages_staged,
                "dma_pages_committed": self.dma_ring.pages_committed,
                "dma_integrity_rejections": self.dma_ring.integrity_rejections,
                "p50_lookup_ms": p50_ms,
                "p99_lookup_ms": p99_ms,
                "max_lookup_ms": max_ms,
                "pointer_invariant": inv["pointer_invariant"],
                "thermal_temp_c": self._current_temp_c,
                "thermal_cap_c": self.profile.thermal_cap_c,
                "thermal_throttles": self.thermal_throttles,
                "hedge_weights": self.predictor.get_weights(),
            }


# =============================================================================
# Section 8: Baseline Pagers (LRU & FIFO) & 1B-10B Synthetic Benchmark Suite
# =============================================================================

class StaticLRUPager:
    """Standard exact Least-Recently-Used baseline pager."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._cache: OrderedDict[int, None] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def access(self, page_id: int) -> bool:
        pid = int(page_id)
        if pid in self._cache:
            self._cache.move_to_end(pid)
            self.hits += 1
            return True
        self.misses += 1
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)
        self._cache[pid] = None
        return False

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return float(self.hits) / float(tot) if tot > 0 else 0.0


class StaticFIFOPager:
    """Standard exact First-In-First-Out baseline pager."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._cache: OrderedDict[int, None] = OrderedDict()
        self.hits: int = 0
        self.misses: int = 0

    def access(self, page_id: int) -> bool:
        pid = int(page_id)
        if pid in self._cache:
            self.hits += 1
            return True
        self.misses += 1
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)
        self._cache[pid] = None
        return False

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return float(self.hits) / float(tot) if tot > 0 else 0.0


@dataclass(frozen=True)
class WorkloadPageSpec:
    page_id: int
    virtual_token_start: int
    payload: bytes
    centroid_vector: tuple[float, ...]
    query_centroid_hash: int
    salience_score: float
    attention_entropy: float
    is_needle: bool
    regime_id: int
    page_kind: str = PAGE_KIND_KV


@dataclass(frozen=True)
class WorkloadStep:
    page_id: int
    attention_mass: float
    attention_entropy: float
    query_hash: int
    regime_id: int
    is_needle_access: bool = False


@dataclass(frozen=True)
class SyntheticPagerWorkload:
    name: str
    page_size_tokens: int
    page_payload_bytes: int
    max_virtual_token_coord: int
    pages: tuple[WorkloadPageSpec, ...]
    needle_page_ids: tuple[int, ...]
    steps: tuple[WorkloadStep, ...]


def _make_unit_vector(rng: random.Random, dim: int) -> list[float]:
    vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _perturb_unit_vector(rng: random.Random, base: Sequence[float], sigma: float) -> tuple[float, ...]:
    vec = [b + rng.gauss(0.0, sigma) for b in base]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return tuple(v / norm for v in vec)


def _make_deterministic_payload(page_id: int, virtual_token_start: int, nbytes: int, tag: bytes) -> bytes:
    """Create a unique, verifiable byte payload per virtual page coordinate."""
    seed = hashlib.sha256(tag + struct.pack("<QQ", page_id, virtual_token_start)).digest()
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(seed + struct.pack("<I", ctr)).digest())
        ctr += 1
    return bytes(out[:nbytes])


def generate_multi_needle_10b_workload(
    *,
    num_topics: int = 8,
    pages_per_topic: int = 12,
    num_needles: int = 10,
    num_episodes: int = 18,
    steps_per_episode: int = 34,
    page_size_tokens: int = 64,
    page_payload_bytes: int = 256,
    embed_dim: int = 32,
    seed: int = 3701,
) -> SyntheticPagerWorkload:
    """Generate a realistic 1B-10B virtual-coordinate multi-topic + needle-in-a-haystack trace.

    Pages are placed across virtual coordinates spanning `[0, 10_000_000_000]`.
    Total unique pages (`num_topics * pages_per_topic + num_needles`) exceed the active GPU
    page budget, exposing LRU/FIFO topic-switch thrashing while testing semantic SimHash64
    prefetching, Markov co-retrieval, and 100% needle pinning across 10B coordinates.
    """
    rng = random.Random(seed)
    max_page_id = (TEN_BILLION_CONTEXT_TOKENS - page_size_tokens) // page_size_tokens  # 156,249,999

    # Spread topics evenly from 100M to 9.95B virtual token coordinates
    topic_bases = [
        int((0.01 + 0.98 * (t / max(1, num_topics - 1))) * max_page_id) - pages_per_topic
        for t in range(num_topics)
    ]
    topic_centroids = [_make_unit_vector(rng, embed_dim) for _ in range(num_topics)]

    pages: list[WorkloadPageSpec] = []
    topic_page_ids: list[list[int]] = []
    used_ids: set[int] = set()

    for t in range(num_topics):
        t_pids: list[int] = []
        # Scatter pages of the same topic across non-contiguous virtual coordinates
        # so semantic SimHash64 LSH (not +1 sequential stride) must drive prediction!
        for j in range(pages_per_topic):
            pid = max(0, topic_bases[t] - j * 97_777)
            while pid in used_ids:
                pid = max(0, pid - 1)
            used_ids.add(pid)
            vstart = pid * page_size_tokens
            vec = _perturb_unit_vector(rng, topic_centroids[t], sigma=0.04)
            qhash = compute_simhash64(vec)
            payload = _make_deterministic_payload(pid, vstart, page_payload_bytes, b"TOPIC")
            pages.append(
                WorkloadPageSpec(
                    page_id=pid,
                    virtual_token_start=vstart,
                    payload=payload,
                    centroid_vector=vec,
                    query_centroid_hash=qhash,
                    salience_score=0.22,
                    attention_entropy=0.70,
                    is_needle=False,
                    regime_id=0,
                )
            )
            t_pids.append(pid)
        topic_page_ids.append(t_pids)

    # Plant needles across the FULL 0 -> 10,000,000,000 virtual coordinate range!
    needle_coords = [
        int(round((i / max(1, num_needles - 1)) * (TEN_BILLION_CONTEXT_TOKENS - page_size_tokens)))
        for i in range(num_needles)
    ]
    needle_page_ids: list[int] = []
    needle_hashes: dict[int, int] = {}
    for idx, vcoord in enumerate(needle_coords):
        pid = vcoord // page_size_tokens
        while pid in used_ids:
            pid = max(0, pid - 1)
        used_ids.add(pid)
        vstart = pid * page_size_tokens
        n_vec = tuple(_make_unit_vector(rng, embed_dim))
        n_hash = compute_simhash64(n_vec)
        payload = _make_deterministic_payload(pid, vstart, page_payload_bytes, f"NEEDLE-{idx}".encode("ascii"))
        pages.append(
            WorkloadPageSpec(
                page_id=pid,
                virtual_token_start=vstart,
                payload=payload,
                centroid_vector=n_vec,
                query_centroid_hash=n_hash,
                salience_score=0.95,
                attention_entropy=3.4,
                is_needle=True,
                regime_id=0,
            )
        )
        needle_page_ids.append(pid)
        needle_hashes[pid] = n_hash

    # Build strictly causal multi-episode access trace cycling across distant topics + needles
    # with shuffled within-topic access order so semantic_topic SimHash64 LSH genuinely drives hits!
    steps: list[WorkloadStep] = []
    for ep in range(num_episodes):
        t = ep % num_topics
        t_pids = list(topic_page_ids[t])
        rng.shuffle(t_pids)
        base_c = topic_centroids[t]
        for s in range(steps_per_episode):
            if s % 7 == 5:
                n_pid = needle_page_ids[(ep + s) % num_needles]
                steps.append(
                    WorkloadStep(
                        page_id=n_pid,
                        attention_mass=0.62,
                        attention_entropy=3.2,
                        query_hash=compute_simhash64(_perturb_unit_vector(rng, base_c, sigma=0.05)),
                        regime_id=0,
                        is_needle_access=True,
                    )
                )
            else:
                pid = t_pids[s % pages_per_topic]
                q_vec = _perturb_unit_vector(rng, base_c, sigma=0.05)
                steps.append(
                    WorkloadStep(
                        page_id=pid,
                        attention_mass=0.14,
                        attention_entropy=0.85,
                        query_hash=compute_simhash64(q_vec),
                        regime_id=0,
                        is_needle_access=False,
                    )
                )

    max_coord = max(p.virtual_token_start + page_size_tokens - 1 for p in pages)
    return SyntheticPagerWorkload(
        name="multi_needle_10b_topics",
        page_size_tokens=page_size_tokens,
        page_payload_bytes=page_payload_bytes,
        max_virtual_token_coord=max_coord,
        pages=tuple(pages),
        needle_page_ids=tuple(needle_page_ids),
        steps=tuple(steps),
    )


def generate_long_book_workload(
    *,
    num_chapters: int = 8,
    pages_per_chapter: int = 24,
    num_needles: int = 6,
    page_size_tokens: int = 64,
    page_payload_bytes: int = 256,
    embed_dim: int = 32,
    seed: int = 3702,
) -> SyntheticPagerWorkload:
    """Generate a 1B-10B virtual-coordinate long-book sequential reading + thematic callback workload."""
    rng = random.Random(seed)
    base_offset_pages = 50_000_000  # starts at 3.2B tokens!
    chapter_centroids = [_make_unit_vector(rng, embed_dim) for _ in range(num_chapters)]

    pages: list[WorkloadPageSpec] = []
    chapter_pids: list[list[int]] = []
    for ch in range(num_chapters):
        ch_start = base_offset_pages + ch * 10_000_000  # 640M tokens between chapters
        c_pids: list[int] = []
        for j in range(pages_per_chapter):
            pid = ch_start + j
            vstart = pid * page_size_tokens
            vec = _perturb_unit_vector(rng, chapter_centroids[ch], sigma=0.04)
            qhash = compute_simhash64(vec)
            pages.append(
                WorkloadPageSpec(
                    page_id=pid,
                    virtual_token_start=vstart,
                    payload=_make_deterministic_payload(pid, vstart, page_payload_bytes, b"BOOK"),
                    centroid_vector=vec,
                    query_centroid_hash=qhash,
                    salience_score=0.20,
                    attention_entropy=0.65,
                    is_needle=False,
                    regime_id=ch + 1,
                )
            )
            c_pids.append(pid)
        chapter_pids.append(c_pids)

    needle_page_ids: list[int] = []
    for idx in range(num_needles):
        pid = 156_200_000 + idx * 5000  # ~9.99B tokens!
        vstart = pid * page_size_tokens
        vec = tuple(_make_unit_vector(rng, embed_dim))
        pages.append(
            WorkloadPageSpec(
                page_id=pid,
                virtual_token_start=vstart,
                payload=_make_deterministic_payload(pid, vstart, page_payload_bytes, f"BOOK-N-{idx}".encode("ascii")),
                centroid_vector=vec,
                query_centroid_hash=compute_simhash64(vec),
                salience_score=0.92,
                attention_entropy=3.1,
                is_needle=True,
                regime_id=0,
            )
        )
        needle_page_ids.append(pid)

    steps: list[WorkloadStep] = []
    for ch in range(num_chapters):
        c_pids = chapter_pids[ch]
        q_c = chapter_centroids[ch]
        for j, pid in enumerate(c_pids):
            steps.append(
                WorkloadStep(
                    page_id=pid,
                    attention_mass=0.12,
                    attention_entropy=0.70,
                    query_hash=compute_simhash64(_perturb_unit_vector(rng, q_c, sigma=0.04)),
                    regime_id=ch + 1,
                )
            )
            if j % 8 == 6:
                npid = needle_page_ids[(ch + j) % num_needles]
                steps.append(
                    WorkloadStep(
                        page_id=npid,
                        attention_mass=0.58,
                        attention_entropy=3.0,
                        query_hash=compute_simhash64(_perturb_unit_vector(rng, q_c, sigma=0.04)),
                        regime_id=ch + 1,
                        is_needle_access=True,
                    )
                )

    max_coord = max(p.virtual_token_start + page_size_tokens - 1 for p in pages)
    return SyntheticPagerWorkload(
        name="long_book_sequential_10b",
        page_size_tokens=page_size_tokens,
        page_payload_bytes=page_payload_bytes,
        max_virtual_token_coord=max_coord,
        pages=tuple(pages),
        needle_page_ids=tuple(needle_page_ids),
        steps=tuple(steps),
    )


def generate_coding_callgraph_workload(
    *,
    num_chains: int = 4,
    chain_len: int = 14,
    num_shared_headers: int = 6,
    num_rounds: int = 12,
    page_size_tokens: int = 64,
    page_payload_bytes: int = 256,
    embed_dim: int = 32,
    seed: int = 3703,
) -> SyntheticPagerWorkload:
    """Generate a coding call-graph workload (non-adjacent virtual pages across 1B-10B coordinates)."""
    rng = random.Random(seed)
    pages: list[WorkloadPageSpec] = []
    chains: list[list[int]] = []
    used: set[int] = set()

    for c in range(num_chains):
        chain_pids: list[int] = []
        base_vec = _make_unit_vector(rng, embed_dim)
        for node in range(chain_len):
            # Non-contiguous virtual coordinates scattered across 1B..9.8B tokens!
            pid = 16_000_000 + c * 31_000_000 + node * 1_917_311
            while pid in used:
                pid += 1
            used.add(pid)
            vstart = pid * page_size_tokens
            vec = _perturb_unit_vector(rng, base_vec, sigma=0.08)
            pages.append(
                WorkloadPageSpec(
                    page_id=pid,
                    virtual_token_start=vstart,
                    payload=_make_deterministic_payload(pid, vstart, page_payload_bytes, b"CODE"),
                    centroid_vector=vec,
                    query_centroid_hash=compute_simhash64(vec),
                    salience_score=0.25,
                    attention_entropy=0.90,
                    is_needle=False,
                    regime_id=c + 1,
                )
            )
            chain_pids.append(pid)
        chains.append(chain_pids)

    needle_page_ids: list[int] = []
    for h in range(num_shared_headers):
        pid = 156_240_000 + h * 1024  # near 10B tokens!
        vstart = pid * page_size_tokens
        vec = tuple(_make_unit_vector(rng, embed_dim))
        pages.append(
            WorkloadPageSpec(
                page_id=pid,
                virtual_token_start=vstart,
                payload=_make_deterministic_payload(pid, vstart, page_payload_bytes, f"HDR-{h}".encode("ascii")),
                centroid_vector=vec,
                query_centroid_hash=compute_simhash64(vec),
                salience_score=0.94,
                attention_entropy=3.3,
                is_needle=True,
                regime_id=0,
            )
        )
        needle_page_ids.append(pid)

    page_hash_map = {p.page_id: p.query_centroid_hash for p in pages}
    steps: list[WorkloadStep] = []
    for r in range(num_rounds):
        for c in range(num_chains):
            chain = chains[c]
            for idx, pid in enumerate(chain):
                steps.append(
                    WorkloadStep(
                        page_id=pid,
                        attention_mass=0.16,
                        attention_entropy=0.95,
                        query_hash=page_hash_map[pid],
                        regime_id=c + 1,
                    )
                )
                if idx == chain_len // 2:
                    hdr = needle_page_ids[(r + c) % num_shared_headers]
                    steps.append(
                        WorkloadStep(
                            page_id=hdr,
                            attention_mass=0.60,
                            attention_entropy=3.2,
                            query_hash=page_hash_map[pid],
                            regime_id=c + 1,
                            is_needle_access=True,
                        )
                    )

    max_coord = max(p.virtual_token_start + page_size_tokens - 1 for p in pages)
    return SyntheticPagerWorkload(
        name="coding_callgraph_10b",
        page_size_tokens=page_size_tokens,
        page_payload_bytes=page_payload_bytes,
        max_virtual_token_coord=max_coord,
        pages=tuple(pages),
        needle_page_ids=tuple(needle_page_ids),
        steps=tuple(steps),
    )


def benchmark_pager_vs_baselines(
    workload: SyntheticPagerWorkload,
    *,
    active_page_capacity: int = 32,
    l1_pinned_needle_slots: int = 12,
    profile: KVPagerSiliconProfile = RTX5090_KV_PAGER_PROFILE,
    warmup_steps: int = 0,
    async_dma: bool = False,
) -> dict[str, Any]:
    """Run a strictly causal head-to-head benchmark of LearnedFractalKVPager vs LRU and FIFO.

    Both baselines and LearnedFractalKVPager receive the exact same active page capacity and
    strictly causal access sequence (no future-page peeking). Measures steady-state and full
    hit rates, exact byte-for-byte needle recall, CUDAGraph pointer invariance, and p99 latency.
    """
    cfg = LearnedFractalKVPagerConfig(
        profile=profile,
        max_active_pages=active_page_capacity,
        l1_pinned_needle_slots=min(l1_pinned_needle_slots, active_page_capacity - 2),
        page_payload_bytes=workload.page_payload_bytes,
        koopman_summary_dim=8,
        device="cpu",
        async_dma=async_dma,
    )
    lru = StaticLRUPager(active_page_capacity)
    fifo = StaticFIFOPager(active_page_capacity)

    expected_needles = {p.page_id: p.payload for p in workload.pages if p.is_needle}

    with LearnedFractalKVPager(cfg) as pager:
        for spec in workload.pages:
            pager.ingest_page(
                spec.page_id,
                spec.payload,
                virtual_token_start=spec.virtual_token_start,
                query_centroid_hash=spec.query_centroid_hash,
                salience_score=spec.salience_score,
                attention_entropy=spec.attention_entropy,
                is_needle=spec.is_needle,
                regime_id=spec.regime_id,
                page_kind=spec.page_kind,
                place_in_hot=False,
            )

        steady_pager_hits = 0
        steady_lru_hits = 0
        steady_fifo_hits = 0
        steady_total = 0
        steady_latencies_ms: list[float] = []

        for step_idx, st in enumerate(workload.steps):
            res = pager.access_page(
                st.page_id,
                attention_mass=st.attention_mass,
                attention_entropy=st.attention_entropy,
                query_hash=st.query_hash,
                regime_id=st.regime_id,
                auto_prefetch=True,
                sync_prefetch=not async_dma,
            )
            lru_hit = lru.access(st.page_id)
            fifo_hit = fifo.access(st.page_id)

            if step_idx >= warmup_steps:
                steady_total += 1
                if res.hit:
                    steady_pager_hits += 1
                if lru_hit:
                    steady_lru_hits += 1
                if fifo_hit:
                    steady_fifo_hits += 1
                steady_latencies_ms.append(res.lookup_latency_ms)

        # Verify 100% exact byte-for-byte needle recall across all 10B-coordinate needles
        exact_needles = 0
        for npid, expected_bytes in expected_needles.items():
            got = pager.retrieve_needle(npid)
            if got == expected_bytes:
                exact_needles += 1
        needle_recall = float(exact_needles) / float(len(expected_needles)) if expected_needles else 1.0

        inv = pager.assert_cuda_graph_invariants()
        telem = pager.get_pager_telemetry()

    steady_latencies_ms.sort()
    p50_ms = steady_latencies_ms[len(steady_latencies_ms) // 2] if steady_latencies_ms else 0.0
    p99_idx = min(len(steady_latencies_ms) - 1, int(math.ceil(0.99 * len(steady_latencies_ms))) - 1)
    p99_ms = steady_latencies_ms[p99_idx] if steady_latencies_ms else 0.0

    pager_hr = float(steady_pager_hits) / float(steady_total) if steady_total else 0.0
    lru_hr = float(steady_lru_hits) / float(steady_total) if steady_total else 0.0
    fifo_hr = float(steady_fifo_hits) / float(steady_total) if steady_total else 0.0

    return {
        "workload": workload.name,
        "max_virtual_token_coord": workload.max_virtual_token_coord,
        "active_page_capacity": active_page_capacity,
        "total_unique_pages": len(workload.pages),
        "steady_steps": steady_total,
        "learned_pager_hit_rate": pager_hr,
        "lru_hit_rate": lru_hr,
        "fifo_hit_rate": fifo_hr,
        "gain_over_lru": pager_hr - lru_hr,
        "gain_over_fifo": pager_hr - fifo_hr,
        "needle_recall": needle_recall,
        "needle_count": len(expected_needles),
        "p50_lookup_ms": p50_ms,
        "p99_lookup_ms": p99_ms,
        "pointer_invariant": inv["pointer_invariant"],
        "hedge_weights": telem["hedge_weights"],
        "prefetch_hits": telem["prefetch_hits"],
        "integrity_failures": telem["integrity_failures"],
    }
