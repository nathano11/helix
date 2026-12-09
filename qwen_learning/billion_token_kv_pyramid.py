"""Wave 11C: 1-Billion-Token 4-Level Fractal `Lambda_24-KV` + `p`-adic Ultrametric Pyramid & Parallel Corpus Indexer.

Extends the 3-level 100M-token Fractal `Lambda_24-KV` Pyramid (`fractal_kv_100m.py`) and exact zero-miss
`p`-adic Ultrametric Tree (`ultrametric_tree_attention.py`) to **1,000,000,000 tokens** on a single node
(DGX Spark GB10: 128 GB unified RAM + 4 TB NVMe) for Qwen4-35B-A3B (`10` full-attention layers x `2` KV
heads x `256` head_dim, `16` Q heads -> `8:1` GQA):

  4-Level Fractal Semantic Pyramid Architecture (`L3 -> L2 -> L1 -> L0`):
    - **Level `L3` (`4,096:1` Resident Global `p`-adic Ultrametric + `Lambda_24` Super-Centroids — `~0.42 GiB` RAM @ `1B` tokens):**
        * Every `4,096`-token super-block (`64` `L2` pages) is summarized via salience-weighted pooling into:
          (a) `32 B` 1-bit XNOR-POPCNT sign hash,
          (b) `Lambda_24-tANS` compressed super-centroid (`<= 0.35 b/elem` -> `~13.2 B`), and
          (c) `p`-adic Ultrametric Tree (`p = 4`) Cauchy-Schwarz ball radius + Tropical box metadata.
        * Total `L3` resident RAM across all `1,000,000,000` tokens: **`~0.42 GiB`** (100% RAM-resident!).
    - **Level `L2` (`64:1` Paged Semantic Index — `~1.58 GiB` warm LRU RAM @ `1B` tokens, full `1B` paged on NVMe):**
        * Bounded warm LRU RAM cache holds the hottest `120,000,000` tokens (`1.875M` `L2` blocks/stream).
        * Cold `L2` groups (`64` `L2` pages per `L3` super-block) live in a `4 KiB`-aligned NVMe page store
          and re-hydrate on demand via zero-seek `os.pread`.
    - **Level `L1` (`4:1` Warm `Lambda_24-KV` Micro-Block Index — `~0.84 GiB` warm LRU RAM @ `1B` tokens):**
        * Bounded warm LRU RAM cache holds the hottest `15,000,000` tokens (`3.75M` micro-blocks/stream).
        * Cold `L1` XNOR signs (`1,024 B`) are co-located inside every `12,288 B` (`3 x 4 KiB`) exact NVMe page.
    - **Level `L0` (`128K` Hot Exact `E8-KV` Window — `~0.25 GiB` RAM + Async `os.pread` NVMe Hydration):**
        * Active sinks + recent `131,072`-token hot window stay RAM-resident in exact `E8-KV` (`88 B/kv_head/tok`).
        * Evicted `64`-token exact `E8-KV` blocks hydrate on demand via concurrent `os.pread` + Flash-Decode.
    - **Total Resident RAM at `1,000,000,000` tokens:**
        `~0.42 GiB (L3) + ~1.58 GiB (L2) + ~0.84 GiB (L1) + ~0.25 GiB (L0) = ~3.08 GiB <= 3.5 GiB`
        (`~6,197x` vs `19,073.5 GiB` / `18.63 TiB` FP16 KV cache; `>= 5,450x` at the `3.5 GiB` gate!).
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Sequence

import torch

from .blackwell_kv_kernel import (
    fwht_torch,
    pack_k_e8_1p6bit,
    pack_sign_bits_u8,
    pack_v_e8_phi_shell,
    unpack_v_e8_phi_shell,
)
from .fractal_kv_100m import (
    AsyncNVMeKVPageStore,
    FractalKV100MConfig,
    _fast_pack_sign_bits_u8,
    _fast_unpack_k_e8_1p6bit,
    _salience_weighted_centroid,
    fractal_e8_paged_flash_decode,
    fractal_l2_xnor_score,
)
from .leech24_tans_codec import (
    PackedLeech24TANSWeight,
    compress_leech24_with_tans,
    decompress_leech24_with_tans,
)
from .ultrametric_tree_attention import (
    UltrametricPAdicTree,
    UltrametricTreeConfig,
)

VERSION = "helix-billion-token-kv-pyramid-v1"


# =============================================================================
# 1. Configuration & Honest 1-Billion-Token RAM / NVMe / Prefill Budget Model
# =============================================================================
@dataclass
class BillionTokenKVConfig:
    """Configuration for the 4-level 1B-token Fractal `Lambda_24-KV` + `p`-adic Ultrametric Pyramid."""

    num_q_heads: int = 16
    num_kv_heads: int = 2
    head_dim: int = 256
    full_attn_layers: int = 10
    target_context_tokens: int = 1_000_000_000

    # 4-Level Pyramid branching ratios: L3 = 4096:1 (64 x L2), L2 = 64:1, L1 = 4:1, L0 = 1:1 exact E8-KV
    l3_l2_ratio: int = 64
    l2_block_size: int = 64
    l1_block_size: int = 4
    l3_leech_tile_blocks: int = 64      # Compress L3 super-centroids in 64-block Lambda_24-tANS tiles
    l3_leech_target_bpw: float = 0.30   # <= 0.30 b/elem shell1_phi Lambda_24-tANS
    l3_padic_arity: int = 4             # p-adic ultrametric tree branching factor (p in {2, 4, 8})
    l3_padic_leaf_size: int = 8         # L3 super-centroids per ultrametric leaf ball

    # Bounded runtime warm caches (analytical 1B budgets: L2=120M, L1=15M, L0=128K)
    l2_warm_max_groups: int = 32        # Bounded in-memory L2 group LRU (each group = l3_l2_ratio L2 pages)
    l1_warm_max_blocks: int = 64        # Bounded in-memory L1 warm super-block LRU
    l0_hot_window_tokens: int = 256     # Bounded in-memory L0 hot exact E8-KV window
    n_sinks: int = 4

    # 4-Level retrieval fan-out budgets (L3 -> L2 -> L1 -> NVMe os.pread -> L0 E8-KV Flash-Decode)
    top_m_l3: int = 4
    top_m_l2: int = 6
    top_m_l1: int = 8
    top_b_distant: int = 24
    salience_beta: float = 4.0
    nvme_io_workers: int = 4

    def __post_init__(self) -> None:
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim < 24 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of 2 >= 32, got {self.head_dim}")
        if self.l2_block_size % self.l1_block_size != 0 or self.l2_block_size < 4:
            raise ValueError(
                f"l2_block_size ({self.l2_block_size}) must be a multiple of l1_block_size ({self.l1_block_size})"
            )
        if self.l3_l2_ratio < 2:
            raise ValueError(f"l3_l2_ratio must be >= 2, got {self.l3_l2_ratio}")
        if self.l3_padic_arity not in (2, 4, 8):
            raise ValueError(f"l3_padic_arity must be one of (2, 4, 8), got {self.l3_padic_arity}")

    @property
    def gqa_group(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def l3_block_size(self) -> int:
        return self.l3_l2_ratio * self.l2_block_size

    @property
    def l1_per_l2(self) -> int:
        return self.l2_block_size // self.l1_block_size

    @property
    def e8_k_bytes(self) -> int:
        return (self.head_dim + 4) // 5  # 52 B at D=256

    @property
    def e8_v_bytes(self) -> int:
        return self.head_dim // 8  # 32 B at D=256

    @property
    def e8_token_bytes_per_head(self) -> int:
        return self.e8_k_bytes + 2 + self.e8_v_bytes + 2  # 88 B at D=256

    @property
    def l1_sign_bytes_per_page(self) -> int:
        return self.num_kv_heads * self.l1_per_l2 * (self.head_dim // 8)

    @property
    def nvme_l0_page_bytes(self) -> int:
        # 11,264 B exact E8-KV + 1,024 B embedded L1 XNOR = 12,288 B = exact 3 x 4 KiB NVMe sectors!
        return self.num_kv_heads * self.l2_block_size * self.e8_token_bytes_per_head + self.l1_sign_bytes_per_page

    @property
    def nvme_l2_group_payload_bytes(self) -> int:
        # l2_signs (H_kv, l3_l2_ratio, D//8) uint8 + l2_centroids (H_kv, l3_l2_ratio, D) fp16
        signs_b = self.num_kv_heads * self.l3_l2_ratio * (self.head_dim // 8)
        cents_b = self.num_kv_heads * self.l3_l2_ratio * self.head_dim * 2
        return signs_b + cents_b

    @property
    def nvme_l2_group_page_bytes(self) -> int:
        # Strictly 4 KiB-aligned page size for zero-seek NVMe os.pread!
        raw = self.nvme_l2_group_payload_bytes
        return ((raw + 4095) // 4096) * 4096

    def to_l0_config(self) -> FractalKV100MConfig:
        """Build a matching `FractalKV100MConfig` for the shared `AsyncNVMeKVPageStore`."""
        return FractalKV100MConfig(
            num_q_heads=self.num_q_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            full_attn_layers=self.full_attn_layers,
            target_context_tokens=self.target_context_tokens,
            l2_block_size=self.l2_block_size,
            l1_block_size=self.l1_block_size,
            l1_warm_max_blocks=self.l1_warm_max_blocks,
            l0_hot_window_tokens=self.l0_hot_window_tokens,
            n_sinks=self.n_sinks,
            nvme_io_workers=self.nvme_io_workers,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_billion_token_budget(
    *,
    target_tokens: int = 1_000_000_000,
    full_attn_layers: int = 10,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    l3_block_size: int = 4096,
    l2_block_size: int = 64,
    l1_block_size: int = 4,
    l3_padic_arity: int = 4,
    l3_leech_bpw: float = 0.35,
    l2_warm_tokens: int = 120_000_000,
    l2_leech_bpw: float = 0.35,
    l1_warm_tokens: int = 15_000_000,
    l1_leech_bpw: float = 0.3125,
    l0_hot_tokens: int = 131_072,
    ram_gate_gib: float = 3.5,
    single_node_prefill_tok_per_s: float = 4_000.0,
    parallel_corpus_workers: int = 16,
    nvme_write_gb_per_s: float = 6.0,
    nvme_random_read_us: float = 85.0,
    top_m_l3: int = 4,
    top_m_l2: int = 6,
) -> dict[str, Any]:
    """Exact byte-level RAM, NVMe, and honest prefill-time budget estimator for 1,000,000,000 tokens.

    Accounts honestly for:
      - Resident RAM across all 4 pyramid levels (`L3` 4,096:1 + `L2` 64:1 warm LRU + `L1` 4:1 warm LRU + `L0` 128K hot)
      - Total NVMe storage (`L0+L1` exact 4 KiB-aligned pages + `L2` paged index)
      - Honest prefill compute wall-clock time on 1 node vs `parallel_corpus_workers` independent corpus shards
      - Honest NVMe write time and cold 4-level NVMe `os.pread` I/O latency
    """
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be > 0, got {target_tokens}")
    if l3_padic_arity < 2:
        raise ValueError(f"l3_padic_arity must be >= 2, got {l3_padic_arity}")
    if single_node_prefill_tok_per_s <= 0.0:
        raise ValueError("single_node_prefill_tok_per_s must be > 0")
    if parallel_corpus_workers < 1:
        raise ValueError("parallel_corpus_workers must be >= 1")
    if nvme_write_gb_per_s <= 0.0:
        raise ValueError("nvme_write_gb_per_s must be > 0")

    gib = float(1024 ** 3)
    tib = float(1024 ** 4)
    gb_dec = 1e9
    streams = int(full_attn_layers) * int(num_kv_heads)
    d = int(head_dim)
    n_tok = int(target_tokens)

    # --- Level L3 (4,096:1 Resident across ALL 1B tokens: p-adic Ultrametric + Lambda_24-tANS + XNOR) ---
    n_l3 = (n_tok + l3_block_size - 1) // l3_block_size
    # Exact internal tree node count for a balanced p-adic tree: sum_{k>=1} ceil(n_l3 / p^k)
    n_l3_internal = 0
    cur = n_l3
    while cur > 1:
        cur = (cur + l3_padic_arity - 1) // l3_padic_arity
        n_l3_internal += cur
    n_l3_tree_nodes = n_l3 + n_l3_internal

    # Per L3 tree node:
    #   - 32 B XNOR sign (D/8)
    #   - 13.2 B Lambda_24-tANS super-centroid (D * l3_leech_bpw / 8 + 2 B scale)
    #   - 6 B Cauchy-Schwarz ball bound metadata (4 B fp32 r_u + 2 B fp16 c_norm)
    #   - 13.2 B Lambda_24-tANS Tropical box half-width (D * l3_leech_bpw / 8 + 2 B scale)
    #   - 4 B compact child-range pointer (uint32)
    l3_xnor_b = d // 8
    l3_leech_b = (d * float(l3_leech_bpw)) / 8.0 + 2.0
    l3_ultrametric_b = 6.0 + l3_leech_b + 4.0
    l3_bytes_per_node = l3_xnor_b + l3_leech_b + l3_ultrametric_b

    l3_xnor_bytes = n_l3_tree_nodes * streams * l3_xnor_b
    l3_leech_bytes = int(round(n_l3_tree_nodes * streams * l3_leech_b))
    l3_ultrametric_bytes = int(round(n_l3_tree_nodes * streams * l3_ultrametric_b))
    l3_total_bytes = l3_xnor_bytes + l3_leech_bytes + l3_ultrametric_bytes

    # --- Level L2 (64:1 Paged on NVMe, bounded warm LRU cache in RAM) ---
    n_l2_total = (n_tok + l2_block_size - 1) // l2_block_size
    n_l2_warm = (min(n_tok, int(l2_warm_tokens)) + l2_block_size - 1) // l2_block_size
    l2_bytes_per_blk = (d // 8) + (d * float(l2_leech_bpw)) / 8.0 + 2.0  # 32 + 13.2 = 45.2 B
    l2_warm_ram_bytes = int(round(n_l2_warm * streams * l2_bytes_per_blk))
    l2_nvme_tans_bytes = int(round(n_l2_total * streams * l2_bytes_per_blk))
    # Uncompressed fp16 L2 group NVMe option (zero-decode latency on os.pread)
    l2_nvme_fp16_bytes = n_l2_total * streams * ((d // 8) + d * 2)

    # --- Level L1 (4:1 Bounded Warm LRU in RAM + embedded XNOR in NVMe exact pages) ---
    n_l1_warm = (min(n_tok, int(l1_warm_tokens)) + l1_block_size - 1) // l1_block_size
    l1_bytes_per_blk = (d * float(l1_leech_bpw)) / 8.0 + 2.0
    l1_warm_ram_bytes = int(round(n_l1_warm * streams * l1_bytes_per_blk))
    n_l1_total = (n_tok + l1_block_size - 1) // l1_block_size
    l1_nvme_bytes = n_l1_total * streams * (d // 8)

    # --- Level L0 (128K Hot Exact E8-KV Window in RAM + full exact E8-KV archive on NVMe) ---
    e8_k_b = (d + 4) // 5 + 2   # 54 B @ D=256
    e8_v_b = (d // 8) + 2       # 34 B @ D=256
    e8_kv_b = e8_k_b + e8_v_b   # 88 B @ D=256
    l0_kv_bytes = int(l0_hot_tokens) * streams * e8_kv_b
    l0_scratch_bytes = (4096 * e8_kv_b + int(l0_hot_tokens) * 10) * streams
    l0_ram_bytes = l0_kv_bytes + l0_scratch_bytes
    l0_nvme_bytes = n_tok * streams * e8_kv_b

    # Totals
    total_ram_bytes = l3_total_bytes + l2_warm_ram_bytes + l1_warm_ram_bytes + l0_ram_bytes
    total_nvme_tans_bytes = l0_nvme_bytes + l1_nvme_bytes + l2_nvme_tans_bytes
    total_nvme_fp16_l2_bytes = l0_nvme_bytes + l1_nvme_bytes + l2_nvme_fp16_bytes
    fp16_kv_bytes = n_tok * streams * 2 * d * 2

    l3_gib = l3_total_bytes / gib
    l2_gib = l2_warm_ram_bytes / gib
    l1_gib = l1_warm_ram_bytes / gib
    l0_gib = l0_ram_bytes / gib
    total_ram_gib = total_ram_bytes / gib

    # Honest prefill-time & NVMe throughput estimates
    single_node_prefill_sec = float(n_tok) / float(single_node_prefill_tok_per_s)
    parallel_prefill_sec = single_node_prefill_sec / float(parallel_corpus_workers)
    nvme_write_sec = float(total_nvme_tans_bytes) / (float(nvme_write_gb_per_s) * gb_dec)
    # Cold 4-level NVMe read: 1 parallel batch for L2 groups (top_m_l3) + 1 parallel batch for L0+L1 pages (top_m_l2)
    cold_nvme_io_ms = (2.0 * float(nvme_random_read_us)) / 1000.0 + (
        (float(top_m_l3) * 69_632.0 + float(top_m_l2) * 12_288.0) / (float(nvme_write_gb_per_s) * 1e6)
    )

    nvme_l0_page_bytes = num_kv_heads * (l2_block_size * e8_kv_b + (l2_block_size // l1_block_size) * (d // 8))
    l3_l2_ratio = max(1, l3_block_size // l2_block_size)
    nvme_l2_group_raw = num_kv_heads * l3_l2_ratio * ((d // 8) + d * 2)
    nvme_l2_group_aligned = ((nvme_l2_group_raw + 4095) // 4096) * 4096

    return {
        "version": VERSION,
        "target_tokens": n_tok,
        "full_attn_layers": int(full_attn_layers),
        "num_kv_heads": int(num_kv_heads),
        "head_dim": d,
        "l3_block_size": int(l3_block_size),
        "l2_block_size": int(l2_block_size),
        "l1_block_size": int(l1_block_size),
        "l3_blocks_per_stream": n_l3,
        "l3_tree_nodes_per_stream": n_l3_tree_nodes,
        "l2_blocks_per_stream": n_l2_total,
        "l3_xnor_gib": round(l3_xnor_bytes / gib, 4),
        "l3_leech24_tans_gib": round(l3_leech_bytes / gib, 4),
        "l3_ultrametric_gib": round(l3_ultrametric_bytes / gib, 4),
        "l3_total_ram_gib": round(l3_gib, 4),
        "l2_warm_ram_gib": round(l2_gib, 4),
        "l1_warm_ram_gib": round(l1_gib, 4),
        "l0_hot_e8_ram_gib": round(l0_gib, 4),
        "total_resident_ram_gib": round(total_ram_gib, 4),
        "ram_gate_gib": float(ram_gate_gib),
        "passes_ram_gate": bool(total_ram_gib <= float(ram_gate_gib)),
        "fp16_kv_gib": round(fp16_kv_bytes / gib, 2),
        "fp16_kv_tib": round(fp16_kv_bytes / tib, 2),
        "ram_compression_vs_fp16_x": round(fp16_kv_bytes / max(1.0, float(total_ram_bytes)), 1),
        "nvme_l0_e8_archive_gib": round(l0_nvme_bytes / gib, 2),
        "nvme_l1_xnor_archive_gib": round(l1_nvme_bytes / gib, 2),
        "nvme_l2_tans_archive_gib": round(l2_nvme_tans_bytes / gib, 2),
        "nvme_l2_fp16_archive_gib": round(l2_nvme_fp16_bytes / gib, 2),
        "nvme_total_gib": round(total_nvme_tans_bytes / gib, 2),
        "nvme_total_tib": round(total_nvme_tans_bytes / tib, 3),
        "nvme_total_with_fp16_l2_tib": round(total_nvme_fp16_l2_bytes / tib, 3),
        "fits_4tb_nvme": bool(total_nvme_fp16_l2_bytes <= 3.6 * tib),
        "nvme_l0_page_bytes_per_layer": nvme_l0_page_bytes,
        "nvme_l0_page_4k_aligned": bool((nvme_l0_page_bytes % 4096) == 0),
        "nvme_l2_group_page_bytes_per_layer": nvme_l2_group_aligned,
        "nvme_l2_group_4k_aligned": bool((nvme_l2_group_aligned % 4096) == 0),
        "single_node_prefill_tok_per_s": float(single_node_prefill_tok_per_s),
        "single_node_prefill_hours": round(single_node_prefill_sec / 3600.0, 2),
        "parallel_corpus_workers": int(parallel_corpus_workers),
        "parallel_corpus_prefill_hours": round(parallel_prefill_sec / 3600.0, 2),
        "nvme_write_gb_per_s": float(nvme_write_gb_per_s),
        "nvme_sequential_write_minutes": round(nvme_write_sec / 60.0, 2),
        "estimated_cold_4level_nvme_io_ms": round(cold_nvme_io_ms, 4),
        "prefill_bottleneck": "compute_bound_not_nvme_bound" if single_node_prefill_sec > nvme_write_sec else "nvme_bound",
    }


# =============================================================================
# 2. Fixed-Stride 4 KiB-Aligned Async NVMe `os.pread` Store for Paged Level L2
# =============================================================================
class AsyncNVMeL2PageStore:
    """Fixed-stride `4 KiB`-aligned NVMe archive storing paged `L2` (`64:1`) groups indexed by `L3` (`4,096:1`).

    Each `group_id` (= `l3_block_id`) stores `l3_l2_ratio` `L2` centroid vectors (`fp16`) and their
    `1`-bit XNOR sign hashes (`uint8`), padded to an exact multiple of `4,096 B` for zero-seek `os.pread`.
    """

    def __init__(self, cfg: BillionTokenKVConfig, path: str | Path | None = None) -> None:
        self.cfg = cfg
        self._owns_temp = path is None
        if path is None:
            fd_tmp, tmp_name = tempfile.mkstemp(prefix="helix_billion_l2_", suffix=".nvme.bin")
            os.close(fd_tmp)
            self.path = Path(tmp_name)
        else:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)

        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY  # type: ignore[attr-defined]
        self._fd: int | None = os.open(str(self.path), flags, 0o600)
        self._io_lock = threading.Lock()
        self._has_native_pread = hasattr(os, "pread")
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=max(1, int(cfg.nvme_io_workers)))
            if int(cfg.nvme_io_workers) > 1
            else None
        )

        self._signs_bytes = cfg.num_kv_heads * cfg.l3_l2_ratio * (cfg.head_dim // 8)
        self._cents_bytes = cfg.num_kv_heads * cfg.l3_l2_ratio * cfg.head_dim * 2
        self._payload_bytes = self._signs_bytes + self._cents_bytes
        self.page_bytes = cfg.nvme_l2_group_page_bytes
        self._pad_bytes = self.page_bytes - self._payload_bytes

        self.num_groups = 0
        self.pread_calls = 0
        self.bytes_read = 0
        self.bytes_written = 0

    def _pwrite_exact(self, offset: int, data: bytes) -> None:
        if self._fd is None:
            raise RuntimeError("AsyncNVMeL2PageStore is closed")
        if hasattr(os, "pwrite"):
            written = 0
            mv = memoryview(data)
            while written < len(data):
                n = os.pwrite(self._fd, mv[written:], offset + written)  # type: ignore[attr-defined]
                if n <= 0:
                    raise OSError("Short pwrite to L2 NVMe page store")
                written += n
        else:
            with self._io_lock:
                os.lseek(self._fd, offset, os.SEEK_SET)
                written = 0
                mv = memoryview(data)
                while written < len(data):
                    n = os.write(self._fd, mv[written:])
                    if n <= 0:
                        raise OSError("Short write to L2 NVMe page store")
                    written += n
        self.bytes_written += len(data)

    def _pread_exact(self, offset: int, size: int) -> bytes:
        if self._fd is None:
            raise RuntimeError("AsyncNVMeL2PageStore is closed")
        if self._has_native_pread:
            chunks: list[bytes] = []
            got = 0
            while got < size:
                buf = os.pread(self._fd, size - got, offset + got)  # type: ignore[attr-defined]
                if not buf:
                    raise EOFError(f"Unexpected EOF reading L2 NVMe group at offset {offset}")
                chunks.append(buf)
                got += len(buf)
            raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        else:
            with self._io_lock:
                os.lseek(self._fd, offset, os.SEEK_SET)
                chunks = []
                got = 0
                while got < size:
                    buf = os.read(self._fd, size - got)
                    if not buf:
                        raise EOFError(f"Unexpected EOF reading L2 NVMe group at offset {offset}")
                    chunks.append(buf)
                    got += len(buf)
                raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
        self.pread_calls += 1
        self.bytes_read += len(raw)
        return raw

    def write_group(
        self,
        group_id: int,
        l2_signs: torch.Tensor,      # (H_kv, l3_l2_ratio, D // 8) uint8
        l2_centroids: torch.Tensor,  # (H_kv, l3_l2_ratio, D) float32/fp16
    ) -> None:
        """Persist one `4 KiB`-aligned paged `L2` group (`l3_l2_ratio` `L2` pages) for `L3` block `group_id`."""
        payload = (
            l2_signs.detach().cpu().contiguous().numpy().tobytes()
            + l2_centroids.detach().cpu().to(torch.float16).contiguous().numpy().tobytes()
        )
        if len(payload) != self._payload_bytes:
            raise ValueError(f"L2 NVMe group payload {len(payload)} != expected {self._payload_bytes}")
        if self._pad_bytes > 0:
            payload += b"\x00" * self._pad_bytes
        self._pwrite_exact(int(group_id) * self.page_bytes, payload)
        if int(group_id) + 1 > self.num_groups:
            self.num_groups = int(group_id) + 1

    def _unpack_group_bytes(self, raw: bytes, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h_kv = self.cfg.num_kv_heads
        r = self.cfg.l3_l2_ratio
        d = self.cfg.head_dim
        buf = bytearray(raw)
        signs = torch.frombuffer(buf, dtype=torch.uint8, count=self._signs_bytes, offset=0).reshape(h_kv, r, d // 8)
        cents = torch.frombuffer(
            buf, dtype=torch.float16, count=self._cents_bytes // 2, offset=self._signs_bytes
        ).reshape(h_kv, r, d)
        if device.type != "cpu":
            signs, cents = signs.to(device), cents.to(device)
        return signs, cents

    def read_groups_async(
        self,
        group_ids: list[int],
        *,
        device: torch.device | str = "cpu",
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Hydrate one or more paged `L2` groups via concurrent zero-seek `os.pread`."""
        uniq = sorted({int(g) for g in group_ids if 0 <= int(g) < self.num_groups})
        if not uniq:
            return {}
        dev = torch.device(device)
        if self._executor is not None and len(uniq) >= 8:
            futs = {gid: self._executor.submit(self._pread_exact, gid * self.page_bytes, self.page_bytes) for gid in uniq}
            return {gid: self._unpack_group_bytes(fut.result(), dev) for gid, fut in futs.items()}
        return {gid: self._unpack_group_bytes(self._pread_exact(gid * self.page_bytes, self.page_bytes), dev) for gid in uniq}

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        if self._owns_temp and self.path.exists():
            try:
                self.path.unlink()
            except OSError:
                pass

    def __enter__(self) -> "AsyncNVMeL2PageStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# =============================================================================
# 3. 4-Level Billion-Token Fractal Pyramid (`L3 -> L2 -> L1 -> os.pread -> L0`)
# =============================================================================
class BillionTokenKVPyramid:
    """4-Level 1B-Token Fractal `Lambda_24-KV` + `p`-adic Ultrametric Pyramid (`L3 -> L2 -> L1 -> L0`)."""

    def __init__(
        self,
        cfg: BillionTokenKVConfig | None = None,
        *,
        nvme_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg or BillionTokenKVConfig()
        self.device = torch.device(device)

        l0_path: Path | None = None
        l2_path: Path | None = None
        if nvme_dir is not None:
            root = Path(nvme_dir)
            root.mkdir(parents=True, exist_ok=True)
            l0_path = root / "l0_e8_pages.nvme.bin"
            l2_path = root / "l2_paged_groups.nvme.bin"

        self.nvme_l0 = AsyncNVMeKVPageStore(self.cfg.to_l0_config(), path=l0_path)
        self.nvme_l2 = AsyncNVMeL2PageStore(self.cfg, path=l2_path)

        # Shared phi-Shell E8-256 Value codebook calibrated on first append
        self.v_codebook: torch.Tensor | None = None
        self.v_shell_radii: tuple[float, float, float] | None = None

        self.total_tokens = 0
        self.num_l2_blocks = 0
        self.num_l3_blocks = 0

        # --- Level L3: 4,096:1 Resident `p`-adic Ultrametric + `Lambda_24-tANS` Super-Centroids ---
        self._l3_signs_chunks: list[torch.Tensor] = []
        self._l3_signs_cat: torch.Tensor | None = None
        self._l3_leech_tiles: list[PackedLeech24TANSWeight] = []
        self._l3_tile_counts: list[int] = []
        self._l3_pending_centroids: list[torch.Tensor] = []
        self._l3_padic_trees: list[UltrametricPAdicTree] | None = None
        self._l3_tree_dirty = True
        self.l3_tans_tiles_compressed = 0

        # Open accumulator for current incomplete L3 group (< l3_l2_ratio L2 pages)
        self._open_l2_signs: list[torch.Tensor] = []
        self._open_l2_centroids: list[torch.Tensor] = []

        # --- Level L2: 64:1 Bounded Warm Group LRU (`l3_group_id -> (l2_signs_u8, l2_centroids_fp16)`) ---
        self._l2_warm_lru: OrderedDict[int, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self.l2_hits = 0
        self.l2_misses = 0

        # --- Level L1: 4:1 Bounded Warm Micro-Block LRU (`l2_page_id -> (c_l1_fp16 | None, l1_signs_u8)`) ---
        self._l1_warm_lru: OrderedDict[int, tuple[torch.Tensor | None, torch.Tensor]] = OrderedDict()
        self.l1_hits = 0
        self.l1_misses = 0

        # --- Level L0: Hot Exact E8-KV Window + Sinks ---
        self._sink_k_trits: torch.Tensor | None = None
        self._sink_k_scales: torch.Tensor | None = None
        self._sink_v_codes: torch.Tensor | None = None
        self._sink_v_scales: torch.Tensor | None = None
        self._sink_k_f32: torch.Tensor | None = None
        self._sink_v_f32: torch.Tensor | None = None
        self._sink_count = 0

        self._hot_k_trits: list[torch.Tensor] = []
        self._hot_k_scales: list[torch.Tensor] = []
        self._hot_v_codes: list[torch.Tensor] = []
        self._hot_v_scales: list[torch.Tensor] = []
        self._hot_k_f32: list[torch.Tensor] = []
        self._hot_v_f32: list[torch.Tensor] = []
        self._hot_tok_ids: list[int] = []

        # Accumulator for currently open (< 64-token) L2/L0 page
        self._open_k_rot: list[torch.Tensor] = []
        self._open_k_trits: list[torch.Tensor] = []
        self._open_k_scales: list[torch.Tensor] = []
        self._open_v_codes: list[torch.Tensor] = []
        self._open_v_scales: list[torch.Tensor] = []
        self._open_len = 0

        self.nvme_l2_groups_paged_in = 0
        self.nvme_l0_pages_paged_in = 0

    def _put_l2_warm(self, group_id: int, l2_signs: torch.Tensor, l2_centroids: torch.Tensor) -> None:
        if self.cfg.l2_warm_max_groups <= 0:
            return
        self._l2_warm_lru[int(group_id)] = (
            l2_signs.detach().to(self.device).contiguous(),
            l2_centroids.detach().to(device=self.device, dtype=torch.float16).contiguous(),
        )
        self._l2_warm_lru.move_to_end(int(group_id))
        while len(self._l2_warm_lru) > self.cfg.l2_warm_max_groups:
            self._l2_warm_lru.popitem(last=False)

    def _put_l1_warm(self, page_id: int, c_l1: torch.Tensor | None, l1_signs: torch.Tensor) -> None:
        if self.cfg.l1_warm_max_blocks <= 0:
            return
        c_store = c_l1.detach().to(device=self.device, dtype=torch.float16).contiguous() if c_l1 is not None else None
        self._l1_warm_lru[int(page_id)] = (c_store, l1_signs.detach().to(self.device).contiguous())
        self._l1_warm_lru.move_to_end(int(page_id))
        while len(self._l1_warm_lru) > self.cfg.l1_warm_max_blocks:
            self._l1_warm_lru.popitem(last=False)

    def _flush_l3_leech_tile(self) -> None:
        """Compress pending L3 super-centroids into a genuine `Lambda_24-tANS` tile."""
        if not self._l3_pending_centroids:
            return
        n_b = len(self._l3_pending_centroids)
        mat = torch.stack(self._l3_pending_centroids, dim=1)  # (H_kv, n_b, D)
        mat_2d = mat.reshape(self.cfg.num_kv_heads * n_b, self.cfg.head_dim).to("cpu", dtype=torch.float32)
        pkg = compress_leech24_with_tans(
            mat_2d,
            mode="shell1_phi",
            target_bpw=self.cfg.l3_leech_target_bpw,
            use_so24_alignment=False,
            use_hadamard=False,
        )
        self._l3_leech_tiles.append(pkg)
        self._l3_tile_counts.append(n_b)
        self._l3_pending_centroids.clear()
        self.l3_tans_tiles_compressed += 1
        self._l3_tree_dirty = True

    def _commit_full_l3_group(self, l2_signs_grp: torch.Tensor, l2_cents_grp: torch.Tensor) -> None:
        """Persist one `4 KiB`-aligned paged `L2` group to NVMe and emit its `L3` (`4,096:1`) super-centroid."""
        group_id = self.num_l3_blocks
        self.nvme_l2.write_group(group_id, l2_signs_grp, l2_cents_grp)
        self._put_l2_warm(group_id, l2_signs_grp, l2_cents_grp)

        # Salience-weighted L3 super-centroid preserves high-salience needles across all 64 L2 pages!
        c_l3 = _salience_weighted_centroid(l2_cents_grp, beta=self.cfg.salience_beta)  # (H_kv, D)
        l3_sign = pack_sign_bits_u8(c_l3.unsqueeze(1))  # (H_kv, 1, D // 8)
        self._l3_signs_chunks.append(l3_sign)
        self._l3_signs_cat = None
        self._l3_pending_centroids.append(c_l3.detach())
        if len(self._l3_pending_centroids) >= self.cfg.l3_leech_tile_blocks:
            self._flush_l3_leech_tile()

        self.num_l3_blocks += 1
        self._l3_tree_dirty = True

    def _commit_full_l2_page_precomputed(
        self,
        k_trits: torch.Tensor,
        k_scales: torch.Tensor,
        v_codes: torch.Tensor,
        v_scales: torch.Tensor,
        c_l1: torch.Tensor,
        l1_signs: torch.Tensor,
        c_l2: torch.Tensor,
        l2_sign: torch.Tensor,
    ) -> None:
        """Persist one exact `64`-token `E8-KV` + `L1` page and accumulate into `L2` -> `L3`."""
        page_id = self.num_l2_blocks
        self.nvme_l0.write_page(page_id, k_trits, k_scales, v_codes, v_scales, l1_signs)
        self._put_l1_warm(page_id, c_l1, l1_signs)

        self._open_l2_signs.append(l2_sign.detach().to(self.device))
        self._open_l2_centroids.append(c_l2.detach().to(device=self.device, dtype=torch.float32))
        self.num_l2_blocks += 1

        if len(self._open_l2_centroids) == self.cfg.l3_l2_ratio:
            l2_signs_grp = torch.cat(self._open_l2_signs, dim=1).contiguous()
            l2_cents_grp = torch.stack(self._open_l2_centroids, dim=1).contiguous()
            self._open_l2_signs.clear()
            self._open_l2_centroids.clear()
            self._commit_full_l3_group(l2_signs_grp, l2_cents_grp)

    def _commit_full_l2_page(
        self,
        k_rot_blk: torch.Tensor,
        k_trits: torch.Tensor,
        k_scales: torch.Tensor,
        v_codes: torch.Tensor,
        v_scales: torch.Tensor,
    ) -> None:
        l1_per = self.cfg.l1_per_l2
        k_sub = k_rot_blk.view(self.cfg.num_kv_heads, l1_per, self.cfg.l1_block_size, self.cfg.head_dim)
        c_l1 = _salience_weighted_centroid(k_sub, beta=self.cfg.salience_beta)
        l1_signs = pack_sign_bits_u8(c_l1)
        c_l2 = _salience_weighted_centroid(k_rot_blk, beta=self.cfg.salience_beta)
        l2_sign = pack_sign_bits_u8(c_l2.unsqueeze(1))
        self._commit_full_l2_page_precomputed(k_trits, k_scales, v_codes, v_scales, c_l1, l1_signs, c_l2, l2_sign)

    def _rebuild_l3_padic_trees(self) -> None:
        """Build per-KV-head `p`-adic Ultrametric Trees over all `Lambda_24-tANS` `L3` super-centroids."""
        if self.num_l3_blocks == 0:
            self._l3_padic_trees = None
            self._l3_tree_dirty = False
            return

        parts: list[torch.Tensor] = []
        for pkg, n_b in zip(self._l3_leech_tiles, self._l3_tile_counts):
            deq = decompress_leech24_with_tans(pkg).reshape(self.cfg.num_kv_heads, n_b, self.cfg.head_dim).to(self.device)
            parts.append(deq)
        if self._l3_pending_centroids:
            parts.append(torch.stack(self._l3_pending_centroids, dim=1).to(self.device))

        all_l3 = torch.cat(parts, dim=1).contiguous()  # (H_kv, N_L3, D) already in Hadamard space!
        tree_cfg = UltrametricTreeConfig(
            p_arity=self.cfg.l3_padic_arity,
            leaf_size=min(self.cfg.l3_padic_leaf_size, max(1, self.num_l3_blocks)),
            layout="semantic_padic",
            use_hadamard=False,  # L3 super-centroids are already in exact Hadamard space!
            use_dual_bound=True,
            allow_isotropic_fallback=True,
        )
        self._l3_padic_trees = [
            UltrametricPAdicTree(all_l3[kv_i], cfg=tree_cfg) for kv_i in range(self.cfg.num_kv_heads)
        ]
        self._l3_tree_dirty = False

    def evict_all_warm_caches(self) -> None:
        """Clear BOTH warm `L2` and warm `L1` caches (forces 100% cold 4-level NVMe `os.pread` hydration!)."""
        self._l2_warm_lru.clear()
        self._l1_warm_lru.clear()

    def evict_l2_warm_cache(self) -> None:
        """Clear warm `L2` group cache."""
        self._l2_warm_lru.clear()

    def evict_l1_warm_cache(self) -> None:
        """Clear warm `L1` micro-block cache."""
        self._l1_warm_lru.clear()

    def flush(self) -> None:
        """Flush pending `L3` super-centroids into `Lambda_24-tANS` tiles and build `p`-adic Ultrametric Trees."""
        self._flush_l3_leech_tile()
        self._rebuild_l3_padic_trees()

    def _update_sinks_and_hot_window(
        self,
        k_trits: torch.Tensor,
        k_scales: torch.Tensor,
        v_codes: torch.Tensor,
        v_scales: torch.Tensor,
        start_id: int,
    ) -> None:
        assert self.v_codebook is not None
        n_new = int(k_trits.shape[1])
        d = self.cfg.head_dim

        # Pin first `n_sinks` attention sinks in RAM
        if self._sink_count < self.cfg.n_sinks:
            take = min(self.cfg.n_sinks - self._sink_count, n_new)
            sk_f = _fast_unpack_k_e8_1p6bit(k_trits[:, :take], k_scales[:, :take], d)
            sv_f = unpack_v_e8_phi_shell(v_codes[:, :take], v_scales[:, :take], self.v_codebook)
            if self._sink_k_trits is None:
                self._sink_k_trits = k_trits[:, :take].clone()
                self._sink_k_scales = k_scales[:, :take].clone()
                self._sink_v_codes = v_codes[:, :take].clone()
                self._sink_v_scales = v_scales[:, :take].clone()
                self._sink_k_f32 = sk_f
                self._sink_v_f32 = sv_f
            else:
                assert self._sink_k_scales is not None and self._sink_v_codes is not None and self._sink_v_scales is not None
                assert self._sink_k_f32 is not None and self._sink_v_f32 is not None
                self._sink_k_trits = torch.cat([self._sink_k_trits, k_trits[:, :take]], dim=1)
                self._sink_k_scales = torch.cat([self._sink_k_scales, k_scales[:, :take]], dim=1)
                self._sink_v_codes = torch.cat([self._sink_v_codes, v_codes[:, :take]], dim=1)
                self._sink_v_scales = torch.cat([self._sink_v_scales, v_scales[:, :take]], dim=1)
                self._sink_k_f32 = torch.cat([self._sink_k_f32, sk_f], dim=1)
                self._sink_v_f32 = torch.cat([self._sink_v_f32, sv_f], dim=1)
            self._sink_count += take

        # Maintain bounded L0 hot E8-KV window
        keep = self.cfg.l0_hot_window_tokens
        if n_new >= keep:
            hk_t = k_trits[:, -keep:].contiguous()
            hk_s = k_scales[:, -keep:].contiguous()
            hv_c = v_codes[:, -keep:].contiguous()
            hv_s = v_scales[:, -keep:].contiguous()
            self._hot_k_trits = [hk_t]
            self._hot_k_scales = [hk_s]
            self._hot_v_codes = [hv_c]
            self._hot_v_scales = [hv_s]
            self._hot_k_f32 = [_fast_unpack_k_e8_1p6bit(hk_t, hk_s, d)]
            self._hot_v_f32 = [unpack_v_e8_phi_shell(hv_c, hv_s, self.v_codebook)]
            self._hot_tok_ids = list(range(start_id + n_new - keep, start_id + n_new))
        else:
            self._hot_k_trits.append(k_trits)
            self._hot_k_scales.append(k_scales)
            self._hot_v_codes.append(v_codes)
            self._hot_v_scales.append(v_scales)
            self._hot_k_f32.append(_fast_unpack_k_e8_1p6bit(k_trits, k_scales, d))
            self._hot_v_f32.append(unpack_v_e8_phi_shell(v_codes, v_scales, self.v_codebook))
            self._hot_tok_ids.extend(range(start_id, start_id + n_new))
            if len(self._hot_tok_ids) > keep:
                self._hot_k_trits = [torch.cat(self._hot_k_trits, dim=1)[:, -keep:].contiguous()]
                self._hot_k_scales = [torch.cat(self._hot_k_scales, dim=1)[:, -keep:].contiguous()]
                self._hot_v_codes = [torch.cat(self._hot_v_codes, dim=1)[:, -keep:].contiguous()]
                self._hot_v_scales = [torch.cat(self._hot_v_scales, dim=1)[:, -keep:].contiguous()]
                self._hot_k_f32 = [torch.cat(self._hot_k_f32, dim=1)[:, -keep:].contiguous()]
                self._hot_v_f32 = [torch.cat(self._hot_v_f32, dim=1)[:, -keep:].contiguous()]
                self._hot_tok_ids = self._hot_tok_ids[-keep:]

    @torch.no_grad()
    def append_tokens(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Ingest `(H_kv, T, D)` raw K/V tensors into the 4-level Billion-Token Fractal Pyramid."""
        if k.ndim != 3 or v.ndim != 3 or k.shape != v.shape:
            raise ValueError(f"Expected K, V of identical shape (H_kv, T, D), got {tuple(k.shape)} vs {tuple(v.shape)}")
        h_kv, n_new, d = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
        if h_kv != self.cfg.num_kv_heads or d != self.cfg.head_dim:
            raise ValueError(f"Expected (H_kv={self.cfg.num_kv_heads}, T, D={self.cfg.head_dim}), got {tuple(k.shape)}")
        if n_new == 0:
            return

        k_rot = fwht_torch(k.to(device=self.device, dtype=torch.float32))
        v_rot = fwht_torch(v.to(device=self.device, dtype=torch.float32))

        k_trits, k_scales = pack_k_e8_1p6bit(k_rot)
        v_codes, v_scales, cb, radii = pack_v_e8_phi_shell(
            v_rot,
            codebook=self.v_codebook,
            orbit_mode="auto",
            shell_radii=self.v_shell_radii,
        )
        if self.v_codebook is None:
            self.v_codebook = cb.to(self.device)
            self.v_shell_radii = radii

        start_id = self.total_tokens
        self.total_tokens += n_new
        self._update_sinks_and_hot_window(k_trits, k_scales, v_codes, v_scales, start_id)

        blk = self.cfg.l2_block_size
        pos = 0
        if self._open_len > 0:
            need = blk - self._open_len
            take = min(need, n_new)
            self._open_k_rot.append(k_rot[:, :take])
            self._open_k_trits.append(k_trits[:, :take])
            self._open_k_scales.append(k_scales[:, :take])
            self._open_v_codes.append(v_codes[:, :take])
            self._open_v_scales.append(v_scales[:, :take])
            self._open_len += take
            pos += take
            if self._open_len == blk:
                self._commit_full_l2_page(
                    torch.cat(self._open_k_rot, dim=1),
                    torch.cat(self._open_k_trits, dim=1),
                    torch.cat(self._open_k_scales, dim=1),
                    torch.cat(self._open_v_codes, dim=1),
                    torch.cat(self._open_v_scales, dim=1),
                )
                self._open_k_rot.clear()
                self._open_k_trits.clear()
                self._open_k_scales.clear()
                self._open_v_codes.clear()
                self._open_v_scales.clear()
                self._open_len = 0

        while pos + blk <= n_new:
            self._commit_full_l2_page(
                k_rot[:, pos : pos + blk],
                k_trits[:, pos : pos + blk],
                k_scales[:, pos : pos + blk],
                v_codes[:, pos : pos + blk],
                v_scales[:, pos : pos + blk],
            )
            pos += blk

        if pos < n_new:
            self._open_k_rot.append(k_rot[:, pos:])
            self._open_k_trits.append(k_trits[:, pos:])
            self._open_k_scales.append(k_scales[:, pos:])
            self._open_v_codes.append(v_codes[:, pos:])
            self._open_v_scales.append(v_scales[:, pos:])
            self._open_len = n_new - pos

    @torch.no_grad()
    def _append_preencoded_shard(self, shard: dict[str, Any]) -> None:
        """Fast deterministic commit of a worker-preencoded corpus shard (used by `ParallelCorpusKVIndexer`)."""
        k_trits = shard["k_trits"].to(self.device)
        k_scales = shard["k_scales"].to(self.device)
        v_codes = shard["v_codes"].to(self.device)
        v_scales = shard["v_scales"].to(self.device)
        k_rot = shard["k_rot"].to(self.device)
        n_new = int(k_trits.shape[1])
        if n_new == 0:
            return

        start_id = self.total_tokens
        self.total_tokens += n_new
        self._update_sinks_and_hot_window(k_trits, k_scales, v_codes, v_scales, start_id)

        blk = self.cfg.l2_block_size
        if self._open_len == 0 and shard.get("aligned_pages") is not None:
            for pg in shard["aligned_pages"]:
                self._commit_full_l2_page_precomputed(
                    pg["k_trits"].to(self.device),
                    pg["k_scales"].to(self.device),
                    pg["v_codes"].to(self.device),
                    pg["v_scales"].to(self.device),
                    pg["c_l1"].to(self.device),
                    pg["l1_signs"].to(self.device),
                    pg["c_l2"].to(self.device),
                    pg["l2_sign"].to(self.device),
                )
            rem_start = len(shard["aligned_pages"]) * blk
            if rem_start < n_new:
                self._open_k_rot.append(k_rot[:, rem_start:])
                self._open_k_trits.append(k_trits[:, rem_start:])
                self._open_k_scales.append(k_scales[:, rem_start:])
                self._open_v_codes.append(v_codes[:, rem_start:])
                self._open_v_scales.append(v_scales[:, rem_start:])
                self._open_len = n_new - rem_start
            return

        # Unaligned boundary fallback (commits seamlessly across shard boundaries)
        pos = 0
        if self._open_len > 0:
            need = blk - self._open_len
            take = min(need, n_new)
            self._open_k_rot.append(k_rot[:, :take])
            self._open_k_trits.append(k_trits[:, :take])
            self._open_k_scales.append(k_scales[:, :take])
            self._open_v_codes.append(v_codes[:, :take])
            self._open_v_scales.append(v_scales[:, :take])
            self._open_len += take
            pos += take
            if self._open_len == blk:
                self._commit_full_l2_page(
                    torch.cat(self._open_k_rot, dim=1),
                    torch.cat(self._open_k_trits, dim=1),
                    torch.cat(self._open_k_scales, dim=1),
                    torch.cat(self._open_v_codes, dim=1),
                    torch.cat(self._open_v_scales, dim=1),
                )
                self._open_k_rot.clear()
                self._open_k_trits.clear()
                self._open_k_scales.clear()
                self._open_v_codes.clear()
                self._open_v_scales.clear()
                self._open_len = 0
        while pos + blk <= n_new:
            self._commit_full_l2_page(
                k_rot[:, pos : pos + blk],
                k_trits[:, pos : pos + blk],
                k_scales[:, pos : pos + blk],
                v_codes[:, pos : pos + blk],
                v_scales[:, pos : pos + blk],
            )
            pos += blk
        if pos < n_new:
            self._open_k_rot.append(k_rot[:, pos:])
            self._open_k_trits.append(k_trits[:, pos:])
            self._open_k_scales.append(k_scales[:, pos:])
            self._open_v_codes.append(v_codes[:, pos:])
            self._open_v_scales.append(v_scales[:, pos:])
            self._open_len = n_new - pos

    def _hydrate_l2_groups(self, group_ids: list[int]) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], list[int], float]:
        """Fetch paged `L2` groups from bounded warm LRU or cold NVMe `os.pread`."""
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        missing: list[int] = []
        for gid in group_ids:
            entry = self._l2_warm_lru.get(gid)
            if entry is not None:
                self.l2_hits += 1
                self._l2_warm_lru.move_to_end(gid)
                out[gid] = entry
            else:
                self.l2_misses += 1
                missing.append(gid)

        t_io_ms = 0.0
        paged_in_gids: list[int] = []
        if missing:
            t0 = time.perf_counter()
            loaded = self.nvme_l2.read_groups_async(missing, device=self.device)
            t_io_ms = (time.perf_counter() - t0) * 1000.0
            for gid, (s_g, c_g) in loaded.items():
                self._put_l2_warm(gid, s_g, c_g)
                out[gid] = (s_g, c_g)
                paged_in_gids.append(gid)
            self.nvme_l2_groups_paged_in += len(paged_in_gids)
        return out, sorted(paged_in_gids), t_io_ms

    @torch.no_grad()
    def retrieve_and_attend(
        self,
        q: torch.Tensor,          # (H_q, D) or (H_q, 1, D)
        *,
        top_m_l3: int | None = None,
        top_m_l2: int | None = None,
        top_m_l1: int | None = None,
        top_b_distant: int | None = None,
        force_torch: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Execute 4-level `L3 (4096:1 p-adic) -> L2 (64:1 paged) -> L1 (4:1) -> NVMe os.pread -> L0 E8-KV` retrieval."""
        t0 = time.perf_counter()
        squeeze_3d = q.ndim == 3
        q_2d = q.squeeze(1) if squeeze_3d else q
        if q_2d.ndim != 2 or int(q_2d.shape[0]) != self.cfg.num_q_heads or int(q_2d.shape[1]) != self.cfg.head_dim:
            raise ValueError(f"Expected q of shape ({self.cfg.num_q_heads}, {self.cfg.head_dim}), got {tuple(q.shape)}")
        if self.total_tokens == 0 or self.v_codebook is None:
            raise RuntimeError("BillionTokenKVPyramid is empty; call append_tokens() first")

        if self._l3_tree_dirty and self.num_l3_blocks > 0:
            self._rebuild_l3_padic_trees()

        h_q, d = int(q_2d.shape[0]), int(q_2d.shape[1])
        h_kv = self.cfg.num_kv_heads
        gqa = self.cfg.gqa_group
        dev = self.device
        inv_sqrt_d = 1.0 / math.sqrt(float(d))

        q_rot = fwht_torch(q_2d.to(device=dev, dtype=torch.float32))
        q_signs = _fast_pack_sign_bits_u8(q_rot)
        q_grp = q_rot.view(h_kv, gqa, d)

        hot_kt = torch.cat(self._hot_k_trits, dim=1) if len(self._hot_k_trits) > 1 else self._hot_k_trits[0]
        hot_ks = torch.cat(self._hot_k_scales, dim=1) if len(self._hot_k_scales) > 1 else self._hot_k_scales[0]
        hot_vc = torch.cat(self._hot_v_codes, dim=1) if len(self._hot_v_codes) > 1 else self._hot_v_codes[0]
        hot_vs = torch.cat(self._hot_v_scales, dim=1) if len(self._hot_v_scales) > 1 else self._hot_v_scales[0]
        hot_kf = torch.cat(self._hot_k_f32, dim=1) if len(self._hot_k_f32) > 1 else self._hot_k_f32[0]
        hot_vf = torch.cat(self._hot_v_f32, dim=1) if len(self._hot_v_f32) > 1 else self._hot_v_f32[0]
        hot_start_id = self._hot_tok_ids[0]
        n_sinks_excl = min(self._sink_count, hot_start_id) if hot_start_id > 0 else 0

        archived_l2_pages = hot_start_id // self.cfg.l2_block_size
        r_l3 = self.cfg.l3_l2_ratio
        archived_l3_groups = min(self.num_l3_blocks, (archived_l2_pages + r_l3 - 1) // r_l3)

        k_l3_use = min(archived_l3_groups, int(top_m_l3 or self.cfg.top_m_l3))
        k_l2_use = min(archived_l2_pages, int(top_m_l2 or self.cfg.top_m_l2))
        k_l1_use = int(top_m_l1 or self.cfg.top_m_l1)
        b_dist = int(top_b_distant or self.cfg.top_b_distant)

        t_l3_ms = 0.0
        t_l2_nvme_ms = 0.0
        t_l0_nvme_ms = 0.0
        l3_selected_per_head: list[list[int]] = [[] for _ in range(h_q)]
        l3_leaves_touched_fracs: list[float] = []
        l2_groups_paged_in: list[int] = []
        l2_selected_pages_per_head: list[list[int]] = [[] for _ in range(h_q)]
        paged_l0_page_ids: list[int] = []
        selected_distant_global_ids: list[list[int]] = [[] for _ in range(h_q)]

        dist_kt_u: torch.Tensor | None = None
        dist_ks_u: torch.Tensor | None = None
        dist_vc_u: torch.Tensor | None = None
        dist_vs_u: torch.Tensor | None = None
        dist_kf_u: torch.Tensor | None = None
        dist_vf_u: torch.Tensor | None = None
        sel_dist_local = torch.empty((h_q, 0), dtype=torch.long, device=dev)

        if archived_l2_pages > 0 and k_l2_use > 0 and b_dist > 0:
            # --- Stage 1: Level L3 (4,096:1 Resident `p`-adic Ultrametric + `Lambda_24-tANS` Super-Centroids) ---
            t_l3_0 = time.perf_counter()
            uniq_l3_set: set[int] = set()
            if archived_l3_groups > 0 and k_l3_use > 0 and self._l3_padic_trees is not None:
                for kv_i in range(h_kv):
                    tree = self._l3_padic_trees[kv_i]
                    for g_i in range(gqa):
                        hi = kv_i * gqa + g_i
                        top_g, _, meta = tree.exact_topk(q_rot[hi], k=min(k_l3_use, tree.num_keys))
                        g_list = [int(g) for g in top_g.tolist() if int(g) < archived_l3_groups]
                        l3_selected_per_head[hi] = g_list
                        uniq_l3_set.update(g_list)
                        l3_leaves_touched_fracs.append(float(meta["leaves_touched_fraction"]))
            t_l3_ms = (time.perf_counter() - t_l3_0) * 1000.0

            # --- Stage 2: Level L2 (64:1 Paged Group Hydration via Warm LRU or NVMe `os.pread`) ---
            cand_l2_cents_list: list[torch.Tensor] = []
            cand_l2_page_ids: list[int] = []
            if uniq_l3_set:
                uniq_l3_sorted = sorted(uniq_l3_set)
                hydrated_l2, l2_groups_paged_in, t_l2_nvme_ms = self._hydrate_l2_groups(uniq_l3_sorted)
                for gid in uniq_l3_sorted:
                    if gid not in hydrated_l2:
                        continue
                    _, c_g_fp16 = hydrated_l2[gid]
                    base_pid = gid * r_l3
                    valid_n = min(r_l3, archived_l2_pages - base_pid)
                    if valid_n > 0:
                        cand_l2_cents_list.append(c_g_fp16[:, :valid_n, :].to(torch.float32))
                        cand_l2_page_ids.extend(range(base_pid, base_pid + valid_n))

            # Include any open (< r_l3) archived L2 pages not yet sealed into a full L3 group
            open_base_pid = self.num_l3_blocks * r_l3
            if open_base_pid < archived_l2_pages and self._open_l2_centroids:
                n_open_arch = min(len(self._open_l2_centroids), archived_l2_pages - open_base_pid)
                if n_open_arch > 0:
                    cand_l2_cents_list.append(torch.stack(self._open_l2_centroids[:n_open_arch], dim=1))
                    cand_l2_page_ids.extend(range(open_base_pid, open_base_pid + n_open_arch))

            if cand_l2_cents_list:
                l2_cent_slab = torch.cat(cand_l2_cents_list, dim=1)  # (H_kv, M_L2, D)
                n_l2_cand = int(l2_cent_slab.shape[1])
                l2_dots = torch.bmm(q_grp, l2_cent_slab.transpose(1, 2)).reshape(h_q, n_l2_cand) * inv_sqrt_d
                eff_k_l2 = min(n_l2_cand, k_l2_use)
                _, top_l2_pos = torch.topk(l2_dots, k=eff_k_l2, dim=-1, largest=True, sorted=False)
                cand_pid_t = torch.tensor(cand_l2_page_ids, dtype=torch.long, device=dev)
                top_l2_pages = cand_pid_t[top_l2_pos]  # (H_q, eff_k_l2)
                l2_selected_pages_per_head = top_l2_pages.tolist()

                # --- Stage 3: Async NVMe `os.pread` Exact 4 KiB-Aligned 64-Token `E8-KV` + `L1` (4:1) Refine ---
                uniq_l2_pages = sorted(set(top_l2_pages.reshape(-1).tolist()))
                t_io0 = time.perf_counter()
                nvme_pages = self.nvme_l0.read_pages_async(uniq_l2_pages, device=dev)
                t_l0_nvme_ms = (time.perf_counter() - t_io0) * 1000.0
                paged_l0_page_ids = sorted(nvme_pages.keys())
                self.nvme_l0_pages_paged_in += len(paged_l0_page_ids)

                if paged_l0_page_ids:
                    l1_blk = self.cfg.l1_block_size
                    l2_blk = self.cfg.l2_block_size
                    all_warm_fp16 = True
                    l1_fp16_slabs: list[torch.Tensor] = []
                    l1_sign_slabs: list[torch.Tensor] = []
                    p_kt_list: list[torch.Tensor] = []
                    p_ks_list: list[torch.Tensor] = []
                    p_vc_list: list[torch.Tensor] = []
                    p_vs_list: list[torch.Tensor] = []

                    for pid in paged_l0_page_ids:
                        kt_p, ks_p, vc_p, vs_p, l1s_p = nvme_pages[pid]
                        p_kt_list.append(kt_p)
                        p_ks_list.append(ks_p)
                        p_vc_list.append(vc_p)
                        p_vs_list.append(vs_p)
                        l1_sign_slabs.append(l1s_p)

                        warm_entry = self._l1_warm_lru.get(pid)
                        if warm_entry is not None and warm_entry[0] is not None:
                            self.l1_hits += 1
                            self._l1_warm_lru.move_to_end(pid)
                            l1_fp16_slabs.append(warm_entry[0].to(device=dev, dtype=torch.float32))
                        else:
                            self.l1_misses += 1
                            all_warm_fp16 = False
                            self._put_l1_warm(pid, None, l1s_p)

                    if all_warm_fp16 and l1_fp16_slabs:
                        l1_cat = torch.cat(l1_fp16_slabs, dim=1)
                        n_l1_avail = int(l1_cat.shape[1])
                        l1_scores = torch.bmm(q_grp, l1_cat.transpose(1, 2)).reshape(h_q, n_l1_avail) * inv_sqrt_d
                    else:
                        l1_signs_cat = torch.cat(l1_sign_slabs, dim=1)
                        n_l1_avail = int(l1_signs_cat.shape[1])
                        l1_scores_i32, _ = fractal_l2_xnor_score(
                            q_signs, l1_signs_cat, gqa_group=gqa, force_torch=force_torch
                        )
                        l1_scores = l1_scores_i32.to(torch.float32)

                    eff_k_l1 = min(n_l1_avail, max(1, k_l1_use))
                    _, top_l1_ids = torch.topk(l1_scores, k=eff_k_l1, dim=-1, largest=True, sorted=False)

                    sub_offs = torch.arange(l1_blk, device=dev, dtype=torch.long)
                    cand_tok_buf = (top_l1_ids.unsqueeze(-1) * l1_blk + sub_offs.view(1, 1, l1_blk)).reshape(
                        h_q, eff_k_l1 * l1_blk
                    )

                    p_kt_all = torch.cat(p_kt_list, dim=1)
                    p_ks_all = torch.cat(p_ks_list, dim=1)
                    p_vc_all = torch.cat(p_vc_list, dim=1)
                    p_vs_all = torch.cat(p_vs_list, dim=1)
                    pid_t = torch.tensor(paged_l0_page_ids, dtype=torch.long, device=dev)
                    glob_t = (
                        pid_t.unsqueeze(1) * l2_blk + torch.arange(l2_blk, device=dev, dtype=torch.long).unsqueeze(0)
                    ).reshape(-1)

                    m_cand = int(cand_tok_buf.shape[1])
                    eff_b = min(m_cand, b_dist)
                    per_kv_u: list[torch.Tensor] = []
                    per_kv_inv: list[torch.Tensor] = []
                    max_u = 0
                    for kv_i in range(h_kv):
                        q_lo = kv_i * gqa
                        cb_g = cand_tok_buf[q_lo : q_lo + gqa]
                        u_g, inv_g = torch.unique(cb_g, return_inverse=True)
                        u_n = int(u_g.numel())
                        if u_n > max_u:
                            max_u = u_n
                        per_kv_u.append(u_g)
                        per_kv_inv.append(inv_g)

                    dist_kt_u = torch.zeros((h_kv, max_u, self.cfg.e8_k_bytes), dtype=torch.uint8, device=dev)
                    dist_ks_u = torch.zeros((h_kv, max_u, 1), dtype=torch.float16, device=dev)
                    dist_vc_u = torch.zeros((h_kv, max_u, self.cfg.e8_v_bytes), dtype=torch.uint8, device=dev)
                    dist_vs_u = torch.zeros((h_kv, max_u, 1), dtype=torch.float16, device=dev)
                    for kv_i in range(h_kv):
                        u_g = per_kv_u[kv_i]
                        u_n = int(u_g.numel())
                        dist_kt_u[kv_i, :u_n] = p_kt_all[kv_i, u_g]
                        dist_ks_u[kv_i, :u_n] = p_ks_all[kv_i, u_g]
                        dist_vc_u[kv_i, :u_n] = p_vc_all[kv_i, u_g]
                        dist_vs_u[kv_i, :u_n] = p_vs_all[kv_i, u_g]

                    dist_kf_u = _fast_unpack_k_e8_1p6bit(dist_kt_u, dist_ks_u, d)
                    dist_vf_u = unpack_v_e8_phi_shell(dist_vc_u, dist_vs_u, self.v_codebook)

                    u_scores = torch.bmm(q_grp, dist_kf_u.transpose(1, 2)).reshape(h_q, max_u) * inv_sqrt_d
                    inv_all = torch.cat(per_kv_inv, dim=0)
                    tok_scores = torch.gather(u_scores, dim=1, index=inv_all)
                    if n_sinks_excl > 0:
                        tok_scores = torch.where(
                            glob_t[cand_tok_buf] < n_sinks_excl, torch.full_like(tok_scores, -1e9), tok_scores
                        )
                    _, top_b_pos = torch.topk(tok_scores, k=eff_b, dim=-1, largest=True, sorted=False)
                    sel_dist_local = torch.gather(inv_all, dim=1, index=top_b_pos)
                    sel_dist_buf = torch.gather(cand_tok_buf, dim=1, index=top_b_pos)
                    selected_distant_global_ids = glob_t[sel_dist_buf].tolist()

        t_retrieval_ms = (time.perf_counter() - t0) * 1000.0

        # --- Stage 4: Assemble Exact Compact L0 Buffer: [Sinks | Unique Hydrated Distant | Hot L0 Window] ---
        buf_kt_parts: list[torch.Tensor] = []
        buf_ks_parts: list[torch.Tensor] = []
        buf_vc_parts: list[torch.Tensor] = []
        buf_vs_parts: list[torch.Tensor] = []
        buf_kf_parts: list[torch.Tensor] = []
        buf_vf_parts: list[torch.Tensor] = []
        sel_parts: list[torch.Tensor] = []
        cursor = 0

        n_sinks_added = 0
        if n_sinks_excl > 0 and self._sink_k_trits is not None:
            assert self._sink_k_scales is not None and self._sink_v_codes is not None and self._sink_v_scales is not None
            assert self._sink_k_f32 is not None and self._sink_v_f32 is not None
            n_sinks_added = n_sinks_excl
            buf_kt_parts.append(self._sink_k_trits[:, :n_sinks_added])
            buf_ks_parts.append(self._sink_k_scales[:, :n_sinks_added])
            buf_vc_parts.append(self._sink_v_codes[:, :n_sinks_added])
            buf_vs_parts.append(self._sink_v_scales[:, :n_sinks_added])
            buf_kf_parts.append(self._sink_k_f32[:, :n_sinks_added])
            buf_vf_parts.append(self._sink_v_f32[:, :n_sinks_added])
            sel_parts.append(torch.arange(cursor, cursor + n_sinks_added, device=dev, dtype=torch.long).unsqueeze(0).expand(h_q, -1))
            cursor += n_sinks_added

        if dist_kt_u is not None and sel_dist_local.shape[1] > 0:
            assert dist_ks_u is not None and dist_vc_u is not None and dist_vs_u is not None
            assert dist_kf_u is not None and dist_vf_u is not None
            buf_kt_parts.append(dist_kt_u)
            buf_ks_parts.append(dist_ks_u)
            buf_vc_parts.append(dist_vc_u)
            buf_vs_parts.append(dist_vs_u)
            buf_kf_parts.append(dist_kf_u)
            buf_vf_parts.append(dist_vf_u)
            sel_parts.append(sel_dist_local + cursor)
            cursor += int(dist_kt_u.shape[1])

        n_hot = int(hot_kt.shape[1])
        buf_kt_parts.append(hot_kt)
        buf_ks_parts.append(hot_ks)
        buf_vc_parts.append(hot_vc)
        buf_vs_parts.append(hot_vs)
        buf_kf_parts.append(hot_kf)
        buf_vf_parts.append(hot_vf)
        sel_parts.append(torch.arange(cursor, cursor + n_hot, device=dev, dtype=torch.long).unsqueeze(0).expand(h_q, -1))

        buf_kt = torch.cat(buf_kt_parts, dim=1).contiguous()
        buf_ks = torch.cat(buf_ks_parts, dim=1).contiguous()
        buf_vc = torch.cat(buf_vc_parts, dim=1).contiguous()
        buf_vs = torch.cat(buf_vs_parts, dim=1).contiguous()
        buf_kf = torch.cat(buf_kf_parts, dim=1).contiguous()
        buf_vf = torch.cat(buf_vf_parts, dim=1).contiguous()
        sel_indices = torch.cat(sel_parts, dim=1).contiguous()

        out, flash_info = fractal_e8_paged_flash_decode(
            q_rot,
            sel_indices,
            buf_kt,
            buf_ks,
            buf_vc,
            buf_vs,
            self.v_codebook,
            gqa_group=gqa,
            head_dim=d,
            q_already_rotated=True,
            predecoded_k=buf_kf,
            predecoded_v=buf_vf,
            force_torch=force_torch,
        )
        out = out.to(dtype=q.dtype)
        if squeeze_3d:
            out = out.unsqueeze(1)

        total_ms = (time.perf_counter() - t0) * 1000.0
        mean_l3_touched = (
            sum(l3_leaves_touched_fracs) / len(l3_leaves_touched_fracs) if l3_leaves_touched_fracs else 0.0
        )
        telemetry = {
            "version": VERSION,
            "total_tokens": self.total_tokens,
            "num_l3_blocks": self.num_l3_blocks,
            "archived_l3_groups": archived_l3_groups,
            "archived_l2_pages": archived_l2_pages,
            "flash_backend": flash_info["backend"],
            "l3_selected_blocks_per_head": l3_selected_per_head,
            "l3_padic_mean_leaves_touched_fraction": round(mean_l3_touched, 5),
            "l3_ms": round(t_l3_ms, 4),
            "l2_nvme_groups_paged_in": l2_groups_paged_in,
            "l2_nvme_page_in_ms": round(t_l2_nvme_ms, 4),
            "l2_warm_hits": self.l2_hits,
            "l2_warm_misses": self.l2_misses,
            "l2_selected_pages_per_head": l2_selected_pages_per_head,
            "nvme_l0_pages_paged_in": paged_l0_page_ids,
            "nvme_l0_page_in_ms": round(t_l0_nvme_ms, 4),
            "nvme_used_native_os_pread": bool(self.nvme_l0._has_native_pread),
            "l1_warm_hits": self.l1_hits,
            "l1_warm_misses": self.l1_misses,
            "sinks_attended": n_sinks_added,
            "distant_attended": int(sel_dist_local.shape[1]),
            "hot_l0_attended": n_hot,
            "total_attended": int(sel_indices.shape[1]),
            "selected_distant_global_ids": selected_distant_global_ids,
            "retrieval_ms": round(t_retrieval_ms, 4),
            "total_attend_ms": round(total_ms, 4),
        }
        return out, telemetry

    def resident_ram_bytes(self) -> dict[str, int]:
        """Measure actual live resident tensor bytes across all 4 levels (`L3`, `L2`, `L1`, `L0`)."""
        l3_xnor_b = sum(t.numel() * t.element_size() for t in self._l3_signs_chunks)
        l3_tans_b = sum(pkg.total_bytes for pkg in self._l3_leech_tiles)
        l3_pend_b = sum(t.numel() * t.element_size() for t in self._l3_pending_centroids)
        l2_warm_b = sum(
            s.numel() * s.element_size() + c.numel() * c.element_size()
            for s, c in self._l2_warm_lru.values()
        )
        l1_warm_b = sum(
            ((c.numel() * c.element_size() if c is not None else 0) + s.numel() * s.element_size())
            for c, s in self._l1_warm_lru.values()
        )
        l0_hot_b = (
            sum(
                t.numel() * t.element_size()
                for t in self._hot_k_trits + self._hot_k_scales + self._hot_v_codes + self._hot_v_scales
            )
            + sum(
                t.numel() * t.element_size()
                for t in (self._sink_k_trits, self._sink_k_scales, self._sink_v_codes, self._sink_v_scales)
                if t is not None
            )
        )
        return {
            "l3_xnor_bytes": int(l3_xnor_b),
            "l3_leech24_tans_bytes": int(l3_tans_b),
            "l3_pending_bytes": int(l3_pend_b),
            "l2_warm_bytes": int(l2_warm_b),
            "l1_warm_bytes": int(l1_warm_b),
            "l0_hot_bytes": int(l0_hot_b),
            "total_resident_bytes": int(l3_xnor_b + l3_tans_b + l3_pend_b + l2_warm_b + l1_warm_b + l0_hot_b),
            "nvme_l2_archive_bytes": int(self.nvme_l2.num_groups * self.nvme_l2.page_bytes),
            "nvme_l0_archive_bytes": int(self.nvme_l0.num_pages * self.nvme_l0.page_bytes),
        }

    def close(self) -> None:
        self.nvme_l0.close()
        self.nvme_l2.close()

    def __enter__(self) -> "BillionTokenKVPyramid":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# =============================================================================
# 4. Parallel Corpus KV Indexer (Multi-Worker Embarrassingly Parallel Shard Encoding)
# =============================================================================
class ParallelCorpusKVIndexer:
    """Parallel multi-document KV corpus indexer targeting `BillionTokenKVPyramid`.

    Encodes independent corpus shards concurrently across worker threads (FWHT + `E8-KV` quantization +
    `L1`/`L2` salience centroids & XNOR signs), then commits them in deterministic document order into
    the 4-level NVMe-backed pyramid with a complete document offset manifest.
    """

    def __init__(self, cfg: BillionTokenKVConfig | None = None, *, max_workers: int = 4) -> None:
        self.cfg = cfg or BillionTokenKVConfig()
        self.max_workers = max(1, int(max_workers))

    def _encode_shard(
        self,
        k_shard: torch.Tensor,
        v_shard: torch.Tensor,
        *,
        v_codebook: torch.Tensor,
        v_shell_radii: tuple[float, float, float],
    ) -> dict[str, Any]:
        k_rot = fwht_torch(k_shard.detach().to("cpu", dtype=torch.float32))
        v_rot = fwht_torch(v_shard.detach().to("cpu", dtype=torch.float32))
        k_trits, k_scales = pack_k_e8_1p6bit(k_rot)
        v_codes, v_scales, _, _ = pack_v_e8_phi_shell(
            v_rot,
            codebook=v_codebook,
            orbit_mode="auto",
            shell_radii=v_shell_radii,
        )

        blk = self.cfg.l2_block_size
        n_tok = int(k_rot.shape[1])
        n_full = n_tok // blk
        l1_per = self.cfg.l1_per_l2
        aligned_pages: list[dict[str, torch.Tensor]] = []
        for p_i in range(n_full):
            s0 = p_i * blk
            s1 = s0 + blk
            kr_b = k_rot[:, s0:s1]
            k_sub = kr_b.view(self.cfg.num_kv_heads, l1_per, self.cfg.l1_block_size, self.cfg.head_dim)
            c_l1 = _salience_weighted_centroid(k_sub, beta=self.cfg.salience_beta)
            l1_signs = pack_sign_bits_u8(c_l1)
            c_l2 = _salience_weighted_centroid(kr_b, beta=self.cfg.salience_beta)
            l2_sign = pack_sign_bits_u8(c_l2.unsqueeze(1))
            aligned_pages.append(
                {
                    "k_trits": k_trits[:, s0:s1],
                    "k_scales": k_scales[:, s0:s1],
                    "v_codes": v_codes[:, s0:s1],
                    "v_scales": v_scales[:, s0:s1],
                    "c_l1": c_l1,
                    "l1_signs": l1_signs,
                    "c_l2": c_l2,
                    "l2_sign": l2_sign,
                }
            )

        return {
            "k_rot": k_rot,
            "k_trits": k_trits,
            "k_scales": k_scales,
            "v_codes": v_codes,
            "v_scales": v_scales,
            "aligned_pages": aligned_pages,
        }

    @torch.no_grad()
    def index_shards(
        self,
        shards: Sequence[tuple[str, torch.Tensor, torch.Tensor]],
        *,
        nvme_dir: str | Path | None = None,
        device: torch.device | str = "cpu",
    ) -> tuple[BillionTokenKVPyramid, dict[str, Any]]:
        """Index `(doc_id, k_shard, v_shard)` corpus shards in parallel into a `BillionTokenKVPyramid`."""
        if not shards:
            raise ValueError("shards must be non-empty")
        t0 = time.perf_counter()

        pyr = BillionTokenKVPyramid(self.cfg, nvme_dir=nvme_dir, device=device)

        # Calibrate shared phi-Shell E8-256 Value codebook deterministically on the first non-empty shard
        first_v = None
        for _, _k, _v in shards:
            if int(_v.shape[1]) > 0:
                first_v = _v
                break
        if first_v is None:
            raise ValueError("All corpus shards are empty")

        v0_rot = fwht_torch(first_v.detach().to("cpu", dtype=torch.float32))
        _, _, cb, radii = pack_v_e8_phi_shell(v0_rot, codebook=None, orbit_mode="auto", shell_radii=None)
        pyr.v_codebook = cb.to(pyr.device)
        pyr.v_shell_radii = radii

        # Parallel worker encoding across all corpus shards
        if self.max_workers > 1 and len(shards) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(shards))) as ex:
                futs = [
                    ex.submit(self._encode_shard, k_s, v_s, v_codebook=cb, v_shell_radii=radii)
                    for _, k_s, v_s in shards
                ]
                encoded = [f.result() for f in futs]
        else:
            encoded = [
                self._encode_shard(k_s, v_s, v_codebook=cb, v_shell_radii=radii)
                for _, k_s, v_s in shards
            ]

        # Deterministic in-order commit into the 4-level NVMe pyramid
        doc_manifest: list[dict[str, Any]] = []
        l3_blk = self.cfg.l3_block_size
        for (doc_id, _k, _v), enc in zip(shards, encoded):
            start_tok = pyr.total_tokens
            pyr._append_preencoded_shard(enc)
            end_tok = pyr.total_tokens
            doc_manifest.append(
                {
                    "doc_id": str(doc_id),
                    "start_token": start_tok,
                    "end_token": end_tok,
                    "num_tokens": end_tok - start_tok,
                    "l3_start_block": start_tok // l3_blk,
                    "l3_end_block": max(start_tok // l3_blk, (end_tok - 1) // l3_blk) if end_tok > start_tok else start_tok // l3_blk,
                }
            )

        pyr.flush()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tok_per_s = (pyr.total_tokens / max(1e-6, elapsed_ms / 1000.0))

        report = {
            "version": VERSION,
            "num_shards": len(shards),
            "workers_used": min(self.max_workers, len(shards)),
            "total_tokens_indexed": pyr.total_tokens,
            "num_l3_blocks": pyr.num_l3_blocks,
            "num_l2_blocks": pyr.num_l2_blocks,
            "index_ms": round(elapsed_ms, 3),
            "index_tokens_per_s": round(tok_per_s, 1),
            "doc_manifest": doc_manifest,
            "resident_ram": pyr.resident_ram_bytes(),
        }
        return pyr, report

    def estimate_corpus_budget(
        self,
        *,
        target_tokens: int | None = None,
        single_node_prefill_tok_per_s: float = 4_000.0,
        parallel_corpus_workers: int | None = None,
        nvme_write_gb_per_s: float = 6.0,
    ) -> dict[str, Any]:
        """Return honest RAM, NVMe, and prefill-time projections for this indexer's configuration."""
        return estimate_billion_token_budget(
            target_tokens=int(target_tokens or self.cfg.target_context_tokens),
            full_attn_layers=self.cfg.full_attn_layers,
            num_kv_heads=self.cfg.num_kv_heads,
            head_dim=self.cfg.head_dim,
            l3_block_size=self.cfg.l3_block_size,
            l2_block_size=self.cfg.l2_block_size,
            l1_block_size=self.cfg.l1_block_size,
            l3_padic_arity=self.cfg.l3_padic_arity,
            single_node_prefill_tok_per_s=single_node_prefill_tok_per_s,
            parallel_corpus_workers=int(parallel_corpus_workers or self.max_workers),
            nvme_write_gb_per_s=nvme_write_gb_per_s,
            top_m_l3=self.cfg.top_m_l3,
            top_m_l2=self.cfg.top_m_l2,
        )


__all__ = [
    "AsyncNVMeL2PageStore",
    "BillionTokenKVConfig",
    "BillionTokenKVPyramid",
    "ParallelCorpusKVIndexer",
    "VERSION",
    "estimate_billion_token_budget",
]
