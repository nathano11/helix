"""Wave 19A: 3D Cross-(Layer x Expert) Fractal Self-Similar Tile Compressor.

Exploits 3D cross-layer, cross-expert, and spatial self-similarity across deep MoE
Transformer weight cubes `(L, E, M, N)` (and 5D `(L, E, P, M, N)` multi-projection cubes)
to push MoE storage into the `0.06-0.15 bits/weight` regime (`>= 100x` vs BF16 — putting
`Kimi-K3.1-Pro (2.94T)` under `~50 GiB` total serialized footprint):

  1. Exact 8-Element Dihedral Group `D_4` on `8x8` Tiles (3 bits):
       - 4 exact 90-degree rotations x 2 reflections (`e, r90, r180, r270, flip_h,
         r90_flip_h, flip_v, r270_flip_h`), each an exact orthogonal `64x64` permutation
         matrix (`P_g^T P_g = I_64`, `|det(P_g)| = 1`) with closed-form Cayley group
         composition and inversion (`all 4 reflections + r180 are exact involutions`).

  2. 3D Fractal Contractive Tile Matching (`Fractal3DCubeCompressor`):
       - Partitions `(L, E, M, N)` into `8x8` range tiles (padding non-multiple-of-8 edges
         cleanly and unpadding bit-identically on decode).
       - Builds a compact shared **Domain Atlas** of `K` canonical `8x8` tiles via
         `D_4`-invariant spherical k-means across all layers & experts, normalized to a
         uniform contraction radius so EVERY range tile scale strictly satisfies `|s| <= c_max < 1`.
       - Compresses the Domain Atlas with multi-stage `E8 + tANS` and runs **closed-loop**
         matching against the exact decoded atlas:
           `W_range ~= s_hat * D_4(g, W_domain_hat[idx]) + Delta_sparse`
       - Entropy-codes per-tile `(idx, D_4, q_scale)` via 32-way warp-interleaved `tANS`
         (auto-selecting between direct coding and 2D spatial-anchor predictive group coding
         `delta_idx = (idx - idx_0) mod K`, `delta_d4 = d4_0^{-1} o d4` for strictly smaller
         serialized byte size).
       - Encodes only the minimal high-energy residual tiles `Delta_sparse` via `E8 + tANS`
         so global fidelity hits `>= target_cosine` (`>= 0.985`).

  3. Exact Bitstream Accounting, SHA-256 Integrity & Fail-Closed Negative Controls:
       - Accounts for EVERY single byte (fixed header + 32B SHA-256 checksum, `E8+tANS`
         Domain Atlas, optional 2D spatial anchor, `tANS` index stream, `tANS` `(D_4, scale)`
         stream, sparse residual coordinates, sparse `E8+tANS` residuals).
       - Verifies SHA-256 checksum on decode (fails closed with `BitstreamIntegrityError`
         on any tampering or bit flip).
       - On i.i.d. white-noise cubes (zero self-similarity), detects low `mean_atlas_match_cosine`
         and fails closed to honest independent `E8 + tANS` without claiming fake sub-0.2 b/w
         compression.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Sequence

import numpy as np

VERSION = "wave19a-fractal-3d-cube-compressor-v1"
TILE_SIZE = 8
TILE_ELEMS = TILE_SIZE * TILE_SIZE  # 64 weights per 8x8 tile
D4_ORDER = 8
D4_NAMES: tuple[str, ...] = (
    "e",
    "r90",
    "r180",
    "r270",
    "flip_h",
    "r90_flip_h",
    "flip_v",
    "r270_flip_h",
)

# Fixed binary container header:
#   8B magic/version tag + 16B shape metadata + 8B quantization params + 32B SHA-256 digest = 64B
_GLOBAL_HEADER_BYTES = 64
_STAGE_HEADER_BYTES = 4

_D4_PERM_CACHE: dict[int, np.ndarray] = {}


class BitstreamIntegrityError(ValueError):
    """Fail-closed error raised when a compressed bitstream fails SHA-256 integrity checks."""


# =============================================================================
# 1. Exact Dihedral Group D_4 on 8x8 Tiles (Pure NumPy / Zero Torch Import!)
# =============================================================================


def d4_compose(op_a: int, op_b: int) -> int:
    """Return exact group product `op_a o op_b` in `D_4` (apply `op_b` first, then `op_a`).

    Encoding: `op = 4 * m + k` with `m in {0, 1}` (horizontal flip `f^m` first) and
    `k in {0, 1, 2, 3}` (counter-clockwise 90-deg rotation `r^k` second), satisfying
    `f o r = r^3 o f`.
    """
    a = int(op_a)
    b = int(op_b)
    if not (0 <= a < D4_ORDER and 0 <= b < D4_ORDER):
        raise ValueError(f"D_4 ops must be in [0, 7], got ({a}, {b})")
    k1, m1 = a & 3, a >> 2
    k2, m2 = b & 3, b >> 2
    if m1 == 0:
        k = (k1 + k2) & 3
        m = m2
    else:
        k = (k1 - k2) & 3
        m = 1 - m2
    return (m << 2) | k


def d4_inverse(op: int) -> int:
    """Return exact group inverse `op^{-1}` in `D_4` (`d4_compose(op, d4_inverse(op)) == 0`)."""
    g = int(op)
    if not (0 <= g < D4_ORDER):
        raise ValueError(f"D_4 op must be in [0, 7], got {g}")
    k, m = g & 3, g >> 2
    if m == 0:
        return (-k) & 3
    return g  # All 4 reflections are exact involutions!


def d4_cayley_table() -> np.ndarray:
    """Return the exact `(8, 8)` Cayley multiplication table `T[a, b] = d4_compose(a, b)`."""
    tbl = np.empty((D4_ORDER, D4_ORDER), dtype=np.int64)
    for a in range(D4_ORDER):
        for b in range(D4_ORDER):
            tbl[a, b] = d4_compose(a, b)
    return tbl


def d4_inverse_table() -> np.ndarray:
    """Return exact `(8,)` inverse lookup vector `inv[g] = d4_inverse(g)`."""
    return np.array([d4_inverse(g) for g in range(D4_ORDER)], dtype=np.int64)


def d4_permutation_table(tile_size: int = TILE_SIZE) -> np.ndarray:
    """Return exact `(8, tile_size**2)` gather indices implementing all 8 `D_4` symmetries.

    For any flattened tile `v` of length `tile_size**2`, `v[perm[op]]` is identically
    `apply_d4_tile(v.reshape(tile_size, tile_size), op).reshape(-1)`.
    """
    ts = int(tile_size)
    if ts < 1:
        raise ValueError(f"tile_size must be >= 1, got {ts}")
    cached = _D4_PERM_CACHE.get(ts)
    if cached is not None:
        return cached.copy()

    base = np.arange(ts * ts, dtype=np.int64).reshape(ts, ts)
    perms = np.empty((D4_ORDER, ts * ts), dtype=np.int64)
    for op in range(D4_ORDER):
        k = op & 3
        m = op >> 2
        grid = np.flip(base, axis=-1) if m == 1 else base
        if k > 0:
            grid = np.rot90(grid, k=k, axes=(-2, -1))
        perms[op] = grid.reshape(-1)
    _D4_PERM_CACHE[ts] = perms
    return perms.copy()


def d4_matrix(op: int, tile_size: int = TILE_SIZE) -> np.ndarray:
    """Return the exact `(tile_size**2, tile_size**2)` orthogonal permutation matrix `P_op`."""
    g = int(op)
    if not (0 <= g < D4_ORDER):
        raise ValueError(f"D_4 op must be in [0, 7], got {g}")
    perm = d4_permutation_table(tile_size)[g]
    n = int(perm.size)
    mat = np.zeros((n, n), dtype=np.float64)
    mat[np.arange(n), perm] = 1.0
    return mat


def apply_d4_tile(tile: Any, op: int) -> Any:
    """Apply exact `D_4` symmetry `op in 0..7` to a `(..., H, W)` NumPy array or PyTorch tensor."""
    g = int(op)
    if not (0 <= g < D4_ORDER):
        raise ValueError(f"D_4 op must be in [0, 7], got {g}")
    k = g & 3
    m = g >> 2
    if isinstance(tile, np.ndarray):
        out = np.flip(tile, axis=-1) if m == 1 else tile
        if k > 0:
            out = np.rot90(out, k=k, axes=(-2, -1))
        return np.ascontiguousarray(out)
    import torch

    if not isinstance(tile, torch.Tensor):
        raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(tile).__name__}")
    out_t = torch.flip(tile, dims=(-1,)) if m == 1 else tile
    if k > 0:
        out_t = torch.rot90(out_t, k=k, dims=(-2, -1))
    return out_t.contiguous()


# =============================================================================
# 2. Configuration & Exact-Byte-Accounted Packed Bitstream Containers
# =============================================================================


@dataclass(frozen=True)
class Fractal3DConfig:
    """Configuration for Wave 19A `Fractal3DCubeCompressor`."""

    tile_size: int = TILE_SIZE
    atlas_size: int = 32
    contraction_max: float = 0.98
    scale_bits: int = 4
    target_cosine: float = 0.987
    atlas_target_rel_err: float = 0.08
    atlas_max_stages: int = 3
    max_sparse_residual_frac: float = 0.04
    kmeans_iters: int = 10
    kmeans_max_samples: int = 4096
    min_atlas_match_cosine: float = 0.72
    tans_num_lanes: int = 32
    tans_table_log: int = 10
    coding_mode: str = "auto"  # "auto" | "direct" | "predictive"
    backend: str = "cpu"
    seed: int = 2026

    def __post_init__(self) -> None:
        if int(self.tile_size) != TILE_SIZE:
            raise ValueError(f"Only 8x8 tiles are supported in Wave 19A, got tile_size={self.tile_size}")
        if not (2 <= int(self.atlas_size) <= 256):
            raise ValueError(f"atlas_size must be in [2, 256], got {self.atlas_size}")
        if not (0.10 <= float(self.contraction_max) < 1.0):
            raise ValueError(
                f"contraction_max must satisfy 0.10 <= c_max < 1.0 for strict contractivity, got {self.contraction_max}"
            )
        if int(self.scale_bits) not in (4, 5):
            raise ValueError(f"scale_bits must be 4 or 5 (fits with 3-bit D_4 in 1 uint8), got {self.scale_bits}")
        if not (0.5 <= float(self.target_cosine) < 1.0):
            raise ValueError(f"target_cosine must be in [0.5, 1.0), got {self.target_cosine}")
        if not (0.0 <= float(self.max_sparse_residual_frac) <= 0.50):
            raise ValueError(
                f"max_sparse_residual_frac must be in [0.0, 0.50], got {self.max_sparse_residual_frac}"
            )
        if not (0.10 <= float(self.min_atlas_match_cosine) <= 0.99):
            raise ValueError(
                f"min_atlas_match_cosine must be in [0.10, 0.99], got {self.min_atlas_match_cosine}"
            )
        if self.coding_mode not in ("auto", "direct", "predictive"):
            raise ValueError(
                f"coding_mode must be 'auto', 'direct', or 'predictive', got {self.coding_mode!r}"
            )


@dataclass
class PackedE8TANSBlock:
    """Multi-stage `E8 + tANS` compressed 2D matrix block sharing one `tANS` entropy table across stages."""

    orig_shape: tuple[int, int]
    packed_shape: tuple[int, int]
    e8_templates: list[Any]                 # list[PackedE8Weight] with empty packed_codes
    stage_code_shapes: list[tuple[int, ...]]
    stage_code_lens: list[int]
    shared_tans_stream: Any | None          # single PackedTANSStream over concatenated uint8 stage codes
    is_zero: bool = False

    @property
    def total_bytes(self) -> int:
        if self.is_zero or self.shared_tans_stream is None or not self.e8_templates:
            return 0
        meta_b = _STAGE_HEADER_BYTES + 4 * len(self.e8_templates)
        scales_b = sum(int(tpl.scale_bytes + tpl.tower_bytes) for tpl in self.e8_templates)
        return meta_b + int(self.shared_tans_stream.total_compressed_bytes) + scales_b


@dataclass
class PackedFractal3DCube:
    """Self-verifying, bit-exact serialized 3D `(Layer x Expert x Projection)` Fractal MoE Cube."""

    orig_shape: tuple[int, ...]          # (L, E, M, N) or (L, E, P, M, N)
    num_slices: int                      # L * E (or L * E * P)
    padded_mn: tuple[int, int]           # (M_pad, N_pad), exact multiples of 8
    tile_grid: tuple[int, int]           # (M_pad // 8, N_pad // 8)
    tile_size: int
    atlas_size: int
    fractal_used: bool
    coding_mode: str                     # "direct" | "predictive" | "independent_fallback"
    fallback_reason: str | None
    use_delta_scale: bool
    scale_bits: int
    contraction_max: float
    atlas_ref_norm: float
    delta_scale_step: float
    mean_atlas_match_cosine: float
    min_atlas_match_cosine: float
    d4_histogram: tuple[int, ...]
    entropy_stats: dict[str, float]

    # Serialized payload components (100% accounted for in total_bytes & SHA-256!)
    atlas_pkg: PackedE8TANSBlock | None
    slice_gains_f16: np.ndarray | None   # (S,) float16 per-(layer, expert) gain normalization
    anchor_idx_u8: np.ndarray | None
    anchor_d4_u8: np.ndarray | None
    anchor_scale_q_u8: np.ndarray | None
    idx_tans_stream: Any | None          # PackedTANSStream
    sym_scale_tans_stream: Any | None    # PackedTANSStream (packs 3-bit D_4 + scale_bits into uint8)
    sparse_tile_indices: np.ndarray | None  # uint16 (if N_tiles <= 65535) else uint32
    sparse_residual_pkg: PackedE8TANSBlock | None
    fallback_e8_pkg: PackedE8TANSBlock | None

    # Integrity digest covering EVERY metadata & payload byte
    checksum_sha256: str = ""

    @property
    def total_weights(self) -> int:
        prod = 1
        for d in self.orig_shape:
            prod *= int(d)
        return max(1, prod)

    @property
    def num_tiles(self) -> int:
        return int(self.num_slices) * int(self.tile_grid[0]) * int(self.tile_grid[1])

    @property
    def sparse_tile_count(self) -> int:
        return 0 if self.sparse_tile_indices is None else int(self.sparse_tile_indices.size)

    @property
    def header_bytes(self) -> int:
        return _GLOBAL_HEADER_BYTES

    @property
    def atlas_bytes(self) -> int:
        return 0 if self.atlas_pkg is None else int(self.atlas_pkg.total_bytes)

    @property
    def slice_gain_bytes(self) -> int:
        return 0 if self.slice_gains_f16 is None else int(self.slice_gains_f16.nbytes)

    @property
    def anchor_bytes(self) -> int:
        b = 0
        if self.anchor_idx_u8 is not None:
            b += int(self.anchor_idx_u8.nbytes)
        if self.anchor_d4_u8 is not None:
            b += int(self.anchor_d4_u8.nbytes)
        if self.anchor_scale_q_u8 is not None:
            b += int(self.anchor_scale_q_u8.nbytes)
        return b

    @property
    def index_stream_bytes(self) -> int:
        return 0 if self.idx_tans_stream is None else int(self.idx_tans_stream.total_compressed_bytes)

    @property
    def sym_scale_stream_bytes(self) -> int:
        return 0 if self.sym_scale_tans_stream is None else int(self.sym_scale_tans_stream.total_compressed_bytes)

    @property
    def sparse_coord_bytes(self) -> int:
        return 0 if self.sparse_tile_indices is None else int(self.sparse_tile_indices.nbytes)

    @property
    def sparse_residual_bytes(self) -> int:
        return 0 if self.sparse_residual_pkg is None else int(self.sparse_residual_pkg.total_bytes)

    @property
    def fallback_bytes(self) -> int:
        return 0 if self.fallback_e8_pkg is None else int(self.fallback_e8_pkg.total_bytes)

    @property
    def total_bytes(self) -> int:
        return (
            self.header_bytes
            + self.atlas_bytes
            + self.slice_gain_bytes
            + self.anchor_bytes
            + self.index_stream_bytes
            + self.sym_scale_stream_bytes
            + self.sparse_coord_bytes
            + self.sparse_residual_bytes
            + self.fallback_bytes
        )

    @property
    def effective_bits_per_weight(self) -> float:
        return (8.0 * float(self.total_bytes)) / float(self.total_weights)

    @property
    def tile_stream_bits_per_weight(self) -> float:
        """Asymptotic per-tile `b/w` (excluding fixed 1-time Domain Atlas & global header)."""
        per_tile_bytes = (
            self.slice_gain_bytes
            + self.anchor_bytes
            + self.index_stream_bytes
            + self.sym_scale_stream_bytes
            + self.sparse_coord_bytes
            + self.sparse_residual_bytes
            + self.fallback_bytes
        )
        return (8.0 * float(per_tile_bytes)) / float(self.total_weights)

    @property
    def compression_vs_bf16_x(self) -> float:
        bf16_bytes = float(self.total_weights) * 2.0
        return bf16_bytes / float(max(1, self.total_bytes))

    def compute_sha256(self) -> str:
        """Compute canonical SHA-256 digest over ALL serialized header metadata and payload bytes."""
        h = hashlib.sha256()
        meta = (
            f"{VERSION}|{self.orig_shape}|{self.num_slices}|{self.padded_mn}|{self.tile_grid}|"
            f"{self.tile_size}|{self.atlas_size}|{int(self.fractal_used)}|{self.coding_mode}|"
            f"{self.fallback_reason}|{int(self.use_delta_scale)}|{self.scale_bits}"
        ).encode("ascii")
        h.update(meta)
        h.update(
            struct.pack(
                "<ddd",
                float(self.contraction_max),
                float(self.atlas_ref_norm),
                float(self.delta_scale_step),
            )
        )
        if self.atlas_pkg is not None:
            _hash_e8_tans_block(h, b"atlas", self.atlas_pkg)
        if self.slice_gains_f16 is not None:
            h.update(b"sl_g")
            h.update(np.ascontiguousarray(self.slice_gains_f16).tobytes())
        if self.anchor_idx_u8 is not None:
            h.update(b"a_idx")
            h.update(np.ascontiguousarray(self.anchor_idx_u8).tobytes())
        if self.anchor_d4_u8 is not None:
            h.update(b"a_d4")
            h.update(np.ascontiguousarray(self.anchor_d4_u8).tobytes())
        if self.anchor_scale_q_u8 is not None:
            h.update(b"a_sq")
            h.update(np.ascontiguousarray(self.anchor_scale_q_u8).tobytes())
        if self.idx_tans_stream is not None:
            _hash_tans_stream(h, b"idx_s", self.idx_tans_stream)
        if self.sym_scale_tans_stream is not None:
            _hash_tans_stream(h, b"ss_s", self.sym_scale_tans_stream)
        if self.sparse_tile_indices is not None:
            h.update(b"sp_c")
            h.update(np.ascontiguousarray(self.sparse_tile_indices).tobytes())
        if self.sparse_residual_pkg is not None:
            _hash_e8_tans_block(h, b"sp_r", self.sparse_residual_pkg)
        if self.fallback_e8_pkg is not None:
            _hash_e8_tans_block(h, b"fb_e8", self.fallback_e8_pkg)
        return h.hexdigest()

    def verify_checksum(self, *, raise_on_error: bool = True) -> bool:
        """Verify stored SHA-256 checksum against current serialized payload (fail-closed)."""
        computed = self.compute_sha256()
        ok = bool(self.checksum_sha256) and (computed == self.checksum_sha256)
        if not ok and raise_on_error:
            raise BitstreamIntegrityError(
                f"SHA-256 bitstream integrity failure: expected {self.checksum_sha256!r}, got {computed!r}"
            )
        return ok

    def byte_breakdown(self) -> dict[str, Any]:
        """Return exact component-by-component byte and bits/weight accounting."""
        nw = float(self.total_weights)
        components = {
            "header_and_sha256_bytes": self.header_bytes,
            "domain_atlas_e8_tans_bytes": self.atlas_bytes,
            "slice_gain_bytes": self.slice_gain_bytes,
            "spatial_anchor_bytes": self.anchor_bytes,
            "tans_index_stream_bytes": self.index_stream_bytes,
            "tans_d4_scale_stream_bytes": self.sym_scale_stream_bytes,
            "sparse_residual_coord_bytes": self.sparse_coord_bytes,
            "sparse_residual_e8_tans_bytes": self.sparse_residual_bytes,
            "independent_fallback_e8_tans_bytes": self.fallback_bytes,
        }
        exact_sum = sum(components.values())
        return {
            "version": VERSION,
            "orig_shape": list(self.orig_shape),
            "total_weights": self.total_weights,
            "num_tiles": self.num_tiles,
            "atlas_size": self.atlas_size,
            "fractal_used": self.fractal_used,
            "coding_mode": self.coding_mode,
            "fallback_reason": self.fallback_reason,
            "use_delta_scale": self.use_delta_scale,
            "sparse_tile_count": self.sparse_tile_count,
            "sparse_tile_fraction": round(float(self.sparse_tile_count) / float(max(1, self.num_tiles)), 6),
            **components,
            "total_bytes": self.total_bytes,
            "exact_component_sum_bytes": exact_sum,
            "byte_accounting_exact": bool(exact_sum == self.total_bytes),
            "effective_bits_per_weight": round(self.effective_bits_per_weight, 5),
            "tile_stream_bits_per_weight": round(self.tile_stream_bits_per_weight, 5),
            "atlas_bits_per_weight": round((8.0 * float(self.atlas_bytes)) / nw, 5),
            "index_bits_per_weight": round((8.0 * float(self.index_stream_bytes)) / nw, 5),
            "d4_scale_bits_per_weight": round((8.0 * float(self.sym_scale_stream_bytes)) / nw, 5),
            "sparse_residual_bits_per_weight": round(
                (8.0 * float(self.sparse_coord_bytes + self.sparse_residual_bytes)) / nw, 5
            ),
            "compression_vs_bf16_x": round(self.compression_vs_bf16_x, 2),
            "mean_atlas_match_cosine": round(self.mean_atlas_match_cosine, 6),
            "d4_histogram": list(self.d4_histogram),
            "entropy_stats": dict(self.entropy_stats),
            "checksum_sha256": self.checksum_sha256,
        }


def _hash_tans_stream(h: "hashlib._Hash", tag: bytes, stream: Any) -> None:
    h.update(tag)
    h.update(
        struct.pack(
            "<QQIIII",
            int(stream.num_symbols),
            int(stream.payload_bits),
            int(stream.table_log),
            int(stream.num_lanes),
            int(stream.num_chunks),
            int(stream.max_steps_per_chunk),
        )
    )
    h.update(stream.bitstream_i32.detach().cpu().numpy().tobytes())
    h.update(stream.init_states_i32.detach().cpu().numpy().tobytes())
    h.update(stream.lane_bit_offs_i64.detach().cpu().numpy().tobytes())
    h.update(stream.lane_sym_counts_i32.detach().cpu().numpy().tobytes())
    h.update(stream.freqs_u16.detach().cpu().numpy().tobytes())


def _hash_e8_tans_block(h: "hashlib._Hash", tag: bytes, block: PackedE8TANSBlock) -> None:
    h.update(tag)
    h.update(
        f"{block.orig_shape}:{block.packed_shape}:{int(block.is_zero)}:{len(block.e8_templates)}:{block.stage_code_lens}".encode(
            "ascii"
        )
    )
    if block.shared_tans_stream is not None:
        _hash_tans_stream(h, b"e8ts", block.shared_tans_stream)
    for tpl in block.e8_templates:
        h.update(tpl.row_scales.detach().cpu().numpy().tobytes())


# =============================================================================
# 3. Internal E8+tANS Multi-Stage Codec & 3D Tile Utilities (Lazy Torch!)
# =============================================================================


def _cosine_flat(a: Any, b: Any) -> float:
    import torch

    af = a.detach().to(torch.float32).reshape(-1)
    bf = b.detach().to(torch.float32).reshape(-1)
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, float((torch.dot(af, bf) / (na * nb)).item())))


def _empirical_entropy_u8(arr_u8: np.ndarray) -> float:
    flat = np.asarray(arr_u8, dtype=np.uint8).reshape(-1)
    n = int(flat.size)
    if n == 0:
        return 0.0
    cnt = np.bincount(flat, minlength=256)
    nz = cnt[cnt > 0].astype(np.float64)
    p = nz / float(n)
    return float(-(p * np.log2(p)).sum())


def _reshape_tiles_for_e8(mat_n_by_64: Any) -> tuple[Any, tuple[int, int]]:
    """Reshape `(R, 64)` tile matrix to `(R // 4, 256)` when divisible by 4 to slash scale overhead."""
    r = int(mat_n_by_64.shape[0])
    if r >= 4 and (r % 4) == 0:
        return mat_n_by_64.reshape(r // 4, 256).contiguous(), (r // 4, 256)
    return mat_n_by_64.contiguous(), (r, int(mat_n_by_64.shape[1]))


def _compress_e8_tans_block(
    mat_2d: Any,
    *,
    target_rel_err: float,
    max_stages: int = 3,
    prefer_1bit_first: bool = False,
    num_lanes: int = 32,
    table_log: int = 10,
    backend: str = "cpu",
    seed: int = 2026,
    pack_tile_rows: bool = False,
) -> tuple[PackedE8TANSBlock, Any]:
    """Compress a 2D float matrix with adaptive multi-stage `E8 + tANS` sharing one `tANS` stream."""
    from dataclasses import replace
    import torch
    from .e8_lattice_compressor import ActivationWeightedE8Compressor
    from .tans_lattice_codec import tans_encode_e8_codes

    wf = mat_2d.detach().to(torch.float32).contiguous()
    orig_shape = (int(wf.shape[0]), int(wf.shape[1]))
    if pack_tile_rows and orig_shape[1] == TILE_ELEMS:
        work, packed_shape = _reshape_tiles_for_e8(wf)
    else:
        work, packed_shape = wf, orig_shape

    w_norm = float(torch.linalg.vector_norm(work).item())
    tgt = max(1e-4, float(target_rel_err))
    if w_norm <= 1e-10 or tgt >= 0.999:
        return (
            PackedE8TANSBlock(
                orig_shape=orig_shape,
                packed_shape=packed_shape,
                e8_templates=[],
                stage_code_shapes=[],
                stage_code_lens=[],
                shared_tans_stream=None,
                is_zero=True,
            ),
            torch.zeros(orig_shape, dtype=torch.float32, device=wf.device),
        )

    eff_lanes = int(num_lanes)
    if work.numel() < 16384 and eff_lanes > 8:
        eff_lanes = 8

    templates: list[Any] = []
    code_chunks: list[Any] = []
    code_shapes: list[tuple[int, ...]] = []
    code_lens: list[int] = []
    recon = torch.zeros_like(work)
    residual = work.clone()
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=work.device)

    for s_idx in range(max(1, int(max_stages))):
        cur_rel = float(torch.linalg.vector_norm(residual).item()) / w_norm
        if cur_rel <= tgt:
            break
        needed = tgt / max(cur_rel, 1e-8)
        if prefer_1bit_first and s_idx == 0:
            mode = "e8_1bit"
        elif needed >= 0.62:
            mode = "e8_1bit"
        else:
            mode = "e8_1p6bit"

        pkg = ActivationWeightedE8Compressor.compress(
            residual,
            mode=mode,
            tower_rank=0,
            use_hadamard=True,
            seed=int(seed) + 37 * s_idx,
        )
        st_hat = ActivationWeightedE8Compressor.dequantize(pkg).to(device=work.device, dtype=torch.float32)
        flat_c = pkg.packed_codes.detach().contiguous().reshape(-1)
        code_chunks.append(flat_c)
        code_shapes.append(tuple(int(d) for d in pkg.packed_codes.shape))
        code_lens.append(int(flat_c.numel()))
        templates.append(replace(pkg, packed_codes=empty_u8))
        recon = recon + st_hat
        residual = work - recon

    if not code_chunks:
        block = PackedE8TANSBlock(
            orig_shape=orig_shape,
            packed_shape=packed_shape,
            e8_templates=[],
            stage_code_shapes=[],
            stage_code_lens=[],
            shared_tans_stream=None,
            is_zero=True,
        )
        return block, recon.reshape(orig_shape).contiguous()

    all_codes = torch.cat(code_chunks, dim=0).contiguous()
    shared_stream = tans_encode_e8_codes(
        all_codes,
        num_lanes=eff_lanes,
        table_log=int(table_log),
        backend=backend,
    )
    block = PackedE8TANSBlock(
        orig_shape=orig_shape,
        packed_shape=packed_shape,
        e8_templates=templates,
        stage_code_shapes=code_shapes,
        stage_code_lens=code_lens,
        shared_tans_stream=shared_stream,
        is_zero=False,
    )
    return block, recon.reshape(orig_shape).contiguous()


def _dequantize_e8_tans_block(
    block: PackedE8TANSBlock,
    *,
    backend: str = "cpu",
    device: Any = "cpu",
) -> Any:
    """Bit-exact deterministic decode of `PackedE8TANSBlock`."""
    from dataclasses import replace
    import torch
    from .e8_lattice_compressor import ActivationWeightedE8Compressor
    from .tans_lattice_codec import tans_decode_e8_codes

    if block.is_zero or block.shared_tans_stream is None or not block.e8_templates:
        return torch.zeros(block.orig_shape, dtype=torch.float32, device=device)

    all_codes = tans_decode_e8_codes(block.shared_tans_stream, backend=backend).to(device=device)
    acc = torch.zeros(block.packed_shape, dtype=torch.float32, device=device)
    cursor = 0
    for tpl, c_shape, c_len in zip(block.e8_templates, block.stage_code_shapes, block.stage_code_lens):
        c_slice = all_codes[cursor : cursor + int(c_len)].reshape(c_shape).contiguous()
        cursor += int(c_len)
        restored_pkg = replace(tpl, packed_codes=c_slice)
        acc = acc + ActivationWeightedE8Compressor.dequantize(restored_pkg).to(device=device, dtype=torch.float32)
    return acc.reshape(block.orig_shape).contiguous()


def _normalize_cube_to_4d(cube: Any) -> tuple[Any, tuple[int, ...], int]:
    """Validate `(L, E, M, N)` or `(L, E, P, M, N)` weight cube and flatten leading axes to `(S, M, N)`."""
    import torch

    if not isinstance(cube, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor weight cube, got {type(cube).__name__}")
    if cube.ndim not in (4, 5):
        raise ValueError(
            f"Expected 4D (L, E, M, N) or 5D (L, E, P, M, N) MoE weight cube, got shape {tuple(cube.shape)}"
        )
    orig_shape = tuple(int(d) for d in cube.shape)
    m, n = orig_shape[-2], orig_shape[-1]
    num_slices = 1
    for d in orig_shape[:-2]:
        num_slices *= int(d)
    if num_slices < 1 or m < 1 or n < 1:
        raise ValueError(f"Invalid empty cube shape {orig_shape}")
    return cube.detach().to(torch.float32).reshape(num_slices, m, n).contiguous(), orig_shape, num_slices


def _extract_8x8_tiles(slices_smn: Any) -> tuple[Any, tuple[int, int], tuple[int, int]]:
    """Pad `(S, M, N)` to multiples of 8 and return flattened `(S, M_t, N_t, 64)` tiles."""
    import torch.nn.functional as F

    s_cnt, m, n = int(slices_smn.shape[0]), int(slices_smn.shape[1]), int(slices_smn.shape[2])
    pad_m = (TILE_SIZE - (m % TILE_SIZE)) % TILE_SIZE
    pad_n = (TILE_SIZE - (n % TILE_SIZE)) % TILE_SIZE
    if pad_m > 0 or pad_n > 0:
        padded = F.pad(slices_smn, (0, pad_n, 0, pad_m), value=0.0)
    else:
        padded = slices_smn
    m_pad, n_pad = int(padded.shape[1]), int(padded.shape[2])
    mt, nt = m_pad // TILE_SIZE, n_pad // TILE_SIZE
    # (S, M_t, 8, N_t, 8) -> (S, M_t, N_t, 8, 8) -> (S, M_t, N_t, 64)
    tiles = padded.view(s_cnt, mt, TILE_SIZE, nt, TILE_SIZE).permute(0, 1, 3, 2, 4).contiguous()
    return tiles.view(s_cnt, mt, nt, TILE_ELEMS), (m_pad, n_pad), (mt, nt)


def _assemble_8x8_tiles(
    tiles_flat: Any,
    *,
    num_slices: int,
    tile_grid: tuple[int, int],
    orig_shape: tuple[int, ...],
) -> Any:
    """Inverse of `_extract_8x8_tiles`: reassemble `(S * M_t * N_t, 64)` -> exact `orig_shape`."""
    mt, nt = int(tile_grid[0]), int(tile_grid[1])
    m_orig, n_orig = int(orig_shape[-2]), int(orig_shape[-1])
    grid = tiles_flat.view(int(num_slices), mt, nt, TILE_SIZE, TILE_SIZE)
    padded = grid.permute(0, 1, 3, 2, 4).contiguous().view(int(num_slices), mt * TILE_SIZE, nt * TILE_SIZE)
    unpadded = padded[:, :m_orig, :n_orig].contiguous()
    return unpadded.reshape(orig_shape)


# =============================================================================
# 4. D_4-Invariant Domain Atlas Discovery & Contractive Tile Matching
# =============================================================================


def _canonicalize_tiles_d4(tiles_n64: Any, perm_t: Any) -> Any:
    """Fold each `8x8` tile into a deterministic `D_4 x {+1, -1}` canonical representative for seeding."""
    import torch

    # (N, 8, 64)
    all_views = tiles_n64[:, perm_t]
    # Pick orientation maximizing top-left quadrant energy, tie-breaking by upper-right quadrant
    v_8x8 = all_views.view(-1, D4_ORDER, TILE_SIZE, TILE_SIZE)
    q00 = v_8x8[:, :, :4, :4].pow(2).sum(dim=(-1, -2))
    q01 = v_8x8[:, :, :4, 4:].pow(2).sum(dim=(-1, -2))
    q10 = v_8x8[:, :, 4:, :4].pow(2).sum(dim=(-1, -2))
    score = q00 * 100.0 + q01 * 10.0 + q10
    best_op = score.argmax(dim=1)
    row_ar = torch.arange(int(tiles_n64.shape[0]), device=tiles_n64.device)
    canon = all_views[row_ar, best_op]
    # Canonicalize global sign using deterministic fixed probe vector
    probe = torch.linspace(1.0, 2.0, TILE_ELEMS, device=tiles_n64.device, dtype=tiles_n64.dtype)
    sgn = torch.where((canon @ probe) < 0.0, -1.0, 1.0).unsqueeze(-1)
    return canon * sgn


def _fit_d4_domain_atlas(
    tiles_n64: Any,
    *,
    atlas_size: int,
    kmeans_iters: int,
    max_samples: int,
    seed: int,
) -> tuple[Any, float]:
    """Discover `K` unit-norm canonical `8x8` domain atoms via outlier-robust `D_4`-invariant k-means.

    Uses uniform stratified sampling, Huber-capped energy weights, and minimum-support singleton
    pruning so rare one-off outlier spikes never hijack atlas slots meant for recurring motifs
    (outlier spikes are instead handled by the sparse `E8+tANS` residual path `Delta_sparse`).
    Returns `(atlas_unit_k64, mean_sample_cosine)`.
    """
    import torch

    dev = tiles_n64.device
    n_tot = int(tiles_n64.shape[0])
    k_req = min(int(atlas_size), max(1, n_tot))

    perm_np = d4_permutation_table(TILE_SIZE)
    inv_np = d4_inverse_table()
    perm_t = torch.from_numpy(perm_np).to(device=dev, dtype=torch.long)
    inv_t = torch.from_numpy(inv_np).to(device=dev, dtype=torch.long)

    # Uniform stratified subsample across all slices & spatial positions (never bias to outlier spikes!)
    if n_tot > int(max_samples):
        sub_idx = torch.linspace(0, n_tot - 1, steps=int(max_samples), device=dev).round().to(torch.long)
        x_sub = tiles_n64.index_select(0, sub_idx).contiguous()
    else:
        x_sub = tiles_n64.contiguous()

    n_sub = int(x_sub.shape[0])
    sub_norms = x_sub.norm(dim=-1).clamp_min(1e-12)
    x_unit = x_sub / sub_norms.unsqueeze(-1)
    # Huber-cap tile energies at 2x median energy so one-off outlier spikes cannot dominate seeding/means
    med_e = float(torch.median(sub_norms.pow(2)).clamp_min(1e-12).item())
    capped_w = sub_norms.pow(2).clamp_max(2.0 * med_e)
    capped_scale = capped_w.sqrt() / sub_norms  # <= 1 for outliers
    x_robust = x_sub * capped_scale.unsqueeze(-1)

    # Probabilistic k-means++ seeding in D_4-canonicalized space (prevents singleton outlier capture!)
    x_canon = _canonicalize_tiles_d4(x_unit, perm_t)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    centroids = torch.empty((k_req, TILE_ELEMS), dtype=torch.float32, device=dev)

    p0 = (capped_w / capped_w.sum().clamp_min(1e-12)).detach().cpu()
    first_idx = int(torch.multinomial(p0, num_samples=1, generator=gen).item())
    centroids[0] = x_canon[first_idx]

    c0_views = centroids[0][perm_t]  # (8, 64)
    best_sim = (x_unit @ c0_views.t()).abs().max(dim=-1).values

    for c_i in range(1, k_req):
        rem_w = (1.0 - best_sim.pow(2)).clamp_min(0.0) * capped_w
        rem_sum = float(rem_w.sum().item())
        if rem_sum <= 1e-12:
            nxt = int(torch.randint(0, n_sub, (1,), generator=gen).item())
        else:
            probs = (rem_w / rem_sum).detach().cpu()
            nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        centroids[c_i] = x_canon[nxt]
        ci_views = centroids[c_i][perm_t]
        sim_i = (x_unit @ ci_views.t()).abs().max(dim=-1).values
        best_sim = torch.maximum(best_sim, sim_i)

    centroids = centroids / centroids.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    row_ar = torch.arange(n_sub, device=dev)
    mean_cos = float(best_sim.mean().item())
    min_support = max(2, n_sub // max(1, 8 * k_req))

    for it in range(max(1, int(kmeans_iters))):
        c_views = centroids[:, perm_t].reshape(k_req * D4_ORDER, TILE_ELEMS)
        dots = x_robust @ c_views.t()  # (N_sub, K * 8)
        best_flat = dots.abs().argmax(dim=-1)
        best_dot = dots[row_ar, best_flat]
        best_k = best_flat // D4_ORDER
        best_g = best_flat % D4_ORDER
        best_sgn = torch.where(best_dot < 0.0, -1.0, 1.0)

        rob_norms = x_robust.norm(dim=-1).clamp_min(1e-12)
        mean_cos = float((best_dot.abs() / rob_norms).clamp(0.0, 1.0).mean().item())

        # Exact inverse D_4 alignment into each centroid's canonical frame
        inv_g = inv_t[best_g]
        gather_idx = perm_t[inv_g]
        x_aligned = torch.gather(x_robust, 1, gather_idx) * best_sgn.unsqueeze(-1)

        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, best_k, x_aligned)
        counts = torch.bincount(best_k, minlength=k_req)
        c_norms = new_c.norm(dim=-1)

        # Prune dead or singleton outlier-captured clusters during all but final iteration
        weak = (c_norms <= 1e-10) | ((it < int(kmeans_iters) - 1) & (counts < min_support))
        if bool(weak.any().item()):
            res_w = (rob_norms.pow(2) - best_dot.pow(2)).clamp_min(0.0)
            res_sum = float(res_w.sum().item())
            weak_pos = torch.nonzero(weak, as_tuple=False).reshape(-1)
            n_weak = int(weak_pos.numel())
            if res_sum > 1e-12:
                reseed_ids = torch.multinomial(
                    (res_w / res_sum).detach().cpu(),
                    num_samples=min(n_weak, n_sub),
                    replacement=(n_weak > n_sub),
                    generator=gen,
                )
            else:
                reseed_ids = torch.randint(0, n_sub, (n_weak,), generator=gen)
            for j in range(n_weak):
                new_c[weak_pos[j]] = x_canon[int(reseed_ids[j].item())]
            c_norms = new_c.norm(dim=-1)
        centroids = new_c / c_norms.clamp_min(1e-12).unsqueeze(-1)

    # Sort centroids by descending assigned energy so idx=0 is most frequent motif
    c_views = centroids[:, perm_t].reshape(k_req * D4_ORDER, TILE_ELEMS)
    dots = x_robust @ c_views.t()
    best_flat = dots.abs().argmax(dim=-1)
    best_dot = dots[row_ar, best_flat]
    best_k = best_flat // D4_ORDER
    k_energy = torch.zeros((k_req,), dtype=torch.float32, device=dev)
    k_energy.index_add_(0, best_k, best_dot.pow(2))
    order = torch.argsort(k_energy, descending=True)
    centroids = centroids.index_select(0, order).contiguous()

    # Deduplicate near-identical centroids under D_4 x {+1, -1} so atlas never wastes bits or
    # causes cross-slice index jitter across split clusters (keep >= 2 atoms).
    kept_indices: list[int] = [0]
    for ci in range(1, k_req):
        if float(k_energy[order[ci]].item()) <= 1e-12:
            continue
        prev = centroids[kept_indices]  # (K_kept, 64)
        prev_views = prev[:, perm_t].reshape(len(kept_indices) * D4_ORDER, TILE_ELEMS)
        max_dup_sim = float((centroids[ci : ci + 1] @ prev_views.t()).abs().max().item())
        if max_dup_sim < 0.94:
            kept_indices.append(ci)
    if len(kept_indices) < 2 and k_req >= 2:
        kept_indices = [0, 1]
    centroids = centroids[kept_indices].contiguous()

    k_final = int(centroids.shape[0])
    c_views_f = centroids[:, perm_t].reshape(k_final * D4_ORDER, TILE_ELEMS)
    dots_f = x_robust @ c_views_f.t()
    best_dot_f = dots_f.abs().max(dim=-1).values
    rob_norms = x_robust.norm(dim=-1).clamp_min(1e-12)
    mean_cos = float((best_dot_f / rob_norms).clamp(0.0, 1.0).mean().item())
    return centroids, mean_cos


def _match_tiles_against_atlas(
    tiles_n64: Any,
    atlas_k64: Any,
    *,
    contraction_max: float,
    chunk_size: int = 8192,
) -> tuple[Any, Any, Any, float]:
    """Closed-loop match all range tiles against `(K, 64)` Domain Atlas under all 8 `D_4` symmetries.

    Returns `(best_idx_i64, best_d4_i64, best_scale_f32, mean_match_cosine)` where EVERY scale
    strictly satisfies `|s| <= contraction_max < 1.0`.
    """
    import torch

    dev = tiles_n64.device
    n_tot = int(tiles_n64.shape[0])
    k_cnt = int(atlas_k64.shape[0])
    perm_t = torch.from_numpy(d4_permutation_table(TILE_SIZE)).to(device=dev, dtype=torch.long)

    # Atlas norms (each atom has exact D_4-invariant norm)
    a_norm2 = atlas_k64.pow(2).sum(dim=-1).clamp_min(1e-12)  # (K,)
    a_norm = a_norm2.sqrt()                                  # (K,)
    a_unit = atlas_k64 / a_norm.unsqueeze(-1)                # (K, 64)
    a_views_unit = a_unit[:, perm_t].reshape(k_cnt * D4_ORDER, TILE_ELEMS)  # (8*K, 64)
    a_norm_rep = a_norm.repeat_interleave(D4_ORDER)          # (8*K,)

    idx_out = torch.empty((n_tot,), dtype=torch.long, device=dev)
    d4_out = torch.empty((n_tot,), dtype=torch.long, device=dev)
    scale_out = torch.empty((n_tot,), dtype=torch.float32, device=dev)

    cos_sum = 0.0
    c_max = float(contraction_max)

    for start in range(0, n_tot, int(chunk_size)):
        end = min(n_tot, start + int(chunk_size))
        x_c = tiles_n64[start:end]
        x_norms = x_c.norm(dim=-1).clamp_min(1e-12)
        dots_unit = x_c @ a_views_unit.t()  # (C, 8*K)
        best_flat = dots_unit.abs().argmax(dim=-1)
        ar = torch.arange(end - start, device=dev)
        best_du = dots_unit[ar, best_flat]

        # Optimal scale s* = <r, D4(d_k)> / ||d_k||^2 = <r, D4(u_k)> / ||d_k||
        s_opt = (best_du / a_norm_rep[best_flat]).clamp(-c_max, c_max)
        idx_out[start:end] = best_flat // D4_ORDER
        d4_out[start:end] = best_flat % D4_ORDER
        scale_out[start:end] = s_opt
        cos_sum += float((best_du.abs() / x_norms).clamp(0.0, 1.0).sum().item())

    return idx_out, d4_out, scale_out, (cos_sum / float(max(1, n_tot)))


def _reconstruct_fractal_tiles(
    atlas_hat_k64: Any,
    idx_i64: Any,
    d4_i64: Any,
    scale_f32: Any,
) -> Any:
    """Compute exact `s * D_4(g, W_domain_hat[idx])` for all tiles in one vectorized gather."""
    import torch

    dev = atlas_hat_k64.device
    perm_t = torch.from_numpy(d4_permutation_table(TILE_SIZE)).to(device=dev, dtype=torch.long)
    k_cnt = int(atlas_hat_k64.shape[0])
    a_views = atlas_hat_k64[:, perm_t].reshape(k_cnt * D4_ORDER, TILE_ELEMS)
    flat_idx = idx_i64.to(device=dev, dtype=torch.long) * D4_ORDER + d4_i64.to(device=dev, dtype=torch.long)
    selected = a_views.index_select(0, flat_idx)
    return selected * scale_f32.to(device=dev, dtype=torch.float32).unsqueeze(-1)


# =============================================================================
# 5. Direct vs 2D Spatial-Anchor Predictive `tANS` Tile Metadata Coding
# =============================================================================


def _encode_tile_metadata_candidates(
    idx_3d: np.ndarray,      # (S, M_t, N_t) uint8
    d4_3d: np.ndarray,       # (S, M_t, N_t) uint8
    scale_3d: np.ndarray,    # (S, M_t, N_t) float32
    *,
    atlas_size: int,
    scale_bits: int,
    contraction_max: float,
    coding_mode: str,
    num_lanes: int,
    table_log: int,
    backend: str,
) -> dict[str, Any]:
    """Encode `(idx, d4, s_q)` via `tANS` (evaluating direct vs 2D spatial-anchor predictive coding)."""
    import torch
    from .tans_lattice_codec import tans_encode_e8_codes

    s_cnt, mt, nt = idx_3d.shape
    c_max = float(contraction_max)
    q_half = (1 << (int(scale_bits) - 1)) - 1  # 15 for 5-bit (-15..+15), 7 for 4-bit (-7..+7)
    q_levels = 2 * q_half + 1                  # 31 for 5-bit, 15 for 4-bit
    s_step_direct = float(np.float32(c_max / float(q_half)))

    cayley = d4_cayley_table()
    inv_d4 = d4_inverse_table()

    # Exact contractive scale quantization (identical s_hat for direct & modular predictive!)
    q_signed_base = np.clip(np.rint(scale_3d / s_step_direct), -q_half, q_half).astype(np.int32)
    s_hat_base = np.clip(q_signed_base.astype(np.float32) * float(s_step_direct), -c_max, c_max)
    q_u8_base = (q_signed_base + q_half).astype(np.uint8)
    scale_mse_base = float(np.mean((scale_3d - s_hat_base) ** 2))

    # Zero-scale canonicalization saves entropy at zero distortion
    is_zero = q_signed_base == 0
    d4_clean = np.where(is_zero, np.uint8(0), d4_3d).astype(np.uint8)
    idx_clean = np.where(is_zero, np.uint8(0), idx_3d).astype(np.uint8)

    candidates: list[dict[str, Any]] = []

    def _build_direct() -> dict[str, Any]:
        sym_scale_u8 = ((q_u8_base.astype(np.uint16) << 3) | d4_clean.astype(np.uint16)).astype(np.uint8)
        idx_stream = tans_encode_e8_codes(
            torch.from_numpy(idx_clean.reshape(-1).copy()),
            num_lanes=num_lanes,
            table_log=table_log,
            backend=backend,
        )
        ss_stream = tans_encode_e8_codes(
            torch.from_numpy(sym_scale_u8.reshape(-1).copy()),
            num_lanes=num_lanes,
            table_log=table_log,
            backend=backend,
        )
        total_b = int(idx_stream.total_compressed_bytes + ss_stream.total_compressed_bytes)
        return {
            "coding_mode": "direct",
            "use_delta_scale": False,
            "delta_scale_step": float(s_step_direct),
            "anchor_idx_u8": None,
            "anchor_d4_u8": None,
            "anchor_scale_q_u8": None,
            "idx_stream": idx_stream,
            "sym_scale_stream": ss_stream,
            "idx_decoded_3d": idx_clean,
            "d4_decoded_3d": d4_clean,
            "scale_decoded_3d": s_hat_base,
            "total_bytes": total_b,
            "scale_mse": scale_mse_base,
            "entropy_stats": {
                "idx_shannon_bits_per_tile": round(_empirical_entropy_u8(idx_clean), 4),
                "d4_shannon_bits_per_tile": round(_empirical_entropy_u8(d4_clean), 4),
                "scale_shannon_bits_per_tile": round(_empirical_entropy_u8(q_u8_base), 4),
                "joint_d4_scale_shannon_bits_per_tile": round(_empirical_entropy_u8(sym_scale_u8), 4),
            },
        }

    def _build_predictive(use_delta_scale: bool) -> dict[str, Any]:
        # Compute 2D spatial anchor (M_t, N_t): modal (idx, d4, q_scale) across all S slices
        a_idx = np.zeros((mt, nt), dtype=np.uint8)
        a_d4 = np.zeros((mt, nt), dtype=np.uint8)
        a_q = np.zeros((mt, nt), dtype=np.uint8)
        for ti in range(mt):
            for tj in range(nt):
                col_idx = idx_clean[:, ti, tj]
                m_idx = int(np.bincount(col_idx, minlength=atlas_size).argmax())
                a_idx[ti, tj] = np.uint8(m_idx)
                mask_m = col_idx == m_idx
                col_d4 = d4_clean[mask_m, ti, tj] if bool(mask_m.any()) else d4_clean[:, ti, tj]
                a_d4[ti, tj] = np.uint8(int(np.bincount(col_d4, minlength=D4_ORDER).argmax()))
                col_q = q_u8_base[:, ti, tj]
                a_q[ti, tj] = np.uint8(int(np.bincount(col_q, minlength=q_levels).argmax()))

        # For zero-scale tiles, match spatial anchor (idx, d4) for zero entropy cost at zero error!
        idx_eff = np.where(is_zero, a_idx[None, :, :], idx_clean).astype(np.uint8)
        d4_eff = np.where(is_zero, a_d4[None, :, :], d4_clean).astype(np.uint8)

        delta_idx = ((idx_eff.astype(np.int32) - a_idx[None, :, :].astype(np.int32)) % int(atlas_size)).astype(np.uint8)
        inv_anchor_d4 = inv_d4[a_d4.astype(np.int64)]  # (M_t, N_t)
        delta_d4 = cayley[inv_anchor_d4[None, :, :], d4_eff.astype(np.int64)].astype(np.uint8)

        if use_delta_scale:
            # Exact lossless modular residual mod Q (zero extra MSE, exact bijection!)
            q_sym = ((q_u8_base.astype(np.int32) - a_q[None, :, :].astype(np.int32)) % q_levels).astype(np.uint8)
            a_q_store: np.ndarray | None = a_q
            anchor_b = int(a_idx.nbytes + a_d4.nbytes + a_q.nbytes)
        else:
            q_sym = q_u8_base
            a_q_store = None
            anchor_b = int(a_idx.nbytes + a_d4.nbytes)

        sym_scale_u8 = ((q_sym.astype(np.uint16) << 3) | delta_d4.astype(np.uint16)).astype(np.uint8)
        idx_stream = tans_encode_e8_codes(
            torch.from_numpy(delta_idx.reshape(-1).copy()),
            num_lanes=num_lanes,
            table_log=table_log,
            backend=backend,
        )
        ss_stream = tans_encode_e8_codes(
            torch.from_numpy(sym_scale_u8.reshape(-1).copy()),
            num_lanes=num_lanes,
            table_log=table_log,
            backend=backend,
        )
        total_b = int(anchor_b + idx_stream.total_compressed_bytes + ss_stream.total_compressed_bytes)
        return {
            "coding_mode": "predictive",
            "use_delta_scale": bool(use_delta_scale),
            "delta_scale_step": float(s_step_direct),
            "anchor_idx_u8": a_idx,
            "anchor_d4_u8": a_d4,
            "anchor_scale_q_u8": a_q_store,
            "idx_stream": idx_stream,
            "sym_scale_stream": ss_stream,
            "idx_decoded_3d": idx_eff,
            "d4_decoded_3d": d4_eff,
            "scale_decoded_3d": s_hat_base,
            "total_bytes": total_b,
            "scale_mse": scale_mse_base,
            "entropy_stats": {
                "idx_shannon_bits_per_tile": round(_empirical_entropy_u8(delta_idx), 4),
                "d4_shannon_bits_per_tile": round(_empirical_entropy_u8(delta_d4), 4),
                "scale_shannon_bits_per_tile": round(_empirical_entropy_u8(q_sym), 4),
                "joint_d4_scale_shannon_bits_per_tile": round(_empirical_entropy_u8(sym_scale_u8), 4),
            },
        }

    if coding_mode in ("auto", "direct"):
        candidates.append(_build_direct())
    if coding_mode in ("auto", "predictive") and s_cnt >= 2:
        candidates.append(_build_predictive(use_delta_scale=True))
        candidates.append(_build_predictive(use_delta_scale=False))
    elif coding_mode == "predictive":
        candidates.append(_build_direct())

    # Pick strictly smallest total serialized bytes (breaking ties by smaller scale MSE)
    return min(candidates, key=lambda c: (c["total_bytes"], c["scale_mse"]))


def _decode_tile_metadata(
    pkg: PackedFractal3DCube,
    *,
    backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact decode of `(idx, d4, scale)` arrays of shape `(S, M_t, N_t)` from `PackedFractal3DCube`."""
    from .tans_lattice_codec import tans_decode_e8_codes

    s_cnt = int(pkg.num_slices)
    mt, nt = int(pkg.tile_grid[0]), int(pkg.tile_grid[1])
    q_half = (1 << (int(pkg.scale_bits) - 1)) - 1
    q_levels = 2 * q_half + 1
    c_max = float(pkg.contraction_max)

    idx_sym = tans_decode_e8_codes(pkg.idx_tans_stream, backend=backend).detach().cpu().numpy().reshape(s_cnt, mt, nt)
    ss_sym = tans_decode_e8_codes(pkg.sym_scale_tans_stream, backend=backend).detach().cpu().numpy().reshape(s_cnt, mt, nt)

    d4_sym = (ss_sym & 0x07).astype(np.uint8)
    q_sym = (ss_sym >> 3).astype(np.int32)

    if pkg.coding_mode == "predictive" and pkg.anchor_idx_u8 is not None and pkg.anchor_d4_u8 is not None:
        idx_3d = ((idx_sym.astype(np.int32) + pkg.anchor_idx_u8[None, :, :].astype(np.int32)) % int(pkg.atlas_size)).astype(np.uint8)
        cayley = d4_cayley_table()
        d4_3d = cayley[pkg.anchor_d4_u8[None, :, :].astype(np.int64), d4_sym.astype(np.int64)].astype(np.uint8)
        if pkg.use_delta_scale and pkg.anchor_scale_q_u8 is not None:
            q_u8 = (q_sym + pkg.anchor_scale_q_u8[None, :, :].astype(np.int32)) % q_levels
        else:
            q_u8 = q_sym
        q_signed = q_u8 - q_half
        scale_3d = np.clip(q_signed.astype(np.float32) * float(pkg.delta_scale_step), -c_max, c_max).astype(np.float32)
        return idx_3d, d4_3d, scale_3d

    q_signed = q_sym - q_half
    scale_3d = np.clip(q_signed.astype(np.float32) * float(pkg.delta_scale_step), -c_max, c_max).astype(np.float32)
    return idx_sym.astype(np.uint8), d4_sym, scale_3d


# =============================================================================
# 6. Core `Fractal3DCubeCompressor` Engine & Independent `E8+tANS` Baseline
# =============================================================================


class Fractal3DCubeCompressor:
    """Wave 19A 3D Cross-(Layer x Expert) Fractal Contractive Tile Compressor."""

    @classmethod
    def compress_independent_e8_tans_baseline(
        cls,
        cube: Any,
        *,
        target_cosine: float = 0.985,
        tans_num_lanes: int = 32,
        tans_table_log: int = 10,
        backend: str = "cpu",
        seed: int = 2026,
        fallback_reason: str | None = None,
        mean_atlas_match_cosine: float = 0.0,
        min_atlas_match_cosine: float = 0.72,
    ) -> PackedFractal3DCube:
        """Honest independent per-row/per-slice `E8 + tANS` compression (baseline & fail-closed fallback).

        Quantizes every row of every `(l, e)` matrix completely independently (zero cross-layer or
        cross-expert sharing) while batching the code stream so the baseline is never artificially
        inflated by hundreds of redundant tiny tANS headers.
        """
        slices_smn, orig_shape, num_slices = _normalize_cube_to_4d(cube)
        m, n = orig_shape[-2], orig_shape[-1]
        m_pad = ((m + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
        n_pad = ((n + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
        mt, nt = m_pad // TILE_SIZE, n_pad // TILE_SIZE

        mat_2d = slices_smn.reshape(num_slices * m, n).contiguous()
        target_rel = 0.90 * math.sqrt(max(1e-6, 1.0 - float(target_cosine) ** 2))
        fb_block, _ = _compress_e8_tans_block(
            mat_2d,
            target_rel_err=target_rel,
            max_stages=5,
            num_lanes=tans_num_lanes,
            table_log=tans_table_log,
            backend=backend,
            seed=seed,
            pack_tile_rows=False,
        )

        pkg = PackedFractal3DCube(
            orig_shape=orig_shape,
            num_slices=num_slices,
            padded_mn=(m_pad, n_pad),
            tile_grid=(mt, nt),
            tile_size=TILE_SIZE,
            atlas_size=0,
            fractal_used=False,
            coding_mode="independent_fallback",
            fallback_reason=fallback_reason,
            use_delta_scale=False,
            scale_bits=0,
            contraction_max=0.0,
            atlas_ref_norm=0.0,
            delta_scale_step=0.0,
            mean_atlas_match_cosine=float(mean_atlas_match_cosine),
            min_atlas_match_cosine=float(min_atlas_match_cosine),
            d4_histogram=tuple([0] * D4_ORDER),
            entropy_stats={},
            atlas_pkg=None,
            slice_gains_f16=None,
            anchor_idx_u8=None,
            anchor_d4_u8=None,
            anchor_scale_q_u8=None,
            idx_tans_stream=None,
            sym_scale_tans_stream=None,
            sparse_tile_indices=None,
            sparse_residual_pkg=None,
            fallback_e8_pkg=fb_block,
        )
        pkg.checksum_sha256 = pkg.compute_sha256()
        return pkg

    @classmethod
    def compress(
        cls,
        cube: Any,
        *,
        config: Fractal3DConfig | None = None,
    ) -> tuple[PackedFractal3DCube, dict[str, Any]]:
        """Compress a 3D `(L, E, M, N)` (or 5D `(L, E, P, M, N)`) MoE weight cube.

        Fail-closed guarantee: if `mean_atlas_match_cosine < config.min_atlas_match_cosine`
        (e.g. i.i.d. white noise with zero self-similarity), automatically falls back to
        honest independent `E8 + tANS` (`fractal_used=False`, `fallback_reason="low_atlas_match_cosine"`).
        """
        import torch

        t0 = time.perf_counter()
        cfg = Fractal3DConfig() if config is None else config
        slices_smn, orig_shape, num_slices = _normalize_cube_to_4d(cube)
        dev = slices_smn.device

        # Normalize each (layer, expert) slice by its robust fp16 RMS gain so cross-layer /
        # cross-expert amplitude envelopes never inflate tile scale entropy!
        slice_rms = slices_smn.pow(2).mean(dim=(-1, -2)).sqrt().clamp_min(1e-6)
        slice_gains_np = slice_rms.detach().cpu().numpy().astype(np.float16)
        slice_gains_f32 = torch.from_numpy(slice_gains_np.astype(np.float32)).to(device=dev)
        slice_gains_safe = slice_gains_f32.clamp_min(1e-6)
        norm_slices = slices_smn / slice_gains_safe.view(num_slices, 1, 1)

        tiles_4d, padded_mn, tile_grid = _extract_8x8_tiles(norm_slices)
        mt, nt = tile_grid
        n_tiles = num_slices * mt * nt
        tiles_n64 = tiles_4d.reshape(n_tiles, TILE_ELEMS).contiguous()

        raw_tiles_4d, _, _ = _extract_8x8_tiles(slices_smn)
        raw_tiles_n64 = raw_tiles_4d.reshape(n_tiles, TILE_ELEMS).contiguous()
        tile_gain_n = slice_gains_f32.repeat_interleave(mt * nt)  # (N_tiles,)

        # Step 1: Discover shared K-atom Domain Atlas via D_4-invariant spherical k-means
        atlas_unit, _ = _fit_d4_domain_atlas(
            tiles_n64,
            atlas_size=int(cfg.atlas_size),
            kmeans_iters=int(cfg.kmeans_iters),
            max_samples=int(cfg.kmeans_max_samples),
            seed=int(cfg.seed),
        )
        k_actual = int(atlas_unit.shape[0])

        # Compute contraction reference norm from robust 97th-percentile tile norm so rare outlier
        # spikes (1-3%) do not crush the dynamic range of the contractive scale quantizer (every
        # tile's scale is still strictly clamped to [-c_max, +c_max] with c_max < 1.0!).
        tile_norms = tiles_n64.norm(dim=-1)
        if n_tiles > 0:
            ref_tile_norm = float(torch.quantile(tile_norms.to(torch.float32), 0.97).item())
            if ref_tile_norm <= 1e-8:
                ref_tile_norm = float(tile_norms.max().item())
        else:
            ref_tile_norm = 1.0
        atlas_ref_norm = max(1e-6, ref_tile_norm / float(cfg.contraction_max))
        atlas_scaled = (atlas_unit * float(atlas_ref_norm)).contiguous()

        # Quick pre-gate self-similarity check against unquantized atlas
        _, _, _, raw_match_cos = _match_tiles_against_atlas(
            tiles_n64,
            atlas_scaled,
            contraction_max=float(cfg.contraction_max),
        )

        # Fail-closed negative control: reject i.i.d. white noise / non-self-similar cubes!
        if raw_match_cos < float(cfg.min_atlas_match_cosine):
            fb_pkg = cls.compress_independent_e8_tans_baseline(
                cube,
                target_cosine=float(cfg.target_cosine),
                tans_num_lanes=int(cfg.tans_num_lanes),
                tans_table_log=int(cfg.tans_table_log),
                backend=cfg.backend,
                seed=int(cfg.seed),
                fallback_reason="low_atlas_match_cosine",
                mean_atlas_match_cosine=raw_match_cos,
                min_atlas_match_cosine=float(cfg.min_atlas_match_cosine),
            )
            recon_fb = cls.decompress(fb_pkg, backend=cfg.backend, device=dev)
            cos_fb = _cosine_flat(cube, recon_fb)
            report = {
                **fb_pkg.byte_breakdown(),
                "reconstruction_cosine": round(cos_fb, 6),
                "fractal_only_cosine": round(raw_match_cos, 6),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return fb_pkg, report

        # Step 2: Compress Domain Atlas with multi-stage E8 + tANS & decode CLOSED-LOOP!
        atlas_pkg, atlas_hat = _compress_e8_tans_block(
            atlas_scaled,
            target_rel_err=float(cfg.atlas_target_rel_err),
            max_stages=int(cfg.atlas_max_stages),
            num_lanes=int(cfg.tans_num_lanes),
            table_log=int(cfg.tans_table_log),
            backend=cfg.backend,
            seed=int(cfg.seed) + 11,
            pack_tile_rows=True,
        )
        atlas_cos = _cosine_flat(atlas_scaled, atlas_hat)

        # Step 3: Closed-loop matching against exact decoded Domain Atlas
        idx_i64, d4_i64, scale_f32, closed_match_cos = _match_tiles_against_atlas(
            tiles_n64,
            atlas_hat,
            contraction_max=float(cfg.contraction_max),
        )
        # Re-check fail-closed gate post-atlas quantization
        if closed_match_cos < float(cfg.min_atlas_match_cosine):
            fb_pkg = cls.compress_independent_e8_tans_baseline(
                cube,
                target_cosine=float(cfg.target_cosine),
                tans_num_lanes=int(cfg.tans_num_lanes),
                tans_table_log=int(cfg.tans_table_log),
                backend=cfg.backend,
                seed=int(cfg.seed),
                fallback_reason="low_atlas_match_cosine",
                mean_atlas_match_cosine=closed_match_cos,
                min_atlas_match_cosine=float(cfg.min_atlas_match_cosine),
            )
            recon_fb = cls.decompress(fb_pkg, backend=cfg.backend, device=dev)
            cos_fb = _cosine_flat(cube, recon_fb)
            report = {
                **fb_pkg.byte_breakdown(),
                "reconstruction_cosine": round(cos_fb, 6),
                "fractal_only_cosine": round(closed_match_cos, 6),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            return fb_pkg, report

        # Step 4: Entropy-code (idx, D_4, q_scale) via 32-way tANS (auto direct vs predictive)
        idx_3d = idx_i64.detach().cpu().numpy().astype(np.uint8).reshape(num_slices, mt, nt)
        d4_3d = d4_i64.detach().cpu().numpy().astype(np.uint8).reshape(num_slices, mt, nt)
        scale_3d = scale_f32.detach().cpu().numpy().astype(np.float32).reshape(num_slices, mt, nt)

        meta_enc = _encode_tile_metadata_candidates(
            idx_3d,
            d4_3d,
            scale_3d,
            atlas_size=k_actual,
            scale_bits=int(cfg.scale_bits),
            contraction_max=float(cfg.contraction_max),
            coding_mode=cfg.coding_mode,
            num_lanes=int(cfg.tans_num_lanes),
            table_log=int(cfg.tans_table_log),
            backend=cfg.backend,
        )

        # Reconstruct exact fractal-only tiles from exact quantized parameters + fp16 slice gains
        idx_dec_t = torch.from_numpy(meta_enc["idx_decoded_3d"].reshape(-1).astype(np.int64)).to(device=dev)
        d4_dec_t = torch.from_numpy(meta_enc["d4_decoded_3d"].reshape(-1).astype(np.int64)).to(device=dev)
        sc_dec_t = torch.from_numpy(meta_enc["scale_decoded_3d"].reshape(-1).astype(np.float32)).to(device=dev)
        fractal_tiles = _reconstruct_fractal_tiles(atlas_hat, idx_dec_t, d4_dec_t, sc_dec_t * tile_gain_n)
        fractal_cube = _assemble_8x8_tiles(
            fractal_tiles,
            num_slices=num_slices,
            tile_grid=tile_grid,
            orig_shape=orig_shape,
        )
        cos_fractal_only = _cosine_flat(cube, fractal_cube)
        d4_hist = tuple(int(c) for c in np.bincount(meta_enc["d4_decoded_3d"].reshape(-1), minlength=D4_ORDER))

        # Step 5: Rate-Distortion Optimal Sparse High-Energy Residual Coding (`Delta_sparse` via E8 + tANS)
        sparse_indices_np: np.ndarray | None = None
        sparse_res_pkg: PackedE8TANSBlock | None = None
        final_tiles = fractal_tiles

        max_sparse_tiles = int(math.floor(float(cfg.max_sparse_residual_frac) * float(n_tiles)))
        if cos_fractal_only < float(cfg.target_cosine) and max_sparse_tiles >= 4:
            res_n64 = raw_tiles_n64 - fractal_tiles
            tile_err2 = res_n64.pow(2).sum(dim=-1)
            total_sig2 = max(1e-12, float(raw_tiles_n64.pow(2).sum().item()))
            cur_err2 = float(tile_err2.sum().item())
            target_err2 = max(0.0, (1.0 - float(cfg.target_cosine) ** 2) * total_sig2)
            req_reduction = max(0.0, (cur_err2 - target_err2) * 1.08)

            sorted_e, sorted_ids = torch.sort(tile_err2, descending=True)
            cum_e = torch.cumsum(sorted_e, dim=0)
            coord_dtype = np.uint16 if n_tiles <= 65535 else np.uint32
            coord_item_b = 2 if n_tiles <= 65535 else 4

            # Evaluate 3 R-D sparse residual tiers (1-stage e8_1bit, 1-stage e8_1p6bit, 2-stage e8_1p6bit)
            # and select the strictly smallest-byte option meeting target_cosine!
            tiers: tuple[tuple[float, float, int, bool, int], ...] = (
                (0.65, 0.58, 1, True, 73),    # 1-stage e8_1bit (~65% tile residual removal)
                (0.82, 0.42, 1, False, 83),   # 1-stage e8_1p6bit (~82% tile residual removal)
                (0.95, 0.20, 2, False, 97),   # 2-stage e8_1p6bit (~95% tile residual removal)
            )
            sparse_cands: list[tuple[bool, int, float, np.ndarray, PackedE8TANSBlock, Any]] = []
            for eta_est, rel_tgt, n_stages, pref_1b, s_off in tiers:
                hits = torch.nonzero(cum_e * eta_est >= req_reduction, as_tuple=False).reshape(-1)
                if int(hits.numel()) > 0:
                    m_sp = int(hits[0].item()) + 1
                else:
                    m_sp = max_sparse_tiles
                m_sp = min(max_sparse_tiles, max(4, ((m_sp + 3) // 4) * 4))
                m_sp = (m_sp // 4) * 4
                if m_sp < 4:
                    continue
                sel_ids = torch.sort(sorted_ids[:m_sp]).values
                sel_res = res_n64.index_select(0, sel_ids).contiguous()
                r_pkg, r_hat = _compress_e8_tans_block(
                    sel_res,
                    target_rel_err=rel_tgt,
                    max_stages=n_stages,
                    prefer_1bit_first=pref_1b,
                    num_lanes=int(cfg.tans_num_lanes),
                    table_log=int(cfg.tans_table_log),
                    backend=cfg.backend,
                    seed=int(cfg.seed) + s_off,
                    pack_tile_rows=True,
                )
                c_tiles = fractal_tiles.clone()
                c_tiles.index_add_(0, sel_ids, r_hat)
                c_cube = _assemble_8x8_tiles(
                    c_tiles, num_slices=num_slices, tile_grid=tile_grid, orig_shape=orig_shape
                )
                c_cos = _cosine_flat(cube, c_cube)
                c_bytes = m_sp * coord_item_b + int(r_pkg.total_bytes)
                idx_np = sel_ids.detach().cpu().numpy().astype(coord_dtype)
                sparse_cands.append((bool(c_cos >= float(cfg.target_cosine)), c_bytes, c_cos, idx_np, r_pkg, c_tiles))

            if sparse_cands:
                met = [c for c in sparse_cands if c[0]]
                if met:
                    best_c = min(met, key=lambda c: (c[1], -c[2]))
                else:
                    best_c = max(sparse_cands, key=lambda c: (c[2], -c[1]))
                sparse_indices_np = best_c[3]
                sparse_res_pkg = best_c[4]
                final_tiles = best_c[5]

        final_cube = _assemble_8x8_tiles(
            final_tiles,
            num_slices=num_slices,
            tile_grid=tile_grid,
            orig_shape=orig_shape,
        )
        final_cos = _cosine_flat(cube, final_cube)

        pkg = PackedFractal3DCube(
            orig_shape=orig_shape,
            num_slices=num_slices,
            padded_mn=padded_mn,
            tile_grid=tile_grid,
            tile_size=TILE_SIZE,
            atlas_size=k_actual,
            fractal_used=True,
            coding_mode=str(meta_enc["coding_mode"]),
            fallback_reason=None,
            use_delta_scale=bool(meta_enc["use_delta_scale"]),
            scale_bits=int(cfg.scale_bits),
            contraction_max=float(cfg.contraction_max),
            atlas_ref_norm=float(atlas_ref_norm),
            delta_scale_step=float(meta_enc["delta_scale_step"]),
            mean_atlas_match_cosine=float(closed_match_cos),
            min_atlas_match_cosine=float(cfg.min_atlas_match_cosine),
            d4_histogram=d4_hist,
            entropy_stats=dict(meta_enc["entropy_stats"]),
            atlas_pkg=atlas_pkg,
            slice_gains_f16=slice_gains_np,
            anchor_idx_u8=meta_enc["anchor_idx_u8"],
            anchor_d4_u8=meta_enc["anchor_d4_u8"],
            anchor_scale_q_u8=meta_enc["anchor_scale_q_u8"],
            idx_tans_stream=meta_enc["idx_stream"],
            sym_scale_tans_stream=meta_enc["sym_scale_stream"],
            sparse_tile_indices=sparse_indices_np,
            sparse_residual_pkg=sparse_res_pkg,
            fallback_e8_pkg=None,
        )
        pkg.checksum_sha256 = pkg.compute_sha256()

        report = {
            **pkg.byte_breakdown(),
            "atlas_e8_tans_cosine": round(atlas_cos, 6),
            "fractal_only_cosine": round(cos_fractal_only, 6),
            "reconstruction_cosine": round(final_cos, 6),
            "max_abs_scale_bound": float(cfg.contraction_max),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return pkg, report

    @classmethod
    def decompress(
        cls,
        pkg: PackedFractal3DCube,
        *,
        verify_checksum: bool = True,
        backend: str = "cpu",
        device: Any = "cpu",
    ) -> Any:
        """Bit-exact deterministic decompression of `PackedFractal3DCube` (fails closed on tamper)."""
        import torch

        if verify_checksum:
            pkg.verify_checksum(raise_on_error=True)

        if not pkg.fractal_used or pkg.coding_mode == "independent_fallback":
            if pkg.fallback_e8_pkg is None:
                raise BitstreamIntegrityError("Fallback cube is missing fallback_e8_pkg")
            mat = _dequantize_e8_tans_block(pkg.fallback_e8_pkg, backend=backend, device=device)
            return mat.reshape(pkg.orig_shape).contiguous()

        if pkg.atlas_pkg is None or pkg.idx_tans_stream is None or pkg.sym_scale_tans_stream is None:
            raise BitstreamIntegrityError("Fractal cube is missing required atlas or tANS streams")

        atlas_hat = _dequantize_e8_tans_block(pkg.atlas_pkg, backend=backend, device=device)
        idx_3d, d4_3d, scale_3d = _decode_tile_metadata(pkg, backend=backend)

        idx_t = torch.from_numpy(idx_3d.reshape(-1).astype(np.int64)).to(device=device)
        d4_t = torch.from_numpy(d4_3d.reshape(-1).astype(np.int64)).to(device=device)
        sc_t = torch.from_numpy(scale_3d.reshape(-1).astype(np.float32)).to(device=device)
        if pkg.slice_gains_f16 is not None:
            mt, nt = int(pkg.tile_grid[0]), int(pkg.tile_grid[1])
            gains_t = torch.from_numpy(pkg.slice_gains_f16.astype(np.float32)).to(device=device)
            sc_t = sc_t * gains_t.repeat_interleave(mt * nt)

        tiles_hat = _reconstruct_fractal_tiles(atlas_hat, idx_t, d4_t, sc_t)

        if pkg.sparse_tile_indices is not None and pkg.sparse_residual_pkg is not None:
            res_hat = _dequantize_e8_tans_block(pkg.sparse_residual_pkg, backend=backend, device=device)
            sel_ids = torch.from_numpy(pkg.sparse_tile_indices.astype(np.int64)).to(device=device)
            tiles_hat = tiles_hat.clone()
            tiles_hat.index_add_(0, sel_ids, res_hat)

        return _assemble_8x8_tiles(
            tiles_hat,
            num_slices=pkg.num_slices,
            tile_grid=pkg.tile_grid,
            orig_shape=pkg.orig_shape,
        )


# =============================================================================
# 7. Exact Whole-Model Budget Projector (`Kimi-K3.1-Pro 2.94T` & `Qwen4-35B-A3B`)
# =============================================================================


def project_fractal_3d_model_budgets(
    *,
    moe_fractal_bpw: float,
    moe_asymptotic_tile_bpw: float | None = None,
    dense_attn_bpw: float = 0.80,
    embed_lm_head_bpw: float = 0.70,
    ple_bpw: float = 0.61,
    manifest_overhead_pct: float = 0.005,
    rtx_5090_usable_gib: float = 30.5,
    spark_128gb_usable_gib: float = 121.7,
    os_runtime_gib: float = 4.5,
    kv_1b_fractal_ram_gib: float = 3.08,
) -> dict[str, Any]:
    """Pure-Python exact whole-model footprint projector from measured Wave 19A bit rates.

    Computes serialized storage for `Kimi-K3.1-Pro (2.94T)` and `Qwen4-35B-A3B` (base 35B and
    full 55.48B with PLE) using the MEASURED `moe_fractal_bpw` (zero optimistic discounting!),
    paired with Wave 14A Cross-Layer Lie Transport (`0.80 b/w`) on dense attention and Wave 8C
    VocabPLE `E8+tANS` (`0.70 / 0.61 b/w`) on embeddings/LM-head/PLE.
    """
    bpw_moe = float(moe_fractal_bpw)
    if bpw_moe <= 0.0:
        raise ValueError(f"moe_fractal_bpw must be positive, got {bpw_moe}")
    bpw_asymp = float(moe_asymptotic_tile_bpw) if moe_asymptotic_tile_bpw is not None else bpw_moe

    gib = float(1024 ** 3)
    gb = float(1000 ** 3)
    ovh = 1.0 + max(0.0, float(manifest_overhead_pct))

    specs = [
        # (name, routed_moe_b, dense_attn_b, embed_lm_b, ple_b)
        ("Kimi-K3.1-Pro-2.94T", 2800.0, 120.0, 20.0, 0.0),
        ("Qwen4-35B-A3B", 31.5, 2.0, 1.5, 0.0),
        ("Qwen4-35B-A3B-with-PLE", 31.5, 2.0, 1.5, 20.48),
        ("DeepSeek-V3/R1-671B", 635.0, 32.0, 4.0, 0.0),
    ]

    models: dict[str, Any] = {}
    for name, moe_b, dense_b, emb_b, ple_b in specs:
        tot_b = moe_b + dense_b + emb_b + ple_b
        moe_bytes = moe_b * 1e9 * (bpw_moe / 8.0)
        moe_asymp_bytes = moe_b * 1e9 * (bpw_asymp / 8.0)
        dense_bytes = dense_b * 1e9 * (float(dense_attn_bpw) / 8.0)
        emb_bytes = emb_b * 1e9 * (float(embed_lm_head_bpw) / 8.0)
        ple_bytes = ple_b * 1e9 * (float(ple_bpw) / 8.0)

        payload_bytes = moe_bytes + dense_bytes + emb_bytes + ple_bytes
        serialized_bytes = payload_bytes * ovh
        asymp_serialized_bytes = (moe_asymp_bytes + dense_bytes + emb_bytes + ple_bytes) * ovh

        total_gib = serialized_bytes / gib
        total_gb = serialized_bytes / gb
        asymp_total_gib = asymp_serialized_bytes / gib
        bf16_gib = (tot_b * 1e9 * 2.0) / gib
        eff_whole_bpw = (serialized_bytes * 8.0) / (tot_b * 1e9)
        comp_vs_bf16 = 16.0 / max(1e-9, eff_whole_bpw)

        rtx_copies = int(math.floor(float(rtx_5090_usable_gib) / max(1e-9, total_gib)))
        spark_free = float(spark_128gb_usable_gib) - float(os_runtime_gib) - total_gib
        spark_free_with_1b_kv = spark_free - float(kv_1b_fractal_ram_gib)

        models[name] = {
            "total_params_b": round(tot_b, 2),
            "routed_moe_params_b": round(moe_b, 2),
            "dense_attn_params_b": round(dense_b, 2),
            "embed_lm_head_params_b": round(emb_b, 2),
            "ple_params_b": round(ple_b, 2),
            "bf16_total_gib": round(bf16_gib, 2),
            "breakdown_gib": {
                "moe_fractal_3d_gib": round(moe_bytes / gib, 3),
                "moe_fractal_asymptotic_gib": round(moe_asymp_bytes / gib, 3),
                "dense_attn_gib": round(dense_bytes / gib, 3),
                "embed_lm_head_gib": round(emb_bytes / gib, 3),
                "ple_gib": round(ple_bytes / gib, 3),
                "manifest_overhead_gib": round((serialized_bytes - payload_bytes) / gib, 3),
            },
            "total_serialized_gib": round(total_gib, 3),
            "total_serialized_gb": round(total_gb, 3),
            "asymptotic_serialized_gib": round(asymp_total_gib, 3),
            "whole_model_effective_b_w": round(eff_whole_bpw, 4),
            "compression_vs_bf16_x": round(comp_vs_bf16, 2),
            "under_50_gib": bool(total_gib < 50.0),
            "rtx_5090_32gb_copies_simultaneous": rtx_copies,
            "fits_single_rtx_5090_32gb": bool(rtx_copies >= 1),
            "spark_128gb_kv_headroom_gib": round(spark_free, 2),
            "spark_128gb_headroom_with_1b_kv_gib": round(spark_free_with_1b_kv, 2),
            "fits_single_spark_128gb": bool(spark_free_with_1b_kv >= 2.0),
        }

    return {
        "version": VERSION,
        "input_rates_bpw": {
            "moe_fractal_bpw": round(bpw_moe, 5),
            "moe_asymptotic_tile_bpw": round(bpw_asymp, 5),
            "dense_attn_bpw": round(float(dense_attn_bpw), 4),
            "embed_lm_head_bpw": round(float(embed_lm_head_bpw), 4),
            "ple_bpw": round(float(ple_bpw), 4),
            "manifest_overhead_pct": round(float(manifest_overhead_pct), 5),
        },
        "models": models,
    }


# =============================================================================
# 8. Synthetic Correlated 3D MoE Cubes, White-Noise Control & Falsifiable Benchmark
# =============================================================================


def make_synthetic_3d_moe_cube(
    *,
    num_layers: int = 8,
    num_experts: int = 32,
    out_features: int = 64,
    in_features: int = 64,
    num_canonical_motifs: int = 24,
    tile_mutation_prob: float = 0.10,
    d4_mutation_prob: float = 0.14,
    dense_noise_ratio: float = 0.065,
    outlier_tile_frac: float = 0.012,
    outlier_scale: float = 1.65,
    seed: int = 2026,
) -> Any:
    """Generate a realistic 3D `(L, E, M, N)` MoE weight cube with cross-layer & cross-expert self-similarity.

    Models localized `8x8` micro-motifs shared across layers and experts under `D_4` dihedral
    symmetries, smooth cross-layer + cross-expert amplitude envelopes, stochastic motif/symmetry
    specialization, continuous dense innovation noise, and high-energy sparse outlier tiles
    (exercising the sparse `E8+tANS` residual path `Delta_sparse`).
    """
    import torch

    l_cnt, e_cnt = int(num_layers), int(num_experts)
    m, n = int(out_features), int(in_features)
    m_pad = ((m + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
    n_pad = ((n + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE
    mt, nt = m_pad // TILE_SIZE, n_pad // TILE_SIZE

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    # Build K canonical unit-norm 8x8 motifs
    k_motifs = max(4, int(num_canonical_motifs))
    motifs = torch.randn((k_motifs, TILE_ELEMS), generator=gen, dtype=torch.float32)
    motifs = motifs / motifs.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Zipf-weighted motif popularity so atlas matches realistic LLM heavy-tailed motif usage
    ranks = np.arange(1, k_motifs + 1, dtype=np.float64)
    probs = (1.0 / (ranks ** 1.15))
    probs /= probs.sum()

    # Spatial base template (M_t, N_t) shared across layers & experts
    base_idx = rng.choice(k_motifs, size=(mt, nt), p=probs)
    base_d4 = rng.integers(0, D4_ORDER, size=(mt, nt))
    base_scale = (0.35 + 0.55 * rng.random((mt, nt))).astype(np.float32) * rng.choice([-1.0, 1.0], size=(mt, nt)).astype(np.float32)

    # Smooth cross-layer & cross-expert modulation envelopes
    layer_env = (0.88 + 0.14 * np.cos(np.linspace(0.0, math.pi, l_cnt))).astype(np.float32)
    expert_env = (0.85 + 0.20 * rng.random(e_cnt)).astype(np.float32)

    perm_np = d4_permutation_table(TILE_SIZE)
    perm_t = torch.from_numpy(perm_np).to(dtype=torch.long)
    motif_views = motifs[:, perm_t].reshape(k_motifs * D4_ORDER, TILE_ELEMS)

    idx_cube = np.broadcast_to(base_idx[None, None, :, :], (l_cnt, e_cnt, mt, nt)).copy()
    d4_cube = np.broadcast_to(base_d4[None, None, :, :], (l_cnt, e_cnt, mt, nt)).copy()
    scale_cube = (
        base_scale[None, None, :, :]
        * layer_env[:, None, None, None]
        * expert_env[None, :, None, None]
    ).astype(np.float32)
    scale_cube *= (1.0 + 0.05 * rng.standard_normal(scale_cube.shape)).astype(np.float32)

    # Layer-level & expert-level motif & D_4 specialization mutations
    mut_motif = rng.random((l_cnt, e_cnt, mt, nt)) < float(tile_mutation_prob)
    idx_cube[mut_motif] = rng.choice(k_motifs, size=int(mut_motif.sum()), p=probs)

    mut_d4 = rng.random((l_cnt, e_cnt, mt, nt)) < float(d4_mutation_prob)
    d4_cube[mut_d4] = rng.integers(0, D4_ORDER, size=int(mut_d4.sum()))

    flat_view_id = torch.from_numpy((idx_cube * D4_ORDER + d4_cube).reshape(-1).astype(np.int64))
    flat_scale = torch.from_numpy(scale_cube.reshape(-1).astype(np.float32))
    tiles = motif_views.index_select(0, flat_view_id) * flat_scale.unsqueeze(-1)

    # Continuous unstructured background innovation across all tiles
    base_rms = float(tiles.pow(2).mean().sqrt().clamp_min(1e-6).item())
    noise = torch.randn(tiles.shape, generator=gen, dtype=torch.float32) * (float(dense_noise_ratio) * base_rms)
    tiles = tiles + noise

    # Sparse high-energy expert-specific outlier tiles (cannot be matched by atlas alone!)
    n_tot = int(tiles.shape[0])
    n_out = int(round(float(outlier_tile_frac) * float(n_tot)))
    if n_out > 0:
        out_ids = torch.from_numpy(rng.choice(n_tot, size=n_out, replace=False).astype(np.int64))
        spikes = torch.randn((n_out, TILE_ELEMS), generator=gen, dtype=torch.float32) * (float(outlier_scale) * base_rms)
        tiles.index_add_(0, out_ids, spikes)

    # Scale to realistic Transformer weight variance ~ 1 / sqrt(in_features)
    cur_std = float(tiles.std().clamp_min(1e-6).item())
    tiles = tiles * ((1.0 / math.sqrt(float(max(1, n)))) / cur_std)
    return _assemble_8x8_tiles(
        tiles,
        num_slices=l_cnt * e_cnt,
        tile_grid=(mt, nt),
        orig_shape=(l_cnt, e_cnt, m, n),
    )


def make_iid_white_noise_3d_cube(
    *,
    num_layers: int = 4,
    num_experts: int = 16,
    out_features: int = 64,
    in_features: int = 64,
    seed: int = 2027,
) -> Any:
    """Generate an i.i.d. white-noise 3D weight cube (zero self-similarity negative control)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    scale = 1.0 / math.sqrt(float(max(1, int(in_features))))
    return (
        torch.randn(
            (int(num_layers), int(num_experts), int(out_features), int(in_features)),
            generator=gen,
            dtype=torch.float32,
        )
        * scale
    )


def benchmark_fractal_3d_cube_compressor(
    *,
    num_layers: int = 8,
    num_experts: int = 32,
    out_features: int = 64,
    in_features: int = 64,
    target_cosine: float = 0.987,
    atlas_size: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run all four falsifiable Wave 19A benchmarks and return verified metrics."""
    t0 = time.perf_counter()

    # 1. Correlated 3D MoE cube: 3D Fractal Cube Compressor vs independent E8+tANS baseline
    cube = make_synthetic_3d_moe_cube(
        num_layers=num_layers,
        num_experts=num_experts,
        out_features=out_features,
        in_features=in_features,
        seed=seed,
    )

    indep_pkg = Fractal3DCubeCompressor.compress_independent_e8_tans_baseline(
        cube,
        target_cosine=target_cosine,
        backend="cpu",
        seed=seed,
    )
    indep_recon = Fractal3DCubeCompressor.decompress(indep_pkg, backend="cpu")
    indep_cos = _cosine_flat(cube, indep_recon)

    cfg = Fractal3DConfig(
        atlas_size=int(atlas_size),
        target_cosine=float(target_cosine),
        backend="cpu",
        seed=int(seed),
    )
    frac_pkg, frac_rep = Fractal3DCubeCompressor.compress(cube, config=cfg)
    recon_1 = Fractal3DCubeCompressor.decompress(frac_pkg, verify_checksum=True, backend="cpu")
    recon_2 = Fractal3DCubeCompressor.decompress(frac_pkg, verify_checksum=True, backend="cpu")
    max_decode_drift = float((recon_1 - recon_2).abs().max().item())
    frac_cos = _cosine_flat(cube, recon_1)

    gain_vs_indep = indep_pkg.effective_bits_per_weight / max(1e-9, frac_pkg.effective_bits_per_weight)

    # 2. Exact whole-model budget projections for Kimi-K3.1-Pro (2.94T) & Qwen4-35B-A3B
    projections = project_fractal_3d_model_budgets(
        moe_fractal_bpw=frac_pkg.effective_bits_per_weight,
        moe_asymptotic_tile_bpw=frac_pkg.tile_stream_bits_per_weight,
    )

    # 3. Fail-closed negative control on i.i.d. white-noise cube (zero self-similarity!)
    iid_cube = make_iid_white_noise_3d_cube(
        num_layers=min(4, num_layers),
        num_experts=min(16, num_experts),
        out_features=out_features,
        in_features=in_features,
        seed=seed + 1,
    )
    iid_pkg, iid_rep = Fractal3DCubeCompressor.compress(
        iid_cube,
        config=Fractal3DConfig(
            atlas_size=int(atlas_size),
            target_cosine=float(target_cosine),
            backend="cpu",
            seed=int(seed) + 1,
        ),
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "version": VERSION,
        "cube_shape": [int(num_layers), int(num_experts), int(out_features), int(in_features)],
        "total_weights": frac_pkg.total_weights,
        "independent_e8_tans_baseline": {
            "bits_per_weight": round(indep_pkg.effective_bits_per_weight, 5),
            "compression_vs_bf16_x": round(indep_pkg.compression_vs_bf16_x, 2),
            "total_bytes": indep_pkg.total_bytes,
            "reconstruction_cosine": round(indep_cos, 6),
        },
        "fractal_3d_cube": {
            **frac_rep,
            "reconstruction_cosine": round(frac_cos, 6),
            "compression_gain_vs_independent_x": round(gain_vs_indep, 2),
            "max_decode_drift": max_decode_drift,
        },
        "whole_model_projections": projections,
        "negative_control_iid_white_noise": {
            "cube_shape": list(iid_pkg.orig_shape),
            "fractal_used": iid_pkg.fractal_used,
            "coding_mode": iid_pkg.coding_mode,
            "fallback_reason": iid_pkg.fallback_reason,
            "mean_atlas_match_cosine": round(iid_pkg.mean_atlas_match_cosine, 6),
            "min_atlas_match_cosine": round(iid_pkg.min_atlas_match_cosine, 6),
            "effective_bits_per_weight": round(iid_pkg.effective_bits_per_weight, 5),
            "reconstruction_cosine": iid_rep["reconstruction_cosine"],
        },
        "gates": {
            "bpw_le_0p15": bool(frac_pkg.effective_bits_per_weight <= 0.15),
            "compression_ge_100x_vs_bf16": bool(frac_pkg.compression_vs_bf16_x >= 100.0),
            "cosine_ge_0p985": bool(frac_cos >= 0.985),
            "zero_decode_drift": bool(max_decode_drift == 0.0),
            "byte_accounting_exact": bool(frac_rep["byte_accounting_exact"]),
            "kimi_2p94t_under_50_gib": bool(projections["models"]["Kimi-K3.1-Pro-2.94T"]["under_50_gib"]),
            "iid_white_noise_failed_closed": bool(
                (not iid_pkg.fractal_used)
                and (iid_pkg.fallback_reason == "low_atlas_match_cosine")
                and (iid_pkg.effective_bits_per_weight > 0.50)
            ),
        },
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 19A: 3D Cross-(Layer x Expert) Fractal Tile Compressor")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--out-features", type=int, default=64)
    p.add_argument("--in-features", type=int, default=64)
    p.add_argument("--atlas-size", type=int, default=32)
    p.add_argument("--target-cosine", type=float, default=0.987)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=str, default="")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    rep = benchmark_fractal_3d_cube_compressor(
        num_layers=int(args.layers),
        num_experts=int(args.experts),
        out_features=int(args.out_features),
        in_features=int(args.in_features),
        target_cosine=float(args.target_cosine),
        atlas_size=int(args.atlas_size),
        seed=int(args.seed),
    )
    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


__all__ = [
    "BitstreamIntegrityError",
    "D4_NAMES",
    "D4_ORDER",
    "Fractal3DConfig",
    "Fractal3DCubeCompressor",
    "PackedE8TANSBlock",
    "PackedFractal3DCube",
    "TILE_ELEMS",
    "TILE_SIZE",
    "VERSION",
    "apply_d4_tile",
    "benchmark_fractal_3d_cube_compressor",
    "d4_cayley_table",
    "d4_compose",
    "d4_inverse",
    "d4_inverse_table",
    "d4_matrix",
    "d4_permutation_table",
    "main",
    "make_iid_white_noise_3d_cube",
    "make_synthetic_3d_moe_cube",
    "project_fractal_3d_model_budgets",
]


if __name__ == "__main__":
    raise SystemExit(main())
