"""Tile-major ("coalesced") layout for E8 2-bit cold-tier code tensors.  NumPy only; NOT wired into the runtime.

Today's cold codes are row-major per expert: ``[E, rows * bper] uint16`` where element ``row * bper + v`` is the 16-bit code of
8-weight block ``v`` of output row ``row`` (rows = 512 for gate/up, 2048 for down; bper = K / 8 = 256 / 64).  The GEMV kernels
read one code per lane with lanes one row (``bper * 2`` bytes) apart, which caps DRAM reads at ~0.53 of the coalesced peak
(GB10 G5c: 123-132 GB/s vs 245 GB/s).

Tile-major layout (pure permutation, zero extra bytes after padding to the tile grid)::

    [row_tile (rows/T)] [block_group (bper/G)] [row_in_tile (T)] [code_in_group (G)]        (uint16)

With G = 8 each lane owns 16 contiguous bytes (8 consecutive blocks of its row) and a warp of 32 consecutive rows reads 512
contiguous bytes per step.  Padding (rows -> multiple of T, bper -> multiple of G) uses ``pad_code`` and is stripped on unpack;
kernels never read padded blocks because they loop ``v < bper``.

API: ``repack_tile_major``, ``unpack_tile_major``, ``tile_major_flat_index``, ``padded_dims``, ``sector_efficiency``.
"""
from __future__ import annotations

import numpy as np

DEFAULT_TILE_M = 128
DEFAULT_GROUP = 8


def padded_dims(rows: int, bper: int, tile_m: int = DEFAULT_TILE_M, group: int = DEFAULT_GROUP) -> tuple[int, int, int, int]:
    """Return (n_tiles, n_groups, rows_padded, bper_padded)."""
    if rows <= 0 or bper <= 0 or tile_m <= 0 or group <= 0:
        raise ValueError("rows, bper, tile_m, group must be positive")
    n_tiles = -(-rows // tile_m)
    n_groups = -(-bper // group)
    return n_tiles, n_groups, n_tiles * tile_m, n_groups * group


def _as_3d(codes: np.ndarray, rows: int, bper: int) -> tuple[np.ndarray, tuple[int, ...]]:
    a = np.asarray(codes)
    if a.dtype not in (np.uint16, np.int16):
        raise TypeError(f"codes must be uint16/int16, got {a.dtype}")
    if a.shape[-1] == rows * bper:
        lead = a.shape[:-1]
        return a.reshape((-1, rows, bper)), lead
    if a.ndim >= 2 and a.shape[-2:] == (rows, bper):
        lead = a.shape[:-2]
        return a.reshape((-1, rows, bper)), lead
    raise ValueError(f"cannot interpret shape {a.shape} as (..., {rows * bper}) or (..., {rows}, {bper})")


def repack_tile_major(codes: np.ndarray, rows: int, bper: int, tile_m: int = DEFAULT_TILE_M, group: int = DEFAULT_GROUP,
                      pad_code: int = 0) -> np.ndarray:
    """Row-major ``(..., rows*bper)`` (or ``(..., rows, bper)``) -> tile-major ``(..., n_tiles*n_groups*tile_m*group)``, same dtype."""
    a3, lead = _as_3d(codes, rows, bper)
    n_tiles, n_groups, rows_p, bper_p = padded_dims(rows, bper, tile_m, group)
    if (rows_p, bper_p) != (rows, bper):
        buf = np.full((a3.shape[0], rows_p, bper_p), pad_code, dtype=a3.dtype)
        buf[:, :rows, :bper] = a3
        a3 = buf
    t = a3.reshape(a3.shape[0], n_tiles, tile_m, n_groups, group).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(t).reshape(lead + (n_tiles * n_groups * tile_m * group,))


def unpack_tile_major(packed: np.ndarray, rows: int, bper: int, tile_m: int = DEFAULT_TILE_M, group: int = DEFAULT_GROUP) -> np.ndarray:
    """Inverse of :func:`repack_tile_major`; returns row-major ``(..., rows*bper)`` with padding removed."""
    n_tiles, n_groups, rows_p, bper_p = padded_dims(rows, bper, tile_m, group)
    p = np.asarray(packed)
    if p.shape[-1] != n_tiles * n_groups * tile_m * group:
        raise ValueError(f"packed last dim {p.shape[-1]} != {n_tiles * n_groups * tile_m * group}")
    lead = p.shape[:-1]
    t = p.reshape((-1, n_tiles, n_groups, tile_m, group)).transpose(0, 1, 3, 2, 4)
    a = np.ascontiguousarray(t).reshape(-1, rows_p, bper_p)[:, :rows, :bper]
    return np.ascontiguousarray(a).reshape(lead + (rows * bper,))


def tile_major_flat_index(row, v, rows: int, bper: int, tile_m: int = DEFAULT_TILE_M, group: int = DEFAULT_GROUP):
    """Flat element index (per expert) of the code of (row, block v) in the tile-major layout (vectorised; this is what a kernel computes)."""
    n_tiles, n_groups, _, _ = padded_dims(rows, bper, tile_m, group)
    row = np.asarray(row, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    return (((row // tile_m) * n_groups + v // group) * tile_m + row % tile_m) * group + v % group


def sector_efficiency(byte_addrs: np.ndarray, bytes_per_lane: int, sector: int = 32) -> float:
    """Useful bytes / fetched bytes for ONE warp-wide load (``byte_addrs``: start address of each lane's load).  1.0 = perfectly coalesced."""
    a = np.asarray(byte_addrs, dtype=np.int64)
    sectors = set()
    for s in a.tolist():
        for b in range(s // sector, (s + bytes_per_lane - 1) // sector + 1):
            sectors.add(b)
    return float(len(a) * bytes_per_lane) / float(len(sectors) * sector)
