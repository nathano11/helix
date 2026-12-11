"""CPU-only tests for the tile-major ("coalesced") E8 cold-code layout (`qwen_learning.e8_code_layout`; not wired into the runtime).

Proves: bit-exact round trip on random codes (aligned and ragged shapes, several tile/group sizes), on REAL cold-tier code tensors
from the compressed Qwen4 checkpoint when it is present (read-only, 3 tensors), that the repack is a pure permutation, that the
index formula a kernel would use addresses the right element, and why it coalesces (sector efficiency 1.0 vs 0.5 for 16 B lanes).
"""
from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

import numpy as np

from qwen_learning.e8_code_layout import (padded_dims, repack_tile_major, sector_efficiency, tile_major_flat_index,
                                          unpack_tile_major)

REPO = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("HELIX_TEST_E8_CKPT", REPO / "state" / "compressed" / "Qwen4-35B-A3B-E8-IQHQ"))


class TestLayoutRandom(unittest.TestCase):
    def test_roundtrip_random_shapes(self):
        rng = np.random.default_rng(1)
        for rows, bper, tile, group in [(512, 256, 128, 8), (2048, 64, 128, 8), (512, 256, 32, 8), (64, 16, 16, 4), (100, 13, 32, 8),
                                        (1, 1, 128, 8), (130, 9, 64, 8)]:
            for dtype in (np.uint16, np.int16):
                a = rng.integers(0, 65536, size=(3, rows * bper), dtype=np.uint32).astype(np.uint16).view(dtype) if dtype == np.int16 \
                    else rng.integers(0, 65536, size=(3, rows * bper), dtype=np.uint16)
                p = repack_tile_major(a, rows, bper, tile, group)
                nt, ng, rp, bp = padded_dims(rows, bper, tile, group)
                self.assertEqual(p.shape, (3, nt * ng * tile * group))
                self.assertEqual(p.dtype, a.dtype)
                u = unpack_tile_major(p, rows, bper, tile, group)
                self.assertTrue(np.array_equal(u, a), (rows, bper, tile, group, dtype))

    def test_accepts_3d_and_1d(self):
        rng = np.random.default_rng(2)
        a = rng.integers(0, 65536, size=(4, 64, 16), dtype=np.uint16)
        p3 = repack_tile_major(a, 64, 16, 32, 8)
        p2 = repack_tile_major(a.reshape(4, -1), 64, 16, 32, 8)
        self.assertTrue(np.array_equal(p3, p2))
        a1 = a[0].reshape(-1)
        self.assertTrue(np.array_equal(unpack_tile_major(repack_tile_major(a1, 64, 16, 32, 8), 64, 16, 32, 8), a1))

    def test_pure_permutation_when_aligned(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 65536, size=(2, 256 * 32), dtype=np.uint16)
        p = repack_tile_major(a, 256, 32, 64, 8)
        self.assertEqual(p.size, a.size)                       # zero extra bytes when the shape is tile-aligned
        self.assertTrue(np.array_equal(np.sort(p, axis=1), np.sort(a, axis=1)))
        self.assertFalse(np.array_equal(p, a))

    def test_index_formula_matches_layout(self):
        rng = np.random.default_rng(4)
        rows, bper, tile, group = 300, 24, 64, 8                 # ragged rows
        a = rng.integers(0, 65536, size=(rows * bper,), dtype=np.uint16)
        p = repack_tile_major(a, rows, bper, tile, group)
        rr, vv = np.meshgrid(np.arange(rows), np.arange(bper), indexing="ij")
        idx = tile_major_flat_index(rr, vv, rows, bper, tile, group)
        self.assertTrue(np.array_equal(p[idx], a.reshape(rows, bper)))
        self.assertEqual(len(np.unique(idx)), rows * bper)       # injective

    def test_each_lane_owns_16_contiguous_bytes_and_warp_reads_512(self):
        rows, bper, tile, group = 256, 32, 128, 8
        a = np.arange(rows * bper, dtype=np.uint32).astype(np.uint16)
        p = repack_tile_major(a, rows, bper, tile, group)
        r = np.arange(32)                                        # one warp = 32 consecutive rows
        idx = tile_major_flat_index(r, np.full(32, 8), rows, bper, tile, group)   # block group 1, first code
        byte_addr = idx * 2
        self.assertTrue(np.array_equal(np.diff(byte_addr), np.full(31, 16)))
        self.assertEqual(sector_efficiency(byte_addr, 16), 1.0)

    def test_strided_layout_wastes_half_of_each_sector(self):
        rows, bper = 512, 256
        r = np.arange(32)
        strided_addr = (r * bper + 8) * 2                        # row-major: lanes one row (512 B) apart, 16 B per lane
        self.assertEqual(sector_efficiency(strided_addr, 16), 0.5)   # = the 0.5 of peak measured in G5c (123 vs 245 GB/s)
        idx = tile_major_flat_index(r, np.full(32, 8), rows, bper, 128, 8)
        self.assertEqual(sector_efficiency(idx * 2, 16), 1.0)


def _find_real_tensors():
    idx_path = CKPT / "model.safetensors.index.json"
    if not idx_path.exists():
        return None
    try:
        from safetensors import safe_open
    except Exception:
        return None
    wm = json.loads(idx_path.read_text())["weight_map"]
    picks = []
    for layer, proj, rows, bper in ((3, "gate", 512, 256), (20, "down", 2048, 64), (37, "up", 512, 256)):
        names = [k for k in wm if k.startswith(f"model.language_model.layers.{layer}.__helix_moe.cold.{proj}.cold_e") and k.endswith("codes")]
        if names:
            picks.append((names[0], wm[names[0]], rows, bper))
    return (safe_open, picks) if picks else None


class TestLayoutRealCodes(unittest.TestCase):
    """Read-only: three real `[192, rows*bper] uint16` cold tensors (layers 3 gate, 20 down, 37 up)."""

    @classmethod
    def setUpClass(cls):
        found = _find_real_tensors()
        if found is None:
            raise unittest.SkipTest(f"compressed checkpoint / safetensors not available at {CKPT}")
        cls.safe_open, cls.picks = found

    def test_real_cold_codes_roundtrip_bit_exact(self):
        for name, shard, rows, bper in self.picks:
            with self.safe_open(str(CKPT / shard), framework="np") as f:
                a = f.get_tensor(name)
            self.assertEqual(a.shape, (192, rows * bper), name)
            self.assertEqual(a.dtype, np.uint16)
            ha = hashlib.sha256(a.tobytes()).hexdigest()
            for tile, group in ((128, 8), (32, 8), (16, 4)):
                p = repack_tile_major(a, rows, bper, tile, group)
                self.assertEqual(p.shape, (192, rows * bper), "real shapes are tile-aligned: zero padding")
                self.assertEqual(hashlib.sha256(np.sort(p, axis=1).tobytes()).hexdigest(), hashlib.sha256(np.sort(a, axis=1).tobytes()).hexdigest())
                u = unpack_tile_major(p, rows, bper, tile, group)
                self.assertEqual(hashlib.sha256(u.tobytes()).hexdigest(), ha, (name, tile, group))
                self.assertTrue(np.array_equal(u, a))

    def test_real_codes_index_formula(self):
        name, shard, rows, bper = self.picks[0]
        with self.safe_open(str(CKPT / shard), framework="np") as f:
            a = f.get_tensor(name)[5]                            # one expert
        p = repack_tile_major(a, rows, bper, 128, 8)
        rr = np.random.default_rng(0).integers(0, rows, 4096)
        vv = np.random.default_rng(1).integers(0, bper, 4096)
        self.assertTrue(np.array_equal(p[tile_major_flat_index(rr, vv, rows, bper, 128, 8)], a.reshape(rows, bper)[rr, vv]))


if __name__ == "__main__":
    unittest.main()
