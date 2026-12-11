"""CPU-only tests for the exact factored decode of the E8 2-bit Voronoi codebook (`qwen_learning.e8_factored_decode`; not wired in).

Proves, by exhaustion over all 65,536 codes (and on REAL cold-tier codes from the compressed Qwen4 checkpoint when present, read-only):

  1. the float64 reference decode equals an independent snapshot (sha256) and, when importable, the repo's own NumPy reference;
  2. the 158-block product factorisation + window table + descriptors decode EXACTLY (all 65,536 codes, bit for bit) after a fixed
     bijective renumbering of the 16-bit code values (no extra stored bits), with tables <= 48 KiB (42,978 B; 32,243 B with 10-bit lists);
  3. the structure facts the study rests on (coset bit, 3,443 sign classes, 1,004 half vectors, interior/boundary split, tie-break rule);
  4. the negative results (sign-folding tables and padded encodings do not fit / cost extra bits).
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

from qwen_learning import e8_factored_decode as F

REPO = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("HELIX_TEST_E8_CKPT", REPO / "state" / "compressed" / "Qwen4-35B-A3B-E8-IQHQ"))

_LUT = None
_TABLES: dict[int, F.FactoredE8Tables] = {}


def lut() -> np.ndarray:
    global _LUT
    if _LUT is None:
        _LUT = F.reference_half_units()
    return _LUT


def tables(ws: int = 5) -> F.FactoredE8Tables:
    if ws not in _TABLES:
        _TABLES[ws] = F.build_tables(lut(), ws)
    return _TABLES[ws]


class TestReference(unittest.TestCase):
    def test_snapshot_hash(self):
        self.assertEqual(F.reference_sha256(), F.REFERENCE_SHA256)
        self.assertEqual(lut().shape, (65536, 8))
        self.assertEqual(len({tuple(r) for r in lut().tolist()}), 65536)
        self.assertLessEqual(int(np.abs(lut()).max()), 8)

    def test_matches_repo_numpy_reference_when_importable(self):
        try:
            sys.dont_write_bytecode = True
            from qwen_learning.blackwell_iqhq_to_speedpack_compiler import _voronoi_decode_e8_2bit_cpu_np
        except Exception as ex:  # noqa: BLE001
            self.skipTest(f"repo reference not importable: {ex!r}")
        codes = np.arange(65536, dtype=np.uint16).reshape(1, 65536)
        w = _voronoi_decode_e8_2bit_cpu_np(codes, np.ones((1,), dtype=np.float32), shift_val=0.0)   # (1, 65536*8)
        np.testing.assert_array_equal(np.round(w.reshape(65536, 8) * 2).astype(np.int8), lut())


class TestFactoredDecode(unittest.TestCase):
    def test_exact_all_codes_for_every_window(self):
        for ws in (4, 5, 6):
            t = tables(ws)
            res = F.verify_exact(t, lut())
            self.assertTrue(res["bijection"], ws)
            self.assertTrue(res["exact_all_65536"], ws)
            self.assertEqual(res["mismatches"], 0)

    def test_table_inventory_and_budget(self):
        t = tables(5)
        self.assertEqual((t.ha.shape, t.hb.shape), ((1004, 4), (1004, 4)))
        self.assertEqual(t.n_groups, 158)
        self.assertEqual(t.plist.size, 14314)
        self.assertEqual(t.desc.nbytes, t.n_pieces * 8)
        self.assertEqual(t.smem_bytes(), 42978)
        self.assertLessEqual(t.smem_bytes(), 48 * 1024)
        self.assertEqual(t.smem_bytes(plist_bits=10), 32243)
        self.assertLess(t.n_pieces, 512)
        # SMEM inventory of the plain LUT is 512 KiB: >= 12x smaller
        self.assertGreater(65536 * 8 / t.smem_bytes(), 12.0)

    def test_perm_is_a_bijection_on_uint16(self):
        t = tables(5)
        self.assertEqual(t.perm.dtype, np.uint16)
        self.assertEqual(len(np.unique(t.perm)), 65536)
        # renumber + decode == LUT decode of the original code, on shuffled subsets (not just the identity order)
        rng = np.random.default_rng(0)
        old = rng.integers(0, 65536, size=200_000).astype(np.uint16)
        np.testing.assert_array_equal(F.decode(t, F.renumber(t, old)), lut()[old])

    def test_decode_preserves_shape_and_is_vectorised(self):
        t = tables(5)
        old = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        out = F.decode(t, F.renumber(t, old))
        self.assertEqual(out.shape, (256, 256, 8))
        np.testing.assert_array_equal(out.reshape(-1, 8), lut())

    def test_descriptor_fields_fit_and_pieces_tile_the_code_space(self):
        t = tables(5)
        d = t.desc
        start = (d & np.uint64(0xFFFF)).astype(np.int64)
        lg = ((d >> np.uint64(26)) & np.uint64(7)).astype(np.int64)
        self.assertTrue((np.diff(start) > 0).all())
        self.assertEqual(int(start[0]), 0)
        self.assertLess(int(lg.max()), 6)             # 56 = 32 + 16 + 8 is the largest left run
        self.assertLess(int(t.win.max()), 1 << 16)

    def test_window_table_tail_boundary_cases(self):
        t = tables(5)
        w = 1 << t.window_shift
        for c in (0, 1, w - 1, w, t.tail_start - 1, t.tail_start, t.tail_start + 1, 65535):
            dec = F.decode(t, np.array([c], dtype=np.uint16))[0]
            inv = int(np.nonzero(t.perm == c)[0][0])
            np.testing.assert_array_equal(dec, lut()[inv])


@unittest.skipUnless(CKPT.is_dir(), "compressed Qwen4 checkpoint not present")
class TestRealCodes(unittest.TestCase):
    def test_real_cold_codes_layer0(self):
        t = tables(5)
        shard = CKPT / "model-00001-of-00045.safetensors"
        if not shard.is_file():
            self.skipTest("shard 1 missing")
        total = 0
        for proj in ("gate", "up", "down"):
            name = f"model.language_model.layers.0.__helix_moe.cold.{proj}.cold_e8_codes"
            codes = F.load_real_codes(shard, name, slice(0, 4))
            np.testing.assert_array_equal(F.decode(t, F.renumber(t, codes)), lut()[codes])
            total += codes.size
        self.assertEqual(total, 3 * 4 * 131072)


class TestStructureFacts(unittest.TestCase):
    def test_class_sign_stats_and_negative_result(self):
        st = F.class_sign_stats(lut())
        self.assertTrue(st["coset_bit_is_k7_lsb"])
        self.assertEqual(st["classes"], 3443)
        self.assertEqual(st["sorted_magnitude_classes"], 32)
        self.assertEqual(st["max_class_size"], 192)
        self.assertEqual(st["distinct_sign_sets"], 1402)
        self.assertEqual(st["sign_set_entries"], 17788)
        self.assertEqual(st["padded_slots"][4], 68532)
        self.assertGreater(st["padded_slots"][4], 65536)             # class-major padding cannot stay within 16 bits
        self.assertGreater(st["class_major_w8_bytes"], 48 * 1024)    # sign folding does not fit the SMEM budget
        self.assertEqual(st["padded_class_sign_bits_per_block"], 20)

    def test_padded_costs(self):
        c = F.padded_encoding_costs(lut())
        self.assertEqual(c["exact_block_product_extra_bits"], 0)
        self.assertEqual(c["class_major_chunk4_bits_per_block"], 17)

    def test_cell_structure_and_tie_break_rule(self):
        p = F.voronoi_relevant_vectors()
        self.assertEqual(len(p), 2400)
        st = F.cell_structure_stats(lut())
        self.assertEqual(st["min_slack"], 0)                          # every code lies in the closed cell of 4*E8
        self.assertTrue(st["eps_rule_holds"])                         # boundary points kept iff <eps,p> < 0 for all active facets
        self.assertEqual((st["interior"], st["boundary"]), (26401, 39135))

    def test_carry_has_no_low_rank_structure(self):
        cs = F.carry_structure(lut())
        self.assertTrue(cs["z_additive_in_bytes"])           # z = k @ G is exactly Z_lo[lo] + Z_hi[hi] ...
        self.assertEqual(cs["distinct_carries"], 600)         # ... but the carry q has 600 distinct values, only 2.6 % are zero,
        self.assertGreaterEqual(cs["lo_hi_byte"]["distinct_rows"], 250)       # and the 256 x 256 carry matrix is full rank-ish
        self.assertGreaterEqual(cs["even_odd_digit"]["distinct_cols"], 250)

    def test_split_quality_contiguous_split_is_best(self):
        sq = F.split_quality(lut())
        self.assertEqual(len(sq), 35)
        self.assertTrue(all(s["product_exact"] for s in sq))
        best = sq[0]
        self.assertEqual(best["split"], (0, 1, 2, 3))
        self.assertEqual((best["left_vectors"], best["row_groups"], best["col_groups"], best["edges"]), (1004, 158, 162, 2993))
        self.assertEqual(sq[1]["edges"], 8162)
        self.assertEqual(sq[-1]["edges"], 51919)


if __name__ == "__main__":
    unittest.main()
