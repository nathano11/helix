import itertools
import json
import math
import unittest

from qwen_learning.dyadic import DyadicPoint, decode, encode
from qwen_learning.geometry import (MAX_N, address_codon, codon_address, cube_rotations,
                                    geometry_snapshot, rotate_coordinate)


def multiply(left, right):
    return tuple(tuple(sum(left[i][k] * right[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


class GeometryTests(unittest.TestCase):
    def test_all_64_source_codon_addresses_round_trip(self):
        addresses = set()
        points = set()
        for letters in itertools.product("ACGT", repeat=3):
            codon = "".join(letters)
            result = codon_address(codon)
            self.assertEqual(address_codon(result["coordinate"]), codon)
            point = encode(codon)
            self.assertEqual((result["x"], result["y"]), (point.x, point.y))
            index = sum((((point.x >> bit) & 1) + 2 * ((point.y >> bit) & 1)) * 4 ** bit for bit in range(3))
            self.assertEqual(result["id"], index)
            addresses.add(index)
            points.add(tuple(result["coordinate"]))
        self.assertEqual(addresses, set(range(64)))
        self.assertEqual(points, set(itertools.product(range(4), repeat=3)))
        self.assertEqual(codon_address("GAA")["coordinate"], [0, 0, 1])
        self.assertEqual(codon_address("CAA")["coordinate"], [0, 0, 2])

    def test_cube_rotations_are_exact_group_of_24(self):
        rotations = cube_rotations()
        self.assertEqual(len(set(rotations)), 24)
        identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        self.assertEqual(rotations[0], identity)
        all_points = set(itertools.product(range(4), repeat=3))
        for rid, matrix in enumerate(rotations):
            a, b, c = matrix
            determinant = (a[0] * (b[1] * c[2] - b[2] * c[1])
                           - a[1] * (b[0] * c[2] - b[2] * c[0])
                           + a[2] * (b[0] * c[1] - b[1] * c[0]))
            self.assertEqual(determinant, 1)
            inverse = tuple(zip(*matrix))
            self.assertEqual(multiply(matrix, inverse), identity)
            self.assertEqual({rotate_coordinate(point, rid) for point in all_points}, all_points)
            for right in rotations:
                self.assertIn(multiply(matrix, right), rotations)
            for point in all_points:
                moved = rotate_coordinate(point, rid)
                self.assertEqual(rotate_coordinate(moved, rotations.index(inverse)), point)

    def test_regular_tetrahedra_partition_64_cells(self):
        report = geometry_snapshot(69)
        tetrahedra = report["geometry"]["tetrahedra"]
        self.assertEqual(len(tetrahedra), 16)
        ids = []
        for tetrahedron in tetrahedra:
            self.assertEqual(len(tetrahedron["cell_ids"]), 4)
            ids.extend(tetrahedron["cell_ids"])
            points = [report["cells"][i]["coordinate"] for i in tetrahedron["cell_ids"]]
            self.assertEqual({sum((a - b) ** 2 for a, b in zip(left, right))
                              for left, right in itertools.combinations(points, 2)}, {8})
        self.assertEqual(sorted(ids), list(range(64)))

    def test_body_diagonal_projection_has_37_images_and_loses_depth(self):
        report = geometry_snapshot(69)
        projection = report["projection"]
        self.assertEqual(projection["distinct_count"], 37)
        self.assertEqual(projection["collapsed_addresses"], 27)
        self.assertEqual(projection["ambiguous_groups"], 19)
        for group in projection["groups"]:
            a, b = group["coordinate"]
            ring = max(abs(a), abs(b), abs(a - b))
            self.assertEqual(len(group["cell_ids"]), 4 - ring)
        center = next(g for g in projection["groups"] if g["coordinate"] == [0, 0])
        self.assertEqual(len(center["cell_ids"]), 4)
        self.assertTrue(any(g["mixed_arithmetic_labels"] for g in projection["groups"]))
        for name in ("xy", "xz", "yz"):
            planar = geometry_snapshot(69, projection=name)["projection"]
            self.assertEqual(planar["distinct_count"], 16)
            self.assertTrue(all(len(g["cell_ids"]) == 4 for g in planar["groups"]))

    def test_masks_lifts_and_crt_extensions_exhaust_every_residue(self):
        for n in range(8, 16):
            report = geometry_snapshot(n)
            masks = {m: int(report["masks"][f"mod{m}_hex"], 16) for m in (8, 16, 24)}
            seen16, seen24 = set(), set()
            for cell in report["cells"]:
                self.assertEqual(bool(masks[8] & (1 << cell["id"])), (cell["x"] * cell["y"] - n) % 8 == 0)
                self.assertEqual(len(cell["lifts16"]), 4)
                self.assertEqual(len(cell["extensions24"]), 9)
                for child in cell["lifts16"]:
                    self.assertEqual(child["codon"][:3], cell["codon"])
                    self.assertEqual((child["x"] % 8, child["y"] % 8), (cell["x"], cell["y"]))
                    self.assertEqual(child["survives"], (child["x"] * child["y"] - n) % 16 == 0)
                    self.assertEqual(bool(masks[16] & (1 << child["mask_bit"])), child["survives"])
                    if child["survives"]:
                        self.assertTrue(cell["survives_mod8"])
                    seen16.add((child["x"], child["y"]))
                self.assertEqual({tuple(c["residue3"]) for c in cell["extensions24"]}, set(itertools.product(range(3), repeat=2)))
                for child in cell["extensions24"]:
                    self.assertEqual((child["x"] % 8, child["y"] % 8), (cell["x"], cell["y"]))
                    self.assertEqual(child["survives"], (child["x"] * child["y"] - n) % 24 == 0)
                    self.assertEqual(child["survives"], cell["survives_mod8"] and (child["x"] * child["y"] - n) % 3 == 0)
                    self.assertEqual(bool(masks[24] & (1 << child["mask_bit"])), child["survives"])
                    seen24.add((child["x"], child["y"]))
            self.assertEqual(seen16, set(itertools.product(range(16), repeat=2)))
            self.assertEqual(seen24, set(itertools.product(range(24), repeat=2)))
            self.assertEqual(report["cost"]["predicate_evaluations"], 896)

    def test_rotation_only_transports_data_and_audits_blind_reinterpretation(self):
        original = geometry_snapshot(69)
        bad_rotation = next(r for r in original["geometry"]["rotations"] if not r["blind_mask_preserved"])
        rotated = geometry_snapshot(69, rotation=bad_rotation["id"])
        self.assertEqual(original["masks"], rotated["masks"])
        mismatches = 0
        for before, after in zip(original["cells"], rotated["cells"]):
            self.assertEqual((before["x"], before["y"], before["survives_mod8"]),
                             (after["x"], after["y"], after["survives_mod8"]))
            other = encode(address_codon(after["rotated_coordinate"]))
            mismatches += before["survives_mod8"] != ((other.x * other.y - 69) % 8 == 0)
        self.assertEqual(rotated["rotation"]["blind_mismatch_count"], mismatches)
        self.assertGreater(mismatches, 0)
        self.assertTrue(rotated["rotation"]["transported_mask_preserved"])
        self.assertFalse(rotated["scope"]["solver_pruning_from_geometry"])

    def test_tower_angles_have_sum_rule_separate_from_raw_product(self):
        for n in range(5, 65, 4):
            report = geometry_snapshot(n)
            tower = report["tower_sum_slice"]
            self.assertEqual(tower["status"], "applicable")
            self.assertEqual(pow(5, tower["log5_mod8"], 32), n % 32)
            self.assertEqual(len(tower["cell_ids"]), 8)
            for index in tower["cell_ids"]:
                cell = report["cells"][index]
                self.assertEqual((cell["x"] + cell["y"]) % 8, tower["log5_mod8"])
        report = geometry_snapshot(69)
        aq = next(a for a in range(8) if pow(5, a, 32) == -3 % 32)
        ad = next(a for a in range(8) if pow(5, a, 32) == -23 % 32)
        angle_id = codon_address(decode(DyadicPoint(aq, ad, 3)))["id"]
        self.assertIn(angle_id, report["tower_sum_slice"]["cell_ids"])
        self.assertNotEqual(set(report["tower_sum_slice"]["cell_ids"]),
                            {c["id"] for c in report["cells"] if c["survives_mod8"]})
        self.assertEqual(geometry_snapshot(15)["tower_sum_slice"]["status"], "not_applicable")

    def test_native_wheel_is_64_cycle_not_cube_rotation(self):
        report = geometry_snapshot(69)
        wheel = report["native_wheel"]["permutation"]
        current = 0
        seen = set()
        while current not in seen:
            seen.add(current)
            current = wheel[current]
        self.assertEqual(seen, set(range(64)))
        self.assertEqual(current, 0)
        for index, target in enumerate(wheel):
            t = 1 + 4 * index
            self.assertEqual((pow(5, -1, 256) * t % 256 - 1) // 4, target)
        self.assertFalse(report["native_wheel"]["is_euclidean_cube_rotation"])
        self.assertFalse(report["native_wheel"]["blind_product_mask_preserved"])

    def test_subset_cost_and_serializable_report(self):
        report = geometry_snapshot(MAX_N, moduli=[8])
        self.assertEqual(report["cost"]["predicate_evaluations"], 64)
        self.assertTrue(all(not c["lifts16"] and not c["extensions24"] for c in report["cells"]))
        self.assertNotIn("mod16_hex", report["masks"])
        self.assertTrue(math.isfinite(report["cost"]["elapsed_ms"]))
        json.dumps(report, allow_nan=False)

    def test_arbitrarily_large_n_snapshot_uses_residues_only(self):
        huge = 2**400 + 7
        report = geometry_snapshot(huge, moduli=[8, 16, 24])
        self.assertEqual(report["n"], huge)
        self.assertEqual(report["survivor_count"], sum(v == huge % 8 for v in [c["x"] * c["y"] % 8 for c in report["cells"]]))
        self.assertIsNotNone(report["display_precision_warning"])
        json.dumps(report, allow_nan=False)
        self.assertIsNone(geometry_snapshot(221)["display_precision_warning"])

    def test_invalid_inputs_fail_closed(self):
        for n in (True, 1, -2, 3.0, float("nan"), "69"):
            with self.assertRaises(ValueError):
                geometry_snapshot(n)
        for moduli in ([], [8, 8], [True], [3], [8, 16, 24, 32], "8"):
            with self.assertRaises(ValueError):
                geometry_snapshot(69, moduli=moduli)
        for rotation in (True, -1, 24, 1.5):
            with self.assertRaises(ValueError):
                geometry_snapshot(69, rotation=rotation)
        for projection in (None, "perspective", []):
            with self.assertRaises(ValueError):
                geometry_snapshot(69, projection=projection)
        for codon in (None, "AA", "AAAA", "AXG"):
            with self.assertRaises(ValueError):
                codon_address(codon)
        for point in (None, (1, 2), (0, 0, 4), (False, 0, 0)):
            with self.assertRaises(ValueError):
                address_codon(point)


if __name__ == "__main__":
    unittest.main()
