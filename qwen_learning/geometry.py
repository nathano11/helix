"""Finite, exact views of dyadic addresses; these views are not a factor oracle.

The source's codon-to-position and cube-address bijections are composed here.
Original tower corner coordinates are logarithmic angles whose constraint is a
SUM. Applying the same codec to raw factor residues and their PRODUCT is an
explicit new application. Neither an image nor a Euclidean rotation supplies
the unknown angles or authorizes dropping arithmetic candidates.
"""

from __future__ import annotations

import itertools
import time

from .dyadic import ALPHABET, DyadicPoint, decode, encode

MAX_N = (1 << 53) - 1
PROJECTIONS = ("xy", "xz", "yz", "diagonal")


def _integer(value, lower, upper, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < lower or (upper is not None and value > upper):
        bound = f" in [{lower}, {upper}]" if upper is not None else f" >= {lower}"
        raise ValueError(f"{name} must be an integer{bound}")
    return value


def _permutation_sign(perm):
    return -1 if sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3)) % 2 else 1


def _rotations():
    matrices = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            if _permutation_sign(perm) * signs[0] * signs[1] * signs[2] == 1:
                matrices.append(tuple(tuple(signs[row] if col == perm[row] else 0
                                            for col in range(3)) for row in range(3)))
    identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    return (identity,) + tuple(sorted(matrix for matrix in matrices if matrix != identity))


CUBE_ROTATIONS = _rotations()


def cube_rotations():
    """Return the 24 orientation-preserving integer cube rotations; identity is 0."""
    return CUBE_ROTATIONS


def rotate_coordinate(coordinate, rotation=0, side=4):
    """Rotate around the cube center using integer coordinates, without rounding."""
    _integer(rotation, 0, 23, "rotation")
    _integer(side, 1, 16, "side")
    if not isinstance(coordinate, (list, tuple)) or len(coordinate) != 3:
        raise ValueError("coordinate must have three integers")
    point = tuple(_integer(value, 0, side - 1, "coordinate") for value in coordinate)
    matrix = CUBE_ROTATIONS[rotation]
    return tuple(sum(matrix[row][col] * point[col] for col in range(3))
                 + (side - 1 if -1 in matrix[row] else 0) for row in range(3))


def codon_address(codon):
    """Exact source address: j=sum((bit_x+2*bit_y)*4**level), then base-4 xyz."""
    if not isinstance(codon, str) or len(codon) != 3:
        raise ValueError("a codon must contain exactly three A/C/G/T letters")
    point = encode(codon)
    index = sum((((point.x >> bit) & 1) + 2 * ((point.y >> bit) & 1)) << (2 * bit)
                for bit in range(3))
    return {"id": index, "codon": codon, "x": point.x, "y": point.y,
            "coordinate": [index // 16, (index // 4) % 4, index % 4]}


def address_codon(coordinate):
    """Inverse of codon_address's integer cube coordinate map."""
    point = rotate_coordinate(coordinate, 0, 4)
    index = point[0] * 16 + point[1] * 4 + point[2]
    x = sum(((index >> (2 * bit)) & 1) << bit for bit in range(3))
    y = sum(((index >> (2 * bit + 1)) & 1) << bit for bit in range(3))
    return decode(DyadicPoint(x, y, 3))


def _project(point, projection):
    x, y, z = point
    return {"xy": (x, y), "xz": (x, z), "yz": (y, z),
            "diagonal": (x - z, y - z)}[projection]


def _hex_mask(values, width):
    return format(sum(1 << index for index, keep in enumerate(values) if keep),
                  f"0{(width + 3) // 4}x")


def geometry_snapshot(n, moduli=(8, 16, 24), rotation=0, projection="diagonal"):
    """Build a bounded JSON-ready exact snapshot (64 addresses, at most 896 tests).

    Masks for 16/24 use bit x+modulus*y. The 8-mask instead uses the 64 source
    codon addresses so every displayed cell has one persistent, explicit bit.
    All rotations transport labels; a separate exhaustive check reports whether
    blindly reinterpreting the rotated addresses preserves this residue slice.
    """
    started = time.perf_counter()
    _integer(n, 2, None, "n")
    _integer(rotation, 0, 23, "rotation")
    if not isinstance(projection, str) or projection not in PROJECTIONS:
        raise ValueError("projection must be xy, xz, yz or diagonal")
    if (not isinstance(moduli, (list, tuple)) or not 1 <= len(moduli) <= 3
            or any(isinstance(m, bool) or not isinstance(m, int) or m not in (8, 16, 24) for m in moduli)
            or len(set(moduli)) != len(moduli)):
        raise ValueError("moduli must be a nonempty unique list drawn from 8, 16, 24")
    selected_moduli = tuple(sorted(set(moduli) | {8}))
    cells = sorted((codon_address("".join(letters))
                    for letters in itertools.product(ALPHABET, repeat=3)), key=lambda c: c["id"])
    base_products = [(cell["x"] * cell["y"]) % 8 for cell in cells]
    base_keep = [value == n % 8 for value in base_products]
    predicates = 64
    all_masks = {8: base_keep}
    for modulus in selected_moduli:
        if modulus != 8:
            all_masks[modulus] = [(x * y - n) % modulus == 0
                                 for y in range(modulus) for x in range(modulus)]
            predicates += modulus * modulus
    rotations = []
    for rid, matrix in enumerate(CUBE_ROTATIONS):
        destinations = [rotate_coordinate(cell["coordinate"], rid) for cell in cells]
        indices = [p[0] * 16 + p[1] * 4 + p[2] for p in destinations]
        mismatches = sum(base_keep[i] != base_keep[j] for i, j in enumerate(indices))
        inverse = tuple(tuple(matrix[col][row] for col in range(3)) for row in range(3))
        rotations.append({"id": rid, "matrix": [list(row) for row in matrix],
                          "inverse_id": CUBE_ROTATIONS.index(inverse),
                          "blind_mask_preserved": mismatches == 0,
                          "blind_mismatch_count": mismatches,
                          "preserves_all_mod8_products": all(base_products[i] == base_products[j]
                                                            for i, j in enumerate(indices))})
    groups = {}
    for cell in cells:
        x, y = cell["x"], cell["y"]
        transformed = rotate_coordinate(cell["coordinate"], rotation)
        projected = _project(transformed, projection)
        cell.update({"rotated_coordinate": list(transformed), "projection": list(projected),
                     "survives_mod8": base_keep[cell["id"]], "mask_bit": cell["id"],
                     "product_residue8": base_products[cell["id"]], "lifts16": [], "extensions24": []})
        if 16 in selected_moduli:
            for letter in ALPHABET:
                child = encode(cell["codon"] + letter)
                cell["lifts16"].append({"x": child.x, "y": child.y, "codon": cell["codon"] + letter,
                                        "mask_bit": child.x + 16 * child.y,
                                        "survives": all_masks[16][child.x + 16 * child.y]})
        if 24 in selected_moduli:
            for high_x, high_y in itertools.product(range(3), repeat=2):
                child_x, child_y = x + 8 * high_x, y + 8 * high_y
                cell["extensions24"].append({"x": child_x, "y": child_y,
                                              "residue3": [child_x % 3, child_y % 3],
                                              "mask_bit": child_x + 24 * child_y,
                                              "survives": all_masks[24][child_x + 24 * child_y]})
        groups.setdefault(projected, []).append(cell["id"])
    projection_groups = []
    for coordinate, ids in sorted(groups.items()):
        kept = sum(base_keep[index] for index in ids)
        projection_groups.append({"coordinate": list(coordinate), "cell_ids": ids,
                                  "ambiguous": len(ids) > 1, "survivor_count": kept,
                                  "mixed_arithmetic_labels": 0 < kept < len(ids)})
    tetrahedra = []
    for eps in itertools.product((0, 1), repeat=3):
        for twist in (0, 1):
            ids = [cell["id"] for cell in cells
                   if tuple(v % 2 for v in cell["coordinate"]) == eps
                   and sum(v // 2 for v in cell["coordinate"]) % 2 == twist]
            tetrahedra.append({"id": len(tetrahedra), "parity_class": list(eps),
                               "twist": twist, "color": "red" if twist == 0 else "blue", "cell_ids": ids})
    tower = {"status": "not_applicable", "reason": "n must be 1 modulo 4 for its principal base-5 angle",
             "coordinate_meaning": "x and y are corner angles, not raw factors", "cell_ids": []}
    if n % 4 == 1:
        angle = next(a for a in range(8) if pow(5, a, 32) == n % 32)
        tower = {"status": "applicable", "log5_mod8": angle, "modulus": 8,
                 "equation": "x + y = log5(n) (mod 8)",
                 "coordinate_meaning": "x and y are hypothetical corner angles, not raw factors",
                 "factor_angle_hypothesis": "5^x=-q and 5^y=-d modulo 32; q,d are each 3 modulo 4",
                 "cell_ids": [cell["id"] for cell in cells if (cell["x"] + cell["y"]) % 8 == angle]}
    chosen = dict(rotations[rotation])
    chosen["transported_mask_preserved"] = True
    chosen["scope"] = "Blind checks exhaust only this mod8 residue predicate; they do not prove exact integer factor symmetry."
    masks = {f"mod{modulus}_hex": _hex_mask(all_masks[modulus], modulus * modulus)
             for modulus in selected_moduli}
    masks["encoding"] = {"mod8": "bit id = sum((bit_x + 2*bit_y)*4^level); 64 bits",
                         "mod16": "bit x+16*y; 256 bits", "mod24": "bit x+24*y; 576 bits",
                         "hex_order": "rightmost hexadecimal digit holds the lowest four bits"}
    masks["widths"] = {str(m): m * m for m in selected_moduli}
    wheel_step = [(51 + 13 * index) % 64 for index in range(64)]
    report = {
        "schema_version": 1, "n": n, "moduli": list(selected_moduli), "cells": cells,
        "display_precision_warning": ("UI number fields round integers above 2**53-1; ",
                                      "use the CLI or paste the digits as text for exact values")
                                     if n > MAX_N else None,
        "candidate_count": 64, "survivor_count": sum(base_keep),
        "geometry": {"side": 4, "rotations": rotations, "tetrahedra": tetrahedra,
                     "color_meaning": "chosen colors distinguish the two twist-parity tetrahedra in each parity class"},
        "projection": {"name": projection, "groups": projection_groups, "distinct_count": len(groups),
                       "ambiguous_groups": sum(len(ids) > 1 for ids in groups.values()),
                       "collapsed_addresses": 64 - len(groups),
                       "information_recovered": False},
        "rotation": chosen, "masks": masks, "tower_sum_slice": tower,
        "native_wheel": {"formula": "k -> (51 + 13*k) mod 64", "permutation": wheel_step,
                         "cycle_length": 64, "coordinate": "k=(t-1)/4, t=1 mod4; inverse-5 wheel modulo256",
                         "is_euclidean_cube_rotation": False,
                         "blind_product_mask_preserved": all(base_keep[i] == base_keep[j] for i, j in enumerate(wheel_step))},
        "scope": {"source_codec": "A=(0,0), C=(0,1), G=(1,0), T=(1,1), lowest level first",
                  "address_mapping": "Compose codon interleaving with cube base4 digits; an explicit address choice",
                  "raw_product_view": "New application: raw factor residues x*y=n modulo8/16/24",
                  "tower_view": "Original angle-coordinate sum rule, under the stated factor-angle hypothesis",
                  "mod24": "CRT of mod8 and mod3; not a dyadic lift and not the 24-rotation group",
                  "mod16": "Four possible lifts per mod8 pair; every child is checked exactly",
                  "moduli_overlap": "8 divides both16 and24; combining16/24 has LCM48, not384",
                  "rotations": "Display permutations preserve attached data; blind coordinate reuse must pass a separate check",
                  "solver_pruning_from_geometry": False, "native_model_weights_changed": False},
        "sources": ["factorization/DNA_MAPPING.md", "factorization/dna_structure.py:codon_to_position",
                    "factorization/CUBE_LADDER.md", "factorization/cube_ladder.py:cube_point",
                    "formal/Reimann/DyadicCube.lean", "formal/Reimann/DyadicNestedWheel.lean",
                    "formal/Reimann/DyadicLogANF.lean", "formal/Reimann/DyadicShapeBridge.lean"],
        "limitations": ["Residue agreement is necessary, not sufficient, for integer factorization.",
                        "Projected overlap does not recover hidden depth or create new bits.",
                        "Angle sum does not identify its two unknown corner angles.",
                        "This finite visualization performs no solver or learning-policy promotion."],
    }
    report["cost"] = {"elapsed_ms": (time.perf_counter() - started) * 1000,
                      "predicate_evaluations": predicates, "rotation_label_comparisons": 24 * 64,
                      "candidate_count": 64, "maximum_predicate_evaluations": 896,
                      "timing_scope": "input validation and complete snapshot construction; excludes JSON transport"}
    return report
