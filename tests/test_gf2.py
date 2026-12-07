import itertools
import math
import random
import unittest

import numpy as np

from qwen_learning.gf2 import dependency_masks, selected_indices
from qwen_learning.siqs import _collect_relation, _factor_from_dependency, _relation_rows
from qwen_learning.vendor.reimann_mpqs import _gf2_kernel_combinations


class PackedBasisTests(unittest.TestCase):
    def check_matrix(self, rows):
        masks = list(dependency_masks(rows))
        expected = [sum(value << i for i, value in enumerate(vec))
                    for vec in _gf2_kernel_combinations(rows)]
        self.assertEqual(masks, expected)
        for mask in masks:
            picked = list(selected_indices(mask))
            self.assertTrue(picked)
            for col in range(len(rows[0])):
                self.assertEqual(sum(rows[i][col] for i in picked) % 2, 0)

    def test_exhaustive_3_by_3_and_empty_shapes(self):
        for flat in itertools.product((0, 1), repeat=9):
            self.check_matrix([list(flat[i:i+3]) for i in (0, 3, 6)])
        for rows in ([], [[], [], []], [[0]], [[1]], [[0, 0]] * 65):
            self.check_matrix(rows)

    def test_seeded_word_boundaries_and_rank_deficiencies(self):
        rng = random.Random(419223)
        for width in (1, 31, 63, 64, 65, 127, 129):
            rows = [[int(rng.random() < 0.17) for _ in range(width)] for _ in range(70)]
            rows += [rows[1], [a ^ b for a, b in zip(rows[0], rows[1])], [0] * width]
            self.check_matrix(rows)
            self.assertEqual(list(dependency_masks(np.array(rows, dtype=np.int64))),
                             list(dependency_masks(rows)))

    def test_budget_checks_are_lazy_and_interruptible(self):
        calls = []

        def tick():
            calls.append(1)
            if len(calls) > 1:
                raise TimeoutError

        basis = dependency_masks([[0], [1]], tick)
        self.assertEqual(next(basis), 1)
        self.assertEqual(len(calls), 1)
        with self.assertRaises(TimeoutError):
            next(basis)


class PartialSieveRelationTests(unittest.TestCase):
    def test_matched_polynomial_and_residual_supply_the_required_square(self):
        # n=187, a=23, b=7, x=-2 or 14. Q(x) is 2*29 or 2*3**4*29.
        # The combined RHS includes both 23**2 and 29**2.
        rels, partials = [], {}
        for lhs, exp in ((-39, [1, 0, 0, 0]), (329, [1, 4, 0, 0])):
            _collect_relation(rels, partials, 10, 187, lhs, (23,), exp, 29, None)
        self.assertEqual(partials, {})
        self.assertEqual(_relation_rows(rels, {23: 0}), [[0] * 5])
        self.assertEqual(rels[0].square_root, 29)
        self.assertEqual((-39 * 329)**2 % 187, (23 * 2 * 9 * 29)**2 % 187)
        self.assertEqual(math.gcd(-39 * 329 - 23 * 2 * 9, 187), 1)
        self.assertEqual(math.gcd(-39 * 329 + 23 * 2 * 9, 187), 1)
        self.assertIn(_factor_from_dependency(1, 187, rels, [2, 3, 5], {23: 0}), (11, 17))

    def test_pairing_distinct_stripped_primes_keeps_their_parity(self):
        rels, partials = [], {}
        # Two partials share 31, with different stripped factors 13 and 17.
        for prime in (13, 17, 17, 13):
            _collect_relation(rels, partials, 10, 187, 1, (23, prime), [0], 31, None)
        rows = _relation_rows(rels, {23: 0, 13: 1, 17: 2})
        self.assertEqual(rows, [[0, 0, 1, 1]] * 2)
        self.assertEqual(list(dependency_masks(rows)), [3])
