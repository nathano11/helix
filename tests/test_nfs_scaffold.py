"""GNFS scaffolding: verified pipeline including the algebraic square root."""
import math
import unittest

from qwen_learning.nfs_scaffold import (_algebraic_root, _line_sieve, _poly_eval_mod,
                                         _poly_mul_exact, select_polynomial)
from qwen_learning.vendor.reimann_mpqs import _gf2_kernel_combinations


class NfsScaffoldTests(unittest.TestCase):
    def test_polynomial_selection_is_exact(self):
        for n in (10**12 + 39, 8388617 * 8454191, 2**64 + 1):
            for d in (2, 3):
                poly = select_polynomial(n, d)
                f, m = poly['f'], poly['m']
                self.assertEqual(sum(c * m ** i for i, c in enumerate(f)), n)
                self.assertEqual(f[-1], 1)

    def test_line_sieve_yields_two_side_smooth_relations(self):
        n = 8388617 * 8454191
        poly = select_polynomial(n, 3)
        relations, rational_primes, algebraic_primes = _line_sieve(
            n, poly['f'], poly['m'], 200, 500, 24000, 1000)
        self.assertGreater(len(relations), 100)
        for (a, b, e_r, e_a, s_r, s_a) in relations:
            value_r = abs(a - b * poly['m'])
            rebuilt = 1
            for p, e in zip(rational_primes, e_r):
                rebuilt *= p ** e
            self.assertEqual(rebuilt, value_r)
            value_a = abs(sum(c * (a ** i) * (b ** (3 - i))
                              for i, c in enumerate(poly['f'])))
            rebuilt = 1
            for p, e in zip(algebraic_primes, e_a):
                rebuilt *= p ** e
            self.assertEqual(rebuilt, value_a)

    def test_kernel_dependency_gives_exact_rational_square(self):
        # The sieving + GF(2) pipeline: a dependency's product of rational
        # values is an exact integer square, provable without modular magic.
        n = 8388617 * 8454191
        poly = select_polynomial(n, 3)
        f, m = poly['f'], poly['m']
        relations, rational_primes, algebraic_primes = _line_sieve(
            n, f, m, 200, 500, 24000, 1000)
        qcb = []
        lower = algebraic_primes[-1] + 1
        q = lower
        while len(qcb) < 32 and q < 4000:
            roots = [r for r in range(q) if _poly_eval_mod(f, r, q) == 0]
            if roots:
                qcb.append((q, roots[0]))
            q += 1
        rows = []
        for (a, b, e_r, e_a, s_r, s_a) in relations:
            chars = []
            for (qq, r) in qcb:
                value = (a - b * r) % qq
                chars.append(1 if value and pow(value, (qq - 1) // 2, qq) == qq - 1 else 0)
            rows.append([e & 1 for e in e_r] + [e & 1 for e in e_a] + [s_r, s_a] + chars)
        combo = next(_gf2_kernel_combinations(rows))
        chosen = [rel for keep, rel in zip(combo, relations) if keep]
        self.assertGreater(len(chosen), 0)
        product = 1
        totals = [0] * len(rational_primes)
        for (a, b, e_r, e_a, s_r, s_a) in chosen:
            product *= (a - b * m)
            for i, e in enumerate(e_r):
                totals[i] += e
        root = 1
        for p, e in zip(rational_primes, totals):
            root *= p ** (e // 2)
        self.assertEqual(product, root * root)

    def test_algebraic_root_empty_dependency_recovers_derivative(self):
        # With no relations, sqrt(P * fprime^2) = +- fprime exactly; the
        # field sqrt + Hensel lift + symmetric reconstruction must recover it.
        f = [16759, 10633, 1, 1]
        primes = [p for p in (101, 103, 107, 109, 113, 127, 131, 137) if p % 4 == 3]
        gamma, _modulus = _algebraic_root([], f, primes)
        f_prime = [i * f[i] for i in range(1, len(f))]
        gamma = gamma[: len(f_prime)]  # drop the convention's trailing zero
        self.assertTrue(gamma == f_prime or gamma == [-c for c in f_prime])

    def test_nfs_end_to_end_factors_demo_semiprime(self):
        # f = x^3 + x + 1 with m = 8193: n = m^3 + m + 1 factors through
        # the complete pipeline -- sieving, GF(2) kernel, Montgomery-style
        # algebraic square root, and the final gcd -- into 2111 * 260519741.
        from qwen_learning.nfs_scaffold import nfs
        n = 8193 ** 3 + 8193 + 1
        self.assertEqual(n, 549957173251)
        self.assertIn(nfs(n, d=3, rational_lim=200, algebraic_lim=500,
                          a_bound=24000, b_bound=1000), (2111, 260519741))


if __name__ == "__main__":
    unittest.main()