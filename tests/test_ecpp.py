"""ECPP building blocks: verified pieces, honest downrun frontier."""
import time
import unittest

from qwen_learning.ecpp import (WEBER_C, _curve_params, _jacobi_symbol,
                                _weber_j, cornacchia)
from qwen_learning.vendor.reimann_mpqs import tonelli


class EcppTests(unittest.TestCase):
    def test_ecpp_certifies_2p64_plus_13(self):
        # The complete Goldwasser-Kilian downrun on the class-number-one
        # curves: N = 2^64 + 13 with D = -19, a = 5401367315,
        # b = 1532322067, m = N + 1 - a, q = 47372832389497 prime - a
        # point of exact order q certifies primality beyond the
        # deterministic Miller-Rabin bound.
        import time as _time
        from qwen_learning.arms import _Budget
        from qwen_learning.ecpp import ecpp_certify
        p = 2 ** 64 + 13
        budget = _Budget(16_000_000, _time.perf_counter() + 120)
        self.assertTrue(ecpp_certify(p, budget))
        # The certificate never wrongly accepts a composite.
        budget2 = _Budget(16_000_000, _time.perf_counter() + 120)
        self.assertIn(ecpp_certify(p * 3, budget2), (False, None))
    def test_weber_j_values_match_the_classic_invariants(self):
        # The simplified Weber conversion j = w^3 with root w = -c must
        # reproduce the classic j-invariants exactly (Ramanujan family).
        expected = {-7: -(15 ** 3), -11: -(32 ** 3), -19: -(96 ** 3),
                    -43: -(960 ** 3), -67: -(5280 ** 3), -163: -(640320 ** 3)}
        modulus = 10 ** 30 + 7
        for d, j_known in expected.items():
            self.assertEqual(_weber_j(d, modulus), j_known % modulus, d)
        self.assertEqual(set(WEBER_C), {-7, -11, -19, -43, -67, -163})

    def test_jacobi_symbol_matches_known_values(self):
        self.assertEqual(_jacobi_symbol(2, 7), 1)
        self.assertEqual(_jacobi_symbol(2, 3), -1)
        self.assertEqual(_jacobi_symbol(0, 5), 0)
        self.assertEqual(_jacobi_symbol(5, 5), 0)

    def test_cornacchia_solves_known_forms(self):
        # 4*7 = 28 = 5^2 + 3*1^2 with r0^2 == -3 (mod 28): r0 = 5 works
        self.assertEqual(cornacchia(28, 3, 5), (5, 1))
        # 4*13 = 52 = 7^2 + 3*1^2 with r0 = 7 (7^2 = 49 == -3 mod 52)
        self.assertEqual(cornacchia(52, 3, 7), (7, 1))
        # no solution: 4*5 = 20, r0^2 == -3 mod 20 has no square-free fit
        self.assertIsNone(cornacchia(20, 3, 3))

    def test_j_zero_family_certifies_66_bit_prime(self):
        # D = -3 (j = 0): y^2 = x^3 + 1 has order n+1+a; the non-cube
        # twist flips it - measured 36893488147419103363 (66-bit, 1 mod 3).
        # Forcing the order to (-3,) proves the j = 0 family alone works.
        import time as _time
        import qwen_learning.ecpp as ecpp_mod
        from qwen_learning.arms import _Budget
        from qwen_learning.ecpp import ecpp_certify
        p = 36893488147419103363
        self.assertEqual(p % 3, 1)
        original = ecpp_mod.DISCRIMINANT_ORDER
        ecpp_mod.DISCRIMINANT_ORDER = (-3,)
        try:
            budget = _Budget(16_000_000, _time.perf_counter() + 300)
            self.assertTrue(ecpp_certify(p, budget))
        finally:
            ecpp_mod.DISCRIMINANT_ORDER = original

    def test_j_1728_family_small_case_convention(self):
        # D = -4 (j = 1728): over F_29 with 4*29 = 10^2 + 4*2^2, the curve
        # y^2 = x^3 + x has order 20 = n+1-a and y^2 = x^3 + 4x has
        # 40 = n+1+a - the exact convention the downrun relies on.
        def count_points(A):
            total = 1
            for x in range(29):
                rhs = (x * x * x + A * x) % 29
                for y in range(29):
                    if (y * y) % 29 == rhs:
                        total += 1
            return total
        self.assertEqual(count_points(1), 20)
        self.assertEqual(count_points(4), 40)

    def test_measure_discriminant_order_reports_counts(self):
        from qwen_learning.ecpp import measure_discriminant_order
        report = measure_discriminant_order([36893488147419103363],)
        self.assertIn(-3, report["order"])
        self.assertGreaterEqual(report["counts"][-3], 1)

    def test_curve_params_reject_singular_cases(self):
        # j = 0 and j = 1728 are the singular constructions; the other
        # Weber j-values give proper curve parameters.
        modulus = 10 ** 30 + 7
        j7 = _weber_j(-7, modulus)
        params = _curve_params(j7, modulus)
        self.assertIsNotNone(params)
        a_coef, b_coef = params
        self.assertNotEqual((4 * a_coef ** 3 + 27 * b_coef ** 2) % modulus, 0)
        self.assertIsNone(_curve_params(1728 % modulus, modulus))


if __name__ == "__main__":
    unittest.main()
