import copy
import math
import unittest
from unittest.mock import patch

from qwen_learning.arms import dispatch, verify_receipt, registry_schema, tools_schema, strategies_for


def minimization(targets=None, lo=0, hi=20, evaluations=21):
    return {"kind": "bounded_integer_minimization",
            "problem": {"objective": "sum_squared_distance", "targets": targets if targets is not None else [2, 7, 8]},
            "domain": {"x_min": lo, "x_max": hi},
            "budget": {"max_evaluations": evaluations, "timeout_ms": 1000},
            "verify": "independent_integer_enumeration"}


def factor(n, evaluations=100000):
    return {"kind": "integer_factorization", "problem": {"n": n},
            "budget": {"max_evaluations": evaluations, "timeout_ms": 1000},
            "verify": "independent_prime_product"}


class TestArms(unittest.TestCase):
    def test_handoff_and_measured_baseline(self):
        result = dispatch(minimization())
        self.assertEqual(result["candidate"], {"x": 6, "objective": 21})
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["cost"]["evaluations"], 2)
        self.assertEqual(result["baseline"]["cost"]["evaluations"], 21)
        self.assertEqual(result["verification"]["cost"]["evaluations"], 21)
        self.assertEqual(result["cost"]["total_evaluations"], 44)
        self.assertTrue(verify_receipt(result))

    def test_ties_clipping_negative_and_large(self):
        for targets, lo, hi, expected in [([0, 1], -5, 5, 0), ([100], 0, 20, 20),
                                        ([-9, -8], -20, 0, -9), ([10**9], 10**9-2, 10**9, 10**9)]:
            with self.subTest(targets=targets):
                result = dispatch(minimization(targets, lo, hi, 50))
                self.assertEqual(result["candidate"]["x"], expected)
                self.assertTrue(verify_receipt(result))

    def test_exhaustion_and_baseline_failure_are_explicit(self):
        result = dispatch(minimization(evaluations=1))
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertIsNone(result["candidate"])
        self.assertFalse(verify_receipt(result))
        result = dispatch(minimization(evaluations=2))
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["baseline"]["status"], "budget_exhausted")

    def test_baseline_strategy_has_no_fabricated_gain(self):
        result = dispatch(minimization(), strategy="baseline")
        self.assertEqual(result["arm"]["strategy"], "enumerate")
        self.assertEqual(result["cost"]["evaluations"], result["baseline"]["cost"]["evaluations"])
        self.assertEqual(result["cost"]["total_evaluations"], 42)
        self.assertTrue(result["baseline"]["reused_candidate"])

    def test_invalid_inputs_fail_closed(self):
        jobs = [None, [], {"kind": "os.system", "command": "echo nope"}]
        for path, value in [(('budget', 'max_evaluations'), True), (('budget', 'timeout_ms'), 0),
                            (('problem', 'targets'), [True]), (('problem', 'targets'), []),
                            (('problem', 'targets'), [float('nan')]),
                            (('domain', 'x_max'), 100001), (('domain', 'x_min'), 99)]:
            job = minimization()
            job[path[0]][path[1]] = value
            jobs.append(job)
        job = minimization()
        job['command'] = 'echo nope'
        jobs.append(job)
        for job in jobs:
            with self.subTest(job=job):
                self.assertIn(dispatch(job)["status"], {"rejected", "unsupported"})

    def test_unknown_strategy_and_extra_nested_fields(self):
        self.assertEqual(dispatch(minimization(), strategy="eval(code)")["status"], "rejected")
        job = minimization()
        job['problem']['code'] = 'x'
        self.assertEqual(dispatch(job)["status"], "rejected")
        self.assertEqual(dispatch(factor(1))["status"], "rejected")

    def test_independent_checker_rejects_wrong_solver(self):
        with patch('qwen_learning.arms._minimize', return_value={"x": 5, "objective": 22}):
            result = dispatch(minimization())
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(verify_receipt(result))

    def test_authentication_rejects_solution_and_cost_tampering(self):
        receipt = dispatch(minimization())
        for path, value in [(('candidate', 'x'), 5), (('cost', 'elapsed_ms'), 0),
                            (('arm', 'strategy'), 'enumerate')]:
            forged = copy.deepcopy(receipt)
            forged[path[0]][path[1]] = value
            self.assertFalse(verify_receipt(forged))
        self.assertTrue(verify_receipt(copy.deepcopy(receipt)))
        with patch('qwen_learning.arms._RECEIPT_KEY', b'a different process key'):
            self.assertFalse(verify_receipt(receipt))

    def test_factorization_exact_and_independent(self):
        for n, expected in [(2, [2]), (77, [7, 11]), (65536, [2]*16),
                            (99991, [99991]), (4294967295, [3, 5, 17, 257, 65537])]:
            with self.subTest(n=n):
                receipt = dispatch(factor(n))
                self.assertEqual(receipt["status"], "verified")
                self.assertEqual(receipt["candidate"], {"factors": expected})
                self.assertTrue(verify_receipt(receipt))
        with patch('qwen_learning.arms._factor', return_value={"factors": [77]}):
            self.assertEqual(dispatch(factor(77))["status"], "rejected")
        self.assertEqual(dispatch(factor(10403, evaluations=1))["status"], "budget_exhausted")

    def test_deadline_covers_verifier(self):
        # Candidate is cheap; the independent checker still obeys the deadline.
        job = minimization()
        values = iter([0, 0, 0, 0, .1, .1])
        with patch('qwen_learning.arms.time.perf_counter', side_effect=lambda: next(values, 2)):
            receipt = dispatch(job)
        self.assertEqual(receipt['status'], 'budget_exhausted')
        self.assertFalse(receipt['verification']['passed'])

    def test_factor_strategies_keep_budget_and_work_units_explicit(self):
        self.assertEqual(strategies_for('integer_factorization')[:4],
                         ('odd_trial', 'wheel_trial', 'fermat_wheel', 'rho_wheel'))
        for strategy in strategies_for('integer_factorization'):
            result = dispatch(factor(1009 * 1013), strategy=strategy)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(result['candidate']['factors'], [1009, 1013])
            self.assertTrue(verify_receipt(result))
            self.assertLessEqual(result['cost']['evaluations'], 100000)
            if strategy in ('fermat_wheel', 'rho_wheel'):
                self.assertNotEqual(result['cost']['work_unit'], result['baseline']['cost']['work_unit'])
                limited = dispatch(factor(1009 * 1013, evaluations=1), strategy=strategy)
                self.assertEqual(limited['status'], 'budget_exhausted')

    def test_factorization_accepts_arbitrarily_large_integers(self):
        # Fermat F5 and F6 lie just beyond the old 32-bit cap; 10**12+39 is
        # a large prime whose certification needs a sieve through 10**6.
        for n, expected in [(2**32 + 1, [641, 6700417]),
                            (2**64 + 1, [274177, 67280421310721]),
                            (10**12 + 39, [10**12 + 39])]:
            with self.subTest(n=n):
                receipt = dispatch(factor(n, evaluations=4_000_000))
                self.assertEqual(receipt["status"], "verified", receipt["errors"])
                self.assertEqual(receipt["candidate"], {"factors": expected})
                self.assertTrue(verify_receipt(receipt))
        # A hundreds-of-digits input is accepted and honestly exhausts its
        # solver budget; it is never rejected by an input range cap.
        huge = (1 << 1023) + 1157
        receipt = dispatch(factor(huge, evaluations=100_000))
        self.assertEqual(receipt["status"], "budget_exhausted")
        self.assertIsNone(receipt["candidate"])
        self.assertFalse(verify_receipt(receipt))

    def test_zero_iteration_factor_still_obeys_deadline(self):
        values = iter([0, 0])
        with patch('qwen_learning.arms.time.perf_counter', side_effect=lambda: next(values, 2)):
            result = dispatch(factor(2))
        self.assertEqual(result['status'], 'budget_exhausted')

    def test_receipt_recheck_respects_remaining_deadline(self):
        result = dispatch(minimization())
        self.assertTrue(verify_receipt(result, timeout_ms=1000))
        for invalid in (0, -1, True, float('nan'), float('inf'), '1000', 600001):
            self.assertFalse(verify_receipt(result, timeout_ms=invalid))
        values = iter([0])
        with patch('qwen_learning.arms.time.perf_counter', side_effect=lambda: next(values, 1)):
            self.assertFalse(verify_receipt(result, timeout_ms=100))

    def test_compact_strategies_pins_cost_and_large_fallback(self):
        for strategy in ('compact_gcd', 'compact_uniform', 'compact_weighted'):
            result = dispatch(factor(1009 * 101), strategy=strategy)
            self.assertEqual(result['status'], 'verified')
            self.assertEqual(result['candidate']['factors'], [101, 1009])
            telemetry = result['cost']['compact']
            self.assertTrue(telemetry['source_verified'])
            self.assertGreater(telemetry['kernel_calls'], 0)
            self.assertEqual(telemetry['allocation_tokens'], telemetry['gcd_calls'] +
                             telemetry['remainder_checks'] + telemetry['spf_lookups'])
            self.assertTrue(verify_receipt(result))
            large = dispatch(factor(1009 * 1013), strategy=strategy)
            self.assertEqual(large['status'], 'verified')
            self.assertTrue(large['cost']['compact']['fallback_used'])
            self.assertEqual(large['cost']['compact']['kernel_calls'], 0)
            self.assertFalse(large['cost']['compact']['source_verified'])
        with patch('qwen_learning.compact_arm.factor_compact', side_effect=ValueError('artifact identity mismatch')):
            rejected = dispatch(factor(77), strategy='compact_weighted')
        self.assertEqual(rejected['status'], 'rejected')
        self.assertIsNone(rejected['candidate'])
        self.assertFalse(verify_receipt(rejected))

    def test_native_residue_strategy_is_exact_bounded_and_measured(self):
        from qwen_learning.residue_factor import clear_mask_cache
        clear_mask_cache()
        first = dispatch(factor(1009*1063), strategy='residue_wheel')
        self.assertEqual(first['status'], 'verified')
        self.assertEqual(first['candidate']['factors'], [1009,1063])
        self.assertEqual(first['cost']['residue']['max_positions'], 64)
        self.assertEqual(first['cost']['residue']['moduli'], [16,24])
        self.assertGreater(first['cost']['residue']['work']['quadratic_residue_build'], 0)
        warm = dispatch(factor(1009*1063), strategy='residue_wheel')
        self.assertEqual(warm['status'], 'verified')
        self.assertTrue(warm['cost']['residue']['cache_used'])
        self.assertGreater(warm['cost']['residue']['work']['mask_cache_lookup'], 0)
        self.assertTrue(verify_receipt(warm))
        limited = dispatch(factor(1009*1063, evaluations=1), strategy='residue_wheel')
        self.assertEqual(limited['status'], 'budget_exhausted')

    def test_perfect_power_pattern_recognition_and_pminus1_arm(self):
        # Perfect-power pre-step: exact nth-root recognition before any
        # heuristic, exercised through several arms.
        for n, expected in [(10**12, [2] * 12 + [5] * 12), (65536, [2] * 16), (3**20, [3] * 20)]:
            for strategy in ("wheel_trial", "pminus1"):
                with self.subTest(n=n, strategy=strategy):
                    receipt = dispatch(factor(n, 100_000), strategy=strategy)
                    self.assertEqual(receipt["status"], "verified", receipt["errors"])
                    self.assertEqual(receipt["candidate"], {"factors": expected})
                    self.assertTrue(verify_receipt(receipt))
        # Pollard p-1: a smooth prime next to a prime whose predecessor
        # carries a large prime factor must split via stage 1 only.
        def is_prime(value):
            if value < 2 or value % 2 == 0:
                return value == 2
            return all(value % d for d in range(3, math.isqrt(value) + 1, 2))
        wheel_product = 2 * 3 * 5 * 7 * 11 * 13
        p = next(v for v in range(wheel_product + 1, 2_000_000, wheel_product) if is_prime(v))
        step = 2 * 1_000_003
        q = next(v for v in range(step + 1, 10**8, step) if is_prime(v))
        n = p * q
        receipt = dispatch(factor(n, 4_000_000), strategy="pminus1")
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))

    def test_pplus1_arm_splits_smooth_successors(self):
        # Williams p+1 stage 1: p+1 is divisible by a small primorial and
        # at least one tried parameter (5, 7, 9) is effective for p, so the
        # arm splits deterministically; q+1 carries a large prime factor so
        # only p+1 smoothness can split the product.
        def is_prime(value):
            if value < 2 or value % 2 == 0:
                return value == 2
            return all(value % d for d in range(3, math.isqrt(value) + 1, 2))
        def effective(p, parameter):
            return pow(parameter * parameter - 4, (p - 1) // 2, p) == p - 1
        primorial = 2 * 3 * 5 * 7 * 11 * 13 * 17 * 19
        p = 2 * primorial - 1
        while not (is_prime(p) and any(effective(p, parameter) for parameter in (29, 31))):
            p += primorial
            self.assertLess(p, 10**9, "no suitable p+1-smooth prime found")
        step = 2 * 1_000_003
        q = next(v for v in range(step - 1, 10**8, step) if is_prime(v))
        n = p * q
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 4_000_000, "timeout_ms": 120_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="pplus1")
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))

    def test_pplus1_stage2_catches_single_large_prime_successor(self):
        # p+1 = primorial19 * 1048601 with 1048601 in (B1, B2] just above
        # B1 = 1M: every parameter's stage-1 gcd is 1 (verified at test
        # calibration), so only the stage-2 V-walk can split; r+1 keeps a
        # large prime, making the mirror continuation genuinely required.
        p, r = 10171104633689, 33554581
        n = p * r
        from qwen_learning.arms import _Budget, _pplus1_split
        import time as _time
        budget = _Budget(16_000_000, _time.perf_counter() + 300)
        self.assertIn(_pplus1_split(n, budget), (p, r))
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 300_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="pplus1", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, r])})
        self.assertTrue(verify_receipt(receipt))

    def test_ecm_splits_known_midrange_semiprimes(self):
        # Hardcoded winners calibrated once against this exact frozen
        # implementation (fixed Suyama sigmas, B1 from a 4M budget): the
        # arm splits these ~97-bit semiprimes deterministically, and the
        # independent checker re-proves every factor from scratch.
        cases = [
            (57348566694467, 41180435588311),
            (69263217170267, 67799447872523),
            (64016455941329, 35420785948117),
        ]
        for p, q in cases:
            with self.subTest(p=p, q=q):
                n = p * q
                job = {"kind": "integer_factorization", "problem": {"n": n},
                       "budget": {"max_evaluations": 8_000_000, "timeout_ms": 240_000},
                       "verify": "independent_prime_product"}
                receipt = dispatch(job, strategy="ecm", compare_baseline=False)
                self.assertEqual(receipt["status"], "verified", receipt["errors"])
                self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
                self.assertTrue(verify_receipt(receipt))
        # Below 96 bits the arm declines and the exact wheel finishes.
        small = dispatch(factor(2**64 + 1, 4_000_000), strategy="ecm", compare_baseline=False)
        self.assertEqual(small["status"], "verified", small["errors"])
        self.assertEqual(small["candidate"], {"factors": [274177, 67280421310721]})

    def test_mpqs_splits_known_97bit_semiprime(self):
        # Frozen MPQS from the Reimann factorization tree; deterministic
        # winner calibrated against the pinned module: primes just above
        # 2**47 and 2**49. The independent checker certifies both factors.
        p, q = 140737488355333, 562949953421381
        n = p * q
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 300_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="mpqs", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))
        # Below the engagement range the arm abstains and the exact wheel
        # finishes; a tight budget still exhausts honestly.
        small = dispatch(factor(2**64 + 1, 16_000_000), strategy="mpqs", compare_baseline=False)
        self.assertEqual(small["status"], "verified", small["errors"])
        self.assertEqual(small["candidate"], {"factors": [274177, 67280421310721]})
        tight = dispatch(job, strategy="mpqs", compare_baseline=False) if False else dispatch(
            {"kind": "integer_factorization", "problem": {"n": n},
             "budget": {"max_evaluations": 10, "timeout_ms": 1000},
             "verify": "independent_prime_product"}, strategy="mpqs", compare_baseline=False)
        self.assertEqual(tight["status"], "budget_exhausted")

    def test_squfof_splits_known_65bit_semiprime(self):
        # Frozen SQUFOF from the Reimann tree (Gower-Wagstaff walk of the
        # ambiguous class-group forms); deterministic winner: primes just
        # above 2**32. The exact wheel finishes the cofactors.
        p, q = 4294967311, 5294967299
        n = p * q
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 120_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="squfof", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))
        # Below the engagement range the arm abstains and the wheel runs.
        small = dispatch(factor(2**32 + 1, 16_000_000), strategy="squfof", compare_baseline=False)
        self.assertEqual(small["status"], "verified", small["errors"])
        self.assertEqual(small["candidate"], {"factors": [641, 6700417]})

    def test_pminus1_stage2_catches_single_large_prime_factor(self):
        # p-1 = 30030 * q with q = 1000187 in (B1, B2]; r-1 keeps a prime
        # above B2, so only the stage-2 continuation can split n.
        p, q = 30035615611, 1099511627791
        n = p * q
        from qwen_learning.arms import _Budget, _pminus1_split
        import time as _time
        budget = _Budget(16_000_000, _time.perf_counter() + 240)
        self.assertEqual(_pminus1_split(n, budget), p)
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 240_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="pminus1", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))

    def test_pminus1_stage2_reaches_27_bit_large_prime(self):
        # Reimann factorization-machine v5 example: p-1 = 2 * 3^4 * 17 *
        # 467 * 8447 * 133364461 (single 27-bit large prime above the old
        # 4.19M stage-2 cap) and q-1 = 2 * 3^2 * 547 * 863 * 3413 *
        # 70803463, so the budget-driven B2 up to 2**27 must catch q.
        p, q = 1448849998751205907, 2053342588621326463
        n = p * q
        self.assertEqual(n, 2974985406959806750341908499181016941)
        from qwen_learning.arms import _Budget, _pminus1_split
        import time as _time
        budget = _Budget(16_000_000, _time.perf_counter() + 300)
        self.assertIn(_pminus1_split(n, budget), (p, q))
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 300_000},
               "verify": "independent_prime_product"}
        # The whole receipt now verifies: the solver splits both 61-bit
        # factors inside the 16M budget (4.2M for q's stage-2 prime, then
        # the cofactors certify in hundreds of steps through the proven-
        # deterministic Miller-Rabin shortcut in the exact wheel path),
        # and the checker proves both factors prime with the same theorem.
        receipt = dispatch(job, strategy="pminus1", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))

    def test_verifier_proves_57_bit_smooth_factors_inside_budget(self):
        # Both factors are 57-bit with fully B1-smooth p-1: the pminus1 arm
        # finds them in stage 1, and the proven-deterministic Miller-Rabin
        # checker (Sorenson-Webster bases, valid below 2**64) certifies them
        # in hundreds of steps. Under the old trial-division checker this
        # receipt exhausted 16M evaluations and could never verify.
        p, q = 96447333538125571, 107400343025105131
        n = p * q
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 300_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="pminus1", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))

    def test_deterministic_miller_rabin_matches_trial_and_catches_pseudoprimes(self):
        import time as _time
        from qwen_learning.arms import (_Budget, _is_prime_deterministic, _trial_prime)
        budget = _Budget(16_000_000, _time.perf_counter() + 60)
        for value in range(2, 20000):
            self.assertEqual(_is_prime_deterministic(value, budget),
                             _trial_prime(value, budget), value)
        # strong pseudoprimes to small base sets must be exposed
        self.assertFalse(_is_prime_deterministic(3215031751, budget))
        self.assertFalse(_is_prime_deterministic(3825123056546413051, budget))
        self.assertTrue(_is_prime_deterministic(2305843009213693951, budget))
        self.assertIsNone(_is_prime_deterministic(10 ** 25, budget))  # proven bound

    def test_pocklington_certifies_smooth_prime_beyond_2p64(self):
        import time as _time
        from qwen_learning.arms import _Budget, _pocklington_certify
        budget = _Budget(16_000_000, _time.perf_counter() + 60)
        p = 18669100420293132811  # 65-bit; p-1 = primorial43 * 1427
        self.assertEqual(p.bit_length(), 65)
        self.assertTrue(_pocklington_certify(p, budget, 1 << 20))
        self.assertIn(_pocklington_certify(p * 3, budget, 1 << 20), (False, None))

    def test_morrison_certifies_smooth_plusone_prime(self):
        # The mirror window: p+1 = primorial43 * 1427 factors fully inside
        # the trial budget, so Morrison's Lucas certificate proves the
        # 65-bit prime exactly (with a (Q|n) = -1 witness - Q = +-1 would
        # force U_{(p+1)/2} == 0 and can never certify).
        import time as _time
        from qwen_learning.arms import _Budget, _morrison_certify
        budget = _Budget(16_000_000, _time.perf_counter() + 60)
        p = 18669100420293132809  # 65-bit; p+1 = primorial43 * 1427
        self.assertEqual(p.bit_length(), 65)
        self.assertTrue(_morrison_certify(p, budget, 1 << 20))
        self.assertIn(_morrison_certify(p * 3, budget, 1 << 20), (False, None))
        self.assertIn(_morrison_certify(p * 7, budget, 1 << 20), (False, None))

    def test_bls75_combined_certifies_2p64_plus_13(self):
        # BLS75 Combined Theorem 1 (Brillhart-Lehmer-Selfridge 1975, as
        # stated in Caldwell's Primality Proving 3.3): p = 2**64 + 13 with
        # p-1 = 2^2 * 7 * 658812288346769701 and p+1 = 2 * 3 * 5 *
        # 614891469123651721 - both sides factor completely inside the
        # trial budget, Conditions (I) and (II) hold, and
        # p < max(F1^2*F2/2, F1*F2^2/2), so the combined certificate
        # proves primality exactly; the composite p*3 is exposed.
        import time as _time
        from qwen_learning.arms import _Budget, _bls75_certify
        p = 2 ** 64 + 13
        self.assertEqual(p, 18446744073709551629)
        budget = _Budget(16_000_000, _time.perf_counter() + 120)
        self.assertTrue(_bls75_certify(p, budget, 1 << 20))
        budget2 = _Budget(16_000_000, _time.perf_counter() + 120)
        self.assertFalse(_bls75_certify(p * 3, budget2, 1 << 20))

    def test_bls75_bounded_theorems_certify_beyond_theorem_one(self):
        # n = 1180591620717411317671 (71-bit): Theorem 1 cannot factor
        # n+-1 fully, and Pocklington/Morrison both return None, but
        # Combined Theorems 2 and 3 with the factoring bound B certify
        # primality exactly - the only classical certifier for this prime.
        import time as _time
        from qwen_learning.arms import (_bls75_bounded_certify, _bls75_certify,
                                        _morrison_certify, _pocklington_certify,
                                        _Budget)
        p = 1180591620717411317671
        for certifier in (_bls75_certify, _pocklington_certify,
                          _morrison_certify):
            budget = _Budget(16_000_000, _time.perf_counter() + 300)
            self.assertIsNone(certifier(p, budget, 1 << 20))
        budget = _Budget(16_000_000, _time.perf_counter() + 300)
        self.assertTrue(_bls75_bounded_certify(p, budget, 1 << 20))
        budget2 = _Budget(16_000_000, _time.perf_counter() + 300)
        self.assertIn(_bls75_bounded_certify(p * 3, budget2, 1 << 20),
                      (False, None))

    def test_jacobi_and_lucas_chain_match_definition(self):
        import time as _time
        from qwen_learning.arms import _Budget, _jacobi, _lucas_uv
        budget = _Budget(1_000_000, _time.perf_counter() + 60)
        self.assertEqual(_jacobi(2, 7), 1)
        self.assertEqual(_jacobi(2, 3), -1)
        self.assertEqual(_jacobi(3, 5), -1)
        self.assertEqual(_jacobi(0, 5), 0)
        self.assertEqual(_jacobi(5, 5), 0)
        for modulus in (97, 101, 65537):
            for Q in (-1, 2, 3):
                for P in (1, 4, 15, 33):
                    u0, u1 = 0, 1
                    for k in range(2, 24):
                        u0, u1 = u1, (P * u1 - Q * u0) % modulus
                        chain = _lucas_uv(k, P, Q, modulus, budget)[0]
                        self.assertEqual(chain, u1, (k, P, Q, modulus))

    def test_ecm_backtrack_recovers_split_when_both_factors_hit_together(self):
        # sigma-6 Suyama curve, B1 = 2**10: both factors of 66931 * 69119
        # are hit by the same prime power, so the per-power gcd equals n;
        # the bit-level backtrack must isolate 69119 instead of returning
        # None (the old gcd==n behavior discarded this split).
        import math as _math
        import time as _time
        from qwen_learning.arms import _Budget, _ecm_curve
        b1 = 1 << 10
        flags = bytearray(b'\x01') * (b1 + 1)
        flags[0:2] = b'\x00\x00'
        for divisor in range(2, _math.isqrt(b1) + 1):
            if flags[divisor]:
                start = divisor * divisor
                flags[start:b1 + 1:divisor] = b'\x00' * ((b1 - start) // divisor + 1)
        n = 66931 * 69119
        budget = _Budget(1 << 30, _time.perf_counter() + 60)
        self.assertIn(_ecm_curve(n, n, 6, flags, b1, budget), (66931, 69119))

    def test_lehman_splits_midrange_semiprimes(self):
        # Lehman's deterministic method: ceil(n^(1/3)) exact search steps;
        # a 40-bit semiprime with distant factors splits in a handful of
        # steps and the full receipt path certifies the factors exactly.
        p, q = 1000003, 1000033
        n = p * q
        from qwen_learning.arms import _Budget, _lehman_split
        import time as _time
        budget = _Budget(100_000, _time.perf_counter() + 60)
        divisor = _lehman_split(n, budget)
        self.assertIn(divisor, (p, q))
        self.assertLess(budget.evaluations, 100_000)
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 4_000_000, "timeout_ms": 120_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="lehman", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))

    def test_siqs_splits_known_semiprimes(self):
        # Self-initializing QS: deterministic winners, primes just above
        # powers of two. The full receipt path uses the 97-bit winner; the
        # 113-bit winner exercises the extended band - its 57-bit factors
        # are provable by the deterministic Miller-Rabin bound, so the
        # former certification ceiling no longer applies.
        p, q = 281474976710677, 281474993487889
        n = p * q
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 300_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="siqs", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"], {"factors": sorted([p, q])})
        self.assertTrue(verify_receipt(receipt))
        # The extended band splits 113-bit semiprimes through the arm
        # itself (the splitter returns one of the factors), and the direct
        # sieve agrees.
        from qwen_learning.siqs import siqs as direct_siqs
        big_p, big_q = 72057594037928017, 72057594306363403
        self.assertIn(direct_siqs(big_p * big_q, B=8000, M=1 << 16, max_a=400),
                       (big_p, big_q))
        from qwen_learning.arms import _siqs_split
        import time as _time
        from qwen_learning.arms import _Budget
        budget = _Budget(16_000_000, _time.perf_counter() + 180)
        self.assertIn(_siqs_split(big_p * big_q, budget), (big_p, big_q))

    def test_siqs_verified_128_bit_frontier(self):
        # The extended band carries verified receipts to 128 bits: the
        # sieve finds the 64-bit prime factor, the deterministic
        # Miller-Rabin bound certifies it, and the smooth cofactor falls
        # to the exact wheel. Measured at ~25 s on this machine.
        p, q = 18446744073709551557, 18374686479671623681
        n = p * q
        self.assertEqual(n.bit_length(), 128)
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 600_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="siqs", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        factors = receipt["candidate"]["factors"]
        self.assertEqual(math.prod(factors), n)
        self.assertIn(p, factors)
        self.assertTrue(verify_receipt(receipt))

    def test_verified_receipt_with_65_bit_ecpp_factor(self):
        # A 128-bit semiprime whose 64-bit factor certifies by
        # deterministic Miller-Rabin and whose 65-bit factor (2^64 + 13)
        # sits beyond that bound - the checker's exact ladder (BLS75 or
        # the Goldwasser-Kilian downrun) certifies it, one verified
        # receipt for the pair. Measured at ~15 s on this machine.
        p64, p65 = 18446744073709551557, 18446744073709551629
        n = p64 * p65
        self.assertEqual(n.bit_length(), 128)
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 600_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="siqs", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"]["factors"], sorted([p64, p65]))
        self.assertTrue(verify_receipt(receipt))

    def test_verified_130_bit_receipt_ecpp_essential(self):
        # The crown: the 66-bit factor 36893488147419104491 has unsmooth
        # n-1 AND n+1, so BLS75, Pocklington and Morrison all return None
        # (measured below) - the Goldwasser-Kilian downrun is the ONLY
        # exact certifier, and the full 130-bit receipt verifies in ~15 s.
        from qwen_learning.arms import (_bls75_certify, _morrison_certify,
                                        _pocklington_certify, _Budget)
        p64, r66 = 18446744073709551557, 36893488147419104491
        n = p64 * r66
        self.assertEqual(n.bit_length(), 130)
        for certifier in (_bls75_certify, _pocklington_certify,
                          _morrison_certify):
            budget = _Budget(16_000_000, __import__("time").perf_counter() + 60)
            self.assertIsNone(certifier(r66, budget, 1 << 16))
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 16_000_000, "timeout_ms": 600_000},
               "verify": "independent_prime_product"}
        receipt = dispatch(job, strategy="siqs", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(receipt["candidate"]["factors"], sorted([p64, r66]))
        self.assertTrue(verify_receipt(receipt))

    def test_verified_132_bit_receipt_double_large_prime(self):
        # The double-large-prime band: the lp-sieve plus the CRT batch
        # inversion extends the sieve past 130 bits - a 132-bit semiprime
        # with a 66-bit prime factor carries a fully verified receipt in
        # ~15 s (the 66-bit factor certified by the exact ladder).
        import qwen_learning.arms as arms_mod
        arms_mod._SIQS_DOUBLE_LP = True
        try:
            n = 73786976294838206421 * 73786976277658337269
            self.assertEqual(n.bit_length(), 132)
            job = {"kind": "integer_factorization", "problem": {"n": n},
                   "budget": {"max_evaluations": 16_000_000, "timeout_ms": 600_000},
                   "verify": "independent_prime_product"}
            receipt = dispatch(job, strategy="siqs", compare_baseline=False)
            self.assertEqual(receipt["status"], "verified", receipt["errors"])
            self.assertIn(73786976277658337269, receipt["candidate"]["factors"])
            self.assertTrue(verify_receipt(receipt))
        finally:
            arms_mod._SIQS_DOUBLE_LP = False

    def test_verified_134_bit_receipt_two_67_bit_factors(self):
        # The current frontier: a 134-bit semiprime with TWO 67-bit prime
        # factors, both above the Miller-Rabin bound - the double-large-
        # prime sieve splits it and the exact ladder certifies both.
        import qwen_learning.arms as arms_mod
        arms_mod._SIQS_DOUBLE_LP = True
        try:
            n = 147573952555316674417 * 147573952589676412909
            self.assertEqual(n.bit_length(), 134)
            job = {"kind": "integer_factorization", "problem": {"n": n},
                   "budget": {"max_evaluations": 16_000_000, "timeout_ms": 600_000},
                   "verify": "independent_prime_product"}
            receipt = dispatch(job, strategy="siqs", compare_baseline=False)
            self.assertEqual(receipt["status"], "verified", receipt["errors"])
            self.assertEqual(receipt["candidate"]["factors"],
                             sorted([147573952555316674417, 147573952589676412909]))
            self.assertTrue(verify_receipt(receipt))
        finally:
            arms_mod._SIQS_DOUBLE_LP = False

    def test_verified_136_bit_receipt_two_69_bit_factors(self):
        # The current frontier: 136 bits, two 69-bit prime factors both
        # beyond the Miller-Rabin bound - double-large-prime sieve plus
        # the exact certification ladder, ~30 s end to end.
        import qwen_learning.arms as arms_mod
        arms_mod._SIQS_DOUBLE_LP = True
        try:
            n = 295147905110633349113 * 295147905179352825833
            self.assertEqual(n.bit_length(), 136)
            job = {"kind": "integer_factorization", "problem": {"n": n},
                   "budget": {"max_evaluations": 16_000_000, "timeout_ms": 600_000},
                   "verify": "independent_prime_product"}
            receipt = dispatch(job, strategy="siqs", compare_baseline=False)
            self.assertEqual(receipt["status"], "verified", receipt["errors"])
            self.assertEqual(receipt["candidate"]["factors"],
                             sorted([295147905110633349113, 295147905179352825833]))
            self.assertTrue(verify_receipt(receipt))
        finally:
            arms_mod._SIQS_DOUBLE_LP = False

    def test_siqs_large_prime_variant_reaches_121_bits(self):
        # Single-large-prime variation: partial relations keyed by their
        # residual pair up into full relations, stretching the sieve to a
        # 121-bit semiprime in seconds on this machine (the pre-variation
        # documented range ended at 113 bits).
        from qwen_learning.siqs import siqs as direct_siqs
        p, q = 1152921504606847009, 1152922604118474757
        self.assertIn(direct_siqs(p * q, B=8000, M=1 << 16, max_a=1200), (p, q))

    def test_verifier_never_reads_caller_data_after_authentication(self):
        import qwen_learning.arms as arms
        receipt = dispatch(minimization())
        compare = arms.hmac.compare_digest

        def mutate_after_auth(left, right):
            receipt['candidate']['x'] = -1
            receipt['status'] = 'rejected'
            return compare(left, right)

        with patch('qwen_learning.arms.hmac.compare_digest', side_effect=mutate_after_auth):
            self.assertTrue(verify_receipt(receipt))
        self.assertFalse(verify_receipt(receipt))

    def test_schema_contains_only_allowlisted_jobs(self):
        self.assertEqual(len(registry_schema()['oneOf']), 6)
        self.assertEqual(len(tools_schema()), 6)
        factor_schema = next(s for s in registry_schema()['oneOf']
                             if s['properties']['kind']['const'] == 'integer_factorization')
        self.assertNotIn('maximum', factor_schema['properties']['problem']['properties']['n'])
        tower_schema = next(s for s in registry_schema()['oneOf']
                            if s['properties']['kind']['const'] == 'inverse_tower')
        self.assertIn('observations', tower_schema['properties']['problem']['required'])

    def test_pattern_end_to_end_and_failed_holdout(self):
        job = {'kind': 'numeric_pattern_fit', 'problem': {
            'training': [{'x': x, 'y': x*x+1} for x in range(5)],
            'validation': [{'x': x, 'y': x*x+1} for x in range(5, 8)],
            'predict_x': [9], 'max_degree': 2},
            'budget': {'max_evaluations': 10000, 'timeout_ms': 1000},
            'verify': 'independent_rational_holdout'}
        result = dispatch(job)
        self.assertEqual(result['status'], 'verified')
        self.assertEqual(result['candidate']['predictions'], [{'x': 9, 'y': [82, 1]}])
        self.assertEqual(result['candidate']['claim'], 'finite_validation_only')
        self.assertTrue(verify_receipt(result))
        self.assertEqual(result['baseline']['status'], 'verified')
        job['problem']['validation'][0]['y'] += 1
        result = dispatch(job)
        self.assertEqual(result['status'], 'rejected')
        self.assertFalse(verify_receipt(result))


if __name__ == '__main__':
    unittest.main()
