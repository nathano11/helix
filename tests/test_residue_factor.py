import copy
import math
import time
import unittest
from unittest.mock import patch

from qwen_learning import residue_factor as rf


def oracle(n):
    result, divisor = [], 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            result.append(divisor)
            n //= divisor
        else:
            divisor += 1
    if n > 1:
        result.append(n)
    return result


class ResidueFactorTests(unittest.TestCase):
    def test_primitive_masks_exact_for_every_residue(self):
        for modulus in rf.MODULI:
            squares = {r*r % modulus for r in range(modulus)}
            for n in range(modulus):
                mask = rf.build_mask(n, (modulus,))
                for a in range(modulus):
                    self.assertEqual(mask.permits(a), (a*a-n) % modulus in squares)

    def test_combined_lcm_and_nested_views_not_independent(self):
        for n in range(192):
            mask = rf.build_mask(n, (16, 24))
            self.assertEqual(mask.period, 48)
            for a in range(48):
                expected = all(any((a*a-n-b*b) % m == 0 for b in range(m)) for m in (16, 24))
                self.assertEqual(mask.permits(a), expected)
            all_mask = rf.build_mask(n, rf.MODULI)
            maximum = rf.build_mask(n, (64, 96))
            self.assertEqual(all_mask.period, 192)
            self.assertEqual(all_mask.bits, maximum.bits)

    def test_true_factor_square_never_pruned(self):
        for p in range(3, 80, 2):
            for q in range(p, 80, 2):
                a, b = (p+q)//2, (q-p)//2
                n = p*q
                self.assertEqual(a*a-n, b*b)
                for moduli in ((16, 24), (64, 96), rf.MODULI):
                    self.assertTrue(rf.build_mask(n, moduli).permits(a))

    def test_exhaustive_small_all_views_and_exact_baseline(self):
        for n in range(2, 513):
            expected = oracle(n)
            for view in rf.fixed_views():
                result = rf.run_experiment(n, view=view, max_positions=16)
                self.assertEqual(result['status'], 'verified', (n, view, result['errors']))
                self.assertEqual(result['candidate']['factors'], expected)
                self.assertEqual(result['baseline']['status'], 'verified')
                self.assertEqual(result['baseline']['candidate'], result['candidate'])

    def test_same_authorized_search_prefix_and_less_exact_square_work(self):
        result = rf.run_experiment(1009*1063, view='mod16_24', max_positions=128)
        self.assertEqual(result['status'], 'verified')
        residue = result['cost']['residue']['searches'][0]
        plain = result['baseline']['cost']['residue']['searches'][0]
        for key in ('n', 'start', 'stop_exclusive', 'found_a', 'found_divisor', 'covered_positions'):
            self.assertEqual(residue[key], plain[key])
        self.assertLessEqual(residue['square_tests'], plain['square_tests'])
        work = result['cost']['work']
        self.assertGreater(work['quadratic_residue_build'], 0)
        self.assertGreater(work['input_residue_sensor'], 0)
        self.assertGreater(work['mask_intersection'], 0)
        self.assertFalse(result['cost']['residue']['cache_used'])

    def test_prime_powers_boundaries_and_window_fallback(self):
        for n in (2, 3, 65536, 3**20, 4294967291, 4294967295, 65521*65519):
            result = rf.run_experiment(n, view='mod64_96', max_positions=1)
            self.assertEqual(result['status'], 'verified', (n, result['errors']))
            self.assertEqual(result['candidate']['factors'], oracle(n))
            self.assertTrue(rf.verify_experiment_receipt(result))
        result = rf.run_experiment(101*1009, view='mod16', max_positions=1)
        self.assertGreater(result['cost']['residue']['fallback_calls'], 0)

    def test_inputs_beyond_32_bits_are_verified_exactly(self):
        # Fermat F5: the first factorization target above the old 32-bit cap.
        n = 2**32 + 1
        result = rf.run_experiment(n, view='mod16_24', max_positions=64)
        self.assertEqual(result['status'], 'verified', result['errors'])
        self.assertEqual(result['candidate']['factors'], [641, 6700417])
        self.assertTrue(rf.verify_experiment_receipt(result))
        # Fermat F6: its large prime factor exercises the extended verifier.
        n = 2**64 + 1
        result = rf.run_experiment(n, view='mod16_24', max_positions=64)
        self.assertEqual(result['status'], 'verified', result['errors'])
        self.assertEqual(result['candidate']['factors'], [274177, 67280421310721])
        self.assertTrue(rf.verify_experiment_receipt(result))

    def test_budget_deadline_and_input_bounds(self):
        result = rf.run_experiment(1009*1013, max_evaluations=1)
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertIsNone(result['candidate'])
        self.assertLessEqual(result['cost']['evaluations'], 1)
        for kwargs in ({'n': True}, {'n': 1}, {'n': -3}, {'n': 77, 'view': 'mod999999'},
                       {'n': 77, 'max_positions': 0}, {'n': 77, 'timeout_ms': True}):
            self.assertEqual(rf.run_experiment(**kwargs)['status'], 'rejected')
        for moduli in ((16, 16), (), (True,), (2**24,)):
            with self.assertRaises(ValueError):
                rf.build_mask(77, moduli)
        budget = rf.WorkBudget(1000, time.perf_counter()-1)
        with self.assertRaises(rf.ExperimentBudgetExhausted):
            rf.build_mask(77, (16,), budget)

    def test_receipts_reject_tampering_and_new_process(self):
        result = rf.run_experiment(77)
        self.assertTrue(rf.verify_experiment_receipt(result, timeout_ms=1000))
        for field, value in (('view', 'plain'), ('candidate', {'factors': [77]}), ('cost', {'verified_elapsed_ms': 0})):
            altered = copy.deepcopy(result)
            altered[field] = value
            self.assertFalse(rf.verify_experiment_receipt(altered))
        with patch('qwen_learning.residue_factor._KEY', b'other_process'):
            self.assertFalse(rf.verify_experiment_receipt(result))
        self.assertFalse(rf.verify_experiment_receipt(result, timeout_ms=0))
        self.assertEqual(result['job']['split'], 'evaluation')
        train = rf.run_experiment(77, split='training')
        self.assertTrue(rf.verify_experiment_receipt(train))
        train['job']['split'] = 'evaluation'
        self.assertFalse(rf.verify_experiment_receipt(train))

    def test_cache_key_period_bounds_and_charged_cold_warm_work(self):
        rf.clear_mask_cache()
        cold_budget = rf.WorkBudget(10000, time.perf_counter()+1)
        cold = rf.build_mask(77, (16,24), cold_budget, use_cache=True)
        warm_budget = rf.WorkBudget(10000, time.perf_counter()+1)
        warm = rf.build_mask(77+48, (16,24), warm_budget, use_cache=True)
        self.assertEqual(cold, warm)
        self.assertGreater(cold_budget.work['quadratic_residue_build'], 0)
        self.assertEqual(warm_budget.work, {'cache_residue_sensor': 1, 'mask_cache_lookup': 1, 'mask_cache_hit': 1})
        for n in range(192):
            rf.build_mask(n, (64,96), use_cache=True)
            rf.build_mask(n, (16,24), use_cache=True)
            rf.build_mask(n, (64,), use_cache=True)
        self.assertLessEqual(rf.mask_cache_info()['entries'], 256)
        first = rf.run_experiment(1009*1063, cache_mode='cold', max_positions=64)
        second = rf.run_experiment(1009*1063, cache_mode='warm', max_positions=64)
        self.assertEqual(first['status'], 'verified')
        self.assertEqual(second['status'], 'verified')
        self.assertTrue(second['cost']['residue']['cache_used'])
        self.assertTrue(rf.verify_experiment_receipt(second))

    def test_verifier_consumes_authenticated_private_snapshot(self):
        receipt = rf.run_experiment(77)
        compare = rf.hmac.compare_digest

        def mutate_after_auth(left, right):
            receipt['candidate']['factors'][:] = [77]
            receipt['job']['n'] = 91
            receipt['status'] = 'rejected'
            return compare(left, right)

        with patch('qwen_learning.residue_factor.hmac.compare_digest', side_effect=mutate_after_auth):
            self.assertTrue(rf.verify_experiment_receipt(receipt))
        self.assertFalse(rf.verify_experiment_receipt(receipt))

    def test_verification_checks_deadline_after_final_operation(self):
        budget = rf.WorkBudget(100, time.perf_counter()+1)
        original_tick = budget.tick

        def last_operation_crosses_deadline(kind):
            original_tick(kind)
            budget.deadline = time.perf_counter()-1

        budget.tick = last_operation_crosses_deadline
        with self.assertRaises(rf.ExperimentBudgetExhausted):
            rf._verify(2, {'factors': [2]}, budget)


if __name__ == '__main__':
    unittest.main()
