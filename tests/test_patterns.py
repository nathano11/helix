import copy
import unittest
from unittest.mock import patch

from qwen_learning import patterns as p


class Exhausted(RuntimeError):
    pass


class Budget:
    def __init__(self, maximum=10000):
        self.maximum = maximum
        self.evaluations = 0

    def tick(self):
        if self.evaluations >= self.maximum:
            raise Exhausted("bounded arithmetic exhausted")
        self.evaluations += 1


def job(function=lambda x: x * x + 2 * x - 1, degree=3):
    return {"kind": p.KIND, "problem": {
        "training": [{"x": x, "y": function(x)} for x in range(6)],
        "validation": [{"x": x, "y": function(x)} for x in (6, 7, 8)],
        "predict_x": [9, 10], "max_degree": degree},
        "budget": {"max_evaluations": 10000, "timeout_ms": 1000}, "verify": p.VERIFY}


class PatternTests(unittest.TestCase):
    def test_two_algorithms_agree_on_constant_affine_quadratic_cubic(self):
        cases = [(lambda x: 7, 0), (lambda x: 2 * x - 3, 1), (lambda x: x * x + 2 * x - 1, 2), (lambda x: 3 * x**3 - 7 * x**2 + x - 4, 3)]
        for function, expected_degree in cases:
            with self.subTest(degree=expected_degree):
                task = p.validate_pattern_job(job(function))
                candidates = [p.solve_pattern(task, name, Budget()) for name in p.pattern_strategies()]
                self.assertEqual(candidates[0], candidates[1])
                self.assertEqual(candidates[0]["model"]["degree"], expected_degree)
                self.assertTrue(p.verify_pattern(task, candidates[0], Budget())[0])
                self.assertEqual(candidates[0]["predictions"][0]["y"], [function(9), 1])
                self.assertEqual(candidates[0]["claim"], "finite_validation_only")

    def test_exact_rational_predictions_no_float_rounding(self):
        task = job(degree=1)
        task["problem"]["training"] = [{"x": x, "y": x // 2} for x in (2, 4, 6)]
        task["problem"]["validation"] = [{"x": x, "y": x // 2} for x in (8, 10, 12)]
        task["problem"]["predict_x"] = [11]
        candidate = p.solve_pattern(p.validate_pattern_job(task), "newton", Budget())
        self.assertEqual(candidate["model"]["coefficients"], [[0, 1], [1, 2]])
        self.assertEqual(candidate["predictions"], [{"x": 11, "y": [11, 2]}])
        self.assertTrue(p.verify_pattern(task, candidate, Budget())[0])

    def test_validation_cannot_select_or_modify_model(self):
        task = job(lambda x: x + 2)
        misleading = copy.deepcopy(task)
        for point in misleading["problem"]["validation"]:
            point["y"] = point["x"] ** 3
        original = p.solve_pattern(task, "newton", Budget())
        attacked = p.solve_pattern(misleading, "newton", Budget())
        self.assertEqual(original, attacked)
        passed, reason = p.verify_pattern(misleading, attacked, Budget())
        self.assertFalse(passed)
        self.assertIn("validation", reason)
        self.assertEqual(attacked["model"]["degree"], 1)

    def test_shuffled_observation_order_is_invariant_but_shuffled_labels_reject(self):
        task = job()
        reversed_task = copy.deepcopy(task)
        reversed_task["problem"]["training"].reverse()
        self.assertEqual(p.solve_pattern(task, "newton", Budget()), p.solve_pattern(reversed_task, "newton", Budget()))
        bad = copy.deepcopy(task)
        labels = [r["y"] for r in bad["problem"]["training"]]
        for point, label in zip(bad["problem"]["training"], labels[1:] + labels[:1]):
            point["y"] = label
        candidate = p.solve_pattern(bad, "newton", Budget())
        self.assertEqual(candidate["claim"], "no_training_fit")
        self.assertFalse(p.verify_pattern(bad, candidate, Budget())[0])

    def test_non_polynomial_data_does_not_become_a_claim(self):
        task = job(lambda x: 2**x)
        for strategy in p.pattern_strategies():
            candidate = p.solve_pattern(task, strategy, Budget())
            self.assertIsNone(candidate["model"])
            self.assertFalse(p.verify_pattern(task, candidate, Budget())[0])

    def test_checker_does_not_reuse_solver_or_interpolation(self):
        task = job()
        candidate = p.solve_pattern(task, "newton", Budget())
        with patch.object(p, "_horner", side_effect=AssertionError("solver reused")), patch.object(p, "_newton", side_effect=AssertionError("solver reused")), patch.object(p, "_lagrange", side_effect=AssertionError("solver reused")):
            self.assertTrue(p.verify_pattern(task, candidate, Budget())[0])

    def test_independent_checker_rejects_tampering_and_noncanonical_rationals(self):
        task = job()
        candidate = p.solve_pattern(task, "newton", Budget())
        variants = []
        for mutate in (lambda c: c.update(claim="universal_law"), lambda c: c["model"]["coefficients"].__setitem__(0, [0, 1]), lambda c: c["predictions"][0].update(y=[999, 1]), lambda c: c["predictions"][0].update(y=[2, 2]), lambda c: c["model"]["coefficients"].__setitem__(0, [True, 1]), lambda c: c["model"].update(degree=99)):
            altered = copy.deepcopy(candidate)
            mutate(altered)
            variants.append(altered)
        for altered in variants:
            self.assertFalse(p.verify_pattern(task, altered, Budget())[0])

    def test_data_schema_rejects_leakage_and_underdetermined_search(self):
        def overlap(task):
            task["problem"]["validation"][0]["x"] = 0
        def duplicate(task):
            task["problem"]["training"][1]["x"] = 0
        def underdetermined(task):
            task["problem"]["training"] = task["problem"]["training"][:3]
        for mutate in (overlap, duplicate, underdetermined, lambda t: t["problem"].update(max_degree=True), lambda t: t["problem"]["training"][0].update(y=1.5), lambda t: t["problem"].update(code="print(1)"), lambda t: t["budget"].update(max_evaluations=0), lambda t: t["problem"].update(predict_x=[1, 1])):
            task = job()
            mutate(task)
            with self.assertRaises(ValueError):
                p.validate_pattern_job(task)

    def test_solver_and_checker_share_external_budget_enforcement(self):
        task = job()
        with self.assertRaises(Exhausted):
            p.solve_pattern(task, "newton", Budget(1))
        candidate = p.solve_pattern(task, "newton", Budget())
        with self.assertRaises(Exhausted):
            p.verify_pattern(task, candidate, Budget(1))

    def test_newton_measured_arithmetic_less_than_lagrange_on_cubic(self):
        task = job(lambda x: x**3 + 2 * x - 1)
        budgets = {strategy: Budget() for strategy in p.pattern_strategies()}
        results = {strategy: p.solve_pattern(task, strategy, budgets[strategy]) for strategy in p.pattern_strategies()}
        self.assertEqual(results["newton"], results["lagrange"])
        self.assertLess(budgets["newton"].evaluations, budgets["lagrange"].evaluations)


if __name__ == "__main__":
    unittest.main()
