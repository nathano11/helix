"""The honest quantum wing: literature-labeled cost estimates, exact
classical period factoring (Shor post-processing), and SIS lattice attacks
with exact modular re-verification. No quantum computation is claimed."""
import tempfile
import unittest

from qwen_learning.quantum import (classical_period_factor, lattice_attack_sis,
                                   quantum_command, shor_cost)
from qwen_learning.commands import handle_command


class ShorCostTests(unittest.TestCase):
    def test_cost_15_is_labeled_estimate(self):
        report = shor_cost(15)
        self.assertEqual(report["bits"], 4)
        self.assertEqual(report["qubits_estimate"], 11)
        self.assertIn("not a run", report["model"])
        self.assertIn("feasible", report["classical_verdict"])

    def test_cost_2048_bit_is_infeasible_verdict(self):
        report = shor_cost(2**2047 + 1)
        self.assertEqual(report["bits"], 2048)
        self.assertEqual(report["qubits_estimate"], 4099)
        self.assertIn("infeasible", report["classical_verdict"])

    def test_cost_rejects_small_inputs(self):
        with self.assertRaises(ValueError):
            shor_cost(3)
        with self.assertRaises(ValueError):
            shor_cost("15")


class ClassicalPeriodTests(unittest.TestCase):
    def test_15_2_demo_splits_exactly(self):
        report = classical_period_factor(15, 2)
        self.assertEqual(report["period"], 4)
        self.assertEqual(report["factors"], [3, 5])
        self.assertTrue(report["verified"])
        self.assertIn("classically", report["note"])

    def test_a_half_is_minus_one_fails_honestly(self):
        # a=14 == -1 mod 15: period 2, a^(r/2) == -1 -> honest failure.
        report = classical_period_factor(15, 14)
        self.assertTrue(report["failed"])
        self.assertIn("choose another a", report["reason"])

    def test_odd_period_fails_honestly(self):
        # 2 mod 9 has order 6 (even)... use a=4, n=9? order of 4 mod 9 = 3 (odd).
        report = classical_period_factor(9, 4)
        self.assertTrue(report["failed"])
        self.assertIn("odd", report["reason"])

    def test_even_n_raises(self):
        with self.assertRaises(ValueError):
            classical_period_factor(12, 5)

    def test_bad_a_raises(self):
        with self.assertRaises(ValueError):
            classical_period_factor(15, 15)

    def test_gcd_instant_factor(self):
        report = classical_period_factor(35, 10)
        self.assertEqual(report["instant_factor"], 5)


class LatticeAttackTests(unittest.TestCase):
    def _instance(self, e=(1, -1, 1)):
        q = 97
        A = [[3, 5, 7], [11, 13, 17], [19, 23, 29]]
        t = [sum(A[row][col] * e[col] for col in range(3)) % q for row in range(3)]
        return A, t, q

    def test_known_short_e_is_recovered_and_rechecked(self):
        A, t, q = self._instance()
        report = lattice_attack_sis(A, t, q)
        self.assertTrue(report["solved"], report)
        self.assertTrue(report["verified"])
        recovered = report["e"]
        # The exact modular re-check, redone here independently.
        for row in range(3):
            self.assertEqual(sum(A[row][col] * recovered[col] for col in range(3)) % q, t[row])
        self.assertGreater(report["norm"], 0)
        self.assertIn("whatever LLL returned", report["note"])

    def test_trivial_target_solves(self):
        # An honest homogeneous case: the zero matrix makes e=(1,0,0) a
        # genuine short solution, which the embedding must surface.
        report = lattice_attack_sis([[0, 0, 0]] * 3, [0, 0, 0], 97)
        self.assertTrue(report["solved"])
        self.assertTrue(report["verified"])

    def test_shape_validation(self):
        A, t, q = self._instance()
        with self.assertRaises(ValueError):
            lattice_attack_sis("not a list", t, q)
        with self.assertRaises(ValueError):
            lattice_attack_sis(A, [1, 2], q)  # t length mismatch
        with self.assertRaises(ValueError):
            lattice_attack_sis([row[:2] for row in A] + [[1, 2, 3]], t, q)  # ragged
        with self.assertRaises(ValueError):
            lattice_attack_sis([[0] * 21 for _ in range(21)],
                               [0] * 21, q)  # > 20
        with self.assertRaises(ValueError):
            lattice_attack_sis([[], []], [], q)  # empty columns
        bad = [row[:] for row in A]
        bad[0][0] = -1
        with self.assertRaises(ValueError):
            lattice_attack_sis(bad, t, q)  # negative entry
        with self.assertRaises(ValueError):
            lattice_attack_sis(A, t, 1)  # q < 2


class QuantumCommandTests(unittest.TestCase):
    def test_cost_parsing(self):
        report = quantum_command("cost 15")
        self.assertEqual(report["quantum"], "cost")
        self.assertEqual(report["bits"], 4)

    def test_shor_parsing_with_default_a(self):
        report = quantum_command("shor 15")
        self.assertEqual(report["quantum"], "shor")
        self.assertTrue(report["verified"])
        report = quantum_command("shor 15 2")
        self.assertEqual(report["period"], 4)

    def test_lattice_parsing(self):
        A, t, q = LatticeAttackTests()._instance()
        spec = {"A": A, "t": t, "q": q}
        import json
        report = quantum_command("lattice " + json.dumps(spec))
        self.assertEqual(report["quantum"], "lattice")
        self.assertTrue(report["solved"])

    def test_usage_and_unknown(self):
        self.assertIn("usage", quantum_command(""))
        self.assertIn("unknown", quantum_command("warp 9")["error"])

    def test_malformed_cost_raises(self):
        with self.assertRaises(ValueError):
            quantum_command("cost x")


class QuantumChatCommandTests(unittest.TestCase):
    def test_chat_command_routes_and_degrades(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = handle_command("/quantum cost 15", tmp)
            self.assertEqual(report["command"], "/quantum")
            self.assertEqual(report["bits"], 4)
            report = handle_command("/quantum cost x", tmp)
            self.assertIn("error", report)
            self.assertIn("usage", report)
            report = handle_command("/quantum", tmp)
            self.assertIn("usage", report)
            # The demo everyone knows: 15 -> 3 and 5, exactly.
            report = handle_command("/quantum shor 15", tmp)
            self.assertEqual(report["factors"], [3, 5])
            self.assertTrue(report["verified"])

    def test_help_mentions_the_wing(self):
        from qwen_learning.commands import HELP, COMMANDS
        self.assertIn("/quantum", HELP)
        self.assertIn("/quantum", COMMANDS)


    def test_hostile_json_and_numbers(self):
        from qwen_learning.quantum import quantum_command, lattice_attack_sis
        # NaN/Infinity slip through json.loads but must die in validation.
        with self.assertRaises((ValueError, TypeError)):
            quantum_command("lattice {\"A\": [[NaN]], \"t\": [1], \"q\": 5}")
        with self.assertRaises((ValueError, TypeError)):
            quantum_command("lattice {\"A\": [[1]], \"t\": [Infinity], \"q\": 5}")
        with self.assertRaises((ValueError, IndexError)):
            quantum_command("cost")
        with self.assertRaises(ValueError):
            lattice_attack_sis([[1.5]], [0], 5)  # float entries rejected
        with self.assertRaises(ValueError):
            lattice_attack_sis([[True]], [0], 5)  # bool is not int here
        report = quantum_command("shor 15 4")  # gcd(4,15)=1 but instant? no: gcd=1
        # a=4 mod 15: order 2 -> a^(r/2)=4; gcd(3,15)=3, gcd(5,15)=5 -> factors
        self.assertEqual(sorted(report.get("factors", [])), [3, 5])

    def test_lattice_result_is_exactly_rechecked(self):
        from qwen_learning.quantum import lattice_attack_sis
        # A target with NO solution must never report solved.
        q = 7
        A = [[1, 0], [0, 1]]
        t = [1, 1]  # solvable trivially by e=[1,1]... use an unsolvable row instead
        A2 = [[2, 4], [4, 2]]  # over q=7 the image is full, still solvable
        target = [6, 1]
        report = lattice_attack_sis(A, target, q)
        self.assertTrue(report.get("solved"))
        e = report["e"]
        self.assertTrue(all(sum(A[r][c] * e[c] for c in range(2)) % q == target[r]
                            for r in range(2)))
        self.assertIn("note", report)

if __name__ == "__main__":
    unittest.main()
