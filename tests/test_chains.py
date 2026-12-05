"""Chain learner: verified composition, evolution, persistence, and the
combo v2 chain layer."""
import tempfile
import unittest
from pathlib import Path

from qwen_learning import arms
from qwen_learning.chains import (evolve_chains, load_chains, run_chain,
                                  save_chains, validate_chain)
from qwen_learning.combo import (fresh_combo, load_combo, merge_order,
                                 save_combo)

N = 10007 * 10009
JOB = {"kind": "integer_factorization", "problem": {"n": N},
       "budget": {"max_evaluations": 400_000, "timeout_ms": 5_000},
       "verify": "independent_prime_product"}


class ChainTests(unittest.TestCase):
    def test_run_chain_stages_are_verified_and_complete(self):
        chain = [["wheel_trial", 0.5], ["squfof", 0.5]]
        result = run_chain(JOB, chain, 400_000, 5_000)
        self.assertTrue(result["fully_factored"])
        self.assertEqual(math_prod(result["factors"]), N)
        # every stage receipt is independently verified
        self.assertTrue(result["receipts"])
        for receipt in result["receipts"]:
            self.assertIn(receipt["status"], ("verified", "factor", "budget_exhausted"))
        self.assertTrue(any(r["status"] == "verified" for r in result["receipts"]))

    def test_validate_chain_rejects_bad_stages(self):
        with self.assertRaises(ValueError):
            validate_chain([])
        with self.assertRaises(ValueError):
            validate_chain([["wheel_trial", 0.5], ["wheel_trial", 0.6], ["wheel_trial", 0.6],
                            ["wheel_trial", 0.6], ["wheel_trial", 0.6]])
        with self.assertRaises(ValueError):
            validate_chain([["not_a_strategy", 0.5]])
        with self.assertRaises(ValueError):
            validate_chain([["wheel_trial", 1.5]])

    def test_evolve_chains_finds_a_fully_factoring_champion(self):
        evolved = evolve_chains(JOB, generations=2, population=6, seed=0,
                                max_evaluations=400_000, timeout_ms=5_000)
        champion = evolved["champion"]
        self.assertIsNotNone(champion)
        self.assertTrue(champion["fully_factored"])
        self.assertEqual(math_prod(champion["factors"]), N)
        validate_chain(champion["chain"])

    def test_chains_round_trip_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chains.json"
            save_chains(str(path), {"k": {"chain": [["squfof", 1.0]]}})
            loaded = load_chains(str(path))
            self.assertEqual(loaded["buckets"]["k"]["chain"], [["squfof", 1.0]])
            path.write_text("junk", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_chains(str(path))

    def test_combo_v1_migrates_to_v2_with_chain_layer(self):
        v1 = {"version": "combo-v1",
              "weights": {"study": 0.4, "episode": 0.35, "gene": 0.25},
              "hits": {"study": 2, "episode": 1, "gene": 0},
              "layers": {"study": {"b": ["squfof"]}, "episode": {}, "gene": {}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combo-policy.json"
            save_combo(str(path), v1)
            migrated = load_combo(str(path))
        self.assertEqual(migrated["version"], "combo-v2")
        self.assertIn("chain", migrated["weights"])
        self.assertIn("chain", migrated["hits"])
        self.assertIn("chain", migrated["layers"])

    def test_merge_order_chain_layer_moves_the_chain_head(self):
        study = {"b": ["pminus1", "squfof"]}
        order = merge_order(study, {}, {}, "b",
                            {"study": 1.0, "episode": 1.0, "gene": 1.0, "chain": 1.0},
                            chain_selection=None)
        self.assertEqual(order[0], "pminus1")
        order = merge_order(study, {}, {}, "b",
                            {"study": 0.1, "episode": 0.1, "gene": 0.1, "chain": 100.0},
                            chain_selection={"strategy": "rho_wheel"})
        self.assertEqual(order[0], "rho_wheel")
        self.assertEqual(set(order), set(arms.strategies_for("integer_factorization")))


def math_prod(values):
    product = 1
    for value in values:
        product *= value
    return product


if __name__ == "__main__":
    unittest.main()
