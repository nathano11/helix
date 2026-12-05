"""The giant combo learner: pure merge, weights, and hit accounting."""
import tempfile
import unittest
from pathlib import Path

from qwen_learning import arms
from qwen_learning.combo import (fresh_combo, load_combo, merge_order,
                                 observe_bucket, order_for_n, save_combo,
                                 update_weights)


class ComboTests(unittest.TestCase):
    def setUp(self):
        self.registry = list(arms.strategies_for("integer_factorization"))
        self.bucket = "40|p0|f0"
        self.study = {self.bucket: ["pminus1", "squfof"]}
        self.episode = {self.bucket: {"squfof": 9, "pminus1": 3}}
        self.gene = {"strategy": "rho_wheel"}

    def test_merge_order_layer_weights_move_the_order(self):
        # equal weights: study position dominates, then episode wins, then gene
        weights = {"study": 1.0, "episode": 1.0, "gene": 1.0}
        order = merge_order(self.study, self.episode, self.gene, self.bucket, weights)
        self.assertEqual(order[0], "pminus1")  # study top
        # episode weight huge: squfof (9 wins) overtakes pminus1
        weights = {"study": 1.0, "episode": 100.0, "gene": 1.0}
        order = merge_order(self.study, self.episode, self.gene, self.bucket, weights)
        self.assertEqual(order[0], "squfof")
        # gene weight huge: the gene strategy wins the top slot
        weights = {"study": 0.1, "episode": 0.1, "gene": 100.0}
        order = merge_order(self.study, self.episode, self.gene, self.bucket, weights)
        self.assertEqual(order[0], "rho_wheel")
        # every ordering is a permutation of the registry
        for order in (merge_order(self.study, self.episode, self.gene, self.bucket,
                                  {"study": 1.0, "episode": 1.0, "gene": 1.0}),
                      merge_order({}, {}, {}, self.bucket,
                                  {"study": 1.0, "episode": 1.0, "gene": 1.0})):
            self.assertEqual(set(order), set(self.registry))

    def test_order_for_n_uses_its_bucket(self):
        n = 10007 * 10009
        order = order_for_n(n, self.study, self.episode, self.gene,
                            {"study": 1.0, "episode": 1.0, "gene": 1.0})
        self.assertEqual(set(order), set(self.registry))

    def test_update_weights_decays_floors_and_normalizes(self):
        weights = update_weights({"study": 1.0, "episode": 1.0, "gene": 1.0},
                                 {"study": 10, "episode": 1, "gene": 1})
        self.assertGreater(weights["study"], weights["episode"])
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertGreaterEqual(min(weights.values()), 0.1 - 1e-9)
        # a layer with zero hits is floored, never silenced
        weights = update_weights({"study": 1.0, "episode": 1.0, "gene": 1.0},
                                 {"study": 0, "episode": 100, "gene": 0})
        self.assertGreater(weights["study"], 0.0)
        self.assertGreater(weights["gene"], 0.0)

    def test_observe_and_round_trip(self):
        combo = fresh_combo()
        combo["layers"]["study"][self.bucket] = ["pminus1", "squfof"]
        combo["layers"]["episode"][self.bucket] = ["squfof"]
        combo["layers"]["gene"][self.bucket] = ["rho_wheel"]
        combo = observe_bucket(combo, self.bucket, "pminus1")
        self.assertEqual(combo["hits"]["study"], 1)
        self.assertEqual(combo["hits"]["episode"], 0)
        self.assertEqual(combo["hits"]["gene"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combo-policy.json"
            save_combo(str(path), combo)
            loaded = load_combo(str(path))
            self.assertEqual(loaded, combo)
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_combo(str(path))


if __name__ == "__main__":
    unittest.main()
