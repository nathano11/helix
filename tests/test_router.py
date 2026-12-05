"""Learned router: deterministic ordering from measured rows only."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning import arms
from qwen_learning.contribution import bucket_key, detect_features
from qwen_learning.strategy_router import learn_router, load_router, route_strategies


class RouterTests(unittest.TestCase):
    def test_learn_router_orders_bucket_winners_first(self):
        rows = [
            {"bucket": "40|p0|f0", "winner": "pminus1"},
            {"bucket": "40|p0|f0", "winner": "pminus1"},
            {"bucket": "40|p0|f0", "winner": "squfof"},
            {"bucket": "24|p0|f0", "winner": "wheel_trial"},
        ]
        table = learn_router(rows)
        self.assertEqual(table["40|p0|f0"][0], "pminus1")
        self.assertEqual(table["40|p0|f0"][1], "squfof")
        self.assertEqual(table["24|p0|f0"][0], "wheel_trial")
        registry = set(arms.strategies_for("integer_factorization"))
        for order in table.values():
            self.assertEqual(set(order), registry)

    def test_route_strategies_unknown_bucket_is_registry_order(self):
        order = route_strategies(10007 * 10009, {})
        self.assertEqual(order, list(arms.strategies_for("integer_factorization")))

    def test_route_strategies_uses_measured_winner_for_bucket(self):
        n = 16777259 ** 2 - 1021 ** 2  # Fermat-close bucket
        key = bucket_key(detect_features(n))
        registry = list(arms.strategies_for("integer_factorization"))
        table = {key: ["fermat_wheel"] + [s for s in registry if s != "fermat_wheel"]}
        order = route_strategies(n, table)
        self.assertEqual(order[0], "fermat_wheel")
        self.assertEqual(set(order), set(registry))

    def test_load_router_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            report = {"rows": [
                {"bucket": "24|p0|f0", "winner": "wheel_trial"},
                {"bucket": "24|p0|f0", "winner": "fermat_wheel"},
            ], "buckets": {}, "contribution": {}}
            path.write_text(json.dumps(report), encoding="utf-8")
            table = load_router(str(path))
            # 1-win tie breaks alphabetically: fermat_wheel before wheel_trial
            self.assertEqual(table["24|p0|f0"][0], "fermat_wheel")
            self.assertEqual(table["24|p0|f0"][1], "wheel_trial")


if __name__ == "__main__":
    unittest.main()