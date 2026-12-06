"""Metrics counter tests."""
import unittest

from qwen_learning.metrics import Metrics


class MetricsTests(unittest.TestCase):
    def test_inc_snapshot_reset(self):
        metrics = Metrics()
        metrics.inc("requests_by_endpoint./api/job", 3)
        metrics.inc("receipts_verified")
        self.assertEqual(metrics.get("requests_by_endpoint./api/job"), 3)
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["receipts_verified"], 1)
        metrics.reset()
        self.assertEqual(metrics.snapshot(), {})

    def test_names_validated(self):
        metrics = Metrics()
        with self.assertRaises(ValueError):
            metrics.inc("")


if __name__ == "__main__":
    unittest.main()
