import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning.geometry_engine import GeometryEngine


class GeometryEngineTests(unittest.TestCase):
    def test_preview_is_read_only_and_window_matches_exact_residues(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "uncreated"
            result = GeometryEngine(path).evaluate(10403, max_positions=100)
            self.assertFalse(path.exists())
            self.assertIsNone(result["fermat"]["search"])
            view = result["fermat"]["view"]
            self.assertEqual(view["period"], 48)
            expected = 0
            for i in range(100):
                a = view["start"] + i
                if all((a*a-10403) % m in {b*b % m for b in range(m)} for m in (8, 16, 24)):
                    expected |= 1 << i
            self.assertEqual(int(view["shared_mask_hex"], 16), expected)
            self.assertEqual(view["survivor_count"], expected.bit_count())

    def test_run_learns_from_signed_training_and_keeps_contracts_separate(self):
        with tempfile.TemporaryDirectory() as root:
            engine = GeometryEngine(root)
            first = engine.evaluate(10403, run=True, max_positions=64)
            self.assertEqual(first["fermat"]["search"]["status"], "verified")
            self.assertTrue(first["policy"]["update"]["updated"])
            self.assertEqual(first["fermat"]["search"]["job"]["split"], "training")
            self.assertEqual(first["policy"]["revision"], 1)
            second = engine.evaluate(10403, max_positions=128)
            self.assertEqual(second["policy"]["revision"], 0)
            third = engine.evaluate(10403, max_positions=64, timeout_ms=2000)
            self.assertEqual(third["policy"]["revision"], 0)

    def test_frozen_run_does_not_write_policy(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "uncreated"
            result = GeometryEngine(path).evaluate(10403, run=True, learn=False)
            self.assertFalse(path.exists())
            self.assertEqual(result["fermat"]["search"]["candidate"]["factors"], [101, 103])
            self.assertFalse(result["policy"]["update"]["updated"])

    def test_rejects_invalid_budgets_before_work(self):
        with tempfile.TemporaryDirectory() as root:
            engine = GeometryEngine(root)
            for kwargs in ({"run": 1}, {"learn": 0}, {"max_positions": 4097},
                           {"max_evaluations": 0}, {"timeout_ms": True}, {"moduli": []}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    engine.evaluate(69, **kwargs)

    def test_learning_enabled_exploits_admitted_view_between_scouts(self):
        with tempfile.TemporaryDirectory() as root:
            selection = {"view": "mod16_24", "revision": 7, "mode": "learned_integer_policy",
                         "measurement_budget": None}
            with patch("qwen_learning.geometry_engine.ResiduePolicy.choose", return_value=selection) as choose:
                result = GeometryEngine(root).evaluate(10403, run=True)
            self.assertEqual(choose.call_count, 1)
            self.assertFalse(choose.call_args.kwargs["explore"])
            self.assertEqual(result["fermat"]["search"]["view"], "mod16_24")


if __name__ == "__main__":
    unittest.main()
