"""Calibration learner: ECE, curve, bounded shift suggestion, honest
refusals, persistence caps."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning.calibration import (calibration_curve,
                                       expected_calibration_error,
                                       learn_calibration,
                                       suggest_calibration)


def _calibrated_pairs():
    """Deterministic exact calibration: per confidence level, the success
    rate equals the confidence exactly (20 samples each)."""
    pairs = []
    for level in range(1, 10):
        confidence = level / 10
        for i in range(20):
            pairs.append((confidence, 1 if i < level * 2 else 0))
    return pairs


class CalibrationTests(unittest.TestCase):
    def test_perfectly_calibrated_pairs_have_low_ece(self):
        self.assertLess(expected_calibration_error(_calibrated_pairs()), 0.05)

    def test_overconfident_pairs_suggest_negative_shift_that_helps(self):
        pairs = [(0.9, 1 if i % 2 == 0 else 0) for i in range(200)]  # 50% true
        report = suggest_calibration(pairs)
        self.assertIsNotNone(report["shift"])
        self.assertLess(report["shift"], 0)
        self.assertLess(report["ece_after"], report["ece_before"])
        self.assertEqual(report["model"], "replay estimate, not a proof")

    def test_underconfident_pairs_suggest_positive_shift(self):
        pairs = [(0.1, 1 if i % 10 != 0 else 0) for i in range(200)]  # 90% true
        report = suggest_calibration(pairs)
        self.assertIsNotNone(report["shift"])
        self.assertGreater(report["shift"], 0)
        self.assertLess(report["ece_after"], report["ece_before"])

    def test_too_few_pairs_refuse_honestly(self):
        report = suggest_calibration([(0.9, 1)] * 10, min_pairs=20)
        self.assertIsNone(report["shift"])
        self.assertIn("insufficient", report["reason"])

    def test_already_calibrated_stays_put(self):
        pairs = _calibrated_pairs()[:100]
        report = suggest_calibration(pairs)
        self.assertIsNone(report["shift"])

    def test_clamping_and_bad_input_rejection(self):
        self.assertEqual(expected_calibration_error([(1.5, 1), (-0.5, 0)]), 0.0)
        with self.assertRaises(ValueError):
            expected_calibration_error([(float("nan"), 1)])
        with self.assertRaises(ValueError):
            expected_calibration_error([(0.5, 2)])
        with self.assertRaises(ValueError):
            expected_calibration_error("not pairs")
        with self.assertRaises(ValueError):
            expected_calibration_error([(0.5, 1)], bins=1)

    def test_curve_covers_all_bins(self):
        curve = calibration_curve(_calibrated_pairs(), bins=10)
        self.assertEqual(len(curve), 10)
        self.assertTrue(all(set(bucket) == {"confidence_mean", "accuracy", "count"}
                            for bucket in curve.values()))
        self.assertEqual(sum(bucket["count"] for bucket in curve.values()),
                         len(_calibrated_pairs()))

    def test_learn_calibration_persists_and_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(70):
                learn_calibration(tmp, [(0.9, 1), (0.9, 0)] * 20)
            payload = json.loads((Path(tmp) / "calibration.json").read_text())
            self.assertEqual(len(payload), 64)
            self.assertTrue(all(set(record) == {"ece", "shift", "n", "at"}
                                for record in payload))
            self.assertLessEqual(payload[-1]["ece"], 0.51)



class AdversarialCalibrationTests(unittest.TestCase):
    def test_min_pairs_validation(self):
        with self.assertRaises(ValueError):
            suggest_calibration([(0.5, 1)] * 10, min_pairs=0)
        with self.assertRaises(ValueError):
            suggest_calibration([(0.5, 1)] * 10, min_pairs="many")

    def test_smallest_magnitude_shift_wins_ties(self):
        # 20x (0.56, 0): every shift in [-0.60, -0.56] clamps into bin 0
        # and gives the same minimum ECE (0.0). The smallest magnitude
        # (-0.56) must win over -0.60.
        pairs = [(0.56, 0)] * 20
        report = suggest_calibration(pairs, min_pairs=2)
        self.assertIsNotNone(report["shift"])
        self.assertEqual(report["shift"], -0.56)
        self.assertEqual(report["ece_after"], 0.0)
        self.assertIn("estimate", report["model"])

    def test_clamping_in_shifted_grid(self):
        pairs = [(0.95, 1)] * 20 + [(0.99, 0)] * 5
        report = suggest_calibration(pairs, min_pairs=2)
        self.assertIsNotNone(report["shift"])
        self.assertGreaterEqual(report["shift"], -0.6)
        self.assertLessEqual(report["shift"], 0.6)

if __name__ == "__main__":
    unittest.main()
