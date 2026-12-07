import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import predictor_shadow, sieve_features


class ShadowPredictorTests(unittest.TestCase):
    def _features(self):
        return sieve_features.extract_features(n_bits=380, engine="homonculus:gnfs",
                                                action={"sieve_mode": "hybrid"}, telemetry={"relations": 100})

    def test_unavailable_provider_abstains_and_records(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(predictor_shadow, "_provider", return_value=None):
            out = predictor_shadow.predict_and_record(self._features(), engine="gnfs", state_dir=root)
            self.assertIn("unavailable", out["abstained"])
            self.assertFalse(out["used"])
            path = Path(root) / predictor_shadow.SHADOW_FILE
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_prediction_is_bounded_and_never_used(self):
        fake = types.SimpleNamespace(FEATURE_SCHEMA=sieve_features.FEATURE_SCHEMA,
                                     predict_action=lambda vector, engine: {"sieve_mode": "special_q",
                                                                           "skew": 1.5, "evil": "drop-table"})
        with tempfile.TemporaryDirectory() as root, mock.patch.object(predictor_shadow, "_provider", return_value=fake):
            out = predictor_shadow.predict_and_record(self._features(), engine="gnfs", state_dir=root)
            self.assertEqual(out["prediction"], {"sieve_mode": "special_q", "skew": 1.5})
            self.assertFalse(out["used"])
            self.assertFalse(out["verified_by_exact_gate"])

    def test_bad_features_raise(self):
        with self.assertRaises(ValueError):
            predictor_shadow.predict_and_record({"schema": "wrong"}, engine="gnfs", state_dir="unused")


if __name__ == "__main__":
    unittest.main()
