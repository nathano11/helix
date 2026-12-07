import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import sieve_features as sf


class SieveFeatureTests(unittest.TestCase):
    def test_shape_and_finiteness(self):
        out = sf.extract_features(n_bits=380, engine="homonculus:gnfs",
                                  action={"sieve_mode": "hybrid"},
                                  telemetry={"degree": 5, "relations": 49763,
                                             "elapsed_s": 250.74, "sqrt_s": 6.2})
        self.assertTrue(sf.validate_features(out)[0])
        self.assertEqual(out["names"], list(sf.FEATURE_NAMES))
        self.assertEqual(len(out["vector"]), len(sf.FEATURE_NAMES))
        self.assertEqual(out["values"]["engine_gnfs"], 1.0)
        self.assertEqual(out["values"]["sieve_mode_hybrid"], 1.0)
        self.assertEqual(out["values"]["sieve_mode_special_q"], 0.0)

    def test_missing_telemetry_is_zero_not_nan(self):
        out = sf.extract_features(n_bits=63, engine="homonculus:gnfs",
                                  action={}, telemetry={})
        self.assertTrue(sf.validate_features(out)[0])
        self.assertGreaterEqual(out["values"]["relations_log2"], 0.0)

    def test_reorder_or_bad_value_rejected(self):
        out = sf.extract_features(n_bits=60, engine="homonculus:gnfs",
                                  action={}, telemetry={})
        bad = {**out, "names": list(reversed(out["names"]))}
        self.assertFalse(sf.validate_features(bad)[0])
        bad2 = {**out, "vector": out["vector"][:-1]}
        self.assertFalse(sf.validate_features(bad2)[0])
