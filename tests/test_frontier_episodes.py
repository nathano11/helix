import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning import frontier_episodes as episodes


class FrontierEpisodeTests(unittest.TestCase):
    def test_split_is_deterministic_and_salted(self):
        problem = {"kind": "semiprime", "n": "1000003"}
        self.assertEqual(episodes.split_for(problem), episodes.split_for(problem))
        self.assertIn(episodes.split_for(problem), {"train", "val", "frozen_eval"})
        salted = episodes.split_for(problem, salt="other")
        self.assertIn(salted, {"train", "val", "frozen_eval"})
        self.assertEqual(salted, episodes.split_for(problem, salt="other"))

    def test_exact_product_validation(self):
        record = {"schema": episodes.SCHEMA, "problem": {"kind": "semiprime", "n": "15"},
                  "certificate": {"factors": ["3", "5"], "verified": True}}
        self.assertTrue(episodes.validate_episode(record)[0])
        bad = {**record, "certificate": {"factors": ["3", "4"], "verified": True}}
        self.assertFalse(episodes.validate_episode(bad)[0])

    def test_batch_gcd_validation(self):
        record = {"schema": episodes.SCHEMA,
                  "problem": {"kind": "batch_gcd", "moduli": ["15", "21"]},
                  "certificate": {"factors": {"0": "3", "1": "3"}, "verified": True}}
        self.assertTrue(episodes.validate_episode(record)[0])
        bad = {**record, "certificate": {"factors": {"0": "7"}, "verified": True}}
        self.assertFalse(episodes.validate_episode(bad)[0])

    def test_jsonl_round_trip_never_selects_on_frozen(self):
        record = {"schema": episodes.SCHEMA, "split": "train", "problem": {"kind": "semiprime", "n": "15"},
                  "certificate": {"factors": ["3", "5"], "verified": True}}
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "episodes.jsonl"
            summary = episodes.write_jsonl(out, [record])
            self.assertEqual(summary["count"], 1)
            self.assertEqual(summary["splits"]["train"], 1)
            self.assertEqual(json.loads(out.read_text())["split"], "train")


    def test_validate_jsonl_detects_split_tampering_and_bad_certificates(self):
        def make(n, factors):
            problem = {"kind": "semiprime", "n": str(n)}
            return {"schema": episodes.SCHEMA, "split": episodes.split_for(problem),
                    "problem": problem, "engine": "test",
                    "certificate": {"factors": [str(f) for f in factors], "verified": True},
                    "reward": 1.0}
        with tempfile.TemporaryDirectory() as root:
            good = Path(root) / "good.jsonl"
            episodes.write_jsonl(good, [make(15, (3, 5))])
            report = episodes.validate_jsonl(good)
            self.assertTrue(report["verified"], report)
            tampered = Path(root) / "tampered.jsonl"
            record = make(15, (3, 5))
            record["split"] = "frozen_eval" if record["split"] != "frozen_eval" else "train"
            tampered.write_text(json.dumps(record) + "\n")
            self.assertFalse(episodes.validate_jsonl(tampered)["verified"])
            bad = Path(root) / "bad.jsonl"
            record = make(15, (3, 4))
            bad.write_text(json.dumps(record) + "\n")
            self.assertFalse(episodes.validate_jsonl(bad)["verified"])


if __name__ == "__main__":
    unittest.main()
