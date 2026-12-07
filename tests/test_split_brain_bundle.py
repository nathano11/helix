import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import frontier_episodes as episodes
from qwen_learning import split_brain


def valid_record():
    problem = {"kind": "semiprime", "n": "15"}
    return {"schema": episodes.SCHEMA, "split": episodes.split_for(problem),
            "problem": problem, "engine": "test",
            "certificate": {"factors": ["3", "5"], "verified": True}, "reward": 1.0}


class SplitBrainBundleTests(unittest.TestCase):
    def test_build_verify_accept(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dataset = root / "episodes.jsonl"
            episodes.write_jsonl(dataset, [valid_record()])
            bundle = root / "bundle.tar.gz"
            built = split_brain.build_bundle(dataset, bundle)
            self.assertTrue(built["sha256"])
            verified = split_brain.verify_bundle(bundle)
            self.assertTrue(verified["verified"])
            installed = split_brain.accept_bundle(bundle, root / "node-b")
            self.assertTrue(installed["verified"])
            self.assertTrue((root / "node-b" / "episodes.jsonl").is_file())

    def test_unknown_member_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            bad = root / "bad.tar.gz"
            with tarfile.open(bad, "w:gz") as handle:
                payload = root / "evil.txt"
                payload.write_text("evil")
                handle.add(payload, arcname="evil.txt")
            with self.assertRaises(ValueError):
                split_brain.verify_bundle(bad)


if __name__ == "__main__":
    unittest.main()
