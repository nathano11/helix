import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import delta_gate


class DeltaGateTests(unittest.TestCase):
    def test_accepts_improved_train_val_delta_and_activation(self):
        import hashlib
        with tempfile.TemporaryDirectory() as root:
            delta = Path(root) / "delta.bin"
            delta.write_bytes(b"weights")
            sha = hashlib.sha256(b"weights").hexdigest()
            out = delta_gate.gate_delta(delta, sha, baseline_metric=0.3, candidate_metric=0.5,
                                        state_dir=Path(root) / "state")
            self.assertTrue(out["accepted"])
            self.assertFalse(out["activated"])
            activated = delta_gate.mark_activated(out["receipt_path"], actor="operator")
            self.assertTrue(activated["activated"])

    def test_rejects_frozen_eval_and_bad_hash(self):
        import hashlib
        with tempfile.TemporaryDirectory() as root:
            delta = Path(root) / "delta.bin"
            delta.write_bytes(b"weights")
            sha = hashlib.sha256(b"weights").hexdigest()
            frozen = delta_gate.gate_delta(delta, sha, baseline_metric=0.3, candidate_metric=0.9,
                                           frozen_eval_touched=True, state_dir=root)
            self.assertFalse(frozen["accepted"])
            bad = delta_gate.gate_delta(delta, "0" * 64, baseline_metric=0.3,
                                        candidate_metric=0.9, state_dir=root)
            self.assertFalse(bad["accepted"])
            with self.assertRaises(ValueError):
                delta_gate.mark_activated(frozen["receipt_path"], actor="operator")

    def test_rejects_insufficient_improvement(self):
        import hashlib
        with tempfile.TemporaryDirectory() as root:
            delta = Path(root) / "delta.bin"
            delta.write_bytes(b"weights")
            sha = hashlib.sha256(b"weights").hexdigest()
            out = delta_gate.gate_delta(delta, sha, baseline_metric=0.5, candidate_metric=0.505,
                                        min_improvement=0.02, state_dir=root)
            self.assertFalse(out["accepted"])


if __name__ == "__main__":
    unittest.main()
