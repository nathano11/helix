import json
import sys
import urllib.request
import tempfile
import threading
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import split_brain_learner as learner
from qwen_learning import split_brain_trainer as trainer


def train_n() -> int:
    for n in range(15, 200):
        if trainer.assign_split(n) == "train":
            return n
    raise RuntimeError("no train n")


class LearnerEndpointTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.server = learner.create_server(self.root.name, host="127.0.0.1", port=0, token="test-token")
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.root.cleanup()

    def test_node_a_bridge_push_updates_checkpoint(self):
        n = train_n()
        bridge = trainer.SparkLearnerBridge(self.root.name,
                                            spark_url=f"http://127.0.0.1:{self.port}",
                                            token="test-token")
        group = {"n": str(n), "group_size": 1,
                 "rollouts": [{"action": {"engine": "siqs"}, "logprob": 0.0, "advantage": 1.0}]}
        out = bridge.push_rollout_batch([group], step=1)
        self.assertTrue(out.get("pushed"), out)
        self.assertTrue(out["reply"].get("accepted"), out)
        self.assertTrue((Path(self.root.name) / "split-brain" / "learner" / "checkpoint.json").is_file())
        snap = learner.LearnerState(self.root.name).snapshot()
        self.assertEqual(snap["step"], 1)
        self.assertTrue(snap["checkpoint_sha256"])

    def test_bad_token_rejected(self):
        n = train_n()
        bridge = trainer.SparkLearnerBridge(self.root.name,
                                            spark_url=f"http://127.0.0.1:{self.port}",
                                            token="wrong")
        group = {"n": str(n), "rollouts": []}
        out = bridge.push_rollout_batch([group], step=2)
        self.assertFalse(out.get("pushed", False), out)

    def test_non_loopback_requires_token(self):
        with self.assertRaises(ValueError):
            learner.create_server(self.root.name, host="0.0.0.0", port=0, token="")

    def test_frozen_split_refused_before_http(self):
        frozen = None
        for n in range(15, 200):
            if trainer.assign_split(n) == "frozen_eval":
                frozen = n
                break
        if frozen is None:
            self.skipTest("no frozen_eval n in sample range")
        bridge = trainer.SparkLearnerBridge(self.root.name,
                                            spark_url=f"http://127.0.0.1:{self.port}",
                                            token="test-token")
        with self.assertRaises(ValueError):
            bridge.push_rollout_batch([{"n": str(frozen), "rollouts": []}], step=3)


    def test_checkpoint_return_and_node_a_delta_staging(self):
        n = train_n()
        bridge = trainer.SparkLearnerBridge(self.root.name,
                                            spark_url=f"http://127.0.0.1:{self.port}",
                                            token="test-token")
        group = {"n": str(n), "rollouts": [{"action": {"engine": "siqs"}, "logprob": 0.0,
                                             "advantage": 1.0}]}
        pushed = bridge.push_rollout_batch([group], step=7)
        self.assertTrue(pushed.get("pushed"), pushed)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/split-brain/weights")
        req.add_header("X-Qwen-Token", "test-token")
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            digest = resp.headers.get("X-Helix-Checkpoint-Sha256")
        self.assertEqual(digest, pushed["reply"]["weights_sha256"])
        staged = bridge.receive_weight_delta(raw, step=7, expected_sha256=digest)
        self.assertTrue(staged["staged"])
        self.assertFalse(staged["activated"])
        self.assertTrue((Path(self.root.name) / "split-brain" / "deltas").is_dir())


if __name__ == "__main__":
    unittest.main()
