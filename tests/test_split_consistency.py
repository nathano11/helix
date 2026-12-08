import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import frontier_episodes as fe
from qwen_learning import split_brain_trainer as t


class SplitConsistencyTests(unittest.TestCase):
    def test_trainer_uses_the_canonical_episode_splitter(self):
        for n in range(15, 500):
            self.assertEqual(t.assign_split(n), fe.split_for({"kind": "semiprime", "n": str(n)}))

    def test_disjoint_manifest_uses_canonical_splitter(self):
        train = [n for n in range(15, 500) if t.assign_split(n) == "train"][:16]
        val = [n for n in range(15, 500) if t.assign_split(n) == "val"][:8]
        frozen = [n for n in range(15, 500) if t.assign_split(n) == "frozen_eval"][:8]
        manifest = t.assert_split_disjoint(train, val, frozen)
        self.assertEqual(manifest["train_count"], len(train))


if __name__ == "__main__":
    unittest.main()
