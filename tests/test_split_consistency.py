import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import frontier_episodes as fe
from qwen_learning import split_brain_trainer as t


class SplitConsistencyTests(unittest.TestCase):
    def test_trainer_uses_the_canonical_episode_splitter(self):
        for n in range(15, 500):
            prob = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
            self.assertEqual(t.assign_split(n), fe.split_for(prob))

    def test_disjoint_manifest_uses_canonical_splitter(self):
        train = [n for n in range(15, 500) if t.assign_split(n) == "train"][:16]
        val = [n for n in range(15, 500) if t.assign_split(n) == "val"][:8]
        frozen = [n for n in range(15, 500) if t.assign_split(n) == "frozen_eval"][:8]
        manifest = t.assert_split_disjoint(train, val, frozen)
        self.assertEqual(manifest["train_count"], len(train))

    def test_generated_corpus_splits_match_frontier_episode_bundle_records(self):
        # Regression guard: gnfs_episode / spsc_episode / node_a_train_and_convert include
        # `"bits": n.bit_length()` in problem dicts; assign_split(n) must hash the exact
        # same canonical problem so zero frozen_eval records leak into train/val.
        for split_name in ("train", "val", "frozen_eval"):
            items = t.generate_split_corpus(split_name, bits=48, count=8, seed=11)
            self.assertEqual(len(items), 8)
            for it in items:
                prob = {"kind": "semiprime", "n": str(it["n"]), "bits": int(it["bits"])}
                self.assertEqual(fe.split_for(prob), split_name)
                self.assertEqual(t.assign_split(int(it["n"])), split_name)


if __name__ == "__main__":
    unittest.main()
