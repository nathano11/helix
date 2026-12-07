import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import frontier_episodes as episodes
from qwen_learning import training_job


def record(n, factors):
    problem = {"kind": "semiprime", "n": str(n)}
    return {"schema": episodes.SCHEMA, "split": episodes.split_for(problem),
            "problem": problem, "engine": "test",
            "certificate": {"factors": [str(f) for f in factors], "verified": True},
            "reward": 1.0}


class TrainingJobTests(unittest.TestCase):
    def test_plan_requires_verified_dataset_and_fits_memory(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dataset = root / "episodes.jsonl"
            episodes.write_jsonl(dataset, [record(15, (3, 5))])
            job = training_job.plan_training_job(dataset, root / "job.json", params_b=7.0,
                                                 trainable_fraction=0.005, available_gib=23.0)
            self.assertEqual(job["schema"], training_job.JOB_SCHEMA)
            self.assertNotIn("frozen_eval", job["train_splits"])
            verified = training_job.verify_training_job(root / "job.json", dataset)
            self.assertTrue(verified["verified"])

    def test_plan_rejects_too_large_full_finetune(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dataset = root / "episodes.jsonl"
            episodes.write_jsonl(dataset, [record(15, (3, 5))])
            with self.assertRaises(ValueError):
                training_job.plan_training_job(dataset, root / "job.json", params_b=7.0,
                                               weight_dtype="bf16", trainable_fraction=1.0,
                                               available_gib=23.0)

    def test_frozen_eval_guard_refuses_selection(self):
        with self.assertRaises(PermissionError):
            training_job.frozen_eval_guard("unused", chosen_on_frozen_eval=True)
        training_job.frozen_eval_guard("unused", chosen_on_frozen_eval=False)


if __name__ == "__main__":
    unittest.main()
