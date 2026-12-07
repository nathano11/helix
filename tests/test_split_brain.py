"""Tests for the 2-node local split-brain training harness (Node A RTX 5090 <-> Node B DGX Spark)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from qwen_learning.split_brain_trainer import (
    FEATURE_DIM,
    SparkLearnerBridge,
    SparseSieveController,
    assert_split_disjoint,
    assign_split,
    build_teacher_sft_dataset,
    cluster_status,
    collect_grpo_rollout_group,
    compute_rlvr_reward,
    default_solver_params,
    extract_sparse_features,
    generate_split_corpus,
    grpo_group_advantages,
    grpo_policy_step,
    run_oracle_episode,
    verify_factorization_exact,
)


class TestSplitHygiene(unittest.TestCase):
    def test_deterministic_disjoint_sha256_splits(self) -> None:
        train = generate_split_corpus("train", bits=48, count=8, seed=1)
        val = generate_split_corpus("val", bits=48, count=4, seed=2)
        frozen = generate_split_corpus("frozen_eval", bits=48, count=4, seed=3)
        self.assertEqual(len(train), 8)
        self.assertEqual(len(val), 4)
        self.assertEqual(len(frozen), 4)
        manifest = assert_split_disjoint(
            [x["n"] for x in train], [x["n"] for x in val], [x["n"] for x in frozen]
        )
        self.assertEqual(manifest["train_count"], 8)
        self.assertEqual(manifest["val_count"], 4)
        self.assertEqual(manifest["frozen_eval_count"], 4)
        # Overlap must raise
        with self.assertRaises(ValueError):
            assert_split_disjoint([train[0]["n"]], [train[0]["n"]], [frozen[0]["n"]])
        # Misassigned split must raise
        with self.assertRaises(ValueError):
            assert_split_disjoint([frozen[0]["n"]], [val[0]["n"]], [])


class TestStage1SparseInt2Controller(unittest.TestCase):
    def test_250k_sparse_features_and_int2_controller_roundtrip(self) -> None:
        train = generate_split_corpus("train", bits=40, count=8, seed=7)
        val = generate_split_corpus("val", bits=40, count=4, seed=8)
        frozen = generate_split_corpus("frozen_eval", bits=40, count=2, seed=9)

        idx, vals = extract_sparse_features(
            train[0]["n"],
            gnfs_poly={"degree": 4, "skew": 64.0, "alpha": -1.5},
            gram_diag=[1.0, 1.4, 2.1, 3.3],
        )
        self.assertGreater(idx.size, 20)
        self.assertTrue(all(0 <= int(i) < FEATURE_DIM for i in idx))

        train_eps = [
            {
                "n": str(item["n"]),
                "bits": item["bits"],
                "certified_exact": True,
                "optimal_params": default_solver_params(item["n"]),
            }
            for item in train
        ]
        val_eps = [
            {
                "n": str(item["n"]),
                "bits": item["bits"],
                "certified_exact": True,
                "optimal_params": default_solver_params(item["n"]),
            }
            for item in val
        ]
        with tempfile.TemporaryDirectory() as td:
            ctrl = SparseSieveController(td)
            report = ctrl.fit(train_eps, val_eps, polish_passes=1)
            self.assertEqual(report["feature_dim"], FEATURE_DIM)
            self.assertGreater(report["compression_vs_f64"], 10.0)
            self.assertTrue(report["lossy"])
            self.assertIsNotNone(report["val_mse_int2"])
            # Reload from RollingWeightGuard + int2 metadata and predict
            reloaded = SparseSieveController(td)
            self.assertTrue(reloaded.load())
            pred = reloaded.predict(val[0]["n"])
            self.assertEqual(pred["source"], "int2_sparse_controller")
            self.assertIn("skew", pred["params"])
            self.assertIn("fb_size", pred["params"])
            self.assertIn("sq_bits", pred["params"])
            # Refuses frozen_eval contamination in training
            bad_ep = {
                "n": str(frozen[0]["n"]),
                "bits": frozen[0]["bits"],
                "certified_exact": True,
                "optimal_params": default_solver_params(frozen[0]["n"]),
            }
            with self.assertRaises(ValueError):
                ctrl.fit(train_eps + [bad_ep], val_eps)


class TestStage2TeacherSFTAndExactOracle(unittest.TestCase):
    def test_exact_verification_and_teacher_rejection_filter(self) -> None:
        train = generate_split_corpus("train", bits=32, count=4, seed=11)
        frozen = generate_split_corpus("frozen_eval", bits=32, count=2, seed=12)
        episodes = []
        for item in train + frozen:
            p, q = item["factors"]
            self.assertTrue(verify_factorization_exact(item["n"], [p, q])["certified_exact"])
            self.assertFalse(verify_factorization_exact(item["n"], [p, q + 2])["certified_exact"])
            episodes.append({
                "n": str(item["n"]),
                "bits": item["bits"],
                "split": item["split"],
                "factors": [str(p), str(q)],
                "certified_exact": True,
            })

        factor_map = {str(it["n"]): it["factors"] for it in train + frozen}
        call_no = {"i": 0}

        def teacher(messages):
            call_no["i"] += 1
            prompt = messages[-1]["content"]
            n_str = prompt.split("n=")[1].split(".")[0]
            if call_no["i"] == 1:
                # Hallucinated wrong factor -> must be rejected!
                return json.dumps({"reasoning": "bad", "engine": "siqs", "factors": [2, 3]})
            return json.dumps({
                "reasoning": "verified split",
                "engine": "siqs",
                "fb_size": 4000,
                "M": 32768,
                "skew": 4.0,
                "sq_bits": 12.0,
                "factors": factor_map[n_str],
            })

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sft.jsonl"
            summary = build_teacher_sft_dataset(episodes, teacher_fn=teacher, out_path=out)
            # Only train episodes (4) enter; 1 hallucinated rejected -> 3 accepted; 0 frozen_eval
            self.assertEqual(summary["input_train_episodes"], 4)
            self.assertEqual(summary["rejected"], 1)
            self.assertEqual(summary["accepted"], 3)
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["split"] == "train" and r["verification"]["exact_product"] for r in rows))


class TestStage3RLVRAndSparkBridge(unittest.TestCase):
    def test_rlvr_reward_formula_and_grpo_step(self) -> None:
        # 2x speedup -> log2(2) = +1.0
        self.assertAlmostEqual(
            compute_rlvr_reward(certified_exact=True, baseline_s=2.0, policy_s=1.0),
            1.0,
            places=5,
        )
        # 64x speedup clips at +4.0
        self.assertAlmostEqual(
            compute_rlvr_reward(certified_exact=True, baseline_s=64.0, policy_s=1.0),
            4.0,
            places=5,
        )
        # 16x slowdown clips at -2.0
        self.assertAlmostEqual(
            compute_rlvr_reward(certified_exact=True, baseline_s=1.0, policy_s=16.0),
            -2.0,
            places=5,
        )
        # Invalid/timeout gets -0.5
        self.assertAlmostEqual(
            compute_rlvr_reward(certified_exact=False, baseline_s=1.0, policy_s=5.0, invalid_or_timeout=True),
            -0.5,
            places=5,
        )
        # Group advantages sum to ~0 and tie gives all zeros
        advs = grpo_group_advantages([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(sum(advs), 0.0, places=4)
        self.assertEqual(grpo_group_advantages([1.0, 1.0, 1.0]), [0.0, 0.0, 0.0])

        train = generate_split_corpus("train", bits=40, count=2, seed=21)
        frozen = generate_split_corpus("frozen_eval", bits=40, count=1, seed=22)

        def actor(_prompt, g):
            return [
                {"action": {"engine": "siqs" if i % 2 == 0 else "gnfs"}, "logprob": -0.7}
                for i in range(g)
            ]

        def fast_oracle(num, action):
            return {
                "certified_exact": action.get("engine") == "siqs",
                "elapsed_s": 0.25 if action.get("engine") == "siqs" else 1.0,
                "invalid_or_timeout": action.get("engine") != "siqs",
            }

        group = collect_grpo_rollout_group(
            train[0]["n"], actor_fn=actor, oracle_fn=fast_oracle, baseline_s=1.0, group_size=4
        )
        self.assertEqual(group["group_size"], 4)
        self.assertAlmostEqual(group["certified_rate"], 0.5)
        # Frozen eval is rejected by rollout collector and GRPO step
        with self.assertRaises(ValueError):
            collect_grpo_rollout_group(frozen[0]["n"], actor_fn=actor, oracle_fn=fast_oracle, baseline_s=1.0)
        step = grpo_policy_step([group], {"siqs": 0.0, "gnfs": 0.0})
        self.assertTrue(step["updated"])
        self.assertGreater(step["logits"]["siqs"], step["logits"]["gnfs"])

        with tempfile.TemporaryDirectory() as td:
            bridge = SparkLearnerBridge(td)
            pushed = bridge.push_rollout_batch([group], step=1)
            self.assertTrue(pushed["staged"])
            self.assertFalse(pushed["pushed"])  # no Spark URL configured -> honest offline staging
            delta_bytes = b"simulated-lora-delta-payload"
            sha = hashlib.sha256(delta_bytes).hexdigest()
            received = bridge.receive_weight_delta(delta_bytes, step=1, expected_sha256=sha)
            self.assertTrue(received["staged"])
            self.assertFalse(received["activated"])
            with self.assertRaises(ValueError):
                bridge.receive_weight_delta(delta_bytes, step=2, expected_sha256="0" * 64)
            st = cluster_status(td)
            self.assertEqual(st["artifacts"]["rollout_batches"], 1)
            self.assertEqual(st["artifacts"]["staged_deltas"], 1)

    def test_live_oracle_episode_factors_exact_semiprime(self) -> None:
        train = generate_split_corpus("train", bits=48, count=1, seed=31)
        ep = run_oracle_episode(train[0]["n"], engine="siqs")
        self.assertTrue(ep["certified_exact"], ep)
        self.assertEqual(sorted(int(x) for x in ep["factors"]), train[0]["factors"])


if __name__ == "__main__":
    unittest.main()
