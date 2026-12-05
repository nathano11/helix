"""Protocol checks use small alternate inputs, never the frozen timed corpus."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning import geometry_evaluation as g
from qwen_learning.demo import make_job


class GeometryEvaluationTests(unittest.TestCase):
    def test_corpus_is_deterministic_disjoint_and_does_not_pass_labels(self):
        first = g.corpus(seed=1234567, training_per_family=2, holdout_per_family=2)
        excluded = {row["n"] for row in first["training"] + first["frozen"]}
        rerun = g.corpus(excluded, seed=1234567, training_per_family=2, holdout_per_family=2)
        self.assertEqual(rerun, g.corpus(excluded, seed=1234567, training_per_family=2, holdout_per_family=2))
        training = {row["n"] for row in rerun["training"]}
        frozen = {row["n"] for row in rerun["frozen"]}
        self.assertEqual(len(training), 8)
        self.assertEqual(len(frozen), 8)
        self.assertFalse(training & frozen or (training | frozen) & excluded)
        self.assertTrue(all(10000 < n < 2**32 for n in training | frozen))
        self.assertFalse(rerun["family_labels_reach_solver"])
        self.assertFalse(rerun["expected_factors_reach_solver"])
        for row in rerun["training"] + rerun["frozen"]:
            self.assertEqual(set(row), {"id", "family", "n"})
        for invalid in (0, -1, True, 33):
            with self.assertRaises(ValueError):
                g.corpus(training_per_family=invalid)

    def test_known_input_schemas_include_decimal_plans_and_training_matrices(self):
        payload = {"rows": [{"n": 10009}, {"n": "10037"}, {"x": [10039, 7], "y": [17]},
                            {"x": [[10061], [10067]], "y": [[101], [103]]}],
                   "numbers": {"protected": ["10069", "10079"]}}
        self.assertEqual(g.explicit_inputs(payload), {10009, 10037, 10039, 10061, 10067, 10069, 10079})
        self.assertNotIn(101, g.explicit_inputs(payload))

    def test_preregistration_excludes_local_inputs_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prior = root / "runs" / "acceptance"
            prior.mkdir(parents=True)
            (prior / "manifest.json").write_text(json.dumps({"n": 10009}))
            history = root / "history"
            history.mkdir()
            (history / "training.json").write_text(json.dumps({"x": [[10037]], "y": [[7, 1433]]}))
            result = g.prepare(root / "new", root=root, historical_root=history)
            manifest = g._manifest(root / "new")
            self.assertEqual(result["manifest_sha256"], manifest["manifest_sha256"])
            self.assertGreaterEqual(manifest["exclusions"]["excluded_input_count"], 10001)
            self.assertTrue(all(row["n"] not in {10009, 10037} for row in manifest["corpus"]["training"] + manifest["corpus"]["frozen"]))
            self.assertEqual(len(manifest["exclusions"]["sources"]), 2)
            with self.assertRaises(FileExistsError):
                g.prepare(root / "new", root=root, historical_root=history)
            manifest["protocol"]["timeout_ms"] = 1
            (root / "new" / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                g._manifest(root / "new")

    def test_freeze_is_exclusive_and_tied_to_protocol_and_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            g.prepare(root / "new", root=root, historical_root=root / "absent")
            with patch("qwen_learning.evaluation.source_identity", return_value={"engine.py": "abc"}):
                stamp = g.freeze(root / "new")
                self.assertEqual(stamp["sources"], 1)
                with self.assertRaises(FileExistsError):
                    g.freeze(root / "new")
            frozen = json.loads((root / "new" / "freeze.json").read_text())
            self.assertEqual(frozen["source_sha256"], {"engine.py": "abc"})
            self.assertEqual(frozen["manifest_sha256"], g._manifest(root / "new")["manifest_sha256"])

    def test_paired_summary_requires_matched_finite_inputs(self):
        candidate = {"a": [1, 1, 1], "b": [2, 2, 2]}
        reference = {"a": [2, 2, 2], "b": [4, 4, 4]}
        result = g.paired_summary(candidate, reference)
        self.assertEqual(result["median_ratio"], .5)
        self.assertEqual(result["bootstrap95_high"], .5)
        self.assertEqual(result, g.paired_summary(candidate, reference))
        for bad in ({}, {"wrong": [1, 2, 3]}, {"a": [1], "b": [2, 2, 2]},
                    {"a": [float("nan")]*3, "b": [2]*3}, {"a": [0]*3, "b": [2]*3}):
            with self.assertRaises(ValueError):
                g.paired_summary(bad, reference)

    def test_oracle_independent_expected_values(self):
        for n, expected in ((77, [7, 11]), (10403, [101, 103]), (65536, [2]*16), (10009, [10009])):
            self.assertEqual(g.independent_factors(n), expected)

    def test_real_execution_requires_signed_original_budget_and_exact_answer(self):
        from qwen_learning.residue_factor import run_experiment
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for mode in ("plain", "mod16_24", "wheel_trial", "rho_wheel"):
                result = g._execute(77, mode, root / (mode+".json"))
                self.assertTrue(result["passed"], result)
                self.assertTrue(result["semantic_preservation"])
                self.assertTrue((root / (mode+".json")).is_file())
            wrong = run_experiment(77, view="plain", max_positions=1, compare_baseline=False)
            with patch("qwen_learning.residue_factor.run_experiment", return_value=wrong):
                result = g._execute(77, "plain", root / "wrong.json")
            self.assertFalse(result["passed"])
            self.assertFalse(result["semantic_preservation"])

    def test_learned_execution_freezes_real_policy_and_checks_measurement_contract(self):
        from qwen_learning.residue_learning import ResiduePolicy
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            policy = ResiduePolicy(root / "policy")
            policy.reserve_evaluation([91])
            training = g._execute(77, "mod16_24", root / "train.json", paired=True, split="training")
            self.assertTrue(policy.observe(training["receipt"])["updated"])
            before = policy.snapshot()
            result = g._execute(91, "learned_residue", root / "eval.json", policy=policy)
            self.assertTrue(result["passed"])
            self.assertEqual(policy.snapshot(), before)
            selection = policy.choose(91)
            selection["measurement_budget"]["timeout_ms"] = 1
            with patch.object(policy, "choose", return_value=selection):
                with self.assertRaises(ValueError):
                    g._execute(91, "learned_residue", root / "mismatch.json", policy=policy)
            self.assertFalse((root / "mismatch.json").exists())

    def test_changed_sources_cannot_consume_a_frozen_experiment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            g.prepare(root / "new", root=root, historical_root=root / "absent")
            with patch("qwen_learning.evaluation.source_identity", return_value={"engine.py": "old"}):
                g.freeze(root / "new")
            with patch("qwen_learning.evaluation.source_identity", return_value={"engine.py": "new"}):
                with self.assertRaises(ValueError):
                    g.run(root / "new")
            self.assertFalse((root / "new" / "started.json").exists())

    def test_interrupted_attempt_remains_consumed_and_cannot_rerun(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            g.prepare(root / "new", root=root, historical_root=root / "absent")
            with patch("qwen_learning.evaluation.source_identity", return_value={"engine.py": "same"}):
                g.freeze(root / "new")
                with patch("qwen_learning.residue_learning.ResiduePolicy", side_effect=RuntimeError("test startup failure")):
                    result = g.run(root / "new")
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["error"]["message"], "test startup failure")
                with self.assertRaises(FileExistsError):
                    g.run(root / "new")
            self.assertTrue((root / "new" / "started.json").is_file())
            self.assertTrue((root / "new" / "report.json").is_file())

    def test_batch_corpus_disjoint_and_small_real_comparison_preserves_evidence(self):
        data = g.batch_corpus()
        self.assertEqual(data, g.batch_corpus())
        train = {g._hash(row) for row in data["training"]}
        heldout = {g._hash(row) for row in data["frozen"]}
        self.assertEqual((len(train), len(heldout)), (64, 64))
        self.assertFalse(train & heldout)
        smoke = {"training": [make_job(targets) for targets in ([2, 7, 8], [1, 5, 9], [3, 6, 10])],
                 "frozen": [make_job([4, 8, 12])]}
        with tempfile.TemporaryDirectory() as temporary:
            report = g.batch_experiment(Path(temporary)/"batch", smoke, repeats=1)
        self.assertEqual(report["status"], "passed", report)
        self.assertTrue(report["records"][0]["equivalent"])
        for mode in report["records"][0]["modes"].values():
            self.assertTrue(mode["correct"])
            self.assertTrue(mode["holdout_state_unchanged"])

    def test_full_protocol_smoke_uses_only_previously_consumed_tiny_inputs(self):
        # These legacy numbers exercise wiring, not the fresh performance corpus.
        small = {"seed": 0,
                 "training": [{"id": "train-"+family, "family": family, "n": n}
                              for family, n in zip(g.FAMILIES, (77, 91, 121, 97))],
                 "frozen": [{"id": "test-"+family, "family": family, "n": n}
                            for family, n in zip(g.FAMILIES, (143, 187, 169, 101))]}
        batch = {"training": [make_job(targets) for targets in ([2, 7, 8], [1, 5, 9], [3, 6, 10])],
                 "frozen": [make_job([4, 8, 12])]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.object(g, "corpus", return_value=small), patch.object(g, "batch_corpus", return_value=batch):
                g.prepare(root / "new", root=root, historical_root=root / "absent")
            with patch("qwen_learning.evaluation.source_identity", return_value={"fixture": "frozen"}):
                g.freeze(root / "new")
                result = g.run(root / "new")
            self.assertEqual(result["status"], "passed", result)
            report = json.loads((root / "new" / "report.json").read_text())
            self.assertTrue(report["policy_unchanged"])
            self.assertTrue(report["source_unchanged"])
            self.assertEqual(report["batch"]["status"], "passed")
            self.assertEqual(report["training_updates"], 44)
            self.assertTrue(all(row["receipt"]["job"]["split"] == "training" for row in report["training"]))

    @staticmethod
    def report_fixture():
        report = {"best_fixed": {"mode": "plain"}, "holdout": [], "training": [],
                  "calibration": [], "cold": [{"mode": "plain", "process_total_ms": 1, "passed": True},
                                                {"mode": "learned_residue", "process_total_ms": 1, "passed": True}],
                  "training_total_ms": 1, "policy_unchanged": True, "source_unchanged": True}
        for family in g.FAMILIES:
            for repeat in range(3):
                for mode, elapsed in (("plain", 10), ("learned_residue", 5)):
                    report["holdout"].append({"case_id": family, "family": family, "mode": mode,
                                              "repeat": repeat, "wall_ms": elapsed, "passed": True})
        return report

    def test_gain_requires_quality_family_and_lifecycle_not_only_hot_speed(self):
        good = self.report_fixture()
        g.summarize(good, ["plain", "learned_residue"])
        self.assertTrue(good["gain_demonstrated"])
        for failure in ("cost", "wrong", "family", "policy", "source"):
            with self.subTest(failure=failure):
                report = self.report_fixture()
                if failure == "cost":
                    report["training_total_ms"] = 1000
                elif failure == "wrong":
                    report["holdout"][1]["passed"] = False
                elif failure in ("policy", "source"):
                    report[failure + "_unchanged"] = False
                else:
                    for row in report["holdout"]:
                        if row["family"] == g.FAMILIES[0] and row["mode"] == "learned_residue":
                            row["wall_ms"] = 11
                g.summarize(report, ["plain", "learned_residue"])
                self.assertFalse(report["gain_demonstrated"])
        self.assertEqual(good["best_fixed"]["mode"], "plain")


if __name__ == "__main__":
    unittest.main()
