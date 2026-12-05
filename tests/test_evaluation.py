"""Independent checks of evaluation inputs, semantics and live-stage grading."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning import evaluation as e
from qwen_learning.arms import dispatch


class FakeClient:
    """Model replies only; the real Workflow still validates and executes jobs."""

    model = "evaluation-test-double"
    base_url = "http://127.0.0.1:8091"

    def __init__(self, replies):
        self.replies = replies
        self.calls = []

    def chat(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        self.calls.append({"prompt": prompt, "settings": kwargs})
        value = self.replies[prompt]
        if isinstance(value, str):
            return {"choices": [{"finish_reason": "stop", "message": {"content": value}}]}
        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
            {"id": "test-call", "type": "function", "function": {
                "name": "solve_" + value["kind"], "arguments": json.dumps(value)}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}


class EvaluationTests(unittest.TestCase):
    @staticmethod
    def completed_report():
        return {
            "tests": {"status": "passed"}, "learning": {"status": "passed"},
            "source_unchanged": True, "live_requested": True, "adapter_requested": True,
            "dyadic": {"status": "passed"}, "memory": {"status": "passed"},
            "organism": {"status": "passed"}, "pattern": {"status": "passed"},
            "model_routing": {"status": "passed"}, "expert_routing": {"status": "verified"},
            "native_adapter": {"status": "candidate_for_staged_retest"},
            "gpu_decoding": {"status": "completed", "summary": {"attempts": 3, "passes": 3}},
        }

    def test_aggregate_requires_every_offline_check_and_unchanged_sources(self):
        report = self.completed_report()
        self.assertEqual(e.aggregate_status(report)["status"], "offline_checks_passed")
        self.assertTrue(e.aggregate_status(report)["all_requested_live_stages_completed"])
        for stage in ("tests", "learning", "dyadic", "memory", "organism", "pattern"):
            with self.subTest(stage=stage):
                failed = copy.deepcopy(report)
                failed[stage]["status"] = "failed"
                self.assertEqual(e.aggregate_status(failed)["status"], "failed")
        for stage in ("dyadic", "memory", "organism", "pattern"):
            with self.subTest(missing_stage=stage):
                absent = copy.deepcopy(report)
                del absent[stage]
                self.assertEqual(e.aggregate_status(absent)["status"], "failed")
        report["source_unchanged"] = False
        self.assertEqual(e.aggregate_status(report)["status"], "failed")

    def test_aggregate_never_hides_failed_live_checks_behind_offline_success(self):
        for stage, status in (("model_routing", "failed"), ("expert_routing", "rejected"),
                              ("native_adapter", "rejected")):
            with self.subTest(stage=stage):
                report = self.completed_report()
                report[stage]["status"] = status
                result = e.aggregate_status(report)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["all_requested_live_stages_completed"])
        for attempts, passes in ((3, 2), (0, 0)):
            with self.subTest(attempts=attempts, passes=passes):
                report = self.completed_report()
                report["gpu_decoding"]["summary"] = {"attempts": attempts, "passes": passes}
                self.assertEqual(e.aggregate_status(report)["status"], "failed")
                self.assertFalse(e.aggregate_status(report)["all_requested_live_stages_completed"])

    def test_unavailable_live_evidence_is_distinguished_from_completed_evidence(self):
        for stage in ("model_routing", "expert_routing", "native_adapter", "gpu_decoding"):
            with self.subTest(stage=stage):
                report = self.completed_report()
                report[stage] = {"status": "blocked", "reason": "unavailable test endpoint"}
                result = e.aggregate_status(report)
                self.assertEqual(result["status"], "offline_checks_passed")
                self.assertFalse(result["all_requested_live_stages_completed"])
        report = self.completed_report()
        report["adapter_requested"] = False
        report["native_adapter"] = {"status": "not_run"}
        self.assertTrue(e.aggregate_status(report)["all_requested_live_stages_completed"])
        report["live_requested"] = False
        self.assertFalse(e.aggregate_status(report)["all_requested_live_stages_completed"])

    def test_feature_checks_execute_exact_arms_and_preserve_memory_age(self):
        with tempfile.TemporaryDirectory() as directory:
            report = e.feature_checks(Path(directory))
        self.assertEqual(set(report), {"dyadic", "memory", "organism", "pattern"})
        for stage, result in report.items():
            with self.subTest(stage=stage):
                self.assertEqual(result["status"], "passed")
        self.assertTrue(all(row["passed"] for row in report["dyadic"]["rows"]))
        self.assertTrue(report["memory"]["duplicate_evidence_did_not_refresh_age"])
        episode = report["organism"]["episode"]
        self.assertEqual(episode["champion_candidate"], {"factors": [101, 103]})
        self.assertFalse(episode["native_policy_promoted"])
        self.assertEqual(episode["effective_job"], e.factor_job(10403))

    def test_factor_corpus_is_deterministic_and_disjoint_by_input_and_id(self):
        first, second = e.factor_corpus(), e.factor_corpus()
        self.assertEqual(first, second)
        self.assertEqual(first["seed"], e.SEED)
        training, frozen = first["training"], first["frozen"]
        self.assertTrue(training)
        self.assertTrue(frozen)
        for field in ("id", "n"):
            self.assertEqual(len({r[field] for r in training}), len(training))
            self.assertEqual(len({r[field] for r in frozen}), len(frozen))
            self.assertFalse({r[field] for r in training} & {r[field] for r in frozen})
        self.assertEqual({r["family"] for r in training}, {r["family"] for r in frozen})
        for row in training + frozen:
            self.assertEqual(set(row), {"id", "n", "family"})
            self.assertTrue(2 <= row["n"] <= 2**32 - 1)

    def test_oracle_covers_prime_multiplicity_square_and_uneven_factors(self):
        expected = {2: [2], 77: [7, 11], 97: [97], 121: [11, 11],
                    65536: [2] * 16, 10403: [101, 103], 3 * 99991: [3, 99991]}
        for number, factors in expected.items():
            with self.subTest(number=number):
                self.assertEqual(e.oracle(number), factors)

    def test_grading_requires_original_semantics_even_with_verified_solution(self):
        case = {"expected_job": e.factor_job(77)}
        valid = {"receipt": dispatch(case["expected_job"], compare_baseline=False), "arm_deployed": True}
        self.assertTrue(e.grade_route(case, valid)["passed"])
        for mutate in (lambda j: j["problem"].update(n=91),
                       lambda j: j["budget"].update(timeout_ms=1000),
                       lambda j: j["budget"].update(max_evaluations=99999)):
            substituted = copy.deepcopy(case["expected_job"])
            mutate(substituted)
            result = {"receipt": dispatch(substituted, compare_baseline=False), "arm_deployed": True}
            self.assertEqual(result["receipt"]["status"], "verified")
            grade = e.grade_route(case, result)
            self.assertFalse(grade["passed"])
            self.assertFalse(grade["semantic_preservation"])

    def test_grading_rejects_misses_false_positives_and_inconsistent_flags(self):
        expected = {"expected_job": e.factor_job(77)}
        plain = {"status": "answered", "answer": "77 is seven times eleven", "arm_deployed": False}
        self.assertFalse(e.grade_route(expected, plain)["passed"])
        checked = {"receipt": dispatch(e.factor_job(77), compare_baseline=False), "arm_deployed": True}
        self.assertFalse(e.grade_route({"expected_job": None}, checked)["passed"])
        contradictory = dict(checked, arm_deployed=False)
        self.assertFalse(e.grade_route(expected, contradictory)["passed"])
        contradictory["status"] = "answered"
        self.assertFalse(e.grade_route({"expected_job": None}, contradictory)["passed"])
        self.assertTrue(e.grade_route({"expected_job": None}, plain)["passed"])
        self.assertTrue(e.grade_route({"expected_job": None}, {"status": "needs_data", "arm_deployed": False})["passed"])

    def test_route_corpus_covers_data_invention_and_unsupported_domains(self):
        cases = e.route_cases()
        self.assertEqual(len({c["id"] for c in cases}), len(cases))
        by_id = {c["id"]: c for c in cases}
        for name in ("ordinary", "mention_not_request", "explain_only", "missing_evidence",
                     "prefix_without_holdout", "unsupported_domain", "unsupported_objective"):
            self.assertIsNone(by_id[name]["expected_job"])
        self.assertEqual(by_id["pattern"]["expected_job"], e.pattern_job())
        self.assertIn(json.dumps(e.pattern_job()), by_id["pattern"]["prompt"])

    def test_route_evaluation_exercises_real_dispatch_and_does_not_train(self):
        cases = [{"id": "factor", "prompt": "Factor77", "expected_job": e.factor_job(77)},
                 {"id": "plain", "prompt": "Hello", "expected_job": None}]
        client = FakeClient({"Factor77": e.factor_job(77), "Hello": "Hello there."})
        with tempfile.TemporaryDirectory() as directory, patch.object(e, "route_cases", return_value=cases):
            result = e.evaluate_routes(client, directory)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["passed"], 2)
            self.assertEqual(len(client.calls), 2)
            self.assertEqual(len(result["manifest_sha256"]), 64)
            self.assertFalse((Path(directory) / "learner" / "strategy-state.json").exists())
            self.assertFalse((Path(directory) / "learner" / "strategy-schedule.json").exists())
            receipts = list((Path(directory) / "receipts").glob("*.json"))
            self.assertEqual(len(receipts), 1)
            self.assertTrue(json.loads(receipts[0].read_text())["model_called"])

    def test_route_evaluation_reports_wrong_translation_despite_engine_success(self):
        case = {"id": "wrong_number", "prompt": "Factor77", "expected_job": e.factor_job(77)}
        client = FakeClient({"Factor77": e.factor_job(91)})
        with tempfile.TemporaryDirectory() as directory, patch.object(e, "route_cases", return_value=[case]):
            result = e.evaluate_routes(client, directory)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["passed"], 0)
            row = result["rows"][0]
            self.assertEqual(row["result"]["receipt"]["status"], "verified")
            self.assertFalse(row["semantic_preservation"])

    def test_invented_pattern_holdout_cannot_train_or_deploy(self):
        case = {"id": "invented_holdout", "prompt": "2, 4, 6: what might come next? These are my only observations.",
                "expected_job": None}
        client = FakeClient({case["prompt"]: e.pattern_job()})
        with tempfile.TemporaryDirectory() as directory, patch.object(e, "route_cases", return_value=[case]):
            report = e.evaluate_routes(client, directory)
            row = report["rows"][0]
            self.assertEqual(report["status"], "passed")
            self.assertFalse(row["result"]["arm_deployed"])
            self.assertEqual(row["result"]["status"], "needs_data")
            self.assertFalse((Path(directory) / "learner" / "strategy-state.json").exists())
            self.assertFalse((Path(directory) / "receipts").exists())
            # The same source-binding rule must apply when learning is enabled,
            # not merely because evaluate_routes uses a frozen evaluation path.
            direct = e.Workflow(directory, client).run_auto(case["prompt"])
            self.assertEqual(direct["status"], "needs_data")
            self.assertFalse(direct["learning"]["updated"])
            self.assertFalse((Path(directory) / "learner" / "strategy-state.json").exists())
            self.assertFalse((Path(directory) / "receipts").exists())


if __name__ == "__main__":
    unittest.main()
