from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from qwen_learning.bottleneck_learning import BottleneckTuner, _sources, _scope, _worker
from qwen_learning.workflow import Workflow


def job(index):
    return {"kind": "bounded_integer_minimization",
            "problem": {"objective": "sum_squared_distance", "targets": [index, index+2, index+5]},
            "domain": {"x_min": 0, "x_max": 100},
            "budget": {"max_evaluations": 101, "timeout_ms": 1000},
            "verify": "independent_integer_enumeration"}


class BottleneckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tuner = BottleneckTuner(self.root / "tuner")
        self.training = [job(index) for index in range(10)]
        self.validation = [job(index) for index in range(20, 30)]

    def measurement(self, jobs, size, deadline, sources, attempt):
        return {"passed": True, "wall_ms": 100 if size == 8 else 75,
                "fingerprint": {"jobs": jobs, "proof": "matched_fixture"}}

    def test_snapshot_is_read_only_and_corrupt_plan_falls_back(self):
        self.assertEqual(self.tuner.snapshot()["batch_size"], 8)
        self.assertFalse(self.tuner.directory.exists())
        self.tuner.directory.mkdir()
        self.tuner.path.write_text('{"batch_size": 32}')
        self.assertEqual(self.tuner.snapshot()["batch_size"], 8)

    def test_gate_installs_only_locked_candidate_then_applies_and_rolls_back(self):
        with patch.object(self.tuner, "_measure", side_effect=self.measurement) as measure:
            result = self.tuner.tune(self.training, self.validation, candidate_sizes=(8, 16))
        self.assertTrue(result["admitted"])
        self.assertEqual(measure.call_count, 8)
        self.assertEqual(result["validation_ratios"], [.75, .75, .75])
        self.assertFalse(result["validation_state_promoted"])
        self.assertEqual(self.tuner.snapshot()["batch_size"], 16)
        work = Workflow(self.root / "applied")
        future = [job(index) for index in range(40, 50)]
        response = self.tuner.run_batch(work, future)
        self.assertEqual(response["bottleneck_plan"]["batch_size"], 16)
        self.assertTrue(response["bottleneck_plan"]["admitted_plan_used"])
        self.assertEqual(len(response["blocks"]), 1)
        self.assertTrue(all(row["receipt"]["status"] == "verified" for row in response["results"]))
        before = self.tuner.path.read_bytes()
        holdout = self.tuner.run_batch(work, future, phase="holdout")
        self.assertEqual(holdout["bottleneck_plan"]["batch_size"], 8)
        self.assertEqual(before, self.tuner.path.read_bytes())
        self.assertTrue(self.tuner.rollback()["rolled_back"])
        self.assertEqual(self.tuner.snapshot()["batch_size"], 8)

    def test_validation_never_selects_another_candidate_after_failure(self):
        count = 0
        def measured(jobs, size, *args):
            nonlocal count
            count += 1
            row = self.measurement(jobs, size, *args)
            if jobs[0]["problem"]["targets"][0] >= 20 and size != 8:
                row["wall_ms"] = 120
            return row
        with patch.object(self.tuner, "_measure", side_effect=measured):
            report = self.tuner.tune(self.training, self.validation, candidate_sizes=(4, 8, 16))
        self.assertFalse(report["admitted"])
        self.assertEqual(len(report["validation"]), 3)
        self.assertEqual(count, 9)
        self.assertFalse(self.tuner.path.exists())

    def test_wrong_result_or_learning_drift_cannot_pass(self):
        for failure in ("passed", "fingerprint"):
            def measured(jobs, size, *args):
                result = self.measurement(jobs, size, *args)
                if size != 8:
                    result[failure] = False if failure == "passed" else {"changed": True}
                return result
            with self.subTest(failure=failure), patch.object(self.tuner, "_measure", side_effect=measured):
                result = self.tuner.tune(self.training, self.validation, candidate_sizes=(8, 16))
                self.assertFalse(result["admitted"])
                self.assertFalse(result["validation"])

    def test_high_dispersion_is_rejected_even_with_good_median(self):
        calls = 0
        def measured(jobs, size, *args):
            nonlocal calls
            row = self.measurement(jobs, size, *args)
            if size != 8 and jobs[0]["problem"]["targets"][0] >= 20:
                calls += 1
                row["wall_ms"] = 20 if calls == 3 else 75
            return row
        with patch.object(self.tuner, "_measure", side_effect=measured):
            result = self.tuner.tune(self.training, self.validation, candidate_sizes=(8, 16))
        self.assertLess(result["median_ratio"], .9)
        self.assertFalse(result["admitted"])

    def test_budget_order_and_counts_are_part_of_scope(self):
        first = deepcopy(self.training)
        second = deepcopy(self.training)
        first[0]["budget"]["max_evaluations"] = 200
        second[-1]["budget"]["max_evaluations"] = 200
        self.assertNotEqual(_scope(first), _scope(second))

    def test_overlapping_tasks_and_identical_partitions_are_rejected(self):
        with self.assertRaises(ValueError):
            self.tuner.tune(self.training, self.training)
        with patch.object(self.tuner, "_measure", side_effect=self.measurement) as measured:
            report = self.tuner.tune(self.training[:4], self.validation[:4], candidate_sizes=(8, 16, 32))
        self.assertEqual(report["candidate_sizes"], [8])
        self.assertFalse(report["admitted"])
        self.assertEqual(measured.call_count, 1)

    def test_source_change_and_scope_change_disable_deployment(self):
        with patch.object(self.tuner, "_measure", side_effect=self.measurement):
            self.tuner.tune(self.training, self.validation, candidate_sizes=(8, 16))
        with patch("qwen_learning.bottleneck_learning._sources", return_value={"changed": "yes"}):
            self.assertFalse(self.tuner.snapshot()["admitted"])
        work = Workflow(self.root / "scope")
        result = self.tuner.run_batch(work, self.validation[:2])
        self.assertFalse(result["bottleneck_plan"]["admitted_plan_used"])

    def test_real_isolated_worker_preserves_job_and_verification(self):
        self.tuner.directory.mkdir()
        result = self.tuner._measure([job(1), job(2)], 1, time.perf_counter()+10, _sources(), self.tuner.directory)
        baseline = self.tuner._measure([job(1), job(2)], 8, time.perf_counter()+10, _sources(), self.tuner.directory)
        self.assertTrue(result["passed"])
        self.assertTrue(baseline["passed"])
        self.assertEqual(result["fingerprint"], baseline["fingerprint"])
        self.assertEqual(result["fingerprint"]["trace"][0]["job"], job(1))
        self.assertTrue(result["wall_ms"] > 0)
        self.assertEqual(list(self.tuner.directory.iterdir()), [])

    def test_deadline_failure_preserves_report_and_never_promotes(self):
        with patch.object(self.tuner, "_measure", side_effect=TimeoutError("bounded deadline")):
            result = self.tuner.tune(self.training, self.validation)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["admitted"])
        self.assertTrue(Path(result["report_path"]).exists())
        self.assertFalse(self.tuner.path.exists())

    def test_worker_rejects_silently_failed_memory_updates(self):
        request, output = self.root / "request.json", self.root / "result.json"
        request.write_text(json.dumps({"jobs": [job(1)], "size": 8, "state_dir": str(self.root / "failed-memory")}))
        original = Workflow.run_batch
        def memory_failure(workflow, *args, **kwargs):
            result = original(workflow, *args, **kwargs)
            result["results"][0]["memory_updates"].append({"stored": False, "reason": "simulated I/O failure"})
            return result
        with patch.object(Workflow, "run_batch", memory_failure):
            _worker(request, output)
        self.assertFalse(json.loads(output.read_text())["passed"])


if __name__ == "__main__":
    unittest.main()
