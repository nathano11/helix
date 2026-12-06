"""Bench client and dataset export."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning.bench import JOBS, _request, bench
from qwen_learning.export_dataset import export_dataset


class BenchTests(unittest.TestCase):
    def test_job_catalog_covers_the_kinds(self):
        self.assertIn("factor", JOBS)
        self.assertIn("sat", JOBS)
        self.assertIn("tower", JOBS)

    def test_request_returns_latency_and_status(self):
        elapsed, status = _request("http://127.0.0.1:1", "t", "/health")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertIn(status, (0, 200, 403, 404))

    def test_bench_validates_bounds(self):
        with self.assertRaises(ValueError):
            bench("http://127.0.0.1:1", "t", requests=0)
        with self.assertRaises(ValueError):
            bench("http://127.0.0.1:1", "t", concurrency=0)
        with self.assertRaises(ValueError):
            bench("http://127.0.0.1:1", "t", jobs="nonsense")


class ExportTests(unittest.TestCase):
    def test_export_writes_records_from_verified_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "contribution.json").write_text(json.dumps({
                "rows": [{"n": 100160063, "bucket": "32|p0|f0",
                          "features": {}, "winner": "fermat_wheel",
                          "winner_evaluations": 66}]}), encoding="utf-8")
            report = export_dataset(state)
            self.assertEqual(report["records"], 1)
            lines = (state / "dataset.jsonl").read_text(encoding="utf-8").strip().splitlines()
            record = json.loads(lines[0])
            self.assertEqual(record["task"], "choose_strategy")
            self.assertEqual(record["target"]["strategy"], "fermat_wheel")
            self.assertEqual(record["verification"], "independent_receipt")


if __name__ == "__main__":
    unittest.main()
