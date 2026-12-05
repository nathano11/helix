import copy
import json
import unittest
from unittest.mock import patch

from qwen_learning import benchmark as b


class BenchmarkTests(unittest.TestCase):
    def test_only_loopback_endpoints(self):
        self.assertEqual(b.local_base("http://127.0.0.1:8091/v1"), "http://127.0.0.1:8091")
        self.assertEqual(b.local_base("http://[::1]:8091"), "http://[::1]:8091")
        for url in ("http://example.com", "http://127.0.0.1.evil.test", "http://127.0.0.1:8091/elsewhere", "http://user:pass@localhost", "file:///etc/passwd", "http://localhost?forward=remote", "http://localhost:0"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                b.local_base(url)

    def test_answers_require_exact_types_and_complete_structure(self):
        self.assertTrue(b.check_answer(b.CASES[1], '{"objective":21,"x":6}'))
        for text in ('{"objective":21,"x":6.0}', '{"objective":21,"x":6,"extra":1}', '```json\n{"objective":21,"x":6}\n```', '{"objective":20,"x":6}'):
            self.assertFalse(b.check_answer(b.CASES[1], text))
        self.assertFalse(b._strict_equal(True, 1))
        self.assertFalse(b._strict_equal([1, 2], [1]))

    def test_sse_keeps_reasoning_timing_distinct_and_usage(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"content": "3955"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 7}, "timings": {"prompt_ms": 8, "predicted_ms": 30}},
        ]
        lines = [("data: " + json.dumps(e) + "\n").encode() for e in events] + [b"data: [DONE]\n"]
        now = iter([10.1, 10.2, 10.3, 10.4, 10.5])
        result = b.consume_sse(lines, start=10, clock=lambda: next(now))
        self.assertTrue(result["stream_complete"])
        self.assertEqual(result["text"], "3955")
        self.assertAlmostEqual(result["first_generated_content_seconds"], 0.1)
        self.assertAlmostEqual(result["first_content_seconds"], 0.2)
        self.assertAlmostEqual(result["wall_seconds"], 0.5)
        self.assertEqual(result["usage"]["completion_tokens"], 7)
        self.assertEqual(result["timings"]["predicted_ms"], 30)

    def test_truncated_and_timeout_streams_are_not_success(self):
        r = b.consume_sse([b'data: {"choices":[{"delta":{"content":"3955"}}]}'], start=1, clock=lambda: 1.1)
        self.assertFalse(r["stream_complete"])
        with self.assertRaises(TimeoutError):
            b.consume_sse([b"data: [DONE]"], start=1, clock=lambda: 20, timeout=1)

    def test_energy_is_only_observed_interval_and_missing_is_unknown(self):
        samples = [
            {"monotonic_seconds": 1, "power_w": 100, "memory_used_mib": 20},
            {"monotonic_seconds": 2, "power_w": 200, "memory_used_mib": 30},
            {"monotonic_seconds": 3, "power_w": 100, "memory_used_mib": 25},
        ]
        result = b.power_window(samples, 0, 4)
        self.assertEqual(result["sampled_interval_energy_joules"], 300)
        self.assertEqual(result["coverage_fraction"], 0.5)
        self.assertEqual(result["peak_sampled_vram_mib"], 30)
        self.assertIsNone(b.power_window(samples[:1], 0, 4)["sampled_interval_energy_joules"])

    def report(self, seconds=1):
        return {"status": "completed", "schema_version": 1, "model": "qwen4", "suite_sha256": "fixed", "settings": b.SETTINGS, "repeats": 3, "mode_verified": False, "runs": [dict(phase="measured", repeat=i, case_id=c["id"], correct=True, wall_seconds=seconds) for i in range(3) for c in b.CASES]}

    def test_comparison_gates_quality_configuration_and_duplicates(self):
        stock, candidate = self.report(), self.report(0.8)
        result = b.compare_reports(stock, candidate)
        self.assertEqual(result["recommendation"], "candidate_for_staged_retest")
        self.assertFalse(result["automatic_promotion"])
        self.assertIsNone(result["energy_savings_claim"])
        for mutate in (lambda r: r["runs"][0].update(correct=False), lambda r: r.update(model="other"), lambda r: r["runs"].append(copy.deepcopy(r["runs"][0])), lambda r: r["runs"][0].update(wall_seconds=float("nan"))):
            changed = copy.deepcopy(candidate)
            mutate(changed)
            self.assertEqual(b.compare_reports(stock, changed)["recommendation"], "keep_stock")

    def test_one_task_regression_prevents_recommendation(self):
        candidate = self.report(0.5)
        for row in candidate["runs"]:
            if row["case_id"] == b.CASES[0]["id"]:
                row["wall_seconds"] = 1.5
        self.assertEqual(b.compare_reports(self.report(), candidate)["recommendation"], "keep_stock")

    def test_blocked_preflight_never_sends_generation_request(self):
        with patch.object(b, "preflight", return_value={"reachable": False}), patch.object(b, "_request") as request:
            result = b.run_benchmark()
            self.assertEqual(result["status"], "blocked")
            request.assert_not_called()

    def test_first_request_excluded_and_cutoff_not_correct(self):
        def request(base, model, case, timeout):
            return dict(text=json.dumps(case["expected"]), stream_complete=True, finish_reason="stop", wall_seconds=1)
        with patch.object(b, "preflight", return_value={"reachable": True}), patch.object(b, "_request", side_effect=request):
            result = b.run_benchmark(repeats=3)
        self.assertEqual(len(result["runs"]), 10)
        self.assertEqual(result["summary"]["attempts"], 9)
        self.assertEqual(result["summary"]["passes"], 9)
        def cutoff(base, model, case, timeout):
            return dict(text=json.dumps(case["expected"]), stream_complete=True, finish_reason="length", wall_seconds=1)
        with patch.object(b, "preflight", return_value={"reachable": True}), patch.object(b, "_request", side_effect=cutoff):
            self.assertEqual(b.run_benchmark(repeats=1)["summary"]["passes"], 0)


if __name__ == "__main__":
    unittest.main()
