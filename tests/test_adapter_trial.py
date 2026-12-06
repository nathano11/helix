import json
import unittest

from qwen_learning import adapter_trial as a


class FakeClient:
    model = "qwen4-test"

    def __init__(self):
        self.time = 0
        self.calls = []
        self.registry_calls = 0
        self.registry = [{"id": 0, "path": "router.gguf", "scale": 0.0}]
        self.cutoff = False
        self.corrupt_holdout = False
        self.change_identity = False

    def clock(self):
        return self.time

    def request(self, path, payload=None):
        assert path == "/lora-adapters" and payload is None
        self.registry_calls += 1
        if self.change_identity and self.registry_calls > 1:
            return [{"id": 0, "path": "other.gguf", "scale": 0.0}]
        return self.registry

    def chat(self, messages, *, max_tokens, adapter):
        prompt = messages[0]["content"]
        case = next(c for c in a.CALIBRATION + a.FROZEN if c["prompt"] == prompt)
        scale = adapter["scale"]
        self.calls.append((case["id"], scale))
        self.time += 0.02 if scale == 0 else (0.009 if scale == 0.01 else 0.012)
        value = case["expected"]
        if self.corrupt_holdout and case["id"].startswith("frozen_") and scale:
            value = None
        return {"choices": [{"finish_reason": "length" if self.cutoff else "stop", "message": {"content": json.dumps(value)}}], "usage": {"completion_tokens": 10}}


class AdapterTrialTests(unittest.TestCase):
    def evaluate(self, client, **kw):
        return a.evaluate_adapter(client, adapter_id=0, experiment_label="test-run", decoding_mode="stock", scales=[-0.01, 0.01], clock=client.clock, **kw)

    def test_select_then_freeze_and_gate_no_deployment(self):
        client = FakeClient()
        report = self.evaluate(client)
        self.assertEqual(report["selected_scale"], 0.01)
        self.assertEqual(report["status"], "candidate_for_staged_retest")
        self.assertTrue(report["gate"]["promote"])
        self.assertFalse(report["deployed"])
        self.assertFalse(report["global_adapter_settings_changed"])
        self.assertEqual(client.registry_calls, 3)
        self.assertIsNone(report["adapter_identity"]["file_sha256"])
        holdout_calls = [(case, scale) for case, scale in client.calls if case.startswith("frozen_")]
        self.assertEqual(len(holdout_calls), len(a.FROZEN) * 3 * 2)
        self.assertEqual({scale for _, scale in holdout_calls}, {0.0, 0.01})
        first_frozen = next(i for i, call in enumerate(client.calls) if call[0].startswith("frozen_"))
        self.assertTrue(all(case.startswith("frozen_") for case, _ in client.calls[first_frozen:]))
        self.assertEqual(set(report["gate"]["frozen_ids"]), {c["id"] for c in a.FROZEN})

    def test_holdout_failure_rejects_without_searching_another_scale(self):
        client = FakeClient()
        client.corrupt_holdout = True
        report = self.evaluate(client)
        self.assertEqual(report["status"], "rejected")
        self.assertFalse(report["gate"]["promote"])
        self.assertTrue(report["gate"]["protected_regressions"])
        self.assertEqual({s for c, s in client.calls if c.startswith("frozen_")}, {0.0, 0.01})

    def test_cutoff_does_not_count_as_correct_or_reach_holdout(self):
        client = FakeClient()
        client.cutoff = True
        report = self.evaluate(client)
        self.assertEqual(report["status"], "rejected")
        self.assertIsNone(report["holdout"])
        self.assertIsNone(report["selected_scale"])

    def test_unsupported_registry_and_missing_adapter_make_no_model_calls(self):
        for registry in ({"data": []}, [], [{"id": 0}], [{"id": True, "path": "bad"}], [{"id": 0, "path": "a"}, {"id": 0, "path": "b"}]):
            client = FakeClient()
            client.registry = registry
            report = self.evaluate(client)
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(client.calls, [])

    def test_identity_change_blocks_frozen_replay(self):
        client = FakeClient()
        client.change_identity = True
        report = self.evaluate(client)
        self.assertEqual(report["status"], "rejected")
        self.assertIsNone(report["holdout"])
        self.assertFalse(any(c.startswith("frozen_") for c, _ in client.calls))

    def test_scales_repeats_and_labels_bounded(self):
        client = FakeClient()
        for scales in ([0], [0.04], [float("nan")], [True], [0.01, 0.01], []):
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                a.evaluate_adapter(client, adapter_id=0, experiment_label="x", decoding_mode="stock", scales=scales)
        with self.assertRaises(ValueError):
            self.evaluate(client, repeats=2)
        with self.assertRaises(ValueError):
            a.evaluate_adapter(client, adapter_id=True, experiment_label="x", decoding_mode="stock")
        with self.assertRaises(ValueError):
            a.evaluate_adapter(client, adapter_id=0, experiment_label="", decoding_mode="stock")

    def test_incomplete_replay_and_wrong_response_shapes_fail(self):
        with self.assertRaises(ValueError):
            a._aggregate([], a.FROZEN, 3)
        for response in ({}, {"choices": []}, {"choices": [{"finish_reason": "stop", "message": {"content": "1", "tool_calls": [{}]}}]}, {"choices": [{"finish_reason": "length", "message": {"content": "1"}}]}):
            self.assertIsNone(a._response_text(response))


    def test_full_scale_default_candidates_include_one_and_report_shape(self):
        client = FakeClient()
        report = a.evaluate_adapter(client, adapter_id=0, experiment_label="full",
                                    decoding_mode="native-f16-lora",
                                    allow_full_scale=True, clock=client.clock)
        self.assertEqual(report["scale_policy"],
                         {"kind": "full_scale_activation", "max_abs_scale": 1.0})
        self.assertTrue(report["evaluation_only"])
        self.assertFalse(report["deployed"])
        self.assertFalse(report["global_adapter_settings_changed"])
        tested = {scale for _case, scale in client.calls}
        self.assertTrue({0.0, 0.5, 1.0} <= tested)  # baseline 0.0 and full band
        self.assertIn(report["selected_scale"], (0.5, 1.0))
        self.assertEqual(report["status"], "candidate_for_staged_retest")
        self.assertIn("staged operator activation", report["recommendation"])
        self.assertIn("Nothing is deployed automatically", report["recommendation"])

    def test_full_scale_candidate_validation_and_activation_scale(self):
        client = FakeClient()
        for scales in ([0], [0.0], [1.5], [float("inf")], [0.5, 0.5], []):
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                a.evaluate_adapter(client, adapter_id=0, experiment_label="x",
                                   decoding_mode="stock", scales=scales,
                                   allow_full_scale=True)
        with self.assertRaises(ValueError):
            a.evaluate_adapter(client, adapter_id=0, experiment_label="x",
                               decoding_mode="stock", allow_full_scale=True,
                               activation_scale=1.5)
        with self.assertRaises(ValueError):
            a.evaluate_adapter(client, adapter_id=0, experiment_label="x",
                               decoding_mode="stock", allow_full_scale="yes")
        report = a.evaluate_adapter(client, adapter_id=0, experiment_label="x",
                                    decoding_mode="stock", allow_full_scale=True,
                                    activation_scale=0.25, clock=client.clock)
        tested = {scale for _case, scale in client.calls}
        self.assertTrue({0.0, 0.25, 0.5} <= tested)
        self.assertNotIn(1.0, tested)
        self.assertEqual(report["scale_policy"]["kind"], "full_scale_activation")

    def test_bounded_mode_still_rejects_full_scale_candidates(self):
        client = FakeClient()
        with self.assertRaises(ValueError):
            a.evaluate_adapter(client, adapter_id=0, experiment_label="x",
                               decoding_mode="stock", scales=[1.0])
        report = a.evaluate_adapter(client, adapter_id=0, experiment_label="x",
                                    decoding_mode="stock", clock=client.clock)
        self.assertEqual(report["scale_policy"], {"kind": "bounded_native_scale",
                                                  "max_abs_scale": 0.03})
        self.assertIn(report["selected_scale"], a.DEFAULT_SCALES)
        self.assertEqual(report["status"], "candidate_for_staged_retest")

    def test_full_scale_holdout_failure_rejects_with_honest_wording(self):
        client = FakeClient()
        client.corrupt_holdout = True
        report = a.evaluate_adapter(client, adapter_id=0, experiment_label="full",
                                    decoding_mode="stock", allow_full_scale=True,
                                    clock=client.clock)
        self.assertEqual(report["status"], "rejected")
        self.assertFalse(report["gate"]["promote"])
        self.assertIn("permits no activation", report["recommendation"])


if __name__ == "__main__":
    unittest.main()
