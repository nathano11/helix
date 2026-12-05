import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from qwen_learning.probe_runner import (example_bundle, main, runtime_requirements,
                                        validate_probe_bundle, validate_probe_data)


def bundle():
    # Synthetic fixture only. Its data does not represent a real GPU observation.
    runtime = {"backend": "CUDA", "device": "synthetic-test-GPU", "llama_cpp_version": "test-build",
               "probe_version": "test-fixture", "probe_sha256": "a"*64, "adapter_sha256": "b"*64,
               "source_sha256": {"shard1.gguf": "c"*64, "shard2.gguf": "d"*64},
               "router_tensor": "blk.0.ffn_gate_inp.weight", "telemetry": "native_router_tensor",
               "loader_confirmed_router": True}
    before = {"token_ids": [9, 8], "experts": [[0, 1], [1, 2]], "weights": [[.2, .8], [.3, .7]],
              "sequence_id": "s1", "fresh_sequence": True, "adapter_scale": 0., "runtime": runtime}
    on = copy.deepcopy(before)
    on.update(sequence_id="s2", adapter_scale=.1)
    on["experts"][0], on["weights"][0] = [1, 2], [.8, .2]
    after = copy.deepcopy(before)
    after["sequence_id"] = "s3"
    return {"schema_version": 1, "kind": "qwen_router_off_on_off", "layer": 0,
            "expected_experts": 2, "total_experts": 3,
            "runs": {"off_before": before, "on": on, "off_after": after}}


class ProbeRunnerTests(unittest.TestCase):
    def test_external_evidence_does_not_claim_independent_gpu_verification(self):
        result = validate_probe_data(bundle())
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["evidence_scope"], "external_probe_report_only")
        self.assertFalse(result["hardware_execution_independently_verified"])
        self.assertFalse(result["activation_approved"])
        self.assertEqual(result["comparison"]["membership_changed_tokens"], 1)

    def test_cpu_is_blocked_for_default_gpu_test(self):
        data = bundle()
        for run in data["runs"].values():
            run["runtime"]["backend"] = "CPU"
        self.assertEqual(validate_probe_data(data)["status"], "blocked")
        result = validate_probe_data(data, require_cuda=False)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["runtime_attestation"]["backend"], "CPU")
        self.assertFalse(result["hardware_execution_independently_verified"])

    def test_missing_native_weights_runtime_hashes_and_loader_are_blocked(self):
        mutations = [("weights",), ("runtime",), ("runtime", "probe_sha256"),
                     ("runtime", "source_sha256"), ("runtime", "loader_confirmed_router"),
                     ("fresh_sequence",)]
        for mutation in mutations:
            data = bundle()
            for run in data["runs"].values():
                target = run if len(mutation) == 1 else run[mutation[0]]
                del target[mutation[-1]]
            with self.subTest(mutation=mutation):
                self.assertEqual(validate_probe_data(data)["status"], "blocked")

    def test_generation_changes_are_not_native_expert_telemetry(self):
        data = bundle()
        for run in data["runs"].values():
            run["runtime"]["telemetry"] = "generated_answer_difference"
        self.assertEqual(validate_probe_data(data)["status"], "blocked")

    def test_unchanged_routing_rejected_even_with_all_attestations(self):
        data = bundle()
        data["runs"]["on"]["experts"] = copy.deepcopy(data["runs"]["off_before"]["experts"])
        data["runs"]["on"]["weights"] = copy.deepcopy(data["runs"]["off_before"]["weights"])
        result = validate_probe_data(data)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["comparison"]["restoration_passed"])
        self.assertFalse(result["comparison"]["attachment_test_passed"])

    def test_mixture_only_does_not_satisfy_default_expert_selection_test(self):
        data = bundle()
        data["runs"]["on"]["experts"] = copy.deepcopy(data["runs"]["off_before"]["experts"])
        data["runs"]["on"]["weights"][0] = [.5, .5]
        self.assertEqual(validate_probe_data(data)["status"], "rejected")
        result = validate_probe_data(data, require_membership_change=False)
        self.assertEqual(result["status"], "verified")
        self.assertFalse(result["comparison"]["expert_selection_test_passed"])

    def test_off_after_nonrestoration_fails(self):
        data = bundle()
        data["runs"]["off_after"]["experts"][0] = [1, 2]
        self.assertEqual(validate_probe_data(data)["status"], "rejected")
        data = bundle()
        data["runs"]["off_after"]["weights"][0] = [.3, .7]
        result = validate_probe_data(data)
        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["comparison"]["membership_restored"])
        self.assertFalse(result["comparison"]["mixture_restored"])

    def test_different_token_ids_expert_count_and_invalid_id_fail(self):
        for field, value in (("token_ids", [9, 7]), ("experts", [[1], [1, 2]]),
                             ("experts", [[1, 3], [1, 2]]), ("experts", [[1, True], [1, 2]]),
                             ("weights", [[float("nan"), .2], [.3, .7]])):
            data = bundle()
            data["runs"]["on"][field] = value
            with self.subTest(field=field, value=value):
                self.assertEqual(validate_probe_data(data)["status"], "rejected")

    def test_identity_mismatch_scale_and_sequence_reuse_fail(self):
        for field, value in (("backend", "CPU"), ("adapter_sha256", "e"*64),
                             ("source_sha256", {"different.gguf": "c"*64}),
                             ("llama_cpp_version", "different-build"), ("router_tensor", "blk.1.ffn_gate_inp.weight")):
            data = bundle()
            data["runs"]["on"]["runtime"][field] = value
            with self.subTest(field=field):
                self.assertEqual(validate_probe_data(data)["status"], "rejected")
        for field, value in (("adapter_scale", 0), ("adapter_scale", float("nan")),
                             ("adapter_scale", True), ("sequence_id", "s1")):
            data = bundle()
            data["runs"]["on"][field] = value
            with self.subTest(field=field, value=value):
                self.assertEqual(validate_probe_data(data)["status"], "rejected")

    def test_expectation_hashes_bind_evidence_to_selected_artifacts(self):
        self.assertEqual(validate_probe_data(bundle(), expected_adapter_sha256="b"*64)["status"], "verified")
        self.assertEqual(validate_probe_data(bundle(), expected_adapter_sha256="e"*64)["status"], "rejected")
        self.assertEqual(validate_probe_data(bundle(), expected_source_sha256={"shard1.gguf": "c"*64})["status"], "rejected")

    def test_loader_template_cannot_be_mistaken_for_completed_probe(self):
        self.assertNotEqual(validate_probe_data(example_bundle())["status"], "verified")
        self.assertEqual(runtime_requirements()["default_backend"], "CUDA")
        self.assertEqual(validate_probe_data({"legacy_cpu_summary": {"changed": 9}})["status"], "rejected")

    def test_bad_runtime_data_remains_serializable_and_cannot_mask_numeric_failure(self):
        data = bundle()
        for run in data["runs"].values():
            run["runtime"]["source_sha256"] = {"shard.gguf": float("nan")}
            run["runtime"]["probe_sha256"] = float("nan")
        result = validate_probe_data(data)
        self.assertIn(result["status"], ("rejected", "blocked"))
        json.dumps(result, allow_nan=False)
        data = bundle()
        for run in data["runs"].values():
            del run["runtime"]
        data["runs"]["off_after"]["weights"][0] = [.3, .7]
        self.assertEqual(validate_probe_data(data)["status"], "rejected")

    def test_missing_file_is_not_run_and_bad_json_is_rejected(self):
        self.assertEqual(validate_probe_bundle(None)["status"], "not_run")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bundle.json"
            self.assertEqual(validate_probe_bundle(path)["status"], "not_run")
            for raw in ('{"x":NaN}', '{"x":1,"x":2}', '{"x":1e999}', '[0]'):
                path.write_text(raw)
                self.assertEqual(validate_probe_bundle(path)["status"], "rejected")
            path.write_text(json.dumps(bundle()))
            result = validate_probe_bundle(path)
            self.assertEqual(result["status"], "verified")
            self.assertEqual(len(result["bundle_sha256"]), 64)

    def test_cli_reports_missing_probe_nonzero(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main([])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(output.getvalue())["status"], "not_run")


if __name__ == "__main__":
    unittest.main()
