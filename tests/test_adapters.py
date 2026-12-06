"""Adapter lifecycle: registry, evaluation reports, activation records, CLI.

The operator shell script (scripts/adapter_lifecycle.sh) is the live consumer of
this contract, so these tests pin the exact JSON shapes it parses: one JSON
object per adapter subcommand, deployed=false evaluation reports, a candidate
gate before any activation record, and an activation record that keeps the
observed launch/registry/health evidence plus the applied scale.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import adapter_trial, adapters
from qwen_learning.__main__ import adapter_command, build_parser


def _gguf(root, name="adapter.gguf", body=None):
    path = Path(root) / name
    if body is None:
        # Distinct bytes per name so two fixture files never share a sha256.
        body = b"GGUF" + name.encode("utf-8") + bytes(2044)
    path.write_bytes(body)
    return path


def _evaluation_report(artifact, status="candidate_for_staged_retest",
                       promote=True, scale=0.5, identity_path=None):
    passed = status == "candidate_for_staged_retest" and promote
    return {
        "status": status,
        "deployed": False,
        "global_adapter_settings_changed": False,
        "evaluation_only": True,
        "selected_scale": scale,
        "scale_policy": {"kind": "full_scale_activation", "max_abs_scale": 1.0},
        "gate": {"promote": passed,
                 "reasons": [] if passed else ["no_repeatable_quality_or_cost_gain"]},
        "adapter_identity": {
            "registry_entry": {"id": 0,
                               "path": identity_path or artifact["gguf_path"],
                               "scale": 0.0},
            "registry_entry_sha256": "a" * 64,
            "file_sha256": None,
        },
        "artifact": {"id": artifact["id"],
                     "gguf_sha256": artifact["gguf_sha256"],
                     "gguf_path": artifact["gguf_path"],
                     "size_bytes": artifact["size_bytes"],
                     "path_match": True},
    }


def _activation_record(artifact, report_id, *, scale=0.5, serve_lines=None):
    return {
        "artifact_id": artifact["id"],
        "report_id": report_id,
        "scale": scale,
        "launch_argv": serve_lines or ["#!/usr/bin/env bash",
                                       "exec llama-server --lora-scaled adapter:0.0"],
        "previous_launch": {"serve_script_sha256": "b" * 64, "preload_file": None},
        "lora_registry": [{"id": 0, "path": artifact["gguf_path"], "scale": 0.0}],
        "health": {"ok": True, "n_ctx": 1048576},
    }


def _rollback_record(artifact, reason="operator rollback"):
    return {
        "artifact_id": artifact["id"],
        "reason": reason,
        "health": {"ok": True, "n_ctx": 1048576},
        "lora_registry": [{"id": 0, "path": artifact["gguf_path"], "scale": 0.0}],
    }


class FakeAdapterClient:
    """Deterministic clock + passing answers, shaped like the llama.cpp API."""

    model = "qwen4-test"

    def __init__(self, path):
        self.path = str(path)
        self.time = 0.0
        self.calls = []

    def clock(self):
        return self.time

    def request(self, path, payload=None):
        assert path == "/lora-adapters" and payload is None
        return [{"id": 0, "path": self.path, "scale": 0.0}]

    def chat(self, messages, *, max_tokens, adapter):
        prompt = messages[0]["content"]
        case = next(item for item in adapter_trial.CALIBRATION + adapter_trial.FROZEN
                    if item["prompt"] == prompt)
        scale = adapter["scale"]
        self.calls.append(scale)
        self.time += 0.02 if scale == 0 else 0.012
        return {"choices": [{"finish_reason": "stop",
                             "message": {"content": json.dumps(case["expected"])}}]}


class _AdapterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name

    def register(self, name="adapter.gguf", label="spark-lora"):
        path = _gguf(self.root, name)
        return path, adapters.register_artifact(self.root, path, label)


class AdapterRegistryTests(_AdapterTest):
    def test_register_is_deterministic_absolute_and_bounded(self):
        path, artifact = self.register()
        self.assertRegex(artifact["id"], r"^lora-[0-9a-f]{16}$")
        self.assertFalse(artifact["duplicate"])
        self.assertEqual(artifact["label"], "spark-lora")
        self.assertTrue(Path(artifact["gguf_path"]).is_absolute())
        self.assertEqual(Path(artifact["gguf_path"]), path.resolve())
        self.assertEqual(artifact["size_bytes"], path.stat().st_size)
        self.assertEqual(len(artifact["gguf_sha256"]), 64)
        self.assertEqual(artifact["id"], "lora-" + artifact["gguf_sha256"][:16])
        again = adapters.register_artifact(self.root, path, "renamed")
        self.assertTrue(again["duplicate"])
        self.assertEqual(again["id"], artifact["id"])
        self.assertEqual(adapters.list_artifacts(self.root)["count"], 1)

    def test_register_refuses_unreal_or_unbounded_inputs(self):
        with self.assertRaises(ValueError):
            adapters.register_artifact(self.root, Path(self.root) / "missing.gguf", "x")
        small = _gguf(self.root, "small.gguf", b"GGUF" + bytes(16))
        with self.assertRaises(ValueError):
            adapters.register_artifact(self.root, small, "x")
        wrong = _gguf(self.root, "wrong.gguf", b"XXXX" + bytes(2044))
        with self.assertRaises(ValueError):
            adapters.register_artifact(self.root, wrong, "x")
        good = _gguf(self.root, "good.gguf")
        for label in ("", "   ", "x" * 65, "line\nbreak"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                adapters.register_artifact(self.root, good, label)
        with self.assertRaises(ValueError):
            adapters.register_artifact(self.root, good, "x", source_dir="s" * 1025)
        with self.assertRaises(ValueError):
            adapters.register_artifact(self.root, good, "x", training_summary=["not", "a", "dict"])
        with self.assertRaises(ValueError):
            adapters.register_artifact(self.root, good, "x",
                                       training_summary={"pad": "p" * 20_000})
        big = _gguf(self.root, "big.gguf", b"GGUF" + bytes(2045))
        with mock.patch.object(adapters, "MAX_ARTIFACT_BYTES", 2048):
            with self.assertRaises(ValueError):
                adapters.register_artifact(self.root, big, "x")

    def test_registry_capacity_and_corruption_are_honest(self):
        with mock.patch.object(adapters, "MAX_ARTIFACTS", 2):
            self.register("one.gguf")
            self.register("two.gguf")
            third = _gguf(self.root, "three.gguf")
            with self.assertRaises(ValueError):
                adapters.register_artifact(self.root, third, "third")
        (Path(self.root) / "adapters" / "registry.json").write_text("{not json", encoding="utf-8")
        status = adapters.status(self.root)
        self.assertTrue(status["ok"])
        self.assertTrue(status["corrupt"])
        self.assertEqual(status["artifacts"], [])
        self.assertTrue(adapters.list_artifacts(self.root)["corrupt"])
        fresh = _gguf(self.root, "fresh.gguf")
        adapters.register_artifact(self.root, fresh, "fresh")
        status = adapters.status(self.root)
        self.assertFalse(status["corrupt"])
        self.assertEqual(status["counts"]["artifacts"], 1)

    def test_register_audits_the_state_change(self):
        from qwen_learning.audit import read_audit
        self.register()
        events = [entry["event"] for entry in read_audit(self.root)]
        self.assertIn("adapter_registered", events)


class AdapterReportTests(_AdapterTest):
    def setUp(self):
        super().setUp()
        _path, self.artifact = self.register()
        self.ok = {"deployed": False, "global_adapter_settings_changed": False}

    def test_report_requires_the_honest_contract(self):
        base = _evaluation_report(self.artifact)
        for field in ("deployed", "global_adapter_settings_changed"):
            broken = dict(base)
            broken.pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                adapters.record_report(self.root, self.artifact["id"], broken)
            broken = dict(base)
            broken[field] = True
            with self.subTest(field=field + "-true"), self.assertRaises(ValueError):
                adapters.record_report(self.root, self.artifact["id"], broken)
        with self.assertRaises(ValueError):
            adapters.record_report(self.root, self.artifact["id"],
                                   dict(base, status="promoted"))
        with self.assertRaises(ValueError):
            adapters.record_report(self.root, self.artifact["id"], ["not", "a", "dict"])
        with self.assertRaises(ValueError):
            adapters.record_report(self.root, self.artifact["id"],
                                   dict(base, artifact={"id": "lora-0000000000000000"}))
        with self.assertRaises(ValueError):
            adapters.record_report(self.root, self.artifact["id"],
                                   dict(base, artifact={"gguf_sha256": "0" * 64}))
        with mock.patch.object(adapters, "MAX_REPORT_BYTES", 512):
            with self.assertRaises(ValueError):
                adapters.record_report(self.root, self.artifact["id"],
                                       dict(base, note="n" * 4096))
        with self.assertRaises(ValueError):
            adapters.record_report(self.root, "lora-0000000000000000", base)

    def test_reports_are_stored_listed_and_latest_is_newest(self):
        summaries = []
        stamps = iter(range(100, 200))
        with mock.patch.object(adapters, "_now", side_effect=[1000, 1001, 1002]), \
                mock.patch.object(adapters, "_stamp", side_effect=stamps):
            for scale, status in ((0.5, "candidate_for_staged_retest"),
                                  (0.25, "rejected"),
                                  (1.0, "candidate_for_staged_retest")):
                summaries.append(adapters.record_report(
                    self.root, self.artifact["id"],
                    _evaluation_report(self.artifact, status=status, scale=scale)))
        latest = adapters.latest_report(self.root, self.artifact["id"])
        self.assertEqual(latest["report_id"], summaries[-1]["report_id"])
        self.assertEqual(latest["status"], "candidate_for_staged_retest")
        self.assertEqual(latest["selected_scale"], 1.0)
        self.assertFalse(latest["deployed"])
        self.assertFalse(latest["global_adapter_settings_changed"])
        self.assertIsInstance(latest["at"], int)
        self.assertEqual(latest["scale_policy"], "full_scale_activation")
        self.assertEqual(latest["gate"]["promote"], True)
        reports = adapters.list_reports(self.root, self.artifact["id"])
        self.assertEqual([item["report_id"] for item in reports],
                         [item["report_id"] for item in reversed(summaries)])
        for summary in summaries:
            self.assertTrue(Path(summary["path"]).is_file())
        status = adapters.status(self.root)
        self.assertEqual(status["artifacts"][0]["report_count"], 3)
        self.assertEqual(status["artifacts"][0]["latest_report"]["report_id"],
                         summaries[-1]["report_id"])
        self.assertEqual(status["counts"]["candidates"], 1)

    def test_report_store_is_capped_per_artifact(self):
        with mock.patch.object(adapters, "MAX_REPORTS", 2):
            for scale in (0.25, 0.5, 0.75):
                adapters.record_report(self.root, self.artifact["id"],
                                       _evaluation_report(self.artifact, scale=scale))
        files = list((Path(self.root) / "adapters" / "reports" /
                      self.artifact["id"]).glob("*.json"))
        self.assertEqual(len(files), 2)
        self.assertLessEqual(len(adapters.list_reports(self.root, self.artifact["id"])), 2)

    def test_corrupt_report_files_are_skipped_not_fatal(self):
        directory = Path(self.root) / "adapters" / "reports" / self.artifact["id"]
        directory.mkdir(parents=True)
        (directory / "9999999999999999999-badbadbadbadbad.json").write_text("{", encoding="utf-8")
        self.assertIsNone(adapters.latest_report(self.root, self.artifact["id"]))
        self.assertEqual(adapters.list_reports(self.root, self.artifact["id"]), [])
        status = adapters.status(self.root)
        self.assertTrue(status["ok"])
        self.assertEqual(status["artifacts"][0]["report_count"], 1)


class AdapterActivationTests(_AdapterTest):
    def setUp(self):
        super().setUp()
        _path, self.artifact = self.register()

    def candidate(self, scale=0.5):
        return adapters.record_report(
            self.root, self.artifact["id"],
            _evaluation_report(self.artifact, scale=scale))

    def test_activation_refuses_without_a_passing_latest_report(self):
        bundle = _activation_record(self.artifact, "r" * 19, scale=0.5)
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, bundle)
        self.candidate(scale=0.5)
        adapters.record_report(
            self.root, self.artifact["id"],
            _evaluation_report(self.artifact, status="rejected", promote=False,
                               scale=0.5))
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, bundle)

    def test_activation_refuses_bad_record_fields(self):
        summary = self.candidate(scale=0.5)
        good = _activation_record(self.artifact, summary["report_id"], scale=0.5)
        for field in ("report_id", "scale", "launch_argv", "previous_launch",
                      "lora_registry", "health"):
            broken = dict(good)
            broken.pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                adapters.record_activation(self.root, broken)
        broken = dict(good, report_id="n" * 19)
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, broken)
        for bad_scale in (0, -0.0, 1.5, float("nan")):
            with self.subTest(scale=bad_scale), self.assertRaises(ValueError):
                adapters.record_activation(self.root, dict(good, scale=bad_scale))
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, dict(good, scale=0.25))
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, dict(good, launch_argv=[]))
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, dict(good, previous_launch=["x"]))
        mismatch = _evaluation_report(self.artifact,
                                      identity_path=str(Path(self.root) / "other.gguf"))
        adapters.record_report(self.root, self.artifact["id"], mismatch)
        with self.assertRaises(ValueError):
            adapters.record_activation(self.root, good)

    def test_activation_records_scale_identity_and_observed_evidence(self):
        summary = self.candidate(scale=0.5)
        script_lines = ["#!/usr/bin/env bash", "", "exec llama-server --lora-scaled x:0.0"]
        bundle = _activation_record(self.artifact, summary["report_id"] + ".json",
                                    scale=0.5, serve_lines=script_lines)
        bundle["post_activation_status"] = "candidate_for_staged_retest"
        record = adapters.record_activation(self.root, bundle)
        self.assertEqual(record["op"], "activate")
        self.assertEqual(record["artifact_id"], self.artifact["id"])
        self.assertEqual(record["scale"], 0.5)
        self.assertEqual(record["report_id"], summary["report_id"])
        self.assertEqual(record["gate"]["promote"], True)
        self.assertEqual(record["launch_argv"], script_lines)
        self.assertEqual(record["previous_launch"],
                         {"serve_script_sha256": "b" * 64, "preload_file": None})
        self.assertEqual(record["lora_registry"][0]["path"], self.artifact["gguf_path"])
        self.assertEqual(record["health"]["n_ctx"], 1048576)
        self.assertEqual(record["observed_extra"]["post_activation_status"],
                         "candidate_for_staged_retest")
        stored = json.loads((Path(self.root) / "adapters" / "activation.json")
                            .read_text(encoding="utf-8"))
        self.assertEqual(stored["active_artifact"], self.artifact["id"])
        self.assertEqual(stored["scale"], 0.5)
        self.assertEqual(len(stored["history"]), 1)
        status = adapters.status(self.root)
        self.assertEqual(status["activation"]["active_artifact"], self.artifact["id"])
        self.assertEqual(status["activation"]["scale"], 0.5)
        self.assertIsInstance(status["activation"]["at"], int)
        self.assertEqual(status["activation"]["report_id"], summary["report_id"])
        self.assertTrue(status["artifacts"][0]["active"])
        from qwen_learning.audit import read_audit
        events = [entry["event"] for entry in read_audit(self.root)]
        self.assertIn("adapter_activated", events)

    def test_rollback_needs_active_artifact_and_keeps_history(self):
        with self.assertRaises(ValueError):
            adapters.record_rollback(self.root, _rollback_record(self.artifact))
        summary = self.candidate(scale=0.5)
        adapters.record_activation(
            self.root, _activation_record(self.artifact, summary["report_id"], scale=0.5))
        bundle = _rollback_record(self.artifact)
        bundle["frozen_benchmark"] = {"passes": 2, "attempts": 2}
        record = adapters.record_rollback(self.root, bundle)
        self.assertEqual(record["op"], "rollback")
        self.assertIsNone(record["restored_artifact"])
        self.assertEqual(record["reason"], "operator rollback")
        self.assertEqual(record["observed_extra"]["frozen_benchmark"],
                         {"passes": 2, "attempts": 2})
        stored = json.loads((Path(self.root) / "adapters" / "activation.json")
                            .read_text(encoding="utf-8"))
        self.assertIsNone(stored["active_artifact"])
        self.assertIsNone(stored["scale"])
        self.assertEqual(len(stored["history"]), 2)
        status = adapters.status(self.root)
        self.assertIsNone(status["activation"]["active_artifact"])
        self.assertIsNone(status["activation"]["scale"])
        self.assertEqual(status["activation"]["history_count"], 2)
        with self.assertRaises(ValueError):
            adapters.record_rollback(self.root, _rollback_record(self.artifact))

    def test_corrupt_activation_state_refuses_overwrite(self):
        self.candidate(scale=0.5)
        directory = Path(self.root) / "adapters"
        (directory / "activation.json").write_text("{broken", encoding="utf-8")
        summary = adapters.latest_report(self.root, self.artifact["id"])
        with self.assertRaises(ValueError):
            adapters.record_activation(
                self.root,
                _activation_record(self.artifact, summary["report_id"], scale=0.5))
        self.assertTrue(adapters.status(self.root)["corrupt"])


class AdapterCliTests(_AdapterTest):
    def test_parser_accepts_the_operator_contract(self):
        parser = build_parser()
        cases = [
            ["--state", "D", "adapter", "list"],
            ["--state", "D", "adapter", "status"],
            ["--state", "D", "adapter", "register", "--gguf", "a.gguf",
             "--label", "spark", "--source", "out", "--base-model", "base",
             "--training-summary", "summary.json"],
            ["--state", "D", "adapter", "record-report", "--artifact",
             "lora-0123456789abcdef", "--file", "report.json"],
            ["--state", "D", "adapter", "evaluate", "--artifact",
             "lora-0123456789abcdef", "--base-url", "http://127.0.0.1:8091",
             "--model", "qwen4", "--experiment-label", "e", "--decoding-mode",
             "native", "--full-scale", "--repeats", "3", "--output", "r.json"],
            ["--state", "D", "adapter", "mark-activated", "--artifact",
             "lora-0123456789abcdef", "--record", "activation.json"],
            ["--state", "D", "adapter", "mark-rolledback", "--artifact",
             "lora-0123456789abcdef", "--record", "rollback.json"],
        ]
        for argv in cases:
            with self.subTest(argv=argv):
                parsed = parser.parse_args(argv)
                self.assertEqual(parsed.command, "adapter")
                self.assertEqual(parsed.state, "D")

    def test_cli_list_status_and_register_shapes(self):
        parsed = build_parser().parse_args(["--state", self.root, "adapter", "status"])
        status = adapter_command(parsed.state, parsed.adapter_op)
        self.assertEqual(status[1], 0)
        self.assertTrue(status[0]["ok"])
        self.assertFalse(status[0]["corrupt"])
        self.assertEqual(status[0]["artifacts"], [])
        listed = adapter_command(self.root, "list")
        self.assertTrue(listed[0]["ok"])
        self.assertEqual(listed[0]["count"], 0)
        path = _gguf(self.root)
        registered, code = adapter_command(self.root, "register",
                                           gguf=str(path), label="spark-lora",
                                           source="/out", base_model="/base")
        self.assertEqual(code, 0)
        self.assertTrue(registered["ok"])
        self.assertFalse(registered["duplicate"])
        self.assertRegex(registered["artifact"]["id"], r"^lora-[0-9a-f]{16}$")
        duplicate = adapter_command(self.root, "register", gguf=str(path), label="again")
        self.assertTrue(duplicate[0]["duplicate"])
        with self.assertRaises(ValueError):
            adapter_command(self.root, "register", gguf=str(Path(self.root) / "nope"), label="x")

    def test_cli_evaluate_full_scale_records_the_report(self):
        _path, artifact = self.register()
        client = FakeAdapterClient(artifact["gguf_path"])
        result, code = adapter_command(
            self.root, "evaluate", artifact=artifact["id"], client=client,
            clock=client.clock, full_scale=True, repeats=3,
            experiment_label="test", decoding_mode="native-f16-lora")
        self.assertEqual(code, 0)
        self.assertTrue(result["ok"])
        self.assertFalse(result["deployed"])
        self.assertEqual(result["artifact_id"], artifact["id"])
        self.assertIn(result["status"],
                      {"candidate_for_staged_retest", "rejected"})
        self.assertIsInstance(result["gate"]["promote"], bool)
        self.assertTrue(Path(result["report_path"]).is_file())
        tried = set(client.calls)
        self.assertIn(0.0, tried)  # baseline scale
        self.assertIn(0.5, tried)
        self.assertIn(1.0, tried)  # full-scale candidate band
        status = adapter_command(self.root, "status")[0]
        latest = status["artifacts"][0]["latest_report"]
        self.assertIn(latest["selected_scale"], (0.5, 1.0))
        self.assertEqual(latest["scale_policy"], "full_scale_activation")
        self.assertEqual(latest["report_id"], result["report_id"])
        self.assertFalse(latest["deployed"])
        self.assertIsInstance(latest["at"], int)
        self.assertIsInstance(latest["gate"]["promote"], bool)

    def test_cli_evaluate_blocked_records_report_and_exits_two(self):
        _path, artifact = self.register()
        client = FakeAdapterClient(artifact["gguf_path"])
        blocked = {"status": "blocked", "deployed": False,
                   "global_adapter_settings_changed": False, "evaluation_only": True,
                   "scale_policy": {"kind": "full_scale_activation", "max_abs_scale": 1.0},
                   "error": "ValueError: identity changed"}
        with mock.patch("qwen_learning.adapter_trial.evaluate_adapter",
                        return_value=blocked):
            result, code = adapter_command(
                self.root, "evaluate", artifact=artifact["id"], client=client,
                full_scale=True)
        self.assertEqual(code, 2)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["gate"]["promote"])
        status = adapter_command(self.root, "status")[0]
        self.assertEqual(status["artifacts"][0]["latest_report"]["status"], "blocked")
        self.assertFalse(status["artifacts"][0]["latest_report"]["gate"]["promote"])
        self.assertEqual(status["counts"]["reports"], 1)

    def test_cli_record_report_mark_activated_and_rolledback(self):
        _path, artifact = self.register()
        report_file = Path(self.root) / "report.json"
        report_file.write_text(json.dumps(_evaluation_report(artifact)), encoding="utf-8")
        recorded, code = adapter_command(self.root, "record-report",
                                         artifact=artifact["id"],
                                         report_file=report_file)
        self.assertEqual(code, 0)
        self.assertTrue(recorded["ok"])
        self.assertEqual(recorded["status"], "candidate_for_staged_retest")
        self.assertEqual(recorded["gate"], {"promote": True})
        activation_file = Path(self.root) / "activation.json"
        activation_file.write_text(json.dumps(_activation_record(
            artifact, recorded["report_id"] + ".json", scale=0.5)), encoding="utf-8")
        activated, code = adapter_command(self.root, "mark-activated",
                                          artifact=artifact["id"],
                                          record_file=activation_file)
        self.assertEqual(code, 0)
        self.assertTrue(activated["ok"])
        self.assertEqual(activated["activation"]["active_artifact"], artifact["id"])
        self.assertEqual(activated["activation"]["scale"], 0.5)
        self.assertEqual(activated["activation"]["record"]["report_id"],
                         recorded["report_id"])
        status = adapter_command(self.root, "status")[0]
        self.assertEqual(status["activation"]["active_artifact"], artifact["id"])
        self.assertEqual(status["activation"]["scale"], 0.5)
        self.assertEqual(status["activation"]["report_id"], recorded["report_id"])
        rollback_file = Path(self.root) / "rollback.json"
        rollback_file.write_text(json.dumps(_rollback_record(artifact)), encoding="utf-8")
        rolled, code = adapter_command(self.root, "mark-rolledback",
                                       artifact=artifact["id"],
                                       record_file=rollback_file)
        self.assertEqual(code, 0)
        self.assertTrue(rolled["ok"])
        self.assertIsNone(rolled["activation"]["active_artifact"])
        status = adapter_command(self.root, "status")[0]
        self.assertIsNone(status["activation"]["active_artifact"])
        self.assertIsNone(status["activation"]["scale"])
        self.assertEqual(status["activation"]["history_count"], 2)

    def test_main_prints_one_json_object_and_errors_stay_honest(self):
        path = _gguf(self.root)
        adapter_command(self.root, "register", gguf=str(path), label="spark")
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["qwen_learning", "--state",
                                             self.root, "adapter", "list"]), \
                contextlib.redirect_stdout(out):
            from qwen_learning.__main__ import main
            main()
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], 1)
        record_file = Path(self.root) / "activation.json"
        summary = adapters.latest_report(self.root,
                                         adapters.list_artifacts(self.root)["artifacts"][0]["id"])
        self.assertIsNone(summary)
        artifact_id = adapters.list_artifacts(self.root)["artifacts"][0]["id"]
        record_file.write_text(json.dumps(_activation_record(
            {"id": artifact_id, "gguf_path": str(path),
             "gguf_sha256": "a" * 64, "size_bytes": 2048}, "r" * 19)), encoding="utf-8")
        err = io.StringIO()
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["qwen_learning", "--state", self.root,
                                             "adapter", "mark-activated",
                                             "--artifact", artifact_id,
                                             "--record", str(record_file)]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as caught:
            from qwen_learning.__main__ import main
            main()
        self.assertEqual(caught.exception.code, 1)
        error_payload = json.loads(out.getvalue())
        self.assertFalse(error_payload["ok"])
        self.assertIn("adapter mark-activated", err.getvalue())


if __name__ == "__main__":
    unittest.main()
