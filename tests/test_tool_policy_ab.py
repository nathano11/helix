"""Measured tool-policy hint ON/OFF A/B: plan, isolation, artifact, CLI.

These tests pin the honest contract of scripts/tool_policy_ab.py: the fixed
prompt set spans and validates ten intent buckets, both arms see the same frozen
policy and the same prompts, each run is isolated in a scratch state dir, the
A/B observations are suppressed (never fed back as evidence), the comparison
records chosen tools and measured outcomes per bucket, the artifact is bounded
and atomic, the model-unreachable path reports blocked instead of fabricating a
comparison, and the CLI prints exactly one JSON object with honest exit codes.
The fake client is injected; no test calls a real model.
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import tool_policy
from qwen_learning.__main__ import (TOOL_POLICY_AB_MODULE, build_parser, main,
                                    tool_policy_ab_command, tool_policy_command)

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    path = ROOT / "scripts" / "tool_policy_ab.py"
    spec = importlib.util.spec_from_file_location("tool_policy_ab_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tool_policy_ab_under_test"] = module
    spec.loader.exec_module(module)
    return module


ab = _load_script()

TOOL_ARGUMENTS = {
    "harness_quantum": {"sub": "cost", "n": 15},
    "harness_learned": {},
    "harness_tune_current": {"name": "siqs.max_a",
                             "kind": "integer_factorization",
                             "band": "bits:133-144"},
    "harness_doc": {"name": "FEATURES.md"},
    "harness_tool_list": {},
    "harness_goals_list": {},
    "harness_memory_search": {"query": "verified", "k": 3},
}

QUANTUM_SEED = {"quantum": {"harness_quantum": {
    "observations": 5.0, "score": 6.0, "last_at": 1}}}


def seed_policy(root, buckets=None):
    payload = {"version": 1,
               "buckets": buckets if buckets is not None else QUANTUM_SEED,
               "totals": {"observations": 5, "updated_at": 1}}
    Path(root, "tool-policy.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def stop_response(text="final answer"):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def tool_call_response(name, arguments=None):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "",
        "tool_calls": [{"id": "call-1", "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments or {})}}]}}]}


def hint_target(messages):
    header = "Measured preference for this request: "
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        index = content.find(header)
        if index >= 0:
            return content[index + len(header):].split(" ", 1)[0].strip()
    return None


class FakeClient:
    """Deterministic injected client: one tool round then a final answer."""

    model = "ab-fake-client"

    def __init__(self, behaviour="adopt", error=None):
        self.behaviour = behaviour
        self.error = error
        self.harness_calls = 0

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512,
             **kwargs):
        if self.error is not None:
            raise self.error
        names = []
        for entry in tools or []:
            if not isinstance(entry, dict):
                continue
            function = entry.get("function")
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                names.append(function["name"])
        if not any(name.startswith("harness_") for name in names):
            return stop_response("ordinary final answer")
        self.harness_calls += 1
        if self.harness_calls > 1:
            return stop_response("enough evidence")
        if self.behaviour == "error_tool":
            return tool_call_response("harness_tune_apply", {
                "name": "no.such.setting", "kind": "integer_factorization",
                "band": "bits:133-144", "value": 1})
        target = hint_target(messages) if self.behaviour == "adopt" else None
        tool = target if target in names else "harness_learned"
        return tool_call_response(tool, TOOL_ARGUMENTS.get(tool, {}))


def _factory(behaviour="adopt", error=None):
    return lambda: FakeClient(behaviour, error)


class PromptSetTests(unittest.TestCase):
    def test_prompt_set_spans_ten_validated_buckets(self):
        prompts = ab.PROMPTS
        self.assertEqual(len(prompts), 10)
        ids = [item["id"] for item in prompts]
        self.assertEqual(len(set(ids)), len(ids))
        declared = {item["bucket"] for item in prompts}
        self.assertEqual(declared, {"quantum", "tuning", "docs", "learned",
                                    "extensions", "goals", "memory",
                                    "search_web", "math_factor", "none"})
        for item in prompts:
            with self.subTest(prompt=item["id"]):
                self.assertEqual(tool_policy.bucket_for(item["prompt"]), item["bucket"])

    def test_prompt_set_stays_safe_for_a_live_measurement(self):
        # The live A/B must not ask for operator approvals, camera captures or
        # arbitrary external fetches: every prompt is a read-only harness ask.
        forbidden = ("terminal", "shell", "bash", "sudo", "camera", "webcam",
                     "screenshot", "http://", "https://")
        for item in ab.PROMPTS:
            lowered = item["prompt"].lower()
            for word in forbidden:
                self.assertNotIn(word, lowered, item["id"])

    def test_repeats_are_bounded(self):
        with tempfile.TemporaryDirectory() as root:
            for bad in (0, ab.MAX_REPEATS + 1, "3", 2.0, True):
                with self.subTest(repeats=bad):
                    with self.assertRaises(ValueError):
                        ab.run(root, repeats=bad, dry_run=True)
            self.assertEqual(ab.MAX_REPEATS, 8)
            self.assertEqual(ab.DEFAULT_REPEATS, 3)


class PlanAndDryRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        os.environ.pop("HELIX_TOOL_POLICY", None)
        os.environ.pop("HELIX_HARNESS_TOOLS", None)

    def test_dry_run_without_evidence_never_calls_the_model(self):
        calls = []

        def forbidden_factory():
            calls.append(1)
            raise AssertionError("the dry run must not create a model client")

        result = ab.run(self.root, repeats=2, dry_run=True,
                        client_factory=forbidden_factory)
        self.assertEqual(result["status"], "dry_run")
        self.assertFalse(result["measurement_ready"])
        self.assertFalse(result["would_call_model"])
        self.assertFalse(result["artifact_written"])
        self.assertEqual(calls, [])
        self.assertEqual(result["planned_runs"], 10 * 2 * 2)
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_dry_run_with_seeded_evidence_reports_the_hint_targets(self):
        seed_policy(self.root)
        result = ab.run(self.root, repeats=1, dry_run=True)
        self.assertEqual(result["status"], "dry_run")
        self.assertTrue(result["measurement_ready"])
        self.assertTrue(result["would_call_model"])
        seed = result["seed"]
        self.assertEqual(seed["buckets"], 1)
        self.assertEqual(seed["observations"], 5)
        self.assertEqual(seed["prompts_with_hint"], 1)
        self.assertEqual(seed["hint_targets"]["quantum"], "harness_quantum")
        self.assertIsNone(seed["hint_targets"]["math_factor"])
        self.assertEqual(seed["store_sha256"],
                         ab.hashlib.sha256(
                             Path(self.root, "tool-policy.json").read_bytes()).hexdigest())
        self.assertGreater(result["available_tool_count"], 10)
        self.assertIn("harness_quantum", result["available_tools"])
        self.assertEqual(len(result["prompt_set"]), 10)
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_dry_run_reports_a_disabled_setting(self):
        seed_policy(self.root)
        os.environ["HELIX_TOOL_POLICY"] = "off"
        result = ab.run(self.root, repeats=1, dry_run=True)
        self.assertFalse(result["policy_enabled"])
        self.assertFalse(result["measurement_ready"])
        self.assertIn("off", " ".join(result["notes"]))


class SummaryAndFactoryTests(unittest.TestCase):
    def test_verified_receipt_marks_error_free_rounds_verified(self):
        result = {"receipt": {"status": "verified"}, "harness_rounds": [
            {"tool": "harness_quantum", "result": {"qubits_estimate": 11}},
            {"tool": "harness_tune_apply", "result": {"error": "denied"}}]}
        summary = ab._summarize_result(result)
        self.assertEqual(summary["receipt_status"], "verified")
        self.assertEqual(summary["run_status"], "math_flow")
        self.assertEqual(summary["rounds"], [
            {"tool": "harness_quantum", "outcome": "verified"},
            {"tool": "harness_tune_apply", "outcome": "error"}])
        unverified = ab._summarize_result({
            "receipt": {"status": "budget_exhausted"},
            "harness_rounds": [{"tool": "harness_quantum", "result": {}}]})
        self.assertEqual(unverified["rounds"][0]["outcome"], "useful")

    def test_workflow_hooks_are_present(self):
        ab._verify_hint_hook()  # the current workflow exposes all four hooks
        from qwen_learning.workflow import Workflow
        for name in ab._HINT_HOOKS:
            self.assertTrue(callable(getattr(Workflow, name)))

    def test_client_injection_guards(self):
        fake = FakeClient()
        self.assertEqual(ab._client_factory(fake, None, None, None)(), fake)
        with self.assertRaises(ValueError):
            ab._client_factory(fake, lambda: fake, None, None)
        with self.assertRaises(ValueError):
            ab._client_factory(None, "not-callable", None, None)
        with self.assertRaises(ValueError):
            ab._validated_state(None)
        with self.assertRaises(ValueError):
            ab._validated_repeats(0)


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in ("HELIX_TOOL_POLICY", "HELIX_HARNESS_TOOLS",
                     "HELIX_SELF_TUNE", "HELIX_SELF_TUNE_STATE"):
            os.environ.pop(name, None)

    def test_completed_measurement_records_adoption_and_artifact(self):
        seed = seed_policy(self.root)
        before = Path(self.root, "tool-policy.json").read_bytes()
        result = ab.run(self.root, repeats=1, client_factory=_factory("adopt"))
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["artifact_written"])
        self.assertEqual(result["completed_runs"], 20)
        self.assertEqual(len(result["runs"]), 20)
        self.assertEqual(result["client_model"], "ab-fake-client")
        self.assertEqual(len(result["prompt_set"]), 10)
        quantum = next(entry for entry in result["per_bucket"]
                       if entry["bucket"] == "quantum")
        self.assertEqual(quantum["hint_targets"], {"quantum": "harness_quantum"})
        self.assertEqual(quantum["hint_on"]["hint_adoption_rate"], 1.0)
        self.assertEqual(quantum["hint_off"]["hint_adoption_rate"], 0.0)
        self.assertEqual(quantum["delta"]["hint_adoption_rate"], 1.0)
        self.assertEqual(quantum["hint_on"]["first_tool_rate"],
                         {"harness_quantum": 1.0})
        self.assertEqual(quantum["hint_off"]["first_tool_rate"],
                         {"harness_learned": 1.0})
        # Overall: only the quantum prompt had a target, so adoption is 1/1 vs 0/1.
        self.assertEqual(result["per_arm"]["hint_on"]["hint_target_runs"], 1)
        self.assertEqual(result["per_arm"]["hint_on"]["hint_injected_runs"], 1)
        self.assertEqual(result["per_arm"]["hint_off"]["hint_injected_runs"], 0)
        self.assertEqual(result["comparison"]["delta"]["hint_adoption_rate"], 1.0)
        self.assertEqual(result["comparison"]["delta"]["tool_calls_mean"], 0.0)
        self.assertEqual(result["per_arm"]["hint_on"]["outcomes"],
                         {"verified": 0, "useful": 10, "error": 0})
        self.assertIn("hint target adopted", result["summary_line"])
        self.assertIsInstance(result["generated_at"], int)
        # The measured comparison is the artifact.
        path = Path(self.root, ab.ARTIFACT_FILE)
        self.assertTrue(path.is_file())
        artifact = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(artifact["status"], "completed")
        self.assertEqual(artifact["kind"], ab.KIND)
        self.assertEqual(len(artifact["runs"]), 20)
        self.assertEqual(artifact["seed"]["hint_targets"]["quantum"], "harness_quantum")
        self.assertLessEqual(path.stat().st_size, ab.MAX_ARTIFACT_BYTES)
        self.assertFalse([name for name in os.listdir(self.root)
                          if name.endswith(".tmp")])
        # The A/B never feeds its outcomes back as evidence.
        self.assertEqual(Path(self.root, "tool-policy.json").read_bytes(), before)
        self.assertEqual(json.loads(Path(self.root, "tool-policy.json").read_text()),
                         seed)
        from qwen_learning.audit import read_audit
        events = [entry["event"] for entry in read_audit(self.root, tail=50)]
        self.assertIn("tool_policy_ab_written", events)
        self.assertNotIn("tool_policy_observed", events)

    def test_hint_that_is_ignored_measures_zero_delta(self):
        seed_policy(self.root)
        result = ab.run(self.root, repeats=2, client_factory=_factory("fallback"))
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["comparison"]["delta"]["hint_adoption_rate"], 0.0)
        self.assertEqual(result["per_arm"]["hint_on"]["hint_injected_runs"], 2)
        quantum = next(entry for entry in result["per_bucket"]
                       if entry["bucket"] == "quantum")
        self.assertEqual(quantum["hint_on"]["hint_adoption_rate"], 0.0)
        self.assertEqual(quantum["hint_off"]["hint_adoption_rate"], 0.0)

    def test_error_rounds_are_recorded_as_error_outcomes(self):
        seed_policy(self.root)
        result = ab.run(self.root, repeats=1, client_factory=_factory("error_tool"))
        self.assertEqual(result["status"], "completed")
        for arm in ab.ARMS:
            outcomes = result["per_arm"][arm]["outcomes"]
            self.assertEqual(outcomes["error"], 10, arm)
            self.assertEqual(outcomes["useful"], 0, arm)

    def test_repeat_order_and_row_shape(self):
        seed_policy(self.root)
        result = ab.run(self.root, repeats=2, client_factory=_factory("adopt"))
        rows = result["runs"]
        self.assertEqual(len(rows), 40)
        self.assertEqual([(row["repeat"], row["prompt_id"], row["arm"])
                          for row in rows[:4]],
                         [(0, "quantum", "hint_on"), (0, "quantum", "hint_off"),
                          (0, "tuning", "hint_on"), (0, "tuning", "hint_off")])
        self.assertEqual(set(rows[0]), {
            "repeat", "prompt_id", "bucket", "arm", "hint_target",
            "hint_injected", "run_status", "receipt_status", "tool_calls",
            "first_tool", "rounds", "adopted"})
        self.assertEqual(rows[0]["bucket"], "quantum")
        self.assertEqual(rows[0]["hint_target"], "harness_quantum")
        self.assertTrue(rows[0]["hint_injected"])
        self.assertTrue(rows[0]["adopted"])
        self.assertEqual(rows[0]["run_status"], "answered")
        self.assertIsNone(rows[0]["receipt_status"])

    def test_blocked_when_the_model_is_unreachable(self):
        seed_policy(self.root)
        result = ab.run(self.root, repeats=1,
                        client_factory=_factory(error=OSError("connection refused")))
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["artifact_written"])
        self.assertEqual(result["completed_runs"], 0)
        self.assertIn("OSError", result["reason"])
        self.assertIn("connection refused", result["reason"])
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_failed_on_an_unexpected_client_error(self):
        seed_policy(self.root)
        result = ab.run(self.root, repeats=1,
                        client_factory=_factory(error=ValueError("malformed response")))
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["artifact_written"])
        self.assertIn("ValueError", result["reason"])
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_disabled_setting_never_calls_the_model(self):
        seed_policy(self.root)
        os.environ["HELIX_TOOL_POLICY"] = "off"
        calls = []

        def forbidden_factory():
            calls.append(1)
            raise AssertionError("disabled policy must not call the model")

        result = ab.run(self.root, repeats=1, client_factory=forbidden_factory)
        self.assertEqual(result["status"], "disabled")
        self.assertFalse(result["would_call_model"])
        self.assertFalse(result["artifact_written"])
        self.assertEqual(calls, [])
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_no_evidence_never_calls_the_model(self):
        calls = []

        def forbidden_factory():
            calls.append(1)
            raise AssertionError("no evidence means no model call")

        result = ab.run(self.root, repeats=1, client_factory=forbidden_factory)
        self.assertEqual(result["status"], "no_evidence")
        self.assertFalse(result["would_call_model"])
        self.assertEqual(calls, [])
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_corrupt_or_oversized_seed_is_reported(self):
        Path(self.root, "tool-policy.json").write_text("{not json", encoding="utf-8")
        dry = ab.run(self.root, repeats=1, dry_run=True)
        self.assertTrue(dry["seed"]["corrupt"])
        self.assertFalse(dry["measurement_ready"])
        self.assertEqual(ab.run(self.root, repeats=1)["status"], "no_evidence")
        Path(self.root, "tool-policy.json").write_bytes(
            b"x" * (tool_policy.MAX_STATE_BYTES + 1))
        dry = ab.run(self.root, repeats=1, dry_run=True)
        self.assertTrue(dry["seed"]["store_oversized"])
        self.assertFalse(dry["seed"]["store_copied_to_runs"])

    def test_artifact_write_failure_is_reported_honestly(self):
        seed_policy(self.root)
        with mock.patch.object(ab, "_write_artifact", side_effect=OSError("disk full")):
            result = ab.run(self.root, repeats=1, client_factory=_factory("adopt"))
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["artifact_written"])
        self.assertIn("artifact_write_failed", result["reason"])
        self.assertFalse(Path(self.root, ab.ARTIFACT_FILE).exists())

    def test_cli_ab_command_helpers_still_work(self):
        with self.assertRaises(ValueError):
            tool_policy_command(self.root, "bogus")
        self.assertEqual(tool_policy_command(self.root, "summary")["version"], 1)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = self.temp.name
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)
        for name in ("HELIX_TOOL_POLICY", "HELIX_HARNESS_TOOLS"):
            os.environ.pop(name, None)

    def _run_main(self, argv, module=None):
        stdout = io.StringIO()
        modules = {TOOL_POLICY_AB_MODULE: module} if module is not None else {}
        with mock.patch.dict(sys.modules, modules), \
                mock.patch("sys.argv", ["helix"] + argv), \
                contextlib.redirect_stdout(stdout):
            main()
        return json.loads(stdout.getvalue())

    def test_parser_accepts_the_ab_subcommand(self):
        parsed = build_parser().parse_args(["--state", "s", "tool-policy", "ab"])
        self.assertEqual(parsed.tool_policy_op, "ab")
        self.assertFalse(parsed.dry_run)
        self.assertEqual(parsed.repeats, 3)
        parsed = build_parser().parse_args(
            ["--state", "s", "tool-policy", "ab", "--dry-run", "--repeats", "2"])
        self.assertTrue(parsed.dry_run)
        self.assertEqual(parsed.repeats, 2)

    def test_main_dry_run_prints_one_json_object(self):
        result = self._run_main(
            ["--state", self.root, "tool-policy", "ab", "--dry-run", "--repeats", "1"])
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(result["repeats"], 1)
        self.assertFalse(result["artifact_written"])

    def test_main_blocked_exits_2(self):
        stub = types.ModuleType(TOOL_POLICY_AB_MODULE)
        stub.run = lambda *args, **kwargs: {"status": "blocked", "reason": "no model"}
        stdout = io.StringIO()
        with mock.patch.dict(sys.modules, {TOOL_POLICY_AB_MODULE: stub}), \
                mock.patch("sys.argv", ["helix", "--state", self.root,
                                        "tool-policy", "ab"]), \
                contextlib.redirect_stdout(stdout), \
                self.assertRaises(SystemExit) as caught:
            main()
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "blocked")

    def test_main_failed_exits_1_and_completed_exits_0(self):
        for status, code in (("failed", 1),):
            stub = types.ModuleType(TOOL_POLICY_AB_MODULE)
            stub.run = lambda *args, _status=status, **kwargs: {"status": _status,
                                                                "reason": "x"}
            with mock.patch.dict(sys.modules, {TOOL_POLICY_AB_MODULE: stub}), \
                    mock.patch("sys.argv", ["helix", "--state", self.root,
                                            "tool-policy", "ab"]), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, code)
        completed = types.ModuleType(TOOL_POLICY_AB_MODULE)
        completed.run = lambda *args, **kwargs: {"status": "completed",
                                                 "artifact_written": True}
        result = self._run_main(["--state", self.root, "tool-policy", "ab"],
                                module=completed)
        self.assertEqual(result["status"], "completed")

    def test_command_helper_passes_bounded_arguments(self):
        recorded = {}

        def fake_run(state, **kwargs):
            recorded["state"] = state
            recorded.update(kwargs)
            return {"status": "dry_run"}

        stub = types.ModuleType(TOOL_POLICY_AB_MODULE)
        stub.run = fake_run
        with mock.patch.dict(sys.modules, {TOOL_POLICY_AB_MODULE: stub}):
            result = tool_policy_ab_command(self.root, dry_run=True, repeats=2,
                                            base_url="http://127.0.0.1:9999",
                                            model="model-x")
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(recorded, {"state": self.root, "dry_run": True,
                                    "repeats": 2,
                                    "base_url": "http://127.0.0.1:9999",
                                    "model": "model-x"})

    def test_loader_returns_the_real_script_from_a_checkout(self):
        sys.modules.pop(TOOL_POLICY_AB_MODULE, None)
        from qwen_learning.__main__ import _load_tool_policy_ab
        module = _load_tool_policy_ab()
        try:
            self.assertTrue(callable(module.run))
            self.assertEqual(len(module.PROMPTS), 10)
            self.assertIs(_load_tool_policy_ab(), module)  # cached
        finally:
            sys.modules.pop(TOOL_POLICY_AB_MODULE, None)


if __name__ == "__main__":
    unittest.main()
