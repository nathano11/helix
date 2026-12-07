"""The learned tool-selection policy and its model-loop wiring.

These tests pin the honest contract: deterministic prompt buckets, evidence
only from measured outcomes, a margin-gated advisory hint (never a gate),
bounded/atomic/corrupt-tolerant persistence, the settings/env toggle, and the
self-tune evidence feed for verified factorization receipts.
"""
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from qwen_learning import tool_policy
from qwen_learning.audit import read_audit
from qwen_learning.prompts import HARNESS_TOOL_DISCIPLINE
from qwen_learning.self_tune import SelfTune
from qwen_learning.workflow import Workflow


# ---- helpers --------------------------------------------------------------
@contextmanager
def settings_enabled(value):
    """A stand-in registry module so these tests never depend on the parallel
    settings.py landing (the real module, once present, is shadowed here)."""
    module = types.ModuleType("qwen_learning.settings")

    def enabled(name, state_dir=None):
        if name == "tool_policy":
            return bool(value)
        if name == "self_tune":
            # Mimic the real registry's environment layer so the self-tune
            # feed tests keep testing the env arming, not this stub.
            return os.environ.get("HELIX_SELF_TUNE", "").strip().lower() in (
                "on", "1", "true", "yes")
        return True

    def get(name, state_dir=None):
        if name == "self_tune_state":
            return os.environ.get("HELIX_SELF_TUNE_STATE", "")
        return None

    module.enabled = enabled
    module.get = get
    module.summary = lambda state_dir=None: {"settings": []}
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": module}):
        yield module


@contextmanager
def settings_self_tune(armed_value, tune_dir=""):
    """A registry stub whose self_tune switch (not the env var) decides arming."""
    module = types.ModuleType("qwen_learning.settings")

    def enabled(name, state_dir=None):
        if name == "self_tune":
            return bool(armed_value)
        if name == "tool_policy":
            return True
        return False

    def get(name, state_dir=None):
        if name == "self_tune_state":
            return tune_dir
        return None

    module.enabled = enabled
    module.get = get
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": module}):
        yield module


@contextmanager
def settings_missing():
    """Make 'from .settings import enabled' raise ImportError."""
    with mock.patch.dict(sys.modules, {"qwen_learning.settings": None}):
        yield


@contextmanager
def env(**values):
    with mock.patch.dict(os.environ, values, clear=False):
        yield


@contextmanager
def env_without(*names, **values):
    with mock.patch.dict(os.environ, values, clear=False):
        for name in names:
            os.environ.pop(name, None)
        yield


def seed_store(root, buckets, totals=None):
    payload = {"version": 1, "buckets": buckets,
               "totals": totals or {"observations": 0, "updated_at": 1}}
    Path(root, "tool-policy.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def read_policy(root):
    return json.loads(Path(root, "tool-policy.json").read_text(encoding="utf-8"))


def stat(observed):
    entry = observed if isinstance(observed, dict) else {}
    return (entry.get("observations", 0.0), entry.get("score", 0.0))


class PolicyTestCase(unittest.TestCase):
    """Isolates the settings toggle and HELIX env for every policy test."""

    def setUp(self):
        self._settings = settings_enabled(True)
        self._settings.__enter__()
        self.addCleanup(self._settings.__exit__, None, None, None)
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        for name in ("HELIX_TOOL_POLICY", "HELIX_TOOL_POLICY_STATE",
                     "HELIX_SELF_TUNE", "HELIX_SELF_TUNE_STATE",
                     "HELIX_HARNESS_TOOLS", "HELIX_META_ROUTER_STATE"):
            os.environ.pop(name, None)


# ---- deterministic prompt features ---------------------------------------
class FeatureTests(PolicyTestCase):
    PROMPTS = {
        "search_web": "Search the web for the latest HELIX release notes",
        "memory": "Search my memory for the factor-base note",
        "tuning": "What is the siqs max_a knob set to?",
        "grading": "Label the stored outcome 1 because it was good",
        "quantum": "Estimate the Shor cost for n=15",
        "goals": "Create a goal to improve the harness",
        "exec_terminal": "Run a command in the terminal: dir",
        "http_browse": "Fetch this webpage https://example.com/docs",
        "docs": "Read the README documentation",
        "learned": "What has the harness actually learned? show the ledger",
        "extensions": "Declare a tool extension as a skill",
        "math_factor": "Factor the 140-bit semiprime",
        "vision": "Look at the camera frame and describe the image",
    }

    def test_every_bucket_has_an_explicit_keyword_table(self):
        self.assertEqual(set(tool_policy.BUCKET_KEYWORDS), set(tool_policy.BUCKET_ORDER))
        for bucket, keywords in tool_policy.BUCKET_KEYWORDS.items():
            with self.subTest(bucket=bucket):
                self.assertGreater(len(keywords), 0)
                for keyword in keywords:
                    self.assertTrue(all(type(word) is str and word for word in keyword))

    def test_deterministic_buckets(self):
        for expected, prompt in self.PROMPTS.items():
            with self.subTest(prompt=prompt):
                features = tool_policy.features(prompt)
                self.assertEqual(features["primary"], expected)
                self.assertIn(expected, features["buckets"])
                self.assertGreater(features["scores"][expected], 0)
                self.assertEqual(tool_policy.bucket_for(prompt), expected)
                self.assertEqual(features, tool_policy.features(prompt))

    def test_unknown_prompt_is_the_none_bucket(self):
        features = tool_policy.features("Write a haiku about the sea")
        self.assertEqual(features["primary"], "none")
        self.assertEqual(features["buckets"], [])
        self.assertEqual(features["scores"], {})

    def test_shape_features_length_question_slash_and_tool_names(self):
        features = tool_policy.features(
            "What is /status? harness_search is mentioned, and /tool memory?")
        self.assertTrue(features["is_question"])
        self.assertEqual(features["slash_commands"], ["/status", "/tool"])
        self.assertEqual(features["mentioned_tools"], ["harness_search"])
        self.assertEqual(features["length"], len("What is /status? harness_search is mentioned, and /tool memory?"))
        # Declared extension tools are named tool mentions too.
        self.assertEqual(tool_policy.features("call ext_quantum_cost now")["mentioned_tools"],
                         ["ext_quantum_cost"])
        # Deduplicated and bounded.
        repeated = tool_policy.features("/tools /tools " + " ".join(
            ["harness_search"] * 20))
        self.assertEqual(repeated["slash_commands"], ["/tools"])
        self.assertEqual(len(repeated["mentioned_tools"]), 1)

    def test_question_shape_without_question_mark(self):
        self.assertTrue(tool_policy.features("How do I tune siqs max_a")["is_question"])
        self.assertFalse(tool_policy.features("Tune the siqs max_a knob")["is_question"])

    def test_feature_extraction_is_bounded_for_huge_prompts(self):
        prompt = "search the web " * 50000 + "x"
        self.assertGreater(len(prompt), tool_policy.MAX_FEATURE_CHARS)
        features = tool_policy.features(prompt)
        self.assertEqual(features["primary"], "search_web")
        self.assertEqual(features["length"], len(prompt))

    def test_invalid_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            tool_policy.features(None)
        with self.assertRaises(ValueError):
            tool_policy.bucket_for(42)


# ---- evidence store, choose margin, hint ---------------------------------
class EvidenceTests(PolicyTestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_observe_records_measured_counts_and_scores(self):
        report = tool_policy.observe(self.root, "Search the web for news",
                                     "harness_search", "useful")
        self.assertTrue(report["recorded"])
        self.assertEqual(report["bucket"], "search_web")
        store = read_policy(self.root)
        entry = store["buckets"]["search_web"]["harness_search"]
        self.assertEqual(entry["observations"], 1.0)
        self.assertEqual(entry["score"], 1.0)
        self.assertIsInstance(entry["last_at"], int)
        self.assertEqual(store["totals"]["observations"], 1)
        # A measured error is negative but still one observation.
        tool_policy.observe(self.root, "Search the web for news", "harness_search", "error")
        entry = read_policy(self.root)["buckets"]["search_web"]["harness_search"]
        self.assertAlmostEqual(entry["observations"], 1.98, places=3)
        self.assertAlmostEqual(entry["score"], 0.48, places=3)

    def test_unknown_outcome_and_tool_are_rejected(self):
        for outcome in ("perfect", "maybe", ""):
            with self.subTest(outcome=outcome), self.assertRaises(ValueError):
                tool_policy.observe(self.root, "Search the web", "harness_search", outcome)
        for tool in ("bad name", "x" * 200, None):
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                tool_policy.observe(self.root, "Search the web", tool, "useful")

    def test_decay_is_per_bucket_and_counts_are_bounded(self):
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 20.0, "score": 10.0, "last_at": 1},
            "harness_http": {"observations": 4.0, "score": 2.0, "last_at": 1}}})
        tool_policy.observe(self.root, "search the web for news", "harness_search", "useful")
        store = read_policy(self.root)
        tools = store["buckets"]["search_web"]
        self.assertAlmostEqual(tools["harness_search"]["observations"], 20.6, places=3)
        self.assertAlmostEqual(tools["harness_search"]["score"], 10.8, places=3)
        # The other tool in the same bucket decays.
        self.assertAlmostEqual(tools["harness_http"]["observations"], 3.92, places=3)
        self.assertAlmostEqual(tools["harness_http"]["score"], 1.96, places=3)
        # 400 observations saturate the bounded counters instead of growing.
        for _ in range(400):
            tool_policy.observe(self.root, "search the web for news", "harness_search", "verified")
        tools = read_policy(self.root)["buckets"]["search_web"]
        self.assertLessEqual(tools["harness_search"]["observations"], tool_policy.MAX_EVIDENCE)
        self.assertLessEqual(tools["harness_search"]["score"], tool_policy.MAX_SCORE)
        self.assertGreater(tools["harness_search"]["observations"], 49)

    def test_choose_requires_min_evidence(self):
        available = ["harness_search"]
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 3.9, "score": 9.0, "last_at": 1}}})
        choice = tool_policy.choose(self.root, "search the web for news", available)
        self.assertIsNone(choice["tool"])
        self.assertEqual(choice["source"], "none")
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 4.0, "score": 9.0, "last_at": 1}}})
        choice = tool_policy.choose(self.root, "search the web for news", available)
        self.assertEqual(choice["tool"], "harness_search")
        self.assertEqual(choice["bucket"], "search_web")
        self.assertEqual(choice["source"], "learned")
        self.assertEqual(choice["evidence"], 4.0)
        self.assertGreater(choice["confidence"], 0)

    def test_choose_requires_a_margin_over_the_runner_up(self):
        prompt = "search the web for news"
        available = ["harness_search", "harness_http"]
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 5.0, "score": 2.0, "last_at": 1},
            "harness_http": {"observations": 5.0, "score": 1.9, "last_at": 1}}})
        self.assertIsNone(tool_policy.choose(self.root, prompt, available)["tool"])
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 5.0, "score": 2.0, "last_at": 1},
            "harness_http": {"observations": 5.0, "score": 1.8, "last_at": 1}}})
        choice = tool_policy.choose(self.root, prompt, available)
        self.assertEqual(choice["tool"], "harness_search")
        # The ratio clause alone suffices below the absolute floor.
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 5.0, "score": 2.9, "last_at": 1},
            "harness_http": {"observations": 5.0, "score": 2.0, "last_at": 1}}})
        self.assertEqual(tool_policy.choose(self.root, prompt, available)["tool"], "harness_search")
        # Any tie or regression never picks a tool.
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 5.0, "score": 3.0, "last_at": 1},
            "harness_http": {"observations": 5.0, "score": 3.0, "last_at": 1}}})
        self.assertIsNone(tool_policy.choose(self.root, prompt, available)["tool"])
        # A runner-up under MIN_EVIDENCE cannot block measured evidence.
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 5.0, "score": 2.5, "last_at": 1},
            "harness_http": {"observations": 2.0, "score": 9.0, "last_at": 1}}})
        self.assertEqual(tool_policy.choose(self.root, prompt, available)["tool"], "harness_search")
        # High scores separated by a tiny margin must NOT pass the margin gate.
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 20.0, "score": 10.01, "last_at": 1},
            "harness_http": {"observations": 20.0, "score": 10.00, "last_at": 1}}})
        self.assertIsNone(tool_policy.choose(self.root, prompt, available)["tool"])
        # New domain buckets classify accurately instead of collapsing into "none".
        self.assertEqual(tool_policy.bucket_for("Run the coding_bench selftest in the sandbox"), "coding")
        self.assertEqual(tool_policy.bucket_for("Submit the ComfyUI sd15 txt2img workflow"), "media")
        self.assertEqual(tool_policy.bucket_for("Verify a Mersenne Lucas-Lehmer IBDWT proof"), "frontier")
        self.assertEqual(tool_policy.bucket_for("Delegate a task to a company worker on the roster"), "company")

    def test_choose_only_returns_available_tools(self):
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 8.0, "score": 8.0, "last_at": 1}}})
        prompt = "search the web for news"
        self.assertIsNone(tool_policy.choose(self.root, prompt, ["harness_http"])["tool"])
        self.assertIsNone(tool_policy.choose(self.root, prompt, [])["tool"])
        self.assertEqual(tool_policy.choose(
            self.root, prompt, ["harness_http", "harness_search"])["tool"], "harness_search")

    def test_negative_evidence_never_chooses(self):
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 50.0, "score": -3.0, "last_at": 1}}})
        self.assertIsNone(tool_policy.choose(
            self.root, "search the web", ["harness_search"])["tool"])
        self.assertEqual(tool_policy.hint(self.root, "search the web", ["harness_search"]), "")

    def test_hint_is_one_bounded_measured_line(self):
        self.assertEqual(tool_policy.hint(self.root, "search the web", ["harness_search"]), "")
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 6.0, "score": 6.0, "last_at": 1}}})
        line = tool_policy.hint(self.root, "search the web for news", ["harness_search"])
        self.assertTrue(line.startswith(
            "Measured preference for this request: harness_search"))
        self.assertIn("observations, bucket search_web", line)
        self.assertIn("results stay untrusted", line)
        self.assertLessEqual(len(line), tool_policy.MAX_HINT_CHARS)
        self.assertNotIn("\n", line)

    def test_settings_off_disables_observe_and_hint(self):
        with settings_enabled(False):
            report = tool_policy.observe(self.root, "search the web", "harness_search", "useful")
            self.assertFalse(report["recorded"])
            self.assertEqual(report["reason"], "disabled")
            self.assertFalse(Path(self.root, "tool-policy.json").exists())
            self.assertEqual(tool_policy.hint(self.root, "search the web", ["harness_search"]), "")
            choice = tool_policy.choose(self.root, "search the web", ["harness_search"])
            self.assertEqual(choice, {"tool": None, "bucket": "search_web",
                                      "confidence": 0.0, "evidence": 0.0,
                                      "source": "none"})
            self.assertFalse(tool_policy.summary(self.root)["enabled"])


# ---- persistence, health and operator helpers ----------------------------
class PersistenceTests(PolicyTestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_missing_store_is_an_honest_empty_store(self):
        summary = tool_policy.summary(self.root)
        self.assertEqual(summary["buckets"], 0)
        self.assertEqual(summary["observations"], 0)
        self.assertEqual(summary["top"], [])
        self.assertFalse(summary["corrupt"])
        health = tool_policy.health(self.root)
        self.assertTrue(health["ok"])
        self.assertFalse(health["corrupt"])
        self.assertFalse(health["exists"])
        self.assertEqual(health["file"], str(Path(self.root) / "tool-policy.json"))
        self.assertTrue(tool_policy.enabled(self.root))

    def test_corrupt_store_reads_empty_and_is_replaced_on_next_observation(self):
        path = Path(self.root, "tool-policy.json")
        path.write_text("{not json", encoding="utf-8")
        self.assertEqual(tool_policy.hint(self.root, "search the web", ["harness_search"]), "")
        self.assertTrue(tool_policy.summary(self.root)["corrupt"])
        self.assertFalse(tool_policy.health(self.root)["ok"])
        report = tool_policy.observe(self.root, "search the web", "harness_search", "useful")
        self.assertTrue(report["recorded"])
        self.assertTrue(report["corrupt_state_replaced"])
        self.assertTrue(read_policy(self.root)["buckets"]["search_web"]["harness_search"])
        self.assertFalse(tool_policy.health(self.root)["corrupt"])

    def test_wrong_version_and_oversized_store_are_corrupt_not_fatal(self):
        path = Path(self.root, "tool-policy.json")
        path.write_text(json.dumps({"version": 99, "buckets": {}}), encoding="utf-8")
        self.assertTrue(tool_policy.summary(self.root)["corrupt"])
        path.write_bytes(b"x" * (tool_policy.MAX_STATE_BYTES + 1))
        health = tool_policy.health(self.root)
        self.assertTrue(health["corrupt"])
        self.assertTrue(tool_policy.observe(
            self.root, "search the web", "harness_search", "useful")["recorded"])

    def test_store_is_bounded_and_normalized(self):
        seed_store(self.root, {"search_web": {"harness_search": {
            "observations": 10 ** 9, "score": 10 ** 9, "last_at": "bad"}}})
        entry = tool_policy.summary(self.root)["top"][0]
        self.assertAlmostEqual(entry["observations"], tool_policy.MAX_EVIDENCE, places=1)
        self.assertAlmostEqual(entry["score"], tool_policy.MAX_SCORE, places=1)
        # Bucket count is capped too.
        many_buckets = {f"bucket_{index}": {"harness_search": {
            "observations": 5, "score": 1, "last_at": 1}} for index in range(40)}
        seed_store(self.root, many_buckets)
        summary = tool_policy.summary(self.root)
        self.assertLessEqual(summary["buckets"], tool_policy.MAX_BUCKETS)
        self.assertLessEqual(len(summary["top"]), tool_policy.MAX_SUMMARY_TOP)
        # A full bucket refuses further tools instead of growing without bound.
        full = {"search_web": {f"harness_tool_{index}": {
            "observations": 1.0, "score": 1.0, "last_at": 1}
            for index in range(tool_policy.MAX_TOOLS_PER_BUCKET + 10)}}
        seed_store(self.root, full)
        report = tool_policy.observe(self.root, "search the web", "harness_new_tool", "useful")
        self.assertFalse(report["recorded"])
        self.assertEqual(report["reason"], "tool_capacity_reached")

    def test_store_writes_are_atomic_and_audited(self):
        tool_policy.observe(self.root, "search the web", "harness_search", "useful")
        leftovers = [name for name in os.listdir(self.root) if name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        self.assertTrue(Path(self.root, "tool-policy.json").is_file())
        events = read_audit(self.root, tail=20)
        observed = [entry for entry in events if entry["event"] == "tool_policy_observed"]
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]["detail"]["tool"], "harness_search")
        self.assertEqual(observed[0]["detail"]["bucket"], "search_web")

    def test_summary_top_is_sorted_and_bounded(self):
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 5.0, "score": 3.0, "last_at": 1},
            "harness_http": {"observations": 5.0, "score": 5.0, "last_at": 1}},
            "memory": {"harness_memory_search": {
                "observations": 5.0, "score": 4.0, "last_at": 1}}})
        top = tool_policy.summary(self.root)["top"]
        self.assertEqual([entry["score"] for entry in top], [5.0, 4.0, 3.0])
        self.assertEqual(set(top[0]), {"bucket", "tool", "observations", "score"})

    def test_reset_removes_evidence_and_is_audited(self):
        seed_store(self.root, {"search_web": {
            "harness_search": {"observations": 6.0, "score": 6.0, "last_at": 1}}})
        self.assertEqual(tool_policy.reset(self.root), {"reset": True, "removed": True,
                                                       "file": "tool-policy.json"})
        self.assertFalse(Path(self.root, "tool-policy.json").exists())
        self.assertEqual(tool_policy.summary(self.root)["buckets"], 0)
        again = tool_policy.reset(self.root)
        self.assertTrue(again["reset"])
        self.assertFalse(again["removed"])
        events = [entry["event"] for entry in read_audit(self.root, tail=20)]
        self.assertEqual(events.count("tool_policy_reset"), 2)

    def test_action_dispatch_for_operator_endpoint(self):
        self.assertEqual(tool_policy.action(self.root, "summary")["buckets"], 0)
        self.assertTrue(tool_policy.action(self.root, "health")["ok"])
        self.assertTrue(tool_policy.action(self.root, "reset")["reset"])
        with self.assertRaises(ValueError):
            tool_policy.action(self.root, "delete_everything")


# ---- settings / env toggle ------------------------------------------------
class SettingsGateTests(PolicyTestCase):
    def test_settings_override_beats_env(self):
        with settings_enabled(True), env(HELIX_TOOL_POLICY="off"):
            self.assertTrue(tool_policy.enabled())
        with settings_enabled(False), env(HELIX_TOOL_POLICY="on"):
            self.assertFalse(tool_policy.enabled())

    def test_import_fallback_uses_the_env_switch(self):
        with settings_missing():
            with env_without("HELIX_TOOL_POLICY"):
                self.assertTrue(tool_policy.enabled())
            for off in ("off", "0", "false", "no", "OFF"):
                with env(HELIX_TOOL_POLICY=off):
                    self.assertFalse(tool_policy.enabled())
            with env(HELIX_TOOL_POLICY="on"):
                self.assertTrue(tool_policy.enabled())

    def test_broken_settings_falls_back_to_env_instead_of_raising(self):
        broken = types.ModuleType("qwen_learning.settings")

        def broken_enabled(name, state_dir=None):
            raise ValueError("registry exploded")

        broken.enabled = broken_enabled
        with mock.patch.dict(sys.modules, {"qwen_learning.settings": broken}):
            with env(HELIX_TOOL_POLICY="off"):
                self.assertFalse(tool_policy.enabled())
            with env_without("HELIX_TOOL_POLICY"):
                self.assertTrue(tool_policy.enabled())
            self.assertTrue(tool_policy.summary(None)["enabled"])


# ---- workflow wiring ------------------------------------------------------
class ScriptedClient:
    model = "scripted-tool-policy-test"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if not self.responses:
            raise AssertionError("scripted client ran out of responses")
        return json.loads(json.dumps(self.responses.pop(0)))


def harness_call(name, arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "",
        "tool_calls": [{"id": "call-1", "type": "function",
                        "function": {"name": name,
                                     "arguments": json.dumps(arguments)}}]}}]}


def harness_stop():
    return {"choices": [{"finish_reason": "stop", "message": {"content": "enough"}}]}


def answer(text="plain answer"):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def factorization_job(n=77):
    return {"kind": "integer_factorization", "problem": {"n": n},
            "budget": {"max_evaluations": 100, "timeout_ms": 1000},
            "verify": "independent_prime_product"}


def math_call(job):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": "",
        "tool_calls": [{"id": "call-2", "type": "function",
                        "function": {"name": "solve_" + job["kind"],
                                     "arguments": json.dumps(job)}}]}}]}


QUANTUM_PROMPT = "Estimate the Shor cost for n=15 through the harness control tool."


class WorkflowToolPolicyTests(PolicyTestCase):
    def setUp(self):
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_seeded_evidence_produces_the_hint_and_verified_weight(self):
        seed_store(self.root, {"quantum": {"harness_quantum": {
            "observations": 5.0, "score": 6.0, "last_at": 1}}})
        client = ScriptedClient([harness_call("harness_quantum", {"sub": "cost", "n": 15}),
                                 harness_stop(),
                                 math_call(factorization_job())])
        with env(HELIX_HARNESS_TOOLS="on"):
            result = Workflow(self.root, client).run_auto(QUANTUM_PROMPT)
        system = client.calls[0][0][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("Measured preference for this request: harness_quantum", system["content"])
        self.assertIn(HARNESS_TOOL_DISCIPLINE, system["content"])
        # Existing evidence path is untouched.
        self.assertEqual(result["receipt"]["status"], "verified")
        self.assertEqual(len(result["harness_rounds"]), 1)
        self.assertEqual(result["harness_rounds"][0]["tool"], "harness_quantum")
        store = read_policy(self.root)
        entry = store["buckets"]["quantum"]["harness_quantum"]
        decay = tool_policy.DECAY
        # One "useful" round observation, then one "verified" observation once
        # the final receipt verified (bounded double-count, documented).
        self.assertAlmostEqual(entry["observations"], 5.0 * decay ** 2 + decay + 1, places=3)
        self.assertAlmostEqual(entry["score"], 6.0 * decay ** 2 + decay + 2.0, places=3)
        self.assertEqual(store["totals"]["observations"], 2)
        # self-tune is disarmed here and must record nothing.
        self.assertIsNone(result["self_tune_evidence"])

    def test_unverified_run_records_only_useful(self):
        seed_store(self.root, {"quantum": {"harness_quantum": {
            "observations": 5.0, "score": 6.0, "last_at": 1}}})
        client = ScriptedClient([harness_call("harness_quantum", {"sub": "cost", "n": 15}),
                                 harness_stop(),
                                 answer("no arm matched")])
        with env(HELIX_HARNESS_TOOLS="on"):
            result = Workflow(self.root, client).run_auto(QUANTUM_PROMPT)
        self.assertEqual(result["status"], "answered")
        entry = read_policy(self.root)["buckets"]["quantum"]["harness_quantum"]
        decay = tool_policy.DECAY
        self.assertAlmostEqual(entry["observations"], 5.0 * decay + 1, places=3)
        self.assertAlmostEqual(entry["score"], 6.0 * decay + 1.0, places=3)

    def test_error_rounds_are_observed_as_error(self):
        prompt = "What is the siqs max_a knob? use the tuning tool"
        seed_store(self.root, {"tuning": {"harness_tune_apply": {
            "observations": 4.0, "score": 2.0, "last_at": 1}}})
        client = ScriptedClient([harness_call("harness_tune_apply", {
            "name": "no.such.setting", "kind": "integer_factorization",
            "band": "bits:133-144", "value": 1}), harness_stop(),
            answer("told you")])
        with env(HELIX_HARNESS_TOOLS="on"):
            result = Workflow(self.root, client).run_auto(prompt)
        self.assertEqual(result["status"], "answered")
        self.assertIn("error", result["harness_rounds"][0]["result"])
        entry = read_policy(self.root)["buckets"]["tuning"]["harness_tune_apply"]
        decay = tool_policy.DECAY
        self.assertAlmostEqual(entry["observations"], 4.0 * decay + 1, places=3)
        self.assertAlmostEqual(entry["score"], 2.0 * decay - 0.5, places=3)

    def test_without_evidence_no_hint_is_injected(self):
        client = ScriptedClient([harness_call("harness_quantum", {"sub": "cost", "n": 15}),
                                 harness_stop(),
                                 answer("done")])
        with env(HELIX_HARNESS_TOOLS="on"):
            Workflow(self.root, client).run_auto(QUANTUM_PROMPT)
        system = client.calls[0][0][0]["content"]
        self.assertNotIn("Measured preference for this request", system)
        self.assertIn(HARNESS_TOOL_DISCIPLINE, system)
        # The measured round is still future evidence.
        self.assertTrue(read_policy(self.root)["buckets"]["quantum"]["harness_quantum"])

    def test_settings_off_keeps_the_loop_ignorant_and_the_store_untouched(self):
        payload = seed_store(self.root, {"quantum": {"harness_quantum": {
            "observations": 5.0, "score": 6.0, "last_at": 1}}})
        client = ScriptedClient([harness_call("harness_quantum", {"sub": "cost", "n": 15}),
                                 harness_stop(),
                                 answer("done")])
        with settings_enabled(False), env(HELIX_HARNESS_TOOLS="on"):
            Workflow(self.root, client).run_auto(QUANTUM_PROMPT)
        system = client.calls[0][0][0]["content"]
        self.assertNotIn("Measured preference for this request", system)
        self.assertEqual(read_policy(self.root), payload)

    def test_plain_auto_without_harness_loop_never_touches_the_policy(self):
        client = ScriptedClient([answer("hello")])
        result = Workflow(self.root, client).run_auto("just a plain question")
        self.assertEqual(result["status"], "answered")
        self.assertFalse(Path(self.root, "tool-policy.json").exists())
        self.assertEqual(client.calls[0][1]["tool_choice"], "auto")


# ---- self-tune evidence feed ---------------------------------------------
def in_band_job():
    return {"kind": "integer_factorization", "problem": {"n": (1 << 141) + 1},
            "budget": {"max_evaluations": 100, "timeout_ms": 1000},
            "verify": "independent_prime_product"}


def verified_receipt(**overrides):
    receipt = {"schema_version": 1, "status": "verified",
               "kind": "integer_factorization",
               "verification": {"passed": True, "independent": True},
               "arm": {"name": "offline_exact", "version": 1, "strategy": "ecm"},
               "candidate": {"factors": [2, 3]},
               "cost": {"verified_evaluations": 5, "verified_elapsed_ms": 1.0},
               "elapsed_ms": 1.0}
    receipt.update(overrides)
    return receipt


class SelfTuneFeedTests(PolicyTestCase):
    def setUp(self):
        super().setUp()
        self._root = tempfile.TemporaryDirectory()
        self._tune = tempfile.TemporaryDirectory()
        self.addCleanup(self._root.cleanup)
        self.addCleanup(self._tune.cleanup)
        self.root = self._root.name
        self.tune_dir = self._tune.name

    def _run(self, receipt, job=None, **kwargs):
        with mock.patch("qwen_learning.workflow.dispatch",
                        side_effect=lambda *args, **call: receipt):
            return Workflow(self.root).run_job(job or in_band_job(), **kwargs)

    def _evidence(self):
        tune = SelfTune(self.tune_dir)
        key = tune._key("integer_factorization", "bits:133-144")
        return tune.buckets.get(key, {})

    def test_verified_factorization_receipt_records_the_values_in_effect(self):
        with env(HELIX_SELF_TUNE="on", HELIX_SELF_TUNE_STATE=self.tune_dir):
            row = self._run(verified_receipt())
        self.assertEqual(row["receipt"]["status"], "verified")
        feed = row["self_tune_evidence"]
        self.assertEqual(feed["kind"], "integer_factorization")
        self.assertEqual(feed["band"], "bits:133-144")
        self.assertEqual(feed["bits"], 142)
        self.assertTrue(feed["observed"])
        self.assertEqual(feed["values"], {"siqs.max_a": 4000, "siqs.factor_base": 20000})
        self.assertEqual(feed["value_source"], "current_store")
        bucket = self._evidence()
        self.assertEqual(len(bucket["records"]), 1)
        self.assertEqual(len(bucket["evidence"]["siqs.max_a"]["4000"]), 1)
        self.assertEqual(len(bucket["evidence"]["siqs.factor_base"]["20000"]), 1)

    def test_receipt_tuned_values_are_preferred_over_inferred_ones(self):
        receipt = verified_receipt(tuned={"siqs.max_a": 3000, "siqs.factor_base": 16000})
        with env(HELIX_SELF_TUNE="on", HELIX_SELF_TUNE_STATE=self.tune_dir):
            row = self._run(receipt)
        feed = row["self_tune_evidence"]
        self.assertEqual(feed["value_source"], "receipt_tuned")
        self.assertEqual(feed["values"], {"siqs.max_a": 3000, "siqs.factor_base": 16000})
        evidence = self._evidence()["evidence"]
        self.assertEqual(len(evidence["siqs.max_a"]["3000"]), 1)
        self.assertEqual(len(evidence["siqs.factor_base"]["16000"]), 1)

    def test_unverified_receipt_is_never_observed(self):
        with env(HELIX_SELF_TUNE="on", HELIX_SELF_TUNE_STATE=self.tune_dir):
            row = self._run(verified_receipt(status="budget_exhausted",
                                             verification={"passed": False,
                                                           "independent": True}))
        self.assertEqual(row["receipt"]["status"], "budget_exhausted")
        self.assertIsNone(row["self_tune_evidence"])
        self.assertFalse(Path(self.tune_dir, "self-tune.json").exists())

    def test_disarmed_self_tune_never_observes(self):
        row = self._run(verified_receipt())
        self.assertEqual(row["receipt"]["status"], "verified")
        self.assertIsNone(row["self_tune_evidence"])
        self.assertFalse(Path(self.root, "self-tune.json").exists())

    def test_only_the_133_144_bit_factorization_band_is_fed(self):
        minimization = {"kind": "bounded_integer_minimization",
                        "problem": {"objective": "sum_squared_distance", "targets": [1, 2, 3]},
                        "domain": {"x_min": 0, "x_max": 10},
                        "budget": {"max_evaluations": 100, "timeout_ms": 1000},
                        "verify": "independent_integer_enumeration"}
        with env(HELIX_SELF_TUNE="on", HELIX_SELF_TUNE_STATE=self.tune_dir):
            small = self._run(verified_receipt(), job=factorization_job(77))
            wrong_kind = self._run(verified_receipt(kind="bounded_integer_minimization"),
                                   job=minimization)
        self.assertIsNone(small["self_tune_evidence"])
        self.assertIsNone(wrong_kind["self_tune_evidence"])
        self.assertFalse(Path(self.tune_dir, "self-tune.json").exists())

    def test_settings_switch_arms_the_feed_without_env(self):
        with settings_self_tune(True, self.tune_dir), env_without(
                "HELIX_SELF_TUNE", "HELIX_SELF_TUNE_STATE"):
            row = self._run(verified_receipt())
        self.assertTrue(row["self_tune_evidence"]["observed"])
        evidence = self._evidence()["evidence"]
        self.assertEqual(len(evidence["siqs.max_a"]["4000"]), 1)

    def test_settings_switch_off_beats_env(self):
        with settings_self_tune(False), env(
                HELIX_SELF_TUNE="on", HELIX_SELF_TUNE_STATE=self.tune_dir):
            row = self._run(verified_receipt())
        self.assertIsNone(row["self_tune_evidence"])
        self.assertFalse(Path(self.tune_dir, "self-tune.json").exists())

    def test_learning_off_or_read_only_never_observes(self):
        with env(HELIX_SELF_TUNE="on", HELIX_SELF_TUNE_STATE=self.tune_dir):
            no_learn = self._run(verified_receipt(), learn=False)
            holdout = self._run(verified_receipt(), _read_only=True)
        self.assertIsNone(no_learn["self_tune_evidence"])
        self.assertIsNone(holdout["self_tune_evidence"])
        self.assertFalse(Path(self.tune_dir, "self-tune.json").exists())


if __name__ == "__main__":
    unittest.main()
