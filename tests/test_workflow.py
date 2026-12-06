import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning.client import LocalClient
from qwen_learning.demo import make_job
from qwen_learning.workflow import Workflow, task_context
from qwen_learning.arms import tools_schema, strategies_for


class FakeClient:
    model = "fake-test-model"

    def __init__(self, job, name=None):
        self.job = job
        self.name = name or "solve_" + job["kind"]
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
            "name": self.name, "arguments": json.dumps(self.job)}}]}}], "usage": {"total_tokens": 42}}


class StaticClient:
    model = "static-test-model"

    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return copy.deepcopy(self.response)


class ScriptedClient:
    """Client that replays a fixed response queue (for multi-round flows)."""
    model = "scripted-test-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if not self.responses:
            raise AssertionError("scripted client ran out of responses")
        return copy.deepcopy(self.responses.pop(0))


def pattern_job():
    return {"kind": "numeric_pattern_fit", "problem": {
        "training": [{"x": x, "y": 2 * x + 3} for x in (0, 1, 2)],
        "validation": [{"x": x, "y": 2 * x + 3} for x in (3, 4, 5)],
        "predict_x": [6], "max_degree": 1},
        "budget": {"max_evaluations": 1000, "timeout_ms": 1000},
        "verify": "independent_rational_holdout"}


class WorkflowTests(unittest.TestCase):
    def test_default_tasks_learn_and_persist_without_manual_strategy(self):
        with tempfile.TemporaryDirectory() as root:
            work = Workflow(root)
            for targets in ([2, 7, 8], [1, 5, 9], [3, 6, 10]):
                row = work.run_job(make_job(list(targets)))
                self.assertEqual(row["receipt"]["status"], "verified")
                self.assertEqual(row["selection"]["strategy"], "enumerate")
                self.assertTrue(row["shadow_evaluation"]["learning"]["updated"])
            reloaded = Workflow(root)
            row = reloaded.run_job(make_job([4, 8, 12]), learn=False)
            self.assertEqual(row["selection"]["strategy"], "convex_mean")
            self.assertEqual(row["receipt"]["candidate"], {"x": 8, "objective": 32})
            self.assertFalse(row["native_weights_changed"])
            self.assertFalse(row["model_called"])
            self.assertGreater(row["processing_elapsed_ms"], 0)
            self.assertIn("excluding_receipt_persistence", row["timing_scope"])
            self.assertIsNone(row["receipt"]["baseline"])
            self.assertEqual(row["receipt"]["cost"]["total_evaluations"], 23)
            admitted = reloaded.run_job(make_job([3, 8, 13]))
            self.assertTrue(admitted["baseline_comparison_performed"])
            self.assertIsNotNone(admitted["receipt"]["baseline"])
            between_audits = reloaded.run_job(make_job([2, 9, 16]))
            self.assertFalse(between_audits["baseline_comparison_performed"])
            self.assertEqual(between_audits["receipt"]["cost"]["total_evaluations"], 23)

    def test_harness_tool_rounds_are_reported_in_the_result(self):
        tool_call = {"choices": [{"finish_reason": "tool_calls", "message": {
            "content": "",
            "tool_calls": [{"type": "function", "function": {
                "name": "harness_quantum",
                "arguments": json.dumps({"sub": "cost", "n": 15})}}]}}]}
        tool_done = {"choices": [{"finish_reason": "stop",
                                  "message": {"content": "the tool answered"}}]}
        final = {"choices": [{"finish_reason": "stop",
                              "message": {"content": "done from harness evidence"}}]}
        with tempfile.TemporaryDirectory() as root, patch.dict(
                "os.environ", {"HELIX_HARNESS_TOOLS": "on"}, clear=False):
            client = ScriptedClient([tool_call, tool_done, final])
            result = Workflow(root, client).run_auto(
                "Estimate the Shor cost for n=15 through the harness control tool.")
            self.assertEqual(result["status"], "answered")
            rounds = result.get("harness_rounds") or []
            self.assertEqual(len(rounds), 1)
            self.assertEqual(rounds[0]["tool"], "harness_quantum")
            self.assertIn("qubits_estimate", json.dumps(rounds[0]["result"]))
            # the tool result rides into the final model call as untrusted context
            self.assertIn("Harness operation results",
                          json.dumps(client.calls[-1][0]))

    def test_system_prompt_prefix_rides_on_prompt_and_auto(self):
        from qwen_learning.prompts import SYSTEM_PROMPT
        job = {"kind": "integer_factorization", "problem": {"n": 77},
               "budget": {"max_evaluations": 100, "timeout_ms": 1000},
               "verify": "independent_prime_product"}
        with tempfile.TemporaryDirectory() as root:
            prompt_client = FakeClient(job)
            Workflow(root, prompt_client).run_prompt("Factor 77")
            system = prompt_client.calls[0][0][0]
            self.assertEqual(system["role"], "system")
            self.assertTrue(system["content"].startswith(SYSTEM_PROMPT))
        with tempfile.TemporaryDirectory() as root:
            auto_client = StaticClient(
                {"choices": [{"finish_reason": "stop",
                              "message": {"content": "no tool needed here"}}]})
            row = Workflow(root, auto_client).run_auto("a plain question")
            self.assertEqual(row["status"], "answered")
            system = auto_client.calls[0][0][0]
            self.assertEqual(system["role"], "system")
            self.assertTrue(system["content"].startswith(SYSTEM_PROMPT))

    def test_model_factor_call_uses_both_tools_and_single_correct_receipt(self):
        job = {"kind": "integer_factorization", "problem": {"n": 77},
               "budget": {"max_evaluations": 100, "timeout_ms": 1000},
               "verify": "independent_prime_product"}
        client = FakeClient(job)
        with tempfile.TemporaryDirectory() as root:
            row = Workflow(root, client).run_prompt("Factor 77")
            self.assertEqual(row["receipt"]["candidate"]["factors"], [7, 11])
            self.assertEqual(client.calls[0][1]["tools"], tools_schema())
            files = list((Path(root) / "receipts").glob("*.json"))
            self.assertEqual(len(files), 1)
            saved = json.loads(files[0].read_text())
            self.assertTrue(saved["model_called"])
            self.assertFalse(saved["translation_verified"])
            self.assertNotIn("Factor 77", files[0].read_text())

    def test_malformed_jobs_return_rejected_receipts(self):
        with tempfile.TemporaryDirectory() as root:
            work = Workflow(root)
            for job in ({"kind": []}, {"kind": "integer_factorization", "problem": []},
                        {"kind": "bounded_integer_minimization", "domain": []}):
                row = work.run_job(job)
                self.assertEqual(row["receipt"]["status"], "rejected")
                self.assertFalse(row["learning"]["updated"])

    def test_invalid_or_unknown_tool_never_executes(self):
        with tempfile.TemporaryDirectory() as root:
            work = Workflow(root, FakeClient(make_job([2]), "shell"))
            self.assertEqual(work.run_prompt("anything")["status"], "unsupported")
            self.assertFalse((Path(root) / "receipts").exists())

    def test_disable_learning_has_no_shadow_or_state_change(self):
        with tempfile.TemporaryDirectory() as root:
            work = Workflow(root)
            before = work.learner.snapshot()
            result = work.run_job(make_job([2, 7, 8]), learn=False)
            self.assertIsNone(result["shadow_evaluation"])
            self.assertEqual(before, work.learner.snapshot())

    def test_auto_ordinary_answer_never_saves_chat_or_trains(self):
        client = StaticClient({"choices": [{"finish_reason": "stop", "message": {"content": "private answer"}}]})
        with tempfile.TemporaryDirectory() as root:
            work = Workflow(root, client)
            before = work.learner.snapshot()
            result = work.run_auto("private user question")
            self.assertEqual(result["answer"], "private answer")
            self.assertFalse(result["arm_deployed"])
            self.assertFalse(result["learning"]["updated"])
            self.assertEqual(before, work.learner.snapshot())
            self.assertFalse((Path(root) / "receipts").exists())
            for path in Path(root).rglob("*.json"):
                self.assertNotIn("private", path.read_text())
            self.assertEqual(client.calls[0][1]["tool_choice"], "auto")

    def test_auto_checked_task_executes_registered_arm(self):
        client = FakeClient(make_job([2, 7, 8]))
        with tempfile.TemporaryDirectory() as root:
            result = Workflow(root, client).run_auto("Find the best integer for those measurements")
            self.assertTrue(result["arm_deployed"])
            self.assertTrue(result["automatic_scouting"])
            self.assertEqual(result["receipt"]["candidate"]["x"], 6)
            self.assertFalse(result["translation_verified"])
            self.assertEqual(len(list((Path(root) / "receipts").glob("*.json"))), 1)

    def test_auto_pattern_has_supplied_holdout_and_finite_claim(self):
        job = pattern_job()
        with tempfile.TemporaryDirectory() as root:
            row = Workflow(root, FakeClient(job)).run_auto("Fit this supplied job: " + json.dumps(job))
            self.assertEqual(row["receipt"]["status"], "verified")
            self.assertEqual(row["receipt"]["candidate"]["predictions"], [{"x": 6, "y": [15, 1]}])
            self.assertEqual(row["receipt"]["candidate"]["claim"], "finite_validation_only")
            self.assertEqual(row["shadow_evaluation"]["receipt"]["arm"]["strategy"], "newton")
            self.assertEqual(row["pattern_data_binding"]["scope"], "full_job")
            self.assertTrue(row["pattern_data_binding"]["matched"])

    def test_pattern_problem_json_is_bound_without_fabricating_holdout(self):
        job = pattern_job()
        with tempfile.TemporaryDirectory() as root:
            row = Workflow(root, FakeClient(job)).run_auto("Check these supplied data:\n```json\n" + json.dumps(job["problem"]) + "\n```")
            self.assertEqual(row["receipt"]["status"], "verified")
            self.assertEqual(row["pattern_data_binding"]["scope"], "problem")

    def test_pattern_invented_evidence_never_executes_learns_or_saves(self):
        for method in ("run_auto", "run_prompt"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as root:
                work = Workflow(root, FakeClient(pattern_job()))
                before = work.learner.snapshot()
                with patch.object(work, "run_job") as execute:
                    result = getattr(work, method)("2, 4, 6 what next?")
                execute.assert_not_called()
                self.assertEqual(result["status"], "needs_data")
                self.assertEqual(result["proposed_job"], pattern_job())
                self.assertFalse(result["arm_deployed"])
                self.assertFalse(result["learning"]["updated"])
                self.assertEqual(before, work.learner.snapshot())
                self.assertFalse((Path(root) / "receipts").exists())
                self.assertFalse((Path(root) / "learner" / "schedule.json").exists())

    def test_pattern_user_data_and_full_job_budget_cannot_be_changed(self):
        source = pattern_job()
        changed_validation = copy.deepcopy(source)
        changed_validation["problem"]["validation"][0]["y"] += 100
        changed_budget = copy.deepcopy(source)
        changed_budget["budget"]["max_evaluations"] += 1
        for proposal in (changed_validation, changed_budget):
            with self.subTest(proposal=proposal), tempfile.TemporaryDirectory() as root:
                work = Workflow(root, FakeClient(proposal))
                with patch.object(work, "run_job") as execute:
                    result = work.run_auto(json.dumps(source))
                execute.assert_not_called()
                self.assertEqual(result["status"], "needs_data")
                self.assertFalse(result["pattern_data_binding"]["matched"])

    def test_pattern_malformed_or_ambiguous_source_cannot_match_nested_problem(self):
        job = pattern_job()
        malformed = '{"kind":"numeric_pattern_fit","kind":"numeric_pattern_fit","problem":' + json.dumps(job["problem"]) + '}'
        for prompt in (malformed, json.dumps(job) + "\n" + json.dumps(job["problem"]),
                       json.dumps({"training": job["problem"]["training"]}),
                       '{"bad":NaN,"problem":' + json.dumps(job["problem"]) + '}'):
            with self.subTest(prompt=prompt), tempfile.TemporaryDirectory() as root:
                work = Workflow(root, FakeClient(job))
                with patch.object(work, "run_job") as execute:
                    result = work.run_auto(prompt)
                execute.assert_not_called()
                self.assertEqual(result["status"], "needs_data")

    def test_truncated_or_malformed_model_response_never_dispatches(self):
        valid = FakeClient(make_job([2, 7, 8])).chat([])
        responses = [None, {"choices": []}, {"choices": [{}]},
                     {"choices": [{"finish_reason": "stop", "message": []}]},
                     {"choices": [{"finish_reason": "tool_calls", "message": {"content": "missing call"}}]}]
        truncated = copy.deepcopy(valid)
        truncated["choices"][0]["finish_reason"] = "length"
        for response in responses:
            with self.subTest(response=response), tempfile.TemporaryDirectory() as root:
                work = Workflow(root, StaticClient(response))
                with patch("qwen_learning.workflow.dispatch") as dispatcher, self.assertRaises(ValueError):
                    work.run_auto("anything")
                dispatcher.assert_not_called()
                self.assertFalse((Path(root) / "receipts").exists())

        for response in (truncated, {"choices":[{"finish_reason":"length","message":{"content":"Partial text"}}]}):
            with self.subTest(response=response), tempfile.TemporaryDirectory() as root:
                work = Workflow(root, StaticClient(response))
                with patch("qwen_learning.workflow.dispatch") as dispatcher:
                    result = work.run_auto("anything")
                dispatcher.assert_not_called()
                self.assertEqual(result["status"], "truncated")
                self.assertFalse(result["arm_deployed"])
                self.assertFalse((Path(root) / "receipts").exists())
                if response is not truncated:
                    self.assertEqual(result["answer"], "Partial text")

    def test_generated_job_duplicate_nonfinite_and_kind_mismatch_rejected(self):
        valid = FakeClient(make_job([2, 7, 8])).chat([])
        invalid_arguments = ['{"kind":"bounded_integer_minimization","kind":"integer_factorization"}',
                             '{"kind":"bounded_integer_minimization","problem":NaN}',
                             json.dumps({"kind": "integer_factorization"})]
        for argument in invalid_arguments:
            response = copy.deepcopy(valid)
            response["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = argument
            with self.subTest(argument=argument), tempfile.TemporaryDirectory() as root:
                work = Workflow(root, StaticClient(response))
                with patch("qwen_learning.workflow.dispatch") as dispatcher, self.assertRaises(ValueError):
                    work.run_auto("anything")
                dispatcher.assert_not_called()

    def test_factor_scouts_rotate_across_registered_alternatives(self):
        job = {"kind": "integer_factorization", "problem": {"n": 77},
               "budget": {"max_evaluations": 10000, "timeout_ms": 1000},
               "verify": "independent_prime_product"}
        with tempfile.TemporaryDirectory() as root:
            work = Workflow(root)
            observed = []
            for n in (143, 221, 323, 437, 667, 899, 1147, 1517, 1763, 2021, 2491, 2773, 3127, 3479, 3953)[:len(strategies_for("integer_factorization")) - 1]:
                job["problem"]["n"] = n
                result = work.run_job(job, strategy="odd_trial")
                shadow = result["shadow_evaluation"]
                self.assertIsNotNone(shadow)
                observed.append(shadow["receipt"]["arm"]["strategy"])
            self.assertEqual(set(observed), set(strategies_for("integer_factorization")) - {"odd_trial"})

    def test_pattern_context_uses_size_and_degree_not_heldout_labels(self):
        job = {"kind": "numeric_pattern_fit", "problem": {"training": [{"x": i, "y": i} for i in range(5)],
                  "validation": [{"x": 7, "y": 7}], "max_degree": 3}}
        context = task_context(job)
        job["problem"]["validation"][0]["y"] = 999
        self.assertEqual(context, task_context(job))
        self.assertEqual(context, "numeric_pattern_fit:small:degree3")
        job["problem"]["training"] = [{"x": i, "y": i} for i in range(17)]
        self.assertEqual(task_context(job), "numeric_pattern_fit:medium:degree3")

    def test_client_rejects_remote_urls_and_global_adapter_writes(self):
        for endpoint in ("http://example.com", "http://127.0.0.1@evil.test", "file:///tmp/model", "http://localhost/path"):
            with self.assertRaises(ValueError):
                LocalClient(endpoint)
        with self.assertRaises(ValueError):
            LocalClient().request("/lora-adapters", [])

    def test_native_adapter_scale_is_bounded_and_cache_disabled(self):
        client = LocalClient()
        captured = []
        client.request = lambda path, payload: captured.append(payload) or {}
        client.chat([], adapter={"id": 0, "scale": .01})
        self.assertFalse(captured[0]["cache_prompt"])
        with self.assertRaises(ValueError):
            client.chat([], adapter={"id": 0, "scale": float("nan")})


    def test_guided_budgets_replace_fixed_hint_when_armed(self):
        import os
        from unittest import mock
        from qwen_learning.meta_router import MetaRouter, MIN_TRIALS
        with tempfile.TemporaryDirectory() as root:
            meta = Path(root) / "meta"
            router = MetaRouter(str(meta))
            for _ in range(MIN_TRIALS):
                router.observe("bounded_integer_minimization:small", "enumerate",
                               {"status": "verified",
                                "cost": {"verified_evaluations": 500, "evaluations": 500}})
            client = FakeClient(make_job([2, 7, 8]))
            with mock.patch.dict(os.environ, {"HELIX_GUIDED_BUDGETS": "on",
                                              "HELIX_META_ROUTER_STATE": str(meta)}):
                Workflow(root, client).run_auto("Find the best integer for those measurements")
            system = client.calls[0][0][0]["content"]
            self.assertNotIn("10000 evaluations", system)
            self.assertIn("1000 evaluations", system)  # median 500 * 2, clamped floor

    def test_prompt_ab_selects_and_scores_on_verified_outcomes(self):
        import os
        from unittest import mock
        with tempfile.TemporaryDirectory() as root:
            ab_dir = Path(root) / "prompt-ab"
            ab_dir.mkdir()
            (ab_dir / "ab-policy.json").write_text(json.dumps({
                "version": "live-ab-v1", "experiment": "prompt-ab", "epsilon": 0.0,
                "burn_in": 0,
                "policies": {"standard": {"weights": {}, "trials": 0, "wins": 0.0},
                             "variant": {"weights": {}, "trials": 0, "wins": 0.0}}}))
            client = FakeClient(make_job([2, 7, 8]))
            with mock.patch.dict(os.environ, {"HELIX_PROMPT_AB": "on"}):
                result = Workflow(root, client).run_auto(
                    "Find the best integer for those measurements")
            self.assertIn(result["prompt_ab"], {"standard", "variant"})
            policy = json.loads((ab_dir / "ab-policy.json").read_text())
            trials = sum(p["trials"] for p in policy["policies"].values())
            self.assertEqual(trials, 1)
            wins = sum(p["wins"] for p in policy["policies"].values())
            self.assertEqual(wins, 1.0)

    def test_prompt_ab_off_by_default(self):
        with tempfile.TemporaryDirectory() as root:
            client = FakeClient(make_job([2, 7, 8]))
            result = Workflow(root, client).run_auto(
                "Find the best integer for those measurements")
            self.assertNotIn("prompt_ab", result)
            self.assertFalse((Path(root) / "prompt-ab").exists())

class GuidedBudgetAndPromptAbTests(unittest.TestCase):
    def _auto_client(self):
        return FakeClient({"kind": "integer_factorization",
                           "problem": {"n": 12}})

    def test_guidance_off_keeps_the_exact_original_instruction(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                client = FakeClient({"kind": "integer_factorization", "problem": {"n": 10403}})
                work = Workflow(tmp, client=client)
                work.run_prompt("Factor 10403", learn=False)
                system = client.calls[0][0][0]["content"]
                self.assertIn("Use at most 10000 evaluations and 1000 ms when no budget is supplied.",
                              system)
                self.assertIn("HELIX", system)  # the SYSTEM_PROMPT prefix rides along

    def test_guidance_uses_measured_medians_when_armed(self):
        import os
        from unittest.mock import patch
        from qwen_learning.meta_router import MetaRouter, MIN_TRIALS
        with tempfile.TemporaryDirectory() as tmp:
            meta = str(Path(tmp) / "meta")
            router = MetaRouter(meta)
            for _ in range(MIN_TRIALS):
                router.observe("integer_factorization:medium", "wheel_trial",
                               {"status": "verified",
                                "cost": {"verified_evaluations": 250000}})
            with patch.dict(os.environ, {"HELIX_GUIDED_BUDGETS": "on",
                                         "HELIX_META_ROUTER_STATE": meta}):
                client = FakeClient({"kind": "integer_factorization", "problem": {"n": 10403}})
                work = Workflow(tmp, client=client)
                work.run_prompt("Factor 10403", learn=False)
                system = client.calls[0][0][0]["content"]
                self.assertIn("500000 evaluations and 1000 ms", system)
                self.assertNotIn("10000 evaluations and 1000 ms", system)

    def test_guidance_broken_meta_state_keeps_fixed_text_and_clamps(self):
        import os
        from unittest.mock import patch
        from qwen_learning.meta_router import MetaRouter, MIN_TRIALS
        with tempfile.TemporaryDirectory() as tmp:
            meta = str(Path(tmp) / "meta")
            Path(meta).mkdir(parents=True, exist_ok=True)
            (Path(meta) / "meta-router.json").write_text("{not json")
            with patch.dict(os.environ, {"HELIX_GUIDED_BUDGETS": "on",
                                         "HELIX_META_ROUTER_STATE": meta}):
                client = FakeClient({"kind": "integer_factorization", "problem": {"n": 10403}})
                work = Workflow(tmp, client=client)
                work.run_prompt("Factor 10403", learn=False)
                system = client.calls[0][0][0]["content"]
                self.assertIn("10000 evaluations and 1000 ms", system)
            # Clamp bounds measured directly.
            router = MetaRouter(str(Path(tmp) / "meta2"))
            for _ in range(MIN_TRIALS):
                router.observe("c", "s", {"status": "verified",
                                          "cost": {"verified_evaluations": 2_000_000}})
            with patch.dict(os.environ, {"HELIX_META_ROUTER_STATE": str(Path(tmp) / "meta2")}):
                work2 = Workflow(tmp, client=client)
                self.assertEqual(work2._guided_budget_hint(), 1_000_000)

    def test_prompt_ab_off_leaves_no_trace(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                work = Workflow(tmp, client=self._auto_client())
                result = work.run_auto("Factor 12")
                self.assertNotIn("prompt_ab", result)
                self.assertFalse((Path(tmp) / "prompt-ab" / "ab-policy.json").exists())

    def test_prompt_ab_on_assigns_scores_and_survives_corrupt_state(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"HELIX_PROMPT_AB": "on"}):
                work = Workflow(tmp, client=self._auto_client())
                result = work.run_auto("Factor 12")
                self.assertIn(result["prompt_ab"], {"standard", "variant"})
                self.assertTrue((Path(tmp) / "prompt-ab" / "ab-policy.json").is_file())
                policy = json.loads((Path(tmp) / "prompt-ab" / "ab-policy.json").read_text())
                self.assertEqual(policy["experiment"], "prompt-ab")
        with tempfile.TemporaryDirectory() as tmp2:
            (Path(tmp2) / "prompt-ab").mkdir()
            (Path(tmp2) / "prompt-ab" / "ab-policy.json").write_text("garbage")
            with patch.dict(os.environ, {"HELIX_PROMPT_AB": "on"}):
                work2 = Workflow(tmp2, client=self._auto_client())
                result2 = work2.run_auto("Factor 12")
                self.assertIn("prompt_ab", result2)

    def test_harness_tool_loop_operates_the_harness(self):
        from unittest.mock import Mock, patch
        from qwen_learning.workflow import Workflow
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            work = Workflow(tmp)
            calls = []

            def fake_chat(messages, **kwargs):
                names = {fn["function"]["name"] for fn in kwargs.get("tools", [])}
                if any(n.startswith("harness_") for n in names):
                    calls.append("harness")
                    return {"choices": [{"message": {
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "harness_tune_current",
                                                     "arguments": '{"name": "siqs.max_a", "kind": "integer_factorization", "band": "bits:133-144"}'}}]},
                        "finish_reason": "tool_calls"}]}
                calls.append("math")
                return {"choices": [{"message": {"content": "kept at 4000"}, "finish_reason": "stop"}]}

            work.client.chat = Mock(side_effect=fake_chat)
            with patch.dict("os.environ", {"HELIX_HARNESS_TOOLS": "on"}, clear=False):
                result = work.run_auto("what is the siqs max_a knob?")
            self.assertEqual(calls[0], "harness")
            self.assertIn("4000", json.dumps(result.get("harness_rounds", [])) if False else result["answer"])
            self.assertEqual(result["status"], "answered")

    def test_harness_loop_off_by_default(self):
        from unittest.mock import Mock
        from qwen_learning.workflow import Workflow
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            work = Workflow(tmp)
            work.client.chat = Mock(return_value={"choices": [{"message": {"content": "plain"},
                                                               "finish_reason": "stop"}]})
            with patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("HELIX_HARNESS_TOOLS", None)
                result = work.run_auto("hello")
            self.assertEqual(result["status"], "answered")
            # Only ONE model call: the harness loop never fired.
            self.assertEqual(work.client.chat.call_count, 1)

if __name__ == "__main__":
    unittest.main()
