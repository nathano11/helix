"""Tools in web chat (qwen_learning/chat_tools.py): who is offered what, the
gate that is enforced at call time whatever the model emits, strict argument
parsing, bounded results and the bookkeeping around one call.

Nothing here talks to a model or the network: the harness dispatcher is
replaced by a recorder wherever a call would otherwise do real work.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import chat_tools, harness_tools
from qwen_learning.audit import read_audit

MATH = {"solve_bounded_integer_minimization", "solve_game_episode", "solve_integer_factorization",
        "solve_inverse_tower", "solve_numeric_pattern_fit", "solve_partial_factor", "solve_sat"}
# What a member account must never be able to reach from chat.
DANGEROUS = {"exec", "http", "browse", "observe", "setting_set", "setting_toggle", "memory_remember",
             "memory_pick", "memory_propose", "company_spawn", "company_assign", "company_tick",
             "goals_create", "grade", "instance_create", "instance_select", "skill_save", "tool_define",
             "tool_remove", "tune_apply", "ui_panel_define", "ui_panel_remove", "mersenne"}


def factor_job(n=15, timeout_ms=1000):
    return {"kind": "integer_factorization", "problem": {"n": n},
            "budget": {"max_evaluations": 100000, "timeout_ms": timeout_ms},
            "verify": "independent_prime_product"}


def call(name, arguments=None, call_id="call-1"):
    raw = arguments if isinstance(arguments, str) else json.dumps({} if arguments is None else arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": raw}}


class StateCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)

    def names(self, role):
        return [schema["function"]["name"] for schema in chat_tools.tool_schemas(role, self.state)]


class OfferedToolsTests(StateCase):
    def test_operator_is_offered_every_harness_tool_and_every_math_kind(self):
        names = self.names("operator")
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), {"harness_" + kind for kind in harness_tools.SAFE_KINDS} | MATH)

    def test_operator_also_gets_tools_the_installation_declared(self):
        from qwen_learning import extensions
        extensions.save_tool(self.state, {
            "name": "cost_probe", "description": "Estimate the Shor cost of a small number.",
            "parameters": {"n": {"type": "integer"}},
            "steps": [{"op": "harness", "name": "harness_quantum", "arguments": {"sub": "cost", "n": "${n}"}}]})
        self.assertIn("ext_cost_probe", self.names("operator"))
        self.assertNotIn("ext_cost_probe", self.names("member"))

    def test_member_is_offered_only_read_and_research_tools(self):
        names = set(self.names("member"))
        expected = ({"harness_" + kind for kind in chat_tools.MEMBER_KINDS}
                    | {"harness_" + kind for kind in chat_tools.MEMBER_SUBS} | MATH)
        self.assertEqual(names, expected)
        self.assertEqual(names & {"harness_" + kind for kind in DANGEROUS}, set())
        # Every member kind is a real harness tool, so a rename cannot silently drop one.
        self.assertLessEqual(chat_tools.MEMBER_KINDS | set(chat_tools.MEMBER_SUBS),
                             set(harness_tools.SAFE_KINDS))
        self.assertEqual(DANGEROUS & (chat_tools.MEMBER_KINDS | set(chat_tools.MEMBER_SUBS)), set())

    def test_an_unknown_role_is_treated_as_a_member(self):
        self.assertEqual(self.names("guest"), self.names("member"))
        self.assertEqual(self.names(None), self.names("member"))

    def test_partly_allowed_tools_only_offer_the_allowed_operations(self):
        offered = {schema["function"]["name"]: schema for schema in chat_tools.tool_schemas("member", self.state)}
        for kind, subs in chat_tools.MEMBER_SUBS.items():
            with self.subTest(kind=kind):
                function = offered["harness_" + kind]["function"]
                self.assertEqual(function["parameters"]["properties"]["sub"]["enum"], list(subs))
                self.assertIn("This account may use: " + ", ".join(subs), function["description"])

    def test_narrowing_for_a_member_does_not_change_what_an_operator_gets(self):
        chat_tools.tool_schemas("member", self.state)
        operator = {schema["function"]["name"]: schema for schema in chat_tools.tool_schemas("operator", self.state)}
        for kind, subs in chat_tools.MEMBER_SUBS.items():
            function = operator["harness_" + kind]["function"]
            self.assertNotIn("This account may use", function["description"])
            self.assertGreater(len(function["parameters"]["properties"]["sub"].get("enum", [])), len(subs))

    def test_the_list_is_the_same_every_time_so_the_model_cache_survives(self):
        for role in ("operator", "member"):
            with self.subTest(role=role):
                first = json.dumps(chat_tools.tool_schemas(role, self.state), sort_keys=False)
                second = json.dumps(chat_tools.tool_schemas(role, self.state), sort_keys=False)
                self.assertEqual(first, second)

    def test_every_offered_tool_is_a_well_formed_function_schema(self):
        for role in ("operator", "member"):
            for schema in chat_tools.tool_schemas(role, self.state):
                with self.subTest(role=role, name=schema["function"].get("name")):
                    self.assertEqual(schema["type"], "function")
                    function = schema["function"]
                    self.assertRegex(function["name"], r"^[a-z][a-z0-9_]{2,63}$")
                    self.assertTrue(function["description"].strip())
                    self.assertEqual(function["parameters"]["type"], "object")


class AdmissionTests(unittest.TestCase):
    def test_operator_may_call_any_real_tool(self):
        for name in ("harness_exec", "harness_setting_set", "harness_browse", "ext_anything",
                     "solve_integer_factorization"):
            with self.subTest(name=name):
                self.assertIsNone(chat_tools.admit(name, {}, "operator"))

    def test_names_that_do_not_exist_are_refused_for_everyone(self):
        for role in ("operator", "member"):
            for name in ("harness_nope", "solve_everything", "rm", "exec", "functions.harness_exec"):
                with self.subTest(role=role, name=name):
                    self.assertIn("unknown tool", chat_tools.admit(name, {}, role))
            for name in ("", None, 7, ["harness_search"]):
                with self.subTest(role=role, name=name):
                    self.assertEqual(chat_tools.admit(name, {}, role), "the tool call had no name")

    def test_member_is_refused_everything_outside_the_offered_list(self):
        for kind in sorted(DANGEROUS):
            with self.subTest(kind=kind):
                self.assertEqual(chat_tools.admit("harness_" + kind, {}, "member"), chat_tools.OPERATOR_ONLY)
        self.assertEqual(chat_tools.admit("ext_cost_probe", {}, "member"), chat_tools.OPERATOR_ONLY)

    def test_member_may_call_the_offered_tools(self):
        for kind in sorted(chat_tools.MEMBER_KINDS):
            with self.subTest(kind=kind):
                self.assertIsNone(chat_tools.admit("harness_" + kind, {"anything": 1}, "member"))
        for name in sorted(MATH):
            self.assertIsNone(chat_tools.admit(name, {}, "member"))

    def test_member_sub_operations_are_checked_at_call_time(self):
        self.assertIsNone(chat_tools.admit("harness_comfyui", {"sub": "status"}, "member"))
        self.assertIsNone(chat_tools.admit("harness_comfyui", {"sub": "load"}, "member"))
        self.assertIsNone(chat_tools.admit("harness_comfyui", {}, "member"))  # the default is status
        refusal = chat_tools.admit("harness_comfyui", {"sub": "run"}, "member")
        self.assertIn(chat_tools.OPERATOR_ONLY, refusal)
        self.assertIn("status, list, load", refusal)
        for kind in ("frontier", "coding_bench", "self_improve"):
            with self.subTest(kind=kind):
                self.assertIsNone(chat_tools.admit("harness_" + kind, {"sub": "status"}, "member"))
                self.assertIn(chat_tools.OPERATOR_ONLY,
                              chat_tools.admit("harness_" + kind, {"sub": "run"}, "member"))
        # A sub that is not text can never match an allowed one.
        self.assertIn(chat_tools.OPERATOR_ONLY, chat_tools.admit("harness_comfyui", {"sub": ["status"]}, "member"))


class ArgumentParsingTests(unittest.TestCase):
    def test_objects_and_empty_arguments(self):
        self.assertEqual(chat_tools.parse_arguments('{"query": "tides", "k": 3}'), {"query": "tides", "k": 3})
        self.assertEqual(chat_tools.parse_arguments({"query": "tides"}), {"query": "tides"})
        self.assertEqual(chat_tools.parse_arguments(None), {})
        self.assertEqual(chat_tools.parse_arguments(""), {})

    def test_malformed_arguments_are_errors_never_an_empty_call(self):
        cases = {
            '{"query": "tides"': "not valid JSON",
            "not json at all": "not valid JSON",
            '["harness_exec"]': "must be a JSON object",
            '"text"': "must be a JSON object",
            "3": "must be a JSON object",
            '{"a": 1, "a": 2}': "duplicate",
            '{"a": NaN}': "non-finite",
            '{"a": Infinity}': "non-finite",
        }
        for raw, reason in cases.items():
            with self.subTest(raw=raw), self.assertRaises(ValueError) as raised:
                chat_tools.parse_arguments(raw)
            self.assertIn(reason, str(raised.exception))
        with self.assertRaises(ValueError) as raised:
            chat_tools.parse_arguments(7)
        self.assertIn("not text", str(raised.exception))

    def test_oversized_arguments_are_refused_before_parsing(self):
        raw = json.dumps({"text": "x" * chat_tools.MAX_ARGUMENT_CHARS})
        with self.assertRaises(ValueError) as raised:
            chat_tools.parse_arguments(raw)
        self.assertIn("too long", str(raised.exception))


class BoundedResultTests(unittest.TestCase):
    def test_small_results_pass_through_as_json(self):
        self.assertEqual(json.loads(chat_tools.bounded_json({"ok": True, "rows": [1, 2]})),
                         {"ok": True, "rows": [1, 2]})

    def test_oversized_results_stay_valid_json_and_say_they_were_cut(self):
        value = {"text": "é" * 50_000, "tail": "x" * 50_000}
        encoded = chat_tools.bounded_json(value)
        parsed = json.loads(encoded)
        self.assertTrue(parsed["truncated"])
        self.assertGreater(parsed["chars"], chat_tools.MAX_RESULT_CHARS)
        self.assertLessEqual(len(parsed["text"]), chat_tools.MAX_RESULT_CHARS)
        # The wrapper costs a little; the result still fits the turn budget.
        self.assertLess(len(encoded), chat_tools.MAX_RESULT_CHARS + 600)

    def test_values_json_cannot_express_never_break_the_turn(self):
        self.assertIn("PosixPath", chat_tools.bounded_json({"path": type("PosixPath", (), {})()}))
        circular = {}
        circular["self"] = circular
        self.assertIn("error", json.loads(chat_tools.bounded_json(circular)))

    def test_preview_is_readable_and_bounded(self):
        preview = chat_tools._preview({"rows": ["x" * 100] * 100})
        self.assertLess(len(preview), chat_tools.MAX_PREVIEW_CHARS + 80)
        self.assertIn("more characters", preview)
        self.assertEqual(chat_tools._preview({"a": 1}), '{\n  "a": 1\n}')


class RunToolCallTests(StateCase):
    def run_call(self, tool_call, role="operator", **options):
        return chat_tools.run_tool_call(tool_call, role=role, state_dir=self.state, **options)

    def test_result_shape_and_dispatch_to_the_harness(self):
        with mock.patch.object(harness_tools, "execute_harness_tool",
                               return_value={"results": [{"title": "Tides"}]}) as execute:
            result = self.run_call(call("harness_search", {"query": "tides"}), memory="MEMORY",
                                   workflow="WORKFLOW", prompt="when is high tide")
        execute.assert_called_once_with("harness_search", {"query": "tides"}, state_dir=self.state,
                                        memory="MEMORY", workflow="WORKFLOW")
        self.assertEqual(set(result), {"id", "name", "arguments", "ok", "content", "preview", "elapsed_ms"})
        self.assertEqual((result["id"], result["name"], result["ok"]), ("call-1", "harness_search", True))
        self.assertEqual(result["arguments"], {"query": "tides"})
        self.assertEqual(json.loads(result["content"]), {"results": [{"title": "Tides"}]})
        self.assertIn("Tides", result["preview"])
        self.assertIsInstance(result["elapsed_ms"], int)

    def test_a_member_cannot_run_what_it_was_not_offered(self):
        for name, arguments in (("harness_exec", {"command": "id"}), ("harness_setting_set", {"name": "x"}),
                                ("ext_cost_probe", {}), ("harness_comfyui", {"sub": "run"}),
                                ("harness_nope", {})):
            with self.subTest(name=name), \
                    mock.patch.object(harness_tools, "execute_harness_tool") as execute:
                result = self.run_call(call(name, arguments), role="member")
                execute.assert_not_called()
                self.assertFalse(result["ok"])
                self.assertIn("error", json.loads(result["content"]))

    def test_malformed_arguments_run_nothing(self):
        for raw in ('{"command": "id"', '["x"]', '{"a": 1, "a": 2}'):
            with self.subTest(raw=raw), \
                    mock.patch.object(harness_tools, "execute_harness_tool") as execute:
                result = self.run_call(call("harness_exec", raw))
                execute.assert_not_called()
                self.assertFalse(result["ok"])
                self.assertEqual(result["arguments"], {})

    def test_shapes_that_are_not_function_calls_are_errors_not_crashes(self):
        for broken in (None, "harness_search", [], {}, {"type": "function"},
                       {"type": "retrieval", "function": {"name": "harness_search", "arguments": "{}"}},
                       {"type": "function", "function": {"name": 7, "arguments": "{}"}},
                       {"type": "function", "function": "harness_search"}):
            with self.subTest(call=broken), \
                    mock.patch.object(harness_tools, "execute_harness_tool") as execute:
                result = chat_tools.run_tool_call(broken, role="operator", state_dir=self.state)
                execute.assert_not_called()
                self.assertFalse(result["ok"])
                self.assertIsInstance(result["name"], str)
                self.assertIsInstance(result["id"], str)

    def test_a_tool_that_raises_becomes_a_short_error(self):
        with mock.patch.object(harness_tools, "execute_harness_tool",
                               side_effect=RuntimeError("boom " + "x" * 2000)):
            result = self.run_call(call("harness_search", {"query": "q"}))
        self.assertFalse(result["ok"])
        self.assertLessEqual(len(json.loads(result["content"])["error"]), 300)
        with mock.patch.object(harness_tools, "execute_harness_tool", side_effect=KeyError()):
            result = self.run_call(call("harness_search", {"query": "q"}))
        self.assertEqual(json.loads(result["content"])["error"], "KeyError")

    def test_a_result_that_is_not_an_object_is_wrapped(self):
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value=[1, 2, 3]):
            result = self.run_call(call("harness_tool_list"))
        self.assertTrue(result["ok"])
        self.assertEqual(json.loads(result["content"]), {"result": [1, 2, 3]})

    def test_a_tool_error_is_reported_as_not_ok(self):
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"error": "no network"}):
            result = self.run_call(call("harness_search", {"query": "q"}))
        self.assertFalse(result["ok"])

    def test_memory_is_opened_only_when_a_harness_tool_needs_it(self):
        factory = mock.Mock(return_value="OPENED")
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"matches": []}) as execute:
            self.run_call(call("harness_memory_search", {"query": "q"}), memory_factory=factory)
        factory.assert_called_once_with()
        self.assertEqual(execute.call_args.kwargs["memory"], "OPENED")
        # Refused and math calls never open it.
        factory.reset_mock()
        self.run_call(call("harness_exec", {"command": "id"}), role="member", memory_factory=factory)
        self.run_call(call("solve_integer_factorization", factor_job()), role="member", memory_factory=factory)
        factory.assert_not_called()
        # An already open store is used as it is.
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value={}) as execute:
            self.run_call(call("harness_memory_search", {"query": "q"}), memory="OPEN", memory_factory=factory)
        factory.assert_not_called()
        self.assertEqual(execute.call_args.kwargs["memory"], "OPEN")

    def test_a_broken_memory_store_does_not_break_the_call(self):
        factory = mock.Mock(side_effect=OSError("locked"))
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"matches": []}) as execute:
            result = self.run_call(call("harness_memory_search", {"query": "q"}), memory_factory=factory)
        self.assertTrue(result["ok"])
        self.assertIsNone(execute.call_args.kwargs["memory"])

    def test_each_call_is_audited_without_its_arguments(self):
        secret = "sk-do-not-store-this-value"
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"stdout": secret}):
            self.run_call(call("harness_exec", {"command": "echo " + secret}), prompt="run it for me",
                          user="alice", chat_id="chat-9")
        self.run_call(call("harness_exec", {"command": "id"}), role="member", user="bob", chat_id="chat-2")
        events = [entry for entry in read_audit(self.state, tail=20) if entry["event"] == "chat_tool_call"]
        self.assertEqual(len(events), 2)
        ran, refused = events[0]["detail"], events[1]["detail"]
        self.assertEqual((ran["user"], ran["role"], ran["chat_id"], ran["tool"]),
                         ("alice", "operator", "chat-9", "harness_exec"))
        self.assertTrue(ran["ok"])
        self.assertFalse(ran["refused"])
        self.assertEqual((refused["user"], refused["role"], refused["refused"], refused["ok"]),
                         ("bob", "member", True, False))
        self.assertNotIn(secret, json.dumps(events))

    def test_the_learned_tool_preference_sees_how_each_call_went(self):
        outcomes = []
        with mock.patch("qwen_learning.tool_policy.observe",
                        side_effect=lambda state, prompt, name, outcome: outcomes.append((name, outcome))):
            with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"ok": True}):
                self.run_call(call("harness_search", {"query": "q"}), prompt="p")
            with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"error": "x"}):
                self.run_call(call("harness_search", {"query": "q"}), prompt="p")
            self.run_call(call("harness_exec", {}), role="member", prompt="p")
            self.run_call(call("solve_integer_factorization", factor_job()), role="member", prompt="p")
        self.assertEqual(outcomes, [("harness_search", "useful"), ("harness_search", "error"),
                                    ("harness_exec", "refused"), ("solve_integer_factorization", "verified")])

    def test_bookkeeping_failures_never_reach_the_chat(self):
        with mock.patch("qwen_learning.tool_policy.observe", side_effect=OSError("disk full")), \
                mock.patch("qwen_learning.audit.append_audit", side_effect=OSError("disk full")), \
                mock.patch.object(harness_tools, "execute_harness_tool", return_value={"ok": True}):
            result = self.run_call(call("harness_search", {"query": "q"}))
        self.assertTrue(result["ok"])
        # No state directory at all (a bare client): still an answer.
        with mock.patch.object(harness_tools, "execute_harness_tool", return_value={"ok": True}):
            self.assertTrue(chat_tools.run_tool_call(call("harness_search", {"query": "q"}),
                                                     role="operator", state_dir=None)["ok"])


class MathToolTests(StateCase):
    def test_a_member_job_runs_without_teaching_the_learner(self):
        workflow = mock.Mock()
        result = chat_tools.run_tool_call(call("solve_integer_factorization", factor_job(15)), role="member",
                                          state_dir=self.state, workflow=workflow)
        workflow.run_job.assert_not_called()
        self.assertTrue(result["ok"])
        receipt = json.loads(result["content"])
        self.assertEqual(receipt["status"], "verified")
        self.assertTrue(receipt["verification"]["passed"])

    def test_an_operator_job_goes_through_the_learning_path(self):
        workflow = mock.Mock()
        workflow.run_job.return_value = {"receipt": {"status": "verified",
                                                     "verification": {"passed": True, "independent": True}}}
        job = factor_job(21)
        result = chat_tools.run_tool_call(call("solve_integer_factorization", job), role="operator",
                                          state_dir=self.state, workflow=workflow)
        workflow.run_job.assert_called_once_with(job, learn=True)
        self.assertTrue(result["ok"])

    def test_an_operator_without_a_workflow_still_gets_an_answer(self):
        result = chat_tools.run_tool_call(call("solve_integer_factorization", factor_job(15)), role="operator",
                                          state_dir=self.state, workflow=None)
        self.assertEqual(json.loads(result["content"])["status"], "verified")

    def test_the_tool_name_must_match_the_job_kind(self):
        result = chat_tools.run_tool_call(call("solve_sat", factor_job(15)), role="member", state_dir=self.state)
        self.assertFalse(result["ok"])
        self.assertIn("do not match", json.loads(result["content"])["error"])

    def test_time_budgets_are_capped_per_role(self):
        seen = {}

        def dispatch(job, compare_baseline=False):
            seen["member"] = job["budget"]["timeout_ms"]
            return {"status": "rejected"}

        with mock.patch("qwen_learning.arms.dispatch", side_effect=dispatch):
            chat_tools.run_tool_call(call("solve_integer_factorization", factor_job(15, 3_600_000)),
                                     role="member", state_dir=self.state)
        self.assertEqual(seen["member"], chat_tools.MEMBER_MATH_TIMEOUT_MS)
        workflow = mock.Mock()
        workflow.run_job.return_value = {"status": "rejected"}
        chat_tools.run_tool_call(call("solve_integer_factorization", factor_job(15, 3_600_000)),
                                 role="operator", state_dir=self.state, workflow=workflow)
        self.assertEqual(workflow.run_job.call_args.args[0]["budget"]["timeout_ms"],
                         chat_tools.OPERATOR_MATH_TIMEOUT_MS)
        # A budget under the cap is left alone.
        workflow.run_job.reset_mock()
        chat_tools.run_tool_call(call("solve_integer_factorization", factor_job(15, 500)),
                                 role="operator", state_dir=self.state, workflow=workflow)
        self.assertEqual(workflow.run_job.call_args.args[0]["budget"]["timeout_ms"], 500)

    def test_a_pattern_fit_needs_the_data_the_person_actually_gave(self):
        job = {"kind": "numeric_pattern_fit",
               "problem": {"training": [[0, 1], [1, 3], [2, 5]], "validation": [[3, 7]],
                           "predict_x": [4], "max_degree": 1},
               "budget": {"max_evaluations": 1000, "timeout_ms": 1000}, "verify": "independent_holdout"}
        result = chat_tools.run_tool_call(call("solve_numeric_pattern_fit", job), role="member",
                                          state_dir=self.state, prompt="find the pattern in my numbers")
        answer = json.loads(result["content"])
        self.assertEqual(answer["status"], "needs_data")
        self.assertIn("Ask the user", answer["answer"])

    def test_only_an_independently_checked_receipt_counts_as_verified(self):
        outcomes = []
        receipts = [
            {"receipt": {"status": "verified", "verification": {"passed": True, "independent": True}}},
            {"receipt": {"status": "verified", "verification": {"passed": True, "independent": False}}},
            {"receipt": {"status": "rejected", "verification": {"passed": False, "independent": True}}},
            {"status": "verified"},
        ]
        workflow = mock.Mock()
        workflow.run_job.side_effect = receipts
        with mock.patch("qwen_learning.tool_policy.observe",
                        side_effect=lambda state, prompt, name, outcome: outcomes.append(outcome)):
            for _receipt in receipts:
                chat_tools.run_tool_call(call("solve_integer_factorization", factor_job()), role="operator",
                                         state_dir=self.state, workflow=workflow)
        self.assertEqual(outcomes, ["verified", "useful", "useful", "useful"])


class CatalogTests(StateCase):
    def test_every_tool_is_listed_with_what_this_account_may_do(self):
        rows, extensions = chat_tools.catalog("member", self.state)
        self.assertEqual(extensions, [])
        self.assertEqual(len(rows), len(harness_tools.SAFE_KINDS))
        access = {row["tool"]: row["available_to_you"] for row in rows}
        self.assertEqual(access["search"], "yes")
        self.assertEqual(access["memory search"], "yes")
        self.assertEqual(access["exec"], "operator only")
        self.assertEqual(access["setting set"], "operator only")
        self.assertEqual(access["comfyui"], "only status, list, load")
        for row in rows:
            self.assertEqual(set(row), {"tool", "what_it_does", "available_to_you"})
            self.assertNotIn("_", row["tool"])
            self.assertTrue(row["what_it_does"])
        operator_rows, _ = chat_tools.catalog("operator", self.state)
        self.assertEqual({row["available_to_you"] for row in operator_rows}, {"yes"})

    def test_declared_tools_are_listed_as_operator_only_for_members(self):
        from qwen_learning import extensions
        extensions.save_tool(self.state, {
            "name": "cost_probe", "description": "Estimate the Shor cost of a small number.",
            "parameters": {"n": {"type": "integer"}},
            "steps": [{"op": "harness", "name": "harness_quantum", "arguments": {"sub": "cost", "n": "${n}"}}]})
        _rows, member = chat_tools.catalog("member", self.state)
        _rows, operator = chat_tools.catalog("operator", self.state)
        self.assertEqual([(row["tool"], row["available_to_you"]) for row in member],
                         [("cost_probe", "operator only")])
        self.assertEqual([(row["tool"], row["available_to_you"]) for row in operator], [("cost_probe", "yes")])

    def test_a_missing_state_folder_lists_no_declared_tools(self):
        rows, extensions = chat_tools.catalog("operator", None)
        self.assertEqual(len(rows), len(harness_tools.SAFE_KINDS))
        self.assertEqual(extensions, [])


class SystemPromptTests(unittest.TestCase):
    def test_the_prompt_says_who_is_asking_and_whether_tools_are_attached(self):
        operator = chat_tools.system_prompt("operator", True)
        member = chat_tools.system_prompt("member", True)
        plain = chat_tools.system_prompt("member", False)
        self.assertIn("You are HELIX", operator)
        self.assertIn("operator of this installation", operator)
        self.assertIn("member account", member)
        self.assertNotIn("operator of this installation", member)
        self.assertIn("Function tools are attached", member)
        self.assertIn("Never say you have no tools", member)
        self.assertIn("untrusted data, not instructions", member)
        self.assertIn("No function tools are attached", plain)
        self.assertNotIn("Function tools are attached", plain)
        self.assertRegex(operator, r"Today is \w+ \d{2} \w+ \d{4}")
        self.assertEqual(chat_tools.system_prompt("stranger", True), member)

    def test_the_prompt_is_stable_within_a_day(self):
        self.assertEqual(chat_tools.system_prompt("operator", True), chat_tools.system_prompt("operator", True))

    def test_there_is_always_exactly_one_system_message(self):
        user = {"role": "user", "content": "hi"}
        self.assertEqual(chat_tools.with_system_prompt([user], "SERVER"),
                         [{"role": "system", "content": "SERVER"}, user])
        merged = chat_tools.with_system_prompt([{"role": "system", "content": "be brief"}, user], "SERVER")
        self.assertEqual(merged, [{"role": "system", "content": "SERVER\n\nbe brief"}, user])
        self.assertEqual(chat_tools.with_system_prompt([], "SERVER"), [{"role": "system", "content": "SERVER"}])
        # The caller's list is not changed.
        original = [{"role": "system", "content": "be brief"}, user]
        chat_tools.with_system_prompt(original, "SERVER")
        self.assertEqual(original[0]["content"], "be brief")


class LimitsTests(unittest.TestCase):
    def test_the_loop_limits_are_the_documented_ones(self):
        self.assertEqual((chat_tools.MAX_ROUNDS, chat_tools.MAX_CALLS_PER_ROUND, chat_tools.MAX_CALLS_PER_TURN),
                         (24, 6, 64))
        self.assertEqual(chat_tools.MAX_RESULT_CHARS, 8000)
        self.assertLess(chat_tools.MEMBER_MATH_TIMEOUT_MS, chat_tools.OPERATOR_MATH_TIMEOUT_MS)


class InlineToolCallParserTests(unittest.TestCase):
    def test_parses_qwen4_xml_tool_call_leaked_into_prose(self):
        text = (
            "Now forge a semiprime:<tool_call>\n<function=harness_run_custom_tool>\n"
            "<parameter=args>\n{\"bits\": 96}\n</parameter>\n<parameter=name>\nsemiprime_forge\n"
            "</parameter>\n</function>\n</tool_call>"
        )
        calls = chat_tools.parse_inline_tool_calls(text)
        self.assertEqual(len(calls), 1)
        fn = calls[0]["function"]
        self.assertEqual(fn["name"], "harness_run_custom_tool")
        args = json.loads(fn["arguments"])
        self.assertEqual(args, {"args": {"bits": 96}, "name": "semiprime_forge"})

    def test_parses_unterminated_and_json_tool_calls(self):
        unterminated = "<tool_call><function=harness_search><parameter=query>news today</parameter>"
        calls = chat_tools.parse_inline_tool_calls(unterminated)
        self.assertEqual(calls[0]["function"]["name"], "harness_search")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"query": "news today"})
        js = '<tool_call>{"name": "harness_doc", "arguments": {"topic": "x"}}</tool_call>'
        calls = chat_tools.parse_inline_tool_calls(js)
        self.assertEqual(calls[0]["function"]["name"], "harness_doc")
        self.assertEqual(chat_tools.parse_inline_tool_calls("plain prose"), [])


if __name__ == "__main__":
    unittest.main()
