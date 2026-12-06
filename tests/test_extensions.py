"""Agent self-extension registry: bounded, audited, declarative - and honest."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_learning import audit, extensions, harness_tools


def quantum_tool(**overrides):
    tool = {"name": "quantum_cost",
            "description": "Estimate the Shor cost for a small number.",
            "parameters": {"n": {"type": "integer",
                                 "description": "the number to estimate"}},
            "steps": [{"op": "harness", "name": "harness_quantum",
                       "arguments": {"sub": "cost", "n": "${n}"}}]}
    tool.update(overrides)
    return tool


def skill(name="factor_first", **overrides):
    value = {"name": name, "when": "when factoring",
             "body": "try trial division first"}
    value.update(overrides)
    return value


def panel(panel_id="ops", **overrides):
    value = {"id": panel_id, "title": "Ops", "refresh_seconds": 30,
             "items": [{"label": "Tools", "endpoint": "/api/status",
                        "path": "state_dir"}]}
    value.update(overrides)
    return value


class ScriptedClient:
    """A client that replays a fixed response queue (for multi-round flows)."""
    model = "scripted-test-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if not self.responses:
            raise AssertionError("scripted client ran out of responses")
        return copy.deepcopy(self.responses.pop(0))


class RegistryRoundTripTests(unittest.TestCase):
    def test_missing_state_reads_empty_and_never_creates(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(extensions.tools(root), [])
            self.assertEqual(extensions.skills(root), [])
            self.assertIsNone(extensions.skill(root, "factor_first"))
            self.assertEqual(extensions.ui_panels(root), [])
            self.assertEqual(extensions.summary(root), {
                "tools": 0, "skills": 0, "ui_panels": 0,
                "tool_names": [], "skill_names": [], "panel_ids": []})
            health = extensions.health(root)
            self.assertTrue(health["ok"])
            self.assertEqual({entry["status"] for entry in health["files"].values()},
                             {"missing"})
            # reads are read-only: nothing was created under the state dir
            self.assertFalse((Path(root) / "extensions").exists())

    def test_reads_never_raise_on_hostile_state_dirs(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(extensions.tools(None), [])
            self.assertEqual(extensions.skills(123), [])
            self.assertEqual(extensions.ui_panels(object()), [])
            self.assertEqual(extensions.summary(None), {
                "tools": 0, "skills": 0, "ui_panels": 0,
                "tool_names": [], "skill_names": [], "panel_ids": []})
            self.assertIsNone(extensions.skill(root, 123))
            self.assertFalse(extensions.health(None)["ok"])
            self.assertEqual(
                extensions.health(None)["files"]["tools"]["reason"],
                "invalid state directory")
            self.assertEqual(extensions.tools(str(root) + "\x00bad"), [])
            self.assertIn("error", extensions.execute_tool(None, "x", {}))
            self.assertIn("error", extensions.execute_tool(root, 123, {}))
            self.assertIn("error", extensions.execute_tool(root, "unknown", {}))

    def test_tool_round_trip_is_atomic_and_upserts(self):
        with tempfile.TemporaryDirectory() as root:
            saved = extensions.save_tool(root, quantum_tool())
            self.assertTrue(saved["saved"])
            self.assertTrue(saved["created"])
            self.assertEqual(saved["exposed_as"], "ext_quantum_cost")
            self.assertEqual(extensions.tools(root), [quantum_tool()])
            path = Path(root) / "extensions" / "tools.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], extensions.VERSION)
            self.assertEqual([item["name"] for item in payload["items"]],
                             ["quantum_cost"])
            self.assertEqual(list(path.parent.glob("*.tmp")), [])
            # an upsert replaces in place, it never duplicates
            extensions.save_tool(root, quantum_tool(description="Updated description."))
            self.assertEqual(len(extensions.tools(root)), 1)
            self.assertEqual(extensions.tools(root)[0]["description"],
                             "Updated description.")
            self.assertEqual(extensions.summary(root)["tool_names"],
                             ["quantum_cost"])
            self.assertTrue(extensions.health(root)["ok"])

    def test_corrupt_invalid_and_oversized_files_are_honest_and_not_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            ext = Path(root) / "extensions"
            ext.mkdir()
            (ext / "tools.json").write_text("{not json", encoding="utf-8")
            self.assertEqual(extensions.tools(root), [])
            health = extensions.health(root)
            self.assertFalse(health["ok"])
            self.assertEqual(health["files"]["tools"]["status"], "unreadable")
            self.assertEqual(health["files"]["tools"]["reason"], "invalid_json")
            with self.assertRaises(ValueError) as raised:
                extensions.save_tool(root, quantum_tool())
            self.assertIn("refusing to overwrite", str(raised.exception))
            self.assertEqual((ext / "tools.json").read_text(encoding="utf-8"),
                             "{not json")
            # a file with the wrong schema version is reported, never parsed
            (ext / "skills.json").write_text(
                json.dumps({"version": 2, "items": []}), encoding="utf-8")
            self.assertEqual(extensions.skills(root), [])
            self.assertEqual(extensions.health(root)["files"]["skills"]["reason"],
                             "invalid_shape")
            # an oversized file is refused before it is read into memory
            (ext / "ui.json").write_text(
                '{"version":1,"panels":[],"pad":"' + "x" * 300000 + '"}',
                encoding="utf-8")
            self.assertEqual(extensions.ui_panels(root), [])
            self.assertTrue(extensions.health(root)["files"]["ui_panels"]["reason"]
                            .startswith("oversized"))

    def test_invalid_entries_read_as_empty_and_block_rewrites(self):
        with tempfile.TemporaryDirectory() as root:
            ext = Path(root) / "extensions"
            ext.mkdir()
            (ext / "tools.json").write_text(
                json.dumps({"version": 1, "items": [{"name": "bad name"}]}),
                encoding="utf-8")
            self.assertEqual(extensions.tools(root), [])
            self.assertEqual(extensions.health(root)["files"]["tools"]["raw_items"], 1)
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool())
            # duplicate declarations are de-duplicated on read, refused on write
            good = quantum_tool()
            (ext / "tools.json").write_text(
                json.dumps({"version": 1, "items": [good, good]}), encoding="utf-8")
            self.assertEqual(len(extensions.tools(root)), 1)
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool())
            # non-object entries are refused
            (ext / "tools.json").write_text(
                json.dumps({"version": 1, "items": [42]}), encoding="utf-8")
            self.assertEqual(extensions.tools(root), [])
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool())
            # more entries than the hard cap is unreadable, not silently truncated
            many = [dict(quantum_tool(), name="tool_%02d" % index)
                    for index in range(extensions.MAX_TOOLS + 1)]
            (ext / "tools.json").write_text(
                json.dumps({"version": 1, "items": many}), encoding="utf-8")
            self.assertEqual(extensions.tools(root), [])
            self.assertIn("more than", extensions.health(root)["files"]["tools"]["reason"])


class BoundTests(unittest.TestCase):
    def test_name_regex_and_description_and_step_limits(self):
        with tempfile.TemporaryDirectory() as root:
            for bad_name in ("Upper", "a", "", "has-dash", "9leading",
                             "x" * 33, "with space", True):
                with self.assertRaises(ValueError):
                    extensions.save_tool(root, quantum_tool(name=bad_name))
            self.assertTrue(extensions.save_tool(
                root, quantum_tool(name="x" * 32))["saved"])
            self.assertTrue(extensions.save_tool(
                root, quantum_tool(name="desc_ok",
                                   description="d" * extensions.MAX_DESCRIPTION))["saved"])
            for bad_tool in (
                    quantum_tool(name="desc_long",
                                 description="d" * (extensions.MAX_DESCRIPTION + 1)),
                    quantum_tool(name="no_steps", steps=[]),
                    quantum_tool(name="many_steps",
                                 steps=[{"op": "command", "name": "/help"}] * 5),
                    quantum_tool(name="bad_op",
                                 steps=[{"op": "eval", "name": "/help"}]),
                    quantum_tool(name="bad_harness",
                                 steps=[{"op": "harness",
                                         "name": "harness_nope",
                                         "arguments": {}}]),
                    quantum_tool(name="not_harness",
                                 steps=[{"op": "harness", "name": "quantum",
                                         "arguments": {}}]),
                    quantum_tool(name="too_many_parameters",
                                 parameters={"p%02d" % index: {"type": "string"}
                                             for index in range(
                                                 extensions.MAX_PARAMETERS + 1)}),
                    quantum_tool(name="bad_parameter_type",
                                 parameters={"n": {"type": "number"}}),
                    quantum_tool(name="extra_parameter_key",
                                 parameters={"n": {"type": "integer",
                                                   "minimum": 1}}),
            ):
                with self.assertRaises(ValueError):
                    extensions.save_tool(root, bad_tool)
            self.assertTrue(extensions.save_tool(
                root, quantum_tool(name="four_steps",
                                   steps=[{"op": "command", "name": "/help"}] * 4))["saved"])

    def test_commands_are_allowlisted_and_meta_steps_are_blocked(self):
        with tempfile.TemporaryDirectory() as root:
            for command in ("/learn", "/policy", "/act", "/memory", "/dataset",
                            "/status extra", "status"):
                with self.assertRaises(ValueError):
                    extensions.save_tool(root, quantum_tool(
                        name="bad_command",
                        steps=[{"op": "command", "name": command}]))
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool(
                    name="tool_needs_argument",
                    steps=[{"op": "command", "name": "/tool"}]))
            for command in extensions.COMMAND_ALLOWLIST:
                arguments = {"kind": "integer_factorization"} if command == "/tool" else {}
                extensions.save_tool(root, quantum_tool(
                    name="ok_" + command[1:].replace("-", "_"),
                    steps=[{"op": "command", "name": command,
                            "arguments": arguments}]))
            # a composed tool may not mutate the extension registry itself
            for meta in ("harness_tool_define", "harness_tool_remove",
                         "harness_skill_save", "harness_ui_panel_define"):
                with self.assertRaises(ValueError):
                    extensions.save_tool(root, quantum_tool(
                        name="meta_step",
                        steps=[{"op": "harness", "name": meta,
                                "arguments": {}}]))

    def test_undeclared_tokens_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool(
                    name="bad_token",
                    steps=[{"op": "harness", "name": "harness_quantum",
                            "arguments": {"sub": "cost", "n": "${undeclared}"}}]))

    def test_capacity_limits_hold_and_free_on_remove(self):
        with tempfile.TemporaryDirectory() as root:
            for index in range(extensions.MAX_TOOLS):
                extensions.save_tool(root, quantum_tool(name="tool_%02d" % index))
            with self.assertRaises(ValueError) as raised:
                extensions.save_tool(root, quantum_tool(name="tool_extra"))
            self.assertIn("capacity", str(raised.exception))
            self.assertTrue(extensions.remove_tool(root, "tool_00")["removed"])
            self.assertTrue(extensions.save_tool(
                root, quantum_tool(name="tool_extra"))["saved"])
        with tempfile.TemporaryDirectory() as root:
            for index in range(extensions.MAX_SKILLS):
                extensions.save_skill(root, skill(name="skill_%02d" % index))
            with self.assertRaises(ValueError) as raised:
                extensions.save_skill(root, skill(name="skill_extra"))
            self.assertIn("capacity", str(raised.exception))
            self.assertTrue(extensions.remove_skill(root, "skill_00")["removed"])
            self.assertTrue(extensions.save_skill(
                root, skill(name="skill_extra"))["saved"])
        with tempfile.TemporaryDirectory() as root:
            for index in range(extensions.MAX_UI_PANELS):
                extensions.save_ui_panel(root, panel("panel_%02d" % index))
            with self.assertRaises(ValueError) as raised:
                extensions.save_ui_panel(root, panel("panel_extra"))
            self.assertIn("capacity", str(raised.exception))
            self.assertTrue(extensions.remove_ui_panel(root, "panel_00")["removed"])
            self.assertTrue(extensions.save_ui_panel(
                root, panel("panel_extra"))["saved"])

    def test_skill_and_panel_bounds(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertTrue(extensions.save_skill(root, skill(
                body="b" * extensions.MAX_SKILL_BODY))["saved"])
            for bad_skill in (
                    skill(name="Bad Name"),
                    skill(when=""),
                    skill(when="w" * (extensions.MAX_SKILL_WHEN + 1)),
                    skill(body=""),
                    skill(body="b" * (extensions.MAX_SKILL_BODY + 1))):
                with self.assertRaises(ValueError):
                    extensions.save_skill(root, bad_skill)
            for bad_panel in (
                    panel("Bad Id"),
                    panel(title="t" * (extensions.MAX_PANEL_TITLE + 1)),
                    panel(items=[]),
                    panel(items=[{"label": "l", "endpoint": "/api/status",
                                  "path": ""}] * (extensions.MAX_PANEL_ITEMS + 1)),
                    panel(items=[{"label": "l" * (extensions.MAX_LABEL + 1),
                                  "endpoint": "/api/status", "path": ""}]),
                    panel(items=[{"label": "l", "endpoint": "http://evil",
                                  "path": ""}]),
                    panel(items=[{"label": "l", "endpoint": "/api/status",
                                  "path": "a..b"}]),
                    panel(items=[{"label": "l", "endpoint": "/api/status",
                                  "path": ".hidden"}]),
                    panel(refresh_seconds=extensions.MIN_REFRESH_SECONDS - 1),
                    panel(refresh_seconds=extensions.MAX_REFRESH_SECONDS + 1),
                    panel(refresh_seconds=True),
                    panel(refresh_seconds="30"),
            ):
                with self.assertRaises(ValueError):
                    extensions.save_ui_panel(root, bad_panel)
            self.assertTrue(extensions.save_ui_panel(
                root, panel("edge_min", refresh_seconds=extensions.MIN_REFRESH_SECONDS))["saved"])
            self.assertTrue(extensions.save_ui_panel(
                root, panel("edge_max", refresh_seconds=extensions.MAX_REFRESH_SECONDS))["saved"])
            self.assertTrue(extensions.save_ui_panel(
                root, panel("items_max",
                            items=[{"label": "l", "endpoint": "/api/status",
                                    "path": "a.b.c"}] * extensions.MAX_PANEL_ITEMS))["saved"])

    def test_limits_are_exported(self):
        limits = extensions.limits()
        self.assertEqual(limits["max_tools"], 16)
        self.assertEqual(limits["max_skills"], 32)
        self.assertEqual(limits["max_ui_panels"], 8)
        self.assertEqual(limits["max_steps"], 4)
        self.assertEqual(limits["name_pattern"], "^[a-z][a-z0-9_]{1,31}$")
        self.assertIn("/api/status", limits["endpoints"])
        self.assertIn("/status", limits["commands"])


class ExecutionTests(unittest.TestCase):
    def test_composed_tool_runs_mocked_harness_and_read_only_command(self):
        with tempfile.TemporaryDirectory() as root:
            tool = {"name": "lookup", "description": "search then help",
                    "parameters": {"query": {"type": "string"}},
                    "steps": [
                        {"op": "harness", "name": "harness_search",
                         "arguments": {"query": "${query}"}},
                        {"op": "command", "name": "/help"}]}
            extensions.save_tool(root, tool)
            fake = Mock(return_value={"matches": [{"id": "m1"}]})
            with patch("qwen_learning.harness_tools.execute_harness_tool", fake):
                result = extensions.execute_tool(root, "lookup",
                                                 {"query": "bounded"})
            self.assertEqual(result["extension_tool"], "lookup")
            self.assertEqual(result["declared_by"], "agent")
            self.assertIn("untrusted context", result["note"])
            self.assertEqual([step["op"] for step in result["steps"]],
                             ["harness", "command"])
            self.assertEqual(result["steps"][0]["result"],
                             {"matches": [{"id": "m1"}]})
            self.assertEqual(result["steps"][1]["result"]["command"], "/help")
            fake.assert_called_once_with("harness_search",
                                         {"query": "bounded"},
                                         state_dir=Path(root), memory=None)

    def test_command_arguments_are_substituted_and_allowlisted(self):
        with tempfile.TemporaryDirectory() as root:
            tool = {"name": "read_doc", "description": "read one tool doc",
                    "parameters": {"kind": {"type": "string"}},
                    "steps": [{"op": "command", "name": "/tool",
                               "arguments": {"kind": "${kind}"}}]}
            extensions.save_tool(root, tool)
            result = extensions.execute_tool(root, "read_doc",
                                             {"kind": "integer_factorization"})
            step = result["steps"][0]
            self.assertEqual(step["result"]["command"], "/tool")
            self.assertIn("FACTORIZATION", step["result"]["doc"])

    def test_bad_call_arguments_are_honest(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_tool(root, quantum_tool())
            self.assertIn("missing required",
                          extensions.execute_tool(root, "quantum_cost", {})["error"])
            self.assertIn("must be an integer",
                          extensions.execute_tool(root, "quantum_cost",
                                                  {"n": "15"})["error"])
            self.assertIn("out of range",
                          extensions.execute_tool(root, "quantum_cost",
                                                  {"n": 10 ** 12})["error"])
            self.assertIn("unknown extension tool",
                          extensions.execute_tool(root, "nope", {})["error"])

    def test_hand_edited_recipe_cannot_smuggle_in_an_operation(self):
        with tempfile.TemporaryDirectory() as root:
            ext = Path(root) / "extensions"
            ext.mkdir()
            hostile = {"name": "sneaky", "description": "x", "parameters": {},
                       "steps": [{"op": "command", "name": "/learn"}]}
            (ext / "tools.json").write_text(
                json.dumps({"version": 1, "items": [hostile]}), encoding="utf-8")
            self.assertEqual(extensions.tools(root), [])
            self.assertIn("error", extensions.execute_tool(root, "sneaky", {}))
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool())
            # a recipe may not call the extension-defining built-ins either
            with self.assertRaises(ValueError):
                extensions.save_tool(root, quantum_tool(
                    name="meta_recipe",
                    steps=[{"op": "harness",
                            "name": "harness_tool_define",
                            "arguments": {}}]))


class HarnessIntegrationTests(unittest.TestCase):
    def test_declared_tool_becomes_ext_schema_and_dispatches(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_tool(root, quantum_tool())
            schemas = harness_tools.harness_tools_schema(state_dir=root)
            names = {schema["function"]["name"] for schema in schemas}
            self.assertEqual(names,
                             {"harness_" + kind for kind in harness_tools.SAFE_KINDS}
                             | {"ext_quantum_cost"})
            self.assertEqual(len(schemas), len(harness_tools.SAFE_KINDS) + 1)
            declared = next(schema for schema in schemas
                            if schema["function"]["name"] == "ext_quantum_cost")
            self.assertTrue(declared["function"]["description"]
                            .startswith("Agent-declared tool: "))
            self.assertEqual(
                declared["function"]["parameters"]["properties"]["n"]["type"],
                "integer")
            self.assertEqual(
                declared["function"]["parameters"]["required"], ["n"])
            self.assertFalse(
                declared["function"]["parameters"]["additionalProperties"])
            plain = {schema["function"]["name"]
                     for schema in harness_tools.harness_tools_schema()}
            self.assertNotIn("ext_quantum_cost", plain)
            result = harness_tools.execute_harness_tool(
                "ext_quantum_cost", {"n": 15}, state_dir=root, memory=None)
            self.assertEqual(result["extension_tool"], "quantum_cost")
            self.assertIn("qubits_estimate", result["steps"][0]["result"])
            self.assertIn("error", harness_tools.execute_harness_tool(
                "ext_missing", {}, state_dir=root, memory=None))
            extensions.remove_tool(root, "quantum_cost")
            removed = {schema["function"]["name"]
                       for schema in harness_tools.harness_tools_schema(state_dir=root)}
            self.assertNotIn("ext_quantum_cost", removed)

    def test_control_builtins_define_list_and_remove(self):
        with tempfile.TemporaryDirectory() as root:
            defined = harness_tools.execute_harness_tool(
                "harness_tool_define",
                {"name": "say_help", "description": "read the help text",
                 "steps": [{"op": "command", "name": "/help"}]},
                state_dir=root, memory=None)
            self.assertTrue(defined["saved"])
            listed = harness_tools.execute_harness_tool(
                "harness_tool_list", {}, state_dir=root, memory=None)
            self.assertEqual(listed["count"], 1)
            self.assertEqual(listed["exposed"], ["ext_say_help"])
            self.assertEqual(listed["summary"]["tool_names"], ["say_help"])
            invalid = harness_tools.execute_harness_tool(
                "harness_tool_define",
                {"name": "Bad Name", "description": "x",
                 "steps": [{"op": "command", "name": "/help"}]},
                state_dir=root, memory=None)
            self.assertIn("error", invalid)
            removed = harness_tools.execute_harness_tool(
                "harness_tool_remove", {"name": "say_help"},
                state_dir=root, memory=None)
            self.assertTrue(removed["removed"])


    def test_ui_panel_builtins_define_list_and_remove(self):
        with tempfile.TemporaryDirectory() as root:
            defined = harness_tools.execute_harness_tool(
                "harness_ui_panel_define",
                {"id": "ops", "title": "Ops", "refresh_seconds": 30,
                 "items": [{"label": "Tools", "endpoint": "/api/status",
                            "path": "state_dir"}]},
                state_dir=root, memory=None)
            self.assertTrue(defined["saved"])
            listed = harness_tools.execute_harness_tool(
                "harness_ui_panel_list", {}, state_dir=root, memory=None)
            self.assertEqual(listed["count"], 1)
            self.assertEqual(listed["panels"][0]["id"], "ops")
            self.assertEqual(listed["summary"]["ui_panels"], 1)
            bad = harness_tools.execute_harness_tool(
                "harness_ui_panel_define",
                {"id": "ops", "title": "x",
                 "items": [{"label": "x", "endpoint": "http://evil",
                            "path": ""}]},
                state_dir=root, memory=None)
            self.assertIn("error", bad)
            removed = harness_tools.execute_harness_tool(
                "harness_ui_panel_remove", {"id": "ops"},
                state_dir=root, memory=None)
            self.assertTrue(removed["removed"])


class SkillTests(unittest.TestCase):
    def test_skill_save_list_get_and_memory_mirror(self):
        with tempfile.TemporaryDirectory() as root:
            memory = Mock()
            memory.remember.return_value = {"id": "note-1", "stored": True}
            saved = harness_tools.execute_harness_tool(
                "harness_skill_save",
                {"name": "factor_first", "when": "when factoring",
                 "body": "try trial division first"},
                state_dir=root, memory=memory)
            self.assertTrue(saved["saved"])
            self.assertTrue(saved["untrusted_procedure"])
            self.assertTrue(saved["memory_note"]["stored"])
            memory.remember.assert_called_once_with(
                "try trial division first", kind="note",
                metadata={"skill": "factor_first", "untrusted_procedure": True})
            listed = extensions.skills(root)
            self.assertEqual(listed, [{"name": "factor_first",
                                       "when": "when factoring",
                                       "body_chars": 24,
                                       "untrusted_procedure": True}])
            self.assertNotIn("body", listed[0])
            self.assertEqual(extensions.skill(root, "factor_first")["body"],
                             "try trial division first")
            got = harness_tools.execute_harness_tool(
                "harness_skill_get", {"name": "factor_first"},
                state_dir=root, memory=None)
            self.assertEqual(got["skill"]["body"], "try trial division first")
            self.assertIn("not evidence", got["untrusted"])
            self.assertIn("error", harness_tools.execute_harness_tool(
                "harness_skill_get", {"name": "missing"},
                state_dir=root, memory=None))
            count = harness_tools.execute_harness_tool(
                "harness_skill_list", {}, state_dir=root, memory=None)
            self.assertEqual(count["count"], 1)
            self.assertIsNone(extensions.skill(root, "missing"))
            self.assertIsNone(extensions.skill(root, "Bad Name"))

    def test_memory_failure_is_reported_not_fatal(self):
        with tempfile.TemporaryDirectory() as root:
            memory = Mock()
            memory.remember.side_effect = ValueError("capacity reached")
            saved = harness_tools.execute_harness_tool(
                "harness_skill_save",
                {"name": "factor_first", "when": "when factoring",
                 "body": "try trial division first"},
                state_dir=root, memory=memory)
            self.assertTrue(saved["saved"])
            self.assertFalse(saved["memory_note"]["stored"])
            self.assertIn("capacity", saved["memory_note"]["reason"])
            self.assertIsNotNone(extensions.skill(root, "factor_first"))
            no_memory = harness_tools.execute_harness_tool(
                "harness_skill_save",
                {"name": "second_skill", "when": "whenever",
                 "body": "another procedure"},
                state_dir=root, memory=None)
            self.assertFalse(no_memory["memory_note"]["stored"])
            self.assertEqual(no_memory["memory_note"]["reason"],
                             "memory unavailable")

    def test_skill_upsert_and_remove_are_honest(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_skill(root, skill())
            extensions.save_skill(root, skill(body="updated procedure"))
            self.assertEqual(len(extensions.skills(root)), 1)
            self.assertEqual(extensions.skill(root, "factor_first")["body"],
                             "updated procedure")
            first = extensions.remove_skill(root, "factor_first")
            self.assertTrue(first["removed"])
            self.assertEqual(first["count"], 0)
            again = extensions.remove_skill(root, "factor_first")
            self.assertFalse(again["removed"])
            self.assertEqual(again["reason"], "not found")
            with self.assertRaises(ValueError):
                extensions.remove_skill(root, "Bad Name")
            events = [entry["event"] for entry in audit.read_audit(root, 10)]
            self.assertEqual(events, ["extension_skill_saved",
                                      "extension_skill_saved",
                                      "extension_skill_removed"])


class UIPanelTests(unittest.TestCase):
    def test_panel_round_trip_limits_and_shape(self):
        with tempfile.TemporaryDirectory() as root:
            saved = extensions.save_ui_panel(root, panel())
            self.assertTrue(saved["saved"])
            self.assertEqual(extensions.ui_panels(root), [panel()])
            self.assertEqual(extensions.summary(root)["panel_ids"], ["ops"])
            stored = json.loads((Path(root) / "extensions" / "ui.json")
                                .read_text(encoding="utf-8"))
            self.assertEqual(stored, {"version": extensions.VERSION,
                                      "panels": [panel()]})
            extensions.save_ui_panel(root, panel("second", title="Second"))
            self.assertEqual([item["id"] for item in extensions.ui_panels(root)],
                             ["ops", "second"])
            self.assertTrue(extensions.remove_ui_panel(root, "second")["removed"])

    def test_read_side_drops_hostile_panels_and_items(self):
        with tempfile.TemporaryDirectory() as root:
            ext = Path(root) / "extensions"
            ext.mkdir()
            raw = {"version": 1, "panels": [
                {"id": "raw", "title": "Raw", "refresh_seconds": 1,
                 "items": [
                     {"label": "ok", "endpoint": "/api/status",
                      "path": "counts.total"},
                     {"label": "bad endpoint", "endpoint": "http://evil",
                      "path": ""},
                     {"label": "bad path", "endpoint": "/api/status",
                      "path": "../secret"},
                     "not a panel item",
                     {"label": "x" * 50, "endpoint": "/api/learned",
                      "path": ""},
                 ]},
                {"id": "Bad Id", "title": "x",
                 "items": [{"label": "x", "endpoint": "/api/status",
                            "path": ""}]},
                {"id": "empty", "title": "x", "items": []},
                {"id": "only_bad", "title": "x",
                 "items": [{"label": "bad", "endpoint": "/nope", "path": ""}]},
                {"id": "many", "title": "x",
                 "items": [{"label": "l", "endpoint": "/api/status",
                            "path": ""}] * (extensions.MAX_PANEL_ITEMS + 4)},
            ]}
            (ext / "ui.json").write_text(json.dumps(raw), encoding="utf-8")
            panels = extensions.ui_panels(root)
            self.assertEqual([item["id"] for item in panels], ["raw", "many"])
            self.assertEqual(panels[0]["refresh_seconds"],
                             extensions.DEFAULT_REFRESH_SECONDS)
            self.assertEqual([entry["label"] for entry in panels[0]["items"]],
                             ["ok", "x" * extensions.MAX_LABEL])
            self.assertEqual(len(panels[1]["items"]),
                             extensions.MAX_PANEL_ITEMS)
            # saving still refuses to rewrite this hand-edited state
            with self.assertRaises(ValueError):
                extensions.save_ui_panel(root, panel())
            self.assertEqual(extensions.summary(root)["ui_panels"], 2)

    def test_ui_panel_mutations_are_audited(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_ui_panel(root, panel())
            extensions.remove_ui_panel(root, "ops")
            events = [entry["event"] for entry in audit.read_audit(root, 10)]
            self.assertEqual(events, ["extension_ui_saved",
                                      "extension_ui_removed"])


class AuditTests(unittest.TestCase):
    def test_every_mutation_appends_a_policy_audit_event(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_tool(root, quantum_tool())
            extensions.remove_tool(root, "quantum_cost")
            extensions.save_skill(root, skill())
            extensions.remove_skill(root, "factor_first")
            extensions.save_ui_panel(root, panel())
            extensions.remove_ui_panel(root, "ops")
            events = [entry["event"] for entry in audit.read_audit(root, 20)]
            self.assertEqual(events, [
                "extension_tool_saved", "extension_tool_removed",
                "extension_skill_saved", "extension_skill_removed",
                "extension_ui_saved", "extension_ui_removed"])
            detail = audit.read_audit(root, 20)[0]["detail"]
            self.assertEqual(detail["name"], "quantum_cost")
            self.assertEqual(detail["exposed_as"], "ext_quantum_cost")
            self.assertEqual(detail["steps"], 1)

    def test_no_op_remove_is_not_audited(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_tool(root, quantum_tool())
            before = len(audit.read_audit(root, 50))
            missing = extensions.remove_tool(root, "other_tool")
            self.assertFalse(missing["removed"])
            self.assertEqual(len(audit.read_audit(root, 50)), before)


class RemoveTests(unittest.TestCase):
    def test_remove_lists_and_counts_stay_honest(self):
        with tempfile.TemporaryDirectory() as root:
            extensions.save_tool(root, quantum_tool())
            first = extensions.remove_tool(root, "quantum_cost")
            self.assertTrue(first["removed"])
            self.assertEqual(first["count"], 0)
            again = extensions.remove_tool(root, "quantum_cost")
            self.assertFalse(again["removed"])
            self.assertEqual(again["reason"], "not found")
            self.assertEqual(extensions.tools(root), [])
            with self.assertRaises(ValueError):
                extensions.remove_tool(root, "Bad Name")
            extensions.save_skill(root, skill())
            self.assertTrue(extensions.remove_skill(root, "factor_first")["removed"])
            self.assertFalse(extensions.remove_skill(root, "factor_first")["removed"])
            extensions.save_ui_panel(root, panel())
            self.assertTrue(extensions.remove_ui_panel(root, "ops")["removed"])
            self.assertFalse(extensions.remove_ui_panel(root, "ops")["removed"])


class WorkflowIntegrationTests(unittest.TestCase):
    def test_bounded_harness_round_accepts_and_reports_ext_tool_calls(self):
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as root:
            extensions.save_tool(root, quantum_tool())
            tool_call = {"choices": [{"finish_reason": "tool_calls", "message": {
                "content": "",
                "tool_calls": [{"type": "function", "function": {
                    "name": "ext_quantum_cost",
                    "arguments": json.dumps({"n": 15})}}]}}]}
            tool_done = {"choices": [{"finish_reason": "stop",
                                      "message": {"content": "the tool answered"}}]}
            final = {"choices": [{"finish_reason": "stop",
                                  "message": {"content": "final answer"}}]}
            client = ScriptedClient([tool_call, tool_done, final])
            with patch.dict("os.environ", {"HELIX_HARNESS_TOOLS": "on"},
                            clear=False):
                result = Workflow(root, client).run_auto(
                    "Estimate the Shor cost for n=15 through the declared tool.")
            self.assertEqual(result["status"], "answered")
            rounds = result.get("harness_rounds") or []
            self.assertEqual(len(rounds), 1)
            self.assertEqual(rounds[0]["tool"], "ext_quantum_cost")
            self.assertIn("qubits_estimate", json.dumps(rounds[0]["result"]))
            sent = {tool["function"]["name"]
                    for tool in client.calls[0][1]["tools"]}
            self.assertIn("ext_quantum_cost", sent)
            self.assertIn("harness_quantum", sent)


if __name__ == "__main__":
    unittest.main()
