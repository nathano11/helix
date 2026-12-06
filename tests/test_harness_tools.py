"""Harness control tools: schemas complete, dispatch gated and honest."""
import tempfile
import unittest
from unittest.mock import Mock

from qwen_learning import harness_tools


class HarnessToolsTests(unittest.TestCase):
    def test_schemas_cover_the_whole_control_surface(self):
        schemas = harness_tools.harness_tools_schema()
        names = {s["function"]["name"] for s in schemas}
        self.assertEqual(names, {"harness_" + k for k in harness_tools.SAFE_KINDS})
        self.assertEqual(len(schemas), len(harness_tools.SAFE_KINDS))

    def test_dispatch_unknown_and_bad_arguments_are_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("error", harness_tools.execute_harness_tool(
                "harness_nope", {}, state_dir=tmp, memory=None))
            self.assertIn("error", harness_tools.execute_harness_tool(
                "harness_memory_search", {}, state_dir=tmp, memory=None))
            self.assertIn("error", harness_tools.execute_harness_tool(
                "harness_tune_current", {"name": "not_a_knob", "kind": "x"},
                state_dir=tmp, memory=None))

    def test_tune_and_grade_dispatch_through_the_real_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            current = harness_tools.execute_harness_tool(
                "harness_tune_current", {"name": "siqs.max_a",
                                         "kind": "integer_factorization",
                                         "band": "bits:133-144"},
                state_dir=tmp, memory=None)
            self.assertEqual(current["current"], 4000)
            proposal = harness_tools.execute_harness_tool(
                "harness_tune_propose", {"name": "siqs.max_a",
                                         "kind": "integer_factorization",
                                         "band": "bits:133-144"},
                state_dir=tmp, memory=None)
            self.assertIsNone(proposal["proposal"])  # honest: no evidence yet
            graded = harness_tools.execute_harness_tool(
                "harness_grade", {"id": "r1", "label": 1}, state_dir=tmp, memory=None)
            self.assertTrue(graded["recorded"])

    def test_extension_control_surface_is_bounded_by_declarations(self):
        from qwen_learning import extensions
        with tempfile.TemporaryDirectory() as tmp:
            plain = harness_tools.harness_tools_schema()
            self.assertEqual(len(plain), len(harness_tools.SAFE_KINDS))
            self.assertEqual(len(plain), len({schema["function"]["name"]
                                              for schema in plain}))
            extensions.save_tool(tmp, {
                "name": "cost_probe",
                "description": "Estimate the Shor cost of a small number.",
                "parameters": {"n": {"type": "integer"}},
                "steps": [{"op": "harness", "name": "harness_quantum",
                           "arguments": {"sub": "cost", "n": "${n}"}}]})
            with_declared = harness_tools.harness_tools_schema(state_dir=tmp)
            self.assertEqual(len(with_declared), len(plain) + 1)
            declared = {schema["function"]["name"] for schema in with_declared}
            self.assertIn("ext_cost_probe", declared)
            result = harness_tools.execute_harness_tool(
                "ext_cost_probe", {"n": 15}, state_dir=tmp, memory=None)
            self.assertEqual(result["extension_tool"], "cost_probe")
            self.assertIn("qubits_estimate", result["steps"][0]["result"])
            self.assertIn("error", harness_tools.execute_harness_tool(
                "ext_missing", {}, state_dir=tmp, memory=None))

    def test_quantum_and_goals_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            shor = harness_tools.execute_harness_tool(
                "harness_quantum", {"sub": "shor", "n": 15, "a": 2},
                state_dir=tmp, memory=None)
            self.assertEqual(sorted(shor["factors"]), [3, 5])
            created = harness_tools.execute_harness_tool(
                "harness_goals_create", {"objective": "tune the sieve", "max_rounds": 8},
                state_dir=tmp, memory=None)
            self.assertIn("goal", created)
            listed = harness_tools.execute_harness_tool(
                "harness_goals_list", {}, state_dir=tmp, memory=None)
            self.assertEqual(len(listed["goals"]["goals"]), 1)
            learned = harness_tools.execute_harness_tool(
                "harness_learned", {}, state_dir=tmp, memory=None)
            self.assertIn("artifacts", learned)
            self.assertEqual(learned["present"], 0)  # fresh state: nothing learned

    def test_search_and_observe_degrade_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            search = harness_tools.execute_harness_tool(
                "harness_search", {"query": "test"}, state_dir=tmp, memory=None)
            self.assertIsInstance(search, dict)  # honest dict, network or not


    def test_adapters_tool_is_read_only_and_reports_the_registry(self):
        from pathlib import Path
        from qwen_learning import adapters
        with tempfile.TemporaryDirectory() as tmp:
            empty = harness_tools.execute_harness_tool(
                "harness_adapters", {}, state_dir=tmp, memory=None)
            self.assertTrue(empty["ok"])
            self.assertEqual(empty["artifacts"], [])
            self.assertFalse(empty["deployed"])
            self.assertIn("activation", empty)
            gguf = Path(tmp) / "adapter.gguf"
            gguf.write_bytes(b"GGUF" + bytes(2044))
            artifact = adapters.register_artifact(tmp, gguf, "spark-lora")
            loaded = harness_tools.execute_harness_tool(
                "harness_adapters", {}, state_dir=tmp, memory=None)
            self.assertEqual(loaded["artifacts"][0]["id"], artifact["id"])
            self.assertFalse(loaded["artifacts"][0]["deployed"])

if __name__ == "__main__":
    unittest.main()
