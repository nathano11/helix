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


if __name__ == "__main__":
    unittest.main()
