"""The chat command surface: /clear, /compact, and the learner commands."""
import tempfile
import unittest
from pathlib import Path

from qwen_learning.commands import (HELP, COMMANDS, append_turn,
                                    handle_command, load_context)


class CommandTests(unittest.TestCase):
    def test_clear_and_context_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            append_turn(tmp, "user", "hello")
            append_turn(tmp, "model", "verified reply")
            self.assertEqual(len(load_context(tmp)), 2)
            result = handle_command("/clear", tmp)
            self.assertTrue(result["cleared"])
            self.assertEqual(load_context(tmp), [])

    def test_compact_archives_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            append_turn(tmp, "user", "a long exploration")
            result = handle_command("/compact", tmp)
            self.assertEqual(result["archived_turns"], 1)
            self.assertEqual(load_context(tmp), [])
            self.assertIn("memory", result)

    def test_help_lists_the_commands(self):
        result = handle_command("/help", "unused")
        self.assertIn("/clear", result["help"])
        self.assertIn("/compact", result["help"])
        self.assertIn("/learn", result["help"])

    def test_brain_and_status_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            brain = handle_command("/brain", tmp)
            self.assertIn("command", brain)
            self.assertIn("error", brain)  # no policy yet - honest
            status = handle_command("/status", tmp)
            self.assertIn("kinds", status)
            self.assertIn("integer_factorization", status["kinds"])

    def test_policy_command_gates_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = handle_command("/policy study 0.1", tmp)
            self.assertIn("command", result)
            self.assertIn("error", result)  # no policy file - honest

    def test_policy_command_persists_and_rolls_back_with_writes(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            policy = {"version": "combo-v2",
                      "weights": {"study": 1.0, "episode": 1.0,
                                  "gene": 1.0, "chain": 1.0},
                      "hits": {}, "layers": {}}
            path = Path(tmp) / "combo-policy.json"
            path.write_text(json.dumps(policy), encoding="utf-8")
            accepted = handle_command("/policy chain 0.1", tmp, allow_writes=True)
            self.assertTrue(accepted["accepted"])
            self.assertTrue(accepted["persisted"])
            on_disk = json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(on_disk["weights"]["chain"], 1.1)
            refused = handle_command("/policy chain -0.1", tmp)
            self.assertFalse(refused["accepted"])
            self.assertEqual(refused["reason"], "model weight writes disabled")
            rolled = handle_command("/policy rollback", tmp, allow_writes=True)
            self.assertTrue(rolled["rolled_back"])
            restored = json.loads(path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(restored["weights"]["chain"], 1.0)
            blocked_rollback = handle_command("/policy rollback", tmp)
            self.assertFalse(blocked_rollback["rolled_back"])

    def test_unknown_command_reports_help(self):
        result = handle_command("/frobnicate", "unused")
        self.assertEqual(result["error"], "unknown command")
        self.assertIn("help", result)

    def test_registry_constant(self):
        for name in COMMANDS:
            self.assertTrue(name.startswith("/"))

    def test_tools_and_tool_commands(self):
        catalog = handle_command("/tools", "unused")
        self.assertIn("tools", catalog)
        self.assertEqual(len(catalog["tools"]), 7)
        self.assertIn("integer_factorization", catalog["tools"])
        doc = handle_command("/tool integer_factorization", "unused")
        self.assertEqual(doc["kind"], "integer_factorization")
        self.assertIn("independently", doc["doc"])
        self.assertGreater(len(doc["doc"]),
                           len(catalog["tools"]["integer_factorization"]))
        unknown = handle_command("/tool not_a_tool", "unused")
        self.assertIn("unknown", unknown["error"])
        self.assertIn("kinds", unknown)

    def test_memory_command_degrades_honestly_without_store(self):
        result = handle_command("/memory", "unused")
        self.assertEqual(result["command"], "/memory")
        self.assertIn("error", result)  # no memory object passed - honest
        bad = handle_command("/memory propose nope", "unused")
        self.assertIn("error", bad)

    def test_memory_command_usage_surfaces_with_a_store(self):
        from qwen_learning.memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.sqlite3", model_id="test")
            result = handle_command("/memory", tmp, memory=store)
            self.assertIn("usage", result)  # valid store, no subcommand
            bad = handle_command("/memory propose nope", tmp, memory=store)
            self.assertIn("error", bad)  # bad JSON rejected with usage

    def test_memory_commands_light_up_with_the_real_store(self):
        import json as _json
        from qwen_learning.memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.sqlite3", model_id="test")
            # 1. Policy status shows the honest default.
            policy = handle_command("/memory policy", tmp, memory=store)
            self.assertEqual(policy["policy"], {"overlap": 0.0, "recency": 0.0})
            # 2. Pick after a search: the real confirm path.
            store.remember("the helix harness factors integers exactly", kind="note")
            matches = store.search("helix harness factors integers")
            self.assertTrue(matches)
            picked = handle_command("/memory pick " + matches[0]["id"], tmp, memory=store)
            self.assertTrue(picked["picked"])
            self.assertEqual(picked["total_picks"], 1)
            # 3. A proposal with a single uninformative pick: rejected with numbers.
            rejected = handle_command('/memory propose {"overlap": 0.2, "recency": 0.0}',
                                      tmp, memory=store)
            self.assertFalse(rejected["accepted"])
            self.assertIn("no strict improvement", rejected["reason"])
            # 4. A crafted replay where the proposal strictly wins: accepted.
            picks_path = Path(tmp) / "memory-picks.jsonl"
            seed = {"query": "q", "winner": "w1", "at": 1,
                    "candidates": [
                        {"id": "w1", "similarity": 0.9, "decay": 0.5, "overlap": 1.0},
                        {"id": "l2", "similarity": 0.5, "decay": 1.0, "overlap": 0.0}]}
            picks_path.write_text(_json.dumps(seed) + "\n", encoding="utf-8")
            accepted = handle_command('/memory propose {"overlap": 1.0, "recency": 0.0}',
                                      tmp, memory=store)
            self.assertTrue(accepted["accepted"], accepted)
            self.assertEqual(accepted["new_wins"], 1)
            self.assertEqual(accepted["old_wins"], 0)
            after = handle_command("/memory policy", tmp, memory=store)
            self.assertEqual(after["policy"], {"overlap": 1.0, "recency": 0.0})


if __name__ == "__main__":
    unittest.main()
