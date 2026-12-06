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

    def test_unknown_command_reports_help(self):
        result = handle_command("/frobnicate", "unused")
        self.assertEqual(result["error"], "unknown command")
        self.assertIn("help", result)

    def test_registry_constant(self):
        for name in COMMANDS:
            self.assertTrue(name.startswith("/"))


if __name__ == "__main__":
    unittest.main()
