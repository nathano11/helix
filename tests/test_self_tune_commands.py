"""Self-tuning chat commands: /tune and /grade degrade honestly and the
framework stays off unless armed."""
import tempfile
import unittest

from qwen_learning.commands import handle_command


class SelfTuneCommandTests(unittest.TestCase):
    def test_tune_lists_settings_and_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = handle_command("/tune", tmp)
            self.assertEqual(result["command"], "/tune")
            self.assertIn("siqs.max_a", result["settings"])

    def test_tune_propose_needs_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = handle_command("/tune siqs.max_a integer_factorization bits:133-144", tmp)
            self.assertEqual(result["current"], 4000)
            self.assertNotIn("proposal", result)  # honest: no evidence yet

    def test_tune_apply_without_evidence_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = handle_command("/tune apply siqs.max_a integer_factorization bits:133-144 4500", tmp)
            self.assertFalse(result["applied"])
            self.assertIn("evidence", result["reason"])

    def test_grade_validates_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = handle_command("/grade r1 2", tmp)
            self.assertIn("usage", bad["error"])
            ok = handle_command("/grade r1 1", tmp)
            self.assertTrue(ok["recorded"])

    def test_unknown_setting_is_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = handle_command("/tune nope integer_factorization any", tmp)
            self.assertIn("settings", result)
            self.assertIn("siqs.max_a", result["settings"])

    def test_grade_learner_reports_insufficient_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = handle_command("/tune grades", tmp)
            self.assertFalse(result["updated"])
            self.assertIn("feedback", result["reason"])


if __name__ == "__main__":
    unittest.main()
