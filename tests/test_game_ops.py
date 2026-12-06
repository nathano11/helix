"""Game episodes, ops (schedule/backup/metrics), and the Telegram bot."""
import tempfile
import time
import unittest
from pathlib import Path

from qwen_learning import arms
from qwen_learning.game import game_study, hidden_targets, play, propose
from qwen_learning.ops import JobSchedule, backup_state, restore_state
from qwen_learning.telegram_bot import TelegramBot

GAME_JOB = {"kind": "game_episode",
            "problem": {"n": 8, "max_value": 100},
            "budget": {"max_evaluations": 1_000_000, "timeout_ms": 30_000},
            "verify": "independent_score_check"}


class GameTests(unittest.TestCase):
    def test_game_receipt_verified(self):
        receipt = arms.dispatch(GAME_JOB, strategy="golden", compare_baseline=False)
        self.assertEqual(receipt["status"], "verified", receipt["errors"])
        self.assertEqual(len(receipt["candidate"]["guesses"]), 8)
        self.assertTrue(arms.verify_receipt(receipt))

    def test_tampered_score_rejected(self):
        receipt = arms.dispatch(GAME_JOB, strategy="midpoint", compare_baseline=False)
        receipt["candidate"]["score"] += 99
        self.assertFalse(arms.verify_receipt(receipt))

    def test_game_study_measures_winners(self):
        report = game_study([(8, 100)])
        entry = report["configs"]["8|100"]
        self.assertIn(entry["winner"], arms.strategies_for("game_episode"))
        self.assertEqual(entry["targets"], 8)

    def test_targets_deterministic(self):
        self.assertEqual(hidden_targets(8, 100), hidden_targets(8, 100))
        self.assertEqual(len(propose("ascending", 8, 100)), 8)


class OpsTests(unittest.TestCase):
    def test_schedule_due_and_mark(self):
        with tempfile.TemporaryDirectory() as tmp:
            schedule = JobSchedule(Path(tmp))
            entry = schedule.add("daily study", {"kind": "game_episode",
                                                 "problem": {"n": 4, "max_value": 100},
                                                 "budget": {"max_evaluations": 1000,
                                                            "timeout_ms": 1000},
                                                 "verify": "independent_score_check"},
                                 mode="interval", seconds=60)
            self.assertEqual(schedule.due(now=time.time() + 120)[0]["id"], entry["id"])
            schedule.mark_run(entry["id"], "verified")
            loaded = schedule.due(now=time.time() + 120)
            self.assertEqual(loaded[0]["runs"], 1)

    def test_backup_restore_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            state.mkdir()
            (state / "brain.json").write_text('{"weights": {"study": 0.4}}',
                                              encoding="utf-8")
            report = backup_state(state)
            (state / "brain.json").write_text("corrupted", encoding="utf-8")
            restored = restore_state(state, report["backup"])
            self.assertEqual(restored["restored"], report["backup"])
            self.assertIn("weights", (state / "brain.json").read_text(encoding="utf-8"))


class ActionLearningTests(unittest.TestCase):
    def test_learn_from_actions_folds_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            from qwen_learning.agent import ActionLog
            log = ActionLog(state)
            log.record("http", {"url": "http://x"}, "ok", "200", 1.0)
            log.record("env", {"command": "ls"}, "error", "boom", 2.0)
            from qwen_learning.action_learning import learn_from_actions
            report = learn_from_actions(state)
            self.assertEqual(report["counts"]["http"]["ok"], 1)
            self.assertEqual(report["counts"]["env"]["error"], 1)
            self.assertTrue((state / "action-priors.json").is_file())


class TelegramTests(unittest.TestCase):
    def test_bot_validates(self):
        with self.assertRaises(ValueError):
            TelegramBot("", 1, lambda t: t)
        with self.assertRaises(ValueError):
            TelegramBot("tok", "not-an-int", lambda t: t)


if __name__ == "__main__":
    unittest.main()
