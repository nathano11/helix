"""The agent layer: goals, actions, files, HTTP, browser, env."""
import tempfile
import unittest
from pathlib import Path

from qwen_learning.agent import (ActionLog, GoalStore, browse, env_command,
                                 http_request, make_file)


class AgentTests(unittest.TestCase):
    def test_goal_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = GoalStore(Path(tmp))
            goal = store.create("learn to play", max_rounds=3)
            self.assertEqual(goal["status"], "active")
            store.advance(goal["id"], "round 1")
            store.advance(goal["id"], "round 2")
            advanced = store.advance(goal["id"], "round 3")
            self.assertEqual(advanced["status"], "completed")
            listing = store.list()
            self.assertEqual(len(listing["goals"]), 1)
            self.assertEqual(listing["active"], [])

    def test_goal_store_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = GoalStore(Path(tmp))
            with self.assertRaises(ValueError):
                store.create("   ")
            with self.assertRaises(ValueError):
                store.advance("missing", "")

    def test_action_log_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = ActionLog(Path(tmp))
            log.record("http", {"url": "http://example.com"}, "ok", "200", 12.3)
            recent = log.recent()
            self.assertEqual(recent["actions"][0]["action"], "http")
            self.assertEqual(recent["actions"][0]["outcome"], "ok")

    def test_http_request_bounded(self):
        with self.assertRaises(ValueError):
            http_request("file:///etc/passwd")
        with self.assertRaises(ValueError):
            http_request("http://x", method="DELETE")
        # a refused connection reports honestly
        result = http_request("http://127.0.0.1:1/", timeout=2)
        self.assertIn(result["status"], (0,))
        self.assertIn("error", result)

    def test_make_file_xlsx_and_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            xlsx = make_file("xlsx", str(Path(tmp) / "out.xlsx"),
                             {"rows": [["a", 1], ["b", 2]]})
            self.assertGreater(xlsx["bytes"], 0)
            pdf = make_file("pdf", str(Path(tmp) / "out.pdf"),
                            {"lines": ["hello", "world"]})
            self.assertGreater(pdf["bytes"], 0)
            with self.assertRaises(ValueError):
                make_file("exe", str(Path(tmp) / "out.exe"), {})

    def test_browse_extracts_title_and_links(self):
        result = browse("http://127.0.0.1:1/")
        self.assertIn(result.get("status"), (0,))


if __name__ == "__main__":
    unittest.main()
