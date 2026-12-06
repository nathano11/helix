"""Computer-use activity ledger, and the wiring that makes the indicator
honest: the /api/status snapshot, the exec-bridge handoff, and the
never-stale reconciliation when a bridge dies mid-command."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from qwen_learning import computer, remote_exec
from qwen_learning.service import ServiceApp


class ComputerLedgerTests(unittest.TestCase):
    def test_mark_active_and_idle_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(computer.current(tmp), {"active": False})
            computer.mark_active(tmp, "browse", "http://example")
            current = computer.current(tmp)
            self.assertTrue(current["active"])
            self.assertEqual(current["action"], "browse")
            self.assertEqual(current["detail"], "http://example")
            self.assertIn("started_at", current)
            computer.mark_idle(tmp, "browse")
            after = computer.current(tmp)
            self.assertFalse(after["active"])
            self.assertEqual(after["last"]["action"], "browse")
            self.assertIn("ended_at", after["last"])

    def test_malformed_ledger_reads_as_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / computer.ACTIVITY_FILE).write_text("{not json", encoding="utf-8")
            self.assertEqual(computer.current(tmp), {"active": False})

    def test_context_manager_clears_on_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                with computer.activity(tmp, "boom"):
                    self.assertTrue(computer.current(tmp)["active"])
                    raise RuntimeError("boom")
            self.assertFalse(computer.current(tmp)["active"])


class ExecBridgeActivityTests(unittest.TestCase):
    def test_handoff_turns_the_indicator_on_and_result_turns_it_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote_exec.request_exec(tmp, "dir")
            self.assertFalse(computer.current(tmp)["active"])  # queued, not started
            polled = remote_exec.poll(tmp, "ui")
            self.assertIsNotNone(polled["request"])
            active = computer.current(tmp)
            self.assertTrue(active["active"])
            self.assertEqual(active["action"], "exec_bridge")
            self.assertEqual(active["detail"], "dir")
            remote_exec.submit_result(tmp, polled["request"]["id"],
                                      {"exit_code": 0, "stdout": "ok", "stderr": ""})
            self.assertFalse(computer.current(tmp)["active"])

    def test_empty_poll_clears_a_stale_indicator(self):
        with tempfile.TemporaryDirectory() as tmp:
            computer.mark_active(tmp, "exec_bridge", "stale")
            self.assertIsNone(remote_exec.poll(tmp, "ui")["request"])
            self.assertFalse(computer.current(tmp)["active"])

    def test_dead_bridge_in_flight_request_expires_and_clears(self):
        with tempfile.TemporaryDirectory() as tmp:
            item = remote_exec.request_exec(tmp, "sleep 999")
            remote_exec.poll(tmp, "ui")
            self.assertTrue(computer.current(tmp)["active"])
            # Rewind the handoff past the in-flight timeout: a bridge that
            # died mid-command must not leave the dashboard busy forever.
            path = Path(tmp) / "exec-queue.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["queue"][0]["started_at"] -= remote_exec.IN_FLIGHT_TIMEOUT + 10
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIsNone(remote_exec.poll(tmp, "ui")["request"])
            self.assertFalse(computer.current(tmp)["active"])
            expired = json.loads(path.read_text(encoding="utf-8"))["queue"][0]
            self.assertEqual(expired["id"], item["id"])
            self.assertEqual(expired["status"], "expired")


class StatusEndpointActivityTests(unittest.TestCase):
    def _app(self, state_dir):
        workflow = Mock()
        workflow.state_dir = state_dir
        workflow.learner.snapshot.return_value = {"version": 0, "weights": {}}
        workflow.client.model = "test-model"
        workflow.client.base_url = "http://127.0.0.1:8091"
        return ServiceApp(workflow, token="t")

    def _status_activity(self, app):
        headers = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "t"}
        status, _ctype, raw = app.handle("GET", "/api/status", headers)
        self.assertEqual(status, 200)
        return json.loads(raw)["activity"]

    def test_status_reports_the_real_computer_use_indicator(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = self._app(tmp)
            self.assertFalse(self._status_activity(app)["active"])
            computer.mark_active(tmp, "harness_http", "http://example")
            activity = self._status_activity(app)
            self.assertTrue(activity["active"])
            self.assertEqual(activity["action"], "harness_http")
            computer.mark_idle(tmp, "harness_http")
            self.assertFalse(self._status_activity(app)["active"])

    def test_status_activity_is_idle_for_an_odd_state_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            workflow = Mock()
            workflow.state_dir = object()  # not a path at all
            workflow.learner.snapshot.return_value = {"version": 0}
            workflow.client.model = "m"
            workflow.client.base_url = "b"
            app = ServiceApp(workflow, token="t")
            self.assertEqual(self._status_activity(app), {"active": False})


if __name__ == "__main__":
    unittest.main()
