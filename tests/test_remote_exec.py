"""Remote exec: queue, bridge poll, results, caps, and the exec tool."""
import json
import tempfile
import unittest
from unittest import mock

from qwen_learning import remote_exec, harness_tools


class RemoteExecTests(unittest.TestCase):
    def test_request_poll_submit_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            item = remote_exec.request_exec(tmp, "dir", target="ui", mode="ask")
            self.assertEqual(item["status"], "pending")
            polled = remote_exec.poll(tmp, target="ui")
            self.assertEqual(polled["request"]["id"], item["id"])
            self.assertEqual(polled["request"]["status"], "in_flight")
            result = remote_exec.submit_result(tmp, item["id"],
                                               {"exit_code": 0, "stdout": "ok", "stderr": ""})
            self.assertTrue(result["recorded"])
            self.assertIsNone(remote_exec.poll(tmp, target="ui")["request"])
            results = json.loads(open(tmp + "/exec-results.jsonl").read())
            self.assertEqual(results["result"]["stdout"], "ok")

    def test_queue_caps_and_hostile_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(16):
                remote_exec.request_exec(tmp, "echo " + str(i))
            with self.assertRaises(ValueError):
                remote_exec.request_exec(tmp, "echo overflow")
            with self.assertRaises(ValueError):
                remote_exec.request_exec(tmp, "x" * 2001)
            with self.assertRaises(ValueError):
                remote_exec.request_exec(tmp, "x", target="mars")

    def test_harness_exec_routes_local_and_ui(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict("os.environ", {}, clear=False):
                import os
                os.environ.pop("HELIX_REMOTE_EXEC_AUTO", None)
                queued = harness_tools.execute_harness_tool(
                    "harness_exec", {"command": "dir", "target": "ui", "mode": "auto"},
                    state_dir=tmp, memory=None)
                self.assertEqual(queued["mode"], "ask")  # auto is operator opt-in
                self.assertEqual(queued["status"], "pending")

    def test_service_endpoints_gated_and_routed(self):
        from qwen_learning.service import ServiceApp
        from unittest.mock import Mock
        import tempfile as _tmp
        _dir = _tmp.mkdtemp()
        workflow = Mock()
        workflow.state_dir = _dir
        workflow.learner.snapshot.return_value = {"version": 0, "weights": {}}
        workflow.client.model = "test-model"
        workflow.client.base_url = "http://127.0.0.1:8091"
        app = ServiceApp(workflow, token="t")
        headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json", "X-Qwen-Token": "t"}
        status, ctype, raw = app.handle("POST", "/api/exec/request", headers,
                                        json.dumps({"command": "dir", "target": "ui", "mode": "ask"}).encode())
        self.assertEqual(status, 200)
        self.assertIn("id", json.loads(raw))
        status, ctype, raw = app.handle("GET", "/api/exec/poll?target=ui", {"Host": "127.0.0.1:8092", "X-Qwen-Token": "t"})
        self.assertEqual(status, 200)
        self.assertIsNotNone(json.loads(raw)["request"])
        status, _, _ = app.handle("GET", "/api/exec/poll?target=ui", {"Host": "127.0.0.1:8092"})
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main()
