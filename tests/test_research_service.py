import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qwen_learning.research_scheduler import ResearchScheduler
from qwen_learning.service import ServiceApp


class ResearchServiceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)
        self.client = Mock()
        self.app = ServiceApp(SimpleNamespace(state_dir=self.path, client=self.client), token="token")
        self.headers = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "token",
                        "Content-Type": "application/json"}
        self.worker = self.app._get_research()
        self.addCleanup(self.worker.close)

    def post(self, **payload):
        code, _, raw = self.app.handle("POST", "/api/research", self.headers,
                                       json.dumps(payload).encode())
        return code, json.loads(raw)

    def get(self, path="/api/research"):
        code, _, raw = self.app.handle("GET", path, self.headers)
        return code, json.loads(raw)

    def phase(self, value):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.worker.status()["phase"] == value:
                return self.worker.status()
            time.sleep(0.01)
        self.fail(f"Expected {value}, got {self.worker.status()}")

    def test_status_and_query_are_read_only_and_authenticated(self):
        code, status = self.get()
        self.assertEqual((code, status["enabled"], status["running"]), (200, False, False))
        self.assertEqual(status["completed_cycles"], 0)
        self.assertEqual(self.get("/api/research?q=natural+history")[1]["notes"], [])
        self.assertEqual(list(self.path.iterdir()), [])
        for path in ("/api/research?q=a&q=b", "/api/research?unrelated=2",
                     "/api/research?q=" + "x" * 401):
            self.assertEqual(self.get(path)[0], 400)
        with patch.object(self.app, "_identity", return_value=None):
            self.assertEqual(self.get()[0], 401)
            self.assertEqual(self.post(op="start")[0], 401)
        with patch.object(self.app, "_identity", return_value={"role": "member"}):
            self.assertEqual(self.get()[0], 200)
            # Zero Operator Walls: signed-in accounts are not blocked by 403 operator walls
            self.assertEqual(self.post(op="stop")[0], 200)
        self.assertIsNone(self.worker.thread)

    def test_research_controls_bypass_busy_chat_and_cancel_pending_inference(self):
        entered = threading.Event()

        def step(topic, cancelled):
            entered.set()
            self.worker.engine.chat_fn([])

        with patch.object(self.worker.engine, "step", side_effect=step), self.app.lock:
            self.assertEqual(self.post(op="once", topic="ceramics")[0], 200)
            self.assertTrue(entered.wait(2))
            self.assertEqual(self.post(op="once")[0], 409)
            self.assertEqual(self.post(op="stop")[0], 200)
            self.phase("idle")
        self.client.chat.assert_not_called()
        self.assertFalse(self.worker.path.exists())

    def test_benchmark_calls_get_priority_and_once_never_arms_restart(self):
        entered = threading.Event()

        def step(topic, cancelled):
            entered.set()
            self.worker.engine.chat_fn([{"role": "user", "content": topic}])

        self.app.inference_busy.set()
        with patch.object(self.worker.engine, "step", side_effect=step):
            self.assertEqual(self.post(op="once", topic="navigation")[0], 200)
            self.assertTrue(entered.wait(2))
            self.client.chat.assert_not_called()
            self.app.inference_busy.clear()
            self.phase("idle")
        self.client.chat.assert_called_once_with([{"role": "user", "content": "navigation"}],
                                                  extra={"id_slot": 0})
        self.assertFalse(self.worker.path.exists())

    def test_resume_and_stop_persist_and_empty_future_seed(self):
        with patch.object(self.worker.engine, "step") as step:
            self.assertEqual(self.post(op="start", topic="archaeology", interval_seconds=10)[0], 200)
            self.phase("waiting")
            self.assertTrue(self.worker.status()["enabled"])
            self.assertEqual(step.call_args.args[0], "archaeology")
            self.assertEqual(self.post(op="start")[0], 200)
            self.assertEqual(step.call_count, 1)
            self.worker.close()
        fresh = ResearchScheduler(self.path, self.client.chat, lambda: False)
        self.addCleanup(fresh.close)
        with patch.object(fresh.engine, "step") as resumed:
            fresh.resume()
            deadline = time.monotonic() + 3
            while fresh.status()["phase"] != "waiting" and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(fresh.status()["phase"], "waiting")
            self.assertEqual(resumed.call_args.args, ("",))
            fresh.stop()
            fresh.close()
        final = ResearchScheduler(self.path, self.client.chat, lambda: False)
        final.resume()
        self.assertFalse(final.status()["enabled"])
        self.assertIsNone(final.thread)

    def test_failed_search_is_reported_and_continuous_worker_sleeps(self):
        with patch.object(self.worker.engine, "step", side_effect=ValueError("No search service")):
            self.assertEqual(self.post(op="start", interval_seconds=10)[0], 200)
            status = self.phase("backoff")
            self.assertEqual(status["last_error"], "No search service")
            self.assertGreater(status["next_cycle_at"], time.time() + 10)
            self.assertEqual(self.post(op="stop")[0], 200)
            self.phase("idle")

    def test_reject_bad_inputs_before_launch(self):
        for payload in ({"op": "bad"}, {"op": "once", "interval_seconds": 20},
                        {"op": "stop", "topic": "x"}, {"op": "once", "topic": "x"*401},
                        {"op": "once", "topic": 12}, {"op": "start", "interval_seconds": True},
                        {"op": "start", "interval_seconds": 9}, {"op": "start", "interval_seconds": 86401},
                        {"op": "once", "run": True}):
            with self.subTest(payload=payload):
                self.assertEqual(self.post(**payload)[0], 400)
        self.assertEqual(list(self.path.iterdir()), [])
