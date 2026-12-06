"""Job-progress SSE streaming and the audit HTTP surface."""
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from qwen_learning.service import ServiceApp


class JobStreamTests(unittest.TestCase):
    def setUp(self):
        self.workflow = Mock()
        self.workflow.learner.snapshot.return_value = {"version": 0, "weights": {}}
        self.workflow.learner.rollback.return_value = {"rolled_back": True}
        self.workflow.client.model = "m"
        self.workflow.client.base_url = "http://127.0.0.1:8091"
        self.workflow.run_job.return_value = {"receipt": {"status": "verified", "candidate": {"x": 6}}}
        self.app = ServiceApp(self.workflow, token="t")
        self.headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json",
                        "X-Qwen-Token": "t"}

    def call(self, path, value, headers=None):
        return self.app.handle("POST", path, headers or self.headers,
                               json.dumps(value).encode())

    def test_job_stream_emits_start_heartbeat_receipt_and_stats(self):
        def slow_job(job, **kwargs):
            time.sleep(0.3)
            return {"receipt": {"status": "verified", "candidate": {"x": 6}}}
        self.workflow.run_job = Mock(side_effect=slow_job)
        status, ctype, generator = self.call(
            "/api/job-stream", {"job": {"kind": "integer_factorization"}})
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", ctype)
        frames = "".join(generator)
        self.assertIn("event: start", frames)
        self.assertIn("event: receipt", frames)
        self.assertIn('"status": "verified"', frames)
        self.assertIn("event: stats", frames)
        self.workflow.run_job.assert_called_once()

    def test_job_stream_emits_error_event_when_the_job_fails(self):
        def bad_job(job, **kwargs):
            raise OSError("solver gone")
        self.workflow.run_job = Mock(side_effect=bad_job)
        status, ctype, generator = self.call("/api/job-stream", {"job": {}})
        self.assertEqual(status, 200)
        frames = "".join(generator)
        self.assertIn("event: error", frames)
        self.assertIn("solver gone", frames)
        self.assertNotIn("event: receipt", frames)

    def test_job_stream_holds_the_busy_lock_until_exhausted(self):
        def slow_job(job, **kwargs):
            time.sleep(0.3)
            return {"receipt": {"status": "verified"}}
        self.workflow.run_job = Mock(side_effect=slow_job)
        status, ctype, generator = self.call("/api/job-stream", {"job": {}})
        self.assertEqual(status, 200)
        first = next(generator)
        self.assertIn("event: start", first)
        # Stream open: the busy lock must reject other requests.
        self.assertEqual(self.call("/api/rollback", {})[0], 409)
        list(generator)
        self.assertFalse(self.app.lock.locked())
        self.assertEqual(self.call("/api/rollback", {})[0], 200)

    def test_job_stream_rejects_a_non_dict_job(self):
        status, ctype, raw = self.call("/api/job-stream", {"job": "code"})
        self.assertEqual(status, 400)
        self.assertIn("application/json", ctype)


class AuditSurfaceTests(unittest.TestCase):
    def test_audit_get_returns_tail_events_with_bounds_and_token(self):
        from qwen_learning.audit import append_audit
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            work = Workflow(tmp)
            app = ServiceApp(work, token="t")
            headers = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "t"}
            for index in range(5):
                append_audit(tmp, f"event{index}", {"i": index})
            status, ctype, raw = app.handle("GET", "/api/audit?tail=3", headers)
            self.assertEqual(status, 200)
            data = json.loads(raw)
            self.assertEqual(data["tail"], 3)
            self.assertEqual([e["event"] for e in data["events"]],
                             ["event2", "event3", "event4"])
            self.assertEqual(app.handle("GET", "/api/audit?tail=0", headers)[0], 400)
            self.assertEqual(app.handle("GET", "/api/audit?tail=1001", headers)[0], 400)
            self.assertEqual(app.handle("GET", "/api/audit?tail=abc", headers)[0], 400)
            self.assertEqual(app.handle("GET", "/api/audit", {"Host": "127.0.0.1:8092"})[0], 403)
        with tempfile.TemporaryDirectory() as tmp2:
            work2 = Workflow(tmp2)
            app2 = ServiceApp(work2, token="t")
            status, _, raw = app2.handle("GET", "/api/audit", headers)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["events"], [])  # honest empty trail

    def test_router_validation_hooks_the_audit_trail(self):
        from qwen_learning import router
        from qwen_learning.audit import read_audit
        with tempfile.TemporaryDirectory() as tmp:
            emb, experts = 4, 2
            a = [1.0, 0.0, 0.0, 0.0]
            b = [0.05, 0.0]
            content = router._gguf("qwen4test", "blk.0.ffn_gate_inp.weight", a, b)
            digest = hashlib.sha256(content).hexdigest()
            directory = Path(tmp) / "candidate-abcdef0123456789-00000001"
            directory.mkdir()
            (directory / "router.gguf").write_bytes(content)
            manifest = {
                "schema_version": 1, "tool_version": router.VERSION,
                "candidate_id": directory.name, "status": "candidate_only",
                "base": {"architecture": "qwen4test",
                         "tensor": "blk.0.ffn_gate_inp.weight",
                         "dimensions": [emb, experts]},
                "adapter": "router.gguf", "adapter_sha256": digest,
                "rank": 1, "alpha": 1.0, "layer": 0, "seed": 0,
                "provenance": "test", "feedback_receipt_ids": [],
                "requested_step_norm": 0.1,
                "manifest_path": str(directory / "manifest.json"),
                "adapter_path": str(directory / "router.gguf"),
            }
            (directory / "manifest.json").write_text(json.dumps(manifest))
            result = router.validate_candidate(str(directory / "manifest.json"),
                                               state_dir=tmp)
            self.assertTrue(result["integrity_verified"])
            self.assertFalse(result["activation_approved"])
            events = read_audit(tmp)
            self.assertEqual(events[-1]["event"], "router_candidate_validated")
            self.assertFalse(events[-1]["detail"]["activation_approved"])
            # Without state_dir the hook is a no-op and validation still works.
            again = router.validate_candidate(str(directory / "manifest.json"))
            self.assertTrue(again["integrity_verified"])


if __name__ == "__main__":
    unittest.main()
