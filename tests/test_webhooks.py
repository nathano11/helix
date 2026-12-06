"""Webhooks: sanitized payloads, one retry, silent failure, off by default."""
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from qwen_learning import webhooks


class _Sink(BaseHTTPRequestHandler):
    hits = []
    fail_first = False
    attempts = 0

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size))
        type(self).attempts += 1
        if self.fail_first and type(self).attempts == 1:
            self.send_response(500)
            self.end_headers()
            return
        type(self).hits.append(payload)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        raw = b"{}"
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _serve(fail_first=False):
    handler = type("Sink", (_Sink,), {"hits": [], "fail_first": fail_first, "attempts": 0})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, handler


class WebhookTests(unittest.TestCase):
    def test_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(webhooks.urls(), [])
            webhooks.notify("e", {})  # no targets: silent no-op

    def test_posts_sanitized_payload(self):
        server, handler = _serve()
        try:
            host, port = server.server_address
            with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                webhooks.notify("job_receipt", {"status": "verified", "token": "SECRET",
                                                "receipt": {"everything": 1},
                                                "prompt": "leak me", "kind": "f"})
            self.assertEqual(len(handler.hits), 1)
            body = handler.hits[0]
            self.assertEqual(body["event"], "job_receipt")
            self.assertEqual(body["payload"], {"status": "verified", "kind": "f"})
            self.assertNotIn("token", body["payload"])
            self.assertNotIn("receipt", body["payload"])
        finally:
            server.shutdown()
            server.server_close()

    def test_one_retry_then_success(self):
        server, handler = _serve(fail_first=True)
        try:
            host, port = server.server_address
            with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                webhooks.notify("e", {"a": 1})
            self.assertEqual(len(handler.hits), 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_always_failing_target_is_silent(self):
        server, handler = _serve(fail_first=True)
        try:
            host, port = server.server_address
            server.shutdown()
            server.server_close()
            with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                webhooks.notify("e", {"a": 1})  # connection refused twice: never raises
        finally:
            pass


    def test_nested_secret_keys_are_dropped_at_any_depth(self):
        payload = {"ok": 1, "nested": {"token": "SECRET", "deep": {"prompt": "leak"},
                                        "list": [{"content": "drop"}, {"fine": 2}]}}
        clean = webhooks.sanitize(payload)
        self.assertEqual(clean["nested"]["deep"], {})
        self.assertEqual(clean["nested"]["list"], [{"fine": 2}])
        self.assertNotIn("token", str(clean))
        self.assertNotIn("prompt", str(clean))

    def test_deep_nesting_truncates_instead_of_blowing_up(self):
        payload = {"a": {"a": {"a": {"a": {"a": {"a": {"a": {"a": {"a": {"a": 1}}}}}}}}}}
        clean = webhooks.sanitize(payload)
        self.assertIsNotNone(clean)
        self.assertIn("[truncated]", str(clean))

    def test_oversized_payload_is_replaced_by_a_truncated_flag(self):
        server, handler = _serve()
        try:
            host, port = server.server_address
            with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                webhooks.notify("big", {"blob": "x" * 200000})
            self.assertEqual(len(handler.hits), 1)
            # The string cap fires first: values are truncated in place.
            blob = handler.hits[0]["payload"]["blob"]
            self.assertLessEqual(len(blob), 2048 + 3)
            self.assertTrue(blob.endswith("..."))
        finally:
            server.shutdown()
            server.server_close()

    def test_many_key_payload_hits_the_body_cap(self):
        server, handler = _serve()
        try:
            host, port = server.server_address
            huge = {"k" + str(i): "v" * 5000 for i in range(40)}
            with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                webhooks.notify("huge", huge)
            self.assertEqual(len(handler.hits), 1)
            self.assertTrue(handler.hits[0]["payload"].get("truncated"))
        finally:
            server.shutdown()
            server.server_close()

    def test_notify_from_two_threads_is_safe(self):
        server, handler = _serve()
        try:
            host, port = server.server_address
            with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                errors = []
                def worker():
                    try:
                        for _ in range(5):
                            webhooks.notify("t", {"n": 1})
                    except Exception as exc:  # pragma: no cover
                        errors.append(exc)
                threads = [threading.Thread(target=worker) for _ in range(2)]
                for thread in threads: thread.start()
                for thread in threads: thread.join()
                self.assertEqual(errors, [])
                self.assertEqual(len(handler.hits), 10)
        finally:
            server.shutdown()
            server.server_close()

    def test_malformed_urls_are_skipped_silently(self):
        with mock.patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": "not-a-url,ftp://x,http://"}):
            webhooks.notify("e", {"a": 1})  # never raises

if __name__ == "__main__":
    unittest.main()
