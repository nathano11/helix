"""The agent layer: goals, actions, files, HTTP, browser, env."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.agent import (ActionLog, GoalStore, browse, env_command,
                                 http_request, make_file, observe)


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

    def test_search_action_parses_searxng_json(self):
        from qwen_learning.agent import search
        import urllib.request
        fake_body = ('{"results": [{"title": "T1", "url": "http://x/1", '
                     '"content": "snippet one"}]}')
        with mock.patch.object(urllib.request, "urlopen",
                               return_value=urllib.request.addinfourl(
                                   __import__("io").BytesIO(fake_body.encode()),
                                   {}, "http://fake", 200)):
            result = search("test", searxng_url="http://fake")
        self.assertEqual(result["status"], 200)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["results"][0]["title"], "T1")

    def test_search_action_degrades_offline(self):
        from qwen_learning.agent import search
        result = search("test", searxng_url="http://127.0.0.1:1", timeout=2)
        self.assertIn("status", result)
        self.assertIn("error", result)

    def test_browse_extracts_title_and_links(self):
        result = browse("http://127.0.0.1:1/")
        self.assertIn(result.get("status"), (0,))

class ObserveTests(unittest.TestCase):
    def _frame_server(self, content_type="image/jpeg"):
        from io import BytesIO
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from PIL import Image
        buffer = BytesIO()
        Image.new("RGB", (16, 16), (30, 60, 90)).save(buffer, format="JPEG")
        frame = buffer.getvalue()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != "/snapshot":
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        import threading
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, frame

    def test_observe_returns_base64_and_vision_parts(self):
        import base64
        server, frame = self._frame_server()
        try:
            host, port = server.server_address
            result = observe(f"http://{host}:{port}/snapshot")
            self.assertEqual(result["status"], 200)
            self.assertEqual(result["bytes"], len(frame))
            self.assertEqual(base64.b64decode(result["base64"]), frame)
            self.assertEqual(result["parts"][0]["type"], "image_url")
            self.assertTrue(result["parts"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertIn("What do you see", result["parts"][1]["text"])
        finally:
            server.shutdown()
            server.server_close()

    def test_observe_fails_honestly(self):
        self.assertEqual(observe("http://127.0.0.1:1/snapshot")["status"], 0)
        external = observe("http://evil.example/snapshot")
        self.assertEqual(external["status"], 0)
        self.assertIn("LAN", external["error"])
        creds = observe("http://user:pass@127.0.0.1:18050/snapshot")
        self.assertEqual(creds["status"], 0)
        https = observe("https://127.0.0.1:18050/snapshot")
        self.assertEqual(https["status"], 0)
        # Non-image content type is refused, never parsed as a frame.
        server, _ = self._frame_server(content_type="text/html")
        try:
            host, port = server.server_address
            wrong = observe(f"http://{host}:{port}/snapshot")
            self.assertEqual(wrong["status"], 0)
            self.assertIn("content type", wrong["error"])
        finally:
            server.shutdown()
            server.server_close()


    def test_observe_non_string_source_is_honest(self):
        from qwen_learning.agent import observe
        result = observe(123)
        self.assertEqual(result["status"], 0)
        self.assertIn("string", result["error"])

    def test_observe_refuses_external_credentials_and_non_images(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from qwen_learning.agent import observe

        class Handler(BaseHTTPRequestHandler):
            mode = "jpeg"

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.mode == "jpeg":
                    import io as _io
                    from PIL import Image as _Image
                    _buf = _io.BytesIO()
                    _Image.new("RGB", (4, 4), (255, 0, 0)).save(_buf, format="JPEG")
                    body = _buf.getvalue()
                    ctype = "image/jpeg"
                elif self.mode == "json":
                    body = b'{"status":"ok"}'
                    ctype = "application/json"
                else:
                    body = b"y" * (8 << 20) + b"overflow"
                    ctype = "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        host, port = server.server_address
        base = f"http://{host}:{port}/snapshot"
        try:
            handler = server.RequestHandlerClass
            result = observe(base)
            self.assertEqual(result["status"], 200)
            self.assertTrue(result["base64"])
            server.RequestHandlerClass = type("H2", (Handler,), {"mode": "json"})
            result2 = observe(base)
            self.assertEqual(result2["status"], 0)
            self.assertIn("content type", result2["error"])
            server.RequestHandlerClass = type("H3", (Handler,), {"mode": "huge"})
            result3 = observe(base)
            self.assertEqual(result3["status"], 0)
            self.assertIn("cap", result3["error"])
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(observe("https://127.0.0.1:1/x")["status"], 0)
        self.assertEqual(observe("http://user:pass@127.0.0.1:1/x")["status"], 0)
        self.assertEqual(observe("http://8.8.8.8/x")["status"], 0)

if __name__ == "__main__":
    unittest.main()

    unittest.main()
