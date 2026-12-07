"""Integration tests for the new service endpoints: chat-stream (SSE),
vision, MCP bridge, voice, live A/B, auto-flow commands, rate limiting,
service metrics, and the widened context budget."""
import base64
import json
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from qwen_learning.service import ServiceApp


def _tiny_png():
    from PIL import Image
    buffer = BytesIO()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(buffer, format="PNG")
    return buffer.getvalue()


class ServiceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.workflow = Mock()
        self.workflow.learner.snapshot.return_value = {"version": 0, "weights": {}}
        self.workflow.learner.rollback.return_value = {"rolled_back": True}
        self.workflow.client.model = "test-model"
        self.workflow.client.base_url = "http://127.0.0.1:8091"
        self.workflow.client.chat.return_value = {"choices": [{"message": {"content": "hello"}}]}
        self.workflow.run_job.return_value = {"receipt": {"status": "verified", "candidate": {"x": 6}}}
        self.workflow.run_prompt.return_value = {"receipt": {"status": "unsupported"}}
        self.workflow.run_auto.return_value = {"status": "answered", "answer": "ordinary answer"}
        self.app = ServiceApp(self.workflow, token="test-token")
        self.headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json",
                        "X-Qwen-Token": "test-token"}

    def call(self, path, value, headers=None):
        return self.app.handle("POST", path, headers or self.headers,
                               json.dumps(value).encode())

    def test_chat_stream_emits_delta_stats_and_usage_tokens(self):
        self.workflow.client.chat_stream = Mock(return_value=iter([
            {"delta": "Hel", "stream_used": True},
            {"delta": "lo world", "stream_used": True,
             "usage": {"completion_tokens": 2}, "finish_reason": "stop"},
        ]))
        status, ctype, generator = self.call(
            "/api/chat-stream", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", ctype)
        frames = "".join(generator)
        self.assertIn("event: start", frames)
        self.assertIn("event: delta\ndata: Hel", frames)
        self.assertIn("event: delta\ndata: lo world", frames)
        self.assertIn("event: stats", frames)
        self.assertIn('"tokens": 2', frames)
        self.assertIn('"stream_used": true', frames)
        self.workflow.client.chat_stream.assert_called_once()
        self.assertEqual(self.workflow.client.chat_stream.call_args.args[0],
                         [{"role": "user", "content": "hi"}])

    def test_chat_stream_intercepts_commands_without_upstream(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.workflow.state_dir = tmp
            self.workflow.client.chat_stream = Mock()
            status, ctype, generator = self.call(
                "/api/chat-stream", {"messages": [{"role": "user", "content": "/status"}]})
            self.assertEqual(status, 200)
            frames = "".join(generator)
            self.assertIn("event: command", frames)
            self.assertIn('"status": "command"', frames)
            self.assertNotIn("event: delta", frames)
            self.workflow.client.chat_stream.assert_not_called()

    def test_chat_stream_rejects_invalid_payload_eagerly_as_json_400(self):
        status, ctype, raw = self.call(
            "/api/chat-stream", {"messages": [{"role": "tool", "content": "x"}]})
        self.assertEqual(status, 400)
        self.assertIn("application/json", ctype)

    def test_vision_builds_multimodal_parts(self):
        encoded = base64.b64encode(_tiny_png()).decode()
        captured = {}

        def fake_chat(messages, **kwargs):
            captured["messages"] = messages
            return {"choices": [{"message": {"content": "a red square"}}]}

        self.workflow.client.chat = Mock(side_effect=fake_chat)
        status, ctype, raw = self.call(
            "/api/vision", {"prompt": "what do you see", "images": [encoded]})
        self.assertEqual(status, 200)
        result = json.loads(raw)
        self.assertTrue(result["vision"])
        self.assertEqual(result["choices"][0]["message"]["content"], "a red square")
        parts = captured["messages"][0]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(parts[1]["type"], "text")

    def test_vision_rejects_bad_base64_and_empty_images(self):
        status, _, _ = self.call("/api/vision", {"prompt": "x", "images": ["!!!not-base64!!!"]})
        self.assertEqual(status, 400)
        status, _, _ = self.call("/api/vision", {"prompt": "x", "images": []})
        self.assertEqual(status, 400)

    def test_vision_source_chains_observe_into_the_call(self):
        import base64
        from unittest.mock import patch
        png = _tiny_png()
        encoded = base64.b64encode(png).decode()
        captured = {}

        def fake_chat(messages, **kwargs):
            captured["messages"] = messages
            return {"choices": [{"message": {"content": "a camera frame"}}]}

        self.workflow.client.chat = Mock(side_effect=fake_chat)
        with patch("qwen_learning.agent.observe",
                   return_value={"status": 200, "source": "http://127.0.0.1:18050/snapshot",
                                 "base64": encoded}) as observe:
            status, ctype, raw = self.call(
                "/api/vision", {"prompt": "what is happening", "source": "http://127.0.0.1:18050/snapshot"})
        self.assertEqual(status, 200)
        result = json.loads(raw)
        self.assertTrue(result["vision"])
        self.assertEqual(result["vision_source"], "http://127.0.0.1:18050/snapshot")
        observe.assert_called_once_with("http://127.0.0.1:18050/snapshot")
        parts = captured["messages"][0]["content"]
        self.assertEqual(parts[0]["type"], "image_url")
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(parts[-1], {"type": "text", "text": "what is happening"})

    def test_vision_source_failures_are_honest_400s(self):
        from unittest.mock import patch
        with patch("qwen_learning.agent.observe",
                   return_value={"status": 0, "error": "vision source unreachable: boom"}):
            status, _, raw = self.call(
                "/api/vision", {"prompt": "x", "source": "http://127.0.0.1:1/snapshot"})
        self.assertEqual(status, 400)
        self.assertIn("vision source", json.loads(raw)["error"])
        status, _, _ = self.call("/api/vision", {"prompt": "x", "source": 12345})
        self.assertEqual(status, 400)

    def test_mcp_bridge_lists_seven_tools_and_reports_jsonrpc_errors(self):
        status, ctype, raw = self.call(
            "/api/mcp", {"request": {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}})
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(raw)["result"]["tools"]), 7)
        status, _, raw = self.call(
            "/api/mcp", {"request": {"jsonrpc": "2.0", "id": 2, "method": "no/such"}})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["error"]["code"], -32601)
        status, _, raw = self.call(
            "/api/mcp", {"request": [{"jsonrpc": "2.0", "id": 3, "method": "ping"}]})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["responses"][0]["result"], {})

    def test_voice_transcribe_routes_base64_audio(self):
        audio = bytes(range(0, 100))
        with patch("qwen_learning.voice.transcribe",
                   return_value={"ok": True, "text": "hello there"}) as transcribe:
            status, ctype, raw = self.call(
                "/api/voice/transcribe", {"audio_base64": base64.b64encode(audio).decode()})
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(raw)["text"], "hello there")
            transcribe.assert_called_once_with(audio)
        status, _, _ = self.call("/api/voice/transcribe", {"audio_base64": "not base64!!"})
        self.assertEqual(status, 400)

    def test_voice_speak_returns_wav_and_maps_tts_failure_to_400(self):
        with patch("qwen_learning.voice.speak", return_value=b"RIFF...wav") as speak:
            status, ctype, raw = self.call("/api/voice/speak", {"text": "hi"})
            self.assertEqual(status, 200)
            result = json.loads(raw)
            self.assertEqual(result["format"], "wav")
            self.assertEqual(base64.b64decode(result["audio_base64"]), b"RIFF...wav")
            speak.assert_called_once_with("hi")
        with patch("qwen_learning.voice.speak", side_effect=RuntimeError("no tts daemon")):
            status, _, raw = self.call("/api/voice/speak", {"text": "hi"})
            self.assertEqual(status, 400)
            self.assertIn("TTS", json.loads(raw)["error"])

    def test_rate_limit_returns_429_after_burst(self):
        from qwen_learning.ratelimit import RateLimiter
        self.app._rate_limiter = RateLimiter(rate_per_min=1, burst=2)
        self.assertEqual(self.call("/api/rollback", {})[0], 200)
        self.assertEqual(self.call("/api/rollback", {})[0], 200)
        status, _, raw = self.call("/api/rollback", {})
        self.assertEqual(status, 429)
        self.assertIn("Rate limit", json.loads(raw)["error"])

    def test_metrics_endpoints_expose_service_counters(self):
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            app = ServiceApp(Workflow(tmp), token="test-token")
            app.handle("POST", "/api/rollback", self.headers, b"{}")
            status, ctype, raw = app.handle("GET", "/api/metrics", self.headers)
            self.assertEqual(status, 200)
            counters = json.loads(raw)
            self.assertGreater(counters.get("requests_total", 0), 0)
            self.assertGreater(counters.get("requests_api_rollback", 0), 0)
            status, ctype, raw = app.handle("GET", "/metrics", self.headers)
            self.assertIn(b"helix_service_requests_total", raw)

    def test_live_ab_assigns_and_scores_verified_jobs(self):
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "ab-policy.json").write_text(json.dumps({
                "version": "live-ab-v1", "experiment": "exp-test", "epsilon": 0.0,
                "burn_in": 0,
                "policies": {"A": {"weights": {}, "trials": 0, "wins": 0.0},
                             "B": {"weights": {}, "trials": 0, "wins": 0.0}}}))
            work = Workflow(tmp)
            work.run_job = Mock(return_value={"receipt": {"status": "verified",
                                                          "verification": {"passed": True}}})
            app = ServiceApp(work, token="test-token")
            with patch.dict(os.environ, {"HELIX_AB_EXPERIMENT": "exp-test"}):
                status, ctype, raw = app.handle(
                    "POST", "/api/job", self.headers,
                    json.dumps({"job": {"kind": "integer_factorization", "n": 100}}).encode())
            self.assertEqual(status, 200)
            result = json.loads(raw)
            self.assertIn(result["ab_policy"], {"A", "B"})
            policy = json.loads((Path(tmp) / "ab-policy.json").read_text())
            total = policy["policies"]["A"]["trials"] + policy["policies"]["B"]["trials"]
            wins = policy["policies"]["A"]["wins"] + policy["policies"]["B"]["wins"]
            self.assertEqual(total, 1)
            self.assertEqual(wins, 1.0)

    def test_auto_flow_executes_safe_commands_and_refuses_the_rest(self):
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            work = Workflow(tmp)
            work.run_auto = Mock(return_value={"status": "answered",
                                               "answer": "running /status, /brain and /act"})
            app = ServiceApp(work, token="test-token")
            status, ctype, raw = app.handle(
                "POST", "/api/auto", self.headers, json.dumps({"prompt": "x"}).encode())
            self.assertEqual(status, 200)
            commands = json.loads(raw)["auto_commands"]
            self.assertEqual([c["command"] for c in commands],
                             ["/status", "/brain", "/act"])
            self.assertTrue(all("result" in c for c in commands[:2]))
            self.assertIn("refused", commands[2])

    def test_context_budget_widens_chat_caps_when_configured(self):
        with patch.dict(os.environ, {"HELIX_MODEL_MAX_CONTEXT_TOKENS": "1048576"}):
            status, _, _ = self.call("/api/chat", {"messages": [{"role": "user", "content": "hi"}] * 40})
            self.assertEqual(status, 200)
            status, _, _ = self.call("/api/chat", {"messages": [{"role": "user", "content": "x" * 600001}]})
            self.assertEqual(status, 200)
        status, _, _ = self.call("/api/chat", {"messages": [{"role": "user", "content": "hi"}] * 40})
        self.assertEqual(status, 200)  # full 1M-context policy: no message-count cap

    def test_serve_cli_accepts_host_and_token(self):
        from qwen_learning.__main__ import build_parser
        parser = build_parser()
        args = parser.parse_args(["serve", "--host", "0.0.0.0",
                                  "--port", "8094", "--token", "t"])
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.host, "0.0.0.0")
        self.assertEqual(args.port, 8094)
        self.assertEqual(args.token, "t")

    def test_tools_catalog_and_doc_endpoints(self):
        status, ctype, raw = self.app.handle("GET", "/api/tools", self.headers)
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(raw)["tools"]), 7)
        status, ctype, raw = self.call("/api/tool-doc", {"kind": "sat"})
        self.assertEqual(status, 200)
        self.assertIn("clause", json.loads(raw)["doc"])
        self.assertEqual(self.call("/api/tool-doc", {"kind": "nope"})[0], 400)
        status, _, _ = self.app.handle("GET", "/api/tools",
                                       self.headers | {"X-Qwen-Token": "wrong"})
        self.assertEqual(status, 403)

    def test_stream_lock_releases_on_generator_close(self):
        self.workflow.client.chat_stream = Mock(return_value=iter([
            {"delta": "Hel", "stream_used": True},
            {"delta": "lo", "stream_used": True, "finish_reason": "stop"},
        ]))
        status, ctype, generator = self.call(
            "/api/chat-stream", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        next(generator)  # open the stream
        self.assertEqual(self.call("/api/rollback", {})[0], 409)
        generator.close()  # client disconnects: the guarded finally frees the lock
        self.assertFalse(self.app.lock.locked())
        self.assertEqual(self.call("/api/rollback", {})[0], 200)

    def test_auto_safe_gate_allows_learning_not_mutation(self):
        from qwen_learning.autocommands import allowed_in_auto
        for command in ("/learn", "/status", "/brain", "/policy", "/dataset",
                        "/bench", "/tools", "/tool", "/memory", "/quantum",
                        "/prompt", "/tune", "/grade", "/search"):
            self.assertTrue(allowed_in_auto(command), command)
        for command in ("/clear", "/compact", "/goals", "/act", "/help"):
            self.assertFalse(allowed_in_auto(command), command)

    def test_tool_doc_endpoint_keeps_csrf_guard(self):
        headers = self.headers | {"Origin": "https://untrusted.test"}
        status, _, _ = self.app.handle("POST", "/api/tool-doc", headers,
                                       json.dumps({"kind": "sat"}).encode())
        self.assertEqual(status, 403)

    def test_stream_holds_the_busy_lock_until_exhausted(self):
        self.workflow.client.chat_stream = Mock(return_value=iter([
            {"delta": "Hel", "stream_used": True},
            {"delta": "lo", "stream_used": True, "finish_reason": "stop"},
        ]))
        status, ctype, generator = self.call(
            "/api/chat-stream", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", ctype)
        first = next(generator)
        self.assertIn("event: start", first)
        self.assertIn("event: delta", next(generator))
        # The stream is open: the busy lock must be held.
        self.assertEqual(self.call("/api/rollback", {})[0], 409)
        # Exhausting the stream releases the lock.
        list(generator)
        self.assertFalse(self.app.lock.locked())
        self.assertEqual(self.call("/api/rollback", {})[0], 200)

    def test_chat_model_field_requires_an_armed_router(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import Mock, patch
        # Unarmed: the model field is a strict-protocol 400.
        status, _, _ = self.call("/api/chat", {"messages": [{"role": "user", "content": "hi"}], "model": "wanted"})
        self.assertEqual(status, 400)
        # Armed: the request routes to the resolved upstream client.
        with tempfile.TemporaryDirectory() as tmp:
            routes = Path(tmp) / "routes.json"
            routes.write_text(json.dumps({
                "rules": [{"match": {"model": "wanted"},
                           "upstream": {"base_url": None, "model": "other-model"}}],
                "default": {"base_url": None, "model": None}}))
            captured = {}
            class FakeClient:
                def __init__(self, base, model):
                    captured["base"], captured["model"] = base, model
                def chat(self, messages, **kwargs):
                    return {"choices": [{"message": {"content": "routed reply"}}]}
            with patch("qwen_learning.client.LocalClient", FakeClient),                  patch.dict(os.environ, {"HELIX_MODEL_ROUTES": str(routes)}):
                app = ServiceApp(self.workflow, token="test-token")
                status, ctype, raw = app.handle(
                    "POST", "/api/chat", self.headers,
                    json.dumps({"messages": [{"role": "user", "content": "hi"}], "model": "wanted"}).encode())
                self.assertEqual(status, 200)
                self.assertEqual(captured["model"], "other-model")
                self.assertEqual(captured["base"], "http://127.0.0.1:8091")
                self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "routed reply")

    def test_agent_observe_action_routes_through_the_service(self):
        import tempfile as _tempfile
        with _tempfile.TemporaryDirectory() as tmpdir:
            self.workflow.state_dir = tmpdir
            self._agent_observe_routing_checks()
        # Restore the Mock attr for the remaining tests.
        self.workflow.state_dir = Mock()

    def _agent_observe_routing_checks(self):
        with patch("qwen_learning.agent.observe",
                   return_value={"status": 200, "bytes": 10, "base64": "QUJD",
                                 "parts": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}},
                                           {"type": "text", "text": "What do you see in this frame?"}]}) as obs:
            status, ctype, raw = self.call(
                "/api/agent/action", {"action": "observe", "args": {}})
            self.assertEqual(status, 200)
            result = json.loads(raw)
            self.assertEqual(result["record"]["outcome"], "ok")
            self.assertEqual(result["result"]["status"], 200)
            obs.assert_called_once_with("")
        with patch("qwen_learning.agent.observe",
                   return_value={"status": 0, "error": "vision source unreachable: boom"}) as obs:
            status, ctype, raw = self.call(
                "/api/agent/action", {"action": "observe", "args": {"source": "http://127.0.0.1:18050/snapshot"}})
            self.assertEqual(status, 200)
            result = json.loads(raw)
            self.assertEqual(result["record"]["outcome"], "error")
            self.assertIn("boom", result["result"]["error"])
            obs.assert_called_once_with("http://127.0.0.1:18050/snapshot")

    def test_projects_endpoints_are_token_gated_and_validated(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"HELIX_INSTANCES_ROOT": str(Path(tmp) / "root")}):
                # Token required.
                status, _, raw = self.app.handle("GET", "/api/projects",
                                                 {"Host": "127.0.0.1:8092"})
                self.assertEqual(status, 403)
                # List shows the builtin helix instance.
                status, ctype, raw = self.app.handle("GET", "/api/projects", self.headers)
                self.assertEqual(status, 200)
                listed = json.loads(raw)
                self.assertEqual(listed["active"], "helix")
                self.assertTrue(any(i.get("name") == "helix" for i in listed["instances"]))
                # Create a fresh blank instance.
                status, _, raw = self.call("/api/projects",
                    {"op": "create", "name": "mason",
                     "folder_scopes": [str(Path(tmp) / "docs")], "access_mode": "full"})
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(raw)["instance"]["name"], "mason")
                # Selecting an unknown instance is an honest 400.
                status, _, raw = self.call("/api/projects", {"op": "select", "name": "nope"})
                self.assertEqual(status, 400)
                # Selecting the fresh instance succeeds and reports its state dir.
                status, _, raw = self.call("/api/projects", {"op": "select", "name": "mason"})
                self.assertEqual(status, 200)
                selected = json.loads(raw)
                self.assertEqual(selected["selected"], "mason")
                self.assertIn("mason-state", selected["state_dir"])
                # Bad access modes and names are 400s.
                self.assertEqual(self.call("/api/projects",
                    {"op": "create", "name": "bad-mode", "access_mode": "sometimes"})[0], 400)
                self.assertEqual(self.call("/api/projects",
                    {"op": "create", "name": "UPPER"})[0], 400)

    def test_status_advertises_service_capabilities(self):
        status, ctype, raw = self.app.handle("GET", "/api/status", self.headers)
        self.assertEqual(status, 200)
        service = json.loads(raw)["service"]
        self.assertTrue(service["streaming"] and service["vision"]
                        and service["voice"] and service["mcp"])
        self.assertIn("max_context_tokens", service)


    def test_armed_router_routes_chat_to_the_resolved_upstream(self):
        import json as _json
        import tempfile as _tempfile
        import threading as _threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from pathlib import Path as _Path
        from unittest.mock import patch as _patch

        class _Model(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                size = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(size)
                raw = _json.dumps({"choices": [{"message": {"content": "routed hello"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
        _threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            host, port = server.server_address
            with _tempfile.TemporaryDirectory() as tmp:
                routes = _Path(tmp) / "routes.json"
                routes.write_text(_json.dumps({
                    "rules": [{"match": {"model": "wanted"},
                               "upstream": {"base_url": f"http://{host}:{port}",
                                           "model": "wanted"}}],
                    "default": {}}))
                with _patch.dict(os.environ, {"HELIX_MODEL_ROUTES": str(routes)}):
                    app = ServiceApp(self.workflow, token="test-token")
                    status, ctype, raw = app.handle(
                        "POST", "/api/chat", self.headers,
                        _json.dumps({"messages": [{"role": "user", "content": "hi"}],
                                     "model": "wanted"}).encode())
                self.assertEqual(status, 200)
                body = _json.loads(raw)
                self.assertEqual(body["choices"][0]["message"]["content"], "routed hello")
                self.workflow.client.chat.assert_not_called()
        finally:
            server.shutdown()
            server.server_close()

    def test_webhook_fires_sanitized_receipt_on_job(self):
        import json as _json
        import threading as _threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from unittest.mock import patch as _patch

        class _Sink(BaseHTTPRequestHandler):
            hits = []

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                size = int(self.headers.get("Content-Length", "0"))
                type(self).hits.append(_json.loads(self.rfile.read(size)))
                raw = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Sink)
        _threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            host, port = server.server_address
            self.workflow.run_job.return_value = {
                "receipt": {"status": "verified", "kind": "integer_factorization",
                            "arm": {"strategy": "wheel_trial"},
                            "cost": {"verified_evaluations": 42}}}
            with _patch.dict(os.environ, {"HELIX_WEBHOOK_URLS": f"http://{host}:{port}"}):
                status, ctype, raw = self.call("/api/job", {"job": {"kind": "integer_factorization"}})
            self.assertEqual(status, 200)
            self.assertEqual(len(_Sink.hits), 1)
            body = _Sink.hits[0]
            self.assertEqual(body["event"], "job_receipt")
            self.assertEqual(body["payload"]["status"], "verified")
            self.assertEqual(body["payload"]["strategy"], "wheel_trial")
            self.assertNotIn("token", body["payload"])
            self.assertNotIn("receipt", body["payload"])
        finally:
            server.shutdown()
            server.server_close()

    def test_audit_endpoint_surface(self):
        from qwen_learning.audit import append_audit
        from qwen_learning.workflow import Workflow
        with tempfile.TemporaryDirectory() as tmp:
            work = Workflow(tmp)
            app = ServiceApp(work, token="test-token")
            headers = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "test-token"}
            append_audit(tmp, "weight_update_accepted", {"layer": "study"})
            status, ctype, raw = app.handle("GET", "/api/audit", headers)
            self.assertEqual(status, 200)
            events = json.loads(raw)["events"]
            self.assertEqual(events[-1]["event"], "weight_update_accepted")
            self.assertEqual(app.handle("GET", "/api/audit",
                                        {"Host": "127.0.0.1:8092"})[0], 403)

if __name__ == "__main__":
    unittest.main()
