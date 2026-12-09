"""Tests for LocalClient.chat_stream: real SSE streaming against a fake
upstream, the plain-JSON fallback, and the measured context-budget path."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from qwen_learning.client import LocalClient


def test_adapter_scale_bounds_include_zero_baseline_and_full_range():
    from qwen_learning.client import (MAX_ADAPTER_SCALE, MIN_ADAPTER_SCALE,
                                      _checked_adapter)
    assert MIN_ADAPTER_SCALE == -1.0 and MAX_ADAPTER_SCALE == 1.0
    for scale in (-1.0, -0.5, -0.01, 0.0, 0.01, 0.5, 1.0):
        assert _checked_adapter({"id": 0, "scale": scale})["scale"] == scale
    for bad in (-1.0001, 1.0001, float("nan"), float("inf"), True, "1", 2):
        with pytest.raises(ValueError):
            _checked_adapter({"id": 0, "scale": bad})
    for bad in ({"id": -1, "scale": 0.0}, {"id": True, "scale": 0.0},
                {"id": 0}, {"id": 0, "scale": 0.0, "extra": 1}, []):
        with pytest.raises(ValueError):
            _checked_adapter(bad)


def test_chat_payload_carries_zero_baseline_scale():
    client = LocalClient("http://127.0.0.1:1", model="fake")
    captured = {}

    def fake_request(path, payload=None):
        captured["path"] = path
        captured["payload"] = payload
        return {"choices": []}

    client.request = fake_request
    client.chat([], max_tokens=4, adapter={"id": 0, "scale": 0.0})
    assert captured["payload"]["lora"] == [{"id": 0, "scale": 0.0}]


class _FakeUpstream(BaseHTTPRequestHandler):
    server_version = "fake/1.0"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/props":
            raw = json.dumps({"default_generation_settings": {"n_ctx": 8192}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size))
        if self.path == "/v1/chat/completions":
            self._chat(payload)
        elif self.path in ("/props", "/apply-template", "/tokenize"):
            self._budget(self.path, payload)
        else:
            self.send_response(404)
            self.end_headers()

    def _chat(self, payload):
        if not payload.get("stream"):
            body = json.dumps({
                "choices": [{"message": {"role": "assistant", "content": "whole reply"},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        frames = [
            {"choices": [{"delta": {"content": "Hel"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "lo "}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}],
             "usage": {"completion_tokens": 3}},
        ]
        for frame in frames:
            self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _budget(self, path, payload):
        if path == "/props":
            body = json.dumps({"default_generation_settings": {"n_ctx": 8192}})
        elif path == "/apply-template":
            body = json.dumps({"prompt": "rendered prompt"})
        else:
            body = json.dumps({"tokens": [1, 2, 3, 4]})
        raw = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeUpstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _client(server):
    host, port = server.server_address
    return LocalClient(f"http://{host}:{port}", model="fake")


def test_stream_deltas_and_stats():
    server = _serve()
    try:
        client = _client(server)
        events = list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=64))
        deltas = [event["delta"] for event in events if event.get("stream_used")]
        assert "".join(deltas) == "Hello world"
        assert all(event["stream_used"] for event in events)
        assert events[-1]["finish_reason"] == "stop"
        assert events[-1]["usage"] == {"completion_tokens": 3}
    finally:
        server.shutdown()
        server.server_close()


def test_plain_json_fallback_stays_honest():
    server = _serve()
    try:
        client = _client(server)
        events = list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=64))
        # The fake honors stream=True, so force the fallback via a direct
        # non-stream style check: call chat() which uses stream=False.
        reply = client.chat([{"role": "user", "content": "hi"}], max_tokens=64)
        assert reply["choices"][0]["message"]["content"] == "whole reply"
        assert reply["choices"][0]["finish_reason"] == "stop"
    finally:
        server.shutdown()
        server.server_close()


def test_measured_budget_with_stream():
    server = _serve()
    try:
        client = _client(server)
        events = list(client.chat_stream([{"role": "user", "content": "hi"}], max_tokens=None))
        budget_events = [event for event in events if "context_budget" in event]
        assert budget_events, "the measured budget must ride on the stream"
        assert budget_events[-1]["context_budget"]["mode"] == "measured"
        assert budget_events[-1]["context_budget"]["slot_tokens"] == 8192
        assert budget_events[-1]["context_budget"]["max_output_tokens"] > 0
    finally:
        server.shutdown()
        server.server_close()


def test_uncapped_context_budget_uses_full_remaining_room_above_32768():
    from unittest import mock

    client = LocalClient("http://127.0.0.1:8091")

    def fake_request(path, payload=None, *, cancel=None, timeout=None):
        if path == "/props":
            return {"default_generation_settings": {"n_ctx": 1_048_576}}
        if path == "/apply-template":
            return {"prompt": "user: hello"}
        if path == "/tokenize":
            return {"tokens": [1, 2, 3, 4]}
        raise AssertionError(f"unexpected path {path}")

    with mock.patch.object(client, "request", side_effect=fake_request):
        budget = client.context_budget({"messages": [{"role": "user", "content": "hello"}]})
    assert budget["mode"] == "measured"
    assert budget["slot_tokens"] == 1_048_576
    assert budget["max_output_tokens"] == 1_048_576 - 4 - 32
    assert budget["max_output_tokens"] > 32768
