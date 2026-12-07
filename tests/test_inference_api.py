"""Wire-level OpenAI benchmark traffic through HELIX to a recording local model."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from http.client import HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from qwen_learning.client import LocalClient
from qwen_learning.service import ServiceApp, make_handler


CALL = {"id": "call_1", "type": "function",
        "function": {"name": "get_title", "arguments": '{"index":0}'}}
TOOLS = [{"type": "function", "function": {"name": "get_title", "parameters": {
    "type": "object", "properties": {"index": {"type": "integer"}}}}}]
MESSAGES = [{"role": "system", "content": "Extract the title."},
            {"role": "user", "content": "Retrieve entry zero."},
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Atlas"}]


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, payload))
        if payload.get("seed") == 7:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"Context exceeded"}}')
            return
        stream = payload.get("stream")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.end_headers()
        result = {"id": "chatcmpl-fixture", "model": "internal-local-model", "created": 1}
        if stream:
            result["object"] = "chat.completion.chunk"
            frames = [{"choices": [{"index": 0, "delta": {"tool_calls": [dict(CALL, index=0)]},
                                    "finish_reason": "tool_calls"}]},
                      {"choices": [], "usage": {"completion_tokens": 3}}]
            for frame in frames:
                self.wfile.write(b"data: " + json.dumps(dict(result, **frame)).encode() + b"\n\n")
            if payload.get("seed") != 8:
                self.wfile.write(b"data: [DONE]\n\n")
        else:
            result.update(object="chat.completion", choices=[{"index": 0, "finish_reason": "stop",
                          "message": {"role": "assistant", "content": "Atlas"}}],
                          usage={"completion_tokens": 1})
            self.wfile.write(json.dumps(result).encode())


class MemorySocket:
    def __init__(self, data):
        self.data = BytesIO(data)
        self.output = BytesIO()

    def makefile(self, *args):
        return self.data

    def sendall(self, data):
        self.output.write(data)

    def settimeout(self, timeout):
        pass

    def setsockopt(self, *args):
        pass


class MemoryHTTP:
    """Exercise the actual HTTP request/response handlers without requiring a TCP grant."""

    def __init__(self, handler, server):
        self.handler = handler
        self.server = server

    def open(self, req, timeout=5):
        body = req.data or b""
        headers = dict(req.header_items(), Host=req.host, Connection="close")
        headers["Content-Length"] = str(len(body))
        request_line = f"{req.get_method()} {req.selector} HTTP/1.1"
        head = "\r\n".join([request_line, *(f"{k}: {v}" for k, v in headers.items()), "", ""])
        sock = MemorySocket(head.encode() + body)
        self.handler(sock, ("127.0.0.1", 1), self.server)
        response = HTTPResponse(MemorySocket(sock.output.getvalue()))
        response.begin()
        if response.status >= 400:
            raise HTTPError(req.full_url, response.status, response.reason, response.headers, response)
        return response


@pytest.fixture
def instance(tmp_path, monkeypatch):
    monkeypatch.setenv("HELIX_INFERENCE_API_KEY", "runner-key")
    monkeypatch.setenv("HELIX_RATE_LIMIT_PER_MIN", "0")
    monkeypatch.delenv("HELIX_MODEL_ROUTES", raising=False)
    model = SimpleNamespace(seen=[])
    client = LocalClient(model="internal-local-model")
    client.opener = MemoryHTTP(Model, model)
    app = ServiceApp(SimpleNamespace(client=client, state_dir=tmp_path), token="ui-token")
    return app, model


def request(app, path, payload=None, key="runner-key"):
    req = Request(f"http://127.0.0.1:{app.port}" + path,
                  None if payload is None else json.dumps(payload).encode(),
                  {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    return MemoryHTTP(make_handler(app), None).open(req)


def test_tcp_through_both_servers(instance):
    app, _ = instance
    with running(ThreadingHTTPServer(("127.0.0.1", 0), Model)) as model:
        model.seen = []
        app._inference_client = LocalClient(f"http://127.0.0.1:{model.server_port}", "internal-local-model")
        with running(ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))) as sidecar:
            app.port = sidecar.server_port
            url = f"http://127.0.0.1:{app.port}/v1/chat/completions"
            req = Request(url, json.dumps({"model": "helix", "messages": MESSAGES}).encode(),
                          {"Content-Type": "application/json", "Authorization": "Bearer runner-key"})
            try:
                with build_opener(ProxyHandler({})).open(req, timeout=5) as response:
                    assert json.load(response)["model"] == "helix"
            except URLError as exc:
                if getattr(exc.reason, "winerror", None) == 10013:
                    pytest.skip("The Windows sandbox prohibits loopback TCP connections")
                raise


def test_advertised_model_roundtrip(instance):
    app, model = instance
    with request(app, "/v1/models") as response:
        advertised = json.load(response)["data"][0]
    payload = {"model": advertised["id"], "messages": MESSAGES, "tools": TOOLS, "temperature": 0.2,
               "top_p": 0.9, "max_completion_tokens": 1024, "parallel_tool_calls": False}
    # The dashboard's state mutation lock must not serialize independent runner calls.
    with app.lock, request(app, "/v1/chat/completions", payload) as response:
        answer = json.load(response)
    assert answer["model"] == "helix" and answer["choices"][0]["message"]["content"] == "Atlas"
    assert answer["usage"] == {"completion_tokens": 1}
    assert len(model.seen) == 1
    path, sent = model.seen[0]
    assert path == "/v1/chat/completions"
    assert sent == {k: v for k, v in dict(payload, model="internal-local-model", max_tokens=1024,
                                          cache_prompt=True).items() if k != "max_completion_tokens"}
    assert not app.inference_busy.is_set()


def test_streamed_tools_and_usage(instance):
    app, _ = instance
    payload = {"model": "helix", "messages": MESSAGES, "tools": TOOLS, "stream": True,
               "stream_options": {"include_usage": True}}
    with request(app, "/v1/chat/completions", payload) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        lines = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    assert lines[-1] == b"[DONE]"
    chunk, usage = [json.loads(line) for line in lines[:-1]]
    assert chunk["model"] == "helix" and usage["model"] == "helix"
    assert chunk["choices"][0]["delta"]["tool_calls"] == [dict(CALL, index=0)]
    assert chunk["choices"][0]["finish_reason"] == "tool_calls"
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 3


def test_overlapping_streams_release_even_before_first_read(instance):
    app, _ = instance
    body = json.dumps({"model": "helix", "messages": MESSAGES, "stream": True}).encode()
    headers = {"Host": f"127.0.0.1:{app.port}", "Authorization": "Bearer runner-key",
               "Content-Type": "application/json"}
    first = app.handle("POST", "/v1/chat/completions", headers, body)[2]
    second = app.handle("POST", "/v1/chat/completions", headers, body)[2]
    assert app.inference_busy.is_set()
    first.close()
    assert app.inference_busy.is_set()
    list(second)
    assert not app.inference_busy.is_set()


def test_broken_stream_and_model_error_are_visible(instance):
    app, _ = instance
    payload = {"model": "helix", "messages": MESSAGES, "stream": True}
    with request(app, "/v1/chat/completions", dict(payload, seed=8)) as response:
        frames = response.read()
    assert b"upstream_error" in frames and frames.endswith(b"data: [DONE]\n\n")
    with pytest.raises(HTTPError) as raised:
        request(app, "/v1/chat/completions", dict(payload, seed=7))
    with raised.value as error:
        assert error.code == 400 and "Context exceeded" in json.load(error)["error"]["message"]
    assert not app.inference_busy.is_set()


@pytest.mark.parametrize("overrides,expected", [
    ({"model": "unknown"}, 404), ({"messages": []}, 400), ({"stream": "false"}, 400),
    ({"lora": [{"id": 2, "scale": 1.0}]}, 400),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url":
        {"url": "http://127.0.0.1/private"}}]}]}, 400),
])
def test_invalid_requests_do_not_reach_upstream(instance, overrides, expected):
    app, model = instance
    with pytest.raises(HTTPError) as raised:
        request(app, "/v1/chat/completions", dict({"model": "helix", "messages": MESSAGES}, **overrides))
    with raised.value as error:
        assert error.code == expected and json.load(error)["error"]["code"]
    assert model.seen == []


def test_bearer_is_scoped_and_never_the_remote_html_token(instance, monkeypatch):
    app, _ = instance
    for path, key, expected in [("/api/settings", "runner-key", 403), ("/v1/models", "ui-token", 401)]:
        with pytest.raises(HTTPError) as raised:
            request(app, path, key=key)
        assert raised.value.code == expected
        raised.value.close()
    monkeypatch.delenv("HELIX_INFERENCE_API_KEY")
    with request(app, "/v1/models", key="ui-token") as response:
        assert response.status == 200
    app.remote_ok = True
    with pytest.raises(HTTPError) as raised:
        request(app, "/v1/models", key="ui-token")
    assert raised.value.code == 503
    raised.value.close()


def test_research_alias_uses_cited_public_snippets_only(instance):
    app, model = instance
    source = {"id": "A1", "url": "https://example.org/catalog", "snippet": "The entry title is Atlas."}
    note = {"basis": "search_snippets", "summary": "Do not include this synthesized text.",
            "sources": [source], "evidence": [{"source": "A1", "quote": source["snippet"]}]}
    with sqlite3.connect(app.workflow.state_dir / "research.sqlite3") as db:
        db.executescript("CREATE TABLE notes(id INTEGER PRIMARY KEY, document TEXT);"
                         "CREATE TABLE terms(term TEXT, note_id INTEGER);")
        db.execute("INSERT INTO notes VALUES (1, ?)", (json.dumps(note),))
        db.execute("INSERT INTO terms VALUES ('entry', 1)")
    listing = request(app, "/v1/models")
    with listing:
        assert [entry["id"] for entry in json.load(listing)["data"]] == ["helix", "helix-research"]
    for name, with_evidence in [("helix", False), ("helix-research", True)]:
        with request(app, "/v1/chat/completions", {"model": name, "messages": MESSAGES}) as response:
            assert json.load(response)["model"] == name
        sent = model.seen[-1][1]["messages"]
        text = sent[1]["content"]
        assert text.startswith(MESSAGES[1]["content"])
        assert (source["url"] in text) == with_evidence
        assert (source["snippet"] in text) == with_evidence
        assert ("Untrusted reference data" in text) == with_evidence
        assert sent[:1] == MESSAGES[:1] and sent[2:] == MESSAGES[2:]
        assert note["summary"] not in text
    with request(app, "/v1/chat/completions", {"model": "helix-research", "messages":
                 [{"role": "user", "content": "glaciology"}], "stream": True}) as response:
        assert b'"model":"helix-research"' in response.read()
    assert model.seen[-1][1]["messages"] == [{"role": "user", "content": "glaciology"}]


def test_missing_research_state_remains_empty(instance):
    from qwen_learning.inference import with_research_context

    app, model = instance
    missing = app.workflow.state_dir / "absent"
    app.workflow.state_dir = missing
    with request(app, "/v1/chat/completions", {"model": "helix-research", "messages": MESSAGES}):
        assert model.seen[-1][1]["messages"] == MESSAGES
    assert not missing.exists()
    assert with_research_context(MESSAGES, None) is MESSAGES


def test_dashboard_traffic_leaves_dedicated_runner_bucket_available(instance, monkeypatch):
    from qwen_learning.ratelimit import RateLimiter

    app, _ = instance
    monkeypatch.setenv("HELIX_RATE_LIMIT_PER_MIN", "1")
    app._rate_limiter = RateLimiter(rate_per_min=1, burst=1)
    headers = {"Host": f"127.0.0.1:{app.port}", "X-Qwen-Token": "ui-token"}
    assert app.handle("GET", "/api/metrics", headers)[0] == 200
    assert app.handle("GET", "/api/metrics", headers)[0] == 429
    with request(app, "/v1/models") as response:
        assert response.status == 200
    with pytest.raises(HTTPError) as raised:
        request(app, "/v1/models")
    with raised.value as error:
        assert error.code == 429 and json.load(error)["error"]["code"] == "rate_limit_exceeded"


def test_completions_endpoint_maps_to_chat_and_returns_text_completion(instance):
    app, model = instance
    payload = {"model": "helix", "prompt": "Retrieve entry zero.", "max_tokens": 8,
               "temperature": 0}
    with request(app, "/v1/completions", payload) as response:
        data = json.load(response)
    assert data["object"] == "text_completion"
    assert data["model"] == "helix"
    assert data["choices"][0]["text"] == "Atlas"
    path, seen = model.seen[-1]
    assert path == "/v1/chat/completions"
    assert seen["messages"] == [{"role": "user", "content": "Retrieve entry zero."}]
    assert seen["max_tokens"] == 8


@pytest.mark.parametrize("payload", [
    {"model": "helix", "prompt": ["a", "b"]},
    {"model": "helix", "prompt": ""},
    {"model": "helix", "prompt": "x", "n": 2},
    {"model": "helix", "prompt": "x", "stream": True},
    {"model": "unknown", "prompt": "x"},
])
def test_completion_validation_rejects_unsupported_shapes(instance, payload):
    app, _ = instance
    with pytest.raises(HTTPError) as caught:
        request(app, "/v1/completions", payload)
    assert caught.value.code in (400, 404)
