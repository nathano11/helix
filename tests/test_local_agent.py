"""Tests for scripts/local_agent.py. All servers are in-process loopback fakes."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_MOD_PATH = Path(__file__).resolve().parents[1] / "scripts" / "local_agent.py"
_spec = importlib.util.spec_from_file_location("local_agent", _MOD_PATH)
assert _spec and _spec.loader
la = importlib.util.module_from_spec(_spec)
sys.modules["local_agent"] = la
_spec.loader.exec_module(la)

LocalAgentError = la.LocalAgentError

OPENAI_OK = {
    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
}
ROUTER_OK = {
    "content": [{"type": "thinking", "thinking": "pondering"}, {"type": "text", "text": "final"}],
    "usage": {"input_tokens": 7, "output_tokens": 3},
    "stop_reason": "end_turn",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (la.ENV_BACKENDS, la.ENV_ROUTER, la.ENV_API_KEY):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def serve():
    """Factory: serve(payload, status=200) -> (base_url, requests). Requests are
    (path, lowercased-header dict, parsed JSON body) tuples."""
    servers: list[ThreadingHTTPServer] = []

    def _make(payload: Any, status: int = 200) -> tuple[str, list[tuple[str, dict, Any]]]:
        seen: list[tuple[str, dict, Any]] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = raw.decode("utf-8", "replace")
                seen.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{srv.server_address[1]}", seen

    yield _make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def dead_url() -> str:
    """URL of a loopback port that was just closed (connection refused)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


def test_direct_success_receipt(serve) -> None:
    url, seen = serve(OPENAI_OK)
    r = la.ask_local("say hi", router=None, backends=[url])
    assert r["text"] == "hello"
    assert r["mode"] == "direct"
    assert r["backend"] == url
    assert r["input_tokens"] == 5 and r["output_tokens"] == 2
    assert r["prompt_sha256"] == hashlib.sha256("say hi".encode()).hexdigest()
    assert r["response_sha256"] == hashlib.sha256(b"hello").hexdigest()
    assert r["attempts"] == []
    assert isinstance(r["latency_s"], float)
    assert seen[0][0] == "/v1/chat/completions"


def test_failover_on_http_500(serve) -> None:
    bad, _ = serve({"error": "boom"}, status=500)
    good, _ = serve(OPENAI_OK)
    r = la.ask_local("q", router=None, backends=[bad, good])
    assert r["backend"] == good
    assert len(r["attempts"]) == 1
    assert r["attempts"][0]["url"] == bad
    assert "500" in r["attempts"][0]["error"]


def test_failover_on_closed_port(serve) -> None:
    dead = dead_url()
    good, _ = serve(OPENAI_OK)
    r = la.ask_local("q", router=None, backends=[dead, good], timeout=3)
    assert r["backend"] == good
    assert r["attempts"][0]["url"] == dead


def test_failover_on_malformed_body(serve) -> None:
    bad, _ = serve("not an object")  # valid JSON, wrong shape
    good, _ = serve(OPENAI_OK)
    r = la.ask_local("q", router=None, backends=[bad, good])
    assert r["backend"] == good
    assert r["attempts"][0]["url"] == bad


def test_router_failure_falls_back_to_direct(serve) -> None:
    router, _ = serve({"error": "x"}, status=502)
    good, _ = serve(OPENAI_OK)
    r = la.ask_local("q", router=router, backends=[good])
    assert r["mode"] == "direct"
    assert r["attempts"][0]["url"] == router


def test_router_path_hides_thinking_by_default(serve) -> None:
    router, seen = serve(ROUTER_OK)
    r = la.ask_local("q", router=router, backends=[])
    assert r["mode"] == "router"
    assert r["text"] == "final"
    assert r["input_tokens"] == 7 and r["output_tokens"] == 3
    assert "thinking" not in r
    path, headers, body = seen[0]
    assert path == "/v1/messages"
    assert body["model"] == "helix-local"
    assert "x-api-key" not in headers

    r2 = la.ask_local("q", router=router, backends=[], show_thinking=True)
    assert r2["thinking"] == "pondering"


def test_router_sends_api_key_only_when_set(serve, monkeypatch: pytest.MonkeyPatch) -> None:
    router, seen = serve(ROUTER_OK)
    monkeypatch.setenv(la.ENV_API_KEY, "secret-123")
    r = la.ask_local("q", router=router, backends=[])
    assert seen[0][1]["x-api-key"] == "secret-123"
    assert "secret-123" not in json.dumps(r)


def test_think_tags_split_from_direct_content(serve) -> None:
    url, _ = serve({"choices": [{"message": {"content": "<think>plan</think>\n\nanswer"}}]})
    r = la.ask_local("q", router=None, backends=[url])
    assert r["text"] == "answer"
    assert "thinking" not in r

    r2 = la.ask_local("q", router=None, backends=[url], show_thinking=True)
    assert r2["thinking"] == "plan"


def test_reasoning_content_ignored_by_default(serve) -> None:
    url, _ = serve({"choices": [{"message": {"content": "answer", "reasoning_content": "hidden"}}]})
    r = la.ask_local("q", router=None, backends=[url])
    assert r["text"] == "answer"
    assert "hidden" not in json.dumps(r)
    assert "thinking" not in r

    r2 = la.ask_local("q", router=None, backends=[url], show_thinking=True)
    assert r2["thinking"] == "hidden"


@pytest.mark.parametrize("use_router", [False, True])
def test_max_tokens_zero_omits_field(serve, use_router: bool) -> None:
    if use_router:
        url, seen = serve(ROUTER_OK)
        la.ask_local("q", router=url, backends=[], max_tokens=0)
    else:
        url, seen = serve(OPENAI_OK)
        la.ask_local("q", router=None, backends=[url], max_tokens=0)
    assert "max_tokens" not in seen[0][2]


@pytest.mark.parametrize("use_router", [False, True])
def test_max_tokens_positive_is_sent(serve, use_router: bool) -> None:
    if use_router:
        url, seen = serve(ROUTER_OK)
        la.ask_local("q", router=url, backends=[], max_tokens=64)
    else:
        url, seen = serve(OPENAI_OK)
        la.ask_local("q", router=None, backends=[url], max_tokens=64)
    assert seen[0][2]["max_tokens"] == 64


def test_all_backends_fail_raises(serve) -> None:
    bad, _ = serve({"error": "boom"}, status=500)
    dead = dead_url()
    with pytest.raises(LocalAgentError) as exc:
        la.ask_local("q", router=None, backends=[bad, dead], timeout=3)
    assert len(exc.value.attempts) == 2
    assert [a["url"] for a in exc.value.attempts] == [bad, dead]


def test_cli_all_failed_exit_3(capsys: pytest.CaptureFixture[str]) -> None:
    dead = dead_url()
    code = la.main(["hi", "--no-router", "--backends", dead, "--timeout", "3"])
    assert code == 3
    assert dead in capsys.readouterr().err


def test_cli_stdin_prompt(serve, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    url, seen = serve(OPENAI_OK)
    monkeypatch.setattr(sys, "stdin", io.StringIO("from stdin"))
    code = la.main(["-", "--no-router", "--backends", url])
    assert code == 0
    assert capsys.readouterr().out.strip() == "hello"
    assert "from stdin" in seen[0][2]["messages"][-1]["content"]


def test_cli_json_receipt(serve, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    url, _ = serve(OPENAI_OK)
    monkeypatch.setattr(sys, "stdin", io.StringIO("from stdin"))
    assert la.main(["-", "--no-router", "--backends", url, "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["text"] == "hello"
    assert receipt["mode"] == "direct"
    assert receipt["prompt_sha256"] == hashlib.sha256(b"from stdin").hexdigest()


def test_cli_file_appended_under_header(serve, tmp_path: Path) -> None:
    url, seen = serve(OPENAI_OK)
    f = tmp_path / "notes.txt"
    f.write_text("alpha beta", encoding="utf-8")
    code = la.main(["Summarise", "--file", str(f), "--no-router", "--backends", url])
    assert code == 0
    content = seen[0][2]["messages"][-1]["content"]
    assert "### File:" in content
    assert "alpha beta" in content


def test_cli_oversize_file_exit_2(serve, tmp_path: Path) -> None:
    url, seen = serve(OPENAI_OK)
    f = tmp_path / "big.txt"
    f.write_bytes(b"a" * (la.MAX_FILE_BYTES + 1))
    code = la.main(["hi", "--file", str(f), "--no-router", "--backends", url])
    assert code == 2
    assert seen == []


def test_cli_no_prompt_empty_stdin_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert la.main(["--no-router", "--backends", "http://127.0.0.1:9"]) == 2
