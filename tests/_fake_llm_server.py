"""In-process loopback fake of an OpenAI-compatible / Anthropic-compatible model server.

Shared by tests/test_inference_backend.py and tests/test_backend_parity.py. Binds
127.0.0.1 on an ephemeral port; never touches a real service.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

Reply = tuple[int, Any]  # (status, JSON payload)


def oa_reply(text: str = "hello", *, finish: str = "stop", prompt_tokens: int = 5, completion_tokens: int = 2,
             reasoning: str | None = None, logprobs: list[dict[str, Any]] | None = None,
             timings: dict[str, float] | None = None, tool_calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"content": text}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    choice: dict[str, Any] = {"message": msg, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = {"content": logprobs}
    out: dict[str, Any] = {
        "choices": [choice],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }
    if timings is not None:
        out["timings"] = timings
    return out


def lp_entry(token: str, logprob: float, top: dict[str, float] | None = None) -> dict[str, Any]:
    alts = top if top is not None else {token: logprob}
    return {"token": token, "logprob": logprob,
            "top_logprobs": [{"token": t, "logprob": v} for t, v in alts.items()]}


class FakeLLM:
    """``reply`` is a payload, ``(status, payload)`` or ``fn(path, body) -> (status, payload)``."""

    def __init__(self, reply: Any = None, *, delay: float = 0.0, get_routes: dict[str, Reply] | None = None,
                 sse: Callable[[dict[str, Any]], list[str]] | None = None) -> None:
        self.reply = reply if reply is not None else oa_reply()
        self.delay = delay
        self.get_routes = get_routes or {}
        self.sse = sse
        self.seen: list[tuple[str, dict[str, str], Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, payload: Any) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                outer.seen.append((self.path, hdrs, None))
                status, payload = outer.get_routes.get(self.path, (404, {"error": "not found"}))
                self._send(status, payload)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    body: Any = json.loads(raw)
                except ValueError:
                    body = raw.decode("utf-8", "replace")
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                outer.seen.append((self.path, hdrs, body))
                with outer._lock:
                    outer.in_flight += 1
                    outer.max_in_flight = max(outer.max_in_flight, outer.in_flight)
                try:
                    if outer.delay:
                        time.sleep(outer.delay)
                    if outer.sse is not None and isinstance(body, dict) and body.get("stream"):
                        data = "".join(outer.sse(body)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    rep = outer.reply
                    if callable(rep):
                        rep = rep(self.path, body)
                    if isinstance(rep, tuple):
                        status, payload = rep
                    else:
                        status, payload = 200, rep
                    self._send(status, payload)
                finally:
                    with outer._lock:
                        outer.in_flight -= 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def posts(self) -> list[tuple[str, dict[str, str], Any]]:
        return [s for s in self.seen if s[2] is not None]


def dead_url() -> str:
    """URL of a loopback port that was just closed (connection refused)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"
