#!/usr/bin/env python3
"""Hybrid Claude-API Company Router — Opus/Sonnet via Anthropic, Haiku/Workers via Local RTX 5090 + Spark!

Point Claude Code or any Anthropic-SDK company-style agent hierarchy at:
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787
    ANTHROPIC_API_KEY=<your real sk-ant-... key>

Routing rule (default):
  * `claude-haiku-*`, `helix-*`, `local-*`, `qwen*`, `llama*`
      -> Transparently delegated to your local RTX 5090 (`http://127.0.0.1:8000`)
         with automatic failover / round-robin to DGX Spark (`http://192.168.68.63:8091`)
         at **$0.00 / token**!
  * `claude-opus-*`, `claude-sonnet-*` (CEO / Architect tier)
      -> Forwarded untouched (streaming + prompt caching + headers) to `https://api.anthropic.com`!

Inspect live savings & offload counters at:
    GET http://127.0.0.1:8787/router/stats

Pure Python stdlib (zero extra packages).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen_learning.anthropic_bridge import anthropic_response_to_sse  # noqa: E402
from qwen_learning.inference_backend import (  # noqa: E402
    AllBackendsFailed,
    BackendPool,
    ChatRequest,
    OpenAICompatHTTPBackend,
)

LOCAL_TIMEOUT_S = 1800.0

LOCAL_MODEL_PREFIXES = ("claude-haiku", "claude-3-haiku", "claude-3-5-haiku", "helix", "local", "qwen", "llama")


def should_route_local(model_name: str, *, route_all_local: bool = False) -> bool:
    if route_all_local:
        return True
    low = str(model_name or "").strip().lower()
    return any(low.startswith(p) or ("haiku" in low) for p in LOCAL_MODEL_PREFIXES)


class RouterState:
    def __init__(
        self,
        *,
        local_backends: list[str],
        local_model: str,
        anthropic_upstream: str,
        route_all_local: bool,
    ) -> None:
        self.local_backends = [u.rstrip("/") for u in local_backends if u.strip()]
        self.local_model = local_model
        self.anthropic_upstream = anthropic_upstream.rstrip("/")
        self.route_all_local = route_all_local
        self._lock = threading.Lock()
        self._rr = 0
        self.stats = {
            "started_at": int(time.time()),
            "local_requests": 0,
            "anthropic_requests": 0,
            "local_input_tokens": 0,
            "local_output_tokens": 0,
            "local_errors": 0,
        }

    def pick_backends(self) -> list[str]:
        with self._lock:
            n = len(self.local_backends)
            if n <= 1:
                return list(self.local_backends)
            idx = self._rr % n
            self._rr += 1
            return self.local_backends[idx:] + self.local_backends[:idx]

    def call_local(self, anth_req: dict[str, Any]) -> dict[str, Any]:
        """Run one Anthropic-shaped request on the local backends (ordered failover via the
        inference-backend contract; round-robin start comes from ``pick_backends``)."""
        request = ChatRequest.from_anthropic(anth_req)
        pool = BackendPool([
            OpenAICompatHTTPBackend(base, model=self.local_model, timeout=LOCAL_TIMEOUT_S)
            for base in self.pick_backends()
        ])
        try:
            if not pool.backends:
                raise ValueError("no local backends configured")
            response, receipt = pool.chat_full(request)
        except (AllBackendsFailed, ValueError) as exc:
            with self._lock:
                self.stats["local_errors"] += 1
            if isinstance(exc, AllBackendsFailed):
                last = exc.attempts[-1]["error"] if exc.attempts else exc
                raise RuntimeError(f"All local HELIX backends failed: {last}") from None
            raise RuntimeError(f"All local HELIX backends failed: {exc}") from None
        anth_resp = response.message
        with self._lock:
            self.stats["local_requests"] += 1
            self.stats["local_input_tokens"] += receipt.input_tokens
            self.stats["local_output_tokens"] += receipt.output_tokens
        return anth_resp


def make_router_handler(state: RouterState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/router/stats", "/health"):
                with state._lock:
                    snap = dict(state.stats)
                snap["local_backends"] = state.local_backends
                snap["local_model"] = state.local_model
                snap["route_all_local"] = state.route_all_local
                self._send_json(200, snap)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            if self.path.split("?", 1)[0] == "/v1/messages":
                try:
                    req_obj = json.loads(raw_body)
                except ValueError:
                    self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid JSON"}})
                    return
                req_model = str(req_obj.get("model") or "")
                if should_route_local(req_model, route_all_local=state.route_all_local):
                    try:
                        anth_resp = state.call_local(req_obj)
                    except Exception as exc:
                        self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": str(exc)[:300]}})
                        return
                    if req_obj.get("stream") is True:
                        chunks = list(anthropic_response_to_sse(anth_resp))
                        payload = b"".join(chunks)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    self._send_json(200, anth_resp)
                    return

            # Forward Opus / Sonnet / non-local endpoints straight to real Anthropic API
            with state._lock:
                state.stats["anthropic_requests"] += 1
            fwd_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "content-length", "connection", "transfer-encoding"):
                    continue
                fwd_headers[k] = v
            if "x-api-key" not in {k.lower() for k in fwd_headers} and os.environ.get("ANTHROPIC_API_KEY"):
                fwd_headers["x-api-key"] = os.environ["ANTHROPIC_API_KEY"]
            url = state.anthropic_upstream + self.path
            up_req = urllib.request.Request(url, data=raw_body, method="POST", headers=fwd_headers)
            try:
                with urllib.request.urlopen(up_req, timeout=600) as up_resp:
                    resp_bytes = up_resp.read()
                    self.send_response(up_resp.status)
                    for hk in ("Content-Type", "Anthropic-Version", "Request-Id"):
                        hv = up_resp.headers.get(hk)
                        if hv:
                            self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(resp_bytes)))
                    self.end_headers()
                    self.wfile.write(resp_bytes)
            except urllib.error.HTTPError as exc:
                err_b = exc.read()
                self.send_response(exc.code)
                self.send_header("Content-Type", exc.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)
            except Exception as exc:
                self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": str(exc)[:300]}})

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument(
        "--local-backends",
        default="http://127.0.0.1:8000,http://192.168.68.63:8091",
        help="Comma-separated local OpenAI-compatible HELIX backends (5090 + Spark).",
    )
    ap.add_argument("--local-model", default="qwen4-35b-a3b")
    ap.add_argument("--anthropic-upstream", default="https://api.anthropic.com")
    ap.add_argument("--route-all-local", action="store_true", help="Route even Opus/Sonnet locally for 100% offline runs.")
    args = ap.parse_args(argv)

    backends = [u.strip() for u in args.local_backends.split(",") if u.strip()]
    state = RouterState(
        local_backends=backends,
        local_model=args.local_model,
        anthropic_upstream=args.anthropic_upstream,
        route_all_local=args.route_all_local,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_router_handler(state))
    srv.daemon_threads = True
    print(
        f"HELIX Claude-Company Router: http://{args.host}:{args.port} "
        f"(Haiku/Workers -> {backends} [{args.local_model}] | Opus/Sonnet -> {args.anthropic_upstream})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
