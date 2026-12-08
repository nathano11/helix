"""Minimal Node B split-brain learner endpoint.

This is the real Node A -> Node B rollout protocol for the tiny GRPO policy
head, not the 7B-14B model trainer. It receives a certified train-only rollout
batch, verifies the batch SHA-256, updates the bounded policy logits with the
existing grpo_policy_step, writes a CRC/sha256 checkpoint, and returns the new
checkpoint digest. It never touches the live HELIX chat service.

Security: bind 127.0.0.1 by default; LAN use requires an explicit --host 0.0.0.0
and a non-empty bearer token. Request bodies are bounded and token comparison is
constant-time.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .split_brain_trainer import VERSION, assign_split, grpo_policy_step

MAX_BODY_BYTES = 8 * 1024 * 1024
CHECKPOINT = "checkpoint.json"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd, tmp = tempfile.mkstemp(prefix=".learner-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


class LearnerState:
    def __init__(self, state_dir: str | Path, *, lr: float = 0.05):
        self.root = Path(state_dir) / "split-brain" / "learner"
        self.path = self.root / CHECKPOINT
        self.lr = max(1e-4, min(float(lr), 1.0))
        self.lock = threading.RLock()
        self.logits: dict[str, float] = {}
        self.step = 0
        self.checkpoint_sha256 = ""
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(payload, dict) and payload.get("version") == VERSION:
            logits = payload.get("logits")
            if isinstance(logits, dict):
                self.logits = {str(k): float(v) for k, v in logits.items()
                               if isinstance(v, (int, float)) and not isinstance(v, bool)}
                self.step = int(payload.get("step", 0))
                self.checkpoint_sha256 = str(payload.get("checkpoint_sha256", ""))

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {"version": VERSION, "step": self.step,
                    "logits": dict(self.logits),
                    "checkpoint_sha256": self.checkpoint_sha256}

    def weights_bytes(self) -> bytes:
        """Canonical policy weights for Node A checkpoint return (not the whole checkpoint)."""
        with self.lock:
            payload = {"version": VERSION, "step": self.step, "logits": dict(self.logits)}
        return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()

    def weights_sha256(self) -> str:
        return _sha256(self.weights_bytes())

    def update(self, payload: dict[str, Any], body_sha256: str) -> dict[str, Any]:
        if not isinstance(payload, dict) or payload.get("version") != VERSION:
            raise ValueError("wrong learner payload version")
        if payload.get("sha256") not in (None, body_sha256):
            raise ValueError("payload sha256 mismatch")
        groups = payload.get("groups")
        if not isinstance(groups, list) or not 1 <= len(groups) <= 64:
            raise ValueError("groups must be a list of 1..64")
        for group in groups:
            if not isinstance(group, dict):
                raise ValueError("group must be an object")
            n = group.get("n")
            try:
                n_int = int(n)
            except (TypeError, ValueError):
                raise ValueError("group n must be an integer") from None
            if str(n).strip() not in (str(n_int),) and type(n) is not int:
                if not (isinstance(n, str) and n.strip().isdigit()):
                    raise ValueError("group n must be an integer")
            if assign_split(n_int) != "train":
                raise ValueError("split hygiene: non-train group refused")
        with self.lock:
            result = grpo_policy_step(groups, self.logits, lr=self.lr)
            self.logits = {str(k): float(v) for k, v in result["logits"].items()}
            self.step = int(payload.get("step", self.step + 1))
            checkpoint = {"version": VERSION, "step": self.step,
                          "groups": len(groups), "logits": self.logits,
                          "updated_at": int(__import__("time").time())}
            raw = (json.dumps(checkpoint, sort_keys=True, separators=(",", ":")) + "\n").encode()
            checkpoint["crc32"] = zlib.crc32(raw) & 0xFFFFFFFF
            base = (json.dumps(checkpoint, sort_keys=True, separators=(",", ":")) + "\n").encode()
            self.checkpoint_sha256 = _sha256(base)
            checkpoint["checkpoint_sha256"] = self.checkpoint_sha256
            _atomic_json(self.path, checkpoint)
            return {**result, "step": self.step, "checkpoint_sha256": self.checkpoint_sha256,
                    "weights_sha256": self.weights_sha256(), "groups": len(groups)}


class _Handler(BaseHTTPRequestHandler):
    server_version = "HelixSplitBrainLearner/1"
    state: LearnerState
    token: str = ""

    def log_message(self, fmt, *args):  # quiet, bounded
        pass

    def _send(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        if not self.token:
            return True
        supplied = self.headers.get("X-Qwen-Token") or ""
        return hmac.compare_digest(supplied, self.token)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok", "service": "split-brain-learner",
                             "checkpoint_sha256": self.state.snapshot()["checkpoint_sha256"]})
            return
        if self.path == "/api/split-brain/checkpoint":
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            self._send(200, self.state.snapshot())
            return
        if self.path == "/api/split-brain/weights":
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            body = self.state.weights_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Helix-Checkpoint-Sha256", self.state.weights_sha256())
            self.end_headers()
            self.wfile.write(body)
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/api/split-brain/rollout":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send(413, {"error": "body size outside bounds"})
            return
        raw = self.rfile.read(length)
        expected = self.headers.get("X-Helix-Batch-Sha256", "")
        actual = _sha256(raw)
        if expected and not hmac.compare_digest(expected, actual):
            self._send(409, {"error": "batch sha256 mismatch"})
            return
        try:
            payload = json.loads(raw)
            out = self.state.update(payload, actual)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send(422, {"error": type(exc).__name__ + ": " + str(exc)[:200]})
            return
        self._send(200, {"accepted": True, **out})


def create_server(state_dir: str | Path, *, host: str = "127.0.0.1", port: int = 8199,
                  token: str | None = None) -> ThreadingHTTPServer:
    effective_token = token if token is not None else os.environ.get("HELIX_SPARK_TOKEN", "")
    if str(host) not in ("127.0.0.1", "::1", "localhost") and not str(effective_token).strip():
        raise ValueError("refusing non-loopback learner bind without HELIX_SPARK_TOKEN")
    handler = type("Handler", (_Handler,), {"state": LearnerState(state_dir),
                                            "token": effective_token})
    server = ThreadingHTTPServer((host, int(port)), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HELIX Node B split-brain learner endpoint")
    parser.add_argument("--state", default="state")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8199)
    parser.add_argument("--token", default=None)
    args = parser.parse_args(argv)
    server = create_server(args.state, host=args.host, port=args.port, token=args.token)
    print(f"split-brain learner on http://{args.host}:{args.port} token={'set' if args.token or os.environ.get('HELIX_SPARK_TOKEN') else 'unset'}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
