#!/usr/bin/env python3
"""Run a benchmark exclusively on the single-GPU HELIX box.

Background learning (autonomy, company workers, research) shares one
llama-server slot. This helper pauses those loops through the supported
operator APIs, waits for the GPU/lease to drain, runs one command, and then
restores the previous settings and continuous research state.

Usage (credentials are read from the environment, never argv):
  HELIX_URL=http://127.0.0.1:8094 \
  HELIX_TOKEN=... HELIX_USER=operator HELIX_PASSWORD=... \
  python scripts/benchmark_exclusive.py -- \
      python scripts/benchmark_smoke.py

This is intentionally explicit about restoration: even when the benchmark
fails, the finally block restores the previous settings and research mode.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

PAUSE_SETTINGS = ("autonomy_enabled", "company_workers")
GPU_SETTLE_UTIL = 20
GPU_SETTLE_SAMPLES = 3
DRAIN_TIMEOUT = 180.0
POLL_SECONDS = 5.0


def _json(url: str, token: str, path: str, payload=None, *, headers=None,
          timeout: float = 30.0):
    body = None
    request_headers = {"X-Qwen-Token": token}
    if payload is not None:
        body = json.dumps(payload).encode()
        request_headers["Content-Type"] = "application/json"
    request_headers.update(headers or {})
    request = urllib.request.Request(url.rstrip("/") + path, data=body,
                                     headers=request_headers,
                                     method="POST" if body is not None else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw) if raw else {}


def login(base: str, token: str, user: str, password: str) -> dict:
    return _json(base, token, "/api/user/login", {"name": user, "password": password})


def settings(base: str, token: str, headers: dict) -> dict:
    payload = _json(base, token, "/api/settings", headers=headers)
    return {item["name"]: item for item in payload.get("settings", [])
            if isinstance(item, dict) and "name" in item}


def set_setting(base: str, token: str, headers: dict, name: str, value) -> None:
    _json(base, token, "/api/settings", {"op": "set", "name": name, "value": value},
          headers=headers)


def research(base: str, token: str, headers: dict) -> dict:
    return _json(base, token, "/api/research", headers=headers)


def research_action(base: str, token: str, headers: dict, payload: dict) -> dict:
    return _json(base, token, "/api/research", payload, headers=headers)


def gpu_utilization() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        return int(result.stdout.strip().splitlines()[0].strip())
    except (ValueError, IndexError):
        return None


def drain(timeout: float = DRAIN_TIMEOUT) -> bool:
    """Wait for the GPU to become idle (no active/in-flight generation)."""
    deadline = time.monotonic() + max(5.0, float(timeout))
    idle = 0
    while time.monotonic() < deadline:
        util = gpu_utilization()
        if util is None:
            return True  # no nvidia-smi: do not block on an unavailable probe
        if util <= GPU_SETTLE_UTIL:
            idle += 1
            if idle >= GPU_SETTLE_SAMPLES:
                return True
        else:
            idle = 0
        time.sleep(POLL_SECONDS)
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=DRAIN_TIMEOUT,
                        help="seconds to wait for the GPU to drain before running")
    parser.add_argument("--no-wait", action="store_true",
                        help="skip the GPU drain wait (still pauses new work)")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="benchmark command after --")
    args = parser.parse_args(argv)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("provide a benchmark command after --")

    base = os.environ.get("HELIX_URL", "http://127.0.0.1:8094")
    token = os.environ.get("HELIX_TOKEN", "")
    user = os.environ.get("HELIX_USER", "operator")
    password = os.environ.get("HELIX_PASSWORD", "")
    if not token or not password:
        print("benchmark_exclusive: set HELIX_TOKEN and HELIX_PASSWORD", file=sys.stderr)
        return 2
    try:
        session = login(base, token, user, password)
    except (urllib.error.URLError, ValueError, OSError) as exc:
        print("benchmark_exclusive: login failed: " + str(exc)[:300], file=sys.stderr)
        return 2
    headers = {"X-Qwen-User": str(session.get("user") or user),
               "X-Qwen-Session": str(session.get("token") or "")}

    before = settings(base, token, headers)
    restore = {}
    for name in PAUSE_SETTINGS:
        row = before.get(name)
        if row is not None:
            restore[name] = row.get("value", row.get("effective"))
    state_before = research(base, token, headers)
    was_continuous = state_before.get("mode") == "continuous"
    interval = int(state_before.get("interval_seconds") or 600)

    result = {"paused": [], "restored": False, "drained": False,
              "command": command, "returncode": None, "error": None}
    try:
        for name, value in zip(PAUSE_SETTINGS, (False, False)):
            if name in restore:
                set_setting(base, token, headers, name, value)
                result["paused"].append(name)
        if state_before.get("running") or was_continuous:
            research_action(base, token, headers, {"op": "stop"})
        result["drained"] = True if args.no_wait else drain(args.timeout)
        print(json.dumps({"benchmark": "running", "command": command,
                          "gpu_drained": result["drained"]}), file=sys.stderr)
        completed = subprocess.run(command, check=False)
        result["returncode"] = int(completed.returncode)
    except (urllib.error.URLError, ValueError, OSError) as exc:
        result["error"] = str(exc)[:300]
        result["returncode"] = 2
    finally:
        restored = True
        for name, value in restore.items():
            try:
                set_setting(base, token, headers, name, value)
            except (urllib.error.URLError, ValueError, OSError):
                restored = False
        if was_continuous or state_before.get("running"):
            try:
                research_action(base, token, headers,
                                {"op": "start", "topic": "",
                                 "interval_seconds": interval})
            except (urllib.error.URLError, ValueError, OSError):
                restored = False
        result["restored"] = restored
    print(json.dumps(result, sort_keys=True))
    return 0 if result["returncode"] == 0 and result["restored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
