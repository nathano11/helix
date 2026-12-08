"""Remote terminal bridge: the agent can run terminal commands on the
MACHINE RUNNING THE UI (the operator's box), not just its own.

Safety design: the harness NEVER opens a connection to the user's
machine. Instead the operator runs scripts/ui_exec_agent.py beside the
UI; it long-polls the queue, executes each requested command locally in
the operator's session (so the operator sees it), and posts the result
back. ask-mode requests wait for explicit approval on the bridge;
auto-mode requests run unattended only when the bridge was started with
--auto. Everything is capped, TTL'd, and logged."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

from .computer import current as activity_current, mark_active, mark_idle

MAX_QUEUE = 16
MAX_RESULTS = 64
MAX_COMMAND_CHARS = 2000
MAX_OUTPUT_CHARS = 32000
TTL_SECONDS = 3600
# The bridge's own command timeout is 300 s; an in-flight request older
# than this means the bridge died mid-command (or never returned).
IN_FLIGHT_TIMEOUT = 600
_LOCK = threading.Lock()


def _queue_path(state_dir) -> Path:
    return Path(state_dir) / "exec-queue.json"


def _results_path(state_dir) -> Path:
    return Path(state_dir) / "exec-results.jsonl"


def _load(state_dir) -> dict:
    path = _queue_path(state_dir)
    if not path.is_file():
        return {"queue": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) and isinstance(payload.get("queue"), list) else {"queue": []}
    except (ValueError, OSError):
        return {"queue": []}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _save(state_dir, payload) -> None:
    _atomic_write(
        _queue_path(state_dir),
        json.dumps(payload, separators=(",", ":"), sort_keys=True),
    )


def request_exec(state_dir, command, target="ui", mode="ask", shell="cmd") -> dict:
    """The agent requests a terminal command on the operator's machine."""
    if not isinstance(command, str) or not command.strip() or len(command) > MAX_COMMAND_CHARS:
        raise ValueError("command must be 1-2000 characters")
    if target not in ("ui", "local"):
        raise ValueError("target must be ui or local")
    if mode not in ("ask", "auto"):
        raise ValueError("mode must be ask or auto")
    with _LOCK:
        payload = _load(state_dir)
        now = time.time()
        live = [item for item in payload["queue"] if now - item.get("at", 0) < TTL_SECONDS]
        # Count ONLY active (pending / in_flight) items against MAX_QUEUE so completed
        # commands never lock out the queue for 1 hour!
        active = [item for item in live if item.get("status") in ("pending", "in_flight")]
        if len(active) >= MAX_QUEUE:
            raise ValueError("remote exec queue is full; wait for earlier requests")
        finished = [item for item in live if item.get("status") not in ("pending", "in_flight")][-MAX_QUEUE:]
        payload["queue"] = finished + active
        item = {"id": uuid.uuid4().hex[:16], "command": command, "target": target,
                "mode": mode, "shell": shell, "at": round(now), "status": "pending"}
        payload["queue"].append(item)
        _save(state_dir, payload)
        return item


def poll(state_dir, target="ui") -> dict:
    """The bridge polls: the oldest pending request for its target is
    marked in-flight atomically under _LOCK (preventing duplicate execution)."""
    with _LOCK:
        payload = _load(state_dir)
        now = time.time()
        for item in payload["queue"]:
            if item.get("target") == target and item.get("status") == "pending":
                item["status"] = "in_flight"
                item["started_at"] = round(now)
                _save(state_dir, payload)
                mark_active(state_dir, "exec_bridge", item.get("command", ""))
                return {"request": item}
        expired = False
        for item in payload["queue"]:
            if (item.get("status") == "in_flight"
                    and now - item.get("started_at", item.get("at", 0)) > IN_FLIGHT_TIMEOUT):
                item["status"] = "expired"
                expired = True
        if expired:
            _save(state_dir, payload)
        if expired or not any(item.get("status") == "in_flight" for item in payload["queue"]):
            if activity_current(state_dir).get("active"):
                mark_idle(state_dir, "exec_bridge")
        return {"request": None}


def submit_result(state_dir, request_id, result) -> dict:
    """The bridge posts the command's honest outcome; the indicator clears
    once no in-flight request remains."""
    with _LOCK:
        payload = _load(state_dir)
        found = False
        for item in payload["queue"]:
            if item.get("id") == request_id:
                item["status"] = "done"
                found = True
                break
        if found:
            _save(state_dir, payload)
        if not any(item.get("status") == "in_flight" for item in payload["queue"]):
            if activity_current(state_dir).get("active"):
                mark_idle(state_dir, "exec_bridge")
        record = {"id": str(request_id), "at": round(time.time()),
                  "result": {key: str(value)[:MAX_OUTPUT_CHARS]
                             for key, value in (result if isinstance(result, dict) else {}).items()
                             if key in ("exit_code", "stdout", "stderr")}}
        path = _results_path(state_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if len(lines) > MAX_RESULTS:
            _atomic_write(path, "\n".join(lines[-MAX_RESULTS:]) + "\n")
        return {"recorded": True, "id": request_id}