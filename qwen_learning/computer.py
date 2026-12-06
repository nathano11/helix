"""The computer-use activity ledger: every computer-facing action the
agent takes is marked ACTIVE with a visible indicator, and the harness
UI shows it. The record is atomic, hostile-file-proof, and always
cleared in a finally - the indicator can never lie about idleness."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ACTIVITY_FILE = "activity.json"
_lock = threading.Lock()


def activity_path(state_dir) -> Path:
    return Path(state_dir) / ACTIVITY_FILE


def current(state_dir) -> dict:
    path = activity_path(state_dir)
    if not path.is_file():
        return {"active": False}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {"active": False}
    except (ValueError, OSError):
        return {"active": False}


def mark_active(state_dir, action, detail="") -> dict:
    record = {"active": True, "action": str(action)[:64],
              "detail": str(detail)[:200], "started_at": round(time.time()),
              "pid": os.getpid()}
    _write(state_dir, record)
    return record


def mark_idle(state_dir, action) -> dict:
    before = current(state_dir)
    record = {"active": False,
              "last": {"action": str(action)[:64], "started_at": before.get("started_at"),
                       "ended_at": round(time.time())}}
    _write(state_dir, record)
    return record


def _write(state_dir, record) -> None:
    path = activity_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(record, stream, separators=(",", ":"), sort_keys=True)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


@contextmanager
def activity(state_dir, action, detail=""):
    """Wrap any computer-facing action: the indicator is ON for the whole
    duration and cleared in finally - never stale."""
    mark_active(state_dir, action, detail)
    try:
        yield
    finally:
        mark_idle(state_dir, action)
