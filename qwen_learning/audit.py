"""The policy audit trail: one JSON line per accepted learned change.

append_audit never raises - the trail can never break a job. Capped at
the newest 4096 lines; read_audit returns the newest tail entries.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

MAX_LINES = 4096
_lock = threading.Lock()


def _path(state_dir):
    return Path(state_dir) / "policy-audit.jsonl"


def append_audit(state_dir, event: str, detail) -> bool:
    """Append one audit entry; False (never an exception) on failure.
    Serialized under a module lock: concurrent writers append in order
    instead of losing each other's entries in a read-modify-write race."""
    try:
        path = _path(state_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"at": round(time.time()), "event": str(event),
                           "detail": detail}, separators=(",", ":"), allow_nan=False)
        with _lock:
            if path.is_file():
                try:
                    existing = path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    existing = []
            else:
                existing = []
            existing.append(line)
            if len(existing) > MAX_LINES:
                existing = existing[-MAX_LINES:]
            handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    stream.write("\n".join(existing) + "\n")
                os.replace(tmp, path)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
        return True
    except (OSError, ValueError):
        return False


def read_audit(state_dir, tail: int = 100) -> list:
    """The newest audit entries; malformed lines are skipped, never fatal."""
    path = _path(state_dir)
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    if type(tail) is not int or tail < 1:
        tail = 100
    entries = []
    for line in lines[-tail:]:
        try:
            entry = json.loads(line)
            if isinstance(entry, dict) and "event" in entry:
                entries.append(entry)
        except ValueError:
            continue
    return entries
