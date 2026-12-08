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
_CACHE: dict[str, tuple[int, int]] = {}  # resolved_path -> (line_count, file_size)


def _path(state_dir):
    return Path(state_dir) / "policy-audit.jsonl"


def _compact_atomic(path: Path, lines: list[str]) -> tuple[int, int]:
    kept = lines[-MAX_LINES:] if len(lines) > MAX_LINES else lines
    payload = ("\n".join(kept) + "\n").encode("utf-8") if kept else b""
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return len(kept), len(payload)


def append_audit(state_dir, event: str, detail) -> bool:
    """Append one audit entry; False (never an exception) on failure.
    Serialized under a module lock: O(1) amortized append while under MAX_LINES
    with crash-safe atomic compaction at the cap."""
    try:
        path = _path(state_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"at": round(time.time()), "event": str(event),
                           "detail": detail}, separators=(",", ":"), allow_nan=False)
        line_bytes = (line + "\n").encode("utf-8")
        key = str(path.resolve())
        with _lock:
            stat_size = path.stat().st_size if path.is_file() else 0
            cached = _CACHE.get(key)
            if cached is None or cached[1] != stat_size:
                if stat_size > 0:
                    try:
                        count = path.read_bytes().count(b"\n")
                    except OSError:
                        count = 0
                else:
                    count = 0
            else:
                count = cached[0]

            if count < MAX_LINES:
                with path.open("ab") as stream:
                    stream.write(line_bytes)
                _CACHE[key] = (count + 1, stat_size + len(line_bytes))
            else:
                try:
                    existing = path.read_text(encoding="utf-8").splitlines()
                except (OSError, UnicodeDecodeError):
                    existing = []
                existing.append(line)
                _CACHE[key] = _compact_atomic(path, existing)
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
