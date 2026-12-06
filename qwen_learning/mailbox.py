"""Chat-to-chat messaging and notes: one chat leaves mail or sticky
notes for another chat (any harness instance sharing a state dir or
just its own). Inboxes are per-instance, everything is bounded and
logged. No HTML ever survives validation; hostile files degrade to
empty stores rather than crashing the harness.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

MAX_TEXT = 4000
MAX_MAIL = 256
MAX_NOTES = 256
NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")


def _validate_name(value, label):
    if not isinstance(value, str) or not NAME_RE.match(value):
        raise ValueError(f"{label} must match [a-z0-9_-]{{1,32}}")
    return value.lower()


def _validate_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("text must be a non-empty string")
    value = value.strip()
    if len(value) > MAX_TEXT:
        raise ValueError(f"text must be at most {MAX_TEXT} characters")
    if "<" in value and (">" in value or "script" in value.lower()):
        raise ValueError("no HTML-like content")
    return value


def _mail_path(state_dir) -> Path:
    return Path(state_dir) / "mailbox.jsonl"


def _notes_path(state_dir) -> Path:
    return Path(state_dir) / "notes.jsonl"


def _load(path) -> list[dict]:
    if not path.is_file():
        return []
    entries = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                entries.append(item)
    except OSError:
        return []
    return entries


def _append(path, entry, cap):
    entries = _load(path)
    entries.append(entry)
    entries = entries[-cap:]
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for item in entries:
                stream.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return entry


def send_message(state_dir, to_instance, to_chat, text, *, from_instance="local",
                 from_chat="main") -> dict:
    """Leave a message in another chat's inbox."""
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    envelope = {"id": uuid.uuid4().hex[:16],
                "from_instance": _validate_name(from_instance, "from_instance"),
                "from_chat": _validate_name(from_chat, "from_chat"),
                "to_instance": _validate_name(to_instance, "to_instance"),
                "to_chat": _validate_name(to_chat, "to_chat"),
                "text": _validate_text(text),
                "read": False, "at": round(time.time())}
    _append(_mail_path(state), envelope, MAX_MAIL)
    return {"sent": True, "envelope": envelope}


def read_messages(state_dir, *, to_instance="local", to_chat=None,
                  unread_only=False, limit=20) -> list[dict]:
    """A chat's inbox: its own messages, newest first."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 through 100")
    # "at" has one-second resolution and the file is append-ordered, so a
    # stable sort on "at" alone would keep OLDEST-first order inside a tie
    # and could drop the newest messages under the limit. Reverse first,
    # then the stable descending sort is newest-first even for ties.
    entries = list(reversed(_load(_mail_path(state_dir))))
    matches = [entry for entry in entries
               if entry.get("to_instance") == to_instance
               and (to_chat is None or entry.get("to_chat") == to_chat)
               and (not unread_only or not entry.get("read"))]
    return sorted(matches, key=lambda entry: entry.get("at", 0), reverse=True)[:limit]


def mark_read(state_dir, ids) -> int:
    if not isinstance(ids, (list, tuple)):
        ids = [ids]
    wanted = {str(i) for i in ids}
    path = _mail_path(state_dir)
    entries = _load(path)
    count = 0
    for entry in entries:
        if entry.get("id") in wanted and not entry.get("read"):
            entry["read"] = True
            count += 1
    if count:
        handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                for item in entries:
                    stream.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return count


def leave_note(state_dir, text, *, tags=None, author="local") -> dict:
    """A sticky note: durable knowledge for any chat in this instance."""
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    if tags is not None and (not isinstance(tags, list)
                             or any(not isinstance(tag, str) or not NAME_RE.match(tag) for tag in tags)):
        raise ValueError("tags must be a list of [a-z0-9_-]{1,32} names")
    note = {"id": uuid.uuid4().hex[:16], "text": _validate_text(text),
            "tags": sorted(set(tags or [])), "author": _validate_name(author, "author"),
            "pinned": False, "at": round(time.time())}
    _append(_notes_path(state), note, MAX_NOTES)
    return {"noted": True, "note": note}


def read_notes(state_dir, *, tags=None, include_pinned_first=True, limit=20) -> list[dict]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 through 100")
    # Same second-resolution tie rule as read_messages: reverse the
    # append order first so equal-"at" notes stay newest-first.
    entries = list(reversed(_load(_notes_path(state_dir))))
    if tags:
        wanted = set(tags)
        entries = [note for note in entries if wanted & set(note.get("tags", []))]
    def key(note):
        return (0 if (note.get("pinned") and include_pinned_first) else 1, -note.get("at", 0))
    return sorted(entries, key=key)[:limit]


def pin_note(state_dir, note_id, pinned=True) -> dict:
    path = _notes_path(state_dir)
    entries = _load(path)
    for note in entries:
        if note.get("id") == note_id:
            note["pinned"] = bool(pinned)
            handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    for item in entries:
                        stream.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            return {"pinned": bool(pinned), "note": note}
    return {"pinned": False, "reason": "note not found"}
