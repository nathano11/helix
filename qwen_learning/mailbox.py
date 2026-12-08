"""Chat-to-chat messaging and notes: one chat leaves mail or sticky
notes for another chat (any harness instance sharing a state dir or
just its own). Inboxes are per-instance, everything is bounded and
logged. No HTML ever survives validation; hostile files degrade to
empty stores rather than crashing the harness.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

MAX_TEXT = 4000
MAX_MAIL = 256
MAX_NOTES = 256
NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
MENTION_RE = re.compile(r"(?<![a-zA-Z0-9_-])@([a-z][a-z0-9_-]{0,31})\b", re.IGNORECASE)
MESSAGE_KINDS = frozenset({
    "message", "task", "handoff", "escalation", "decision", "status",
    "broadcast", "review", "proposal",
})

_MAILBOX_THREAD_LOCK = threading.RLock()


@contextlib.contextmanager
def _mailbox_lock(state_dir):
    """Cross-process + intra-process advisory lock serializing mailbox/notes RMW."""
    lock_path = Path(state_dir) / "mailbox.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _MAILBOX_THREAD_LOCK:
        fh = lock_path.open("a+b")
        locked = False
        try:
            try:
                import fcntl  # type: ignore[import-not-found]
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except ImportError:
                try:
                    import msvcrt
                    fh.seek(0)
                    for _ in range(50):
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                            locked = True
                            break
                        except OSError:
                            time.sleep(0.02)
                except Exception:
                    pass
            yield
        finally:
            if locked:
                try:
                    import fcntl  # type: ignore[import-not-found]
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except ImportError:
                    try:
                        import msvcrt
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
            fh.close()


def _atomic_write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for item in entries:
                stream.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
            stream.flush()
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def extract_mentions(text: str) -> list[str]:
    """Extract unique lowercase @mentions (e.g. @coder, @all) in order of appearance."""
    if not isinstance(text, str) or "@" not in text:
        return []
    seen: set[str] = set()
    found: list[str] = []
    for match in MENTION_RE.finditer(text):
        handle = match.group(1).lower()
        if handle not in seen:
            seen.add(handle)
            found.append(handle)
    return found[:16]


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
    with _mailbox_lock(path.parent):
        entries = _load(path)
        entries.append(entry)
        entries = entries[-cap:]
        _atomic_write_jsonl(path, entries)
    return entry


def send_message(state_dir, to_instance, to_chat, text, *, from_instance="local",
                 from_chat="main", channel=None, reply_to=None,
                 kind="message", mentions=None) -> dict:
    """Leave a message in another chat's inbox (supports optional channel, thread reply_to, kind, and @mentions)."""
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    clean_text = _validate_text(text)
    envelope = {"id": uuid.uuid4().hex[:16],
                "from_instance": _validate_name(from_instance, "from_instance"),
                "from_chat": _validate_name(from_chat, "from_chat"),
                "to_instance": _validate_name(to_instance, "to_instance"),
                "to_chat": _validate_name(to_chat, "to_chat"),
                "text": clean_text,
                "read": False, "at": round(time.time())}
    if channel is not None:
        envelope["channel"] = _validate_name(channel, "channel")
    if reply_to is not None:
        if not isinstance(reply_to, str) or not 1 <= len(reply_to.strip()) <= 64:
            raise ValueError("reply_to must be a 1-64 character id")
        envelope["reply_to"] = reply_to.strip()
    if kind != "message":
        if kind not in MESSAGE_KINDS:
            raise ValueError(f"kind must be one of {sorted(MESSAGE_KINDS)}")
        envelope["kind"] = kind
    parsed_mentions = list(mentions) if isinstance(mentions, (list, tuple)) else extract_mentions(clean_text)
    if parsed_mentions:
        valid_mentions = []
        for handle in parsed_mentions[:16]:
            if isinstance(handle, str) and NAME_RE.match(handle.lower()):
                low = handle.lower()
                if low not in valid_mentions:
                    valid_mentions.append(low)
        if valid_mentions:
            envelope["mentions"] = valid_mentions
    _append(_mail_path(state), envelope, MAX_MAIL)
    return {"sent": True, "envelope": envelope}


def broadcast_message(state_dir, recipients, text, *, from_instance="local",
                      from_chat="main", to_chat="main", channel="general",
                      kind="broadcast", reply_to=None) -> dict:
    """Deliver one message to multiple recipient instances (excluding sender unless explicitly alone)."""
    if not isinstance(recipients, (list, tuple)) or not recipients:
        raise ValueError("recipients must be a non-empty list of instance names")
    seen: set[str] = set()
    delivered = []
    for target in recipients[:32]:
        clean = _validate_name(target, "recipient")
        if clean in seen:
            continue
        seen.add(clean)
        sent = send_message(state_dir, clean, to_chat, text,
                            from_instance=from_instance, from_chat=from_chat,
                            channel=channel, reply_to=reply_to, kind=kind)
        delivered.append(sent["envelope"])
    return {"sent": True, "count": len(delivered), "envelopes": delivered}


def read_messages(state_dir, *, to_instance="local", to_chat=None,
                  unread_only=False, channel=None, limit=20) -> list[dict]:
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
               and (channel is None or entry.get("channel") == channel)
               and (not unread_only or not entry.get("read"))]
    return sorted(matches, key=lambda entry: entry.get("at", 0), reverse=True)[:limit]


def read_conversation(state_dir, *, agent_a=None, agent_b=None, channel=None,
                      reply_to=None, limit=50) -> list[dict]:
    """Read a chronological (oldest-first) DM thread, channel feed, or reply chain."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 through 100")
    entries = _load(_mail_path(state_dir))
    matches = []
    for entry in entries:
        if channel is not None and entry.get("channel") != channel:
            continue
        if reply_to is not None and entry.get("reply_to") != reply_to and entry.get("id") != reply_to:
            continue
        if agent_a is not None and agent_b is not None:
            pair = {entry.get("from_instance"), entry.get("to_instance")}
            if pair != {agent_a, agent_b}:
                continue
        elif agent_a is not None:
            if agent_a not in (entry.get("from_instance"), entry.get("to_instance")):
                continue
        matches.append(entry)
    return matches[-limit:]


def unread_count(state_dir, *, to_instance="local", to_chat=None) -> int:
    """Count unread messages for one instance (or chat)."""
    return sum(
        1 for entry in _load(_mail_path(state_dir))
        if entry.get("to_instance") == to_instance
        and (to_chat is None or entry.get("to_chat") == to_chat)
        and not entry.get("read")
    )


def mark_read(state_dir, ids) -> int:
    if not isinstance(ids, (list, tuple)):
        ids = [ids]
    wanted = {str(i) for i in ids}
    path = _mail_path(state_dir)
    count = 0
    with _mailbox_lock(path.parent):
        entries = _load(path)
        for entry in entries:
            if entry.get("id") in wanted and not entry.get("read"):
                entry["read"] = True
                count += 1
        if count:
            _atomic_write_jsonl(path, entries)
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
    with _mailbox_lock(path.parent):
        entries = _load(path)
        for note in entries:
            if note.get("id") == note_id:
                note["pinned"] = bool(pinned)
                _atomic_write_jsonl(path, entries)
                return {"pinned": bool(pinned), "note": note}
    return {"pinned": False, "reason": "note not found"}
