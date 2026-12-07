"""Short-lived foreground-inference lease.

The single llama-server slot is shared by human chat, benchmarks, autonomy and
company workers. Background loops should yield while a foreground request is
in flight so benchmark/chat latency is not multiplied by autonomous learning.
The lease is a tiny JSON file under <state>/inference/foreground.json with an
expiry, written atomically and removed when the request finishes. A stale lease
expires on its own, so a crashed client cannot silence learning forever.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import time

DEFAULT_TTL = 900.0
POLL = 2.0


def _path(state_dir) -> Path:
    return Path(state_dir) / "inference" / "foreground.json"


def activate(state_dir, source: str = "foreground", *, ttl: float = DEFAULT_TTL,
             now: float | None = None, token: str | None = None) -> dict:
    """Mark a foreground inference request as active."""
    current = time.time() if now is None else float(now)
    payload = {"source": str(source)[:80], "expires": round(current + float(ttl), 3),
               "pid": os.getpid(), "token": str(token or secrets.token_hex(8))}
    path = _path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def release(state_dir, *, token: str | None = None,
            source: str | None = None) -> bool:
    """Remove the lease only if it still belongs to the caller.

    `token` matches the token returned by activate(); `source` matches the
    owning producer. Without either this is the old unconditional removal.
    Returns True when a lease was removed.
    """
    payload = active(state_dir)
    if payload is None:
        return False
    if token is not None and payload.get("token") != token:
        return False
    if source is not None and payload.get("source") != source:
        return False
    try:
        _path(state_dir).unlink()
    except FileNotFoundError:
        return False
    return True


def active(state_dir, *, now: float | None = None) -> dict | None:
    """Return the live lease payload, or None when absent/expired/corrupt."""
    path = _path(state_dir)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        expires = float(payload.get("expires", 0))
    except (OSError, ValueError, TypeError):
        return None
    current = time.time() if now is None else float(now)
    if expires <= current:
        return None
    return payload


def wait(state_dir, *, stop_event=None, poll: float = POLL,
         max_wait: float | None = None) -> bool:
    """Wait until no foreground lease is active.

    Returns True when clear, False when stop_event fired or max_wait elapsed.
    Background loops call this before starting an expensive cycle.
    """
    start = time.monotonic()
    while active(state_dir) is not None:
        if stop_event is not None and stop_event.is_set():
            return False
        if max_wait is not None and time.monotonic() - start >= max_wait:
            return False
        if stop_event is not None:
            if stop_event.wait(max(0.1, float(poll))):
                return False
        else:
            time.sleep(max(0.1, float(poll)))
    return True
