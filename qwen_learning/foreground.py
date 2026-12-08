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
import threading
import time

DEFAULT_TTL = 900.0
POLL = 2.0
YIELD_POLL = 1.0
YIELD_MAX_WAIT = 1800.0
YIELD_RETRIES = 2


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
    return _remove_lease(_path(state_dir), payload)


def _remove_lease(path, payload) -> bool:
    """Delete the lease file, tolerating a reader that briefly holds it open.

    On Windows a concurrent active() read (the yielding watcher polls it) keeps
    a handle on the file for a moment, and unlink then raises PermissionError
    (WinError 32). The reader closes within microseconds, so a short retry
    almost always wins; if it somehow does not, overwrite the lease with an
    already-expired copy so active() stops reporting it and a later call
    removes the husk. Either way the lease is effectively released.
    """
    deadline = time.monotonic() + 1.0
    while True:
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except PermissionError:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
    try:
        expired = {"source": payload.get("source"), "expires": round(time.time() - 1, 3),
                   "pid": os.getpid(), "token": payload.get("token")}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(expired, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)  # atomic; active() now sees it expired even if the husk lingers
        return True
    except OSError:
        return False  # the stale lease will expire on its own TTL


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


def _chat_priority(state_dir) -> bool:
    """The chat_priority switch, read fresh so a change needs no restart."""
    try:
        from . import settings
        return bool(settings.enabled("chat_priority", state_dir))
    except Exception:  # noqa: BLE001 - no registry or an odd state dir: keep yielding
        return True


class Yielding:
    """A model client for background work that gives the model back to people.

    llama-server answers one request at a time here, so a chat that arrives
    while a background generation is running would wait for all of it. Every
    chat() through this wrapper first waits for the foreground lease to clear.
    While its own request is generating, a watcher polls the lease and closes
    the connection as soon as one appears, which makes llama-server stop and
    free the slot; the call then starts again once the lease is gone.

    After `retries` interruptions a call runs to the end, and no wait is longer
    than `max_wait`, so background work is delayed but never starved. Anything
    else is passed straight through to the wrapped client.
    """

    def __init__(self, client, state_dir, *, stop_event=None, poll=YIELD_POLL,
                 max_wait=YIELD_MAX_WAIT, retries=YIELD_RETRIES, enabled=None):
        self._client = client
        self._state_dir = state_dir
        self._stop_event = stop_event
        self._poll = max(0.05, float(poll))
        self._max_wait = max_wait
        self._retries = max(0, int(retries))
        self._enabled = enabled if callable(enabled) else (lambda: _chat_priority(state_dir))
        self.interruptions = 0

    def __getattr__(self, name):
        return getattr(self._client, name)

    def _watch(self, cancel, done):
        while not done.wait(self._poll):
            if active(self._state_dir) is not None:
                cancel.cancel()
                return

    def chat(self, messages, **options):
        try:
            yielding = bool(self._enabled())
        except Exception:  # noqa: BLE001 - never let the switch break a model call
            yielding = True
        if not yielding:
            return self._client.chat(messages, **options)
        can_cancel = getattr(self._client, "supports_cancel", False) is True and "cancel" not in options
        interrupted = 0
        while True:
            wait(self._state_dir, stop_event=self._stop_event, poll=self._poll, max_wait=self._max_wait)
            if self._stop_event is not None and self._stop_event.is_set():
                raise InterruptedError("stopped while waiting for the model")
            if not can_cancel or interrupted >= self._retries:
                return self._client.chat(messages, **options)
            from .client import StreamCancel
            cancel, done = StreamCancel(), threading.Event()
            watcher = threading.Thread(target=self._watch, args=(cancel, done),
                                       name="helix-yield-watch", daemon=True)
            watcher.start()
            try:
                return self._client.chat(messages, cancel=cancel, **options)
            except Exception:
                if not cancel.cancelled:
                    raise  # a real failure, not our own hang-up
                interrupted += 1
                self.interruptions += 1
            finally:
                done.set()
                watcher.join(timeout=self._poll + 1.0)


def yielding(client, state_dir, **options):
    """Wrap `client` so its chat() calls yield to the foreground lease."""
    if isinstance(client, Yielding):
        return client
    return Yielding(client, state_dir, **options)
