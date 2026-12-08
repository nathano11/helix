"""Server-Sent Events for the harness chat: framing and a chunk streamer
with live tokens-per-second estimates.

format_sse follows the SSE wire spec (optional id:/event: lines, every
payload line prefixed with "data:", terminated by a blank line).
stream_reply is a synchronous generator over an iterable of text chunks:
each chunk emits a "delta" event, heartbeats ("comment" lines) go out
without burning tokens, and a final "stats" event reports total tokens,
elapsed seconds, and tokens per second. The service layer feeds this generator
into the async HTTP layer.
"""
from __future__ import annotations

import time
from typing import Iterable, Iterator

HEARTBEAT_EVERY = 8  # chunks between heartbeat comments


def format_sse(id: str | None = None, event: str | None = None,
               data: str = "") -> str:
    """One SSE frame; data may contain newlines (each line gets the
    data: prefix). Rejects CR/LF/NUL in id/event and normalizes CR in data."""
    lines = []
    if id is not None:
        if any(ch in id for ch in ("\r", "\n", "\x00")):
            raise ValueError("SSE id must not contain CR, LF, or NUL")
        lines.append(f"id: {id}")
    if event is not None:
        if any(ch in event for ch in ("\r", "\n", "\x00")):
            raise ValueError("SSE event must not contain CR, LF, or NUL")
        lines.append(f"event: {event}")
    normalized = str(data).replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def _token_estimate(chars: int) -> int:
    """The same chars/4 estimate the chat endpoint uses."""
    return max(1, chars // 4) if chars else 0


def stream_reply(chunks: Iterable[str], started: float | None = None,
                 heartbeat_every: int = HEARTBEAT_EVERY) -> Iterator[str]:
    """Emit delta events per chunk, periodic heartbeat comments, and a
    final stats event with the running token estimate."""
    started = started if started is not None else time.perf_counter()
    total_chars = 0
    index = 0
    for chunk in chunks:
        index += 1
        total_chars += len(chunk)
        yield format_sse(event="delta", data=chunk)
        if index % heartbeat_every == 0:
            yield ": heartbeat\n\n"
    elapsed = max(time.perf_counter() - started, 1e-9)
    tokens = _token_estimate(total_chars)
    stats = (f'{{"tokens": {tokens}, "chars": {total_chars}, '
             f'"elapsed_seconds": {elapsed:.3f}, '
             f'"tokens_per_second": {tokens / elapsed:.2f}}}')
    yield format_sse(event="stats", data=stats)
