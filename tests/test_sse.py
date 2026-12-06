"""SSE framing and the live-TPS chunk streamer."""
import re

from qwen_learning.sse import format_sse, stream_reply


def test_format_sse_spec_shape():
    frame = format_sse(id="1", event="delta", data="hello")
    assert frame.endswith("\n\n")
    lines = frame.rstrip("\n").split("\n")
    assert "id: 1" in lines
    assert "event: delta" in lines
    assert "data: hello" in lines


def test_multiline_data_gets_prefixes():
    frame = format_sse(event="stats", data="a\nb")
    assert "data: a" in frame
    assert "data: b" in frame


def test_stream_emits_deltas_heartbeats_and_stats():
    chunks = ["hel", "lo ", "wor", "ld"]
    frames = list(stream_reply(chunks, started=100.0, heartbeat_every=2))
    deltas = [f for f in frames if "event: delta" in f]
    stats = [f for f in frames if "event: stats" in f]
    assert len(deltas) == 4
    assert len(stats) == 1
    payload = stats[0].split("data: ", 1)[1].strip()
    assert '"tokens"' in payload
    assert '"tokens_per_second"' in payload
    # heartbeats appear after every 2 chunks
    assert sum(1 for f in frames if f == ": heartbeat\n\n") == 2


def test_token_estimate_matches_chars_over_4():
    frames = list(stream_reply(["x" * 40], started=0.0))
    stats = frames[-1]
    assert '"tokens": 10' in stats
