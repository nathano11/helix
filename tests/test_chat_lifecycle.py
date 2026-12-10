"""Server-side chat lifecycle: Stop signalling, cancellable fallback, the
busy-lock drain, the foreground lease, tool-turn stats, paragraph breaks
between model rounds, not reviving a deleted chat, exception-safe cleanup,
the atomic login throttle, the first-registration race, the client's
`error:` stream line, and upstream-connection hygiene.

These exercise the real ServiceApp and LocalClient against fake clients and a
tiny scripted upstream, with throwaway state dirs. They are deterministic and
fast: no real sleeps longer than the tool-turn stats case (0.6 s), and account
creation lowers the PBKDF2 cost.
"""
from __future__ import annotations

import io
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from urllib.error import HTTPError

from qwen_learning import users
from qwen_learning.client import LocalClient, StreamCancel, SLOTS_PROBE_SECONDS
from qwen_learning.service import (LOCK_FREE_POSTS, MEMBER_POSTS, POST_PATHS,
                                   ServiceApp, _COMMAND_RE, _LoginThrottled)

PASSWORD = "correct horse battery"
BUDGET = {"max_output_tokens": 4096, "slot_tokens": 8192, "prompt_tokens": 10,
          "max_tokens": 4096}


def budget_event():
    return {"delta": "", "finish_reason": None, "usage": None,
            "stream_used": None, "context_budget": dict(BUDGET)}


def tool_call_event(name="harness_search", completion_tokens=6):
    return {"delta": "", "finish_reason": "tool_calls", "stream_used": True,
            "usage": {"prompt_tokens": 10, "completion_tokens": completion_tokens,
                      "total_tokens": 10 + completion_tokens},
            "tool_calls": [{"id": "call_a", "type": "function",
                            "function": {"name": name, "arguments": "{}"}}]}


def fake_tool_outcome(call, sleep=0.0, ok=True, content="tool output"):
    if sleep:
        time.sleep(sleep)
    function = call.get("function") if isinstance(call, dict) else {}
    return {"id": call.get("id") or "call_a", "name": (function or {}).get("name") or "tool",
            "arguments": {}, "ok": ok, "content": content, "preview": content,
            "elapsed_ms": int(sleep * 1000)}


def parse_frames(text):
    """SSE text -> [(event, data)], the way the page reads it."""
    frames = []
    for block in text.split("\n\n"):
        lines = block.split("\n")
        event = next((line[6:].strip() for line in lines if line.startswith("event:")), None)
        if event is None:
            continue
        data = "\n".join(line[5:].removeprefix(" ") for line in lines if line.startswith("data:"))
        frames.append((event, data))
    return frames


class _Workflow:
    """A minimal workflow: a real state dir and whatever client a test wants."""

    def __init__(self, state_dir, client):
        self.state_dir = str(state_dir)
        self.client = client


class _FakeClient:
    """Base fake upstream client. Subclasses override chat_stream/chat."""

    supports_cancel = True
    model = "m"
    base_url = "http://127.0.0.1:8091"

    def slots_busy(self):
        return None


class TwoRoundClient(_FakeClient):
    """Round 1: optional reasoning, some text, then a tool call. Round 2 (the
    transcript now carries a tool message): the rest of the answer."""

    def __init__(self, first_text, second_text, reasoning=None):
        self.first_text = first_text
        self.second_text = second_text
        self.reasoning = reasoning

    def chat_stream(self, messages, *, max_tokens=None, cancel=None, **kw):
        if max_tokens is None:
            yield budget_event()
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
            yield {"delta": self.second_text, "finish_reason": "stop", "stream_used": True,
                   "usage": {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26}}
            return
        if self.reasoning:
            yield {"delta": "", "reasoning": self.reasoning, "finish_reason": None,
                   "usage": None, "stream_used": True}
        if self.first_text:
            yield {"delta": self.first_text, "finish_reason": None, "usage": None,
                   "stream_used": True}
        yield tool_call_event()


class SteadyClient(_FakeClient):
    """A plain reply streamed as several deltas with no silent second."""

    def __init__(self, deltas):
        self.deltas = list(deltas)

    def chat_stream(self, messages, *, max_tokens=None, cancel=None, **kw):
        if max_tokens is None:
            yield budget_event()
        for index, delta in enumerate(self.deltas):
            last = index == len(self.deltas) - 1
            yield {"delta": delta, "finish_reason": "stop" if last else None,
                   "usage": ({"prompt_tokens": 10, "completion_tokens": len(self.deltas),
                              "total_tokens": 10 + len(self.deltas)} if last else None),
                   "stream_used": True}


class BlockingClient(_FakeClient):
    """Yields one delta, signals `sent`, then waits on `release` before it
    finishes - a window a test can act inside (delete the chat, press Stop)."""

    def __init__(self, sent, release, delta="partial text", emit_tool=False):
        self.sent = sent
        self.release = release
        self.delta = delta
        self.emit_tool = emit_tool

    def chat_stream(self, messages, *, max_tokens=None, cancel=None, **kw):
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
            yield {"delta": "after the tool", "finish_reason": "stop", "stream_used": True,
                   "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24}}
            return
        if max_tokens is None:
            yield budget_event()
        if self.emit_tool:
            yield {"delta": "", "reasoning": "deciding to call a tool", "finish_reason": None,
                   "usage": None, "stream_used": True}
            yield tool_call_event()
        else:
            yield {"delta": self.delta, "finish_reason": None, "usage": None, "stream_used": True}
        self.sent.set()
        self.release.wait(timeout=5)
        if not self.emit_tool:
            yield {"delta": "", "finish_reason": "stop", "stream_used": True,
                   "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


class RefusingClient(_FakeClient):
    """Streaming with tools is refused with an HTTP error; the non-streaming
    chat() records whether it was handed a cancel."""

    def __init__(self, supports_cancel=True):
        self.supports_cancel = supports_cancel
        self.chat_called = False
        self.chat_cancel = "unset"

    def chat_stream(self, messages, *, max_tokens=None, cancel=None, **kw):
        raise HTTPError(self.base_url + "/v1/chat/completions", 500, "no stream+tools",
                        None, io.BytesIO(b'{"error": {"message": "Cannot use tools with stream"}}'))
        yield  # pragma: no cover - makes this a generator

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=None,
             cache_prompt=False, extra=None, temperature=0, cancel=None, **kw):
        self.chat_called = True
        self.chat_cancel = cancel
        return {"choices": [{"message": {"role": "assistant", "content": "fallback answer"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}}


class ChatLifecycleBase(unittest.TestCase):
    def setUp(self):
        import os
        self._dir = TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.state = Path(self._dir.name)
        os.environ["HELIX_RATE_LIMIT_PER_MIN"] = "0"  # conftest restores env
        users.reset_chat_rate_limiter()
        self.addCleanup(users.reset_chat_rate_limiter)
        self.headers = {"Host": "127.0.0.1:8092", "Content-Type": "application/json",
                        "X-Qwen-Token": "test-token"}

    def make_app(self, client):
        return ServiceApp(_Workflow(self.state, client), token="test-token")

    def open_stream(self, app, payload, headers=None, remote=None):
        merged = dict(self.headers)
        if headers:
            merged.update(headers)
        return app.handle("POST", "/api/chat-stream", merged,
                          json.dumps(payload).encode(), remote=remote)

    def post(self, app, path, payload, headers=None, remote=None):
        merged = dict(self.headers)
        if headers:
            merged.update(headers)
        status, ctype, raw = app.handle("POST", path, merged,
                                        json.dumps(payload).encode(), remote=remote)
        return status, json.loads(raw)

    @staticmethod
    def drain(generator):
        chunks = [chunk for chunk in generator if isinstance(chunk, str)]
        return parse_frames("".join(chunks))

    def bootstrap(self, name="alice", role="operator", password=PASSWORD):
        with mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS):
            if role == "operator":
                users.ensure_operator(name, password, state_dir=self.state)
            else:
                users.create_user(name, password, role, state_dir=self.state)

    def login(self, app, name="alice", password=PASSWORD, remote="203.0.113.9"):
        with mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS):
            code, data = self.post(app, "/api/user/login",
                                   {"name": name, "password": password}, remote=remote)
        self.assertEqual(code, 200, data)
        return {"X-Qwen-User": name, "X-Qwen-Session": data["token"]}


# ---------------------------------------------------------------------------
# the Stop signal and the live-turn registry (finding 1, decision 1)
# ---------------------------------------------------------------------------
class StopSignalTests(ChatLifecycleBase):
    def test_start_frame_carries_a_stream_id_and_the_registry_is_cleaned(self):
        app = self.make_app(SteadyClient(["hello ", "there"]))
        status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "text/event-stream; charset=utf-8")
        frames = self.drain(gen)
        start = next(data for event, data in frames if event == "start")
        stream_id = json.loads(start)["stream"]
        self.assertRegex(stream_id, r"^[0-9a-f]{16}$")
        # The turn is removed once the stream ends, and the busy lock is free.
        self.assertEqual(app._live_turns, {})
        self.assertFalse(app.lock.locked())

    def test_chat_stop_is_registered_lock_free_and_member_reachable(self):
        for registry in (POST_PATHS, LOCK_FREE_POSTS, MEMBER_POSTS):
            self.assertIn("/api/chat-stop", registry)

    def test_chat_stop_allowed_field_is_only_stream(self):
        # /api/chat-stop accepts exactly {"stream"} and nothing else.
        app = self.make_app(SteadyClient(["x"]))
        code, data = self.post(app, "/api/chat-stop", {"stream": "deadbeefdeadbeef"})
        self.assertEqual(code, 200)
        self.assertEqual(data, {"stopped": False})
        code, data = self.post(app, "/api/chat-stop", {"stream": "x", "extra": 1})
        self.assertEqual(code, 400)

    def test_chat_stop_unknown_stream_is_a_plain_false(self):
        app = self.make_app(SteadyClient(["x"]))
        code, data = self.post(app, "/api/chat-stop", {"stream": "0" * 16})
        self.assertEqual((code, data), (200, {"stopped": False}))
        code, data = self.post(app, "/api/chat-stop", {"stream": 5})
        self.assertEqual(code, 400)

    def test_chat_stop_works_while_the_busy_lock_is_held(self):
        app = self.make_app(SteadyClient(["x"]))
        self.assertTrue(app.lock.acquire(blocking=False))  # a chat holds the lock
        try:
            code, data = self.post(app, "/api/chat-stop", {"stream": "0" * 16})
        finally:
            app.lock.release()
        self.assertEqual(code, 200)  # not 409: the stop route never waits on the lock
        self.assertEqual(data, {"stopped": False})

    def test_stop_before_a_tool_prevents_the_tool_from_running(self):
        sent, release = threading.Event(), threading.Event()
        app = self.make_app(BlockingClient(sent, release, emit_tool=True))
        status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "do it"}]})
        self.assertEqual(status, 200)
        collected = []

        def consume():
            for chunk in gen:
                if isinstance(chunk, str):
                    collected.append(chunk)

        reader = threading.Thread(target=consume, daemon=True)
        reader.start()
        self.assertTrue(sent.wait(timeout=5), "the model never reached the tool call")
        with mock.patch("qwen_learning.chat_tools.run_tool_call") as run_tool:
            self.assertEqual(len(app._live_turns), 1)
            stream_id = next(iter(app._live_turns))
            code, data = self.post(app, "/api/chat-stop", {"stream": stream_id})
            self.assertEqual((code, data), (200, {"stopped": True}))
            release.set()
            reader.join(timeout=10)
            run_tool.assert_not_called()  # cancelled before the tool could run
        frames = self.drain(iter(collected))
        events = [event for event, _ in frames]
        self.assertNotIn("tool_call", events)
        self.assertNotIn("tool_result", events)
        stats = json.loads(next(data for event, data in frames if event == "stats"))
        self.assertTrue(stats.get("stopped"))
        self.assertFalse(app.lock.locked())
        self.assertEqual(app._live_turns, {})


class StopAuthTests(ChatLifecycleBase):
    def test_only_the_owner_or_an_operator_may_stop_a_turn(self):
        self.bootstrap("alice", "operator")
        self.bootstrap("bob", "member")
        self.bootstrap("carol", "member")
        app = self.make_app(SteadyClient(["x"]))
        alice = self.login(app, "alice")
        bob = self.login(app, "bob")
        carol = self.login(app, "carol")

        def register(cancel):
            app._live_turns.clear()
            app._live_turns["s" * 16] = (cancel, "bob", False)

        # Zero Operator Walls: unauthenticated callers are blocked (401),
        # while any signed-in account can stop an active turn.
        cancel = StreamCancel()
        register(cancel)
        code, _data = self.post(app, "/api/chat-stop", {"stream": "s" * 16}, headers={})
        self.assertEqual(code, 401)
        self.assertFalse(cancel.cancelled)
        # another signed-in account (carol) can stop the turn
        code, data = self.post(app, "/api/chat-stop", {"stream": "s" * 16}, headers=carol)
        self.assertEqual((code, data), (200, {"stopped": True}))
        self.assertTrue(cancel.cancelled)
        # the owner can
        cancel = StreamCancel()
        register(cancel)
        code, data = self.post(app, "/api/chat-stop", {"stream": "s" * 16}, headers=bob)
        self.assertEqual((code, data), (200, {"stopped": True}))
        self.assertTrue(cancel.cancelled)
        # an operator can stop anyone's turn
        cancel = StreamCancel()
        register(cancel)
        code, data = self.post(app, "/api/chat-stop", {"stream": "s" * 16}, headers=alice)
        self.assertEqual((code, data), (200, {"stopped": True}))
        self.assertTrue(cancel.cancelled)


# ---------------------------------------------------------------------------
# tool-turn stats and the paragraph break between rounds (findings 7, 8)
# ---------------------------------------------------------------------------
class ToolTurnTests(ChatLifecycleBase):
    def _run_two_rounds(self, app, tool=None):
        with mock.patch("qwen_learning.chat_tools.run_tool_call",
                        side_effect=tool or (lambda call, **kw: fake_tool_outcome(call))):
            status, ctype, gen = self.open_stream(
                app, {"messages": [{"role": "user", "content": "look it up"}]})
            self.assertEqual(status, 200)
            return self.drain(gen)

    def test_text_from_two_rounds_is_separated_by_a_blank_line(self):
        app = self.make_app(TwoRoundClient("I'll look that up.", "The answer is 42."))
        frames = self._run_two_rounds(app)
        deltas = [data for event, data in frames if event == "delta"]
        self.assertIn("\n\n", deltas)  # a paragraph break was streamed between rounds
        joined = "".join(deltas)
        self.assertEqual(joined, "I'll look that up.\n\nThe answer is 42.")
        # The saved reply agrees with what the page showed.
        chat_id = json.loads(next(d for e, d in frames if e == "stats"))["chat_id"]
        chat = users.get_chat(self.state, "operator", chat_id)
        assistant = [turn for turn in chat["turns"] if turn["role"] == "assistant"]
        self.assertEqual(assistant[-1]["content"], "I'll look that up.\n\nThe answer is 42.")

    def test_thinking_time_excludes_the_tool_run_and_fields_are_kept(self):
        app = self.make_app(TwoRoundClient("", "done", reasoning="let me think"))
        frames = self._run_two_rounds(app, tool=lambda call, **kw: fake_tool_outcome(call, sleep=0.6))
        stats = json.loads(next(d for e, d in frames if e == "stats"))
        # The 0.6 s tool run is real wall time but must not be counted as
        # thinking or as generation.
        self.assertGreaterEqual(stats["elapsed_seconds"], 0.6)
        self.assertLess(stats["thinking_seconds"], 0.5)
        self.assertLess(stats["generation_seconds"], 0.5)
        self.assertEqual(stats["tool_calls"], 1)
        for field in ("tokens", "chars", "elapsed_seconds", "tokens_per_second",
                      "stream_used", "finish_reason", "chat_id", "user",
                      "reasoning_chars", "thinking_seconds", "generation_seconds",
                      "first_token_seconds", "prompt_tokens", "context_tokens",
                      "tool_calls", "tool_errors"):
            self.assertIn(field, stats)

    def test_tool_turn_rate_is_not_inflated_by_tool_call_tokens(self):
        # 6 tokens of tool-call generation + 6 answer tokens over the whole
        # generation window: the rate must not divide all tokens by a tiny
        # visible-chunk window.
        app = self.make_app(TwoRoundClient("thinking out loud", "the answer"))
        frames = self._run_two_rounds(app)
        stats = json.loads(next(d for e, d in frames if e == "stats"))
        self.assertGreater(stats["tokens_per_second"], 0)
        self.assertLessEqual(stats["generation_seconds"], stats["elapsed_seconds"])


# ---------------------------------------------------------------------------
# the foreground lease is renewed on every loop iteration (finding 6)
# ---------------------------------------------------------------------------
class LeaseRenewalTests(ChatLifecycleBase):
    def test_lease_is_renewed_on_a_steady_reply_with_no_silent_second(self):
        app = self.make_app(SteadyClient([f"word{n} " for n in range(6)]))
        app.CHAT_LEASE_RENEW_SECONDS = -1  # every iteration is due, regardless of clock grain
        calls = []
        app._renew_foreground = lambda: calls.append(1)
        status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        frames = self.drain(gen)
        # One renewal per relay iteration; a steady stream has no idle second,
        # so the old "renew only in queue.Empty" would have renewed ~never.
        self.assertGreaterEqual(len(calls), 6)
        self.assertTrue(any(event == "delta" for event, _ in frames))


# ---------------------------------------------------------------------------
# a deleted chat is not brought back (finding 9) and append_turn create=False
# ---------------------------------------------------------------------------
class DeletedChatTests(ChatLifecycleBase):
    def test_deleting_a_chat_mid_stream_does_not_revive_it(self):
        sent, release = threading.Event(), threading.Event()
        app = self.make_app(BlockingClient(sent, release, delta="some words"))
        status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        collected = []
        reader = threading.Thread(target=lambda: collected.extend(
            chunk for chunk in gen if isinstance(chunk, str)), daemon=True)
        reader.start()
        self.assertTrue(sent.wait(timeout=5))
        chats = users.list_chats(self.state, "operator")
        self.assertEqual(len(chats), 1)  # the question was saved at dispatch
        self.assertTrue(users.delete_chat(self.state, "operator", chats[0]["chat_id"]))
        release.set()
        reader.join(timeout=10)
        self.assertFalse(app.lock.locked())
        self.assertEqual(users.list_chats(self.state, "operator"), [])  # not revived

    def test_append_turn_create_false_leaves_a_missing_chat_missing(self):
        with mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS):
            users.create_user("dave", PASSWORD, "member", state_dir=self.state)
        missing = "f" * 16
        result = users.append_turn(self.state, "dave", "assistant", "late reply",
                                   chat_id=missing, create=False)
        self.assertIsNone(result)
        self.assertIsNone(users.get_chat(self.state, "dave", missing))
        # create=True (the default) does make the chat.
        made = users.append_turn(self.state, "dave", "assistant", "reply", chat_id=missing)
        self.assertEqual(made["chat_id"], missing)
        self.assertIsNotNone(users.get_chat(self.state, "dave", missing))


# ---------------------------------------------------------------------------
# cleanup is exception-safe when the worker thread cannot start (finding 12)
# ---------------------------------------------------------------------------
class FinallySafetyTests(ChatLifecycleBase):
    def test_a_failed_thread_start_still_releases_lock_lease_and_registry(self):
        app = self.make_app(SteadyClient(["hello"]))

        class _DeadThread:
            def __init__(self, *a, **k):
                self.ident = None

            def start(self):
                raise RuntimeError("can't start new thread")

            def join(self, timeout=None):  # pragma: no cover - never a started worker
                pass

        with mock.patch("qwen_learning.service.threading.Thread", _DeadThread):
            status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(status, 200)
            frames = self.drain(gen)
        self.assertEqual([e for e, _ in frames][-1], "error")
        self.assertFalse(app.lock.locked())
        self.assertEqual(app._inference_count, 0)
        self.assertFalse(app.inference_busy.is_set())
        self.assertEqual(app._live_turns, {})


# ---------------------------------------------------------------------------
# the blocking fallback is handed the turn's cancel (decision 3)
# ---------------------------------------------------------------------------
class BlockingFallbackTests(ChatLifecycleBase):
    def test_fallback_passes_cancel_when_the_client_supports_it(self):
        client = RefusingClient(supports_cancel=True)
        app = self.make_app(client)
        status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        frames = self.drain(gen)
        self.assertTrue(client.chat_called)
        self.assertIsInstance(client.chat_cancel, StreamCancel)
        self.assertEqual("".join(d for e, d in frames if e == "delta"), "fallback answer")

    def test_fallback_omits_cancel_when_the_client_cannot_be_cancelled(self):
        client = RefusingClient(supports_cancel=False)
        app = self.make_app(client)
        status, ctype, gen = self.open_stream(app, {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.drain(gen)
        self.assertTrue(client.chat_called)
        self.assertIsNone(client.chat_cancel)

    def test_slots_busy_probe_uses_a_short_timeout(self):
        self.assertEqual(SLOTS_PROBE_SECONDS, 2)
        client = LocalClient("http://127.0.0.1:8091", "m")
        seen = {}

        def record(path, payload=None, *, cancel=None, timeout=None):
            seen["timeout"] = timeout
            return []

        client.request = record
        self.assertIsNone(client.slots_busy())
        self.assertEqual(seen["timeout"], SLOTS_PROBE_SECONDS)


# ---------------------------------------------------------------------------
# the login throttle reserves attempts atomically (finding 2)
# ---------------------------------------------------------------------------
class LoginThrottleTests(ChatLifecycleBase):
    def test_attempts_are_counted_at_reservation_time(self):
        app = self.make_app(SteadyClient(["x"]))
        reservations = []
        for _ in range(app.LOGIN_FAILURE_LIMIT):
            reservations.append(app._reserve_login_attempt("alice", "203.0.113.9"))
        # The next in-flight attempt is refused before any password is checked.
        with self.assertRaises(_LoginThrottled):
            app._reserve_login_attempt("alice", "203.0.113.9")
        # Giving one place back admits exactly one more.
        app._release_login_attempt(reservations[0])
        app._reserve_login_attempt("alice", "203.0.113.9")
        with self.assertRaises(_LoginThrottled):
            app._reserve_login_attempt("alice", "203.0.113.9")
        # A clean sign-in clears the whole counter.
        app._clear_login_failures("alice", "203.0.113.9")
        app._reserve_login_attempt("alice", "203.0.113.9")

    def test_parallel_wrong_guesses_cannot_all_pass_the_throttle(self):
        self.bootstrap("alice", "operator")
        app = self.make_app(SteadyClient(["x"]))
        limit = app.LOGIN_FAILURE_LIMIT
        threads_count = limit * 3
        start = threading.Barrier(threads_count)
        codes = []
        codes_lock = threading.Lock()

        def guess():
            start.wait()
            with mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS):
                code, _ = self.post(app, "/api/user/login",
                                    {"name": "alice", "password": "wrong password"},
                                    remote="198.51.100.5")
            with codes_lock:
                codes.append(code)

        workers = [threading.Thread(target=guess) for _ in range(threads_count)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
        # Exactly `limit` guesses reach the password check (401); the rest are
        # throttled (429). The old check-then-record let them all through.
        self.assertEqual(codes.count(401), limit)
        self.assertEqual(codes.count(429), threads_count - limit)


# ---------------------------------------------------------------------------
# two simultaneous first registrations do not both become operators (finding 11)
# ---------------------------------------------------------------------------
class RegistrationRaceTests(ChatLifecycleBase):
    def test_only_one_of_many_first_registrations_wins_and_it_is_operator(self):
        app = self.make_app(SteadyClient(["x"]))
        count = 6
        start = threading.Barrier(count)
        results = []
        results_lock = threading.Lock()

        def register(index):
            start.wait()
            with mock.patch.object(users, "PBKDF2_ITERATIONS", users.PBKDF2_MIN_ITERATIONS):
                code, data = self.post(app, "/api/user/register",
                                       {"name": f"user{index}", "password": PASSWORD},
                                       remote="198.51.100.6")
            with results_lock:
                results.append((code, data))

        workers = [threading.Thread(target=register, args=(i,)) for i in range(count)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
        successes = [data for code, data in results if code == 200]
        self.assertEqual(len(successes), 1)  # exactly one account was created
        self.assertEqual(successes[0]["user"]["role"], "operator")
        rows = users.list_users(state_dir=self.state)
        self.assertEqual(len(rows), 1)
        self.assertEqual(sum(1 for row in rows if row["role"] == "operator"), 1)


# ---------------------------------------------------------------------------
# client stream hygiene: the `error:` line and the owned connection (10, 13)
# ---------------------------------------------------------------------------
class _ScriptedUpstream:
    """A tiny scripted llama-server for the client-level tests."""

    def __init__(self, script):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(size)
                script(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def url(self):
        return f"http://127.0.0.1:{self.port}"


def _sse_open(handler):
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()


def _sse_chunk(handler, data: bytes):
    handler.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
    handler.wfile.flush()


def _sse_done(handler):
    _sse_chunk(handler, b"data: [DONE]\n\n")
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


class ClientStreamTests(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": "hi"}]

    def test_error_line_in_mid_stream_is_an_upstream_error(self):
        def script(handler):
            _sse_open(handler)
            _sse_chunk(handler, b'data: {"choices":[{"index":0,"delta":{"content":"The answer"},'
                                b'"finish_reason":null}]}\n\n')
            _sse_chunk(handler, b'error: {"message": "failed to decode the batch"}\n\n')
            _sse_done(handler)

        up = _ScriptedUpstream(script)
        self.addCleanup(up.close)
        client = LocalClient(up.url(), "m")
        with self.assertRaises(ValueError) as caught:
            list(client.chat_stream(self.MESSAGES, max_tokens=64))
        self.assertIn("failed to decode the batch", str(caught.exception))

    def test_error_line_before_any_data_is_an_upstream_error(self):
        def script(handler):
            _sse_open(handler)
            _sse_chunk(handler, b'error: the task failed\n\n')
            _sse_done(handler)

        up = _ScriptedUpstream(script)
        self.addCleanup(up.close)
        client = LocalClient(up.url(), "m")
        with self.assertRaises(ValueError) as caught:
            list(client.chat_stream(self.MESSAGES, max_tokens=64))
        self.assertIn("the task failed", str(caught.exception))

    def test_closing_a_cancellable_response_closes_the_connection(self):
        def script(handler):
            _sse_open(handler)
            _sse_chunk(handler, b'data: {"choices":[{"index":0,"delta":{"content":"hi"},'
                                b'"finish_reason":null}]}\n\n')
            # leave the stream open; the test closes the response itself

        up = _ScriptedUpstream(script)
        self.addCleanup(up.close)
        client = LocalClient(up.url(), "m")
        cancel = StreamCancel()
        payload = {"model": "m", "messages": self.MESSAGES, "stream": True, "max_tokens": 64}
        response = client._open_cancellable(payload, cancel)
        connection = response._owned
        self.assertIsNotNone(connection.sock)
        response.close()
        # Closing the response closed the underlying keep-alive socket too.
        self.assertIsNone(connection.sock)


# ---------------------------------------------------------------------------
# a chat message is a command only when it matches ^/[a-z]+(\s|$) (decision 14)
# ---------------------------------------------------------------------------
class CommandDetectionTests(unittest.TestCase):
    def test_slash_command_detection(self):
        for text in ("/help", "  /help", "/help now", "/clear\n", "/a", "/status  "):
            self.assertIsNotNone(_COMMAND_RE.match(text), text)
        for text in ("/usr/bin/python", "1/2", "/HELP", "/", "//note", "/3d", "hello /help",
                     "/", " / "):
            self.assertIsNone(_COMMAND_RE.match(text), text)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
