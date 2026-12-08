"""Tests for the foreground-inference lease."""
from __future__ import annotations

import json
import select
import socket
import threading
import tempfile
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from qwen_learning import foreground


class ForegroundTests(unittest.TestCase):
    def test_activate_active_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            self.assertIsNone(foreground.active(state))
            payload = foreground.activate(state, "test", ttl=60)
            self.assertGreater(payload["expires"], time.time())
            self.assertEqual(foreground.active(state)["source"], "test")
            foreground.release(state)
            self.assertIsNone(foreground.active(state))
            foreground.release(state)  # idempotent

    def test_expired_lease_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            foreground.activate(state, "old", ttl=1, now=time.time() - 10)
            self.assertIsNone(foreground.active(state))

    def test_wait_returns_when_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            foreground.activate(state, "busy", ttl=60)
            stopped = threading.Event()
            stopped.set()
            self.assertFalse(foreground.wait(state, stop_event=stopped, poll=0.1))
            foreground.release(state)
            self.assertTrue(foreground.wait(state, poll=0.1))


    def test_release_is_owner_aware(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            payload = foreground.activate(state, "inference", ttl=60, token="mine")
            self.assertFalse(foreground.release(state, token="other"))
            self.assertFalse(foreground.release(state, source="gpu-tune"))
            self.assertIsNotNone(foreground.active(state))
            self.assertTrue(foreground.release(state, token="mine"))
            self.assertIsNone(foreground.active(state))
            self.assertFalse(foreground.release(state, source="gpu-tune"))

    def test_release_retries_a_locked_file_then_succeeds(self) -> None:
        # On Windows a concurrent active() read holds the lease open for a
        # moment and unlink raises PermissionError; release must retry, not fail.
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            foreground.activate(state, "inference", ttl=60)
            real_unlink = Path.unlink
            calls = {"n": 0}

            def flaky_unlink(self, *args, **kwargs):
                calls["n"] += 1
                if calls["n"] < 3:
                    raise PermissionError(32, "in use by another process")
                return real_unlink(self, *args, **kwargs)

            with mock.patch.object(Path, "unlink", flaky_unlink):
                self.assertTrue(foreground.release(state))
            self.assertGreaterEqual(calls["n"], 3)
            self.assertIsNone(foreground.active(state))

    def test_release_expires_the_lease_in_place_when_it_can_never_unlink(self) -> None:
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            state = Path(td)
            foreground.activate(state, "inference", ttl=60)

            def always_locked(self, *args, **kwargs):
                raise PermissionError(32, "in use by another process")

            with mock.patch.object(Path, "unlink", always_locked):
                self.assertTrue(foreground.release(state))
            # The husk may linger, but it now reads as expired, so no lease is active.
            self.assertIsNone(foreground.active(state))


class _Generating:
    """A model client double: generates until released, or until hung up on."""
    supports_cancel = True
    model = "double"

    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, messages, cancel=None, **options):
        self.calls.append((cancel, options))
        self.started.set()
        if cancel is None:
            return {"answer": "ran to the end"}
        while not self.release.wait(0.01):
            if cancel.cancelled:
                raise ConnectionError("the caller hung up")
        return {"answer": "finished"}


def _wait_for(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


class YieldingClientTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)

    def wrap(self, client, **options):
        options.setdefault("poll", 0.02)
        options.setdefault("enabled", lambda: True)
        return foreground.yielding(client, self.state, **options)

    def test_passes_everything_else_through(self):
        client = _Generating()
        wrapped = self.wrap(client)
        self.assertEqual(wrapped.model, "double")
        self.assertIs(foreground.yielding(wrapped, self.state), wrapped)
        client.release.set()
        self.assertEqual(wrapped.chat([{"role": "user", "content": "hi"}], max_tokens=8),
                         {"answer": "finished"})
        self.assertEqual(client.calls[0][1], {"max_tokens": 8})

    def test_waits_for_a_chat_before_it_starts(self):
        client = _Generating()
        client.release.set()
        wrapped = self.wrap(client)
        lease = foreground.activate(self.state, "inference", ttl=60)
        result = {}
        worker = threading.Thread(target=lambda: result.update(wrapped.chat([])), daemon=True)
        worker.start()
        time.sleep(0.15)
        self.assertEqual(client.calls, [], "a background call must not start while someone is chatting")
        foreground.release(self.state, token=lease["token"])
        worker.join(5)
        self.assertEqual(result, {"answer": "finished"})

    def test_gives_the_model_back_when_a_chat_starts_and_resumes_after(self):
        client = _Generating()
        wrapped = self.wrap(client)
        result = {}
        worker = threading.Thread(target=lambda: result.update(wrapped.chat([], max_tokens=64)), daemon=True)
        worker.start()
        self.assertTrue(client.started.wait(5))
        lease = foreground.activate(self.state, "inference", ttl=60)
        self.assertTrue(_wait_for(lambda: wrapped.interruptions == 1), "the running call was not cut off")
        self.assertTrue(client.calls[0][0].cancelled)
        time.sleep(0.1)
        self.assertEqual(len(client.calls), 1, "it must wait for the chat to end before starting again")
        foreground.release(self.state, token=lease["token"])
        self.assertTrue(_wait_for(lambda: len(client.calls) == 2))
        client.release.set()
        worker.join(5)
        self.assertEqual(result, {"answer": "finished"})
        self.assertEqual(client.calls[1][1], {"max_tokens": 64})

    def test_runs_to_the_end_after_the_allowed_interruptions(self):
        client = _Generating()
        wrapped = self.wrap(client, retries=1, max_wait=0.05)
        result = {}
        worker = threading.Thread(target=lambda: result.update(wrapped.chat([])), daemon=True)
        worker.start()
        self.assertTrue(client.started.wait(5))
        foreground.activate(self.state, "inference", ttl=60)  # never released: a chat that will not end
        worker.join(5)
        self.assertFalse(worker.is_alive(), "background work must not starve forever")
        self.assertEqual(result, {"answer": "ran to the end"})
        self.assertEqual(wrapped.interruptions, 1)
        self.assertIsNone(client.calls[-1][0])

    def test_a_real_failure_is_not_mistaken_for_an_interruption(self):
        class Broken(_Generating):
            def chat(self, messages, cancel=None, **options):
                raise OSError("model server is down")
        wrapped = self.wrap(Broken())
        with self.assertRaises(OSError):
            wrapped.chat([])
        self.assertEqual(wrapped.interruptions, 0)

    def test_switched_off_it_neither_waits_nor_interrupts(self):
        client = _Generating()
        wrapped = self.wrap(client, enabled=lambda: False)
        foreground.activate(self.state, "inference", ttl=60)
        self.assertEqual(wrapped.chat([]), {"answer": "ran to the end"})

    def test_a_stop_request_ends_the_wait(self):
        stop = threading.Event()
        wrapped = self.wrap(_Generating(), stop_event=stop)
        foreground.activate(self.state, "inference", ttl=60)
        stop.set()
        with self.assertRaises(InterruptedError):
            wrapped.chat([])

    def test_a_client_that_cannot_be_cut_off_still_waits(self):
        class Plain:
            def __init__(self):
                self.calls = 0

            def chat(self, messages, **options):
                self.calls += 1
                return {"answer": "plain"}
        client = Plain()
        wrapped = self.wrap(client)
        self.assertEqual(wrapped.chat([]), {"answer": "plain"})
        self.assertEqual(client.calls, 1)


class _ModelServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _ModelHandler)
        self.started = threading.Event()
        self.hung_up = threading.Event()
        self.finish = threading.Event()


class _ModelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.started.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not self.server.finish.is_set():
            # Like llama-server: stop generating once the caller has hung up.
            readable, _, _ = select.select([self.connection], [], [], 0.02)
            if readable:
                try:
                    alive = self.connection.recv(1, socket.MSG_PEEK)
                except OSError:
                    alive = b""
                if not alive:
                    self.server.hung_up.set()
                    self.close_connection = True
                    return
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "done"},
                                        "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class CancellableCompletionTests(unittest.TestCase):
    """The hang-up itself, over a real socket: it is what frees the model."""

    def setUp(self):
        from qwen_learning.client import LocalClient
        self.server = _ModelServer()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.client = LocalClient(f"http://127.0.0.1:{self.server.server_address[1]}", "double", timeout=10)

    def test_cancel_hangs_up_on_a_completion_that_is_still_generating(self):
        from qwen_learning.client import StreamCancel
        cancel = StreamCancel()
        outcome = {}

        def call():
            try:
                outcome["result"] = self.client.chat([{"role": "user", "content": "hi"}], max_tokens=16,
                                                     cancel=cancel)
            except Exception as exc:  # noqa: BLE001 - the test inspects it
                outcome["error"] = exc
        worker = threading.Thread(target=call, daemon=True)
        worker.start()
        self.assertTrue(self.server.started.wait(15))
        cancel.cancel()
        self.assertTrue(self.server.hung_up.wait(5), "the model server never saw the caller leave")
        worker.join(5)
        self.assertIn("error", outcome)

    def test_a_cancellable_completion_that_is_left_alone_returns_normally(self):
        from qwen_learning.client import StreamCancel
        self.server.finish.set()
        reply = self.client.chat([{"role": "user", "content": "hi"}], max_tokens=16, cancel=StreamCancel())
        self.assertEqual(reply["choices"][0]["message"]["content"], "done")

    def test_the_wrapper_frees_a_real_server_for_a_chat(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        state = Path(directory.name)
        wrapped = foreground.yielding(self.client, state, poll=0.02, enabled=lambda: True)
        outcome = {}
        worker = threading.Thread(
            target=lambda: outcome.update(wrapped.chat([{"role": "user", "content": "hi"}], max_tokens=16)),
            daemon=True)
        worker.start()
        self.assertTrue(self.server.started.wait(5))
        lease = foreground.activate(state, "inference", ttl=60)
        self.assertTrue(self.server.hung_up.wait(15), "the background call kept the model while a chat waited")
        self.server.started.clear()
        self.server.finish.set()  # the next attempt may finish
        foreground.release(state, token=lease["token"])
        worker.join(30)
        self.assertEqual(outcome["choices"][0]["message"]["content"], "done")
        # The background call was cut off at least once while a chat held the
        # lease, then recovered. The exact count is timing-dependent (a lease
        # read can still see the lease on the first retry poll), so it is not
        # pinned to 1: the contract is "yields to a chat, then finishes".
        self.assertGreaterEqual(wrapped.interruptions, 1)


if __name__ == "__main__":
    unittest.main()
