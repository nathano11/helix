"""Tests for the foreground-inference lease."""
from __future__ import annotations

import threading
import tempfile
import time
import unittest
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


if __name__ == "__main__":
    unittest.main()
