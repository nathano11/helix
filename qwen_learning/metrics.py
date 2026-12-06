"""Thread-safe service metrics: namespaced counters with snapshots.

Wired into the serve (requests/streams/failures/receipts counters); this module stays stdlib-only and
dependency-free so it can never drag the service down.
"""
from __future__ import annotations

import threading


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}

    def inc(self, name: str, amount: int = 1) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("metric names must be non-empty strings")
        amount = int(amount)
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + amount

    def get(self, name: str, default: int = 0) -> int:
        with self._lock:
            return self._counters.get(name, default)

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._counters)

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
