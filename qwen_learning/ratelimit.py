"""Thread-safe token-bucket rate limiting, stdlib-only.

One bucket per API token key; capacity refills continuously at the
configured rate. Configurable through HELIX_RATE_LIMIT_PER_MIN and
HELIX_RATE_LIMIT_BURST so operators can tune without code changes.
"""
from __future__ import annotations

import os
import threading
import time

DEFAULT_PER_MIN = 60
DEFAULT_BURST = 30


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


class RateLimiter:
    MAX_KEYS = 4096

    def __init__(self, rate_per_min: int | None = None, burst: int | None = None):
        self.rate_per_min = rate_per_min if rate_per_min is not None \
            else _env_int("HELIX_RATE_LIMIT_PER_MIN", DEFAULT_PER_MIN)
        self.burst = burst if burst is not None \
            else _env_int("HELIX_RATE_LIMIT_BURST", DEFAULT_BURST)
        self._lock = threading.Lock()
        self._tokens: dict[str, float] = {}
        self._last: dict[str, float] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        """Take one token for key; False when the bucket is empty."""
        now = now if now is not None else time.monotonic()
        with self._lock:
            if key not in self._tokens and len(self._tokens) >= self.MAX_KEYS:
                # Evict oldest-touched bucket to guarantee bounded memory under key spray
                oldest = min(self._last, key=self._last.get)
                self._tokens.pop(oldest, None)
                self._last.pop(oldest, None)
            tokens = self._tokens.get(key, float(self.burst))
            last = self._last.get(key, now)
            refill_rate = self.rate_per_min / 60.0
            tokens = min(float(self.burst), tokens + max(0.0, now - last) * refill_rate)
            if tokens < 1.0:
                self._tokens[key] = tokens
                self._last[key] = now
                return False
            self._tokens[key] = tokens - 1.0
            self._last[key] = now
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._tokens.pop(key, None)
            self._last.pop(key, None)
