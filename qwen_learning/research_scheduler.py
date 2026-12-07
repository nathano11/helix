"""One interruptible research worker for the HELIX service."""

import json
import threading
import time
from pathlib import Path

from .learning import _atomic


class ResearchBusy(ValueError):
    """An existing run has to finish before another can start."""


class ResearchScheduler:
    config_name = "research-control.json"

    def __init__(self, state_dir, chat, foreground_busy):
        from .research import ResearchCycle

        self.state_dir = Path(state_dir)
        self.path = self.state_dir / self.config_name
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.thread = None
        self.enabled = False
        self.interval = 300
        self.seed = ""
        self.mode = "idle"
        self.phase = "idle"
        self.error = None
        self.next_at = None
        self.chat = chat
        self.foreground_busy = foreground_busy
        self.engine = ResearchCycle(state_dir, self._background_chat)
        if self.path.exists():
            try:
                config = json.loads(self.path.read_text(encoding="utf-8"))
                if (type(config) is not dict or type(config.get("enabled")) is not bool
                        or type(config.get("interval_seconds")) is not int
                        or not 10 <= config["interval_seconds"] <= 86400
                        or type(config.get("seed", "")) is not str
                        or len(config.get("seed", "")) > 400):
                    raise ValueError("invalid research configuration")
                self.enabled = config["enabled"]
                self.interval = config["interval_seconds"]
                self.seed = config.get("seed", "")
            except (ValueError, OSError):
                self.error = "Research configuration could not be loaded. Start research to replace it."

    def _save(self, enabled, interval, seed):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _atomic(self.path, {"enabled": enabled, "interval_seconds": interval, "seed": seed})
        self.enabled, self.interval, self.seed = enabled, interval, seed

    def _background_chat(self, *args, **kwargs):
        # Give foreground chats, benchmarks and GPU tuning priority before
        # every model turn, including parallel swarm arms. Never hold the
        # chat lock.
        from . import foreground
        while (foreground.active(self.state_dir) is not None
               or self.foreground_busy()) and not self.cancel.wait(0.2):
            pass
        if self.cancel.is_set():
            raise InterruptedError("Research stopped")
        extra = dict(kwargs.get("extra") or {})
        extra.setdefault("id_slot", 0)  # background research stays on the reserved slot
        kwargs["extra"] = extra
        return self.chat(*args, **kwargs)

    def resume(self):
        with self.lock:
            if self.enabled and self.thread is None:
                self._launch("continuous", self.seed)

    def start(self, mode, *, interval=None, topic=""):
        with self.lock:
            if self.thread is not None:
                if (mode == self.mode == "continuous" and not self.cancel.is_set()
                        and not topic and interval in (None, self.interval)):
                    return
                raise ResearchBusy("Research is already active. Stop the current run before starting another.")
            if mode == "continuous":
                self._save(True, interval if interval is not None else self.interval, topic)
            self._launch(mode, topic)

    def _launch(self, mode, topic):
        self.cancel.clear()
        self.mode, self.phase, self.error = mode, "researching", None
        self.thread = threading.Thread(target=self._run, args=(mode, topic),
                                       daemon=True, name="helix-research")
        try:
            self.thread.start()
        except RuntimeError:
            self.thread = None
            self.mode, self.phase = "idle", "idle"
            raise

    def _run(self, mode, topic):
        failures = 0
        try:
            while not self.cancel.is_set():
                with self.lock:
                    if self.cancel.is_set():
                        break
                    self.phase, self.next_at = "researching", None
                try:
                    self.engine.step(topic, cancelled=self.cancel.is_set)
                    failures = 0
                    error = None
                except InterruptedError:
                    if self.cancel.is_set():
                        break
                    failures += 1
                    error = "Research interrupted by an upstream request."
                except Exception as exc:
                    # A failed search, inference request or write is observable
                    # and retryable. A single failure must not kill the service.
                    failures += 1
                    error = str(exc)[:300] or type(exc).__name__
                with self.lock:
                    if self.cancel.is_set():
                        break
                    self.error = error
                    if mode == "once":
                        break
                    # The optional topic seeds the first attempt only. Subsequent
                    # cycles choose a new question even after a rejected seed.
                    if self.seed:
                        try:
                            self._save(True, self.interval, "")
                        except OSError as exc:
                            failures += 1
                            self.error = f"Research configuration write failed: {exc}"[:300]
                    topic = ""
                    delay = max(self.interval, min(3600, 10 * 2 ** min(failures, 9))) if failures else self.interval
                    self.phase = "backoff" if failures else "waiting"
                    self.next_at = time.time() + delay
                self.cancel.wait(delay)
        finally:
            with self.lock:
                self.mode, self.phase, self.next_at = "idle", "idle", None
                self.thread = None

    def stop(self, *, persist=True):
        with self.lock:
            if persist and self.enabled:
                self._save(False, self.interval, "")
            self.cancel.set()
            if self.thread is not None:
                self.phase, self.next_at = "stopping", None
            return self.thread

    def close(self):
        thread = self.stop(persist=False)
        if thread is not None:
            thread.join(timeout=1)

    def status(self, query=""):
        data = self.engine.status()
        if query:
            data["notes"] = self.engine.recall(query, limit=5)
        with self.lock:
            return {**data, "enabled": self.enabled, "mode": self.mode, "phase": self.phase,
                    "running": self.phase in {"researching", "stopping"},
                    "interval_seconds": self.interval, "next_cycle_at": self.next_at,
                    "last_error": self.error}
