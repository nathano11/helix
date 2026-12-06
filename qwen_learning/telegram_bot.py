"""Telegram remote control: a pure-stdlib long-polling bot threaded into
the serve. Messages hit the same command surface and chat flow as the
dashboard, so the harness is reachable from a phone anywhere.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MAX_MESSAGE = 4000
POLL_TIMEOUT = 25


def _call(token: str, method: str, payload: dict, timeout: int = 30) -> dict:
    url = f"https://api.telegram.org/bot{token}/{method}"
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read(1 << 20))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    except ValueError:
        return {"ok": False, "error": "non-JSON response"}


class TelegramBot:
    """Long-polling bot; every inbound message runs through the handler."""

    def __init__(self, token: str, chat_id: int, handler, *, poll_timeout=25):
        if not isinstance(token, str) or not token:
            raise ValueError("telegram token must be a non-empty string")
        if not isinstance(chat_id, int):
            raise ValueError("telegram chat id must be an integer")
        self.token = token
        self.chat_id = chat_id
        self.handler = handler
        self.poll_timeout = max(1, min(int(poll_timeout), 60))
        self.running = False
        self.thread = None
        self.handled = 0
        self.last_error = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False

    def _loop(self):
        offset = 0
        while self.running:
            result = _call(self.token, "getUpdates",
                           {"offset": offset, "timeout": self.poll_timeout})
            if not result.get("ok"):
                self.last_error = result.get("error", "unknown")[:200]
                time.sleep(max(1, self.poll_timeout))
                continue
            for update in result.get("result", []):
                offset = max(offset, int(update.get("update_id", 0)) + 1)
                message = update.get("message") or {}
                chat = message.get("chat") or {}
                if int(chat.get("id", 0)) != self.chat_id:
                    continue
                text = message.get("text") or ""
                if text.strip():
                    reply = self.handler(text[:MAX_MESSAGE])[:MAX_MESSAGE]
                    _call(self.token, "sendMessage",
                          {"chat_id": self.chat_id, "text": reply})
                    self.handled += 1
            time.sleep(1)
