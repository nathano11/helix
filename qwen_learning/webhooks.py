"""Webhooks: env-gated, OFF by default.

HELIX_WEBHOOK_URLS is a comma-separated list of http(s) URLs. notify()
posts a compact, SANITIZED JSON payload - never the API token, prompts,
or full receipts - with a 5s timeout and exactly one retry per target.
Delivery is best-effort: notify() never raises, so the harness contract
never depends on a webhook landing.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

TIMEOUT_SECONDS = 5
RETRIES = 1
_DROPPED_KEYS = {"token", "api_token", "x_qwen_token", "prompt", "messages",
                 "receipt", "answer", "content", "text", "authorization",
                 "x-qwen-token"}
_MAX_DEPTH = 8
_MAX_STRING = 2048
_MAX_BODY = 65536


def urls():
    raw = os.environ.get("HELIX_WEBHOOK_URLS", "")
    return [url.strip() for url in raw.split(",")
            if url.strip() and url.startswith(("http://", "https://"))]


def sanitize(payload, _depth=0):
    """Compact and safe: drops secret/prompt-shaped keys at ANY depth,
    caps strings and list lengths, and truncates beyond 8 levels."""
    if not isinstance(payload, dict):
        return ({"note": "payload was not an object and was dropped"}
                if _depth == 0 else None)
    if _depth > _MAX_DEPTH:
        return "[truncated]"
    result = {}
    for key, value in payload.items():
        if key in _DROPPED_KEYS:
            continue
        if isinstance(value, dict):
            value = sanitize(value, _depth + 1)
        elif isinstance(value, list):
            cleaned = []
            for item in value[:_MAX_STRING]:
                if isinstance(item, dict):
                    sub = sanitize(item, _depth + 1)
                    if sub:
                        cleaned.append(sub)
                else:
                    cleaned.append(item)
            value = cleaned
        elif isinstance(value, str) and len(value) > _MAX_STRING:
            value = value[:_MAX_STRING] + "..."
        result[key] = value
    return result


def notify(event, payload, timeout=TIMEOUT_SECONDS):
    targets = urls()
    if not targets:
        return
    clean = sanitize(payload)
    body = json.dumps({"event": event, "at": time.time(),
                       "payload": clean}).encode()
    if len(body) > _MAX_BODY:
        body = json.dumps({"event": event, "at": time.time(),
                           "payload": {"truncated": True, "reason": "payload exceeded the webhook size cap"}}).encode()
    for target in targets:
        _post(target, body, timeout)


def _post(target, body, timeout):
    for attempt in range(RETRIES + 1):
        try:
            request = urllib.request.Request(target, data=body, method="POST",
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response.read(4096)
            return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            if attempt == RETRIES:
                return
