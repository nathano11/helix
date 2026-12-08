"""Webhooks: env-gated, OFF by default.

HELIX_WEBHOOK_URLS is a comma-separated list of http(s) URLs. notify()
posts a compact, SANITIZED JSON payload - never the API token, prompts,
or full receipts - with a 5s timeout and exactly one retry per target.
Delivery is best-effort: notify() never raises, so the harness contract
never depends on a webhook landing.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

TIMEOUT_SECONDS = 5
RETRIES = 1
_DROPPED_KEYS = {
    "token", "api_token", "x_qwen_token", "x-qwen-token", "x-qwen-session",
    "x_qwen_session", "prompt", "messages", "receipt", "answer", "content",
    "text", "authorization", "password", "secret", "api_key", "apikey",
    "session", "cookie", "set-cookie", "wif", "private_key",
}
_SECRET_SUBSTRINGS = ("password", "secret", "token", "authorization", "cookie", "session", "private_key")
_MAX_DEPTH = 8
_MAX_STRING = 2048
_MAX_LIST = 64
_MAX_BODY = 65536


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(newurl, code, "Webhook redirects are disabled", headers, fp)


def _is_blocked_webhook_url(target: str) -> bool:
    """Block cloud metadata (169.254.x.x / fe80::), multicast, and unspecified targets."""
    try:
        parsed = urllib.parse.urlsplit(target)
        host = parsed.hostname
        if parsed.scheme not in ("http", "https") or not host:
            return True
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        for _fam, _type, _proto, _canon, sockaddr in infos:
            ip = ipaddress.ip_address(sockaddr[0])
            if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
                return True
        return False
    except Exception:
        return True


def urls():
    raw = os.environ.get("HELIX_WEBHOOK_URLS", "")
    return [url.strip() for url in raw.split(",")
            if url.strip() and url.startswith(("http://", "https://"))]


def _is_sensitive_key(key) -> bool:
    low = str(key).strip().lower()
    if low in _DROPPED_KEYS:
        return True
    return any(sub in low for sub in _SECRET_SUBSTRINGS)


def _sanitize_value(value, depth: int):
    if depth > _MAX_DEPTH:
        return "[truncated]"
    if isinstance(value, dict):
        return sanitize(value, depth)
    if isinstance(value, list):
        cleaned = []
        for item in value[:_MAX_LIST]:
            sub = _sanitize_value(item, depth + 1)
            if isinstance(item, dict) and not sub:
                continue
            cleaned.append(sub)
        return cleaned
    if isinstance(value, str) and len(value) > _MAX_STRING:
        return value[:_MAX_STRING] + "..."
    return value


def sanitize(payload, _depth=0):
    """Compact and safe: drops secret/prompt-shaped keys case-insensitively at ANY depth,
    caps strings and list lengths (including nested lists), and truncates beyond 8 levels."""
    if not isinstance(payload, dict):
        return ({"note": "payload was not an object and was dropped"}
                if _depth == 0 else None)
    if _depth > _MAX_DEPTH:
        return "[truncated]"
    result = {}
    for key, value in payload.items():
        if _is_sensitive_key(key):
            continue
        result[key] = _sanitize_value(value, _depth + 1)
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
    if _is_blocked_webhook_url(target):
        return
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    for attempt in range(RETRIES + 1):
        try:
            request = urllib.request.Request(target, data=body, method="POST",
                                             headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=timeout) as response:
                response.read(4096)
            return
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            if attempt == RETRIES:
                return
