"""Multi-model routing: env-gated, OFF by default.

HELIX_MODEL_ROUTES points at a JSON file like:
{"rules": [{"match": {"kind": "integer_factorization"},
            "upstream": {"base_url": "http://127.0.0.1:8091", "model": "qwen4-35b-a3b"}}],
 "default": {"base_url": null, "model": null}}
Rules match a job kind or a requested model name; the default falls back
to the caller's current upstream. Validation is strict (local http
endpoints only, no credentials/queries/fragments). The file is re-read
when its mtime changes. Unconfigured or broken config = zero behavior
change: routing simply never engages.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit


def _validate_upstream(upstream):
    if not isinstance(upstream, dict):
        raise ValueError("upstream must be an object")
    base = upstream.get("base_url")
    model = upstream.get("model")
    if base is not None:
        if not isinstance(base, str) or not base.startswith(("http://", "https://")):
            raise ValueError("base_url must be an http(s) URL")
        url = urlsplit(base)
        if url.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("upstream URLs must stay local (127.0.0.1/localhost)")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("upstream URLs cannot carry credentials, queries or fragments")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError("model must be a non-empty string")
    return {"base_url": base, "model": model}


class MultiModelRouter:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cache = None
        self._mtime = None
        self._load()

    def _load(self):
        try:
            mtime = self.path.stat().st_mtime_ns
            if self._cache is not None and mtime == self._mtime:
                return
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("route file must be a JSON object")
            rules = payload.get("rules", [])
            if not isinstance(rules, list):
                raise ValueError("rules must be a list")
            parsed = []
            for rule in rules:
                if not isinstance(rule, dict):
                    raise ValueError("each rule must be an object")
                match = rule.get("match", {})
                upstream = rule.get("upstream", {})
                if not isinstance(match, dict) or not isinstance(upstream, dict):
                    raise ValueError("match/upstream must be objects")
                if not match:
                    raise ValueError("each rule needs a match")
                parsed.append((dict(match), _validate_upstream(upstream)))
            default = _validate_upstream(payload.get("default", {}) or {})
            self._cache = (parsed, default)
            self._mtime = mtime
        except (OSError, ValueError):
            # Missing/broken route file: routing stays off for this request.
            if self._cache is None:
                self._cache = ([], {"base_url": None, "model": None})

    def resolve(self, kind, current_base, current_model, requested_model=None):
        """First matching rule wins (kind first, then requested model);
        otherwise the configured default, otherwise the current values."""
        with self._lock:
            self._load()
            rules, default = self._cache
            for match, upstream in rules:
                if match.get("kind") == kind and "kind" in match:
                    return (upstream["base_url"] or current_base,
                            upstream["model"] or current_model)
            if requested_model:
                for match, upstream in rules:
                    if match.get("model") == requested_model:
                        return (upstream["base_url"] or current_base,
                                upstream["model"] or current_model)
            return (default["base_url"] or current_base,
                    default["model"] or current_model)

    @staticmethod
    def from_env():
        path = os.environ.get("HELIX_MODEL_ROUTES")
        if not path:
            return None
        return MultiModelRouter(path)
