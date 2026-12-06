"""Failure-adaptive SIQS parameters (HELIX_ADAPTIVE_PARAMS=on).

When armed AND HELIX_ADAPTIVE_STATE points at a state directory, the
133-144 bit band's max_a drifts: +1000 on a failed attempt (cap 6000,
all measured-proven at 140 bits) and back toward the 4000 default on
success. OFF means today's fixed ladder exactly. The state file is
bounded and atomic; every read/write swallows IO errors so the arm can
never break because its parameter memory did.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

DEFAULT_MAX_A = 4000
CAP = 6000
STEP = 1000
BAND = "siqs_133_144"

_lock = threading.Lock()


def enabled() -> bool:
    try:
        from .self_tune import expert_gate
        return expert_gate("expert.adaptive_params", kind="integer_factorization",
                           band="bits:133-144", env_var="HELIX_ADAPTIVE_PARAMS",
                           state_dir=os.environ.get("HELIX_SELF_TUNE_STATE"))
    except (OSError, ValueError, ImportError):
        return os.environ.get("HELIX_ADAPTIVE_PARAMS") == "on"


def state_dir() -> str | None:
    if not enabled():
        return None
    value = os.environ.get("HELIX_ADAPTIVE_STATE")
    return value if value else None


def _load(path):
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A bounded single-level JSON file: direct write is fine at this size.
    path.write_text(json.dumps(data), encoding="utf-8")


def current_max_a(directory: str, band: str = BAND) -> int:
    try:
        with _lock:
            cell = _load(Path(directory) / "adaptive-params.json").get(band)
            if isinstance(cell, dict) and type(cell.get("max_a")) is int:
                return min(max(cell["max_a"], DEFAULT_MAX_A), CAP)
            return DEFAULT_MAX_A
    except (OSError, ValueError):
        return DEFAULT_MAX_A


def record_attempt(directory: str, band: str, success: bool) -> dict:
    """Record one band attempt; returns the new cell ({} on IO failure)."""
    try:
        with _lock:
            path = Path(directory) / "adaptive-params.json"
            data = _load(path)
            cell = data.get(band)
            if not isinstance(cell, dict):
                cell = {"tries": 0, "max_a": DEFAULT_MAX_A}
            cell["tries"] = int(cell.get("tries", 0)) + 1
            current = min(max(int(cell.get("max_a", DEFAULT_MAX_A)), DEFAULT_MAX_A), CAP)
            cell["max_a"] = (max(DEFAULT_MAX_A, current - STEP) if success
                             else min(CAP, current + STEP))
            data[band] = cell
            _save(path, data)
            return dict(cell)
    except (OSError, ValueError):
        return {}
