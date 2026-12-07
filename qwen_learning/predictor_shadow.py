"""Shadow logging for an optional provider sieve/lattice predictor.

The predictor can suggest sieve parameters, but nothing here applies them.
Predictions are validated, bounded, recorded with the exact feature vector and
checkpoint status, and left for offline evaluation. Exact verification remains
mandatory for every candidate.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from . import frontier_engines, sieve_features

SHADOW_SCHEMA = "helix-predictor-shadow-v1"
SHADOW_FILE = "predictor-shadow.jsonl"
MAX_RECORDS = 200_000
ALLOWED_ACTIONS = {"sieve_mode", "skew", "fb_size", "max_polys", "sq_start", "sq_bits",
                   "M", "lp_mult", "duration_s"}
MAX_VALUE = 1e18


def _provider() -> Any:
    try:
        module = frontier_engines._provider_module("homonculus.neural_sieve")
    except Exception:  # noqa: BLE001 - absent provider is an honest abstain
        return None
    return module


def status() -> dict[str, Any]:
    module = _provider()
    if module is None:
        return {"available": False, "reason": "provider homonculus.neural_sieve unavailable"}
    out = {"available": True, "feature_schema": getattr(module, "FEATURE_SCHEMA", None)}
    status_fn = getattr(module, "predictor_status", None)
    if callable(status_fn):
        try:
            out["provider_status"] = status_fn()
        except Exception as exc:  # noqa: BLE001 - report, never crash the chat path
            out["provider_status"] = {"error": type(exc).__name__ + ": " + str(exc)[:160]}
    return out


def _bounded(action: Any) -> dict[str, Any]:
    if not isinstance(action, dict):
        return {}
    clean: dict[str, Any] = {}
    for key, value in action.items():
        if key not in ALLOWED_ACTIONS:
            continue
        if isinstance(value, bool):
            clean[key] = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            if value == value and abs(float(value)) <= MAX_VALUE:  # finite
                clean[key] = value
        elif isinstance(value, str) and len(value) <= 64:
            clean[key] = value
    return clean


def _path(state_dir: str | Path | None) -> Path:
    root = Path(state_dir) if state_dir else Path(os.environ.get("HELIX_STATE_DIR", "state"))
    return root / SHADOW_FILE


def predict_and_record(features: Any, *, engine: str, state_dir: str | Path | None = None,
                       context: str = "") -> dict[str, Any]:
    ok, reason = sieve_features.validate_features(features)
    if not ok:
        raise ValueError("invalid features: " + reason)
    module = _provider()
    record: dict[str, Any] = {"schema": SHADOW_SCHEMA, "created_at": int(time.time()),
                              "engine": str(engine)[:64], "context": str(context)[:160],
                              "feature_schema": features.get("schema"),
                              "feature_sha256": None, "prediction": None, "used": False,
                              "verified_by_exact_gate": False}
    import hashlib
    record["feature_sha256"] = hashlib.sha256(
        json.dumps(features.get("vector"), separators=(",", ":")).encode()).hexdigest()
    if module is None:
        record["abstained"] = "provider unavailable"
    else:
        predict = getattr(module, "predict_action", None)
        if not callable(predict):
            record["abstained"] = "provider has no predict_action"
        else:
            try:
                raw = predict(list(features.get("vector") or []), engine=str(engine))
                record["prediction"] = _bounded(raw)
                record["raw_type"] = type(raw).__name__
            except Exception as exc:  # noqa: BLE001 - provider failure is not fatal
                record["abstained"] = type(exc).__name__ + ": " + str(exc)[:160]
    path = _path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
    try:
        if path.stat().st_size > 64 * 1024 * 1024:
            # Bounded service log: keep the newest half, atomically.
            lines = path.read_text(encoding="utf-8").splitlines()
            keep = lines[len(lines) // 2:]
            tmp = path.with_suffix(".tmp")
            tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
            tmp.replace(path)
    except OSError:
        pass
    return record
