"""Activation gate for staged Node B deltas.

A staged delta is accepted only when:
  - its SHA-256 matches the expected digest,
  - it was evaluated on train/val data only (frozen_eval untouched),
  - the candidate validation metric improves by at least min_improvement.

The gate writes a receipt and never silently activates a delta. A separate
explicit activation step is required and remains auditable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

GATE_SCHEMA = "helix-split-brain-delta-gate-v1"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("metric must be a number, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("metric must be a number") from None
    if not math.isfinite(number):
        raise ValueError("metric must be finite")
    return number


def gate_delta(delta_path: str | Path, expected_sha256: str, *, baseline_metric: float,
               candidate_metric: float, min_improvement: float = 0.02,
               frozen_eval_touched: bool = False,
               state_dir: str | Path | None = None) -> dict[str, Any]:
    path = Path(delta_path)
    if not path.is_file():
        raise ValueError("delta file does not exist")
    if type(expected_sha256) is not str or len(expected_sha256) != 64:
        raise ValueError("expected_sha256 must be a 64-character hex digest")
    exp_hex = expected_sha256.lower()
    actual = _sha256(path)
    baseline = _finite(baseline_metric)
    candidate = _finite(candidate_metric)
    minimum = _finite(min_improvement)
    if minimum < 0.0:
        raise ValueError("min_improvement must be non-negative")
    if frozen_eval_touched:
        accepted, reason = False, "frozen_eval was touched; automatic rejection"
    elif actual != exp_hex:
        accepted, reason = False, "delta sha256 mismatch"
    elif candidate < baseline + minimum:
        accepted, reason = False, "candidate validation metric did not improve enough"
    else:
        accepted, reason = True, "sha256 match, frozen_eval untouched, validation improvement"
    root = Path(state_dir) if state_dir else path.parent.parent / "activation"
    root.mkdir(parents=True, exist_ok=True)
    target = root / ("gate-" + actual[:16] + ".json")
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("activated") is True:
                raise ValueError("refusing to overwrite an already-activated gate receipt")
        except ValueError as exc:
            if "already-activated" in str(exc):
                raise
    receipt = {"schema": GATE_SCHEMA, "delta": str(path), "delta_sha256": actual,
               "expected_sha256": exp_hex,
               "baseline_metric": baseline, "candidate_metric": candidate,
               "min_improvement": minimum,
               "frozen_eval_touched": bool(frozen_eval_touched),
               "accepted": accepted, "activated": False, "reason": reason,
               "created_at": int(time.time())}
    _atomic_write_json(target, receipt)
    receipt["receipt_path"] = str(target)
    return receipt


def mark_activated(receipt_path: str | Path, *, actor: str) -> dict[str, Any]:
    """Explicit, auditable activation of an already accepted gate receipt."""
    path = Path(receipt_path)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("schema") != GATE_SCHEMA:
        raise ValueError("not a delta-gate receipt")
    if not receipt.get("accepted"):
        raise ValueError("refusing to activate a rejected delta")
    if type(actor) is not str or not 1 <= len(actor.strip()) <= 80:
        raise ValueError("actor must be a non-empty string <= 80 chars")
    delta_file = Path(str(receipt.get("delta", "")))
    if not delta_file.is_file():
        raise ValueError("delta file missing at activation time")
    if _sha256(delta_file) != str(receipt.get("delta_sha256", "")).lower():
        raise ValueError("delta file modified since gating (sha256 mismatch)")
    receipt["activated"] = True
    receipt["activated_at"] = int(time.time())
    receipt["activated_by"] = actor.strip()
    _atomic_write_json(path, receipt)
    return receipt
