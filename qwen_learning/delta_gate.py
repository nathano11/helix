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
import tempfile
import time
from pathlib import Path
from typing import Any

GATE_SCHEMA = "helix-split-brain-delta-gate-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any) -> float:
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
    actual = _sha256(path)
    baseline = _finite(baseline_metric)
    candidate = _finite(candidate_metric)
    minimum = max(0.0, _finite(min_improvement))
    if frozen_eval_touched:
        accepted, reason = False, "frozen_eval was touched; automatic rejection"
    elif actual != expected_sha256:
        accepted, reason = False, "delta sha256 mismatch"
    elif candidate < baseline + minimum:
        accepted, reason = False, "candidate validation metric did not improve enough"
    else:
        accepted, reason = True, "sha256 match, frozen_eval untouched, validation improvement" 
    receipt = {"schema": GATE_SCHEMA, "delta": str(path), "delta_sha256": actual,
               "expected_sha256": expected_sha256,
               "baseline_metric": baseline, "candidate_metric": candidate,
               "min_improvement": minimum,
               "frozen_eval_touched": bool(frozen_eval_touched),
               "accepted": accepted, "activated": False, "reason": reason,
               "created_at": int(time.time())}
    root = Path(state_dir) if state_dir else path.parent.parent / "activation"
    root.mkdir(parents=True, exist_ok=True)
    target = root / ("gate-" + actual[:16] + ".json")
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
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
    receipt["activated"] = True
    receipt["activated_at"] = int(time.time())
    receipt["activated_by"] = actor.strip()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return receipt
