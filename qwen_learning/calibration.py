"""The calibration learner: measure how honest the model's confidence
actually is, from (confidence, outcome) replays.

Every claim here is an ESTIMATE from replay history, never a proof.
expected_calibration_error computes the standard ECE;
calibration_curve exposes per-bin means; suggest_calibration proposes a
bounded additive confidence shift only when the model is systematically
off by more than 0.05, choosing the shift that minimizes ECE on the
replay; learn_calibration persists the measurement atomically.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

MAX_RECORDS = 64
MIN_PAIRS = 20
SHIFT_THRESHOLD = 0.05


def _validate(pairs):
    """(confidence, outcome) pairs; confidence clamped to [0, 1],
    non-finite confidences rejected, outcomes must be 0 or 1."""
    if not isinstance(pairs, (list, tuple)):
        raise ValueError("pairs must be a list of (confidence, outcome)")
    cleaned = []
    for item in pairs:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each pair must hold (confidence, outcome)")
        confidence, outcome = item
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("confidence must be a number")
        if not math.isfinite(float(confidence)):
            raise ValueError("confidence must be finite")
        if isinstance(outcome, bool):
            outcome = int(outcome)
        if not isinstance(outcome, int) or outcome not in (0, 1):
            raise ValueError("outcome must be 0 or 1")
        cleaned.append((min(1.0, max(0.0, float(confidence))), outcome))
    return cleaned


def expected_calibration_error(pairs, bins=10):
    """Standard ECE: sum over bins of |mean confidence - accuracy| *
    count / n. Empty bins contribute nothing. 0 = perfectly calibrated."""
    if not isinstance(bins, int) or not 2 <= bins <= 50:
        raise ValueError("bins must be an integer from 2 through 50")
    cleaned = _validate(pairs)
    if not cleaned:
        return 0.0
    slots = [[] for _ in range(bins)]
    for confidence, outcome in cleaned:
        index = min(bins - 1, int(confidence * bins))
        slots[index].append((confidence, outcome))
    error = 0.0
    total = len(cleaned)
    for slot in slots:
        if not slot:
            continue
        mean_conf = sum(c for c, _ in slot) / len(slot)
        accuracy = sum(o for _, o in slot) / len(slot)
        error += abs(mean_conf - accuracy) * len(slot) / total
    return round(error, 6)


def calibration_curve(pairs, bins=10):
    """Per-bin {confidence_mean, accuracy, count}; keys are bin starts."""
    if not isinstance(bins, int) or not 2 <= bins <= 50:
        raise ValueError("bins must be an integer from 2 through 50")
    cleaned = _validate(pairs)
    slots = [[] for _ in range(bins)]
    for confidence, outcome in cleaned:
        index = min(bins - 1, int(confidence * bins))
        slots[index].append((confidence, outcome))
    curve = {}
    for index, slot in enumerate(slots):
        key = f"{index / bins:.2f}"
        if not slot:
            curve[key] = {"confidence_mean": 0.0, "accuracy": 0.0, "count": 0}
            continue
        curve[key] = {
            "confidence_mean": round(sum(c for c, _ in slot) / len(slot), 4),
            "accuracy": round(sum(o for _, o in slot) / len(slot), 4),
            "count": len(slot),
        }
    return curve


def _shifted(pairs, shift):
    return [(min(1.0, max(0.0, confidence + shift)), outcome)
            for confidence, outcome in pairs]


def suggest_calibration(pairs, min_pairs=MIN_PAIRS):
    """A bounded, honest adjustment: when mean confidence differs from
    accuracy by more than SHIFT_THRESHOLD over at least min_pairs
    replays, propose the additive shift that minimizes ECE on the
    replay (smallest magnitude wins ties). This is an ESTIMATE from
    replay history, never a proof - label it as such."""
    cleaned = _validate(pairs)
    if not isinstance(min_pairs, int) or min_pairs < 1:
        raise ValueError("min_pairs must be a positive integer")
    if len(cleaned) < min_pairs:
        return {"shift": None, "ece_before": expected_calibration_error(cleaned),
                "ece_after": None, "n": len(cleaned),
                "reason": "insufficient replay evidence",
                "model": "replay estimate, not a proof"}
    ece_before = expected_calibration_error(cleaned)
    mean_conf = sum(c for c, _ in cleaned) / len(cleaned)
    accuracy = sum(o for _, o in cleaned) / len(cleaned)
    if abs(mean_conf - accuracy) <= SHIFT_THRESHOLD:
        return {"shift": None, "ece_before": ece_before, "ece_after": ece_before,
                "n": len(cleaned), "reason": "already calibrated within tolerance",
                "model": "replay estimate, not a proof"}
    best_shift, best_ece = None, ece_before
    # Smallest magnitude wins ties: scan 0, +-0.01, +-0.02, ... and only
    # strict ECE improvements replace the winner.
    shifts = [0.0] + [value for step in range(1, 61)
                      for value in (step / 100.0, -step / 100.0)]
    for shift in shifts:
        ece = expected_calibration_error(_shifted(cleaned, shift))
        if ece < best_ece - 1e-9:
            best_shift, best_ece = shift, ece
    if best_shift is None:
        return {"shift": None, "ece_before": ece_before, "ece_after": ece_before,
                "n": len(cleaned), "reason": "no improving shift found",
                "model": "replay estimate, not a proof"}
    return {"shift": round(best_shift, 2), "ece_before": ece_before,
            "ece_after": round(best_ece, 6), "n": len(cleaned),
            "model": "replay estimate, not a proof"}


def learn_calibration(state_dir, pairs):
    """Persist the measurement: append {ece, shift, n, at} to
    <state_dir>/calibration.json (newest 64 records, atomic replace)."""
    if not isinstance(state_dir, (str, Path)):
        raise ValueError("state_dir must be a path")
    cleaned = _validate(pairs)
    suggestion = suggest_calibration(cleaned)
    record = {"ece": expected_calibration_error(cleaned),
              "shift": suggestion["shift"], "n": len(cleaned),
              "at": round(time.time())}
    target = Path(state_dir) / "calibration.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if target.is_file():
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
            records = payload if isinstance(payload, list) else []
        except (ValueError, OSError):
            records = []
    records = (records + [record])[-MAX_RECORDS:]
    handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(records, stream, separators=(",", ":"))
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return record
