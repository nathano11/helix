"""Learning from agent actions: the action log's verified outcomes fold
into a compact learner report the study can consume - the agent's own
experience becomes measured learning.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

VERSION = "action-learning-v1"
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_LIMIT = 4096
MAX_VERIFIED_OUTCOMES = 256


def _atomic_write_json(target: Path, payload: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(4):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def learn_from_actions(state_dir: Path, limit: int = 256) -> dict:
    """Summarize the action log into per-action outcome counts and fold
    them into an action-priors file the learner reads."""
    base = Path(state_dir)
    log_path = base / "agent-actions.jsonl"
    if not log_path.is_file():
        return {"actions": 0, "counts": {}, "note": "no action log yet"}
    try:
        if log_path.stat().st_size > MAX_LOG_BYTES:
            return {"actions": 0, "counts": {}, "note": "action log exceeds size bound"}
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return {"actions": 0, "counts": {}, "note": f"unreadable action log: {exc}"}
    bounded_limit = max(1, min(int(limit), MAX_LIMIT))
    counts: dict[str, dict[str, int]] = {}
    recent: list[dict] = []
    invalid_lines = 0
    for line in lines[-bounded_limit:]:
        text = line.strip()
        if not text:
            continue
        try:
            entry = json.loads(text)
        except ValueError:
            invalid_lines += 1
            continue
        if not isinstance(entry, dict):
            invalid_lines += 1
            continue
        raw_key = entry.get("action")
        if not isinstance(raw_key, str) or not raw_key.strip():
            invalid_lines += 1
            continue
        key = raw_key.strip()[:80]
        counts.setdefault(key, {"ok": 0, "error": 0})
        counts[key]["ok" if entry.get("outcome") == "ok" else "error"] += 1
        recent.append(entry)
    total = sum(v["ok"] + v["error"] for v in counts.values())
    if total == 0:
        return {"actions": 0, "counts": {}, "invalid_lines": invalid_lines,
                "note": "no valid action entries yet"}
    success_rates = {
        key: round(val["ok"] / max(1, val["ok"] + val["error"]), 6)
        for key, val in sorted(counts.items())
    }
    verified_outcomes = [entry for entry in recent if entry.get("outcome") == "ok"][-MAX_VERIFIED_OUTCOMES:]
    priors = {
        "version": VERSION,
        "updated_at": int(time.time()),
        "actions": counts,
        "success_rates": success_rates,
        "total_actions": total,
        "invalid_lines": invalid_lines,
        "verified_outcomes": verified_outcomes,
    }
    target = base / "action-priors.json"
    _atomic_write_json(target, priors)
    try:
        from .audit import append_audit
        append_audit(base, "action_learning_updated",
                     {"actions": total, "distinct_actions": len(counts),
                      "verified_outcomes": len(verified_outcomes)})
    except ImportError:
        pass
    return {"actions": total, "counts": counts, "success_rates": success_rates,
            "verified_outcomes": len(verified_outcomes),
            "invalid_lines": invalid_lines, "path": str(target)}
