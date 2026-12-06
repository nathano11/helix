"""Learning from agent actions: the action log's verified outcomes fold
into a compact learner report the study can consume - the agent's own
experience becomes measured learning.
"""
from __future__ import annotations

import json
from pathlib import Path

VERSION = "action-learning-v1"


def learn_from_actions(state_dir: Path, limit: int = 256) -> dict:
    """Summarize the action log into per-action outcome counts and fold
    them into an action-priors file the learner reads."""
    log_path = Path(state_dir) / "agent-actions.jsonl"
    if not log_path.is_file():
        return {"actions": 0, "note": "no action log yet"}
    counts = {}
    recent = []
    for line in log_path.read_text(encoding="utf-8").strip().splitlines()[-limit:]:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        key = entry.get("action")
        counts.setdefault(key, {"ok": 0, "error": 0})
        counts[key]["ok" if entry.get("outcome") == "ok" else "error"] += 1
        recent.append(entry)
    priors = {"version": VERSION, "actions": counts,
              "verified_outcomes": [entry for entry in recent
                                    if entry.get("outcome") == "ok"]}
    target = Path(state_dir) / "action-priors.json"
    target.write_text(json.dumps(priors, indent=2, sort_keys=True),
                      encoding="utf-8")
    return {"actions": sum(sum(v.values()) for v in counts.values()),
            "counts": counts, "path": str(target)}
