"""Self-proposed prompt deltas through a measured gate.

The model may propose changes to its own system prompt, but nothing
changes live: a proposal is recorded as a CANDIDATE and can only be
PROMOTED after measured wins - variant_wins strictly above baseline_wins
with at least 8 measured jobs on each side. Ties, regressions and thin
evidence never promote. This builds the evidence for a later wave that
actually swaps the live prompt; it never swaps anything itself.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

MAX_DELTA_CHARS = 500
MIN_JOBS = 8
MAX_ENTRIES = 64


def _log_path(state_dir) -> Path:
    return Path(state_dir) / "prompt-gate.jsonl"


def _load(state_dir) -> list[dict]:
    path = _log_path(state_dir)
    if not path.is_file():
        return []
    entries = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue  # hostile lines are skipped, never trusted
            if isinstance(item, dict):
                entries.append(item)
    except OSError:
        return []
    return entries


def _persist(state_dir, entries) -> None:
    path = _log_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = entries[-MAX_ENTRIES:]
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            for item in entries:
                stream.write(json.dumps(item, separators=(",", ":"), sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def validate_delta(delta) -> str:
    if not isinstance(delta, str) or not delta.strip():
        raise ValueError("delta must be a non-empty string")
    if len(delta) > MAX_DELTA_CHARS:
        raise ValueError(f"delta must be at most {MAX_DELTA_CHARS} characters")
    for line in delta.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("/") or stripped.startswith("\\") or "\\/" in line:
            raise ValueError("delta may not contain command lines")
    return delta.strip()


def propose_prompt(state_dir, delta, verify_jobs=None) -> dict:
    """Record a prompt-delta proposal as a CANDIDATE. Never accepted
    here: promotion requires measured wins (promote_after_replay)."""
    delta = validate_delta(delta)
    candidate = {"id": uuid.uuid4().hex[:16], "delta": delta,
                 "jobs_run": 0, "verified": 0, "status": "proposed",
                 "at": round(time.time())}
    entries = _load(state_dir)
    entries.append(candidate)
    _persist(state_dir, entries)
    return {"accepted": False,
            "reason": "candidate recorded; promotion requires measured wins",
            "candidate_id": candidate["id"], "candidate": candidate}


def record_baseline(state_dir, verified, jobs) -> dict:
    """The current live prompt's measured record - the comparison target."""
    if type(verified) is not int or type(jobs) is not int or not 0 <= verified <= jobs or jobs < 0:
        raise ValueError("baseline needs 0 <= verified <= jobs")
    entries = _load(state_dir)
    entries = [e for e in entries if e.get("status") != "baseline"]
    entries.append({"id": "baseline", "delta": None, "jobs_run": jobs,
                    "verified": verified, "status": "baseline",
                    "at": round(time.time())})
    _persist(state_dir, entries)
    return {"recorded": True, "baseline": {"jobs_run": jobs, "verified": verified}}


def record_outcomes(state_dir, candidate_id, outcomes) -> dict:
    """Fold measured job outcomes under a candidate into its record."""
    if not isinstance(outcomes, (list, tuple)):
        raise ValueError("outcomes must be a list of booleans")
    measured = []
    for outcome in outcomes:
        if isinstance(outcome, dict):
            measured.append(bool(outcome.get("verified")))
        else:
            measured.append(bool(outcome))
    entries = _load(state_dir)
    candidate = next((e for e in entries if e.get("id") == candidate_id), None)
    if candidate is None:
        return {"recorded": False, "reason": "candidate not found"}
    candidate["jobs_run"] += len(measured)
    candidate["verified"] += sum(measured)
    _persist(state_dir, entries)
    return {"recorded": True, "candidate": candidate}


def promote_after_replay(state_dir, candidate_id, jobs=None) -> dict:
    """The measured gate: promote strictly on variant_wins > baseline_wins
    with >= MIN_JOBS measured on each side. Ties never promote."""
    entries = _load(state_dir)
    candidate = next((e for e in entries if e.get("id") == candidate_id), None)
    if candidate is None or candidate.get("status") != "proposed":
        return {"promoted": False, "reason": "candidate not found or not proposed"}
    if jobs is not None:
        record_outcomes(state_dir, candidate_id, jobs)
        entries = _load(state_dir)
        candidate = next(e for e in entries if e.get("id") == candidate_id)
    baseline = next((e for e in entries if e.get("status") == "baseline"), None)
    if baseline is None:
        return {"promoted": False, "reason": "no baseline recorded yet"}
    candidate_jobs = int(candidate.get("jobs_run", 0))
    candidate_wins = int(candidate.get("verified", 0))
    baseline_jobs = int(baseline.get("jobs_run", 0))
    baseline_wins = int(baseline.get("verified", 0))
    if candidate_jobs < MIN_JOBS or baseline_jobs < MIN_JOBS:
        return {"promoted": False,
                "reason": f"insufficient measured jobs (need >= {MIN_JOBS} each side)",
                "candidate_wins": candidate_wins, "baseline_wins": baseline_wins}
    candidate_rate = round(candidate_wins / candidate_jobs, 6)
    baseline_rate = round(baseline_wins / baseline_jobs, 6)
    if (candidate_wins > baseline_wins
            and candidate_wins * baseline_jobs > baseline_wins * candidate_jobs):
        candidate["status"] = "promoted"
        candidate["promoted_at"] = round(time.time())
        _persist(state_dir, entries)
        return {"promoted": True, "candidate_wins": candidate_wins,
                "baseline_wins": baseline_wins, "candidate_jobs": candidate_jobs,
                "baseline_jobs": baseline_jobs, "candidate_rate": candidate_rate,
                "baseline_rate": baseline_rate, "candidate_id": candidate_id}
    return {"promoted": False, "reason": "no strict measured improvement",
            "candidate_wins": candidate_wins, "baseline_wins": baseline_wins,
            "candidate_jobs": candidate_jobs, "baseline_jobs": baseline_jobs,
            "candidate_rate": candidate_rate, "baseline_rate": baseline_rate}


def list_candidates(state_dir) -> list[dict]:
    return _load(state_dir)
