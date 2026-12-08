"""Harness ops: scheduled jobs, backup/restore, and Prometheus metrics.
"""
from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path

VERSION = "ops-v1"


def backup_state(state_dir: Path) -> dict:
    """Zip the state directory next to it; returns the archive path."""
    state_dir = Path(state_dir)
    if not state_dir.is_dir():
        raise ValueError("state directory does not exist")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = state_dir.parent / f"state-backup-{stamp}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(state_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(state_dir))
    return {"backup": str(target), "bytes": target.stat().st_size}


def restore_state(state_dir: Path, archive_path: str) -> dict:
    """Restore the state dir from a backup zip (the current dir is kept
    as state-pre-restore.zip first)."""
    state_dir = Path(state_dir)
    archive = Path(archive_path)
    if not archive.is_file():
        raise ValueError("backup archive does not exist")
    if state_dir.is_dir() and any(state_dir.iterdir()):
        previous = state_dir.parent / "state-pre-restore.zip"
        with zipfile.ZipFile(previous, "w", zipfile.ZIP_DEFLATED) as keeper:
            for path in sorted(state_dir.rglob("*")):
                if path.is_file():
                    keeper.write(path, path.relative_to(state_dir))
    state_root = state_dir.resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            dest = (state_root / member.filename).resolve()
            if not dest.is_relative_to(state_root):
                raise ValueError(f"unsafe archive member path: {member.filename!r}")
        source.extractall(state_root)
    return {"restored": archive_path, "previous_kept": "state-pre-restore.zip"
            if state_dir.is_dir() and (state_dir.parent / "state-pre-restore.zip").is_file()
            else None}


class JobSchedule:
    """Harness-side scheduled jobs: interval / daily / weekly entries with
    their stored job payloads; due times are exact second timestamps."""

    def __init__(self, state_dir: Path):
        self.path = Path(state_dir) / "schedule.json"

    def _load(self) -> dict:
        if not self.path.is_file():
            return {"version": VERSION, "jobs": []}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) and isinstance(payload.get("jobs"), list)                 else {"version": VERSION, "jobs": []}
        except (ValueError, OSError):
            return {"version": VERSION, "jobs": []}

    def _save(self, payload) -> None:
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True),
                             encoding="utf-8")

    def add(self, name: str, job: dict, mode: str = "interval",
            seconds: int = 3600, at_hhmm: str = "09:00") -> dict:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("scheduled jobs need a name")
        if not isinstance(job, dict) or not job.get("kind"):
            raise ValueError("scheduled jobs need a job payload")
        if mode not in {"interval", "daily", "weekly"}:
            raise ValueError("mode must be interval, daily or weekly")
        payload = self._load()
        entry = {"id": f"job-{int(time.time() * 1000)}", "name": name.strip()[:120],
                 "job": job, "mode": mode,
                 "seconds": max(60, min(int(seconds), 86400 * 7)),
                 "at_hhmm": at_hhmm, "next_due": self._next_due(mode, seconds, at_hhmm),
                 "runs": 0, "last_status": None}
        payload["jobs"].append(entry)
        self._save(payload)
        return entry

    @staticmethod
    def _next_due(mode: str, seconds: int, at_hhmm: str) -> int:
        now = time.time()
        if mode == "interval":
            return int(now) + max(60, int(seconds))
        try:
            hour, minute = (int(part) for part in at_hhmm.split(":"))
        except ValueError:
            hour, minute = 9, 0
        local = time.localtime(now)
        due = time.mktime((local.tm_year, local.tm_mon, local.tm_mday,
                           hour, minute, 0, 0, 0, -1))
        rolled = due <= now
        if rolled:
            due += 86400
        if mode == "weekly":
            due += (6 if rolled else 7) * 86400
        return int(due)

    def due(self, now: float | None = None) -> list:
        now = now if now is not None else time.time()
        payload = self._load()
        due = [entry for entry in payload["jobs"]
               if entry.get("next_due") and entry["next_due"] <= now]
        return due

    def mark_run(self, job_id: str, status: str) -> None:
        payload = self._load()
        for entry in payload["jobs"]:
            if entry["id"] == job_id:
                entry["runs"] += 1
                entry["last_status"] = status
                entry["next_due"] = self._next_due(entry["mode"], entry["seconds"],
                                                   entry["at_hhmm"])
                break
        self._save(payload)


class Metrics:
    """Prometheus text exposition over the harness counters."""

    def __init__(self, app):
        self.app = app
        self.started = time.time()

    def render(self) -> str:
        status = self.app._neverending({"op": "status"})
        lines = [
            "# HELP helix_uptime_seconds Serve process uptime.",
            "# TYPE helix_uptime_seconds gauge",
            f"helix_uptime_seconds {time.time() - self.started:.1f}",
            "# HELP helix_neverending_cycles Neverending mode cycles completed.",
            "# TYPE helix_neverending_cycles counter",
            f"helix_neverending_cycles {status.get('cycles', 0)}",
        ]
        return "\n".join(lines) + "\n"
