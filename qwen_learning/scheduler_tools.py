"""Model-callable scheduled jobs & autonomous wakeups (one-shot + 5-field cron).

Provides:
1. Strict 5-field cron parser (``minute hour dom month dow`` supporting ``*``,
   ``*/n``, ``a-b``, ``a-b/n``, ``a,b,c``, and 3-letter month/weekday names) +
   exact ``next_cron_time(expr, after_ts)`` calendar solver.
2. Thread-safe atomic JSON persistence under ``<state_dir>/schedules.json`` and
   append-only execution receipts under ``<state_dir>/schedule_runs.jsonl``.
3. Model-callable operations:
   - ``schedule_create``
   - ``schedule_list``
   - ``schedule_cancel``
   - ``schedule_pause_resume``
   - ``schedule_history``
4. OpenAI tool schemas + safe dispatcher:
   - ``get_scheduler_tool_schemas``
   - ``dispatch_scheduler_tool``
5. ``ModelSchedulerDaemon`` background runner thread (5s default poll interval,
   ``start()`` / ``stop()`` / ``tick_once(now=...)``) with direct Context Library
   book delivery via ``qwen_learning.context_library_tools.library_write_book``.

Pure Python standard library, zero top-level heavy imports.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import datetime as _dt
import json
import math
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Any, Callable

SCHEDULES_SCHEMA = "helix.schedules.v1"
SCHEDULE_RUN_RECEIPT_SCHEMA = "helix.schedule_run.v1"
SCHEDULES_FILENAME = "schedules.json"
SCHEDULE_RUNS_FILENAME = "schedule_runs.jsonl"

SCHEDULER_SAFE_KINDS: tuple[str, ...] = (
    "schedule_create",
    "schedule_list",
    "schedule_cancel",
    "schedule_history",
)
SCHEDULER_TOOL_NAMES: tuple[str, ...] = (
    "harness_schedule_create",
    "harness_schedule_list",
    "harness_schedule_cancel",
    "harness_schedule_history",
)

JOB_STATUSES: frozenset[str] = frozenset({"active", "paused", "completed", "cancelled"})
MAX_SCHEDULED_JOBS = 512
MAX_JOB_NAME_CHARS = 120
MAX_JOB_PROMPT_CHARS = 16_000
MAX_DELAY_SECONDS = 10 * 365 * 86_400  # 10 years
MAX_HISTORY_LIMIT = 500

_JOB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{3,47}$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_INT_TOKEN_RE = re.compile(r"^[0-9]+$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_MONTH_ALIASES: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_DOW_ALIASES: dict[str, int] = {
    "sun": 0,
    "mon": 1,
    "tue": 2,
    "wed": 3,
    "thu": 4,
    "fri": 5,
    "sat": 6,
}
_MAX_DAYS_IN_MONTH: dict[int, int] = {
    1: 31,
    2: 29,
    3: 31,
    4: 30,
    5: 31,
    6: 30,
    7: 31,
    8: 31,
    9: 30,
    10: 31,
    11: 30,
    12: 31,
}

_SCHEDULER_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Validation & Formatting Helpers
# ---------------------------------------------------------------------------


def _resolve_state_dir(state_dir: str | Path | None) -> Path:
    if state_dir is None:
        raise ValueError("scheduler requires a writable state_dir")
    raw = str(state_dir).strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid state_dir path")
    return Path(state_dir)


def _validate_job_id(job_id: Any) -> str:
    if not isinstance(job_id, str):
        raise ValueError("job_id must be a string")
    text = job_id.strip()
    if not text or ".." in text or "/" in text or "\\" in text or not _JOB_ID_RE.fullmatch(text):
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return text


def _validate_optional_identifier(raw: Any, field_name: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a string")
    text = raw.strip()
    if not text:
        return None
    if (
        ".." in text
        or "/" in text
        or "\\" in text
        or _CONTROL_CHAR_RE.search(text)
        or not _SAFE_TOKEN_RE.fullmatch(text)
    ):
        raise ValueError(f"Invalid {field_name}: path traversal or unsafe characters are not allowed")
    return text


def _validate_library_section(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("save_to_library_section must be a string")
    if _CONTROL_CHAR_RE.search(raw):
        raise ValueError("Invalid save_to_library_section: control characters are not allowed")
    text = re.sub(r"\s+", " ", raw.strip())
    if not text:
        raise ValueError("save_to_library_section cannot be empty when specified")
    if (
        ".." in text
        or "/" in text
        or "\\" in text
        or ":" in text
        or text in (".", "..")
        or any(ch in text for ch in '<>"|?*')
    ):
        raise ValueError(
            "Invalid save_to_library_section: path separators, drive prefixes, or '..' traversal are not allowed"
        )
    if len(text) > 80:
        raise ValueError("save_to_library_section exceeds 80 character limit")
    return text


def _validate_job_name(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("Job name must be a string")
    if _CONTROL_CHAR_RE.search(raw):
        raise ValueError("Job name contains disallowed control characters")
    text = re.sub(r"\s+", " ", raw.strip())
    if not text:
        raise ValueError("Job name cannot be empty")
    if len(text) > MAX_JOB_NAME_CHARS:
        raise ValueError(f"Job name exceeds {MAX_JOB_NAME_CHARS} character limit")
    return text


def _validate_job_prompt(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("Job prompt must be a string")
    if "\x00" in raw:
        raise ValueError("Job prompt cannot contain NUL bytes")
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError("Job prompt cannot be empty")
    if len(normalized) > MAX_JOB_PROMPT_CHARS:
        raise ValueError(f"Job prompt exceeds {MAX_JOB_PROMPT_CHARS} character limit")
    return normalized


def _validate_max_runs(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        if isinstance(raw, str) and _INT_TOKEN_RE.fullmatch(raw.strip()):
            raw = int(raw.strip())
        else:
            raise ValueError("max_runs must be a positive integer >= 1")
    if raw < 1 or raw > 1_000_000:
        raise ValueError("max_runs must be between 1 and 1000000")
    return int(raw)


def _parse_run_at(raw: Any) -> float:
    if isinstance(raw, bool) or raw is None:
        raise ValueError("Invalid run_at value")
    if isinstance(raw, (int, float)):
        ts = float(raw)
        if not math.isfinite(ts) or ts <= 0.0:
            raise ValueError(f"run_at timestamp must be a finite positive number, got {raw!r}")
        return ts
    if not isinstance(raw, str):
        raise ValueError(f"run_at must be an ISO-8601 string or epoch timestamp, got {type(raw).__name__}")
    text = raw.strip()
    if not text:
        raise ValueError("run_at cannot be empty")
    # Accept numeric epoch string
    try:
        ts_num = float(text)
    except ValueError:
        ts_num = None
    if ts_num is not None:
        if not math.isfinite(ts_num) or ts_num <= 0.0:
            raise ValueError(f"run_at epoch timestamp must be positive and finite, got {raw!r}")
        return ts_num
    # Parse ISO-8601 string (supporting trailing 'Z')
    iso_norm = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = _dt.datetime.fromisoformat(iso_norm)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 run_at timestamp {raw!r}: {exc}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    ts = float(dt.timestamp())
    if not math.isfinite(ts) or ts <= 0.0:
        raise ValueError(f"run_at timestamp out of supported epoch range: {raw!r}")
    return ts


def _format_iso_utc(ts: float | None) -> str | None:
    if ts is None:
        return None
    dt = _dt.datetime.fromtimestamp(float(ts), tz=_dt.timezone.utc)
    if dt.microsecond:
        return dt.isoformat().replace("+00:00", "Z")
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return (slug[:40] or "wakeup").strip("_") or "wakeup"


# ---------------------------------------------------------------------------
# 5-Field Cron Parser & Exact Next-Run Calculator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CronSchedule:
    """Validated 5-field cron schedule (``minute hour dom month dow``)."""

    expr: str
    minutes: tuple[int, ...]
    hours: tuple[int, ...]
    doms: tuple[int, ...]
    months: tuple[int, ...]
    dows: tuple[int, ...]

    def matches(self, dt: _dt.datetime) -> bool:
        """Return True iff ``dt`` (at minute precision) matches all 5 cron fields."""
        cron_dow = (dt.weekday() + 1) % 7  # 0 = Sunday, 1 = Monday, ..., 6 = Saturday
        return (
            dt.minute in self.minutes
            and dt.hour in self.hours
            and dt.day in self.doms
            and dt.month in self.months
            and cron_dow in self.dows
        )


def _parse_cron_atom(
    token: str,
    *,
    field_name: str,
    min_val: int,
    max_input_val: int,
    aliases: dict[str, int] | None = None,
) -> int:
    clean = token.strip().lower()
    if aliases and clean in aliases:
        return aliases[clean]
    if not _INT_TOKEN_RE.fullmatch(clean):
        raise ValueError(f"Invalid {field_name} value {token!r} in cron expression")
    val = int(clean)
    if val < min_val or val > max_input_val:
        raise ValueError(
            f"Cron {field_name} value {val} out of range [{min_val}..{max_input_val}]"
        )
    return val


def _parse_cron_field(
    raw_field: str,
    *,
    field_name: str,
    min_val: int,
    max_expand_val: int,
    max_input_val: int | None = None,
    aliases: dict[str, int] | None = None,
    normalize_fn: Callable[[int], int] | None = None,
) -> tuple[int, ...]:
    eff_max_in = max_expand_val if max_input_val is None else max_input_val
    if not raw_field:
        raise ValueError(f"Empty {field_name} field in cron expression")
    parts = raw_field.split(",")
    if any(p == "" for p in parts):
        raise ValueError(f"Empty comma segment in cron {field_name} field {raw_field!r}")

    values: set[int] = set()
    for part in parts:
        step = 1
        base = part
        if "/" in part:
            slash_pieces = part.split("/")
            if len(slash_pieces) != 2 or not slash_pieces[0] or not slash_pieces[1]:
                raise ValueError(f"Invalid step syntax {part!r} in cron {field_name} field")
            base, step_str = slash_pieces
            if not _INT_TOKEN_RE.fullmatch(step_str):
                raise ValueError(f"Invalid step {step_str!r} in cron {field_name} field")
            step = int(step_str)
            if step < 1 or step > eff_max_in:
                raise ValueError(
                    f"Cron {field_name} step {step} out of valid range [1..{eff_max_in}]"
                )

        if base == "*":
            lo, hi = min_val, max_expand_val
            expanded = range(lo, hi + 1, step)
        elif "-" in base:
            dash_pieces = base.split("-")
            if len(dash_pieces) != 2 or not dash_pieces[0] or not dash_pieces[1]:
                raise ValueError(f"Invalid range {base!r} in cron {field_name} field")
            lo = _parse_cron_atom(
                dash_pieces[0],
                field_name=field_name,
                min_val=min_val,
                max_input_val=eff_max_in,
                aliases=aliases,
            )
            hi = _parse_cron_atom(
                dash_pieces[1],
                field_name=field_name,
                min_val=min_val,
                max_input_val=eff_max_in,
                aliases=aliases,
            )
            if lo > hi:
                raise ValueError(
                    f"Reversed range {base!r} ({lo} > {hi}) in cron {field_name} field"
                )
            expanded = range(lo, hi + 1, step)
        else:
            single = _parse_cron_atom(
                base,
                field_name=field_name,
                min_val=min_val,
                max_input_val=eff_max_in,
                aliases=aliases,
            )
            if "/" in part:
                norm_start = normalize_fn(single) if normalize_fn is not None else single
                expanded = range(norm_start, max_expand_val + 1, step)
            else:
                expanded = range(single, single + 1)

        for v in expanded:
            values.add(normalize_fn(v) if normalize_fn is not None else v)

    if not values:
        raise ValueError(f"Cron {field_name} field {raw_field!r} produced no matching values")
    return tuple(sorted(values))


def parse_cron(expr: str) -> CronSchedule:
    """Parse and validate a 5-field cron string (``minute hour dom month dow``)."""
    if not isinstance(expr, str):
        raise ValueError("Cron expression must be a string")
    if _CONTROL_CHAR_RE.search(expr) or "\n" in expr or "\r" in expr:
        raise ValueError("Cron expression cannot contain newlines or control characters")
    cleaned = " ".join(expr.strip().split())
    if not cleaned or len(cleaned) > 200:
        raise ValueError("Cron expression must be a non-empty 5-field string (<= 200 chars)")
    fields = cleaned.split(" ")
    if len(fields) != 5:
        raise ValueError(
            f"Cron expression must have exactly 5 fields ('minute hour dom month dow'), got {len(fields)}: {expr!r}"
        )

    minutes = _parse_cron_field(fields[0], field_name="minute", min_val=0, max_expand_val=59)
    hours = _parse_cron_field(fields[1], field_name="hour", min_val=0, max_expand_val=23)
    doms = _parse_cron_field(fields[2], field_name="dom", min_val=1, max_expand_val=31)
    months = _parse_cron_field(
        fields[3],
        field_name="month",
        min_val=1,
        max_expand_val=12,
        aliases=_MONTH_ALIASES,
    )
    dows = _parse_cron_field(
        fields[4],
        field_name="dow",
        min_val=0,
        max_expand_val=6,
        max_input_val=7,
        aliases=_DOW_ALIASES,
        normalize_fn=lambda d: 0 if d == 7 else d,
    )

    # Reject impossible calendar month/day combinations immediately (e.g. Feb 30, Apr 31)
    if not any(d <= _MAX_DAYS_IN_MONTH[m] for m in months for d in doms):
        raise ValueError(
            f"Cron expression {cleaned!r} never matches a valid calendar date"
        )

    return CronSchedule(
        expr=cleaned,
        minutes=minutes,
        hours=hours,
        doms=doms,
        months=months,
        dows=dows,
    )


def next_cron_time(
    expr: str | CronSchedule,
    after_ts: float | int | None = None,
    *,
    tz: _dt.tzinfo = _dt.timezone.utc,
) -> float:
    """Compute the exact next Unix timestamp strictly after ``after_ts`` matching ``expr``."""
    sched = expr if isinstance(expr, CronSchedule) else parse_cron(expr)
    base_ts = time.time() if after_ts is None else float(after_ts)
    if isinstance(after_ts, bool) or not math.isfinite(base_ts):
        raise ValueError(f"after_ts must be a finite timestamp, got {after_ts!r}")

    first_minute_epoch = (math.floor(base_ts / 60.0) + 1) * 60
    dt = _dt.datetime.fromtimestamp(first_minute_epoch, tz=tz)
    max_year = dt.year + 8

    month_set = frozenset(sched.months)
    dom_set = frozenset(sched.doms)
    dow_set = frozenset(sched.dows)
    hour_set = frozenset(sched.hours)
    minute_set = frozenset(sched.minutes)

    while dt.year <= max_year:
        if dt.month not in month_set:
            next_m = next((m for m in sched.months if m > dt.month), None)
            if next_m is None:
                dt = dt.replace(year=dt.year + 1, month=sched.months[0], day=1, hour=0, minute=0)
            else:
                dt = dt.replace(month=next_m, day=1, hour=0, minute=0)
            continue

        cron_dow = (dt.weekday() + 1) % 7
        if dt.day not in dom_set or cron_dow not in dow_set:
            dt = dt.replace(hour=0, minute=0) + _dt.timedelta(days=1)
            continue

        if dt.hour not in hour_set:
            next_h = next((h for h in sched.hours if h > dt.hour), None)
            if next_h is None:
                dt = dt.replace(hour=0, minute=0) + _dt.timedelta(days=1)
            else:
                dt = dt.replace(hour=next_h, minute=0)
            continue

        if dt.minute not in minute_set:
            next_min = next((m for m in sched.minutes if m > dt.minute), None)
            if next_min is None:
                dt = dt.replace(minute=0) + _dt.timedelta(hours=1)
            else:
                dt = dt.replace(minute=next_min)
            continue

        return float(dt.timestamp())

    raise ValueError(f"Cron expression {sched.expr!r} has no matching run within 8 years")


# ---------------------------------------------------------------------------
# Thread-Safe Atomic Persistence (<state_dir>/schedules.json & schedule_runs.jsonl)
# ---------------------------------------------------------------------------


def _schedules_path(base: Path) -> Path:
    return base / SCHEDULES_FILENAME


def _runs_path(base: Path) -> Path:
    return base / SCHEDULE_RUNS_FILENAME


def _load_store_unlocked(base: Path) -> dict[str, Any]:
    path = _schedules_path(base)
    if not path.is_file():
        return {
            "schema": SCHEDULES_SCHEMA,
            "version": 1,
            "updated_at": 0.0,
            "jobs": [],
        }
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {
            "schema": SCHEDULES_SCHEMA,
            "version": 1,
            "updated_at": 0.0,
            "jobs": [],
        }
    if not isinstance(raw, dict) or not isinstance(raw.get("jobs"), list):
        return {
            "schema": SCHEDULES_SCHEMA,
            "version": 1,
            "updated_at": 0.0,
            "jobs": [],
        }
    cleaned_jobs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw["jobs"]:
        if not isinstance(item, dict):
            continue
        jid = item.get("job_id")
        if not isinstance(jid, str) or not _JOB_ID_RE.fullmatch(jid) or jid in seen_ids:
            continue
        seen_ids.add(jid)
        status = str(item.get("status") or "active")
        if status not in JOB_STATUSES:
            status = "active"
        kind = "cron" if item.get("kind") == "cron" else "once"
        next_run_raw = item.get("next_run_at")
        next_run_at = float(next_run_raw) if isinstance(next_run_raw, (int, float)) else None
        run_at_raw = item.get("run_at")
        run_at = float(run_at_raw) if isinstance(run_at_raw, (int, float)) else None
        delay_raw = item.get("delay_seconds")
        delay_seconds = float(delay_raw) if isinstance(delay_raw, (int, float)) else None
        max_runs_raw = item.get("max_runs")
        max_runs = int(max_runs_raw) if isinstance(max_runs_raw, int) and not isinstance(max_runs_raw, bool) and max_runs_raw >= 1 else None
        last_run_raw = item.get("last_run_at")
        last_run_at = float(last_run_raw) if isinstance(last_run_raw, (int, float)) else None
        cleaned_jobs.append({
            "job_id": jid,
            "name": str(item.get("name") or jid)[:MAX_JOB_NAME_CHARS],
            "prompt": str(item.get("prompt") or "")[:MAX_JOB_PROMPT_CHARS],
            "kind": kind,
            "status": status,
            "cron": str(item["cron"]) if isinstance(item.get("cron"), str) and item.get("cron") else None,
            "delay_seconds": delay_seconds,
            "run_at": run_at,
            "next_run_at": next_run_at,
            "next_run_iso": _format_iso_utc(next_run_at),
            "max_runs": max_runs,
            "run_count": max(0, int(item.get("run_count") or 0)),
            "created_at": float(item.get("created_at") or 0.0),
            "updated_at": float(item.get("updated_at") or 0.0),
            "user": str(item["user"]) if isinstance(item.get("user"), str) and item.get("user") else None,
            "chat_id": str(item["chat_id"]) if isinstance(item.get("chat_id"), str) and item.get("chat_id") else None,
            "save_to_library_section": (
                str(item["save_to_library_section"])
                if isinstance(item.get("save_to_library_section"), str) and item.get("save_to_library_section")
                else None
            ),
            "last_run_at": last_run_at,
            "last_run_status": (
                str(item["last_run_status"]) if isinstance(item.get("last_run_status"), str) else None
            ),
            "last_run_summary": (
                str(item["last_run_summary"])[:280] if isinstance(item.get("last_run_summary"), str) else None
            ),
            "last_library_book": (
                dict(item["last_library_book"]) if isinstance(item.get("last_library_book"), dict) else None
            ),
        })
    return {
        "schema": SCHEDULES_SCHEMA,
        "version": 1,
        "updated_at": float(raw.get("updated_at") or 0.0),
        "jobs": cleaned_jobs,
    }


def _save_store_unlocked(base: Path, store: dict[str, Any]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    target = _schedules_path(base)
    payload = json.dumps(store, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(base), prefix=".schedules.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _append_run_receipt_unlocked(base: Path, receipt: dict[str, Any]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    line = json.dumps(receipt, ensure_ascii=False, allow_nan=False) + "\n"
    with open(_runs_path(base), "a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()


# ---------------------------------------------------------------------------
# Model-Callable Schedule Management Functions
# ---------------------------------------------------------------------------


def schedule_create(
    state_dir: str | Path,
    *,
    name: str,
    prompt: str,
    delay_seconds: float | int | None = None,
    run_at: str | float | int | None = None,
    cron: str | None = None,
    max_runs: int | None = None,
    user: str | None = None,
    chat_id: str | None = None,
    save_to_library_section: str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Create a one-shot wakeup (``delay_seconds`` or ``run_at``) or recurring ``cron`` job."""
    base = _resolve_state_dir(state_dir)
    clean_name = _validate_job_name(name)
    clean_prompt = _validate_job_prompt(prompt)
    clean_user = _validate_optional_identifier(user, "user")
    clean_chat_id = _validate_optional_identifier(chat_id, "chat_id")
    clean_section = _validate_library_section(save_to_library_section)

    triggers_given = sum(x is not None for x in (delay_seconds, run_at, cron))
    if triggers_given == 0:
        raise ValueError("Must specify exactly one schedule trigger: delay_seconds, run_at, or cron")
    if triggers_given > 1:
        raise ValueError("Specify only one trigger among delay_seconds, run_at, and cron")

    base_now = float(time.time() if now is None else now)
    if not math.isfinite(base_now):
        raise ValueError("Invalid current timestamp")

    kind: str
    cron_norm: str | None = None
    delay_val: float | None = None
    run_at_val: float | None = None
    next_run_val: float
    eff_max_runs: int | None

    if cron is not None:
        parsed_cron = parse_cron(cron)
        cron_norm = parsed_cron.expr
        next_run_val = next_cron_time(parsed_cron, base_now)
        kind = "cron"
        eff_max_runs = None if max_runs is None else _validate_max_runs(max_runs)
    elif delay_seconds is not None:
        if isinstance(delay_seconds, bool) or not isinstance(delay_seconds, (int, float)):
            raise ValueError("delay_seconds must be a non-negative number")
        delay_f = float(delay_seconds)
        if not math.isfinite(delay_f) or delay_f < 0.0 or delay_f > MAX_DELAY_SECONDS:
            raise ValueError(f"delay_seconds must be between 0 and {MAX_DELAY_SECONDS}")
        eff_max_runs = 1 if max_runs is None else _validate_max_runs(max_runs)
        if eff_max_runs != 1:
            raise ValueError("One-shot delay_seconds jobs only support max_runs=1; use cron for recurring runs")
        kind = "once"
        delay_val = round(delay_f, 3)
        run_at_val = round(base_now + delay_f, 3)
        next_run_val = run_at_val
    else:
        target_ts = _parse_run_at(run_at)
        eff_max_runs = 1 if max_runs is None else _validate_max_runs(max_runs)
        if eff_max_runs != 1:
            raise ValueError("One-shot run_at jobs only support max_runs=1; use cron for recurring runs")
        kind = "once"
        run_at_val = round(target_ts, 3)
        next_run_val = run_at_val

    created_ts = round(base_now, 3)
    with _SCHEDULER_LOCK:
        store = _load_store_unlocked(base)
        active_or_paused = sum(1 for j in store["jobs"] if j["status"] in ("active", "paused"))
        if active_or_paused >= MAX_SCHEDULED_JOBS:
            raise ValueError(f"Maximum active/paused scheduled jobs ({MAX_SCHEDULED_JOBS}) reached")
        existing_ids = {j["job_id"] for j in store["jobs"]}
        job_id = f"sched_{secrets.token_hex(6)}"
        while job_id in existing_ids:
            job_id = f"sched_{secrets.token_hex(6)}"

        job: dict[str, Any] = {
            "job_id": job_id,
            "name": clean_name,
            "prompt": clean_prompt,
            "kind": kind,
            "status": "active",
            "cron": cron_norm,
            "delay_seconds": delay_val,
            "run_at": run_at_val,
            "next_run_at": next_run_val,
            "next_run_iso": _format_iso_utc(next_run_val),
            "max_runs": eff_max_runs,
            "run_count": 0,
            "created_at": created_ts,
            "updated_at": created_ts,
            "user": clean_user,
            "chat_id": clean_chat_id,
            "save_to_library_section": clean_section,
            "last_run_at": None,
            "last_run_status": None,
            "last_run_summary": None,
            "last_library_book": None,
        }
        store["jobs"].append(job)
        if len(store["jobs"]) > MAX_SCHEDULED_JOBS * 2:
            # Prune oldest terminal jobs if total archive grows very large
            terminal = [j for j in store["jobs"] if j["status"] in ("completed", "cancelled")]
            keep_count = max(0, len(store["jobs"]) - MAX_SCHEDULED_JOBS * 2)
            drop_ids = {j["job_id"] for j in terminal[:keep_count]}
            store["jobs"] = [j for j in store["jobs"] if j["job_id"] not in drop_ids]
        store["updated_at"] = created_ts
        _save_store_unlocked(base, store)

    return {
        "ok": True,
        "job_id": job_id,
        "job": copy.deepcopy(job),
    }


def schedule_list(
    state_dir: str | Path,
    *,
    user: str | None = None,
    include_completed: bool = True,
) -> dict[str, Any]:
    """List scheduled jobs with status, ``next_run_at``, ``run_count``, and last run summary."""
    base = _resolve_state_dir(state_dir)
    clean_user = _validate_optional_identifier(user, "user")
    with _SCHEDULER_LOCK:
        store = _load_store_unlocked(base)
        jobs = copy.deepcopy(store["jobs"])

    filtered: list[dict[str, Any]] = []
    for job in jobs:
        if clean_user is not None and job.get("user") != clean_user:
            continue
        if not include_completed and job.get("status") in ("completed", "cancelled"):
            continue
        filtered.append(job)

    filtered.sort(
        key=lambda j: (
            0 if j["status"] == "active" else (1 if j["status"] == "paused" else 2),
            float(j["next_run_at"]) if j["next_run_at"] is not None else float("inf"),
            float(j["created_at"]),
            j["job_id"],
        )
    )
    return {
        "ok": True,
        "count": len(filtered),
        "active_count": sum(1 for j in filtered if j["status"] == "active"),
        "paused_count": sum(1 for j in filtered if j["status"] == "paused"),
        "jobs": filtered,
    }


def schedule_cancel(
    state_dir: str | Path,
    *,
    job_id: str,
) -> dict[str, Any]:
    """Atomically cancel/disable a scheduled job."""
    base = _resolve_state_dir(state_dir)
    clean_id = _validate_job_id(job_id)
    now_ts = round(time.time(), 3)
    with _SCHEDULER_LOCK:
        store = _load_store_unlocked(base)
        target = next((j for j in store["jobs"] if j["job_id"] == clean_id), None)
        if target is None:
            raise ValueError(f"Scheduled job not found: {clean_id!r}")
        target["status"] = "cancelled"
        target["next_run_at"] = None
        target["next_run_iso"] = None
        target["updated_at"] = now_ts
        store["updated_at"] = now_ts
        _save_store_unlocked(base, store)
        snapshot = copy.deepcopy(target)

    return {
        "ok": True,
        "job_id": clean_id,
        "status": "cancelled",
        "job": snapshot,
    }


def schedule_pause_resume(
    state_dir: str | Path,
    *,
    job_id: str,
    paused: bool,
    now: float | None = None,
) -> dict[str, Any]:
    """Pause (``paused=True``) or resume (``paused=False``) a scheduled job atomically."""
    base = _resolve_state_dir(state_dir)
    clean_id = _validate_job_id(job_id)
    if not isinstance(paused, bool):
        raise ValueError("paused must be a boolean")
    base_now = float(time.time() if now is None else now)
    now_ts = round(base_now, 3)

    with _SCHEDULER_LOCK:
        store = _load_store_unlocked(base)
        target = next((j for j in store["jobs"] if j["job_id"] == clean_id), None)
        if target is None:
            raise ValueError(f"Scheduled job not found: {clean_id!r}")
        if target["status"] in ("completed", "cancelled"):
            raise ValueError(
                f"Cannot {'pause' if paused else 'resume'} job {clean_id!r} with status {target['status']!r}"
            )

        if paused:
            target["status"] = "paused"
        else:
            target["status"] = "active"
            if target["kind"] == "cron" and target.get("cron"):
                cur_next = target.get("next_run_at")
                if cur_next is None or float(cur_next) <= base_now:
                    nxt = next_cron_time(str(target["cron"]), base_now)
                    target["next_run_at"] = nxt
                    target["next_run_iso"] = _format_iso_utc(nxt)
            else:
                nxt_once = target.get("next_run_at")
                if nxt_once is None:
                    nxt_once = target.get("run_at") if target.get("run_at") is not None else now_ts
                target["next_run_at"] = float(nxt_once)
                target["next_run_iso"] = _format_iso_utc(float(nxt_once))

        target["updated_at"] = now_ts
        store["updated_at"] = now_ts
        _save_store_unlocked(base, store)
        snapshot = copy.deepcopy(target)

    return {
        "ok": True,
        "job_id": clean_id,
        "paused": paused,
        "status": snapshot["status"],
        "job": snapshot,
    }


def schedule_history(
    state_dir: str | Path,
    *,
    job_id: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Read recent scheduled job execution receipts from ``schedule_runs.jsonl``."""
    base = _resolve_state_dir(state_dir)
    clean_id = _validate_job_id(job_id) if job_id is not None and str(job_id).strip() != "" else None
    if job_id is not None and clean_id is None:
        raise ValueError("job_id cannot be empty whitespace")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be a positive integer")
    if limit < 1 or limit > MAX_HISTORY_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_HISTORY_LIMIT}")

    path = _runs_path(base)
    with _SCHEDULER_LOCK:
        if not path.is_file():
            return {"ok": True, "count": 0, "runs": []}
        lines = path.read_text(encoding="utf-8").splitlines()

    parsed_runs: list[dict[str, Any]] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            item = json.loads(s)
        except ValueError:
            continue
        if not isinstance(item, dict):
            continue
        if clean_id is not None and item.get("job_id") != clean_id:
            continue
        parsed_runs.append(item)

    recent = parsed_runs[-limit:]
    return {
        "ok": True,
        "count": len(recent),
        "total_matching": len(parsed_runs),
        "runs": recent,
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schemas + Safe Dispatcher
# ---------------------------------------------------------------------------


def get_scheduler_tool_schemas(*, use_harness_name: bool = True) -> list[dict[str, Any]]:
    """Return OpenAI function-calling tool schemas for the 4 model scheduler tools."""
    prefix = "harness_" if use_harness_name else ""

    def _tool(
        short_name: str,
        description: str,
        properties: dict[str, Any],
        required: list[str],
    ) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": f"{prefix}{short_name}",
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    return [
        _tool(
            "schedule_create",
            "Schedule an autonomous one-shot wakeup (delay_seconds or run_at) or a recurring 5-field cron job (UTC), optionally saving wakeup output directly into a Context Library section.",
            {
                "name": {
                    "type": "string",
                    "description": "Human-readable title for the scheduled job (1-120 chars).",
                },
                "prompt": {
                    "type": "string",
                    "description": "Instruction/prompt executed when the scheduled wakeup fires.",
                },
                "delay_seconds": {
                    "type": "number",
                    "minimum": 0,
                    "description": "One-shot wakeup delay in seconds from now (mutually exclusive with run_at and cron).",
                },
                "run_at": {
                    "type": "string",
                    "description": "One-shot wakeup target as ISO-8601 timestamp (e.g. '2026-12-10T22:00:00Z') or Unix epoch seconds (mutually exclusive with delay_seconds and cron).",
                },
                "cron": {
                    "type": "string",
                    "description": "Recurring 5-field UTC cron schedule 'minute hour dom month dow' supporting *, */n, a-b, and a,b,c.",
                },
                "max_runs": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum run count before marking completed (defaults to 1 for one-shot jobs, unlimited for cron).",
                },
                "save_to_library_section": {
                    "type": "string",
                    "description": "Optional Context Library section name where wakeup output will be written automatically.",
                },
            },
            ["name", "prompt"],
        ),
        _tool(
            "schedule_list",
            "List scheduled wakeups and recurring cron jobs with status (active/paused/completed/cancelled), next_run_at, run_count, and last run summary.",
            {
                "include_completed": {
                    "type": "boolean",
                    "description": "Include completed and cancelled jobs (default true).",
                },
            },
            [],
        ),
        _tool(
            "schedule_cancel",
            "Cancel, pause, or resume a scheduled job by job_id (defaults to cancel; pass action='pause' or action='resume' to pause or resume).",
            {
                "job_id": {
                    "type": "string",
                    "description": "Scheduled job ID (e.g. 'sched_...').",
                },
                "action": {
                    "type": "string",
                    "enum": ["cancel", "pause", "resume"],
                    "description": "Operation to apply: 'cancel' (default), 'pause', or 'resume'.",
                },
            },
            ["job_id"],
        ),
        _tool(
            "schedule_history",
            "Read recent execution receipts for scheduled wakeups and cron jobs.",
            {
                "job_id": {
                    "type": "string",
                    "description": "Optional job_id filter.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "Maximum number of recent run receipts to return (default 20).",
                },
            },
            [],
        ),
    ]


def _check_job_tenant_access(base: Path, job_id: str, user: str | None) -> None:
    """Prevent cross-user mutations when running in authenticated multi-user mode."""
    if user is None:
        return
    clean_user = _validate_optional_identifier(user, "user")
    if clean_user is None:
        return
    clean_id = _validate_job_id(job_id)
    with _SCHEDULER_LOCK:
        store = _load_store_unlocked(base)
        target = next((j for j in store["jobs"] if j["job_id"] == clean_id), None)
        if target is not None and target.get("user") not in (None, clean_user):
            raise ValueError(f"Scheduled job not found: {clean_id!r}")


def dispatch_scheduler_tool(
    name: str,
    arguments: dict[str, Any] | str | None,
    *,
    state_dir: str | Path,
    user: str | None = None,
    chat_id: str | None = None,
) -> dict[str, Any]:
    """Safe OpenAI tool-call dispatcher for ``harness_schedule_*`` tools."""
    try:
        base = _resolve_state_dir(state_dir)
        if arguments is None:
            params: dict[str, Any] = {}
        elif isinstance(arguments, str):
            raw_str = arguments.strip()
            loaded = json.loads(raw_str) if raw_str else {}
            if not isinstance(loaded, dict):
                return {"ok": False, "error": "Tool arguments must decode to a JSON object"}
            params = loaded
        elif isinstance(arguments, dict):
            params = dict(arguments)
        else:
            return {"ok": False, "error": "Tool arguments must be a dict or JSON object string"}

        short = str(name or "").strip()
        if short.startswith("harness_"):
            short = short[len("harness_") :]

        eff_user = user if user is not None else params.get("user")
        eff_chat_id = chat_id if chat_id is not None else params.get("chat_id")

        if short == "schedule_create":
            return schedule_create(
                base,
                name=params.get("name", ""),
                prompt=params.get("prompt", ""),
                delay_seconds=params.get("delay_seconds"),
                run_at=params.get("run_at"),
                cron=params.get("cron"),
                max_runs=params.get("max_runs"),
                user=eff_user,
                chat_id=eff_chat_id,
                save_to_library_section=params.get("save_to_library_section"),
            )

        if short == "schedule_list":
            inc_raw = params.get("include_completed", True)
            if not isinstance(inc_raw, bool):
                inc_raw = bool(inc_raw)
            return schedule_list(
                base,
                user=eff_user,
                include_completed=inc_raw,
            )

        if short == "schedule_cancel":
            jid = params.get("job_id", "")
            _check_job_tenant_access(base, jid, eff_user)
            action = str(params.get("action") or "cancel").strip().lower()
            if action == "cancel":
                return schedule_cancel(base, job_id=jid)
            if action in ("pause", "resume"):
                return schedule_pause_resume(base, job_id=jid, paused=(action == "pause"))
            return {"ok": False, "error": f"Unknown schedule_cancel action: {action!r}"}

        if short == "schedule_pause_resume":
            jid = params.get("job_id", "")
            _check_job_tenant_access(base, jid, eff_user)
            if "paused" not in params or not isinstance(params.get("paused"), bool):
                return {"ok": False, "error": "paused boolean is required"}
            return schedule_pause_resume(base, job_id=jid, paused=params["paused"])

        if short == "schedule_history":
            jid_opt = params.get("job_id")
            if jid_opt is not None and str(jid_opt).strip() != "":
                _check_job_tenant_access(base, str(jid_opt), eff_user)
            lim_raw = params.get("limit", 20)
            lim = int(lim_raw) if not isinstance(lim_raw, bool) else -1
            res = schedule_history(base, job_id=jid_opt, limit=lim)
            if eff_user is not None:
                clean_u = _validate_optional_identifier(eff_user, "user")
                if clean_u is not None:
                    filtered_runs = [r for r in res["runs"] if r.get("user") in (None, clean_u)]
                    res["runs"] = filtered_runs
                    res["count"] = len(filtered_runs)
            return res

        return {"ok": False, "error": f"Unknown scheduler tool: {name!r}"}
    except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Background ModelSchedulerDaemon
# ---------------------------------------------------------------------------


def _extract_runner_output(result: Any) -> tuple[bool, str, str, str | None]:
    """Normalize ``runner_fn(job)`` return value into ``(ok, output_text, summary, error)``."""
    if isinstance(result, dict):
        has_err = bool(result.get("error")) and result.get("ok") is not True
        ok = bool(result.get("ok", not has_err))
        err = str(result["error"]) if result.get("error") is not None and not ok else None
        out = ""
        for key in ("output", "response", "content", "text", "answer", "message"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                out = val
                break
        if not out and ok:
            if isinstance(result.get("summary"), str) and result["summary"].strip():
                out = result["summary"]
            else:
                out = json.dumps(result, ensure_ascii=False)
        raw_summary = result.get("summary") if isinstance(result.get("summary"), str) else (out or err or "ok")
        summary = re.sub(r"\s+", " ", str(raw_summary).strip())[:280]
        return ok, out, summary, err

    if isinstance(result, str):
        summary = re.sub(r"\s+", " ", result.strip())[:280] or "ok"
        return True, result, summary, None

    if result is None:
        return True, "", "ok", None

    text = str(result)
    summary = re.sub(r"\s+", " ", text.strip())[:280] or "ok"
    return True, text, summary, None


class ModelSchedulerDaemon:
    """Background daemon thread polling & executing due scheduled wakeups and cron jobs."""

    def __init__(
        self,
        state_dir: str | Path,
        runner_fn: Callable[[dict[str, Any]], Any],
        *,
        poll_interval: float = 5.0,
        tz: _dt.tzinfo = _dt.timezone.utc,
    ) -> None:
        self.state_dir: Path = _resolve_state_dir(state_dir)
        if not callable(runner_fn):
            raise ValueError("runner_fn must be callable")
        if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)) or poll_interval <= 0:
            raise ValueError("poll_interval must be a positive number of seconds")
        self.runner_fn = runner_fn
        self.poll_interval = float(poll_interval)
        self.tz = tz
        self._stop_event = threading.Event()
        self._tick_lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive() and not self._stop_event.is_set()

    def start(self) -> ModelSchedulerDaemon:
        """Start the background daemon polling loop (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        thread = threading.Thread(
            target=self._run_loop,
            name="helix-model-scheduler",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the daemon thread to stop and wait up to ``timeout`` seconds."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, float(timeout)))
        if thread is None or not thread.is_alive():
            self._thread = None

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.tick_once()
            except Exception:  # noqa: BLE001 - daemon loop must survive transient errors
                pass
            if self._stop_event.wait(self.poll_interval):
                break

    def _write_output_to_library(
        self,
        *,
        job: dict[str, Any],
        run_number: int,
        executed_ts: float,
        output_text: str,
    ) -> dict[str, Any]:
        from .context_library_tools import library_write_book

        section_name = str(job["save_to_library_section"])
        book_path = f"schedules/{_slugify_name(job['name'])}_{job['job_id']}.md"
        body = output_text.strip() or "(no wakeup text emitted)"
        formatted = (
            f"## {job['name']} — Run #{run_number} ({_format_iso_utc(executed_ts)})\n"
            f"- Job ID: `{job['job_id']}`\n"
            f"- Prompt: {job['prompt']}\n\n"
            f"{body}\n"
        )
        lib_res = library_write_book(
            self.state_dir,
            path=book_path,
            content=formatted,
            user=job.get("user"),
            section_name=section_name,
            mode="append",
            included=True,
            name=f"{job['name']} ({job['job_id']})",
        )
        if not lib_res.get("ok"):
            return {
                "ok": False,
                "section_name": section_name,
                "path": book_path,
                "error": str(lib_res.get("error") or "library write failed"),
            }
        book_meta = lib_res.get("book") or {}
        return {
            "ok": True,
            "action": lib_res.get("action"),
            "section_id": (lib_res.get("section") or {}).get("id"),
            "section_name": book_meta.get("section_name", section_name),
            "book_id": book_meta.get("id"),
            "path": book_meta.get("path", book_path),
        }

    def tick_once(self, now: float | None = None) -> dict[str, Any]:
        """Execute all currently due active jobs once and advance their schedules."""
        eval_ts = float(time.time() if now is None else now)
        if isinstance(now, bool) or not math.isfinite(eval_ts):
            raise ValueError(f"Invalid tick timestamp: {now!r}")

        receipts: list[dict[str, Any]] = []
        with self._tick_lock:
            with _SCHEDULER_LOCK:
                store = _load_store_unlocked(self.state_dir)
                due_ids = [
                    j["job_id"]
                    for j in sorted(
                        store["jobs"],
                        key=lambda item: (
                            float(item["next_run_at"]) if item["next_run_at"] is not None else float("inf"),
                            float(item["created_at"]),
                            item["job_id"],
                        ),
                    )
                    if j["status"] == "active"
                    and j["next_run_at"] is not None
                    and float(j["next_run_at"]) <= eval_ts
                ]

            for jid in due_ids:
                with _SCHEDULER_LOCK:
                    cur_store = _load_store_unlocked(self.state_dir)
                    cur_job = next((j for j in cur_store["jobs"] if j["job_id"] == jid), None)
                    if (
                        cur_job is None
                        or cur_job["status"] != "active"
                        or cur_job["next_run_at"] is None
                        or float(cur_job["next_run_at"]) > eval_ts
                    ):
                        continue
                    job_snapshot = copy.deepcopy(cur_job)
                    scheduled_for = float(cur_job["next_run_at"])
                    planned_run_number = int(cur_job.get("run_count", 0)) + 1

                t0 = time.perf_counter()
                try:
                    raw_result = self.runner_fn(copy.deepcopy(job_snapshot))
                    run_ok, output_text, summary, err_msg = _extract_runner_output(raw_result)
                except Exception as exc:  # noqa: BLE001 - isolate individual job failures
                    run_ok = False
                    output_text = ""
                    err_msg = f"{type(exc).__name__}: {exc}"
                    summary = f"ERROR: {err_msg}"[:280]
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                finished_ts = round(eval_ts if now is not None else time.time(), 3)

                library_receipt: dict[str, Any] | None = None
                if job_snapshot.get("save_to_library_section") and (output_text.strip() or run_ok):
                    try:
                        library_receipt = self._write_output_to_library(
                            job=job_snapshot,
                            run_number=planned_run_number,
                            executed_ts=finished_ts,
                            output_text=output_text if output_text else summary,
                        )
                    except Exception as exc:  # noqa: BLE001 - capture library write error in receipt
                        library_receipt = {
                            "ok": False,
                            "section_name": job_snapshot.get("save_to_library_section"),
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                with _SCHEDULER_LOCK:
                    latest_store = _load_store_unlocked(self.state_dir)
                    live_job = next((j for j in latest_store["jobs"] if j["job_id"] == jid), None)
                    new_status = "cancelled"
                    next_after_run: float | None = None
                    final_run_count = planned_run_number

                    if live_job is not None:
                        final_run_count = int(live_job.get("run_count", 0)) + 1
                        live_job["run_count"] = final_run_count
                        live_job["last_run_at"] = finished_ts
                        live_job["last_run_status"] = "ok" if run_ok else "error"
                        live_job["last_run_summary"] = summary
                        live_job["updated_at"] = finished_ts
                        if library_receipt is not None:
                            live_job["last_library_book"] = library_receipt

                        max_r = live_job.get("max_runs")
                        exhausted = live_job["kind"] == "once" or (
                            max_r is not None and final_run_count >= int(max_r)
                        )
                        if live_job["status"] == "cancelled":
                            live_job["next_run_at"] = None
                            live_job["next_run_iso"] = None
                        elif exhausted:
                            live_job["status"] = "completed"
                            live_job["next_run_at"] = None
                            live_job["next_run_iso"] = None
                        elif live_job["kind"] == "cron" and live_job.get("cron"):
                            anchor_ts = max(eval_ts, scheduled_for)
                            next_after_run = next_cron_time(
                                str(live_job["cron"]),
                                anchor_ts,
                                tz=self.tz,
                            )
                            live_job["next_run_at"] = next_after_run
                            live_job["next_run_iso"] = _format_iso_utc(next_after_run)

                        new_status = live_job["status"]
                        next_after_run = live_job["next_run_at"]
                        latest_store["updated_at"] = finished_ts
                        _save_store_unlocked(self.state_dir, latest_store)

                    receipt: dict[str, Any] = {
                        "schema": SCHEDULE_RUN_RECEIPT_SCHEMA,
                        "run_id": f"run_{secrets.token_hex(6)}",
                        "job_id": jid,
                        "name": job_snapshot["name"],
                        "kind": job_snapshot["kind"],
                        "run_number": final_run_count,
                        "ok": run_ok,
                        "status_after": new_status,
                        "scheduled_for": scheduled_for,
                        "executed_at": finished_ts,
                        "executed_iso": _format_iso_utc(finished_ts),
                        "next_run_at": next_after_run,
                        "elapsed_ms": elapsed_ms,
                        "user": job_snapshot.get("user"),
                        "chat_id": job_snapshot.get("chat_id"),
                        "summary": summary,
                        "output": output_text[:4000],
                        "error": err_msg,
                        "library_book": library_receipt,
                    }
                    _append_run_receipt_unlocked(self.state_dir, receipt)
                    receipts.append(receipt)

        return {
            "ok": True,
            "now": eval_ts,
            "executed": len(receipts),
            "runs": receipts,
        }


__all__ = [
    "CronSchedule",
    "JOB_STATUSES",
    "MAX_SCHEDULED_JOBS",
    "ModelSchedulerDaemon",
    "SCHEDULER_SAFE_KINDS",
    "SCHEDULER_TOOL_NAMES",
    "SCHEDULES_FILENAME",
    "SCHEDULES_SCHEMA",
    "SCHEDULE_RUNS_FILENAME",
    "SCHEDULE_RUN_RECEIPT_SCHEMA",
    "dispatch_scheduler_tool",
    "get_scheduler_tool_schemas",
    "next_cron_time",
    "parse_cron",
    "schedule_cancel",
    "schedule_create",
    "schedule_history",
    "schedule_list",
    "schedule_pause_resume",
]
