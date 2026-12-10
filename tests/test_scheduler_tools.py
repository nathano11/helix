"""Tests for model-callable scheduled jobs, 5-field cron math, & ModelSchedulerDaemon."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import time

import pytest

from qwen_learning.context_library_tools import library_list, library_recall
from qwen_learning.scheduler_tools import (
    SCHEDULER_TOOL_NAMES,
    SCHEDULES_FILENAME,
    SCHEDULE_RUNS_FILENAME,
    ModelSchedulerDaemon,
    dispatch_scheduler_tool,
    get_scheduler_tool_schemas,
    next_cron_time,
    parse_cron,
    schedule_cancel,
    schedule_create,
    schedule_history,
    schedule_list,
    schedule_pause_resume,
)


def _utc_ts(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> float:
    return dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.timezone.utc).timestamp()


def test_cron_parser_and_exact_next_cron_time() -> None:
    # Wildcards + step */15
    parsed = parse_cron("*/15 9-11 * * 1-5")
    assert parsed.minutes == (0, 15, 30, 45)
    assert parsed.hours == (9, 10, 11)
    assert parsed.dows == (1, 2, 3, 4, 5)

    # Exact minute advance strictly after exact boundary timestamp
    friday_0900 = _utc_ts(2026, 12, 11, 9, 0, 0)  # 2026-12-11 is Friday (dow=5)
    nxt1 = next_cron_time("*/15 9-11 * * 1-5", friday_0900)
    assert nxt1 == _utc_ts(2026, 12, 11, 9, 15, 0)

    # End of Friday window jumps across Saturday & Sunday to Monday 09:00 UTC
    friday_1145 = _utc_ts(2026, 12, 11, 11, 45, 0)
    nxt_mon = next_cron_time("*/15 9-11 * * 1-5", friday_1145)
    assert nxt_mon == _utc_ts(2026, 12, 14, 9, 0, 0)

    # Comma lists, step ranges, and 0/7 Sunday equivalence + month/dow aliases
    sched_sun = parse_cron("5,35 8-12/2 1,15 jan,jun 0,7")
    assert sched_sun.minutes == (5, 35)
    assert sched_sun.hours == (8, 10, 12)
    assert sched_sun.doms == (1, 15)
    assert sched_sun.months == (1, 6)
    assert sched_sun.dows == (0,)

    alias_sched = parse_cron("0 7 * mar mon-wed")
    assert alias_sched.months == (3,)
    assert alias_sched.dows == (1, 2, 3)

    # Leap-year February 29 solver jumps directly across non-leap years
    after_2026 = _utc_ts(2026, 3, 1, 0, 0, 0)
    leap_ts = next_cron_time("0 0 29 2 *", after_2026)
    assert leap_ts == _utc_ts(2028, 2, 29, 0, 0, 0)


def test_oneshot_delay_seconds_wakeup_lifecycle(tmp_path: Path) -> None:
    t0 = _utc_ts(2026, 12, 10, 12, 0, 0)
    created = schedule_create(
        tmp_path,
        name="Check build artifacts",
        prompt="Verify nightly wheel checksums.",
        delay_seconds=120,
        user="alice",
        chat_id="chat_42",
        now=t0,
    )
    assert created["ok"] is True
    job = created["job"]
    job_id = created["job_id"]
    assert job["kind"] == "once"
    assert job["status"] == "active"
    assert job["max_runs"] == 1
    assert job["run_count"] == 0
    assert job["next_run_at"] == pytest.approx(t0 + 120.0)

    seen_jobs: list[dict] = []

    def runner(j: dict) -> dict:
        seen_jobs.append(j)
        return {"ok": True, "output": "All 4 wheel SHA256 checksums matched.", "summary": "Checksums OK"}

    daemon = ModelSchedulerDaemon(tmp_path, runner)

    # Not due yet at t0 + 60s
    early = daemon.tick_once(now=t0 + 60.0)
    assert early["executed"] == 0
    assert len(seen_jobs) == 0

    # Due at t0 + 120s
    due = daemon.tick_once(now=t0 + 120.0)
    assert due["executed"] == 1
    assert len(seen_jobs) == 1
    assert seen_jobs[0]["job_id"] == job_id
    assert seen_jobs[0]["prompt"] == "Verify nightly wheel checksums."

    # Verify job is marked completed and next_run_at is cleared
    listed = schedule_list(tmp_path, user="alice", include_completed=True)
    assert listed["count"] == 1
    assert listed["active_count"] == 0
    done_job = listed["jobs"][0]
    assert done_job["status"] == "completed"
    assert done_job["run_count"] == 1
    assert done_job["next_run_at"] is None
    assert done_job["last_run_summary"] == "Checksums OK"

    # Excluded when include_completed=False
    active_only = schedule_list(tmp_path, user="alice", include_completed=False)
    assert active_only["count"] == 0

    # Does not re-fire on subsequent ticks
    again = daemon.tick_once(now=t0 + 300.0)
    assert again["executed"] == 0
    assert len(seen_jobs) == 1

    # History JSONL contains exact receipt and strict LF endings
    hist = schedule_history(tmp_path, job_id=job_id)
    assert hist["ok"] is True
    assert hist["count"] == 1
    assert hist["runs"][0]["status_after"] == "completed"
    assert hist["runs"][0]["summary"] == "Checksums OK"
    assert b"\r" not in (tmp_path / SCHEDULES_FILENAME).read_bytes()
    assert b"\r" not in (tmp_path / SCHEDULE_RUNS_FILENAME).read_bytes()


def test_oneshot_iso_run_at_and_recurring_cron_advance_with_max_runs(tmp_path: Path) -> None:
    t0 = _utc_ts(2026, 12, 10, 10, 0, 0)

    # ISO-8601 run_at one-shot
    iso_res = schedule_create(
        tmp_path,
        name="ISO reminder",
        prompt="Ping status endpoint.",
        run_at="2026-12-10T10:05:00Z",
        now=t0,
    )
    assert iso_res["job"]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 10, 5, 0))

    # Recurring cron every 10 minutes with max_runs=3
    cron_res = schedule_create(
        tmp_path,
        name="10-min pulse",
        prompt="Collect system telemetry.",
        cron="*/10 * * * *",
        max_runs=3,
        now=t0,
    )
    cid = cron_res["job_id"]
    assert cron_res["job"]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 10, 10, 0))

    calls: list[tuple[str, int]] = []

    def runner(j: dict) -> dict:
        calls.append((j["job_id"], j["run_count"]))
        return {"ok": True, "output": f"Telemetry sample #{j['run_count'] + 1}"}

    daemon = ModelSchedulerDaemon(tmp_path, runner)

    # Tick at 10:05 fires only ISO one-shot
    r1 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 10, 5, 0))
    assert r1["executed"] == 1
    assert r1["runs"][0]["job_id"] == iso_res["job_id"]
    assert r1["runs"][0]["status_after"] == "completed"

    # Cron run #1 at 10:10 -> advances to 10:20, stays active
    c1 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 10, 10, 0))
    assert c1["executed"] == 1
    assert c1["runs"][0]["job_id"] == cid
    assert c1["runs"][0]["run_number"] == 1
    assert c1["runs"][0]["status_after"] == "active"
    assert c1["runs"][0]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 10, 20, 0))

    # Cron run #2 at 10:20 -> advances to 10:30, stays active
    c2 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 10, 20, 0))
    assert c2["executed"] == 1
    assert c2["runs"][0]["run_number"] == 2
    assert c2["runs"][0]["status_after"] == "active"
    assert c2["runs"][0]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 10, 30, 0))

    # Cron run #3 at 10:30 -> reaches max_runs=3, marks completed!
    c3 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 10, 30, 0))
    assert c3["executed"] == 1
    assert c3["runs"][0]["run_number"] == 3
    assert c3["runs"][0]["status_after"] == "completed"
    assert c3["runs"][0]["next_run_at"] is None

    # Cron tick #4 at 10:40 -> exhausted, zero executions
    c4 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 10, 40, 0))
    assert c4["executed"] == 0

    hist = schedule_history(tmp_path, job_id=cid, limit=10)
    assert hist["count"] == 3
    assert [r["run_number"] for r in hist["runs"]] == [1, 2, 3]


def test_cancel_pause_and_resume_semantics(tmp_path: Path) -> None:
    t0 = _utc_ts(2026, 12, 10, 8, 0, 0)
    created = schedule_create(
        tmp_path,
        name="Hourly digest",
        prompt="Compile hourly notes.",
        cron="0 * * * *",
        now=t0,
    )
    jid = created["job_id"]
    assert created["job"]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 9, 0, 0))

    daemon = ModelSchedulerDaemon(tmp_path, lambda j: {"ok": True, "output": "digest"})

    # Pause before 09:00 -> skipped while paused
    paused = schedule_pause_resume(tmp_path, job_id=jid, paused=True, now=t0 + 60)
    assert paused["status"] == "paused"

    skipped = daemon.tick_once(now=_utc_ts(2026, 12, 10, 9, 30, 0))
    assert skipped["executed"] == 0

    # Resume at 09:45 -> next_run_at advances cleanly to 10:00
    resumed = schedule_pause_resume(
        tmp_path,
        job_id=jid,
        paused=False,
        now=_utc_ts(2026, 12, 10, 9, 45, 0),
    )
    assert resumed["status"] == "active"
    assert resumed["job"]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 10, 0, 0))

    fired = daemon.tick_once(now=_utc_ts(2026, 12, 10, 10, 0, 0))
    assert fired["executed"] == 1

    # Cancel permanently disables the job
    cancelled = schedule_cancel(tmp_path, job_id=jid)
    assert cancelled["status"] == "cancelled"
    assert cancelled["job"]["next_run_at"] is None

    after_cancel = daemon.tick_once(now=_utc_ts(2026, 12, 10, 12, 0, 0))
    assert after_cancel["executed"] == 0

    # Cannot resume a cancelled job
    with pytest.raises(ValueError, match="Cannot resume"):
        schedule_pause_resume(tmp_path, job_id=jid, paused=False)


def test_daemon_writes_wakeup_output_to_context_library_and_background_thread(tmp_path: Path) -> None:
    t0 = _utc_ts(2026, 12, 10, 16, 0, 0)
    created = schedule_create(
        tmp_path,
        name="Research Synthesis",
        prompt="Summarize E8 quantization latency benchmarks.",
        cron="0 * * * *",
        max_runs=2,
        save_to_library_section="Scheduled Briefings",
        now=t0,
    )
    jid = created["job_id"]

    def runner(j: dict) -> dict:
        n = j["run_count"] + 1
        return {
            "ok": True,
            "output": f"Benchmark wave {n}: sub-millisecond E8 lookup verified with zero drift.",
            "summary": f"Wave {n} verified",
        }

    daemon = ModelSchedulerDaemon(tmp_path, runner)
    tick1 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 17, 0, 0))
    assert tick1["executed"] == 1
    lib_meta = tick1["runs"][0]["library_book"]
    assert lib_meta is not None
    assert lib_meta["ok"] is True
    assert lib_meta["section_name"] == "Scheduled Briefings"

    # Second run appends to the same Context Library book
    tick2 = daemon.tick_once(now=_utc_ts(2026, 12, 10, 18, 0, 0))
    assert tick2["executed"] == 1
    assert tick2["runs"][0]["library_book"]["action"] == "updated"

    # Verify section and book are immediately visible & recallable in Context Library
    lib = library_list(tmp_path, section="Scheduled Briefings")
    assert lib["ok"] is True
    assert len(lib["sections"]) == 1
    assert lib["sections"][0]["book_count"] == 1

    recalled = library_recall(
        tmp_path,
        query="sub-millisecond E8 lookup",
        section="Scheduled Briefings",
    )
    assert recalled["ok"] is True
    assert recalled["returned_hits"] >= 1
    combined_excerpt = "\n".join(h["excerpt"] for h in recalled["hits"])
    assert "Benchmark wave 1" in combined_excerpt
    assert "Benchmark wave 2" in combined_excerpt

    # Verify live background daemon thread start()/stop() executes a due job cleanly
    live_job = schedule_create(
        tmp_path,
        name="Immediate background wakeup",
        prompt="Emit live heartbeat.",
        delay_seconds=0.01,
    )
    bg_events: list[str] = []
    bg_daemon = ModelSchedulerDaemon(
        tmp_path,
        lambda j: (bg_events.append(j["job_id"]) or {"ok": True, "output": "heartbeat"}),
        poll_interval=0.03,
    )
    bg_daemon.start()
    try:
        assert bg_daemon.is_running is True
        deadline = time.monotonic() + 2.0
        while not bg_events and time.monotonic() < deadline:
            time.sleep(0.02)
        assert live_job["job_id"] in bg_events
    finally:
        bg_daemon.stop(timeout=2.0)
    assert bg_daemon.is_running is False


def test_tool_schemas_and_dispatcher_roundtrip(tmp_path: Path) -> None:
    schemas = get_scheduler_tool_schemas()
    names = tuple(s["function"]["name"] for s in schemas)
    assert names == SCHEDULER_TOOL_NAMES

    create_res = dispatch_scheduler_tool(
        "harness_schedule_create",
        json.dumps({
            "name": "Morning check",
            "prompt": "Inspect queue depth.",
            "delay_seconds": 30,
            "save_to_library_section": "Ops Reports",
        }),
        state_dir=tmp_path,
        user="bob",
        chat_id="c_bob",
    )
    assert create_res["ok"] is True
    jid = create_res["job_id"]

    list_res = dispatch_scheduler_tool(
        "harness_schedule_list",
        {"include_completed": True},
        state_dir=tmp_path,
        user="bob",
    )
    assert list_res["ok"] is True
    assert list_res["count"] == 1

    # Multi-user isolation: another user cannot cancel bob's job
    cross_cancel = dispatch_scheduler_tool(
        "harness_schedule_cancel",
        {"job_id": jid},
        state_dir=tmp_path,
        user="mallory",
    )
    assert cross_cancel["ok"] is False

    # Pause & cancel via dispatcher
    pause_res = dispatch_scheduler_tool(
        "harness_schedule_cancel",
        {"job_id": jid, "action": "pause"},
        state_dir=tmp_path,
        user="bob",
    )
    assert pause_res["ok"] is True
    assert pause_res["status"] == "paused"

    cancel_res = dispatch_scheduler_tool(
        "harness_schedule_cancel",
        {"job_id": jid},
        state_dir=tmp_path,
        user="bob",
    )
    assert cancel_res["ok"] is True
    assert cancel_res["status"] == "cancelled"

    hist_res = dispatch_scheduler_tool(
        "harness_schedule_history",
        {"job_id": jid, "limit": 5},
        state_dir=tmp_path,
        user="bob",
    )
    assert hist_res["ok"] is True
    assert hist_res["count"] == 0


@pytest.mark.parametrize(
    "bad_cron",
    [
        "",
        "* * * *",
        "* * * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * 32 * *",
        "* * * 13 *",
        "* * * * 8",
        "*/0 * * * *",
        "*/60 * * * *",
        "10-5 * * * *",
        "1,,2 * * * *",
        "0 0 31 2 *",  # Feb 31 never exists
        "0 0 31 4 *",  # Apr 31 never exists
        "0 0 * * *\n* * * * *",
    ],
)
def test_invalid_cron_rejection(tmp_path: Path, bad_cron: str) -> None:
    with pytest.raises(ValueError):
        parse_cron(bad_cron)
    with pytest.raises(ValueError):
        schedule_create(tmp_path, name="Bad cron", prompt="Run", cron=bad_cron)
    resp = dispatch_scheduler_tool(
        "harness_schedule_create",
        {"name": "Bad cron", "prompt": "Run", "cron": bad_cron},
        state_dir=tmp_path,
    )
    assert resp["ok"] is False
    assert "error" in resp


@pytest.mark.parametrize(
    "bad_section",
    [
        "",
        "   ",
        "..",
        "../escape",
        "../../etc/passwd",
        "reports/../../secret",
        "nested/path",
        r"nested\path",
        "C:drive",
        "bad\x00null",
    ],
)
def test_invalid_path_and_parameter_rejection(tmp_path: Path, bad_section: str) -> None:
    with pytest.raises(ValueError):
        schedule_create(
            tmp_path,
            name="Path test",
            prompt="Run",
            delay_seconds=10,
            save_to_library_section=bad_section,
        )

    # Path traversal in job_id, user, and chat_id is also strictly rejected
    for bad_id in ("", "../schedules", "../../passwd", "a/b", r"a\b", "x"):
        with pytest.raises(ValueError):
            schedule_cancel(tmp_path, job_id=bad_id)

    with pytest.raises(ValueError):
        schedule_create(tmp_path, name="User path", prompt="Run", delay_seconds=10, user="../admin")
    with pytest.raises(ValueError):
        schedule_create(tmp_path, name="Chat path", prompt="Run", delay_seconds=10, chat_id="../chat")

    # Conflicting triggers, negative delay, and max_runs > 1 on one-shot
    with pytest.raises(ValueError):
        schedule_create(tmp_path, name="Both", prompt="Run", delay_seconds=10, cron="* * * * *")
    with pytest.raises(ValueError):
        schedule_create(tmp_path, name="Neg", prompt="Run", delay_seconds=-5)
    with pytest.raises(ValueError):
        schedule_create(tmp_path, name="Multi once", prompt="Run", delay_seconds=5, max_runs=2)


def test_daemon_runner_exception_isolation_and_concurrent_persistence(tmp_path: Path) -> None:
    import subprocess
    import sys
    import threading

    t0 = _utc_ts(2026, 12, 10, 20, 0, 0)
    failing = schedule_create(
        tmp_path,
        name="Flaky probe",
        prompt="Probe remote service.",
        cron="*/5 * * * *",
        now=t0,
    )

    def boom_runner(_job: dict) -> dict:
        raise RuntimeError("upstream timeout")

    daemon = ModelSchedulerDaemon(tmp_path, boom_runner)
    res = daemon.tick_once(now=_utc_ts(2026, 12, 10, 20, 5, 0))
    assert res["executed"] == 1
    assert res["runs"][0]["ok"] is False
    assert "RuntimeError: upstream timeout" in (res["runs"][0]["error"] or "")
    assert res["runs"][0]["status_after"] == "active"
    assert res["runs"][0]["next_run_at"] == pytest.approx(_utc_ts(2026, 12, 10, 20, 10, 0))

    # Concurrent schedule_create across 8 worker threads verifies atomic JSON locking
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            schedule_create(
                tmp_path,
                name=f"Concurrent-{idx}",
                prompt=f"Task {idx}",
                delay_seconds=60 + idx,
                now=t0,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    listed = schedule_list(tmp_path)
    assert listed["count"] == 9  # 1 cron + 8 concurrent one-shots
    assert any(j["job_id"] == failing["job_id"] and j["last_run_status"] == "error" for j in listed["jobs"])

    # Subprocess check: loading scheduler_tools.py directly pulls zero heavy ML modules
    mod_path = Path(__file__).resolve().parents[1] / "qwen_learning" / "scheduler_tools.py"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('scheduler_tools_standalone', {str(mod_path)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['scheduler_tools_standalone'] = mod; "
                "spec.loader.exec_module(mod); "
                "heavy = [m for m in ('torch', 'numpy', 'scipy') if m in sys.modules]; "
                "assert not heavy, heavy"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr

