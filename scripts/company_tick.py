"""Bounded systemd oneshot: collect company mailbox evidence.

The autonomy driver collects company progress once per model cycle
(company.tick). That is not enough: completions must still be observed while
the autonomy driver is paused, restarting, or quiet between cycles, and a
worker's tagged reply must not sit unrecorded just because no model cycle ran.

This module is the standalone tick used by
deploy/helix-company-tick.service on a 5-minute systemd timer
(deploy/helix-company-tick.timer, enabled by scripts/spark_deploy.sh):

    python -B scripts/company_tick.py --state ~/helix-state --json

It is deliberately small and honest:

* company.tick() is already bounded (at most 8 member state dirs, at most 20
  messages per inbox read); this wrapper adds no loops, so one tick is a
  bounded read of company.json + mailboxes and a single atomic save only when
  a transition was observed;
* it never raises: a corrupt state, a missing settings module or a hostile
  state path degrades to one bounded JSON summary and exit code 0;
* it prints exactly one JSON object (the systemd journal is the log);
* when the company_mode or company_workers setting is off it does no work and
  still exits 0 with an honest {skipped: true, reason: "..."} summary - a
  disabled feature must not fill the journal with failed units;
* it runs as the service user over the shared state directory only (no sudo,
  no systemctl, no model calls, no network).

tick is idempotent: the second run over unchanged mailboxes reports
updated: 0 and rewrites nothing (company.tick only saves observed
transitions).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_COUNT = 10 ** 6
MAX_ERROR_CHARS = 200
MAX_MODE_CHARS = 32
_TRUTHY = {"1", "true", "on", "yes", "enabled"}
_FALSY = {"0", "false", "off", "no", "disabled", ""}


# ---------------------------------------------------------------------------
# Settings gates: the central registry first (override > environment >
# default), the registered HELIX_* environment variable second, the code
# default last. A missing or mid-edit settings module must not break a tick.
# ---------------------------------------------------------------------------
def _settings_module():
    try:
        return importlib.import_module("qwen_learning.settings")
    except (ImportError, SyntaxError):
        return None


def _env_bool(name, default):
    raw = os.environ.get("HELIX_" + name.upper())
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


def _setting_enabled(module, name, default, state_dir=None):
    if module is not None:
        getter = getattr(module, "enabled", None)
        if callable(getter):
            try:
                return bool(getter(name, state_dir))
            except (AttributeError, KeyError, TypeError, ValueError, OSError):
                pass
    return _env_bool(name, default)


def settings_snapshot(state_dir) -> dict:
    """The two gates this tick honours, plus apply_to_environ() first."""
    module = _settings_module()
    if module is not None:
        apply = getattr(module, "apply_to_environ", None)
        if callable(apply):
            try:
                apply(str(state_dir))
            except (OSError, TypeError, ValueError):
                pass  # the env/default fallback below still governs
    company_mode = _setting_enabled(module, "company_mode", True, state_dir)
    company_workers = _setting_enabled(module, "company_workers", True, state_dir)
    return {"company_mode": bool(company_mode),
            "company_workers": bool(company_workers),
            "enabled": bool(company_mode and company_workers)}


# ---------------------------------------------------------------------------
# The tick itself: one bounded JSON summary, never raises
# ---------------------------------------------------------------------------
def _bounded_int(value) -> int:
    """A non-boolean bounded counter from a tick summary (bad input -> 0)."""
    if type(value) is not int or not 0 <= value <= MAX_COUNT:
        return 0
    return value


def _bounded_text(value, limit=MAX_MODE_CHARS):
    return value.strip()[:limit] if isinstance(value, str) else ""


def empty_summary() -> dict:
    """The all-zero shape every path returns (JSON-safe, fixed keys)."""
    return {"at": round(time.time()), "ok": True, "skipped": False,
            "reason": None, "mode": "company", "members": 0,
            "assignments": 0, "completed": 0, "delivered": 0, "updated": 0,
            "corrupt": False}


def tick_summary(state_dir, *, snapshot=None) -> dict:
    """Run one bounded company.tick and fold its report into a fixed shape.

    The returned dict is exactly one JSON object; failures are reported as
    ok: false + a bounded error string. A skipped tick (company_mode or
    company_workers off) reports ok: true, skipped: true and a reason."""
    summary = empty_summary()
    try:
        settings = snapshot if isinstance(snapshot, dict) else settings_snapshot(state_dir)
    except Exception:  # noqa: BLE001 - a gate read can never abort a tick
        settings = {"company_mode": True, "company_workers": True,
                    "enabled": True}
    if not settings.get("company_mode", True):
        summary["skipped"] = True
        summary["reason"] = "company_mode off"
        return summary
    if not settings.get("company_workers", True):
        summary["skipped"] = True
        summary["reason"] = "company_workers off"
        return summary
    try:
        from qwen_learning import company
        result = company.tick(state_dir)
    except Exception as exc:  # noqa: BLE001 - the timer's next tick is the retry
        summary["ok"] = False
        text = str(exc).strip()
        summary["error"] = ((type(exc).__name__ + ": " + text)
                            if text else type(exc).__name__)[:MAX_ERROR_CHARS]
        return summary
    if not isinstance(result, dict):
        summary["ok"] = False
        summary["error"] = "company.tick returned no summary"
        return summary
    summary["mode"] = _bounded_text(result.get("mode")) or "company"
    for key in ("members", "assignments", "completed", "delivered", "updated"):
        summary[key] = _bounded_int(result.get(key))
    summary["corrupt"] = bool(result.get("corrupt"))
    summary["ok"] = bool(result.get("ok", True))
    if not summary["ok"]:
        summary["error"] = "company.tick reported an internal failure"
    return summary


def run(state_dir) -> dict:
    """One tick for a state directory; never raises, always one JSON summary."""
    try:
        return tick_summary(Path(state_dir))
    except Exception as exc:  # noqa: BLE001 - a Path() failure is reported, not raised
        summary = empty_summary()
        summary["ok"] = False
        summary["error"] = type(exc).__name__[:MAX_ERROR_CHARS]
        return summary


# ---------------------------------------------------------------------------
# CLI: exactly one JSON object on stdout, always exit 0
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python scripts/company_tick.py",
        description="One bounded company.tick: observe mailbox delivery and "
                    "completion evidence for the shared company state.")
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--json", action="store_true",
                        help="print one compact single-line JSON summary")
    args = parser.parse_args(argv)
    summary = run(Path(args.state))
    print(json.dumps(summary, indent=None if args.json else 2,
                     separators=(",", ":") if args.json else None,
                     sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
