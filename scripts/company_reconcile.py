"""Reconcile company worker members with helix-worker@<name>.service units.

The company roster (company.json) is the source of truth for which worker
processes SHOULD exist; systemd is the supervisor that keeps them alive. This
script closes the loop between the two:

  desired   company.desired_worker_units(state_dir) - one
            helix-worker@<instance>.service per worker-role member, with the
            instance name validated against the mailbox name rule so a hostile
            state file can never inject a unit name;
  observed  'systemctl list-units ... helix-worker@*.service' (bounded) to
            discover lingering units, then 'systemctl is-active <unit>'
            (bounded, timeout 5s) for every candidate;
  act       'sudo -n systemctl start|stop <unit>' (bounded, timeout 10s,
            captured output) - only the delta between desired and active.

It is deliberately careful:

* --dry-run computes and reports the plan without changing anything;
* sudo being denied, a missing unit, or a missing systemctl is reported as an
  honest error string and the reconcile keeps going with the other units;
* no shell is ever used (subprocess.run gets an argv list, never
  shell=True); systemctl calls are not retried;
* reconcile() never raises and main() always exits 0 with one JSON summary:
  {desired, active, started, stopped, errors, dry_run, ok}.

"started"/"stopped" in a dry-run are the planned actions, not claims that they
happened (dry_run: true says so). The autonomy driver calls this once per
cycle (subprocess, 30s bound) and records the bounded summary as
company_workers in its per-cycle log; deploy/helix-worker@.service is the
template unit that the start/stop calls address. Nothing here enables or
auto-starts every worker: an operator/company configure decides the roster,
and this script only converges systemd to it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_UNITS = 32
MAX_ERRORS = 16
MAX_OUTPUT = 300
LIST_TIMEOUT = 5
IS_ACTIVE_TIMEOUT = 5
ACTION_TIMEOUT = 10
NAME_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
UNIT_TEMPLATE = "helix-worker@{instance}.service"
UNIT_PREFIX = "helix-worker@"
UNIT_SUFFIX = ".service"


def unit_name(instance):
    """The template unit for one instance name; None when the name is unsafe."""
    if not isinstance(instance, str) or not NAME_RE.match(instance):
        return None
    return UNIT_TEMPLATE.format(instance=instance)


def _instance_from_unit(unit):
    if not isinstance(unit, str) or not unit.startswith(UNIT_PREFIX) \
            or not unit.endswith(UNIT_SUFFIX):
        return None
    instance = unit[len(UNIT_PREFIX):-len(UNIT_SUFFIX)]
    return instance if NAME_RE.match(instance) else None


def _bounded(text):
    return str(text or "").strip()[:MAX_OUTPUT]


def _subprocess_runner(argv, timeout):
    """Run one bounded argv command; returns a result dict and never raises."""
    try:
        completed = subprocess.run(list(argv), capture_output=True, text=True,
                                   timeout=timeout, check=False)
        return {"returncode": completed.returncode,
                "stdout": completed.stdout or "",
                "stderr": completed.stderr or "", "error": None}
    except FileNotFoundError:
        return {"returncode": None, "stdout": "", "stderr": "",
                "error": "command not found: " + str(argv[0] if argv else "")}
    except subprocess.TimeoutExpired:
        return {"returncode": None, "stdout": "", "stderr": "",
                "error": "timed out after " + str(timeout) + "s"}
    except (OSError, ValueError) as exc:
        return {"returncode": None, "stdout": "", "stderr": "",
                "error": type(exc).__name__ + ": " + _bounded(exc)}


def _run(executor, argv, timeout):
    """One executor call with a guaranteed result shape; never raises."""
    try:
        result = executor(list(argv), timeout)
    except Exception as exc:  # noqa: BLE001 - an injected runner may misbehave
        command = str(argv[0]) if argv else "command"
        return {"returncode": None, "stdout": "", "stderr": "",
                "error": type(exc).__name__ + " running " + command
                         + ": " + _bounded(exc)}
    if not isinstance(result, dict):
        return {"returncode": None, "stdout": "", "stderr": "",
                "error": "runner returned no result"}
    return {"returncode": result.get("returncode"),
            "stdout": str(result.get("stdout") or ""),
            "stderr": str(result.get("stderr") or ""),
            "error": result.get("error")}


def _error_from(result, action):
    detail = _bounded(result.get("error") or result.get("stderr")
                      or result.get("stdout"))
    detail = detail.replace("\n", " ")
    if not detail:
        detail = "returncode " + str(result.get("returncode"))
    return (action + ": " + detail)[:MAX_OUTPUT]


# ---------------------------------------------------------------------------
# Desired, observed, plan (the pure parts are directly testable)
# ---------------------------------------------------------------------------
def desired_units(state_dir):
    """The roster's desired worker units (read-only, bounded, never raises)."""
    try:
        from qwen_learning import company
        units = company.desired_worker_units(state_dir)
    except Exception:  # noqa: BLE001 - a read failure is an empty desire
        return []
    if not isinstance(units, (list, tuple)):
        return []
    cleaned = []
    for unit in units[:MAX_UNITS]:
        instance = _instance_from_unit(unit)
        if instance is not None:
            cleaned.append(unit)
    return sorted(set(cleaned))


def discover_units(executor, errors):
    """Lingering template units known to systemd (bounded; errors reported)."""
    result = _run(executor, ["systemctl", "list-units", "--all", "--no-legend",
                             "--plain", UNIT_PREFIX + "*" + UNIT_SUFFIX],
                  LIST_TIMEOUT)
    units = set()
    for line in result["stdout"].splitlines()[:MAX_UNITS * 4]:
        fields = line.split()
        if not fields:
            continue
        candidate = fields[0]
        if _instance_from_unit(candidate) is not None:
            units.add(candidate)
    if result["error"]:
        errors.append(_error_from(result, "list-units"))
    elif result["returncode"] not in (0, None) and not units:
        errors.append(_error_from(result, "list-units"))
    return sorted(units)


def observe_units(executor, units, errors):
    """unit -> {"active": bool, "state": str}; bounded and honest on failure."""
    observed = {}
    for unit in list(units)[:MAX_UNITS]:
        result = _run(executor, ["systemctl", "is-active", unit],
                      IS_ACTIVE_TIMEOUT)
        output = result["stdout"].strip().splitlines()
        state = output[0].strip().lower() if output else ""
        if result["error"]:
            observed[unit] = {"active": False, "state": "unknown"}
            errors.append(_error_from(result, "is-active " + unit))
            continue
        observed[unit] = {"active": state == "active",
                          "state": state or "inactive"}
    return observed


def compute_plan(desired, observed):
    """The pure action plan: (to start, to stop) from the two unit sets."""
    desired_set = {unit for unit in desired if isinstance(unit, str)}
    active_set = {unit for unit, info in observed.items()
                  if isinstance(info, dict) and info.get("active")}
    return {"start": sorted(desired_set - active_set),
            "stop": sorted(active_set - desired_set)}


# ---------------------------------------------------------------------------
# Reconcile
# ---------------------------------------------------------------------------
def _reconcile(state_dir, executor, dry_run, errors):
    desired = desired_units(state_dir)
    discovered = discover_units(executor, errors)
    candidates = sorted(set(desired) | set(discovered))
    if len(candidates) > MAX_UNITS:
        candidates = candidates[:MAX_UNITS]
        errors.append("candidate unit list truncated at " + str(MAX_UNITS))
    observed = observe_units(executor, candidates, errors)
    plan = compute_plan(desired, observed)
    started, stopped = [], []
    if dry_run:
        started = list(plan["start"])[:MAX_UNITS]
        stopped = list(plan["stop"])[:MAX_UNITS]
    else:
        for unit in plan["start"][:MAX_UNITS]:
            result = _run(executor, ["sudo", "-n", "systemctl", "start", unit],
                          ACTION_TIMEOUT)
            if result["returncode"] == 0:
                started.append(unit)
            else:
                errors.append(_error_from(result, "start " + unit))
        for unit in plan["stop"][:MAX_UNITS]:
            result = _run(executor, ["sudo", "-n", "systemctl", "stop", unit],
                          ACTION_TIMEOUT)
            if result["returncode"] == 0:
                stopped.append(unit)
            else:
                errors.append(_error_from(result, "stop " + unit))
    active_now = sorted(unit for unit, info in observed.items()
                        if isinstance(info, dict) and info.get("active"))
    return {"desired": desired, "active": active_now,
            "started": started, "stopped": stopped,
            "errors": errors[:MAX_ERRORS], "dry_run": bool(dry_run),
            "ok": not errors}


def reconcile(state_dir, *, runner=None, dry_run=False):
    """Converge systemd worker units to the company roster; never raises.

    Returns the bounded JSON summary {desired, active, started, stopped,
    errors, dry_run, ok}. runner is an injectable
    callable(argv, timeout) -> {returncode, stdout, stderr, error} so tests
    never touch real systemd."""
    executor = runner if callable(runner) else _subprocess_runner
    errors = []
    try:
        return _reconcile(state_dir, executor, bool(dry_run), errors)
    except Exception as exc:  # noqa: BLE001 - reconcile is a heartbeat, not fatal
        errors.append(_error_from({"error": type(exc).__name__ + ": "
                                            + _bounded(exc)}, "reconcile"))
        return {"desired": [], "active": [], "started": [], "stopped": [],
                "errors": errors[:MAX_ERRORS], "dry_run": bool(dry_run),
                "ok": False}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python scripts/company_reconcile.py",
        description="Start/stop helix-worker@<instance>.service units so the "
                    "supervised workers match the company roster.")
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--dry-run", action="store_true",
                        help="report the plan without starting or stopping units")
    parser.add_argument("--json", action="store_true",
                        help="print one compact single-line JSON summary")
    args = parser.parse_args(argv)
    summary = reconcile(Path(args.state), dry_run=args.dry_run)
    print(json.dumps(summary, indent=None if args.json else 2,
                     separators=(",", ":") if args.json else None,
                     sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
