"""The company: a bounded distributed hierarchy over raw harness instances.

When coordinating agents the default structure is a COMPANY - a boss
(HELIX by default) plus a small distributed hierarchy of workers. Each
member is a named RAW instance: a completely blank organism with its own
state directory, so a worker's learning is its own. The operator or an
agent can build the hierarchy, spawn workers, and assign bounded tasks
through the existing mailbox. FLAT mode (company_mode off) is the peers
structure: no boss contract is advertised to the autonomy driver.

Everything is bounded, audited and togglable:

* at most 3 tiers below the boss, fanout 1..4, and at most 8 members total;
* tasks are at most 500 characters, assignments are capped at 64 (newest kept);
* every mutation appends a policy-audit event; reads (status/tick) never
  write the hierarchy except when tick records observed progress;
* corrupt state files degrade to honest read-only reports; configure()
  is the explicit repair path and never deletes anything.

Precedence: the settings switch company_mode is consulted FIRST. When it
is off, the effective mode is flat regardless of what was persisted;
when it is on, the persisted mode (company or flat, set by set_mode) rules.
Nothing is deleted when the switch flips - the roster and assignments stay
on disk and become effective again when the switch returns.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

VERSION = 1
MAX_MEMBERS = 8
MIN_TIERS, MAX_TIERS = 1, 3
MIN_FANOUT, MAX_FANOUT = 1, 4
MAX_TASK = 500
MAX_ASSIGNMENTS = 64
MAX_ACTOR = 64
MAX_REPLY_CHARS = 200
MODES = ("company", "flat")
SCOPES = ("boss", "lead", "worker")

EVENT_MODE_CHANGED = "company_mode_changed"
EVENT_CONFIGURED = "company_configured"
EVENT_MEMBER_ADDED = "company_member_added"
EVENT_TASK_ASSIGNED = "company_task_assigned"
EVENT_ASSIGNMENT_COMPLETED = "company_assignment_completed"

_TRUTHY = {"1", "true", "on", "yes", "enabled"}
_FALSY = {"0", "false", "off", "no", "disabled", ""}


# ---------------------------------------------------------------------------
# Settings: the fixed lazy API is qwen_learning.settings.enabled/get. The
# import stays lazy (the module is built in parallel) and any ImportError
# falls back to the HELIX_<SWITCH> environment variable and then the default.
# ---------------------------------------------------------------------------
def _settings_module():
    """The registry module, or None when it is unavailable. A missing file is
    the normal fallback path; a half-written one (SyntaxError during an
    operator edit) must not break a company read either."""
    try:
        return importlib.import_module(".settings", __package__)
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


def _setting_enabled(name, default, state_dir=None):
    """A boolean switch: settings first (state-scoped override included),
    env/default when unavailable."""
    module = _settings_module()
    if module is not None:
        getter = getattr(module, "enabled", None)
        if callable(getter):
            try:
                return bool(getter(name, state_dir))
            except (AttributeError, KeyError, TypeError, ValueError, OSError):
                pass
    return _env_bool(name, default)


# ---------------------------------------------------------------------------
# State: state_dir/company.json, written atomically.
# ---------------------------------------------------------------------------
def _state_path(state_dir) -> Path:
    return Path(state_dir) / "company.json"


def _default_state() -> dict:
    now = round(time.time())
    return {"version": VERSION, "mode": "company", "boss": "helix",
            "members": [{"instance": "helix", "tier": 0, "parent": None,
                         "role": "boss", "created_at": now, "raw": False}],
            "assignments": [], "updated_at": now}


def _normalize_member(item) -> dict | None:
    if not isinstance(item, dict) or not isinstance(item.get("instance"), str):
        return None
    name = item["instance"].strip().lower()
    if not name:
        return None
    tier = item.get("tier")
    if type(tier) is not int or tier < 0:
        tier = 0
    parent = item.get("parent")
    if not isinstance(parent, str):
        parent = None
    role = item.get("role")
    if role not in SCOPES:
        role = "boss" if tier == 0 else "worker"
    created_at = item.get("created_at")
    if type(created_at) is not int:
        created_at = 0
    return {"instance": name, "tier": tier, "parent": parent, "role": role,
            "created_at": created_at, "raw": bool(item.get("raw"))}


def _normalize_assignment(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    required = ("id", "from", "to", "task")
    if any(not isinstance(item.get(key), str) or not item.get(key) for key in required):
        return None
    at = item.get("at")
    status = item.get("status")
    result = {"id": item["id"][:64], "from": item["from"][:64], "to": item["to"][:64],
              "task": item["task"][:MAX_TASK], "at": at if type(at) is int else 0,
              "status": status if status in ("assigned", "completed") else "assigned"}
    for key in ("message_id", "inbox", "reply", "created_by"):
        if isinstance(item.get(key), str):
            result[key] = item[key][:MAX_REPLY_CHARS if key == "reply" else 512]
    if type(item.get("completed_at")) is int:
        result["completed_at"] = item["completed_at"]
    return result


def _load_state(state_dir):
    """Return (state, corrupt). A missing file is an honest default company;
    a corrupt file returns (None, True) and never raises."""
    path = _state_path(state_dir)
    if not path.is_file():
        return _default_state(), False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None, True
    if not isinstance(payload, dict) or not isinstance(payload.get("members"), list):
        return None, True
    state = _default_state()
    if payload.get("mode") in MODES:
        state["mode"] = payload["mode"]
    boss = payload.get("boss")
    if isinstance(boss, str) and boss:
        state["boss"] = boss[:64]
    members = []
    for item in payload["members"][:MAX_MEMBERS]:
        member = _normalize_member(item)
        if member is not None:
            members.append(member)
    state["members"] = members
    assignments = []
    raw_assignments = payload.get("assignments")
    if isinstance(raw_assignments, list):
        for item in raw_assignments[-MAX_ASSIGNMENTS:]:
            assignment = _normalize_assignment(item)
            if assignment is not None:
                assignments.append(assignment)
    state["assignments"] = assignments
    if type(payload.get("updated_at")) is int:
        state["updated_at"] = payload["updated_at"]
    return state, False


def _save_state(state_dir, state) -> None:
    path = _state_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload["version"] = VERSION
    payload["updated_at"] = round(time.time())
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, default=str)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _audit(state_dir, event, detail) -> None:
    """Policy-audit events are mandatory for mutations but can never break
    one: append_audit() itself never raises and a missing module is skipped."""
    try:
        from .audit import append_audit
        append_audit(state_dir, event, detail)
    except (ImportError, OSError, ValueError, TypeError):
        pass


def _require_state(state_dir):
    state, corrupt = _load_state(state_dir)
    if corrupt or state is None:
        raise ValueError(
            f"company state at {_state_path(state_dir)} is corrupt; "
            "run configure to reset it honestly (nothing is deleted)")
    if not state["members"]:
        state["members"] = _default_state()["members"]
    return state


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _validate_actor(actor) -> str:
    if (not isinstance(actor, str) or not actor.strip()
            or len(actor) > MAX_ACTOR):
        raise ValueError(f"actor must be 1-{MAX_ACTOR} characters")
    return actor.strip()


def _validate_instance_name(value, label) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be an instance name")
    from . import instances
    return instances._validate_name(value)


def _member_names(state) -> set:
    return {member["instance"] for member in state["members"]}


def _inbox_dir(state_dir, instance_name) -> Path:
    """The state directory whose mailbox a member owns. The builtin boss
    (and any unregistered name) resolves to the company state directory."""
    from . import instances
    try:
        entry = instances.get_instance(instance_name,
                                       default_state_dir=str(Path(state_dir)))
        resolved = entry.get("state_dir")
        if isinstance(resolved, str) and resolved:
            return Path(resolved)
    except (ValueError, KeyError, TypeError, OSError):
        pass
    return Path(state_dir)


def _resolve_instance(state_dir, name):
    """(state_dir, builtin, exists) for one member name; never raises."""
    from . import instances
    if not isinstance(name, str):
        return str(state_dir), False, False
    try:
        entry = instances.get_instance(name, default_state_dir=str(Path(state_dir)))
    except (ValueError, KeyError, TypeError, OSError):
        return str(state_dir), name == instances.BUILTIN, False
    resolved = entry.get("state_dir") or state_dir
    return str(resolved), name == instances.BUILTIN, True


# ---------------------------------------------------------------------------
# Mode
# ---------------------------------------------------------------------------
def _mode_now(state_dir=None) -> str:
    if not _setting_enabled("company_mode", True, state_dir):
        return "flat"
    if state_dir is None:
        return "company"
    state, corrupt = _load_state(state_dir)
    if corrupt or state is None:
        return "company"
    return state.get("mode") if state.get("mode") in MODES else "company"


def mode(state_dir=None) -> str:
    """The effective coordination mode.

    Precedence: the company_mode settings switch wins. Off forces flat;
    on defers to the persisted mode (company by default)."""
    return _mode_now(state_dir)


def set_mode(state_dir, mode, actor="operator") -> dict:
    """Persist company|flat and audit the change."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    actor = _validate_actor(actor)
    setting_on = _setting_enabled("company_mode", True, state_dir)
    state, corrupt = _load_state(state_dir)
    if corrupt or state is None:
        state = _default_state()
    state["mode"] = mode
    _save_state(state_dir, state)
    effective = _mode_now(state_dir)
    _audit(state_dir, EVENT_MODE_CHANGED,
           {"mode": mode, "effective_mode": effective, "actor": actor,
            "settings_company_mode": setting_on,
            "note": ("settings company_mode is off, so the effective mode is flat"
                     if not setting_on and mode == "company" else None)})
    return {"mode": mode, "effective_mode": effective, "actor": actor}


# ---------------------------------------------------------------------------
# Configure: build the bounded plan (boss + leads + workers)
# ---------------------------------------------------------------------------
def configure(state_dir, *, boss="helix", tiers=2, fanout=2,
              actor="operator") -> dict:
    """Replace the roster with a bounded company plan.

    tiers = number of levels below the boss (1..3); fanout = children per
    member (1..4). The plan is truncated honestly after the eighth member."""
    boss = _validate_instance_name(boss, "boss")
    if type(tiers) is not int or not MIN_TIERS <= tiers <= MAX_TIERS:
        raise ValueError(f"tiers must be an integer from {MIN_TIERS} through {MAX_TIERS}")
    if type(fanout) is not int or not MIN_FANOUT <= fanout <= MAX_FANOUT:
        raise ValueError(f"fanout must be an integer from {MIN_FANOUT} through {MAX_FANOUT}")
    actor = _validate_actor(actor)
    from . import instances
    now = round(time.time())
    if boss == instances.BUILTIN:
        boss_raw = False
    else:
        try:
            boss_entry = instances.get_instance(boss)
        except (ValueError, KeyError):
            raise ValueError(
                f"boss instance {boss!r} is not registered; create it first") from None
        boss_raw = bool(boss_entry.get("raw"))
    prior_state, prior_corrupt = _load_state(state_dir)
    stored_mode = "company"
    cleared = 0
    if not prior_corrupt and prior_state is not None:
        if prior_state.get("mode") in MODES:
            stored_mode = prior_state["mode"]
        cleared = len(prior_state["assignments"])
    boss_member = {"instance": boss, "tier": 0, "parent": None, "role": "boss",
                   "created_at": now, "raw": boss_raw}
    members = [boss_member]
    created = []
    frontier = [boss]
    for tier in range(1, tiers + 1):
        if len(members) >= MAX_MEMBERS:
            break
        next_frontier = []
        for parent in frontier:
            if len(members) >= MAX_MEMBERS:
                break
            for _ in range(fanout):
                if len(members) >= MAX_MEMBERS:
                    break
                role = "worker" if tier == tiers else "lead"
                try:
                    entry = instances.create_instance(
                        None, parent=parent, tier=tier, raw=True, created_by=actor)
                except (ValueError, OSError) as exc:
                    raise ValueError(
                        "company configure could not create a raw worker instance: "
                        f"{exc}") from exc
                members.append({"instance": entry["name"], "tier": tier,
                                "parent": parent, "role": role,
                                "created_at": entry["created_at"], "raw": True})
                created.append(entry["name"])
                next_frontier.append(entry["name"])
        frontier = next_frontier
    ideal = sum(fanout ** tier for tier in range(1, tiers + 1))
    truncated = ideal > (MAX_MEMBERS - 1)
    state = {"version": VERSION, "mode": stored_mode, "boss": boss,
             "members": members, "assignments": []}
    _save_state(state_dir, state)
    effective = _mode_now(state_dir)
    _audit(state_dir, EVENT_CONFIGURED,
           {"boss": boss, "tiers": tiers, "fanout": fanout,
            "members": len(members), "created": created, "actor": actor,
            "truncated": truncated, "assignments_cleared": cleared,
            "effective_mode": effective})
    return {"version": VERSION, "mode": stored_mode, "effective_mode": effective,
            "boss": boss, "tiers": tiers, "fanout": fanout,
            "members": members, "created": created, "member_count": len(members),
            "truncated": truncated, "assignments_cleared": cleared}


# ---------------------------------------------------------------------------
# Spawn: add one named RAW worker instance to the hierarchy
# ---------------------------------------------------------------------------
def spawn_worker(state_dir, *, name=None, parent=None, tier=None,
                 actor="agent") -> dict:
    """Create a RAW named instance and append it to the company hierarchy."""
    actor = _validate_actor(actor)
    from . import instances
    state = _require_state(state_dir)
    names = _member_names(state)
    if parent is None:
        parent = state["boss"]
    if parent not in names:
        raise ValueError(f"parent {parent!r} is not a company member")
    parent_member = next(m for m in state["members"] if m["instance"] == parent)
    parent_tier = parent_member.get("tier", 0)
    if tier is None:
        if parent_tier >= MAX_TIERS:
            raise ValueError(f"no deeper tier available: the company is capped at {MAX_TIERS} tiers")
        tier = parent_tier + 1
    if type(tier) is not int or not 1 <= tier <= MAX_TIERS:
        raise ValueError(f"tier must be an integer from 1 through {MAX_TIERS}")
    if tier <= parent_tier:
        raise ValueError(f"tier {tier} must be deeper than the parent tier {parent_tier}")
    if len(state["members"]) >= MAX_MEMBERS:
        raise ValueError(f"the company is full: at most {MAX_MEMBERS} members")
    entry = instances.create_instance(name, parent=parent, tier=tier, raw=True,
                                      created_by=actor)
    member = {"instance": entry["name"], "tier": tier, "parent": parent,
              "role": "worker", "created_at": entry["created_at"], "raw": True}
    state["members"].append(member)
    _save_state(state_dir, state)
    _audit(state_dir, EVENT_MEMBER_ADDED,
           {"instance": entry["name"], "parent": parent, "tier": tier,
            "role": "worker", "actor": actor, "members": len(state["members"])})
    return {"instance": entry, "member": member}


# ---------------------------------------------------------------------------
# Assign: a bounded task delivered through the mailbox
# ---------------------------------------------------------------------------
def assign(state_dir, *, to, task, from_instance=None, actor="agent") -> dict:
    """Deliver a bounded task to a member's inbox as an assignment record."""
    actor = _validate_actor(actor)
    state = _require_state(state_dir)
    members = _member_names(state)
    to_name = _validate_instance_name(to, "to")
    if to_name not in members:
        raise ValueError(f"{to_name!r} is not a company member")
    if from_instance is None:
        from_name = state["boss"]
    else:
        from_name = _validate_instance_name(from_instance, "from_instance")
    if from_name not in members and from_name != state["boss"]:
        raise ValueError(f"{from_name!r} is not a company member")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    task = task.strip()
    if len(task) > MAX_TASK:
        raise ValueError(f"task must be at most {MAX_TASK} characters")
    inbox = _inbox_dir(state_dir, to_name)
    from . import mailbox
    sent = mailbox.send_message(inbox, to_name, "main", task,
                                from_instance=from_name, from_chat="main")
    envelope = sent.get("envelope") if isinstance(sent, dict) else None
    assignment = {"id": uuid.uuid4().hex[:16], "from": from_name, "to": to_name,
                  "task": task, "at": round(time.time()), "status": "assigned",
                  "message_id": (envelope or {}).get("id"),
                  "inbox": str(inbox), "created_by": actor}
    state["assignments"] = (state["assignments"] + [assignment])[-MAX_ASSIGNMENTS:]
    _save_state(state_dir, state)
    _audit(state_dir, EVENT_TASK_ASSIGNED,
           {"id": assignment["id"], "from": from_name, "to": to_name,
            "task": task[:MAX_REPLY_CHARS], "actor": actor})
    return dict(assignment)


# ---------------------------------------------------------------------------
# Tick: bounded best-effort progress from the mailboxes; never raises
# ---------------------------------------------------------------------------
def tick(state_dir) -> dict:
    """Observe delivery/read/reply progress from the mailboxes.

    Delivery evidence: the assignment's message id still exists in the
    target inbox. Completion evidence: a reply message addressed to the
    assigning member and tagged with the assignment id in brackets, e.g.
    "[<assignment-id>] done: ...". Status transitions are persisted and
    audited; any failure degrades to an honest summary and no exception."""
    summary = {"mode": "company", "members": 0, "assignments": 0,
               "completed": 0, "delivered": 0, "corrupt": False,
               "ok": True, "updated": 0}
    try:
        from . import mailbox
        summary["mode"] = _mode_now(state_dir)
        state, corrupt = _load_state(state_dir)
        if corrupt or state is None:
            summary["corrupt"] = True
            return summary
        assignments = state["assignments"]
        summary["members"] = len(state["members"])
        summary["assignments"] = len(assignments)
        delivery_cache = {}
        reply_cache = {}

        def inbox_messages(inbox, to_instance):
            key = (str(inbox), to_instance)
            if key not in delivery_cache:
                try:
                    delivery_cache[key] = mailbox.read_messages(
                        inbox, to_instance=to_instance, limit=20)
                except (ValueError, TypeError, OSError):
                    delivery_cache[key] = []
            return delivery_cache[key]

        def reply_texts(inbox, from_instance):
            key = (str(inbox), from_instance)
            if key not in reply_cache:
                try:
                    reply_cache[key] = [entry.get("text", "")
                                        for entry in mailbox.read_messages(
                                            inbox, to_instance=from_instance,
                                            limit=20)]
                except (ValueError, TypeError, OSError):
                    reply_cache[key] = []
            return reply_cache[key]

        candidate_dirs = [Path(state_dir)]
        for member in state["members"]:
            resolved = _inbox_dir(state_dir, member["instance"])
            if resolved not in candidate_dirs:
                candidate_dirs.append(resolved)
        now = round(time.time())
        delivered = 0
        updated = 0
        for assignment in assignments:
            if assignment.get("status") == "completed":
                delivered += 1
                continue
            message_id = assignment.get("message_id")
            inbox = assignment.get("inbox") or str(
                _inbox_dir(state_dir, assignment.get("to", "")))
            if message_id and any(
                    isinstance(item, dict) and item.get("id") == message_id
                    for item in inbox_messages(inbox, assignment.get("to"))):
                delivered += 1
            tag = "[" + assignment["id"] + "]"
            reply = None
            seen = set()
            for directory in candidate_dirs:
                if directory in seen:
                    continue
                seen.add(directory)
                for text in reply_texts(directory, assignment["from"]):
                    if tag in text:
                        reply = text
                        break
                if reply is not None:
                    break
            if reply is not None:
                assignment["status"] = "completed"
                assignment["completed_at"] = now
                assignment["reply"] = reply[:MAX_REPLY_CHARS]
                updated += 1
                _audit(state_dir, EVENT_ASSIGNMENT_COMPLETED,
                       {"id": assignment["id"], "to": assignment["to"],
                        "reply": reply[:MAX_REPLY_CHARS]})
        summary["completed"] = sum(1 for item in assignments
                                   if item.get("status") == "completed")
        summary["delivered"] = max(delivered, summary["completed"])
        summary["updated"] = updated
        if updated:
            _save_state(state_dir, state)
    except Exception:  # noqa: BLE001 - tick is a best-effort heartbeat and never raises
        summary["ok"] = False
    return summary


# ---------------------------------------------------------------------------
# Status: full JSON-safe read-only snapshot; corrupt state tolerated
# ---------------------------------------------------------------------------
def status(state_dir) -> dict:
    """Read-only company status: effective/stored mode, boss, members with
    their state dirs and raw markers, assignments, and hierarchy depth."""
    path = _state_path(state_dir)
    result = {"version": VERSION, "path": str(path), "corrupt": False,
              "configured": path.is_file(), "mode": _mode_now(state_dir),
              "stored_mode": None, "boss": "helix", "members": [],
              "assignments": [], "depth": 0, "member_count": 0,
              "assignment_count": 0, "settings_company_mode": None,
              "ok": True}
    try:
        result["settings_company_mode"] = _setting_enabled("company_mode", True,
                                                           state_dir)
        state, corrupt = _load_state(state_dir)
        if corrupt or state is None:
            result["corrupt"] = True
            state = _default_state()
        result["stored_mode"] = state.get("mode")
        result["boss"] = state.get("boss", "helix")
        members = []
        for member in state["members"]:
            item = dict(member)
            resolved, builtin, exists = _resolve_instance(state_dir,
                                                          item.get("instance"))
            item["state_dir"] = resolved
            item["builtin"] = builtin
            item["instance_exists"] = exists
            members.append(item)
        result["members"] = members
        result["assignments"] = [dict(item) for item in state["assignments"]]
        result["member_count"] = len(members)
        result["assignment_count"] = len(state["assignments"])
        result["depth"] = max([member.get("tier") or 0 for member in members],
                              default=0)
        result["mode"] = _mode_now(state_dir)
    except Exception:  # noqa: BLE001 - status is read-only and never raises
        result["ok"] = False
    return result


# ---------------------------------------------------------------------------
# CLI: operator surface for the persisted hierarchy
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qwen_learning.company",
        description="The bounded, audited, togglable company hierarchy")
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="read-only full status")
    sub.add_parser("tick", help="observe mailbox progress (best effort)")
    sub.add_parser("mode", help="print the effective mode")
    set_parser = sub.add_parser("set-mode", help="persist company|flat")
    set_parser.add_argument("mode", choices=list(MODES))
    set_parser.add_argument("--actor", default="operator")
    configure_parser = sub.add_parser("configure", help="build a bounded plan")
    configure_parser.add_argument("--boss", default="helix")
    configure_parser.add_argument("--tiers", type=int, default=2)
    configure_parser.add_argument("--fanout", type=int, default=2)
    configure_parser.add_argument("--actor", default="operator")
    spawn_parser = sub.add_parser("spawn", help="spawn a raw named worker")
    spawn_parser.add_argument("--name")
    spawn_parser.add_argument("--parent")
    spawn_parser.add_argument("--tier", type=int)
    spawn_parser.add_argument("--actor", default="agent")
    assign_parser = sub.add_parser("assign", help="assign a bounded task")
    assign_parser.add_argument("--to", required=True)
    assign_parser.add_argument("--task", required=True)
    assign_parser.add_argument("--from", dest="from_instance")
    assign_parser.add_argument("--actor", default="agent")
    args = parser.parse_args(argv)
    state = Path(args.state)
    if args.command == "status":
        outcome = status(state)
    elif args.command == "tick":
        outcome = tick(state)
    elif args.command == "mode":
        outcome = {"mode": mode(state)}
    elif args.command == "set-mode":
        outcome = set_mode(state, args.mode, args.actor)
    elif args.command == "configure":
        outcome = configure(state, boss=args.boss, tiers=args.tiers,
                            fanout=args.fanout, actor=args.actor)
    elif args.command == "spawn":
        outcome = spawn_worker(state, name=args.name, parent=args.parent,
                               tier=args.tier, actor=args.actor)
    else:
        outcome = assign(state, to=args.to, task=args.task,
                         from_instance=args.from_instance, actor=args.actor)
    print(json.dumps(outcome, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
