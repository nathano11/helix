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
import contextlib
import importlib
import json
import threading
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
MAX_WORK_SUMMARY = 1000
MAX_CLAIM_BATCH = MAX_ASSIGNMENTS
MODES = ("company", "flat")
SCOPES = ("boss", "lead", "worker", "peer")
PRIORITIES = ("low", "normal", "high", "urgent")
ASSIGNMENT_STATUSES = ("open", "assigned", "claimed", "in_review", "blocked", "completed", "cancelled")
OPEN_ASSIGNEE = "__open__"
# The deployment handle for one worker member; scripts/company_reconcile.py
# turns desired_worker_units() into systemctl start/stop calls. The instance
# placeholder is %i in deploy/helix-worker@.service.
WORKER_UNIT_TEMPLATE = "helix-worker@{instance}.service"

EVENT_MODE_CHANGED = "company_mode_changed"
EVENT_CONFIGURED = "company_configured"
EVENT_FLAT_CONFIGURED = "company_flat_configured"
EVENT_MEMBER_ADDED = "company_member_added"
EVENT_MEMBER_UPDATED = "company_member_updated"
EVENT_MEMBER_REMOVED = "company_member_removed"
EVENT_TASK_ASSIGNED = "company_task_assigned"
EVENT_ASSIGNMENT_CLAIMED = "company_assignment_claimed"
EVENT_ASSIGNMENT_RELEASED = "company_assignment_released"
EVENT_ASSIGNMENT_COMPLETED = "company_assignment_completed"
EVENT_ASSIGNMENT_HANDED_OFF = "company_assignment_handed_off"
EVENT_ASSIGNMENT_ESCALATED = "company_assignment_escalated"
EVENT_ASSIGNMENT_CANCELLED = "company_assignment_cancelled"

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
    normalized = {"instance": name, "tier": tier, "parent": parent, "role": role,
                  "created_at": created_at, "raw": bool(item.get("raw"))}
    if isinstance(item.get("specialty"), str) and item["specialty"].strip():
        normalized["specialty"] = item["specialty"].strip()[:120]
    if isinstance(item.get("persona"), str) and item["persona"].strip():
        normalized["persona"] = item["persona"].strip()[:600]
    if isinstance(item.get("model"), str) and item["model"].strip():
        normalized["model"] = item["model"].strip()[:128]
    return normalized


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
              "status": (status if status in ASSIGNMENT_STATUSES else "assigned")}
    for key in ("message_id", "inbox", "reply", "created_by", "parent_task_id",
                "escalation", "cancel_reason"):
        if isinstance(item.get(key), str):
            result[key] = item[key][:MAX_REPLY_CHARS if key in ("reply", "escalation", "cancel_reason") else 512]
    priority = item.get("priority")
    if isinstance(priority, str) and priority in PRIORITIES:
        result["priority"] = priority
    depends = item.get("depends_on")
    if isinstance(depends, list):
        clean_deps = [str(d)[:64] for d in depends[:16] if isinstance(d, str) and d.strip()]
        if clean_deps:
            result["depends_on"] = clean_deps
    for key in ("claimed_at", "completed_at"):
        if type(item.get(key)) is int:
            result[key] = item[key]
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


_COMPANY_THREAD_LOCK = threading.RLock()


@contextlib.contextmanager
def _company_lock(state_dir):
    """Cross-process + intra-process advisory lock serializing company.json RMW."""
    lock_path = Path(state_dir) / "company.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _COMPANY_THREAD_LOCK:
        fh = lock_path.open("a+b")
        locked = False
        try:
            try:
                import fcntl  # type: ignore[import-not-found]
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except ImportError:
                try:
                    import msvcrt
                    fh.seek(0)
                    for _ in range(50):
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                            locked = True
                            break
                        except OSError:
                            time.sleep(0.02)
                except Exception:
                    pass
            yield
        finally:
            if locked:
                try:
                    import fcntl  # type: ignore[import-not-found]
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except ImportError:
                    try:
                        import msvcrt
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
            fh.close()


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
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01 * (attempt + 1))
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
                 role=None, specialty=None, persona=None, model=None,
                 actor="agent") -> dict:
    """Create a RAW named instance and append it to the company/flat team."""
    actor = _validate_actor(actor)
    if role is not None and role not in ("worker", "lead", "peer"):
        raise ValueError("role must be 'worker', 'lead', or 'peer'")
    from . import instances
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        names = _member_names(state)
        is_flat = state.get("mode") == "flat" or role == "peer"
        if parent is None:
            parent = None if (is_flat and role == "peer") else state["boss"]
        if parent is not None and parent not in names:
            raise ValueError(f"parent {parent!r} is not a company member")
        if parent is not None:
            parent_member = next(m for m in state["members"] if m["instance"] == parent)
            parent_tier = parent_member.get("tier", 0)
        else:
            parent_tier = 0
        if tier is None:
            if parent_tier >= MAX_TIERS:
                raise ValueError(f"no deeper tier available: the company is capped at {MAX_TIERS} tiers")
            tier = 1 if parent is None else parent_tier + 1
        if type(tier) is not int or not 1 <= tier <= MAX_TIERS:
            raise ValueError(f"tier must be an integer from 1 through {MAX_TIERS}")
        if parent is not None and tier <= parent_tier:
            raise ValueError(f"tier {tier} must be deeper than the parent tier {parent_tier}")
        if len(state["members"]) >= MAX_MEMBERS:
            raise ValueError(f"the company is full: at most {MAX_MEMBERS} members")
        chosen_role = role or ("peer" if state.get("mode") == "flat" else "worker")
        entry = instances.create_instance(name, parent=parent, tier=tier, raw=True,
                                          created_by=actor)
        member = {"instance": entry["name"], "tier": tier, "parent": parent,
                  "role": chosen_role, "created_at": entry["created_at"], "raw": True}
        if isinstance(specialty, str) and specialty.strip():
            member["specialty"] = specialty.strip()[:120]
        if isinstance(persona, str) and persona.strip():
            member["persona"] = persona.strip()[:600]
        if isinstance(model, str) and model.strip():
            member["model"] = model.strip()[:128]
        state["members"].append(member)
        _save_state(state_dir, state)
    _audit(state_dir, EVENT_MEMBER_ADDED,
           {"instance": entry["name"], "parent": parent, "tier": tier,
            "role": chosen_role, "actor": actor, "members": len(state["members"])})
    return {"instance": entry, "member": member}


def configure_flat(state_dir, *, members=None, count=3, actor="operator") -> dict:
    """Configure a flat peer coordination team (equal peers, no boss mandate).

    `members` may be an optional list of peer spec dicts ({name, specialty,
    persona, model}) or strings; otherwise `count` (1..MAX_MEMBERS-1) raw peers
    are auto-named alongside the builtin `helix` peer."""
    actor = _validate_actor(actor)
    from . import instances
    now = round(time.time())
    if members is not None:
        if not isinstance(members, (list, tuple)) or not 1 <= len(members) <= MAX_MEMBERS - 1:
            raise ValueError(f"members must be a list of 1..{MAX_MEMBERS - 1} peer specs")
        specs = list(members)
    else:
        if type(count) is not int or not 1 <= count <= MAX_MEMBERS - 1:
            raise ValueError(f"count must be an integer from 1 through {MAX_MEMBERS - 1}")
        specs = [{} for _ in range(count)]
    prior_state, prior_corrupt = _load_state(state_dir)
    cleared = len(prior_state["assignments"]) if (not prior_corrupt and prior_state) else 0
    roster = [{"instance": instances.BUILTIN, "tier": 0, "parent": None,
               "role": "peer", "created_at": now, "raw": False}]
    created = []
    for spec in specs:
        if isinstance(spec, str):
            spec = {"name": spec}
        if not isinstance(spec, dict):
            raise ValueError("each peer spec must be a name string or object")
        req_name = spec.get("name")
        try:
            entry = instances.create_instance(req_name, parent=None, tier=1,
                                              raw=True, created_by=actor)
        except (ValueError, OSError) as exc:
            raise ValueError(f"flat configure could not create peer instance: {exc}") from exc
        member = {"instance": entry["name"], "tier": 1, "parent": None,
                  "role": "peer", "created_at": entry["created_at"], "raw": True}
        if isinstance(spec.get("specialty"), str) and spec["specialty"].strip():
            member["specialty"] = spec["specialty"].strip()[:120]
        if isinstance(spec.get("persona"), str) and spec["persona"].strip():
            member["persona"] = spec["persona"].strip()[:600]
        if isinstance(spec.get("model"), str) and spec["model"].strip():
            member["model"] = spec["model"].strip()[:128]
        roster.append(member)
        created.append(entry["name"])
    state = {"version": VERSION, "mode": "flat", "boss": instances.BUILTIN,
             "members": roster, "assignments": []}
    with _company_lock(state_dir):
        _save_state(state_dir, state)
    effective = _mode_now(state_dir)
    _audit(state_dir, EVENT_FLAT_CONFIGURED,
           {"members": len(roster), "created": created, "actor": actor,
            "assignments_cleared": cleared, "effective_mode": effective})
    return {"version": VERSION, "mode": "flat", "effective_mode": effective,
            "members": roster, "created": created, "member_count": len(roster),
            "assignments_cleared": cleared}


def _would_create_cycle(members: list[dict], node: str, new_parent: str | None) -> bool:
    if new_parent is None:
        return False
    if new_parent == node:
        return True
    parent_map = {m["instance"]: m.get("parent") for m in members}
    cursor = new_parent
    seen: set[str] = {node}
    while cursor is not None:
        if cursor in seen:
            return True
        seen.add(cursor)
        cursor = parent_map.get(cursor)
    return False


def update_member(state_dir, instance, *, role=None, parent=None,
                  tier=None, specialty=None, persona=None, model=None,
                  reparent=False, actor="operator") -> dict:
    """Update a roster member's role, reporting line, specialty, persona, or model."""
    actor = _validate_actor(actor)
    name = _validate_instance_name(instance, "instance")
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        member = next((m for m in state["members"] if m["instance"] == name), None)
        if member is None:
            raise ValueError(f"{name!r} is not a company member")
        if role is not None:
            if role not in SCOPES:
                raise ValueError(f"role must be one of {SCOPES}")
            if member["instance"] == state["boss"] and role != "boss" and state.get("mode") == "company":
                raise ValueError("cannot demote the active company boss while in company mode")
            member["role"] = role
        if reparent or parent is not None:
            new_parent = None if parent in (None, "") else _validate_instance_name(parent, "parent")
            if new_parent is not None and new_parent not in _member_names(state):
                raise ValueError(f"parent {new_parent!r} is not a company member")
            if _would_create_cycle(state["members"], name, new_parent):
                raise ValueError(f"reparenting {name!r} under {new_parent!r} would create a cycle")
            member["parent"] = new_parent
            if new_parent is not None and tier is None:
                p_member = next(m for m in state["members"] if m["instance"] == new_parent)
                new_tier = int(p_member.get("tier", 0)) + 1
                if new_tier > MAX_TIERS:
                    raise ValueError(f"tier {new_tier} exceeds maximum hierarchy depth {MAX_TIERS}")
                member["tier"] = new_tier
        if tier is not None:
            if type(tier) is not int or not 0 <= tier <= MAX_TIERS:
                raise ValueError(f"tier must be an integer from 0 through {MAX_TIERS}")
            member["tier"] = tier
        if specialty is not None:
            if str(specialty).strip():
                member["specialty"] = str(specialty).strip()[:120]
            else:
                member.pop("specialty", None)
        if persona is not None:
            if str(persona).strip():
                member["persona"] = str(persona).strip()[:600]
            else:
                member.pop("persona", None)
        if model is not None:
            if str(model).strip():
                member["model"] = str(model).strip()[:128]
            else:
                member.pop("model", None)
        _save_state(state_dir, state)
        updated = dict(member)
    _audit(state_dir, EVENT_MEMBER_UPDATED,
           {"instance": name, "role": updated.get("role"),
            "parent": updated.get("parent"), "tier": updated.get("tier"),
            "actor": actor})
    return updated


def remove_member(state_dir, instance, *, reassign_children=True, actor="operator") -> dict:
    """Remove a non-boss member from the roster (never deletes instance state files)."""
    actor = _validate_actor(actor)
    name = _validate_instance_name(instance, "instance")
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        member = next((m for m in state["members"] if m["instance"] == name), None)
        if member is None:
            raise ValueError(f"{name!r} is not a company member")
        if name == state["boss"]:
            raise ValueError("cannot remove the boss member; reconfigure instead")
        fallback_parent = member.get("parent") or state["boss"]
        reassigned = []
        for other in state["members"]:
            if other["instance"] == name:
                continue
            if other.get("parent") == name:
                if reassign_children:
                    other["parent"] = fallback_parent
                    other["tier"] = max(1, int(other.get("tier", 1)) - 1)
                    reassigned.append(other["instance"])
                else:
                    other["parent"] = None
        state["members"] = [m for m in state["members"] if m["instance"] != name]
        _save_state(state_dir, state)
    _audit(state_dir, EVENT_MEMBER_REMOVED,
           {"instance": name, "reassigned_children": reassigned, "actor": actor})
    return {"removed": name, "reassigned_children": reassigned,
            "state_files_untouched": True}


def org_tree(state_dir) -> dict:
    """Read-only hierarchy tree (company mode) or peer mesh (flat mode)."""
    snap = status(state_dir)
    members = snap.get("members") or []
    by_name = {m["instance"]: {**m, "children": []} for m in members}
    roots = []
    for node in by_name.values():
        parent = node.get("parent")
        if parent and parent in by_name and parent != node["instance"]:
            by_name[parent]["children"].append(node)
        else:
            roots.append(node)
    return {"ok": snap.get("ok", True), "mode": snap.get("mode", "company"),
            "boss": snap.get("boss", "helix"), "member_count": len(members),
            "roots": roots,
            "peers": [m["instance"] for m in members]}


# ---------------------------------------------------------------------------
# Assign: a bounded task delivered through the mailbox
# ---------------------------------------------------------------------------
def assign(state_dir, *, to, task, from_instance=None, actor="agent") -> dict:
    """Deliver a bounded task to a member's inbox as an assignment record."""
    actor = _validate_actor(actor)
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    task = task.strip()
    if len(task) > MAX_TASK:
        raise ValueError(f"task must be at most {MAX_TASK} characters")
    to_name = _validate_instance_name(to, "to")
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        members = _member_names(state)
        if to_name not in members:
            raise ValueError(f"{to_name!r} is not a company member")
        if from_instance is None:
            from_name = state["boss"]
        else:
            from_name = _validate_instance_name(from_instance, "from_instance")
        if from_name not in members and from_name != state["boss"]:
            raise ValueError(f"{from_name!r} is not a company member")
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
# Workers: claim bounded work, prove it with a tagged reply, report health
#
# A company worker is a real process (deploy/helix-worker@.service) that reads
# its own inbox, claims ONE assignment per cycle, does bounded model work with
# the harness control tools, and replies through the mailbox with the
# assignment id in brackets. tick() then records the completion from that
# evidence; complete_assignment() refuses to write "completed" without it, so
# a worker can never claim work it did not report.
# ---------------------------------------------------------------------------
def _find_assignment(state, assignment_id):
    for item in state["assignments"]:
        if item.get("id") == assignment_id:
            return item
    return None


def _assignment_inbox(state_dir, assignment) -> str:
    """The inbox holding an assignment's message; a missing or stale recorded
    path degrades to the target member's resolved inbox."""
    inbox = assignment.get("inbox")
    if isinstance(inbox, str) and inbox:
        return inbox
    return str(_inbox_dir(state_dir, assignment.get("to", "")))


def _validate_assignment_id(value) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 64:
        raise ValueError("assignment_id must be 1-64 characters")
    return value.strip()


def claim_work(state_dir, instance, *, limit=1) -> list:
    """Claim up to limit pending assignments for one member, oldest first.

    Only assignments in status "assigned" targeting this member are
    candidates. Each claimed assignment is stamped "claimed" + claimed_at, its
    message id is marked read in the target inbox when that inbox exists (a
    missing inbox is tolerated: the claim is still recorded honestly), and one
    audit event covers the batch. Returns the claimed assignment dicts; corrupt
    state refuses with ValueError instead of guessing."""
    from . import mailbox
    instance = _validate_instance_name(instance, "instance")
    if type(limit) is not int or not 1 <= limit <= MAX_CLAIM_BATCH:
        raise ValueError(f"limit must be an integer from 1 through {MAX_CLAIM_BATCH}")
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        if instance not in _member_names(state):
            raise ValueError(f"{instance!r} is not a company member")
        now = round(time.time())
        claimed = []
        for assignment in state["assignments"]:
            if len(claimed) >= limit:
                break
            if assignment.get("status") != "assigned" or assignment.get("to") != instance:
                continue
            assignment["status"] = "claimed"
            assignment["claimed_at"] = now
            claimed.append(dict(assignment))
        if not claimed:
            return []
        _save_state(state_dir, state)
    marked = 0
    for item in claimed:
        message_id = item.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            continue
        try:
            marked += int(mailbox.mark_read(
                _assignment_inbox(state_dir, item), [message_id]))
        except (OSError, TypeError, ValueError):
            continue  # a missing/locked inbox never blocks the claim
    _audit(state_dir, EVENT_ASSIGNMENT_CLAIMED,
           {"instance": instance, "count": len(claimed),
            "ids": [item["id"] for item in claimed], "marked_read": marked})
    return claimed


def complete_assignment(state_dir, assignment_id, instance, *, summary,
                        actor="worker") -> dict:
    """Mark one assignment completed, but only with real mailbox evidence.

    Required evidence: a message addressed to the assigning member whose text
    contains "[<assignment-id>]" (the same rule tick() observes). The reply is
    stored bounded, the transition audited, and the stored assignment returned.
    Raises ValueError for a corrupt state, an unknown/misrouted/already-finished
    assignment, or missing evidence - never a fabricated completion."""
    from . import mailbox
    assignment_id = _validate_assignment_id(assignment_id)
    instance = _validate_instance_name(instance, "instance")
    actor = _validate_actor(actor)
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("summary must be a non-empty string")
    summary = summary.strip()
    if len(summary) > MAX_WORK_SUMMARY:
        raise ValueError(f"summary must be at most {MAX_WORK_SUMMARY} characters")
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        assignment = _find_assignment(state, assignment_id)
        if assignment is None:
            raise ValueError(f"no assignment {assignment_id!r}")
        if assignment.get("to") != instance:
            raise ValueError(f"assignment {assignment_id!r} belongs to "
                             f"{assignment.get('to')!r}, not {instance!r}")
        status = assignment.get("status")
        if status not in ("assigned", "claimed"):
            raise ValueError(f"assignment {assignment_id!r} is {status!r}; only "
                             "assigned or claimed assignments can be completed")
        tag = "[" + assignment_id + "]"
        assigner = assignment.get("from", "")
        inbox = str(_inbox_dir(state_dir, assigner))
        reply_text = None
        reply_id = None
        reply_at = None
        try:
            for entry in mailbox.read_messages(inbox, to_instance=assigner, limit=100):
                text = entry.get("text")
                if isinstance(text, str) and tag in text:
                    reply_text = text
                    reply_id = entry.get("id")
                    reply_at = entry.get("at")
                    break
        except (OSError, TypeError, ValueError):
            reply_text = None
        if reply_text is None:
            raise ValueError(
                f"no mailbox evidence for assignment {assignment_id!r}: send a "
                f"message to {assigner!r} whose text contains {tag!r} first")
        now = round(time.time())
        assignment["status"] = "completed"
        assignment["completed_at"] = now
        assignment["reply"] = reply_text[:MAX_REPLY_CHARS]
        _save_state(state_dir, state)
    _audit(state_dir, EVENT_ASSIGNMENT_COMPLETED,
           {"id": assignment_id, "from": assigner, "to": instance,
            "reply": reply_text[:MAX_REPLY_CHARS], "actor": actor,
            "evidence": reply_id, "source": "complete_assignment"})
    result = dict(assignment)
    result["summary"] = summary
    result["evidence_message_id"] = reply_id if isinstance(reply_id, str) else None
    result["evidence_at"] = reply_at if type(reply_at) is int else None
    result["actor"] = actor
    return result


def release_claim(state_dir, assignment_id, instance, *, actor="worker") -> dict:
    """Return a claimed assignment to the retryable "assigned" status.

    The path for an honest failure: a worker whose model was unavailable (or
    which stopped mid-work) releases its claim so the next cycle can retry the
    same task. Only a claim owned by this instance can be released, and the
    release is audited."""
    assignment_id = _validate_assignment_id(assignment_id)
    instance = _validate_instance_name(instance, "instance")
    actor = _validate_actor(actor)
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        assignment = _find_assignment(state, assignment_id)
        if assignment is None:
            raise ValueError(f"no assignment {assignment_id!r}")
        if assignment.get("to") != instance:
            raise ValueError(f"assignment {assignment_id!r} belongs to "
                             f"{assignment.get('to')!r}, not {instance!r}")
        if assignment.get("status") != "claimed":
            raise ValueError(f"assignment {assignment_id!r} is "
                             f"{assignment.get('status')!r}; only claimed assignments "
                             "can be released")
        assignment["status"] = "assigned"
        assignment.pop("claimed_at", None)
        _save_state(state_dir, state)
    _audit(state_dir, EVENT_ASSIGNMENT_RELEASED,
           {"id": assignment_id, "instance": instance, "actor": actor})
    return dict(assignment)


def _dependencies_met(state, assignment) -> bool:
    deps = assignment.get("depends_on")
    if not isinstance(deps, list) or not deps:
        return True
    done_ids = {item.get("id") for item in state["assignments"]
                if item.get("status") == "completed"}
    return all(dep in done_ids for dep in deps)


def post_open_task(state_dir, *, task, from_instance=None, priority="normal",
                   parent_task_id=None, depends_on=None, actor="agent") -> dict:
    """Post an unassigned open task to the shared board (for flat peers or any eligible worker to claim)."""
    actor = _validate_actor(actor)
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    task = task.strip()
    if len(task) > MAX_TASK:
        raise ValueError(f"task must be at most {MAX_TASK} characters")
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {PRIORITIES}")
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        members = _member_names(state)
        if from_instance is None:
            from_name = state["boss"]
        else:
            from_name = _validate_instance_name(from_instance, "from_instance")
        if from_name not in members and from_name != state["boss"]:
            raise ValueError(f"{from_name!r} is not a company member")
        assignment = {
            "id": uuid.uuid4().hex[:16], "from": from_name, "to": OPEN_ASSIGNEE,
            "task": task, "at": round(time.time()), "status": "open",
            "priority": priority, "created_by": actor,
        }
        if isinstance(parent_task_id, str) and parent_task_id.strip():
            assignment["parent_task_id"] = parent_task_id.strip()[:64]
        if isinstance(depends_on, (list, tuple)):
            clean_deps = [str(d).strip()[:64] for d in depends_on[:16] if isinstance(d, str) and d.strip()]
            if clean_deps:
                assignment["depends_on"] = clean_deps
        state["assignments"] = (state["assignments"] + [assignment])[-MAX_ASSIGNMENTS:]
        _save_state(state_dir, state)
    _audit(state_dir, EVENT_TASK_ASSIGNED,
           {"id": assignment["id"], "from": from_name, "to": OPEN_ASSIGNEE,
            "task": task[:MAX_REPLY_CHARS], "priority": priority, "actor": actor})
    return dict(assignment)


def claim_open_task(state_dir, instance, *, assignment_id=None) -> dict | None:
    """Atomically claim one open task (respecting depends_on) from the shared board."""
    instance = _validate_instance_name(instance, "instance")
    aid = _validate_assignment_id(assignment_id) if assignment_id is not None else None
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        if instance not in _member_names(state):
            raise ValueError(f"{instance!r} is not a company member")
        priority_rank = {"urgent": 0, "high": 1, "normal": 2, "low": 3}
        candidates = [
            item for item in state["assignments"]
            if item.get("status") == "open"
            and (aid is None or item.get("id") == aid)
            and _dependencies_met(state, item)
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda item: (priority_rank.get(item.get("priority", "normal"), 2),
                                          item.get("at", 0)))
        chosen = candidates[0]
        chosen["to"] = instance
        chosen["status"] = "claimed"
        chosen["claimed_at"] = round(time.time())
        chosen["inbox"] = str(_inbox_dir(state_dir, instance))
        _save_state(state_dir, state)
        claimed = dict(chosen)
    _audit(state_dir, EVENT_ASSIGNMENT_CLAIMED,
           {"instance": instance, "count": 1, "ids": [claimed["id"]], "open_board": True})
    return claimed


def handoff_assignment(state_dir, assignment_id, from_instance, to_instance, *,
                       note="", actor="worker") -> dict:
    """Transfer an assigned/claimed/blocked task to another team member and notify via mailbox."""
    assignment_id = _validate_assignment_id(assignment_id)
    from_name = _validate_instance_name(from_instance, "from_instance")
    to_name = _validate_instance_name(to_instance, "to_instance")
    actor = _validate_actor(actor)
    clean_note = str(note or "").strip()[:MAX_REPLY_CHARS]
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        members = _member_names(state)
        if to_name not in members:
            raise ValueError(f"{to_name!r} is not a company member")
        assignment = _find_assignment(state, assignment_id)
        if assignment is None:
            raise ValueError(f"no assignment {assignment_id!r}")
        if assignment.get("to") != from_name and actor != "operator":
            raise ValueError(f"assignment {assignment_id!r} belongs to {assignment.get('to')!r}, not {from_name!r}")
        if assignment.get("status") in ("completed", "cancelled"):
            raise ValueError(f"assignment {assignment_id!r} is already {assignment.get('status')!r}")
        inbox = _inbox_dir(state_dir, to_name)
        from . import mailbox
        msg_text = f"[{assignment_id}] handoff from {from_name}: {assignment['task']}"
        if clean_note:
            msg_text += f" | note: {clean_note}"
        sent = mailbox.send_message(inbox, to_name, "main", msg_text[:mailbox.MAX_TEXT],
                                    from_instance=from_name, from_chat="main", kind="handoff")
        envelope = sent.get("envelope") if isinstance(sent, dict) else None
        assignment["to"] = to_name
        assignment["status"] = "assigned"
        assignment.pop("claimed_at", None)
        assignment["inbox"] = str(inbox)
        if envelope and envelope.get("id"):
            assignment["message_id"] = envelope["id"]
        _save_state(state_dir, state)
        updated = dict(assignment)
    _audit(state_dir, EVENT_ASSIGNMENT_HANDED_OFF,
           {"id": assignment_id, "from": from_name, "to": to_name, "note": clean_note, "actor": actor})
    return updated


def escalate_assignment(state_dir, assignment_id, instance, *, reason, actor="worker") -> dict:
    """Escalate a blocked task to the member's parent (hierarchy) or assigner/boss (flat)."""
    assignment_id = _validate_assignment_id(assignment_id)
    name = _validate_instance_name(instance, "instance")
    actor = _validate_actor(actor)
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("escalation reason must be a non-empty string")
    clean_reason = reason.strip()[:MAX_REPLY_CHARS]
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        assignment = _find_assignment(state, assignment_id)
        if assignment is None:
            raise ValueError(f"no assignment {assignment_id!r}")
        if assignment.get("to") != name:
            raise ValueError(f"assignment {assignment_id!r} belongs to {assignment.get('to')!r}, not {name!r}")
        if assignment.get("status") in ("completed", "cancelled"):
            raise ValueError(f"assignment {assignment_id!r} is already {assignment.get('status')!r}")
        member = next((m for m in state["members"] if m["instance"] == name), None)
        target = (member.get("parent") if member else None) or assignment.get("from") or state["boss"]
        inbox = _inbox_dir(state_dir, target)
        from . import mailbox
        msg_text = f"[{assignment_id}] escalation from {name}: {clean_reason}"
        mailbox.send_message(inbox, target, "main", msg_text[:mailbox.MAX_TEXT],
                             from_instance=name, from_chat="main", kind="escalation")
        assignment["status"] = "blocked"
        assignment["escalation"] = clean_reason
        _save_state(state_dir, state)
        updated = dict(assignment)
    _audit(state_dir, EVENT_ASSIGNMENT_ESCALATED,
           {"id": assignment_id, "from": name, "escalated_to": target,
            "reason": clean_reason, "actor": actor})
    updated["escalated_to"] = target
    return updated


def cancel_assignment(state_dir, assignment_id, *, reason="", actor="operator") -> dict:
    """Cancel an unfinished assignment and audit the cancellation."""
    assignment_id = _validate_assignment_id(assignment_id)
    actor = _validate_actor(actor)
    clean_reason = str(reason or "").strip()[:MAX_REPLY_CHARS]
    with _company_lock(state_dir):
        state = _require_state(state_dir)
        assignment = _find_assignment(state, assignment_id)
        if assignment is None:
            raise ValueError(f"no assignment {assignment_id!r}")
        if assignment.get("status") in ("completed", "cancelled"):
            raise ValueError(f"assignment {assignment_id!r} is already {assignment.get('status')!r}")
        assignment["status"] = "cancelled"
        if clean_reason:
            assignment["cancel_reason"] = clean_reason
        _save_state(state_dir, state)
        updated = dict(assignment)
    _audit(state_dir, EVENT_ASSIGNMENT_CANCELLED,
           {"id": assignment_id, "reason": clean_reason, "actor": actor})
    return updated


def worker_unit(instance) -> str:
    """The systemd template unit name for one worker instance (pure)."""
    return WORKER_UNIT_TEMPLATE.format(instance=instance)


def _safe_worker_unit(instance):
    """worker_unit() only for a mailbox-valid instance name, else None.

    Keeps read-only reports from echoing a hostile roster name as a unit."""
    from . import mailbox
    if isinstance(instance, str) and mailbox.NAME_RE.match(instance):
        return worker_unit(instance)
    return None


def _assignment_counts(assignments, name) -> dict:
    counts = {"assigned": 0, "claimed": 0, "completed": 0, "other": 0}
    for assignment in assignments:
        if assignment.get("to") != name:
            continue
        status = assignment.get("status")
        counts[status if status in ("assigned", "claimed", "completed") else "other"] += 1
    return counts


def _worker_snapshot(state_dir, member, assignments) -> dict:
    """One bounded, JSON-safe view of a roster member and its work queue."""
    name = member.get("instance")
    resolved, builtin, exists = _resolve_instance(state_dir, name)
    counts = _assignment_counts(assignments, name)
    pending = []
    for assignment in assignments:
        if len(pending) >= 8:
            break
        if assignment.get("to") != name:
            continue
        if assignment.get("status") not in ("assigned", "claimed"):
            continue
        pending.append({"id": assignment.get("id"),
                        "from": assignment.get("from"),
                        "status": assignment.get("status"),
                        "task": str(assignment.get("task", ""))[:200],
                        "at": assignment.get("at") if type(assignment.get("at")) is int else 0,
                        "claimed_at": (assignment.get("claimed_at")
                                       if type(assignment.get("claimed_at")) is int else None)})
    return {"instance": name,
            "tier": member.get("tier", 0),
            "parent": member.get("parent"),
            "role": member.get("role"),
            "raw": bool(member.get("raw")),
            "builtin": bool(builtin),
            "instance_exists": bool(exists),
            "state_dir": resolved,
            "unit": (_safe_worker_unit(name)
                     if member.get("role") == "worker" else None),
            "assignments": counts,
            "pending": counts["assigned"] + counts["claimed"],
            "pending_assignments": pending}


def worker_status(state_dir, instance=None) -> dict:
    """Read-only, JSON-safe worker view; corrupt state degrades honestly.

    With instance given: that member's snapshot (member=False when the name is
    not a company member, never an exception). Without: every worker-role
    member. Never writes and never raises."""
    result = {"ok": True, "corrupt": False, "mode": "company",
              "instance": instance if isinstance(instance, str) and instance else None,
              "member": None, "workers": [], "worker_count": 0,
              "assignments": {"assigned": 0, "claimed": 0, "completed": 0,
                              "other": 0}}
    try:
        result["mode"] = _mode_now(state_dir)
        state, corrupt = _load_state(state_dir)
        if corrupt or state is None:
            result["corrupt"] = True
            return result
        members = state["members"]
        assignments = state["assignments"]
        wanted = result["instance"]
        if wanted:
            member = next((item for item in members
                           if item.get("instance") == wanted), None)
            if member is None:
                result["member"] = False
                return result
            snapshot = _worker_snapshot(state_dir, member, assignments)
            result["member"] = True
            result["workers"] = [snapshot]
            result["worker_count"] = 1
            result["assignments"] = dict(snapshot["assignments"])
            return result
        workers = [_worker_snapshot(state_dir, member, assignments)
                   for member in members if member.get("role") == "worker"]
        result["workers"] = workers
        result["worker_count"] = len(workers)
        for snapshot in workers:
            for key in result["assignments"]:
                result["assignments"][key] += snapshot["assignments"].get(key, 0)
    except Exception:  # noqa: BLE001 - a read-only view never raises
        result["ok"] = False
    return result


def worker_members(state_dir) -> list:
    """The worker-role members with resolved state dirs (read-only, tolerant).

    This is the pure input the reconcile step turns into systemd desired
    units; a corrupt or missing state file is an honest empty list."""
    members = []
    try:
        state, corrupt = _load_state(state_dir)
        if corrupt or state is None:
            return []
        for member in state["members"]:
            if member.get("role") != "worker":
                continue
            resolved, builtin, exists = _resolve_instance(state_dir,
                                                          member.get("instance"))
            members.append({"instance": member.get("instance"),
                            "tier": member.get("tier", 0),
                            "parent": member.get("parent"),
                            "role": "worker",
                            "raw": bool(member.get("raw")),
                            "builtin": bool(builtin),
                            "instance_exists": bool(exists),
                            "state_dir": resolved})
    except Exception:  # noqa: BLE001 - a read-only view never raises
        return []
    return members


def desired_worker_units(state_dir) -> list:
    """Sorted, deduplicated helix-worker@<name>.service units for the roster.

    Only roster names that are valid mailbox identifiers
    (^[a-z0-9_-]{1,32}$) become units, so a hostile state file cannot inject a
    systemd unit or a shell metacharacter. Pure read: never writes."""
    from . import mailbox
    units = set()
    for member in worker_members(state_dir):
        name = member.get("instance")
        if isinstance(name, str) and mailbox.NAME_RE.match(name):
            units.add(worker_unit(name))
    return sorted(units)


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
