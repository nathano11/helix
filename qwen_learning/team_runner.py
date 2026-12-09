"""In-process multi-session team orchestrator & reactive agent runner.

Runs multiple HELIX agent sessions concurrently (or step-by-step) inside the
local process — working on Windows, macOS, and Linux with zero systemd dependency.
Supports:
  * Flat peer coordination (equal peers discussing, self-claiming open tasks,
    peer-reviewing, and voting on consensus proposals);
  * Hierarchical coordination (boss decomposes -> leads/workers execute &
    escalate -> boss synthesizes);
  * Hybrid squads (hierarchical ownership + open cross-squad channels);
  * Reactive event-driven background mode (wakes local LLM sessions instantly
    when mentioned, DMed, or assigned a task by a human, peer, or external IDE
    agent over MCP/HTTP).

All loops are strictly bounded with turn caps, tool-round caps, wall-time caps,
and ping-pong circuit breakers. Unavailable models degrade honestly.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import queue
import threading
import time
from pathlib import Path

from . import team

MAX_TOOL_ROUNDS = 8
DEFAULT_TOOL_ROUNDS = 4
MAX_TOOL_CALLS_PER_ROUND = 4
MAX_MISSION_ROUNDS = 12
MAX_TOTAL_TURNS = 48
MAX_CONCURRENT_SESSIONS = 6
MAX_PROMPT_CHARS = 10000
MAX_REPLY_CHARS = 3600
MAX_ERROR_CHARS = 300
PING_PONG_LIMIT = 6  # max consecutive agent-to-agent messages without task progress
MAX_RECEIPT_RESETS = 16  # hard upper bound on verified-receipt ping-pong resets per campaign/daemon


def _bounded_error(exc: BaseException) -> str:
    text = str(exc).strip()
    return (f"{type(exc).__name__}: {text}" if text else type(exc).__name__)[:MAX_ERROR_CHARS]


def _default_client_factory(state_dir, model_override: str | None = None):
    """Build a LocalClient honoring the settings registry and optional per-session model."""
    from .client import LocalClient
    from .worker import client_config
    cfg = client_config(state_dir)
    model = model_override or cfg["model"]
    return LocalClient(base_url=cfg["base_url"], model=model)


def _response_message(response):
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    msg = choices[0].get("message")
    return msg if isinstance(msg, dict) else None


def _clean_reply(text) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text.replace("<", "(").replace(">", ")").strip()
    return cleaned[:MAX_REPLY_CHARS]


# ---------------------------------------------------------------------------
# KV-cache-optimal prompt builder:
#   * messages[0] (system) + sorted tool schemas form a 100% byte-identical
#     shared prefix across ALL agent sessions and ALL turns (zero per-agent
#     names, zero volatile statuses/locks/tasks/timestamps).
#   * Per-session identity, persona, reporting lines, volatile locks/tasks,
#     unread messages, and turn instructions live in the trailing user suffix.
# ---------------------------------------------------------------------------
SHARED_TEAM_SYSTEM_PREFIX = (
    "You are an agent session collaborating on a HELIX multi-agent team.\n\n"
    "Coordination modes:\n"
    "- FLAT (peer mesh): All teammates are equal peers. Communicate freely in #channels or DMs "
    "via harness_team_send (use @name or @all), claim open tasks via harness_team_task, claim "
    "file/resource locks via harness_team_resource before editing shared items, submit peer reviews, "
    "and vote on consensus proposals via harness_team_vote.\n"
    "- HIERARCHY (boss -> leads -> workers): Boss decomposes goals into bounded subtasks and "
    "delegates via harness_team_task(op='delegate', to=...). Leads break down work for their "
    "direct reports, synthesize verified replies, and escalate blockers upward. Workers execute "
    "assigned tasks, claim resource locks before modifying shared files, escalate blockers via "
    "harness_team_task(op='escalate'), and reply with concise verified outcomes.\n"
    "- HYBRID: Own your reporting chain for delegation and escalation while collaborating openly "
    "across squads in shared #channels (#general, #architecture, #review).\n\n"
    "Honesty & conciseness: Never fabricate tool results, measurements, or verifications. "
    "Keep messages crisp, concrete, and actionable. If you delegate subtasks to teammates, "
    "state what you delegated and wait for their replies rather than inventing their work. "
    "Your per-session identity (name, role, specialty, persona, reporting chain), live locks, "
    "board tasks, unread messages, and current assignment are supplied in the trailing turn "
    "context of the user message below."
)


def kv_prefix_fingerprint(system_prompt: str, schemas: list[dict] | None = None) -> dict:
    """Deterministic SHA-256 fingerprint & byte length of the KV-cached prompt prefix."""
    sys_bytes = str(system_prompt or "").encode("utf-8")
    tools_bytes = (
        json.dumps(schemas, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        if schemas else b""
    )
    digest = hashlib.sha256(sys_bytes + b"\x00" + tools_bytes).hexdigest()[:16]
    return {
        "sha256": digest,
        "system_bytes": len(sys_bytes),
        "tools_bytes": len(tools_bytes),
        "total_bytes": len(sys_bytes) + len(tools_bytes),
    }


def build_shared_system_prompt(snap: dict | None = None) -> str:
    """Byte-identical shared system prompt across every session and turn.

    Contains ONLY the immutable multi-agent contract plus the sorted static team
    charter (topology, boss, peer-chat policy, and static member name/role/parent/
    specialty). Zero per-session identity, zero volatile statuses, zero timestamps,
    zero locks, and zero tasks ever enter this prefix.
    """
    parts = [SHARED_TEAM_SYSTEM_PREFIX]
    if isinstance(snap, dict):
        topology = str(snap.get("topology") or "flat")
        boss = str(snap.get("boss") or "helix")
        peer_policy = "enabled" if snap.get("allow_peer_chat", True) else "strict_chain"
        sessions = sorted(
            (s for s in (snap.get("sessions") or []) if isinstance(s, dict) and s.get("name")),
            key=lambda item: str(item["name"]),
        )
        charter = [
            "Team charter (shared static prefix):",
            f"- Topology: {topology} | Boss: @{boss} | Peer chat: {peer_policy}",
        ]
        if sessions:
            charter.append("- Roster:")
            for s in sessions[:12]:
                parent = s.get("parent") or "none"
                spec = (s.get("specialty") or "general").strip()[:80]
                charter.append(f"  - @{s['name']} (role={s.get('role') or 'peer'}, parent={parent}, specialty={spec})")
        parts.append("\n".join(charter))
    return "\n\n".join(parts)[:MAX_PROMPT_CHARS]


def build_session_prompt(snap: dict, session: dict, *,
                         unread: list[dict] | None = None,
                         active_task: dict | None = None) -> str:
    """Return the KV-cache-shared system prompt (delegates to build_shared_system_prompt).

    Dynamic per-session identity and volatile turn state live in the trailing user
    suffix (`build_session_identity_suffix` / `build_turn_user_prompt`) so all
    concurrent teammates hit the exact same KV-cache prefix on llama-server.
    """
    return build_shared_system_prompt(snap)


def build_session_identity_suffix(snap: dict, session: dict) -> str:
    """Trailing per-session identity & role-specific block appended to the user turn."""
    name = session["name"]
    role = session.get("role", "peer")
    topology = snap.get("topology", "flat")
    boss = snap.get("boss", "helix")
    parent = session.get("parent")
    specialty = session.get("specialty") or "generalist"
    persona = session.get("persona") or ""
    sessions = snap.get("sessions") or []
    direct_reports = sorted(s["name"] for s in sessions if s.get("parent") == name)
    peers = sorted(s["name"] for s in sessions if s["name"] != name and s.get("status") != "stopped")

    lines = [
        "=== Session Identity ===",
        f"You are agent session '{name}' on a HELIX multi-agent team.",
        f"Role: {role} | Specialty: {specialty} | Topology: {topology}.",
    ]
    if persona:
        lines.append(f"Persona: {persona}")
    if topology == "hierarchy":
        peer_note = ("Peer chat is enabled for quick questions."
                     if snap.get("allow_peer_chat", True)
                     else "Strict chain of command: DM only your parent or direct reports.")
        if role == "boss":
            lines.append(f"Boss directives: Direct reports={direct_reports or ['none']}. {peer_note}")
        elif role == "lead":
            lines.append(f"Lead directives: Report to '{parent or boss}'; direct reports={direct_reports or ['none']}. {peer_note}")
        else:
            lines.append(f"Worker directives: Report to '{parent or boss}' (boss: '{boss}'). {peer_note}")
    elif topology == "hybrid":
        lines.append(f"Hybrid chain: parent='{parent or 'none'}', direct reports={direct_reports or ['none']}.")
    if peers:
        lines.append("Available teammates to @mention: " + ", ".join("@" + p for p in peers))
    lines.append(
        f"Respond as @{name}. Use harness_team_* tools when delegating, claiming tasks/locks, "
        "voting, or messaging specific teammates, then provide a concise final response."
    )
    return "\n".join(lines)


def build_turn_user_prompt(session_name: str, *, unread: list[dict],
                           active_task: dict | None, recent_channel: list[dict],
                           mission_hint: str | None = None,
                           snap: dict | None = None,
                           session: dict | None = None) -> str:
    """Order turn context from most-shared -> volatile -> trailing session identity suffix."""
    parts = []
    if mission_hint:
        parts.append(f"Current team focus: {mission_hint[:600]}")
    if isinstance(snap, dict):
        resources = snap.get("resources") or []
        if resources:
            locks = ", ".join(f"{r['resource']} (owner=@{r['owner']})" for r in resources[:12])
            parts.append(f"Active resource locks (DO NOT overwrite others' locks): {locks}")
        open_tasks = [
            t for t in (snap.get("tasks") or [])
            if t.get("status") in ("open", "assigned", "claimed", "in_review", "blocked")
        ]
        if open_tasks:
            t_lines = [
                f"- [{t['id']}] ({t['status']}, assignee={t.get('assignee') or 'OPEN'}, prio={t.get('priority')}): {t['title']}"
                for t in open_tasks[:10]
            ]
            parts.append("Active board tasks:\n" + "\n".join(t_lines))
    if recent_channel and not unread:
        c_lines = [
            f"[{m['id']}] @{m['from']} -> #{m.get('channel') or 'general'}: {m['text'][:300]}"
            for m in recent_channel[-6:]
        ]
        parts.append("Recent team channel context:\n" + "\n".join(c_lines))
    if active_task is not None:
        parts.append(
            f"Your active task [{active_task['id']}] ({active_task['status']}, priority={active_task.get('priority')}): "
            f"{active_task['title']}\n"
            + (f"Details: {active_task.get('description')}\n" if active_task.get("description") else "")
            + f"Created by: @{active_task.get('created_by') or 'operator'}"
        )
    if unread:
        m_lines = []
        for m in unread[-12:]:
            dest = f"#{m['channel']}" if m.get("channel") and not m.get("to") else f"@{m.get('to') or 'all'}"
            m_lines.append(f"[{m['id']}] @{m['from']} -> {dest} ({m.get('kind', 'message')}): {m['text'][:500]}")
        parts.append("New messages / @mentions for you:\n" + "\n".join(m_lines))
    if isinstance(snap, dict) and isinstance(session, dict):
        parts.append(build_session_identity_suffix(snap, session))
    else:
        parts.append(
            f"Respond as @{session_name}. Use harness_team_* tools when delegating, claiming tasks/locks, "
            "voting, or messaging specific teammates, then provide a concise final response."
        )
    return "\n\n".join(parts)[:MAX_PROMPT_CHARS]


# ---------------------------------------------------------------------------
# Tool execution helper scoped to one session
# ---------------------------------------------------------------------------
def _session_tool_schemas(state_dir) -> list[dict]:
    from .harness_tools import harness_tools_schema
    try:
        schemas = harness_tools_schema(state_dir=str(state_dir))
    except Exception:  # noqa: BLE001
        return []
    # Exclude recursive team_run inside an inner session turn and sort deterministically
    # by function name so every session sends the exact same tool-schema byte prefix.
    filtered = [
        entry for entry in schemas
        if isinstance(entry, dict)
        and isinstance(entry.get("function"), dict)
        and entry["function"].get("name") != "harness_team_run"
    ]
    return sorted(filtered, key=lambda entry: str(entry["function"].get("name") or ""))


def _execute_session_tool(call: dict, *, team_state_dir, session_state_dir,
                          session_name: str, memory=None):
    if not isinstance(call, dict) or call.get("type", "function") != "function":
        return None
    fn = call.get("function")
    if not isinstance(fn, dict):
        return None
    name = fn.get("name")
    if not isinstance(name, str) or not (name.startswith("harness_") or name.startswith("ext_")):
        return None
    if name == "harness_team_run":
        return name, {}, {"error": "recursive harness_team_run is blocked inside a session turn"}
    raw_args = fn.get("arguments")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (
            dict(raw_args) if isinstance(raw_args, dict) else {}
        )
    except (TypeError, ValueError):
        args = {}
    if not isinstance(args, dict):
        args = {}
    # Team & company tools operate on the shared team_state_dir; personal memory/state tools
    # operate on this session's isolated instance_state_dir when provisioned!
    is_shared_tool = name.startswith(("harness_team_", "harness_company_", "harness_instance_"))
    target_dir = str(team_state_dir if is_shared_tool else session_state_dir)
    try:
        from .harness_tools import execute_harness_tool
        result = execute_harness_tool(
            name, args, state_dir=target_dir, memory=memory, workflow=None,
            actor_session=session_name,
        )
    except Exception as exc:  # noqa: BLE001
        result = {"error": _bounded_error(exc)}
    if not isinstance(result, dict):
        result = {"value": str(result)[:400]}
    return name, args, result


# ---------------------------------------------------------------------------
# Single session turn
# ---------------------------------------------------------------------------
def run_session_turn(state_dir, session_name: str, *, client=None, client_factory=None,
                     max_tool_rounds: int = DEFAULT_TOOL_ROUNDS,
                     claim_open: bool = True, auto_complete: bool = True,
                     mission_hint: str | None = None,
                     force_prompt: str | None = None,
                     stop_event: threading.Event | None = None) -> dict:
    """Run one bounded collaborative turn for `session_name`."""
    sname = team._validate_name(session_name, "session_name")
    snap = team.status(state_dir)
    sess = next((s for s in snap["sessions"] if s["name"] == sname), None)
    if sess is None:
        return {"ok": False, "session": sname, "status": "unknown_session",
                "error": f"unknown session {sname!r}"}
    if sess.get("status") in ("paused", "stopped"):
        return {"ok": True, "session": sname, "status": "skipped_" + sess["status"],
                "acted": False}
    if sess.get("client_kind") == "external_ide":
        return {"ok": True, "session": sname, "status": "external_ide_waiting",
                "acted": False}

    unread = team.unread_for_session(state_dir, sname)
    active_task = next(
        (t for t in snap["tasks"] if t.get("assignee") == sname and t.get("status") == "claimed"),
        None,
    )
    auto_claimed = False
    if active_task is None:
        # Claim directly assigned unblocked tasks first; in flat/hybrid mode also pick up open board tasks
        direct_ready = [
            t for t in snap["tasks"]
            if t.get("status") == "assigned" and t.get("assignee") == sname and t.get("dependencies_met", True)
        ]
        if direct_ready:
            claimed = team.claim_task(state_dir, sname, task_id=direct_ready[0]["id"])
            if claimed:
                active_task = claimed["task"]
                auto_claimed = True
        elif claim_open and (snap["topology"] in ("flat", "hybrid") or sess.get("role") in ("worker", "peer")):
            open_ready = [
                t for t in snap["tasks"]
                if t.get("status") == "open" and t.get("dependencies_met", True)
            ]
            if open_ready:
                claimed = team.claim_task(state_dir, sname, task_id=open_ready[0]["id"])
                if claimed:
                    active_task = claimed["task"]
                    auto_claimed = True

    if not unread and active_task is None and not force_prompt:
        return {"ok": True, "session": sname, "status": "idle", "acted": False}

    if unread:
        team.mark_messages_read(state_dir, sname, [m["id"] for m in unread])

    team.set_session_status(state_dir, sname, "working",
                            current_task_id=active_task["id"] if active_task else None)
    snap = team.status(state_dir)
    sess = next((s for s in snap["sessions"] if s["name"] == sname), sess)
    session_state_dir = sess.get("instance_state_dir") or str(Path(state_dir))
    Path(session_state_dir).mkdir(parents=True, exist_ok=True)

    system_prompt = build_shared_system_prompt(snap)
    if force_prompt:
        user_prompt = (
            str(force_prompt) + "\n\n" + build_session_identity_suffix(snap, sess)
        )[:MAX_PROMPT_CHARS]
    else:
        recent_channel = team.read_feed(state_dir, channel=team.DEFAULT_CHANNEL, limit=8)
        user_prompt = build_turn_user_prompt(
            sname, unread=unread, active_task=active_task,
            recent_channel=recent_channel, mission_hint=mission_hint,
            snap=snap, session=sess,
        )

    if client is None:
        factory = client_factory or _default_client_factory
        try:
            client = factory(state_dir, sess.get("model"))
        except Exception as exc:  # noqa: BLE001
            team.set_session_status(state_dir, sname, "idle", clear_task=auto_claimed)
            return {"ok": False, "session": sname, "status": "unavailable",
                    "acted": False, "error": _bounded_error(exc)}

    schemas = _session_tool_schemas(state_dir)
    prefix_info = kv_prefix_fingerprint(system_prompt, schemas)
    prefix_info["id_slot"] = 0
    cache_hit_ratio = None
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    rounds_limit = max(1, min(int(max_tool_rounds), MAX_TOOL_ROUNDS))
    tools_called: list[str] = []
    posted_in_turn = False
    task_mutated_in_turn = False
    delegated_in_turn = False
    answer = ""

    try:
        for _ in range(rounds_limit):
            if stop_event is not None and stop_event.is_set():
                team.set_session_status(state_dir, sname, "idle")
                return {"ok": False, "session": sname, "status": "interrupted",
                        "acted": False, "tools": tools_called, "kv_prefix": prefix_info}
            try:
                response = client.chat(
                    messages, tools=(schemas or None),
                    tool_choice=("auto" if schemas else None),
                    max_tokens=1024, cache_prompt=True,
                    extra={"id_slot": 0},
                )
            except Exception as exc:  # noqa: BLE001
                team.set_session_status(state_dir, sname, "idle")
                return {"ok": False, "session": sname, "status": "unavailable",
                        "acted": False, "tools": tools_called,
                        "kv_prefix": prefix_info, "error": _bounded_error(exc)}

            timings = response.get("timings") if isinstance(response, dict) else None
            if isinstance(timings, dict):
                c_n = timings.get("cache_n")
                p_n = timings.get("prompt_n")
                if isinstance(c_n, (int, float)) and isinstance(p_n, (int, float)) and (c_n + p_n) > 0:
                    cache_hit_ratio = round(float(c_n) / float(c_n + p_n), 4)

            msg = _response_message(response)
            if msg is None:
                break
            calls = msg.get("tool_calls") or []
            if not isinstance(calls, list) or not calls:
                answer = _clean_reply(msg.get("content"))
                break
            assistant = {"role": "assistant", "content": msg.get("content") if isinstance(msg.get("content"), str) else ""}
            executed_calls = []
            tool_msgs = []
            for call in calls[:MAX_TOOL_CALLS_PER_ROUND]:
                executed = _execute_session_tool(
                    call, team_state_dir=state_dir, session_state_dir=session_state_dir,
                    session_name=sname,
                )
                if executed is None:
                    continue
                tname, targs, tres = executed
                executed_calls.append(call)
                tools_called.append(tname)
                if tname == "harness_team_send" and "error" not in tres:
                    posted_in_turn = True
                if tname == "harness_team_task" and "error" not in tres:
                    op = str(targs.get("op", ""))
                    if op in ("complete", "escalate", "handoff", "review", "cancel"):
                        task_mutated_in_turn = True
                    if op in ("delegate", "create"):
                        delegated_in_turn = True
                tool_msgs.append({
                    "role": "tool",
                    "tool_call_id": str(call.get("id", ""))[:64],
                    "content": json.dumps(tres, default=str)[:6000],
                })
            if executed_calls:
                assistant["tool_calls"] = executed_calls
                messages.append(assistant)
                messages.extend(tool_msgs)
            else:
                messages.append(assistant)
                break

        if not answer:
            try:
                final_resp = client.chat(
                    messages + [{"role": "user", "content": "Give your concise response now without tool calls."}],
                    max_tokens=1024, cache_prompt=True,
                    extra={"id_slot": 0},
                )
                fmsg = _response_message(final_resp)
                if fmsg:
                    answer = _clean_reply(fmsg.get("content"))
            except Exception:  # noqa: BLE001
                pass
    finally:
        team.set_session_status(
            state_dir, sname, "idle",
            clear_task=False, increment_turns=True,
        )

    # Auto-complete or auto-reply if the session answered naturally without explicit tool calls
    # Never auto-complete a parent task while its delegated subtasks are still unfinished!
    pending_children = False
    if active_task is not None:
        current_tasks = team.list_tasks(state_dir, parent_task_id=active_task["id"])
        pending_children = any(t.get("status") not in ("completed", "cancelled") for t in current_tasks)
    if auto_complete and active_task is not None and not task_mutated_in_turn and not delegated_in_turn and not pending_children and answer:
        try:
            team.complete_task(
                state_dir, active_task["id"], from_session=sname,
                summary=answer[:team.MAX_DESC], verified=False,
            )
            posted_in_turn = True
            task_mutated_in_turn = True
        except ValueError:
            pass

    if answer and not posted_in_turn:
        reply_to_id = unread[-1]["id"] if unread else None
        reply_channel = team.DEFAULT_CHANNEL
        reply_target = None
        if unread:
            last_in = unread[-1]
            if last_in.get("to") == sname and last_in.get("from") not in (team.SYSTEM_SENDER, sname):
                reply_target = last_in["from"]
                reply_channel = None
            elif last_in.get("channel"):
                reply_channel = last_in["channel"]
        elif active_task and active_task.get("created_by") not in (None, team.SYSTEM_SENDER, sname):
            reply_target = active_task["created_by"]
            reply_channel = None
        try:
            team.post_message(
                state_dir, from_session=sname, text=answer,
                to_session=reply_target, channel=reply_channel,
                reply_to=reply_to_id,
                task_id=active_task["id"] if active_task else None,
            )
            posted_in_turn = True
        except ValueError:
            # Fallback to default channel if strict DM routing disallowed direct reply
            try:
                team.post_message(
                    state_dir, from_session=sname, text=answer,
                    channel=team.DEFAULT_CHANNEL,
                    task_id=active_task["id"] if active_task else None,
                )
                posted_in_turn = True
            except ValueError:
                pass

    team.record_session_turn(
        state_dir, sname, prompt=user_prompt, reply=answer,
        tools=tools_called, task_id=active_task["id"] if active_task else None,
    )
    if cache_hit_ratio is not None:
        prefix_info["cache_hit_ratio"] = cache_hit_ratio
    return {
        "ok": True,
        "session": sname,
        "status": "completed",
        "acted": True,
        "reply": answer,
        "tools": tools_called,
        "task_id": active_task["id"] if active_task else None,
        "delegated": delegated_in_turn,
        "posted": posted_in_turn,
        "kv_prefix": prefix_info,
    }


# ---------------------------------------------------------------------------
# Multi-Session Team Orchestrator (Step, End-to-End Mission, Reactive Daemon)
# ---------------------------------------------------------------------------
class TeamOrchestrator:
    """Coordinates multiple agent sessions in flat, hierarchical, or hybrid topologies."""

    def __init__(self, state_dir, *, client_factory=None, max_workers: int = 4,
                 max_tool_rounds: int = DEFAULT_TOOL_ROUNDS):
        self.state_dir = Path(state_dir)
        self.client_factory = client_factory or _default_client_factory
        self.max_workers = max(1, min(int(max_workers), MAX_CONCURRENT_SESSIONS))
        self.max_tool_rounds = max(1, min(int(max_tool_rounds), MAX_TOOL_ROUNDS))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._running = False
        self._cycles = 0
        self._last_step_at: int | None = None
        self._last_error: str | None = None
        self._consecutive_chatter = 0
        self._receipt_resets = 0
        self._verified_receipts_seen = 0

    def _eligible_sessions(self, snap: dict, *, only: list[str] | None = None) -> list[str]:
        allowed = set(only) if only else None
        open_ready = any(
            t.get("status") == "open" and t.get("dependencies_met", True)
            for t in snap["tasks"]
        )
        tasks = snap["tasks"]
        parents_waiting = {
            t.get("parent_task_id")
            for t in tasks
            if t.get("parent_task_id") and t.get("status") not in ("completed", "cancelled")
        }
        eligible = []
        for s in snap["sessions"]:
            name = s["name"]
            if allowed is not None and name not in allowed:
                continue
            if s.get("status") not in ("idle", "waiting"):
                continue
            if s.get("client_kind") == "external_ide":
                continue
            has_unread = int(s.get("unread", 0)) > 0
            has_task = any(
                t.get("assignee") == name and t.get("status") in ("assigned", "claimed")
                and t.get("dependencies_met", True)
                and t.get("id") not in parents_waiting
                for t in tasks
            )
            wants_open = open_ready and (snap["topology"] in ("flat", "hybrid") or s.get("role") in ("worker", "peer"))
            if has_unread or has_task or wants_open:
                eligible.append(name)
        return eligible

    def step_once(self, *, only: list[str] | None = None, parallel: bool = True,
                  mission_hint: str | None = None) -> dict:
        """Run one bounded collaborative step across all sessions with pending mail or tasks."""
        snap = team.status(self.state_dir)
        ready = self._eligible_sessions(snap, only=only)[:self.max_workers]
        if not ready:
            return {"ok": True, "acted": 0, "sessions": [], "turns": [], "topology": snap["topology"]}
        turns = []
        if parallel and len(ready) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(ready), self.max_workers)) as pool:
                futs = {
                    pool.submit(
                        run_session_turn, self.state_dir, sname,
                        client_factory=self.client_factory,
                        max_tool_rounds=self.max_tool_rounds,
                        mission_hint=mission_hint,
                        stop_event=self._stop_event,
                    ): sname
                    for sname in ready
                }
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        turns.append(fut.result())
                    except Exception as exc:  # noqa: BLE001
                        turns.append({"ok": False, "session": futs[fut], "status": "error",
                                      "acted": False, "error": _bounded_error(exc)})
        else:
            for sname in ready:
                turns.append(run_session_turn(
                    self.state_dir, sname,
                    client_factory=self.client_factory,
                    max_tool_rounds=self.max_tool_rounds,
                    mission_hint=mission_hint,
                    stop_event=self._stop_event,
                ))
        acted = sum(1 for t in turns if t.get("acted"))
        self._cycles += 1
        self._last_step_at = round(time.time())
        return {"ok": all(t.get("ok", False) for t in turns), "acted": acted,
                "sessions": ready, "turns": turns, "topology": snap["topology"]}

    def run_mission(self, goal: str, *, mode: str | None = None,
                    max_rounds: int = 4, max_total_turns: int = 16,
                    parallel: bool = True, wall_seconds: float = 180.0,
                    max_receipt_resets: int = 4) -> dict:
        """Execute an end-to-end bounded multi-agent team mission in flat, hierarchy, or hybrid mode."""
        clean_goal = team._validate_text(goal, "goal", team.MAX_DESC)
        if mode is not None:
            team.set_topology(self.state_dir, mode, actor="orchestrator")
        snap = team.status(self.state_dir)
        topology = snap["topology"]
        boss = snap["boss"]
        rounds_cap = max(1, min(int(max_rounds), MAX_MISSION_ROUNDS))
        turns_cap = max(1, min(int(max_total_turns), MAX_TOTAL_TURNS))
        resets_cap = max(0, min(int(max_receipt_resets), MAX_RECEIPT_RESETS))
        started = time.monotonic()
        start_seq = snap["seq"]
        start_episodes = len(team.read_episodes(self.state_dir, limit=team.MAX_EPISODES))

        # Kick off mission according to topology
        if topology == "flat":
            created = team.create_task(
                self.state_dir, title=clean_goal[:team.MAX_TITLE],
                description=clean_goal, created_by="operator",
                assignee=None, priority="high", channel=team.DEFAULT_CHANNEL,
            )
            root_task_id = created["task"]["id"]
            team.post_message(
                self.state_dir, from_session="operator", channel=team.DEFAULT_CHANNEL,
                text=f"New team mission [{root_task_id}] @all: {clean_goal}",
                kind="broadcast", task_id=root_task_id,
            )
        else:
            created = team.create_task(
                self.state_dir, title=clean_goal[:team.MAX_TITLE],
                description=clean_goal, created_by="operator",
                assignee=boss, priority="high", channel=team.DEFAULT_CHANNEL,
            )
            root_task_id = created["task"]["id"]

        all_turns: list[dict] = []
        rounds_run = 0
        stopped_reason = "completed"
        chatter_rounds = 0
        receipt_resets = 0
        verified_receipts_gained = 0

        for round_idx in range(rounds_cap):
            if self._stop_event.is_set():
                stopped_reason = "stopped"
                break
            if time.monotonic() - started > wall_seconds:
                stopped_reason = "wall_timeout"
                break
            if len(all_turns) >= turns_cap:
                stopped_reason = "max_total_turns"
                break
            before_tasks = team.list_tasks(self.state_dir)
            before_completed = sum(1 for t in before_tasks if t["status"] == "completed")
            before_verified = sum(1 for t in before_tasks if team.is_genuine_verified_receipt(t.get("receipt")))
            # Round 0 in hierarchy mode runs Boss first so it decomposes cleanly before workers wake
            only = [boss] if (round_idx == 0 and topology != "flat") else None
            step = self.step_once(only=only, parallel=parallel, mission_hint=clean_goal)
            rounds_run += 1
            if not step["turns"]:
                stopped_reason = "quiescent"
                break
            all_turns.extend(step["turns"])
            if any(t.get("status") == "unavailable" for t in step["turns"]) and not step["acted"]:
                stopped_reason = "model_unavailable"
                break
            after_tasks = team.list_tasks(self.state_dir)
            after_completed = sum(1 for t in after_tasks if t["status"] == "completed")
            after_verified = sum(1 for t in after_tasks if team.is_genuine_verified_receipt(t.get("receipt")))
            new_verified = max(0, after_verified - before_verified)
            subtasks = [t for t in after_tasks if t.get("parent_task_id") == root_task_id]
            root_task = next((t for t in after_tasks if t["id"] == root_task_id), None)
            if new_verified > 0:
                verified_receipts_gained += new_verified
                if receipt_resets < resets_cap:
                    chatter_rounds = 0
                    receipt_resets += 1
                else:
                    chatter_rounds += 1
            elif after_completed == before_completed and not any(t.get("delegated") for t in step["turns"]):
                chatter_rounds += 1
            else:
                chatter_rounds = 0
            if chatter_rounds >= PING_PONG_LIMIT:
                stopped_reason = "ping_pong_guard"
                break
            # Check natural completion
            if topology != "flat" and subtasks and all(t["status"] in ("completed", "cancelled") for t in subtasks):
                if root_task and root_task["status"] != "completed":
                    # Give boss one final synthesis turn with all subtask outcomes
                    sub_summaries = "\n".join(
                        f"- [{t['id']}] (@{t.get('assignee')}): {t.get('summary') or t['status']}"
                        for t in subtasks
                    )
                    synth = run_session_turn(
                        self.state_dir, boss,
                        client_factory=self.client_factory,
                        max_tool_rounds=1,
                        claim_open=False,
                        force_prompt=(
                            f"All delegated subtasks for mission [{root_task_id}] ({clean_goal}) finished:\n"
                            f"{sub_summaries}\n\nSynthesize the verified team outcome cleanly for the user."
                        ),
                    )
                    all_turns.append(synth)
                    if synth.get("reply"):
                        try:
                            team.complete_task(
                                self.state_dir, root_task_id, from_session=boss,
                                summary=synth["reply"][:team.MAX_DESC], verified=False,
                            )
                        except ValueError:
                            pass
                stopped_reason = "all_subtasks_completed"
                break
            if root_task and root_task["status"] == "completed" and not any(
                t["status"] in ("open", "assigned", "claimed", "in_review")
                for t in subtasks
            ):
                if not any(int(s.get("unread", 0)) > 0 for s in team.status(self.state_dir)["sessions"]):
                    stopped_reason = "completed"
                    break

        final_snap = team.status(self.state_dir)
        new_msgs = team.read_feed(self.state_dir, since_seq=start_seq, limit=100)
        root_final = next((t for t in final_snap["tasks"] if t["id"] == root_task_id), None)
        final_answer = (
            (root_final.get("summary") if root_final and root_final.get("summary") else None)
            or next((t.get("reply") for t in reversed(all_turns) if t.get("reply")), "")
        )
        prefix_hashes = [
            t["kv_prefix"]["sha256"]
            for t in all_turns
            if isinstance(t, dict) and isinstance(t.get("kv_prefix"), dict) and t["kv_prefix"].get("sha256")
        ]
        unique_prefixes = sorted(set(prefix_hashes))
        end_episodes = len(team.read_episodes(self.state_dir, limit=team.MAX_EPISODES))
        return {
            "ok": stopped_reason not in ("model_unavailable",),
            "topology": topology,
            "goal": clean_goal,
            "root_task_id": root_task_id,
            "rounds_run": rounds_run,
            "total_turns": len(all_turns),
            "stopped_reason": stopped_reason,
            "final_answer": final_answer,
            "messages_exchanged": len(new_msgs),
            "messages": new_msgs,
            "tasks": final_snap["tasks"],
            "turns": all_turns,
            "verified_receipts": verified_receipts_gained,
            "receipt_resets": receipt_resets,
            "episodes_emitted": max(0, end_episodes - start_episodes),
            "kv_prefix_reuse": {
                "turns_measured": len(prefix_hashes),
                "unique_prefixes": len(unique_prefixes),
                "prefix_invariant": len(unique_prefixes) == 1 if prefix_hashes else False,
                "sha256s": unique_prefixes,
            },
        }

    def run_speculative_race(self, goal: str, *, candidates: list, evaluator,
                             description: str = "", race_group_id: str | None = None,
                             parallel: bool = True, cancel_losers: bool = True) -> dict:
        """Run a speculative parallel race across 2..6 candidate sessions under one
        `race_group_id`, independently verify each candidate with `evaluator`, crown
        the first genuine verified winner (RLVR positive), and emit preference-negative
        episodes for losing or failed attempts."""
        if not callable(evaluator):
            raise ValueError("evaluator must be callable(task, turn_result) -> receipt_dict")
        launched = team.launch_race(
            self.state_dir, title=goal[:team.MAX_TITLE], candidates=candidates,
            description=description or goal, created_by="operator",
            race_group_id=race_group_id,
        )
        gid = launched["race_group_id"]
        race_tasks = launched["tasks"]

        def _execute_racer(task: dict) -> dict:
            sname = task.get("assignee")
            if not sname:
                return {"task_id": task["id"], "ok": False, "error": "unassigned racer"}
            turn = run_session_turn(
                self.state_dir, sname,
                client_factory=self.client_factory,
                max_tool_rounds=self.max_tool_rounds,
                claim_open=False,
                auto_complete=False,
                mission_hint=goal,
                force_prompt=(
                    f"Speculative race [{gid}] candidate task [{task['id']}]: {task['title']}\n"
                    f"Details: {task.get('description') or goal}\n"
                    "Produce your best concise candidate solution/kernel/proof now."
                ),
                stop_event=self._stop_event,
            )
            summary = turn.get("reply") or "no candidate reply"
            try:
                receipt = evaluator(task, turn)
            except Exception as exc:  # noqa: BLE001
                receipt = {"checker": "evaluator", "passed": False, "independent": True,
                           "detail": _bounded_error(exc)}
            # Complete via team.complete_task (if auto-completed inside turn without receipt,
            # record_race_loser/receipt path handles cleanly; here racers use force_prompt
            # while task is still assigned so we claim & complete with the sealed receipt!)
            current = next((t for t in team.list_tasks(self.state_dir, race_group_id=gid)
                            if t["id"] == task["id"]), None)
            if current and current["status"] in ("open", "assigned", "claimed", "in_review"):
                outcome = team.complete_task(
                    self.state_dir, task["id"], from_session=sname,
                    summary=summary[:team.MAX_DESC], receipt=receipt,
                    episode_emit=True, cancel_losers=cancel_losers,
                )
            elif current and current["status"] == "cancelled" and current.get("race_outcome") == "superseded":
                outcome = team.record_race_loser(
                    self.state_dir, task["id"], from_session=sname,
                    summary=summary[:team.MAX_DESC], receipt=receipt,
                )
            else:
                outcome = {"task": current, "race_outcome": (current or {}).get("race_outcome")}
            return {"task_id": task["id"], "session": sname, "turn": turn, "outcome": outcome}

        results = []
        if parallel and len(race_tasks) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(race_tasks), self.max_workers)) as pool:
                futs = [pool.submit(_execute_racer, t) for t in race_tasks]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
        else:
            for t in race_tasks:
                results.append(_execute_racer(t))

        summary = team.race_status(self.state_dir, gid)
        prefix_hashes = [
            r["turn"]["kv_prefix"]["sha256"]
            for r in results
            if isinstance(r.get("turn"), dict)
            and isinstance(r["turn"].get("kv_prefix"), dict)
            and r["turn"]["kv_prefix"].get("sha256")
        ]
        unique_prefixes = sorted(set(prefix_hashes))
        summary["results"] = results
        summary["kv_prefix_reuse"] = {
            "turns_measured": len(prefix_hashes),
            "unique_prefixes": len(unique_prefixes),
            "prefix_invariant": len(unique_prefixes) == 1 if prefix_hashes else False,
            "sha256s": unique_prefixes,
        }
        return summary

    # -- Background reactive runner -----------------------------------------
    def _loop(self) -> None:
        sub = team.subscribe(self.state_dir)
        try:
            while not self._stop_event.is_set():
                try:
                    event = sub.get(timeout=1.0)
                except queue.Empty:
                    continue
                etype = event.get("type") if isinstance(event, dict) else None
                data = event.get("data") if isinstance(event, dict) and isinstance(event.get("data"), dict) else {}
                # Genuine verified receipts reset the ping-pong chatter counter (bounded by MAX_RECEIPT_RESETS)
                if etype == "task_completed":
                    task_obj = data.get("task") if isinstance(data.get("task"), dict) else {}
                    if data.get("verified_receipt") is True and team.is_genuine_verified_receipt(task_obj.get("receipt")):
                        with self._lock:
                            self._verified_receipts_seen += 1
                            if self._receipt_resets < MAX_RECEIPT_RESETS:
                                self._consecutive_chatter = 0
                                self._receipt_resets += 1
                    continue
                if etype not in ("message", "task_created", "task_handoff", "task_escalated", "task_in_review"):
                    continue
                with self._lock:
                    if self._consecutive_chatter >= PING_PONG_LIMIT:
                        # Reset guard only on explicit operator message or new task
                        msg = data.get("message") or {}
                        if etype == "task_created" or msg.get("from") == team.SYSTEM_SENDER:
                            self._consecutive_chatter = 0
                        else:
                            continue
                try:
                    res = self.step_once(parallel=True)
                    with self._lock:
                        if res.get("acted"):
                            self._consecutive_chatter += 1
                except Exception as exc:  # noqa: BLE001
                    self._last_error = _bounded_error(exc)
        finally:
            team.unsubscribe(self.state_dir, sub)
            with self._lock:
                self._running = False

    def start(self) -> dict:
        with self._lock:
            if self._running and self._thread and self._thread.is_alive():
                return self.runner_status()
            self._stop_event.clear()
            self._consecutive_chatter = 0
            self._receipt_resets = 0
            self._running = True
            self._thread = threading.Thread(
                target=self._loop, name="helix-team-orchestrator", daemon=True
            )
            self._thread.start()
        return self.runner_status()

    def stop(self, timeout: float = 3.0) -> dict:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._running = False
        return self.runner_status()

    def runner_status(self) -> dict:
        with self._lock:
            alive = bool(self._running and self._thread is not None and self._thread.is_alive())
            return {
                "running": alive,
                "cycles": self._cycles,
                "last_step_at": self._last_step_at,
                "last_error": self._last_error,
                "max_workers": self.max_workers,
                "consecutive_chatter": self._consecutive_chatter,
                "receipt_resets": self._receipt_resets,
                "verified_receipts_seen": self._verified_receipts_seen,
            }


# ---------------------------------------------------------------------------
# Process-wide runner registry (keyed by resolved state_dir)
# ---------------------------------------------------------------------------
_REGISTRY_LOCK = threading.Lock()
_ORCHESTRATORS: dict[str, TeamOrchestrator] = {}


def get_orchestrator(state_dir, *, client_factory=None) -> TeamOrchestrator:
    key = str(Path(state_dir).resolve())
    with _REGISTRY_LOCK:
        orch = _ORCHESTRATORS.get(key)
        if orch is None:
            orch = TeamOrchestrator(state_dir, client_factory=client_factory)
            _ORCHESTRATORS[key] = orch
        elif client_factory is not None:
            orch.client_factory = client_factory
        return orch


def stop_all_orchestrators() -> None:
    with _REGISTRY_LOCK:
        items = list(_ORCHESTRATORS.values())
        _ORCHESTRATORS.clear()
    for orch in items:
        orch.stop(timeout=1.0)
