"""Stdlib-only MCP server (JSON-RPC 2.0 over stdio) for multi-agent IDE teams.

Any MCP-capable IDE or coding agent (VS Code, Cursor, Claude Code, Antigravity,
Windsurf, etc.) can launch or attach to this server pointing at the same shared
state directory so multiple IDE agent sessions can:
  * join the team as named sessions (in flat, hierarchy, or hybrid topology);
  * send direct messages, post to #channels, @mention teammates, or broadcast;
  * read unread mentions/DMs and channel history;
  * create, claim, delegate, hand off, escalate, review, and complete tasks;
  * claim & release atomic file/resource locks so sessions never clobber edits;
  * propose & vote on consensus decisions in flat coordination.

Usage:
    python -m qwen_learning.team_mcp --state ~/helix-state --session coder-1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import team

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "helix-team"
SERVER_VERSION = "1.0.0"


def _rpc_result(identifier, result):
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


def _rpc_error(identifier, code, message):
    return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}


TOOLS = [
    {
        "name": "team_join",
        "description": "Register or rejoin this IDE agent session on the shared HELIX team.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Unique lowercase session name."},
                "role": {"type": "string", "enum": list(team.ROLES)},
                "parent": {"type": "string", "description": "Optional parent session in hierarchy/hybrid mode."},
                "specialty": {"type": "string"},
                "persona": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "team_status",
        "description": "Inspect the live multi-agent team: topology (flat/hierarchy/hybrid), sessions, org graph, channels, tasks, locks, and proposals.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "team_set_mode",
        "description": "Switch coordination topology (flat, hierarchy, hybrid) or apply a team preset template.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topology": {"type": "string", "enum": list(team.TOPOLOGIES)},
                "allow_peer_chat": {"type": "boolean"},
                "boss": {"type": "string"},
                "template_id": {"type": "string", "enum": sorted(team.TEMPLATES)},
            },
            "required": [],
        },
    },
    {
        "name": "team_spawn_session",
        "description": "Spawn a new named agent session into the team roster.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "role": {"type": "string", "enum": list(team.ROLES)},
                "parent": {"type": "string"},
                "specialty": {"type": "string"},
                "persona": {"type": "string"},
                "model": {"type": "string"},
                "client_kind": {"type": "string", "enum": list(team.CLIENT_KINDS)},
            },
            "required": [],
        },
    },
    {
        "name": "team_send",
        "description": "Send a DM to a teammate, post to a #channel, reply in a thread, or broadcast to @all.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "from_session": {"type": "string"},
                "to": {"type": "string", "description": "Target session name or 'all' (omit for channel post)."},
                "channel": {"type": "string"},
                "reply_to": {"type": "string"},
                "kind": {"type": "string", "enum": list(team.MESSAGE_KINDS)},
                "task_id": {"type": "string"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "team_read",
        "description": "Read unread messages for a session, a #channel feed, or a DM conversation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "channel": {"type": "string"},
                "session": {"type": "string"},
                "peer": {"type": "string"},
                "unread_for": {"type": "string"},
                "since_seq": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "mark_read": {"type": "boolean"},
            },
            "required": [],
        },
    },
    {
        "name": "team_task",
        "description": "Shared team task board: create, delegate, claim, handoff, escalate, review, complete, cancel, or list tasks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["create", "delegate", "claim", "handoff", "escalate", "review", "complete", "cancel", "list"]},
                "task_id": {"type": "string"},
                "title": {"type": "string"},
                "description": {"type": "string"},
                "to": {"type": "string"},
                "from_session": {"type": "string"},
                "priority": {"type": "string", "enum": list(team.PRIORITIES)},
                "parent_task_id": {"type": "string"},
                "depends_on": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string"},
                "reason": {"type": "string"},
                "summary": {"type": "string"},
                "reviewer": {"type": "string"},
                "verified": {"type": "boolean"},
                "status": {"type": "string"},
            },
            "required": ["op"],
        },
    },
    {
        "name": "team_claim_resource",
        "description": "Atomically claim a file or resource lock so other agent sessions do not edit it concurrently.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "resource": {"type": "string"},
                "session": {"type": "string"},
                "note": {"type": "string"},
                "ttl_seconds": {"type": "integer", "minimum": 30, "maximum": 86400},
            },
            "required": ["resource"],
        },
    },
    {
        "name": "team_release_resource",
        "description": "Release a previously claimed file or resource lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "resource": {"type": "string"},
                "session": {"type": "string"},
            },
            "required": ["resource"],
        },
    },
    {
        "name": "team_vote",
        "description": "Flat-coordination consensus proposals: propose a decision, cast a vote, or list proposals.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["propose", "vote", "list"]},
                "proposal_id": {"type": "string"},
                "title": {"type": "string"},
                "description": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}},
                "choice": {"type": "string"},
                "rationale": {"type": "string"},
                "session": {"type": "string"},
            },
            "required": ["op"],
        },
    },
]


def _dispatch_tool(name: str, args: dict, *, state_dir: Path, default_session: str | None) -> dict:
    who = str(args.get("from_session") or args.get("session") or default_session or "operator")
    if name == "team_join":
        return team.join_session(
            state_dir, name=str(args.get("name") or who),
            role=args.get("role"), parent=args.get("parent"),
            specialty=str(args.get("specialty", "")),
            persona=str(args.get("persona", "")),
            client_kind="external_ide",
        )
    if name == "team_status":
        return team.status(state_dir)
    if name == "team_set_mode":
        if args.get("template_id"):
            return team.apply_template(state_dir, str(args["template_id"]), actor=who)
        return team.set_topology(
            state_dir, str(args.get("topology", "flat")),
            allow_peer_chat=args.get("allow_peer_chat"),
            boss=args.get("boss"), actor=who,
        )
    if name == "team_spawn_session":
        return team.spawn_session(
            state_dir, name=args.get("name"), role=args.get("role"),
            parent=args.get("parent"), specialty=str(args.get("specialty", "")),
            persona=str(args.get("persona", "")), model=args.get("model"),
            client_kind=str(args.get("client_kind", "local_llm")), actor=who,
        )
    if name == "team_send":
        return team.post_message(
            state_dir, from_session=who, text=str(args.get("text", "")),
            to_session=args.get("to"), channel=args.get("channel"),
            reply_to=args.get("reply_to"), kind=str(args.get("kind", "message")),
            task_id=args.get("task_id"),
        )
    if name == "team_read":
        unread_target = args.get("unread_for")
        msgs = team.read_feed(
            state_dir, channel=args.get("channel"), session=args.get("session"),
            peer=args.get("peer"), unread_for=unread_target,
            since_seq=int(args.get("since_seq", 0)), limit=int(args.get("limit", 40)),
        )
        marked = 0
        if args.get("mark_read") and (unread_target or default_session):
            reader = str(unread_target or default_session)
            marked = team.mark_messages_read(state_dir, reader, [m["id"] for m in msgs])
        return {"messages": msgs, "count": len(msgs), "marked_read": marked}
    if name == "team_task":
        op = str(args.get("op", "list"))
        if op == "list":
            return {"tasks": team.list_tasks(
                state_dir, status_filter=args.get("status"),
                assignee=args.get("to"), parent_task_id=args.get("parent_task_id"),
            )}
        if op == "create":
            return team.create_task(
                state_dir, title=str(args.get("title", "")),
                description=str(args.get("description", "")),
                created_by=who, assignee=args.get("to"),
                priority=str(args.get("priority", "normal")),
                parent_task_id=args.get("parent_task_id"),
                depends_on=args.get("depends_on"),
            )
        if op == "delegate":
            return team.delegate_task(
                state_dir, from_session=who, to_session=str(args.get("to", "")),
                title=str(args.get("title", "")),
                description=str(args.get("description", "")),
                parent_task_id=args.get("parent_task_id"),
                priority=str(args.get("priority", "normal")),
                depends_on=args.get("depends_on"),
            )
        if op == "claim":
            res = team.claim_task(state_dir, who, task_id=args.get("task_id"))
            return res if res is not None else {"claimed": False, "reason": "no eligible task"}
        if op == "handoff":
            return team.handoff_task(
                state_dir, str(args.get("task_id", "")),
                from_session=who, to_session=str(args.get("to", "")),
                note=str(args.get("note", "")),
            )
        if op == "escalate":
            return team.escalate_task(
                state_dir, str(args.get("task_id", "")),
                from_session=who, reason=str(args.get("reason", "")),
            )
        if op == "review":
            return team.submit_review(
                state_dir, str(args.get("task_id", "")),
                from_session=who, summary=str(args.get("summary", "")),
                reviewer=args.get("reviewer"),
            )
        if op == "complete":
            return team.complete_task(
                state_dir, str(args.get("task_id", "")),
                from_session=who, summary=str(args.get("summary", "")),
                verified=bool(args.get("verified", False)),
            )
        if op == "cancel":
            return team.cancel_task(
                state_dir, str(args.get("task_id", "")),
                actor=who, reason=str(args.get("reason", "")),
            )
        raise ValueError(f"unknown team_task op {op!r}")
    if name == "team_claim_resource":
        return team.claim_resource(
            state_dir, session=who, resource=str(args.get("resource", "")),
            note=str(args.get("note", "")),
            ttl_seconds=int(args.get("ttl_seconds", team.DEFAULT_RESOURCE_TTL)),
        )
    if name == "team_release_resource":
        return team.release_resource(state_dir, session=who, resource=str(args.get("resource", "")))
    if name == "team_vote":
        op = str(args.get("op", "list"))
        if op == "list":
            return {"proposals": team.status(state_dir).get("proposals", [])}
        if op == "propose":
            return team.create_proposal(
                state_dir, from_session=who, title=str(args.get("title", "")),
                description=str(args.get("description", "")),
                options=args.get("options"),
            )
        if op == "vote":
            return team.vote_proposal(
                state_dir, str(args.get("proposal_id", "")),
                session=who, choice=str(args.get("choice", "")),
                rationale=str(args.get("rationale", "")),
            )
        raise ValueError(f"unknown team_vote op {op!r}")
    raise ValueError(f"unknown tool: {name}")


def handle_request(request: dict, *, state_dir: Path, default_session: str | None = None) -> dict:
    method = request.get("method")
    identifier = request.get("id")
    params = request.get("params") if isinstance(request.get("params"), dict) else {}
    if method == "initialize":
        return _rpc_result(identifier, {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
        })
    if method == "ping":
        return _rpc_result(identifier, {})
    if method == "tools/list":
        return _rpc_result(identifier, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments")
        if not isinstance(args, dict):
            return _rpc_error(identifier, -32602, "arguments must be an object")
        known = {t["name"] for t in TOOLS}
        if name not in known:
            return _rpc_error(identifier, -32602, f"unknown tool name: {name}")
        try:
            outcome = _dispatch_tool(name, args, state_dir=state_dir, default_session=default_session)
            is_err = isinstance(outcome, dict) and "error" in outcome
        except (ValueError, TypeError, KeyError, OSError) as exc:
            outcome = {"error": str(exc)[:300]}
            is_err = True
        return _rpc_result(identifier, {
            "content": [{"type": "text", "text": json.dumps(outcome, sort_keys=True, default=str)}],
            "isError": is_err,
        })
    if method is None:
        return _rpc_error(identifier, -32600, "invalid request: missing method")
    return _rpc_error(identifier, -32601, f"method not found: {method}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qwen_learning.team_mcp",
        description="Stdio JSON-RPC 2.0 MCP bridge for multi-agent HELIX teams",
    )
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--session", default=None, help="Optional default session name for this IDE agent")
    args = parser.parse_args(argv)
    state_dir = Path(args.state)
    state_dir.mkdir(parents=True, exist_ok=True)
    if args.session:
        try:
            team.join_session(state_dir, name=args.session, client_kind="external_ide")
        except ValueError:
            pass
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            print(json.dumps(_rpc_error(None, -32700, "parse error")), flush=True)
            continue
        if not isinstance(payload, dict):
            print(json.dumps(_rpc_error(None, -32600, "invalid request")), flush=True)
            continue
        try:
            print(json.dumps(handle_request(payload, state_dir=state_dir, default_session=args.session)), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps(_rpc_error(payload.get("id"), -32603, f"internal error: {exc}")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
