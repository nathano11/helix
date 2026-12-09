"""HTTP & SSE API for HELIX Multi-Agent Team Studio.

Provides:
  * Reusable drop-in handlers (`render_team_ui`, `handle_team_get`,
    `handle_team_post`, `stream_team_sse`, `TEAM_POST_KEYS`) designed to mount
    cleanly into `qwen_learning.service` at `/team`, `/api/team`, `/api/team/feed`,
    `/api/team/transcript`, and `/api/team/stream`;
  * A self-contained standalone HTTP + SSE server so Team Studio can also run
    independently on any OS:

        python -m qwen_learning.team_api --state ~/helix-state --port 8095
"""
from __future__ import annotations

import argparse
import hmac
import http.server
import json
import os
import queue
import socketserver
import threading
import time
import urllib.parse
from pathlib import Path

from . import team, team_runner

TEAM_UI_PATH = Path(__file__).with_name("team_ui.html")

TEAM_POST_KEYS = frozenset({
    "op", "topology", "allow_peer_chat", "boss", "template_id", "keep_messages",
    "name", "role", "parent", "tier", "specialty", "persona", "model",
    "client_kind", "channels", "status", "channel", "topic",
    "from_session", "to", "text", "reply_to", "kind", "task_id", "message_ids",
    "title", "description", "priority", "parent_task_id", "depends_on",
    "note", "reason", "summary", "reviewer", "verified",
    "resource", "session", "ttl_seconds", "force",
    "proposal_id", "options", "choice", "rationale",
    "goal", "mode", "max_rounds", "max_total_turns", "parallel", "only", "limit",
    "seats", "start_persistent", "run_now",
    "allow_subagents", "max_subagents_per_agent", "parent_session", "task_title",
})

READ_ONLY_OPS = frozenset({"status", "templates", "transcript", "runner_status"})


def _script_json(value: str) -> str:
    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def render_team_ui(token: str = "") -> str:
    """Load `team_ui.html` with safe JSON token substitution."""
    raw = TEAM_UI_PATH.read_text(encoding="utf-8")
    return raw.replace("__TOKEN__", _script_json(token or ""))


def _query_params(raw_path: str) -> tuple[str, dict[str, str]]:
    parsed = urllib.parse.urlsplit(raw_path)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
    flat = {k: v[-1] for k, v in qs.items() if v}
    return parsed.path, flat


def handle_team_get(state_dir, raw_path: str, *, client_factory=None) -> tuple[int, dict]:
    """Handle GET `/api/team`, `/api/team/feed`, `/api/team/transcript`."""
    path, params = _query_params(raw_path)
    state = Path(state_dir)
    try:
        if path == "/api/team":
            snap = team.status(state)
            orch = team_runner.get_orchestrator(state, client_factory=client_factory)
            snap["runner"] = orch.runner_status()
            return 200, snap
        if path == "/api/team/feed":
            since_seq = int(params.get("since_seq", "0"))
            limit = int(params.get("limit", "80"))
            msgs = team.read_feed(
                state,
                channel=params.get("channel") or None,
                session=params.get("session") or None,
                peer=params.get("peer") or None,
                unread_for=params.get("unread_for") or None,
                since_seq=since_seq,
                limit=limit,
            )
            return 200, {"ok": True, "messages": msgs, "count": len(msgs)}
        if path == "/api/team/transcript":
            sname = params.get("session", "")
            limit = int(params.get("limit", "30"))
            rows = team.read_session_transcript(state, sname, limit=limit)
            return 200, {"ok": True, "session": sname, "transcript": rows}
        return 404, {"error": f"unknown team endpoint {path!r}"}
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return 400, {"error": str(exc)[:300]}


def handle_team_post(state_dir, payload: dict, *, actor: str = "operator",
                     is_operator: bool = True, client_factory=None) -> tuple[int, dict]:
    """Handle POST `/api/team` with strict validation and role gating."""
    if not isinstance(payload, dict):
        return 400, {"error": "JSON body must be an object"}
    unknown = set(payload) - TEAM_POST_KEYS
    if unknown:
        return 400, {"error": "unknown fields: " + ", ".join(sorted(unknown)[:8])}
    op = str(payload.get("op") or "status")
    if not is_operator and op not in READ_ONLY_OPS:
        return 403, {"error": "this team action requires an operator account"}
    state = Path(state_dir)
    who = str(payload.get("from_session") or payload.get("session") or actor or "operator")
    try:
        if op == "status":
            snap = team.status(state)
            snap["runner"] = team_runner.get_orchestrator(state, client_factory=client_factory).runner_status()
            return 200, snap
        if op == "templates":
            return 200, {"ok": True, "templates": team.list_templates()}
        if op == "set_mode":
            res = team.set_topology(
                state, str(payload.get("topology", "flat")),
                allow_peer_chat=payload.get("allow_peer_chat"),
                boss=payload.get("boss"),
                allow_subagents=payload.get("allow_subagents"),
                max_subagents_per_agent=payload.get("max_subagents_per_agent"),
                actor=actor,
            )
            res["runner"] = team_runner.get_orchestrator(state, client_factory=client_factory).runner_status()
            return 200, res
        if op == "set_subagent_policy":
            res = team.set_subagent_policy(
                state,
                allow_subagents=payload.get("allow_subagents"),
                max_subagents_per_agent=payload.get("max_subagents_per_agent"),
                actor=actor,
            )
            res["runner"] = team_runner.get_orchestrator(state, client_factory=client_factory).runner_status()
            return 200, res
        if op == "apply_template":
            res = team.apply_template(
                state, str(payload.get("template_id", "")),
                keep_messages=bool(payload.get("keep_messages", False)),
                actor=actor,
            )
            res["runner"] = team_runner.get_orchestrator(state, client_factory=client_factory).runner_status()
            return 200, res
        if op == "launch_roundtable":
            topic = str(payload.get("topic") or payload.get("goal") or "")
            res = team.launch_roundtable(
                state,
                seats=payload.get("seats", 3),
                topology=str(payload.get("topology") or "flat"),
                topic=topic,
                allow_peer_chat=payload.get("allow_peer_chat"),
                allow_subagents=payload.get("allow_subagents"),
                max_subagents_per_agent=payload.get("max_subagents_per_agent"),
                keep_messages=bool(payload.get("keep_messages", False)),
                actor=actor,
            )
            orch = team_runner.get_orchestrator(state, client_factory=client_factory)
            if bool(payload.get("run_now", False)) and topic.strip():
                res["step"] = orch.step_once(parallel=bool(payload.get("parallel", True)))
                res = {**team.status(state), "roundtable": res.get("roundtable"), "step": res["step"]}
            if bool(payload.get("start_persistent", False)):
                orch.start()
            res["runner"] = orch.runner_status()
            return 200, res
        if op == "reset":
            return 200, team.reset_team(state, actor=actor)
        if op == "create_channel":
            return 200, team.create_channel(
                state, str(payload.get("channel") or payload.get("name") or ""),
                topic=str(payload.get("topic", "")), actor=actor,
            )
        if op == "spawn_session":
            return 200, team.spawn_session(
                state, name=payload.get("name") or None, role=payload.get("role") or None,
                parent=payload.get("parent") or None, tier=payload.get("tier"),
                specialty=str(payload.get("specialty", "")),
                persona=str(payload.get("persona", "")),
                model=payload.get("model") or None,
                client_kind=str(payload.get("client_kind", "local_llm")),
                channels=payload.get("channels"),
                spawned_by=payload.get("parent_session") or None,
                actor=actor,
            )
        if op == "spawn_subagent":
            return 200, team.spawn_subagent(
                state,
                parent_session=str(payload.get("parent_session") or payload.get("parent") or who),
                name=payload.get("name") or None,
                specialty=str(payload.get("specialty", "")),
                persona=str(payload.get("persona", "")),
                model=payload.get("model") or None,
                task_title=str(payload.get("task_title") or payload.get("title") or ""),
                task_description=str(payload.get("description", "")),
            )
        if op == "join_session":
            return 200, team.join_session(
                state, name=str(payload.get("name") or who),
                role=payload.get("role"), parent=payload.get("parent"),
                specialty=str(payload.get("specialty", "")),
                persona=str(payload.get("persona", "")),
                client_kind=str(payload.get("client_kind", "external_ide")),
            )
        if op == "update_session":
            return 200, team.update_session(
                state, str(payload.get("name", "")),
                role=payload.get("role"), parent=payload.get("parent"),
                reparent=("parent" in payload),
                specialty=payload.get("specialty"), persona=payload.get("persona"),
                model=payload.get("model"), status_value=payload.get("status"),
                channels=payload.get("channels"), actor=actor,
            )
        if op == "pause_session":
            return 200, team.pause_session(state, str(payload.get("name", "")), actor=actor)
        if op == "resume_session":
            return 200, team.resume_session(state, str(payload.get("name", "")), actor=actor)
        if op == "stop_session":
            return 200, team.stop_session(state, str(payload.get("name", "")), actor=actor)
        if op == "remove_session":
            return 200, team.remove_session(state, str(payload.get("name", "")), actor=actor)
        if op == "transcript":
            sname = str(payload.get("name") or payload.get("session") or "")
            limit = int(payload.get("limit", 30))
            return 200, {"ok": True, "session": sname,
                         "transcript": team.read_session_transcript(state, sname, limit=limit)}
        if op == "send":
            return 200, team.post_message(
                state, from_session=who, text=str(payload.get("text", "")),
                to_session=payload.get("to") or None,
                channel=payload.get("channel") or None,
                reply_to=payload.get("reply_to") or None,
                kind=str(payload.get("kind", "message")),
                task_id=payload.get("task_id") or None,
            )
        if op == "mark_read":
            marked = team.mark_messages_read(state, who, payload.get("message_ids") or [])
            return 200, {"ok": True, "marked": marked}
        if op == "create_task":
            return 200, team.create_task(
                state, title=str(payload.get("title", "")),
                description=str(payload.get("description", "")),
                created_by=who, assignee=payload.get("to") or None,
                priority=str(payload.get("priority", "normal")),
                parent_task_id=payload.get("parent_task_id") or None,
                depends_on=payload.get("depends_on"),
                channel=str(payload.get("channel") or team.DEFAULT_CHANNEL),
            )
        if op == "delegate_task":
            return 200, team.delegate_task(
                state, from_session=who, to_session=str(payload.get("to", "")),
                title=str(payload.get("title", "")),
                description=str(payload.get("description", "")),
                parent_task_id=payload.get("parent_task_id") or None,
                priority=str(payload.get("priority", "normal")),
                depends_on=payload.get("depends_on"),
            )
        if op == "claim_task":
            res = team.claim_task(state, who, task_id=payload.get("task_id") or None)
            return 200, (res if res is not None else {"claimed": False, "reason": "no eligible task"})
        if op == "handoff_task":
            return 200, team.handoff_task(
                state, str(payload.get("task_id", "")),
                from_session=who, to_session=str(payload.get("to", "")),
                note=str(payload.get("note", "")),
            )
        if op == "escalate_task":
            return 200, team.escalate_task(
                state, str(payload.get("task_id", "")),
                from_session=who, reason=str(payload.get("reason", "")),
            )
        if op == "review_task":
            return 200, team.submit_review(
                state, str(payload.get("task_id", "")),
                from_session=who, summary=str(payload.get("summary", "")),
                reviewer=payload.get("reviewer") or None,
            )
        if op == "complete_task":
            return 200, team.complete_task(
                state, str(payload.get("task_id", "")),
                from_session=who, summary=str(payload.get("summary", "")),
                verified=bool(payload.get("verified", False)),
            )
        if op == "cancel_task":
            return 200, team.cancel_task(
                state, str(payload.get("task_id", "")),
                actor=actor, reason=str(payload.get("reason", "")),
            )
        if op == "claim_resource":
            return 200, team.claim_resource(
                state, session=who, resource=str(payload.get("resource", "")),
                note=str(payload.get("note", "")),
                ttl_seconds=int(payload.get("ttl_seconds", team.DEFAULT_RESOURCE_TTL)),
                force=bool(payload.get("force", False)),
            )
        if op == "release_resource":
            return 200, team.release_resource(
                state, session=who, resource=str(payload.get("resource", "")),
                force=bool(payload.get("force", False)),
            )
        if op == "create_proposal":
            return 200, team.create_proposal(
                state, from_session=who, title=str(payload.get("title", "")),
                description=str(payload.get("description", "")),
                options=payload.get("options"),
                channel=str(payload.get("channel") or team.DEFAULT_CHANNEL),
            )
        if op == "vote_proposal":
            return 200, team.vote_proposal(
                state, str(payload.get("proposal_id", "")),
                session=who, choice=str(payload.get("choice", "")),
                rationale=str(payload.get("rationale", "")),
            )
        orch = team_runner.get_orchestrator(state, client_factory=client_factory)
        if op == "runner_status":
            return 200, orch.runner_status()
        if op == "start_runner":
            return 200, orch.start()
        if op == "stop_runner":
            return 200, orch.stop()
        if op == "step":
            return 200, orch.step_once(
                only=payload.get("only"),
                parallel=bool(payload.get("parallel", True)),
            )
        if op == "run_mission":
            return 200, orch.run_mission(
                str(payload.get("goal", "")),
                mode=payload.get("mode") or None,
                max_rounds=int(payload.get("max_rounds", 4)),
                max_total_turns=int(payload.get("max_total_turns", 16)),
                parallel=bool(payload.get("parallel", True)),
            )
        return 400, {"error": f"unknown team op {op!r}"}
    except (ValueError, TypeError, KeyError, OSError) as exc:
        return 400, {"error": str(exc)[:300]}


def stream_team_sse(state_dir, *, stop_event: threading.Event | None = None,
                    heartbeat_seconds: float = 15.0, max_events: int | None = None,
                    client_factory=None):
    """Generator yielding UTF-8 SSE frames (`snapshot` then live `event` frames)."""
    state = Path(state_dir)
    sub = team.subscribe(state)
    emitted = 0
    try:
        snap = team.status(state)
        snap["runner"] = team_runner.get_orchestrator(state, client_factory=client_factory).runner_status()
        yield f"event: snapshot\ndata: {json.dumps(snap, separators=(',', ':'), default=str)}\n\n".encode("utf-8")
        emitted += 1
        if max_events is not None and emitted >= max_events:
            return
        last_ping = time.monotonic()
        while stop_event is None or not stop_event.is_set():
            try:
                evt = sub.get(timeout=0.5)
                yield f"event: team\ndata: {json.dumps(evt, separators=(',', ':'), default=str)}\n\n".encode("utf-8")
                emitted += 1
                last_ping = time.monotonic()
                if max_events is not None and emitted >= max_events:
                    return
            except queue.Empty:
                if time.monotonic() - last_ping >= heartbeat_seconds:
                    yield b": ping\n\n"
                    last_ping = time.monotonic()
    finally:
        team.unsubscribe(state, sub)


# ---------------------------------------------------------------------------
# Standalone Team Studio Server (works independently on Windows/macOS/Linux)
# ---------------------------------------------------------------------------
class _ThreadingTeamServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_standalone_server(state_dir, *, host: str = "127.0.0.1", port: int = 8095,
                           token: str = "", client_factory=None):
    """Build a standalone HTTP/SSE server hosting Team Studio + `/api/team*`."""
    state = Path(state_dir)
    state.mkdir(parents=True, exist_ok=True)
    shutdown_flag = threading.Event()

    class TeamHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A002
            return

        def _authorized(self) -> bool:
            if not token:
                return True
            hdr = self.headers.get("X-Qwen-Token") or ""
            if hmac.compare_digest(hdr, token):
                return True
            _, qs = _query_params(self.path)
            return hmac.compare_digest(qs.get("token", ""), token)

        def _send_json(self, code: int, body: dict) -> None:
            raw = json.dumps(body, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, code: int, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802
            path, _qs = _query_params(self.path)
            if path in ("/", "/team"):
                self._send_html(200, render_team_ui(token))
                return
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            if path == "/api/team/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    for chunk in stream_team_sse(state, stop_event=shutdown_flag,
                                                 client_factory=client_factory):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return
            code, body = handle_team_get(state, self.path, client_factory=client_factory)
            self._send_json(code, body)

        def do_POST(self):  # noqa: N802
            if not self._authorized():
                self._send_json(401, {"error": "unauthorized"})
                return
            path, _qs = _query_params(self.path)
            if path != "/api/team":
                self._send_json(404, {"error": f"unknown path {path!r}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > 256 * 1024:
                self._send_json(400, {"error": "body must be 1..262144 bytes"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"error": "invalid JSON body"})
                return
            code, body = handle_team_post(state, payload, actor="operator",
                                          is_operator=True, client_factory=client_factory)
            self._send_json(code, body)

    server = _ThreadingTeamServer((host, int(port)), TeamHandler)
    server._team_shutdown_flag = shutdown_flag  # type: ignore[attr-defined]
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qwen_learning.team_api",
        description="Run standalone HELIX Multi-Agent Team Studio (HTTP + SSE)",
    )
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    parser.add_argument("--token", default="")
    args = parser.parse_args(argv)
    server = make_standalone_server(args.state, host=args.host, port=args.port, token=args.token)
    print(f"HELIX Team Studio listening on http://{args.host}:{args.port}/team (state={args.state})",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server._team_shutdown_flag.set()  # type: ignore[attr-defined]
        server.server_close()
        team_runner.stop_all_orchestrators()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
