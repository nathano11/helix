"""Comprehensive tests for HELIX multi-agent team coordination:
  * mailbox locking, @mentions, broadcast, threads & chronological conversations
  * company flat configuration, member update/remove/org_tree, open board, handoff & escalation
  * team.py topologies (flat, hierarchy, hybrid), templates, sessions, channels, DMs,
    strict hierarchy routing, task dependencies, resource locks, consensus voting & EventBus
  * team_runner.py end-to-end Flat Peer Mission, Hierarchical Boss->Worker->Synthesis Mission,
    unavailable-model honest degradation, ping-pong safety, and reactive background daemon
  * harness_tools / chat_tools role gating / commands (/team, /mail instance routing)
  * team_mcp.py JSON-RPC 2.0 stdio MCP IDE bridge (multi-IDE-agent handoff & lock conflict)
  * team_api.py HTTP + SSE live stream + team_ui.html static security & JS checks
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from qwen_learning import (
    chat_tools,
    commands,
    company,
    harness_tools,
    mailbox,
    team,
    team_api,
    team_mcp,
    team_runner,
)

ROOT = Path(__file__).resolve().parents[1]


class ScriptedClient:
    """Deterministic model client routed per session/model or FIFO queue."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []
        self.model = "fake-team-model"

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512, **kwargs):
        self.calls.append({"messages": list(messages), "tools": tools})
        out = self.handler(messages, len(self.calls))
        if isinstance(out, BaseException):
            raise out
        return {"choices": [{"message": out, "finish_reason": "stop"}], "timings": {}}


def tool_call(name: str, args: dict, call_id: str = "tc-1") -> dict:
    return {
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }


class TeamTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.state = self.root / "state"
        self.state.mkdir()
        self.instances_root = self.root / "instances"
        env = mock.patch.dict(os.environ, {"HELIX_INSTANCES_ROOT": str(self.instances_root)})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(team_runner.stop_all_orchestrators)


class MailboxAndCompanyUpgradeTests(TeamTestCase):
    def test_mailbox_mentions_broadcast_conversation_and_unread(self):
        self.assertEqual(mailbox.extract_mentions("Hey @Builder and @reviewer, check @all!"),
                         ["builder", "reviewer", "all"])
        s1 = mailbox.send_message(
            self.state, "builder", "main", "Hi @builder check spec",
            from_instance="architect", channel="design", kind="message",
        )["envelope"]
        self.assertEqual(s1["channel"], "design")
        self.assertEqual(s1["mentions"], ["builder"])
        s2 = mailbox.send_message(
            self.state, "architect", "main", "Spec looks solid",
            from_instance="builder", channel="design", reply_to=s1["id"],
        )["envelope"]
        self.assertEqual(s2["reply_to"], s1["id"])
        bc = mailbox.broadcast_message(
            self.state, ["builder", "reviewer"], "Standup starting",
            from_instance="architect", channel="general",
        )
        self.assertEqual(bc["count"], 2)
        convo = mailbox.read_conversation(self.state, agent_a="architect", agent_b="builder")
        self.assertEqual([m["id"] for m in convo[:2]], [s1["id"], s2["id"]])
        self.assertEqual(mailbox.unread_count(self.state, to_instance="builder"), 2)
        mailbox.mark_read(self.state, [s1["id"]])
        self.assertEqual(mailbox.unread_count(self.state, to_instance="builder"), 1)

    def test_company_flat_org_lifecycle_handoff_escalation_and_open_tasks(self):
        flat = company.configure_flat(
            self.state,
            members=[{"name": "alpha", "specialty": "backend"}, {"name": "beta", "specialty": "qa"}],
            actor="tester",
        )
        self.assertEqual(flat["mode"], "flat")
        self.assertEqual(flat["member_count"], 3)
        tree = company.org_tree(self.state)
        self.assertEqual(set(tree["peers"]), {"helix", "alpha", "beta"})

        # Open board task + dependency gating
        t1 = company.post_open_task(self.state, task="Build parser", priority="high", actor="tester")
        t2 = company.post_open_task(self.state, task="Test parser", depends_on=[t1["id"]], actor="tester")
        claimed1 = company.claim_open_task(self.state, "alpha")
        self.assertEqual(claimed1["id"], t1["id"])
        # t2 cannot be claimed yet because t1 is unfinished
        self.assertIsNone(company.claim_open_task(self.state, "beta"))

        # Handoff t1 from alpha -> beta
        handed = company.handoff_assignment(self.state, t1["id"], "alpha", "beta", note="take over tests")
        self.assertEqual(handed["to"], "beta")
        self.assertEqual(handed["status"], "assigned")

        # Escalate t1 from beta
        esc = company.escalate_assignment(self.state, t1["id"], "beta", reason="need fixture")
        self.assertEqual(esc["status"], "blocked")
        self.assertEqual(esc["escalation"], "need fixture")

        # Cancel t2
        can = company.cancel_assignment(self.state, t2["id"], reason="superseded")
        self.assertEqual(can["status"], "cancelled")

        # Switch to company mode, promote alpha to lead, reparent beta under alpha, reject cycle
        company.set_mode(self.state, "company")
        updated = company.update_member(self.state, "alpha", role="lead", parent="helix", specialty="lead-eng")
        self.assertEqual(updated["role"], "lead")
        company.update_member(self.state, "beta", role="worker", parent="alpha", reparent=True)
        with self.assertRaises(ValueError):
            company.update_member(self.state, "alpha", parent="beta", reparent=True)
        removed = company.remove_member(self.state, "alpha", reassign_children=True)
        self.assertEqual(removed["removed"], "alpha")
        self.assertEqual(removed["reassigned_children"], ["beta"])


class CoreTeamEngineTests(TeamTestCase):
    def test_templates_topology_switch_and_strict_hierarchy_routing(self):
        snap = team.apply_template(self.state, "two_tier_org")
        self.assertEqual(snap["topology"], "hierarchy")
        names = {s["name"] for s in snap["sessions"]}
        self.assertEqual(names, {"helix", "eng-lead", "qa-lead", "backend", "frontend", "tester"})

        # Strict hierarchy: backend (under eng-lead) cannot DM tester (under qa-lead) directly
        team.set_topology(self.state, "hierarchy", allow_peer_chat=False)
        with self.assertRaises(ValueError) as ctx:
            team.post_message(self.state, from_session="backend", to_session="tester", text="hey")
        self.assertIn("strict hierarchy", str(ctx.exception))
        # Parent <-> child DM works
        ok_dm = team.post_message(self.state, from_session="backend", to_session="eng-lead", text="API ready")
        self.assertTrue(ok_dm["sent"])
        # Strict hierarchy delegation only to direct reports
        with self.assertRaises(ValueError):
            team.delegate_task(self.state, from_session="eng-lead", to_session="tester", title="wrong branch")
        good_del = team.delegate_task(self.state, from_session="eng-lead", to_session="backend", title="ship endpoint")
        self.assertEqual(good_del["task"]["assignee"], "backend")

        # Switch to flat mode preserves history and converts peers cleanly
        flat_snap = team.set_topology(self.state, "flat")
        self.assertEqual(flat_snap["topology"], "flat")
        self.assertTrue(all(s["role"] == "peer" for s in flat_snap["sessions"]))
        # Now backend can DM tester freely
        free_dm = team.post_message(self.state, from_session="backend", to_session="tester", text="now peers!")
        self.assertTrue(free_dm["sent"])

    def test_tasks_dependencies_locks_votes_and_live_event_bus(self):
        team.apply_template(self.state, "flat_trio")
        sub = team.subscribe(self.state)
        self.addCleanup(team.unsubscribe, self.state, sub)

        # File / resource claim conflict + release
        c1 = team.claim_resource(self.state, session="builder", resource="src/api.py", note="editing routes")
        self.assertTrue(c1["claimed"])
        with self.assertRaises(ValueError) as lock_err:
            team.claim_resource(self.state, session="reviewer", resource="src/api.py")
        self.assertIn("builder", str(lock_err.exception))
        team.release_resource(self.state, session="builder", resource="src/api.py")
        c2 = team.claim_resource(self.state, session="reviewer", resource="src/api.py", note="review pass")
        self.assertTrue(c2["claimed"])

        # Task dependency unlock & peer review flow
        t1 = team.create_task(self.state, title="Draft schema", created_by="architect")["task"]
        t2 = team.create_task(self.state, title="Verify schema", created_by="architect", depends_on=[t1["id"]])["task"]
        claimed = team.claim_task(self.state, "builder")
        self.assertEqual(claimed["task"]["id"], t1["id"])
        rev = team.submit_review(self.state, t1["id"], from_session="builder", summary="Schema drafted")
        self.assertEqual(rev["task"]["status"], "in_review")
        self.assertEqual(rev["reviewer"], "reviewer")
        done = team.complete_task(self.state, t1["id"], from_session="reviewer", summary="Verified clean", verified=True)
        self.assertEqual(done["unblocked"], [t2["id"]])

        # Flat-coordination consensus voting (3 peers -> quorum = 2)
        prop = team.create_proposal(
            self.state, from_session="architect", title="Use SSE for team feed?",
            options=["yes", "no"],
        )["proposal"]
        v1 = team.vote_proposal(self.state, prop["id"], session="architect", choice="yes")
        self.assertEqual(v1["proposal"]["status"], "open")
        v2 = team.vote_proposal(self.state, prop["id"], session="builder", choice="yes", rationale="low latency")
        self.assertEqual(v2["proposal"]["status"], "decided")
        self.assertEqual(v2["proposal"]["winner"], "yes")

        # Verify EventBus received live events
        seen_types = set()
        while not sub.empty():
            seen_types.add(sub.get_nowait()["type"])
        self.assertIn("resource_claimed", seen_types)
        self.assertIn("task_completed", seen_types)
        self.assertIn("proposal_voted", seen_types)


class MultiSessionRunnerTests(TeamTestCase):
    def test_hierarchical_mission_boss_delegates_workers_execute_boss_synthesizes(self):
        team.apply_template(self.state, "boss_workers", provision_instances=False)

        def factory(_state_dir, _model):
            def responder(messages, _call_no):
                sys_prompt = messages[0]["content"]
                user_prompt = messages[-1]["content"]
                if "agent session 'helix'" in sys_prompt:
                    if "All delegated subtasks" in user_prompt:
                        return {"content": "Final synthesis: coder built module and verifier confirmed 100% pass."}
                    if len(messages) == 2:
                        # Extract root task id from prompt
                        m = re.search(r"task \[([a-f0-9]+)\]", user_prompt)
                        root_id = m.group(1) if m else None
                        return {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "d1", "type": "function",
                                    "function": {
                                        "name": "harness_team_task",
                                        "arguments": json.dumps({
                                            "op": "delegate", "to": "coder",
                                            "title": "Implement core helper",
                                            "parent_task_id": root_id,
                                        }),
                                    },
                                },
                                {
                                    "id": "d2", "type": "function",
                                    "function": {
                                        "name": "harness_team_task",
                                        "arguments": json.dumps({
                                            "op": "delegate", "to": "verifier",
                                            "title": "Verify core helper",
                                            "parent_task_id": root_id,
                                        }),
                                    },
                                },
                            ],
                        }
                    return {"content": "Delegated to @coder and @verifier; awaiting their reports."}
                if "agent session 'coder'" in sys_prompt:
                    return {"content": "Implemented helper cleanly and verified edge cases."}
                if "agent session 'verifier'" in sys_prompt:
                    return {"content": "Independently verified helper outputs; all checks passed."}
                return {"content": "Standing by."}

            return ScriptedClient(responder)

        orch = team_runner.TeamOrchestrator(self.state, client_factory=factory, max_workers=3)
        report = orch.run_mission("Build and verify a fast helper", mode="hierarchy", max_rounds=4, parallel=True)
        self.assertTrue(report["ok"])
        self.assertEqual(report["topology"], "hierarchy")
        self.assertEqual(report["stopped_reason"], "all_subtasks_completed")
        self.assertIn("Final synthesis", report["final_answer"])
        completed = [t for t in report["tasks"] if t["status"] == "completed"]
        self.assertGreaterEqual(len(completed), 3)
        # Check transcripts persisted for sessions
        self.assertTrue(len(team.read_session_transcript(self.state, "helix")) >= 1)
        self.assertTrue(len(team.read_session_transcript(self.state, "coder")) >= 1)

    def test_flat_peer_mission_and_reactive_background_runner(self):
        team.apply_template(self.state, "flat_trio", provision_instances=False)

        def factory(_state_dir, _model):
            def responder(messages, _call_no):
                sys_prompt = messages[0]["content"]
                if "agent session 'architect'" in sys_prompt:
                    return {"content": "Proposed modular plan; @reviewer please double-check edge cases."}
                if "agent session 'builder'" in sys_prompt:
                    return {"content": "Built clean implementation matching the spec."}
                return {"content": "Reviewed both artifacts; approved with zero blockers."}
            return ScriptedClient(responder)

        orch = team_runner.TeamOrchestrator(self.state, client_factory=factory, max_workers=3)
        report = orch.run_mission("Design and review a caching layer", mode="flat", max_rounds=3, parallel=False)
        self.assertTrue(report["ok"])
        self.assertEqual(report["topology"], "flat")
        self.assertGreaterEqual(report["total_turns"], 2)
        self.assertGreaterEqual(report["messages_exchanged"], 3)

        # Reactive background runner wakes automatically on an operator @mention
        status_start = orch.start()
        self.assertTrue(status_start["running"])
        before_seq = team.status(self.state)["seq"]
        team.post_message(self.state, from_session="operator", to_session="builder", text="@builder ping status?")
        deadline = time.monotonic() + 5.0
        replied = False
        while time.monotonic() < deadline:
            msgs = team.read_feed(self.state, since_seq=before_seq)
            if any(m["from"] == "builder" for m in msgs):
                replied = True
                break
            time.sleep(0.05)
        orch.stop()
        self.assertTrue(replied)

    def test_unavailable_model_degrades_honestly(self):
        team.apply_template(self.state, "flat_trio", provision_instances=False)

        def broken_factory(_state_dir, _model):
            return ScriptedClient(lambda _m, _c: OSError("model server offline"))

        orch = team_runner.TeamOrchestrator(self.state, client_factory=broken_factory)
        report = orch.run_mission("Check offline behavior", mode="flat", max_rounds=2)
        self.assertFalse(report["ok"])
        self.assertEqual(report["stopped_reason"], "model_unavailable")


class ToolsCommandsAndMcpTests(TeamTestCase):
    def test_harness_tools_chat_tools_and_commands(self):
        # Role gating in chat_tools: member can read team_status & team_read, cannot mutate
        self.assertIsNone(chat_tools.admit("harness_team_status", {}, "member"))
        self.assertIsNone(chat_tools.admit("harness_team_read", {}, "member"))
        self.assertIsNotNone(chat_tools.admit("harness_team_send", {"text": "hi"}, "member"))
        self.assertIsNotNone(chat_tools.admit("harness_team_run", {"op": "step"}, "member"))
        self.assertIsNone(chat_tools.admit("harness_team_send", {"text": "hi"}, "operator"))

        # Execute team harness tools with actor_session context
        res = harness_tools.execute_harness_tool(
            "harness_team_configure", {"op": "apply_template", "template_id": "flat_trio"},
            state_dir=str(self.state), memory=None,
        )
        self.assertEqual(res["topology"], "flat")
        sent = harness_tools.execute_harness_tool(
            "harness_team_send", {"to": "reviewer", "text": "Ready for review"},
            state_dir=str(self.state), memory=None, actor_session="builder",
        )
        self.assertEqual(sent["message"]["from"], "builder")
        self.assertEqual(sent["message"]["to"], "reviewer")

        # /team and /mail instance commands
        cmd_res = commands.handle_command("/team send #general hello team!", self.state)
        self.assertTrue(cmd_res["sent"])
        mail_res = commands.handle_command("/mail send spark:dev ping from cli", self.state)
        self.assertTrue(mail_res["sent"])
        self.assertEqual(mail_res["envelope"]["to_instance"], "spark")
        self.assertEqual(mail_res["envelope"]["to_chat"], "dev")

    def test_team_mcp_stdio_bridge_two_ide_agents(self):
        proc = subprocess.Popen(
            [sys.executable, "-m", "qwen_learning.team_mcp", "--state", str(self.state), "--session", "ide-a"],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "team_join", "arguments": {"name": "ide-b", "specialty": "tests"}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
             "params": {"name": "team_claim_resource", "arguments": {"resource": "app.py", "session": "ide-a"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
             "params": {"name": "team_claim_resource", "arguments": {"resource": "app.py", "session": "ide-b"}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
             "params": {"name": "team_send", "arguments": {"from_session": "ide-a", "to": "ide-b", "text": "Run tests @ide-b"}}},
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call",
             "params": {"name": "team_read", "arguments": {"unread_for": "ide-b", "mark_read": True}}},
        ]
        for req in reqs:
            proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.close()
        out_lines = [line for line in proc.stdout.read().splitlines() if line.strip()]
        proc.wait(timeout=10)
        self.assertEqual(len(out_lines), 7)
        responses = [json.loads(line) for line in out_lines]
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "helix-team")
        self.assertEqual(len(responses[1]["result"]["tools"]), len(team_mcp.TOOLS))
        self.assertFalse(responses[3]["result"]["isError"])
        # Second IDE agent gets a clean lock conflict error!
        self.assertTrue(responses[4]["result"]["isError"])
        inbox_payload = json.loads(responses[6]["result"]["content"][0]["text"])
        self.assertEqual(inbox_payload["count"], 1)
        self.assertEqual(inbox_payload["marked_read"], 1)
        self.assertIn("Run tests", inbox_payload["messages"][0]["text"])


class TeamApiAndUiTests(TeamTestCase):
    def test_inprocess_api_handlers_role_gating_and_sse_generator(self):
        # Rendered HTML embeds token safely
        html = team_api.render_team_ui("tok-123")
        self.assertIn("HELIX Team Studio", html)
        self.assertIn('"tok-123"', html)
        self.assertNotIn("__TOKEN__", html)

        # Member role gating: read-only ops allowed, mutations return 403
        code, snap = team_api.handle_team_post(self.state, {"op": "status"}, actor="alice", is_operator=False)
        self.assertEqual(code, 200)
        self.assertTrue(snap["ok"])
        code403, err = team_api.handle_team_post(
            self.state, {"op": "apply_template", "template_id": "flat_trio"},
            actor="alice", is_operator=False,
        )
        self.assertEqual(code403, 403)
        self.assertIn("operator", err["error"])

        # Unknown keys rejected with 400
        code400, err400 = team_api.handle_team_post(self.state, {"op": "status", "bogus_field": 1})
        self.assertEqual(code400, 400)
        self.assertIn("unknown fields", err400["error"])

        # Operator full round-trip: template -> spawn -> send -> task -> resource -> vote -> feed
        code, applied = team_api.handle_team_post(self.state, {"op": "apply_template", "template_id": "flat_trio"})
        self.assertEqual(code, 200)
        self.assertEqual(applied["session_count"], 3)
        code, sent = team_api.handle_team_post(
            self.state, {"op": "send", "from_session": "architect", "channel": "general", "text": "Hello @builder"},
        )
        self.assertEqual(code, 200)
        self.assertTrue(sent["sent"])
        code, feed = team_api.handle_team_get(self.state, "/api/team/feed?channel=general&limit=10")
        self.assertEqual(code, 200)
        self.assertEqual(feed["count"], 1)
        code, status_get = team_api.handle_team_get(self.state, "/api/team")
        self.assertEqual(code, 200)
        self.assertIn("runner", status_get)

        # SSE generator yields initial snapshot + live team event when another thread posts
        frames = []
        gen_ready = threading.Event()

        def consume():
            for chunk in team_api.stream_team_sse(self.state, max_events=2):
                text = chunk.decode("utf-8")
                frames.append(text)
                if text.startswith("event: snapshot"):
                    gen_ready.set()

        t = threading.Thread(target=consume, daemon=True)
        t.start()
        self.assertTrue(gen_ready.wait(timeout=3.0))
        team_api.handle_team_post(
            self.state, {"op": "send", "from_session": "builder", "channel": "general", "text": "Live SSE ping @all"},
        )
        t.join(timeout=3.0)
        self.assertEqual(len(frames), 2)
        self.assertTrue(frames[0].startswith("event: snapshot\n"))
        self.assertTrue(frames[1].startswith("event: team\n"))
        self.assertIn("Live SSE ping", frames[1])

    def test_http_sse_api_and_auth_gate(self):
        server = team_api.make_standalone_server(self.state, host="127.0.0.1", port=0, token="secret-tok")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def cleanup_srv():
            server._team_shutdown_flag.set()
            server.shutdown()
            server.server_close()

        self.addCleanup(cleanup_srv)
        base = f"http://127.0.0.1:{port}"

        # Unauthorized API call returns 401 (gracefully skip only if OS sandbox forbids loopback connect)
        try:
            urllib.request.urlopen(base + "/api/team", timeout=5)
            self.fail("expected HTTP 401")
        except urllib.error.HTTPError as err401:
            self.assertEqual(err401.code, 401)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError):
                self.skipTest("loopback socket connect blocked by sandbox")
            raise

        # GET /team serves HTML Studio
        with urllib.request.urlopen(base + "/team", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("HELIX Team Studio", html)

        def post_json(body):
            req = urllib.request.Request(
                base + "/api/team",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Qwen-Token": "secret-tok"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                return json.loads(r.read().decode("utf-8"))

        applied = post_json({"op": "apply_template", "template_id": "flat_trio"})
        self.assertEqual(applied["topology"], "flat")
        self.assertEqual(applied["session_count"], 3)

        # SSE stream: open, receive snapshot, trigger message, receive live event
        events = []
        stream_ready = threading.Event()

        def consume_sse():
            req = urllib.request.Request(base + "/api/team/stream?token=secret-tok")
            with urllib.request.urlopen(req, timeout=5) as r:
                for raw_line in r:
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("event:"):
                        events.append(line)
                        if line == "event: snapshot":
                            stream_ready.set()
                        if len(events) >= 2:
                            break

        sse_thread = threading.Thread(target=consume_sse, daemon=True)
        sse_thread.start()
        self.assertTrue(stream_ready.wait(timeout=4.0))
        post_json({"op": "send", "from_session": "architect", "channel": "general", "text": "Hello live SSE @all"})
        sse_thread.join(timeout=4.0)
        self.assertEqual(events[:2], ["event: snapshot", "event: team"])

    def test_team_ui_static_security_invariants(self):
        html = (ROOT / "qwen_learning" / "team_ui.html").read_text(encoding="utf-8")
        # HELIX UI security invariants: no innerHTML, no external scripts or links
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("<script src", html.lower())
        self.assertNotIn("<link ", html.lower())
        self.assertIn("__TOKEN__", html)

    def test_service_app_team_routes_and_sse_mount(self):
        from qwen_learning.service import ServiceApp
        from qwen_learning.workflow import Workflow

        wf = Workflow(self.state, client=ScriptedClient(lambda _m, _c: {"content": "ok"}))
        app = ServiceApp(wf, token="svc-tok")
        get_hdrs = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "svc-tok"}
        post_hdrs = {"Host": "127.0.0.1:8092", "Content-Type": "application/json", "X-Qwen-Token": "svc-tok"}

        # GET /team serves Team Studio UI with token injected
        st, ctype, body = app.handle("GET", "/team", {"Host": "127.0.0.1:8092"}, b"")
        self.assertEqual(st, 200)
        self.assertIn("text/html", ctype)
        html = body.decode("utf-8")
        self.assertIn("HELIX Team Studio", html)
        self.assertIn('"svc-tok"', html)

        # POST /api/team apply_template + spawn_session with per-session model override
        st, _ct, body = app.handle(
            "POST", "/api/team", post_hdrs,
            json.dumps({"op": "apply_template", "template_id": "flat_trio"}).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["topology"], "flat")

        st, _ct, body = app.handle(
            "POST", "/api/team", post_hdrs,
            json.dumps({"op": "spawn_session", "name": "fast-peer", "model": "qwen-mini"}).encode("utf-8"),
        )
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["session"]["model"], "qwen-mini")

        # GET /api/team + GET /api/team/stream yields str SSE snapshot frame
        st, _ct, body = app.handle("GET", "/api/team", get_hdrs, b"")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["session_count"], 4)

        st, ctype, gen = app.handle("GET", "/api/team/stream", get_hdrs, b"")
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", ctype)
        first = next(gen)
        gen.close()
        self.assertIsInstance(first, str)
        self.assertTrue(first.startswith("event: snapshot\n"))


if __name__ == "__main__":
    unittest.main()
