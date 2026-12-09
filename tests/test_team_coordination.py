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

import http.client
import io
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
        self.calls.append({
            "messages": list(messages),
            "tools": tools,
            "tool_choice": tool_choice,
            "cache_prompt": kwargs.get("cache_prompt"),
            "extra": kwargs.get("extra"),
        })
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
                # Session identity lives in the trailing user suffix (not messages[0] system prefix)
                turn_user = messages[1]["content"]
                user_prompt = messages[-1]["content"]
                if "agent session 'helix'" in turn_user:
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
                if "agent session 'coder'" in turn_user:
                    return {"content": "Implemented helper cleanly and verified edge cases."}
                if "agent session 'verifier'" in turn_user:
                    return {"content": "Independently verified helper outputs; all checks passed."}
                return {"content": "Standing by."}

            return ScriptedClient(responder)

        orch = team_runner.TeamOrchestrator(self.state, client_factory=factory, max_workers=3)
        report = orch.run_mission("Build and verify a fast helper", mode="hierarchy", max_rounds=4, parallel=True)
        self.assertTrue(report["ok"])
        self.assertEqual(report["topology"], "hierarchy")
        self.assertEqual(report["stopped_reason"], "all_subtasks_completed")
        self.assertIn("Final synthesis", report["final_answer"])
        self.assertTrue(report["kv_prefix_reuse"]["prefix_invariant"])
        self.assertEqual(report["kv_prefix_reuse"]["unique_prefixes"], 1)
        completed = [t for t in report["tasks"] if t["status"] == "completed"]
        self.assertGreaterEqual(len(completed), 3)
        # Check transcripts persisted for sessions
        self.assertTrue(len(team.read_session_transcript(self.state, "helix")) >= 1)
        self.assertTrue(len(team.read_session_transcript(self.state, "coder")) >= 1)

    def test_flat_peer_mission_and_reactive_background_runner(self):
        team.apply_template(self.state, "flat_trio", provision_instances=False)

        def factory(_state_dir, _model):
            def responder(messages, _call_no):
                turn_user = messages[1]["content"]
                if "agent session 'architect'" in turn_user:
                    return {"content": "Proposed modular plan; @reviewer please double-check edge cases."}
                if "agent session 'builder'" in turn_user:
                    return {"content": "Built clean implementation matching the spec."}
                return {"content": "Reviewed both artifacts; approved with zero blockers."}
            return ScriptedClient(responder)

        orch = team_runner.TeamOrchestrator(self.state, client_factory=factory, max_workers=3)
        report = orch.run_mission("Design and review a caching layer", mode="flat", max_rounds=3, parallel=False)
        self.assertTrue(report["ok"])
        self.assertEqual(report["topology"], "flat")
        self.assertTrue(report["kv_prefix_reuse"]["prefix_invariant"])
        self.assertEqual(report["kv_prefix_reuse"]["unique_prefixes"], 1)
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

    def test_kv_cache_prefix_byte_invariance_across_agents_and_turns(self):
        """Prove 100% byte-for-byte KV prefix invariance across distinct agents,
        volatile lock/task mutations, and multiple turns in a team mission."""
        team.apply_template(self.state, "flat_trio", provision_instances=False)
        captured: list[dict] = []

        def factory(_state_dir, _model):
            def responder(messages, _call_no):
                captured.append({
                    "system_bytes": messages[0]["content"].encode("utf-8"),
                    "user_text": messages[1]["content"],
                })
                user_text = messages[1]["content"]
                if "agent session 'architect'" in user_text:
                    # Claim a resource lock mid-mission so volatile state mutates across turns!
                    return tool_call("harness_team_resource", {
                        "op": "claim", "resource": "qwen_learning/cache.py", "note": "designing",
                    }, call_id="lock-1") if len(messages) == 2 else {
                        "content": "Claimed lock; @builder and @reviewer please weigh in."
                    }
                if "agent session 'builder'" in user_text:
                    return {"content": "Saw lock; @reviewer ready for final verification."}
                return {"content": "Verified everything; zero issues found."}

            client = ScriptedClient(responder)
            orig_chat = client.chat

            def recording_chat(messages, *, tools=None, tool_choice=None, max_tokens=512, **kwargs):
                res = orig_chat(messages, tools=tools, tool_choice=tool_choice,
                                max_tokens=max_tokens, **kwargs)
                captured[-1]["tools_bytes"] = (
                    json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                    if tools else b""
                )
                captured[-1]["cache_prompt"] = kwargs.get("cache_prompt")
                captured[-1]["extra"] = kwargs.get("extra")
                return res

            client.chat = recording_chat
            return client

        orch = team_runner.TeamOrchestrator(self.state, client_factory=factory, max_workers=3)
        report = orch.run_mission(
            "Verify KV prefix invariance under live lock and task churn",
            mode="flat", max_rounds=4, parallel=False,
        )
        self.assertTrue(report["ok"])
        self.assertGreaterEqual(len(captured), 4)
        self.assertTrue(report["kv_prefix_reuse"]["prefix_invariant"])
        self.assertEqual(report["kv_prefix_reuse"]["unique_prefixes"], 1)

        # Every single LLM call across all 3 agents & all rounds shares identical system + tool bytes
        first_sys = captured[0]["system_bytes"]
        first_tools = captured[0]["tools_bytes"]
        self.assertGreater(len(first_sys), 400)
        self.assertGreater(len(first_tools), 1000)
        seen_agents = set()
        for entry in captured:
            self.assertEqual(entry["system_bytes"], first_sys)
            if entry["tools_bytes"]:
                self.assertEqual(entry["tools_bytes"], first_tools)
            self.assertTrue(entry["cache_prompt"])
            self.assertEqual(entry["extra"], {"id_slot": 0})
            # Volatile locks, task statuses, and per-agent identity must NEVER leak into messages[0]
            sys_str = entry["system_bytes"].decode("utf-8")
            self.assertNotIn("qwen_learning/cache.py", sys_str)
            self.assertNotIn("You are agent session '", sys_str)
            self.assertIn("=== Session Identity ===", entry["user_text"])
            for candidate in ("architect", "builder", "reviewer"):
                if f"agent session '{candidate}'" in entry["user_text"]:
                    seen_agents.add(candidate)
        # All 3 distinct agents participated while sharing the exact same byte prefix
        self.assertEqual(seen_agents, {"architect", "builder", "reviewer"})

    def test_worker_kv_cache_prefix_byte_invariance_across_instances_and_queue_depths(self):
        """Prove 100% byte-for-byte KV prefix invariance across alternating company
        worker instances, changing pending counts, and tool-policy hints."""
        from qwen_learning import tool_policy, worker

        cfg = company.configure(self.state, tiers=1, fanout=2, actor="test")
        workers = [m["instance"] for m in cfg["members"] if m["role"] == "worker"]
        self.assertEqual(len(workers), 2)
        w_a, w_b = workers[0], workers[1]
        company.assign(self.state, to=w_a, task="First task for worker A", actor="test")
        company.assign(self.state, to=w_a, task="Second task for worker A", actor="test")
        company.assign(self.state, to=w_b, task="Task for worker B", actor="test")

        # Seed a tool-policy hint on worker A's state dir to prove it goes to user suffix, not system prefix
        w_a_state = next(m["state_dir"] for m in company.status(self.state)["members"] if m["instance"] == w_a)
        Path(w_a_state).mkdir(parents=True, exist_ok=True)
        for _ in range(4):
            tool_policy.observe(w_a_state, "First task for worker A", "harness_setting_list", "verified")

        all_calls = []

        def make_client():
            client = ScriptedClient(lambda _m, _c: {"content": "verified worker completion"})
            return client

        c1, c2, c3 = make_client(), make_client(), make_client()
        r1 = worker.run(self.state, w_a, client=c1, once=True)
        r2 = worker.run(self.state, w_a, client=c2, once=True)
        r3 = worker.run(self.state, w_b, client=c3, once=True)
        self.assertTrue(r1["ok"] and r2["ok"] and r3["ok"])
        for c in (c1, c2, c3):
            self.assertEqual(len(c.calls), 1)
            all_calls.append(c.calls[0])

        sys_prefixes = [call["messages"][0]["content"].encode("utf-8") for call in all_calls]
        tool_prefixes = [
            json.dumps(call["tools"], sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            for call in all_calls
        ]
        # Identical byte-for-byte system prompt and tool schemas across both workers & changing pending counts!
        self.assertEqual(len(set(sys_prefixes)), 1)
        self.assertEqual(len(set(tool_prefixes)), 1)
        for call in all_calls:
            self.assertTrue(call["cache_prompt"])
            self.assertEqual(call["extra"], {"id_slot": 0})
            self.assertNotIn(w_a, call["messages"][0]["content"])
            self.assertNotIn(w_b, call["messages"][0]["content"])
            self.assertNotIn("Pending assignments", call["messages"][0]["content"])
            self.assertIn("Worker identity:", call["messages"][1]["content"])
        # Confirm per-worker identity & queue depth actually landed in the trailing user suffix
        self.assertIn(f"you are {w_a}", all_calls[0]["messages"][1]["content"])
        self.assertIn("Pending assignments in your mailbox: 2.", all_calls[0]["messages"][1]["content"])
        self.assertIn("Pending assignments in your mailbox: 1.", all_calls[1]["messages"][1]["content"])
        self.assertIn(f"you are {w_b}", all_calls[2]["messages"][1]["content"])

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
        # Roundtable N-seat launcher & prominent Persistent Mode toggle contracts
        for token in (
            'id="roundtableForm"',
            'id="rtSeatsRange"',
            'id="rtSeatsNum"',
            'id="rtTopo"',
            'id="rtPersistent"',
            'id="rtTopic"',
            'id="rtLaunchBtn"',
            'id="runnerBtn"',
            'id="runnerLabel"',
            "Persistent Mode: OFF",
            "launch_roundtable",
            'id="allowSubagentsChk"',
            'id="maxSubagentsSel"',
            "set_subagent_policy",
            "spawn_subagent",
            "Flat Roundtable",
            "Hierarchy Delegation",
            ':root[data-theme="light"]',
            "body.embedded",
        ):
            self.assertIn(token, html)
        # Verify inline JS parses cleanly with node --check when node is available
        match = re.search(r"<script>\s*(.*?)\s*</script>", html, re.S)
        self.assertIsNotNone(match)
        js_src = match.group(1).replace("__TOKEN__", '"test-token"')
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tmp:
                tmp.write(js_src)
                js_path = tmp.name
            try:
                proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, proc.stderr)
            finally:
                os.unlink(js_path)
        except FileNotFoundError:
            pass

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

    def test_service_embed_chat_framing_headers_and_clickjacking_guard(self):
        from qwen_learning.service import ServiceApp, _is_embeddable_response, make_handler
        from qwen_learning.workflow import Workflow

        # Direct helper matrix: strict allowlist vs clickjacking / parameter-pollution defenses
        for raw_path in (
            "/?embed=1",
            "/?embed=1&chat=chat-1&win=win-2&project=alpha",
            "/?chat=chat-1&embed=1",
            "/?embed=1&chat=",
            "/geometry",
            "/team",
        ):
            with self.subTest(allowed=raw_path):
                self.assertTrue(_is_embeddable_response("GET", raw_path, 200))
                self.assertFalse(_is_embeddable_response("POST", raw_path, 200))
                self.assertFalse(_is_embeddable_response("GET", raw_path, 403))

        for raw_path in (
            "/",
            "/?",
            "/?embed=0",
            "/?embed=true",
            "/?embed=10",
            "/?embed=1&embed=0",
            "/?embed=1&embed=1",
            "/?other=embed=1",
            "/?embed=1&magic=secret-token",
            "/?embed=1&MAGIC=",
            "/?embed=1#frag",
            "//evil.example/?embed=1",
            "/api/status?embed=1",
            "/health?embed=1",
        ):
            with self.subTest(denied=raw_path):
                self.assertFalse(_is_embeddable_response("GET", raw_path, 200))

        # Full HTTP handler response-header verification via make_handler(app)
        wf = Workflow(self.state, client=ScriptedClient(lambda _m, _c: {"content": "ok"}))
        app = ServiceApp(wf, token="svc-tok")
        handler_cls = make_handler(app)

        def dispatch_get(raw_path, req_headers=None):
            h = handler_cls.__new__(handler_cls)
            h.command = "GET"
            h.path = raw_path
            h.request_version = "HTTP/1.1"
            msg = http.client.HTTPMessage()
            for k, v in (req_headers or {"Host": "127.0.0.1:8092"}).items():
                msg[k] = v
            h.headers = msg
            h.client_address = ("127.0.0.1", 54321)
            h.wfile = io.BytesIO()
            sent = {"status": None, "headers": {}}
            h.send_response = lambda code, _msg=None: sent.__setitem__("status", code)
            h.send_header = lambda k, v: sent["headers"].__setitem__(k.lower(), v)
            h.end_headers = lambda: None
            h.do_GET()
            return sent["status"], sent["headers"], h.wfile.getvalue()

        # Embedded chat windows & workspace iframes allow same-origin framing
        for raw_path in ("/?embed=1", "/?embed=1&chat=c42&win=w2&project=alpha", "/team", "/geometry"):
            st, hdrs, body = dispatch_get(raw_path)
            with self.subTest(handler_allowed=raw_path):
                self.assertEqual(st, 200)
                self.assertTrue(len(body) > 0)
                self.assertEqual(hdrs.get("x-frame-options"), "SAMEORIGIN")
                csp = hdrs.get("content-security-policy", "")
                self.assertIn("frame-ancestors 'self'", csp)
                self.assertIn("frame-src 'self'", csp)

        # Bare root, invalid embed params, magic sign-in links, health, and rejected Host stay DENY
        for raw_path, req_hdrs, expected_status in (
            ("/", None, 200),
            ("/?embed=0", None, 200),
            ("/?embed=1&magic=tok123", None, 200),
            ("/health", None, 200),
            ("/?embed=1", {"Host": "evil.example:8092"}, 403),
        ):
            st, hdrs, _body = dispatch_get(raw_path, req_headers=req_hdrs)
            with self.subTest(handler_denied=(raw_path, expected_status)):
                self.assertEqual(st, expected_status)
                self.assertEqual(hdrs.get("x-frame-options"), "DENY")
                csp = hdrs.get("content-security-policy", "")
                self.assertIn("frame-ancestors 'none'", csp)

        # Harness compatibility (e.g. test_browser_chat.py calls _respond on object.__new__(Handler) without .command)
        for raw_path, expected_xfo in (("/geometry", "SAMEORIGIN"), ("/?embed=1&chat=c1", "SAMEORIGIN"), ("/", "DENY")):
            h_stub = object.__new__(handler_cls)
            h_stub.path = raw_path
            h_stub.wfile = io.BytesIO()
            stub_hdrs = {}
            h_stub.send_response = lambda _code, _msg=None: None
            h_stub.send_header = lambda k, v: stub_hdrs.__setitem__(k.lower(), v)
            h_stub.end_headers = lambda: None
            h_stub._respond(200, "text/html; charset=utf-8", b"<html></html>")
            with self.subTest(stub_without_command=raw_path):
                self.assertEqual(stub_hdrs.get("x-frame-options"), expected_xfo)

        # Explicit non-GET command on real HTTP requests always stays DENY
        for verb in ("POST", "PUT", "DELETE", "HEAD"):
            h_non_get = object.__new__(handler_cls)
            h_non_get.command = verb
            h_non_get.path = "/?embed=1"
            h_non_get.wfile = io.BytesIO()
            non_get_hdrs = {}
            h_non_get.send_response = lambda _code, _msg=None: None
            h_non_get.send_header = lambda k, v, _d=non_get_hdrs: _d.__setitem__(k.lower(), v)
            h_non_get.end_headers = lambda: None
            h_non_get._respond(200, "text/html; charset=utf-8", b"<html></html>")
            with self.subTest(explicit_non_get=verb):
                self.assertEqual(non_get_hdrs.get("x-frame-options"), "DENY")
                self.assertIn("frame-ancestors 'none'", non_get_hdrs.get("content-security-policy", ""))

    def test_service_app_multi_window_joint_project_bus(self):
        from qwen_learning.service import ServiceApp
        from qwen_learning.workflow import Workflow

        wf = Workflow(self.state, client=ScriptedClient(lambda _m, _c: {"content": "ok"}))
        app = ServiceApp(wf, token="svc-tok")
        get_hdrs = {"Host": "127.0.0.1:8092", "X-Qwen-Token": "svc-tok"}
        post_hdrs = {"Host": "127.0.0.1:8092", "Content-Type": "application/json", "X-Qwen-Token": "svc-tok"}

        def post_team(payload):
            st, _ct, raw = app.handle("POST", "/api/team", post_hdrs, json.dumps(payload).encode("utf-8"))
            return st, json.loads(raw)

        # Two floating chat windows join the same joint project (idempotent re-join)
        st1, j1 = post_team({"op": "join_session", "name": "win-alpha", "client_kind": "external_ide", "specialty": "project:alpha"})
        st2, j2 = post_team({"op": "join_session", "name": "win-beta", "client_kind": "external_ide", "specialty": "project:alpha"})
        st1_again, j1_again = post_team({"op": "join_session", "name": "win-alpha", "client_kind": "external_ide", "specialty": "project:alpha"})
        self.assertEqual((st1, st2, st1_again), (200, 200, 200))
        self.assertTrue(j1["created"])
        self.assertTrue(j2["created"])
        self.assertFalse(j1_again["created"])

        # Shared project room channel + bidirectional chat-window handoff
        st_ch, ch = post_team({"op": "create_channel", "channel": "proj-alpha", "topic": "Joint project alpha"})
        self.assertEqual(st_ch, 200)
        self.assertEqual(ch["channel"]["name"], "proj-alpha")

        st_m1, m1 = post_team({
            "op": "send", "from_session": "win-alpha", "channel": "proj-alpha",
            "kind": "handoff", "text": "@win-beta Finished API schema; please wire the chart widget.",
        })
        self.assertEqual(st_m1, 200)
        self.assertIn("win-beta", m1["message"]["mentions"])

        st_m2, m2 = post_team({
            "op": "send", "from_session": "win-beta", "channel": "proj-alpha",
            "kind": "status", "text": "@win-alpha Received! Wiring chart against the schema now.",
        })
        self.assertEqual(st_m2, 200)

        st_feed, _ct, raw_feed = app.handle("GET", "/api/team/feed?channel=proj-alpha&since_seq=0&limit=20", get_hdrs, b"")
        self.assertEqual(st_feed, 200)
        feed = json.loads(raw_feed)
        self.assertEqual(feed["count"], 2)
        self.assertEqual([m["from"] for m in feed["messages"]], ["win-alpha", "win-beta"])
        self.assertEqual([m["kind"] for m in feed["messages"]], ["handoff", "status"])

    def test_roundtable_dynamic_n_seats_topologies_and_validation(self):
        # 2-seat flat roundtable (minimum)
        r2 = team.launch_roundtable(
            self.state, seats=2, topology="flat", provision_instances=False,
        )
        self.assertEqual(r2["topology"], "flat")
        self.assertTrue(r2["allow_peer_chat"])
        self.assertEqual(r2["session_count"], 2)
        self.assertEqual([s["name"] for s in r2["sessions"]], ["facilitator", "architect"])
        self.assertTrue(all(s["role"] == "peer" and s["parent"] is None for s in r2["sessions"]))
        self.assertIn("roundtable", [c["name"] for c in r2["channels"]])

        # 5-seat flat roundtable with opening topic broadcast
        r5 = team.launch_roundtable(
            self.state, seats=5, topology="flat",
            topic="Compare SQLite vs DuckDB for local telemetry",
            provision_instances=False,
        )
        self.assertEqual(r5["session_count"], 5)
        self.assertEqual(r5["roundtable"]["seats"], 5)
        self.assertEqual(r5["roundtable"]["channel"], "roundtable")
        self.assertIsNotNone(r5["roundtable"]["opening_message_id"])
        rt_msgs = team.read_feed(self.state, channel="roundtable", limit=10)
        self.assertEqual(len(rt_msgs), 1)
        self.assertEqual(rt_msgs[0]["to"], "all")
        self.assertEqual(len(rt_msgs[0]["notify"]), 5)
        self.assertIn("Compare SQLite vs DuckDB", rt_msgs[0]["text"])

        # 7-seat hierarchy roundtable creates 1 boss, 2 leads, and 4 workers under the leads
        r7 = team.launch_roundtable(
            self.state, seats=7, topology="hierarchy", provision_instances=False,
        )
        self.assertEqual(r7["topology"], "hierarchy")
        self.assertFalse(r7["allow_peer_chat"])
        roles = [s["role"] for s in r7["sessions"]]
        self.assertEqual(roles.count("boss"), 1)
        self.assertEqual(roles.count("lead"), 2)
        self.assertEqual(roles.count("worker"), 4)
        lead_names = {s["name"] for s in r7["sessions"] if s["role"] == "lead"}
        for s in r7["sessions"]:
            if s["role"] == "worker":
                self.assertIn(s["parent"], lead_names)

        # 12-seat hybrid roundtable (maximum) keeps peer chat enabled and all names unique
        r12 = team.launch_roundtable(
            self.state, seats=12, topology="hybrid", topic="Full 12-seat architecture review",
            provision_instances=False,
        )
        self.assertEqual(r12["session_count"], 12)
        self.assertTrue(r12["allow_peer_chat"])
        names12 = [s["name"] for s in r12["sessions"]]
        self.assertEqual(len(set(names12)), 12)

        # Validation rejects out-of-range, non-integer, boolean, bad topology, and HTML-like topics
        for bad_kwargs in (
            {"seats": 1},
            {"seats": 13},
            {"seats": True},
            {"seats": 3.5},
            {"seats": "abc"},
            {"seats": 4, "topology": "mesh"},
            {"seats": 3, "topic": "<script>alert(1)</script>"},
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    team.launch_roundtable(self.state, provision_instances=False, **bad_kwargs)

    def test_team_api_launch_roundtable_and_persistent_mode_toggle(self):
        client = ScriptedClient(lambda _m, _c: {"content": "I have joined the roundtable and agree on next steps."})
        factory = lambda *_a, **_kw: client
        try:
            # Non-operator cannot launch a roundtable
            code403, _err = team_api.handle_team_post(
                self.state,
                {"op": "launch_roundtable", "seats": 4, "topology": "flat"},
                actor="alice", is_operator=False, client_factory=factory,
            )
            self.assertEqual(code403, 403)

            # Operator launches 4-seat roundtable with topic + start_persistent=True + run_now=True
            code, res = team_api.handle_team_post(
                self.state,
                {
                    "op": "launch_roundtable",
                    "seats": 4,
                    "topology": "flat",
                    "topic": "Plan the multi-window desktop rollout",
                    "start_persistent": True,
                    "run_now": True,
                    "parallel": False,
                },
                actor="operator", is_operator=True, client_factory=factory,
            )
            self.assertEqual(code, 200, res)
            self.assertEqual(res["session_count"], 4)
            self.assertEqual(res["roundtable"]["seats"], 4)
            self.assertTrue(res["runner"]["running"])
            self.assertEqual(res["step"]["acted"], 4)

            # Stopping Persistent Mode via API cleanly flips runner.running to False
            code_stop, stopped = team_api.handle_team_post(
                self.state, {"op": "stop_runner"},
                actor="operator", is_operator=True, client_factory=factory,
            )
            self.assertEqual(code_stop, 200)
            self.assertFalse(stopped["running"])
        finally:
            team_api.handle_team_post(
                self.state, {"op": "stop_runner"},
                actor="operator", is_operator=True, client_factory=factory,
            )

    def test_subagent_spawning_policy_and_limits_in_flat_and_hierarchy_modes(self):
        # 1. Default policy disables agent-initiated subagent spawning
        snap = team.launch_roundtable(self.state, seats=3, topology="flat", provision_instances=False)
        self.assertFalse(snap["allow_subagents"])
        self.assertEqual(snap["max_subagents_per_agent"], team.DEFAULT_MAX_SUBAGENTS_PER_AGENT)
        self.assertEqual(snap["max_sessions"], team.MAX_SESSIONS)
        with self.assertRaisesRegex(ValueError, "subagent spawning is disabled"):
            team.spawn_subagent(self.state, parent_session="architect", name="sub-a1", provision_instance=False)
        with self.assertRaisesRegex(ValueError, "subagent spawning is disabled"):
            team.spawn_session(self.state, name="sub-a1", actor="architect", provision_instance=False)

        # 2. Flat mode: enable subagents (max 2/agent) and enforce per-agent limits atomically
        pol = team.set_subagent_policy(self.state, allow_subagents=True, max_subagents_per_agent=2)
        self.assertTrue(pol["allow_subagents"])
        self.assertEqual(pol["max_subagents_per_agent"], 2)

        s1 = team.spawn_subagent(
            self.state, parent_session="architect", name="sub-a1",
            specialty="Schema helper", provision_instance=False,
        )
        self.assertEqual(s1["session"]["role"], "peer")
        self.assertEqual(s1["session"]["spawned_by"], "architect")
        self.assertIn("roundtable", s1["session"]["channels"])

        # Agent calling spawn_session directly (like harness_team_session) also enforces quota
        s2 = team.spawn_session(
            self.state, name="sub-a2", specialty="API helper",
            actor="architect", provision_instance=False,
        )
        self.assertEqual(s2["session"]["spawned_by"], "architect")

        # 3rd subagent by @architect is atomically refused (2/2 limit)
        with self.assertRaisesRegex(ValueError, "subagent limit"):
            team.spawn_subagent(self.state, parent_session="architect", name="sub-a3", provision_instance=False)

        # Sibling @builder still has its own independent 2-subagent budget
        sb1 = team.spawn_subagent(self.state, parent_session="builder", name="sub-b1", provision_instance=False)
        self.assertEqual(sb1["session"]["spawned_by"], "builder")

        # Removing one subagent frees a slot for @architect
        team.remove_session(self.state, "sub-a1")
        s3 = team.spawn_subagent(self.state, parent_session="architect", name="sub-a3", provision_instance=False)
        self.assertEqual(s3["session"]["name"], "sub-a3")

        # Switching flat -> hierarchy preserves spawned_by parent linkage
        h_snap = team.set_topology(self.state, "hierarchy")
        by_name = {s["name"]: s for s in h_snap["sessions"]}
        self.assertEqual(by_name["sub-a2"]["parent"], "architect")
        self.assertEqual(by_name["architect"]["subagent_count"], 2)

        # 3. Hierarchy mode: boss and workers can spawn bounded subagents + delegate initial task
        team.launch_roundtable(
            self.state, seats=3, topology="hierarchy",
            allow_subagents=True, max_subagents_per_agent=2, provision_instances=False,
        )
        hb = team.spawn_subagent(
            self.state, parent_session="facilitator", name="sub-boss1",
            task_title="Audit latency budget", provision_instance=False,
        )
        self.assertEqual(hb["session"]["role"], "worker")
        self.assertEqual(hb["session"]["parent"], "facilitator")
        self.assertEqual(hb["session"]["tier"], 1)
        self.assertIsNotNone(hb["task"])
        self.assertEqual(hb["task"]["assignee"], "sub-boss1")

        # Worker (tier 1) spawns tier-2 subagent under itself
        hw = team.spawn_subagent(
            self.state, parent_session="architect", name="sub-w1", provision_instance=False,
        )
        self.assertEqual(hw["session"]["parent"], "architect")
        self.assertEqual(hw["session"]["tier"], 2)

        # Agents cannot escalate role to boss
        with self.assertRaisesRegex(ValueError, "boss"):
            team.spawn_session(
                self.state, name="rogue-boss", role="boss",
                actor="architect", provision_instance=False,
            )

        # max_subagents_per_agent == 0 refuses spawning even if allow_subagents=True
        team.set_subagent_policy(self.state, allow_subagents=True, max_subagents_per_agent=0)
        with self.assertRaisesRegex(ValueError, "max_subagents_per_agent is 0"):
            team.spawn_subagent(self.state, parent_session="builder", name="sub-zero", provision_instance=False)

        # Invalid max_subagents_per_agent values rejected
        for bad in (-1, team.MAX_SUBAGENTS_PER_AGENT_CAP + 1, True, 1.5, "two"):
            with self.subTest(bad_max_subagents=bad):
                with self.assertRaises(ValueError):
                    team.set_subagent_policy(self.state, max_subagents_per_agent=bad)

        # 4. Hard total-session cap (MAX_SESSIONS=12) overrides generous per-agent limit
        team.launch_roundtable(
            self.state, seats=11, topology="flat",
            allow_subagents=True, max_subagents_per_agent=5, provision_instances=False,
        )
        team.spawn_subagent(self.state, parent_session="facilitator", name="seat-12", provision_instance=False)
        with self.assertRaisesRegex(ValueError, "team is full"):
            team.spawn_subagent(self.state, parent_session="facilitator", name="seat-13", provision_instance=False)

        # 5. API policy + spawn_subagent endpoints + member role gating
        code403, _ = team_api.handle_team_post(
            self.state, {"op": "set_subagent_policy", "allow_subagents": False},
            actor="alice", is_operator=False,
        )
        self.assertEqual(code403, 403)
        code403_sp, _ = team_api.handle_team_post(
            self.state, {"op": "spawn_subagent", "parent_session": "facilitator"},
            actor="alice", is_operator=False,
        )
        self.assertEqual(code403_sp, 403)

        team.launch_roundtable(self.state, seats=3, topology="flat", provision_instances=False)
        code_pol, res_pol = team_api.handle_team_post(
            self.state, {"op": "set_subagent_policy", "allow_subagents": True, "max_subagents_per_agent": 1},
            actor="operator", is_operator=True,
        )
        self.assertEqual(code_pol, 200)
        self.assertTrue(res_pol["allow_subagents"])
        self.assertEqual(res_pol["max_subagents_per_agent"], 1)
        self.assertIn("runner", res_pol)

        code_sp1, res_sp1 = team_api.handle_team_post(
            self.state, {"op": "spawn_subagent", "parent_session": "facilitator", "name": "api-sub1"},
            actor="operator", is_operator=True,
        )
        self.assertEqual(code_sp1, 200)
        self.assertEqual(res_sp1["session"]["spawned_by"], "facilitator")

        code_sp2, err_sp2 = team_api.handle_team_post(
            self.state, {"op": "spawn_subagent", "parent_session": "facilitator", "name": "api-sub2"},
            actor="operator", is_operator=True,
        )
        self.assertEqual(code_sp2, 400)
        self.assertIn("subagent limit", err_sp2["error"])


if __name__ == "__main__":
    unittest.main()
