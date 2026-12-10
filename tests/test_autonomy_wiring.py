"""Wiring tests: scheduler + agent hierarchy tools are offered and dispatch, and the
model runner bridge drives a client honestly."""
from __future__ import annotations

import json
from pathlib import Path

from qwen_learning import chat_tools
from qwen_learning.agent_runtime_bridge import make_agent_runner, make_schedule_runner, run_model
from qwen_learning.harness_tools import SAFE_KINDS, execute_harness_tool, harness_tools_schema


class _FakeClient:
    def __init__(self, reply: str = "done: 42") -> None:
        self.reply = reply
        self.calls: list[list[dict]] = []

    def chat(self, messages, **kwargs):
        self.calls.append(messages)
        return {"choices": [{"message": {"content": self.reply}}]}


class _FakeWorkflow:
    def __init__(self, client) -> None:
        self.client = client


def test_scheduler_and_hierarchy_tools_are_offered() -> None:
    names = {s["function"]["name"] for s in harness_tools_schema()}
    for full in ("harness_schedule_create", "harness_schedule_list", "harness_schedule_cancel",
                 "harness_schedule_history", "harness_agent_spawn", "harness_agent_tree",
                 "harness_agent_delegate", "harness_agent_message", "harness_agent_control",
                 "harness_board_post", "harness_board_read"):
        assert full in names
        short = full[len("harness_"):]
        assert short in SAFE_KINDS
        assert short in chat_tools.MEMBER_KINDS


def test_spawn_delegate_and_board_through_harness(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    client = _FakeClient("research summary: primes are infinite")
    wf = _FakeWorkflow(client)
    spawned = execute_harness_tool("harness_agent_spawn",
                                   {"name": "researcher", "role": "research lead",
                                    "system_prompt": "Be precise."},
                                   state_dir=state, memory=None, workflow=wf)
    assert spawned.get("ok") is True, spawned
    agent = spawned.get("agent") or {}
    agent_id = agent.get("id")
    assert agent_id
    assert spawned.get("window_event", {}).get("kind") == "agent_hierarchy"

    delegated = execute_harness_tool("harness_agent_delegate",
                                     {"agent_id": agent_id, "task": "Summarize primes", "wait": True},
                                     state_dir=state, memory=None, workflow=wf)
    assert delegated.get("ok") is True, delegated
    assert client.calls, "the delegated task must reach the live model client"
    assert "researcher" in client.calls[-1][0]["content"]

    posted = execute_harness_tool("harness_board_post", {"text": "@researcher great work"},
                                  state_dir=state, memory=None, workflow=wf)
    assert posted.get("ok") is True, posted


def test_schedule_create_through_harness(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    created = execute_harness_tool("harness_schedule_create",
                                   {"name": "check news", "prompt": "Summarize news", "delay_seconds": 60},
                                   state_dir=state, memory=None)
    assert created.get("ok") is True, created
    listed = execute_harness_tool("harness_schedule_list", {}, state_dir=state, memory=None)
    assert listed.get("ok") is True
    assert json.dumps(listed).count("check news") >= 1


def test_runner_bridge_reports_errors_honestly() -> None:
    assert run_model(None, "sys", "hi")["ok"] is False
    empty = run_model(_FakeClient(""), "sys", "hi")
    assert empty["ok"] is False and "empty" in empty["error"]
    ok = run_model(_FakeClient("fine"), "sys", "hi")
    assert ok == {"ok": True, "output": "fine"}
    sched = make_schedule_runner(_FakeClient("news digest"))({"name": "n", "prompt": "p"})
    assert sched["output"] == "news digest"
    agent = make_agent_runner(_FakeClient("x"))({"name": "a", "role": "r", "system_prompt": "s"},
                                                "task", [{"from_agent_id": "boss", "content": "hello"}])
    assert agent["ok"] is True
