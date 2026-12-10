"""Comprehensive CPU-only tests for Model-Callable Subagent Spawning, Persistent
Multi-Level Agent Hierarchies, UI Window Events, and Shared Swarm Message Board.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from qwen_learning import agent_hierarchy as ah
from qwen_learning.agent_hierarchy import (
    AGENT_HIERARCHY_SAFE_KINDS,
    AGENT_HIERARCHY_TOOL_NAMES,
    AgentHierarchyManager,
    AgentHierarchyStore,
    AgentNode,
    MAX_HIERARCHY_DEPTH,
    MAX_PERSISTENT_AGENTS,
    WINDOW_EVENT_KIND,
    WINDOW_EVENT_SCHEMA,
    chat_with_agent,
    control_agent,
    delegate_task,
    dispatch_agent_hierarchy_tool,
    get_agent_hierarchy_tool_schemas,
    get_hierarchy_tree,
    get_swarm_overview,
    get_swarm_plan,
    post_board_message,
    read_agent_inbox,
    read_board_messages,
    restore_persistent_agents,
    send_agent_message,
    set_swarm_plan,
    spawn_agent,
    wait_for_agent,
)


def test_pure_stdlib_zero_heavy_imports_and_strict_lf() -> None:
    """Verify isolated import loads zero heavy ML frameworks, zero env tokens, and CR=0."""
    repo_root = Path(__file__).resolve().parents[1]
    mod_path = repo_root / "qwen_learning" / "agent_hierarchy.py"
    test_path = Path(__file__).resolve()

    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p}"
        env_prefix = "HELIX" + "_"
        assert env_prefix.encode("utf-8") not in raw, f"Unregistered env token found in {p}"

    code = (
        "import ast, importlib.util, pathlib, sys\n"
        "p = pathlib.Path('qwen_learning/agent_hierarchy.py').resolve()\n"
        "tree = ast.parse(p.read_text(encoding='utf-8'))\n"
        "for node in ast.walk(tree):\n"
        "    if isinstance(node, ast.Import):\n"
        "        for alias in node.names:\n"
        "            top = alias.name.split('.')[0]\n"
        "            assert top in sys.stdlib_module_names, f'Non-stdlib import: {top}'\n"
        "    elif isinstance(node, ast.ImportFrom):\n"
        "        assert node.level == 0 and node.module, f'Relative import: {ast.dump(node)}'\n"
        "        top = node.module.split('.')[0]\n"
        "        assert top in sys.stdlib_module_names, f'Non-stdlib from-import: {top}'\n"
        "spec = importlib.util.spec_from_file_location('agent_hierarchy_isolated', str(p))\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['agent_hierarchy_isolated'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "heavy = {'torch', 'numpy', 'scipy', 'triton', 'transformers'}\n"
        "loaded = sorted(m for m in heavy if m in sys.modules)\n"
        "assert not loaded, f'Heavy modules imported: {loaded}'\n"
        "assert len(mod.get_agent_hierarchy_tool_schemas()) == 7\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess stdlib check failed:\n{proc.stderr}"


def test_three_level_nested_hierarchy_and_scoped_capabilities(tmp_path: Path) -> None:
    """Test 3-level nested tree (manager -> lead -> worker), capabilities, and dual Manager calls."""
    mgr_res = spawn_agent(
        tmp_path,
        name="eng-manager",
        role="manager",
        system_prompt="Coordinate engineering leads.",
        capabilities={
            "allowed_tools": ["harness_agent_spawn", "harness_agent_delegate"],
            "library_section": "Architecture",
            "can_spawn_children": True,
            "schedules": ["daily-standup"],
        },
        memory_notes="Q4 objective: ship hierarchy v1",
    )
    assert mgr_res["ok"] is True
    assert "error" not in mgr_res
    manager_id = mgr_res["agent"]["id"]

    manager = AgentHierarchyManager(tmp_path)
    lead_res = manager.spawn_agent(
        name="systems-lead",
        role="lead",
        system_prompt="Own backend modules.",
        parent_id=manager_id,
        capabilities={
            "allowed_tools": ["harness_library_recall"],
            "library_section": "Backend",
            "can_spawn_children": True,
        },
    )
    lead_id = lead_res["agent"]["id"]

    worker_res = AgentHierarchyManager.spawn_agent(
        tmp_path,
        name="impl-worker",
        role="worker",
        system_prompt="Implement assigned leaf tasks.",
        parent_id=lead_id,
        capabilities={
            "allowed_tools": ["solve_polynomial_roots"],
            "library_section": "Backend",
            "can_spawn_children": False,
        },
    )
    worker_id = worker_res["agent"]["id"]

    tree_res = get_hierarchy_tree(tmp_path)
    assert tree_res["ok"] is True
    assert tree_res["summary"]["total_agents"] == 3
    assert tree_res["summary"]["persistent_agents"] == 3
    assert tree_res["summary"]["max_depth"] == 3

    roots = tree_res["roots"]
    assert len(roots) == 1
    r0 = roots[0]
    assert r0["id"] == manager_id
    assert r0["depth"] == 1
    assert r0["children_ids"] == [lead_id]
    assert r0["capabilities"]["library_section"] == "Architecture"
    assert r0["capabilities"]["schedules"] == ["daily-standup"]

    c0 = r0["children"][0]
    assert c0["id"] == lead_id
    assert c0["depth"] == 2
    assert c0["parent_id"] == manager_id
    assert c0["children_ids"] == [worker_id]

    g0 = c0["children"][0]
    assert g0["id"] == worker_id
    assert g0["depth"] == 3
    assert g0["parent_id"] == lead_id
    assert g0["capabilities"]["can_spawn_children"] is False

    # Subtree query rooted at lead
    sub_tree = get_hierarchy_tree(tmp_path, root_id="systems-lead")
    assert sub_tree["summary"]["total_agents"] == 2
    assert sub_tree["tree"]["root"]["id"] == lead_id
    assert "eng-manager" in tree_res["text_tree"]
    assert "impl-worker" in tree_res["text_tree"]

    # Worker has can_spawn_children=False -> spawning child under worker is rejected
    with pytest.raises(ValueError, match="can_spawn_children=False"):
        spawn_agent(tmp_path, name="forbidden-subworker", role="worker", parent_id=worker_id)


def test_cycle_guard_depth_guard_and_max_persistent_cap(tmp_path: Path) -> None:
    """Verify strict cycle detection, max depth=8 enforcement, and max=64 persistent agents."""
    # 1. Self-parent cycle at creation
    with pytest.raises(ValueError, match="Cycle detected"):
        spawn_agent(tmp_path, name="self-loop", agent_id="node-a", parent_id="node-a")

    with pytest.raises(ValueError, match="Cycle detected"):
        AgentNode(id="self1", name="self1", parent_id="self1")

    # 2. Build 8-level chain (depths 1..8) -> allowed; depth 9 -> rejected
    chain_ids: list[str] = []
    cur_parent: str | None = None
    for lvl in range(1, MAX_HIERARCHY_DEPTH + 1):
        res = spawn_agent(
            tmp_path,
            name=f"level-{lvl}",
            role="lead" if lvl < MAX_HIERARCHY_DEPTH else "worker",
            parent_id=cur_parent,
        )
        cur_parent = res["agent"]["id"]
        chain_ids.append(cur_parent)

    tree = get_hierarchy_tree(tmp_path)
    assert tree["summary"]["max_depth"] == MAX_HIERARCHY_DEPTH

    with pytest.raises(ValueError, match="Maximum hierarchy depth"):
        spawn_agent(tmp_path, name="level-9-overflow", parent_id=chain_ids[-1])

    # 3. Cycle prevention on reparenting ancestor under its own descendant
    store = AgentHierarchyStore(tmp_path)
    with pytest.raises(ValueError, match="Cycle detected"):
        store.reparent_agent(chain_ids[0], chain_ids[2])

    with pytest.raises(ValueError, match="Cycle detected"):
        control_agent(tmp_path, agent_id=chain_ids[1], action="reparent", new_parent_id=chain_ids[4])

    # 4. Subtree reparenting depth overflow: moving a 3-node chain under depth-7 node -> depth 10 > 8
    branch_root = spawn_agent(tmp_path, name="branch-1")["agent"]["id"]
    branch_mid = spawn_agent(tmp_path, name="branch-2", parent_id=branch_root)["agent"]["id"]
    spawn_agent(tmp_path, name="branch-3", parent_id=branch_mid)
    with pytest.raises(ValueError, match="Maximum hierarchy depth"):
        store.reparent_agent(branch_root, chain_ids[6])  # depth 7 + 3 levels -> depth 10

    # 5. Corrupt cycle injected directly on disk is caught on load_agents()
    corrupt_dir = tmp_path / "corrupt_state"
    c_store = AgentHierarchyStore(corrupt_dir)
    a1 = spawn_agent(corrupt_dir, name="a1", agent_id="a1")["agent"]["id"]
    a2 = spawn_agent(corrupt_dir, name="a2", agent_id="a2", parent_id=a1)["agent"]["id"]
    raw_json = json.loads(c_store.agents_path.read_text(encoding="utf-8"))
    raw_json["agents"]["a1"]["parent_id"] = a2
    c_store.agents_path.write_text(json.dumps(raw_json), encoding="utf-8")
    with pytest.raises(ValueError, match="Cycle detected"):
        c_store.load_agents()

    # 6. Max 64 persistent agents cap (while non-persistent ephemeral agents still work)
    cap_dir = tmp_path / "cap_state"
    for idx in range(MAX_PERSISTENT_AGENTS):
        spawn_agent(cap_dir, name=f"persist-{idx}", persistent=True)
    with pytest.raises(ValueError, match="Maximum persistent agents"):
        spawn_agent(cap_dir, name="persist-overflow", persistent=True)

    ephemeral = spawn_agent(cap_dir, name="ephemeral-helper", persistent=False)
    assert ephemeral["ok"] is True
    assert ephemeral["agent"]["persistent"] is False


def test_persistence_across_restart_and_restore_persistent_agents(tmp_path: Path) -> None:
    """Verify persistent agents, scratchpad memory_notes, paused state survive reload,
    stale 'running' resets to 'idle', and transient agents are pruned cleanly."""
    root_id = spawn_agent(
        tmp_path,
        name="persist-boss",
        role="manager",
        persistent=True,
        memory_notes="Root note: survive reboot",
    )["agent"]["id"]

    stale_worker_id = spawn_agent(
        tmp_path,
        name="stale-runner",
        role="worker",
        parent_id=root_id,
        persistent=True,
        memory_notes="Checkpoint step 42",
    )["agent"]["id"]

    paused_worker_id = spawn_agent(
        tmp_path,
        name="paused-specialist",
        role="worker",
        parent_id=root_id,
        persistent=True,
    )["agent"]["id"]
    control_agent(tmp_path, agent_id=paused_worker_id, action="pause")

    temp_mid_id = spawn_agent(
        tmp_path,
        name="ephemeral-lead",
        role="lead",
        parent_id=root_id,
        persistent=False,
    )["agent"]["id"]

    grandchild_persist_id = spawn_agent(
        tmp_path,
        name="promoted-grandchild",
        role="worker",
        parent_id=temp_mid_id,
        persistent=True,
    )["agent"]["id"]

    # Simulate an abrupt server crash while stale_worker was mid-run
    store = AgentHierarchyStore(tmp_path)
    agents = store.load_agents()
    agents[stale_worker_id].status = "running"
    agents[stale_worker_id].run_count = 3
    agents[stale_worker_id].last_result = {"partial": "ok"}
    store.save_agents(agents)

    # Fresh reload on restart
    restored = restore_persistent_agents(tmp_path)
    assert restored["ok"] is True
    assert restored["restored_count"] == 4
    assert restored["reset_running_count"] == 1
    assert restored["reset_running_ids"] == [stale_worker_id]
    assert restored["pruned_ephemeral_count"] == 1
    assert restored["pruned_ephemeral_ids"] == [temp_mid_id]

    fresh_store = AgentHierarchyStore(tmp_path)
    reloaded = fresh_store.load_agents()
    assert set(reloaded.keys()) == {
        root_id,
        stale_worker_id,
        paused_worker_id,
        grandchild_persist_id,
    }
    assert reloaded[stale_worker_id].status == "idle"
    assert reloaded[stale_worker_id].memory_notes == "Checkpoint step 42"
    assert reloaded[stale_worker_id].run_count == 3
    assert reloaded[stale_worker_id].last_result == {"partial": "ok"}
    assert reloaded[paused_worker_id].status == "paused"
    # Persistent grandchild whose parent was ephemeral was cleanly promoted to root_id
    assert reloaded[grandchild_persist_id].parent_id == root_id
    assert grandchild_persist_id in reloaded[root_id].children_ids


def test_task_delegation_nested_spawning_and_report_up_to_parent(tmp_path: Path) -> None:
    """Test sync & async delegation, nested child delegation inside runner_fn, and parent inbox report-up."""
    mgr = AgentHierarchyManager(tmp_path)
    boss_id = mgr.spawn_agent(name="chief", role="manager")["agent"]["id"]
    lead_id = mgr.spawn_agent(name="team-lead", role="lead", parent_id=boss_id)["agent"]["id"]

    def nested_runner(node: AgentNode, task: str, inbox: list[dict[str, Any]]) -> Any:
        # Both attribute and dict access work on AgentNode
        assert node.name == node["name"]
        if node.role == "lead" and node.capabilities.get("can_spawn_children"):
            child = spawn_agent(
                tmp_path,
                name="sub-analyst",
                role="worker",
                parent_id=node.id,
            )["agent"]
            sub_res = delegate_task(
                tmp_path,
                agent_id=child["id"],
                task=f"Subtask of ({task})",
                wait=True,
                runner_fn=nested_runner,
            )
            node.memory_notes = f"Delegated to {child['name']}"
            return f"Lead synthesized: {sub_res['result']}"
        return f"Worker solved: {task} (seen_inbox={len(inbox)})"

    out = delegate_task(
        tmp_path,
        agent_id=lead_id,
        task="Audit latency pipeline",
        wait=True,
        runner_fn=nested_runner,
    )
    assert out["ok"] is True
    assert "Lead synthesized: Worker solved: Subtask of (Audit latency pipeline)" in out["result"]

    # Verify nested child link on lead was preserved after lead's runner_fn finished!
    store = AgentHierarchyStore(tmp_path)
    lead_after = store.get_agent(lead_id)
    assert lead_after is not None
    assert len(lead_after.children_ids) == 1
    assert lead_after.run_count == 1
    assert lead_after.memory_notes == "Delegated to sub-analyst"

    # Verify automatic report-up: lead's inbox has worker's completion report,
    # and boss's inbox has lead's completion report!
    lead_inbox = read_agent_inbox(tmp_path, agent_id=lead_id)
    assert any(m["kind"] == "task_result" and "sub-analyst" in m["content"] for m in lead_inbox["messages"])

    boss_inbox = read_agent_inbox(tmp_path, agent_id=boss_id)
    assert any(m["kind"] == "task_result" and "team-lead" in m["content"] for m in boss_inbox["messages"])

    # Verify runs.jsonl captured both runs
    runs = store.read_runs()
    assert len(runs) == 2
    assert all(r["status"] == "completed" for r in runs)

    # Test asynchronous background delegation (wait=False) + wait_for_agent
    gate = threading.Event()

    def slow_bg_runner(node: AgentNode, task: str, inbox: list[dict[str, Any]]) -> str:
        gate.wait(timeout=2.0)
        return f"Async done: {task}"

    bg_worker_id = spawn_agent(tmp_path, name="async-worker", parent_id=boss_id)["agent"]["id"]
    bg_res = delegate_task(
        tmp_path,
        agent_id=bg_worker_id,
        task="Background indexing",
        wait=False,
        runner_fn=slow_bg_runner,
    )
    assert bg_res["ok"] is True
    assert bg_res["status"] == "running"
    gate.set()
    assert wait_for_agent(tmp_path, bg_worker_id, timeout_s=5.0) is True
    finished_worker = store.get_agent(bg_worker_id)
    assert finished_worker is not None
    assert finished_worker.status == "idle"
    assert finished_worker.last_result == "Async done: Background indexing"


def test_inter_agent_messaging_and_live_agent_chat_transcript(tmp_path: Path) -> None:
    """Test parent/child/sibling messaging bus and persistent chat_with_agent UI turns."""
    boss_id = spawn_agent(tmp_path, name="director", role="manager")["agent"]["id"]
    w1_id = spawn_agent(tmp_path, name="coder", role="worker", parent_id=boss_id)["agent"]["id"]
    w2_id = spawn_agent(tmp_path, name="reviewer", role="verifier", parent_id=boss_id)["agent"]["id"]

    # Sibling-to-sibling message + broadcast
    m1 = send_agent_message(
        tmp_path,
        from_agent_id="coder",
        to_agent_id="reviewer",
        content="Ready for review on commit abc123",
        kind="review_request",
    )
    assert m1["ok"] is True
    send_agent_message(
        tmp_path,
        from_agent_id=boss_id,
        to_agent_id="all",
        content="Code freeze at 18:00 UTC",
        kind="announcement",
    )

    rev_inbox = read_agent_inbox(tmp_path, agent_id=w2_id)
    assert rev_inbox["count"] == 2
    assert rev_inbox["messages"][0]["content"] == "Ready for review on commit abc123"
    assert rev_inbox["messages"][1]["content"] == "Code freeze at 18:00 UTC"

    # Direct user <-> agent chat persisted in messages.jsonl and exposed in window_event
    def chat_runner(node: AgentNode, msg: str, history: list[dict[str, Any]]) -> str:
        return f"Hello from {node.name}! You asked: {msg} (history_len={len(history)})"

    chat1 = chat_with_agent(
        tmp_path,
        agent_id=w1_id,
        user_message="What is your current focus?",
        runner_fn=chat_runner,
    )
    assert chat1["ok"] is True
    assert "Hello from coder!" in chat1["reply"]
    assert any(m["kind"] == "user_chat" for m in chat1["messages"])
    assert any(m["kind"] == "agent_reply" for m in chat1["messages"])

    # Verify window_event carries click-to-chat transcript per agent across reload
    we = chat1["window_event"]
    assert we["schema"] == WINDOW_EVENT_SCHEMA
    assert we["kind"] == WINDOW_EVENT_KIND
    coder_entry = next(a for a in we["agents"] if a["id"] == w1_id)
    kinds = [m["kind"] for m in coder_entry["messages"]]
    assert "user_chat" in kinds
    assert "agent_reply" in kinds


def test_shared_swarm_board_mentions_and_swarm_overview_plan(tmp_path: Path) -> None:
    """Test board.jsonl #seq ordering, @mention & @all inbox routing, and plan.json overview."""
    lead_id = spawn_agent(tmp_path, name="kernel-lead", role="lead")["agent"]["id"]
    qa_id = spawn_agent(tmp_path, name="qa-bot", role="verifier", parent_id=lead_id)["agent"]["id"]
    stopped_id = spawn_agent(tmp_path, name="retired-bot", role="worker", parent_id=lead_id)["agent"]["id"]
    control_agent(tmp_path, agent_id=stopped_id, action="stop")

    p1 = post_board_message(
        tmp_path,
        text="Kickoff: @kernel-lead. please coordinate with @qa-bot!",
        agent_id="coordinator",
    )
    assert p1["ok"] is True
    assert p1["seq"] == 1
    assert p1["post"]["mentions"] == ["kernel-lead", "qa-bot"]
    assert set(p1["notified_agent_ids"]) == {lead_id, qa_id}

    p2 = post_board_message(
        tmp_path,
        text="@all [status] Phase 1 green across all active workers.",
        agent_id=lead_id,
    )
    assert p2["seq"] == 2
    # Sender (lead_id) and stopped agent (stopped_id) are NOT spammed by @all
    assert p2["notified_agent_ids"] == [qa_id]

    qa_inbox = read_agent_inbox(tmp_path, agent_id=qa_id)
    board_notifs = [m for m in qa_inbox["messages"] if m["kind"] == "board_mention"]
    assert len(board_notifs) == 2
    assert "[Board #1]" in board_notifs[0]["content"]
    assert "[Board #2]" in board_notifs[1]["content"]

    page1 = read_board_messages(tmp_path, since=0, limit=1)
    assert page1["head"] == 2
    assert [m["seq"] for m in page1["messages"]] == [1]
    page2 = read_board_messages(tmp_path, since=1, limit=10)
    assert [m["seq"] for m in page2["messages"]] == [2]

    plan_res = set_swarm_plan(
        tmp_path,
        goal="Ship Wave 49 Persistent Hierarchies",
        threads=["store-persistence", "ui-window-event"],
        tasks=[{"title": "Implement board.jsonl", "status": "done"}],
    )
    assert plan_res["ok"] is True
    assert get_swarm_plan(tmp_path)["goal"] == "Ship Wave 49 Persistent Hierarchies"

    overview = get_swarm_overview(tmp_path)
    assert overview["ok"] is True
    assert overview["plan"]["goal"] == "Ship Wave 49 Persistent Hierarchies"
    assert overview["board"]["head"] == 2
    assert len(overview["roster"]) == 2  # excludes stopped_id by default
    assert len(overview["window_event"]["board"]) == 2
    assert overview["window_event"]["plan"]["goal"] == "Ship Wave 49 Persistent Hierarchies"


def test_pause_resume_cascade_stop_and_cascade_delete(tmp_path: Path) -> None:
    """Verify pause blocks tasks, resume unblocks, and cascade stop/delete cleans subtrees."""
    m_id = spawn_agent(tmp_path, name="mgr", role="manager")["agent"]["id"]
    l_id = spawn_agent(tmp_path, name="lead", role="lead", parent_id=m_id)["agent"]["id"]
    w_id = spawn_agent(tmp_path, name="worker", role="worker", parent_id=l_id)["agent"]["id"]

    # Pause subtree rooted at lead
    p_res = control_agent(tmp_path, agent_id=l_id, action="pause", cascade=True)
    assert set(p_res["affected_ids"]) == {l_id, w_id}

    with pytest.raises(ValueError, match="paused"):
        delegate_task(tmp_path, agent_id=w_id, task="Should be blocked", wait=True)

    with pytest.raises(ValueError, match="paused"):
        chat_with_agent(tmp_path, agent_id=l_id, user_message="Are you paused?")

    # Resume subtree
    control_agent(tmp_path, agent_id=l_id, action="resume", cascade=True)
    ok_run = delegate_task(tmp_path, agent_id=w_id, task="Now allowed", wait=True)
    assert ok_run["ok"] is True

    # Non-cascade delete on node with children must fail safely
    with pytest.raises(ValueError, match="cascade=True"):
        control_agent(tmp_path, agent_id=l_id, action="delete", cascade=False)

    # Cascade stop on lead stops lead + worker, leaving mgr idle
    stop_res = control_agent(tmp_path, agent_id=l_id, action="stop", cascade=True)
    assert set(stop_res["affected_ids"]) == {l_id, w_id}
    active_tree = get_hierarchy_tree(tmp_path, include_stopped=False)
    assert active_tree["summary"]["total_agents"] == 1
    full_tree = get_hierarchy_tree(tmp_path, include_stopped=True)
    assert full_tree["summary"]["total_agents"] == 3

    # Cascade delete removes lead + worker and cleans mgr.children_ids
    del_res = control_agent(tmp_path, agent_id=l_id, action="delete", cascade=True)
    assert set(del_res["affected_ids"]) == {l_id, w_id}
    mgr_node = AgentHierarchyStore(tmp_path).get_agent(m_id)
    assert mgr_node is not None
    assert mgr_node.children_ids == []


def test_openai_tool_schemas_and_dispatcher_roundtrip(tmp_path: Path) -> None:
    """Validate all 7 OpenAI tool schemas and full dispatcher roundtrip including window_event."""
    schemas = get_agent_hierarchy_tool_schemas()
    names = [s["function"]["name"] for s in schemas]
    assert tuple(names) == AGENT_HIERARCHY_TOOL_NAMES
    assert len(AGENT_HIERARCHY_SAFE_KINDS) == 7

    for schema in schemas:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert isinstance(fn["description"], str) and len(fn["description"]) > 15
        params = fn["parameters"]
        assert params["type"] == "object"
        assert isinstance(params["properties"], dict)
        assert isinstance(params["required"], list)

    # 1. harness_agent_spawn (with initial_task + JSON string arguments)
    r_spawn = dispatch_agent_hierarchy_tool(
        "harness_agent_spawn",
        json.dumps({
            "name": "research-chief",
            "role": "manager",
            "system_prompt": "Lead research.",
            "initial_task": "Draft research charter",
        }),
        state_dir=tmp_path,
    )
    assert r_spawn["ok"] is True
    assert "error" not in r_spawn
    assert r_spawn["agent"]["run_count"] == 1
    assert r_spawn["window_event"]["schema"] == WINDOW_EVENT_SCHEMA
    assert r_spawn["window_event"]["kind"] == WINDOW_EVENT_KIND
    chief_id = r_spawn["agent"]["id"]

    r_child = dispatch_agent_hierarchy_tool(
        "harness_agent_spawn",
        {"name": "math-prover", "role": "worker", "parent_id": "research-chief"},
        state_dir=tmp_path,
    )
    assert r_child["ok"] is True
    prover_id = r_child["agent"]["id"]

    # 2. harness_agent_delegate
    r_del = dispatch_agent_hierarchy_tool(
        "harness_agent_delegate",
        {"agent_id": "math-prover", "task": "Verify lemma 4"},
        state_dir=tmp_path,
        runner_fn=lambda node, task, inbox: f"Proved by {node.name}: {task}",
    )
    assert r_del["ok"] is True
    assert "error" not in r_del
    assert r_del["result"] == "Proved by math-prover: Verify lemma 4"
    assert r_del["window_event"]["kind"] == WINDOW_EVENT_KIND

    # 3. harness_agent_message (send, inbox, chat)
    r_send = dispatch_agent_hierarchy_tool(
        "harness_agent_message",
        {"op": "send", "from_agent_id": chief_id, "to_agent_id": prover_id, "content": "Great proof!"},
        state_dir=tmp_path,
    )
    assert r_send["ok"] is True

    r_inbox = dispatch_agent_hierarchy_tool(
        "harness_agent_message",
        {"op": "inbox", "agent_id": prover_id},
        state_dir=tmp_path,
    )
    assert r_inbox["ok"] is True
    assert any("Great proof!" in m["content"] for m in r_inbox["messages"])

    r_chat = dispatch_agent_hierarchy_tool(
        "harness_agent_message",
        {"op": "chat", "agent_id": prover_id, "content": "Explain step 2"},
        state_dir=tmp_path,
    )
    assert r_chat["ok"] is True
    assert "window_event" in r_chat

    # 4. harness_board_post & harness_board_read
    r_bpost = dispatch_agent_hierarchy_tool(
        "harness_board_post",
        {"text": "@math-prover check theorem 9", "agent_id": "research-chief"},
        state_dir=tmp_path,
    )
    assert r_bpost["ok"] is True
    assert r_bpost["seq"] == 1

    r_bread = dispatch_agent_hierarchy_tool(
        "harness_board_read",
        {"since": 0, "limit": 10},
        state_dir=tmp_path,
    )
    assert r_bread["ok"] is True
    assert r_bread["head"] == 1
    assert len(r_bread["messages"]) == 1

    # 5. harness_agent_tree (with plan update)
    r_tree = dispatch_agent_hierarchy_tool(
        "harness_agent_tree",
        {"goal": "Prove all lemmas", "threads": ["algebra"], "tasks": ["lemma-4"]},
        state_dir=tmp_path,
    )
    assert r_tree["ok"] is True
    assert r_tree["plan"]["goal"] == "Prove all lemmas"
    assert r_tree["window_event"]["plan"]["goal"] == "Prove all lemmas"
    assert len(r_tree["window_event"]["board"]) == 1

    # 6. harness_agent_control (update_notes + pause + error handling on unknown tool)
    r_notes = dispatch_agent_hierarchy_tool(
        "harness_agent_control",
        {"agent_id": prover_id, "action": "update_notes", "memory_notes": "Lemma 4 QED"},
        state_dir=tmp_path,
    )
    assert r_notes["ok"] is True
    assert r_notes["agent"]["memory_notes"] == "Lemma 4 QED"

    r_bad = dispatch_agent_hierarchy_tool("harness_unknown_xyz", {}, state_dir=tmp_path)
    assert r_bad["ok"] is False
    assert "error" in r_bad


def test_multithreaded_concurrent_spawns_board_and_delegations(tmp_path: Path) -> None:
    """Stress thread-safe atomic persistence under 8 concurrent workers."""
    root_id = spawn_agent(tmp_path, name="root-coord", role="manager")["agent"]["id"]
    errors: list[Exception] = []

    def worker_fn(idx: int) -> None:
        try:
            sp = spawn_agent(
                tmp_path,
                name=f"concurrent-w{idx}",
                role="worker",
                parent_id=root_id,
            )
            wid = sp["agent"]["id"]
            post_board_message(
                tmp_path,
                text=f"@root-coord Worker {idx} online",
                agent_id=wid,
            )
            delegate_task(
                tmp_path,
                agent_id=wid,
                task=f"Compute slice {idx}",
                wait=True,
                runner_fn=lambda n, t, ib: f"{n.name}:{t}",
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker_fn, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors, f"Concurrent errors: {errors}"
    tree = get_hierarchy_tree(tmp_path)
    assert tree["summary"]["total_agents"] == 9
    board = read_board_messages(tmp_path, since=0, limit=20)
    assert board["head"] == 8
    assert [m["seq"] for m in board["messages"]] == list(range(1, 9))


def test_runner_error_recovery_timeout_and_background_initial_task(tmp_path: Path) -> None:
    """Verify runner exceptions reset status to idle, report task_error to parent, and clean up tmp files."""
    boss_id = spawn_agent(tmp_path, name="resilient-boss", role="manager")["agent"]["id"]

    # Background initial_task on spawn
    bg_gate = threading.Event()
    bg_spawn = spawn_agent(
        tmp_path,
        name="boot-worker",
        role="worker",
        parent_id=boss_id,
        initial_task="Warm up cache",
        background=True,
        runner_fn=lambda n, t, ib: (bg_gate.wait(timeout=2.0), f"Booted:{t}")[1],
    )
    assert bg_spawn["ok"] is True
    boot_id = bg_spawn["agent"]["id"]
    bg_gate.set()
    assert wait_for_agent(tmp_path, boot_id, timeout_s=5.0) is True
    assert AgentHierarchyStore(tmp_path).get_agent(boot_id).last_result == "Booted:Warm up cache"

    # Failing runner_fn -> resets status to idle, logs error run, notifies parent inbox
    def failing_runner(node: AgentNode, task: str, inbox: list[dict[str, Any]]) -> str:
        raise RuntimeError("Simulated downstream failure")

    err_res = delegate_task(
        tmp_path,
        agent_id=boot_id,
        task="Trigger failure",
        wait=True,
        runner_fn=failing_runner,
    )
    assert err_res["ok"] is False
    assert "RuntimeError: Simulated downstream failure" in err_res["error"]
    after_err = AgentHierarchyStore(tmp_path).get_agent(boot_id)
    assert after_err is not None
    assert after_err.status == "idle"
    boss_inbox = read_agent_inbox(tmp_path, agent_id=boss_id)
    assert any(m["kind"] == "task_error" for m in boss_inbox["messages"])

    # Timeout handling when wait=True and runner exceeds timeout_s
    slow_gate = threading.Event()
    slow_id = spawn_agent(tmp_path, name="slow-worker", parent_id=boss_id)["agent"]["id"]
    to_res = delegate_task(
        tmp_path,
        agent_id=slow_id,
        task="Long computation",
        wait=True,
        timeout_s=0.05,
        runner_fn=lambda n, t, ib: (slow_gate.wait(timeout=2.0), "finished-eventually")[1],
    )
    assert to_res["ok"] is False
    assert to_res.get("timed_out") is True
    slow_gate.set()
    assert wait_for_agent(tmp_path, slow_id, timeout_s=5.0) is True

    # Verify all 5 expected persistence files exist with zero leftover .tmp files
    set_swarm_plan(tmp_path, goal="Check disk files")
    post_board_message(tmp_path, text="Disk check post")
    h_dir = tmp_path / "agent_hierarchy"
    expected_files = {"agents.json", "messages.jsonl", "runs.jsonl", "board.jsonl", "plan.json"}
    actual_files = {p.name for p in h_dir.iterdir()}
    assert expected_files.issubset(actual_files)
    assert not [name for name in actual_files if ".tmp" in name]


def test_dispatcher_lifecycle_restore_and_reparent_actions(tmp_path: Path) -> None:
    """Exercise restore, reparent, agent_chat, and swarm_plan via dispatch_agent_hierarchy_tool."""
    a_id = dispatch_agent_hierarchy_tool(
        "agent_spawn",
        {"name": "alpha", "role": "manager"},
        state_dir=tmp_path,
    )["agent"]["id"]
    b_id = dispatch_agent_hierarchy_tool(
        "agent_spawn",
        {"name": "beta", "role": "lead"},
        state_dir=tmp_path,
    )["agent"]["id"]

    rep = dispatch_agent_hierarchy_tool(
        "harness_agent_control",
        {"agent_id": b_id, "action": "reparent", "new_parent_id": a_id},
        state_dir=tmp_path,
    )
    assert rep["ok"] is True
    assert rep["agent"]["parent_id"] == a_id

    chat = dispatch_agent_hierarchy_tool(
        "harness_agent_chat",
        {"agent_id": b_id, "user_message": "Status report?"},
        state_dir=tmp_path,
    )
    assert chat["ok"] is True
    assert "beta" in chat["reply"]

    plan_set = dispatch_agent_hierarchy_tool(
        "harness_swarm_plan",
        {"goal": "Unify hierarchy", "threads": ["t1"], "tasks": ["k1"]},
        state_dir=tmp_path,
    )
    assert plan_set["ok"] is True
    plan_get = dispatch_agent_hierarchy_tool("harness_swarm_plan", {}, state_dir=tmp_path)
    assert plan_get["ok"] is True
    assert plan_get["plan"]["goal"] == "Unify hierarchy"

    rest = dispatch_agent_hierarchy_tool(
        "harness_agent_control",
        {"action": "restore"},
        state_dir=tmp_path,
    )
    assert rest["ok"] is True
    assert rest["restored_count"] == 2

