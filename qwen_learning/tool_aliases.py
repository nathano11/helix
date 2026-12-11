"""Proposed tool-name aliases: old name -> canonical ``harness_tools`` name.

**DATA ONLY.**  Nothing imports this module yet; it is the input to
``scripts/tool_registry_diff.py`` and the future ``harness_tools`` alias layer
(consolidation workstream 2, see ``docs/REGISTRIES.md``).  It is stdlib-free and
has no behaviour.

Why these aliases exist (``docs/CONSOLIDATION_CENSUS.md`` sections 3.1 and 3.5):
the model sees three overlapping tool families (``harness_agent_*``,
``harness_team_*``, ``harness_company_*``) plus a second MCP server
(``team_mcp``) with its own team tools.  The survivor is ``harness_team_*``
(``team.py`` is the agent graph).  Tool names are model-visible (prompts,
policy A/B, learned priors in ``action-priors.json``), so the old names must
keep working for at least one release: an alias is *the old name still resolves*,
not "the old name is gone".

Entry fields
------------
``target``       canonical ``harness_tools`` tool name; must exist in
                 ``harness_tools_schema()`` (enforced by ``tests/test_tool_registry_diff.py``).
``preset_args``  arguments the alias implies on the target (usually ``op``).
``arg_renames``  old argument name -> target argument name.
``routes``       optional: further (condition, target, preset_args) cases when one static target is not enough.
``value_map``    optional: old argument value -> target value (``None`` = unsupported, must be refused).
``derived_args`` optional: target arguments the alias layer must compute.
``fidelity``     ``exact``      same arguments, rename only;
                 ``op_preset``  needs ``preset_args`` (the target is an ``op``-multiplexed tool);
                 ``lossy``      some old behaviour has no counterpart on the target (see ``note``).
``note``         what is lost / how to translate. Every entry was checked against the code by an
                 independent junior (file:line evidence in ``docs/REGISTRIES.md``); a purely
                 name-based diff (``scripts/tool_registry_diff.py``) cannot see value/semantic gaps.

The ``team_mcp`` names are MCP tool names (no ``harness_`` prefix) served over
stdio; they map the same way once ``team_mcp`` is folded into ``mcp.py``
behind a toolset flag (census section 3.5 migration step 5).
"""
from __future__ import annotations

ALIAS_DETAILS: dict[str, dict] = {
    # ---- team_mcp (second MCP server) -> harness_team_* ---------------------
    "team_join": {
        "target": "harness_team_session", "preset_args": {"op": "join"}, "arg_renames": {},
        "fidelity": "op_preset", "source": "team_mcp",
        "note": "name/role/parent map 1:1 onto op=join; client_kind defaults to external_ide on both sides.",
    },
    "team_status": {
        "target": "harness_team_status", "preset_args": {}, "arg_renames": {},
        "fidelity": "exact", "source": "team_mcp",
        "note": "read-only status of topology, sessions, channels, tasks, locks, proposals.",
    },
    "team_set_mode": {
        "target": "harness_team_configure", "preset_args": {"op": "set_mode"}, "arg_renames": {},
        "fidelity": "lossy", "source": "team_mcp",
        "routes": ({"when": "template_id given", "target": "harness_team_configure",
                    "preset_args": {"op": "apply_template"}},),
        "note": "topology/allow_peer_chat/boss -> op=set_mode; template_id -> op=apply_template. A static preset "
                "cannot express this: with op=set_mode the target ignores template_id and sets topology 'flat'. "
                "The alias layer must route on template_id.",
    },
    "team_spawn_session": {
        "target": "harness_team_session", "preset_args": {"op": "spawn"}, "arg_renames": {},
        "fidelity": "lossy", "source": "team_mcp",
        "note": "client_kind has no argument on the harness tool and is dropped (explicit external_ide/operator is "
                "lost). The caller must pass actor_session: without it the dispatcher uses actor='agent' and "
                "spawn_session raises 'subagent spawn requires a known parent session'.",
    },
    "team_send": {
        "target": "harness_team_send", "preset_args": {}, "arg_renames": {},
        "fidelity": "exact", "source": "team_mcp",
        "note": "exact only when from_session is passed: the sender is from_session, else actor_session (not the MCP "
                "default_session; the old fallback chain is from_session, session, default_session, operator).",
    },
    "team_read": {
        "target": "harness_team_read", "preset_args": {}, "arg_renames": {},
        "fidelity": "lossy", "source": "team_mcp",
        "note": "mark_read is NOT supported: the old call marks messages read and returns marked_read; the alias "
                "silently does not mark. team_read has no 'name' argument.",
    },
    "team_task": {
        "target": "harness_team_task", "preset_args": {}, "arg_renames": {},
        "fidelity": "exact", "source": "team_mcp",
        "note": "same 9-op enum (create/delegate/claim/handoff/escalate/review/complete/cancel/list); only the "
                "claim error text differs.",
    },
    "team_claim_resource": {
        "target": "harness_team_resource", "preset_args": {"op": "claim"}, "arg_renames": {},
        "fidelity": "op_preset", "source": "team_mcp",
        "note": "resource lock claim.",
    },
    "team_release_resource": {
        "target": "harness_team_resource", "preset_args": {"op": "release"}, "arg_renames": {},
        "fidelity": "op_preset", "source": "team_mcp",
        "note": "resource lock release.",
    },
    "team_vote": {
        "target": "harness_team_vote", "preset_args": {}, "arg_renames": {},
        "fidelity": "exact", "source": "team_mcp",
        "note": "same op enum (propose/vote/list), same default, same branches.",
    },
    # ---- agent_hierarchy -> harness_team_* (census 3.1 migration step 3) ----
    "harness_agent_spawn": {
        "target": "harness_team_session", "preset_args": {"op": "spawn"},
        "arg_renames": {"system_prompt": "persona", "parent_id": "parent"},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "note": "persistent, capabilities, memory_notes, initial_task and wait are dropped with no error. role is "
                "free text on the old tool (default 'worker') but must be boss/lead/worker/peer on the target. "
                "Depth limit 8 (MAX_HIERARCHY_DEPTH) vs team MAX_TIERS=3.",
    },
    "harness_agent_tree": {
        "target": "harness_team_status", "preset_args": {}, "arg_renames": {},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "note": "team status exposes the org graph but not the Swarm plan; goal/threads/tasks (a write), root_id "
                "and include_stopped are silently dropped, so a plan update becomes a read. The alias layer must "
                "reject those arguments.",
    },
    "harness_agent_delegate": {
        "target": "harness_team_task", "preset_args": {"op": "delegate"},
        "arg_renames": {"agent_id": "to", "from_agent_id": "from_session", "task": "description"},
        "derived_args": {"title": "first 180 chars of task (title is required and non-empty on the target)"},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "note": "wait/timeout_s are dropped; the old call EXECUTES the task and posts a report to the parent inbox, "
                "team delegate only records and notifies. Without a derived title every call fails with 'title "
                "must be a non-empty string'.",
    },
    "harness_agent_message": {
        "target": "harness_team_send", "preset_args": {},
        "arg_renames": {"to_agent_id": "to", "from_agent_id": "from_session", "content": "text"},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "routes": ({"when": "op == 'send'", "target": "harness_team_send", "preset_args": {}},
                   {"when": "op == 'inbox'", "target": "harness_team_read", "preset_args": {},
                    "arg_renames": {"agent_id": "unread_for"}},
                   {"when": "op == 'chat'", "target": None, "preset_args": {}}),
        "note": "route by op. op=chat (direct model chat with a subagent) has no target: return an honest error, "
                "a static alias would post it as a channel message. kind is free text on the old tool but an enum "
                "on the target; include_sent is dropped; the default sender 'coordinator' is not a team session, "
                "so from must be passed.",
    },
    "harness_agent_control": {
        "target": "harness_team_session", "preset_args": {},
        "arg_renames": {"action": "op", "agent_id": "name", "new_parent_id": "parent"},
        "value_map": {"op": {"pause": "pause", "resume": "resume", "stop": "stop", "delete": "remove",
                             "reparent": "update", "update_notes": None, "restore": None}},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "note": "None in value_map = unsupported: update_notes must NOT map to update (that returns success with "
                "no change); restore has no counterpart. cascade is dropped; remove reassigns children by default.",
    },
    "harness_board_post": {
        "target": "harness_team_send", "preset_args": {"channel": "general"},
        "arg_renames": {"agent_id": "from_session"},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "note": "the sender must be a real team session (the old default 'coordinator' fails with 'unknown sender "
                "session'). @mention routing goes to notify/unread_for, not the hierarchy mention inbox. seq is the "
                "team event counter (monotonic, with gaps; 512-message cap), not a contiguous board number. text is "
                "capped at 4000 chars with an error (old: 32000, silent truncation).",
    },
    "harness_board_read": {
        "target": "harness_team_read", "preset_args": {"channel": "general"},
        "arg_renames": {"since": "since_seq"},
        "fidelity": "lossy", "source": "agent_hierarchy",
        "note": "since_seq returns the NEWEST 'limit' messages after the cursor (team.read_feed out[-lim:]); the "
                "board returns the OLDEST 'limit' after the cursor, so cursor paging can skip messages. "
                "channel='general' filters out DMs and other channels; the board is a single feed. Default limit "
                "40 (team) vs 30 (board).",
    },
}
#: old name -> canonical ``harness_tools`` name (the simple view of ALIAS_DETAILS).
ALIASES: dict[str, str] = {old: spec["target"] for old, spec in ALIAS_DETAILS.items()}

#: Decisions that are NOT aliases: near-duplicates the census says must be chosen
#: by a human, with the evidence the diff script found.  ``status`` is always
#: ``needs-decision``; nothing here may be wired automatically.
NEEDS_DECISION: tuple[dict, ...] = (
    {
        "names": ("omni_image_generate", "harness_generate_image"),
        "why": "omni gateway tool vs harness tool for the same job; census 3.5 says move omni's 8 into "
               "harness_tools as a plugin namespace (names kept), not alias them.",
    },
    {
        "names": ("omni_voice_speak", "harness_speak"),
        "why": "same: speech synthesis exposed twice with different schemas.",
    },
    {
        "names": ("omni_audio_music", "harness_generate_music"),
        "why": "same: music generation exposed twice with different schemas.",
    },
    {
        "names": ("omni_3d_reconstruct", "harness_generate_3d"),
        "why": "related but not the same (reconstruct from images vs generate from prompt); do not alias.",
    },
    {
        "names": ("harness_create_tool", "harness_tool_define"),
        "why": "two custom-tool systems (agent_app_builder runs code, extensions composes gated calls); "
               "census 3.5 recommends extensions, but their semantics differ, so no alias until one is retired.",
    },
    {
        "names": ("harness_agent_*", "harness_company_*", "harness_team_*"),
        "why": "company is the only OS-process stack; census keeps it as an executor of team tasks, "
               "so harness_company_* is NOT aliased to team.",
    },
)
