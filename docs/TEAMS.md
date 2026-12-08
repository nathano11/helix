# HELIX Multi-Agent Teams & Team Studio

HELIX includes a full multi-agent coordination system for launching multiple named agent sessions that talk to each other and work together in **flat peer coordination**, **hierarchies**, or **hybrid squads** — inside the web app, over CLI, via chat tools, or from external IDE agents over MCP.

## Coordination Topologies

| Topology | How agents coordinate | Best for |
|---|---|---|
| **Flat (`flat`)** | All sessions are equal peers. Anyone can DM any peer, post in `#channels`, `@mention` teammates or `@all`, post and self-claim open tasks from the shared board, hand off work, request peer reviews, and vote on consensus proposals. | Brainstorming, peer review, parallel research, collaborative coding without a single bottleneck. |
| **Hierarchy (`hierarchy`)** | Boss (tier 0) -> Leads (tier 1..2) -> Workers (leaf tiers). Boss decomposes goals and delegates down the tree; leads coordinate their direct reports and synthesize; workers execute, report up, and escalate blockers to their parent. Toggle `allow_peer_chat=false` (`Strict chain`) to enforce parent/child-only DMs and direct-report delegation. | Structured multi-step engineering, clear accountability, large workstreams split across squads. |
| **Hybrid (`hybrid`)** | Hierarchical task ownership and escalation combined with open cross-squad channels (`#general`, `#architecture`, `#review`) so specialists can consult directly across branches. | Real-world teams that want clear ownership without slowing down cross-discipline communication. |

## Built-In Team Presets

Apply any preset with one click in **Team Studio** (`/team`), via CLI (`python -m qwen_learning.team template <id>`), or via `/team template <id>`:

- `flat_trio` — Equal peers: `architect`, `builder`, `reviewer` (`#general`, `#design`, `#review`)
- `flat_research` — Equal peers: `scout`, `analyst`, `critic` (`#general`, `#findings`)
- `boss_workers` — Hierarchy: `helix` (boss) -> `coder`, `researcher`, `verifier`
- `two_tier_org` — 2-tier hierarchy: `helix` -> `eng-lead` (`backend`, `frontend`) + `qa-lead` (`tester`)
- `hybrid_squad` — Hybrid: `helix` -> `build-lead` (`builder`) + `verify-lead` (`reviewer`) + open `#architecture` & `#review`

## Launching Team Studio

- **Inside HELIX Web App**: open `/team` (API endpoints at `/api/team`, `/api/team/feed`, `/api/team/transcript`, `/api/team/stream`).
- **Standalone (any OS, no systemd required)**:
  ```bash
  python -m qwen_learning.team_api --state ~/helix-state --port 8095
  ```
  Then open `http://127.0.0.1:8095/team`.

## Connecting External IDE Agents (MCP Bridge)

Multiple IDE coding sessions (VS Code, Cursor, Claude Code, Antigravity, Windsurf) can join the same live team and share channels, tasks, and atomic file locks via the stdlib-only JSON-RPC 2.0 MCP server:

```bash
python -m qwen_learning.team_mcp --state ~/helix-state --session my-ide-agent
```

Exposed MCP tools:
- `team_join`, `team_status`, `team_set_mode`, `team_spawn_session`
- `team_send`, `team_read` (supports `#channels`, DMs, threads, `@mentions`, `@all`, `mark_read`)
- `team_task` (`create`, `delegate`, `claim`, `handoff`, `escalate`, `review`, `complete`, `cancel`, `list`)
- `team_claim_resource`, `team_release_resource` (atomic TTL file/resource locks to prevent concurrent edit collisions)
- `team_vote` (`propose`, `vote`, `list` with automatic majority quorum decisions)

## Chat Tools & Slash Commands

- **Function tools** (`qwen_learning/harness_tools.py`):
  - Read-only (members & operators): `harness_team_status`, `harness_team_read`
  - Operator / session tools: `harness_team_configure`, `harness_team_session`, `harness_team_send`, `harness_team_task`, `harness_team_resource`, `harness_team_vote`, `harness_team_run`
- **Slash commands** (`qwen_learning/commands.py`):
  - `/team status | templates | mode flat|hierarchy|hybrid | template ID | spawn NAME [ROLE] [PARENT] | send TARGET TEXT | feed [CHANNEL] | task TITLE | claim RESOURCE | release RESOURCE`
  - `/mail send INSTANCE:CHAT TEXT | read [INSTANCE] | mark ID`

## CLI Reference

```bash
python -m qwen_learning.team --state ~/helix-state template flat_trio
python -m qwen_learning.team --state ~/helix-state spawn --name perf --role peer --specialty "Profiling"
python -m qwen_learning.team --state ~/helix-state send --from architect --channel general "Ready @builder @reviewer"
python -m qwen_learning.team --state ~/helix-state claim --session builder qwen_learning/team.py --note "editing"
```
