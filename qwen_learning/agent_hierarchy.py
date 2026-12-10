"""Model-Callable Subagent Spawning, Persistent Multi-Level Agent Hierarchies, & Swarm Board.

Provides HELIX with persistent multi-level agent trees (`manager -> lead -> worker -> ...`),
scoped subagent capabilities (allowed tools, Context Library section, schedule attachments,
child-spawning gates), inter-agent inbox/outbox messaging, shared Swarm Message Board with
monotonic `#seq` numbering and automatic `@mention` / `@all` routing, persistent per-agent
chat transcripts, Swarm Overview Plan, UI floating window event envelopes
(`helix.window_event.v1`), and OpenAI tool schemas + dispatcher.

On-disk layout under `<state_dir>/agent_hierarchy/`:
- `agents.json`   : atomic JSON map of `AgentNode` records (`mkstemp` + `fsync` + `os.replace`)
- `messages.jsonl`: structured inter-agent inbox/outbox & user-agent chat transcript bus
- `runs.jsonl`    : execution audit log for delegated tasks, initial tasks, and direct chats
- `board.jsonl`   : shared Swarm Message Board with monotonic `#seq` and `@mention` routing
- `plan.json`     : atomic JSON Swarm Overview Plan (`goal`, `threads`, `tasks`)

Pure Python standard library only; zero heavy top-level imports.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Any, Callable

VERSION = "1.0.0"

HIERARCHY_DIRNAME = "agent_hierarchy"
AGENTS_FILENAME = "agents.json"
MESSAGES_FILENAME = "messages.jsonl"
RUNS_FILENAME = "runs.jsonl"
BOARD_FILENAME = "board.jsonl"
PLAN_FILENAME = "plan.json"

HIERARCHY_STORE_SCHEMA = "helix.agent_hierarchy.v1"
SWARM_PLAN_SCHEMA = "helix.swarm_plan.v1"
WINDOW_EVENT_SCHEMA = "helix.window_event.v1"
WINDOW_EVENT_KIND = "agent_hierarchy"

MAX_HIERARCHY_DEPTH = 8
MAX_PERSISTENT_AGENTS = 64
MAX_TOTAL_AGENTS = 256
MAX_NAME_CHARS = 80
MAX_ROLE_CHARS = 80
MAX_PROMPT_CHARS = 32_000
MAX_NOTES_CHARS = 32_000
MAX_MESSAGE_CHARS = 32_000
MAX_TASK_CHARS = 32_000

AGENT_STATUSES: tuple[str, ...] = ("idle", "running", "paused", "completed", "stopped")
AGENT_CONTROL_ACTIONS: tuple[str, ...] = (
    "pause",
    "resume",
    "stop",
    "delete",
    "reparent",
    "update_notes",
    "restore",
)

AGENT_HIERARCHY_SAFE_KINDS: tuple[str, ...] = (
    "agent_spawn",
    "agent_tree",
    "agent_delegate",
    "agent_message",
    "agent_control",
    "board_post",
    "board_read",
)
AGENT_HIERARCHY_TOOL_NAMES: tuple[str, ...] = tuple(
    f"harness_{kind}" for kind in AGENT_HIERARCHY_SAFE_KINDS
)

_AGENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_.-])@([A-Za-z0-9](?:[A-Za-z0-9_-]|\.[A-Za-z0-9_-]){0,63})")

_GLOBAL_REGISTRY_LOCK = threading.Lock()
_DIR_LOCKS: dict[str, threading.RLock] = {}
_ACTIVE_THREADS: dict[tuple[str, str], list[threading.Thread]] = {}

RunnerFn = Callable[["AgentNode", str, list[dict[str, Any]]], Any]


def _get_dir_lock(hierarchy_dir: Path) -> threading.RLock:
    try:
        key = str(hierarchy_dir.resolve()).lower()
    except OSError:
        key = str(hierarchy_dir).lower()
    with _GLOBAL_REGISTRY_LOCK:
        lock = _DIR_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DIR_LOCKS[key] = lock
        return lock


def _dir_key(hierarchy_dir: Path) -> str:
    try:
        return str(hierarchy_dir.resolve()).lower()
    except OSError:
        return str(hierarchy_dir).lower()


def _register_active_thread(hierarchy_dir: Path, agent_id: str, thread: threading.Thread) -> None:
    key = (_dir_key(hierarchy_dir), agent_id)
    with _GLOBAL_REGISTRY_LOCK:
        alive = [t for t in _ACTIVE_THREADS.get(key, []) if t.is_alive()]
        alive.append(thread)
        _ACTIVE_THREADS[key] = alive


def _cleanup_active_thread(hierarchy_dir: Path, agent_id: str, thread: threading.Thread) -> None:
    key = (_dir_key(hierarchy_dir), agent_id)
    with _GLOBAL_REGISTRY_LOCK:
        remaining = [t for t in _ACTIVE_THREADS.get(key, []) if t is not thread and t.is_alive()]
        if remaining:
            _ACTIVE_THREADS[key] = remaining
        else:
            _ACTIVE_THREADS.pop(key, None)


def resolve_hierarchy_dir(state_dir: str | Path) -> Path:
    if state_dir is None or str(state_dir).strip() == "":
        raise ValueError("state_dir is required for agent_hierarchy persistence")
    return Path(state_dir) / HIERARCHY_DIRNAME


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            os.write(fd, encoded)
            os.fsync(fd)
        finally:
            os.close(fd)
        last_err: OSError | None = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                if attempt < 4:
                    time.sleep(0.005 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def normalize_capabilities(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize scoped subagent capabilities (`allowed_tools`, `library_section`,
    `can_spawn_children`, `schedules`, plus any caller-provided metadata)."""
    if raw is None:
        return {
            "allowed_tools": None,
            "library_section": None,
            "can_spawn_children": True,
            "schedules": [],
        }
    if not isinstance(raw, dict):
        raise ValueError("capabilities must be a dict when provided")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(k, str) and k:
            out[k] = copy.deepcopy(v)

    raw_tools = raw.get("allowed_tools")
    if raw_tools is None:
        out["allowed_tools"] = None
    elif isinstance(raw_tools, (list, tuple, set)):
        cleaned_tools = [
            str(t).strip() for t in raw_tools if isinstance(t, str) and str(t).strip()
        ]
        out["allowed_tools"] = cleaned_tools
    else:
        raise ValueError("capabilities.allowed_tools must be a list of tool names or None")

    lib_sec = raw.get("library_section")
    if lib_sec is None or (isinstance(lib_sec, str) and not lib_sec.strip()):
        out["library_section"] = None
    else:
        out["library_section"] = str(lib_sec).strip()[:120]

    can_spawn = raw.get("can_spawn_children", True)
    if not isinstance(can_spawn, bool):
        can_spawn = bool(can_spawn)
    out["can_spawn_children"] = can_spawn

    raw_schedules = raw.get("schedules")
    if raw_schedules is None:
        out["schedules"] = []
    elif isinstance(raw_schedules, (list, tuple)):
        out["schedules"] = [
            copy.deepcopy(s) if isinstance(s, dict) else str(s).strip()
            for s in raw_schedules
            if (isinstance(s, dict) and s) or (isinstance(s, str) and s.strip())
        ]
    else:
        raise ValueError("capabilities.schedules must be a list when provided")
    return out


def _normalize_memory_notes(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        text = "\n".join(str(item) for item in raw if item is not None)
    else:
        text = str(raw)
    if len(text) > MAX_NOTES_CHARS:
        text = text[:MAX_NOTES_CHARS]
    return text


def _sanitize_name(raw: Any, field_name: str = "name", max_chars: int = MAX_NAME_CHARS) -> str:
    text = re.sub(r"\s+", " ", str(raw or "").strip())
    if not text:
        raise ValueError(f"{field_name} cannot be empty")
    if len(text) > max_chars:
        text = text[:max_chars].strip()
    return text


@dataclass
class AgentNode:
    """Persistent or ephemeral node in the multi-level HELIX agent hierarchy.

    Supports both dataclass attribute access (`node.name`, `node.capabilities`) and
    mapping-style lookups (`node["name"]`, `node.get("role")`) so runner callbacks
    and JSON serializers can interact with it seamlessly.
    """

    id: str
    name: str
    role: str = "worker"
    system_prompt: str = ""
    parent_id: str | None = None
    children_ids: list[str] = field(default_factory=list)
    persistent: bool = True
    status: str = "idle"
    capabilities: dict[str, Any] = field(default_factory=lambda: normalize_capabilities(None))
    memory_notes: str = ""
    created_at: float = field(default_factory=lambda: round(time.time(), 3))
    updated_at: float = field(default_factory=lambda: round(time.time(), 3))
    run_count: int = 0
    last_result: Any = None

    def __post_init__(self) -> None:
        self.id = str(self.id).strip()
        if not self.id or not _AGENT_ID_RE.fullmatch(self.id):
            raise ValueError(f"Invalid agent id: {self.id!r}")
        self.name = _sanitize_name(self.name, "name", MAX_NAME_CHARS)
        self.role = _sanitize_name(self.role or "worker", "role", MAX_ROLE_CHARS)
        self.system_prompt = str(self.system_prompt or "")[:MAX_PROMPT_CHARS]
        if self.parent_id is not None:
            pid = str(self.parent_id).strip()
            self.parent_id = pid if pid else None
        if self.parent_id == self.id:
            raise ValueError(f"Cycle detected: agent {self.id!r} cannot be its own parent")
        seen_children: list[str] = []
        for cid in self.children_ids or []:
            c_str = str(cid).strip()
            if c_str and c_str not in seen_children:
                if c_str == self.id:
                    raise ValueError(f"Cycle detected: agent {self.id!r} cannot list itself as child")
                seen_children.append(c_str)
        self.children_ids = seen_children
        self.persistent = bool(self.persistent)
        if self.status not in AGENT_STATUSES:
            raise ValueError(f"Invalid agent status {self.status!r}; expected one of {AGENT_STATUSES}")
        self.capabilities = normalize_capabilities(self.capabilities)
        self.memory_notes = _normalize_memory_notes(self.memory_notes)
        self.created_at = float(self.created_at)
        self.updated_at = float(self.updated_at)
        self.run_count = max(0, int(self.run_count))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "system_prompt": self.system_prompt,
            "parent_id": self.parent_id,
            "children_ids": list(self.children_ids),
            "persistent": self.persistent,
            "status": self.status,
            "capabilities": copy.deepcopy(self.capabilities),
            "memory_notes": self.memory_notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "run_count": self.run_count,
            "last_result": copy.deepcopy(self.last_result),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentNode":
        if not isinstance(data, dict):
            raise ValueError("AgentNode data must be a dict")
        return cls(
            id=str(data.get("id") or ""),
            name=str(data.get("name") or ""),
            role=str(data.get("role") or "worker"),
            system_prompt=str(data.get("system_prompt") or ""),
            parent_id=data.get("parent_id"),
            children_ids=list(data.get("children_ids") or []),
            persistent=bool(data.get("persistent", True)),
            status=str(data.get("status") or "idle"),
            capabilities=normalize_capabilities(
                data.get("capabilities") if isinstance(data.get("capabilities"), dict) else None
            ),
            memory_notes=_normalize_memory_notes(data.get("memory_notes", "")),
            created_at=float(data.get("created_at") or round(time.time(), 3)),
            updated_at=float(data.get("updated_at") or round(time.time(), 3)),
            run_count=int(data.get("run_count") or 0),
            last_result=copy.deepcopy(data.get("last_result")),
        )

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()


class AgentHierarchyStore:
    """Thread-safe atomic store for `<state_dir>/agent_hierarchy/`.

    Enforces:
    - Strict cycle prevention across `parent_id` / `children_ids` graphs
    - Max hierarchy depth (`max_depth=8`, 1-based levels: root=1 -> ... -> leaf=8)
    - Max persistent agents (`max_persistent_agents=64`)
    - Atomic `agents.json` & `plan.json` writes + append-only `messages.jsonl`,
      `runs.jsonl`, and `board.jsonl`.
    """

    def __init__(
        self,
        state_dir: str | Path,
        *,
        max_depth: int = MAX_HIERARCHY_DEPTH,
        max_persistent_agents: int = MAX_PERSISTENT_AGENTS,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.hierarchy_dir = resolve_hierarchy_dir(self.state_dir)
        self.agents_path = self.hierarchy_dir / AGENTS_FILENAME
        self.messages_path = self.hierarchy_dir / MESSAGES_FILENAME
        self.runs_path = self.hierarchy_dir / RUNS_FILENAME
        self.board_path = self.hierarchy_dir / BOARD_FILENAME
        self.plan_path = self.hierarchy_dir / PLAN_FILENAME
        self.max_depth = max(1, int(max_depth))
        self.max_persistent_agents = max(1, int(max_persistent_agents))
        self._lock = _get_dir_lock(self.hierarchy_dir)

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    # ------------------------------------------------------------------
    # Atomic agents.json persistence & graph validation
    # ------------------------------------------------------------------
    def load_agents(self) -> dict[str, AgentNode]:
        with self._lock:
            if not self.agents_path.is_file():
                return {}
            try:
                raw = json.loads(self.agents_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
            raw_agents = raw.get("agents") if isinstance(raw, dict) else None
            if not isinstance(raw_agents, dict):
                return {}
            agents: dict[str, AgentNode] = {}
            for aid, item in raw_agents.items():
                if not isinstance(item, dict):
                    continue
                payload = dict(item)
                payload.setdefault("id", aid)
                node = AgentNode.from_dict(payload)
                agents[node.id] = node
            self._reconcile_children_links(agents)
            self._validate_graph(agents)
            return agents

    def save_agents(self, agents: dict[str, AgentNode]) -> None:
        with self._lock:
            self._reconcile_children_links(agents)
            self._validate_graph(agents)
            now = round(time.time(), 3)
            ordered_ids = sorted(
                agents.keys(),
                key=lambda aid: (agents[aid].created_at, aid),
            )
            payload = {
                "schema": HIERARCHY_STORE_SCHEMA,
                "version": 1,
                "updated_at": now,
                "agents": {aid: agents[aid].to_dict() for aid in ordered_ids},
            }
            _atomic_write_json(self.agents_path, payload)

    @staticmethod
    def _reconcile_children_links(agents: dict[str, AgentNode]) -> None:
        for node in agents.values():
            node.children_ids = [
                cid for cid in node.children_ids
                if cid in agents and agents[cid].parent_id == node.id
            ]
        for node in sorted(agents.values(), key=lambda n: (n.created_at, n.id)):
            if node.parent_id is not None and node.parent_id in agents:
                parent = agents[node.parent_id]
                if node.id not in parent.children_ids:
                    parent.children_ids.append(node.id)

    def compute_depth(self, agent_id: str, agents: dict[str, AgentNode]) -> int:
        """Return 1-based hierarchy depth (`1` for root `parent_id=None`, `2` for direct child, etc.).

        Raises `ValueError` immediately if a cycle or missing ancestor link is encountered.
        """
        if agent_id not in agents:
            raise KeyError(f"Agent {agent_id!r} not found")
        visited: set[str] = set()
        depth = 0
        cur_id: str | None = agent_id
        while cur_id is not None:
            if cur_id in visited:
                raise ValueError(f"Cycle detected in agent hierarchy involving {cur_id!r}")
            visited.add(cur_id)
            node = agents.get(cur_id)
            if node is None:
                raise ValueError(f"Broken parent_id reference {cur_id!r} in agent hierarchy")
            depth += 1
            cur_id = node.parent_id
        return depth

    def _validate_graph(self, agents: dict[str, AgentNode]) -> None:
        if len(agents) > MAX_TOTAL_AGENTS:
            raise ValueError(f"Maximum total agents ({MAX_TOTAL_AGENTS}) exceeded")
        persistent_count = sum(1 for a in agents.values() if a.persistent)
        if persistent_count > self.max_persistent_agents:
            raise ValueError(
                f"Maximum persistent agents ({self.max_persistent_agents}) exceeded ({persistent_count})"
            )
        for aid, node in agents.items():
            if node.parent_id is not None and node.parent_id not in agents:
                raise ValueError(
                    f"Parent agent {node.parent_id!r} does not exist for agent {aid!r}"
                )
            depth = self.compute_depth(aid, agents)
            if depth > self.max_depth:
                raise ValueError(
                    f"Maximum hierarchy depth ({self.max_depth}) exceeded at agent {aid!r} (depth={depth})"
                )

    def resolve_agent_id(self, ref: str, agents: dict[str, AgentNode] | None = None) -> str:
        """Resolve an agent by exact `id` or unique case-insensitive `name`."""
        target = str(ref or "").strip()
        if not target:
            raise ValueError("agent_id cannot be empty")
        loaded = agents if agents is not None else self.load_agents()
        if target in loaded:
            return target
        low = target.lower()
        for aid in loaded:
            if aid.lower() == low:
                return aid
        name_matches = [a.id for a in loaded.values() if a.name.lower() == low]
        if len(name_matches) == 1:
            return name_matches[0]
        if len(name_matches) > 1:
            raise ValueError(
                f"Ambiguous agent name {target!r} matches multiple IDs: {name_matches}; pass exact id"
            )
        raise KeyError(f"Agent {target!r} not found")

    def get_agent(self, agent_id: str) -> AgentNode | None:
        agents = self.load_agents()
        if agent_id in agents:
            return agents[agent_id]
        try:
            resolved = self.resolve_agent_id(agent_id, agents)
            return agents.get(resolved)
        except (KeyError, ValueError):
            return None

    def list_agents(self, *, include_stopped: bool = True) -> list[AgentNode]:
        agents = self.load_agents()
        items = list(agents.values())
        if not include_stopped:
            items = [a for a in items if a.status != "stopped"]
        items.sort(key=lambda a: (a.created_at, a.id))
        return items

    def subtree_ids(self, root_id: str, agents: dict[str, AgentNode] | None = None) -> list[str]:
        """Return `[root_id, ...descendants...]` in pre-order traversal."""
        loaded = agents if agents is not None else self.load_agents()
        rid = self.resolve_agent_id(root_id, loaded)
        visited: list[str] = []
        seen: set[str] = set()

        def _walk(cur: str) -> None:
            if cur in seen or cur not in loaded:
                return
            seen.add(cur)
            visited.append(cur)
            for cid in loaded[cur].children_ids:
                _walk(cid)

        _walk(rid)
        return visited

    def create_agent(
        self,
        *,
        name: str,
        role: str = "worker",
        system_prompt: str = "",
        parent_id: str | None = None,
        persistent: bool = True,
        capabilities: dict[str, Any] | None = None,
        memory_notes: str = "",
        agent_id: str | None = None,
    ) -> AgentNode:
        with self._lock:
            agents = self.load_agents()
            now = round(time.time(), 3)

            if agent_id is not None and str(agent_id).strip():
                new_id = str(agent_id).strip()
                if not _AGENT_ID_RE.fullmatch(new_id):
                    raise ValueError(f"Invalid agent_id {new_id!r}")
                if new_id in agents:
                    raise ValueError(f"Agent id {new_id!r} already exists")
            else:
                slug = re.sub(r"[^a-z0-9]+", "-", str(name or "agent").strip().lower()).strip("-")[:20] or "agent"
                new_id = f"{slug}-{secrets.token_hex(4)}"
                while new_id in agents:
                    new_id = f"{slug}-{secrets.token_hex(4)}"

            resolved_parent: str | None = None
            if parent_id is not None and str(parent_id).strip():
                raw_pid = str(parent_id).strip()
                if raw_pid == new_id:
                    raise ValueError(f"Cycle detected: agent {new_id!r} cannot be its own parent")
                resolved_parent = self.resolve_agent_id(raw_pid, agents)
                parent_node = agents[resolved_parent]
                if parent_node.status == "stopped":
                    raise ValueError(
                        f"Cannot spawn child under stopped parent agent {resolved_parent!r}"
                    )
                if not parent_node.capabilities.get("can_spawn_children", True):
                    raise ValueError(
                        f"Parent agent {resolved_parent!r} is not permitted to spawn children "
                        f"(can_spawn_children=False)"
                    )
                parent_depth = self.compute_depth(resolved_parent, agents)
                if parent_depth + 1 > self.max_depth:
                    raise ValueError(
                        f"Maximum hierarchy depth ({self.max_depth}) exceeded: "
                        f"parent {resolved_parent!r} is at depth {parent_depth}"
                    )

            if persistent:
                persistent_count = sum(1 for a in agents.values() if a.persistent)
                if persistent_count >= self.max_persistent_agents:
                    raise ValueError(
                        f"Maximum persistent agents ({self.max_persistent_agents}) reached"
                    )
            if len(agents) >= MAX_TOTAL_AGENTS:
                raise ValueError(f"Maximum total agents ({MAX_TOTAL_AGENTS}) reached")

            node = AgentNode(
                id=new_id,
                name=name,
                role=role,
                system_prompt=system_prompt,
                parent_id=resolved_parent,
                children_ids=[],
                persistent=persistent,
                status="idle",
                capabilities=normalize_capabilities(capabilities),
                memory_notes=_normalize_memory_notes(memory_notes),
                created_at=now,
                updated_at=now,
                run_count=0,
                last_result=None,
            )
            agents[new_id] = node
            if resolved_parent is not None:
                agents[resolved_parent].children_ids.append(new_id)
                agents[resolved_parent].updated_at = now
            self.save_agents(agents)
            return node

    def reparent_agent(self, agent_id: str, new_parent_id: str | None) -> AgentNode:
        """Move `agent_id` (and its subtree) under `new_parent_id`, enforcing cycle and depth guards."""
        with self._lock:
            agents = self.load_agents()
            aid = self.resolve_agent_id(agent_id, agents)
            resolved_new_parent: str | None = None
            if new_parent_id is not None and str(new_parent_id).strip():
                raw_np = str(new_parent_id).strip()
                if raw_np == aid:
                    raise ValueError(f"Cycle detected: agent {aid!r} cannot be its own parent")
                resolved_new_parent = self.resolve_agent_id(raw_np, agents)
                if resolved_new_parent == aid:
                    raise ValueError(f"Cycle detected: agent {aid!r} cannot be its own parent")
                descendants = set(self.subtree_ids(aid, agents))
                if resolved_new_parent in descendants:
                    raise ValueError(
                        f"Cycle detected: cannot reparent {aid!r} under its own descendant {resolved_new_parent!r}"
                    )
                if not agents[resolved_new_parent].capabilities.get("can_spawn_children", True):
                    raise ValueError(
                        f"Target parent {resolved_new_parent!r} has can_spawn_children=False"
                    )

            old_parent_id = agents[aid].parent_id
            if old_parent_id is not None and old_parent_id in agents:
                agents[old_parent_id].children_ids = [
                    c for c in agents[old_parent_id].children_ids if c != aid
                ]
            agents[aid].parent_id = resolved_new_parent
            agents[aid].updated_at = round(time.time(), 3)
            if resolved_new_parent is not None:
                if aid not in agents[resolved_new_parent].children_ids:
                    agents[resolved_new_parent].children_ids.append(aid)
                agents[resolved_new_parent].updated_at = agents[aid].updated_at
            # Validates absence of cycles AND max_depth across entire moved subtree
            self.save_agents(agents)
            return agents[aid]

    # ------------------------------------------------------------------
    # Message Bus (messages.jsonl) & Run Log (runs.jsonl)
    # ------------------------------------------------------------------
    def append_message(
        self,
        *,
        from_agent_id: str,
        to_agent_id: str,
        content: str,
        kind: str = "message",
        from_agent_name: str | None = None,
        to_agent_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_content = str(content or "")
        if not clean_content.strip():
            raise ValueError("message content cannot be empty")
        if len(clean_content) > MAX_MESSAGE_CHARS:
            clean_content = clean_content[:MAX_MESSAGE_CHARS]
        with self._lock:
            existing = _read_jsonl(self.messages_path)
            seq = (max((int(m.get("seq") or 0) for m in existing), default=0)) + 1
            now = round(time.time(), 3)
            record: dict[str, Any] = {
                "id": f"msg_{secrets.token_hex(6)}",
                "seq": seq,
                "from_agent_id": str(from_agent_id).strip(),
                "from_agent_name": str(from_agent_name or from_agent_id).strip(),
                "to_agent_id": str(to_agent_id).strip(),
                "to_agent_name": str(to_agent_name or to_agent_id).strip(),
                "kind": str(kind or "message").strip(),
                "content": clean_content,
                "timestamp": now,
            }
            if metadata:
                record["metadata"] = copy.deepcopy(metadata)
            _append_jsonl(self.messages_path, record)
            return record

    def read_messages(
        self,
        *,
        agent_id: str | None = None,
        limit: int = 20,
        kind: str | None = None,
        include_sent: bool = False,
    ) -> list[dict[str, Any]]:
        cap = max(1, min(500, int(limit)))
        with self._lock:
            records = _read_jsonl(self.messages_path)
        filtered: list[dict[str, Any]] = []
        for rec in records:
            if kind is not None and rec.get("kind") != kind:
                continue
            if agent_id is not None:
                to_id = rec.get("to_agent_id")
                from_id = rec.get("from_agent_id")
                if include_sent:
                    if to_id != agent_id and from_id != agent_id and to_id != "all":
                        continue
                else:
                    if to_id != agent_id and to_id != "all":
                        continue
            filtered.append(rec)
        return filtered[-cap:]

    def append_run(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            _append_jsonl(self.runs_path, record)
        return record

    def read_runs(self, *, agent_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        cap = max(1, min(500, int(limit)))
        with self._lock:
            records = _read_jsonl(self.runs_path)
        if agent_id is not None:
            records = [r for r in records if r.get("agent_id") == agent_id]
        return records[-cap:]

    # ------------------------------------------------------------------
    # Shared Swarm Message Board (board.jsonl) & Swarm Overview Plan (plan.json)
    # ------------------------------------------------------------------
    def append_board_post(
        self,
        *,
        text: str,
        agent_id: str = "coordinator",
    ) -> tuple[dict[str, Any], list[str]]:
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("Board message text cannot be empty")
        if len(clean_text) > MAX_MESSAGE_CHARS:
            clean_text = clean_text[:MAX_MESSAGE_CHARS]

        with self._lock:
            agents = self.load_agents()
            sender_raw = str(agent_id or "coordinator").strip() or "coordinator"
            sender_id = sender_raw
            sender_name = sender_raw
            try:
                resolved_sender = self.resolve_agent_id(sender_raw, agents)
                sender_id = resolved_sender
                sender_name = agents[resolved_sender].name
            except (KeyError, ValueError):
                pass

            raw_mentions = _MENTION_RE.findall(clean_text)
            mentions: list[str] = []
            seen_m: set[str] = set()
            for tok in raw_mentions:
                low = tok.lower()
                if low not in seen_m:
                    seen_m.add(low)
                    mentions.append(tok)

            existing_board = _read_jsonl(self.board_path)
            seq = max((int(m.get("seq") or 0) for m in existing_board), default=0) + 1
            now = round(time.time(), 3)
            post = {
                "seq": seq,
                "agent_id": sender_id,
                "agent_name": sender_name,
                "text": clean_text,
                "mentions": mentions,
                "timestamp": now,
            }
            _append_jsonl(self.board_path, post)

            # Route @mention and @all notifications directly to mentioned agents' inboxes
            notified_ids: list[str] = []
            notify_targets: list[AgentNode] = []
            if any(m.lower() == "all" for m in mentions):
                notify_targets = [
                    a for a in agents.values()
                    if a.id != sender_id and a.status != "stopped"
                ]
            else:
                target_set: set[str] = set()
                for m_tok in mentions:
                    m_low = m_tok.lower()
                    for a in agents.values():
                        if a.id == sender_id or a.status == "stopped":
                            continue
                        if a.id.lower() == m_low or a.name.lower() == m_low:
                            if a.id not in target_set:
                                target_set.add(a.id)
                                notify_targets.append(a)

            for target_node in notify_targets:
                self.append_message(
                    from_agent_id=sender_id,
                    from_agent_name=sender_name,
                    to_agent_id=target_node.id,
                    to_agent_name=target_node.name,
                    content=f"[Board #{seq}] {clean_text}",
                    kind="board_mention",
                    metadata={"board_seq": seq, "mentions": mentions},
                )
                notified_ids.append(target_node.id)

            return post, notified_ids

    def read_board(
        self,
        *,
        since: int | None = 0,
        limit: int = 30,
    ) -> dict[str, Any]:
        cap = max(1, min(500, int(limit)))
        with self._lock:
            posts = _read_jsonl(self.board_path)
        posts.sort(key=lambda p: int(p.get("seq") or 0))
        head = int(posts[-1]["seq"]) if posts else 0
        if since is None:
            selected = posts[-cap:]
        else:
            floor = max(0, int(since))
            after = [p for p in posts if int(p.get("seq") or 0) > floor]
            selected = after[:cap]
        return {
            "head": head,
            "messages": selected,
        }

    def load_plan(self) -> dict[str, Any]:
        with self._lock:
            if not self.plan_path.is_file():
                return {
                    "schema": SWARM_PLAN_SCHEMA,
                    "goal": "",
                    "threads": [],
                    "tasks": [],
                    "updated_at": 0.0,
                }
            try:
                raw = json.loads(self.plan_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {
                    "schema": SWARM_PLAN_SCHEMA,
                    "goal": "",
                    "threads": [],
                    "tasks": [],
                    "updated_at": 0.0,
                }
            if not isinstance(raw, dict):
                raw = {}
            return {
                "schema": SWARM_PLAN_SCHEMA,
                "goal": str(raw.get("goal") or ""),
                "threads": list(raw.get("threads")) if isinstance(raw.get("threads"), list) else [],
                "tasks": list(raw.get("tasks")) if isinstance(raw.get("tasks"), list) else [],
                "updated_at": float(raw.get("updated_at") or 0.0),
            }

    def save_plan(
        self,
        *,
        goal: str | None = None,
        threads: list[Any] | None = None,
        tasks: list[Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            current = self.load_plan()
            now = round(time.time(), 3)
            updated = {
                "schema": SWARM_PLAN_SCHEMA,
                "goal": str(goal) if goal is not None else current["goal"],
                "threads": copy.deepcopy(list(threads)) if threads is not None else current["threads"],
                "tasks": copy.deepcopy(list(tasks)) if tasks is not None else current["tasks"],
                "updated_at": now,
            }
            _atomic_write_json(self.plan_path, updated)
            return updated


# ---------------------------------------------------------------------------
# Default Fallback Subagent Runner & Core Execution Helpers
# ---------------------------------------------------------------------------
def _default_runner(
    agent_node: AgentNode,
    task: str,
    inbox_messages: list[dict[str, Any]],
) -> str:
    inbox_note = f" (inbox={len(inbox_messages)})" if inbox_messages else ""
    return f"[{agent_node.name} ({agent_node.role}){inbox_note}] Completed: {task}"


def _extract_runner_output(
    raw_output: Any,
    before_notes: str,
    live_node: AgentNode,
) -> tuple[Any, str | None]:
    """Normalize runner output and detect whether `memory_notes` was updated."""
    updated_notes: str | None = None
    if live_node.memory_notes != before_notes:
        updated_notes = _normalize_memory_notes(live_node.memory_notes)

    if isinstance(raw_output, dict) and ("memory_notes" in raw_output):
        updated_notes = _normalize_memory_notes(raw_output.get("memory_notes"))
        if "result" in raw_output and len(raw_output) <= 3:
            return raw_output["result"], updated_notes
        if "output" in raw_output and len(raw_output) <= 3:
            return raw_output["output"], updated_notes
    return raw_output, updated_notes


def _format_tree_data(
    store: AgentHierarchyStore,
    *,
    root_id: str | None = None,
    include_stopped: bool = False,
    message_limit: int = 20,
) -> dict[str, Any]:
    with store.lock:
        agents = store.load_agents()
        all_messages = _read_jsonl(store.messages_path)

    if root_id is not None and str(root_id).strip():
        resolved_root = store.resolve_agent_id(str(root_id).strip(), agents)
        allowed_ids = set(store.subtree_ids(resolved_root, agents))
    else:
        resolved_root = None
        allowed_ids = set(agents.keys())

    visible: dict[str, AgentNode] = {}
    for aid in allowed_ids:
        node = agents[aid]
        if not include_stopped and node.status == "stopped":
            continue
        visible[aid] = node

    # Group recent messages per agent (both inbox and sent/chat turns) for instant click-to-chat UI
    per_agent_msgs: dict[str, list[dict[str, Any]]] = {aid: [] for aid in visible}
    for msg in all_messages:
        to_id = msg.get("to_agent_id")
        from_id = msg.get("from_agent_id")
        if to_id == "all":
            for aid in per_agent_msgs:
                per_agent_msgs[aid].append(msg)
        else:
            if isinstance(to_id, str) and to_id in per_agent_msgs:
                per_agent_msgs[to_id].append(msg)
            if isinstance(from_id, str) and from_id in per_agent_msgs and from_id != to_id:
                per_agent_msgs[from_id].append(msg)

    depths: dict[str, int] = {}
    for aid in visible:
        depths[aid] = store.compute_depth(aid, agents)

    visited_tree: set[str] = set()

    def _build_node(aid: str) -> dict[str, Any]:
        visited_tree.add(aid)
        node = visible[aid]
        child_Ids = [cid for cid in node.children_ids if cid in visible and cid not in visited_tree]
        children = [_build_node(cid) for cid in child_Ids]
        return {
            "id": node.id,
            "name": node.name,
            "role": node.role,
            "system_prompt": node.system_prompt,
            "parent_id": node.parent_id,
            "children_ids": [c["id"] for c in children],
            "depth": depths[aid],
            "persistent": node.persistent,
            "status": node.status,
            "capabilities": copy.deepcopy(node.capabilities),
            "memory_notes": node.memory_notes,
            "created_at": node.created_at,
            "updated_at": node.updated_at,
            "run_count": node.run_count,
            "last_result": copy.deepcopy(node.last_result),
            "children": children,
        }

    if resolved_root is not None:
        roots = [_build_node(resolved_root)] if resolved_root in visible else []
    else:
        root_candidates = [
            a.id
            for a in sorted(visible.values(), key=lambda n: (n.created_at, n.id))
            if a.parent_id is None or a.parent_id not in visible
        ]
        roots = [_build_node(rid) for rid in root_candidates]

    text_lines: list[str] = []

    def _render_lines(tree_node: dict[str, Any], indent: int = 0) -> None:
        prefix = "  " * indent + "- "
        text_lines.append(
            f"{prefix}{tree_node['name']} [{tree_node['role']}] "
            f"(id={tree_node['id']}, status={tree_node['status']}, runs={tree_node['run_count']})"
        )
        for child in tree_node.get("children", []):
            _render_lines(child, indent + 1)

    for r_node in roots:
        _render_lines(r_node, 0)

    by_status: dict[str, int] = {st: 0 for st in AGENT_STATUSES}
    flat_agents: list[dict[str, Any]] = []
    for node in sorted(visible.values(), key=lambda n: (depths[n.id], n.created_at, n.id)):
        by_status[node.status] = by_status.get(node.status, 0) + 1
        flat_agents.append({
            "id": node.id,
            "name": node.name,
            "role": node.role,
            "system_prompt": node.system_prompt,
            "parent_id": node.parent_id,
            "children_ids": [cid for cid in node.children_ids if cid in visible],
            "depth": depths[node.id],
            "status": node.status,
            "persistent": node.persistent,
            "capabilities": copy.deepcopy(node.capabilities),
            "memory_notes": node.memory_notes,
            "created_at": node.created_at,
            "updated_at": node.updated_at,
            "run_count": node.run_count,
            "last_result": copy.deepcopy(node.last_result),
            "messages": per_agent_msgs.get(node.id, [])[-message_limit:],
        })

    summary = {
        "total_agents": len(flat_agents),
        "persistent_agents": sum(1 for a in flat_agents if a["persistent"]),
        "ephemeral_agents": sum(1 for a in flat_agents if not a["persistent"]),
        "max_depth": max(depths.values(), default=0),
        "by_status": by_status,
    }
    tree_dict: dict[str, Any] = {
        "roots": roots,
        "summary": summary,
        "text_tree": "\n".join(text_lines),
    }
    if resolved_root is not None and roots:
        tree_dict["root"] = roots[0]
    return {
        "tree": tree_dict,
        "agents": flat_agents,
        "summary": summary,
    }


def build_agent_hierarchy_window_event(
    state_dir: str | Path,
    *,
    root_id: str | None = None,
    include_stopped: bool = False,
    board_limit: int = 30,
    title: str = "Agent Hierarchy",
) -> dict[str, Any]:
    """Build the floating UI window event (`helix.window_event.v1`, `kind="agent_hierarchy"`).

    Combines the nested `tree`, click-to-chat `agents` roster (each carrying recent `messages`),
    recent shared Swarm Message `board` posts, and Swarm Overview `plan`.
    """
    store = AgentHierarchyStore(state_dir)
    formatted = _format_tree_data(
        store,
        root_id=root_id,
        include_stopped=include_stopped,
        message_limit=25,
    )
    board_snapshot = store.read_board(since=None, limit=board_limit)
    plan_dict = store.load_plan()
    return {
        "schema": WINDOW_EVENT_SCHEMA,
        "kind": WINDOW_EVENT_KIND,
        "title": str(title or "Agent Hierarchy")[:100],
        "width": 880,
        "height": 620,
        "open_mode": "auto",
        "tree": formatted["tree"],
        "agents": formatted["agents"],
        "board": board_snapshot["messages"],
        "board_head": board_snapshot["head"],
        "plan": plan_dict,
    }


# ---------------------------------------------------------------------------
# Execution, Delegation, Messaging, Lifecycle & Swarm Operations
# ---------------------------------------------------------------------------
def _execute_agent_run(
    store: AgentHierarchyStore,
    *,
    agent_id: str,
    task_text: str,
    runner_fn: RunnerFn | None,
    run_kind: str = "delegation",
    report_to_parent: bool = True,
    chat_user_id: str | None = None,
) -> dict[str, Any]:
    """Execute one subagent run outside the store file lock so nested delegation is deadlock-free."""
    effective_runner = runner_fn if callable(runner_fn) else _default_runner
    run_id = f"run_{secrets.token_hex(6)}"
    started_at = round(time.time(), 3)
    t0 = time.perf_counter()

    with store.lock:
        agents = store.load_agents()
        resolved_id = store.resolve_agent_id(agent_id, agents)
        target = agents[resolved_id]
        if target.status in ("paused", "stopped"):
            raise ValueError(
                f"Cannot run task on agent {resolved_id!r} ({target.name!r}) while status is {target.status!r}"
            )
        target.status = "running"
        target.updated_at = started_at
        store.save_agents(agents)
        node_snapshot = AgentNode.from_dict(target.to_dict())
        before_notes = node_snapshot.memory_notes
        inbox_snapshot = store.read_messages(
            agent_id=resolved_id,
            limit=20,
            include_sent=(run_kind == "chat"),
        )

    error_text: str | None = None
    result_value: Any = None
    updated_notes: str | None = None
    try:
        raw_out = effective_runner(node_snapshot, task_text, inbox_snapshot)
        result_value, updated_notes = _extract_runner_output(raw_out, before_notes, node_snapshot)
    except Exception as exc:  # noqa: BLE001 - capture subagent runner failure cleanly
        error_text = f"{type(exc).__name__}: {exc}"
        result_value = None

    finished_at = round(time.time(), 3)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with store.lock:
        # Reload live agents map so any nested children spawned during runner_fn are preserved!
        live_agents = store.load_agents()
        live_node = live_agents.get(resolved_id)
        parent_report_msg: dict[str, Any] | None = None
        reply_msg: dict[str, Any] | None = None

        if live_node is not None:
            if live_node.status == "running":
                live_node.status = "idle"
            live_node.updated_at = finished_at
            live_node.run_count += 1
            if updated_notes is not None:
                live_node.memory_notes = updated_notes
            if error_text is None:
                live_node.last_result = result_value
            else:
                live_node.last_result = {"error": error_text}
            store.save_agents(live_agents)

            if chat_user_id is not None:
                reply_content = (
                    str(result_value)
                    if error_text is None
                    else f"[Error] {error_text}"
                )
                reply_msg = store.append_message(
                    from_agent_id=live_node.id,
                    from_agent_name=live_node.name,
                    to_agent_id=chat_user_id,
                    to_agent_name=chat_user_id,
                    content=reply_content,
                    kind="agent_reply",
                    metadata={"run_id": run_id, "ok": error_text is None},
                )

            if report_to_parent and live_node.parent_id and live_node.parent_id in live_agents:
                parent_node = live_agents[live_node.parent_id]
                summary_str = (
                    str(result_value)
                    if error_text is None
                    else f"Failed with error: {error_text}"
                )
                parent_report_msg = store.append_message(
                    from_agent_id=live_node.id,
                    from_agent_name=live_node.name,
                    to_agent_id=parent_node.id,
                    to_agent_name=parent_node.name,
                    content=(
                        f"Subagent {live_node.name} ({live_node.role}) "
                        f"{'completed' if error_text is None else 'failed'} task {task_text[:160]!r}: "
                        f"{summary_str[:1000]}"
                    ),
                    kind="task_result" if error_text is None else "task_error",
                    metadata={
                        "run_id": run_id,
                        "task": task_text,
                        "result": result_value,
                        "ok": error_text is None,
                    },
                )

        run_record: dict[str, Any] = {
            "run_id": run_id,
            "kind": run_kind,
            "agent_id": resolved_id,
            "agent_name": live_node.name if live_node is not None else node_snapshot.name,
            "parent_id": live_node.parent_id if live_node is not None else node_snapshot.parent_id,
            "task": task_text,
            "status": "completed" if error_text is None else "error",
            "result": result_value,
            "error": error_text,
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_ms": elapsed_ms,
        }
        store.append_run(run_record)
        final_agent_dict = live_node.to_dict() if live_node is not None else node_snapshot.to_dict()

    if error_text is not None:
        return {
            "ok": False,
            "error": error_text,
            "run_id": run_id,
            "status": "error",
            "elapsed_ms": elapsed_ms,
            "agent": final_agent_dict,
        }
    out: dict[str, Any] = {
        "ok": True,
        "run_id": run_id,
        "status": "completed",
        "result": result_value,
        "elapsed_ms": elapsed_ms,
        "agent": final_agent_dict,
    }
    if parent_report_msg is not None:
        out["parent_report"] = parent_report_msg
    if reply_msg is not None:
        out["reply_message"] = reply_msg
    return out


def wait_for_agent(
    state_dir: str | Path,
    agent_id: str,
    *,
    timeout_s: float = 10.0,
) -> bool:
    """Wait for any active background execution threads on `agent_id` to finish."""
    store = AgentHierarchyStore(state_dir)
    resolved_id = store.resolve_agent_id(agent_id)
    key = (_dir_key(store.hierarchy_dir), resolved_id)
    deadline = time.perf_counter() + max(0.01, float(timeout_s))
    while True:
        with _GLOBAL_REGISTRY_LOCK:
            threads = [t for t in _ACTIVE_THREADS.get(key, []) if t.is_alive()]
        if not threads:
            return True
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return False
        threads[0].join(timeout=min(remaining, 0.1))


def spawn_agent(
    state_dir: str | Path,
    *,
    name: str,
    role: str = "worker",
    system_prompt: str = "",
    parent_id: str | None = None,
    persistent: bool = True,
    capabilities: dict[str, Any] | None = None,
    memory_notes: str = "",
    initial_task: str | None = None,
    runner_fn: RunnerFn | None = None,
    wait: bool = True,
    background: bool = False,
    timeout_s: float = 30.0,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Create and persist a new subagent, optionally running `initial_task` immediately."""
    store = AgentHierarchyStore(state_dir)
    node = store.create_agent(
        name=name,
        role=role,
        system_prompt=system_prompt,
        parent_id=parent_id,
        persistent=persistent,
        capabilities=capabilities,
        memory_notes=memory_notes,
        agent_id=agent_id,
    )

    initial_run: dict[str, Any] | None = None
    if initial_task is not None and str(initial_task).strip():
        run_sync = bool(wait) and not bool(background)
        initial_run = delegate_task(
            state_dir,
            agent_id=node.id,
            task=str(initial_task),
            wait=run_sync,
            timeout_s=timeout_s,
            runner_fn=runner_fn,
            from_agent_id=node.parent_id,
        )
        refreshed = store.get_agent(node.id)
        if refreshed is not None:
            node = refreshed

    formatted = _format_tree_data(store, include_stopped=False)
    window_ev = build_agent_hierarchy_window_event(state_dir)
    response: dict[str, Any] = {
        "ok": True,
        "agent": node.to_dict(),
        "tree": formatted["tree"],
        "summary": formatted["summary"],
        "window_event": window_ev,
    }
    if initial_run is not None:
        response["initial_run"] = initial_run
        if not initial_run.get("ok", True) and "error" in initial_run:
            response["initial_task_error"] = initial_run["error"]
    return response


def delegate_task(
    state_dir: str | Path,
    *,
    agent_id: str,
    task: str,
    wait: bool = False,
    timeout_s: float = 30.0,
    runner_fn: RunnerFn | None = None,
    from_agent_id: str | None = None,
) -> dict[str, Any]:
    """Delegate `task` to `agent_id`, execute via `runner_fn(agent_node, task, inbox_messages)`,
    record output in `agent.last_result` + `runs.jsonl`, and report completion up to `parent_id`'s inbox."""
    clean_task = str(task or "").strip()
    if not clean_task:
        raise ValueError("Delegated task cannot be empty")
    if len(clean_task) > MAX_TASK_CHARS:
        clean_task = clean_task[:MAX_TASK_CHARS]

    store = AgentHierarchyStore(state_dir)
    with store.lock:
        agents = store.load_agents()
        resolved_id = store.resolve_agent_id(agent_id, agents)
        target = agents[resolved_id]
        if target.status in ("paused", "stopped"):
            raise ValueError(
                f"Cannot delegate task to agent {resolved_id!r} ({target.name!r}) while status is {target.status!r}"
            )
        sender_id = str(from_agent_id or target.parent_id or "coordinator").strip()
        sender_name = agents[sender_id].name if sender_id in agents else sender_id
        store.append_message(
            from_agent_id=sender_id,
            from_agent_name=sender_name,
            to_agent_id=target.id,
            to_agent_name=target.name,
            content=clean_task,
            kind="task_assignment",
        )

    outcome_box: dict[str, Any] = {}
    done_event = threading.Event()

    def _worker() -> None:
        cur_thread = threading.current_thread()
        try:
            outcome_box["res"] = _execute_agent_run(
                store,
                agent_id=resolved_id,
                task_text=clean_task,
                runner_fn=runner_fn,
                run_kind="delegation",
                report_to_parent=True,
            )
        except Exception as exc:  # noqa: BLE001
            outcome_box["res"] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "status": "error",
            }
        finally:
            _cleanup_active_thread(store.hierarchy_dir, resolved_id, cur_thread)
            done_event.set()

    worker_thread = threading.Thread(
        target=_worker,
        name=f"helix-subagent-{resolved_id}",
        daemon=True,
    )
    _register_active_thread(store.hierarchy_dir, resolved_id, worker_thread)
    worker_thread.start()

    if not wait:
        # Brief yield so trivial in-memory callbacks often complete cleanly while never blocking slow tasks
        done_event.wait(timeout=0.005)
        if done_event.is_set() and "res" in outcome_box:
            res = dict(outcome_box["res"])
            if res.get("ok"):
                res["window_event"] = build_agent_hierarchy_window_event(state_dir)
            return res
        live = store.get_agent(resolved_id)
        return {
            "ok": True,
            "status": "running",
            "queued": True,
            "agent_id": resolved_id,
            "task": clean_task,
            "agent": live.to_dict() if live is not None else {"id": resolved_id},
            "window_event": build_agent_hierarchy_window_event(state_dir),
        }

    finished = done_event.wait(timeout=max(0.01, float(timeout_s)))
    if not finished:
        live = store.get_agent(resolved_id)
        return {
            "ok": False,
            "error": f"Task delegation to {resolved_id!r} timed out after {timeout_s}s",
            "status": "running",
            "timed_out": True,
            "agent_id": resolved_id,
            "agent": live.to_dict() if live is not None else {"id": resolved_id},
        }

    res = dict(outcome_box["res"])
    if res.get("ok"):
        res["window_event"] = build_agent_hierarchy_window_event(state_dir)
    return res


def send_agent_message(
    state_dir: str | Path,
    *,
    from_agent_id: str,
    to_agent_id: str,
    content: str,
    kind: str = "message",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a structured parent/child/sibling message on the hierarchy message bus."""
    store = AgentHierarchyStore(state_dir)
    with store.lock:
        agents = store.load_agents()
        raw_from = str(from_agent_id or "coordinator").strip()
        if not raw_from:
            raise ValueError("from_agent_id cannot be empty")
        try:
            resolved_from = store.resolve_agent_id(raw_from, agents)
            from_name = agents[resolved_from].name
        except (KeyError, ValueError):
            resolved_from = raw_from
            from_name = raw_from

        raw_to = str(to_agent_id or "").strip()
        if not raw_to:
            raise ValueError("to_agent_id cannot be empty")
        if raw_to.lower() == "all":
            resolved_to = "all"
            to_name = "all"
        else:
            resolved_to = store.resolve_agent_id(raw_to, agents)
            to_name = agents[resolved_to].name

        record = store.append_message(
            from_agent_id=resolved_from,
            from_agent_name=from_name,
            to_agent_id=resolved_to,
            to_agent_name=to_name,
            content=content,
            kind=kind,
            metadata=metadata,
        )
    return {
        "ok": True,
        "message": record,
    }


def read_agent_inbox(
    state_dir: str | Path,
    *,
    agent_id: str,
    limit: int = 20,
    kind: str | None = None,
    include_sent: bool = False,
) -> dict[str, Any]:
    """Read structured messages from an agent's inbox (or full two-way transcript when `include_sent=True`)."""
    store = AgentHierarchyStore(state_dir)
    agents = store.load_agents()
    raw_target = str(agent_id or "").strip()
    if not raw_target:
        raise ValueError("agent_id cannot be empty")
    if raw_target in ("coordinator", "user", "operator") and raw_target not in agents:
        resolved_id = raw_target
    else:
        resolved_id = store.resolve_agent_id(raw_target, agents)
    msgs = store.read_messages(
        agent_id=resolved_id,
        limit=limit,
        kind=kind,
        include_sent=include_sent,
    )
    return {
        "ok": True,
        "agent_id": resolved_id,
        "count": len(msgs),
        "messages": msgs,
    }


def chat_with_agent(
    state_dir: str | Path,
    *,
    agent_id: str,
    user_message: str,
    runner_fn: RunnerFn | None = None,
    user_id: str = "user",
) -> dict[str, Any]:
    """Send a direct user message to a specific agent and persist both turns in `messages.jsonl`."""
    clean_msg = str(user_message or "").strip()
    if not clean_msg:
        raise ValueError("user_message cannot be empty")
    store = AgentHierarchyStore(state_dir)
    with store.lock:
        agents = store.load_agents()
        resolved_id = store.resolve_agent_id(agent_id, agents)
        target = agents[resolved_id]
        if target.status in ("paused", "stopped"):
            raise ValueError(
                f"Cannot chat with agent {resolved_id!r} ({target.name!r}) while status is {target.status!r}"
            )
        user_rec = store.append_message(
            from_agent_id=str(user_id or "user"),
            from_agent_name=str(user_id or "user"),
            to_agent_id=target.id,
            to_agent_name=target.name,
            content=clean_msg,
            kind="user_chat",
        )

    run_res = _execute_agent_run(
        store,
        agent_id=resolved_id,
        task_text=clean_msg,
        runner_fn=runner_fn,
        run_kind="chat",
        report_to_parent=False,
        chat_user_id=str(user_id or "user"),
    )
    transcript = store.read_messages(agent_id=resolved_id, limit=50, include_sent=True)
    if not run_res.get("ok"):
        return {
            "ok": False,
            "error": str(run_res.get("error") or "Agent chat failed"),
            "agent_id": resolved_id,
            "user_turn": user_rec,
            "messages": transcript,
        }
    return {
        "ok": True,
        "agent_id": resolved_id,
        "agent_name": run_res["agent"]["name"],
        "user_message": clean_msg,
        "reply": run_res["result"],
        "user_turn": user_rec,
        "agent_turn": run_res.get("reply_message"),
        "agent": run_res["agent"],
        "messages": transcript,
        "window_event": build_agent_hierarchy_window_event(state_dir),
    }


def get_hierarchy_tree(
    state_dir: str | Path,
    *,
    root_id: str | None = None,
    include_stopped: bool = False,
) -> dict[str, Any]:
    """Return nested JSON agent org chart + flat summary + UI `window_event`."""
    store = AgentHierarchyStore(state_dir)
    formatted = _format_tree_data(
        store,
        root_id=root_id,
        include_stopped=include_stopped,
    )
    window_ev = build_agent_hierarchy_window_event(
        state_dir,
        root_id=root_id,
        include_stopped=include_stopped,
    )
    return {
        "ok": True,
        "tree": formatted["tree"],
        "roots": formatted["tree"]["roots"],
        "agents": formatted["agents"],
        "summary": formatted["summary"],
        "text_tree": formatted["tree"]["text_tree"],
        "window_event": window_ev,
    }


def control_agent(
    state_dir: str | Path,
    *,
    agent_id: str,
    action: str,
    cascade: bool = False,
    new_parent_id: str | None = None,
    memory_notes: str | None = None,
) -> dict[str, Any]:
    """Control an agent's lifecycle (`pause`, `resume`, `stop`, `delete`, `reparent`, `update_notes`)."""
    act = str(action or "").strip().lower()
    if act not in AGENT_CONTROL_ACTIONS:
        raise ValueError(
            f"Unsupported control action {action!r}; expected one of {AGENT_CONTROL_ACTIONS}"
        )
    if act == "restore":
        return restore_persistent_agents(state_dir)

    store = AgentHierarchyStore(state_dir)
    if act == "reparent":
        moved = store.reparent_agent(agent_id, new_parent_id)
        return {
            "ok": True,
            "action": "reparent",
            "agent_id": moved.id,
            "affected_ids": [moved.id],
            "agent": moved.to_dict(),
            "window_event": build_agent_hierarchy_window_event(state_dir),
        }

    with store.lock:
        agents = store.load_agents()
        resolved_id = store.resolve_agent_id(agent_id, agents)
        target_ids = store.subtree_ids(resolved_id, agents) if cascade else [resolved_id]
        now = round(time.time(), 3)

        if act == "update_notes":
            agents[resolved_id].memory_notes = _normalize_memory_notes(memory_notes)
            agents[resolved_id].updated_at = now
            store.save_agents(agents)
            return {
                "ok": True,
                "action": "update_notes",
                "agent_id": resolved_id,
                "affected_ids": [resolved_id],
                "agent": agents[resolved_id].to_dict(),
                "window_event": build_agent_hierarchy_window_event(state_dir),
            }

        if act == "pause":
            affected: list[str] = []
            for tid in target_ids:
                node = agents[tid]
                if node.status == "stopped":
                    if not cascade:
                        raise ValueError(f"Cannot pause stopped agent {tid!r}")
                    continue
                node.status = "paused"
                node.updated_at = now
                affected.append(tid)
            store.save_agents(agents)
            return {
                "ok": True,
                "action": "pause",
                "agent_id": resolved_id,
                "cascade": bool(cascade),
                "affected_ids": affected,
                "agent": agents[resolved_id].to_dict(),
                "window_event": build_agent_hierarchy_window_event(state_dir),
            }

        if act == "resume":
            affected = []
            for tid in target_ids:
                node = agents[tid]
                if node.status == "stopped":
                    if not cascade:
                        raise ValueError(f"Cannot resume stopped agent {tid!r}")
                    continue
                if node.status in ("paused", "completed", "idle"):
                    node.status = "idle"
                    node.updated_at = now
                    affected.append(tid)
            store.save_agents(agents)
            return {
                "ok": True,
                "action": "resume",
                "agent_id": resolved_id,
                "cascade": bool(cascade),
                "affected_ids": affected,
                "agent": agents[resolved_id].to_dict(),
                "window_event": build_agent_hierarchy_window_event(state_dir),
            }

        if act == "stop":
            for tid in target_ids:
                agents[tid].status = "stopped"
                agents[tid].updated_at = now
            store.save_agents(agents)
            return {
                "ok": True,
                "action": "stop",
                "agent_id": resolved_id,
                "cascade": bool(cascade),
                "affected_ids": target_ids,
                "agent": agents[resolved_id].to_dict(),
                "window_event": build_agent_hierarchy_window_event(state_dir, include_stopped=True),
            }

        # act == "delete"
        target_node = agents[resolved_id]
        if target_node.children_ids and not cascade:
            raise ValueError(
                f"Agent {resolved_id!r} has children {target_node.children_ids}; "
                f"pass cascade=True to delete entire subtree"
            )
        parent_id = target_node.parent_id
        if parent_id is not None and parent_id in agents and parent_id not in target_ids:
            agents[parent_id].children_ids = [
                cid for cid in agents[parent_id].children_ids if cid not in target_ids
            ]
            agents[parent_id].updated_at = now
        for tid in target_ids:
            agents.pop(tid, None)
        store.save_agents(agents)
        return {
            "ok": True,
            "action": "delete",
            "agent_id": resolved_id,
            "cascade": bool(cascade),
            "affected_ids": target_ids,
            "window_event": build_agent_hierarchy_window_event(state_dir),
        }


def restore_persistent_agents(state_dir: str | Path) -> dict[str, Any]:
    """Reload all `persistent=True` agents cleanly on server restart, pruning transient
    `persistent=False` agents and resetting any stale `'running'` status to `'idle'`."""
    store = AgentHierarchyStore(state_dir)
    with store.lock:
        agents = store.load_agents()
        now = round(time.time(), 3)
        pruned_ids: list[str] = [aid for aid, node in agents.items() if not node.persistent]
        kept: dict[str, AgentNode] = {
            aid: node for aid, node in agents.items() if node.persistent
        }

        # Promote any persistent agent whose immediate parent was transient
        for node in kept.values():
            cur_pid = node.parent_id
            visited: set[str] = {node.id}
            while cur_pid is not None and cur_pid not in kept:
                if cur_pid in visited or cur_pid not in agents:
                    cur_pid = None
                    break
                visited.add(cur_pid)
                cur_pid = agents[cur_pid].parent_id
            node.parent_id = cur_pid

        reset_ids: list[str] = []
        for aid, node in kept.items():
            if node.status == "running":
                node.status = "idle"
                node.updated_at = now
                reset_ids.append(aid)

        store.save_agents(kept)

    formatted = _format_tree_data(store, include_stopped=True)
    return {
        "ok": True,
        "restored_count": len(kept),
        "reset_running_count": len(reset_ids),
        "reset_running_ids": reset_ids,
        "pruned_ephemeral_count": len(pruned_ids),
        "pruned_ephemeral_ids": pruned_ids,
        "agents": [a.to_dict() for a in sorted(kept.values(), key=lambda n: (n.created_at, n.id))],
        "tree": formatted["tree"],
        "window_event": build_agent_hierarchy_window_event(state_dir),
    }


def post_board_message(
    state_dir: str | Path,
    *,
    text: str,
    agent_id: str = "coordinator",
) -> dict[str, Any]:
    """Append a `#seq` message to `<state_dir>/agent_hierarchy/board.jsonl` and route `@mentions` / `@all`."""
    store = AgentHierarchyStore(state_dir)
    post, notified_ids = store.append_board_post(text=text, agent_id=agent_id)
    board_snapshot = store.read_board(since=None, limit=30)
    return {
        "ok": True,
        "seq": post["seq"],
        "post": post,
        "notified_agent_ids": notified_ids,
        "head": board_snapshot["head"],
        "window_event": build_agent_hierarchy_window_event(state_dir),
    }


def read_board_messages(
    state_dir: str | Path,
    *,
    since: int = 0,
    limit: int = 30,
) -> dict[str, Any]:
    """Read shared Swarm Message Board posts oldest-first after `since`."""
    store = AgentHierarchyStore(state_dir)
    res = store.read_board(since=since, limit=limit)
    return {
        "ok": True,
        "head": res["head"],
        "messages": res["messages"],
    }


def set_swarm_plan(
    state_dir: str | Path,
    *,
    goal: str | None = None,
    threads: list[Any] | None = None,
    tasks: list[Any] | None = None,
) -> dict[str, Any]:
    """Persist the Swarm Overview Plan (`goal`, `threads`, `tasks`) atomically to `plan.json`."""
    store = AgentHierarchyStore(state_dir)
    plan = store.save_plan(goal=goal, threads=threads, tasks=tasks)
    return {
        "ok": True,
        "plan": plan,
        "window_event": build_agent_hierarchy_window_event(state_dir),
    }


def get_swarm_plan(state_dir: str | Path) -> dict[str, Any]:
    """Read the persisted Swarm Overview Plan from `plan.json`."""
    store = AgentHierarchyStore(state_dir)
    return store.load_plan()


def get_swarm_overview(
    state_dir: str | Path,
    *,
    include_stopped: bool = False,
    board_limit: int = 30,
) -> dict[str, Any]:
    """Combine `plan`, `tree`, `roster`, and recent `board` messages into a single overview."""
    store = AgentHierarchyStore(state_dir)
    formatted = _format_tree_data(store, include_stopped=include_stopped)
    plan = store.load_plan()
    board = store.read_board(since=None, limit=board_limit)
    window_ev = build_agent_hierarchy_window_event(
        state_dir,
        include_stopped=include_stopped,
        board_limit=board_limit,
    )
    return {
        "ok": True,
        "plan": plan,
        "tree": formatted["tree"],
        "roster": formatted["agents"],
        "summary": formatted["summary"],
        "board": board,
        "window_event": window_ev,
    }


class _DualManagerMethod:
    """Descriptor allowing `AgentHierarchyManager` methods to be called either on the class
    (`AgentHierarchyManager.spawn_agent(state_dir, ...)`) or on a bound instance
    (`mgr = AgentHierarchyManager(state_dir, runner_fn=...); mgr.spawn_agent(...)`)."""

    def __init__(self, fn: Callable[..., Any], *, uses_runner: bool = False) -> None:
        self._fn = fn
        self._uses_runner = uses_runner

    def __get__(self, instance: "AgentHierarchyManager | None", owner: type | None = None) -> Callable[..., Any]:
        if instance is None:
            return self._fn

        def _bound(*args: Any, **kwargs: Any) -> Any:
            if self._uses_runner and kwargs.get("runner_fn") is None and instance.runner_fn is not None:
                kwargs["runner_fn"] = instance.runner_fn
            if args:
                return self._fn(*args, **kwargs)
            return self._fn(instance.state_dir, **kwargs)

        return _bound


class AgentHierarchyManager:
    """Execution, delegation, messaging, lifecycle, and Swarm board engine.

    Supports both class-level invocation (`AgentHierarchyManager.spawn_agent(state_dir, ...)`)
    and stateful instance invocation (`mgr = AgentHierarchyManager(state_dir, runner_fn=...)`).
    """

    def __init__(
        self,
        state_dir: str | Path,
        *,
        runner_fn: RunnerFn | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.runner_fn = runner_fn
        self.store = AgentHierarchyStore(self.state_dir)

    spawn_agent = _DualManagerMethod(spawn_agent, uses_runner=True)
    delegate_task = _DualManagerMethod(delegate_task, uses_runner=True)
    send_agent_message = _DualManagerMethod(send_agent_message)
    read_agent_inbox = _DualManagerMethod(read_agent_inbox)
    chat_with_agent = _DualManagerMethod(chat_with_agent, uses_runner=True)
    get_hierarchy_tree = _DualManagerMethod(get_hierarchy_tree)
    control_agent = _DualManagerMethod(control_agent)
    restore_persistent_agents = _DualManagerMethod(restore_persistent_agents)
    post_board_message = _DualManagerMethod(post_board_message)
    read_board_messages = _DualManagerMethod(read_board_messages)
    set_swarm_plan = _DualManagerMethod(set_swarm_plan)
    get_swarm_plan = _DualManagerMethod(get_swarm_plan)
    get_swarm_overview = _DualManagerMethod(get_swarm_overview)
    wait_for_agent = _DualManagerMethod(wait_for_agent)


# ---------------------------------------------------------------------------
# OpenAI Tool Schemas & Dispatcher
# ---------------------------------------------------------------------------
def get_agent_hierarchy_tool_schemas() -> list[dict[str, Any]]:
    """Return OpenAI function-calling tool schemas for HELIX multi-level agent hierarchies & Swarm board."""

    def _tool(
        name: str,
        description: str,
        properties: dict[str, Any],
        required: list[str],
    ) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    return [
        _tool(
            "harness_agent_spawn",
            "Spawn a persistent or ephemeral subagent in HELIX's multi-level agent hierarchy "
            "(up to 8 levels deep, with scoped tool/library/schedule capabilities and optional initial_task).",
            {
                "name": {
                    "type": "string",
                    "description": "Display/roster name for the subagent (e.g. 'research-lead', 'verifier').",
                },
                "role": {
                    "type": "string",
                    "description": "Agent role in the hierarchy (e.g. 'manager', 'lead', 'worker', 'verifier').",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Dedicated system prompt and operating instructions for this subagent.",
                },
                "parent_id": {
                    "type": "string",
                    "description": "Optional parent agent ID or name; omit for a top-level root/manager agent.",
                },
                "persistent": {
                    "type": "boolean",
                    "description": "Whether this agent persists across HELIX server restarts (default true).",
                },
                "capabilities": {
                    "type": "object",
                    "description": "Scoped permissions: {allowed_tools, library_section, can_spawn_children, schedules}.",
                    "properties": {
                        "allowed_tools": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional subset of tool names this subagent may invoke.",
                        },
                        "library_section": {
                            "type": "string",
                            "description": "Optional Context Library section scoped to this subagent.",
                        },
                        "can_spawn_children": {
                            "type": "boolean",
                            "description": "Whether this subagent may spawn its own sub-workers (default true).",
                        },
                        "schedules": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional schedule IDs or cron specs attached to this subagent.",
                        },
                    },
                },
                "memory_notes": {
                    "type": "string",
                    "description": "Initial persistent scratchpad notes surviving restarts.",
                },
                "initial_task": {
                    "type": "string",
                    "description": "Optional task to kick off immediately upon spawning.",
                },
                "wait": {
                    "type": "boolean",
                    "description": "When initial_task is given, wait synchronously for completion (default true).",
                },
            },
            ["name"],
        ),
        _tool(
            "harness_agent_tree",
            "Inspect the persistent multi-level agent org chart, live agent roster, Swarm Overview Plan, "
            "and shared board status (or optionally update the Swarm Overview Plan).",
            {
                "root_id": {
                    "type": "string",
                    "description": "Optional root agent ID or name to inspect a specific subtree.",
                },
                "include_stopped": {
                    "type": "boolean",
                    "description": "Include stopped agents in the returned tree (default false).",
                },
                "goal": {
                    "type": "string",
                    "description": "Optional Swarm Overview Plan goal update.",
                },
                "threads": {
                    "type": "array",
                    "items": {"description": "Thread summary string or structured thread object."},
                    "description": "Optional Swarm Overview Plan active work threads.",
                },
                "tasks": {
                    "type": "array",
                    "items": {"description": "Task item string or structured task object."},
                    "description": "Optional Swarm Overview Plan task checklist.",
                },
            },
            [],
        ),
        _tool(
            "harness_agent_delegate",
            "Delegate a bounded task to a subagent in the hierarchy, execute it, record last_result, "
            "and automatically post a completion report back to its parent's inbox.",
            {
                "agent_id": {
                    "type": "string",
                    "description": "Target subagent ID or unique name.",
                },
                "task": {
                    "type": "string",
                    "description": "Task instructions to execute.",
                },
                "wait": {
                    "type": "boolean",
                    "description": "Wait for the subagent to complete and return its result (default true).",
                },
                "timeout_s": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 600.0,
                    "description": "Timeout in seconds when waiting for task completion (default 30).",
                },
                "from_agent_id": {
                    "type": "string",
                    "description": "Optional delegating parent/peer agent ID.",
                },
            },
            ["agent_id", "task"],
        ),
        _tool(
            "harness_agent_message",
            "Send a structured message between agents (`op='send'`), read an agent's inbox (`op='inbox'`), "
            "or chat directly with a subagent (`op='chat'`).",
            {
                "op": {
                    "type": "string",
                    "enum": ["send", "inbox", "chat"],
                    "description": "Operation: 'send' a message, read 'inbox', or 'chat' interactively.",
                },
                "from_agent_id": {
                    "type": "string",
                    "description": "Sender agent ID/name (for 'send', default 'coordinator').",
                },
                "to_agent_id": {
                    "type": "string",
                    "description": "Recipient agent ID/name or 'all' (for 'send').",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Target agent ID/name (for 'inbox' or 'chat').",
                },
                "content": {
                    "type": "string",
                    "description": "Message text (for 'send' or 'chat').",
                },
                "kind": {
                    "type": "string",
                    "description": "Message kind tag (default 'message').",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "Maximum inbox messages to return (default 20).",
                },
            },
            [],
        ),
        _tool(
            "harness_agent_control",
            "Control an agent or entire subtree in the hierarchy: pause, resume, stop, delete, "
            "reparent, update_notes, or restore persistent agents.",
            {
                "agent_id": {
                    "type": "string",
                    "description": "Target agent ID or unique name (optional only when action='restore').",
                },
                "action": {
                    "type": "string",
                    "enum": ["pause", "resume", "stop", "delete", "reparent", "update_notes", "restore"],
                    "description": "Lifecycle control action to perform.",
                },
                "cascade": {
                    "type": "boolean",
                    "description": "Apply pause/resume/stop/delete recursively across the agent's subtree.",
                },
                "new_parent_id": {
                    "type": "string",
                    "description": "New parent agent ID when action='reparent' (empty string for root).",
                },
                "memory_notes": {
                    "type": "string",
                    "description": "Updated persistent scratchpad text when action='update_notes'.",
                },
            },
            ["action"],
        ),
        _tool(
            "harness_board_post",
            "Post a message to the shared Swarm Message Board with monotonic #seq numbering "
            "and automatic @mention / @all inbox routing.",
            {
                "text": {
                    "type": "string",
                    "description": "Message text to post on the shared Swarm board (use @name or @all to notify).",
                },
                "agent_id": {
                    "type": "string",
                    "description": "Posting agent ID or name (default 'coordinator').",
                },
            },
            ["text"],
        ),
        _tool(
            "harness_board_read",
            "Read messages from the shared Swarm Message Board oldest-first after a sequence number.",
            {
                "since": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Return messages with seq > since (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "Maximum board messages to return (default 30).",
                },
            },
            [],
        ),
    ]


def dispatch_agent_hierarchy_tool(
    name: str,
    arguments: dict[str, Any] | str | None,
    *,
    state_dir: str | Path,
    runner_fn: RunnerFn | None = None,
) -> dict[str, Any]:
    """Safe dispatcher for all `harness_agent_*` and `harness_board_*` OpenAI tool calls."""
    try:
        if state_dir is None:
            return {"ok": False, "error": "agent hierarchy tools require a writable state_dir"}

        if arguments is None or arguments == "":
            params: dict[str, Any] = {}
        elif isinstance(arguments, str):
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "tool arguments must be a JSON object"}
            params = parsed
        elif isinstance(arguments, dict):
            params = arguments
        else:
            return {"ok": False, "error": "tool arguments must be a dict or JSON object string"}

        raw_name = str(name or "").strip()
        short = raw_name[len("harness_"):] if raw_name.startswith("harness_") else raw_name

        if short == "agent_spawn":
            return spawn_agent(
                state_dir,
                name=str(params.get("name") or ""),
                role=str(params.get("role") or "worker"),
                system_prompt=str(params.get("system_prompt") or ""),
                parent_id=params.get("parent_id"),
                persistent=bool(params.get("persistent", True)),
                capabilities=params.get("capabilities"),
                memory_notes=params.get("memory_notes", ""),
                initial_task=params.get("initial_task"),
                runner_fn=runner_fn,
                wait=bool(params.get("wait", True)),
                background=bool(params.get("background", False)),
                timeout_s=float(params.get("timeout_s", 30.0)),
                agent_id=params.get("agent_id"),
            )

        if short == "agent_tree":
            if any(k in params and params[k] is not None for k in ("goal", "threads", "tasks")):
                set_swarm_plan(
                    state_dir,
                    goal=params.get("goal"),
                    threads=params.get("threads"),
                    tasks=params.get("tasks"),
                )
            res = get_hierarchy_tree(
                state_dir,
                root_id=params.get("root_id"),
                include_stopped=bool(params.get("include_stopped", False)),
            )
            res["plan"] = get_swarm_plan(state_dir)
            res["board"] = AgentHierarchyStore(state_dir).read_board(since=None, limit=30)
            return res

        if short == "agent_delegate":
            return delegate_task(
                state_dir,
                agent_id=str(params.get("agent_id") or ""),
                task=str(params.get("task") or ""),
                wait=bool(params.get("wait", True)),
                timeout_s=float(params.get("timeout_s", 30.0)),
                runner_fn=runner_fn,
                from_agent_id=params.get("from_agent_id"),
            )

        if short == "agent_message":
            op = str(params.get("op") or "").strip().lower()
            if not op:
                if params.get("to_agent_id") and params.get("content"):
                    op = "send"
                elif params.get("agent_id") and params.get("content"):
                    op = "chat"
                else:
                    op = "inbox"
            if op == "send":
                return send_agent_message(
                    state_dir,
                    from_agent_id=str(params.get("from_agent_id") or "coordinator"),
                    to_agent_id=str(params.get("to_agent_id") or params.get("agent_id") or ""),
                    content=str(params.get("content") or ""),
                    kind=str(params.get("kind") or "message"),
                )
            if op == "inbox":
                return read_agent_inbox(
                    state_dir,
                    agent_id=str(params.get("agent_id") or params.get("to_agent_id") or ""),
                    limit=int(params.get("limit") or 20),
                    kind=params.get("kind"),
                    include_sent=bool(params.get("include_sent", False)),
                )
            if op == "chat":
                return chat_with_agent(
                    state_dir,
                    agent_id=str(params.get("agent_id") or params.get("to_agent_id") or ""),
                    user_message=str(params.get("content") or params.get("user_message") or ""),
                    runner_fn=runner_fn,
                )
            return {"ok": False, "error": f"Unknown harness_agent_message op {op!r}"}

        if short == "agent_chat":
            return chat_with_agent(
                state_dir,
                agent_id=str(params.get("agent_id") or ""),
                user_message=str(params.get("user_message") or params.get("content") or ""),
                runner_fn=runner_fn,
            )

        if short == "agent_control":
            act = str(params.get("action") or "").strip().lower()
            if act == "restore":
                return restore_persistent_agents(state_dir)
            return control_agent(
                state_dir,
                agent_id=str(params.get("agent_id") or ""),
                action=act,
                cascade=bool(params.get("cascade", False)),
                new_parent_id=params.get("new_parent_id"),
                memory_notes=params.get("memory_notes"),
            )

        if short == "board_post":
            return post_board_message(
                state_dir,
                text=str(params.get("text") or ""),
                agent_id=str(params.get("agent_id") or "coordinator"),
            )

        if short == "board_read":
            return read_board_messages(
                state_dir,
                since=int(params.get("since") or 0),
                limit=int(params.get("limit") or 30),
            )

        if short == "swarm_plan":
            if any(k in params and params[k] is not None for k in ("goal", "threads", "tasks")):
                return set_swarm_plan(
                    state_dir,
                    goal=params.get("goal"),
                    threads=params.get("threads"),
                    tasks=params.get("tasks"),
                )
            return get_swarm_overview(
                state_dir,
                include_stopped=bool(params.get("include_stopped", False)),
            )

        return {"ok": False, "error": f"Unknown agent hierarchy tool {name!r}"}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return {"ok": False, "error": str(exc)}


__all__ = [
    "AGENTS_FILENAME",
    "AGENT_CONTROL_ACTIONS",
    "AGENT_HIERARCHY_SAFE_KINDS",
    "AGENT_HIERARCHY_TOOL_NAMES",
    "AGENT_STATUSES",
    "AgentHierarchyManager",
    "AgentHierarchyStore",
    "AgentNode",
    "BOARD_FILENAME",
    "HIERARCHY_DIRNAME",
    "HIERARCHY_STORE_SCHEMA",
    "MAX_HIERARCHY_DEPTH",
    "MAX_PERSISTENT_AGENTS",
    "MAX_TOTAL_AGENTS",
    "MESSAGES_FILENAME",
    "PLAN_FILENAME",
    "RUNS_FILENAME",
    "SWARM_PLAN_SCHEMA",
    "VERSION",
    "WINDOW_EVENT_KIND",
    "WINDOW_EVENT_SCHEMA",
    "build_agent_hierarchy_window_event",
    "chat_with_agent",
    "control_agent",
    "delegate_task",
    "dispatch_agent_hierarchy_tool",
    "get_agent_hierarchy_tool_schemas",
    "get_hierarchy_tree",
    "get_swarm_overview",
    "get_swarm_plan",
    "normalize_capabilities",
    "post_board_message",
    "read_agent_inbox",
    "read_board_messages",
    "resolve_hierarchy_dir",
    "restore_persistent_agents",
    "send_agent_message",
    "set_swarm_plan",
    "spawn_agent",
    "wait_for_agent",
]
