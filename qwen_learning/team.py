"""Multi-agent team coordination hub: sessions, flat/hierarchical/hybrid topologies,
inter-agent messaging (DMs, channels, threads, @mentions, broadcasts), shared task
board (subtasks, dependencies, handoffs, escalations, peer review), atomic resource/file
claims, and flat-coordination consensus proposals.

Everything is bounded, atomic, cross-process locked, audited, and zero-external-dep.
State lives under `<state_dir>/team.json` and `<state_dir>/team-events.jsonl`, with
per-session transcripts in `<state_dir>/team-sessions/<session>.jsonl`.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import queue
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import mailbox

VERSION = 1
TOPOLOGIES = ("flat", "hierarchy", "hybrid")
ROLES = ("boss", "lead", "worker", "peer")
SESSION_STATUSES = ("idle", "working", "waiting", "paused", "stopped")
CLIENT_KINDS = ("local_llm", "external_ide", "operator")
PRIORITIES = ("low", "normal", "high", "urgent")
TASK_STATUSES = ("open", "assigned", "claimed", "in_review", "blocked", "completed", "cancelled")
MESSAGE_KINDS = (
    "message", "task", "handoff", "escalation", "decision", "status",
    "broadcast", "review", "proposal", "system",
)

MAX_SESSIONS = 12
MAX_SUBAGENTS_PER_AGENT_CAP = 5
DEFAULT_ALLOW_SUBAGENTS = False
DEFAULT_MAX_SUBAGENTS_PER_AGENT = 2
MAX_CHANNELS = 32
MAX_MESSAGES = 512
MAX_TASKS = 256
MAX_RESOURCES = 128
MAX_PROPOSALS = 64
MAX_EVENTS = 1024
MAX_EPISODES = 512
MAX_RACE_CANDIDATES = 6
MAX_TRANSCRIPT = 256
MAX_TEXT = 4000
MAX_TITLE = 180
MAX_DESC = 1200
MAX_PERSONA = 800
MAX_SPECIALTY = 120
MAX_RESOURCE_NAME = 260
MAX_TIERS = 3
DEFAULT_RESOURCE_TTL = 1800
MAX_RESOURCE_TTL = 86400
RLVR_EPISODE_SCHEMA = "helix-team-rlvr-v1"
RLVR_SPLIT_SALT = "helix-frontier-split-v1"

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
CHANNEL_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
RACE_GROUP_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
DEFAULT_CHANNEL = "general"
SYSTEM_SENDER = "operator"

MIN_ROUNDTABLE_SEATS = 2
ROUNDTABLE_SEATS: tuple[dict[str, str], ...] = (
    {"name": "facilitator", "specialty": "Chair, framing & synthesis",
     "persona": "You guide the roundtable, sharpen the core question, surface disagreements, and pull threads together clearly."},
    {"name": "architect", "specialty": "Systems design & tradeoffs",
     "persona": "You analyze architecture, interfaces, invariants, and long-term tradeoffs crisply."},
    {"name": "builder", "specialty": "Implementation & concrete prototypes",
     "persona": "You turn abstract plans into concrete, minimal, actionable implementations and code."},
    {"name": "critic", "specialty": "Red-team stress testing & edge cases",
     "persona": "You challenge assumptions, find failure modes and edge cases, and ask what could break."},
    {"name": "researcher", "specialty": "Evidence, literature & prior art",
     "persona": "You gather facts, compare prior approaches, and ground proposals in verifiable evidence."},
    {"name": "verifier", "specialty": "Proofs, tests & reproducibility",
     "persona": "You insist on falsifiable checks, exact verification criteria, and reproducible benchmarks."},
    {"name": "strategist", "specialty": "Roadmap, scope & priorities",
     "persona": "You evaluate impact vs effort, cut unnecessary scope, and sequence milestones cleanly."},
    {"name": "designer", "specialty": "UX, ergonomics & clarity",
     "persona": "You champion user workflows, readability, clear affordances, and frictionless interaction."},
    {"name": "optimizer", "specialty": "Performance, latency & efficiency",
     "persona": "You identify bottlenecks, memory/compute budgets, and high-leverage speedups."},
    {"name": "security", "specialty": "Threat modeling & safety invariants",
     "persona": "You audit trust boundaries, input validation, least privilege, and failure isolation."},
    {"name": "analyst", "specialty": "Metrics, failure modes & telemetry",
     "persona": "You define measurable signals, diagnose anomalies, and track outcomes quantitatively."},
    {"name": "synthesizer", "specialty": "Decision capture & crisp takeaways",
     "persona": "You distill multi-agent debate into clear decisions, owners, and concrete next steps."},
)

TEMPLATES: dict[str, dict] = {
    "flat_trio": {
        "label": "Flat Peer Trio",
        "description": "Three equal peer sessions collaborating directly with shared channels, open tasks, and consensus voting.",
        "topology": "flat",
        "allow_peer_chat": True,
        "channels": [
            {"name": "general", "topic": "Main peer coordination room"},
            {"name": "design", "topic": "Architecture ideas & tradeoffs"},
            {"name": "review", "topic": "Peer review & verification"},
        ],
        "sessions": [
            {"name": "architect", "role": "peer", "specialty": "System design & task breakdown",
             "persona": "You think clearly about architecture, tradeoffs, interfaces, and crisp task breakdowns."},
            {"name": "builder", "role": "peer", "specialty": "Implementation & execution",
             "persona": "You execute concrete steps cleanly, verify outputs, and flag blockers early."},
            {"name": "reviewer", "role": "peer", "specialty": "Verification, edge cases & critique",
             "persona": "You check claims, catch edge cases, verify accuracy, and give concise constructive reviews."},
        ],
    },
    "flat_research": {
        "label": "Flat Research Squad",
        "description": "Three equal research peers exploring, synthesizing, and stress-testing findings together.",
        "topology": "flat",
        "allow_peer_chat": True,
        "channels": [
            {"name": "general", "topic": "Research coordination"},
            {"name": "findings", "topic": "Verified facts & sources"},
        ],
        "sessions": [
            {"name": "scout", "role": "peer", "specialty": "Discovery & information gathering",
             "persona": "You search, explore primary evidence, and share grounded observations with peers."},
            {"name": "analyst", "role": "peer", "specialty": "Synthesis & structured reasoning",
             "persona": "You connect observations into crisp models, tables, and actionable plans."},
            {"name": "critic", "role": "peer", "specialty": "Adversarial review & fact checking",
             "persona": "You challenge unsupported assumptions and verify every conclusion before sign-off."},
        ],
    },
    "boss_workers": {
        "label": "Boss + Specialist Workers",
        "description": "One coordinator boss delegating bounded tasks to three specialist workers.",
        "topology": "hierarchy",
        "allow_peer_chat": True,
        "channels": [
            {"name": "general", "topic": "Team announcements & status"},
            {"name": "ops", "topic": "Task delegation & completions"},
        ],
        "sessions": [
            {"name": "helix", "role": "boss", "tier": 0, "parent": None,
             "specialty": "Coordinator & final synthesizer",
             "persona": "You are the team boss: break goals into bounded subtasks, delegate to specialists, and synthesize verified results."},
            {"name": "coder", "role": "worker", "tier": 1, "parent": "helix",
             "specialty": "Code & technical implementation",
             "persona": "You carry out technical and coding tasks assigned by the boss and reply with concise verified outcomes."},
            {"name": "researcher", "role": "worker", "tier": 1, "parent": "helix",
             "specialty": "Research, search & documentation",
             "persona": "You gather evidence, inspect docs/memory, and deliver concise grounded briefs to your lead."},
            {"name": "verifier", "role": "worker", "tier": 1, "parent": "helix",
             "specialty": "Testing, math & independent verification",
             "persona": "You independently check answers, run verification tools, and flag any unverified claims."},
        ],
    },
    "two_tier_org": {
        "label": "2-Tier Hierarchy (Boss -> Leads -> Workers)",
        "description": "Structured two-tier organization with a boss, two team leads, and specialist workers underneath.",
        "topology": "hierarchy",
        "allow_peer_chat": True,
        "channels": [
            {"name": "general", "topic": "Org-wide announcements"},
            {"name": "engineering", "topic": "Engineering lead & builders"},
            {"name": "quality", "topic": "QA lead & verification"},
        ],
        "sessions": [
            {"name": "helix", "role": "boss", "tier": 0, "parent": None,
             "specialty": "Executive coordinator",
             "persona": "You set strategy, delegate workstreams to your leads, resolve escalations, and deliver the final answer."},
            {"name": "eng-lead", "role": "lead", "tier": 1, "parent": "helix",
             "specialty": "Engineering lead",
             "persona": "You translate boss goals into concrete worker tasks for your engineering squad and report verified progress up."},
            {"name": "qa-lead", "role": "lead", "tier": 1, "parent": "helix",
             "specialty": "Verification & quality lead",
             "persona": "You direct verification workers, audit deliverables, and report pass/fail evidence to the boss."},
            {"name": "backend", "role": "worker", "tier": 2, "parent": "eng-lead",
             "specialty": "Backend & systems",
             "persona": "You execute backend/data tasks for eng-lead and escalate blockers clearly."},
            {"name": "frontend", "role": "worker", "tier": 2, "parent": "eng-lead",
             "specialty": "UI & UX",
             "persona": "You execute UI/UX tasks for eng-lead and coordinate interfaces cleanly."},
            {"name": "tester", "role": "worker", "tier": 2, "parent": "qa-lead",
             "specialty": "Test & verification execution",
             "persona": "You test edge cases, verify receipts, and report exact outcomes to qa-lead."},
        ],
    },
    "hybrid_squad": {
        "label": "Hybrid Hierarchy + Open Channels",
        "description": "Clear boss/lead ownership combined with open cross-squad channels for rapid peer collaboration.",
        "topology": "hybrid",
        "allow_peer_chat": True,
        "channels": [
            {"name": "general", "topic": "All-hands coordination"},
            {"name": "architecture", "topic": "Cross-squad technical consultation"},
            {"name": "review", "topic": "Open peer review board"},
        ],
        "sessions": [
            {"name": "helix", "role": "boss", "tier": 0, "parent": None,
             "specialty": "Mission lead & synthesizer",
             "persona": "You guide direction, delegate milestones, and synthesize the team's collective output."},
            {"name": "build-lead", "role": "lead", "tier": 1, "parent": "helix",
             "specialty": "Build squad lead",
             "persona": "You coordinate builders and collaborate openly in #architecture with the verify squad."},
            {"name": "verify-lead", "role": "lead", "tier": 1, "parent": "helix",
             "specialty": "Verification squad lead",
             "persona": "You coordinate verification and give rapid peer feedback in #review."},
            {"name": "builder", "role": "worker", "tier": 2, "parent": "build-lead",
             "specialty": "Implementation specialist",
             "persona": "You build solutions cleanly, claim resources before editing, and collaborate with reviewer."},
            {"name": "reviewer", "role": "worker", "tier": 2, "parent": "verify-lead",
             "specialty": "Review & safety specialist",
             "persona": "You inspect work, verify correctness, and help peers converge cleanly."},
        ],
    },
    "alpha_evolve": {
        "label": "AlphaEvolve Kernel & Math Arena",
        "description": "Three-session hybrid discovery squad (kernel-proposer, gpu-bench-verifier, correctness-auditor) for verified kernel/math evolution, speculative races, and RLVR episode emission.",
        "topology": "hybrid",
        "allow_peer_chat": True,
        "channels": [
            {"name": "general", "topic": "AlphaEvolve arena coordination"},
            {"name": "proposals", "topic": "Candidate conjectures, heuristics & kernel mutations"},
            {"name": "receipts", "topic": "Sealed verification receipts & benchmark deltas"},
        ],
        "sessions": [
            {"name": "kernel-proposer", "role": "boss", "tier": 0, "parent": None,
             "specialty": "Conjecture, heuristic & CUDA/Triton kernel synthesis",
             "persona": "You synthesize bounded solver heuristics and kernel mutations, launch speculative verification races, and never claim an unverified speedup or proof."},
            {"name": "gpu-bench-verifier", "role": "worker", "tier": 1, "parent": "kernel-proposer",
             "specialty": "Sandboxed GPU benchmarking & latency/throughput measurement",
             "persona": "You benchmark candidate kernels inside bounded sandboxes, measure exact speedups against baseline, and attach structured receipts."},
            {"name": "correctness-auditor", "role": "worker", "tier": 1, "parent": "kernel-proposer",
             "specialty": "Bit-exactness, Freivalds & ECPP independent verification",
             "persona": "You independently verify mathematical certificates, bit-exactness, and Freivalds/edge-case invariants — rejecting any candidate with drift or missing proof."},
        ],
    },
}


# ---------------------------------------------------------------------------
# Locking & atomic persistence
# ---------------------------------------------------------------------------
_TEAM_THREAD_LOCK = threading.RLock()


@contextlib.contextmanager
def _team_lock(state_dir):
    lock_path = Path(state_dir) / "team.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _TEAM_THREAD_LOCK:
        fh = lock_path.open("a+b")
        locked = False
        try:
            try:
                import fcntl  # type: ignore[import-not-found]
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            except ImportError:
                try:
                    import msvcrt
                    fh.seek(0)
                    for _ in range(50):
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                            locked = True
                            break
                        except OSError:
                            time.sleep(0.02)
                except Exception:
                    pass
            yield
        finally:
            if locked:
                try:
                    import fcntl  # type: ignore[import-not-found]
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except ImportError:
                    try:
                        import msvcrt
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
            fh.close()


def _state_path(state_dir) -> Path:
    return Path(state_dir) / "team.json"


def _events_path(state_dir) -> Path:
    return Path(state_dir) / "team-events.jsonl"


def _episodes_path(state_dir) -> Path:
    return Path(state_dir) / "team-episodes.jsonl"


def _transcript_path(state_dir, session_name: str) -> Path:
    return Path(state_dir) / "team-sessions" / f"{session_name}.jsonl"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _append_bounded_jsonl(path: Path, entry: dict, cap: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if path.is_file():
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                if raw.strip():
                    lines.append(raw.strip())
        except OSError:
            lines = []
    lines.append(json.dumps(entry, separators=(",", ":"), sort_keys=True, default=str))
    lines = lines[-cap:]
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
            stream.flush()
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ---------------------------------------------------------------------------
# In-process live pub/sub event bus (drives SSE & reactive orchestrator wakeups)
# ---------------------------------------------------------------------------
class _EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, set[queue.Queue]] = {}

    @staticmethod
    def _key(state_dir) -> str:
        return str(Path(state_dir).resolve())

    def subscribe(self, state_dir, maxsize: int = 256) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=maxsize)
        key = self._key(state_dir)
        with self._lock:
            self._subs.setdefault(key, set()).add(q)
        return q

    def unsubscribe(self, state_dir, q: queue.Queue) -> None:
        key = self._key(state_dir)
        with self._lock:
            bucket = self._subs.get(key)
            if bucket is not None:
                bucket.discard(q)
                if not bucket:
                    self._subs.pop(key, None)

    def publish(self, state_dir, event: dict) -> None:
        key = self._key(state_dir)
        with self._lock:
            targets = list(self._subs.get(key, ()))
        for q in targets:
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass


EVENT_BUS = _EventBus()


def subscribe(state_dir, maxsize: int = 256) -> queue.Queue:
    """Subscribe to live team events for `state_dir` (returns a Queue)."""
    return EVENT_BUS.subscribe(state_dir, maxsize=maxsize)


def unsubscribe(state_dir, q: queue.Queue) -> None:
    """Remove an event subscription queue."""
    EVENT_BUS.unsubscribe(state_dir, q)


def _audit(state_dir, event: str, detail: dict) -> None:
    try:
        from .audit import append_audit
        append_audit(state_dir, event, detail)
    except (ImportError, OSError, ValueError, TypeError):
        pass


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _validate_name(value, label="name") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    clean = value.strip().lower()
    if not NAME_RE.fullmatch(clean):
        raise ValueError(f"{label} must match ^[a-z][a-z0-9_-]{{0,31}}$")
    return clean


def _validate_channel(value) -> str:
    if not isinstance(value, str):
        raise ValueError("channel must be a string")
    clean = value.strip().lower().lstrip("#")
    if not CHANNEL_RE.fullmatch(clean):
        raise ValueError("channel must match ^[a-z][a-z0-9_-]{0,31}$")
    return clean


def _validate_text(value, label="text", limit=MAX_TEXT) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    clean = value.strip()
    if len(clean) > limit:
        raise ValueError(f"{label} must be at most {limit} characters")
    if "<" in clean and (">" in clean or "script" in clean.lower()):
        raise ValueError("no HTML-like content")
    return clean


def _validate_resource(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("resource must be a non-empty string")
    clean = value.strip().replace("\\", "/")
    while "//" in clean:
        clean = clean.replace("//", "/")
    if len(clean) > MAX_RESOURCE_NAME:
        raise ValueError(f"resource name must be at most {MAX_RESOURCE_NAME} characters")
    if any(ch in clean for ch in ("\n", "\r", "\x00", "<", ">")):
        raise ValueError("resource name contains forbidden characters")
    return clean


# ---------------------------------------------------------------------------
# State model & defaults
# ---------------------------------------------------------------------------
def _default_state() -> dict:
    now = round(time.time())
    return {
        "version": VERSION,
        "seq": 0,
        "topology": "flat",
        "allow_peer_chat": True,
        "allow_subagents": DEFAULT_ALLOW_SUBAGENTS,
        "max_subagents_per_agent": DEFAULT_MAX_SUBAGENTS_PER_AGENT,
        "boss": "helix",
        "sessions": [
            {
                "name": "helix",
                "role": "peer",
                "tier": 0,
                "parent": None,
                "specialty": "Primary coordinator",
                "persona": "",
                "model": None,
                "status": "idle",
                "client_kind": "local_llm",
                "channels": [DEFAULT_CHANNEL],
                "current_task_id": None,
                "turns_completed": 0,
                "created_at": now,
                "last_active_at": now,
                "builtin": True,
                "instance_state_dir": None,
            }
        ],
        "channels": [
            {"name": DEFAULT_CHANNEL, "topic": "Main team coordination channel",
             "created_at": now, "created_by": "system"}
        ],
        "messages": [],
        "tasks": [],
        "resources": {},
        "proposals": [],
        "updated_at": now,
    }


def _load_state(state_dir) -> dict:
    path = _state_path(state_dir)
    if not path.is_file():
        return _default_state()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return _default_state()
    if not isinstance(raw, dict):
        return _default_state()
    base = _default_state()
    base["seq"] = int(raw.get("seq", 0)) if type(raw.get("seq")) is int else 0
    if raw.get("topology") in TOPOLOGIES:
        base["topology"] = raw["topology"]
    base["allow_peer_chat"] = bool(raw.get("allow_peer_chat", True))
    base["allow_subagents"] = bool(raw.get("allow_subagents", DEFAULT_ALLOW_SUBAGENTS))
    raw_max_sub = raw.get("max_subagents_per_agent", DEFAULT_MAX_SUBAGENTS_PER_AGENT)
    if type(raw_max_sub) is int and 0 <= raw_max_sub <= MAX_SUBAGENTS_PER_AGENT_CAP:
        base["max_subagents_per_agent"] = raw_max_sub
    if isinstance(raw.get("boss"), str) and raw["boss"]:
        base["boss"] = raw["boss"][:32]
    if isinstance(raw.get("sessions"), list) and raw["sessions"]:
        base["sessions"] = [s for s in raw["sessions"][:MAX_SESSIONS] if isinstance(s, dict) and s.get("name")]
    if isinstance(raw.get("channels"), list) and raw["channels"]:
        base["channels"] = [c for c in raw["channels"][:MAX_CHANNELS] if isinstance(c, dict) and c.get("name")]
    if not any(c.get("name") == DEFAULT_CHANNEL for c in base["channels"]):
        base["channels"].insert(0, {"name": DEFAULT_CHANNEL, "topic": "Main team coordination channel",
                                    "created_at": round(time.time()), "created_by": "system"})
    if isinstance(raw.get("messages"), list):
        base["messages"] = [m for m in raw["messages"][-MAX_MESSAGES:] if isinstance(m, dict)]
    if isinstance(raw.get("tasks"), list):
        base["tasks"] = [t for t in raw["tasks"][-MAX_TASKS:] if isinstance(t, dict)]
    if isinstance(raw.get("resources"), dict):
        base["resources"] = dict(raw["resources"])
    if isinstance(raw.get("proposals"), list):
        base["proposals"] = [p for p in raw["proposals"][-MAX_PROPOSALS:] if isinstance(p, dict)]
    if type(raw.get("updated_at")) is int:
        base["updated_at"] = raw["updated_at"]
    return base


def _prune_expired_resources(state: dict, now: int | None = None) -> int:
    current = round(time.time()) if now is None else int(now)
    resources = state.get("resources")
    if not isinstance(resources, dict):
        state["resources"] = {}
        return 0
    expired = [key for key, item in resources.items()
               if not isinstance(item, dict) or int(item.get("expires_at", 0)) <= current]
    for key in expired:
        resources.pop(key, None)
    return len(expired)


def _emit(state_dir, state: dict, event_type: str, data: dict) -> dict:
    state["seq"] = int(state.get("seq", 0)) + 1
    state["updated_at"] = round(time.time())
    event = {
        "seq": state["seq"],
        "type": event_type,
        "at": state["updated_at"],
        "data": data,
    }
    _atomic_write_json(_state_path(state_dir), state)
    try:
        _append_bounded_jsonl(_events_path(state_dir), event, MAX_EVENTS)
    except OSError:
        pass
    EVENT_BUS.publish(state_dir, event)
    return event


def _find_session(state: dict, name: str) -> dict | None:
    for item in state["sessions"]:
        if item.get("name") == name:
            return item
    return None


def _would_create_cycle(sessions: list[dict], node: str, new_parent: str | None) -> bool:
    if new_parent is None:
        return False
    if new_parent == node:
        return True
    parent_map = {s["name"]: s.get("parent") for s in sessions}
    cursor = new_parent
    seen = {node}
    while cursor is not None:
        if cursor in seen:
            return True
        seen.add(cursor)
        cursor = parent_map.get(cursor)
    return False


def _sync_company_mode(state_dir, topology: str) -> None:
    """Keep legacy company.py mode aligned (best-effort, never raises)."""
    try:
        from . import company
        target = "flat" if topology == "flat" else "company"
        company.set_mode(state_dir, target, actor="team")
    except Exception:  # noqa: BLE001
        pass


def _provision_instance_dir(name: str, *, parent=None, tier=None, actor="team") -> str | None:
    """Create or fetch an isolated instances.py state dir for a session (best-effort)."""
    try:
        from . import instances
        if name == instances.BUILTIN:
            return None
        try:
            entry = instances.get_instance(name)
            return entry.get("state_dir")
        except ValueError:
            pass
        entry = instances.create_instance(
            name, parent=parent, tier=tier, raw=True, created_by=actor[:64]
        )
        return entry.get("state_dir")
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Topology & Templates
# ---------------------------------------------------------------------------
def list_templates() -> list[dict]:
    return [
        {
            "id": key,
            "label": tpl["label"],
            "description": tpl["description"],
            "topology": tpl["topology"],
            "session_count": len(tpl["sessions"]),
            "roles": [s["name"] + ":" + s["role"] for s in tpl["sessions"]],
        }
        for key, tpl in TEMPLATES.items()
    ]


def _validate_max_subagents(value) -> int:
    if isinstance(value, bool):
        raise ValueError(f"max_subagents_per_agent must be an integer 0..{MAX_SUBAGENTS_PER_AGENT_CAP}")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"max_subagents_per_agent must be an integer 0..{MAX_SUBAGENTS_PER_AGENT_CAP}")
    try:
        limit = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_subagents_per_agent must be an integer 0..{MAX_SUBAGENTS_PER_AGENT_CAP}") from exc
    if limit < 0 or limit > MAX_SUBAGENTS_PER_AGENT_CAP:
        raise ValueError(f"max_subagents_per_agent must be between 0 and {MAX_SUBAGENTS_PER_AGENT_CAP}")
    return limit


def set_subagent_policy(state_dir, *, allow_subagents: bool | None = None,
                        max_subagents_per_agent: int | None = None,
                        actor: str = "operator") -> dict:
    """Configure whether agents may spawn bounded subagents in flat, hierarchy, or hybrid mode."""
    validated_max = (
        _validate_max_subagents(max_subagents_per_agent)
        if max_subagents_per_agent is not None
        else None
    )
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if allow_subagents is not None:
            state["allow_subagents"] = bool(allow_subagents)
        if validated_max is not None:
            state["max_subagents_per_agent"] = validated_max
        event = _emit(state_dir, state, "subagent_policy_changed", {
            "allow_subagents": state["allow_subagents"],
            "max_subagents_per_agent": state["max_subagents_per_agent"],
            "max_sessions": MAX_SESSIONS,
            "actor": str(actor)[:64],
        })
    _audit(state_dir, "team_subagent_policy_changed", event["data"])
    return status(state_dir)


def set_topology(state_dir, topology: str, *, allow_peer_chat: bool | None = None,
                 boss: str | None = None, allow_subagents: bool | None = None,
                 max_subagents_per_agent: int | None = None,
                 actor: str = "operator") -> dict:
    """Switch coordination topology between flat, hierarchy, and hybrid without deleting history."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {TOPOLOGIES}")
    validated_max = (
        _validate_max_subagents(max_subagents_per_agent)
        if max_subagents_per_agent is not None
        else None
    )
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        state["topology"] = topology
        if allow_peer_chat is not None:
            state["allow_peer_chat"] = bool(allow_peer_chat)
        if allow_subagents is not None:
            state["allow_subagents"] = bool(allow_subagents)
        if validated_max is not None:
            state["max_subagents_per_agent"] = validated_max
        if boss is not None:
            boss_name = _validate_name(boss, "boss")
            if _find_session(state, boss_name) is None:
                raise ValueError(f"boss session {boss_name!r} does not exist")
            state["boss"] = boss_name
        # Harmonize roles gently when switching between flat and hierarchy
        if topology == "flat":
            for s in state["sessions"]:
                s["role"] = "peer"
                s["parent"] = None
                s["tier"] = 0 if s["name"] == state["boss"] else 1
        else:
            boss_sess = _find_session(state, state["boss"])
            if boss_sess is None and state["sessions"]:
                boss_sess = state["sessions"][0]
                state["boss"] = boss_sess["name"]
            if boss_sess is not None:
                boss_sess["role"] = "boss"
                boss_sess["parent"] = None
                boss_sess["tier"] = 0
            for s in state["sessions"]:
                if s["name"] == state["boss"]:
                    continue
                if s.get("role") == "peer":
                    s["role"] = "worker"
                if not s.get("parent") or _find_session(state, s["parent"]) is None:
                    spawner = s.get("spawned_by")
                    parent_sess = _find_session(state, spawner) if spawner and spawner != s["name"] else None
                    if parent_sess is not None and int(parent_sess.get("tier", 0)) < MAX_TIERS:
                        s["parent"] = parent_sess["name"]
                        s["tier"] = int(parent_sess.get("tier", 0)) + 1
                    else:
                        s["parent"] = state["boss"]
                        s["tier"] = 1
        event = _emit(state_dir, state, "topology_changed", {
            "topology": topology,
            "allow_peer_chat": state["allow_peer_chat"],
            "allow_subagents": state["allow_subagents"],
            "max_subagents_per_agent": state["max_subagents_per_agent"],
            "boss": state["boss"],
            "actor": str(actor)[:64],
        })
    _sync_company_mode(state_dir, topology)
    _audit(state_dir, "team_topology_changed", event["data"])
    return status(state_dir)


def apply_template(state_dir, template_id: str, *, provision_instances: bool = True,
                   keep_messages: bool = False, actor: str = "operator") -> dict:
    """Initialize a ready-to-run team from a named preset template."""
    if template_id not in TEMPLATES:
        raise ValueError(f"unknown template {template_id!r}; available: {sorted(TEMPLATES)}")
    tpl = TEMPLATES[template_id]
    now = round(time.time())
    with _team_lock(state_dir):
        prev = _load_state(state_dir)
        state = _default_state()
        state["seq"] = prev.get("seq", 0)
        state["topology"] = tpl["topology"]
        state["allow_peer_chat"] = bool(tpl.get("allow_peer_chat", True))
        state["allow_subagents"] = bool(prev.get("allow_subagents", DEFAULT_ALLOW_SUBAGENTS))
        state["max_subagents_per_agent"] = int(prev.get("max_subagents_per_agent", DEFAULT_MAX_SUBAGENTS_PER_AGENT))
        state["channels"] = [
            {"name": ch["name"], "topic": ch.get("topic", ""), "created_at": now, "created_by": actor}
            for ch in tpl.get("channels", [])
        ]
        channel_names = [c["name"] for c in state["channels"]] or [DEFAULT_CHANNEL]
        sessions = []
        boss_name = "helix"
        for idx, spec in enumerate(tpl["sessions"]):
            sname = _validate_name(spec["name"], "session")
            role = spec.get("role", "peer" if tpl["topology"] == "flat" else "worker")
            parent = spec.get("parent")
            tier = spec.get("tier", 0 if (role == "boss" or idx == 0) else 1)
            if role == "boss":
                boss_name = sname
            inst_dir = (_provision_instance_dir(sname, parent=parent, tier=tier, actor=actor)
                        if provision_instances else None)
            sessions.append({
                "name": sname,
                "role": role,
                "tier": tier,
                "parent": parent,
                "specialty": spec.get("specialty", "")[:MAX_SPECIALTY],
                "persona": spec.get("persona", "")[:MAX_PERSONA],
                "model": spec.get("model"),
                "status": "idle",
                "client_kind": "local_llm",
                "channels": list(channel_names),
                "current_task_id": None,
                "turns_completed": 0,
                "created_at": now,
                "last_active_at": now,
                "builtin": sname == "helix",
                "instance_state_dir": inst_dir,
            })
        state["boss"] = boss_name if tpl["topology"] != "flat" else (sessions[0]["name"] if sessions else "helix")
        state["sessions"] = sessions
        if keep_messages:
            state["messages"] = prev.get("messages", [])
        event = _emit(state_dir, state, "template_applied", {
            "template": template_id,
            "topology": state["topology"],
            "sessions": [s["name"] for s in sessions],
            "actor": str(actor)[:64],
        })
    _sync_company_mode(state_dir, tpl["topology"])
    _audit(state_dir, "team_template_applied", event["data"])
    return status(state_dir)


def launch_roundtable(state_dir, *, seats: int = 3, topology: str = "flat",
                      topic: str = "", allow_peer_chat: bool | None = None,
                      allow_subagents: bool | None = None,
                      max_subagents_per_agent: int | None = None,
                      keep_messages: bool = False, provision_instances: bool = True,
                      actor: str = "operator") -> dict:
    """Seat N (2..MAX_SESSIONS) distinct agents around a multi-agent roundtable."""
    if isinstance(seats, bool):
        raise ValueError(f"seats must be an integer between {MIN_ROUNDTABLE_SEATS} and {MAX_SESSIONS}")
    try:
        seat_count = int(seats)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seats must be an integer between {MIN_ROUNDTABLE_SEATS} and {MAX_SESSIONS}") from exc
    if isinstance(seats, float) and not seats.is_integer():
        raise ValueError(f"seats must be an integer between {MIN_ROUNDTABLE_SEATS} and {MAX_SESSIONS}")
    if seat_count < MIN_ROUNDTABLE_SEATS or seat_count > MAX_SESSIONS:
        raise ValueError(f"seats must be between {MIN_ROUNDTABLE_SEATS} and {MAX_SESSIONS}")
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology must be one of {TOPOLOGIES}")
    validated_max_sub = (
        _validate_max_subagents(max_subagents_per_agent)
        if max_subagents_per_agent is not None
        else None
    )
    raw_topic = str(topic or "").strip()
    clean_topic = _validate_text(raw_topic, "topic", MAX_TEXT - 80) if raw_topic else ""

    now = round(time.time())
    rt_topic_meta = (clean_topic[:180] if clean_topic else f"{seat_count}-agent multi-agent conversation table")
    channels_spec = [
        {"name": "general", "topic": "Main team coordination room"},
        {"name": "roundtable", "topic": rt_topic_meta},
        {"name": "decisions", "topic": "Agreements, votes & next actions"},
    ]
    channel_names = [c["name"] for c in channels_spec]
    peer_chat = (
        bool(allow_peer_chat)
        if allow_peer_chat is not None
        else (topology != "hierarchy")
    )

    chosen = ROUNDTABLE_SEATS[:seat_count]
    sessions = []
    use_leads = topology != "flat" and seat_count >= 6
    boss_name = chosen[0]["name"]
    lead_names = [chosen[1]["name"], chosen[2]["name"]] if use_leads else []

    for idx, spec in enumerate(chosen):
        sname = _validate_name(spec["name"], "session")
        if topology == "flat":
            role = "peer"
            parent = None
            tier = 0 if idx == 0 else 1
        elif idx == 0:
            role = "boss"
            parent = None
            tier = 0
        elif use_leads and idx in (1, 2):
            role = "lead"
            parent = boss_name
            tier = 1
        elif use_leads:
            role = "worker"
            parent = lead_names[(idx - 3) % len(lead_names)]
            tier = 2
        else:
            role = "worker"
            parent = boss_name
            tier = 1
        inst_dir = (_provision_instance_dir(sname, parent=parent, tier=tier, actor=actor)
                    if provision_instances else None)
        sessions.append({
            "name": sname,
            "role": role,
            "tier": tier,
            "parent": parent,
            "specialty": spec["specialty"][:MAX_SPECIALTY],
            "persona": spec["persona"][:MAX_PERSONA],
            "model": None,
            "status": "idle",
            "client_kind": "local_llm",
            "channels": list(channel_names),
            "current_task_id": None,
            "turns_completed": 0,
            "created_at": now,
            "last_active_at": now,
            "builtin": False,
            "instance_state_dir": inst_dir,
        })

    with _team_lock(state_dir):
        prev = _load_state(state_dir)
        state = _default_state()
        state["seq"] = prev.get("seq", 0)
        state["topology"] = topology
        state["allow_peer_chat"] = peer_chat
        state["allow_subagents"] = (
            bool(allow_subagents)
            if allow_subagents is not None
            else bool(prev.get("allow_subagents", DEFAULT_ALLOW_SUBAGENTS))
        )
        state["max_subagents_per_agent"] = (
            validated_max_sub
            if validated_max_sub is not None
            else int(prev.get("max_subagents_per_agent", DEFAULT_MAX_SUBAGENTS_PER_AGENT))
        )
        state["channels"] = [
            {"name": c["name"], "topic": c["topic"], "created_at": now, "created_by": str(actor)[:64]}
            for c in channels_spec
        ]
        state["boss"] = boss_name
        state["sessions"] = sessions
        if keep_messages:
            state["messages"] = prev.get("messages", [])
        event = _emit(state_dir, state, "roundtable_launched", {
            "seats": seat_count,
            "topology": topology,
            "allow_peer_chat": peer_chat,
            "topic": clean_topic[:200],
            "sessions": [s["name"] for s in sessions],
            "actor": str(actor)[:64],
        })

    opening_msg = None
    if clean_topic:
        posted = post_message(
            state_dir,
            from_session=SYSTEM_SENDER,
            to_session="all",
            channel="roundtable",
            kind="broadcast",
            text=f"Roundtable ({seat_count} agents, {topology}): {clean_topic}",
        )
        opening_msg = posted.get("message")

    _sync_company_mode(state_dir, topology)
    _audit(state_dir, "team_roundtable_launched", event["data"])
    snap = status(state_dir)
    snap["roundtable"] = {
        "seats": seat_count,
        "topology": topology,
        "allow_peer_chat": peer_chat,
        "topic": clean_topic,
        "channel": "roundtable",
        "sessions": [s["name"] for s in sessions],
        "opening_message_id": opening_msg["id"] if isinstance(opening_msg, dict) else None,
    }
    return snap


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------
def _auto_session_name(existing: set[str]) -> str:
    try:
        from . import instances
        return instances.name_suggestion(existing)
    except Exception:  # noqa: BLE001
        for i in range(1, 1000):
            cand = f"agent-{i:02d}"
            if cand not in existing:
                return cand
        raise ValueError("unable to allocate a unique session name")


def spawn_session(state_dir, *, name: str | None = None, role: str | None = None,
                  parent: str | None = None, tier: int | None = None,
                  specialty: str = "", persona: str = "", model: str | None = None,
                  client_kind: str = "local_llm", channels: list[str] | None = None,
                  spawned_by: str | None = None,
                  provision_instance: bool = True, actor: str = "operator") -> dict:
    """Spawn a new named agent session into the team (enforcing subagent limits atomically)."""
    if client_kind not in CLIENT_KINDS:
        raise ValueError(f"client_kind must be one of {CLIENT_KINDS}")
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        existing = {s["name"] for s in state["sessions"]}
        if len(state["sessions"]) >= MAX_SESSIONS:
            raise ValueError(f"team is full (at most {MAX_SESSIONS} sessions)")
        sname = _auto_session_name(existing) if not name else _validate_name(name, "name")
        if sname in existing:
            raise ValueError(f"session {sname!r} already exists")

        # Determine whether this is an agent-initiated subagent spawn
        spawner_name: str | None = None
        if spawned_by is not None and str(spawned_by).strip():
            spawner_name = _validate_name(spawned_by, "spawned_by")
        elif isinstance(actor, str) and actor in existing:
            spawner_name = actor
        elif actor == "agent":
            raise ValueError("subagent spawn requires a known parent session")

        spawner_sess = None
        if spawner_name is not None:
            spawner_sess = _find_session(state, spawner_name)
            if spawner_sess is None:
                raise ValueError(f"spawner session {spawner_name!r} does not exist")
            if not state.get("allow_subagents", DEFAULT_ALLOW_SUBAGENTS):
                raise ValueError("subagent spawning is disabled; enable Allow Subagents in Team Studio first")
            max_per = int(state.get("max_subagents_per_agent", DEFAULT_MAX_SUBAGENTS_PER_AGENT))
            if max_per <= 0:
                raise ValueError("max_subagents_per_agent is 0; increase the per-agent subagent limit")
            owned = sum(1 for s in state["sessions"] if s.get("spawned_by") == spawner_name)
            if owned >= max_per:
                raise ValueError(f"@{spawner_name} reached its subagent limit ({owned}/{max_per})")

        topology = state["topology"]
        if role is None:
            role = "peer" if topology == "flat" else "worker"
        if role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")
        if spawner_name is not None and role == "boss":
            raise ValueError("agents cannot spawn a new boss session")
        if topology == "flat":
            parent_name = None
            chosen_tier = 1
        else:
            if role == "boss":
                parent_name = None
                chosen_tier = 0
                state["boss"] = sname
            else:
                default_parent = spawner_name if spawner_name else state["boss"]
                parent_name = _validate_name(parent, "parent") if parent else default_parent
                parent_sess = _find_session(state, parent_name)
                if parent_sess is None:
                    raise ValueError(f"parent session {parent_name!r} does not exist")
                p_tier = int(parent_sess.get("tier", 0))
                chosen_tier = (p_tier + 1) if tier is None else int(tier)
                if chosen_tier < 1 or chosen_tier > MAX_TIERS:
                    raise ValueError(f"tier must be 1..{MAX_TIERS}")
                if chosen_tier <= p_tier:
                    raise ValueError(f"tier {chosen_tier} must be deeper than parent tier {p_tier}")
        valid_channels = [DEFAULT_CHANNEL]
        if isinstance(channels, list):
            known = {c["name"] for c in state["channels"]}
            for ch in channels[:MAX_CHANNELS]:
                cname = _validate_channel(ch)
                if cname in known and cname not in valid_channels:
                    valid_channels.append(cname)
        elif spawner_sess is not None:
            known = {c["name"] for c in state["channels"]}
            for ch in spawner_sess.get("channels") or []:
                if ch in known and ch not in valid_channels:
                    valid_channels.append(ch)
        inst_dir = (_provision_instance_dir(sname, parent=parent_name, tier=chosen_tier, actor=actor)
                    if provision_instance else None)
        session = {
            "name": sname,
            "role": role,
            "tier": chosen_tier,
            "parent": parent_name,
            "spawned_by": spawner_name,
            "specialty": str(specialty or "").strip()[:MAX_SPECIALTY],
            "persona": str(persona or "").strip()[:MAX_PERSONA],
            "model": (str(model).strip()[:128] if isinstance(model, str) and model.strip() else None),
            "status": "idle",
            "client_kind": client_kind,
            "channels": valid_channels,
            "current_task_id": None,
            "turns_completed": 0,
            "created_at": now,
            "last_active_at": now,
            "builtin": False,
            "instance_state_dir": inst_dir,
        }
        state["sessions"].append(session)
        event = _emit(state_dir, state, "session_spawned", {
            "session": dict(session),
            "spawned_by": spawner_name,
            "actor": str(actor)[:64],
        })
    _audit(state_dir, "team_session_spawned", {
        "name": sname, "role": role, "parent": parent_name,
        "spawned_by": spawner_name, "actor": actor,
    })
    return {"session": session, "seq": event["seq"]}


def spawn_subagent(state_dir, *, parent_session: str, name: str | None = None,
                   specialty: str = "", persona: str = "", model: str | None = None,
                   task_title: str = "", task_description: str = "",
                   provision_instance: bool = True) -> dict:
    """Spawn a bounded subagent owned by `parent_session` (works in flat, hierarchy, and hybrid modes)."""
    owner = _validate_name(parent_session, "parent_session")
    res = spawn_session(
        state_dir,
        name=name,
        parent=owner,
        specialty=specialty or f"Subagent helper for @{owner}",
        persona=persona,
        model=model,
        spawned_by=owner,
        provision_instance=provision_instance,
        actor=owner,
    )
    created_task = None
    clean_task = str(task_title or "").strip()
    if clean_task:
        delegated = delegate_task(
            state_dir,
            from_session=owner,
            to_session=res["session"]["name"],
            title=clean_task,
            description=str(task_description or ""),
        )
        created_task = delegated.get("task")
    return {"session": res["session"], "spawned_by": owner, "task": created_task, "seq": res["seq"]}


def join_session(state_dir, *, name: str, role: str | None = None, parent: str | None = None,
                 specialty: str = "", persona: str = "", client_kind: str = "external_ide") -> dict:
    """Idempotently register or refresh a session (ideal for external IDE / MCP agents joining a team)."""
    sname = _validate_name(name, "name")
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        existing = _find_session(state, sname)
        if existing is not None:
            existing["last_active_at"] = round(time.time())
            if existing.get("status") == "stopped":
                existing["status"] = "idle"
            if specialty:
                existing["specialty"] = str(specialty).strip()[:MAX_SPECIALTY]
            if persona:
                existing["persona"] = str(persona).strip()[:MAX_PERSONA]
            existing["client_kind"] = client_kind if client_kind in CLIENT_KINDS else existing.get("client_kind", "external_ide")
            event = _emit(state_dir, state, "session_updated", {"session": dict(existing), "rejoined": True})
            return {"session": dict(existing), "joined": True, "created": False, "seq": event["seq"]}
    created = spawn_session(
        state_dir, name=sname, role=role, parent=parent, specialty=specialty,
        persona=persona, client_kind=client_kind, provision_instance=False, actor=sname,
    )
    return {"session": created["session"], "joined": True, "created": True, "seq": created["seq"]}


def update_session(state_dir, name: str, *, role: str | None = None, parent: str | None = None,
                   reparent: bool = False, specialty: str | None = None,
                   persona: str | None = None, model: str | None = None,
                   status_value: str | None = None, current_task_id: str | None = None,
                   clear_task: bool = False, channels: list[str] | None = None,
                   actor: str = "operator") -> dict:
    """Update a session's role, reporting line, specialty, persona, model, status, or channel subscriptions."""
    sname = _validate_name(name, "name")
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sname)
        if sess is None:
            raise ValueError(f"unknown session {sname!r}")
        if role is not None:
            if role not in ROLES:
                raise ValueError(f"role must be one of {ROLES}")
            sess["role"] = role
            if role == "boss":
                state["boss"] = sname
                sess["parent"] = None
                sess["tier"] = 0
        if reparent or parent is not None:
            new_parent = None if parent in (None, "") else _validate_name(parent, "parent")
            if new_parent is not None and _find_session(state, new_parent) is None:
                raise ValueError(f"parent session {new_parent!r} does not exist")
            if _would_create_cycle(state["sessions"], sname, new_parent):
                raise ValueError(f"reparenting {sname!r} under {new_parent!r} would create a cycle")
            sess["parent"] = new_parent
            if new_parent is None:
                sess["tier"] = 0 if sess.get("role") == "boss" else 1
            else:
                p_sess = _find_session(state, new_parent)
                new_tier = int(p_sess.get("tier", 0)) + 1
                if new_tier > MAX_TIERS:
                    raise ValueError(f"tier {new_tier} exceeds max hierarchy depth {MAX_TIERS}")
                sess["tier"] = new_tier
        if specialty is not None:
            sess["specialty"] = str(specialty).strip()[:MAX_SPECIALTY]
        if persona is not None:
            sess["persona"] = str(persona).strip()[:MAX_PERSONA]
        if model is not None:
            sess["model"] = str(model).strip()[:128] or None
        if status_value is not None:
            if status_value not in SESSION_STATUSES:
                raise ValueError(f"status must be one of {SESSION_STATUSES}")
            sess["status"] = status_value
        if clear_task:
            sess["current_task_id"] = None
        elif current_task_id is not None:
            sess["current_task_id"] = str(current_task_id)[:64]
        if isinstance(channels, list):
            known = {c["name"] for c in state["channels"]}
            clean = [DEFAULT_CHANNEL]
            for ch in channels[:MAX_CHANNELS]:
                cname = _validate_channel(ch)
                if cname in known and cname not in clean:
                    clean.append(cname)
            sess["channels"] = clean
        sess["last_active_at"] = round(time.time())
        event = _emit(state_dir, state, "session_updated", {"session": dict(sess), "actor": str(actor)[:64]})
        return {"session": dict(sess), "seq": event["seq"]}


def set_session_status(state_dir, name: str, status_value: str, *,
                       current_task_id: str | None = None, clear_task: bool = False,
                       increment_turns: bool = False) -> dict:
    sname = _validate_name(name, "name")
    if status_value not in SESSION_STATUSES:
        raise ValueError(f"status must be one of {SESSION_STATUSES}")
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sname)
        if sess is None:
            raise ValueError(f"unknown session {sname!r}")
        sess["status"] = status_value
        if clear_task:
            sess["current_task_id"] = None
        elif current_task_id is not None:
            sess["current_task_id"] = str(current_task_id)[:64]
        if increment_turns:
            sess["turns_completed"] = int(sess.get("turns_completed", 0)) + 1
        sess["last_active_at"] = round(time.time())
        event = _emit(state_dir, state, "session_status", {
            "name": sname, "status": status_value,
            "current_task_id": sess.get("current_task_id"),
            "turns_completed": sess.get("turns_completed", 0),
        })
        return {"session": dict(sess), "seq": event["seq"]}


def pause_session(state_dir, name: str, *, actor: str = "operator") -> dict:
    return update_session(state_dir, name, status_value="paused", actor=actor)


def resume_session(state_dir, name: str, *, actor: str = "operator") -> dict:
    return update_session(state_dir, name, status_value="idle", actor=actor)


def stop_session(state_dir, name: str, *, actor: str = "operator") -> dict:
    return update_session(state_dir, name, status_value="stopped", clear_task=True, actor=actor)


def heartbeat(state_dir, name: str) -> dict:
    sname = _validate_name(name, "name")
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sname)
        if sess is None:
            raise ValueError(f"unknown session {sname!r}")
        sess["last_active_at"] = round(time.time())
        _atomic_write_json(_state_path(state_dir), state)
        return {"name": sname, "status": sess["status"], "last_active_at": sess["last_active_at"]}


def remove_session(state_dir, name: str, *, reassign_children: bool = True, actor: str = "operator") -> dict:
    """Remove a session from the team roster and release its resource claims (state files untouched)."""
    sname = _validate_name(name, "name")
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sname)
        if sess is None:
            raise ValueError(f"unknown session {sname!r}")
        if len(state["sessions"]) <= 1:
            raise ValueError("cannot remove the last remaining session")
        if sname == state["boss"] and state["topology"] != "flat":
            raise ValueError("cannot remove the active boss in hierarchy/hybrid mode; switch boss or topology first")
        fallback_parent = sess.get("parent") or state["boss"]
        reassigned = []
        for other in state["sessions"]:
            if other["name"] != sname and other.get("parent") == sname:
                if reassign_children:
                    other["parent"] = fallback_parent
                    other["tier"] = max(1, int(other.get("tier", 1)) - 1)
                    reassigned.append(other["name"])
                else:
                    other["parent"] = None
        state["sessions"] = [s for s in state["sessions"] if s["name"] != sname]
        released_locks = [res for res, info in list(state["resources"].items())
                          if isinstance(info, dict) and info.get("owner") == sname]
        for res in released_locks:
            state["resources"].pop(res, None)
        event = _emit(state_dir, state, "session_removed", {
            "name": sname, "reassigned_children": reassigned,
            "released_resources": released_locks, "actor": str(actor)[:64],
        })
    _audit(state_dir, "team_session_removed", event["data"])
    return {"removed": sname, "reassigned_children": reassigned,
            "released_resources": released_locks, "seq": event["seq"]}


def record_session_turn(state_dir, session_name: str, *, prompt: str, reply: str,
                        tools: list[str] | None = None, task_id: str | None = None) -> dict:
    """Append one bounded turn record to a session's personal transcript log."""
    sname = _validate_name(session_name, "session")
    entry = {
        "at": round(time.time()),
        "session": sname,
        "task_id": task_id,
        "prompt": str(prompt or "")[:1500],
        "reply": str(reply or "")[:MAX_TEXT],
        "tools": [str(t)[:64] for t in (tools or [])[:16]],
    }
    _append_bounded_jsonl(_transcript_path(state_dir, sname), entry, MAX_TRANSCRIPT)
    return entry


def read_session_transcript(state_dir, session_name: str, *, limit: int = 30) -> list[dict]:
    sname = _validate_name(session_name, "session")
    path = _transcript_path(state_dir, sname)
    if not path.is_file():
        return []
    entries = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    entries.append(item)
            except ValueError:
                continue
    except OSError:
        return []
    return entries[-max(1, min(int(limit), MAX_TRANSCRIPT)):]


# ---------------------------------------------------------------------------
# Channels & Inter-Agent Messaging
# ---------------------------------------------------------------------------
def create_channel(state_dir, name: str, *, topic: str = "", actor: str = "operator") -> dict:
    cname = _validate_channel(name)
    clean_topic = str(topic or "").strip()[:200]
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if any(c["name"] == cname for c in state["channels"]):
            raise ValueError(f"channel #{cname} already exists")
        if len(state["channels"]) >= MAX_CHANNELS:
            raise ValueError(f"at most {MAX_CHANNELS} channels")
        channel = {"name": cname, "topic": clean_topic,
                   "created_at": round(time.time()), "created_by": str(actor)[:64]}
        state["channels"].append(channel)
        for s in state["sessions"]:
            if cname not in s.get("channels", []):
                s.setdefault("channels", []).append(cname)
        event = _emit(state_dir, state, "channel_created", {"channel": channel})
        return {"channel": channel, "seq": event["seq"]}


def _check_hierarchy_dm_allowed(state: dict, sender: str, target: str) -> None:
    """In strict hierarchy mode (allow_peer_chat=False), enforce reporting-line DMs."""
    if state.get("topology") != "hierarchy" or state.get("allow_peer_chat", True):
        return
    if sender in (SYSTEM_SENDER, state.get("boss")) or target in (SYSTEM_SENDER, state.get("boss")):
        return
    s_obj = _find_session(state, sender)
    t_obj = _find_session(state, target)
    if s_obj is None or t_obj is None:
        return
    # Parent <-> Child direct line is always allowed
    if s_obj.get("parent") == target or t_obj.get("parent") == sender:
        return
    via = s_obj.get("parent") or state.get("boss") or "boss"
    raise ValueError(
        f"strict hierarchy: {sender!r} cannot DM {target!r} directly "
        f"(route via parent {via!r}, post to a shared channel, or enable allow_peer_chat)"
    )


def _resolve_mention_targets(state: dict, mentions: list[str], sender: str) -> list[str]:
    active_names = [s["name"] for s in state["sessions"]]
    targets: list[str] = []
    for handle in mentions:
        if handle == "all":
            for sname in active_names:
                if sname != sender and sname not in targets:
                    targets.append(sname)
        elif handle == "leads":
            for s in state["sessions"]:
                if s.get("role") in ("boss", "lead") and s["name"] != sender and s["name"] not in targets:
                    targets.append(s["name"])
        elif handle == "workers":
            for s in state["sessions"]:
                if s.get("role") in ("worker", "peer") and s["name"] != sender and s["name"] not in targets:
                    targets.append(s["name"])
        elif handle in active_names and handle != sender and handle not in targets:
            targets.append(handle)
    return targets


def _mirror_to_mailbox(state_dir, state: dict, msg: dict) -> None:
    """Best-effort mirror of direct messages to mailbox.py so company.tick() stays interoperable."""
    target = msg.get("to")
    if not target or target == "all":
        return
    sess = _find_session(state, target)
    inbox = (sess.get("instance_state_dir") if sess else None) or str(Path(state_dir))
    try:
        kind = msg.get("kind", "message")
        mb_kind = kind if kind in mailbox.MESSAGE_KINDS else "message"
        mailbox.send_message(
            inbox, target, "main", msg["text"],
            from_instance=msg["from"], from_chat="main",
            channel=msg.get("channel"), reply_to=msg.get("reply_to"),
            kind=mb_kind,
        )
    except Exception:  # noqa: BLE001
        pass


def post_message(state_dir, *, from_session: str, text: str,
                 to_session: str | None = None, channel: str | None = None,
                 reply_to: str | None = None, kind: str = "message",
                 task_id: str | None = None) -> dict:
    """Post an inter-agent message (DM, channel message, broadcast, or threaded reply)."""
    sender = SYSTEM_SENDER if from_session == SYSTEM_SENDER else _validate_name(from_session, "from_session")
    clean_text = _validate_text(text, "text", MAX_TEXT)
    if kind not in MESSAGE_KINDS:
        raise ValueError(f"kind must be one of {MESSAGE_KINDS}")
    raw_mentions = mailbox.extract_mentions(clean_text)

    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if sender != SYSTEM_SENDER and _find_session(state, sender) is None:
            raise ValueError(f"unknown sender session {sender!r}")
        target: str | None = None
        chan: str | None = None
        if to_session is not None and str(to_session).strip():
            raw_to = str(to_session).strip().lower().lstrip("@")
            if raw_to == "all":
                target = "all"
                chan = _validate_channel(channel) if channel else DEFAULT_CHANNEL
                if kind == "message":
                    kind = "broadcast"
            else:
                target = _validate_name(raw_to, "to_session")
                if target != SYSTEM_SENDER and _find_session(state, target) is None:
                    raise ValueError(f"unknown recipient session {target!r}")
                _check_hierarchy_dm_allowed(state, sender, target)
                if channel:
                    chan = _validate_channel(channel)
        else:
            chan = _validate_channel(channel or DEFAULT_CHANNEL)
            if not any(c["name"] == chan for c in state["channels"]):
                raise ValueError(f"unknown channel #{chan}")
        if reply_to is not None:
            reply_to = str(reply_to).strip()[:64]
            if not any(m.get("id") == reply_to for m in state["messages"]):
                raise ValueError(f"unknown reply_to message id {reply_to!r}")
        mention_targets = _resolve_mention_targets(state, raw_mentions, sender)
        if target and target not in ("all", SYSTEM_SENDER) and target not in mention_targets:
            notify = [target] + mention_targets
        elif target == "all":
            notify = [s["name"] for s in state["sessions"] if s["name"] != sender]
        else:
            notify = list(mention_targets)
        msg = {
            "id": uuid.uuid4().hex[:16],
            "seq": int(state.get("seq", 0)) + 1,
            "at": round(time.time()),
            "from": sender,
            "to": target,
            "channel": chan,
            "text": clean_text,
            "kind": kind,
            "mentions": raw_mentions,
            "notify": notify,
            "reply_to": reply_to,
            "task_id": str(task_id)[:64] if task_id else None,
            "read_by": [sender],
        }
        state["messages"] = (state["messages"] + [msg])[-MAX_MESSAGES:]
        sender_sess = _find_session(state, sender)
        if sender_sess is not None:
            sender_sess["last_active_at"] = msg["at"]
        event = _emit(state_dir, state, "message", {"message": dict(msg)})
        msg["seq"] = event["seq"]
        snap = dict(state)
    _mirror_to_mailbox(state_dir, snap, msg)
    return {"sent": True, "message": msg, "notified": notify, "seq": event["seq"]}


def read_feed(state_dir, *, channel: str | None = None, session: str | None = None,
              peer: str | None = None, reply_to: str | None = None,
              unread_for: str | None = None, since_seq: int = 0, limit: int = 100) -> list[dict]:
    """Read team messages chronologically with rich filtering (channel, DM pair, session, thread, cursor)."""
    lim = max(1, min(int(limit), MAX_MESSAGES))
    since = max(0, int(since_seq))
    chan_filter = _validate_channel(channel) if channel else None
    sess_filter = _validate_name(session, "session") if session else None
    peer_filter = _validate_name(peer, "peer") if peer else None
    unread_filter = _validate_name(unread_for, "unread_for") if unread_for else None

    state = _load_state(state_dir)
    out = []
    for msg in state["messages"]:
        if int(msg.get("seq", 0)) <= since:
            continue
        if chan_filter is not None and msg.get("channel") != chan_filter:
            continue
        if reply_to is not None and msg.get("reply_to") != reply_to and msg.get("id") != reply_to:
            continue
        if sess_filter is not None and peer_filter is not None:
            pair = {msg.get("from"), msg.get("to")}
            if pair != {sess_filter, peer_filter}:
                continue
        elif sess_filter is not None:
            relevant = (
                msg.get("from") == sess_filter
                or msg.get("to") in (sess_filter, "all")
                or sess_filter in (msg.get("notify") or [])
                or (msg.get("to") is None and msg.get("channel") is not None)
            )
            if not relevant:
                continue
        if unread_filter is not None:
            if unread_filter in (msg.get("read_by") or []):
                continue
            addressed = (
                msg.get("to") in (unread_filter, "all")
                or unread_filter in (msg.get("notify") or [])
            )
            if not addressed:
                continue
        out.append(dict(msg))
    return out[-lim:]


def mark_messages_read(state_dir, session: str, message_ids: list[str] | str) -> int:
    sname = _validate_name(session, "session")
    ids = {message_ids} if isinstance(message_ids, str) else {str(i) for i in message_ids}
    if not ids:
        return 0
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        marked = 0
        for msg in state["messages"]:
            if msg.get("id") in ids:
                rb = msg.setdefault("read_by", [])
                if sname not in rb:
                    rb.append(sname)
                    marked += 1
        if marked:
            _atomic_write_json(_state_path(state_dir), state)
        return marked


def unread_for_session(state_dir, session: str) -> list[dict]:
    """Unread direct messages, broadcasts, and @mentions awaiting `session`."""
    return read_feed(state_dir, unread_for=session, limit=50)


# ---------------------------------------------------------------------------
# Shared Team Task Board
# ---------------------------------------------------------------------------
def _find_task(state: dict, task_id: str) -> dict | None:
    for item in state["tasks"]:
        if item.get("id") == task_id:
            return item
    return None


def _task_deps_met(state: dict, task: dict) -> bool:
    deps = task.get("depends_on") or []
    if not deps:
        return True
    done = {t["id"] for t in state["tasks"] if t.get("status") == "completed"}
    return all(dep in done for dep in deps)


def _validate_race_group(value) -> str:
    if not isinstance(value, str):
        raise ValueError("race_group_id must be a string")
    clean = value.strip().lower()
    if not RACE_GROUP_RE.fullmatch(clean):
        raise ValueError("race_group_id must match ^[a-z0-9][a-z0-9_-]{0,47}$")
    return clean


def _normalize_receipt(receipt) -> dict:
    """Validate and normalize an independent verification receipt with deterministic SHA-256."""
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be a JSON object")
    checker = receipt.get("checker")
    if not isinstance(checker, str) or not checker.strip() or len(checker.strip()) > 80:
        raise ValueError("receipt.checker must be a non-empty string (<= 80 chars)")
    passed = receipt.get("passed")
    if type(passed) is not bool:
        raise ValueError("receipt.passed must be a boolean")
    independent = receipt.get("independent", True)
    if type(independent) is not bool:
        raise ValueError("receipt.independent must be a boolean")
    norm: dict = {
        "checker": checker.strip(),
        "passed": passed,
        "independent": independent,
    }
    for num_key in ("metric", "baseline_metric"):
        val = receipt.get(num_key)
        if val is not None:
            if type(val) is bool or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"receipt.{num_key} must be a finite number")
            norm[num_key] = float(val)
    if "higher_is_better" in receipt:
        hib = receipt["higher_is_better"]
        if type(hib) is not bool:
            raise ValueError("receipt.higher_is_better must be a boolean")
        norm["higher_is_better"] = hib
    if "metric" in norm and "baseline_metric" in norm:
        norm["delta"] = round(norm["metric"] - norm["baseline_metric"], 6)
    if receipt.get("artifact_path") is not None:
        norm["artifact_path"] = _validate_resource(str(receipt["artifact_path"]))
    if receipt.get("artifact_sha256") is not None:
        raw_sha = str(receipt["artifact_sha256"]).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{8,64}", raw_sha):
            raise ValueError("receipt.artifact_sha256 must be 8-64 hex characters")
        norm["artifact_sha256"] = raw_sha
    if receipt.get("detail") is not None:
        norm["detail"] = _validate_text(str(receipt["detail"]), "receipt.detail", 400)
    if receipt.get("problem") is not None:
        prob = receipt["problem"]
        if not isinstance(prob, dict) or not prob:
            raise ValueError("receipt.problem must be a non-empty object")
        encoded_prob = json.dumps(prob, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded_prob) > 2000:
            raise ValueError("receipt.problem exceeds 2000 bytes")
        norm["problem"] = json.loads(encoded_prob)
    canonical = json.dumps(norm, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    norm["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()[:32]
    return norm


def is_genuine_verified_receipt(receipt) -> bool:
    """True iff `receipt` is a sealed, independent, passing verification receipt."""
    return (
        isinstance(receipt, dict)
        and receipt.get("passed") is True
        and receipt.get("independent") is True
        and isinstance(receipt.get("checker"), str)
        and bool(receipt["checker"].strip())
        and isinstance(receipt.get("receipt_sha256"), str)
        and len(receipt["receipt_sha256"]) >= 16
    )


def _rlvr_split_for(problem: dict | None, title: str) -> str:
    """Deterministic canonical split (train / val / frozen_eval) matching frontier_episodes."""
    payload = problem if isinstance(problem, dict) and problem else {"kind": "team_task", "title": title}
    try:
        from . import frontier_episodes
        return frontier_episodes.split_for(payload)
    except Exception:  # noqa: BLE001
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256((RLVR_SPLIT_SALT + "|" + canonical).encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % 100
        if bucket < 70:
            return "train"
        if bucket < 85:
            return "val"
        return "frozen_eval"


def _build_rlvr_episode(*, task: dict, session: str, role: str, reward: float,
                        receipt: dict | None, winner_task_id: str | None = None,
                        now: int | None = None) -> dict:
    ts = round(time.time()) if now is None else int(now)
    problem = receipt.get("problem") if isinstance(receipt, dict) else None
    return {
        "schema": RLVR_EPISODE_SCHEMA,
        "episode_id": uuid.uuid4().hex[:16],
        "at": ts,
        "split": _rlvr_split_for(problem, str(task.get("title") or "")),
        "task_id": task.get("id"),
        "race_group_id": task.get("race_group_id"),
        "worktree_branch": task.get("worktree_branch"),
        "session": session,
        "role": role,
        "reward": float(reward),
        "verified": bool(is_genuine_verified_receipt(receipt)),
        "title": str(task.get("title") or "")[:MAX_TITLE],
        "summary": str(task.get("summary") or "")[:MAX_DESC],
        "receipt": dict(receipt) if isinstance(receipt, dict) else None,
        "winner_task_id": winner_task_id,
    }


def read_episodes(state_dir, *, role: str | None = None, race_group_id: str | None = None,
                  split: str | None = None, limit: int = 100) -> list[dict]:
    """Read emitted RLVR team discovery episodes (chronological, bounded)."""
    path = _episodes_path(state_dir)
    if not path.is_file():
        return []
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, dict):
                continue
            if role and item.get("role") != role:
                continue
            if race_group_id and item.get("race_group_id") != race_group_id:
                continue
            if split and item.get("split") != split:
                continue
            out.append(item)
    except OSError:
        return []
    return out[-max(1, min(int(limit), MAX_EPISODES)):]


def create_task(state_dir, *, title: str, description: str = "",
                created_by: str = "operator", assignee: str | None = None,
                priority: str = "normal", parent_task_id: str | None = None,
                depends_on: list[str] | None = None, channel: str = DEFAULT_CHANNEL,
                race_group_id: str | None = None,
                worktree_branch: str | None = None) -> dict:
    """Create a task on the shared board (open if assignee is None, else assigned + notified)."""
    clean_title = _validate_text(title, "title", MAX_TITLE)
    clean_desc = _validate_text(description, "description", MAX_DESC) if description and str(description).strip() else ""
    creator = SYSTEM_SENDER if created_by == SYSTEM_SENDER else _validate_name(created_by, "created_by")
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {PRIORITIES}")
    chan = _validate_channel(channel)
    clean_race = _validate_race_group(race_group_id) if race_group_id is not None and str(race_group_id).strip() else None
    clean_branch = _validate_resource(worktree_branch)[:120] if worktree_branch is not None and str(worktree_branch).strip() else None
    now = round(time.time())

    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if creator != SYSTEM_SENDER and _find_session(state, creator) is None:
            raise ValueError(f"unknown creator session {creator!r}")
        target = None
        if assignee is not None and str(assignee).strip():
            target = _validate_name(assignee, "assignee")
            if _find_session(state, target) is None:
                raise ValueError(f"unknown assignee session {target!r}")
        if parent_task_id is not None and _find_task(state, parent_task_id) is None:
            raise ValueError(f"unknown parent_task_id {parent_task_id!r}")
        clean_deps = []
        if isinstance(depends_on, (list, tuple)):
            for dep in depends_on[:16]:
                if isinstance(dep, str) and dep.strip():
                    if _find_task(state, dep.strip()) is None:
                        raise ValueError(f"unknown dependency task {dep!r}")
                    clean_deps.append(dep.strip())
        task = {
            "id": uuid.uuid4().hex[:12],
            "title": clean_title,
            "description": clean_desc,
            "created_by": creator,
            "assignee": target,
            "reviewer": None,
            "priority": priority,
            "status": "assigned" if target else "open",
            "parent_task_id": parent_task_id,
            "depends_on": clean_deps,
            "race_group_id": clean_race,
            "worktree_branch": clean_branch,
            "race_outcome": None,
            "winner_task_id": None,
            "summary": None,
            "verified": False,
            "receipt": None,
            "episode_id": None,
            "escalation": None,
            "channel": chan,
            "created_at": now,
            "updated_at": now,
            "completed_at": None,
            "history": [{"at": now, "actor": creator, "action": "created",
                         "detail": f"assigned to {target}" if target else "posted to open board"}],
        }
        state["tasks"] = (state["tasks"] + [task])[-MAX_TASKS:]
        event = _emit(state_dir, state, "task_created", {"task": dict(task)})
    # Notify assignee or channel
    notice = (f"[{task['id']}] Task assigned to @{target}: {clean_title}"
              if target else f"[{task['id']}] Open task ({priority}): {clean_title}")
    if clean_race:
        notice += f" [race:{clean_race}]"
    if clean_desc:
        notice += f" — {clean_desc[:300]}"
    post_message(
        state_dir, from_session=creator, text=notice,
        to_session=target, channel=(None if target else chan),
        kind="task", task_id=task["id"],
    )
    _audit(state_dir, "team_task_created", {"id": task["id"], "assignee": target,
                                            "priority": priority, "race_group_id": clean_race})
    return {"task": task, "seq": event["seq"]}


def delegate_task(state_dir, *, from_session: str, to_session: str, title: str,
                  description: str = "", parent_task_id: str | None = None,
                  priority: str = "normal", depends_on: list[str] | None = None,
                  race_group_id: str | None = None,
                  worktree_branch: str | None = None) -> dict:
    """Delegate a task to another session (checks strict hierarchy reporting line when enabled)."""
    sender = SYSTEM_SENDER if from_session == SYSTEM_SENDER else _validate_name(from_session, "from_session")
    target = _validate_name(to_session, "to_session")
    state = _load_state(state_dir)
    if state.get("topology") == "hierarchy" and not state.get("allow_peer_chat", True):
        if sender != SYSTEM_SENDER and sender != state.get("boss"):
            t_sess = _find_session(state, target)
            if t_sess is None or t_sess.get("parent") != sender:
                raise ValueError(f"strict hierarchy: {sender!r} may only delegate to direct reports (not {target!r})")
    return create_task(
        state_dir, title=title, description=description, created_by=sender,
        assignee=target, priority=priority, parent_task_id=parent_task_id,
        depends_on=depends_on, race_group_id=race_group_id,
        worktree_branch=worktree_branch,
    )


def launch_race(state_dir, *, title: str, candidates: list,
                description: str = "", created_by: str = "operator",
                priority: str = "high", parent_task_id: str | None = None,
                race_group_id: str | None = None,
                channel: str = DEFAULT_CHANNEL) -> dict:
    """Launch 2..6 parallel speculative tasks sharing one `race_group_id`.

    Each item in `candidates` may be a session name string or a dict
    `{assignee, label?, description?, worktree_branch?}`. The first candidate to
    complete with a genuine verified receipt wins the race and emits an RLVR
    positive episode; losing / failed attempts emit preference negatives.
    """
    if not isinstance(candidates, (list, tuple)) or not 2 <= len(candidates) <= MAX_RACE_CANDIDATES:
        raise ValueError(f"candidates must be a list of 2..{MAX_RACE_CANDIDATES} racers")
    clean_title = _validate_text(title, "title", MAX_TITLE)
    group_id = _validate_race_group(race_group_id) if race_group_id else f"race-{uuid.uuid4().hex[:10]}"
    chan = _validate_channel(channel)
    created_tasks = []
    for idx, spec in enumerate(candidates, start=1):
        if isinstance(spec, str):
            assignee = spec
            label = f"candidate-{idx}"
            extra_desc = ""
            branch = f"spec/{group_id}/{spec}"
        elif isinstance(spec, dict):
            assignee = spec.get("assignee")
            label = str(spec.get("label") or f"candidate-{idx}")[:48]
            extra_desc = str(spec.get("description") or "").strip()
            branch = spec.get("worktree_branch") or (f"spec/{group_id}/{assignee or label}")
        else:
            raise ValueError("each candidate must be a session name or dict")
        full_title = f"{clean_title} [{label}]"[:MAX_TITLE]
        full_desc = (description + ("\n" + extra_desc if extra_desc else "")).strip()[:MAX_DESC]
        res = create_task(
            state_dir, title=full_title, description=full_desc,
            created_by=created_by, assignee=assignee, priority=priority,
            parent_task_id=parent_task_id, channel=chan,
            race_group_id=group_id, worktree_branch=branch,
        )
        created_tasks.append(res["task"])
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        event = _emit(state_dir, state, "race_launched", {
            "race_group_id": group_id,
            "title": clean_title,
            "task_ids": [t["id"] for t in created_tasks],
            "assignees": [t.get("assignee") for t in created_tasks],
        })
    return {"race_group_id": group_id, "tasks": created_tasks, "seq": event["seq"]}


def race_status(state_dir, race_group_id: str) -> dict:
    """Read-only summary of one speculative race group (winner, tasks, RLVR episodes)."""
    gid = _validate_race_group(race_group_id)
    state = _load_state(state_dir)
    tasks = [dict(t) for t in state["tasks"] if t.get("race_group_id") == gid]
    winner = next((t for t in tasks if t.get("race_outcome") == "winner"), None)
    episodes = read_episodes(state_dir, race_group_id=gid, limit=50)
    return {
        "race_group_id": gid,
        "resolved": winner is not None,
        "winner_task_id": winner["id"] if winner else None,
        "winner_session": winner.get("assignee") if winner else None,
        "winner_receipt": winner.get("receipt") if winner else None,
        "task_count": len(tasks),
        "tasks": tasks,
        "episodes": episodes,
        "positive_episodes": sum(1 for e in episodes if e.get("role") == "positive"),
        "negative_episodes": sum(1 for e in episodes if e.get("role") == "negative"),
    }


def claim_task(state_dir, session: str, *, task_id: str | None = None) -> dict | None:
    """Atomically claim a specific task or the highest-priority unblocked open/assigned task."""
    sname = _validate_name(session, "session")
    now = round(time.time())
    rank = {"urgent": 0, "high": 1, "normal": 2, "low": 3}
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sname)
        if sess is None:
            raise ValueError(f"unknown session {sname!r}")
        if task_id is not None:
            task = _find_task(state, task_id)
            if task is None:
                raise ValueError(f"unknown task {task_id!r}")
            if task["status"] not in ("open", "assigned"):
                raise ValueError(f"task {task_id!r} is {task['status']!r}, cannot be claimed")
            if task["status"] == "assigned" and task.get("assignee") not in (None, sname):
                raise ValueError(f"task {task_id!r} is assigned to {task.get('assignee')!r}")
            if not _task_deps_met(state, task):
                raise ValueError(f"task {task_id!r} is waiting on unfinished dependencies")
            chosen = task
        else:
            # Prefer directly assigned tasks first, then open board tasks by priority
            direct = [t for t in state["tasks"]
                      if t.get("status") == "assigned" and t.get("assignee") == sname
                      and _task_deps_met(state, t)]
            open_board = [t for t in state["tasks"]
                          if t.get("status") == "open" and _task_deps_met(state, t)]
            pool = direct if direct else open_board
            if not pool:
                return None
            pool.sort(key=lambda t: (rank.get(t.get("priority", "normal"), 2), t.get("created_at", 0)))
            chosen = pool[0]
        chosen["assignee"] = sname
        chosen["status"] = "claimed"
        chosen["updated_at"] = now
        chosen.setdefault("history", []).append({"at": now, "actor": sname, "action": "claimed", "detail": ""})
        sess["current_task_id"] = chosen["id"]
        sess["status"] = "working"
        sess["last_active_at"] = now
        event = _emit(state_dir, state, "task_claimed", {"task": dict(chosen), "session": sname})
        return {"task": dict(chosen), "seq": event["seq"]}


def handoff_task(state_dir, task_id: str, *, from_session: str, to_session: str, note: str = "") -> dict:
    """Hand off a task to another peer/specialist and notify them."""
    sender = SYSTEM_SENDER if from_session == SYSTEM_SENDER else _validate_name(from_session, "from_session")
    target = _validate_name(to_session, "to_session")
    clean_note = str(note or "").strip()[:400]
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if _find_session(state, target) is None:
            raise ValueError(f"unknown recipient session {target!r}")
        task = _find_task(state, task_id)
        if task is None:
            raise ValueError(f"unknown task {task_id!r}")
        if task["status"] in ("completed", "cancelled"):
            raise ValueError(f"task {task_id!r} is already {task['status']!r}")
        if sender != SYSTEM_SENDER and task.get("assignee") not in (None, sender):
            raise ValueError(f"task {task_id!r} belongs to {task.get('assignee')!r}, not {sender!r}")
        old_owner = _find_session(state, sender)
        if old_owner and old_owner.get("current_task_id") == task_id:
            old_owner["current_task_id"] = None
            old_owner["status"] = "idle"
        task["assignee"] = target
        task["status"] = "assigned"
        task["updated_at"] = now
        task.setdefault("history", []).append({
            "at": now, "actor": sender, "action": "handoff",
            "detail": f"to {target}" + (f": {clean_note}" if clean_note else ""),
        })
        event = _emit(state_dir, state, "task_handoff", {
            "task": dict(task), "from": sender, "to": target, "note": clean_note,
        })
    msg = f"[{task_id}] Handoff to @{target}: {task['title']}" + (f" | {clean_note}" if clean_note else "")
    post_message(state_dir, from_session=sender, to_session=target, text=msg, kind="handoff", task_id=task_id)
    return {"task": dict(task), "seq": event["seq"]}


def escalate_task(state_dir, task_id: str, *, from_session: str, reason: str) -> dict:
    """Escalate a blocked task to parent (hierarchy/hybrid) or #general (flat)."""
    sender = _validate_name(from_session, "from_session")
    clean_reason = _validate_text(reason, "reason", 600)
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sender)
        if sess is None:
            raise ValueError(f"unknown session {sender!r}")
        task = _find_task(state, task_id)
        if task is None:
            raise ValueError(f"unknown task {task_id!r}")
        if task["status"] in ("completed", "cancelled"):
            raise ValueError(f"task {task_id!r} is already {task['status']!r}")
        target = None
        if state["topology"] != "flat":
            target = sess.get("parent") or (task.get("created_by") if task.get("created_by") != SYSTEM_SENDER else state["boss"])
            if target == sender:
                target = state["boss"] if state["boss"] != sender else None
        task["status"] = "blocked"
        task["escalation"] = clean_reason
        task["updated_at"] = now
        task.setdefault("history", []).append({
            "at": now, "actor": sender, "action": "escalated",
            "detail": f"to {target or '#' + DEFAULT_CHANNEL}: {clean_reason}",
        })
        if sess.get("current_task_id") == task_id:
            sess["current_task_id"] = None
            sess["status"] = "waiting"
        event = _emit(state_dir, state, "task_escalated", {
            "task": dict(task), "from": sender, "escalated_to": target, "reason": clean_reason,
        })
    msg = (f"[{task_id}] Escalation from @{sender} to @{target}: {clean_reason}"
           if target else f"[{task_id}] Blocker escalated by @{sender} to @all: {clean_reason}")
    post_message(state_dir, from_session=sender, to_session=target,
                 channel=(None if target else DEFAULT_CHANNEL),
                 text=msg, kind="escalation", task_id=task_id)
    return {"task": dict(task), "escalated_to": target, "seq": event["seq"]}


def submit_review(state_dir, task_id: str, *, from_session: str, summary: str,
                  reviewer: str | None = None) -> dict:
    """Move a task to in_review and request verification from a peer or parent."""
    sender = _validate_name(from_session, "from_session")
    clean_summary = _validate_text(summary, "summary", MAX_DESC)
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        sess = _find_session(state, sender)
        if sess is None:
            raise ValueError(f"unknown session {sender!r}")
        task = _find_task(state, task_id)
        if task is None:
            raise ValueError(f"unknown task {task_id!r}")
        if task["status"] in ("completed", "cancelled"):
            raise ValueError(f"task {task_id!r} is already {task['status']!r}")
        chosen_reviewer = None
        if reviewer:
            chosen_reviewer = _validate_name(reviewer, "reviewer")
            if _find_session(state, chosen_reviewer) is None:
                raise ValueError(f"unknown reviewer session {chosen_reviewer!r}")
        elif sess.get("parent"):
            chosen_reviewer = sess["parent"]
        else:
            # Pick a peer reviewer if available
            peers = [s["name"] for s in state["sessions"] if s["name"] != sender and s.get("status") != "stopped"]
            chosen_reviewer = next((p for p in peers if "review" in p or "verif" in p or "critic" in p), peers[0] if peers else None)
        task["status"] = "in_review"
        task["reviewer"] = chosen_reviewer
        task["summary"] = clean_summary
        task["updated_at"] = now
        task.setdefault("history", []).append({
            "at": now, "actor": sender, "action": "submitted_for_review",
            "detail": f"reviewer={chosen_reviewer or 'any'}",
        })
        if sess.get("current_task_id") == task_id:
            sess["current_task_id"] = None
            sess["status"] = "waiting"
        event = _emit(state_dir, state, "task_in_review", {
            "task": dict(task), "reviewer": chosen_reviewer,
        })
    msg = (f"[{task_id}] Ready for review @{chosen_reviewer}: {clean_summary}"
           if chosen_reviewer else f"[{task_id}] Ready for peer review: {clean_summary}")
    post_message(state_dir, from_session=sender, to_session=chosen_reviewer,
                 channel=(None if chosen_reviewer else DEFAULT_CHANNEL),
                 text=msg, kind="review", task_id=task_id)
    return {"task": dict(task), "reviewer": chosen_reviewer, "seq": event["seq"]}


def complete_task(state_dir, task_id: str, *, from_session: str, summary: str,
                  verified: bool = False, receipt: dict | None = None,
                  episode_emit: bool = False, cancel_losers: bool = True) -> dict:
    """Complete a task with optional structured verification receipt, RLVR episode
    emission, and atomic speculative `race_group_id` winner/loser resolution.

    Honesty rule: when `receipt` is provided, `task["verified"]` is strictly bound
    to `is_genuine_verified_receipt(receipt)` (a failing or non-independent receipt
    can never mark a task verified or win a speculative race).
    """
    sender = SYSTEM_SENDER if from_session == SYSTEM_SENDER else _validate_name(from_session, "from_session")
    clean_summary = _validate_text(summary, "summary", MAX_DESC)
    norm_receipt = _normalize_receipt(receipt) if receipt is not None else None
    genuine_receipt = is_genuine_verified_receipt(norm_receipt)
    effective_verified = genuine_receipt if norm_receipt is not None else bool(verified)
    now = round(time.time())
    emitted_episodes: list[dict] = []
    cancelled_siblings: list[str] = []

    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if sender != SYSTEM_SENDER and _find_session(state, sender) is None:
            raise ValueError(f"unknown session {sender!r}")
        task = _find_task(state, task_id)
        if task is None:
            raise ValueError(f"unknown task {task_id!r}")
        if task["status"] == "cancelled" and task.get("race_outcome") == "superseded":
            # A racing sibling finished right after another candidate already won:
            # cleanly record its preference-negative RLVR episode instead of failing!
            task["summary"] = clean_summary
            if norm_receipt is not None:
                task["receipt"] = norm_receipt
            task["race_outcome"] = "loser"
            task["updated_at"] = now
            neg_ep = _build_rlvr_episode(
                task=task, session=sender, role="negative", reward=0.0,
                receipt=norm_receipt, winner_task_id=task.get("winner_task_id"), now=now,
            )
            task["episode_id"] = neg_ep["episode_id"]
            _append_bounded_jsonl(_episodes_path(state_dir), neg_ep, MAX_EPISODES)
            ev = _emit(state_dir, state, "race_loser_recorded", {
                "task_id": task_id, "race_group_id": task.get("race_group_id"),
                "winner_task_id": task.get("winner_task_id"), "episode_id": neg_ep["episode_id"],
            })
            return {
                "task": dict(task),
                "unblocked": [],
                "verified_receipt": False,
                "race_outcome": "loser",
                "cancelled_siblings": [],
                "episodes": [neg_ep],
                "seq": ev["seq"],
            }
        if task["status"] in ("completed", "cancelled"):
            raise ValueError(f"task {task_id!r} is already {task['status']!r}")
        task["status"] = "completed"
        task["summary"] = clean_summary
        task["verified"] = effective_verified
        task["receipt"] = norm_receipt
        task["completed_at"] = now
        task["updated_at"] = now
        detail_prefix = "verified: " if effective_verified else ""
        if norm_receipt is not None:
            detail_prefix = (f"receipt({norm_receipt['checker']}, "
                             f"passed={norm_receipt['passed']}): ")
        task.setdefault("history", []).append({
            "at": now, "actor": sender, "action": "completed",
            "detail": (detail_prefix + clean_summary)[:200],
        })
        owner = _find_session(state, task.get("assignee") or "")
        if owner and owner.get("current_task_id") == task_id:
            owner["current_task_id"] = None
            owner["status"] = "idle"

        race_group = task.get("race_group_id")
        if race_group:
            siblings = [t for t in state["tasks"]
                        if t.get("race_group_id") == race_group and t.get("id") != task_id]
            existing_winner = next((t for t in siblings if t.get("race_outcome") == "winner"), None)
            if existing_winner is None and genuine_receipt:
                task["race_outcome"] = "winner"
                task["winner_task_id"] = task_id
                pos_ep = _build_rlvr_episode(
                    task=task, session=sender, role="positive", reward=1.0,
                    receipt=norm_receipt, winner_task_id=task_id, now=now,
                )
                task["episode_id"] = pos_ep["episode_id"]
                emitted_episodes.append(pos_ep)
                for sib in siblings:
                    sib["winner_task_id"] = task_id
                    if sib.get("status") in ("open", "assigned", "claimed", "in_review", "blocked"):
                        if cancel_losers:
                            sib["status"] = "cancelled"
                            sib["race_outcome"] = "superseded"
                            sib["updated_at"] = now
                            sib.setdefault("history", []).append({
                                "at": now, "actor": sender, "action": "race_superseded",
                                "detail": f"won by {task_id}",
                            })
                            cancelled_siblings.append(sib["id"])
                            sib_owner = _find_session(state, sib.get("assignee") or "")
                            if sib_owner and sib_owner.get("current_task_id") == sib["id"]:
                                sib_owner["current_task_id"] = None
                                sib_owner["status"] = "idle"
                            if sib.get("summary") and not sib.get("episode_id"):
                                neg_ep = _build_rlvr_episode(
                                    task=sib, session=str(sib.get("assignee") or sender),
                                    role="negative", reward=0.0, receipt=sib.get("receipt"),
                                    winner_task_id=task_id, now=now,
                                )
                                sib["episode_id"] = neg_ep["episode_id"]
                                emitted_episodes.append(neg_ep)
                    elif sib.get("status") == "completed" and sib.get("race_outcome") != "winner":
                        sib["race_outcome"] = "loser"
                        if not sib.get("episode_id"):
                            neg_ep = _build_rlvr_episode(
                                task=sib, session=str(sib.get("assignee") or sender),
                                role="negative", reward=0.0, receipt=sib.get("receipt"),
                                winner_task_id=task_id, now=now,
                            )
                            sib["episode_id"] = neg_ep["episode_id"]
                            emitted_episodes.append(neg_ep)
            elif existing_winner is not None:
                task["race_outcome"] = "loser"
                task["winner_task_id"] = existing_winner["id"]
                neg_ep = _build_rlvr_episode(
                    task=task, session=sender, role="negative", reward=0.0,
                    receipt=norm_receipt, winner_task_id=existing_winner["id"], now=now,
                )
                task["episode_id"] = neg_ep["episode_id"]
                emitted_episodes.append(neg_ep)
            else:
                task["race_outcome"] = "failed" if norm_receipt is not None else "unverified"
                if episode_emit or norm_receipt is not None:
                    neg_ep = _build_rlvr_episode(
                        task=task, session=sender, role="negative", reward=0.0,
                        receipt=norm_receipt, winner_task_id=None, now=now,
                    )
                    task["episode_id"] = neg_ep["episode_id"]
                    emitted_episodes.append(neg_ep)
        elif episode_emit:
            ep_role = "positive" if genuine_receipt else "negative"
            ep_reward = 1.0 if genuine_receipt else 0.0
            ep = _build_rlvr_episode(
                task=task, session=sender, role=ep_role, reward=ep_reward,
                receipt=norm_receipt, winner_task_id=task_id if genuine_receipt else None, now=now,
            )
            task["episode_id"] = ep["episode_id"]
            emitted_episodes.append(ep)

        for ep in emitted_episodes:
            _append_bounded_jsonl(_episodes_path(state_dir), ep, MAX_EPISODES)

        unblocked = [
            t["id"] for t in state["tasks"]
            if t.get("status") in ("open", "assigned")
            and task_id in (t.get("depends_on") or [])
            and _task_deps_met(state, t)
        ]
        event = _emit(state_dir, state, "task_completed", {
            "task": dict(task),
            "unblocked": unblocked,
            "verified_receipt": genuine_receipt,
            "race_outcome": task.get("race_outcome"),
            "cancelled_siblings": cancelled_siblings,
            "episodes_emitted": len(emitted_episodes),
        })
        task_snapshot = dict(task)
    notify_target = (task_snapshot.get("created_by")
                     if task_snapshot.get("created_by") not in (None, SYSTEM_SENDER, sender) else None)
    msg = f"[{task_id}] done: {clean_summary}"
    if task_snapshot.get("race_outcome") == "winner":
        msg = f"[{task_id}] RACE WINNER ({norm_receipt['checker']}): {clean_summary}"
    post_message(state_dir, from_session=sender, to_session=notify_target,
                 channel=(None if notify_target else task_snapshot.get("channel") or DEFAULT_CHANNEL),
                 text=msg, kind=("decision" if task_snapshot.get("race_outcome") == "winner" else "status"),
                 task_id=task_id)
    _audit(state_dir, "team_task_completed", {
        "id": task_id, "by": sender, "verified": effective_verified,
        "verified_receipt": genuine_receipt,
        "race_group_id": task_snapshot.get("race_group_id"),
        "race_outcome": task_snapshot.get("race_outcome"),
        "episodes_emitted": len(emitted_episodes),
    })
    return {
        "task": task_snapshot,
        "unblocked": unblocked,
        "verified_receipt": genuine_receipt,
        "race_outcome": task_snapshot.get("race_outcome"),
        "cancelled_siblings": cancelled_siblings,
        "episodes": emitted_episodes,
        "seq": event["seq"],
    }


def record_race_loser(state_dir, task_id: str, *, from_session: str,
                      summary: str, receipt: dict | None = None) -> dict:
    """Record a losing/superseded race attempt's RLVR preference-negative episode cleanly."""
    sender = SYSTEM_SENDER if from_session == SYSTEM_SENDER else _validate_name(from_session, "from_session")
    clean_summary = _validate_text(summary, "summary", MAX_DESC)
    norm_receipt = _normalize_receipt(receipt) if receipt is not None else None
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        task = _find_task(state, task_id)
        if task is None:
            raise ValueError(f"unknown task {task_id!r}")
        if not task.get("race_group_id"):
            raise ValueError(f"task {task_id!r} is not part of a speculative race")
        if task.get("race_outcome") == "winner":
            raise ValueError(f"task {task_id!r} is already the race winner")
        task["summary"] = clean_summary
        if norm_receipt is not None:
            task["receipt"] = norm_receipt
        task["race_outcome"] = "loser"
        task["updated_at"] = now
        ep = _build_rlvr_episode(
            task=task, session=sender, role="negative", reward=0.0,
            receipt=norm_receipt, winner_task_id=task.get("winner_task_id"), now=now,
        )
        task["episode_id"] = ep["episode_id"]
        _append_bounded_jsonl(_episodes_path(state_dir), ep, MAX_EPISODES)
        event = _emit(state_dir, state, "race_loser_recorded", {
            "task_id": task_id, "race_group_id": task["race_group_id"],
            "winner_task_id": task.get("winner_task_id"), "episode_id": ep["episode_id"],
        })
        return {"task": dict(task), "episode": ep, "seq": event["seq"]}


def cancel_task(state_dir, task_id: str, *, actor: str = "operator", reason: str = "") -> dict:
    clean_reason = str(reason or "").strip()[:300]
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        task = _find_task(state, task_id)
        if task is None:
            raise ValueError(f"unknown task {task_id!r}")
        if task["status"] in ("completed", "cancelled"):
            raise ValueError(f"task {task_id!r} is already {task['status']!r}")
        task["status"] = "cancelled"
        task["updated_at"] = now
        task.setdefault("history", []).append({
            "at": now, "actor": str(actor)[:64], "action": "cancelled", "detail": clean_reason,
        })
        owner = _find_session(state, task.get("assignee") or "")
        if owner and owner.get("current_task_id") == task_id:
            owner["current_task_id"] = None
            owner["status"] = "idle"
        event = _emit(state_dir, state, "task_cancelled", {"task": dict(task), "reason": clean_reason})
        return {"task": dict(task), "seq": event["seq"]}


def list_tasks(state_dir, *, status_filter: str | None = None,
               assignee: str | None = None, parent_task_id: str | None = None,
               race_group_id: str | None = None) -> list[dict]:
    state = _load_state(state_dir)
    out = []
    for task in state["tasks"]:
        if status_filter and task.get("status") != status_filter:
            continue
        if assignee and task.get("assignee") != assignee:
            continue
        if parent_task_id and task.get("parent_task_id") != parent_task_id:
            continue
        if race_group_id and task.get("race_group_id") != race_group_id:
            continue
        item = dict(task)
        item["dependencies_met"] = _task_deps_met(state, task)
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Atomic File / Resource Claims (Prevents Concurrent Edit Collisions)
# ---------------------------------------------------------------------------
def claim_resource(state_dir, *, session: str, resource: str, note: str = "",
                   ttl_seconds: int = DEFAULT_RESOURCE_TTL, force: bool = False) -> dict:
    """Atomically claim a file or resource lock for a session."""
    sname = SYSTEM_SENDER if session == SYSTEM_SENDER else _validate_name(session, "session")
    res = _validate_resource(resource)
    ttl = max(30, min(int(ttl_seconds), MAX_RESOURCE_TTL))
    clean_note = str(note or "").strip()[:240]
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if sname != SYSTEM_SENDER and _find_session(state, sname) is None:
            raise ValueError(f"unknown session {sname!r}")
        _prune_expired_resources(state, now)
        existing = state["resources"].get(res)
        if existing and existing.get("owner") != sname and not force:
            remaining = max(0, int(existing.get("expires_at", 0)) - now)
            raise ValueError(
                f"resource {res!r} is already claimed by {existing['owner']!r} "
                f"({remaining}s left; note: {existing.get('note') or 'none'})"
            )
        if res not in state["resources"] and len(state["resources"]) >= MAX_RESOURCES:
            raise ValueError(f"resource lock table full (at most {MAX_RESOURCES} claims)")
        claim = {
            "resource": res,
            "owner": sname,
            "note": clean_note,
            "claimed_at": now,
            "expires_at": now + ttl,
        }
        state["resources"][res] = claim
        event = _emit(state_dir, state, "resource_claimed", {"claim": dict(claim)})
        return {"claimed": True, "claim": claim, "seq": event["seq"]}


def release_resource(state_dir, *, session: str, resource: str, force: bool = False) -> dict:
    sname = SYSTEM_SENDER if session == SYSTEM_SENDER else _validate_name(session, "session")
    res = _validate_resource(resource)
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        _prune_expired_resources(state)
        existing = state["resources"].get(res)
        if existing is None:
            return {"released": False, "resource": res, "reason": "not claimed"}
        if existing.get("owner") != sname and sname != SYSTEM_SENDER and not force:
            raise ValueError(f"resource {res!r} is owned by {existing.get('owner')!r}, not {sname!r}")
        state["resources"].pop(res, None)
        event = _emit(state_dir, state, "resource_released", {"resource": res, "by": sname})
        return {"released": True, "resource": res, "seq": event["seq"]}


def list_resources(state_dir) -> list[dict]:
    now = round(time.time())
    state = _load_state(state_dir)
    out = []
    for res, info in sorted(state.get("resources", {}).items()):
        if isinstance(info, dict) and int(info.get("expires_at", 0)) > now:
            item = dict(info)
            item["remaining_seconds"] = int(info["expires_at"]) - now
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Consensus Proposals & Voting (First-Class Flat Coordination Primitive)
# ---------------------------------------------------------------------------
def create_proposal(state_dir, *, from_session: str, title: str, description: str = "",
                    options: list[str] | None = None, channel: str = DEFAULT_CHANNEL) -> dict:
    """Create a decision proposal that peers can vote on to reach consensus."""
    sender = SYSTEM_SENDER if from_session == SYSTEM_SENDER else _validate_name(from_session, "from_session")
    clean_title = _validate_text(title, "title", MAX_TITLE)
    clean_desc = _validate_text(description, "description", MAX_DESC) if description and str(description).strip() else ""
    chan = _validate_channel(channel)
    opts = options if isinstance(options, list) and len(options) >= 2 else ["approve", "reject"]
    clean_opts = []
    for opt in opts[:8]:
        val = _validate_text(str(opt), "option", 80)
        if val not in clean_opts:
            clean_opts.append(val)
    if len(clean_opts) < 2:
        raise ValueError("proposals need at least 2 distinct options")
    now = round(time.time())
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if sender != SYSTEM_SENDER and _find_session(state, sender) is None:
            raise ValueError(f"unknown session {sender!r}")
        proposal = {
            "id": uuid.uuid4().hex[:12],
            "title": clean_title,
            "description": clean_desc,
            "from": sender,
            "options": clean_opts,
            "votes": {},
            "status": "open",
            "winner": None,
            "channel": chan,
            "created_at": now,
            "decided_at": None,
        }
        state["proposals"] = (state["proposals"] + [proposal])[-MAX_PROPOSALS:]
        event = _emit(state_dir, state, "proposal_created", {"proposal": dict(proposal)})
    msg = f"[proposal:{proposal['id']}] @{sender} proposed: {clean_title} (options: {', '.join(clean_opts)}) @all"
    post_message(state_dir, from_session=sender, channel=chan, text=msg, kind="proposal")
    return {"proposal": proposal, "seq": event["seq"]}


def vote_proposal(state_dir, proposal_id: str, *, session: str, choice: str, rationale: str = "") -> dict:
    """Cast or update a vote on an open proposal; resolves automatically on strict majority quorum."""
    sname = _validate_name(session, "session")
    clean_choice = str(choice or "").strip()
    clean_rationale = str(rationale or "").strip()[:300]
    now = round(time.time())
    decided_now = False
    with _team_lock(state_dir):
        state = _load_state(state_dir)
        if _find_session(state, sname) is None:
            raise ValueError(f"unknown session {sname!r}")
        prop = next((p for p in state["proposals"] if p.get("id") == proposal_id), None)
        if prop is None:
            raise ValueError(f"unknown proposal {proposal_id!r}")
        if prop.get("status") != "open":
            raise ValueError(f"proposal {proposal_id!r} is already {prop.get('status')!r}")
        if clean_choice not in prop.get("options", []):
            raise ValueError(f"choice must be one of {prop.get('options')}")
        prop.setdefault("votes", {})[sname] = {
            "choice": clean_choice, "rationale": clean_rationale, "at": now,
        }
        tally: dict[str, int] = {opt: 0 for opt in prop["options"]}
        for v in prop["votes"].values():
            ch = v.get("choice")
            if ch in tally:
                tally[ch] += 1
        eligible = max(1, sum(1 for s in state["sessions"] if s.get("status") != "stopped"))
        quorum = (eligible // 2) + 1
        top_opt, top_votes = max(tally.items(), key=lambda kv: kv[1])
        if top_votes >= quorum:
            prop["status"] = "decided"
            prop["winner"] = top_opt
            prop["decided_at"] = now
            decided_now = True
        event = _emit(state_dir, state, "proposal_voted", {
            "proposal_id": proposal_id, "session": sname, "choice": clean_choice,
            "tally": tally, "status": prop["status"], "winner": prop["winner"],
        })
        result = {"proposal": dict(prop), "tally": tally, "quorum": quorum, "seq": event["seq"]}
    if decided_now:
        post_message(
            state_dir, from_session=SYSTEM_SENDER, channel=prop.get("channel") or DEFAULT_CHANNEL,
            text=f"[proposal:{proposal_id}] Consensus reached: {prop['winner']} ({prop['title']})",
            kind="decision",
        )
    return result


# ---------------------------------------------------------------------------
# Read-only Snapshots & Org Graph
# ---------------------------------------------------------------------------
def org_graph(state_dir) -> dict:
    """Return both tree structure (for hierarchy/hybrid) and peer edges (for flat)."""
    state = _load_state(state_dir)
    sessions = [dict(s) for s in state["sessions"]]
    by_name = {s["name"]: {**s, "children": []} for s in sessions}
    roots = []
    edges = []
    for node in by_name.values():
        parent = node.get("parent")
        if parent and parent in by_name and parent != node["name"]:
            by_name[parent]["children"].append(node)
            edges.append({"from": parent, "to": node["name"], "kind": "reports_to"})
        else:
            roots.append(node)
    if state["topology"] == "flat":
        names = [s["name"] for s in sessions]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                edges.append({"from": names[i], "to": names[j], "kind": "peer"})
    return {
        "topology": state["topology"],
        "allow_peer_chat": state["allow_peer_chat"],
        "allow_subagents": bool(state.get("allow_subagents", DEFAULT_ALLOW_SUBAGENTS)),
        "max_subagents_per_agent": int(state.get("max_subagents_per_agent", DEFAULT_MAX_SUBAGENTS_PER_AGENT)),
        "max_subagents_cap": MAX_SUBAGENTS_PER_AGENT_CAP,
        "max_sessions": MAX_SESSIONS,
        "boss": state["boss"],
        "roots": roots,
        "edges": edges,
    }


def status(state_dir) -> dict:
    """Complete JSON-safe snapshot of the team workspace."""
    state = _load_state(state_dir)
    now = round(time.time())
    sessions = []
    subagent_counts: dict[str, int] = {}
    for s in state["sessions"]:
        owner = s.get("spawned_by")
        if owner:
            subagent_counts[owner] = subagent_counts.get(owner, 0) + 1
    for s in state["sessions"]:
        item = dict(s)
        item["subagent_count"] = subagent_counts.get(item["name"], 0)
        item["unread"] = sum(
            1 for m in state["messages"]
            if item["name"] not in (m.get("read_by") or [])
            and (m.get("to") in (item["name"], "all") or item["name"] in (m.get("notify") or []))
        )
        sessions.append(item)
    active_resources = [
        {**info, "remaining_seconds": int(info["expires_at"]) - now}
        for _k, info in sorted(state.get("resources", {}).items())
        if isinstance(info, dict) and int(info.get("expires_at", 0)) > now
    ]
    tasks = [{**t, "dependencies_met": _task_deps_met(state, t)} for t in state["tasks"]]
    task_counts = {st: sum(1 for t in tasks if t.get("status") == st) for st in TASK_STATUSES}
    verified_receipts = sum(1 for t in tasks if is_genuine_verified_receipt(t.get("receipt")))
    episodes = read_episodes(state_dir, limit=MAX_EPISODES)
    return {
        "ok": True,
        "version": VERSION,
        "seq": state["seq"],
        "topology": state["topology"],
        "allow_peer_chat": state["allow_peer_chat"],
        "allow_subagents": bool(state.get("allow_subagents", DEFAULT_ALLOW_SUBAGENTS)),
        "max_subagents_per_agent": int(state.get("max_subagents_per_agent", DEFAULT_MAX_SUBAGENTS_PER_AGENT)),
        "max_subagents_cap": MAX_SUBAGENTS_PER_AGENT_CAP,
        "max_sessions": MAX_SESSIONS,
        "boss": state["boss"],
        "sessions": sessions,
        "session_count": len(sessions),
        "channels": list(state["channels"]),
        "messages": state["messages"][-80:],
        "message_count": len(state["messages"]),
        "tasks": tasks,
        "task_counts": task_counts,
        "verified_receipts": verified_receipts,
        "episode_count": len(episodes),
        "resources": active_resources,
        "proposals": list(state["proposals"]),
        "org": org_graph(state_dir),
        "templates": list_templates(),
        "updated_at": state["updated_at"],
    }


def reset_team(state_dir, *, actor: str = "operator") -> dict:
    """Reset team workspace to clean default state (does not delete instance state dirs)."""
    with _team_lock(state_dir):
        prev = _load_state(state_dir)
        state = _default_state()
        state["seq"] = prev.get("seq", 0)
        _emit(state_dir, state, "team_reset", {"actor": str(actor)[:64]})
    return status(state_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m qwen_learning.team",
        description="HELIX Multi-Agent Team Coordination CLI (flat, hierarchy, hybrid)",
    )
    parser.add_argument("--state", default=os.path.expanduser("~/helix-state"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Full team workspace snapshot")
    sub.add_parser("templates", help="List built-in team templates")
    p_mode = sub.add_parser("mode", help="Set topology (flat | hierarchy | hybrid)")
    p_mode.add_argument("topology", choices=list(TOPOLOGIES))
    p_mode.add_argument("--strict", action="store_true", help="Disable cross-branch peer DMs in hierarchy mode")
    p_tpl = sub.add_parser("template", help="Apply a team preset template")
    p_tpl.add_argument("template_id", choices=sorted(TEMPLATES))
    p_spawn = sub.add_parser("spawn", help="Spawn a new agent session")
    p_spawn.add_argument("--name")
    p_spawn.add_argument("--role", choices=list(ROLES))
    p_spawn.add_argument("--parent")
    p_spawn.add_argument("--specialty", default="")
    p_spawn.add_argument("--model")
    p_send = sub.add_parser("send", help="Send a DM, channel post, or broadcast")
    p_send.add_argument("--from", dest="sender", default="operator")
    p_send.add_argument("--to")
    p_send.add_argument("--channel")
    p_send.add_argument("text")
    p_feed = sub.add_parser("feed", help="Read recent inter-agent messages")
    p_feed.add_argument("--channel")
    p_feed.add_argument("--session")
    p_feed.add_argument("--limit", type=int, default=30)
    p_task = sub.add_parser("task", help="Create a task on the shared board")
    p_task.add_argument("--title", required=True)
    p_task.add_argument("--desc", default="")
    p_task.add_argument("--to")
    p_task.add_argument("--priority", choices=list(PRIORITIES), default="normal")
    p_claim = sub.add_parser("claim", help="Claim a file/resource lock")
    p_claim.add_argument("--session", required=True)
    p_claim.add_argument("resource")
    p_claim.add_argument("--note", default="")
    p_rel = sub.add_parser("release", help="Release a file/resource lock")
    p_rel.add_argument("--session", required=True)
    p_rel.add_argument("resource")
    args = parser.parse_args(argv)
    state = Path(args.state)
    if args.command == "status":
        out = status(state)
    elif args.command == "templates":
        out = {"templates": list_templates()}
    elif args.command == "mode":
        out = set_topology(state, args.topology, allow_peer_chat=not args.strict)
    elif args.command == "template":
        out = apply_template(state, args.template_id)
    elif args.command == "spawn":
        out = spawn_session(state, name=args.name, role=args.role, parent=args.parent,
                            specialty=args.specialty, model=args.model)
    elif args.command == "send":
        out = post_message(state, from_session=args.sender, to_session=args.to,
                           channel=args.channel, text=args.text)
    elif args.command == "feed":
        out = {"messages": read_feed(state, channel=args.channel, session=args.session, limit=args.limit)}
    elif args.command == "task":
        out = create_task(state, title=args.title, description=args.desc,
                          assignee=args.to, priority=args.priority)
    elif args.command == "claim":
        out = claim_resource(state, session=args.session, resource=args.resource, note=args.note)
    else:
        out = release_resource(state, session=args.session, resource=args.resource)
    print(json.dumps(out, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
