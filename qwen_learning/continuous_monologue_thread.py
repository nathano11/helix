"""Wave 26B: Persistent Uninterrupted Internal-Dialogue Monologue Engine.

Maintains a single persistent, never-truncating internal dialogue stream backed by:

  1. **Unbroken Persistent Thought Stream (`ContinuousMonologueThread`):**
     - Monotonic, SHA-256 hash-chained `MonologueEntry` sequence persisted to an
       append-only UTF-8 JSONL ledger (crash-safe reload across restarts).
     - Optional `HelixTenBillionMemoryEngine` (Wave 16C) 10B-token KV handle so
       long-horizon autonomous thoughts remain addressable across hours/days
       without ever resetting or truncating context.
  2. **Instant User-Priority Preemption (`yield_for_user_event` / `resume_after_user_event`):**
     - Cooperative microsecond `PreemptionToken` + epoch guard ensures any active
       background thinking loop yields and checkpoints in `< 5 ms` (measured via
       `time.perf_counter()`), records the user message/action as an external
       anchor without wiping prior reasoning, and resumes seamlessly when idle.
  3. **Anti-Loop & Quality Guard (`MonologueLoopBreaker`):**
     - Detects `>= 3` repeated spans (cross-step or intra-thought) and low-novelty
       stalled cycles using deterministic pure-Python n-gram/shingle novelty scoring.
     - Automatically shifts focus to a fresh research topic or triggers a Wave 14C
       `Spin(8)` sleep consolidation checkpoint (`consolidate_to_spin8()`) with
       anchor protection and bit-exact `0.0` snapshot rollback.
  4. **Telemetry & Bridge API (`status()`, `export_context_window(max_tokens)`):**
     - Strict finite JSON (`allow_nan=False`) status telemetry and token-budgeted
       context window exports ready to plug directly into `service.py` / `autonomy.py`
       with zero top-level `torch` imports.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence
import uuid

if TYPE_CHECKING:
    import torch
    from .helix_10b_wavelet_pyramid_bridge import HelixTenBillionMemoryEngine
    from .online_test_time_e8_consolidator import OnlineTestTimeE8Consolidator

VERSION = "continuous-monologue-thread-v1"
MAX_CONTEXT_TOKENS_10B = 10_000_000_000
DEFAULT_PREEMPT_BUDGET_MS = 5.0
GENESIS_HASH = "genesis"

DEFAULT_RESEARCH_TOPICS: tuple[str, ...] = (
    "e8_lattice_geometry_synthesis",
    "spin8_continual_consolidation",
    "ten_billion_wavelet_kv_retrieval",
    "sparse_krylov_proof_search",
    "cross_modal_omni_alignment",
    "speculative_verification_calibration",
    "mathematical_conjecture_exploration",
    "self_consistency_error_feedback",
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n;]+")


# =============================================================================
# 0. Lazy Heavy-Library Loaders & Pure-Python Utilities (Zero Eager `torch`)
# =============================================================================


def _torch() -> Any:
    import torch

    return torch


def estimate_tokens(text: str, *, chars_per_token: int = 4) -> int:
    """Deterministic conservative token estimate matching `context_budget.py`."""
    if not isinstance(text, str):
        raise TypeError("estimate_tokens expects a str")
    if not text:
        return 0
    step = max(1, int(chars_per_token))
    return max(1, (len(text) + step - 1) // step)


def _require_finite(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _shingles(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if not words:
        return set()
    if len(words) < n:
        return {tuple(words)}
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a dict or None")
    # Fail-closed validation that metadata is strictly finite JSON-serializable.
    try:
        encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"metadata must be finite JSON-serializable: {exc}") from exc
    return json.loads(encoded)


def _percentile(samples: Sequence[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(float(x) for x in samples)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _encode_text_to_feature_vector(
    text: str,
    dim: int,
    *,
    salt: str = "key",
    device: Any = "cpu",
) -> "torch.Tensor":
    """Deterministic, smooth, unit-norm feature-hash projection into R^dim (lazy torch)."""
    torch = _torch()
    if dim < 8 or (dim % 8) != 0:
        raise ValueError(f"dim must be a positive multiple of 8, got {dim}")
    words = _normalize_words(text)
    tokens: list[str] = list(words)
    if len(words) >= 2:
        tokens.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    if not tokens:
        tokens = ["__empty__"]

    acc = [0.0] * dim
    for idx, tok in enumerate(tokens):
        digest = hashlib.sha256(f"{salt}:{tok}".encode("utf-8")).digest()
        # Scatter 4 signed probes per token for low-collision quasi-orthogonal encoding
        weight = 1.0 / math.sqrt(float(len(tokens)))
        for p in range(4):
            off = p * 8
            bucket = int.from_bytes(digest[off : off + 4], "little") % dim
            sign = 1.0 if (digest[off + 4] & 1) == 0 else -1.0
            phase = 1.0 + 0.15 * math.cos(float(idx + p))
            acc[bucket] += sign * weight * phase

    vec = torch.tensor(acc, dtype=torch.float32, device=device)
    norm = float(torch.linalg.vector_norm(vec).item())
    if norm <= 1e-8 or not math.isfinite(norm):
        vec = torch.zeros((dim,), dtype=torch.float32, device=device)
        fallback_idx = int.from_bytes(hashlib.sha256(f"{salt}:{text}".encode("utf-8")).digest()[:4], "little") % dim
        vec[fallback_idx] = 1.0
    else:
        vec = vec / norm
    return vec


def _encode_entry_to_kv_tensors(
    content: str,
    topic: str,
    kind: str,
    *,
    num_kv_heads: int,
    head_dim: int,
    n_tokens: int,
    device: Any = "cpu",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Project a monologue entry into smooth `(H_kv, T, D)` finite K/V tensors for Wave 16C."""
    torch = _torch()
    t_len = max(1, int(n_tokens))
    k_heads: list[Any] = []
    v_heads: list[Any] = []
    for h_i in range(num_kv_heads):
        base_k = _encode_text_to_feature_vector(
            f"{topic} {content}", head_dim, salt=f"k:h{h_i}:{kind}", device=device
        )
        base_v = _encode_text_to_feature_vector(
            f"{kind} {content}", head_dim, salt=f"v:h{h_i}:{topic}", device=device
        )
        pos_seed = _encode_text_to_feature_vector(
            f"{topic}:{h_i}", head_dim, salt="pos_drift", device=device
        )
        # Smooth low-frequency trajectory across token positions (friendly to db4/haar wavelets)
        steps = torch.linspace(0.0, 1.0, steps=t_len, dtype=torch.float32, device=device).unsqueeze(-1)
        envelope_k = torch.cos(0.35 * steps)
        envelope_v = torch.sin(0.35 * steps + 0.25)
        k_seq = base_k.unsqueeze(0) * envelope_k + 0.12 * pos_seed.unsqueeze(0) * steps
        v_seq = base_v.unsqueeze(0) * (0.85 + 0.15 * envelope_v) + 0.10 * base_k.unsqueeze(0)
        # Normalize rows to clean unit-scale magnitudes (well below max_input_abs)
        k_seq = k_seq / torch.linalg.vector_norm(k_seq, dim=-1, keepdim=True).clamp_min(1e-6)
        v_seq = v_seq / torch.linalg.vector_norm(v_seq, dim=-1, keepdim=True).clamp_min(1e-6)
        k_heads.append(k_seq)
        v_heads.append(v_seq)
    return torch.stack(k_heads, dim=0), torch.stack(v_heads, dim=0)


# =============================================================================
# 1. Exceptions, Enums & Structured Data Models
# =============================================================================


class CorruptedLedgerError(ValueError):
    """Fail-closed exception raised when a JSONL monologue ledger fails integrity verification."""


class _StepPreempted(Exception):
    """Internal fast-path signal raised by `PreemptionToken.check()` on user preemption."""


class MonologueState(str, Enum):
    IDLE = "idle"
    THINKING = "thinking"
    PREEMPTED = "preempted"
    CONSOLIDATING = "consolidating"
    PAUSED = "paused"
    STOPPED = "stopped"


class MonologueEntryKind(str, Enum):
    THOUGHT = "thought"
    USER_ANCHOR = "user_anchor"
    ASSISTANT_ANCHOR = "assistant_anchor"
    TOPIC_SHIFT = "topic_shift"
    CONSOLIDATION = "consolidation"
    CHECKPOINT = "checkpoint"


@dataclass
class MonologueConfig:
    """Configuration for the Persistent Uninterrupted Continuous Monologue Thread."""

    thread_id: str = "helix-primary-monologue"
    ledger_path: str | Path | None = None
    initial_topic: str = DEFAULT_RESEARCH_TOPICS[0]
    topic_queue: tuple[str, ...] = DEFAULT_RESEARCH_TOPICS

    # Instant user-priority preemption
    preempt_budget_ms: float = DEFAULT_PREEMPT_BUDGET_MS
    preempt_wait_step_ms: float = 1.5
    step_interval_ms: float = 1.0

    # Anti-loop & quality guard (`MonologueLoopBreaker`)
    loop_repeat_threshold: int = 3
    loop_span_words: int = 5
    loop_novelty_threshold: float = 0.28
    loop_max_low_novelty_streak: int = 3
    loop_window_size: int = 32
    loop_similarity_threshold: float = 0.78
    shifts_before_spin8_consolidation: int = 2
    auto_remediate_loops: bool = True

    # Wave 14C `Spin(8)` sleep consolidation & Wave 16C 10B KV integration
    spin8_d_model: int = 64
    spin8_consolidation_threshold: float = 0.55
    auto_consolidate_every_n_thoughts: int = 0
    enable_spin8_torch: bool = True
    kv_sync_on_append: bool = True
    max_kv_tokens_per_entry: int = 16

    # Durable JSONL ledger options
    strict_ledger: bool = True
    fsync_ledger: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.thread_id, str) or not self.thread_id.strip():
            raise ValueError("thread_id must be a non-empty string")
        if not isinstance(self.initial_topic, str) or not self.initial_topic.strip():
            raise ValueError("initial_topic must be a non-empty string")
        _require_finite(self.preempt_budget_ms, "preempt_budget_ms")
        _require_finite(self.preempt_wait_step_ms, "preempt_wait_step_ms")
        _require_finite(self.step_interval_ms, "step_interval_ms")
        _require_finite(self.loop_novelty_threshold, "loop_novelty_threshold")
        _require_finite(self.loop_similarity_threshold, "loop_similarity_threshold")
        _require_finite(self.spin8_consolidation_threshold, "spin8_consolidation_threshold")

        if self.preempt_budget_ms <= 0.0:
            raise ValueError(f"preempt_budget_ms must be > 0, got {self.preempt_budget_ms}")
        if self.preempt_wait_step_ms < 0.0:
            raise ValueError(f"preempt_wait_step_ms must be >= 0, got {self.preempt_wait_step_ms}")
        if self.step_interval_ms < 0.0:
            raise ValueError(f"step_interval_ms must be >= 0, got {self.step_interval_ms}")
        if self.loop_repeat_threshold < 2:
            raise ValueError(f"loop_repeat_threshold must be >= 2, got {self.loop_repeat_threshold}")
        if self.loop_span_words < 2:
            raise ValueError(f"loop_span_words must be >= 2, got {self.loop_span_words}")
        if not (0.0 <= self.loop_novelty_threshold <= 1.0):
            raise ValueError("loop_novelty_threshold must be in [0.0, 1.0]")
        if self.loop_max_low_novelty_streak < 1:
            raise ValueError("loop_max_low_novelty_streak must be >= 1")
        if self.loop_window_size < 3:
            raise ValueError("loop_window_size must be >= 3")
        if not (0.0 < self.loop_similarity_threshold <= 1.0):
            raise ValueError("loop_similarity_threshold must be in (0.0, 1.0]")
        if self.shifts_before_spin8_consolidation < 0:
            raise ValueError("shifts_before_spin8_consolidation must be >= 0")
        if self.spin8_d_model < 8 or (self.spin8_d_model % 8) != 0:
            raise ValueError(f"spin8_d_model must be a positive multiple of 8, got {self.spin8_d_model}")
        if not (0.0 <= self.spin8_consolidation_threshold <= 1.0):
            raise ValueError("spin8_consolidation_threshold must be in [0.0, 1.0]")
        if self.auto_consolidate_every_n_thoughts < 0:
            raise ValueError("auto_consolidate_every_n_thoughts must be >= 0")
        if self.max_kv_tokens_per_entry < 1:
            raise ValueError("max_kv_tokens_per_entry must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ledger_path"] = str(self.ledger_path) if self.ledger_path is not None else None
        data["topic_queue"] = list(self.topic_queue)
        return data


@dataclass
class MonologueEntry:
    """Single immutable record in the persistent, hash-chained internal dialogue stream."""

    seq: int
    entry_id: str
    thread_id: str
    kind: str
    content: str
    topic: str
    timestamp_s: float
    monotonic_s: float
    token_count: int
    cumulative_tokens: int
    salience: float
    novelty_score: float
    parent_seq: int
    anchor_id: str | None = None
    kv_token_span: list[int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    prev_hash: str = GENESIS_HASH
    entry_hash: str = ""

    def compute_hash(self) -> str:
        payload = {
            "seq": int(self.seq),
            "entry_id": str(self.entry_id),
            "thread_id": str(self.thread_id),
            "kind": str(self.kind),
            "content": str(self.content),
            "topic": str(self.topic),
            "timestamp_s": round(float(self.timestamp_s), 6),
            "token_count": int(self.token_count),
            "cumulative_tokens": int(self.cumulative_tokens),
            "salience": round(float(self.salience), 6),
            "novelty_score": round(float(self.novelty_score), 6),
            "parent_seq": int(self.parent_seq),
            "anchor_id": self.anchor_id,
            "metadata": self.metadata,
            "prev_hash": str(self.prev_hash),
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": int(self.seq),
            "entry_id": str(self.entry_id),
            "thread_id": str(self.thread_id),
            "kind": str(self.kind),
            "content": str(self.content),
            "topic": str(self.topic),
            "timestamp_s": round(float(self.timestamp_s), 6),
            "monotonic_s": round(float(self.monotonic_s), 6),
            "token_count": int(self.token_count),
            "cumulative_tokens": int(self.cumulative_tokens),
            "salience": round(float(self.salience), 6),
            "novelty_score": round(float(self.novelty_score), 6),
            "parent_seq": int(self.parent_seq),
            "anchor_id": self.anchor_id,
            "kv_token_span": list(self.kv_token_span) if self.kv_token_span is not None else None,
            "metadata": dict(self.metadata),
            "prev_hash": str(self.prev_hash),
            "entry_hash": str(self.entry_hash),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MonologueEntry":
        if not isinstance(data, dict):
            raise CorruptedLedgerError("Ledger record must be a JSON object")
        required = (
            "seq",
            "entry_id",
            "thread_id",
            "kind",
            "content",
            "topic",
            "timestamp_s",
            "token_count",
            "cumulative_tokens",
            "salience",
            "novelty_score",
            "parent_seq",
            "prev_hash",
            "entry_hash",
        )
        for key in required:
            if key not in data:
                raise CorruptedLedgerError(f"Missing required field {key!r} in ledger entry")
        kv_span = data.get("kv_token_span")
        if kv_span is not None:
            if not isinstance(kv_span, list) or len(kv_span) != 2:
                raise CorruptedLedgerError(f"Invalid kv_token_span: {kv_span!r}")
            kv_span = [int(kv_span[0]), int(kv_span[1])]
        return cls(
            seq=int(data["seq"]),
            entry_id=str(data["entry_id"]),
            thread_id=str(data["thread_id"]),
            kind=str(data["kind"]),
            content=str(data["content"]),
            topic=str(data["topic"]),
            timestamp_s=_require_finite(data["timestamp_s"], "timestamp_s"),
            monotonic_s=_require_finite(data.get("monotonic_s", 0.0), "monotonic_s"),
            token_count=int(data["token_count"]),
            cumulative_tokens=int(data["cumulative_tokens"]),
            salience=_require_finite(data["salience"], "salience"),
            novelty_score=_require_finite(data["novelty_score"], "novelty_score"),
            parent_seq=int(data["parent_seq"]),
            anchor_id=str(data["anchor_id"]) if data.get("anchor_id") is not None else None,
            kv_token_span=kv_span,
            metadata=_sanitize_metadata(data.get("metadata")),
            prev_hash=str(data["prev_hash"]),
            entry_hash=str(data["entry_hash"]),
        )


@dataclass
class UserPreemptionReceipt:
    """Measured receipt proving instant (`< 5 ms`) user-priority preemption & context preservation."""

    event_id: str
    thread_id: str
    event_kind: str
    preempted_from_state: str
    new_state: str
    checkpoint_seq: int
    anchor_seq: int
    active_topic: str
    prior_entries_preserved: int
    total_tokens_archived: int
    preempt_latency_ms: float
    within_budget_5ms: bool
    active_step_interrupted: bool
    nested_preemption_depth: int
    state_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResumeReceipt:
    """Structured receipt proving seamless monologue resumption after a user interaction."""

    event_id: str | None
    thread_id: str
    resumed_to_state: str
    resume_seq: int
    assistant_anchor_seq: int | None
    remaining_preemption_depth: int
    preemption_duration_ms: float
    active_topic: str
    total_entries: int
    total_tokens_archived: int
    context_preserved: bool
    kv_synced_entries: int
    state_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoopAssessment:
    """Anti-loop & novelty diagnostic produced by `MonologueLoopBreaker`."""

    novelty_score: float
    repeated_span: str | None
    repeated_span_count: int
    near_duplicate_similarity: float
    low_novelty_streak: int
    stalled: bool
    recommended_action: str  # "continue" | "shift_topic" | "spin8_consolidate"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Spin8ConsolidationCheckpoint:
    """Fail-closed receipt for a `Spin(8)` sleep consolidation checkpoint."""

    accepted: bool
    rolled_back: bool
    checkpoint_id: str
    pre_snapshot_id: str
    session_id: str
    reason: str
    backend: str
    consolidated_entry_seqs: list[int]
    consolidated_tokens: int
    summary_entry_seq: int | None
    orthogonality_error: float
    spectral_norm_error: float
    anchor_drift: float
    orthogonal_retention: float
    evicted_bytes: int
    elapsed_ms: float
    state_sha256_before: str
    state_sha256_after: str
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MonologueSnapshot:
    """Immutable bit-exact checkpoint spanning monologue history, loop breaker, and `Spin(8)` state."""

    snapshot_id: str
    thread_id: str
    created_at_s: float
    seq: int
    entry_count: int
    cumulative_tokens: int
    thought_count: int
    user_anchor_count: int
    assistant_anchor_count: int
    topic_shift_count: int
    loop_break_count: int
    active_topic: str
    topic_queue: tuple[str, ...]
    visited_topics: tuple[str, ...]
    shifts_since_consolidation: int
    thoughts_since_consolidation: int
    last_consolidated_seq: int
    head_hash: str
    ledger_byte_offset: int
    loop_breaker_state: dict[str, Any]
    consolidation_summaries: list[dict[str, Any]]
    pending_kv_sync_seqs: list[int]
    spin8_initialized: bool
    spin8_anchor_registered_count: int
    spin8_snapshot_id: str | None
    spin8_state_sha256: str
    spin8_tensor_backup: dict[str, Any]
    kv_engine_snapshot_id: str | None
    kv_engine_state_sha256: str
    monologue_state_sha256: str
    state_sha256: str


@dataclass
class RollbackReceipt:
    """Bit-exact `0.0` verification receipt returned by `rollback_to_snapshot()`."""

    snapshot_id: str
    bit_exact: bool
    max_abs_diff: float
    state_sha256_before: str
    state_sha256_after: str
    expected_sha256: str
    restored_seq: int
    entries_reverted: int
    ledger_bytes_restored: int
    spin8_bit_exact: bool
    kv_engine_bit_exact: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContextWindowExport:
    """Token-budgeted bridge export ready for `service.py` / `autonomy.py` prompt injection."""

    thread_id: str
    max_tokens: int
    used_tokens: int
    total_archived_tokens: int
    total_archived_entries: int
    active_topic: str
    state: str
    included_entries: list[dict[str, Any]]
    pinned_anchors: list[dict[str, Any]]
    consolidated_summaries: list[dict[str, Any]]
    kv_recalled_context: dict[str, Any] | None
    rendered_text: str
    messages: list[dict[str, str]]
    truncated_archive: bool
    omitted_older_entries: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StepOutcome:
    """Outcome of executing a single autonomous monologue step."""

    executed: bool
    preempted: bool
    entry: MonologueEntry | None
    loop_assessment: LoopAssessment | None
    remediation_action: str | None = None
    shifted_to_topic: str | None = None
    consolidation: Spin8ConsolidationCheckpoint | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed": bool(self.executed),
            "preempted": bool(self.preempted),
            "entry": self.entry.to_dict() if self.entry is not None else None,
            "loop_assessment": self.loop_assessment.to_dict() if self.loop_assessment is not None else None,
            "remediation_action": self.remediation_action,
            "shifted_to_topic": self.shifted_to_topic,
            "consolidation": self.consolidation.to_dict() if self.consolidation is not None else None,
        }


# =============================================================================
# 2. Cooperative Preemption Token
# =============================================================================


class PreemptionToken:
    """Lock-free cooperative preemption handle handed to active thought callbacks."""

    __slots__ = ("_preempt_event", "_stop_event", "_epoch", "_epoch_reader")

    def __init__(
        self,
        preempt_event: threading.Event,
        stop_event: threading.Event,
        epoch: int,
        epoch_reader: Callable[[], int],
    ) -> None:
        self._preempt_event = preempt_event
        self._stop_event = stop_event
        self._epoch = int(epoch)
        self._epoch_reader = epoch_reader

    def is_preempted(self) -> bool:
        return (
            self._preempt_event.is_set()
            or self._stop_event.is_set()
            or self._epoch_reader() != self._epoch
        )

    def check(self) -> None:
        """Raise `_StepPreempted` immediately if a user event or stop request arrived."""
        if self.is_preempted():
            raise _StepPreempted()


# =============================================================================
# 3. Anti-Loop & Quality Guard (`MonologueLoopBreaker`)
# =============================================================================


class MonologueLoopBreaker:
    """Detects repetitive/stalled monologue cycles and recommends topic shifts or `Spin(8)` sleep.

    Triggers on:
      - `>= repeat_threshold` (default `3`) repeated spans (either across recent thoughts
        OR repeated inside a single runaway thought), OR
      - `>= max_low_novelty_streak` (default `3`) consecutive low-novelty / near-duplicate cycles.

    All internal state is deterministic pure Python and supports exact snapshot/restore.
    """

    def __init__(
        self,
        *,
        repeat_threshold: int = 3,
        span_words: int = 5,
        novelty_threshold: float = 0.28,
        max_low_novelty_streak: int = 3,
        window_size: int = 32,
        similarity_threshold: float = 0.78,
        shifts_before_consolidation: int = 2,
    ) -> None:
        if repeat_threshold < 2:
            raise ValueError(f"repeat_threshold must be >= 2, got {repeat_threshold}")
        if span_words < 2:
            raise ValueError(f"span_words must be >= 2, got {span_words}")
        if not (0.0 <= novelty_threshold <= 1.0):
            raise ValueError("novelty_threshold must be in [0.0, 1.0]")
        if max_low_novelty_streak < 1:
            raise ValueError("max_low_novelty_streak must be >= 1")
        if window_size < 3:
            raise ValueError("window_size must be >= 3")
        if not (0.0 < similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in (0.0, 1.0]")
        if shifts_before_consolidation < 0:
            raise ValueError("shifts_before_consolidation must be >= 0")

        self.repeat_threshold = int(repeat_threshold)
        self.span_words = int(span_words)
        self.novelty_threshold = float(novelty_threshold)
        self.max_low_novelty_streak = int(max_low_novelty_streak)
        self.window_size = int(window_size)
        self.similarity_threshold = float(similarity_threshold)
        self.shifts_before_consolidation = int(shifts_before_consolidation)

        # Sliding recent history: each item stores compact normalized spans & shingles
        self._recent_records: deque[dict[str, Any]] = deque(maxlen=self.window_size)
        self.low_novelty_streak: int = 0
        self.total_assessed: int = 0
        self.loop_breaks: int = 0
        self.last_novelty_score: float = 1.0
        self._cached_sha256: str | None = None

    def _extract_spans(self, text: str, words: list[str]) -> Counter[str]:
        ngram_counts: Counter[str] = Counter()
        clause_counts: Counter[str] = Counter()
        if not words:
            return ngram_counts
        n = self.span_words
        if len(words) >= n:
            for i in range(len(words) - n + 1):
                ngram_counts[" ".join(words[i : i + n])] += 1
        else:
            ngram_counts[" ".join(words)] += 1

        # Track canonical sentence clauses (>= 3 words) independently so a single
        # clause of length == span_words is never double-counted as intra-thought repetition.
        for raw_clause in _SENTENCE_SPLIT_RE.split(text):
            c_words = _normalize_words(raw_clause)
            if len(c_words) >= 3:
                clause_counts[" ".join(c_words)] += 1

        merged: Counter[str] = Counter(ngram_counts)
        for clause, cnt in clause_counts.items():
            if cnt > merged.get(clause, 0):
                merged[clause] = cnt
        return merged

    def assess(
        self,
        content: str,
        *,
        shifts_since_consolidation: int = 0,
        has_fresh_topic: bool = True,
        record: bool = True,
    ) -> LoopAssessment:
        """Score novelty, detect `>= 3` repeated spans, and recommend remediation."""
        if not isinstance(content, str):
            raise TypeError("content must be a str")

        words = _normalize_words(content)
        span_counts = self._extract_spans(content, words)
        unique_spans = set(span_counts.keys())
        trigrams = _shingles(words, 3)
        bigrams = _shingles(words, 2)

        # 1. Cross-entry + intra-entry span repetition count
        prior_span_freq: Counter[str] = Counter()
        prior_trigrams: set[tuple[str, ...]] = set()
        max_jaccard = 0.0

        for rec in self._recent_records:
            for sp in rec["spans"]:
                prior_span_freq[sp] += 1
            prior_trigrams.update(rec["trigrams"])
            rec_bi: set[tuple[str, ...]] = rec["bigrams"]
            if bigrams and rec_bi:
                inter = len(bigrams & rec_bi)
                union = len(bigrams | rec_bi)
                if union > 0:
                    sim = float(inter) / float(union)
                    if sim > max_jaccard:
                        max_jaccard = sim

        top_span: str | None = None
        top_span_count = 0
        for sp, intra_c in span_counts.items():
            # Count distinct entries (prior + current) AND intra-thought repetition bursts
            cross_c = prior_span_freq.get(sp, 0) + 1
            eff_c = max(cross_c, intra_c)
            if eff_c > top_span_count or (eff_c == top_span_count and top_span is not None and len(sp) > len(top_span)):
                top_span = sp
                top_span_count = eff_c

        # 2. Compute deterministic novelty score in [0.0, 1.0]
        if not words:
            novelty = 0.0
        else:
            lexical_div = float(len(set(words))) / float(len(words))
            if not self._recent_records:
                unseen_ratio = 1.0
                jaccard_novelty = 1.0
            else:
                if trigrams:
                    unseen_ratio = float(len(trigrams - prior_trigrams)) / float(len(trigrams))
                else:
                    unseen_ratio = 0.0
                jaccard_novelty = max(0.0, 1.0 - max_jaccard)

            novelty = 0.45 * unseen_ratio + 0.35 * jaccard_novelty + 0.20 * lexical_div
            if top_span_count >= self.repeat_threshold:
                penalty = min(0.85, 0.25 * float(top_span_count - self.repeat_threshold + 2))
                novelty = novelty * (1.0 - penalty)
            novelty = max(0.0, min(1.0, novelty))

        is_low_novelty = (novelty < self.novelty_threshold) or (max_jaccard >= self.similarity_threshold)
        next_streak = (self.low_novelty_streak + 1) if is_low_novelty else 0

        reasons: list[str] = []
        if top_span_count >= self.repeat_threshold:
            reasons.append(f"repeated_span_count={top_span_count}>={self.repeat_threshold}")
        if next_streak >= self.max_low_novelty_streak:
            reasons.append(f"low_novelty_streak={next_streak}>={self.max_low_novelty_streak}")
        if not words:
            reasons.append("empty_thought")

        stalled = bool(
            top_span_count >= self.repeat_threshold
            or next_streak >= self.max_low_novelty_streak
        )

        if stalled:
            if (not has_fresh_topic) or (shifts_since_consolidation >= self.shifts_before_consolidation):
                action = "spin8_consolidate"
            else:
                action = "shift_topic"
            reason = "; ".join(reasons) if reasons else "stalled_monologue"
        else:
            action = "continue"
            reason = "healthy_novelty"

        if record:
            self.total_assessed += 1
            self.low_novelty_streak = next_streak
            self.last_novelty_score = novelty
            if stalled:
                self.loop_breaks += 1
            self._recent_records.append(
                {
                    "spans": set(unique_spans),
                    "trigrams": set(trigrams),
                    "bigrams": set(bigrams),
                }
            )
            self._cached_sha256 = None

        return LoopAssessment(
            novelty_score=round(novelty, 6),
            repeated_span=top_span if top_span_count >= 2 else None,
            repeated_span_count=int(top_span_count),
            near_duplicate_similarity=round(max_jaccard, 6),
            low_novelty_streak=int(next_streak),
            stalled=stalled,
            recommended_action=action,
            reason=reason,
        )

    def reset_streak(self) -> None:
        self.low_novelty_streak = 0
        self._cached_sha256 = None

    def export_state(self) -> dict[str, Any]:
        return {
            "low_novelty_streak": int(self.low_novelty_streak),
            "total_assessed": int(self.total_assessed),
            "loop_breaks": int(self.loop_breaks),
            "last_novelty_score": round(float(self.last_novelty_score), 6),
            "recent_records": [
                {
                    "spans": sorted(rec["spans"]),
                    "trigrams": [list(t) for t in sorted(rec["trigrams"])],
                    "bigrams": [list(b) for b in sorted(rec["bigrams"])],
                }
                for rec in self._recent_records
            ],
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        self.low_novelty_streak = int(state["low_novelty_streak"])
        self.total_assessed = int(state["total_assessed"])
        self.loop_breaks = int(state["loop_breaks"])
        self.last_novelty_score = float(state["last_novelty_score"])
        self._recent_records.clear()
        for rec in state["recent_records"]:
            self._recent_records.append(
                {
                    "spans": set(rec["spans"]),
                    "trigrams": {tuple(t) for t in rec["trigrams"]},
                    "bigrams": {tuple(b) for b in rec["bigrams"]},
                }
            )
        self._cached_sha256 = None

    def state_sha256(self) -> str:
        if self._cached_sha256 is None:
            self._cached_sha256 = hashlib.sha256(_canonical_json(self.export_state()).encode("utf-8")).hexdigest()
        return self._cached_sha256


# =============================================================================
# 4. Persistent Uninterrupted Internal-Dialogue Engine (`ContinuousMonologueThread`)
# =============================================================================


class ContinuousMonologueThread:
    """Single persistent, never-truncating internal-dialogue engine for 10B-context HELIX.

    Key guarantees:
      - **Never-truncating stream:** Every thought, external user/assistant anchor, topic shift,
        and `Spin(8)` sleep consolidation milestone appends to a hash-chained JSONL ledger and
        (optionally) a Wave 16C `HelixTenBillionMemoryEngine`.
      - **Instant `< 5 ms` user preemption:** `yield_for_user_event(...)` immediately signals
        cooperative preemption, checkpoints the monologue without erasing prior context, records
        the external user anchor, and returns a measured `UserPreemptionReceipt`.
      - **Anti-loop & `Spin(8)` sleep consolidation:** `MonologueLoopBreaker` detects `>= 3`
        repeated spans or stalled novelty, shifts to a fresh research topic, or runs Wave 14C
        `OnlineTestTimeE8Consolidator` / Wave 16C `sleep_consolidate()` with bit-exact `0.0`
        snapshot rollback.
      - **Clean Bridge API:** `status()` and `export_context_window(max_tokens)` return strict
        finite JSON (`allow_nan=False`) ready for `service.py` / `autonomy.py`.
    """

    def __init__(
        self,
        cfg: MonologueConfig | None = None,
        *,
        kv_engine: "HelixTenBillionMemoryEngine | None" = None,
        spin8_consolidator: "OnlineTestTimeE8Consolidator | None" = None,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self.cfg = cfg or MonologueConfig()
        self._kv_engine = kv_engine
        self._spin8_consolidator = spin8_consolidator
        self._token_counter = token_counter or estimate_tokens

        # Concurrency & preemption primitives (lock is NEVER held across external step callbacks!)
        self._lock = threading.RLock()
        self._preempt_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._stop_event = threading.Event()
        self._step_idle_event = threading.Event()
        self._step_idle_event.set()
        self._bg_thread: threading.Thread | None = None
        self._preemption_epoch: int = 0

        # Persistent stream & state
        self._state: MonologueState = MonologueState.IDLE
        self._created_at_s: float = time.time()
        self._last_activity_s: float = self._created_at_s
        self._entries: list[MonologueEntry] = []
        self._seq: int = 0
        self._cumulative_tokens: int = 0
        self._head_hash: str = GENESIS_HASH
        self._thought_count: int = 0
        self._user_anchor_count: int = 0
        self._assistant_anchor_count: int = 0
        self._topic_shift_count: int = 0
        self._session_reloads: int = 0

        # Topic management
        self._active_topic: str = self.cfg.initial_topic
        unique_topics: list[str] = []
        for t in (self.cfg.initial_topic, *self.cfg.topic_queue):
            ts = str(t).strip()
            if ts and ts not in unique_topics:
                unique_topics.append(ts)
        self._topic_queue: list[str] = unique_topics
        self._visited_topics: list[str] = [self._active_topic]

        # Preemption tracking
        self._preemption_depth: int = 0
        self._preemption_count: int = 0
        self._preemption_latencies_ms: list[float] = []
        self._preemption_stack: list[dict[str, Any]] = []
        self._state_before_preempt: MonologueState = MonologueState.IDLE

        # Anti-loop guard
        self.loop_breaker = MonologueLoopBreaker(
            repeat_threshold=self.cfg.loop_repeat_threshold,
            span_words=self.cfg.loop_span_words,
            novelty_threshold=self.cfg.loop_novelty_threshold,
            max_low_novelty_streak=self.cfg.loop_max_low_novelty_streak,
            window_size=self.cfg.loop_window_size,
            similarity_threshold=self.cfg.loop_similarity_threshold,
            shifts_before_consolidation=self.cfg.shifts_before_spin8_consolidation,
        )
        self._shifts_since_consolidation: int = 0
        self._thoughts_since_consolidation: int = 0

        # Spin(8) consolidation & rollback telemetry
        self._consolidation_count: int = 0
        self._accepted_consolidations: int = 0
        self._rejected_consolidations: int = 0
        self._rollback_count: int = 0
        self._last_consolidated_seq: int = 0
        self._last_orthogonality_error: float = 0.0
        self._last_anchor_drift: float = 0.0
        self._consolidation_summaries: list[dict[str, Any]] = []
        self._snapshots: dict[str, MonologueSnapshot] = {}
        self._snapshot_counter: int = 0

        # Pending 10B KV sync queue (kept off the < 5 ms preemption critical path!)
        self._pending_kv_sync_seqs: list[int] = []
        self._kv_entry_spans: dict[int, list[int]] = {}
        self._spin8_anchor_registered_count: int = 0

        # Durable JSONL ledger handle
        self._ledger_path: Path | None = Path(self.cfg.ledger_path) if self.cfg.ledger_path is not None else None
        self._ledger_fh: Any = None
        self._ledger_byte_offset: int = 0
        if self._ledger_path is not None:
            self._open_and_load_ledger()

    # -------------------------------------------------------------------------
    # Durable JSONL Ledger Persistence & Integrity Verification
    # -------------------------------------------------------------------------

    def _open_and_load_ledger(self) -> None:
        assert self._ledger_path is not None
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)

        if self._ledger_path.exists():
            raw = self._ledger_path.read_bytes()
            if b"\r" in raw and self.cfg.strict_ledger:
                raise CorruptedLedgerError("Ledger contains CR bytes; strict LF required")
            if raw:
                self._replay_ledger_bytes(raw)
                self._session_reloads += 1
            self._ledger_byte_offset = len(raw)
        else:
            self._ledger_byte_offset = 0

        self._ledger_fh = open(self._ledger_path, "a", encoding="utf-8", newline="\n")

    def _replay_ledger_bytes(self, raw: bytes) -> None:
        lines = raw.split(b"\n")
        if lines and lines[-1] == b"":
            lines = lines[:-1]
        elif lines and self.cfg.strict_ledger:
            raise CorruptedLedgerError("Ledger ends with an unterminated partial JSONL line")

        expected_seq = 1
        expected_prev = GENESIS_HASH
        expected_cum = 0

        for idx, raw_line in enumerate(lines, start=1):
            if not raw_line.strip():
                if self.cfg.strict_ledger:
                    raise CorruptedLedgerError(f"Blank line at ledger line {idx}")
                continue
            try:
                data = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if self.cfg.strict_ledger:
                    raise CorruptedLedgerError(f"Invalid JSON at ledger line {idx}: {exc}") from exc
                break
            entry = MonologueEntry.from_dict(data)
            if entry.seq != expected_seq:
                raise CorruptedLedgerError(
                    f"Non-monotonic seq at line {idx}: expected {expected_seq}, got {entry.seq}"
                )
            if entry.prev_hash != expected_prev:
                raise CorruptedLedgerError(
                    f"Broken hash chain at seq {entry.seq}: expected prev_hash={expected_prev}, got {entry.prev_hash}"
                )
            recomputed = entry.compute_hash()
            if entry.entry_hash != recomputed:
                raise CorruptedLedgerError(
                    f"Entry hash mismatch at seq {entry.seq}: stored={entry.entry_hash}, recomputed={recomputed}"
                )
            if entry.cumulative_tokens != expected_cum + entry.token_count:
                raise CorruptedLedgerError(
                    f"Cumulative token mismatch at seq {entry.seq}: expected {expected_cum + entry.token_count}, got {entry.cumulative_tokens}"
                )

            self._entries.append(entry)
            self._seq = entry.seq
            self._cumulative_tokens = entry.cumulative_tokens
            self._head_hash = entry.entry_hash
            self._active_topic = entry.topic
            if entry.topic not in self._visited_topics:
                self._visited_topics.append(entry.topic)
            if entry.topic not in self._topic_queue:
                self._topic_queue.append(entry.topic)

            if entry.kind == MonologueEntryKind.THOUGHT.value:
                self._thought_count += 1
                self._thoughts_since_consolidation += 1
                self.loop_breaker.assess(
                    entry.content,
                    shifts_since_consolidation=self._shifts_since_consolidation,
                    has_fresh_topic=True,
                    record=True,
                )
            elif entry.kind == MonologueEntryKind.USER_ANCHOR.value:
                self._user_anchor_count += 1
            elif entry.kind == MonologueEntryKind.ASSISTANT_ANCHOR.value:
                self._assistant_anchor_count += 1
            elif entry.kind == MonologueEntryKind.TOPIC_SHIFT.value:
                self._topic_shift_count += 1
                self._shifts_since_consolidation += 1
                self.loop_breaker.reset_streak()
            elif entry.kind == MonologueEntryKind.CONSOLIDATION.value:
                self._consolidation_count += 1
                self._accepted_consolidations += 1
                self._last_consolidated_seq = entry.seq
                self._shifts_since_consolidation = 0
                self._thoughts_since_consolidation = 0
                self._consolidation_summaries.append(
                    {
                        "seq": entry.seq,
                        "topic": entry.topic,
                        "summary": entry.content,
                        "checkpoint_id": entry.metadata.get("checkpoint_id", entry.entry_id),
                        "consolidated_tokens": int(entry.metadata.get("consolidated_tokens", 0)),
                        "timestamp_s": entry.timestamp_s,
                    }
                )
                self.loop_breaker.reset_streak()

            expected_seq += 1
            expected_prev = entry.entry_hash
            expected_cum = entry.cumulative_tokens

        if self._entries:
            self._last_activity_s = self._entries[-1].timestamp_s

    def _write_entry_to_ledger_locked(self, entry: MonologueEntry) -> None:
        if self._ledger_fh is None:
            return
        line = json.dumps(entry.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        encoded_len = len(line.encode("utf-8"))
        self._ledger_fh.write(line)
        self._ledger_fh.flush()
        if self.cfg.fsync_ledger:
            os.fsync(self._ledger_fh.fileno())
        self._ledger_byte_offset += encoded_len

    def _truncate_ledger_locked(self, target_bytes: int) -> None:
        if self._ledger_path is None:
            return
        if self._ledger_fh is not None:
            self._ledger_fh.flush()
            self._ledger_fh.close()
            self._ledger_fh = None
        with open(self._ledger_path, "r+b") as rbf:
            rbf.truncate(int(target_bytes))
            rbf.flush()
            if self.cfg.fsync_ledger:
                os.fsync(rbf.fileno())
        self._ledger_byte_offset = int(target_bytes)
        self._ledger_fh = open(self._ledger_path, "a", encoding="utf-8", newline="\n")

    def verify_ledger_integrity(self) -> dict[str, Any]:
        """Verify every entry's monotonic sequence, token accounting, and SHA-256 hash chain."""
        with self._lock:
            expected_seq = 1
            expected_prev = GENESIS_HASH
            expected_cum = 0
            for entry in self._entries:
                if entry.seq != expected_seq:
                    raise CorruptedLedgerError(f"Expected seq {expected_seq}, found {entry.seq}")
                if entry.prev_hash != expected_prev:
                    raise CorruptedLedgerError(f"Broken prev_hash at seq {entry.seq}")
                if entry.entry_hash != entry.compute_hash():
                    raise CorruptedLedgerError(f"Corrupted entry_hash at seq {entry.seq}")
                if entry.cumulative_tokens != expected_cum + entry.token_count:
                    raise CorruptedLedgerError(f"Cumulative token drift at seq {entry.seq}")
                expected_seq += 1
                expected_prev = entry.entry_hash
                expected_cum = entry.cumulative_tokens

            disk_lines = 0
            disk_bytes = 0
            if self._ledger_path is not None and self._ledger_path.exists():
                if self._ledger_fh is not None:
                    self._ledger_fh.flush()
                raw = self._ledger_path.read_bytes()
                if b"\r" in raw:
                    raise CorruptedLedgerError("CR byte detected in JSONL ledger")
                disk_bytes = len(raw)
                disk_lines = len([ln for ln in raw.split(b"\n") if ln])
                if disk_lines != len(self._entries):
                    raise CorruptedLedgerError(
                        f"Ledger line count mismatch: disk={disk_lines} vs memory={len(self._entries)}"
                    )

            return {
                "valid": True,
                "entries_verified": len(self._entries),
                "head_hash": self._head_hash,
                "cumulative_tokens": self._cumulative_tokens,
                "disk_lines": disk_lines,
                "disk_bytes": disk_bytes,
            }

    # -------------------------------------------------------------------------
    # Core Append Helpers & 10B KV Sync
    # -------------------------------------------------------------------------

    def _build_and_append_locked(
        self,
        *,
        kind: MonologueEntryKind,
        content: str,
        topic: str | None = None,
        salience: float = 0.5,
        novelty_score: float = 1.0,
        anchor_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        sync_kv_immediately: bool = True,
        kv_keys: "torch.Tensor | None" = None,
        kv_values: "torch.Tensor | None" = None,
    ) -> MonologueEntry:
        if not isinstance(content, str):
            raise TypeError("content must be a str")
        eff_topic = str(topic or self._active_topic).strip() or self._active_topic
        clean_meta = _sanitize_metadata(metadata)
        sal = max(0.0, min(1.0, _require_finite(salience, "salience")))
        nov = max(0.0, min(1.0, _require_finite(novelty_score, "novelty_score")))
        tok_count = int(self._token_counter(content))
        if tok_count < 0:
            raise ValueError(f"token_counter returned negative count: {tok_count}")

        now_wall = time.time()
        now_mono = time.monotonic()
        next_seq = self._seq + 1
        next_cum = self._cumulative_tokens + tok_count
        parent_seq = self._seq
        short_id = hashlib.sha256(f"{self.cfg.thread_id}:{next_seq}:{now_mono}".encode("utf-8")).hexdigest()[:10]
        entry = MonologueEntry(
            seq=next_seq,
            entry_id=f"m-{next_seq:08d}-{short_id}",
            thread_id=self.cfg.thread_id,
            kind=kind.value,
            content=content,
            topic=eff_topic,
            timestamp_s=now_wall,
            monotonic_s=now_mono,
            token_count=tok_count,
            cumulative_tokens=next_cum,
            salience=sal,
            novelty_score=nov,
            parent_seq=parent_seq,
            anchor_id=anchor_id,
            kv_token_span=None,
            metadata=clean_meta,
            prev_hash=self._head_hash,
            entry_hash="",
        )
        entry.entry_hash = entry.compute_hash()

        self._entries.append(entry)
        self._seq = next_seq
        self._cumulative_tokens = next_cum
        self._head_hash = entry.entry_hash
        self._last_activity_s = now_wall

        if kind == MonologueEntryKind.THOUGHT:
            self._thought_count += 1
            self._thoughts_since_consolidation += 1
        elif kind == MonologueEntryKind.USER_ANCHOR:
            self._user_anchor_count += 1
        elif kind == MonologueEntryKind.ASSISTANT_ANCHOR:
            self._assistant_anchor_count += 1
        elif kind == MonologueEntryKind.TOPIC_SHIFT:
            self._topic_shift_count += 1
            self._shifts_since_consolidation += 1

        if self._kv_engine is not None and self.cfg.kv_sync_on_append:
            if sync_kv_immediately:
                self._sync_single_entry_to_kv_locked(entry, kv_keys=kv_keys, kv_values=kv_values)
            else:
                self._pending_kv_sync_seqs.append(entry.seq)

        self._write_entry_to_ledger_locked(entry)
        return entry

    def _sync_single_entry_to_kv_locked(
        self,
        entry: MonologueEntry,
        *,
        kv_keys: "torch.Tensor | None" = None,
        kv_values: "torch.Tensor | None" = None,
    ) -> list[int] | None:
        if self._kv_engine is None:
            return None
        if entry.seq in self._kv_entry_spans:
            return self._kv_entry_spans[entry.seq]

        if kv_keys is not None and kv_values is not None:
            k_t, v_t = kv_keys, kv_values
        else:
            t_len = max(1, min(self.cfg.max_kv_tokens_per_entry, max(1, entry.token_count)))
            k_t, v_t = _encode_entry_to_kv_tensors(
                entry.content,
                entry.topic,
                entry.kind,
                num_kv_heads=self._kv_engine.cfg.num_kv_heads,
                head_dim=self._kv_engine.cfg.head_dim,
                n_tokens=t_len,
                device=self._kv_engine.device,
            )
        start_tok = int(self._kv_engine.total_tokens)
        self._kv_engine.append_tokens(k_t, v_t, session_id=self.cfg.thread_id)
        end_tok = int(self._kv_engine.total_tokens)
        span = [start_tok, end_tok]
        entry.kv_token_span = span
        self._kv_entry_spans[entry.seq] = span
        return span

    def flush_kv_sync(self) -> int:
        """Sync any entries queued during `< 5 ms` preemption into the attached 10B KV engine."""
        with self._lock:
            if self._kv_engine is None or not self._pending_kv_sync_seqs:
                return 0
            synced = 0
            pending = list(self._pending_kv_sync_seqs)
            self._pending_kv_sync_seqs.clear()
            for seq in pending:
                if 1 <= seq <= len(self._entries):
                    self._sync_single_entry_to_kv_locked(self._entries[seq - 1])
                    synced += 1
            return synced

    # -------------------------------------------------------------------------
    # Topic Management & Autonomous Thinking Steps
    # -------------------------------------------------------------------------

    def add_research_topics(self, topics: Sequence[str]) -> list[str]:
        """Enqueue fresh research topics for the anti-loop guard and autonomous exploration."""
        with self._lock:
            added: list[str] = []
            for topic in topics:
                ts = str(topic).strip()
                if ts and ts not in self._topic_queue:
                    self._topic_queue.append(ts)
                    added.append(ts)
            return added

    def _select_fresh_topic_locked(self) -> str | None:
        # Prefer topics never visited yet, then least-recently-visited other than active_topic
        for candidate in self._topic_queue:
            if candidate != self._active_topic and candidate not in self._visited_topics:
                return candidate
        for candidate in self._visited_topics:
            if candidate != self._active_topic and candidate in self._topic_queue:
                return candidate
        return None

    def shift_topic(
        self,
        new_topic: str | None = None,
        *,
        reason: str = "manual_shift",
        metadata: dict[str, Any] | None = None,
    ) -> MonologueEntry:
        """Shift the monologue focus cleanly without resetting prior reasoning."""
        with self._lock:
            if new_topic is not None:
                target = str(new_topic).strip()
                if not target:
                    raise ValueError("new_topic must be non-empty")
                if target not in self._topic_queue:
                    self._topic_queue.append(target)
            else:
                picked = self._select_fresh_topic_locked()
                if picked is None:
                    # Synthesize a fresh orthogonal sub-topic angle so exploration never stalls
                    target = f"{self._active_topic}_angle_{self._topic_shift_count + 1}"
                    self._topic_queue.append(target)
                else:
                    target = picked

            prev_topic = self._active_topic
            self._active_topic = target
            if target in self._visited_topics:
                self._visited_topics.remove(target)
            self._visited_topics.append(target)
            self.loop_breaker.reset_streak()

            meta = _sanitize_metadata(metadata)
            meta.update({"previous_topic": prev_topic, "new_topic": target, "reason": str(reason)})
            return self._build_and_append_locked(
                kind=MonologueEntryKind.TOPIC_SHIFT,
                content=f"[Topic shift: {prev_topic} -> {target} | reason={reason}]",
                topic=target,
                salience=0.80,
                novelty_score=1.0,
                metadata=meta,
            )

    def append_thought(
        self,
        content: str,
        *,
        topic: str | None = None,
        salience: float | None = None,
        metadata: dict[str, Any] | None = None,
        kv_keys: "torch.Tensor | None" = None,
        kv_values: "torch.Tensor | None" = None,
        auto_remediate: bool | None = None,
    ) -> StepOutcome:
        """Append an autonomous internal thought, run `MonologueLoopBreaker`, and remediate if stalled."""
        if not isinstance(content, str):
            raise TypeError("content must be a str")

        with self._lock:
            if self._state == MonologueState.PREEMPTED or self._preempt_event.is_set():
                return StepOutcome(executed=False, preempted=True, entry=None, loop_assessment=None)
            if self._state == MonologueState.STOPPED:
                raise RuntimeError("Cannot append_thought on a stopped ContinuousMonologueThread")

            eff_topic = str(topic or self._active_topic).strip() or self._active_topic
            self._active_topic = eff_topic
            if eff_topic not in self._visited_topics:
                self._visited_topics.append(eff_topic)

            has_fresh = any(
                c != self._active_topic and c not in self._visited_topics for c in self._topic_queue
            )
            assessment = self.loop_breaker.assess(
                content,
                shifts_since_consolidation=self._shifts_since_consolidation,
                has_fresh_topic=has_fresh,
                record=True,
            )
            eff_salience = (
                float(salience)
                if salience is not None
                else max(0.25, min(0.95, 0.40 + 0.55 * assessment.novelty_score))
            )
            meta = _sanitize_metadata(metadata)
            meta["loop_stalled"] = assessment.stalled
            meta["repeated_span_count"] = assessment.repeated_span_count

            entry = self._build_and_append_locked(
                kind=MonologueEntryKind.THOUGHT,
                content=content,
                topic=eff_topic,
                salience=eff_salience,
                novelty_score=assessment.novelty_score,
                metadata=meta,
                sync_kv_immediately=True,
                kv_keys=kv_keys,
                kv_values=kv_values,
            )

            do_remediate = self.cfg.auto_remediate_loops if auto_remediate is None else bool(auto_remediate)
            remediation_action: str | None = None
            shifted_to: str | None = None
            consolidation: Spin8ConsolidationCheckpoint | None = None

            if do_remediate and assessment.stalled:
                remediation_action = assessment.recommended_action
                if assessment.recommended_action == "shift_topic":
                    shift_entry = self.shift_topic(
                        reason=f"loop_breaker:{assessment.reason}",
                        metadata={
                            "repeated_span": assessment.repeated_span,
                            "repeated_span_count": assessment.repeated_span_count,
                            "novelty_score": assessment.novelty_score,
                        },
                    )
                    shifted_to = shift_entry.topic
                elif assessment.recommended_action == "spin8_consolidate":
                    consolidation = self.consolidate_to_spin8(
                        reason=f"loop_breaker:{assessment.reason}",
                        shift_topic_after=True,
                    )
                    shifted_to = self._active_topic
            elif (
                self.cfg.auto_consolidate_every_n_thoughts > 0
                and self._thoughts_since_consolidation >= self.cfg.auto_consolidate_every_n_thoughts
            ):
                remediation_action = "periodic_spin8_consolidate"
                consolidation = self.consolidate_to_spin8(
                    reason="periodic_cadence",
                    shift_topic_after=False,
                )

            return StepOutcome(
                executed=True,
                preempted=False,
                entry=entry,
                loop_assessment=assessment,
                remediation_action=remediation_action,
                shifted_to_topic=shifted_to,
                consolidation=consolidation,
            )

    def step_once(
        self,
        step_fn: Callable[["ContinuousMonologueThread", PreemptionToken], str | dict[str, Any] | None],
    ) -> StepOutcome:
        """Execute one cooperative autonomous thought step; yields instantly on user preemption."""
        with self._lock:
            if self._preempt_event.is_set() or self._state == MonologueState.PREEMPTED:
                return StepOutcome(executed=False, preempted=True, entry=None, loop_assessment=None)
            if self._state == MonologueState.STOPPED:
                return StepOutcome(executed=False, preempted=False, entry=None, loop_assessment=None)
            epoch = self._preemption_epoch
            token = PreemptionToken(
                self._preempt_event,
                self._stop_event,
                epoch,
                lambda: self._preemption_epoch,
            )
            self._step_idle_event.clear()

        try:
            result = step_fn(self, token)
        except _StepPreempted:
            return StepOutcome(executed=False, preempted=True, entry=None, loop_assessment=None)
        finally:
            self._step_idle_event.set()

        if result is None:
            return StepOutcome(executed=False, preempted=token.is_preempted(), entry=None, loop_assessment=None)

        # Atomic epoch guard: if user preempted while step_fn ran, discard stale output cleanly!
        with self._lock:
            if token.is_preempted() or self._preemption_epoch != epoch or self._state == MonologueState.PREEMPTED:
                return StepOutcome(executed=False, preempted=True, entry=None, loop_assessment=None)

            if isinstance(result, str):
                return self.append_thought(result)
            if isinstance(result, dict):
                return self.append_thought(
                    str(result.get("content", "")),
                    topic=result.get("topic"),
                    salience=result.get("salience"),
                    metadata=result.get("metadata"),
                    kv_keys=result.get("kv_keys"),
                    kv_values=result.get("kv_values"),
                )
            raise TypeError(f"step_fn must return str, dict, or None, got {type(result).__name__}")

    def start_continuous(
        self,
        step_fn: Callable[["ContinuousMonologueThread", PreemptionToken], str | dict[str, Any] | None],
        *,
        step_interval_ms: float | None = None,
        max_steps: int | None = None,
    ) -> None:
        """Launch the uninterrupted background thinking loop (pauses cleanly on user preemption)."""
        interval_s = max(0.0, float(self.cfg.step_interval_ms if step_interval_ms is None else step_interval_ms) / 1000.0)
        with self._lock:
            if self._bg_thread is not None and self._bg_thread.is_alive():
                raise RuntimeError("Continuous background monologue loop is already running")
            self._stop_event.clear()
            if self._preemption_depth == 0:
                self._state = MonologueState.THINKING

            def _runner() -> None:
                executed_steps = 0
                while not self._stop_event.is_set():
                    if self._preempt_event.is_set():
                        # Sleep on kernel Event until resume_after_user_event() or stop
                        self._resume_event.wait(timeout=0.05)
                        continue
                    outcome = self.step_once(step_fn)
                    if outcome.executed:
                        executed_steps += 1
                        if max_steps is not None and executed_steps >= int(max_steps):
                            break
                    if interval_s > 0.0 and not self._stop_event.is_set():
                        # Event.wait wakes in microseconds when user preempts!
                        if self._preempt_event.wait(timeout=interval_s):
                            continue
                with self._lock:
                    if self._state == MonologueState.THINKING:
                        self._state = MonologueState.IDLE

            self._bg_thread = threading.Thread(
                target=_runner,
                name=f"monologue-{self.cfg.thread_id[:20]}",
                daemon=True,
            )
            self._bg_thread.start()

    def stop_continuous(self, *, timeout_s: float = 2.0) -> None:
        """Stop any running background thinking loop cleanly without clearing history."""
        self._stop_event.set()
        self._resume_event.set()
        bg = self._bg_thread
        if bg is not None and bg.is_alive():
            bg.join(timeout=max(0.05, float(timeout_s)))
        with self._lock:
            self._bg_thread = None
            if self._state == MonologueState.THINKING:
                self._state = MonologueState.IDLE

    # -------------------------------------------------------------------------
    # Instant User-Priority Preemption (`< 5 ms` Verified) & Smooth Resumption
    # -------------------------------------------------------------------------

    def yield_for_user_event(
        self,
        user_message: str,
        *,
        event_kind: str = "user_message",
        event_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> UserPreemptionReceipt:
        """Instantly preempt internal thinking (`< 5 ms`), checkpoint, and anchor the user event.

        Never resets or wipes prior monologue reasoning; the user event is recorded as an
        immutable external `USER_ANCHOR` chained directly onto the active thought thread.
        """
        t0 = time.perf_counter()
        if not isinstance(user_message, str):
            raise TypeError("user_message must be a str")
        clean_kind = str(event_kind).strip() or "user_message"
        anchor_id = str(event_id).strip() if event_id else f"usr-{uuid.uuid4().hex[:12]}"

        # Step 1: Lock-free microsecond preemption signal so any active thought loop yields NOW.
        self._preempt_event.set()
        self._resume_event.clear()

        # Step 2: If an in-flight background step is active, yield cooperatively within a
        # strict high-resolution sub-budget (avoiding Windows 15.6 ms timer-tick oversleep!).
        active_step_interrupted = not self._step_idle_event.is_set()
        if active_step_interrupted and self.cfg.preempt_wait_step_ms > 0.0:
            wait_cap_s = min(self.cfg.preempt_wait_step_ms, max(0.25, self.cfg.preempt_budget_ms * 0.35)) / 1000.0
            deadline = time.perf_counter() + wait_cap_s
            while not self._step_idle_event.is_set() and time.perf_counter() < deadline:
                time.sleep(0.0)

        # Step 3: Acquire state lock, bump epoch, checkpoint, and anchor user event durably.
        with self._lock:
            if self._state == MonologueState.STOPPED:
                raise RuntimeError("Cannot preempt a stopped ContinuousMonologueThread")

            prev_state = self._state
            if self._preemption_depth == 0:
                self._state_before_preempt = prev_state
            self._preemption_epoch += 1
            self._preemption_depth += 1
            self._preemption_count += 1
            self._state = MonologueState.PREEMPTED

            checkpoint_seq = self._seq
            prior_entries_preserved = len(self._entries)
            meta = _sanitize_metadata(metadata)
            meta["event_kind"] = clean_kind
            meta["checkpoint_seq"] = checkpoint_seq
            meta["preempted_from_state"] = prev_state.value
            meta["nested_depth"] = self._preemption_depth

            # Defer heavy 10B KV tensor compression off the < 5 ms user-priority critical path;
            # the anchor is IMMEDIATELY persisted in memory + durable JSONL ledger!
            anchor_entry = self._build_and_append_locked(
                kind=MonologueEntryKind.USER_ANCHOR,
                content=user_message,
                topic=self._active_topic,
                salience=1.0,
                novelty_score=1.0,
                anchor_id=anchor_id,
                metadata=meta,
                sync_kv_immediately=False,
            )

            self._preemption_stack.append(
                {
                    "event_id": anchor_id,
                    "event_kind": clean_kind,
                    "checkpoint_seq": checkpoint_seq,
                    "anchor_seq": anchor_entry.seq,
                    "started_perf_s": t0,
                }
            )
            state_hash = self._compute_monologue_state_sha256_locked()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._preemption_latencies_ms.append(latency_ms)

            return UserPreemptionReceipt(
                event_id=anchor_id,
                thread_id=self.cfg.thread_id,
                event_kind=clean_kind,
                preempted_from_state=prev_state.value,
                new_state=self._state.value,
                checkpoint_seq=checkpoint_seq,
                anchor_seq=anchor_entry.seq,
                active_topic=self._active_topic,
                prior_entries_preserved=prior_entries_preserved,
                total_tokens_archived=self._cumulative_tokens,
                preempt_latency_ms=round(latency_ms, 4),
                within_budget_5ms=bool(latency_ms < self.cfg.preempt_budget_ms),
                active_step_interrupted=active_step_interrupted,
                nested_preemption_depth=self._preemption_depth,
                state_sha256=state_hash,
            )

    def resume_after_user_event(
        self,
        event_id: str | None = None,
        *,
        assistant_response: str | None = None,
        next_topic: str | None = None,
        metadata: dict[str, Any] | None = None,
        sync_pending_kv: bool = True,
    ) -> ResumeReceipt:
        """Resume autonomous monologue seamlessly after a user interaction completes."""
        with self._lock:
            if self._preemption_depth <= 0 or self._state != MonologueState.PREEMPTED:
                raise RuntimeError("ContinuousMonologueThread is not currently preempted")

            popped: dict[str, Any] | None = None
            if event_id is not None:
                for idx in range(len(self._preemption_stack) - 1, -1, -1):
                    if self._preemption_stack[idx]["event_id"] == event_id:
                        popped = self._preemption_stack.pop(idx)
                        break
                if popped is None:
                    raise KeyError(f"Unknown active preemption event_id: {event_id!r}")
            else:
                popped = self._preemption_stack.pop()

            eff_event_id = str(popped["event_id"])
            duration_ms = (time.perf_counter() - float(popped["started_perf_s"])) * 1000.0
            assistant_seq: int | None = None

            if assistant_response is not None:
                if not isinstance(assistant_response, str):
                    raise TypeError("assistant_response must be a str or None")
                a_meta = _sanitize_metadata(metadata)
                a_meta["paired_user_event_id"] = eff_event_id
                a_entry = self._build_and_append_locked(
                    kind=MonologueEntryKind.ASSISTANT_ANCHOR,
                    content=assistant_response,
                    topic=self._active_topic,
                    salience=0.95,
                    novelty_score=1.0,
                    anchor_id=eff_event_id,
                    metadata=a_meta,
                    sync_kv_immediately=False,
                )
                assistant_seq = a_entry.seq

            if next_topic is not None and str(next_topic).strip() and str(next_topic).strip() != self._active_topic:
                self.shift_topic(str(next_topic).strip(), reason=f"user_event:{eff_event_id}")

            self._preemption_depth = max(0, self._preemption_depth - 1)
            kv_synced = 0
            if self._preemption_depth == 0:
                if sync_pending_kv and self._kv_engine is not None and self._pending_kv_sync_seqs:
                    kv_synced = self.flush_kv_sync()
                bg_alive = self._bg_thread is not None and self._bg_thread.is_alive()
                if bg_alive:
                    self._state = MonologueState.THINKING
                elif self._state_before_preempt in (MonologueState.PAUSED, MonologueState.IDLE):
                    self._state = self._state_before_preempt
                else:
                    self._state = MonologueState.IDLE
                self._preempt_event.clear()
                self._resume_event.set()

            return ResumeReceipt(
                event_id=eff_event_id,
                thread_id=self.cfg.thread_id,
                resumed_to_state=self._state.value,
                resume_seq=self._seq,
                assistant_anchor_seq=assistant_seq,
                remaining_preemption_depth=self._preemption_depth,
                preemption_duration_ms=round(duration_ms, 4),
                active_topic=self._active_topic,
                total_entries=len(self._entries),
                total_tokens_archived=self._cumulative_tokens,
                context_preserved=True,
                kv_synced_entries=kv_synced,
                state_sha256=self.state_sha256(),
            )

    # -------------------------------------------------------------------------
    # Wave 14C `Spin(8)` Sleep Consolidation & Bit-Exact `0.0` Snapshot Rollback
    # -------------------------------------------------------------------------

    def _get_or_create_spin8_consolidator_locked(self) -> "OnlineTestTimeE8Consolidator":
        if self._spin8_consolidator is None:
            from .online_test_time_e8_consolidator import (
                ConsolidationConfig,
                OnlineTestTimeE8Consolidator,
            )

            cfg = ConsolidationConfig(
                d_model=self.cfg.spin8_d_model,
                consolidation_threshold=self.cfg.spin8_consolidation_threshold,
            )
            self._spin8_consolidator = OnlineTestTimeE8Consolidator(cfg, device="cpu")
        return self._spin8_consolidator

    def _register_user_anchors_in_spin8_locked(self, consolidator: "OnlineTestTimeE8Consolidator") -> None:
        user_entries = [e for e in self._entries if e.kind == MonologueEntryKind.USER_ANCHOR.value]
        if not user_entries or len(user_entries) == self._spin8_anchor_registered_count:
            return
        torch = _torch()
        d = consolidator.cfg.d_model
        # Protect up to `d // 4` most recent user anchors so `span(Q_anc)` covers 100% of
        # every registered anchor (zero nullspace leakage -> anchor_drift < 1e-5) while
        # preserving >= 75% orthogonal nullspace capacity for autonomous Spin(8) learning.
        max_anchors = max(1, d // 4)
        selected_entries = user_entries[-max_anchors:]
        anchor_vecs = [
            _encode_text_to_feature_vector(
                f"anchor:{e.anchor_id}:{e.content}", d, salt="user_anchor", device=consolidator.device
            )
            for e in selected_entries
        ]
        ak = torch.stack(anchor_vecs, dim=0)
        consolidator.register_anchors(ak, energy_keep=1.0, max_rank=max_anchors)
        self._spin8_anchor_registered_count = len(user_entries)

    def _compute_monologue_state_sha256_locked(self) -> str:
        payload = {
            "thread_id": self.cfg.thread_id,
            "seq": int(self._seq),
            "entry_count": len(self._entries),
            "cumulative_tokens": int(self._cumulative_tokens),
            "thought_count": int(self._thought_count),
            "user_anchor_count": int(self._user_anchor_count),
            "assistant_anchor_count": int(self._assistant_anchor_count),
            "topic_shift_count": int(self._topic_shift_count),
            "active_topic": self._active_topic,
            "topic_queue": list(self._topic_queue),
            "visited_topics": list(self._visited_topics),
            "shifts_since_consolidation": int(self._shifts_since_consolidation),
            "thoughts_since_consolidation": int(self._thoughts_since_consolidation),
            "last_consolidated_seq": int(self._last_consolidated_seq),
            "head_hash": self._head_hash,
            "ledger_byte_offset": int(self._ledger_byte_offset),
            "loop_breaker_sha": self.loop_breaker.state_sha256(),
            "consolidation_summary_count": len(self._consolidation_summaries),
            "last_consolidation_seq": (
                int(self._consolidation_summaries[-1]["seq"]) if self._consolidation_summaries else 0
            ),
            "pending_kv_sync_count": len(self._pending_kv_sync_seqs),
            "pending_kv_sync_tail": (int(self._pending_kv_sync_seqs[-1]) if self._pending_kv_sync_seqs else 0),
        }
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()

    def state_sha256(self) -> str:
        """Composite bit-exact SHA-256 fingerprint across monologue, `Spin(8)`, and 10B KV state."""
        with self._lock:
            mono_sha = self._compute_monologue_state_sha256_locked()
            spin8_sha = self._spin8_consolidator.state_sha256() if self._spin8_consolidator is not None else "uninit"
            kv_sha = self._kv_engine.state_sha256() if self._kv_engine is not None else "detached"
            h = hashlib.sha256()
            h.update(f"mono={mono_sha};spin8={spin8_sha};kv={kv_sha}".encode("ascii"))
            return h.hexdigest()

    def create_snapshot(self, snapshot_id: str | None = None) -> MonologueSnapshot:
        """Capture an immutable bit-exact snapshot of the monologue thread and all `Spin(8)` adapters."""
        with self._lock:
            self._snapshot_counter += 1
            sid = str(snapshot_id).strip() if snapshot_id else f"snap-{self._snapshot_counter:06d}"
            if not sid:
                raise ValueError("snapshot_id must be non-empty")

            spin8_init = self._spin8_consolidator is not None
            spin8_sid: str | None = None
            spin8_sha = "uninit"
            spin8_tensors: dict[str, Any] = {}
            if self._spin8_consolidator is not None:
                spin8_sid = f"{sid}:spin8"
                self._spin8_consolidator.snapshot(spin8_sid)
                spin8_sha = self._spin8_consolidator.state_sha256()
                spin8_tensors = {
                    "skew_tri": self._spin8_consolidator.skew_tri.detach().clone(),
                    "m_assoc": self._spin8_consolidator.m_assoc.detach().clone(),
                    "p_inv": self._spin8_consolidator.p_inv.detach().clone(),
                    "q_blocks": self._spin8_consolidator.q_blocks.detach().clone(),
                    "anchor_basis": self._spin8_consolidator.anchor_basis.detach().clone(),
                }

            kv_sid: str | None = None
            kv_sha = "detached"
            if self._kv_engine is not None:
                kv_sid = f"{sid}:kv10b"
                self._kv_engine.snapshot(kv_sid)
                kv_sha = self._kv_engine.state_sha256()

            mono_sha = self._compute_monologue_state_sha256_locked()
            comp_sha = hashlib.sha256(f"mono={mono_sha};spin8={spin8_sha};kv={kv_sha}".encode("ascii")).hexdigest()

            snap = MonologueSnapshot(
                snapshot_id=sid,
                thread_id=self.cfg.thread_id,
                created_at_s=time.time(),
                seq=int(self._seq),
                entry_count=len(self._entries),
                cumulative_tokens=int(self._cumulative_tokens),
                thought_count=int(self._thought_count),
                user_anchor_count=int(self._user_anchor_count),
                assistant_anchor_count=int(self._assistant_anchor_count),
                topic_shift_count=int(self._topic_shift_count),
                loop_break_count=int(self.loop_breaker.loop_breaks),
                active_topic=self._active_topic,
                topic_queue=tuple(self._topic_queue),
                visited_topics=tuple(self._visited_topics),
                shifts_since_consolidation=int(self._shifts_since_consolidation),
                thoughts_since_consolidation=int(self._thoughts_since_consolidation),
                last_consolidated_seq=int(self._last_consolidated_seq),
                head_hash=self._head_hash,
                ledger_byte_offset=int(self._ledger_byte_offset),
                loop_breaker_state=self.loop_breaker.export_state(),
                consolidation_summaries=[dict(s) for s in self._consolidation_summaries],
                pending_kv_sync_seqs=list(self._pending_kv_sync_seqs),
                spin8_initialized=spin8_init,
                spin8_anchor_registered_count=int(self._spin8_anchor_registered_count),
                spin8_snapshot_id=spin8_sid,
                spin8_state_sha256=spin8_sha,
                spin8_tensor_backup=spin8_tensors,
                kv_engine_snapshot_id=kv_sid,
                kv_engine_state_sha256=kv_sha,
                monologue_state_sha256=mono_sha,
                state_sha256=comp_sha,
            )
            self._snapshots[sid] = snap
            return snap

    def rollback_to_snapshot(
        self,
        snapshot: MonologueSnapshot | str,
        *,
        restore_evicted_kv: bool = True,
    ) -> RollbackReceipt:
        """Atomically roll back monologue stream, ledger, and `Spin(8)` adapters with `0.0` bit drift."""
        with self._lock:
            snap = self._snapshots[snapshot] if isinstance(snapshot, str) else snapshot
            sha_before = self.state_sha256()
            entries_before = len(self._entries)

            # 1. Restore exact monologue stream & durable ledger byte boundary
            self._entries = self._entries[: snap.entry_count]
            self._seq = int(snap.seq)
            self._cumulative_tokens = int(snap.cumulative_tokens)
            self._thought_count = int(snap.thought_count)
            self._user_anchor_count = int(snap.user_anchor_count)
            self._assistant_anchor_count = int(snap.assistant_anchor_count)
            self._topic_shift_count = int(snap.topic_shift_count)
            self._active_topic = snap.active_topic
            self._topic_queue = list(snap.topic_queue)
            self._visited_topics = list(snap.visited_topics)
            self._shifts_since_consolidation = int(snap.shifts_since_consolidation)
            self._thoughts_since_consolidation = int(snap.thoughts_since_consolidation)
            self._last_consolidated_seq = int(snap.last_consolidated_seq)
            self._head_hash = snap.head_hash
            self._consolidation_summaries = [dict(s) for s in snap.consolidation_summaries]
            self._pending_kv_sync_seqs = list(snap.pending_kv_sync_seqs)
            self._kv_entry_spans = {s: v for s, v in self._kv_entry_spans.items() if s <= snap.seq}
            self.loop_breaker.restore_state(snap.loop_breaker_state)
            self._truncate_ledger_locked(snap.ledger_byte_offset)

            # 2. Restore exact Wave 14C `Spin(8)` consolidator weights (0.0 max_abs_diff!)
            max_abs_diff = 0.0
            spin8_bit_exact = True
            self._spin8_anchor_registered_count = int(snap.spin8_anchor_registered_count)
            if snap.spin8_initialized and snap.spin8_snapshot_id is not None:
                assert self._spin8_consolidator is not None
                rb_spin8 = self._spin8_consolidator.rollback(
                    snapshot=snap.spin8_snapshot_id,
                    restore_evicted_kv=restore_evicted_kv,
                )
                spin8_bit_exact = bool(
                    rb_spin8.get("bit_exact", False)
                    and self._spin8_consolidator.state_sha256() == snap.spin8_state_sha256
                )
                for key, orig_tensor in snap.spin8_tensor_backup.items():
                    cur_tensor = getattr(self._spin8_consolidator, key)
                    if tuple(cur_tensor.shape) != tuple(orig_tensor.shape):
                        spin8_bit_exact = False
                        max_abs_diff = float("inf")
                    elif orig_tensor.numel() > 0:
                        diff = float((cur_tensor.detach() - orig_tensor.detach()).abs().max().item())
                        if diff > max_abs_diff:
                            max_abs_diff = diff
            elif not snap.spin8_initialized and self._spin8_consolidator is not None:
                self._spin8_consolidator = None
                self._spin8_anchor_registered_count = 0

            # 3. Restore attached Wave 16C `HelixTenBillionMemoryEngine` consolidation state
            kv_bit_exact = True
            if self._kv_engine is not None and snap.kv_engine_snapshot_id is not None:
                rb_kv = self._kv_engine.rollback(
                    snapshot=snap.kv_engine_snapshot_id,
                    restore_evicted_kv=restore_evicted_kv,
                )
                kv_bit_exact = bool(
                    rb_kv.get("bit_exact", False)
                    and self._kv_engine.state_sha256() == snap.kv_engine_state_sha256
                )

            self._rollback_count += 1
            sha_after = self.state_sha256()
            bit_exact = bool(
                sha_after == snap.state_sha256
                and max_abs_diff == 0.0
                and spin8_bit_exact
                and kv_bit_exact
            )

            return RollbackReceipt(
                snapshot_id=snap.snapshot_id,
                bit_exact=bit_exact,
                max_abs_diff=max_abs_diff,
                state_sha256_before=sha_before,
                state_sha256_after=sha_after,
                expected_sha256=snap.state_sha256,
                restored_seq=self._seq,
                entries_reverted=max(0, entries_before - len(self._entries)),
                ledger_bytes_restored=int(self._ledger_byte_offset),
                spin8_bit_exact=spin8_bit_exact,
                kv_engine_bit_exact=kv_bit_exact,
            )

    def consolidate_to_spin8(
        self,
        *,
        reason: str = "explicit_sleep_consolidation",
        session_id: str | None = None,
        shift_topic_after: bool = False,
        external_grad: "torch.Tensor | None" = None,
        custom_kv_override: tuple["torch.Tensor", "torch.Tensor"] | None = None,
    ) -> Spin8ConsolidationCheckpoint:
        """Fold recent salient monologue episodes into reversible `Spin(8)` Cayley-rotor adapters.

        Fail-closed: captures an immutable pre-consolidation snapshot BEFORE any mutation;
        if Wave 14C/16C validation rejects (NaN/Inf, gradient explosion, anchor collision, or
        orthogonality failure), atomically rolls back with exact `0.0` bit drift.
        """
        t0 = time.perf_counter()
        with self._lock:
            prev_state = self._state
            if prev_state == MonologueState.STOPPED:
                raise RuntimeError("Cannot consolidate a stopped ContinuousMonologueThread")

            eff_session = str(session_id or f"{self.cfg.thread_id}:sleep:{self._consolidation_count + 1}")
            ckpt_id = f"spin8-ckpt-{self._consolidation_count + 1:06d}"

            # Ensure consolidator exists before snapshotting when torch mode is enabled so
            # rollback verifies exact 0.0 tensor diff on the live Spin(8) tensors.
            if self.cfg.enable_spin8_torch and self._spin8_consolidator is None:
                self._get_or_create_spin8_consolidator_locked()

            pre_snap = self.create_snapshot(f"pre_{ckpt_id}")
            sha_before = pre_snap.state_sha256

            # Collect unconsolidated thoughts since last consolidation checkpoint
            candidate_entries = [
                e
                for e in self._entries
                if e.seq > self._last_consolidated_seq
                and e.kind in (MonologueEntryKind.THOUGHT.value, MonologueEntryKind.TOPIC_SHIFT.value)
            ]
            if not candidate_entries:
                self._rejected_consolidations += 1
                return Spin8ConsolidationCheckpoint(
                    accepted=False,
                    rolled_back=True,
                    checkpoint_id=ckpt_id,
                    pre_snapshot_id=pre_snap.snapshot_id,
                    session_id=eff_session,
                    reason=str(reason),
                    backend="none",
                    consolidated_entry_seqs=[],
                    consolidated_tokens=0,
                    summary_entry_seq=None,
                    orthogonality_error=0.0,
                    spectral_norm_error=0.0,
                    anchor_drift=0.0,
                    orthogonal_retention=1.0,
                    evicted_bytes=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    state_sha256_before=sha_before,
                    state_sha256_after=self.state_sha256(),
                    rejection_reasons=["no_unconsolidated_entries"],
                )

            self._state = MonologueState.CONSOLIDATING
            entry_seqs = [e.seq for e in candidate_entries]
            cons_tokens = sum(e.token_count for e in candidate_entries)

            try:
                backend_name = "pure_python_spin8_shadow"
                orth_err = 0.0
                spec_err = 0.0
                anchor_drift = 0.0
                orth_retention = 1.0
                evicted_bytes = 0
                rejected_reasons: list[str] = []

                if self.cfg.enable_spin8_torch:
                    torch = _torch()
                    # Path A: Attached Wave 16C `HelixTenBillionMemoryEngine` with sealed cold pages
                    kv_eligible_pages: list[int] = []
                    if self._kv_engine is not None and custom_kv_override is None:
                        self.flush_kv_sync()
                        # Promote un-evicted sealed cold pages via focused salience access
                        all_pages = sorted(self._kv_engine.nvme_wavelet.directory.keys())
                        unevicted = [p for p in all_pages if p not in self._kv_engine._evicted_page_ids]
                        if unevicted:
                            blk_sz = self._kv_engine.cfg.l2_block_size
                            sharp = torch.full((blk_sz,), 0.002, dtype=torch.float32, device=self._kv_engine.device)
                            sharp[0] = 0.92
                            for pid in unevicted[:4]:
                                for _ in range(max(4, self._kv_engine.cfg.target_accesses_for_saturation)):
                                    self._kv_engine.record_cold_page_access(pid, sharp)
                            kv_eligible_pages = self._kv_engine.eligible_cold_pages()

                    if self._kv_engine is not None and kv_eligible_pages and custom_kv_override is None:
                        backend_name = "helix_10b_engine"
                        rep = self._kv_engine.sleep_consolidate(
                            kv_eligible_pages,
                            session_id=eff_session,
                            external_grad=external_grad,
                            evict_on_commit=True,
                            keep_rollback_kv=True,
                        )
                        if not rep.accepted:
                            rejected_reasons.extend(rep.rejection_reasons)
                        else:
                            orth_err = float(rep.max_orthogonality_error)
                            spec_err = float(rep.max_spectral_norm_error)
                            anchor_drift = float(rep.max_anchor_drift)
                            orth_retention = float(rep.min_orthogonal_retention)
                            evicted_bytes = int(rep.evicted_bytes)
                    else:
                        # Path B: Real Wave 14C `OnlineTestTimeE8Consolidator` on episode K/V encodings
                        backend_name = "online_spin8_consolidator"
                        cons = self._get_or_create_spin8_consolidator_locked()
                        self._register_user_anchors_in_spin8_locked(cons)
                        d = cons.cfg.d_model
                        if custom_kv_override is not None:
                            k_ep, v_ep = custom_kv_override
                        else:
                            k_rows = [
                                _encode_text_to_feature_vector(
                                    f"{e.topic}:{e.content}", d, salt=f"ep_k:{e.seq}", device=cons.device
                                )
                                for e in candidate_entries[-16:]
                            ]
                            v_rows = [
                                _encode_text_to_feature_vector(
                                    f"val:{e.topic}:{e.content}", d, salt=f"ep_v:{e.seq}", device=cons.device
                                )
                                for e in candidate_entries[-16:]
                            ]
                            k_ep = torch.stack(k_rows, dim=0)
                            v_ep = torch.stack(v_rows, dim=0)

                        blk_id = f"{ckpt_id}:seq{entry_seqs[0]}-{entry_seqs[-1]}"
                        cons.ingest_kv_block(
                            blk_id,
                            k_ep,
                            v_ep,
                            session_id=eff_session,
                            fact_ids=[e.entry_id for e in candidate_entries[-int(k_ep.shape[0]) :]],
                        )
                        n_rows = int(k_ep.shape[0])
                        sharp = torch.full((n_rows,), 0.01, dtype=torch.float32, device=cons.device)
                        sharp[0] = 0.95
                        for _ in range(max(4, cons.cfg.target_accesses_for_saturation)):
                            cons.record_kv_access(blk_id, sharp)

                        res = cons.consolidate_blocks(
                            [blk_id],
                            session_id=eff_session,
                            external_grad=external_grad,
                            evict_on_commit=True,
                            keep_rollback_kv=True,
                        )
                        if not res.accepted:
                            rejected_reasons.extend(res.rejection_reasons)
                            rem = cons.kv_blocks.pop(blk_id, None)
                            if rem is not None and not rem.evicted:
                                cons.total_ingested_kv_bytes = max(0, cons.total_ingested_kv_bytes - rem.ram_bytes)
                        else:
                            orth_err = float(res.orthogonality_error)
                            spec_err = float(res.spectral_norm_error)
                            anchor_drift = float(res.anchor_drift)
                            orth_retention = float(res.orthogonal_retention)
                            evicted_bytes = int(res.evicted_bytes)

                if rejected_reasons:
                    self._state = prev_state
                    self.rollback_to_snapshot(pre_snap, restore_evicted_kv=True)
                    self._rejected_consolidations += 1
                    return Spin8ConsolidationCheckpoint(
                        accepted=False,
                        rolled_back=True,
                        checkpoint_id=ckpt_id,
                        pre_snapshot_id=pre_snap.snapshot_id,
                        session_id=eff_session,
                        reason=str(reason),
                        backend=backend_name,
                        consolidated_entry_seqs=[],
                        consolidated_tokens=0,
                        summary_entry_seq=None,
                        orthogonality_error=orth_err,
                        spectral_norm_error=spec_err,
                        anchor_drift=anchor_drift,
                        orthogonal_retention=orth_retention,
                        evicted_bytes=0,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                        state_sha256_before=sha_before,
                        state_sha256_after=self.state_sha256(),
                        rejection_reasons=rejected_reasons,
                    )

                # Commit consolidation milestone entry (preserving full prior stream intact!)
                topics_covered = sorted({e.topic for e in candidate_entries})
                excerpt_parts = [e.content.strip()[:80] for e in candidate_entries[-3:] if e.content.strip()]
                summary_text = (
                    f"[Spin(8) sleep consolidation {ckpt_id} | seq {entry_seqs[0]}..{entry_seqs[-1]} "
                    f"({len(entry_seqs)} entries, {cons_tokens} tok) | topics={','.join(topics_covered)} | "
                    f"highlights={' // '.join(excerpt_parts)}]"
                )
                summary_entry = self._build_and_append_locked(
                    kind=MonologueEntryKind.CONSOLIDATION,
                    content=summary_text,
                    topic=self._active_topic,
                    salience=0.95,
                    novelty_score=1.0,
                    metadata={
                        "checkpoint_id": ckpt_id,
                        "pre_snapshot_id": pre_snap.snapshot_id,
                        "session_id": eff_session,
                        "reason": str(reason),
                        "backend": backend_name,
                        "consolidated_entry_seqs": entry_seqs,
                        "consolidated_tokens": cons_tokens,
                        "orthogonality_error": round(orth_err, 8),
                        "anchor_drift": round(anchor_drift, 8),
                        "evicted_bytes": evicted_bytes,
                    },
                    sync_kv_immediately=False,
                )

                self._consolidation_count += 1
                self._accepted_consolidations += 1
                self._last_consolidated_seq = summary_entry.seq
                self._last_orthogonality_error = orth_err
                self._last_anchor_drift = anchor_drift
                self._shifts_since_consolidation = 0
                self._thoughts_since_consolidation = 0
                self.loop_breaker.reset_streak()
                self._consolidation_summaries.append(
                    {
                        "seq": summary_entry.seq,
                        "checkpoint_id": ckpt_id,
                        "topic": self._active_topic,
                        "summary": summary_text,
                        "consolidated_tokens": cons_tokens,
                        "timestamp_s": summary_entry.timestamp_s,
                    }
                )

                if shift_topic_after:
                    self.shift_topic(reason=f"post_spin8_consolidation:{ckpt_id}")

                self._state = prev_state
                return Spin8ConsolidationCheckpoint(
                    accepted=True,
                    rolled_back=False,
                    checkpoint_id=ckpt_id,
                    pre_snapshot_id=pre_snap.snapshot_id,
                    session_id=eff_session,
                    reason=str(reason),
                    backend=backend_name,
                    consolidated_entry_seqs=entry_seqs,
                    consolidated_tokens=cons_tokens,
                    summary_entry_seq=summary_entry.seq,
                    orthogonality_error=orth_err,
                    spectral_norm_error=spec_err,
                    anchor_drift=anchor_drift,
                    orthogonal_retention=orth_retention,
                    evicted_bytes=evicted_bytes,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    state_sha256_before=sha_before,
                    state_sha256_after=self.state_sha256(),
                    rejection_reasons=[],
                )
            except Exception as exc:
                # Fail-closed: restore exact pre-consolidation snapshot on any unexpected failure
                self._state = prev_state
                self.rollback_to_snapshot(pre_snap, restore_evicted_kv=True)
                self._rejected_consolidations += 1
                return Spin8ConsolidationCheckpoint(
                    accepted=False,
                    rolled_back=True,
                    checkpoint_id=ckpt_id,
                    pre_snapshot_id=pre_snap.snapshot_id,
                    session_id=eff_session,
                    reason=str(reason),
                    backend="error_rollback",
                    consolidated_entry_seqs=[],
                    consolidated_tokens=0,
                    summary_entry_seq=None,
                    orthogonality_error=0.0,
                    spectral_norm_error=0.0,
                    anchor_drift=0.0,
                    orthogonal_retention=1.0,
                    evicted_bytes=0,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    state_sha256_before=sha_before,
                    state_sha256_after=self.state_sha256(),
                    rejection_reasons=[f"exception:{type(exc).__name__}:{exc}"],
                )

    # -------------------------------------------------------------------------
    # Long-Horizon 10B KV Recall & Telemetry / Bridge API
    # -------------------------------------------------------------------------

    def recall_from_10b_kv(self, query_text: str) -> dict[str, Any] | None:
        """Query the attached Wave 16C `HelixTenBillionMemoryEngine` for long-horizon recall."""
        with self._lock:
            if self._kv_engine is None:
                return None
            self.flush_kv_sync()
            if self._kv_engine.total_tokens <= 0:
                return {
                    "attached": True,
                    "total_tokens_indexed": 0,
                    "recalled": False,
                }
            torch = _torch()
            q_heads = [
                _encode_text_to_feature_vector(
                    query_text,
                    self._kv_engine.cfg.head_dim,
                    salt=f"k:h{q_i % self._kv_engine.cfg.num_kv_heads}:thought",
                    device=self._kv_engine.device,
                )
                for q_i in range(self._kv_engine.cfg.num_q_heads)
            ]
            q_tensor = torch.stack(q_heads, dim=0)
            out, stats = self._kv_engine.retrieve_and_attend(q_tensor)
            out_norm = float(torch.linalg.vector_norm(out).item())
            return {
                "attached": True,
                "recalled": True,
                "total_tokens_indexed": int(self._kv_engine.total_tokens),
                "output_norm": round(out_norm, 6),
                "kv_stats": {
                    k: (round(float(v), 6) if isinstance(v, float) else v)
                    for k, v in stats.items()
                    if isinstance(v, (int, float, str, bool))
                },
            }

    def status(self) -> dict[str, Any]:
        """Return strict finite JSON-safe telemetry ready for `service.py` / `autonomy.py`."""
        with self._lock:
            now_s = time.time()
            lats = list(self._preemption_latencies_ms)
            last_lat = lats[-1] if lats else 0.0
            max_lat = max(lats) if lats else 0.0
            p95_lat = _percentile(lats, 95.0)
            all_within = all(x < self.cfg.preempt_budget_ms for x in lats)

            spin8_init = self._spin8_consolidator is not None
            spin8_ram = int(self._spin8_consolidator.adapter_ram_bytes()) if spin8_init else 0
            spin8_sha = self._spin8_consolidator.state_sha256() if spin8_init else None
            kv_summary = self._kv_engine.telemetry_summary() if self._kv_engine is not None else None

            fresh_remaining = [
                t for t in self._topic_queue if t != self._active_topic and t not in self._visited_topics
            ]

            return {
                "version": VERSION,
                "thread_id": self.cfg.thread_id,
                "state": self._state.value,
                "continuous_running": bool(self._bg_thread is not None and self._bg_thread.is_alive()),
                "active_topic": self._active_topic,
                "topic_queue_size": len(self._topic_queue),
                "fresh_topics_remaining": len(fresh_remaining),
                "seq": int(self._seq),
                "total_entries": len(self._entries),
                "total_thoughts": int(self._thought_count),
                "total_tokens_archived": int(self._cumulative_tokens),
                "never_truncating": True,
                "max_context_tokens": MAX_CONTEXT_TOKENS_10B,
                "user_anchor_count": int(self._user_anchor_count),
                "assistant_anchor_count": int(self._assistant_anchor_count),
                "topic_shift_count": int(self._topic_shift_count),
                "preemption": {
                    "count": int(self._preemption_count),
                    "active_depth": int(self._preemption_depth),
                    "budget_ms": float(self.cfg.preempt_budget_ms),
                    "last_ms": round(last_lat, 4),
                    "max_ms": round(max_lat, 4),
                    "p95_ms": round(p95_lat, 4),
                    "all_within_budget": bool(all_within),
                },
                "loop_breaker": {
                    "total_assessed": int(self.loop_breaker.total_assessed),
                    "loop_breaks": int(self.loop_breaker.loop_breaks),
                    "low_novelty_streak": int(self.loop_breaker.low_novelty_streak),
                    "last_novelty_score": round(float(self.loop_breaker.last_novelty_score), 6),
                    "shifts_since_consolidation": int(self._shifts_since_consolidation),
                    "repeat_threshold": int(self.loop_breaker.repeat_threshold),
                },
                "spin8": {
                    "initialized": spin8_init,
                    "consolidation_count": int(self._consolidation_count),
                    "accepted_consolidations": int(self._accepted_consolidations),
                    "rejected_consolidations": int(self._rejected_consolidations),
                    "rollback_count": int(self._rollback_count),
                    "last_orthogonality_error": round(float(self._last_orthogonality_error), 8),
                    "last_anchor_drift": round(float(self._last_anchor_drift), 8),
                    "adapter_ram_bytes": spin8_ram,
                    "state_sha256": spin8_sha,
                },
                "kv_10b": {
                    "attached": self._kv_engine is not None,
                    "pending_sync_entries": len(self._pending_kv_sync_seqs),
                    "telemetry_summary": kv_summary,
                },
                "ledger": {
                    "enabled": self._ledger_path is not None,
                    "path": str(self._ledger_path) if self._ledger_path is not None else None,
                    "size_bytes": int(self._ledger_byte_offset),
                    "head_hash": self._head_hash,
                    "session_reloads": int(self._session_reloads),
                },
                "snapshots_count": len(self._snapshots),
                "state_sha256": self.state_sha256(),
                "created_at_s": round(self._created_at_s, 6),
                "last_activity_s": round(self._last_activity_s, 6),
                "uptime_s": round(max(0.0, now_s - self._created_at_s), 4),
            }

    def export_context_window(
        self,
        max_tokens: int,
        *,
        include_anchors: bool = True,
        include_summaries: bool = True,
        query_text: str | None = None,
        system_preamble: str | None = None,
    ) -> ContextWindowExport:
        """Export a strictly token-budgeted context view without ever truncating the underlying stream.

        Guarantees `export.used_tokens <= max_tokens` while prioritizing:
          1. Compact thread header & active research topic.
          2. Recent `Spin(8)` sleep consolidation milestones (long-horizon compressed episodes).
          3. Recent external `USER_ANCHOR` / `ASSISTANT_ANCHOR` interactions.
          4. Most recent unbroken chronological monologue entries filling remaining budget.
        """
        budget = int(max_tokens)
        if budget <= 0:
            raise ValueError(f"max_tokens must be > 0, got {max_tokens}")

        with self._lock:
            def _fit_text(text: str, tok_limit: int) -> str:
                if tok_limit <= 0:
                    return ""
                if self._token_counter(text) <= tok_limit:
                    return text
                # Trim cleanly on character boundary matching conservative 4-chars/token bound
                lo, hi = 0, len(text)
                best = ""
                while lo <= hi:
                    mid = (lo + hi) // 2
                    cand = text[:mid].rstrip()
                    if cand and self._token_counter(cand) <= tok_limit:
                        best = cand
                        lo = mid + 1
                    else:
                        hi = mid - 1
                return best

            header_line = (
                f"[Monologue thread={self.cfg.thread_id} | state={self._state.value} | "
                f"topic={self._active_topic} | archived={len(self._entries)} entries / "
                f"{self._cumulative_tokens} tok]"
            )
            if system_preamble:
                header_line = f"{system_preamble.strip()}\n{header_line}"

            header_text = _fit_text(header_line, budget)
            used_tokens = self._token_counter(header_text) if header_text else 0
            remaining = max(0, budget - used_tokens)

            # 1. Select recent Spin(8) consolidation summaries (up to 20% of remaining budget)
            picked_summaries: list[dict[str, Any]] = []
            summary_lines: list[str] = []
            if include_summaries and self._consolidation_summaries and remaining > 0:
                sum_budget = max(0, int(remaining * 0.20))
                sum_used = 0
                for item in reversed(self._consolidation_summaries):
                    line = f"- {item['summary']}"
                    cost = self._token_counter(line)
                    if sum_used + cost <= sum_budget:
                        picked_summaries.append(dict(item))
                        summary_lines.append(line)
                        sum_used += cost
                picked_summaries.reverse()
                summary_lines.reverse()
                remaining = max(0, remaining - sum_used)

            # 2. Select recent external user/assistant anchors (up to 25% of remaining budget)
            pinned_anchor_entries: list[MonologueEntry] = []
            pinned_seqs: set[int] = set()
            if include_anchors and remaining > 0:
                anc_budget = max(0, int(remaining * 0.25))
                anc_used = 0
                for entry in reversed(self._entries):
                    if entry.kind not in (
                        MonologueEntryKind.USER_ANCHOR.value,
                        MonologueEntryKind.ASSISTANT_ANCHOR.value,
                    ):
                        continue
                    line = f"[{entry.seq}:{entry.kind}] {entry.content}"
                    cost = self._token_counter(line)
                    if anc_used + cost <= anc_budget:
                        pinned_anchor_entries.append(entry)
                        pinned_seqs.add(entry.seq)
                        anc_used += cost
                pinned_anchor_entries.reverse()
                remaining = max(0, remaining - anc_used)

            # 3. Fill remaining budget with most recent chronological monologue entries
            recent_entries: list[MonologueEntry] = []
            recent_used = 0
            for entry in reversed(self._entries):
                if entry.seq in pinned_seqs:
                    continue
                line = f"[{entry.seq}:{entry.kind}|{entry.topic}] {entry.content}"
                cost = self._token_counter(line)
                if recent_used + cost > remaining:
                    if not recent_entries and remaining > 0:
                        # Include a trimmed slice of the newest entry when budget is very tight
                        trimmed = _fit_text(line, remaining)
                        if trimmed:
                            recent_entries.append(entry)
                            recent_used += self._token_counter(trimmed)
                    break
                recent_entries.append(entry)
                recent_used += cost
            recent_entries.reverse()

            # Merge pinned anchors + recent entries in exact chronological seq order
            combined_entries = sorted(pinned_anchor_entries + recent_entries, key=lambda e: e.seq)

            # Assemble rendered_text and verify strict `used_tokens <= budget`
            sections: list[str] = []
            if header_text:
                sections.append(header_text)
            if summary_lines:
                sections.append("Consolidated Spin(8) Milestones:\n" + "\n".join(summary_lines))
            if combined_entries:
                body_lines = [
                    f"[{e.seq}:{e.kind}|{e.topic}] {e.content}" for e in combined_entries
                ]
                sections.append("Monologue Stream:\n" + "\n".join(body_lines))

            rendered_text = "\n\n".join(sections)
            if self._token_counter(rendered_text) > budget:
                rendered_text = _fit_text(rendered_text, budget)
            final_tokens = self._token_counter(rendered_text) if rendered_text else 0

            # Build OpenAI-compatible bridge messages ready for service.py / autonomy.py
            messages: list[dict[str, str]] = [
                {"role": "system", "content": rendered_text},
            ]
            for e in combined_entries:
                if e.kind == MonologueEntryKind.USER_ANCHOR.value:
                    messages.append({"role": "user", "content": e.content})
                elif e.kind == MonologueEntryKind.ASSISTANT_ANCHOR.value:
                    messages.append({"role": "assistant", "content": e.content})

            kv_recalled = self.recall_from_10b_kv(query_text) if (query_text and self._kv_engine is not None) else None
            included_dicts = [e.to_dict() for e in combined_entries]
            pinned_dicts = [e.to_dict() for e in pinned_anchor_entries]
            omitted = max(0, len(self._entries) - len(combined_entries))

            return ContextWindowExport(
                thread_id=self.cfg.thread_id,
                max_tokens=budget,
                used_tokens=int(final_tokens),
                total_archived_tokens=int(self._cumulative_tokens),
                total_archived_entries=len(self._entries),
                active_topic=self._active_topic,
                state=self._state.value,
                included_entries=included_dicts,
                pinned_anchors=pinned_dicts,
                consolidated_summaries=picked_summaries,
                kv_recalled_context=kv_recalled,
                rendered_text=rendered_text,
                messages=messages,
                truncated_archive=False,
                omitted_older_entries=omitted,
            )

    def to_prompt_messages(self, max_tokens: int, **kwargs: Any) -> list[dict[str, str]]:
        """Convenience bridge helper returning OpenAI-style prompt messages within `max_tokens`."""
        return self.export_context_window(max_tokens, **kwargs).messages

    def bridge_payload(self, max_tokens: int = 2048, *, query_text: str | None = None) -> dict[str, Any]:
        """Unified JSON-safe bridge payload for future `service.py` / `autonomy.py` integration."""
        return {
            "status": self.status(),
            "context_window": self.export_context_window(max_tokens, query_text=query_text).to_dict(),
        }

    # -------------------------------------------------------------------------
    # Inspection, Lifecycle & Context Manager
    # -------------------------------------------------------------------------

    @property
    def state(self) -> MonologueState:
        with self._lock:
            return self._state

    @property
    def active_topic(self) -> str:
        with self._lock:
            return self._active_topic

    @property
    def entries(self) -> tuple[MonologueEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    @property
    def total_tokens_archived(self) -> int:
        with self._lock:
            return int(self._cumulative_tokens)

    def get_entries(self, *, since_seq: int = 0, limit: int | None = None) -> list[MonologueEntry]:
        with self._lock:
            filtered = [e for e in self._entries if e.seq > int(since_seq)]
            if limit is not None:
                return filtered[-max(0, int(limit)) :] if int(limit) > 0 else []
            return filtered

    def close(self) -> None:
        """Stop background loop cleanly, flush durable ledger, and release file handles."""
        self.stop_continuous()
        with self._lock:
            self._state = MonologueState.STOPPED
            if self._ledger_fh is not None:
                try:
                    self._ledger_fh.flush()
                    if self.cfg.fsync_ledger:
                        os.fsync(self._ledger_fh.fileno())
                finally:
                    self._ledger_fh.close()
                    self._ledger_fh = None

    def __enter__(self) -> "ContinuousMonologueThread":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
