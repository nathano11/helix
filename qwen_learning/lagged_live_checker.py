"""Wave 49: 1-Second Lagged Async Live Generation Checker & Loop/Mistake Guardian.

Pure-stdlib, zero-stall background generation monitor packaged to work identically
on PC (:8000) and DGX Spark (:8091) with zero top-level heavy imports:

  1. Zero Decode-Path Stall (`0.0 ms`):
     - `LaggedLiveChecker.feed(text=..., reasoning=..., tool_call=...)` performs only
       an O(1) lock-protected chunk append on the caller thread.
     - A lightweight daemon monitor thread wakes every `lag_seconds` (~1.0 s) behind
       live generation to inspect the bounded trailing window in `< 5 ms`.
  2. Three Fast Layered Checks:
     (a) Loop Detector (Hard Auto-Stop): catches `<tool_call>.<tool_call>.` stalls,
         repeated identical tool calls, contiguous token/phrase n-gram loops, cyclic
         prose sentence loops, and degenerate whitespace/punctuation floods -> emits
         `action="stop_loop"` with `reason` and a clean truncated `clean_prefix`
         before the loop began, and triggers `cancel_fn()`.
     (b) Mistake / Self-Contradiction / Garble Flagger: flags garbled UTF-8 / token
         collapse, broken JSON or Python syntax in closed fenced blocks, mismatched
         brackets, prompt-constraint violations / numeric self-contradictions, and
         optional ultra-fast tiny helper model verification (`checker_fn(prompt,
         draft_tail) -> dict | None`) guarded by a strict `< 2 s` timeout.
     (c) Surgical Correction / Steering Payload: emits structured `CheckerEvent`
         records (`kind`: `"loop_stop"` | `"mistake_flag"` | `"correction"`) ready
         for SSE streaming, recovery-round steering, or inline UI correction badges.
  3. Baked Critic Telemetry Bridge:
     - `attach_baked_critic_bridge(...)` connects cleanly to
       `qwen_learning.baked_lagged_self_critic` telemetry when available without
       importing `torch` eagerly.
  4. Drop-In Service Hook:
     - `create_stream_checker(prompt, *, cancel_fn, event_sink, lag_seconds=1.0,
       helper_fn=None)` lets `service.py` wire live checking in ~15 lines.
"""
from __future__ import annotations

import ast
from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
import re
import threading
import time
from typing import Any, Callable

VERSION = "lagged-live-checker-v1"
DEFAULT_LAG_SECONDS = 1.0
DEFAULT_WINDOW_CHARS = 3200
MAX_HELPER_TIMEOUT_SECONDS = 1.95
DEFAULT_HELPER_TIMEOUT_SECONDS = 1.5

# =============================================================================
# 1. Data Models & Configuration
# =============================================================================


@dataclass
class LaggedCheckerConfig:
    """Validated runtime configuration for `LaggedLiveChecker`."""

    lag_seconds: float = DEFAULT_LAG_SECONDS
    window_chars: int = DEFAULT_WINDOW_CHARS
    helper_timeout_s: float = DEFAULT_HELPER_TIMEOUT_SECONDS
    min_helper_delta_chars: int = 48
    enable_loop_stop: bool = True
    enable_mistake_flagger: bool = True
    enable_reasoning_checks: bool = True
    max_events: int = 64

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.lag_seconds)) or self.lag_seconds <= 0.0:
            raise ValueError(f"lag_seconds must be finite and > 0, got {self.lag_seconds!r}")
        if self.window_chars < 256:
            raise ValueError(f"window_chars must be >= 256, got {self.window_chars!r}")
        if not math.isfinite(float(self.helper_timeout_s)) or self.helper_timeout_s <= 0.0:
            raise ValueError(f"helper_timeout_s must be finite and > 0, got {self.helper_timeout_s!r}")
        # Hard cap strictly below 2.0 s so a helper endpoint can never stall live generation.
        if self.helper_timeout_s > MAX_HELPER_TIMEOUT_SECONDS:
            self.helper_timeout_s = MAX_HELPER_TIMEOUT_SECONDS
        if self.min_helper_delta_chars < 1:
            raise ValueError(f"min_helper_delta_chars must be >= 1, got {self.min_helper_delta_chars!r}")
        if self.max_events < 1:
            raise ValueError(f"max_events must be >= 1, got {self.max_events!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoopCheckResult:
    """Structured result from the fast loop detector."""

    detected: bool = False
    action: str = "continue"  # "continue" | "stop_loop"
    reason: str = ""
    loop_type: str = ""
    severity: float = 0.0
    excerpt: str = ""
    clean_prefix: str = ""
    suggested_steering: str = ""
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckerEvent:
    """Structured event emitted for SSE streaming, steering, or UI correction badges."""

    kind: str  # "loop_stop" | "mistake_flag" | "correction"
    severity: float
    excerpt: str
    correction: str
    suggested_steering: str
    elapsed_s: float
    action: str = "flag_mistake"  # "stop_loop" | "flag_mistake" | "apply_correction"
    reason: str = ""
    clean_prefix: str | None = None
    source: str = "heuristic"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in ("loop_stop", "mistake_flag", "correction"):
            raise ValueError(f"Unsupported CheckerEvent kind: {self.kind!r}")
        sev = float(self.severity)
        if not math.isfinite(sev):
            sev = 0.5
        self.severity = round(max(0.0, min(1.0, sev)), 4)
        el = float(self.elapsed_s)
        self.elapsed_s = round(max(0.0, el if math.isfinite(el) else 0.0), 4)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind,
            "action": self.action,
            "severity": self.severity,
            "reason": self.reason,
            "excerpt": self.excerpt,
            "correction": self.correction,
            "suggested_steering": self.suggested_steering,
            "elapsed_s": self.elapsed_s,
            "source": self.source,
        }
        if self.clean_prefix is not None:
            payload["clean_prefix"] = self.clean_prefix
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload


# =============================================================================
# 2. Fast Compiled Patterns & Pure-Stdlib Check Primitives
# =============================================================================

# (a) Tag / tool-call stall patterns (e.g. `<tool_call>.<tool_call>.<tool_call>.`)
_TAG_STALL_RE = re.compile(
    r"(?:</?(?:tool_call|function_call|tool_response|call|think|tool)[^>]{0,24}>[\s.,;:!?\-_*]{0,8}){3,}",
    re.IGNORECASE,
)
_EXACT_TAG_BLOCK_REPEAT_RE = re.compile(
    r"(<(?:tool_call|function_call)>[^<]{0,240}</(?:tool_call|function_call)>[\s.,;:]*)\1{2,}",
    re.IGNORECASE,
)

# Degenerate whitespace / punctuation floods (carefully excluding markdown rules `---`, `===`, `***`)
_NEWLINE_FLOOD_RE = re.compile(r"\n{10,}")
_SPACE_FLOOD_RE = re.compile(r"[ \t]{48,}")
_PUNCT_SINGLE_FLOOD_RE = re.compile(r"([.,;:!?/\\~^@#%&*+=|`]{24,}|[-_=*]{48,})")
_PUNCT_CYCLE_FLOOD_RE = re.compile(r"([.,;:!?/\\\-_*+|]{2,4})\1{7,}")

# Tokenization for word/phrase n-gram loop detection
_TOKEN_WITH_SPAN_RE = re.compile(r"<[^>]{1,32}>|[A-Za-z0-9_']+|[.,;:!?()\[\]{}]")

# Sentence / line splitting for cyclic prose loop detection
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# (b) Garble / UTF-8 / special-token collapse patterns
_CTRL_GARBLE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_SPECIAL_TOKEN_FLOOD_RE = re.compile(r"(?:<\|[^|<>\s]{1,32}\|>[\s.,;:]*){3,}")
_MOJIBAKE_RE = re.compile(r"(?:Ã[\x80-\xbf]|â€[\x80-\xbf]|Ð[\x80-\xbf]Ñ[\x80-\xbf])")

# Closed fenced code blocks (only closed blocks are validated so live streaming never false-flags!)
_CLOSED_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)

# Prompt constraints & self-contradiction helpers
_JSON_ONLY_PROMPT_RE = re.compile(
    r"\b(?:only|solely|strictly)\s+(?:valid\s+)?json\b|\bjson\s+only\b|\breturn\s+only\s+(?:a\s+)?json\b",
    re.IGNORECASE,
)
_PROHIBITION_PROMPT_RE = re.compile(
    r"\b(?:do not|don't|never)\s+(?:use|include|mention|output)\s+[`\"']([^`\"'\n]{3,40})[`\"']",
    re.IGNORECASE,
)
_NAMED_NUM_RE = re.compile(
    r"\b(port|timeout|budget|limit|version|max_tokens|workers|threads|batch_size|epochs|retries|interval)\s*"
    r"(?:is|=|:|of)?\s*\$?(-?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_PROMPT_CHANGE_VERBS_RE = re.compile(
    r"\b(?:change|migrate|switch|update|replace|convert|from\s+\d+\s+to)\b",
    re.IGNORECASE,
)
_ASSERT_NUM_RE = re.compile(
    r"(?:^|[.!?\n]\s+|\b(?:that|and|but|however,?|while)\s+)(?:the\s+)?([A-Za-z][A-Za-z0-9_\-]{2,28}(?:\s+[A-Za-z0-9_\-]{2,20})?)\s+"
    r"(?:is|equals)\s+\$?(-?\d+(?:\.\d+)?)(?=[.,;!\s]|$)",
    re.IGNORECASE,
)
_ASSERT_BOOL_RE = re.compile(
    r"(?:^|[.!?\n]\s+|\b(?:that|and|but|however,?|while)\s+)(?:the\s+)?([A-Za-z][A-Za-z0-9_\-]{2,28})\s+is\s+(true|false|enabled|disabled|supported|not supported)(?=[.,;!\s]|$)",
    re.IGNORECASE,
)
_TEMPORAL_STOPWORDS = frozenset({
    "it", "this", "that", "there", "here", "step", "round", "iteration", "phase",
    "value", "result", "total", "count", "index", "time", "elapsed", "now",
    "next", "previous", "before", "after", "first", "second", "third",
})


def _truncate_excerpt(text: str, limit: int = 180) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 3)] + "..."


def _normalize_sentence(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _is_markdown_table_separator(fragment: str) -> bool:
    stripped = fragment.strip()
    if not stripped:
        return False
    return bool(re.fullmatch(r"[\|\-:\s]+", stripped)) and "|" in stripped


# =============================================================================
# 3. Fast Loop Detector (Hard Auto-Stop + Clean Prefix Truncation)
# =============================================================================


def detect_generation_loop(
    text: str,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    window_chars: int = DEFAULT_WINDOW_CHARS,
) -> LoopCheckResult:
    """Detect runaway repetition loops in `< 2 ms` and compute the clean pre-loop prefix."""
    t0 = time.perf_counter()
    if not text and not tool_calls:
        return LoopCheckResult(elapsed_ms=0.0)

    # 1. Repeated identical structured tool_call events (>= 3 consecutive identical calls)
    if tool_calls and len(tool_calls) >= 3:
        tail_calls = tool_calls[-3:]
        sigs = [
            (
                str(tc.get("name") or "").strip(),
                json.dumps(tc.get("arguments"), sort_keys=True, default=str),
            )
            for tc in tail_calls
            if isinstance(tc, dict)
        ]
        if len(sigs) == 3 and sigs[0] == sigs[1] == sigs[2] and sigs[0][0]:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return LoopCheckResult(
                detected=True,
                action="stop_loop",
                reason=f"Repeated identical tool call loop: {sigs[0][0]!r} invoked 3 consecutive times",
                loop_type="repeated_tool_call",
                severity=0.98,
                excerpt=f"{sigs[0][0]}({sigs[0][1][:120]})",
                clean_prefix=text.rstrip(),
                suggested_steering=(
                    f"Stop calling `{sigs[0][0]}` with identical arguments; synthesize an answer from "
                    "existing observations or choose a different tool."
                ),
                elapsed_ms=elapsed_ms,
            )

    if not text:
        return LoopCheckResult(elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    base_offset = max(0, len(text) - window_chars)
    tail = text[base_offset:]

    # 2. `<tool_call>.<tool_call>.` or repeated markup/tag stalls (truncate BEFORE 1st bad tag)
    tag_match = _TAG_STALL_RE.search(tail)
    if tag_match is not None:
        cut_idx = base_offset + tag_match.start()
        clean_prefix = text[:cut_idx].rstrip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LoopCheckResult(
            detected=True,
            action="stop_loop",
            reason="Tool-call / tag stall detected in live output",
            loop_type="tool_call_stall",
            severity=1.0,
            excerpt=_truncate_excerpt(tag_match.group(0)),
            clean_prefix=clean_prefix,
            suggested_steering=(
                "Abort degenerate tool-call tag stall and answer directly in plain text without "
                "emitting empty <tool_call> markers."
            ),
            elapsed_ms=elapsed_ms,
        )

    exact_tag_match = _EXACT_TAG_BLOCK_REPEAT_RE.search(tail)
    if exact_tag_match is not None:
        cut_idx = base_offset + exact_tag_match.start()
        clean_prefix = text[:cut_idx].rstrip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LoopCheckResult(
            detected=True,
            action="stop_loop",
            reason="Repeated identical inline <tool_call> block loop detected",
            loop_type="tool_call_block_loop",
            severity=0.98,
            excerpt=_truncate_excerpt(exact_tag_match.group(0)),
            clean_prefix=clean_prefix,
            suggested_steering="Stop emitting identical <tool_call> blocks and continue with the final response.",
            elapsed_ms=elapsed_ms,
        )

    # 3. Degenerate whitespace / punctuation floods
    for flood_name, pat in (
        ("newline_flood", _NEWLINE_FLOOD_RE),
        ("whitespace_flood", _SPACE_FLOOD_RE),
        ("punctuation_flood", _PUNCT_SINGLE_FLOOD_RE),
        ("punctuation_cycle_flood", _PUNCT_CYCLE_FLOOD_RE),
    ):
        m = pat.search(tail)
        if m is not None:
            matched_str = m.group(0)
            if _is_markdown_table_separator(matched_str):
                continue
            # Ensure flood is in the active trailing half or severe enough to be degenerate
            if m.end() >= len(tail) - 160 or len(matched_str) >= 36:
                cut_idx = base_offset + m.start()
                clean_prefix = text[:cut_idx].rstrip()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return LoopCheckResult(
                    detected=True,
                    action="stop_loop",
                    reason=f"Degenerate {flood_name.replace('_', ' ')} detected",
                    loop_type=flood_name,
                    severity=0.95,
                    excerpt=_truncate_excerpt(repr(matched_str[:64])),
                    clean_prefix=clean_prefix,
                    suggested_steering="Stop degenerate whitespace/punctuation output and conclude concisely.",
                    elapsed_ms=elapsed_ms,
                )

    # 4. Cyclic sentence / line loop detector (catches A.A.A., A.B.A.B.A.B., A.B.C.A.B.C.)
    sent_items: list[tuple[int, int, str]] = []
    cursor = 0
    for m in _SENTENCE_SPLIT_RE.finditer(tail):
        seg = tail[cursor : m.start()]
        if seg.strip():
            norm = _normalize_sentence(seg)
            if len(norm) >= 12 and not _is_markdown_table_separator(seg):
                sent_items.append((cursor, m.start(), norm))
        cursor = m.end()
    rem = tail[cursor:]
    if rem.strip():
        norm = _normalize_sentence(rem)
        if len(norm) >= 12 and not _is_markdown_table_separator(rem):
            sent_items.append((cursor, len(tail), norm))

    n_sent = len(sent_items)
    if n_sent >= 3:
        # Check trailing cycle lengths k = 1..4
        for k in (1, 2, 3, 4):
            min_cycles = 3 if k <= 2 else 2
            if n_sent < k * min_cycles:
                continue
            unit = [item[2] for item in sent_items[-k:]]
            # Count how many full contiguous trailing cycles match `unit`
            cycles = 1
            idx = n_sent - 2 * k
            while idx >= 0:
                cand = [item[2] for item in sent_items[idx : idx + k]]
                if cand == unit:
                    cycles += 1
                    idx -= k
                else:
                    break
            unit_chars = sum(len(u) for u in unit)
            if cycles >= min_cycles and (k == 1 or unit_chars >= 48):
                # Keep one clean copy of the cycle; cut right before the 2nd cycle began
                first_cycle_start = n_sent - cycles * k
                second_cycle_start = first_cycle_start + k
                cut_local = sent_items[second_cycle_start][0]
                clean_prefix = text[: base_offset + cut_local].rstrip()
                excerpt_text = tail[sent_items[first_cycle_start][0] : sent_items[-1][1]]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return LoopCheckResult(
                    detected=True,
                    action="stop_loop",
                    reason=f"Cyclic sentence loop detected (period={k}, repeats={cycles})",
                    loop_type="cyclic_sentence_loop",
                    severity=0.96,
                    excerpt=_truncate_excerpt(excerpt_text),
                    clean_prefix=clean_prefix,
                    suggested_steering=(
                        "Break out of the repeating sentence cycle and advance directly to the next "
                        "distinct point or final conclusion."
                    ),
                    elapsed_ms=elapsed_ms,
                )

    # 5. Contiguous word/token phrase n-gram loop at the tail
    toks = [(m.start(), m.end(), m.group(0).lower()) for m in _TOKEN_WITH_SPAN_RE.finditer(tail)]
    n_tok = len(toks)
    if n_tok >= 6:
        max_p = min(48, n_tok // 3)
        for p in range(1, max_p + 1):
            req_repeats = 6 if p == 1 else (4 if p <= 5 else 3)
            if n_tok < p * req_repeats:
                continue
            unit_toks = [t[2] for t in toks[-p:]]
            # Ignore pure-punctuation single-token repeats handled above
            if p == 1 and not any(ch.isalnum() for ch in unit_toks[0]):
                continue
            repeats = 1
            pos = n_tok - 2 * p
            while pos >= 0:
                if [t[2] for t in toks[pos : pos + p]] == unit_toks:
                    repeats += 1
                    pos -= p
                else:
                    break
            if repeats >= req_repeats:
                first_tok_idx = n_tok - repeats * p
                second_tok_idx = first_tok_idx + p
                span_start = toks[first_tok_idx][0]
                span_end = toks[-1][1]
                repeated_span = tail[span_start:span_end]
                min_chars = 16 if p <= 5 else 36
                if len(repeated_span) >= min_chars and not _is_markdown_table_separator(repeated_span):
                    cut_local = toks[second_tok_idx][0]
                    clean_prefix = text[: base_offset + cut_local].rstrip()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return LoopCheckResult(
                        detected=True,
                        action="stop_loop",
                        reason=f"Repeated phrase n-gram loop detected (period={p} tokens, repeats={repeats})",
                        loop_type="ngram_loop",
                        severity=0.94,
                        excerpt=_truncate_excerpt(repeated_span),
                        clean_prefix=clean_prefix,
                        suggested_steering=(
                            "Stop repeating the trailing phrase and continue with new information or conclude."
                        ),
                        elapsed_ms=elapsed_ms,
                    )

    # 6. Contiguous character-level loop (catches no-space token fragment loops like `abcabcabc...`)
    tail_rstrip = tail.rstrip()
    if len(tail_rstrip) >= 24:
        max_char_p = min(160, len(tail_rstrip) // 3)
        # Check short-to-medium periods using fast suffix slicing
        for p in range(2, max_char_p + 1):
            req = 8 if p <= 6 else (4 if p < 18 else 3)
            if len(tail_rstrip) < p * req:
                continue
            unit_s = tail_rstrip[-p:]
            if not unit_s.strip() or _is_markdown_table_separator(unit_s):
                continue
            # Count contiguous matching blocks from the end
            repeats = 1
            pos = len(tail_rstrip) - 2 * p
            while pos >= 0 and tail_rstrip[pos : pos + p] == unit_s:
                repeats += 1
                pos -= p
            if repeats >= req and (p * repeats) >= 24:
                first_char_idx = len(tail_rstrip) - repeats * p
                # Strip from occurrence 1 for punctuation/tag garbage, else keep 1 clean copy
                is_garbage = not any(ch.isalpha() for ch in unit_s) or "<" in unit_s
                cut_local = first_char_idx if is_garbage else (first_char_idx + p)
                clean_prefix = text[: base_offset + cut_local].rstrip()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return LoopCheckResult(
                    detected=True,
                    action="stop_loop",
                    reason=f"Character-level repetition loop detected (period={p} chars, repeats={repeats})",
                    loop_type="char_cycle_loop",
                    severity=0.93,
                    excerpt=_truncate_excerpt(tail_rstrip[first_char_idx:]),
                    clean_prefix=clean_prefix,
                    suggested_steering="Halt degenerate character repetition and resume cleanly.",
                    elapsed_ms=elapsed_ms,
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return LoopCheckResult(elapsed_ms=elapsed_ms)


# =============================================================================
# 4. Fast Mistake / Self-Contradiction / Garble Flagger
# =============================================================================


def _check_balanced_brackets(code: str) -> str | None:
    """String-aware bracket balancer for closed code blocks; returns error description or None."""
    pairs = {")": "(", "]": "[", "}": "{"}
    openers = set(pairs.values())
    stack: list[tuple[str, int]] = []
    in_quote: str | None = None
    escaped = False
    line_no = 1

    for ch in code:
        if ch == "\n":
            line_no += 1
            if in_quote in ("'", '"'):
                # Single-line string terminated defensively at newline
                in_quote = None
            escaped = False
            continue
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            continue
        if ch in openers:
            stack.append((ch, line_no))
        elif ch in pairs:
            if not stack:
                return f"Unmatched closing `{ch}` at line {line_no}"
            top_ch, top_line = stack.pop()
            if top_ch != pairs[ch]:
                return f"Mismatched closing `{ch}` at line {line_no} for `{top_ch}` opened at line {top_line}"

    if stack:
        top_ch, top_line = stack[-1]
        return f"Unclosed `{top_ch}` opened at line {top_line}"
    return None


def _check_mismatched_inline_json_brackets(text: str) -> str | None:
    """Flag explicit mismatched JSON/code delimiters like `{\"a\": [1, 2)}` even before block close."""
    pairs = {"]": "[", "}": "{"}
    stack: list[str] = []
    in_quote: str | None = None
    escaped = False
    for ch in text:
        if ch == "\n":
            in_quote = None
            escaped = False
            continue
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch == '"':
            in_quote = '"'
            continue
        if ch in ("{", "["):
            stack.append(ch)
        elif ch in pairs:
            if stack and stack[-1] != pairs[ch]:
                return f"Mismatched closing `{ch}` while `{stack[-1]}` is open"
            if stack:
                stack.pop()
    return None


def detect_generation_mistakes(
    prompt: str,
    text: str,
    *,
    elapsed_s: float = 0.0,
    window_chars: int = DEFAULT_WINDOW_CHARS,
) -> list[CheckerEvent]:
    """Run fast `< 2 ms` zero-false-positive garble, syntax, and contradiction checks."""
    if not text:
        return []

    tail = text[-window_chars:]
    findings: list[CheckerEvent] = []

    # 1. Garbled UTF-8 / control-char / special-token collapse
    repl_count = tail.count("\ufffd")
    ctrl_matches = _CTRL_GARBLE_RE.findall(tail)
    special_tok = _SPECIAL_TOKEN_FLOOD_RE.search(tail)
    mojibake_hits = _MOJIBAKE_RE.findall(tail)

    if repl_count >= 2 or len(ctrl_matches) >= 2 or special_tok is not None or len(mojibake_hits) >= 4:
        if special_tok is not None:
            reason = "Special-token collapse detected in generated text"
            excerpt = _truncate_excerpt(special_tok.group(0))
            correction = ""
            steering = "Remove leaked special tokens and continue with clean natural language."
        elif repl_count >= 2:
            reason = f"Garbled UTF-8 replacement characters detected ({repl_count} U+FFFD chars)"
            idx = tail.find("\ufffd")
            excerpt = _truncate_excerpt(tail[max(0, idx - 24) : idx + 64])
            correction = excerpt.replace("\ufffd", "")
            steering = "Output valid UTF-8 text without corrupted byte sequences."
        elif len(ctrl_matches) >= 2:
            reason = f"Unexpected binary control characters detected ({len(ctrl_matches)} chars)"
            excerpt = _truncate_excerpt(repr(tail[-80:]))
            correction = _CTRL_GARBLE_RE.sub("", tail[-80:]).strip()
            steering = "Avoid emitting raw ASCII control bytes in the response."
        else:
            reason = f"UTF-8 mojibake burst detected ({len(mojibake_hits)} sequences)"
            excerpt = _truncate_excerpt(tail[-120:])
            correction = ""
            steering = "Use clean UTF-8 encoding without mojibake characters."
        findings.append(
            CheckerEvent(
                kind="mistake_flag",
                action="flag_mistake",
                severity=0.85,
                reason=reason,
                excerpt=excerpt,
                correction=correction,
                suggested_steering=steering,
                elapsed_s=elapsed_s,
                source="mistake_flagger",
            )
        )

    # 2. Broken JSON / Python / bracket syntax inside CLOSED fenced code blocks
    for m in _CLOSED_FENCE_RE.finditer(tail):
        lang = (m.group(1) or "").strip().lower()
        body = m.group(2)
        stripped_body = body.strip()
        if not stripped_body:
            continue
        if lang == "json" or (lang == "" and stripped_body.startswith(("{", "["))):
            try:
                json.loads(stripped_body)
            except json.JSONDecodeError as exc:
                findings.append(
                    CheckerEvent(
                        kind="mistake_flag",
                        action="flag_mistake",
                        severity=0.78,
                        reason=f"Invalid JSON in fenced block: {exc.msg} (line {exc.lineno}, col {exc.colno})",
                        excerpt=_truncate_excerpt(stripped_body),
                        correction="Fix JSON syntax (matching braces/brackets, double quotes, no trailing commas).",
                        suggested_steering=(
                            f"Repair the malformed JSON block ({exc.msg} at line {exc.lineno}) and ensure valid JSON."
                        ),
                        elapsed_s=elapsed_s,
                        source="mistake_flagger",
                    )
                )
        elif lang in ("python", "py"):
            try:
                ast.parse(body)
            except SyntaxError as exc:
                findings.append(
                    CheckerEvent(
                        kind="mistake_flag",
                        action="flag_mistake",
                        severity=0.76,
                        reason=f"Python SyntaxError in fenced block: {exc.msg} (line {exc.lineno})",
                        excerpt=_truncate_excerpt(body),
                        correction=f"Fix Python syntax error at line {exc.lineno}: {exc.msg}.",
                        suggested_steering=(
                            f"Correct the Python syntax error ({exc.msg} at line {exc.lineno}) in the code block."
                        ),
                        elapsed_s=elapsed_s,
                        source="mistake_flagger",
                    )
                )
        elif lang in ("js", "javascript", "ts", "typescript", "c", "cpp", "rust", "go", "java", "css"):
            err = _check_balanced_brackets(body)
            if err is not None:
                findings.append(
                    CheckerEvent(
                        kind="mistake_flag",
                        action="flag_mistake",
                        severity=0.72,
                        reason=f"Broken brackets in `{lang}` code block: {err}",
                        excerpt=_truncate_excerpt(body),
                        correction=f"Repair bracket balance ({err}).",
                        suggested_steering=f"Fix the bracket mismatch ({err}) in the `{lang}` code block.",
                        elapsed_s=elapsed_s,
                        source="mistake_flagger",
                    )
                )

    # Also catch blatantly mismatched `{` vs `]` or `[` vs `}` in raw JSON drafts
    raw_stripped = tail.lstrip()
    if raw_stripped.startswith(("{", "[")) and "```" not in tail:
        mismatch = _check_mismatched_inline_json_brackets(raw_stripped)
        if mismatch is not None:
            findings.append(
                CheckerEvent(
                    kind="mistake_flag",
                    action="flag_mistake",
                    severity=0.78,
                    reason=f"Broken JSON brackets: {mismatch}",
                    excerpt=_truncate_excerpt(raw_stripped),
                    correction=f"Fix mismatched JSON delimiter ({mismatch}).",
                    suggested_steering=f"Repair the JSON delimiter mismatch ({mismatch}).",
                    elapsed_s=elapsed_s,
                    source="mistake_flagger",
                )
            )

    # 3. Prompt constraint violations & numeric/boolean contradictions
    if prompt:
        # 3a. JSON-only constraint violated by non-JSON prose
        if _JSON_ONLY_PROMPT_RE.search(prompt):
            lead = text.lstrip()
            if len(lead) >= 40 and not lead.startswith(("{", "[", "```json", "```JSON")):
                findings.append(
                    CheckerEvent(
                        kind="mistake_flag",
                        action="flag_mistake",
                        severity=0.70,
                        reason="Prompt requested JSON-only output, but draft starts with prose",
                        excerpt=_truncate_excerpt(lead[:140]),
                        correction="Return raw valid JSON without introductory prose.",
                        suggested_steering="Output strictly valid JSON only with no surrounding explanation.",
                        elapsed_s=elapsed_s,
                        source="mistake_flagger",
                    )
                )

        # 3b. Explicit quoted/backticked prohibition violated
        for pm in _PROHIBITION_PROMPT_RE.finditer(prompt):
            forbidden = pm.group(1)
            if forbidden and forbidden in tail:
                findings.append(
                    CheckerEvent(
                        kind="mistake_flag",
                        action="flag_mistake",
                        severity=0.74,
                        reason=f"Draft used forbidden token `{forbidden}` prohibited by prompt",
                        excerpt=_truncate_excerpt(forbidden),
                        correction=f"Remove `{forbidden}` to satisfy the prompt constraint.",
                        suggested_steering=f"Rewrite without using `{forbidden}` as requested by the user.",
                        elapsed_s=elapsed_s,
                        source="mistake_flagger",
                    )
                )
                break

        # 3c. Explicit named numeric parameter contradiction vs prompt (unless prompt asks to change it)
        if not _PROMPT_CHANGE_VERBS_RE.search(prompt):
            prompt_nums: dict[str, set[str]] = {}
            for pm in _NAMED_NUM_RE.finditer(prompt):
                k = pm.group(1).lower()
                prompt_nums.setdefault(k, set()).add(pm.group(2))
            if prompt_nums:
                for dm in _NAMED_NUM_RE.finditer(tail):
                    k = dm.group(1).lower()
                    val = dm.group(2)
                    if k in prompt_nums and val not in prompt_nums[k]:
                        expected = sorted(prompt_nums[k])[0]
                        findings.append(
                            CheckerEvent(
                                kind="mistake_flag",
                                action="flag_mistake",
                                severity=0.75,
                                reason=f"Contradicts prompt constraint `{k}={expected}` with `{k}={val}`",
                                excerpt=_truncate_excerpt(dm.group(0)),
                                correction=f"Replace `{dm.group(0)}` with `{k} {expected}`.",
                                suggested_steering=(
                                    f"Correct `{k}` from {val} to {expected} to match the prompt specification."
                                ),
                                elapsed_s=elapsed_s,
                                source="mistake_flagger",
                            )
                        )
                        break

    # 3d. Internal numeric or boolean self-contradiction inside the draft
    seen_nums: dict[str, tuple[str, str]] = {}
    for m in _ASSERT_NUM_RE.finditer(tail):
        subj = _normalize_sentence(m.group(1))
        val = m.group(2)
        if subj in _TEMPORAL_STOPWORDS or any(w in _TEMPORAL_STOPWORDS for w in subj.split()):
            continue
        if subj in seen_nums and seen_nums[subj][0] != val:
            prev_val, prev_frag = seen_nums[subj]
            findings.append(
                CheckerEvent(
                    kind="mistake_flag",
                    action="flag_mistake",
                    severity=0.72,
                    reason=f"Numeric self-contradiction on `{subj}`: `{prev_val}` vs `{val}`",
                    excerpt=_truncate_excerpt(f"{prev_frag.strip()} ... {m.group(0).strip()}"),
                    correction=f"Reconcile conflicting values for `{subj}` ({prev_val} vs {val}).",
                    suggested_steering=(
                        f"Resolve the contradiction on `{subj}` (stated as both {prev_val} and {val}) and state one consistent value."
                    ),
                    elapsed_s=elapsed_s,
                    source="mistake_flagger",
                )
            )
            break
        seen_nums[subj] = (val, m.group(0))

    seen_bools: dict[str, tuple[str, str]] = {}
    bool_opposites = {
        "true": "false",
        "false": "true",
        "enabled": "disabled",
        "disabled": "enabled",
        "supported": "not supported",
        "not supported": "supported",
    }
    for m in _ASSERT_BOOL_RE.finditer(tail):
        subj = _normalize_sentence(m.group(1))
        state = _normalize_sentence(m.group(2))
        if subj in _TEMPORAL_STOPWORDS:
            continue
        if subj in seen_bools and seen_bools[subj][0] == bool_opposites.get(state):
            prev_state, prev_frag = seen_bools[subj]
            findings.append(
                CheckerEvent(
                    kind="mistake_flag",
                    action="flag_mistake",
                    severity=0.74,
                    reason=f"Boolean self-contradiction on `{subj}`: `{prev_state}` vs `{state}`",
                    excerpt=_truncate_excerpt(f"{prev_frag.strip()} ... {m.group(0).strip()}"),
                    correction=f"Clarify whether `{subj}` is {prev_state} or {state}.",
                    suggested_steering=(
                        f"Resolve the contradiction on `{subj}` (claimed both `{prev_state}` and `{state}`)."
                    ),
                    elapsed_s=elapsed_s,
                    source="mistake_flagger",
                )
            )
            break
        seen_bools[subj] = (state, m.group(0))

    return findings


# =============================================================================
# 5. Optional Lazy Local HTTP Tiny Helper Model Client (PC :8000 / Spark :8091)
# =============================================================================


def make_http_helper_fn(
    endpoint_url: str,
    *,
    model: str = "local",
    timeout_s: float = DEFAULT_HELPER_TIMEOUT_SECONDS,
    api_key: str | None = None,
    max_tokens: int = 128,
) -> Callable[[str, str], dict[str, Any] | None]:
    """Build a pure-stdlib tiny-helper verifier calling an OpenAI-compatible endpoint (< 2s timeout)."""
    bounded_timeout = max(0.1, min(float(timeout_s), MAX_HELPER_TIMEOUT_SECONDS))
    url = str(endpoint_url).strip()
    if not url:
        raise ValueError("endpoint_url must be non-empty")

    def _verify(prompt: str, draft_tail: str) -> dict[str, Any] | None:
        import urllib.request

        sys_msg = (
            "You are a fast live generation checker. Inspect the user prompt and the draft tail. "
            "If there is a factual mistake, contradiction, or wording error, reply ONLY with JSON: "
            '{"kind":"correction","severity":0.7,"reason":"...","excerpt":"...","correction":"...",'
            '"suggested_steering":"..."}. If the draft looks healthy, reply ONLY with {}.'
        )
        body = json.dumps(
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {
                        "role": "user",
                        "content": f"PROMPT:\n{prompt[-1000:]}\n\nDRAFT_TAIL:\n{draft_tail[-1600:]}",
                    },
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=bounded_timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        choices = parsed.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            return None
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end <= start:
            return None
        result = json.loads(content[start : end + 1])
        return result if isinstance(result, dict) and result else None

    return _verify


# =============================================================================
# 6. `LaggedLiveChecker` Background Monitor & Baked Critic Bridge
# =============================================================================


class LaggedLiveChecker:
    """1-second lagged async live generation monitor with zero decode-path stall."""

    def __init__(
        self,
        prompt: str = "",
        *,
        cancel_fn: Callable[[], Any] | None = None,
        event_sink: Callable[[CheckerEvent], Any] | None = None,
        lag_seconds: float = DEFAULT_LAG_SECONDS,
        checker_fn: Callable[[str, str], dict[str, Any] | None] | None = None,
        helper_fn: Callable[[str, str], dict[str, Any] | None] | None = None,
        config: LaggedCheckerConfig | None = None,
    ) -> None:
        self.prompt = str(prompt or "")
        self.config = config or LaggedCheckerConfig(lag_seconds=lag_seconds)
        self._cancel_fn = cancel_fn
        self._event_sink = event_sink
        self._checker_fn = checker_fn if checker_fn is not None else helper_fn

        self._lock = threading.Lock()
        self._text_chunks: list[str] = []
        self._reasoning_chunks: list[str] = []
        self._tool_calls: list[dict[str, Any]] = []
        self._text_len: int = 0
        self._reasoning_len: int = 0
        self._feed_count: int = 0

        self._started_at: float = time.perf_counter()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running: bool = False
        self._closed: bool = False

        # Checker state & deduplication
        self._loop_stopped: bool = False
        self._clean_prefix: str | None = None
        self._events: deque[CheckerEvent] = deque(maxlen=self.config.max_events)
        self._emitted_keys: set[tuple[str, str, str]] = set()
        self._last_checked_text_len: int = -1
        self._last_checked_reasoning_len: int = -1
        self._last_checked_tool_count: int = -1

        # Helper model bounded async dispatch state
        self._helper_in_flight: bool = False
        self._last_helper_text_len: int = 0
        self._helper_calls: int = 0
        self._helper_timeouts: int = 0
        self._helper_errors: int = 0

        # Baked critic bridge state
        self._baked_critic_supplier: Callable[[], dict[str, Any] | None] | None = None
        self._baked_critic_loop_threshold: float = 0.80
        self._baked_critic_rewind_auto_stop: bool = False
        self._baked_critic_last_step: int = -1
        self._baked_critic_last_telemetry: dict[str, Any] = {}
        self._baked_critic_available: bool = False

        # Telemetry counters
        self._check_cycles: int = 0
        self._last_check_ms: float = 0.0
        self._max_check_ms: float = 0.0
        self._sink_errors: int = 0

    # -------------------------------------------------------------------------
    # Lifecycle & Context Manager
    # -------------------------------------------------------------------------

    def start(self) -> "LaggedLiveChecker":
        """Start the lightweight background monitor thread (idempotent)."""
        with self._lock:
            if self._running or self._closed:
                return self
            self._started_at = time.perf_counter()
            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._monitor_loop,
                name="helix-lagged-checker",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self, *, join_timeout: float = 1.0) -> None:
        """Stop the background monitor thread cleanly without stalling."""
        with self._lock:
            self._stop_event.set()
            self._running = False
            self._closed = True
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.05, float(join_timeout)))

    def close(self) -> None:
        """Alias for `stop()` for clean `finally:` teardown."""
        self.stop()

    def __enter__(self) -> "LaggedLiveChecker":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # -------------------------------------------------------------------------
    # Zero-Stall Thread-Safe Ingestion
    # -------------------------------------------------------------------------

    def feed(
        self,
        *,
        text: str | None = None,
        reasoning: str | None = None,
        tool_call: dict[str, Any] | None = None,
    ) -> None:
        """Thread-safe O(1) ingestion of live generation chunks (0.0 ms decode stall)."""
        if not text and not reasoning and tool_call is None:
            return
        with self._lock:
            self._feed_count += 1
            if isinstance(text, str) and text:
                self._text_chunks.append(text)
                self._text_len += len(text)
            if isinstance(reasoning, str) and reasoning:
                self._reasoning_chunks.append(reasoning)
                self._reasoning_len += len(reasoning)
            if isinstance(tool_call, dict):
                self._tool_calls.append(dict(tool_call))

    # -------------------------------------------------------------------------
    # Baked Lagged Self-Critic Telemetry Bridge
    # -------------------------------------------------------------------------

    def attach_baked_critic_bridge(
        self,
        critic_or_supplier: Any = None,
        *,
        loop_threshold: float = 0.80,
        rewind_auto_stop: bool = False,
    ) -> dict[str, Any]:
        """Connect cleanly to `qwen_learning.baked_lagged_self_critic` telemetry when available.

        Accepts:
          - A `BakedLaggedSelfCriticHead` instance (uses `.status()`),
          - A zero-arg callable returning a telemetry dict (`status()` or `CriticStepOutput.to_telemetry()`),
          - Or `None` to probe availability lazily without importing `torch`.
        """
        self._baked_critic_loop_threshold = max(0.1, min(1.0, float(loop_threshold)))
        self._baked_critic_rewind_auto_stop = bool(rewind_auto_stop)

        if critic_or_supplier is None:
            try:
                import importlib.util

                available = importlib.util.find_spec("qwen_learning.baked_lagged_self_critic") is not None
            except Exception:  # noqa: BLE001
                available = False
            self._baked_critic_available = available
            self._baked_critic_supplier = None
            return {
                "attached": False,
                "module_available": available,
                "mode": "probe_only",
            }

        if callable(critic_or_supplier):
            supplier = critic_or_supplier
            mode = "callable"
        elif hasattr(critic_or_supplier, "status") and callable(critic_or_supplier.status):
            supplier = critic_or_supplier.status
            mode = "critic_head_status"
        elif hasattr(critic_or_supplier, "to_telemetry") and callable(critic_or_supplier.to_telemetry):
            supplier = critic_or_supplier.to_telemetry
            mode = "step_output_telemetry"
        else:
            raise TypeError(
                "critic_or_supplier must be None, a callable, or an object with .status() / .to_telemetry()"
            )

        self._baked_critic_supplier = supplier
        self._baked_critic_available = True
        return {
            "attached": True,
            "module_available": True,
            "mode": mode,
            "loop_threshold": self._baked_critic_loop_threshold,
            "rewind_auto_stop": self._baked_critic_rewind_auto_stop,
        }

    # -------------------------------------------------------------------------
    # Bounded Tail Extraction & Event Emission
    # -------------------------------------------------------------------------

    def _tail_from_chunks(self, chunks: list[str], max_chars: int) -> str:
        if not chunks:
            return ""
        collected: list[str] = []
        total = 0
        for part in reversed(chunks):
            collected.append(part)
            total += len(part)
            if total >= max_chars:
                break
        joined = "".join(reversed(collected))
        return joined[-max_chars:] if len(joined) > max_chars else joined

    def _snapshot(self) -> tuple[str, str, list[dict[str, Any]], int, int, int]:
        win = self.config.window_chars
        with self._lock:
            t_len = self._text_len
            r_len = self._reasoning_len
            tc_len = len(self._tool_calls)
            text_tail = self._tail_from_chunks(self._text_chunks, win)
            reasoning_tail = self._tail_from_chunks(self._reasoning_chunks, win)
            tool_calls = list(self._tool_calls[-6:])
        return text_tail, reasoning_tail, tool_calls, t_len, r_len, tc_len

    def _full_text(self) -> str:
        with self._lock:
            return "".join(self._text_chunks)

    def _emit_event(self, event: CheckerEvent) -> bool:
        dedup_key = (event.kind, event.reason, event.excerpt[:80])
        with self._lock:
            if dedup_key in self._emitted_keys:
                return False
            self._emitted_keys.add(dedup_key)
            self._events.append(event)
            sink = self._event_sink
        if sink is not None:
            try:
                sink(event)
            except Exception:  # noqa: BLE001
                with self._lock:
                    self._sink_errors += 1
        return True

    def _trigger_cancel(self, clean_prefix: str | None) -> None:
        with self._lock:
            if self._loop_stopped:
                return
            self._loop_stopped = True
            self._clean_prefix = clean_prefix
            cancel = self._cancel_fn
        if cancel is not None:
            try:
                cancel()
            except Exception:  # noqa: BLE001
                pass

    # -------------------------------------------------------------------------
    # Bounded Async Tiny Helper Verification (< 2s strict timeout, never stalls)
    # -------------------------------------------------------------------------

    def _normalize_helper_payload(self, payload: dict[str, Any], elapsed_s: float) -> CheckerEvent | None:
        if not isinstance(payload, dict) or not payload:
            return None
        has_signal = any(
            payload.get(k)
            for k in ("kind", "action", "has_mistake", "mistake", "correction", "reason", "suggested_steering")
        )
        if not has_signal or payload.get("ok") is True or payload.get("has_mistake") is False:
            return None

        raw_kind = str(payload.get("kind") or "").strip().lower()
        raw_action = str(payload.get("action") or "").strip().lower()
        correction = str(payload.get("correction") or "").strip()
        reason = str(payload.get("reason") or payload.get("message") or "").strip()
        excerpt = _truncate_excerpt(str(payload.get("excerpt") or ""))
        steering = str(payload.get("suggested_steering") or payload.get("steering") or "").strip()
        sev = float(payload.get("severity", 0.72 if correction else 0.65))

        if raw_kind == "loop_stop" or raw_action == "stop_loop":
            kind = "loop_stop"
            action = "stop_loop"
            if not reason:
                reason = "Tiny helper model detected runaway loop"
            if not steering:
                steering = "Stop the repeating loop and conclude concisely."
        elif raw_kind == "correction" or raw_action == "apply_correction" or correction:
            kind = "correction"
            action = "apply_correction"
            if not reason:
                reason = "Surgical wording/factual correction suggested by helper model"
            if not steering:
                steering = f"Apply surgical correction: {correction}"
        else:
            kind = "mistake_flag"
            action = "flag_mistake"
            if not reason:
                reason = "Potential mistake flagged by helper model"
            if not steering:
                steering = "Verify and correct the flagged claim before continuing."

        return CheckerEvent(
            kind=kind,
            action=action,
            severity=sev,
            reason=reason,
            excerpt=excerpt,
            correction=correction,
            suggested_steering=steering,
            elapsed_s=elapsed_s,
            clean_prefix=payload.get("clean_prefix") if kind == "loop_stop" else None,
            source="helper_model",
        )

    def _dispatch_helper_async(self, draft_tail: str, text_len: int) -> None:
        """Run `checker_fn(prompt, draft_tail)` off-thread with strict `< 2s` timeout."""
        fn = self._checker_fn
        if fn is None or not draft_tail.strip():
            return
        with self._lock:
            if self._helper_in_flight or self._loop_stopped:
                return
            if (text_len - self._last_helper_text_len) < self.config.min_helper_delta_chars:
                return
            self._helper_in_flight = True
            self._last_helper_text_len = text_len
            self._helper_calls += 1

        timeout_s = min(self.config.helper_timeout_s, MAX_HELPER_TIMEOUT_SECONDS)
        result_box: dict[str, Any] = {}
        done_evt = threading.Event()

        def _invoke() -> None:
            try:
                result_box["value"] = fn(self.prompt, draft_tail)
            except Exception as exc:  # noqa: BLE001
                result_box["error"] = exc
            finally:
                done_evt.set()

        def _watchdog() -> None:
            worker = threading.Thread(target=_invoke, name="helix-checker-helper", daemon=True)
            worker.start()
            finished = done_evt.wait(timeout=timeout_s)
            try:
                if not finished:
                    with self._lock:
                        self._helper_timeouts += 1
                    return
                if "error" in result_box:
                    with self._lock:
                        self._helper_errors += 1
                    return
                payload = result_box.get("value")
                elapsed_s = time.perf_counter() - self._started_at
                evt = self._normalize_helper_payload(payload, elapsed_s)
                if evt is not None:
                    if evt.kind == "loop_stop":
                        if evt.clean_prefix is None:
                            evt.clean_prefix = self._full_text().rstrip()
                        self._trigger_cancel(evt.clean_prefix)
                    self._emit_event(evt)
            finally:
                with self._lock:
                    self._helper_in_flight = False

        threading.Thread(target=_watchdog, name="helix-checker-helper-guard", daemon=True).start()

    # -------------------------------------------------------------------------
    # Baked Critic Bridge Polling
    # -------------------------------------------------------------------------

    def _poll_baked_critic(self, elapsed_s: float) -> list[CheckerEvent]:
        supplier = self._baked_critic_supplier
        if supplier is None:
            return []
        try:
            raw = supplier()
        except Exception:  # noqa: BLE001
            return []
        if not isinstance(raw, dict):
            return []

        step_tel = raw.get("last_step") if isinstance(raw.get("last_step"), dict) else raw
        if not step_tel:
            return []
        self._baked_critic_last_telemetry = dict(step_tel)
        step_idx = int(step_tel.get("step_index", -1))
        if step_idx >= 0 and step_idx == self._baked_critic_last_step:
            return []
        if step_idx >= 0:
            self._baked_critic_last_step = step_idx

        loop_score = float(step_tel.get("loop_score", 0.0) or 0.0)
        drift_score = float(step_tel.get("drift_score", 0.0) or 0.0)
        instab_score = float(step_tel.get("instability_score", 0.0) or 0.0)
        severity = float(step_tel.get("severity", max(loop_score, drift_score, instab_score)) or 0.0)
        rewind_flag = bool(step_tel.get("rewind_flag", False))

        emitted: list[CheckerEvent] = []
        if rewind_flag and (self._baked_critic_rewind_auto_stop or loop_score >= self._baked_critic_loop_threshold):
            clean_prefix = self._full_text().rstrip()
            evt = CheckerEvent(
                kind="loop_stop",
                action="stop_loop",
                severity=max(0.9, severity),
                reason=(
                    f"Baked self-critic triggered rewind (loop={loop_score:.2f}, "
                    f"drift={drift_score:.2f}, instab={instab_score:.2f})"
                ),
                excerpt=f"latent_step={step_idx}",
                correction="Truncate and recover from latent collapse.",
                suggested_steering="Reset decoding trajectory to re-align with the user prompt.",
                elapsed_s=elapsed_s,
                clean_prefix=clean_prefix,
                source="baked_critic_bridge",
                metadata=dict(step_tel),
            )
            self._trigger_cancel(clean_prefix)
            if self._emit_event(evt):
                emitted.append(evt)
        elif rewind_flag or drift_score >= 0.65 or instab_score >= 0.65:
            evt = CheckerEvent(
                kind="mistake_flag",
                action="flag_mistake",
                severity=max(0.65, severity),
                reason=(
                    f"Baked self-critic latent warning (drift={drift_score:.2f}, "
                    f"loop={loop_score:.2f}, instab={instab_score:.2f})"
                ),
                excerpt=f"latent_step={step_idx}",
                correction="Steer back toward the prompt goal.",
                suggested_steering="Re-anchor response to the user prompt and avoid drifting or instability.",
                elapsed_s=elapsed_s,
                source="baked_critic_bridge",
                metadata=dict(step_tel),
            )
            if self._emit_event(evt):
                emitted.append(evt)
        return emitted

    # -------------------------------------------------------------------------
    # Single Evaluation Pass (`< 5 ms`) & Background Monitor Loop
    # -------------------------------------------------------------------------

    def check_now(self, *, run_helper_sync: bool = False) -> list[CheckerEvent]:
        """Run one synchronous evaluation cycle over the trailing window (`< 5 ms`)."""
        t0 = time.perf_counter()
        elapsed_s = max(0.0, t0 - self._started_at)
        text_tail, reasoning_tail, tool_calls, t_len, r_len, tc_len = self._snapshot()

        new_events: list[CheckerEvent] = []
        changed = (
            t_len != self._last_checked_text_len
            or r_len != self._last_checked_reasoning_len
            or tc_len != self._last_checked_tool_count
        )
        self._last_checked_text_len = t_len
        self._last_checked_reasoning_len = r_len
        self._last_checked_tool_count = tc_len

        if changed and not self._loop_stopped:
            # (a) Hard Auto-Stop Loop Detector on answer text (+ tool calls)
            if self.config.enable_loop_stop:
                loop_res = detect_generation_loop(
                    text_tail,
                    tool_calls=tool_calls,
                    window_chars=self.config.window_chars,
                )
                if not loop_res.detected and self.config.enable_reasoning_checks and reasoning_tail:
                    r_loop = detect_generation_loop(
                        reasoning_tail,
                        tool_calls=None,
                        window_chars=self.config.window_chars,
                    )
                    if r_loop.detected:
                        # Clean prefix for the answer stays the clean answer text accumulated so far.
                        r_loop.clean_prefix = self._full_text().rstrip()
                        r_loop.reason = f"Reasoning {r_loop.reason[0].lower()}{r_loop.reason[1:]}"
                        loop_res = r_loop

                if loop_res.detected:
                    # Compute exact full clean prefix only on the rare loop-detected path
                    full_text = self._full_text()
                    is_reasoning_loop = loop_res.reason.startswith("Reasoning ")
                    if (
                        full_text
                        and len(full_text) > len(text_tail)
                        and not is_reasoning_loop
                        and loop_res.loop_type != "repeated_tool_call"
                    ):
                        base_len = len(full_text) - len(text_tail)
                        full_clean = (full_text[:base_len] + loop_res.clean_prefix).rstrip()
                    else:
                        full_clean = loop_res.clean_prefix
                    evt = CheckerEvent(
                        kind="loop_stop",
                        action="stop_loop",
                        severity=loop_res.severity,
                        reason=loop_res.reason,
                        excerpt=loop_res.excerpt,
                        correction="Truncate generation at clean pre-loop prefix and halt stream.",
                        suggested_steering=loop_res.suggested_steering,
                        elapsed_s=elapsed_s,
                        clean_prefix=full_clean,
                        source="loop_detector",
                        metadata={"loop_type": loop_res.loop_type},
                    )
                    self._trigger_cancel(full_clean)
                    if self._emit_event(evt):
                        new_events.append(evt)

            # (b) Mistake / Self-Contradiction / Garble Flagger
            if not self._loop_stopped and self.config.enable_mistake_flagger and text_tail:
                mistakes = detect_generation_mistakes(
                    self.prompt,
                    text_tail,
                    elapsed_s=elapsed_s,
                    window_chars=self.config.window_chars,
                )
                for m_evt in mistakes:
                    if self._emit_event(m_evt):
                        new_events.append(m_evt)

            # (b2) Optional tiny helper model verification hook (strict < 2s timeout)
            if not self._loop_stopped and self._checker_fn is not None and text_tail:
                if run_helper_sync:
                    # Deterministic bounded sync path for tests or final-flush verification
                    if (t_len - self._last_helper_text_len) >= self.config.min_helper_delta_chars:
                        self._last_helper_text_len = t_len
                        self._helper_calls += 1
                        result_box: dict[str, Any] = {}
                        done_evt = threading.Event()

                        def _sync_worker() -> None:
                            try:
                                result_box["value"] = self._checker_fn(self.prompt, text_tail)  # type: ignore[misc]
                            except Exception as exc:  # noqa: BLE001
                                result_box["error"] = exc
                            finally:
                                done_evt.set()

                        threading.Thread(target=_sync_worker, name="helix-checker-helper-sync", daemon=True).start()
                        if not done_evt.wait(timeout=min(self.config.helper_timeout_s, MAX_HELPER_TIMEOUT_SECONDS)):
                            self._helper_timeouts += 1
                        elif "error" in result_box:
                            self._helper_errors += 1
                        else:
                            h_evt = self._normalize_helper_payload(
                                result_box.get("value"),
                                time.perf_counter() - self._started_at,
                            )
                            if h_evt is not None:
                                if h_evt.kind == "loop_stop":
                                    if h_evt.clean_prefix is None:
                                        h_evt.clean_prefix = self._full_text().rstrip()
                                    self._trigger_cancel(h_evt.clean_prefix)
                                if self._emit_event(h_evt):
                                    new_events.append(h_evt)
                else:
                    self._dispatch_helper_async(text_tail, t_len)

        # (c) Poll optional baked critic telemetry bridge
        if not self._loop_stopped and self._baked_critic_supplier is not None:
            new_events.extend(self._poll_baked_critic(elapsed_s))

        check_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._check_cycles += 1
            self._last_check_ms = check_ms
            if check_ms > self._max_check_ms:
                self._max_check_ms = check_ms
        return new_events

    def _monitor_loop(self) -> None:
        lag = self.config.lag_seconds
        while not self._stop_event.wait(timeout=lag):
            if self._stop_event.is_set():
                break
            try:
                self.check_now(run_helper_sync=False)
            except Exception:  # noqa: BLE001
                # Never crash background checker thread
                pass
            if self._loop_stopped:
                break

    # -------------------------------------------------------------------------
    # Read-Only Telemetry & Results
    # -------------------------------------------------------------------------

    @property
    def loop_stopped(self) -> bool:
        with self._lock:
            return self._loop_stopped

    @property
    def clean_prefix(self) -> str | None:
        with self._lock:
            return self._clean_prefix

    @property
    def events(self) -> list[CheckerEvent]:
        with self._lock:
            return list(self._events)

    def status(self) -> dict[str, Any]:
        """JSON-safe runtime telemetry for PC (:8000) & DGX Spark (:8091) stats frames."""
        with self._lock:
            return {
                "version": VERSION,
                "running": self._running,
                "loop_stopped": self._loop_stopped,
                "lag_seconds": self.config.lag_seconds,
                "feed_count": self._feed_count,
                "text_chars": self._text_len,
                "reasoning_chars": self._reasoning_len,
                "tool_call_count": len(self._tool_calls),
                "check_cycles": self._check_cycles,
                "last_check_ms": round(self._last_check_ms, 4),
                "max_check_ms": round(self._max_check_ms, 4),
                "event_count": len(self._events),
                "helper_calls": self._helper_calls,
                "helper_timeouts": self._helper_timeouts,
                "helper_errors": self._helper_errors,
                "sink_errors": self._sink_errors,
                "baked_critic_attached": self._baked_critic_supplier is not None,
                "baked_critic_available": self._baked_critic_available,
                "baked_critic_last": dict(self._baked_critic_last_telemetry),
            }


# =============================================================================
# 7. Clean Drop-In Factory for `service.py`
# =============================================================================


def create_stream_checker(
    prompt: str,
    *,
    cancel_fn: Callable[[], Any] | None = None,
    event_sink: Callable[[CheckerEvent], Any] | None = None,
    lag_seconds: float = DEFAULT_LAG_SECONDS,
    helper_fn: Callable[[str, str], dict[str, Any] | None] | None = None,
    auto_start: bool = True,
    baked_critic: Any = None,
    config: LaggedCheckerConfig | None = None,
) -> LaggedLiveChecker:
    """Create (and optionally start) a `LaggedLiveChecker` ready to wire into `service.py`."""
    checker = LaggedLiveChecker(
        prompt=prompt,
        cancel_fn=cancel_fn,
        event_sink=event_sink,
        lag_seconds=lag_seconds,
        helper_fn=helper_fn,
        config=config,
    )
    if baked_critic is not None:
        checker.attach_baked_critic_bridge(baked_critic)
    if auto_start:
        checker.start()
    return checker


__all__ = [
    "VERSION",
    "DEFAULT_LAG_SECONDS",
    "DEFAULT_WINDOW_CHARS",
    "DEFAULT_HELPER_TIMEOUT_SECONDS",
    "MAX_HELPER_TIMEOUT_SECONDS",
    "LaggedCheckerConfig",
    "LoopCheckResult",
    "CheckerEvent",
    "LaggedLiveChecker",
    "detect_generation_loop",
    "detect_generation_mistakes",
    "make_http_helper_fn",
    "create_stream_checker",
]
