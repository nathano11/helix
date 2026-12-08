"""Learned tool-selection policy: a measured preference, never a gate.

The harness gives the model a small set of control tools (harness_* schemas
plus any agent-declared ext_* tools). This module learns which of them actually
worked for a kind of request, from measured outcomes only, and can offer one
line of preference back to the model loop. It cannot block a tool, cannot
change a schema, and never claims that a tool's output is verified.

What is learned
---------------
A deterministic prompt-intent bucket (search_web, memory, tuning, grading,
quantum, goals, exec_terminal, http_browse, docs, learned, extensions,
math_factor, vision, none) is extracted with explicit keyword tables and a few
shape features (length, question shape, slash commands, mentioned tool names).
No model call, no randomness. For each (bucket, tool) pair the store keeps an
observation count, a decaying score and the last update time. The score moves
only on measured outcomes:

    verified  +2.0   an independently verified receipt covered this tool run
    useful    +1.0   the tool returned a result and the run did not verify
    error     -0.5   the tool returned an error dict
    denied     0.0   the operator/exec bridge denied the call
    refused    0.0   the model or the bridge refused the call

On every observation the observed bucket's counts and scores are multiplied by
DECAY (0.98) so an old preference fades; counts and scores are capped, and the
store is bounded in buckets, tools and bytes. Missing or corrupt state reads as
empty (health() reports the corruption) and is replaced by the next
observation.

When is a preference offered
----------------------------
choose() returns a tool only when it is in the caller's available list, has at
least MIN_EVIDENCE observations and beats the runner-up by a margin (strictly
better, and either at least MIN_MARGIN_SCORE or more than MARGIN_RATIO times
the runner-up). Otherwise it returns None. hint() renders one bounded advisory
line. The model may always choose any available tool: the hint is evidence for
the prompt, not a gate, and every tool result stays untrusted context.

Toggles
-------
Gated by the central settings registry setting "tool_policy" when
qwen_learning.settings is importable, else by HELIX_TOOL_POLICY
(off/0/false/no disables). Default ON, but with no measurements the policy
returns nothing. All imports are lazy so the model loop can always fall back.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path

_STORE_LOCK = threading.Lock()

VERSION = 1
STATE_FILE = "tool-policy.json"
ENV_SWITCH = "HELIX_TOOL_POLICY"
SETTING_NAME = "tool_policy"
DEFAULT_ENABLED = True

# ---- evidence rules (small, explicit, documented) -------------------------
MIN_EVIDENCE = 4
MIN_MARGIN_SCORE = 3.0
MARGIN_RATIO = 1.1
DECAY = 0.98
OUTCOME_WEIGHTS = {"useful": 1.0, "verified": 2.0, "error": -0.5,
                   "denied": 0.0, "refused": 0.0}
OUTCOMES = tuple(OUTCOME_WEIGHTS)

# ---- hard bounds: this is a preference store, not a database --------------
MAX_BUCKETS = 24
MAX_TOOLS_PER_BUCKET = 64
MAX_EVIDENCE = 250.0
MAX_SCORE = 500.0
MAX_TOTAL_OBSERVATIONS = 1_000_000
MAX_STATE_BYTES = 512 * 1024
MAX_FEATURE_CHARS = 20_000
MAX_PROMPT_REPORT_CHARS = 80
MAX_AVAILABLE_TOOLS = 128
MAX_SUMMARY_TOP = 5
MAX_HINT_CHARS = 240

BUCKET_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
TOOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,63}$")

# Priority order only breaks ties between equally-matching buckets; it is
# explicit and deterministic. "none" means no bucket matched.
BUCKET_ORDER = ("quantum", "math_factor", "search_web", "memory", "tuning",
                "grading", "http_browse", "exec_terminal", "docs", "learned",
                "extensions", "goals", "vision", "coding", "media", "frontier",
                "company")
BUCKETS = BUCKET_ORDER + ("none",)

# Each keyword is a tuple of lowercase tokens: a one-token keyword matches a
# whole token, a longer keyword matches a whole token sequence. Hyphens,
# slashes and punctuation are normalized to spaces before matching, so
# "self-tune" matches ("self", "tune").
BUCKET_KEYWORDS = {
    "quantum": (("quantum",), ("shor",), ("qubit",), ("qubits",),
                ("grover",), ("qiskit",), ("period", "finding"),
                ("shor", "cost"), ("shor", "algorithm"),
                ("quantum", "cost")),
    "math_factor": (("factor",), ("factors",), ("factorization",),
                    ("factorisation",), ("factorize",), ("factoring",),
                    ("semiprime",), ("semiprimes",), ("prime",), ("primes",),
                    ("primality",), ("minimize",), ("minimization",),
                    ("numeric", "pattern"), ("pattern", "fit"), ("fit",),
                    ("optimization",), ("optimisation",)),
    "search_web": (("search",), ("searxng",), ("google",), ("internet",),
                   ("web",), ("news",), ("web", "search"),
                   ("search", "the", "web"), ("look", "up"), ("lookup",),
                   ("latest",), ("online",), ("find", "online"),
                   ("current", "events")),
    "memory": (("memory",), ("memories",), ("remember",), ("remembered",),
               ("recall",), ("forget",), ("memory", "search"),
               ("search", "memory"), ("search", "my", "memory"),
               ("my", "memory"), ("memory", "pick"), ("memory", "note"),
               ("note", "that"), ("store", "a", "note"),
               ("remember", "this")),
    "tuning": (("tune",), ("tuning",), ("tuned",), ("self", "tune"),
               ("knob",), ("knobs",), ("max_a",), ("max", "a"),
               ("factor_base",), ("factor", "base"), ("siqs",), ("ecm",),
               ("adaptive",), ("parameter", "knob")),
    "grading": (("grade",), ("grades",), ("grading",), ("label",),
                ("labels",), ("labeled",), ("labelled",), ("feedback",),
                ("good", "or", "bad")),
    "http_browse": (("http",), ("https",), ("url",), ("urls",), ("fetch",),
                    ("browse",), ("browser",), ("webpage",), ("website",),
                    ("page",), ("endpoint",), ("curl",), ("web", "page")),
    "exec_terminal": (("terminal",), ("shell",), ("bash",), ("powershell",),
                      ("console",), ("subprocess",), ("run", "command"),
                      ("run", "a", "command"), ("run", "the", "command"),
                      ("shell", "command"), ("execute", "a", "command"),
                      ("ls",), ("cmd",), ("sudo",), ("cli",)),
    "docs": (("doc",), ("docs",), ("documentation",), ("readme",),
             ("api", "md"), ("features", "md"), ("manual",),
             ("harness", "doc"), ("harness", "docs"), ("tool", "doc"),
             ("tool", "docs")),
    "learned": (("learned",), ("ledger",), ("artifact",), ("artifacts",),
                ("learning", "state"), ("learned", "artifacts"),
                ("learned", "ledger")),
    "extensions": (("extension",), ("extensions",), ("skill",), ("skills",),
                   ("panel",), ("panels",), ("declare", "a", "tool"),
                   ("tool_define",), ("ui", "panel"), ("save", "a", "skill")),
    "goals": (("goal",), ("goals",), ("roadmap",), ("long", "term"),
              ("create", "a", "goal"), ("list", "goals")),
    "vision": (("camera",), ("cameras",), ("vision",), ("screenshot",),
               ("webcam",), ("frame",), ("image",), ("picture",),
               ("observe",), ("attention", "server"), ("look", "at"),
               ("what", "do", "you", "see")),
    "coding": (("coding",), ("code", "bench"), ("coding", "bench"),
               ("coding_bench",), ("selftest",), ("benchmark",),
               ("benchmarks",), ("sandbox",), ("unit", "test"), ("pytest",)),
    "media": (("comfyui",), ("comfy",), ("workflow", "json"), ("txt2img",),
              ("img2img",), ("upscale",), ("musicgen",), ("render",),
              ("video",), ("audio",), ("diffusion",), ("sd15",), ("sdxl",)),
    "frontier": (("mersenne",), ("lucas", "lehmer"), ("ibdwt",), ("ecpp",),
                 ("gnfs",), ("spsc",), ("lanczos",), ("frontier",),
                 ("certificate",)),
    "company": (("company",), ("worker",), ("workers",), ("roster",),
                ("delegate",), ("delegation",), ("mailbox",), ("assign",),
                ("hierarchy",), ("boss",)),
}

QUESTION_STARTS = frozenset((
    "what", "how", "why", "when", "where", "which", "who", "whom", "whose",
    "can", "could", "should", "would", "is", "are", "do", "does", "did", "will",
))
SLASH_RE = re.compile(r"(?<![\w/])/([a-z][a-z0-9_-]{0,31})")
TOOL_MENTION_RE = re.compile(r"\b((?:harness|ext|solve)_[a-z0-9_]{1,48})\b")
MAX_SLASH_COMMANDS = 8
MAX_MENTIONED_TOOLS = 8


# ---- settings gate --------------------------------------------------------
def _env_enabled():
    raw = os.environ.get(ENV_SWITCH)
    if raw is None:
        return DEFAULT_ENABLED
    return raw.strip().lower() not in ("off", "0", "false", "no", "disabled")


def enabled(state_dir=None):
    """Effective tool-policy switch: settings override > env > default on.

    The settings import is lazy and the env fallback keeps older state dirs
    working when the registry module is not installed yet. Never raises."""
    try:
        from .settings import enabled as settings_enabled
    except (ImportError, AttributeError):
        return _env_enabled()
    try:
        return bool(settings_enabled(SETTING_NAME, state_dir))
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return _env_enabled()


# ---- prompt-intent features (deterministic, no model, no randomness) ------
def _bounded_text(prompt):
    if type(prompt) is not str:
        raise ValueError("prompt must be text")
    return prompt[:MAX_FEATURE_CHARS]


def _normalized(text):
    # Keep [a-z0-9_] tokens; turn everything else (hyphen, slash, colon,
    # punctuation) into spaces so "self-tune", "max_a", "https://x" are
    # matched token-wise and deterministically.
    return " " + re.sub(r"[^a-z0-9_]+", " ", text.lower()).strip() + " "


def _has_phrase(normalized, keyword):
    return (" " + " ".join(keyword) + " ") in normalized


def features(prompt):
    """Deterministic intent buckets and shape features for one prompt.

    Returns {"primary": bucket, "buckets": [matching buckets in priority
    order], "scores": {bucket: hits}, "length": n, "is_question": bool,
    "slash_commands": [...], "mentioned_tools": [...]}. Matching is explicit
    keyword tables only: no model call, no randomness, no network.
    """
    text = _bounded_text(prompt)
    normalized = _normalized(text)
    token_set = set(normalized.split())
    scores = {}
    for bucket, keywords in BUCKET_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if len(keyword) == 1:
                if keyword[0] in token_set:
                    score += 1
            elif _has_phrase(normalized, keyword):
                score += 1
        if score:
            scores[bucket] = score
    primary = "none"
    if scores:
        rank = {name: index for index, name in enumerate(BUCKET_ORDER)}
        primary = max(scores, key=lambda name: (scores[name], -rank[name]))
    tokens = normalized.split()
    slash_commands, mentioned_tools = [], []
    for match in SLASH_RE.findall(text.lower()):
        command = "/" + match
        if command not in slash_commands:
            slash_commands.append(command)
        if len(slash_commands) >= MAX_SLASH_COMMANDS:
            break
    for match in TOOL_MENTION_RE.findall(text.lower()):
        if match not in mentioned_tools:
            mentioned_tools.append(match)
        if len(mentioned_tools) >= MAX_MENTIONED_TOOLS:
            break
    return {"primary": primary,
            "buckets": [name for name in BUCKET_ORDER if name in scores],
            "scores": scores,
            "length": len(prompt),
            "is_question": (text.rstrip().endswith("?") or
                            bool(tokens) and tokens[0] in QUESTION_STARTS),
            "slash_commands": slash_commands,
            "mentioned_tools": mentioned_tools}


def bucket_for(prompt):
    """The single deterministic intent bucket for a prompt ("none" if unknown)."""
    return features(prompt)["primary"]


# ---- bounded persistence --------------------------------------------------
def _state_path(state_dir):
    if state_dir is None:
        return None
    try:
        base = Path(state_dir)
    except (TypeError, ValueError):
        return None
    return base / STATE_FILE


def _empty_store():
    return {"version": VERSION, "buckets": {},
            "totals": {"observations": 0, "updated_at": 0}}


def _bounded_number(value, low, high):
    if type(value) not in (int, float):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return max(low, min(high, number))


def _normalize_store(payload):
    store = _empty_store()
    raw_buckets = payload.get("buckets") if isinstance(payload, dict) else None
    if isinstance(raw_buckets, dict):
        for bucket, tools in list(raw_buckets.items())[:MAX_BUCKETS]:
            if type(bucket) is not str or BUCKET_RE.match(bucket) is None:
                continue
            if not isinstance(tools, dict):
                continue
            clean = {}
            for tool, stat in list(tools.items())[:MAX_TOOLS_PER_BUCKET]:
                if type(tool) is not str or TOOL_RE.match(tool) is None:
                    continue
                if not isinstance(stat, dict):
                    continue
                observations = _bounded_number(stat.get("observations"), 0.0, MAX_EVIDENCE)
                score = _bounded_number(stat.get("score"), -MAX_SCORE, MAX_SCORE)
                last_at = _bounded_number(stat.get("last_at"), 0.0, 10 ** 12)
                if observations is None or score is None:
                    continue
                clean[tool] = {"observations": round(observations, 4),
                               "score": round(score, 4),
                               "last_at": int(last_at or 0)}
            if clean:
                store["buckets"][bucket] = clean
    totals = payload.get("totals") if isinstance(payload, dict) else None
    if isinstance(totals, dict):
        observations = _bounded_number(totals.get("observations"), 0.0,
                                       MAX_TOTAL_OBSERVATIONS)
        updated_at = _bounded_number(totals.get("updated_at"), 0.0, 10 ** 12)
        store["totals"] = {"observations": int(observations or 0),
                           "updated_at": int(updated_at or 0)}
    return store


def _read_store(state_dir):
    """(store, corrupt). Missing is normal; unreadable is reported, never raised."""
    path = _state_path(state_dir)
    if path is None:
        return _empty_store(), False
    try:
        if not path.is_file():
            return _empty_store(), False
        with path.open("rb") as stream:
            raw = stream.read(MAX_STATE_BYTES + 1)
        if len(raw) > MAX_STATE_BYTES:
            return _empty_store(), True
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return _empty_store(), True
    if not isinstance(payload, dict) or payload.get("version") != VERSION:
        return _empty_store(), True
    return _normalize_store(payload), False


def _write_store(state_dir, store):
    path = _state_path(state_dir)
    if path is None:
        raise ValueError("a state directory is required")
    payload = json.dumps(store, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    if len(payload) > MAX_STATE_BYTES:
        raise ValueError("tool-policy state exceeds the byte limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".tool-policy-", suffix=".tmp",
                                         dir=str(path.parent))
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            Path(temporary).unlink(missing_ok=True)
        except OSError:
            pass


def _audit(state_dir, event, detail):
    """Append one policy-audit event; never raise (the trail is optional)."""
    try:
        from .audit import append_audit
    except (ImportError, AttributeError):
        return False
    try:
        return bool(append_audit(state_dir, event, detail))
    except Exception:  # noqa: BLE001 - the audit trail must never break a mutation
        return False


def _available_tools(available):
    if available is None:
        return []
    try:
        items = list(available)
    except TypeError as exc:
        raise ValueError("available must be an iterable of tool names") from exc
    names = []
    for item in items[:MAX_AVAILABLE_TOOLS]:
        if type(item) is not str or TOOL_RE.match(item) is None:
            continue
        if item not in names:
            names.append(item)
    return names


# ---- measured evidence ----------------------------------------------------
def observe(state_dir, prompt, tool, outcome):
    """Record one measured outcome for one (intent bucket, tool) pair.

    outcome must be "verified", "useful", "error", "denied" or "refused".
    Only measured outcomes belong here; nothing else may move the scores.
    Returns a small report. A disabled policy or an unwritable store reports
    recorded=False instead of raising so a model loop can never break on it.
    """
    bucket = bucket_for(prompt)
    if type(tool) is not str or TOOL_RE.match(tool) is None:
        raise ValueError("tool must be a bounded tool name")
    if type(outcome) is not str or outcome not in OUTCOME_WEIGHTS:
        raise ValueError("outcome must be one of " + ", ".join(OUTCOMES))
    if not enabled(state_dir):
        return {"recorded": False, "reason": "disabled",
                "bucket": bucket, "tool": tool[:MAX_PROMPT_REPORT_CHARS]}
    with _STORE_LOCK:
        store, corrupt = _read_store(state_dir)
        buckets = store["buckets"]
        tools = buckets.get(bucket)
        if tools is None:
            if len(buckets) >= MAX_BUCKETS:
                return {"recorded": False, "reason": "bucket_capacity_reached",
                        "bucket": bucket, "tool": tool}
            tools = buckets[bucket] = {}
        else:
            for stat in tools.values():
                stat["observations"] = round(min(MAX_EVIDENCE,
                                                 stat["observations"] * DECAY), 4)
                stat["score"] = round(max(-MAX_SCORE, min(MAX_SCORE,
                                                          stat["score"] * DECAY)), 4)
        if tool not in tools:
            if len(tools) >= MAX_TOOLS_PER_BUCKET:
                return {"recorded": False, "reason": "tool_capacity_reached",
                        "bucket": bucket, "tool": tool}
            tools[tool] = {"observations": 0.0, "score": 0.0, "last_at": 0}
        stat = tools[tool]
        stat["observations"] = round(min(MAX_EVIDENCE, stat["observations"] + 1.0), 4)
        stat["score"] = round(max(-MAX_SCORE, min(MAX_SCORE,
                                                  stat["score"] + OUTCOME_WEIGHTS[outcome])), 4)
        stat["last_at"] = int(time.time())
        store["totals"]["observations"] = min(MAX_TOTAL_OBSERVATIONS,
                                              store["totals"]["observations"] + 1)
        store["totals"]["updated_at"] = stat["last_at"]
        try:
            _write_store(state_dir, store)
        except (OSError, ValueError) as exc:
            return {"recorded": False, "reason": "store_unwritable",
                    "bucket": bucket, "tool": tool, "error": type(exc).__name__}
    _audit(state_dir, "tool_policy_observed",
           {"bucket": bucket, "tool": tool, "outcome": outcome,
            "observations": stat["observations"], "score": stat["score"]})
    return {"recorded": True, "bucket": bucket, "tool": tool,
            "outcome": outcome, "observations": stat["observations"],
            "score": stat["score"], "corrupt_state_replaced": corrupt}


def choose(state_dir, prompt, available):
    """The learned preference for this prompt among the available tools.

    Returns {"tool": name|None, "bucket": str, "confidence": float,
    "evidence": n, "source": "learned"|"none"}. A tool is returned only when
    it is available, has >= MIN_EVIDENCE observations and beats the runner-up
    by a margin; otherwise tool is None. Never a gate: this only advises.
    """
    bucket = bucket_for(prompt)
    empty = {"tool": None, "bucket": bucket, "confidence": 0.0,
             "evidence": 0.0, "source": "none"}
    if not enabled(state_dir):
        return empty
    names = _available_tools(available)
    if not names:
        return empty
    store, _corrupt = _read_store(state_dir)
    stats = store["buckets"].get(bucket, {})
    ranked = []
    for name in names:
        stat = stats.get(name)
        if not isinstance(stat, dict):
            continue
        observations = stat.get("observations", 0.0)
        score = stat.get("score", 0.0)
        if observations < MIN_EVIDENCE or score <= 0:
            continue
        ranked.append((score, observations, name))
    if not ranked:
        return empty
    ranked.sort(key=lambda item: (-item[0], item[2]))
    score, observations, tool = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
    if not (score > runner_up and
            ((score - runner_up) >= MIN_MARGIN_SCORE or score > MARGIN_RATIO * runner_up)):
        return empty
    confidence = round(max(0.0, min(1.0, (score - max(runner_up, 0.0)) / score)), 3)
    return {"tool": tool, "bucket": bucket, "confidence": confidence,
            "evidence": round(observations, 2), "source": "learned"}


def hint(state_dir, prompt, available):
    """One bounded advisory line for the harness-loop system message.

    Empty unless choose() has a measured, margin-passing preference. The text
    presents the value as measured preference, not as a gate, and reminds the
    model that tool results stay untrusted."""
    choice = choose(state_dir, prompt, available)
    if choice["tool"] is None:
        return ""
    evidence = choice["evidence"]
    if isinstance(evidence, float) and evidence.is_integer():
        evidence = int(evidence)
    line = (f"Measured preference for this request: {choice['tool']} "
            f"({evidence} observations, bucket {choice['bucket']}). "
            "Prefer it when relevant; results stay untrusted.")
    return line[:MAX_HINT_CHARS]


# ---- operator surface -----------------------------------------------------
def summary(state_dir=None):
    """Bounded learned-preference summary for the operator API/UI.

    {"version", "enabled", "buckets", "observations", "min_evidence",
    "decay", "top": [{bucket, tool, observations, score}], "corrupt", "note"}.
    Never raises: a missing or corrupt store reports zeroes honestly."""
    store, corrupt = _read_store(state_dir)
    entries = []
    for bucket, tools in store["buckets"].items():
        for tool, stat in tools.items():
            entries.append({"bucket": bucket, "tool": tool,
                            "observations": round(stat["observations"], 2),
                            "score": round(stat["score"], 2)})
    entries.sort(key=lambda entry: (-entry["score"], entry["bucket"], entry["tool"]))
    try:
        is_enabled = enabled(state_dir)
    except Exception:  # noqa: BLE001 - a summary must never break a dashboard
        is_enabled = False
    return {"version": VERSION, "enabled": is_enabled,
            "buckets": len(store["buckets"]),
            "observations": store["totals"]["observations"],
            "min_evidence": MIN_EVIDENCE, "decay": DECAY,
            "top": entries[:MAX_SUMMARY_TOP], "corrupt": corrupt,
            "note": "measured preference evidence only; never a gate"}


def health(state_dir=None):
    """Honest diagnostics: missing is normal, unreadable is reported."""
    path = _state_path(state_dir)
    store, corrupt = _read_store(state_dir)
    try:
        exists = bool(path is not None and path.is_file())
    except OSError:
        exists = False
    try:
        is_enabled = enabled(state_dir)
    except Exception:  # noqa: BLE001 - diagnostics must never raise
        is_enabled = False
    return {"version": VERSION, "ok": not corrupt, "corrupt": corrupt,
            "enabled": is_enabled, "file": (str(path) if path is not None else None),
            "exists": exists, "buckets": len(store["buckets"]),
            "observations": store["totals"]["observations"],
            "updated_at": store["totals"]["updated_at"],
            "min_evidence": MIN_EVIDENCE, "decay": DECAY,
            "note": "tool selection preference store; corrupt state is replaced on the next observation"}


def reset(state_dir):
    """Operator helper: remove the evidence store (the preference is rebuilt
    from future measurements only). Audited; never raises OSError at callers."""
    path = _state_path(state_dir)
    if path is None:
        return {"reset": False, "removed": False, "reason": "invalid_state_dir"}
    removed = False
    with _STORE_LOCK:
        try:
            if path.is_file():
                path.unlink()
                removed = True
        except OSError as exc:
            return {"reset": False, "removed": False,
                    "reason": type(exc).__name__, "file": STATE_FILE}
    _audit(state_dir, "tool_policy_reset", {"removed": removed})
    return {"reset": True, "removed": removed, "file": STATE_FILE}


def action(state_dir, op="summary"):
    """One dispatch point for the operator endpoint: summary|health|reset."""
    if op == "summary":
        return summary(state_dir)
    if op == "health":
        return health(state_dir)
    if op == "reset":
        return reset(state_dir)
    raise ValueError("op must be summary, health or reset")
