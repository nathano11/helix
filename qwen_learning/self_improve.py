"""Recursive self-improvement controller for HELIX.

Two loops are represented here:

1. the instance improves its own improvement policy (meta-parameters such as
   exploration, evidence threshold and cadence) from measured deltas in its own
   artifacts, and
2. the harness records an engine fingerprint, so when a human/agent changes the
   improvement code itself, the next cycle notices the new engine version and
   adapts (exploration reset) instead of silently trusting stale meta-state.

Boundaries: this controller only writes its own spec + append-only ledger under
<state>/self-improve/. It does not edit source code, does not change harness
settings directly, and every recommendation is advisory evidence for the gated
channels (self-tune, tool policy, GPU plan, autonomy). All meta changes are
clamped to hard bounds and recorded with before/after values.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

ENGINE_VERSION = "helix-self-improve-v1"
MAX_BRANCHES_PER_DOMAIN = 24
HARD_BOUNDS = {
    "exploration": (0.05, 0.80),
    "threshold": (1.00, 2.00),
    "cycle_hours": (0.5, 24.0),
    "min_success_rate": (0.20, 0.90),
}
DEFAULT_META = {
    "exploration": 0.25,
    "threshold": 1.05,
    "cycle_hours": 1.0,
    "min_success_rate": 0.50,
}
DOMAINS = ("voice", "tool_policy", "memory", "math", "gpu", "coding", "media", "prompts",
          "routing", "autonomy", "ui", "security")

FINGERPRINT_FILES = (
    "qwen_learning/self_improve.py",
    "qwen_learning/self_tune.py",
    "qwen_learning/tool_policy.py",
    "qwen_learning/gpu_autotune.py",
    "qwen_learning/gpu_tuner.py",
    "qwen_learning/learned.py",
    "qwen_learning/research_policy.py",
    "qwen_learning/prompt_gate.py",
)


def _base_dir(state_dir: str | Path) -> Path:
    return Path(state_dir) / "self-improve"


def _spec_path(state_dir: str | Path) -> Path:
    return _base_dir(state_dir) / "spec.json"


def _ledger_path(state_dir: str | Path) -> Path:
    return _base_dir(state_dir) / "ledger.jsonl"


def engine_fingerprint() -> str:
    """Stable short hash of the improvement/learning modules (code co-evolution marker)."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        path = root / rel
        try:
            digest.update(rel.encode("ascii"))
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"<missing>")
    return digest.hexdigest()[:16]


def _clamp_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, (lo, hi) in HARD_BOUNDS.items():
        try:
            value = float(meta.get(key, DEFAULT_META[key]))
        except (TypeError, ValueError):
            value = float(DEFAULT_META[key])
        out[key] = round(min(hi, max(lo, value)), 4)
    return out


def load_spec(state_dir: str | Path) -> dict[str, Any]:
    path = _spec_path(state_dir)
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        spec = {}
    spec.setdefault("engine", ENGINE_VERSION)
    spec.setdefault("meta", dict(DEFAULT_META))
    spec["meta"] = _clamp_meta(spec["meta"])
    spec.setdefault("engine_versions", [])
    spec.setdefault("cycles", 0)
    domains = spec.setdefault("domains", {})
    for name in DOMAINS:
        domains.setdefault(name, {"mode": "explore", "branches": 0, "last_evidence": {}})
    return spec


def save_spec(state_dir: str | Path, spec: dict[str, Any]) -> None:
    path = _spec_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def collect_signals(state_dir: str | Path) -> dict[str, float]:
    """Cheap, read-only evidence counters used by the meta-controller."""
    base = Path(state_dir)
    signals: dict[str, float] = {}

    def _size(rel: str) -> float:
        try:
            return float((base / rel).stat().st_size)
        except OSError:
            return 0.0

    def _count(rel: str, pattern: str = "*") -> float:
        try:
            return float(sum(1 for p in (base / rel).glob(pattern) if p.is_file()))
        except OSError:
            return 0.0

    signals["autonomy_log_bytes"] = _size("night-autonomy.jsonl")
    signals["memory_db_bytes"] = _size("memory.sqlite3")
    signals["memory_picks_bytes"] = _size("memory-picks.jsonl")
    signals["memory_policy_bytes"] = _size("memory-policy.json")
    signals["action_priors_bytes"] = _size("action-priors.json")
    signals["ab_policy_bytes"] = _size("ab-policy.json")
    signals["episode_priors_bytes"] = max(
        _size("combo-organism/episode-priors.json"),
        _size("omni-organism/episode-priors.json"),
    )
    signals["chains_bytes"] = _size("chains.json")
    signals["combo_policy_bytes"] = _size("combo-policy.json")
    signals["learning_loops_ledger_bytes"] = _size("learning-loops/ledger.jsonl")
    signals["tool_policy_bytes"] = _size("tool-policy.json")
    signals["self_tune_bytes"] = _size("self-tune.json")
    signals["research_db_bytes"] = _size("research.sqlite3")
    signals["coding_bench_bytes"] = _size("coding-bench/history.jsonl")
    signals["adapter_registry_bytes"] = _size("adapters/registry.json")
    signals["prompt_gate_bytes"] = _size("prompt-gate.jsonl")
    signals["comfyui_workflows"] = _count("comfyui/workflows", "*.json")
    signals["receipts"] = _count("receipts")
    signals["learned_json"] = _count(".", "learned*.json")
    signals["gpu_plan_bytes"] = _size("gpu-tuning/plan.json")
    signals["self_improve_ledger"] = _size("self-improve/ledger.jsonl")
    return signals


def _score(signals: dict[str, float]) -> float:
    return round(
        (signals.get("autonomy_log_bytes", 0.0) / 1024.0)
        + 20.0 * bool(signals.get("tool_policy_bytes", 0.0))
        + signals.get("receipts", 0.0)
        + 2.0 * bool(signals.get("gpu_plan_bytes", 0.0))
        + 2.0 * bool(signals.get("self_tune_bytes", 0.0))
        + 2.0 * bool(signals.get("memory_policy_bytes", 0.0))
        + 1.0 * bool(signals.get("memory_picks_bytes", 0.0))
        + 1.5 * bool(signals.get("action_priors_bytes", 0.0))
        + 1.5 * bool(signals.get("ab_policy_bytes", 0.0))
        + 1.5 * bool(signals.get("episode_priors_bytes", 0.0))
        + 1.5 * bool(signals.get("chains_bytes", 0.0))
        + 2.0 * bool(signals.get("combo_policy_bytes", 0.0))
        + 2.0 * bool(signals.get("coding_bench_bytes", 0.0))
        + 2.0 * bool(signals.get("adapter_registry_bytes", 0.0))
        + (signals.get("research_db_bytes", 0.0) / 65536.0)
        + 0.25 * signals.get("comfyui_workflows", 0.0)
        + 0.5 * signals.get("learned_json", 0.0),
        3,
    )


def _recommendations(signals: dict[str, float]) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    if signals.get("gpu_plan_bytes", 0.0) <= 0:
        recs.append({"channel": "gpu", "action": "run gpu-autotune in an idle window",
                     "reason": "no measured gpu-tuning/plan.json yet"})
    if signals.get("tool_policy_bytes", 0.0) <= 0:
        recs.append({"channel": "tool_policy", "action": "train the tool policy on graded intents",
                     "reason": "tool-policy.json absent or empty"})
    if signals.get("receipts", 0.0) < 10:
        recs.append({"channel": "evidence", "action": "run bounded autonomy/tool cycles",
                     "reason": "few verified receipts available for meta-evidence"})
    if signals.get("learned_json", 0.0) <= 0:
        recs.append({"channel": "learned", "action": "promote a gated learned artifact",
                     "reason": "no learned*.json ledger artifacts found"})
    return recs


DOMAIN_HYPOTHESES = {
    "voice": ["compare alternate STT endpoints for latency/accuracy",
              "branch a replacement TTS command and retain the current one"],
    "tool_policy": ["explore an alternate intent->tool prior before exploiting"],
    "memory": ["branch a retrieval-scoring variant; keep the current index until measured better"],
    "math": ["branch a new verified arm; promote only through measured gates"],
    "gpu": ["keep bf16/compile branches; exploit only after repeated idle-window wins"],
    "coding": ["branch harder/holdout coding tasks before optimizing the score"],
    "media": ["branch image/video workflow variants; keep the current ComfyUI graph until measured better"],
    "prompts": ["branch prompt variants; do not collapse to one style"],
    "routing": ["branch router priors; retain diverse specialists"],
    "autonomy": ["explore cadence variants; avoid greedy single schedule"],
    "ui": ["branch layout/telemetry variants for human review"],
    "security": ["hold unless evidence demands a change; never explore unsafe relaxations"],
}


def _coding_evidence(base: Path) -> dict[str, float]:
    path = base / 'coding-bench' / 'history.jsonl'
    runs = 0.0
    last_score = 0.0
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            runs += 1.0
            last_score = float(row.get('score', 0.0))
    except OSError:
        pass
    return {'runs': runs, 'last_score': last_score}


def _domain_evidence(state_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Cheap per-domain evidence proxies; zero means unexplored, not bad."""
    base = Path(state_dir)
    signals = collect_signals(state_dir)
    receipts = base / 'receipts'
    try:
        voice_receipts = sum(1 for p in receipts.glob('*voice*') if p.is_file())
    except OSError:
        voice_receipts = 0
    return {
        "voice": {"stt_configured": bool(os.environ.get("HELIX_VOICE_STT_URL")),
                  "tts_configured": bool(os.environ.get("HELIX_VOICE_TTS_CMD")),
                  "voice_receipts": voice_receipts},
        "tool_policy": {"policy_bytes": signals.get("tool_policy_bytes", 0.0)},
        "memory": {"db_bytes": signals.get("memory_db_bytes", 0.0),
                   "picks_bytes": signals.get("memory_picks_bytes", 0.0),
                   "policy_bytes": signals.get("memory_policy_bytes", 0.0)},
        "math": {"learned_artifacts": signals.get("learned_json", 0.0),
                 "receipts": signals.get("receipts", 0.0),
                 "self_tune_bytes": signals.get("self_tune_bytes", 0.0),
                 "episode_priors_bytes": signals.get("episode_priors_bytes", 0.0),
                 "chains_bytes": signals.get("chains_bytes", 0.0),
                 "combo_policy_bytes": signals.get("combo_policy_bytes", 0.0)},
        "gpu": {"plan_bytes": signals.get("gpu_plan_bytes", 0.0)},
        "coding": _coding_evidence(base),
        "media": {"workflows": signals.get("comfyui_workflows", 0.0)},
        "prompts": {"receipt_count": signals.get("receipts", 0.0),
                    "prompt_gate_bytes": signals.get("prompt_gate_bytes", 0.0)},
        "routing": {"tool_policy_bytes": signals.get("tool_policy_bytes", 0.0),
                    "ab_policy_bytes": signals.get("ab_policy_bytes", 0.0),
                    "research_db_bytes": signals.get("research_db_bytes", 0.0)},
        "autonomy": {"log_bytes": signals.get("autonomy_log_bytes", 0.0),
                     "action_priors_bytes": signals.get("action_priors_bytes", 0.0),
                     "learning_loops_ledger_bytes": signals.get("learning_loops_ledger_bytes", 0.0)},
        "ui": {"receipt_count": signals.get("receipts", 0.0)},
        "security": {"hold_by_default": True},
    }


def _evidence_score(evidence: dict[str, Any]) -> float:
    return float(sum(v for v in evidence.values() if isinstance(v, (int, float)) and not isinstance(v, bool)))


def _choose_mode(domain: str, evidence: dict[str, Any], cycle_no: int) -> str:
    """Exploit only mature domains; keep branching where evidence is thin."""
    if domain == "security":
        return "hold"
    if domain == "coding":
        return ("exploit" if int(evidence.get("runs", 0)) > 0
                and float(evidence.get("last_score", 0.0)) >= 0.99 else "explore")
    score = _evidence_score(evidence)
    if score <= 0:
        return "explore"
    if domain in ("prompts", "routing", "ui", "autonomy"):
        return "explore" if cycle_no % 3 == 0 else "hold"
    if score < 20:
        return "explore" if cycle_no % 2 == 0 else "hold"
    return "exploit"


def _make_branch(state_dir: str | Path, domain: str, cycle_no: int,
                 evidence: dict[str, Any]) -> dict[str, Any]:
    """Write a persistent, open learning branch (never auto-promoted), rotating
    hypotheses and keeping per-domain branch history bounded."""
    branch_dir = _base_dir(state_dir) / 'branches' / domain
    branch_dir.mkdir(parents=True, exist_ok=True)
    hypotheses = DOMAIN_HYPOTHESES.get(domain) or ["explore a measured variant"]
    hypothesis = hypotheses[(max(1, cycle_no) - 1) % len(hypotheses)]
    branch_id = domain + '-' + str(cycle_no) + '-' + str(int(time.time()))
    payload = {
        "branch_id": branch_id,
        "domain": domain,
        "status": "open",
        "mode": "explore",
        "hypothesis": hypothesis,
        "candidate_changes": hypotheses,
        "evidence": evidence,
        "lineage": "cycle-" + str(cycle_no),
        "created_at": int(time.time()),
        "note": "retained branch; no adoption without repeated measured wins",
    }
    tmp = branch_dir / (branch_id + '.json.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(tmp, branch_dir / (branch_id + '.json'))
    try:
        existing = sorted(
            (p for p in branch_dir.glob('*.json') if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        for stale in existing[:-MAX_BRANCHES_PER_DOMAIN]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass
    return payload


def run_cycle(state_dir: str | Path = "state") -> dict[str, Any]:
    """One bounded meta-improvement cycle: measure, adapt meta-policy within bounds, record."""
    started = int(time.time())
    spec = load_spec(state_dir)
    fingerprint = engine_fingerprint()
    signals = collect_signals(state_dir)
    score = _score(signals)
    previous = spec.get("last_cycle") or {}
    prior_score = float(previous.get("score", 0.0))
    delta = round(score - prior_score, 3)
    meta_before = dict(spec["meta"])
    meta_next = dict(meta_before)
    reasons: list[str] = []
    if previous.get("fingerprint") and previous.get("fingerprint") != fingerprint:
        reasons.append("engine fingerprint changed; reset exploration for the new engine version")
        meta_next["exploration"] = min(HARD_BOUNDS["exploration"][1],
                                       meta_next["exploration"] + 0.10)
        if fingerprint not in spec["engine_versions"]:
            spec["engine_versions"].append(fingerprint)
    if delta > 0:
        reasons.append("artifact evidence grew; exploit more")
        meta_next["exploration"] = max(HARD_BOUNDS["exploration"][0],
                                       meta_next["exploration"] - 0.02)
        meta_next["threshold"] = min(HARD_BOUNDS["threshold"][1],
                                     meta_next["threshold"] + 0.005)
    elif delta < 0:
        reasons.append("artifact evidence shrank; explore more")
        meta_next["exploration"] = min(HARD_BOUNDS["exploration"][1],
                                       meta_next["exploration"] + 0.03)
    else:
        reasons.append("no evidence delta; hold policy")
    meta_after = _clamp_meta(meta_next)
    spec["meta"] = meta_after
    cycle_number = int(spec.get("cycles", 0)) + 1
    evidence_by_domain = _domain_evidence(state_dir)
    domain_modes: dict[str, str] = {}
    branches: list[dict[str, Any]] = []
    domain_recs: list[dict[str, Any]] = []
    for domain in DOMAINS:
        ev = evidence_by_domain.get(domain, {})
        mode = _choose_mode(domain, ev, cycle_number)
        domain_modes[domain] = mode
        entry = spec["domains"].setdefault(domain, {"branches": 0})
        entry["mode"] = mode
        entry["last_evidence"] = ev
        entry["updated_at"] = started
        if mode == "explore":
            branch = _make_branch(state_dir, domain, cycle_number, ev)
            entry["branches"] = int(entry.get("branches", 0)) + 1
            branches.append({"branch_id": branch["branch_id"], "domain": domain,
                             "hypothesis": branch["hypothesis"]})
        elif mode == "exploit":
            domain_recs.append({"channel": domain,
                                "action": "optimize through the domain's own measured gate",
                                "reason": "mature evidence; exploit, do not collapse diversity elsewhere"})
    spec["cycles"] = cycle_number
    if fingerprint not in spec["engine_versions"]:
        spec["engine_versions"].append(fingerprint)
    spec["engine_versions"] = spec["engine_versions"][-12:]
    cycle = {
        "cycle": spec["cycles"],
        "at": started,
        "engine": {"version": ENGINE_VERSION, "fingerprint": fingerprint},
        "signals": signals,
        "score": score,
        "delta": delta,
        "meta_before": meta_before,
        "meta_after": meta_after,
        "meta_changed": {k: [meta_before[k], meta_after[k]]
                         for k in meta_after if meta_before.get(k) != meta_after[k]},
        "reasons": reasons,
        "domain_modes": domain_modes,
        "branches": branches,
        "recommendations": _recommendations(signals) + domain_recs,
        "gate": "meta-only: no code, no harness setting, no model change; advisory evidence only",
    }
    spec["last_cycle"] = cycle
    save_spec(state_dir, spec)
    path = _ledger_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(cycle, sort_keys=True) + "\n")
    return {"ok": True, "spec": spec, "cycle": cycle}


def status(state_dir: str | Path = "state") -> dict[str, Any]:
    spec = load_spec(state_dir)
    ledger = _ledger_path(state_dir)
    return {
        "engine": ENGINE_VERSION,
        "fingerprint": engine_fingerprint(),
        "spec": spec,
        "ledger_exists": ledger.is_file(),
        "ledger_bytes": ledger.stat().st_size if ledger.is_file() else 0,
        "hard_bounds": HARD_BOUNDS,
    }
