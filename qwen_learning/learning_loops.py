"""Unified gated runtime tick engine for HELIX's self-diagnosed learning loops.

Closes the six previously dormant/unwired learning loops under HELIX's strict
receipts-and-gates philosophy (zero gate bypass, zero fabricated evidence, zero
native weight mutation, zero ``torch`` imports):

  1. ``action_learning``  (``agent-actions.jsonl`` -> ``action-priors.json``)
     Gate: logged real outcomes only; refuses to emit on empty/invalid logs.
  2. ``memory_policy``    (``memory-picks.jsonl`` -> ``memory-policy.json``)
     Gate: ``MemoryStore.propose_policy`` strict win improvement on confirmed
     picks (``new_wins > old_wins``); never fabricates picks.
  3. ``episode_priors``   (``combo-organism/episode-priors.json``)
     Gate: ``OrganismRunner(..., record_episode_priors=True)`` freshly
     independently verified episode wins only.
  4. ``champion_chains``  (``chains.json``)
     Gate: ``chains.evolve_chains`` verified stage receipts + strict evaluation
     improvement over any existing champion for the same bucket.
  5. ``combo_policy``     (``combo-policy.json`` + ``combo-policy.json.int8.json``)
     Gate: independently verified ``arms.verify_receipt`` bucket winner +
     ``quantize.write_quantized_combo`` decision-invariance proof.
  6. ``live_ab``          (``ab-policy.json``)
     Gate: ``LiveAB`` assign/score strictly on independently verified receipts
     with bounded efficiency reward in ``[0, 1]`` and explicit burn-in +
     margin reporting (``activated=False``).

Every tick writes an append-only receipt to ``<state>/learning-loops/ledger.jsonl``
and an atomic snapshot to ``<state>/learning-loops/status.json``.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from . import arms

VERSION = "learning-loops-v1"
DEFAULT_AB_EXPERIMENT = "helix-strategy-ab"
MEMORY_POLICY_GRID = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
MAX_RECEIPT_SCAN = 32
MAX_AUTO_JOB_N = 10 ** 12
MAX_LEDGER_LINES = 512

# Deterministic rotation of balanced ~27-bit semiprimes (exact prime products).
# Each factors and independently verifies in a few milliseconds on CPU while
# giving multiple installed arms (fermat_wheel, rho_wheel, squfof, lehman,
# wheel_trial) real differentiated evaluation counts.
_CANONICAL_SEMIPRIMES: tuple[int, ...] = (
    10007 * 10009,
    10037 * 10039,
    10061 * 10067,
    10069 * 10079,
    10091 * 10093,
    10099 * 10103,
    10111 * 10133,
    10139 * 10141,
)

_LOOP_NAMES = (
    "action_learning",
    "memory_policy",
    "episode_priors",
    "champion_chains",
    "combo_policy",
    "live_ab",
)

_LEDGER_ARTIFACTS_TRACKED = (
    "memory_policy",
    "episode_priors",
    "champion_chains",
    "combo_policy",
    "combo_policy_int8",
)

_WRITE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Atomic persistence helpers
# ---------------------------------------------------------------------------

def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(4):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _append_bounded_jsonl(path: Path, entry: dict[str, Any], cap: int = MAX_LEDGER_LINES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with _WRITE_LOCK:
        existing: list[str] = []
        if path.is_file():
            try:
                existing = [
                    ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if ln.strip()
                ]
            except OSError:
                existing = []
        keep = (existing + [line])[-max(1, int(cap)):]
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("\n".join(keep) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            for attempt in range(4):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.01 * (attempt + 1))
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def _audit(state_dir: Path, event: str, detail: dict[str, Any]) -> None:
    try:
        from .audit import append_audit
        append_audit(state_dir, event, detail)
    except (ImportError, OSError, TypeError, ValueError):
        pass


def _receipt_problem_n(receipt: dict[str, Any]) -> int | None:
    """Extract the exact integer modulus ``n`` from an authenticated arms receipt."""
    if not isinstance(receipt, dict):
        return None
    job = receipt.get("job")
    prob = job.get("problem") if isinstance(job, dict) else receipt.get("problem")
    n_val = prob.get("n") if isinstance(prob, dict) else None
    return n_val if type(n_val) is int else None


# ---------------------------------------------------------------------------
# Deterministic verification job selector
# ---------------------------------------------------------------------------

def select_verification_job(
    state_dir: str | Path,
    *,
    seed: int = 0,
    max_evaluations: int = 200_000,
    timeout_ms: int = 5_000,
) -> dict[str, Any]:
    """Select one bounded, validated integer_factorization job for gated loops.

    Prefers a real recent verified factorization modulus from ``receipts/``
    within the bounded CPU ceiling (``4 <= n <= 10**12``); otherwise rotates
    deterministically over exact balanced semiprimes keyed by ``seed``.
    """
    base = Path(state_dir)
    chosen_n: int | None = None
    source = "canonical_semiprime_rotation"

    receipts_dir = base / "receipts"
    if receipts_dir.is_dir():
        try:
            files = sorted(
                (p for p in receipts_dir.glob("*.json") if p.is_file()),
                key=lambda p: (p.stat().st_mtime, p.name),
                reverse=True,
            )[:MAX_RECEIPT_SCAN]
        except OSError:
            files = []
        candidates: list[int] = []
        for rfile in files:
            try:
                if rfile.stat().st_size > 262_144:
                    continue
                payload = json.loads(rfile.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                continue
            receipt = payload.get("receipt") if isinstance(payload, dict) and "receipt" in payload else payload
            if not isinstance(receipt, dict):
                continue
            if receipt.get("kind") != "integer_factorization" or receipt.get("status") != "verified":
                continue
            n_val = _receipt_problem_n(receipt)
            if type(n_val) is int and 4 <= n_val <= MAX_AUTO_JOB_N:
                candidates.append(n_val)
        if candidates:
            chosen_n = candidates[abs(int(seed)) % len(candidates)]
            source = "recent_verified_receipt"

    if chosen_n is None:
        chosen_n = _CANONICAL_SEMIPRIMES[abs(int(seed)) % len(_CANONICAL_SEMIPRIMES)]

    job = {
        "kind": "integer_factorization",
        "problem": {"n": int(chosen_n)},
        "budget": {
            "max_evaluations": max(1_000, min(int(max_evaluations), arms.MAX_EVALUATIONS)),
            "timeout_ms": max(500, min(int(timeout_ms), arms.MAX_TIMEOUT_MS)),
        },
        "verify": "independent_prime_product",
    }
    validated = arms.validate_job(job)
    return {"job": validated, "n": int(chosen_n), "source": source}


# ---------------------------------------------------------------------------
# Loop 1: Action learning (agent-actions.jsonl -> action-priors.json)
# ---------------------------------------------------------------------------

def tick_action_learning(state_dir: str | Path, *, limit: int = 256) -> dict[str, Any]:
    """Fold logged real agent/harness actions into ``action-priors.json``."""
    from .action_learning import learn_from_actions

    base = Path(state_dir)
    report = learn_from_actions(base, limit=limit)
    actions = int(report.get("actions") or 0)
    if actions <= 0:
        return {
            "loop": "action_learning",
            "status": "skipped_no_evidence",
            "emitted": False,
            "actions": 0,
            "reason": str(report.get("note") or "no logged actions yet"),
            "gate": "logged outcomes only (agent-actions.jsonl)",
        }
    target = base / "action-priors.json"
    if not target.is_file():
        return {
            "loop": "action_learning",
            "status": "error",
            "emitted": False,
            "actions": actions,
            "reason": "action-priors.json missing after fold",
            "gate": "logged outcomes only (agent-actions.jsonl)",
        }
    return {
        "loop": "action_learning",
        "status": "updated",
        "emitted": True,
        "actions": actions,
        "distinct_actions": len(report.get("counts") or {}),
        "verified_outcomes": int(report.get("verified_outcomes") or 0),
        "path": "action-priors.json",
        "gate": "logged outcomes only (agent-actions.jsonl)",
    }


# ---------------------------------------------------------------------------
# Loop 2: Memory policy (memory-picks.jsonl -> memory-policy.json)
# ---------------------------------------------------------------------------

def confirm_verified_memory_recall(memory: Any, recalled: list[dict[str, Any]], receipt: dict[str, Any]) -> dict[str, Any]:
    """Record a genuine confirmed memory pick when a recalled verified_skill
    matches an independently authenticated receipt from the current turn.

    Never fabricates a pick: requires ``arms.verify_receipt(receipt) is True``
    and delegates candidate validation strictly to ``memory.confirm_pick``.
    """
    if memory is None or not callable(getattr(memory, "confirm_pick", None)):
        return {"confirmed": False, "reason": "memory_unavailable"}
    if not isinstance(recalled, list) or not recalled or not isinstance(receipt, dict):
        return {"confirmed": False, "reason": "no_recalled_or_receipt"}
    if receipt.get("status") != "verified":
        return {"confirmed": False, "reason": "receipt_not_verified"}
    if arms.verify_receipt(receipt) is not True:
        return {"confirmed": False, "reason": "receipt_authentication_failed"}
    kind = receipt.get("kind")
    arm = receipt.get("arm") if isinstance(receipt.get("arm"), dict) else {}
    strategy = arm.get("strategy")
    if not isinstance(kind, str) or not isinstance(strategy, str):
        return {"confirmed": False, "reason": "receipt_missing_strategy"}
    for row in recalled:
        if not isinstance(row, dict) or row.get("kind") != "verified_skill":
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        if meta.get("task_kind") == kind and meta.get("strategy") == strategy:
            mid = row.get("id")
            if isinstance(mid, str) and mid:
                res = memory.confirm_pick(mid)
                return {
                    "confirmed": bool(res.get("picked")),
                    "memory_id": mid,
                    "total_picks": int(res.get("total_picks") or 0),
                    "reason": res.get("reason"),
                }
    return {"confirmed": False, "reason": "no_matching_verified_skill"}


def _replay_memory_wins(picks: list[dict[str, Any]], policy: dict[str, float]) -> int:
    """Read-only replay scoring matching ``MemoryStore.propose_policy``."""
    from .memory import MemoryStore

    wins = 0
    for pick in picks:
        raw = pick.get("candidates")
        if not isinstance(raw, list) or not raw:
            continue
        candidates = [
            item for item in raw[:64]
            if isinstance(item, dict)
            and all(
                type(item.get(k)) in (int, float) and math.isfinite(item[k])
                for k in ("similarity", "decay", "overlap")
            )
        ]
        if not candidates:
            continue
        winner = pick.get("winner")
        winner_row = next((item for item in candidates if item.get("id") == winner), None)
        if winner_row is None:
            continue
        w_score = MemoryStore._rank_score(winner_row, policy)
        if not any(MemoryStore._rank_score(item, policy) > w_score for item in candidates):
            wins += 1
    return wins


def tick_memory_policy(state_dir: str | Path, *, memory: Any = None) -> dict[str, Any]:
    """Evaluate bounded ``(overlap, recency)`` candidates strictly through
    ``MemoryStore.propose_policy`` (confirmed picks, strict wins only).
    """
    from .memory import MemoryStore

    base = Path(state_dir)
    picks_path = base / "memory-picks.jsonl"
    if memory is None and not picks_path.is_file():
        return {
            "loop": "memory_policy",
            "status": "skipped_no_evidence",
            "accepted": False,
            "emitted": False,
            "confirmed_picks": 0,
            "reason": "no confirmed memory picks yet",
            "gate": "confirmed picks, strict wins",
        }
    store = memory if memory is not None else MemoryStore(base / "memory.sqlite3")
    picks = store._load_picks()
    if not picks:
        return {
            "loop": "memory_policy",
            "status": "skipped_no_evidence",
            "accepted": False,
            "emitted": False,
            "confirmed_picks": 0,
            "reason": "no valid confirmed picks yet",
            "gate": "confirmed picks, strict wins",
        }
    current = store.search_policy()
    current_wins = _replay_memory_wins(picks, current)
    best_wins = current_wins
    best_pair: tuple[float, float] | None = None
    best_key: tuple[float, float, float] | None = None

    for overlap in MEMORY_POLICY_GRID:
        for recency in MEMORY_POLICY_GRID:
            cand = {"overlap": overlap, "recency": recency}
            wins = _replay_memory_wins(picks, cand)
            if wins > best_wins:
                best_wins = wins
                best_pair = (overlap, recency)
                best_key = (abs(overlap) + abs(recency), overlap, recency)
            elif wins == best_wins and wins > current_wins and best_key is not None:
                cand_key = (abs(overlap) + abs(recency), overlap, recency)
                if cand_key < best_key:
                    best_pair = (overlap, recency)
                    best_key = cand_key

    # Always pass through the authoritative gate (never bypass propose_policy)
    cand_overlap, cand_recency = best_pair if best_pair is not None else (
        float(current["overlap"]), float(current["recency"])
    )
    gate_result = store.propose_policy(cand_overlap, cand_recency)
    accepted = bool(gate_result.get("accepted"))
    return {
        "loop": "memory_policy",
        "status": "updated" if accepted else "gated_rejected",
        "accepted": accepted,
        "emitted": accepted,
        "confirmed_picks": len(picks),
        "old_wins": int(gate_result.get("old_wins") or 0),
        "new_wins": int(gate_result.get("new_wins") or 0),
        "policy": gate_result.get("policy"),
        "reason": gate_result.get("reason") or ("strict win improvement accepted" if accepted else "rejected"),
        "path": "memory-policy.json" if (base / "memory-policy.json").is_file() else None,
        "gate": "confirmed picks, strict wins",
    }


# ---------------------------------------------------------------------------
# Loop 3: Episode priors (combo-organism/episode-priors.json)
# ---------------------------------------------------------------------------

def tick_episode_priors(
    state_dir: str | Path,
    *,
    job: dict[str, Any] | None = None,
    seed: int = 0,
    generations: int = 2,
    branching: int = 2,
    max_nodes: int = 6,
    timeout_ms: int = 5_000,
    max_evaluations: int = 200_000,
) -> dict[str, Any]:
    """Run one bounded organism episode with ``record_episode_priors=True``."""
    from .contribution import bucket_key, detect_features
    from .genome_learning import StrategyGeneMemory
    from .organism import OrganismRunner, _load_episode_priors

    base = Path(state_dir)
    selected = (
        {"job": arms.validate_job(job), "n": int(job["problem"]["n"]), "source": "caller"}
        if job is not None
        else select_verification_job(base, seed=seed, max_evaluations=max_evaluations, timeout_ms=timeout_ms)
    )
    eff_job = selected["job"]
    per_node_ms = int(eff_job["budget"]["timeout_ms"])
    episode_timeout_ms = max(per_node_ms * 4, int(timeout_ms) * 4, 2_000)
    episode_timeout_ms = min(episode_timeout_ms, 60_000)
    org_dir = base / "combo-organism"
    gene_memory = StrategyGeneMemory(base / "learner")
    runner = OrganismRunner(org_dir, gene_memory=gene_memory)
    report = runner.run(
        eff_job,
        generations=max(1, min(int(generations), 6)),
        branching=max(1, min(int(branching), 4)),
        max_nodes=max(2, min(int(max_nodes), 32)),
        seed=abs(int(seed)) % (2 ** 31),
        timeout_ms=episode_timeout_ms,
        workers=1,
        record_episode_priors=True,
    )
    verified_winners = sorted({
        str(node.get("strategy"))
        for node in (report.get("nodes") or [])
        if isinstance(node, dict) and node.get("status") == "verified" and node.get("strategy")
    })
    priors_path = org_dir / "episode-priors.json"
    buckets = _load_episode_priors(org_dir)
    bucket = bucket_key(detect_features(selected["n"]))
    emitted = bool(report.get("status") == "completed" and verified_winners and priors_path.is_file())
    return {
        "loop": "episode_priors",
        "status": "updated" if emitted else "gated_rejected",
        "emitted": emitted,
        "run_status": report.get("status"),
        "bucket": bucket,
        "verified_winners": verified_winners,
        "buckets": len(buckets),
        "entries": sum(len(v) for v in buckets.values()),
        "job_source": selected["source"],
        "path": "combo-organism/episode-priors.json" if priors_path.is_file() else None,
        "gate": "verified episode wins",
    }


# ---------------------------------------------------------------------------
# Loop 4: Champion chains (chains.json)
# ---------------------------------------------------------------------------

def _load_existing_chains_buckets(path: Path) -> dict[str, Any]:
    from .chains import load_chains

    if not path.is_file():
        return {}
    try:
        payload = load_chains(str(path))
        return dict(payload.get("buckets") or {})
    except (OSError, ValueError):
        return {}


def tick_champion_chains(
    state_dir: str | Path,
    *,
    job: dict[str, Any] | None = None,
    seed: int = 0,
    generations: int = 2,
    population: int = 6,
    max_evaluations: int = 200_000,
    timeout_ms: int = 5_000,
) -> dict[str, Any]:
    """Evolve bounded strategy chains and persist verified champions to ``chains.json``."""
    from .chains import evolve_chains, save_chains, validate_chain
    from .contribution import bucket_key, detect_features

    base = Path(state_dir)
    selected = (
        {"job": arms.validate_job(job), "n": int(job["problem"]["n"]), "source": "caller"}
        if job is not None
        else select_verification_job(base, seed=seed, max_evaluations=max_evaluations, timeout_ms=timeout_ms)
    )
    eff_job = selected["job"]
    bucket = bucket_key(detect_features(selected["n"]))
    evolved = evolve_chains(
        eff_job,
        generations=max(1, min(int(generations), 4)),
        population=max(2, min(int(population), 12)),
        seed=abs(int(seed)) % (2 ** 31),
        max_evaluations=int(eff_job["budget"]["max_evaluations"]),
        timeout_ms=int(eff_job["budget"]["timeout_ms"]),
    )
    champion = evolved.get("champion")
    if not isinstance(champion, dict) or not champion.get("fully_factored"):
        return {
            "loop": "champion_chains",
            "status": "gated_rejected",
            "emitted": False,
            "bucket": bucket,
            "reason": "no fully factored champion chain found within budget",
            "gate": "verified chain evaluations",
        }
    receipts = champion.get("receipts") or []
    verified_stage_receipts = [
        r for r in receipts if isinstance(r, dict) and r.get("status") == "verified"
    ]
    target_n = int(selected["n"])
    factors = champion.get("factors") or []
    factors_bound = (
        isinstance(factors, list)
        and len(factors) >= 1
        and all(type(f) is int and 2 <= f <= target_n and target_n % f == 0 for f in factors)
    )
    receipts_bound = all(
        (rn := _receipt_problem_n(r)) is not None
        and 2 <= rn <= target_n
        and target_n % rn == 0
        and arms.verify_receipt(r) is True
        for r in verified_stage_receipts
    )
    if not verified_stage_receipts or not factors_bound or not receipts_bound:
        return {
            "loop": "champion_chains",
            "status": "gated_rejected",
            "emitted": False,
            "bucket": bucket,
            "reason": "champion stage receipts failed independent authentication or modulus binding",
            "gate": "verified chain evaluations",
        }
    chain = champion.get("chain")
    validate_chain(chain)
    evals = int(champion.get("evaluations") or 0)

    chains_path = base / "chains.json"
    buckets = _load_existing_chains_buckets(chains_path)
    existing = buckets.get(bucket)
    existing_evals = (
        int(existing["evaluations"])
        if isinstance(existing, dict) and type(existing.get("evaluations")) is int
        else None
    )
    if existing_evals is not None and evals >= existing_evals:
        return {
            "loop": "champion_chains",
            "status": "kept_incumbent",
            "emitted": False,
            "bucket": bucket,
            "incumbent_evaluations": existing_evals,
            "candidate_evaluations": evals,
            "buckets": len(buckets),
            "path": "chains.json",
            "gate": "verified chain evaluations",
        }
    buckets[bucket] = {
        "chain": [[str(stage[0]), float(stage[1])] for stage in chain],
        "evaluations": evals,
        "generations": int(evolved.get("generations") or generations),
        "updated_at": int(time.time()),
    }
    save_chains(str(chains_path), buckets)
    return {
        "loop": "champion_chains",
        "status": "updated",
        "emitted": True,
        "bucket": bucket,
        "chain": buckets[bucket]["chain"],
        "evaluations": evals,
        "buckets": len(buckets),
        "job_source": selected["source"],
        "path": "chains.json",
        "gate": "verified chain evaluations",
    }


# ---------------------------------------------------------------------------
# Loop 5: Combo policy + int8 decision-invariance gate
# ---------------------------------------------------------------------------

def _load_study_table(state_dir: Path) -> dict[str, list[str]]:
    path = state_dir / "contribution.json"
    if not path.is_file():
        return {}
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            return {}
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        rows = payload.get("rows") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not rows:
            return {}
        from .strategy_router import learn_router
        table = learn_router(rows)
        return table if isinstance(table, dict) else {}
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def _load_any_episode_priors(state_dir: Path) -> dict[str, dict[str, int]]:
    from .organism import _load_episode_priors

    for sub in ("combo-organism", "omni-organism"):
        priors = _load_episode_priors(state_dir / sub)
        if priors:
            return priors
    return {}


def tick_combo_policy(
    state_dir: str | Path,
    *,
    job: dict[str, Any] | None = None,
    seed: int = 0,
    max_evaluations: int = 200_000,
    timeout_ms: int = 5_000,
) -> dict[str, Any]:
    """Update ``combo-policy.json`` from verified layer evidence + an
    independently verified bucket winner, then run the int8 decision-invariance gate.
    """
    from .combo import fresh_combo, load_combo, merge_order, observe_bucket, save_combo, update_weights
    from .contribution import bucket_key, detect_features
    from .genome_learning import StrategyGeneMemory
    from .quantize import write_quantized_combo

    base = Path(state_dir)
    selected = (
        {"job": arms.validate_job(job), "n": int(job["problem"]["n"]), "source": "caller"}
        if job is not None
        else select_verification_job(base, seed=seed, max_evaluations=max_evaluations, timeout_ms=timeout_ms)
    )
    eff_job = selected["job"]
    bucket = bucket_key(detect_features(selected["n"]))
    registry = list(arms.strategies_for("integer_factorization"))

    combo_path = base / "combo-policy.json"
    if combo_path.is_file():
        try:
            combo_state = load_combo(str(combo_path))
        except (OSError, ValueError):
            combo_state = fresh_combo()
    else:
        combo_state = fresh_combo()

    study_table = _load_study_table(base)
    for bkt, order in study_table.items():
        if isinstance(order, list) and order:
            combo_state["layers"]["study"][bkt] = [s for s in order if s in registry]

    episode_priors = _load_any_episode_priors(base)
    for bkt, counts in episode_priors.items():
        if counts:
            top_ep = max(counts, key=lambda name: (counts[name], name))
            if top_ep in registry:
                combo_state["layers"]["episode"][bkt] = [top_ep]

    chains_buckets = _load_existing_chains_buckets(base / "chains.json")
    chain_selection = None
    for bkt, entry in chains_buckets.items():
        if isinstance(entry, dict) and isinstance(entry.get("chain"), list) and entry["chain"]:
            head = entry["chain"][0][0]
            if isinstance(head, str) and head in registry:
                combo_state["layers"]["chain"][bkt] = [head]
                if bkt == bucket:
                    chain_selection = {"strategy": head}

    gene_selection: dict[str, Any] = {}
    try:
        gene_mem = StrategyGeneMemory(base / "learner")
        gene_sel = gene_mem.select(eff_job)
        if isinstance(gene_sel, dict) and gene_sel.get("strategy") in registry:
            gene_selection = {"strategy": gene_sel["strategy"]}
            combo_state["layers"]["gene"][bucket] = [gene_sel["strategy"]]
    except (OSError, ValueError, TypeError, KeyError):
        gene_selection = {}

    merged = merge_order(
        study_table,
        episode_priors,
        gene_selection,
        bucket,
        combo_state["weights"],
        chain_selection=chain_selection,
    )
    chosen_strategy = merged[0] if merged else registry[0]
    receipt = arms.dispatch(eff_job, strategy=chosen_strategy, compare_baseline=False)
    modulus_matches = _receipt_problem_n(receipt) == int(selected["n"])
    if receipt.get("status") != "verified" or not modulus_matches or arms.verify_receipt(receipt) is not True:
        return {
            "loop": "combo_policy",
            "status": "gated_rejected",
            "emitted": False,
            "bucket": bucket,
            "strategy": chosen_strategy,
            "reason": f"dispatch receipt not verified ({receipt.get('status')})",
            "gate": "verified bucket winners + decision-invariance",
        }

    combo_state = observe_bucket(combo_state, bucket, chosen_strategy)
    combo_state["weights"] = update_weights(combo_state["weights"], combo_state["hits"])
    save_combo(str(combo_path), combo_state)
    quant_report = write_quantized_combo(str(combo_path), combo_state)

    return {
        "loop": "combo_policy",
        "status": "updated",
        "emitted": True,
        "bucket": bucket,
        "verified_winner": chosen_strategy,
        "weights": {k: round(float(v), 6) for k, v in combo_state["weights"].items()},
        "hits": dict(combo_state["hits"]),
        "int8_written": bool(quant_report.get("written")),
        "int8_reason": quant_report.get("reason"),
        "job_source": selected["source"],
        "path": "combo-policy.json",
        "int8_path": "combo-policy.json.int8.json" if quant_report.get("written") else None,
        "gate": "verified bucket winners + decision-invariance",
    }


# ---------------------------------------------------------------------------
# Loop 6: Live A/B policy evaluation (ab.py -> ab-policy.json)
# ---------------------------------------------------------------------------

def _resolve_ab_experiment(base: Path, explicit: str | None) -> str:
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()[:64]
    env_exp = os.environ.get("HELIX_AB_EXPERIMENT", "").strip()
    if env_exp:
        return env_exp[:64]
    existing_path = base / "ab-policy.json"
    if existing_path.is_file():
        try:
            payload = json.loads(existing_path.read_text(encoding="utf-8", errors="replace"))
            exp = payload.get("experiment") if isinstance(payload, dict) else None
            policies = payload.get("policies") if isinstance(payload, dict) else None
            if isinstance(exp, str) and exp.strip() and isinstance(policies, dict) and policies:
                return exp.strip()[:64]
        except (OSError, ValueError):
            pass
    return DEFAULT_AB_EXPERIMENT


def _preferred_combo_strategy(base: Path, bucket: str, registry: list[str]) -> str:
    """Resolve the learned non-baseline strategy for the combo A/B arm."""
    from .combo import load_combo, merge_order

    combo_path = base / "combo-policy.json"
    if combo_path.is_file():
        try:
            policy = load_combo(str(combo_path))
            layers = policy.get("layers") or {}
            study = layers.get("study") if isinstance(layers.get("study"), dict) else {}
            ep_layer = layers.get("episode") if isinstance(layers.get("episode"), dict) else {}
            ep_priors = {
                b: {lst[0]: 1}
                for b, lst in ep_layer.items()
                if isinstance(lst, list) and lst
            }
            gene_lst = (layers.get("gene") or {}).get(bucket)
            gene_sel = {"strategy": gene_lst[0]} if isinstance(gene_lst, list) and gene_lst else {}
            chain_lst = (layers.get("chain") or {}).get(bucket)
            chain_sel = {"strategy": chain_lst[0]} if isinstance(chain_lst, list) and chain_lst else None
            order = merge_order(study, ep_priors, gene_sel, bucket, policy.get("weights") or {}, chain_selection=chain_sel)
            if order and order[0] in registry:
                return order[0]
        except (OSError, ValueError, TypeError, KeyError):
            pass
    for fallback in ("squfof", "rho_wheel", "fermat_wheel"):
        if fallback in registry:
            return fallback
    return registry[0]


def _verified_efficiency_reward(receipt: dict[str, Any], *, expected_n: int | None = None) -> float:
    """Strict bounded reward in [0.0, 1.0]: 0.0 unless independently verified."""
    if not isinstance(receipt, dict) or receipt.get("status") != "verified":
        return 0.0
    if expected_n is not None and _receipt_problem_n(receipt) != int(expected_n):
        return 0.0
    ver = receipt.get("verification")
    if not isinstance(ver, dict) or ver.get("passed") is not True:
        return 0.0
    if arms.verify_receipt(receipt) is not True:
        return 0.0
    cost = receipt.get("cost") if isinstance(receipt.get("cost"), dict) else {}
    raw_evals = cost.get("verified_evaluations", cost.get("evaluations", 1))
    try:
        evals = max(0, int(raw_evals))
    except (TypeError, ValueError):
        evals = 1
    return round(max(0.1, min(1.0, 1.0 / (1.0 + math.log1p(evals) / 12.0))), 6)


def tick_live_ab(
    state_dir: str | Path,
    *,
    job: dict[str, Any] | None = None,
    experiment: str | None = None,
    seed: int = 0,
    max_evaluations: int = 200_000,
    timeout_ms: int = 5_000,
    burn_in: int = 8,
    min_margin: float = 0.05,
) -> dict[str, Any]:
    """Execute one verified LiveAB assign -> dispatch -> verify -> score step."""
    from .ab import LiveAB
    from .contribution import bucket_key, detect_features

    base = Path(state_dir)
    selected = (
        {"job": arms.validate_job(job), "n": int(job["problem"]["n"]), "source": "caller"}
        if job is not None
        else select_verification_job(base, seed=seed, max_evaluations=max_evaluations, timeout_ms=timeout_ms)
    )
    eff_job = selected["job"]
    bucket = bucket_key(detect_features(selected["n"]))
    registry = list(arms.strategies_for("integer_factorization"))
    combo_strat = _preferred_combo_strategy(base, bucket, registry)
    baseline_strat = registry[0]

    exp_name = _resolve_ab_experiment(base, experiment)
    default_policies = {
        "baseline_registry": {"weights": {"arm": 0.0}},
        "combo_policy": {"weights": {"arm": 1.0}},
    }
    ab = LiveAB(base, experiment=exp_name, policies=default_policies, epsilon=0.1, burn_in=max(0, int(burn_in)))
    context = f"ab:{bucket}:seed={int(seed)}"
    chosen_policy = ab.assign(context)

    if chosen_policy == "combo_policy":
        strategy = combo_strat
    elif chosen_policy == "baseline_registry":
        strategy = baseline_strat
    else:
        # Preserve custom operator policy names deterministically without clobbering
        names = sorted(ab.policies)
        idx = names.index(chosen_policy) if chosen_policy in names else 0
        strategy = combo_strat if (idx % 2 == 1) else baseline_strat

    receipt = arms.dispatch(eff_job, strategy=strategy, compare_baseline=False)
    reward = _verified_efficiency_reward(receipt, expected_n=selected["n"])
    ab.score(chosen_policy, reward)
    snap = ab.snapshot()

    rates: list[tuple[float, int, str]] = []
    for pname, spec in sorted(snap["policies"].items()):
        trials = int(spec.get("trials") or 0)
        wins = float(spec.get("wins") or 0.0)
        rate = round(wins / trials, 6) if trials > 0 else 0.0
        rates.append((rate, trials, pname))
    rates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    total_trials = sum(item[1] for item in rates)
    min_arm_trials = min((item[1] for item in rates), default=0)

    leader = rates[0][2] if rates else None
    margin = round(rates[0][0] - rates[1][0], 6) if len(rates) >= 2 else 0.0
    if total_trials < int(snap["burn_in"]):
        gate_decision = "burn_in"
    elif min_arm_trials < 2:
        gate_decision = "insufficient_arm_trials"
    elif margin >= float(min_margin):
        gate_decision = "leader_gated_ready"
    else:
        gate_decision = "no_clear_winner"

    _audit(base, "live_ab_scored", {
        "experiment": exp_name,
        "policy": chosen_policy,
        "strategy": strategy,
        "reward": reward,
        "total_trials": total_trials,
        "gate_decision": gate_decision,
    })

    return {
        "loop": "live_ab",
        "status": "updated",
        "emitted": True,
        "activated": False,  # never auto-mutates native weights
        "experiment": exp_name,
        "bucket": bucket,
        "assigned_policy": chosen_policy,
        "strategy": strategy,
        "verified": reward > 0.0,
        "reward": reward,
        "total_trials": total_trials,
        "leader": leader,
        "margin": margin,
        "gate_decision": gate_decision,
        "policies": {
            pname: {
                "trials": int(spec.get("trials") or 0),
                "wins": round(float(spec.get("wins") or 0.0), 6),
                "win_rate": round(float(spec.get("wins") or 0.0) / max(1, int(spec.get("trials") or 0)), 6),
            }
            for pname, spec in sorted(snap["policies"].items())
        },
        "path": "ab-policy.json",
        "gate": "verified receipt reward + burn-in & margin gate (activated=False)",
    }


# ---------------------------------------------------------------------------
# Master orchestrator + read-only status
# ---------------------------------------------------------------------------

def _tracked_ledger_snapshot(state_dir: Path) -> dict[str, Any]:
    from .learned import ledger

    inv = ledger(state_dir)
    by_name = {a["name"]: a["status"] for a in (inv.get("artifacts") or []) if isinstance(a, dict)}
    return {
        "present": int(inv.get("present") or 0),
        "absent": int(inv.get("absent") or 0),
        "tracked": {name: by_name.get(name, "absent") for name in _LEDGER_ARTIFACTS_TRACKED},
    }


def run_learning_loops_tick(
    state_dir: str | Path,
    *,
    cycle: int = 1,
    memory: Any = None,
    job: dict[str, Any] | None = None,
    experiment: str | None = None,
    include_action_learning: bool = True,
    include_memory_policy: bool = True,
    include_episode_priors: bool = True,
    include_champion_chains: bool = True,
    include_combo_policy: bool = True,
    include_live_ab: bool = True,
    generations: int = 2,
    population: int = 6,
    max_nodes: int = 6,
    timeout_ms: int = 5_000,
    max_evaluations: int = 200_000,
) -> dict[str, Any]:
    """Run one bounded, crash-isolated tick across all six gated learning loops."""
    base = Path(state_dir)
    base.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    now = int(time.time())
    seed = max(0, int(cycle))
    before = _tracked_ledger_snapshot(base)

    # Share one validated job across the factorization-backed loops when caller
    # did not supply a custom one, keeping the tick coherent and fast.
    shared_job = (
        arms.validate_job(job)
        if job is not None
        else select_verification_job(base, seed=seed, max_evaluations=max_evaluations, timeout_ms=timeout_ms)["job"]
    )

    plan: list[tuple[str, bool, Any]] = [
        ("action_learning", include_action_learning, lambda: tick_action_learning(base)),
        ("memory_policy", include_memory_policy, lambda: tick_memory_policy(base, memory=memory)),
        ("episode_priors", include_episode_priors, lambda: tick_episode_priors(
            base, job=shared_job, seed=seed, generations=generations,
            branching=2, max_nodes=max_nodes, timeout_ms=timeout_ms, max_evaluations=max_evaluations)),
        ("champion_chains", include_champion_chains, lambda: tick_champion_chains(
            base, job=shared_job, seed=seed, generations=generations,
            population=population, max_evaluations=max_evaluations, timeout_ms=timeout_ms)),
        ("combo_policy", include_combo_policy, lambda: tick_combo_policy(
            base, job=shared_job, seed=seed, max_evaluations=max_evaluations, timeout_ms=timeout_ms)),
        ("live_ab", include_live_ab, lambda: tick_live_ab(
            base, job=shared_job, experiment=experiment, seed=seed,
            max_evaluations=max_evaluations, timeout_ms=timeout_ms)),
    ]

    results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name, enabled, runner in plan:
        if not enabled:
            results[name] = {"loop": name, "status": "disabled", "emitted": False}
            continue
        try:
            results[name] = runner()
        except Exception as exc:  # noqa: BLE001 - one loop never breaks the others
            msg = f"{type(exc).__name__}: {str(exc)[:180]}"
            results[name] = {"loop": name, "status": "error", "emitted": False, "error": msg}
            errors.append(f"{name}: {msg}")

    after = _tracked_ledger_snapshot(base)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    updated = [name for name in _LOOP_NAMES if results.get(name, {}).get("status") == "updated"]
    kept = [name for name in _LOOP_NAMES if results.get(name, {}).get("status") == "kept_incumbent"]
    gated = [name for name in _LOOP_NAMES if results.get(name, {}).get("status") == "gated_rejected"]
    skipped = [name for name in _LOOP_NAMES if results.get(name, {}).get("status") in ("skipped_no_evidence", "disabled")]

    receipt = {
        "version": VERSION,
        "at": now,
        "cycle": int(cycle),
        "ok": len(errors) == 0,
        "elapsed_ms": elapsed_ms,
        "updated": updated,
        "kept_incumbent": kept,
        "gated_rejected": gated,
        "skipped": skipped,
        "errors": errors[:6],
        "ledger_before": before,
        "ledger_after": after,
        "loops": results,
        "native_weights_changed": False,
    }

    loops_dir = base / "learning-loops"
    try:
        _append_bounded_jsonl(loops_dir / "ledger.jsonl", receipt)
        _atomic_write_json(loops_dir / "status.json", {
            "version": VERSION,
            "updated_at": now,
            "last_cycle": int(cycle),
            "ok": receipt["ok"],
            "elapsed_ms": elapsed_ms,
            "updated": updated,
            "kept_incumbent": kept,
            "gated_rejected": gated,
            "skipped": skipped,
            "errors": errors[:6],
            "ledger_after": after,
            "loops": {
                name: {
                    "status": results[name].get("status"),
                    "emitted": bool(results[name].get("emitted")),
                    "path": results[name].get("path"),
                    "gate": results[name].get("gate"),
                }
                for name in _LOOP_NAMES
                if name in results
            },
        })
    except OSError:
        pass

    return receipt


def compact_cycle_summary(receipt: dict[str, Any]) -> dict[str, Any]:
    """Bounded ~250-byte JSON-safe summary suitable for ``night-autonomy.jsonl``."""
    if not isinstance(receipt, dict):
        return {"ok": False, "error": "learning loops returned no receipt"}
    summary: dict[str, Any] = {
        "ok": bool(receipt.get("ok")),
        "elapsed_ms": float(receipt.get("elapsed_ms") or 0.0),
        "updated": list(receipt.get("updated") or [])[:len(_LOOP_NAMES)],
        "kept": list(receipt.get("kept_incumbent") or [])[:len(_LOOP_NAMES)],
        "gated": list(receipt.get("gated_rejected") or [])[:len(_LOOP_NAMES)],
        "skipped": list(receipt.get("skipped") or [])[:len(_LOOP_NAMES)],
    }
    errs = receipt.get("errors")
    if isinstance(errs, list) and errs:
        summary["errors"] = [str(e)[:160] for e in errs[:2]]
    if isinstance(receipt.get("error"), str):
        summary["error"] = receipt["error"][:200]
    after = receipt.get("ledger_after")
    if isinstance(after, dict) and type(after.get("present")) is int:
        summary["ledger_present"] = after["present"]
    return summary


def learning_loops_status(state_dir: str | Path) -> dict[str, Any]:
    """Read-only status of the gated learning loops and their live artifacts."""
    base = Path(state_dir)
    status_path = base / "learning-loops" / "status.json"
    ledger_path = base / "learning-loops" / "ledger.jsonl"
    last_status = None
    if status_path.is_file():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                last_status = loaded
        except (OSError, ValueError):
            last_status = {"error": "unreadable status.json"}
    ticks = 0
    if ledger_path.is_file():
        try:
            ticks = sum(1 for ln in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
        except OSError:
            ticks = 0
    return {
        "version": VERSION,
        "ticks_recorded": ticks,
        "artifacts": {
            "action_priors": (base / "action-priors.json").is_file(),
            "ab_policy": (base / "ab-policy.json").is_file(),
            "memory_policy": (base / "memory-policy.json").is_file(),
            "episode_priors": (
                (base / "combo-organism" / "episode-priors.json").is_file()
                or (base / "omni-organism" / "episode-priors.json").is_file()
            ),
            "champion_chains": (base / "chains.json").is_file(),
            "combo_policy": (base / "combo-policy.json").is_file(),
            "combo_policy_int8": (base / "combo-policy.json.int8.json").is_file(),
        },
        "ledger_snapshot": _tracked_ledger_snapshot(base),
        "last_tick": last_status,
    }
