"""Finite recipe ancestry, verified reconsolidation, and resumable local episodes.

DNA executes a fixed-field recipe: strategy, mutation rate and exploration rate.
Installed arms are deterministic, so equivalent strategies are evaluated once
per episode; genetic variants can breed but earn no duplicate task evidence.
Native Qwen routing and policy promotion are deliberately separate operations.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

from . import arms
from .dyadic import DyadicPoint, decode, encode

VERSION = "bounded-organism-v4"
MAX_CHECKPOINT_BYTES = 8 * 1024 * 1024
MAX_WORKERS = 32


def _pool_initializer(key):
    """Worker processes share the episode receipt key so the parent can
    re-authenticate every receipt exactly as in serial evaluation."""
    from . import arms as worker_arms
    worker_arms._RECEIPT_KEY = key


def _dispatch_for_pool(job, strategy):
    """Picklable dispatch used by the parallel evaluation pool."""
    from . import arms as worker_arms
    return worker_arms.dispatch(job, strategy=strategy, compare_baseline=True)


def sweep_episode(args):
    """One independent episode for the parallel seed swarm (picklable).

    Each seed gets its own checkpoint directory while every episode shares
    the same authenticated strategy learner, whose file lock serializes
    observations across processes. Memory recording is disabled here so no
    SQLite database is shared between processes.
    """
    state_dir, job, seed, generations, branching, max_nodes, timeout_ms, workers = args
    from .genome_learning import StrategyGeneMemory
    runner = OrganismRunner(Path(state_dir) / "swarm" / f"seed-{seed:03d}" / "organism",
                            gene_memory=StrategyGeneMemory(Path(state_dir) / "learner"))
    report = runner.run(job, generations=generations, branching=branching,
                        max_nodes=max_nodes, seed=seed, timeout_ms=timeout_ms,
                        workers=workers)
    return {"seed": seed, "status": report["status"], "nodes": len(report["nodes"]),
            "run_id": report["run_id"],
            "champion_strategy": (report["champion"] or {}).get("strategy"),
            "champion_candidate": report["champion_candidate"],
            "dispatch_calls": report["cost"]["dispatch_calls"],
            "parallel_workers_used": report["cost"]["parallel_workers_used"]}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def recipe_dna(strategy_id, mutation_rate=64, exploration_rate=32):
    """Pack version8 | strategy8 | mutation8 | exploration8 as 16 letters.

    Rates are byte thresholds over 256 draws. Exploration retains a nonzero
    floor; neither gene can modify the job, verifier, registry or budgets.
    """
    if (type(strategy_id) is not int or not 0 <= strategy_id <= 255 or
            type(mutation_rate) is not int or not 0 <= mutation_rate <= 255 or
            type(exploration_rate) is not int or not 1 <= exploration_rate <= 255):
        raise ValueError("recipe fields exceed their fixed-width integer bounds")
    payload = (2 << 24) | (strategy_id << 16) | (mutation_rate << 8) | exploration_rate
    x = sum(((payload >> (2*i)) & 1) << i for i in range(16))
    y = sum(((payload >> (2*i+1)) & 1) << i for i in range(16))
    return decode(DyadicPoint(x, y, 16))


def decode_recipe(dna):
    point = encode(dna)
    if point.depth != 16:
        raise ValueError("recipe DNA must contain exactly 16 letters")
    payload = sum(((point.x >> i) & 1) << (2*i) | ((point.y >> i) & 1) << (2*i+1) for i in range(16))
    if payload >> 24 != 2 or payload & 255 == 0:
        raise ValueError("unsupported recipe interpreter version")
    return {"version": 2, "strategy_id": (payload >> 16) & 255,
            "mutation_rate": (payload >> 8) & 255, "exploration_rate": payload & 255}


def pack_recipe(dna):
    """Return four actual payload bytes, distinct from 16 display characters."""
    genes = decode_recipe(dna)
    payload = (genes["version"] << 24) | (genes["strategy_id"] << 16) | (genes["mutation_rate"] << 8) | genes["exploration_rate"]
    return payload.to_bytes(4, "big")


def unpack_recipe(payload):
    if type(payload) is not bytes or len(payload) != 4 or payload[0] != 2:
        raise ValueError("packed recipe must contain four bytes with version 2")
    return recipe_dna(payload[1], payload[2], payload[3])


def breed_recipe(dna, rng, strategy_count, prefer=None):
    """Execute inherited genes to create a bounded offspring recipe.

    Exploration prefers strategies named in ``prefer`` (typically the ones
    never dispatched this episode) when any remain, otherwise any installed
    strategy. Mutation chooses a different strategy. The parent's mutation
    rate also governs small edits of its two rate genes. This is executable
    inheritance, not a demonstrated rate optimizer; rate-gene improvements
    require separate paired experiments.
    """
    genes = decode_recipe(dna)
    if type(strategy_count) is not int or not 1 <= strategy_count <= 256 or genes["strategy_id"] >= strategy_count:
        raise ValueError("recipe strategy is outside the installed registry")
    if prefer is not None:
        if (type(prefer) not in (tuple, list) or
                any(type(i) is not int or not 0 <= i < strategy_count for i in prefer)):
            raise ValueError("prefer must name installed strategies")
        prefer = sorted(set(prefer))
    strategy = genes["strategy_id"]
    explored = rng.randrange(256) < genes["exploration_rate"]
    mutated = False
    if explored:
        strategy = prefer[rng.randrange(len(prefer))] if prefer else rng.randrange(strategy_count)
    elif rng.randrange(256) < genes["mutation_rate"] and strategy_count > 1:
        strategy = (strategy + 1 + rng.randrange(strategy_count-1)) % strategy_count
        mutated = True
    mutation_rate, exploration_rate = genes["mutation_rate"], genes["exploration_rate"]
    if rng.randrange(256) < genes["mutation_rate"]:
        mutation_rate = max(0, min(255, mutation_rate + rng.choice((-16, -8, 8, 16))))
    if rng.randrange(256) < genes["mutation_rate"]:
        exploration_rate = max(1, min(255, exploration_rate + rng.choice((-16, -8, 8, 16))))
    child = recipe_dna(strategy, mutation_rate, exploration_rate)
    return child, {"operator": "explore" if explored else "mutate" if mutated else "inherit",
                   "parent_genes": genes, "child_genes": decode_recipe(child)}


EPISODE_PRIORS_VERSION = "episode-priors-v1"
EPISODE_PRIORS_MAX_ENTRIES = 4096


def _load_episode_priors(state_dir) -> dict:
    """Bucket -> {strategy: verified-win count} from prior episodes.
    Structural validation only; a foreign or tampered file is ignored so
    experience can never override the verified-receipt contract."""
    path = Path(state_dir) / "episode-priors.json"
    if not path.is_file() or path.stat().st_size > 1_000_000:
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return {}
    if (type(payload) is not dict or payload.get("version") != EPISODE_PRIORS_VERSION
            or type(payload.get("buckets")) is not dict):
        return {}
    clean = {}
    for key, counts in payload["buckets"].items():
        if type(key) is not str or type(counts) is not dict:
            continue
        clean[key] = {name: count for name, count in counts.items()
                      if type(name) is str and type(count) is int and count > 0}
    return clean


def _save_episode_priors(state_dir, buckets: dict) -> None:
    """Persist bounded episode priors atomically; the least-won entries drop first."""
    import heapq  # noqa: PLC0415
    import os  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    flat = [(count, name, key) for key, counts in buckets.items() for name, count in counts.items()]
    if len(flat) > EPISODE_PRIORS_MAX_ENTRIES:
        keep = heapq.nlargest(EPISODE_PRIORS_MAX_ENTRIES, flat)
        trimmed: dict[str, dict[str, int]] = {}
        for count, name, key in keep:
            trimmed.setdefault(key, {})[name] = count
        buckets = trimmed
    payload = {"version": EPISODE_PRIORS_VERSION, "buckets": buckets}
    dst = Path(state_dir) / "episode-priors.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _offspring_dna(parent_dna, rng, strategy_count, child_statuses=(), prefer=()):
    """One offspring recipe with two executable heuristics.

    A parent whose evaluated children all failed receives a temporary
    exploration boost for this offspring. Exploration prefers strategies
    never dispatched this episode. Both heuristics are recorded in the
    breeding metadata; neither is a demonstrated rate optimizer.
    """
    stagnant = bool(child_statuses) and all(status in ("rejected", "budget_exhausted", "unsupported")
                                              for status in child_statuses)
    source = parent_dna
    meta = {}
    if stagnant:
        genes = decode_recipe(parent_dna)
        boosted = min(255, genes["exploration_rate"] + 64)
        source = recipe_dna(genes["strategy_id"], genes["mutation_rate"], boosted)
        meta["adaptive"] = {"reason": "all prior offspring failed; exploration temporarily raised",
                            "boosted_from": parent_dna, "boosted_exploration_rate": boosted}
    dna, breeding = breed_recipe(source, rng, strategy_count, prefer=prefer)
    breeding.update(meta)
    return dna, breeding


def _solution_genome(candidate, kind):
    identity = _hash(candidate)
    if kind == "integer_factorization" and isinstance(candidate, dict):
        factors = candidate.get("factors")
        if isinstance(factors, list) and len(factors) >= 2 and all(type(x) is int and x >= 2 for x in factors):
            x, y = factors[0], math.prod(factors[1:])
            depth = max(x.bit_length(), y.bit_length())
            if depth <= 64:
                return {"representation": "dyadic_factor_pair", "x": x, "y": y, "depth": depth,
                        "dna": decode(DyadicPoint(x, y, depth)), "canonical_sha256": identity,
                        "scope": "one factor pair; the complete prime factor list stays in the receipt"}
    return {"representation": "canonical_candidate_hash", "canonical_sha256": identity,
            "scope": "identity only; not a reversible DNA encoding of arbitrary answers"}


def _tuple_tree(value):
    return tuple(_tuple_tree(x) for x in value) if isinstance(value, list) else value


def _atomic(path, state):
    payload = {"state": state, "sha256": _hash(state)}
    raw = _canonical(payload)
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError("organism checkpoint exceeds bounded size")
    fd, temporary = tempfile.mkstemp(prefix="organism-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def _locked(path):
    """An OS lock is released on crash; an abandoned file cannot deadlock resume."""
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("organism state is already in use") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("organism state is already in use") from exc
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _snapshot(node):
    return {key: copy.deepcopy(node.get(key)) for key in
            ("id", "parent", "generation", "status", "strategy", "dna", "score", "wall_ms",
             "duplicate_of", "certified_this_run", "solution_genome", "genes", "genome", "origin", "breeding")}


class OrganismRunner:
    def __init__(self, state_dir, memory=None, gene_memory=None):
        started = time.perf_counter()
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if memory is not None and not callable(getattr(memory, "add_verified_receipt", None)):
            raise ValueError("memory must expose add_verified_receipt")
        self.memory = memory
        if gene_memory is None:
            from .genome_learning import StrategyGeneMemory
            self.gene_memory = StrategyGeneMemory(self.state_dir / "strategy-genes")
            self.policy_scope = "organism_authenticated_strategy_learner"
        else:
            if not callable(getattr(gene_memory, "select", None)) or not callable(getattr(gene_memory, "observe", None)):
                raise ValueError("gene_memory must expose select and observe")
            self.gene_memory = gene_memory
            self.policy_scope = "shared_authenticated_strategy_learner"
        self._initialization_ms = (time.perf_counter() - started) * 1000
        self._initialization_charged = False

    def run(self, job, generations=3, branching=2, max_nodes=16, seed=0, timeout_ms=5000,
            *, resume=False, stop_after_generation=None, workers=1, priors=None,
            record_episode_priors=False):
        """Run at most twelve generations / 256 nodes; stop_after_generation is a test pause.

        A generation is an atomic checkpoint. Repeating with resume=True replays
        saved successful strategies to obtain fresh process-local certificates.
        Revalidation costs are separate and do not become new training evidence.
        The deterministic exploration tree and the champion ranking do not
        depend on noisy timing ranks: verified solver work ranks first and
        node id breaks ties; wall time is recorded but never selects.
        """
        started = time.perf_counter()
        init_ms = 0.0 if self._initialization_charged else self._initialization_ms
        self._initialization_charged = True
        normalized = arms.validate_job(job)
        limits = ((generations, 1, 12, "generations"), (branching, 1, 6, "branching"),
                  (max_nodes, 1, 256, "max_nodes"), (seed, 0, 2**32 - 1, "seed"),
                  (timeout_ms, 1, 600_000, "timeout_ms"))
        for value, low, high, label in limits:
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{label} must be an integer from {low} through {high}")
        if type(resume) is not bool:
            raise ValueError("resume must be boolean")
        if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
            raise ValueError(f"workers must be an integer from 1 through {MAX_WORKERS}")
        if stop_after_generation is not None and (type(stop_after_generation) is not int or not 0 <= stop_after_generation < generations):
            raise ValueError("stop_after_generation must identify one configured generation")
        registry = arms.strategies_for(normalized["kind"])
        # Optional contribution-study priors: for factoring jobs a bucket key
        # from runtime-detectable features can reorder the unseen-strategy
        # preference toward that bucket's measured winner. Priors never
        # bypass receipts or budgets; they only shape exploration order.
        prior_key = None
        if priors is not None:
            if type(priors) is not dict or not priors:
                raise ValueError("priors must map bucket keys to strategy names or ordered lists")
            for key, value in priors.items():
                if type(key) is not str:
                    raise ValueError("priors must map bucket keys to strategy names or ordered lists")
                if type(value) is str:
                    values = [value]
                elif type(value) is list and value and all(type(v) is str for v in value):
                    values = value
                else:
                    raise ValueError("priors values must be a strategy name or an ordered list of names")
                unknown = [v for v in values if v not in registry]
                if unknown:
                    raise ValueError(f"priors name unregistered strategies: {unknown}")
        if type(record_episode_priors) is not bool:
            raise ValueError("record_episode_priors must be boolean")
        if (priors is not None or record_episode_priors) and normalized["kind"] == "integer_factorization":
            from .contribution import bucket_key, detect_features
            prior_key = bucket_key(detect_features(normalized["problem"]["n"]))
        episode_priors = (_load_episode_priors(self.state_dir)
                          if record_episode_priors else {})
        # Preserve the caller's entire task contract and per-node work budget.
        # A node starts only if its full original timeout fits the remaining run.
        per_node_ms = normalized["budget"]["timeout_ms"]
        effective_job = copy.deepcopy(normalized)
        config = {"generations": generations, "branching": branching, "max_nodes": max_nodes,
                  "seed": seed, "timeout_ms": timeout_ms, "per_node_timeout_ms": per_node_ms}
        identity = {"job": normalized, "config": config, "registry": list(registry), "arm_version": arms.VERSION, "runner": VERSION}
        run_id = _hash(identity)[:24]
        checkpoint = self.state_dir / ("organism-" + run_id + ".json")
        deadline = started + max(0, timeout_ms - init_ms) / 1000
        with _locked(self.state_dir / "organism.lock"):
            state = self._load(checkpoint, identity, run_id) if resume else {
                "schema_version": 1, "run_id": run_id, "identity": identity, "next_generation": 0,
                "nodes": [], "events": [], "rng_state": random.Random(seed).getstate(),
                "seen_behavior": {}, "seen_genome": {}, "baseline_id": None, "champion_id": None,
                "previous_best_id": None, "memory_recorded": [], "episode_elapsed_ms": 0.0,
                "dispatch_calls": 0, "solver_evaluations": 0, "verification_evaluations": 0, "baseline_evaluations": 0,
                "authentication_rechecks": 0, "revalidation_calls": 0, "resume_count": 0,
                "survivor_ids": [], "gene_observed": [], "gene_selection": self.gene_memory.select(normalized)}
            prior_episode_ms = state["episode_elapsed_ms"]
            recovered_ids = {node["id"] for node in state["nodes"]} if resume else set()
            rng = random.Random()
            rng.setstate(_tuple_tree(state["rng_state"]))
            for node in state["nodes"]:
                node["certified_this_run"] = False
            fresh = set()
            memory_ms = 0.0
            learning_ms = 0.0
            recovery_ms = 0.0
            parallel_used = False
            parallel_fallback_reason = None
            status = "completed"

            def remaining_ms():
                return (deadline - time.perf_counter()) * 1000

            def emit(phase, generation, node_ids):
                state["events"].append({"phase": phase, "generation": generation,
                    "node_ids": list(node_ids), "champion_id": state["champion_id"],
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "nodes": [_snapshot(node) for node in state["nodes"]]})

            def apply(node, receipt, measured, recovery=False):
                state["dispatch_calls"] += 1
                state["solver_evaluations"] += receipt.get("cost", {}).get("evaluations", 0)
                state["verification_evaluations"] += receipt.get("verification", {}).get("cost", {}).get("evaluations", 0)
                base = receipt.get("baseline")
                if isinstance(base, dict) and not base.get("reused_candidate"):
                    state["baseline_evaluations"] += base.get("cost", {}).get("evaluations", 0)
                valid = False
                if remaining_ms() > 0 and receipt.get("status") == "verified":
                    state["authentication_rechecks"] += 1
                    # Updated registries may accept a remaining-time cap. Older
                    # versions are bounded internally; late answers are rejected.
                    params = inspect.signature(arms.verify_receipt).parameters
                    if "timeout_ms" in params:
                        valid = arms.verify_receipt(receipt, timeout_ms=min(30000, max(.001, remaining_ms())))
                    else:
                        valid = arms.verify_receipt(receipt)
                wall_ms = (time.perf_counter() - measured) * 1000
                valid = valid and remaining_ms() > 0
                if recovery:
                    state["revalidation_calls"] += 1
                    node["revalidation_wall_ms"] = wall_ms
                else:
                    node["wall_ms"] = wall_ms
                node["receipt"] = receipt
                node["status"] = "verified" if valid else receipt.get("status", "rejected")
                if not valid and node["status"] == "verified":
                    node["status"] = "rejected"
                node["certified_this_run"] = valid
                node["score"] = [1 if valid else 0,
                                 -receipt.get("cost", {}).get("evaluations", 0),
                                 -wall_ms]
                node["candidate"] = copy.deepcopy(receipt.get("candidate")) if valid else None
                node["solution_genome"] = _solution_genome(node["candidate"], normalized["kind"]) if valid else None
                if valid:
                    fresh.add(node["id"])
                return valid


            def evaluate(node, recovery=False):
                if remaining_ms() < per_node_ms + 1:
                    return False
                measured = time.perf_counter()
                receipt = arms.dispatch(effective_job, strategy=node["strategy"], compare_baseline=True)
                apply(node, receipt, measured, recovery=recovery)
                return True

            def consolidate(generation, replay=False):
                nonlocal memory_ms, learning_ms
                candidates = [node for node in state["nodes"] if node["id"] in fresh and node["status"] == "verified"]
                # Deterministic ranking: verified solver work first, wall time
                # only as a tiebreak, then node id for total stability.
                # Deterministic ranking: verified solver work first, node id
                # next (stable across runs), wall time recorded but never
                # used to pick a champion.
                ranked = sorted(candidates, key=lambda node: (-node["score"][0], -node["score"][1], node["id"]))
                old = state["champion_id"]
                state["champion_id"] = ranked[0]["id"] if ranked else None
                if old != state["champion_id"] and old in fresh:
                    state["previous_best_id"] = old
                chosen = ranked[0] if ranked else None
                # Retain verified behaviors plus distinct generative recipes.
                # Duplicates may breed only by referencing a currently certified
                # identical deterministic behavior. They are never new evidence.
                eligible = [node for node in state["nodes"] if node["id"] in fresh or
                            node["status"] == "duplicate" and node["duplicate_of"] in fresh]
                by_genome = {}
                for node in eligible:
                    by_genome[node["genome_id"]] = node
                variants = sorted(by_genome.values(), key=lambda node: (node["strategy_id"], node["generation"], node["id"]))
                state["survivor_ids"] = [node["id"] for node in variants]
                epoch = generation
                if self.memory is not None and not replay and remaining_ms() > 1:
                    mark = time.perf_counter()
                    if callable(getattr(self.memory, "advance_epoch", None)):
                        epoch = self.memory.advance_epoch()
                    memory_ms += (time.perf_counter() - mark) * 1000
                # A saved/revalidated receipt never supplies another observation.
                if (chosen and self.memory is not None and not replay and chosen["id"] not in recovered_ids and
                        chosen["behavior_id"] not in state["memory_recorded"] and remaining_ms() >= per_node_ms + 1):
                    mark = time.perf_counter()
                    try:
                        kwargs = {"epoch": epoch, "context": normalized["kind"]}
                        if "timeout_ms" in inspect.signature(self.memory.add_verified_receipt).parameters:
                            kwargs["timeout_ms"] = min(30000, max(.001, remaining_ms()))
                        chosen["memory_observation"] = self.memory.add_verified_receipt(chosen["receipt"], **kwargs)
                        state["memory_recorded"].append(chosen["behavior_id"])
                    except (ValueError, RuntimeError, OSError) as exc:
                        chosen["memory_observation"] = {"status": "rejected", "reason": str(exc)}
                    memory_ms += (time.perf_counter() - mark) * 1000
                for node in candidates:
                    if (not replay and node["id"] not in recovered_ids and
                            node["behavior_id"] not in state["gene_observed"] and remaining_ms() > 1):
                        mark = time.perf_counter()
                        node["gene_observation"] = self.gene_memory.observe(normalized, node["receipt"],
                            replay=False, timeout_ms=min(30000, max(.001, remaining_ms())))
                        state["gene_observed"].append(node["behavior_id"])
                        learning_ms += (time.perf_counter() - mark) * 1000
                emit("consolidating", generation, [node["id"] for node in ranked])

            if resume:
                state["resume_count"] += 1
                mark = time.perf_counter()
                # Ignore old MACs completely. Rerun each unique successful arm
                # from the same initial job; duplicate graph nodes stay duplicates.
                for node in state["nodes"]:
                    if node["status"] == "verified" and not evaluate(node, recovery=True):
                        status = "budget_exhausted"
                        break
                recovery_ms = (time.perf_counter() - mark) * 1000
                state["champion_id"] = None
                if status != "budget_exhausted":
                    consolidate(max(0, state["next_generation"] - 1), replay=True)

            parallel_used = False
            for generation in range(state["next_generation"], generations):
                if status == "budget_exhausted" or remaining_ms() <= 1:
                    status = "budget_exhausted"
                    break
                # Snapshot permits rollback without O(G^2*N) deep-copying of historical events!
                prev_events_len = len(state["events"])
                saved_events = state["events"]
                state["events"] = []
                previous = copy.deepcopy(state)
                state["events"] = saved_events
                previous_rng = rng.getstate()
                previous_fresh = set(fresh)
                if generation == 0:
                    plans = [(None, recipe_dna(0), "baseline", None)]
                else:
                    parents = [node for node in state["nodes"] if node["id"] in state["survivor_ids"]]
                    plans = []
                    available = max_nodes - len(state["nodes"])
                    target = min(available, max(1, len(parents)*branching))
                    dispatched = [n["strategy"] for n in state["nodes"] if n["receipt"] is not None]
                    unseen_ids = sorted(i for i, name in enumerate(registry) if name not in dispatched)
                    preferred_order = priors.get(prior_key) if priors and prior_key else None
                    if type(preferred_order) is str:
                        preferred_order = [preferred_order]
                    episode_order = None
                    if episode_priors and prior_key and prior_key in episode_priors:
                        counts = episode_priors[prior_key]
                        episode_order = sorted(counts, key=lambda name: (-counts[name], name))
                    def unseen_key(i):
                        name = registry[i]
                        study_pos = (preferred_order.index(name)
                                     if preferred_order and name in preferred_order
                                     else len(preferred_order or ()))
                        episode_pos = (episode_order.index(name)
                                       if episode_order and name in episode_order
                                       else len(episode_order or ()))
                        return (study_pos, episode_pos, i)
                    unseen_ids.sort(key=unseen_key)
                    inherited_slots = max(0, target - 1)
                    # Fair round-robin: every verified survivor gets one
                    # offspring slot before any parent gets a second, so late
                    # survivors are not starved when the node budget is smaller
                    # than parents*branching. Exploration prefers unseen
                    # strategies and stagnated parents receive a recorded
                    # exploration boost.
                    if parents:
                        for slot in range(inherited_slots):
                            parent = parents[slot % len(parents)]
                            child_statuses = [n["status"] for n in state["nodes"]
                                              if n.get("parent") == parent["id"]]
                            child, breeding = _offspring_dna(parent["dna"], rng, len(registry),
                                                             child_statuses=child_statuses,
                                                             prefer=unseen_ids)
                            plans.append((parent["id"], child, "inherited", breeding))
                    if target > 0:
                        learned = state["gene_selection"].get("strategy_id", 0)
                        selected = learned if generation == 1 and learned != 0 else unseen_ids[0] if unseen_ids else rng.randrange(len(registry))
                        origin = "learned_strategy" if generation == 1 and learned != 0 else "newcomer"
                        plans.append((None, recipe_dna(selected, rng.randrange(32, 193), rng.randrange(8, 97)), origin, None))
                added = []
                for parent, dna, origin, breeding in plans:
                    if len(state["nodes"]) >= max_nodes:
                        break
                    genes = decode_recipe(dna)
                    strategy_id = genes["strategy_id"]
                    strategy = registry[strategy_id]
                    genome_id = _hash({"kind": normalized["kind"], "dna": dna})
                    behavior_id = _hash({"job": effective_job, "arm_version": arms.VERSION, "strategy": strategy})
                    node = {"id": f"node-{len(state['nodes']):03d}", "parent": parent, "generation": generation,
                            "strategy": strategy, "strategy_id": strategy_id, "genes": genes, "dna": dna,
                            "genome": {"schema_version": 2, "depth": 16, "packed_hex": pack_recipe(dna).hex(),
                                       "packed_bits": 32, "packed_bytes": 4, "display_ascii_bytes": 16,
                                       "scope": "exact fixed-width recipe representation; no arbitrary information compression"},
                            "origin": origin, "breeding": breeding,
                            "genome_id": genome_id, "behavior_id": behavior_id, "status": "pending", "score": None,
                            "wall_ms": None, "duplicate_of": None, "certified_this_run": False,
                            "candidate": None, "solution_genome": None, "receipt": None}
                    state["nodes"].append(node)
                    added.append(node)
                if not added:
                    status = "node_limit_reached"
                    break
                emit("expanding", generation, [node["id"] for node in added])
                incomplete = False
                dispatchable = []
                for node in added:
                    duplicate = state["seen_genome"].get(node["genome_id"]) or state["seen_behavior"].get(node["behavior_id"])
                    if duplicate:
                        node["status"], node["duplicate_of"] = "duplicate", duplicate
                        node["duplicate_reason"] = "same genome or same deterministic strategy; no additional evidence"
                        continue
                    # Reserve within-generation identities exactly like the
                    # serial loop, so sibling duplicates are never dispatched.
                    state["seen_genome"][node["genome_id"]] = node["id"]
                    state["seen_behavior"][node["behavior_id"]] = node["id"]
                    dispatchable.append(node)
                if generation == 0 and dispatchable:
                    state["baseline_id"] = dispatchable[0]["id"]
                if workers > 1 and len(dispatchable) >= 2 and remaining_ms() >= per_node_ms + 1:
                    try:
                        import concurrent.futures
                        pool = concurrent.futures.ProcessPoolExecutor(
                            max_workers=min(workers, len(dispatchable)),
                            initializer=_pool_initializer, initargs=(arms._RECEIPT_KEY,))
                    except (ImportError, OSError, RuntimeError, ValueError):
                        pool = None
                    if pool is not None:
                        measured = time.perf_counter()
                        strategies = [node["strategy"] for node in dispatchable]
                        try:
                            from concurrent.futures.process import BrokenProcessPool
                            futures = [pool.submit(_dispatch_for_pool, effective_job, strategy)
                                       for strategy in strategies]
                            receipts = []
                            for future in futures:
                                rem_s = max(0.001, remaining_ms() / 1000.0)
                                receipts.append(future.result(timeout=rem_s))
                            pool.shutdown(wait=True)
                        except (BrokenProcessPool, TimeoutError, concurrent.futures.TimeoutError) as exc:
                            pool.shutdown(wait=False, cancel_futures=True)
                            receipts = None
                            parallel_fallback_reason = str(exc)
                        if receipts is not None:
                            for node, receipt in zip(dispatchable, receipts):
                                apply(node, receipt, measured)
                            parallel_used = True
                        else:
                            for node in dispatchable:
                                if not evaluate(node):
                                    incomplete = True
                                    break
                    else:
                        for node in dispatchable:
                            if not evaluate(node):
                                incomplete = True
                                break
                else:
                    for node in dispatchable:
                        if not evaluate(node):
                            incomplete = True
                            break

                if incomplete:
                    # Charges/time for attempted work remain real even when its
                    # incomplete generation is not committed as reusable evidence.
                    for key in ("dispatch_calls", "solver_evaluations", "verification_evaluations", "baseline_evaluations", "authentication_rechecks"):
                        previous[key] = state[key]
                    previous["events"] = state["events"][:prev_events_len]
                    state = previous
                    rng.setstate(previous_rng)
                    fresh = previous_fresh
                    status = "budget_exhausted"
                    break
                emit("evaluating", generation, [node["id"] for node in added])
                consolidate(generation)
                state["next_generation"] = generation + 1
                state["rng_state"] = rng.getstate()
                state["episode_elapsed_ms"] = prior_episode_ms + (time.perf_counter() - started) * 1000 + init_ms
                _atomic(checkpoint, state)
                if remaining_ms() <= 0:
                    status = "budget_exhausted"
                    break
                if stop_after_generation == generation:
                    status = "paused"
                    break
            elapsed_ms = (time.perf_counter() - started) * 1000 + init_ms
            state["episode_elapsed_ms"] = prior_episode_ms + elapsed_ms
            state["rng_state"] = rng.getstate()
            # In-memory freshness flags are informational only; on resume they
            # are reset before all candidate certification decisions.
            _atomic(checkpoint, state)
            elapsed_ms = (time.perf_counter() - started) * 1000 + init_ms
            if elapsed_ms >= timeout_ms:
                status = "budget_exhausted"
            current = next((node for node in state["nodes"] if node["id"] == state["champion_id"] and node["id"] in fresh), None)
            ranked = sorted((node for node in state["nodes"] if node["id"] in fresh), key=lambda node: (-node["score"][0], -node["score"][1], node["id"]))
            logical = [{key: node.get(key) for key in ("id", "parent", "generation", "strategy", "dna", "status", "candidate", "duplicate_of")} for node in state["nodes"]]
            report = {"schema_version": 1, "runner_version": VERSION, "status": status, "run_id": run_id,
                    "job": normalized, "effective_job": effective_job, "config": config,
                    "nodes": copy.deepcopy(state["nodes"]), "events": copy.deepcopy(state["events"]),
                    "champion": _snapshot(current) if current else None, "champion_candidate": copy.deepcopy(current["candidate"]) if current else None,
                    "champion_id": current["id"] if current else None, "previous_best_id": state["previous_best_id"],
                    "baseline_id": state["baseline_id"], "observed_ranking": [node["id"] for node in ranked],
                    "completed_generations": state["next_generation"], "checkpoint_path": str(checkpoint),
                    "survivor_ids": state["survivor_ids"], "gene_selection": state["gene_selection"],
                    "gene_observations": [{"node_id": node["id"], **node["gene_observation"]}
                                          for node in state["nodes"] if "gene_observation" in node],
                    "persistent_strategy_updates": [{"node_id": node["id"], **node["gene_observation"]}
                        for node in state["nodes"] if node["id"] not in recovered_ids and node.get("gene_observation", {}).get("updated")],
                    "policy_scope": self.policy_scope,
                    "logical_digest": _hash(logical), "resumed": resume,
                    "cost": {"total_elapsed_ms": elapsed_ms, "episode_elapsed_ms": prior_episode_ms + elapsed_ms,
                        "workers_configured": workers, "parallel_workers_used": workers if parallel_used else 1,
                        "parallel_fallback_reason": parallel_fallback_reason,
                        "initialization_ms": init_ms, "memory_ms": memory_ms, "learning_ms": learning_ms, "revalidation_ms": recovery_ms,
                        "dispatch_calls": state["dispatch_calls"], "revalidation_calls": state["revalidation_calls"],
                        "solver_evaluations": state["solver_evaluations"], "verification_evaluations": state["verification_evaluations"],
                        "baseline_evaluations": state["baseline_evaluations"],
                        "dispatch_total_evaluations": state["solver_evaluations"] + state["verification_evaluations"] + state["baseline_evaluations"],
                        "authentication_rechecks": state["authentication_rechecks"],
                        "authentication_recheck_evaluation_cap_each": arms.MAX_EVALUATIONS,
                        "deadline_overrun_ms": max(0.0, elapsed_ms-timeout_ms)},
                    "native_policy_promoted": False, "strategy_policy_promoted": False,
                    "claims": {"genes": "strategy executes an installed arm; inherited mutation and exploration bytes execute offspring generation",
                        "promotion": "episode winners never bypass admission; persistent strategy evidence updates and reuse follow the authenticated learner gate",
                        "rate_gene_superiority": "not established; requires separate paired recipe experiments",
                        "reconsolidation": "only freshly independently verified candidates are eligible",
                        "timing": "observed local total node time including authentication/recheck; provisional with shared verifier cache",
                        "tree": "finite seeded breeding from verified survivors with reserved newcomer slots; offspring slots are distributed round-robin across survivors; exploration prefers unseen strategies and stagnated parents receive a recorded exploration boost; wall ranks do not choose ancestry",
                        "ranking": "champion and observed ranking use deterministic verified solver work first with node id breaking ties; wall time is recorded but never selects a champion",
                        "budget": "equal effective per-node solver budgets; each independent check/recheck separately capped; global wall deadline cooperatively enforced; late results never count as completed",
                        "speed_advantage": "not established by this single episode",
                        "parallel": "with workers > 1, independent node dispatches may run through a local process pool that shares the episode receipt key; receipts, logical results and checkpoints are identical to the serial path"}}
            # Include report construction and both checkpoint writes in the
            # returned physical time. The durable checkpoint stores the prefix
            # measured immediately before its final write.
            final_elapsed = (time.perf_counter()-started)*1000 + init_ms
            report["cost"].update(total_elapsed_ms=final_elapsed,
                episode_elapsed_ms=prior_episode_ms+final_elapsed,
                deadline_overrun_ms=max(0., final_elapsed-timeout_ms),
                persisted_elapsed_scope="through final checkpoint serialization start; returned time includes final write and report construction")
            if final_elapsed >= timeout_ms:
                report["status"] = "budget_exhausted"
            if record_episode_priors and prior_key and report["status"] == "completed":
                # Every verified node is a measured win for its bucket; the
                # episode-priors file accumulates these across episodes and
                # only ever influences the unseen-strategy ordering.
                buckets = _load_episode_priors(self.state_dir)
                for node in state["nodes"]:
                    if node.get("status") == "verified":
                        name = node.get("strategy")
                        if name in registry:
                            entry = buckets.setdefault(prior_key, {})
                            entry[name] = entry.get(name, 0) + 1
                _save_episode_priors(self.state_dir, buckets)
            return report

    def _load(self, path, identity, run_id):
        if not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("no bounded checkpoint exists for this exact run configuration")
        payload = json.loads(path.read_text(encoding="utf-8"))
        state = payload.get("state")
        if not isinstance(state, dict) or payload.get("sha256") != _hash(state):
            raise ValueError("checkpoint integrity check failed")
        if state.get("schema_version") != 1 or state.get("identity") != identity or state.get("run_id") != run_id:
            raise ValueError("checkpoint job, configuration or interpreter changed")
        nodes = state.get("nodes")
        if (not isinstance(nodes, list) or len(nodes) > identity["config"]["max_nodes"] or
                type(state.get("next_generation")) is not int or not 0 <= state["next_generation"] <= identity["config"]["generations"]):
            raise ValueError("invalid checkpoint bounds")
        ids = set()
        registry = identity["registry"]
        for index, node in enumerate(nodes):
            recipe = decode_recipe(node.get("dna"))
            if (node.get("id") != f"node-{index:03d}" or node.get("parent") is not None and node["parent"] not in ids or
                    recipe["strategy_id"] >= len(registry) or node.get("strategy") != registry[recipe["strategy_id"]] or
                    node.get("strategy_id") != recipe["strategy_id"] or node.get("genes") != recipe or
                    node.get("genome", {}).get("packed_hex") != pack_recipe(node["dna"]).hex() or
                    type(node.get("generation")) is not int or not 0 <= node["generation"] < state["next_generation"] or
                    node.get("status") not in ("verified", "rejected", "budget_exhausted", "unsupported", "duplicate")):
                raise ValueError("invalid recipe or ancestry in checkpoint")
            ids.add(node["id"])
            expected_genome = _hash({"kind": identity["job"]["kind"], "dna": node["dna"]})
            expected_behavior = _hash({"job": identity["job"], "arm_version": arms.VERSION, "strategy": node["strategy"]})
            if node.get("genome_id") != expected_genome or node.get("behavior_id") != expected_behavior:
                raise ValueError("checkpoint genome/behavior identity mismatch")
            if node["status"] == "duplicate":
                source = next((n for n in nodes[:index] if n["id"] == node.get("duplicate_of")), None)
                if source is None or source["behavior_id"] != node["behavior_id"] or node.get("receipt") is not None:
                    raise ValueError("invalid duplicate evidence in checkpoint")
        if any(node_id not in ids for mapping in (state.get("seen_behavior", {}), state.get("seen_genome", {})) for node_id in mapping.values()):
            raise ValueError("invalid checkpoint duplicate reference")
        return state
