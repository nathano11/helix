"""Chain learner: evolve which methods to combine, in what order, with
what budget split.

A chain is a sequence of (strategy, budget_fraction) stages. Each stage
dispatches through the normal verified path on the remaining composite,
so every stage carries its own receipt and the chain's result is exactly
as verified as a single dispatch. Chains breed by crossover (prefix +
suffix splicing) and mutation (stage replacement, fraction adjustment,
stage insertion/dropping) over generations, ranked by (fully factored,
fewer evaluations, deterministic tie-break). The best chain per bucket
persists in chains.json and feeds the combo learner as its chain layer.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

from . import arms
from .contribution import bucket_key, detect_features

VERSION = "chains-v1"
MAX_STAGES = 4
FRACTIONS = (0.25, 0.33, 0.5, 0.67, 0.75, 1.0)


def validate_chain(chain, registry=None) -> None:
    if not isinstance(chain, (list, tuple)) or not chain or len(chain) > MAX_STAGES:
        raise ValueError("chain must hold 1-4 stages")
    if registry is None:
        registry = list(arms.strategies_for("integer_factorization"))
    for stage in chain:
        if (not isinstance(stage, (list, tuple)) or len(stage) != 2
                or stage[0] not in registry
                or not isinstance(stage[1], (int, float))
                or not 0.0 < stage[1] <= 1.0):
            raise ValueError(f"invalid chain stage: {stage}")


def run_chain(job, chain, max_evaluations, timeout_ms, deadline=None) -> dict:
    """Execute every stage as its own verified dispatch on the remaining
    composite; return receipts, factors, cost, and status."""
    registry = list(arms.strategies_for("integer_factorization"))
    validate_chain(chain, registry)
    problem = job.get("problem", {})
    remaining = problem.get("n")
    if not isinstance(remaining, int) or remaining < 2:
        raise ValueError("chain jobs need an integer n >= 2")
    factors = []
    receipts = []
    evaluations = 0
    elapsed_ms = 0.0
    for stage_no, (strategy, fraction) in enumerate(chain):
        if remaining == 1:
            break
        if deadline is not None and time.perf_counter() > deadline:
            break
        stage_budget = max(1, int(max_evaluations * fraction))
        stage_timeout = max(1000, int(timeout_ms * fraction))
        stage_job = {"kind": "integer_factorization", "problem": {"n": remaining},
                     "budget": {"max_evaluations": stage_budget,
                                "timeout_ms": stage_timeout},
                     "verify": job.get("verify", "independent_prime_product")}
        receipt = arms.dispatch(stage_job, strategy=strategy, compare_baseline=False)
        receipts.append(receipt)
        cost = receipt.get("cost", {})
        evaluations += cost.get("evaluations", 0)
        elapsed_ms += cost.get("elapsed_ms", 0.0)
        if receipt.get("status") == "verified":
            factors = sorted(receipt.get("candidate", {}).get("factors", []))
            remaining = 1
            break
        found = receipt.get("candidate", {}).get("factors", []) or []
        product = 1
        for factor in found:
            if isinstance(factor, int) and factor > 1 and remaining % factor == 0:
                product *= factor
        if product > 1 and remaining % product == 0:
            factors = sorted(factors + found)
            remaining //= product
        if remaining == 1:
            break
    fully = remaining == 1
    return {"status": "completed" if fully else "partial",
            "fully_factored": fully, "remaining": remaining,
            "factors": sorted(set(factors)), "chain": list(chain),
            "receipts": receipts, "evaluations": evaluations,
            "elapsed_ms": elapsed_ms}


def _seed_chains(registry, count, rng):
    chains = [[(name, 1.0)] for name in registry]
    while len(chains) < count:
        length = rng.randint(2, min(3, MAX_STAGES))
        stages = []
        used_budget = 0.0
        for _ in range(length):
            fraction = rng.choice(FRACTIONS)
            if used_budget + fraction > 1.0:
                fraction = max(0.25, 1.0 - used_budget)
            if fraction <= 0:
                break
            stages.append([rng.choice(registry), fraction])
            used_budget += fraction
        if stages:
            chains.append(stages)
    return chains[:count]


def _crossover(parent_a, parent_b, rng):
    cut_a = rng.randint(1, len(parent_a))
    cut_b = rng.randint(1, len(parent_b))
    child = [list(stage) for stage in parent_a[:cut_a]] + [list(stage) for stage in parent_b[cut_b:]]
    merged = []
    for stage in child:
        if not merged or merged[-1][0] != stage[0]:
            merged.append(stage)
    return merged[:MAX_STAGES] or merged


def _mutate(chain, registry, rng):
    mutated = [list(stage) for stage in chain]
    if not mutated:
        return chain
    action = rng.choice(("strategy", "fraction", "insert", "drop"))
    index = rng.randrange(len(mutated))
    if action == "strategy":
        mutated[index][0] = rng.choice(registry)
    elif action == "fraction":
        fraction = mutated[index][1]
        fraction = min(1.0, max(0.25, fraction + rng.choice((-0.25, 0.25))))
        mutated[index][1] = fraction
    elif action == "insert" and len(mutated) < MAX_STAGES:
        mutated.insert(index, [rng.choice(registry), rng.choice(FRACTIONS)])
    elif action == "drop" and len(mutated) > 1:
        mutated.pop(index)
    return mutated[:MAX_STAGES]


def evolve_chains(job, generations=3, population=8, seed=0,
                  max_evaluations=4_000_000, timeout_ms=60_000) -> dict:
    """Breed chains over generations; return the ranked survivors with the
    champion. Every chain execution is budget-bounded stage by stage."""
    registry = list(arms.strategies_for("integer_factorization"))
    rng = random.Random(seed)
    chains = _seed_chains(registry, population, rng)
    results = []
    for generation in range(generations):
        scored = []
        deadline = time.perf_counter() + timeout_ms * 4
        for chain in chains:
            try:
                result = run_chain(job, chain, max_evaluations, timeout_ms, deadline)
            except (ValueError, OverflowError):
                continue
            scored.append((result, chain))
        scored.sort(key=lambda item: (not item[0]["fully_factored"],
                                      item[0]["evaluations"],
                                      json.dumps(item[1], sort_keys=True)))
        survivors = [chain for _result, chain in scored[:max(1, population // 2)]]
        children = list(survivors)
        while len(children) < population:
            children.append(_mutate(_crossover(rng.choice(survivors),
                                               rng.choice(survivors), rng),
                                    registry, rng))
        results.extend((result, generation) for result, _chain in scored)
        chains = children
    champion = None
    for result, _generation in results:
        if result["fully_factored"] and (champion is None
                or result["evaluations"] < champion["evaluations"]):
            champion = result
    return {"champion": champion, "population": chains,
            "results": [{"generation": generation, "chain": result["chain"],
                         "fully_factored": result["fully_factored"],
                         "evaluations": result["evaluations"]}
                        for result, generation in results],
            "generations": generations, "population": population, "seed": seed}


def save_chains(path: str, buckets: dict) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"version": VERSION, "buckets": buckets},
                     indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=str(dst.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:
        from .audit import append_audit
        append_audit(dst.parent, "champion_chains_written",
                     {"version": VERSION, "buckets": len(buckets)})
    except ImportError:
        pass


def load_chains(path: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (type(payload) is not dict or payload.get("version") != VERSION
            or type(payload.get("buckets")) is not dict):
        raise ValueError("chains file failed validation")
    return payload


def chain_for_n(n: int, table: dict) -> list | None:
    """The learned chain for n's bucket, or None."""
    key = bucket_key(detect_features(n))
    entry = table.get("buckets", {}).get(key)
    if isinstance(entry, dict) and isinstance(entry.get("chain"), list):
        return entry["chain"]
    return None
