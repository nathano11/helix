"""Curriculum study: does ordering training jobs by difficulty beat random?

Simulation-only and honestly labeled as such: the study compares two
orderings against a caller-supplied learn() callback (a stand-in for a
learner that consumes one job and reports success). It changes no
default anywhere and produces no dispatch change - the report is a
measurement on the supplied simulation, nothing more.

Ordering: jobs are bucketed by difficulty (bit-length for
factorization), sorted into increasing blocks, with the hardest job of
each window moved to the front so every window carries one difficulty
spike - an explicit guard against overfitting the easy band.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

WINDOW_DEFAULT = 8


def band(job) -> str:
    """Difficulty bucket. Factorization: bit-length decades; the other
    kinds fall back to a bounded size key; unknown kinds keep their name."""
    if not isinstance(job, dict):
        return "kind:invalid"
    kind = job.get("kind", "unknown")
    if kind == "integer_factorization":
        problem = job.get("problem") if isinstance(job.get("problem"), dict) else {}
        n = problem.get("n", 0)
        bits = n.bit_length() if isinstance(n, int) and n > 0 else 0
        if bits <= 32:
            return "bits:<=32"
        if bits <= 64:
            return "bits:33-64"
        if bits <= 96:
            return "bits:65-96"
        if bits <= 128:
            return "bits:97-128"
        return "bits:>128"
    if kind == "bounded_integer_minimization":
        domain = job.get("domain") if isinstance(job.get("domain"), dict) else {}
        lo, hi = domain.get("x_min"), domain.get("x_max")
        size = hi - lo + 1 if type(lo) is int and type(hi) is int else 0
        return "size:" + ("small" if size <= 100 else "large")
    if kind == "numeric_pattern_fit":
        problem = job.get("problem") if isinstance(job.get("problem"), dict) else {}
        samples = problem.get("training", [])
        size = len(samples) if isinstance(samples, list) else 0
        return "samples:" + ("small" if size <= 16 else "large")
    return "kind:" + str(kind)


def order_curriculum(jobs, window=WINDOW_DEFAULT):
    """Increasing-difficulty blocks; the hardest job of each window is
    interleaved to the front of that window. Stable and deterministic:
    equal bands keep their original relative order."""
    if type(jobs) not in (list, tuple):
        raise ValueError("jobs must be a list")
    if type(window) is not int or not 1 <= window <= 64:
        raise ValueError("window must be an integer from 1 through 64")
    indexed = sorted(enumerate(jobs), key=lambda pair: (band(pair[1]), pair[0]))
    ordered = []
    offset = 0
    total = len(indexed)
    while offset < total:
        block = indexed[offset:offset + window]
        offset += window
        if len(block) > 1:
            hardest = max(block, key=lambda pair: (band(pair[1]), pair[0]))
            block = [hardest] + [pair for pair in block if pair[0] != hardest[0]]
        ordered.extend(block)
    return [jobs[index] for index, _ in ordered]


def _outcome_verified(outcome) -> bool:
    if isinstance(outcome, dict):
        return bool(outcome.get("verified"))
    return bool(outcome)


def study(state_dir, jobs, learn=None, seed=0, window=WINDOW_DEFAULT):
    """Simulation-only comparison. Jobs are stratified into two halves
    (alternating by difficulty so both halves share the difficulty mix);
    one half trains in curriculum order, the other in a seeded random
    order. learn(job, order_index) -> verified outcome. The report is
    written atomically to <state_dir>/curriculum-study.json and
    returned. A strict winner needs strictly more verified outcomes."""
    if type(jobs) not in (list, tuple):
        raise ValueError("jobs must be a list")
    if learn is None:
        learn = lambda job, order: False
    if not callable(learn):
        raise ValueError("learn must be callable")
    if len(jobs) < 2:
        report = {"winner": "insufficient", "jobs": len(jobs),
                  "model": "simulation-only comparison on the supplied learn callback; not a dispatch change"}
        _save(state_dir, report)
        return report
    stratified = sorted(enumerate(jobs), key=lambda pair: (band(pair[1]), pair[0]))
    half_a = [jobs[i] for offset, (i, _) in enumerate(stratified) if offset % 2 == 0]
    half_b = [jobs[i] for offset, (i, _) in enumerate(stratified) if offset % 2 == 1]
    curriculum_order = order_curriculum(half_a, window=window)
    random_order = [half_b[i] for i in random.Random(seed).sample(range(len(half_b)), len(half_b))]
    curriculum_wins = 0
    random_wins = 0
    curriculum_curve = []
    random_curve = []
    for order_index, job in enumerate(curriculum_order):
        if _outcome_verified(learn(job, order_index)):
            curriculum_wins += 1
        curriculum_curve.append(curriculum_wins)
    for order_index, job in enumerate(random_order):
        if _outcome_verified(learn(job, order_index)):
            random_wins += 1
        random_curve.append(random_wins)
    winner = "curriculum" if curriculum_wins > random_wins else (
        "random" if random_wins > curriculum_wins else "tie")
    report = {
        "winner": winner,
        "curriculum_wins": curriculum_wins,
        "random_wins": random_wins,
        "curriculum_curve": curriculum_curve,
        "random_curve": random_curve,
        "jobs": len(jobs),
        "seed": seed,
        "window": window,
        "model": "simulation-only comparison on the supplied learn callback; not a dispatch change",
    }
    _save(state_dir, report)
    return report


def _save(state_dir, report):
    target = Path(state_dir) / "curriculum-study.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(report, stream, separators=(",", ":"), sort_keys=True)
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
