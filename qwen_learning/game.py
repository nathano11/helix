"""The game_episode kind: bounded deterministic games with exact scores.

The harness hides n targets in [1, max_value] (seeded deterministically
by the job), a strategy proposes one guess per target, and the score is
the number of exact matches - recomputed independently by the verifier.
The learners play through game_study: each strategy's average score is
measured per configuration and the winners are recorded, so the
organism learns which strategy wins each game shape.
"""
from __future__ import annotations

import random

VERSION = "game-v1"
STRATEGIES = ("midpoint", "ascending", "golden", "descending")
MAX_TARGETS = 32
MAX_VALUE = 4096


def hidden_targets(n: int, max_value: int) -> list[int]:
    """Deterministic target list derived from the game parameters."""
    rng = random.Random((n * 1000003 + max_value) % (2**32))
    return [rng.randint(1, max_value) for _ in range(n)]


def propose(strategy: str, n: int, max_value: int) -> list[int]:
    """One deterministic guess sequence per strategy."""
    if strategy == "midpoint":
        return [max(1, max_value // 2)] * n
    if strategy == "ascending":
        return [max(1, min(max_value, (i + 1) * max_value // (n + 1)))
                for i in range(n)]
    if strategy == "golden":
        # Low-discrepancy Weyl golden-ratio sequence covering [1, max_value] uniformly without saturation
        ratio = 0.6180339887498949
        return [max(1, min(max_value, 1 + int((((i + 1) * ratio) % 1.0) * max_value)))
                for i in range(n)]
    if strategy == "descending":
        return [max(1, min(max_value, max_value - ((i + 1) * max_value) // (n + 1)))
                for i in range(n)]
    raise ValueError("unknown game strategy")


def score(guesses: list[int], targets: list[int]) -> int:
    return sum(1 for guess, target in zip(guesses, targets, strict=True) if guess == target)


def play(strategy: str, n: int, max_value: int) -> dict:
    targets = hidden_targets(n, max_value)
    guesses = propose(strategy, n, max_value)
    return {"guesses": guesses, "score": score(guesses, targets),
            "targets_hidden": True}


def game_study(configs: list[tuple[int, int]] | None = None) -> dict:
    """Measure every strategy's average score per (n, max_value) config."""
    configs = configs or [(8, 100), (8, 1000), (16, 100), (16, 1000),
                          (32, 256)]
    report = {"version": VERSION, "configs": {}}
    for n, max_value in configs:
        rows = {}
        for strategy in STRATEGIES:
            result = play(strategy, n, max_value)
            rows[strategy] = result["score"]
        winner = max(rows, key=lambda s: (rows[s], s))
        report["configs"][f"{n}|{max_value}"] = {
            "scores": rows, "winner": winner, "targets": n}
    return report
