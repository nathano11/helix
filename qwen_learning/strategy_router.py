"""Learned strategy router: deterministic ordering from contribution data.

Fits an explicit, inspectable decision rule over the measured study rows:
each bucket of runtime-detectable features (bit length rounded to 8,
perfect-power form, Fermat closeness) maps to its measured winner with
ties broken by global win share, then by name. The router only orders
attempts (factor --all output order and organism priors); it never changes
receipts, budgets, or verification, and it is recomputed from the study
report, never mutated by any run.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import arms
from .contribution import bucket_key, detect_features

VERSION = "strategy-router-v1"


def learn_router(rows: list) -> dict:
    """Bucket -> ordered strategy list, learned only from measured rows."""
    if type(rows) is not list:
        raise ValueError("rows must be a list of study rows")
    wins: dict[str, int] = {}
    bucket_wins: dict[str, dict[str, int]] = {}
    for row in rows:
        if type(row) is not dict or not row.get("winner"):
            continue
        winner = row["winner"]
        wins[winner] = wins.get(winner, 0) + 1
        counts = bucket_wins.setdefault(str(row["bucket"]), {})
        counts[winner] = counts.get(winner, 0) + 1
    rank = sorted(wins, key=lambda name: (-wins[name], name))
    registry = list(arms.strategies_for("integer_factorization"))
    table = {}
    for bucket, counts in bucket_wins.items():
        order = sorted(counts, key=lambda name: (-counts[name], name))
        order += [name for name in rank if name not in order]
        order += [name for name in registry if name not in order]
        table[bucket] = order
    return table


def route_strategies(n: int, table: dict) -> list[str]:
    """Ordered strategy list for one n; registry order for unseen buckets."""
    registry = list(arms.strategies_for("integer_factorization"))
    if type(table) is not dict:
        return registry
    key = bucket_key(detect_features(n))
    order = table.get(key)
    if not isinstance(order, list) or not order:
        return registry
    known = {name for name in order if name in registry}
    return [name for name in order if name in known] + [name for name in registry if name not in known]


def load_router(path: str) -> dict:
    """Learn a router table from a saved contribution report."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = report.get("rows")
    if rows is None:
        raise ValueError("report has no study rows")
    return learn_router(rows)