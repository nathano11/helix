"""The portfolio meta-learner: budget-splitting across strategies.

The single biggest waste in the pipeline is budget-level: one job spends
its ENTIRE evaluation budget on one chosen strategy; when it loses, the
whole budget is gone. This module learns, from the same verified-receipt
statistics the meta-router collects, how the budget should be SHARED.

Everything here is an experiment with the same measure-first contract:
- suggest_split() refuses until every candidate is trained and returns
  probability-weighted shares (labeled as an estimate, never as proof);
- replay_gate() is strictly factual: it compares MEASURED outcomes where
  the workflow's shadow scout recorded both the chosen strategy and a
  challenger on the same job, and switches only when the challenger
  caught strictly more jobs that the chosen strategy missed. Ties and
  insufficient evidence never switch.
"""
from __future__ import annotations

EXPLORE_FLOOR = 0.1   # every trained strategy keeps at least this share
MIN_REPLAY = 8        # measured challenger-vs-chosen pairs required


def suggest_split(router, context: str, candidates, budget: int):
    """Share a budget across trained strategies proportional to measured
    success-per-evaluation (wins/trials / mean_verified_cost), with an
    exploration floor. None until every candidate is trained. The shares
    are an ESTIMATE of good allocation, not a proof - the replay gate is
    the only thing that can ever make a portfolio the default."""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    names = [str(c) for c in candidates]
    bucket = router.buckets.get(str(context), {})
    from .meta_router import MIN_TRIALS
    if not names or any(isinstance(bucket.get(name), dict) is False
                        or bucket[name].get("trials", 0) < MIN_TRIALS
                        for name in names):
        return None
    cells = {name: bucket[name] for name in names}
    efficiencies = {}
    for name in names:
        cell = cells[name]
        cost = max(cell.get("eval_mean", 1.0), 1.0)
        efficiencies[name] = (cell["wins"] / cell["trials"]) / cost
    total = sum(efficiencies.values())
    if total <= 0:
        return None
    shares = {}
    for name in names:
        shares[name] = EXPLORE_FLOOR + (1.0 - EXPLORE_FLOOR * len(names)) * (efficiencies[name] / total)
    # Normalize against float drift and cap at the budget.
    scaled = {name: max(0, int(budget * value)) for name, value in shares.items()}
    leftover = budget - sum(scaled.values())
    if leftover > 0:
        top = max(efficiencies, key=efficiencies.get)
        scaled[top] += leftover
    return {"context": str(context), "budget": budget,
            "model": "probability-weighted allocation estimate",
            "shares": scaled, "efficiencies": efficiencies}


def replay_gate(router, replay) -> dict:
    """The factual flip gate. Replay items carry MEASURED outcomes from
    the workflow's shadow scout: {context, chosen, chosen_verified,
    challenger, challenger_verified}. Switches only when the challenger
    verified strictly more jobs the chosen strategy missed than the
    other way around."""
    if not isinstance(replay, list):
        raise ValueError("replay must be a list")
    chosen_missed = challenger_missed = 0
    compared = 0
    for item in replay:
        if not isinstance(item, dict):
            continue
        chosen_ok = bool(item.get("chosen_verified"))
        challenger_ok = bool(item.get("challenger_verified"))
        if not chosen_ok and challenger_ok:
            chosen_missed += 1
        elif chosen_ok and not challenger_ok:
            challenger_missed += 1
        compared += 1
    if compared < MIN_REPLAY:
        return {"switch": False, "reason": "insufficient measured replay evidence",
                "compared": compared}
    switch = chosen_missed > challenger_missed
    return {"switch": switch, "chosen_missed": chosen_missed,
            "challenger_missed": challenger_missed, "compared": compared,
            "model": "measured shadow-scout outcomes only"}
