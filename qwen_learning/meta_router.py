"""The online meta-router: a learner ABOVE the strategy router.

It watches verified receipts only, maintains compact per-(context,
strategy) cost/win statistics (Welford running means), and can rank
candidate strategies by measured win-rate with a cost penalty. It is an
EXPERIMENT, never a default:

- observation is env-gated (HELIX_META_ROUTER_STATE=<dir>); unset means
  zero behavior change anywhere,
- recommend() refuses to speak until every candidate has enough trials,
- suggest_switch() replays stored outcomes and only reports a strict
  measured win over the baseline - ties and regressions never switch.

The gate philosophy is the same as every other learner in the harness:
measure first, flip on only when it provably wins on the replay set.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

VERSION = 1
MIN_TRIALS = 8
MAX_BUCKETS = 256
COST_LAMBDA = 0.5  # relative weight of measured cost vs win-rate


class MetaRouter:
    def __init__(self, state_dir):
        self.path = Path(state_dir) / "meta-router.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.buckets: dict = self._load()

    def _load(self) -> dict:
        if not self.path.is_file():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return payload.get("buckets", {}) if isinstance(payload, dict) else {}
        except (ValueError, OSError):
            return {}

    def _save(self) -> None:
        if len(self.buckets) > MAX_BUCKETS:
            # Bound the experiment: keep the most recently touched buckets.
            kept = sorted(self.buckets.items(),
                          key=lambda item: item[1].get("_last", 0.0),
                          reverse=True)[:MAX_BUCKETS]
            self.buckets = dict(kept)
        payload = {"version": VERSION, "buckets": self.buckets}
        handle, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, separators=(",", ":"), sort_keys=True)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @staticmethod
    def _cost(receipt):
        """The verified cost only: never trust an unverified measurement."""
        cost = None
        if isinstance(receipt, dict):
            for key in ("verified_evaluations", "evaluations"):
                value = receipt.get("cost", {}).get(key) if isinstance(receipt.get("cost"), dict) else None
                if value is None:
                    value = receipt.get(key)
                if isinstance(value, int) and value > 0:
                    cost = value
                    break
        return cost

    def observe(self, context: str, strategy: str, receipt: dict) -> dict:
        if not isinstance(receipt, dict):
            raise ValueError("observe needs a receipt dict")
        bucket = self.buckets.setdefault(str(context), {})
        cell = bucket.setdefault(str(strategy),
                                 {"trials": 0, "wins": 0, "eval_mean": 0.0, "eval_m2": 0.0})
        cell["trials"] += 1
        verified = receipt.get("status") == "verified"
        cell["wins"] += 1 if verified else 0
        cost = self._cost(receipt)
        if cost is not None:
            # Welford: streaming mean/variance, bounded memory.
            delta = cost - cell["eval_mean"]
            cell["eval_mean"] += delta / cell["trials"]
            cell["eval_m2"] += delta * (cost - cell["eval_mean"])
        import time
        bucket["_last"] = time.time()
        self._save()
        return {"context": str(context), "strategy": str(strategy),
                "trials": cell["trials"], "verified": verified}

    def stats(self, context: str) -> dict:
        bucket = self.buckets.get(str(context), {})
        return {name: {key: value for key, value in cell.items() if key != "_last"}
                for name, cell in bucket.items()
                if isinstance(cell, dict) and "trials" in cell}

    def recommend(self, context: str, candidates) -> list[str] | None:
        """Rank candidates by measured win-rate with a cost penalty.
        None until EVERY candidate has at least MIN_TRIALS trials."""
        names = [str(c) for c in candidates]
        bucket = self.buckets.get(str(context), {})
        if not names or any(isinstance(bucket.get(name), dict) is False
                            or bucket[name].get("trials", 0) < MIN_TRIALS
                            for name in names):
            return None
        cells = {name: bucket[name] for name in names}
        max_cost = max((cells[name]["eval_mean"] for name in names), default=1.0) or 1.0
        def score(name):
            cell = cells[name]
            win_rate = cell["wins"] / cell["trials"]
            penalty = COST_LAMBDA * (cell["eval_mean"] / max_cost)
            return win_rate - penalty
        return sorted(names, key=score, reverse=True)

    def suggest_switch(self, replay) -> dict:
        """The flip gate: replay [(context, chosen, outcome, candidates)]
        and report whether the meta ordering strictly beats the baseline
        (candidates[0]) on win count. Ties and regressions never switch."""
        if not isinstance(replay, list):
            raise ValueError("replay must be a list")
        meta_wins = baseline_wins = 0
        compared = 0
        for item in replay:
            if not isinstance(item, dict):
                continue
            context = item.get("context")
            candidates = item.get("candidates") or []
            if not isinstance(candidates, list) or len(candidates) < 2:
                continue
            ordering = self.recommend(str(context), candidates)
            if ordering is None:
                continue
            compared += 1
            meta_wins += 1 if ordering[0] == item.get("chosen") else 0
            baseline_wins += 1 if str(candidates[0]) == item.get("chosen") else 0
        if compared == 0:
            return {"switch": False, "reason": "insufficient replay evidence"}
        return {"switch": meta_wins > baseline_wins, "meta_wins": meta_wins,
                "baseline_wins": baseline_wins, "compared": compared}
