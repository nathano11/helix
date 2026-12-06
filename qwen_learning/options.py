"""Temporally-extended strategy OPTIONS: reusable macro-sequences of
strategies (e.g., ecm -> pminus1 -> siqs) learned from the same chain
history the L5 chain learner persists.

Every number is DERIVED from the chains state, never fabricated: a
multi-stage chain that became its bucket's champion is a candidate
option with wins=1 (it beat its generation cohort, which included the
solo strategies) and trials=generations (the cohorts it survived). Solo
single-stage chains supply the measured first-strategy baselines. The
labels travel with the numbers: suggestion is provisional, the replay
gate is the ONLY mechanism that can ever flip an option on - strict
measured improvement or nothing.

OFF by default: nothing here applies options to dispatch. The lead
wires execution only after replay_gate reports a strict win.
"""
from __future__ import annotations

import json
from pathlib import Path

VERSION = "options-v1"
MIN_TRIALS = 8   # cohorts a candidate option must have survived
MIN_REPLAY = 8   # measured option-vs-baseline pairs required
MIN_STAGES = 2
MAX_STAGES = 4


def load_options(state_dir) -> list[dict]:
    """Candidate options from <state_dir>/chains.json: chains with 2-4
    stages that won their bucket. Sequence order is preserved exactly."""
    path = Path(state_dir) / "chains.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict)
            or payload.get("version") != "chains-v1"
            or not isinstance(payload.get("buckets"), dict)):
        raise ValueError("chains file failed validation")
    options = []
    for bucket, entry in payload["buckets"].items():
        if not isinstance(entry, dict):
            continue
        chain = entry.get("chain")
        if not isinstance(chain, list) or not MIN_STAGES <= len(chain) <= MAX_STAGES:
            continue
        sequence, fractions = [], []
        valid = True
        for stage in chain:
            if (not isinstance(stage, (list, tuple)) or len(stage) != 2
                    or not isinstance(stage[0], str)
                    or not isinstance(stage[1], (int, float))
                    or not 0.0 < stage[1] <= 1.0):
                valid = False
                break
            sequence.append(stage[0])
            fractions.append(float(stage[1]))
        if not valid:
            continue
        if len(set(sequence)) == 1:
            continue  # a repeated single strategy is not a macro
        generations = entry.get("generations", 0)
        if not isinstance(generations, int) or generations < 1:
            continue
        options.append({
            "name": "option:" + bucket + ":" + "+".join(sequence),
            "sequence": sequence,
            "fractions": fractions,
            "context_bucket": bucket,
            "trials": generations,
            "wins": 1,
            "derived_from_champion_history": True,
        })
    return options


def load_solo_baselines(state_dir) -> dict:
    """Measured solo win rates per strategy from single-stage chains."""
    path = Path(state_dir) / "chains.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(payload, dict)
            or payload.get("version") != "chains-v1"
            or not isinstance(payload.get("buckets"), dict)):
        raise ValueError("chains file failed validation")
    baselines = {}
    for entry in payload["buckets"].values():
        if not isinstance(entry, dict):
            continue
        chain = entry.get("chain")
        if (not isinstance(chain, list) or len(chain) != 1
                or not isinstance(chain[0], (list, tuple)) or len(chain[0]) != 2
                or not isinstance(chain[0][0], str)):
            continue
        generations = entry.get("generations", 0)
        if not isinstance(generations, int) or generations < 1:
            continue
        strategy = chain[0][0]
        rate = 1 / generations  # champion of its cohort
        baselines[strategy] = max(baselines.get(strategy, 0.0), rate)
    return baselines


def _match_bucket(context: str, n) -> str:
    """n's feature bucket (the chains' own keying) when n is supplied,
    else the raw context string."""
    if isinstance(n, int):
        from .contribution import bucket_key, detect_features
        return bucket_key(detect_features(n))
    return str(context)


def suggest_option(context: str, candidates, options: list[dict],
                   solos: dict | None = None, n=None,
                   baseline: float | None = None) -> dict | None:
    """The provisional suggestion: the best matching option with enough
    surviving cohorts whose win rate STRICTLY beats the baseline (the
    best measured solo rate among its sequence's strategies; the caller
    may pass an explicit baseline). None = OFF."""
    if not isinstance(context, str) or not context:
        raise ValueError("suggest_option needs a non-empty context")
    allowed = {str(c) for c in candidates}
    if not allowed:
        return None
    solos = solos if isinstance(solos, dict) else {}
    bucket = _match_bucket(context, n)
    best = None
    for option in options:
        if not isinstance(option, dict) or option.get("context_bucket") != bucket:
            continue
        sequence = option.get("sequence")
        if not isinstance(sequence, list) or not MIN_STAGES <= len(sequence) <= MAX_STAGES:
            continue
        if any(strategy not in allowed for strategy in sequence):
            continue
        trials = option.get("trials", 0)
        if not isinstance(trials, int) or trials < MIN_TRIALS:
            continue
        wins = option.get("wins", 0)
        if not isinstance(wins, (int, float)) or wins <= 0:
            continue
        win_rate = wins / trials
        if baseline is not None:
            floor = float(baseline)
            measured = False
        else:
            solo_rates = [solos[strategy] for strategy in sequence
                          if strategy in solos and solos[strategy] > 0]
            floor = max(solo_rates) if solo_rates else 0.5
            measured = bool(solo_rates)
        if win_rate <= floor:
            continue
        candidate = dict(option)
        candidate.update(win_rate=win_rate, baseline=floor, baseline_measured=measured)
        if best is None or (win_rate, -len(sequence), option["name"]) > \
                (best["win_rate"], -len(best["sequence"]), best["name"]):
            best = candidate
    return best


def replay_gate(replay: list[dict]) -> dict:
    """The factual flip gate. Replay items carry MEASURED outcomes:
    {context, option, option_verified, baseline_verified}. Switches only
    when the option verified strictly more jobs the baseline missed than
    the other way around; ties and thin evidence never switch."""
    if not isinstance(replay, list):
        raise ValueError("replay must be a list")
    option_missed = baseline_missed = compared = 0
    for item in replay:
        if not isinstance(item, dict):
            continue
        option_ok = bool(item.get("option_verified"))
        baseline_ok = bool(item.get("baseline_verified"))
        if not option_ok and baseline_ok:
            baseline_missed += 1
        elif option_ok and not baseline_ok:
            option_missed += 1
        compared += 1  # only measured dict records count as evidence
    if compared < MIN_REPLAY:
        return {"switch": False, "reason": "insufficient measured replay evidence",
                "compared": compared}
    return {"switch": option_missed > baseline_missed,
            "option_missed": option_missed, "baseline_missed": baseline_missed,
            "compared": compared,
            "model": "measured option-vs-baseline outcomes only"}
