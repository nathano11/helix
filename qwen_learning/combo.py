"""The giant combo learner: all learning layers merged into one policy.

Layers, bottom to top:
  L1 measured constants (constants_study -> adopted arm defaults),
  L2 measured strategy contributions (contribution study -> per-bucket
     winners and full router order),
  L3 the organism's own verified episode wins (episode-priors.json),
  L4 the authenticated gene policy (per-context strategy selection).

merge_order combines L2-L4 into one deterministic strategy ordering per
bucket through per-layer weights. The meta-layer keeps a hit counter per
layer (a layer hits when its top choice matches a verified episode
winner for that bucket), decays old hits, and rebalances the weights in
[0, 1] proportionally - the combo learns which layer to trust. L1 is not
weighted: measured constant winners are adopted globally by the
constants study itself, never by the combo.

Everything stays honest: only verified receipts ever count as wins, the
policy only orders attempts, and all state lives in one bounded JSON
file per state directory.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from . import arms
from .contribution import bucket_key, detect_features

VERSION = "combo-v2"
LEGACY_VERSION = "combo-v1"
LAYERS = ("study", "episode", "gene", "chain")
DEFAULT_WEIGHTS = {"study": 1.0, "episode": 1.0, "gene": 1.0, "chain": 1.0}
HIT_DECAY = 0.9
MIN_WEIGHT = 0.1


def merge_order(study_table: dict, episode_priors: dict, gene_selection: dict,
                bucket: str, weights: dict, chain_selection: dict | None = None) -> list[str]:
    """One deterministic strategy ordering for a bucket from the three
    weighted layers. Ties fall to the registry order; unknown buckets get
    the registry. Pure function: no receipts, no state."""
    registry = list(arms.strategies_for("integer_factorization"))
    study_order = study_table.get(bucket) if isinstance(study_table, dict) else None
    if not isinstance(study_order, list):
        study_order = registry
    episode_counts = (episode_priors.get(bucket) if isinstance(episode_priors, dict)
                      else None)
    if not isinstance(episode_counts, dict):
        episode_counts = {}
    gene_name = None
    if isinstance(gene_selection, dict):
        candidate = gene_selection.get("strategy")
        if isinstance(candidate, str) and candidate in registry:
            gene_name = candidate
    chain_name = None
    if isinstance(chain_selection, dict):
        candidate = chain_selection.get("strategy")
        if isinstance(candidate, str) and candidate in registry:
            chain_name = candidate
    w = {name: float(weights.get(name, 1.0)) for name in LAYERS}
    study_pos = {name: (study_order.index(name) if name in study_order
                        else len(study_order)) for name in registry}
    max_wins = max(episode_counts.values(), default=1)
    def score(name):
        # one scalar per layer so the weights actually trade off, with a
        # tiny registry tiebreaker for determinism
        return (w["study"] * study_pos[name]
                - w["episode"] * episode_counts.get(name, 0) / max_wins
                - w["gene"] * (1.0 if name == gene_name else 0.0)
                - w["chain"] * (1.0 if name == chain_name else 0.0)
                + 1e-9 * registry.index(name))
    return sorted(registry, key=score)


def order_for_n(n: int, study_table: dict, episode_priors: dict,
                gene_selection: dict, weights: dict) -> list[str]:
    """merge_order for one n, using its runtime-detectable bucket."""
    return merge_order(study_table, episode_priors, gene_selection,
                       bucket_key(detect_features(n)), weights)


def update_weights(weights: dict, hits: dict) -> dict:
    """Decay old hits, rebalance proportionally, then project onto the
    simplex with a MIN_WEIGHT floor per layer (water-filling), so no
    layer is ever fully silenced by one bad run."""
    decayed = {name: hits.get(name, 0) * HIT_DECAY for name in LAYERS}
    total = sum(decayed.values()) or 1.0
    shares = [max(decayed[name], 0.0) / total for name in LAYERS]
    # water-filling projection: lift shares below the floor by moving
    # mass proportionally from the shares above it; sum is preserved.
    for _ in range(64):
        below = [i for i, value in enumerate(shares) if value < MIN_WEIGHT - 1e-12]
        above = [i for i, value in enumerate(shares) if value > MIN_WEIGHT + 1e-12]
        if not below or not above:
            break
        deficit = sum(MIN_WEIGHT - shares[i] for i in below)
        excess = sum(shares[i] - MIN_WEIGHT for i in above)
        move = min(deficit, excess)
        if move <= 1e-15:
            break
        for i in below:
            shares[i] += move * (MIN_WEIGHT - shares[i]) / deficit
        for i in above:
            shares[i] -= move * (shares[i] - MIN_WEIGHT) / excess
    return {name: shares[i] for i, name in enumerate(LAYERS)}


def observe_bucket(combo: dict, bucket: str, winner: str) -> dict:
    """Record which layers hit for one verified bucket winner."""
    state = json.loads(json.dumps(combo))
    layers = state.setdefault("layers", {})
    for name in LAYERS:
        prediction = (layers.setdefault(name, {}).get(bucket)
                      if isinstance(layers.get(name), dict) else None)
        # A layer hits when its stored top choice for this bucket equals
        # the verified winner. Layers without a stored choice cannot hit.
        if isinstance(prediction, list) and prediction and prediction[0] == winner:
            state["hits"][name] = state["hits"].get(name, 0) + 1
    return state


def save_combo(path: str, combo: dict) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(combo, indent=2, sort_keys=True, allow_nan=False) + "\n"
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
        append_audit(dst.parent, "combo_policy_written",
                     {"version": combo.get("version")})
    except ImportError:
        pass  # the audit trail is optional for the policy writer


def load_combo(path: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    version = payload.get("version")
    if (type(payload) is not dict
            or version not in (VERSION, LEGACY_VERSION)
            or type(payload.get("weights")) is not dict
            or type(payload.get("hits")) is not dict
            or type(payload.get("layers")) is not dict):
        raise ValueError("combo policy file failed validation")
    if version == LEGACY_VERSION:
        # migrate: the chain layer joins with neutral weight and no hits
        payload["version"] = VERSION
        for name in LAYERS:
            payload["weights"].setdefault(name, 1.0)
            payload["hits"].setdefault(name, 0)
            payload["layers"].setdefault(name, {})
    return payload


def fresh_combo() -> dict:
    return {"version": VERSION, "weights": dict(DEFAULT_WEIGHTS),
            "hits": {name: 0 for name in LAYERS},
            "layers": {name: {} for name in LAYERS}}
