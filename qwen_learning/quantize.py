"""Per-column int8 quantization for learned artifacts, with a verified
decision-invariance contract (the round6 int8 scheme, integrated).

The combo policy's weights only matter through the strategy orderings
they induce per bucket. quantize_combo_policy quantizes the four weights
to int8 + a per-column scale, then refuses to write the quantized file
unless every stored bucket's merge order is provably unchanged, so the
compression never costs a lost verified preference.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

VERSION = "int8-artifact-v1"


def quantize_values(values: list[float]) -> dict:
    """int8 quantization with a per-column scale and the exact max error."""
    minimum, maximum = min(values), max(values)
    span = maximum - minimum
    if span <= 0.0:
        return {"scale": 0.0, "zero": minimum, "values": [0] * len(values),
                "max_error": 0.0}
    scale = span / 255.0
    quantized = [max(0, min(255, round((value - minimum) / scale)))
                 for value in values]
    dequantized = [minimum + q * scale for q in quantized]
    max_error = max(abs(d - q) for d, q in zip(dequantized, values))
    return {"scale": scale, "zero": minimum, "values": quantized,
            "max_error": max_error}


def dequantize(payload: dict):
    values = payload.get("values", [])
    scale = payload.get("scale", 0.0)
    zero = payload.get("zero", 0.0)
    if isinstance(values, dict):
        return {name: zero + q * scale for name, q in values.items()}
    if scale <= 0.0:
        return [zero] * len(values)
    return [zero + q * scale for q in values]


def _layer_inputs(policy: dict, bucket: str):
    """Reconstruct merge_order's inputs from the stored layer predictions."""
    from .combo import LAYERS
    layers = policy.get("layers", {})
    study_table = {}
    study = layers.get("study", {})
    if isinstance(study, dict) and isinstance(study.get(bucket), list):
        study_table[bucket] = study[bucket]
    episode_priors = {}
    episode = layers.get("episode", {})
    if isinstance(episode, dict) and isinstance(episode.get(bucket), list):
        top = episode[bucket][0]
        episode_priors[bucket] = {top: 1}
    gene_selection = None
    gene = layers.get("gene", {})
    if isinstance(gene, dict) and isinstance(gene.get(bucket), list):
        gene_selection = {"strategy": gene[bucket][0]}
    chain_selection = None
    chain = layers.get("chain", {})
    if isinstance(chain, dict) and isinstance(chain.get(bucket), list):
        chain_selection = {"strategy": chain[bucket][0]}
    _unused = LAYERS
    return study_table, episode_priors, gene_selection, chain_selection


def decisions_of(policy: dict, weights: dict) -> dict:
    """The per-bucket strategy orderings the weights induce."""
    from .combo import merge_order
    decisions = {}
    layers = policy.get("layers", {})
    if not isinstance(layers, dict):
        return decisions
    for bucket in set(list(layers.get("study", {}) or {})
                      + list(layers.get("episode", {}) or {})
                      + list(layers.get("gene", {}) or {})
                      + list(layers.get("chain", {}) or {})):
        study_table, episode_priors, gene_selection, chain_selection =             _layer_inputs(policy, bucket)
        decisions[bucket] = merge_order(study_table, episode_priors,
                                        gene_selection, bucket, weights,
                                        chain_selection=chain_selection)
    return decisions


def quantize_combo_policy(policy: dict) -> tuple[dict, bool]:
    """Quantize the four weights; returns (new policy, decision_invariant)."""
    weights = policy.get("weights", {})
    if not isinstance(weights, dict):
        return policy, True
    names = list(weights)
    payload = json.loads(json.dumps(policy))
    quantized = quantize_values([float(weights[name]) for name in names])
    payload["weights"] = {name: None for name in names}
    payload["weights_int8"] = {"scale": quantized["scale"],
                               "zero": quantized["zero"],
                               "values": {name: q for name, q in
                                          zip(names, quantized["values"])},
                               "max_error": quantized["max_error"]}
    before = decisions_of(policy, {name: float(weights[name])
                                   for name in names})
    rebuilt = dequantize(payload["weights_int8"])
    after = decisions_of(policy, rebuilt)
    return payload, before == after


def write_quantized_combo(path: str, policy: dict) -> dict:
    """Quantize, verify every stored bucket's merge order is unchanged,
    and only then write the .int8.json sibling."""
    quantized, invariant = quantize_combo_policy(policy)
    if not invariant:
        return {"written": False,
                "reason": "quantization would change a policy decision"}
    payload = {"version": VERSION, "kind": "combo-policy",
               "artifact": quantized}
    target = Path(str(path) + ".int8.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return {"written": True, "path": str(target),
            "original_bytes": Path(path).stat().st_size,
            "quantized_bytes": target.stat().st_size}
