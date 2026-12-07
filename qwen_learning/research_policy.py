"""Homonculus byte features and two-stage residual TSQR for research routing.

Algorithm sources in Reimann/homonculus (SHA-256 over the original files):
  byte_organism.py, encode_raw_bytes_to_tokens / extract_byte_token_features,
  264ea68a5c942fff561e1b6e651ecb61c564beaaf2a69408b15bc83d6ad84390
  curvature_consolidation.py, AdaptiveCurvatureConsolidator.solve_two_stage_residual_tsqr,
  5ad255290ada737f14b75f5d3e7fffe6aa9080477a4fd7015743951f951884cb

The target is observed citation use on attempted search lenses. Unknown
lens outcomes never enter the fit or the paired holdout measurement.
"""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np


@lru_cache(maxsize=1)
def _byte_embedding():
    # Same initial 256 x 8 symmetric int8 table as UnlimitedByteTree(seed=0).
    raw = np.random.default_rng(0).normal(0, 1, (256, 8))
    return np.rint(raw / (np.max(np.abs(raw)) / 127)).astype(np.int8)


def byte_features(text):
    tokens = np.frombuffer(text.encode("utf-8", errors="replace"), dtype=np.uint8)
    if not tokens.size:
        return np.zeros(17)
    freq = np.bincount(tokens, minlength=256).astype(np.float64) / len(tokens)
    projected = freq @ _byte_embedding().astype(np.float64) / 127
    present = freq[freq > 0]
    diff = np.abs(np.diff(tokens.astype(np.int16)))
    digits = freq[48:58].sum()
    letters = freq[65:91].sum() + freq[97:123].sum()
    rest = max(0.0, 1.0 - digits - letters - freq[32] - freq[10])
    return np.r_[projected, math.log1p(len(tokens)), -np.sum(present * np.log2(present)) / 8,
                 tokens.mean() / 255, tokens.std() / 255,
                 diff.mean() / 255 if diff.size else 0, (diff == 0).mean() if diff.size else 0,
                 digits, letters, rest]


def _fragment_qr(design, targets, fragments):
    augmented = np.column_stack((design, targets))
    edges = np.linspace(0, len(targets), fragments + 1, dtype=np.int64)
    return np.vstack([np.linalg.qr(augmented[start:end], mode="r")
                      for start, end in zip(edges, edges[1:])])


def residual_tsqr(structured, hidden, targets, ridge=0.01, fragments=8):
    """Two thin-QR passes over shards, first structured, then ridge/tanh residual."""
    first = _fragment_qr(structured, targets, fragments)
    width = structured.shape[1]
    base = np.linalg.lstsq(first[:, :width], first[:, width:], rcond=1e-12)[0]
    remaining = targets - structured @ base
    second = _fragment_qr(hidden, remaining, fragments)
    width = hidden.shape[1]
    design = np.vstack((second[:, :width], np.sqrt(ridge) * np.eye(width)))
    rhs = np.vstack((second[:, width:], np.zeros((width, targets.shape[1]))))
    residual = np.linalg.lstsq(design, rhs, rcond=1e-12)[0]
    return base, residual


def _rows(notes, lenses):
    features, choices, labels, groups = [], [], [], []
    for index, note in enumerate(notes):
        vector = byte_features(note["routing_context"])
        for arm in note["arms"]:
            if arm["lens"] in lenses:
                features.append(vector)
                choices.append(lenses.index(arm["lens"]))
                labels.append(float(arm["cited"]))
                groups.append(index)
    return np.asarray(features), np.asarray(choices), np.asarray(labels), np.asarray(groups)


def _basis(features, choices, count, center, scale):
    # The structural block fits the per-lens mean. Each lens has its own
    # nonlinear residual on the byte representation of the routing context.
    structured = np.eye(count)[choices]
    activation = np.tanh((features - center) / scale)
    hidden = (structured[:, :, None] * activation[:, None, :]).reshape(len(choices), -1)
    return structured, hidden


def _paired_hits(predictions, labels, groups):
    picks = [indices[np.argmax(predictions[indices])]
             for group in np.unique(groups) if (indices := np.flatnonzero(groups == group)).size == 2]
    return int(labels[picks].sum())


def fit(notes, lenses):
    """Fit past questions, then compare predictions on eight newer, disjoint questions."""
    notes = [n for n in notes if n.get("routing_context") and len(n["arms"]) == 2]
    report = {"algorithm": "homonculus-byte-residual-tsqr", "adopted": False,
              "train_cycles": max(0, len(notes) - 8), "holdout_cycles": min(8, len(notes))}
    if len(notes) < 32:
        return {"report": report}
    x, arms, y, _ = _rows(notes[:-8], lenses)
    val, val_arms, truth, groups = _rows(notes[-8:], lenses)
    if len(set(arms)) != len(lenses) or len(set(y)) < 2 or len(set(truth)) < 2:
        return {"report": report}
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    structured, hidden = _basis(x, arms, len(lenses), center, scale)
    base, residual = residual_tsqr(structured, hidden, y[:, None])
    va_structured, va_hidden = _basis(val, val_arms, len(lenses), center, scale)
    baseline = np.clip((va_structured @ base).ravel(), 0, 1)
    predicted = np.clip((va_structured @ base + va_hidden @ residual).ravel(), 0, 1)
    base_brier = float(np.mean((baseline - truth) ** 2))
    brier = float(np.mean((predicted - truth) ** 2))
    base_hits = _paired_hits(baseline, truth, groups)
    hits = _paired_hits(predicted, truth, groups)
    report.update(baseline_brier=base_brier, candidate_brier=brier,
                  baseline_cited_picks=base_hits, candidate_cited_picks=hits,
                  adopted=brier + 1e-6 < base_brier and hits >= base_hits)
    result = {"report": report}
    if report["adopted"]:
        result.update(center=center.tolist(), scale=scale.tolist(), base=base.ravel().tolist(),
                      residual=residual.reshape(len(lenses), -1).tolist())
    return result


def preferred(model, lenses, context, fallback):
    """One learned lead lens plus an independently explored alternate."""
    if not model["report"]["adopted"]:
        return fallback[:2]
    features = byte_features(context)
    hidden = np.tanh((features - model["center"]) / model["scale"])
    values = np.clip(model["base"] + np.asarray(model["residual"]) @ hidden, 0, 1)
    lead = max(fallback, key=lambda name: values[lenses.index(name)])
    return [lead, next(name for name in fallback if name != lead)]
