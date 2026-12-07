"""Stable feature contract for HELIX sieve/lattice policy predictors.

The provider-side neural sieve predictor may rank/choose parameters, but this
schema deliberately excludes labels, rewards, factors, and certificates: a
predictor sees only the problem size, engine/action choice, and bounded
telemetry. Exact verification remains outside the model.

Keep this schema versioned; adding a feature requires a new version and a
retrain, never silent reordering.
"""
from __future__ import annotations

import math
from typing import Any

FEATURE_SCHEMA = "helix-sieve-features-v1"
FEATURE_NAMES = (
    "log2_n", "bits_mod_64", "engine_gnfs", "engine_siqs", "engine_mersenne",
    "sieve_mode_special_q", "sieve_mode_hybrid", "sieve_mode_line",
    "degree_log2", "polys_log2", "relations_log2", "deps_log2",
    "elapsed_log2", "sqrt_log2", "smooth_yield_log2",
)
_FINITE = 1e9


def _finite(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return max(-_FINITE, min(_FINITE, number))


def _log2(value: Any) -> float:
    number = _finite(value)
    return math.log2(number) if number > 0 else 0.0


def extract_features(*, n_bits: int, engine: str, action: dict[str, Any],
                     telemetry: dict[str, Any]) -> dict[str, Any]:
    if type(n_bits) is not int or n_bits < 2:
        raise ValueError("n_bits must be an integer >= 2")
    engine = str(engine)
    action = action if isinstance(action, dict) else {}
    telemetry = telemetry if isinstance(telemetry, dict) else {}
    mode = str(action.get("sieve_mode") or "")
    values = {
        "log2_n": math.log2(n_bits),
        "bits_mod_64": n_bits % 64,
        "engine_gnfs": 1.0 if "gnfs" in engine else 0.0,
        "engine_siqs": 1.0 if "siqs" in engine or "spsc" in engine else 0.0,
        "engine_mersenne": 1.0 if "mersenne" in engine or "ibdwt" in engine else 0.0,
        "sieve_mode_special_q": 1.0 if mode == "special_q" else 0.0,
        "sieve_mode_hybrid": 1.0 if mode == "hybrid" else 0.0,
        "sieve_mode_line": 1.0 if mode == "line" else 0.0,
        "degree_log2": _log2(telemetry.get("degree")),
        "polys_log2": _log2(telemetry.get("polys") or telemetry.get("max_polys")),
        "relations_log2": _log2(telemetry.get("relations")),
        "deps_log2": _log2(telemetry.get("deps_found")),
        "elapsed_log2": _log2(telemetry.get("elapsed_s")),
        "sqrt_log2": _log2(telemetry.get("sqrt_s")),
        "smooth_yield_log2": _log2(telemetry.get("smooth_yield_per_ms")),
    }
    vector = [round(_finite(values[name]), 8) for name in FEATURE_NAMES]
    return {"schema": FEATURE_SCHEMA, "names": list(FEATURE_NAMES),
            "values": values, "vector": vector}


def validate_features(payload: Any) -> tuple[bool, str]:
    if not isinstance(payload, dict) or payload.get("schema") != FEATURE_SCHEMA:
        return False, "wrong feature schema"
    names = payload.get("names")
    vector = payload.get("vector")
    if names != list(FEATURE_NAMES):
        return False, "feature names/order changed"
    if not isinstance(vector, list) or len(vector) != len(FEATURE_NAMES):
        return False, "feature vector length mismatch"
    for value in vector:
        if type(value) not in (int, float) or not math.isfinite(float(value)):
            return False, "non-finite feature"
    return True, "ok"
