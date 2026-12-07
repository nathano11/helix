"""Certified frontier episodes for split-brain training (Node A export).

Each record is a problem, the engine/action taken, the measured telemetry, and
an independently re-checked certificate. Split membership is deterministic
SHA-256, so Node B can never accidentally tune on frozen_eval.

This module only wraps the existing frontier bridge; it adds no mathematical
capability and never promotes an unverified provider result into a positive
reward.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

from . import frontier_engines, sieve_features

SCHEMA = "helix-frontier-episode-v1"
SALT = "helix-frontier-split-v1"
TRAIN_PCT = 70
VAL_PCT = 85


def canonical_problem(problem: dict[str, Any]) -> str:
    return json.dumps(problem, sort_keys=True, separators=(",", ":"))


def split_for(problem: dict[str, Any], *, salt: str = SALT) -> str:
    digest = hashlib.sha256((salt + "|" + canonical_problem(problem)).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < TRAIN_PCT:
        return "train"
    if bucket < VAL_PCT:
        return "val"
    return "frozen_eval"


def validate_episode(record: dict[str, Any]) -> tuple[bool, str]:
    """Re-check the certificate; returns (ok, reason). Never trusts reward."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return False, "wrong schema"
    problem = record.get("problem")
    certificate = record.get("certificate")
    if not isinstance(problem, dict) or not isinstance(certificate, dict):
        return False, "missing problem/certificate"
    kind = problem.get("kind")
    if kind == "semiprime":
        try:
            n = int(problem["n"])
            factors = [int(value) for value in certificate.get("factors") or []]
        except (KeyError, TypeError, ValueError):
            return False, "bad semiprime fields"
        if len(factors) != 2 or factors[0] * factors[1] != n or factors[0] < 2 or factors[1] < 2:
            return False, "factor product mismatch"
        return True, "exact product"
    if kind == "batch_gcd":
        try:
            moduli = [int(value) for value in problem["moduli"]]
            factors = certificate.get("factors") or {}
        except (KeyError, TypeError, ValueError):
            return False, "bad batch_gcd fields"
        if not isinstance(factors, dict):
            return False, "bad batch_gcd factors"
        for index, factor_value in factors.items():
            try:
                i = int(index)
                g = int(factor_value)
            except (TypeError, ValueError):
                return False, "bad batch_gcd index"
            if not 0 <= i < len(moduli) or not 1 < g < moduli[i] or moduli[i] % g:
                return False, "batch_gcd factor mismatch"
        return True, "factors divide moduli"
    if kind == "mersenne_prime":
        exponent = problem.get("exponent")
        if type(exponent) is not int:
            return False, "bad exponent"
        try:
            out = frontier_engines.mersenne_certificate(exponent)
        except Exception as exc:  # noqa: BLE001 - honest unavailable
            return False, "prime re-check unavailable: " + type(exc).__name__
        return bool(out.get("proven") and out.get("certificate_verified")), "provider certificate"
    return False, "unknown problem kind"


def _base(problem: dict[str, Any], engine: str, action: dict[str, Any]) -> dict[str, Any]:
    return {"schema": SCHEMA, "created_at": int(time.time()), "split": split_for(problem),
            "problem": problem, "engine": engine, "action": action}


def gnfs_episode(n: int, *, budget_s: float = 60.0, sieve_mode: str = "hybrid",
                 use_gpu: bool = True) -> dict[str, Any]:
    problem = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
    result = frontier_engines.factor_gnfs(n, budget_s=budget_s, use_gpu=use_gpu,
                                          sieve_mode=sieve_mode)
    ok = bool(result.get("complete"))
    record = _base(problem, "homonculus:gnfs",
                   {"sieve_mode": sieve_mode, "budget_s": budget_s, "use_gpu": bool(use_gpu)})
    record["telemetry"] = {"elapsed_s": result.get("gnfs_info", {}).get("elapsed_s"),
                           "sqrt_s": result.get("gnfs_info", {}).get("sqrt_s"),
                           "relations": result.get("gnfs_info", {}).get("relations"),
                           "deps_found": result.get("gnfs_info", {}).get("deps_found"),
                           "degree": result.get("gnfs_info", {}).get("degree")}
    record["certificate"] = {"factors": result.get("factors") if ok else [],
                             "verified": False, "method": result.get("gnfs_info", {}).get("method")}
    record["features"] = sieve_features.extract_features(
        n_bits=n.bit_length(), engine=record["engine"], action=record["action"],
        telemetry=record["telemetry"])
    verified, reason = validate_episode({**record, "certificate": {**record["certificate"], "verified": True}}) if ok else (False, "engine failed")
    record["certificate"]["verified"] = bool(ok and verified)
    record["reward"] = 1.0 if record["certificate"]["verified"] else 0.0
    record["verification_reason"] = reason
    return record


def spsc_episode(n: int, *, budget_s: float = 60.0, threads: int | None = None,
                 use_gpu: bool = True, max_polys: int | None = None) -> dict[str, Any]:
    problem = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
    result = frontier_engines.factor_spsc(n, budget_s=budget_s, threads=threads,
                                          use_gpu=use_gpu, use_cpu_cosieve=True,
                                          max_polys=max_polys)
    ok = bool(result.get("complete"))
    record = _base(problem, "homonculus:spsc_siqs",
                   {"budget_s": budget_s, "use_gpu": bool(use_gpu), "use_cpu_cosieve": True})
    telemetry = result.get("siqs_info") or {}
    record["telemetry"] = {k: telemetry.get(k) for k in
                           ("method", "backend", "gpu_device", "threads", "sieve_dtype",
                            "elapsed_s", "relations", "polys", "max_polys")
                           if isinstance(telemetry, dict) and k in telemetry}
    record["certificate"] = {"factors": result.get("factors") if ok else [],
                             "verified": False, "method": telemetry.get("method")}
    record["features"] = sieve_features.extract_features(
        n_bits=n.bit_length(), engine=record["engine"], action=record["action"],
        telemetry=record["telemetry"])
    if ok:
        verified, reason = validate_episode({**record, "certificate": {**record["certificate"], "verified": True}})
    else:
        verified, reason = False, "engine failed"
    record["certificate"]["verified"] = bool(verified)
    record["reward"] = 1.0 if verified else 0.0
    record["verification_reason"] = reason
    return record


def mersenne_episode(exponent: int, *, budget_s: float = 1800.0) -> dict[str, Any]:
    problem = {"kind": "mersenne_prime", "exponent": int(exponent),
               "digits": frontier_engines._mersenne_digits(int(exponent))}
    record = _base(problem, "homonculus:mersenne_ibdwt", {"budget_s": budget_s})
    try:
        out = frontier_engines.mersenne_certificate(int(exponent))
        certificate = {"proven": bool(out.get("proven")),
                       "certificate_verified": bool(out.get("certificate_verified")),
                       "engine": out.get("engine")}
        record["telemetry"] = {k: out.get(k) for k in ("elapsed_s", "digits", "engine") if k in out}
    except Exception as exc:  # noqa: BLE001 - honest unavailable/failure
        certificate = {"proven": False, "certificate_verified": False,
                       "error": type(exc).__name__ + ": " + str(exc)[:160]}
        record["telemetry"] = {}
    record["certificate"] = certificate
    record["features"] = sieve_features.extract_features(
        n_bits=max(2, int(exponent)), engine=record["engine"], action=record["action"],
        telemetry=record["telemetry"])
    verified, reason = validate_episode(record) if certificate.get("certificate_verified") else (False, "certificate not verified")
    record["certificate"]["verified"] = bool(verified)
    record["reward"] = 1.0 if verified else 0.0
    record["verification_reason"] = reason
    return record


def batch_gcd_episode(moduli: list[int]) -> dict[str, Any]:
    problem = {"kind": "batch_gcd", "moduli": [str(value) for value in moduli]}
    result = frontier_engines.batch_gcd(moduli)
    factors = result.get("factors") or {}
    record = _base(problem, "homonculus:batch_gcd", {"keys": len(moduli)})
    record["telemetry"] = {"elapsed_s": result.get("batch_info", {}).get("elapsed_s"),
                           "ms_per_key": result.get("batch_info", {}).get("ms_per_key"),
                           "tree_levels": result.get("batch_info", {}).get("tree_levels")}
    record["certificate"] = {"factors": factors, "verified": False,
                             "method": result.get("batch_info", {}).get("method")}
    record["features"] = sieve_features.extract_features(
        n_bits=max((value.bit_length() for value in moduli), default=2),
        engine=record["engine"], action=record["action"], telemetry=record["telemetry"])
    verified, reason = validate_episode({**record, "certificate": {**record["certificate"], "verified": True}})
    record["certificate"]["verified"] = bool(verified)
    record["reward"] = 1.0 if verified else 0.0
    record["verification_reason"] = reason
    return record


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    counts: dict[str, int] = {"train": 0, "val": 0, "frozen_eval": 0}
    with tmp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            counts[record["split"]] = counts.get(record["split"], 0) + 1
    tmp.replace(target)
    return {"path": str(target), "count": len(records), "splits": counts,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}


def _is_probable_prime(n: int, rng: random.Random) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(12):
        a = rng.randrange(2, n - 2)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int, rng: random.Random) -> int:
    while True:
        candidate = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if _is_probable_prime(candidate, rng):
            return candidate


def generate_semiprime(bits: int, seed: int = 0) -> int:
    if bits < 36:
        raise ValueError("bits must be >= 36 for a meaningful episode")
    rng = random.Random(seed)
    half = max(19, bits // 2)
    while True:
        n = _prime(half, rng) * _prime(bits - half, rng)
        if n.bit_length() == bits:
            return n


def validate_jsonl(path: str | Path, *, max_invalid: int = 20) -> dict[str, Any]:
    """Validate a dataset file, including split isolation and certificate truth."""
    target = Path(path)
    raw = target.read_bytes()
    invalid: list[dict[str, Any]] = []
    splits: dict[str, int] = {"train": 0, "val": 0, "frozen_eval": 0}
    engines: dict[str, int] = {}
    problems: dict[str, set[str]] = {}
    seen: set[str] = set()
    count = 0
    rewards = 0.0
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        count += 1
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid.append({"line": line_number, "reason": "not JSON"})
            continue
        if not isinstance(record, dict):
            invalid.append({"line": line_number, "reason": "not an object"})
            continue
        key = canonical_problem(record.get("problem") or {})
        if key in seen:
            invalid.append({"line": line_number, "reason": "duplicate problem"})
            problems.setdefault(key, set()).add(str(record.get("split")))
            continue
        seen.add(key)
        expected_split = split_for(record.get("problem") or {})
        if record.get("split") != expected_split:
            invalid.append({"line": line_number, "reason": "split mismatch",
                            "expected": expected_split, "got": record.get("split")})
            continue
        split = expected_split
        splits[split] = splits.get(split, 0) + 1
        engine = str(record.get("engine") or "unknown")
        engines[engine] = engines.get(engine, 0) + 1
        if "features" in record:
            features_ok, feature_reason = sieve_features.validate_features(record.get("features"))
            if not features_ok:
                invalid.append({"line": line_number, "reason": "features: " + feature_reason})
                continue
        ok, reason = validate_episode(record)
        if not ok:
            invalid.append({"line": line_number, "reason": reason})
            continue
        if record.get("reward") != 1.0:
            invalid.append({"line": line_number, "reason": "verified episode has non-positive reward"})
            continue
        rewards += 1.0
        problems.setdefault(key, set()).add(split)
    leaked = sorted(key for key, values in problems.items() if len(values) > 1)
    return {"path": str(target), "sha256": hashlib.sha256(raw).hexdigest(),
            "count": count, "valid": max(0, count - len(invalid) - len(leaked)),
            "invalid": invalid[:max_invalid], "invalid_count": len(invalid),
            "splits": splits, "engines": engines, "leaked_problems": leaked[:20],
            "leaked_count": len(leaked), "reward_sum": rewards,
            "verified": not invalid and not leaked}


def dataset_manifest(path: str | Path) -> dict[str, Any]:
    report = validate_jsonl(path)
    target = Path(path)
    report["bytes"] = target.stat().st_size
    report["name"] = target.name
    report["schema"] = SCHEMA
    report["created_at"] = int(time.time())
    return report
