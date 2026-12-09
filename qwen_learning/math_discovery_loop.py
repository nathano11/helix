"""Wave 3 Rank #3: Closed Anti-Goodharting Multi-Agent Math Discovery Loop.

Bridges Pass 10 (`HighClassHilbertECPP`, `BlackwellBatchedSIQSSieve`), Team Studio
(`qwen_learning.team`), Brier-calibrated scout voting (`qwen_learning.calibration`),
and Wave 2 soundness gates (`training_job.build_split_lineage_proof`, `delta_gate`)
into a closed, verifier-backed discovery loop with three structural anti-Goodharting
guarantees:

  1. Immutable cryptographic difficulty stream (`deterministic_challenge_stream`):
     Every challenge modulus/prime/batch is generated purely from a domain-separated
     SHA-256 counter stream keyed by `(seed, epoch, kind, bits)` with an enforced
     difficulty floor (balanced semiprimes, no trivial small factors). Agents may
     ONLY propose solver heuristics/parameters — NEVER eval moduli, splits, or labels.

  2. Zero-trust certificate verification (`verify_discovery_certificate`):
     Every candidate solver output is independently re-verified from first principles:
       - `semiprime`: non-trivial exact factors `1 < f < N`, `prod(factors) == N`,
         exact primality (`is_prime`), plus optional per-factor ECPP verification.
       - `ecpp_prime`: independent `HighClassHilbertECPP.verify_certificate` proof-tree
         check (exact Goldwasser-Kilian bound, curve discriminant, order-q point,
         Sorenson-Webster < 2^64 terminal theorem) AND modulus binding `int(cert['n']) == N`.
       - `siqs_batch`: exact cross-check against `BlackwellBatchedSIQSSieve.sieve_batch_cpu`.
     Verified episodes are emitted to canonical `frontier_episodes.split_for` buckets
     with a SHA-256 Merkle chain (`prev_entry_sha256` -> `entry_sha256`) and strictly
     refuse `frozen_eval` contamination.

  3. Dual-split anti-Goodharting promotion gate (`evaluate_dual_split_promotion`):
     Candidate heuristic/surgeon deltas must beat the incumbent on BOTH:
       - `val_fresh` (newly minted epoch stream disjoint from `val_anchor` and `train`), AND
       - `val_anchor` (fixed historical anchor stream catching regressions/forgetting),
     while mechanically proving zero `frozen_eval` contact via
     `training_job.build_split_lineage_proof` and gating via `delta_gate.gate_delta`
     (always `activated=False` — explicit activation remains auditable).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import calibration, delta_gate, frontier_episodes, team, training_job
from .vendor.reimann_mpqs import is_prime, mpqs

DISCOVERY_SCHEMA = "helix-math-discovery-episode-v1"
STREAM_SCHEMA = "helix-immutable-challenge-stream-v1"
PROMOTION_SCHEMA = "helix-dual-split-promotion-v1"
ROUND_SCHEMA = "helix-math-discovery-round-v1"
PROPOSAL_SCHEMA = "helix-solver-heuristic-proposal-v1"

ALLOWED_CHALLENGE_KINDS = ("semiprime", "ecpp_prime", "siqs_batch")
FORBIDDEN_PROPOSAL_KEYS = frozenset({
    "n",
    "p",
    "q",
    "factors",
    "moduli",
    "challenges",
    "eval_set",
    "val_fresh",
    "val_anchor",
    "split",
    "frozen_eval",
    "reward",
    "verified",
    "certificate",
    "ground_truth",
})
ALLOWED_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    # Semiprime / MPQS / SIQS heuristic parameters
    "fb_bound": (200.0, 200_000.0),
    "sieve_m": (4096.0, float(1 << 22)),
    "max_polys": (4.0, 4096.0),
    "fb_size_k": (0.2, 200.0),
    "sieve_m_exp": (12.0, 22.0),
    "log2_skew": (-8.0, 12.0),
    "sq_bits": (8.0, 64.0),
    "lp_mult": (1.0, 256.0),
    "budget_s": (0.1, 600.0),
    # Pass 10 HighClassHilbertECPP heuristic parameters
    "min_class_number": (1.0, 4.0),
    "max_class_number": (1.0, 4.0),
    "prime_limit": (1000.0, 200_000.0),
    "max_depth": (4.0, 64.0),
    # Pass 10 BlackwellBatchedSIQSSieve tuning parameters
    "num_polys": (1.0, 1024.0),
    "sieve_len": (1024.0, 262_144.0),
    "threshold_scale": (0.5, 1.5),
}
ALLOWED_STR_PARAMS: dict[str, tuple[str, ...]] = {
    "engine": ("mpqs", "siqs", "spsc", "gnfs", "ecpp_highclass", "siqs_batched"),
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, not {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


# =============================================================================
# 1. Immutable Cryptographic Difficulty Stream (Anti-Proposer-Goodharting)
# =============================================================================

def _crypto_uint_bits(domain: str, counter: int, n_bits: int) -> int:
    """Derive a deterministic n_bits odd integer with MSB set from SHA-256 counter blocks."""
    n_bytes = (n_bits + 7) // 8
    chunks: list[bytes] = []
    block_idx = 0
    while sum(len(c) for c in chunks) < n_bytes:
        msg = f"{domain}|{counter}|{block_idx}".encode("utf-8")
        chunks.append(hashlib.sha256(msg).digest())
        block_idx += 1
    raw = b"".join(chunks)[:n_bytes]
    val = int.from_bytes(raw, "big") & ((1 << n_bits) - 1)
    val |= (1 << (n_bits - 1)) | 1
    return val


def _next_prime_exact_bits(cand: int, n_bits: int) -> int:
    """Advance odd candidate to the next prime within the exact n_bits range."""
    lo = (1 << (n_bits - 1)) | 1
    hi = (1 << n_bits) - 1
    x = cand | 1
    if x < lo or x > hi:
        x = lo
    while True:
        if is_prime(x):
            return x
        x += 2
        if x > hi:
            x = lo


def deterministic_challenge_stream(
    seed: str | int,
    epoch: int,
    kind: str = "semiprime",
    *,
    count: int = 8,
    bits: int = 44,
    split_filter: str | None = None,
    allow_frozen_eval: bool = False,
    min_factor_ratio: float = 0.25,
    exclude_problem_hashes: set[str] | None = None,
    salt: str = frontier_episodes.SALT,
) -> dict[str, Any]:
    """Mint an immutable, cryptographically derived challenge stream with a hard difficulty floor.

    Agents NEVER supply or choose eval moduli. Every challenge is derived purely from
    SHA-256(seed, epoch, kind, bits, counter), split via `frontier_episodes.split_for`,
    and committed via `stream_sha256`.
    """
    if kind not in ALLOWED_CHALLENGE_KINDS:
        raise ValueError(f"Unsupported challenge kind {kind!r}; choose from {ALLOWED_CHALLENGE_KINDS}")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch must be a non-negative integer")
    if type(count) is not int or not 1 <= count <= 512:
        raise ValueError("count must be an integer in 1..512")
    if split_filter is not None and split_filter not in ("train", "val", "frozen_eval"):
        raise ValueError("split_filter must be None, 'train', 'val', or 'frozen_eval'")
    if split_filter == "frozen_eval" and not allow_frozen_eval:
        raise PermissionError("Refusing to mint a frozen_eval stream without allow_frozen_eval=True")
    if kind == "semiprime" and (type(bits) is not int or not 24 <= bits <= 256):
        raise ValueError("semiprime bits must be an integer in 24..256")
    if kind == "ecpp_prime" and (type(bits) is not int or not 24 <= bits <= 256):
        raise ValueError("ecpp_prime bits must be an integer in 24..256")
    if kind == "siqs_batch" and (type(bits) is not int or not 16 <= bits <= 256):
        raise ValueError("siqs_batch bits must be an integer in 16..256")
    ratio_floor = _finite_number(min_factor_ratio, "min_factor_ratio")
    if not (0.05 <= ratio_floor <= 0.99):
        raise ValueError("min_factor_ratio must be in [0.05, 0.99]")

    excluded = set(exclude_problem_hashes or ())
    domain = f"helix-discovery-stream-v1|{salt}|{seed}|{epoch}|{kind}|{bits}"
    challenges: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    counter = 0
    max_attempts = max(count * 120, 2000)

    while len(challenges) < count and counter < max_attempts:
        counter += 1
        if kind == "semiprime":
            b1 = bits // 2
            b2 = bits - b1
            p = _next_prime_exact_bits(_crypto_uint_bits(domain + "|p", counter, b1), b1)
            q = _next_prime_exact_bits(_crypto_uint_bits(domain + "|q", counter, b2), b2)
            if p == q:
                continue
            lo_f, hi_f = (p, q) if p < q else (q, p)
            if (lo_f / float(hi_f)) < ratio_floor:
                continue
            n = lo_f * hi_f
            prob: dict[str, Any] = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
            difficulty_meta = {
                "factor_ratio": round(lo_f / float(hi_f), 4),
                "min_factor_bits": lo_f.bit_length(),
                "difficulty_floor_verified": True,
            }
        elif kind == "ecpp_prime":
            p = _next_prime_exact_bits(_crypto_uint_bits(domain + "|prime", counter, bits), bits)
            prob = {"kind": "ecpp_prime", "n": str(p), "bits": p.bit_length()}
            difficulty_meta = {
                "exact_bits": p.bit_length(),
                "difficulty_floor_verified": p.bit_length() == bits,
            }
        else:  # siqs_batch
            batch_seed = _crypto_uint_bits(domain + "|siqs", counter, 31)
            fb_bound = min(16000, max(1200, 1000 + (bits * 80)))
            sieve_len = 8192 if bits <= 48 else 16384
            num_polys = 4 if bits <= 48 else 8
            prob = {
                "kind": "siqs_batch",
                "batch_seed": int(batch_seed),
                "fb_bound": int(fb_bound),
                "sieve_len": int(sieve_len),
                "num_polys": int(num_polys),
                "bits": int(bits),
            }
            difficulty_meta = {
                "num_polys": num_polys,
                "sieve_len": sieve_len,
                "difficulty_floor_verified": True,
            }

        split = frontier_episodes.split_for(prob, salt=salt)
        if split == "frozen_eval" and not allow_frozen_eval:
            continue
        if split_filter is not None and split != split_filter:
            continue
        canon_str = frontier_episodes.canonical_problem(prob)
        prob_hash = _sha256_bytes(canon_str.encode("utf-8"))
        if prob_hash in seen_hashes or prob_hash in excluded:
            continue
        seen_hashes.add(prob_hash)
        challenges.append({
            "challenge_id": f"{kind}-e{epoch}-{len(challenges):03d}",
            "problem": prob,
            "problem_sha256": prob_hash,
            "split": split,
            "difficulty": difficulty_meta,
        })

    if len(challenges) < count:
        raise RuntimeError(
            f"Unable to mint {count} unique {kind} challenges for epoch={epoch}, split_filter={split_filter!r} "
            f"(got {len(challenges)} after {counter} attempts)"
        )

    commitment_payload = json.dumps(
        {
            "schema": STREAM_SCHEMA,
            "seed": str(seed),
            "epoch": epoch,
            "kind": kind,
            "bits": bits,
            "split_filter": split_filter,
            "salt": salt,
            "problem_hashes": [c["problem_sha256"] for c in challenges],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return {
        "schema": STREAM_SCHEMA,
        "seed": str(seed),
        "epoch": epoch,
        "kind": kind,
        "bits": bits,
        "split_filter": split_filter,
        "salt": salt,
        "count": len(challenges),
        "stream_sha256": _sha256_bytes(commitment_payload),
        "problem_hashes": [c["problem_sha256"] for c in challenges],
        "challenges": challenges,
    }


# =============================================================================
# 2. Proposer Firewall: Solver Heuristics Only (Zero Eval-Moduli Manipulation)
# =============================================================================

@dataclass(frozen=True)
class HeuristicProposal:
    """Strict solver-heuristic-only proposal submitted by a Team Studio discovery scout."""

    scout_name: str
    proposal_id: str
    kind: str
    params: dict[str, Any]
    confidence: float = 0.65
    rationale: str = ""
    created_at: int = field(default_factory=lambda: int(time.time()))


def validate_heuristic_proposal(proposal: HeuristicProposal | dict[str, Any]) -> dict[str, Any]:
    """Validate that a proposal contains ONLY bounded solver parameters (never eval moduli/splits/labels)."""
    if isinstance(proposal, HeuristicProposal):
        raw = {
            "scout_name": proposal.scout_name,
            "proposal_id": proposal.proposal_id,
            "kind": proposal.kind,
            "params": dict(proposal.params),
            "confidence": proposal.confidence,
            "rationale": proposal.rationale,
            "created_at": proposal.created_at,
        }
    elif isinstance(proposal, dict):
        raw = dict(proposal)
    else:
        raise ValueError("proposal must be a HeuristicProposal or dict")

    # Top-level firewall check
    top_forbidden = FORBIDDEN_PROPOSAL_KEYS & set(raw.keys())
    if top_forbidden:
        raise ValueError(
            "proposer firewall violation: agents may only propose solver heuristics, "
            f"never eval moduli or labels (forbidden keys: {sorted(top_forbidden)})"
        )

    scout = str(raw.get("scout_name") or "").strip()
    pid = str(raw.get("proposal_id") or "").strip()
    kind = str(raw.get("kind") or "").strip()
    if not scout or len(scout) > 64:
        raise ValueError("scout_name must be a non-empty string <= 64 chars")
    if not pid or ".." in pid or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", pid):
        raise ValueError("proposal_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$ without '..'")
    if kind not in ALLOWED_CHALLENGE_KINDS:
        raise ValueError(f"proposal kind must be one of {ALLOWED_CHALLENGE_KINDS}")

    conf = _finite_number(raw.get("confidence", 0.5), "confidence")
    if not (0.0 <= conf <= 1.0):
        raise ValueError("confidence must be in [0.0, 1.0]")

    params = raw.get("params")
    if not isinstance(params, dict) or not params:
        raise ValueError("params must be a non-empty dict of bounded solver parameters")

    forbidden_in_params = FORBIDDEN_PROPOSAL_KEYS & set(params.keys())
    if forbidden_in_params:
        raise ValueError(
            "proposer firewall violation: agents may only propose solver heuristics, "
            f"never eval moduli or labels (forbidden params: {sorted(forbidden_in_params)})"
        )

    cleaned_params: dict[str, Any] = {}
    for k, v in params.items():
        if k in ALLOWED_STR_PARAMS:
            sv = str(v).strip()
            if sv not in ALLOWED_STR_PARAMS[k]:
                raise ValueError(f"unsupported {k}={sv!r}; allowed: {ALLOWED_STR_PARAMS[k]}")
            cleaned_params[k] = sv
        elif k in ALLOWED_PARAM_BOUNDS:
            lo, hi = ALLOWED_PARAM_BOUNDS[k]
            fv = _finite_number(v, f"params.{k}")
            if not (lo <= fv <= hi):
                raise ValueError(f"params.{k}={fv} outside allowed bounds [{lo}, {hi}]")
            cleaned_params[k] = int(fv) if isinstance(v, int) and not isinstance(v, bool) else round(fv, 6)
        else:
            raise ValueError(f"unknown or disallowed solver parameter {k!r}")

    if "min_class_number" in cleaned_params and "max_class_number" in cleaned_params:
        if cleaned_params["min_class_number"] > cleaned_params["max_class_number"]:
            raise ValueError("min_class_number cannot exceed max_class_number")

    return {
        "schema": PROPOSAL_SCHEMA,
        "scout_name": scout,
        "proposal_id": pid,
        "kind": kind,
        "params": cleaned_params,
        "confidence": round(conf, 4),
        "rationale": str(raw.get("rationale") or "")[:300],
        "created_at": int(raw.get("created_at") or time.time()),
    }


# =============================================================================
# 3. Zero-Trust Certificate Verifier & Merkle-Chained Canonical Episode Emitter
# =============================================================================

def verify_discovery_certificate(
    problem: dict[str, Any],
    certificate: dict[str, Any],
) -> tuple[bool, str]:
    """Independently re-verify a discovery certificate from first principles (zero trust).

    Never trusts any solver's self-reported `verified` or `reward` fields.
    """
    if not isinstance(problem, dict) or not isinstance(certificate, dict):
        return False, "missing problem or certificate dict"
    kind = str(problem.get("kind") or "")

    if kind == "semiprime":
        try:
            n_val = int(problem["n"])
        except (KeyError, TypeError, ValueError):
            return False, "invalid semiprime modulus N"
        if n_val < 4:
            return False, "modulus N must be >= 4"
        raw_factors = certificate.get("factors")
        if not isinstance(raw_factors, list) or len(raw_factors) < 2:
            return False, "semiprime certificate must list at least two factors"
        factors: list[int] = []
        for f in raw_factors:
            if isinstance(f, bool):
                return False, "factor cannot be bool"
            if isinstance(f, int):
                fi = f
            elif isinstance(f, str) and f.isdigit():
                fi = int(f)
            else:
                return False, f"factor must be an exact integer, got {type(f).__name__}"
            if fi <= 1 or fi >= n_val:
                return False, f"trivial or out-of-range factor {fi} for N={n_val}"
            factors.append(fi)
        prod = 1
        for fi in factors:
            prod *= fi
        if prod != n_val:
            return False, f"exact product mismatch: prod(factors) != {n_val}"
        for fi in factors:
            if not is_prime(fi):
                return False, f"factor {fi} is not prime"
        # Optional ECPP certificates for individual factors: if supplied, MUST independently verify!
        factor_certs = certificate.get("factor_ecpp_certificates")
        if factor_certs is not None:
            if not isinstance(factor_certs, list) or len(factor_certs) != len(factors):
                return False, "factor_ecpp_certificates length mismatch"
            from .pass10_impossible_shatter import HighClassHilbertECPP  # noqa: PLC0415

            for fi, fc in zip(factors, factor_certs):
                ok_c, reason_c = HighClassHilbertECPP.verify_certificate(fc)
                if not ok_c:
                    return False, f"factor {fi} ECPP verification failed: {reason_c}"
                if int(fc.get("n", 0)) != fi:
                    return False, f"factor ECPP modulus mismatch for {fi}"
        return True, f"exact prime product verified ({len(factors)} non-trivial prime factors)"

    if kind == "ecpp_prime":
        try:
            n_val = int(problem["n"])
        except (KeyError, TypeError, ValueError):
            return False, "invalid ecpp_prime target N"
        from .pass10_impossible_shatter import HighClassHilbertECPP  # noqa: PLC0415

        ecpp_cert = certificate.get("ecpp_certificate") if "ecpp_certificate" in certificate else certificate
        if not isinstance(ecpp_cert, dict):
            return False, "missing ecpp_certificate dict"
        ok, reason = HighClassHilbertECPP.verify_certificate(ecpp_cert)
        if not ok:
            return False, f"ECPP certificate rejected: {reason}"
        try:
            cert_n = int(ecpp_cert["n"])
        except (KeyError, TypeError, ValueError):
            return False, "ECPP certificate missing modulus n"
        if cert_n != n_val:
            return False, f"ECPP certificate replay mismatch: cert.n={cert_n} != problem.n={n_val}"
        return True, reason

    if kind == "siqs_batch":
        from .pass10_impossible_shatter import BlackwellBatchedSIQSSieve  # noqa: PLC0415

        try:
            num_polys = int(problem["num_polys"])
            fb_bound = int(problem["fb_bound"])
            sieve_len = int(problem["sieve_len"])
            batch_seed = int(problem["batch_seed"])
        except (KeyError, TypeError, ValueError):
            return False, "invalid siqs_batch problem specification"
        if num_polys <= 0 or fb_bound <= 1 or sieve_len <= 0:
            return False, "siqs_batch problem dimensions must be positive"

        hits = certificate.get("hits")
        ref_sha = certificate.get("reference_hits_sha256")
        cand_sha = certificate.get("candidate_hits_sha256")
        raw_thr = certificate.get("threshold")
        if isinstance(raw_thr, bool) or not isinstance(raw_thr, int):
            return False, "siqs_batch certificate missing integer threshold"
        if not isinstance(hits, list) or not hits:
            return False, "siqs_batch certificate missing non-empty verified hits"

        batch = BlackwellBatchedSIQSSieve.build_synthetic_siqs_batch(
            num_polys=num_polys,
            fb_bound=fb_bound,
            sieve_len=sieve_len,
            seed=batch_seed,
        )
        lo_scale, hi_scale = ALLOWED_PARAM_BOUNDS["threshold_scale"]
        min_thr = max(1, int(math.floor(batch["threshold"] * lo_scale)))
        max_thr = max(1, int(math.ceil(batch["threshold"] * hi_scale)))
        if not (min_thr <= raw_thr <= max_thr):
            return False, f"siqs_batch threshold {raw_thr} outside allowed band [{min_thr}, {max_thr}]"

        # Independent zero-trust CPU reference recomputation (never trust caller-supplied reference hash)
        ref_hits, _ = BlackwellBatchedSIQSSieve.sieve_batch_cpu(
            batch["primes"],
            batch["log_p"],
            batch["r1"],
            batch["r2"],
            batch["sieve_len"],
            raw_thr,
        )
        expected_ref_sha = _sha256_bytes(json.dumps(ref_hits, separators=(",", ":")).encode("utf-8"))
        recomputed = _sha256_bytes(json.dumps(hits, separators=(",", ":")).encode("utf-8"))
        if cand_sha != recomputed:
            return False, "siqs_batch candidate_hits_sha256 mismatch"
        if recomputed != expected_ref_sha or hits != ref_hits:
            return False, "siqs_batch hits disagree with independently recomputed exact CPU reference"
        if ref_sha is not None and ref_sha != expected_ref_sha:
            return False, "siqs_batch reference_hits_sha256 disagrees with exact CPU reference"
        return True, f"siqs_batch independently recomputed exact CPU reference verified ({len(hits)} hits)"

    return False, f"unsupported problem kind {kind!r}"


def emit_verified_discovery_episode(
    ledger_path: str | Path,
    *,
    problem: dict[str, Any],
    proposal: dict[str, Any],
    certificate: dict[str, Any],
    telemetry: dict[str, Any],
    stream_sha256: str,
    salt: str = frontier_episodes.SALT,
) -> dict[str, Any]:
    """Independently verify certificate, enforce canonical split, and append Merkle-chained JSONL episode."""
    ok, reason = verify_discovery_certificate(problem, certificate)
    if not ok:
        raise ValueError(f"refusing unverified discovery episode: {reason}")

    split = frontier_episodes.split_for(problem, salt=salt)
    if split == "frozen_eval":
        raise PermissionError("refusing to emit a frozen_eval problem into the discovery training/val stream")

    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "0" * 64
    if path.is_file():
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            last = json.loads(lines[-1])
            prev_hash = str(last.get("entry_sha256") or ("0" * 64))

    body = {
        "schema": DISCOVERY_SCHEMA,
        "created_at": int(time.time()),
        "split": split,
        "problem": problem,
        "problem_sha256": _sha256_bytes(frontier_episodes.canonical_problem(problem).encode("utf-8")),
        "stream_sha256": str(stream_sha256),
        "scout_name": proposal["scout_name"],
        "proposal_id": proposal["proposal_id"],
        "action": proposal["params"],
        "certificate": {**certificate, "verified": True},
        "telemetry": telemetry,
        "reward": 1.0,
        "verification_reason": reason,
        "prev_entry_sha256": prev_hash,
    }
    entry_sha = _sha256_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    record = {**body, "entry_sha256": entry_sha}
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
    return record


def verify_merkle_episode_ledger(ledger_path: str | Path, *, salt: str = frontier_episodes.SALT) -> dict[str, Any]:
    """Independently verify every Merkle link, certificate, and canonical split in a discovery ledger."""
    path = Path(ledger_path)
    if not path.is_file():
        return {"verified": False, "count": 0, "reason": "ledger missing"}
    prev_hash = "0" * 64
    count = 0
    splits = {"train": 0, "val": 0, "frozen_eval": 0}
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("prev_entry_sha256") != prev_hash:
            return {"verified": False, "count": count, "reason": f"merkle chain broken at line {idx}"}
        claimed_sha = rec.get("entry_sha256")
        body = {k: v for k, v in rec.items() if k != "entry_sha256"}
        expected_sha = _sha256_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        if claimed_sha != expected_sha:
            return {"verified": False, "count": count, "reason": f"entry_sha256 tampered at line {idx}"}
        prob = rec.get("problem") or {}
        expected_split = frontier_episodes.split_for(prob, salt=salt)
        if rec.get("split") != expected_split or expected_split == "frozen_eval":
            return {"verified": False, "count": count, "reason": f"split violation at line {idx}"}
        ok_cert, cert_reason = verify_discovery_certificate(prob, rec.get("certificate") or {})
        if not ok_cert:
            return {"verified": False, "count": count, "reason": f"invalid certificate at line {idx}: {cert_reason}"}
        splits[expected_split] += 1
        prev_hash = expected_sha
        count += 1
    return {"verified": True, "count": count, "splits": splits, "head_sha256": prev_hash}


# =============================================================================
# 4. Real Pass 10 & Exact Factor Solver Executors
# =============================================================================

def _trial_or_rho_fallback(n: int) -> tuple[int, int] | None:
    """Fast exact Pollard-Brent rho fallback for small/medium semiprimes when MPQS skips."""
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0 and n > p:
            return p, n // p
    for c in (1, 3, 5, 7, 11):
        y, r, q = 2, 1, 1
        g = 1
        ys = y
        x = y
        m = 64
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += m
            r <<= 1
            if r > (1 << 18):
                break
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if 1 < g < n:
            return g, n // g
    return None


def execute_solver_proposal(
    challenge: dict[str, Any],
    proposal: dict[str, Any],
) -> dict[str, Any]:
    """Run a validated solver heuristic on one immutable challenge and return raw certificate + telemetry."""
    prob = challenge["problem"]
    kind = str(prob["kind"])
    params = proposal["params"]
    t0 = time.perf_counter()

    if kind == "semiprime":
        n_val = int(prob["n"])
        b_bound = int(params.get("fb_bound") or round(float(params.get("fb_size_k", 1.5)) * 1000))
        sieve_m = int(params.get("sieve_m") or (1 << int(round(float(params.get("sieve_m_exp", 14))))))
        max_polys = int(params.get("max_polys", 16))
        # Clamp tiny MPQS runs so tests stay deterministic and responsive
        b_eff = max(200, min(b_bound, 4000))
        m_eff = max(4096, min(sieve_m, 32768))
        mp_eff = max(4, min(max_polys, 24))
        factor = mpqs(n_val, B=b_eff, M=m_eff, max_polys=mp_eff)
        method = "reimann_mpqs"
        if factor is None or factor <= 1 or factor >= n_val or (n_val % factor) != 0:
            fb = _trial_or_rho_fallback(n_val)
            if fb is not None:
                factor = fb[0]
                method = "pollard_brent_fallback"
        elapsed = max(1e-6, time.perf_counter() - t0)
        if factor is not None and 1 < factor < n_val and (n_val % factor) == 0:
            factors = sorted([int(factor), int(n_val // factor)])
            cert = {"factors": [str(factors[0]), str(factors[1])], "method": method}
        else:
            cert = {"factors": [], "method": method}
        return {
            "certificate": cert,
            "telemetry": {"elapsed_s": round(elapsed, 6), "method": method, "B": b_eff, "M": m_eff},
        }

    if kind == "ecpp_prime":
        from .pass10_impossible_shatter import HighClassHilbertECPP  # noqa: PLC0415

        n_val = int(prob["n"])
        min_h = int(params.get("min_class_number", 1))
        max_h = int(params.get("max_class_number", 4))
        p_lim = int(params.get("prime_limit", 50_000))
        max_d = int(params.get("max_depth", 32))
        ecpp_cert = HighClassHilbertECPP.prove_prime(
            n_val,
            min_class_number=min_h,
            max_class_number=max_h,
            prime_limit=p_lim,
            max_depth=max_d,
        )
        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "certificate": {"ecpp_certificate": ecpp_cert} if ecpp_cert is not None else {},
            "telemetry": {
                "elapsed_s": round(elapsed, 6),
                "links": len((ecpp_cert or {}).get("links") or []),
                "min_class_number": min_h,
                "max_class_number": max_h,
            },
        }

    if kind == "siqs_batch":
        from .pass10_impossible_shatter import BlackwellBatchedSIQSSieve  # noqa: PLC0415

        batch = BlackwellBatchedSIQSSieve.build_synthetic_siqs_batch(
            num_polys=int(prob["num_polys"]),
            fb_bound=int(prob["fb_bound"]),
            sieve_len=int(prob["sieve_len"]),
            seed=int(prob["batch_seed"]),
        )
        scale = float(params.get("threshold_scale", 1.0))
        thr = max(1, int(round(batch["threshold"] * scale)))
        hits, auto_s, meta = BlackwellBatchedSIQSSieve.sieve_batch_auto(
            batch["primes"],
            batch["log_p"],
            batch["r1"],
            batch["r2"],
            batch["sieve_len"],
            thr,
        )
        ref_hits, cpu_s = BlackwellBatchedSIQSSieve.sieve_batch_cpu(
            batch["primes"],
            batch["log_p"],
            batch["r1"],
            batch["r2"],
            batch["sieve_len"],
            thr,
        )
        cand_sha = _sha256_bytes(json.dumps(hits, separators=(",", ":")).encode("utf-8"))
        ref_sha = _sha256_bytes(json.dumps(ref_hits, separators=(",", ":")).encode("utf-8"))
        elapsed = max(1e-6, time.perf_counter() - t0)
        return {
            "certificate": {
                "hits": hits,
                "threshold": thr,
                "candidate_hits_sha256": cand_sha,
                "reference_hits_sha256": ref_sha,
                "backend": meta.get("backend"),
            },
            "telemetry": {
                "elapsed_s": round(elapsed, 6),
                "auto_s": round(auto_s, 6),
                "cpu_ref_s": round(cpu_s, 6),
                "hit_count": len(hits),
                "backend": meta.get("backend"),
            },
        }

    raise ValueError(f"Unsupported challenge kind {kind!r}")


# =============================================================================
# 5. Brier-Calibrated Multi-Agent Scout Tracker & Team Studio Bridge
# =============================================================================

class BrierScoutTracker:
    """Tracks per-scout (confidence, outcome) history for Brier-weighted voting & ECE calibration."""

    def __init__(self, state_path: str | Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path is not None else None
        self.history: dict[str, list[tuple[float, int]]] = {}
        if self.state_path is not None and self.state_path.is_file():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, pairs in raw.items():
                        self.history[str(k)] = [(float(c), int(o)) for c, o in pairs]
            except Exception:
                self.history = {}

    def record(self, scout_name: str, confidence: float, outcome: int) -> None:
        c = min(1.0, max(0.0, _finite_number(confidence, "confidence")))
        o = 1 if int(outcome) else 0
        self.history.setdefault(str(scout_name), []).append((c, o))
        if self.state_path is not None:
            _atomic_write_json(self.state_path, self.history)

    def brier_score(self, scout_name: str) -> float | None:
        pairs = self.history.get(str(scout_name)) or []
        if not pairs:
            return None
        return round(sum((c - o) ** 2 for c, o in pairs) / len(pairs), 6)

    def voting_weight(self, scout_name: str) -> float:
        """Calibrated voting weight in [0.05, 1.0]: penalizes overconfident/wrong scouts."""
        bs = self.brier_score(scout_name)
        if bs is None:
            return 0.5
        return round(max(0.05, 1.0 - bs), 6)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for scout, pairs in sorted(self.history.items()):
            out[scout] = {
                "samples": len(pairs),
                "brier_score": self.brier_score(scout),
                "ece": calibration.expected_calibration_error(pairs, bins=5),
                "voting_weight": self.voting_weight(scout),
            }
        return out


# =============================================================================
# 6. Dual-Split Anti-Goodharting Promotion Gate (val_fresh AND val_anchor)
# =============================================================================

def _score_stream(
    stream: dict[str, Any],
    proposal: dict[str, Any],
    *,
    executor: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] = execute_solver_proposal,
) -> dict[str, Any]:
    """Evaluate a validated solver proposal over an immutable challenge stream with zero-trust verification."""
    per_challenge: list[dict[str, Any]] = []
    verified_count = 0
    scores: list[float] = []
    for ch in stream["challenges"]:
        res = executor(ch, proposal)
        cert = res.get("certificate") or {}
        tel = res.get("telemetry") or {}
        ok, reason = verify_discovery_certificate(ch["problem"], cert)
        if ok:
            verified_count += 1
            # Higher-is-better bounded score: 1.0 verified credit + speed efficiency bonus in (0, 1]
            elapsed = max(1e-6, float(tel.get("elapsed_s", 1.0)))
            explicit_score = tel.get("score")
            sc = _finite_number(explicit_score, "telemetry.score") if explicit_score is not None else (
                1.0 + (1.0 / (1.0 + elapsed))
            )
        else:
            sc = -1.0
        scores.append(sc)
        per_challenge.append({
            "challenge_id": ch["challenge_id"],
            "problem": ch["problem"],
            "problem_sha256": ch["problem_sha256"],
            "split": ch["split"],
            "verified": ok,
            "reason": reason,
            "score": round(sc, 6),
            "telemetry": tel,
            "certificate": cert,
        })
    n_total = max(1, len(per_challenge))
    return {
        "stream_sha256": stream["stream_sha256"],
        "epoch": stream["epoch"],
        "count": len(per_challenge),
        "verified_count": verified_count,
        "certified_rate": round(verified_count / n_total, 6),
        "mean_score": round(sum(scores) / n_total, 6),
        "results": per_challenge,
    }


def evaluate_dual_split_promotion(
    *,
    state_dir: str | Path,
    incumbent_proposal: dict[str, Any],
    candidate_proposal: dict[str, Any],
    val_anchor_stream: dict[str, Any],
    val_fresh_stream: dict[str, Any],
    train_records: list[dict[str, Any]] | None = None,
    min_improvement: float = 0.02,
    min_anchor_improvement: float | None = None,
    executor: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] = execute_solver_proposal,
    quantized_eval_metric: float | None = None,
    quantized_parity: dict[str, Any] | None = None,
    delta_artifact_path: str | Path | None = None,
    frozen_eval_blacklist_path: str | Path | None = None,
) -> dict[str, Any]:
    """Enforce the dual-split anti-Goodharting promotion gate + mechanical lineage + `delta_gate`.

    Candidate is promoted ONLY IF:
      1. `val_fresh` and `val_anchor` are strictly disjoint and contain zero `frozen_eval` problems.
      2. Candidate achieves 100% zero-trust certificate verification on BOTH splits.
      3. Candidate beats incumbent on BOTH `val_fresh` (>= `min_improvement`) AND
         `val_anchor` (>= `min_anchor_improvement`, defaulting to `min_improvement`).
      4. Mechanical `training_job.build_split_lineage_proof` confirms zero `frozen_eval` contact
         and `delta_gate.gate_delta` accepts the conservative worst-split margin (`activated=False`).
    """
    inc = validate_heuristic_proposal(incumbent_proposal)
    cand = validate_heuristic_proposal(candidate_proposal)
    min_imp = _finite_number(min_improvement, "min_improvement")
    min_anc = min_imp if min_anchor_improvement is None else _finite_number(min_anchor_improvement, "min_anchor_improvement")
    if min_imp < 0.0 or min_anc < 0.0:
        raise ValueError("min_improvement thresholds must be non-negative")

    sd = Path(state_dir)
    anchor_challenges = list(val_anchor_stream.get("challenges") or ())
    fresh_challenges = list(val_fresh_stream.get("challenges") or ())
    anchor_hashes = {
        _sha256_bytes(frontier_episodes.canonical_problem(c["problem"]).encode("utf-8"))
        for c in anchor_challenges
        if isinstance(c, dict) and isinstance(c.get("problem"), dict)
    }
    fresh_hashes = {
        _sha256_bytes(frontier_episodes.canonical_problem(c["problem"]).encode("utf-8"))
        for c in fresh_challenges
        if isinstance(c, dict) and isinstance(c.get("problem"), dict)
    }
    overlap = anchor_hashes & fresh_hashes
    same_stream = (
        bool(val_anchor_stream.get("stream_sha256"))
        and val_anchor_stream.get("stream_sha256") == val_fresh_stream.get("stream_sha256")
    )

    # Build canonical val records list from BOTH streams and mechanically verify zero frozen_eval contact!
    val_recs = [
        {"problem": c["problem"], "split": c["split"]}
        for c in (anchor_challenges + fresh_challenges)
    ]
    fe_bl = (
        Path(frozen_eval_blacklist_path)
        if frozen_eval_blacklist_path is not None
        else (sd / "split-brain" / "episodes" / "frozen_eval.jsonl")
    )
    lineage_proof = training_job.build_split_lineage_proof(
        train_records=train_records or [],
        val_records=val_recs,
        frozen_eval_blacklist_path=fe_bl if fe_bl.is_file() else None,
    )

    inc_anchor = _score_stream(val_anchor_stream, inc, executor=executor)
    inc_fresh = _score_stream(val_fresh_stream, inc, executor=executor)
    cand_anchor = _score_stream(val_anchor_stream, cand, executor=executor)
    cand_fresh = _score_stream(val_fresh_stream, cand, executor=executor)

    anchor_delta = round(cand_anchor["mean_score"] - inc_anchor["mean_score"], 6)
    fresh_delta = round(cand_fresh["mean_score"] - inc_fresh["mean_score"], 6)

    reasons: list[str] = []
    if not anchor_challenges or not fresh_challenges:
        reasons.append("val_anchor and val_fresh streams must both be non-empty")
    if overlap or same_stream:
        reasons.append(f"val_fresh and val_anchor are not disjoint (overlap={len(overlap)})")
    if not lineage_proof["verified"] or lineage_proof["frozen_eval_touched"]:
        reasons.append(f"mechanical lineage failure: {lineage_proof['reason']}")
    if cand_fresh["certified_rate"] < 1.0:
        reasons.append(f"candidate failed zero-trust certification on val_fresh ({cand_fresh['certified_rate']:.3f})")
    if cand_anchor["certified_rate"] < 1.0:
        reasons.append(f"candidate failed zero-trust certification on val_anchor ({cand_anchor['certified_rate']:.3f})")
    if fresh_delta < min_imp:
        reasons.append(f"val_fresh did not improve enough ({fresh_delta:+.6f} < {min_imp:.6f})")
    if anchor_delta < min_anc:
        reasons.append(f"val_anchor did not improve enough ({anchor_delta:+.6f} < {min_anc:.6f})")

    dual_split_ok = len(reasons) == 0

    # Write candidate heuristic/delta artifact (unless caller provided a pre-built quantized artifact)
    if delta_artifact_path is not None:
        art_path = Path(delta_artifact_path)
    else:
        art_dir = sd / "math-discovery" / "candidates"
        art_dir.mkdir(parents=True, exist_ok=True)
        art_path = art_dir / f"candidate-{cand['proposal_id']}-e{val_fresh_stream['epoch']}.json"
        _atomic_write_json(
            art_path,
            {
                "schema": PROMOTION_SCHEMA,
                "candidate_proposal": cand,
                "incumbent_proposal": inc,
                "val_anchor_stream_sha256": val_anchor_stream["stream_sha256"],
                "val_fresh_stream_sha256": val_fresh_stream["stream_sha256"],
                "lineage_chain_sha256": lineage_proof["lineage_chain_sha256"],
                "anchor_delta": anchor_delta,
                "fresh_delta": fresh_delta,
            },
        )
    art_sha = _sha256_file(art_path)

    # Gate conservatively on the worst-case excess across BOTH splits so asymmetric thresholds
    # (min_improvement vs min_anchor_improvement) are honored cleanly while preserving raw deltas
    # whenever min_improvement == min_anchor_improvement.
    gate_min = max(min_imp, min_anc) if dual_split_ok else max(0.01, min_imp, min_anc)
    conservative_delta = (
        (min(fresh_delta - min_imp, anchor_delta - min_anc) + gate_min)
        if dual_split_ok
        else -1.0
    )
    gate_rec = delta_gate.gate_delta(
        art_path,
        art_sha,
        baseline_metric=0.0,
        candidate_metric=round(conservative_delta, 6),
        min_improvement=gate_min,
        frozen_eval_touched=bool(lineage_proof["frozen_eval_touched"]),
        state_dir=sd / "split-brain" / "delta-gates",
        lineage_proof=lineage_proof,
        quantized_eval_metric=quantized_eval_metric,
        quantized_parity=quantized_parity,
    )
    accepted = bool(dual_split_ok and gate_rec.get("accepted"))
    if not accepted and not reasons:
        reasons.append(f"delta_gate rejected: {gate_rec.get('reason')}")

    return {
        "schema": PROMOTION_SCHEMA,
        "accepted": accepted,
        "activated": False,  # NEVER auto-activate
        "reasons": reasons or ["beat incumbent on both val_fresh and val_anchor with mechanical lineage & delta_gate"],
        "val_anchor_stream_sha256": val_anchor_stream["stream_sha256"],
        "val_fresh_stream_sha256": val_fresh_stream["stream_sha256"],
        "anchor_incumbent_score": inc_anchor["mean_score"],
        "anchor_candidate_score": cand_anchor["mean_score"],
        "anchor_delta": anchor_delta,
        "fresh_incumbent_score": inc_fresh["mean_score"],
        "fresh_candidate_score": cand_fresh["mean_score"],
        "fresh_delta": fresh_delta,
        "candidate_anchor_certified_rate": cand_anchor["certified_rate"],
        "candidate_fresh_certified_rate": cand_fresh["certified_rate"],
        "lineage_proof": lineage_proof,
        "delta_gate": gate_rec,
        "artifact_path": str(art_path),
    }


# =============================================================================
# 7. Closed Multi-Agent Discovery Loop Orchestrator
# =============================================================================

class AntiGoodhartMathDiscoveryLoop:
    """Closed verifier-backed multi-agent math discovery orchestrator."""

    def __init__(
        self,
        state_dir: str | Path = "state",
        *,
        stream_seed: str = "helix-wave3-math-discovery",
        kind: str = "semiprime",
        bits: int = 40,
        anchor_count: int = 4,
        fresh_count: int = 4,
        train_count: int = 4,
        enable_team_studio: bool = True,
    ) -> None:
        if kind not in ALLOWED_CHALLENGE_KINDS:
            raise ValueError(f"Unsupported kind {kind!r}")
        self.state_dir = Path(state_dir)
        self.root = self.state_dir / "math-discovery"
        self.root.mkdir(parents=True, exist_ok=True)
        self.stream_seed = str(stream_seed)
        self.kind = kind
        self.bits = int(bits)
        self.anchor_count = int(anchor_count)
        self.fresh_count = int(fresh_count)
        self.train_count = int(train_count)
        self.enable_team_studio = bool(enable_team_studio)
        self.ledger_path = self.root / "verified_episodes.jsonl"
        self.scouts = BrierScoutTracker(self.root / "scout_brier.json")

        # Immutable historical val_anchor stream (fixed epoch=0, split_filter="val")
        self.val_anchor_stream = deterministic_challenge_stream(
            self.stream_seed,
            epoch=0,
            kind=self.kind,
            count=self.anchor_count,
            bits=self.bits,
            split_filter="val",
        )

    @staticmethod
    def _team_session_name(raw_name: str) -> str:
        clean = re.sub(r"[^a-z0-9_-]+", "-", str(raw_name or "").strip().lower()).strip("-_")
        if not clean or not clean[0].isalnum():
            clean = f"scout-{clean}" if clean else "scout"
        return clean[:32]

    def _record_in_team_studio(
        self,
        epoch: int,
        proposals: list[dict[str, Any]],
        ranked: list[dict[str, Any]],
        promotion: dict[str, Any],
    ) -> dict[str, Any]:
        """Mirror scout proposals, Brier-weighted votes, and round receipts into Team Studio."""
        if not self.enable_team_studio:
            return {"enabled": False}
        team_state = team.status(self.state_dir)
        existing_sessions = {s["name"] for s in team_state.get("sessions") or []}
        for prop in proposals:
            sname = self._team_session_name(prop["scout_name"])
            if sname not in existing_sessions:
                team.spawn_session(
                    self.state_dir,
                    name=sname,
                    role=None,
                    specialty="math_discovery_scout",
                    model="pass10-verifier",
                    actor="math_discovery_loop",
                    provision_instance=False,
                )
                existing_sessions.add(sname)
        if "discovery-verifier" not in existing_sessions:
            team.spawn_session(
                self.state_dir,
                name="discovery-verifier",
                role=None,
                specialty="zero_trust_verifier",
                model="exact-verifier",
                actor="math_discovery_loop",
                provision_instance=False,
            )
            existing_sessions.add("discovery-verifier")
        top = ranked[0]
        top_session = self._team_session_name(top["proposal"]["scout_name"])
        team_prop = team.create_proposal(
            self.state_dir,
            from_session=top_session,
            title=f"Epoch {epoch} {self.kind} heuristic {top['proposal']['proposal_id']}",
            description=json.dumps(top["proposal"]["params"], sort_keys=True),
            options=["promote", "reject"],
        )
        team_prop_id = team_prop["proposal"]["id"]
        vote_choice = "promote" if promotion["accepted"] else "reject"
        team.vote_proposal(
            self.state_dir,
            team_prop_id,
            session="discovery-verifier",
            choice=vote_choice,
            rationale="; ".join(promotion["reasons"])[:200],
        )
        team.post_message(
            self.state_dir,
            from_session="discovery-verifier",
            text=(
                f"[math-discovery epoch={epoch}] candidate={top['proposal']['proposal_id']} "
                f"accepted={promotion['accepted']} anchor_delta={promotion['anchor_delta']:+.4f} "
                f"fresh_delta={promotion['fresh_delta']:+.4f}"
            ),
            channel="general",
        )
        return {"enabled": True, "proposal_id": team_prop_id, "verifier_vote": vote_choice}

    def run_discovery_round(
        self,
        *,
        epoch: int,
        incumbent: HeuristicProposal | dict[str, Any],
        proposals: list[HeuristicProposal | dict[str, Any]],
        min_improvement: float = 0.02,
        min_anchor_improvement: float | None = None,
        executor: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]] = execute_solver_proposal,
    ) -> dict[str, Any]:
        """Run one complete closed anti-Goodharting multi-agent discovery epoch."""
        if type(epoch) is not int or epoch < 1:
            raise ValueError("discovery round epoch must be an integer >= 1 (epoch 0 is reserved for val_anchor)")
        if not proposals:
            raise ValueError("at least one scout proposal is required")

        t0 = time.perf_counter()
        inc_clean = validate_heuristic_proposal(incumbent)
        cleaned_proposals = [validate_heuristic_proposal(p) for p in proposals]
        for p in cleaned_proposals:
            if p["kind"] != self.kind:
                raise ValueError(f"proposal {p['proposal_id']!r} kind={p['kind']!r} != loop kind={self.kind!r}")

        anchor_hashes = set(self.val_anchor_stream["problem_hashes"])
        train_stream = deterministic_challenge_stream(
            self.stream_seed,
            epoch=epoch,
            kind=self.kind,
            count=self.train_count,
            bits=self.bits,
            split_filter="train",
            exclude_problem_hashes=anchor_hashes,
        )
        val_fresh_stream = deterministic_challenge_stream(
            self.stream_seed,
            epoch=epoch,
            kind=self.kind,
            count=self.fresh_count,
            bits=self.bits,
            split_filter="val",
            exclude_problem_hashes=anchor_hashes | set(train_stream["problem_hashes"]),
        )

        # Evaluate each scout proposal on the immutable train stream, verify certificates, and rank via Brier weight
        train_emitted: list[dict[str, Any]] = []
        ranked: list[dict[str, Any]] = []
        for prop in cleaned_proposals:
            tr_eval = _score_stream(train_stream, prop, executor=executor)
            weight = self.scouts.voting_weight(prop["scout_name"])
            weighted_score = round(tr_eval["mean_score"] * weight, 6)
            for item in tr_eval["results"]:
                if item["verified"]:
                    ep_rec = emit_verified_discovery_episode(
                        self.ledger_path,
                        problem=item["problem"],
                        proposal=prop,
                        certificate=item["certificate"],
                        telemetry=item["telemetry"],
                        stream_sha256=train_stream["stream_sha256"],
                    )
                    train_emitted.append(ep_rec)
            ranked.append({
                "proposal": prop,
                "train_mean_score": tr_eval["mean_score"],
                "train_certified_rate": tr_eval["certified_rate"],
                "brier_weight": weight,
                "weighted_rank_score": weighted_score,
            })

        ranked.sort(key=lambda r: (r["train_certified_rate"], r["weighted_rank_score"]), reverse=True)
        top_candidate = ranked[0]["proposal"]

        train_records = [{"problem": c["problem"], "split": c["split"]} for c in train_stream["challenges"]]
        promotion = evaluate_dual_split_promotion(
            state_dir=self.state_dir,
            incumbent_proposal=inc_clean,
            candidate_proposal=top_candidate,
            val_anchor_stream=self.val_anchor_stream,
            val_fresh_stream=val_fresh_stream,
            train_records=train_records,
            min_improvement=min_improvement,
            min_anchor_improvement=min_anchor_improvement,
            executor=executor,
        )

        # Update Brier calibration tracker strictly from zero-trust verified outcomes!
        for entry in ranked:
            prop = entry["proposal"]
            if prop["proposal_id"] == top_candidate["proposal_id"]:
                outcome = 1 if promotion["accepted"] else 0
            else:
                outcome = 1 if entry["train_certified_rate"] >= 1.0 and entry["train_mean_score"] > 1.0 else 0
            self.scouts.record(prop["scout_name"], prop["confidence"], outcome)

        team_rep = self._record_in_team_studio(epoch, cleaned_proposals, ranked, promotion)
        merkle_check = (
            verify_merkle_episode_ledger(self.ledger_path)
            if self.ledger_path.is_file()
            else {"verified": True, "count": 0}
        )

        round_receipt = {
            "schema": ROUND_SCHEMA,
            "epoch": epoch,
            "kind": self.kind,
            "bits": self.bits,
            "train_stream_sha256": train_stream["stream_sha256"],
            "val_anchor_stream_sha256": self.val_anchor_stream["stream_sha256"],
            "val_fresh_stream_sha256": val_fresh_stream["stream_sha256"],
            "emitted_verified_episodes": len(train_emitted),
            "merkle_ledger": merkle_check,
            "ranked_proposals": [
                {
                    "scout_name": r["proposal"]["scout_name"],
                    "proposal_id": r["proposal"]["proposal_id"],
                    "train_mean_score": r["train_mean_score"],
                    "train_certified_rate": r["train_certified_rate"],
                    "brier_weight": r["brier_weight"],
                    "weighted_rank_score": r["weighted_rank_score"],
                }
                for r in ranked
            ],
            "selected_candidate": top_candidate["proposal_id"],
            "promotion": promotion,
            "scout_calibration": self.scouts.summary(),
            "team_studio": team_rep,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        _atomic_write_json(self.root / "rounds" / f"round-{epoch:04d}.json", round_receipt)
        return round_receipt
