"""Node B training-job planning and dataset replay contracts.

No training is started here. A job manifest binds a verified dataset hash to a
specific model/memory plan and an explicit frozen_eval exclusion policy. The
future trainer must refuse to start unless this manifest verifies.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterator

from . import frontier_episodes, training_budget

JOB_SCHEMA = "helix-split-brain-training-job-v1"
LINEAGE_SCHEMA = "helix-split-lineage-proof-v1"
SPLITS_USED = ("train", "val")


def _hash_canonical_problem(problem: dict[str, Any]) -> str:
    return hashlib.sha256(frontier_episodes.canonical_problem(problem).encode("utf-8")).hexdigest()


def _hash_digest_set(digests: set[str]) -> str:
    return hashlib.sha256(",".join(sorted(digests)).encode("utf-8")).hexdigest()


def compute_lineage_chain_sha256(
    *,
    salt: str,
    train_set_sha256: str,
    val_set_sha256: str,
    frozen_eval_set_sha256: str,
    train_count: int,
    val_count: int,
    dataset_frozen_eval_count: int,
) -> str:
    payload = (
        f"{salt}|{train_set_sha256}|{val_set_sha256}|{frozen_eval_set_sha256}|"
        f"{int(train_count)}|{int(val_count)}|{int(dataset_frozen_eval_count)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_problem_dict(item: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    prob = item.get("problem")
    if isinstance(prob, dict) and prob.get("kind"):
        return prob
    if item.get("kind"):
        return item
    if item.get("n") is not None:
        try:
            n_int = int(item["n"])
            if n_int >= 2:
                return {"kind": "semiprime", "n": str(n_int), "bits": n_int.bit_length()}
        except (TypeError, ValueError):
            pass
    if item.get("exponent") is not None:
        try:
            exp_int = int(item["exponent"])
            if exp_int >= 2:
                return {"kind": "mersenne_prime", "exponent": exp_int}
        except (TypeError, ValueError):
            pass
    if isinstance(item.get("moduli"), list) and item["moduli"]:
        try:
            mods = [str(int(m)) for m in item["moduli"]]
            return {"kind": "batch_gcd", "moduli": mods}
        except (TypeError, ValueError):
            pass
    return None


def build_split_lineage_proof(
    dataset_path: str | Path | None = None,
    *,
    train_records: list[dict[str, Any]] | None = None,
    val_records: list[dict[str, Any]] | None = None,
    used_problems: list[dict[str, Any]] | None = None,
    frozen_eval_blacklist_path: str | Path | None = None,
    salt: str = frontier_episodes.SALT,
) -> dict[str, Any]:
    """Mechanically compute and verify split hashes and zero frozen_eval intersection.

    Recomputes `frontier_episodes.split_for` for every problem instead of trusting
    caller-supplied booleans or raw JSON `"split"` labels.
    """
    dataset_sha256: str | None = None
    dataset_frozen_hashes: set[str] = set()
    dataset_split_mismatches = 0

    if dataset_path is not None:
        ds_p = Path(dataset_path)
        if ds_p.is_file():
            raw = ds_p.read_bytes()
            dataset_sha256 = hashlib.sha256(raw).hexdigest()
            for line in raw.decode("utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    dataset_split_mismatches += 1
                    continue
                prob = _extract_problem_dict(rec)
                if prob is None:
                    continue
                actual_split = frontier_episodes.split_for(prob, salt=salt)
                declared_split = rec.get("split")
                if declared_split is not None and declared_split != actual_split:
                    dataset_split_mismatches += 1
                if actual_split == "frozen_eval" or declared_split == "frozen_eval":
                    dataset_frozen_hashes.add(_hash_canonical_problem(prob))

    if frozen_eval_blacklist_path is not None:
        bl_p = Path(frozen_eval_blacklist_path)
        if bl_p.is_file():
            for line in bl_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                prob = _extract_problem_dict(rec) if isinstance(rec, dict) else None
                if prob is not None:
                    dataset_frozen_hashes.add(_hash_canonical_problem(prob))

    train_hashes: set[str] = set()
    val_hashes: set[str] = set()
    used_hashes: set[str] = set()
    frozen_leaks: set[str] = set()
    split_mismatches = dataset_split_mismatches

    def _inspect_bucket(items: list[dict[str, Any]] | None, expected_split: str | None, sink: set[str]) -> None:
        nonlocal split_mismatches
        if not items:
            return
        for item in items:
            if isinstance(item, dict) and item.get("split") == "frozen_eval":
                prob_fe = _extract_problem_dict(item)
                h_fe = (
                    _hash_canonical_problem(prob_fe)
                    if prob_fe is not None
                    else hashlib.sha256(json.dumps(item, sort_keys=True).encode("utf-8")).hexdigest()
                )
                frozen_leaks.add(h_fe)
                continue
            prob = _extract_problem_dict(item)
            if prob is None:
                continue
            h = _hash_canonical_problem(prob)
            actual = frontier_episodes.split_for(prob, salt=salt)
            sink.add(h)
            used_hashes.add(h)
            if actual == "frozen_eval" or h in dataset_frozen_hashes:
                frozen_leaks.add(h)
            if expected_split is not None and actual != expected_split:
                split_mismatches += 1
            elif isinstance(item, dict) and item.get("split") is not None and item.get("split") != actual:
                split_mismatches += 1

    _inspect_bucket(train_records, "train", train_hashes)
    _inspect_bucket(val_records, "val", val_hashes)
    _inspect_bucket(used_problems, None, used_hashes)

    train_val_overlap = train_hashes & val_hashes
    frozen_eval_touched = bool(frozen_leaks)
    reasons: list[str] = []
    if frozen_leaks:
        reasons.append(f"frozen_eval leakage detected ({len(frozen_leaks)} problem hash(es))")
    if train_val_overlap:
        reasons.append(f"train/val problem overlap ({len(train_val_overlap)} problem hash(es))")
    if split_mismatches:
        reasons.append(f"split hash mismatch ({split_mismatches} record(s))")

    verified = (not frozen_eval_touched) and (not train_val_overlap) and (split_mismatches == 0)
    train_set_sha256 = _hash_digest_set(train_hashes)
    val_set_sha256 = _hash_digest_set(val_hashes)
    frozen_eval_set_sha256 = _hash_digest_set(dataset_frozen_hashes)
    lineage_chain_sha256 = compute_lineage_chain_sha256(
        salt=salt,
        train_set_sha256=train_set_sha256,
        val_set_sha256=val_set_sha256,
        frozen_eval_set_sha256=frozen_eval_set_sha256,
        train_count=len(train_hashes),
        val_count=len(val_hashes),
        dataset_frozen_eval_count=len(dataset_frozen_hashes),
    )

    return {
        "schema": LINEAGE_SCHEMA,
        "salt": salt,
        "dataset_sha256": dataset_sha256,
        "verified": verified,
        "frozen_eval_touched": frozen_eval_touched,
        "train_count": len(train_hashes),
        "val_count": len(val_hashes),
        "dataset_frozen_eval_count": len(dataset_frozen_hashes),
        "frozen_eval_leak_count": len(frozen_leaks),
        "train_val_overlap_count": len(train_val_overlap),
        "split_mismatch_count": split_mismatches,
        "train_set_sha256": train_set_sha256,
        "val_set_sha256": val_set_sha256,
        "frozen_eval_set_sha256": frozen_eval_set_sha256,
        "lineage_chain_sha256": lineage_chain_sha256,
        "reason": "; ".join(reasons) if reasons else "mechanical split hashes verified disjoint from frozen_eval",
    }


def iter_records(dataset_path: str | Path, split: str) -> Iterator[dict[str, Any]]:
    if split not in ("train", "val", "frozen_eval"):
        raise ValueError("unknown split")
    target = Path(dataset_path)
    for line_number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError("record %d is not an object" % line_number)
        if record.get("split") != split:
            continue
        if frontier_episodes.split_for(record.get("problem") or {}) != split:
            raise ValueError("record %d split mismatch" % line_number)
        ok, reason = frontier_episodes.validate_episode(record)
        if not ok:
            raise ValueError("record %d failed certificate: %s" % (line_number, reason))
        yield record


def plan_training_job(
    dataset_path: str | Path,
    job_path: str | Path,
    *,
    params_b: float,
    weight_dtype: str = "nf4",
    optimizer: str = "adamw8bit",
    trainable_fraction: float = 0.005,
    available_gib: float = 23.0,
    seq_len: int = 2048,
    micro_batch: int = 1,
) -> dict[str, Any]:
    report = frontier_episodes.validate_jsonl(dataset_path)
    if not report.get("verified"):
        raise ValueError("dataset failed verification")
    if report["splits"].get("train", 0) < 1:
        raise ValueError("dataset has no train records")
    estimate = training_budget.estimate_training_memory(
        params_b, weight_dtype=weight_dtype, optimizer=optimizer,
        trainable_fraction=trainable_fraction, seq_len=seq_len, micro_batch=micro_batch)
    if float(estimate["total_gib"]) > float(available_gib):
        raise ValueError("training estimate %.2f GiB exceeds available %.2f GiB"
                         % (estimate["total_gib"], available_gib))
    job = {"schema": JOB_SCHEMA, "created_at": int(time.time()),
           "dataset": {"path": str(Path(dataset_path).resolve()),
                       "sha256": report["sha256"], "count": report["count"],
                       "splits": report["splits"], "engines": report["engines"]},
           "plan": estimate, "available_gib": float(available_gib),
           "train_splits": list(SPLITS_USED),
           "frozen_eval_policy": "excluded from training and model selection; only for final frozen evaluation",
           "checkpoint_policy": {"keep_best_on_val": True, "never_select_on_frozen_eval": True},
           "trainer_command": "NOT_STARTED: future Node B trainer consumes this manifest"}
    target = Path(job_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)
    return job


def verify_training_job(job_path: str | Path, dataset_path: str | Path) -> dict[str, Any]:
    job = json.loads(Path(job_path).read_text())
    if not isinstance(job, dict) or job.get("schema") != JOB_SCHEMA:
        raise ValueError("wrong training-job schema")
    dataset = Path(dataset_path)
    report = frontier_episodes.validate_jsonl(dataset)
    if not report.get("verified"):
        raise ValueError("dataset failed verification")
    if job.get("dataset", {}).get("sha256") != report["sha256"]:
        raise ValueError("dataset hash does not match job manifest")
    if float(job.get("plan", {}).get("total_gib", 0)) > float(job.get("available_gib", 0)):
        raise ValueError("job plan does not fit recorded available memory")
    return {"verified": True, "job": job, "dataset": report}


def frozen_eval_guard(
    dataset_path: str | Path,
    *,
    chosen_on_frozen_eval: bool = False,
    train_records: list[dict[str, Any]] | None = None,
    val_records: list[dict[str, Any]] | None = None,
    used_problems: list[dict[str, Any]] | None = None,
    salt: str = frontier_episodes.SALT,
) -> dict[str, Any] | None:
    """Enforce frozen_eval isolation both explicitly and mechanically via split-hash verification."""
    if chosen_on_frozen_eval:
        raise PermissionError("frozen_eval may only be used for final evaluation")
    has_records = any(x is not None for x in (train_records, val_records, used_problems))
    ds_p = Path(dataset_path) if dataset_path is not None else None
    if has_records or (ds_p is not None and ds_p.is_file()):
        proof = build_split_lineage_proof(
            ds_p if (ds_p is not None and ds_p.is_file()) else None,
            train_records=train_records,
            val_records=val_records,
            used_problems=used_problems,
            salt=salt,
        )
        if not proof["verified"]:
            raise PermissionError(f"frozen_eval_guard mechanical failure: {proof['reason']}")
        return proof
    return None
