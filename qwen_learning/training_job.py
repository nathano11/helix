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
SPLITS_USED = ("train", "val")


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


def frozen_eval_guard(dataset_path: str | Path, *, chosen_on_frozen_eval: bool) -> None:
    """A trainer calling this guard cannot silently select on frozen_eval."""
    if chosen_on_frozen_eval:
        raise PermissionError("frozen_eval may only be used for final evaluation")
