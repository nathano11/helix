"""Bounded measurement and deployment of batch consolidation settings.

Only a batch-size integer can be promoted. Every trial runs the unchanged
workflow in a fresh Python process and private state. Calibration chooses one
candidate; three disjoint validation pairs can admit it, never retune it.
Validation learning states are discarded and no model weights are promoted.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

DEFAULT_SIZE = 8
SIZES = (1, 4, 8, 16, 32)
MAX_INPUTS = 128
MAX_EXECUTIONS = 2048
MAX_RELATIVE_SPREAD = .25
ROOT = Path(__file__).resolve().parent.parent


def _bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _hash(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _sources():
    paths = sorted(path for path in Path(__file__).parent.rglob("*")
                   if path.is_file() and path.suffix in {".py", ".json", ".html"})
    paths.append(ROOT / "pyproject.toml")
    result = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    result["python_runtime"] = _hash({"version": sys.version, "platform": sys.platform})
    return result


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".bottleneck-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_bytes(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _seal(value):
    value = deepcopy(value)
    value.pop("sha256", None)
    value["sha256"] = _hash(value)
    return value


def _groups(jobs):
    from .arms import validate_job
    from .workflow import task_context
    if type(jobs) not in (list, tuple) or not 1 <= len(jobs) <= MAX_INPUTS:
        raise ValueError("Provide one through 128 typed jobs")
    groups = defaultdict(list)
    for job in jobs:
        normalized = validate_job(deepcopy(job))
        groups[task_context(normalized)].append(normalized)
    return dict(sorted(groups.items()))


def _scope(jobs):
    from .workflow import task_context
    return {"phase": "learn", "context": task_context(jobs[0]), "jobs": len(jobs),
            "budget_sequence": [_bytes(job["budget"]).decode() for job in jobs],
            "explore": False, "strategy": None, "persist": True}


def _task_ids(groups):
    # A different deadline does not make the same mathematical task fresh.
    return [_hash({key: job.get(key) for key in ("kind", "problem", "domain", "verify")})
            for jobs in groups.values() for job in jobs]


def _partition(count, size):
    return [min(size, count-offset) for offset in range(0, count, size)]


def _fingerprint(workflow, rows):
    state = workflow.learner.snapshot()
    keys = ("observations", "utility", "weight", "verified_evaluations", "baseline_evaluations", "metric", "arm_version")
    policy = {context: {name: {key: record.get(key) for key in keys} for name, record in records.items()}
              for context, records in state["contexts"].items()}
    memory = workflow.memory.stats()
    return {"trace": [{"job": row["receipt"]["job"], "candidate": row["receipt"]["candidate"],
                       "strategy": row["receipt"]["arm"]["strategy"],
                       "selection_mode": row["selection"]["mode"],
                       "shadow_strategy": (row["shadow_evaluation"]["receipt"]["arm"]["strategy"]
                                           if row.get("shadow_evaluation") else None)} for row in rows],
            "policy": policy, "seen": state["seen"],
            "memory": {key: memory[key] for key in ("rows", "verified_skills", "evidence_events", "current_epoch")}}


def _worker(request_path, output_path):
    from .arms import verify_receipt
    from .workflow import Workflow
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    work = Workflow(request["state_dir"])
    tuner = BottleneckTuner(Path(request["state_dir"]) / "controller")
    if request["size"] != DEFAULT_SIZE:
        # A private candidate plan exercises the actual deployed control path,
        # including scope and source checks. Its construction is charged too.
        _write(tuner.path, _seal({"revision": 1, "admitted": True, "batch_size": request["size"],
                                 "sources": _sources(), "scopes": [_scope(request["jobs"])]}))
    result = tuner.run_batch(work, request["jobs"], phase="learn")
    passed = (result["status"] == "completed" and len(result["results"]) == len(request["jobs"])
              and all(block["status"] == "committed" for block in result["blocks"]))
    for job, row in zip(request["jobs"], result["results"]):
        passed = passed and all(update.get("stored") is not False for update in row.get("memory_updates", []))
        receipts = [row["receipt"]]
        if row.get("shadow_evaluation"):
            receipts.append(row["shadow_evaluation"]["receipt"])
        passed = passed and all(receipt.get("job") == job and verify_receipt(receipt, timeout_ms=job["budget"]["timeout_ms"])
                                for receipt in receipts)
    _write(Path(output_path), {"passed": bool(passed), "fingerprint": _fingerprint(work, result["results"]),
                              "result": result})


class BottleneckTuner:
    def __init__(self, state_dir):
        self.directory = Path(state_dir)
        self.path = self.directory / "batch-plan.json"

    def snapshot(self):
        fallback = {"revision": 0, "batch_size": DEFAULT_SIZE, "admitted": False,
                    "reason": "no_admitted_plan", "scopes": []}
        try:
            if not self.path.exists():
                return fallback
            if self.path.stat().st_size > 1_000_000:
                raise ValueError("oversize plan")
            value = json.loads(self.path.read_text(encoding="utf-8"))
            checksum = value.pop("sha256")
            if checksum != _hash(value) or value["batch_size"] not in SIZES or type(value["batch_size"]) is not int:
                raise ValueError("invalid plan")
            if (type(value.get("revision")) is not int or not 0 <= value["revision"] <= 2**31-1
                    or type(value.get("admitted")) is not bool or type(value.get("scopes")) is not list):
                raise ValueError("invalid plan metadata")
            if value["sources"] != _sources():
                return dict(fallback, reason="source_changed")
            return dict(value, sha256=checksum)
        except (OSError, KeyError, TypeError, ValueError):
            return dict(fallback, reason="unreadable_or_invalid_plan")

    def _measure(self, jobs, size, deadline, sources, attempt):
        if time.perf_counter() >= deadline or sources != _sources():
            raise TimeoutError("tuning deadline exceeded or sources changed")
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="trial-", dir=attempt) as temporary:
            folder = Path(temporary)
            request = folder / "request.json"
            output = folder / "result.json"
            _write(request, {"jobs": jobs, "size": size, "state_dir": str(folder / "state")})
            remaining = deadline-time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("tuning deadline exceeded")
            completed = subprocess.run([sys.executable, "-B", "-m", "qwen_learning.bottleneck_learning",
                                        "_worker", str(request), str(output)], cwd=ROOT,
                                       capture_output=True, text=True, timeout=remaining)
            if completed.returncode:
                raise RuntimeError("isolated tuning worker failed: " + completed.stderr[-1000:])
            result = json.loads(output.read_text(encoding="utf-8"))
            # The complete child process includes imports, checks, store flushes,
            # receipt serialization and exit. Cleanup of disposable state is also
            # charged here, identically for both comparison arms.
        result["wall_ms"] = (time.perf_counter()-started)*1000
        if time.perf_counter() >= deadline or sources != _sources():
            raise TimeoutError("tuning deadline exceeded or sources changed")
        return result

    def tune(self, training_jobs, validation_jobs, *, candidate_sizes=SIZES, timeout_ms=120000):
        started = time.perf_counter()
        if type(timeout_ms) is not int or not 1 <= timeout_ms <= 300000:
            raise ValueError("timeout_ms must be an integer from 1 through 300000")
        if (type(candidate_sizes) not in (tuple, list) or not candidate_sizes or len(candidate_sizes) > len(SIZES)
                or any(type(size) is not int or size not in SIZES for size in candidate_sizes)
                or len(set(candidate_sizes)) != len(candidate_sizes)):
            raise ValueError("Candidate sizes must be a unique subset of 1,4,8,16,32")
        train, validation = _groups(training_jobs), _groups(validation_jobs)
        train_ids, validation_ids = _task_ids(train), _task_ids(validation)
        if len(train_ids)+len(validation_ids) > MAX_INPUTS:
            raise ValueError("Tuning accepts at most 128 total input jobs")
        if len(set(train_ids+validation_ids)) != len(train_ids)+len(validation_ids):
            raise ValueError("Calibration and validation need distinct, nonrepeated mathematical tasks")
        if set(train) != set(validation) or any(_scope(train[key]) != _scope(validation[key]) for key in train):
            raise ValueError("Calibration and validation must match context, job count and budget scopes")
        sizes = [DEFAULT_SIZE] + [size for size in candidate_sizes if size != DEFAULT_SIZE and
                  any(_partition(len(jobs), size) != _partition(len(jobs), DEFAULT_SIZE) for jobs in train.values())]
        executions = len(train_ids)*len(sizes) + 6*len(validation_ids)
        if executions > MAX_EXECUTIONS:
            raise ValueError("Tuning exceeds the 2048 bounded job-execution limit")
        sources = _sources()
        self.directory.mkdir(parents=True, exist_ok=True)
        attempt = self.directory / "attempts" / uuid.uuid4().hex
        attempt.mkdir(parents=True)
        report = {"schema_version": 1, "status": "rejected", "admitted": False,
                  "baseline_size": DEFAULT_SIZE, "selected_size": DEFAULT_SIZE,
                  "candidate_sizes": sizes, "sources": sources, "scopes": [_scope(rows) for rows in train.values()],
                  "training_ids": train_ids, "validation_ids": validation_ids,
                  "calibration": [], "validation": [], "maximum_job_executions": executions,
                  "validation_state_promoted": False, "native_model_weights_changed": False,
                  "training_state_scope": "fresh empty workflow state; benefit on an already trained live workflow remains unproven",
                  "limitation": "Batch-size timing admission for declared finite workload scopes; future workloads may differ. Tuning costs require amortization."}
        deadline = started + timeout_ms/1000
        try:
            measurements = {}
            for index, (context, jobs) in enumerate(train.items()):
                order = sizes[index % len(sizes):] + sizes[:index % len(sizes)]
                measurements[context] = {}
                for size in order:
                    result = self._measure(jobs, size, deadline, sources, attempt)
                    measurements[context][size] = result
                    report["calibration"].append({"context": context, "size": size, **result})
            eligible = [size for size in sizes if size != DEFAULT_SIZE and all(
                rows[size]["passed"] and rows[DEFAULT_SIZE]["passed"] and
                rows[size]["fingerprint"] == rows[DEFAULT_SIZE]["fingerprint"] for rows in measurements.values())]
            if not eligible:
                report["reason"] = "no_distinct_equivalent_candidate"
            else:
                selected = min(eligible, key=lambda size: (sum(rows[size]["wall_ms"] for rows in measurements.values()), size))
                report["selected_size"] = selected
                report["locked_candidate_sha256"] = _hash({"size": selected, "sources": sources, "scopes": report["scopes"]})
                gains, savings = [], []
                for repeat in range(3):
                    total_reference = total_candidate = 0.0
                    for context, jobs in validation.items():
                        order = (DEFAULT_SIZE, selected) if repeat % 2 == 0 else (selected, DEFAULT_SIZE)
                        pair = {size: self._measure(jobs, size, deadline, sources, attempt) for size in order}
                        baseline, candidate = pair[DEFAULT_SIZE], pair[selected]
                        equivalent = (baseline["passed"] and candidate["passed"] and
                                      baseline["fingerprint"] == candidate["fingerprint"])
                        ratio = candidate["wall_ms"]/baseline["wall_ms"]
                        report["validation"].append({"repeat": repeat, "context": context, "equivalent": equivalent,
                                                     "ratio": ratio, "baseline": baseline, "candidate": candidate})
                        total_reference += baseline["wall_ms"]
                        total_candidate += candidate["wall_ms"]
                    gains.append(total_candidate/total_reference)
                    savings.append((total_reference-total_candidate)/len(validation_ids))
                report["validation_ratios"] = gains
                report["median_ratio"] = statistics.median(gains)
                report["saved_ms_per_job"] = statistics.median(savings)
                stability = {}
                for context in validation:
                    rows = [row for row in report["validation"] if row["context"] == context]
                    series = {"baseline_ms": [row["baseline"]["wall_ms"] for row in rows],
                              "candidate_ms": [row["candidate"]["wall_ms"] for row in rows],
                              "paired_ratio": [row["ratio"] for row in rows]}
                    stability[context] = {name: (max(values)-min(values))/statistics.median(values)
                                          for name, values in series.items()}
                report["relative_spreads"] = stability
                report["maximum_relative_spread"] = MAX_RELATIVE_SPREAD
                report["admitted"] = bool(sources == _sources() and report["median_ratio"] <= .9
                    and all(row["equivalent"] and row["ratio"] <= 1.05 for row in report["validation"])
                    and all(ratio <= 1.05 for ratio in gains)
                    and all(spread <= MAX_RELATIVE_SPREAD for series in stability.values() for spread in series.values()))
                report["reason"] = "heldout_timing_gate_passed" if report["admitted"] else "heldout_timing_or_equivalence_gate_failed"
            report["status"] = "completed"
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as exc:
            report.update(status="failed", admitted=False, reason=str(exc), error_type=type(exc).__name__)
        report["tuning_elapsed_ms"] = (time.perf_counter()-started)*1000
        saved = report.get("saved_ms_per_job", 0)
        report["break_even_jobs_before_publication"] = math.ceil(report["tuning_elapsed_ms"]/saved) if saved > 0 else None
        report["persisted_cost_scope"] = "tuning_elapsed_ms and break-even lower bound precede report/plan publication; returned total and break-even include those final flushes"
        report["report_path"] = str(attempt / "report.json")
        _write(Path(report["report_path"]), report)
        if report["admitted"]:
            previous = self.snapshot()
            revision = previous["revision"]+1
            plan = _seal({"revision": revision, "admitted": True, "batch_size": report["selected_size"],
                          "sources": sources, "scopes": report["scopes"], "previous": previous,
                          "training_state_scope": report["training_state_scope"],
                          "evidence_path": report["report_path"], "evidence_sha256": _hash(report),
                          "tuning_ms_before_publication": report["tuning_elapsed_ms"],
                          "break_even_jobs_lower_bound": report["break_even_jobs_before_publication"]})
            # Keep only one rollback predecessor, not a recursively growing tree.
            plan["previous"].pop("previous", None)
            plan = _seal(plan)
            _write(self.path, plan)
        report["total_elapsed_ms"] = (time.perf_counter()-started)*1000
        report["break_even_jobs"] = math.ceil(report["total_elapsed_ms"]/saved) if saved > 0 else None
        report["publication_deadline_overrun"] = time.perf_counter() >= deadline
        report["cost_scope"] = "all trial processes, imports, checks, disposable state cleanup and report/plan flushes"
        return report

    def run_batch(self, workflow, jobs, *, phase="learn"):
        started = time.perf_counter()
        groups = _groups(jobs)
        plan = self.snapshot()
        scopes = [_scope(rows) for rows in groups.values()]
        matched = bool(phase == "learn" and len(groups) == 1 and plan.get("admitted")
                       and scopes[0] in plan.get("scopes", []))
        size = plan["batch_size"] if matched else DEFAULT_SIZE
        result = workflow.run_batch(jobs, phase=phase, batch_size=size)
        result["bottleneck_plan"] = {"batch_size": size, "admitted_plan_used": matched,
                                     "revision": plan["revision"], "retuned": False,
                                     "evidence_state_scope": "fresh-state validation only; existing live state can change timing",
                                     "reason": "matched_learn_scope" if matched else "baseline_for_unvalidated_scope"}
        result["cost"]["workflow_elapsed_ms"] = result["cost"]["total_elapsed_ms"]
        result["cost"]["total_elapsed_ms"] = (time.perf_counter()-started)*1000
        result["cost"]["scope"] = "complete tuned batch including normalization, plan load/source validation and every synchronous workflow flush"
        return result

    def rollback(self):
        state = self.snapshot()
        previous = deepcopy(state.get("previous"))
        if not previous:
            return {"rolled_back": False, "reason": "no_previous_plan"}
        previous.update(revision=state["revision"]+1, sources=_sources())
        previous.pop("previous", None)
        _write(self.path, _seal(previous))
        return {"rolled_back": True, "revision": previous["revision"], "batch_size": previous["batch_size"]}


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "_worker":
        raise SystemExit("Internal isolated worker: use BottleneckTuner from the harness")
    _worker(sys.argv[2], sys.argv[3])
