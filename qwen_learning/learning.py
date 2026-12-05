"""Verified task-strategy learning and conservative candidate promotion.

These are small dispatch-policy weights, not Qwen tensor edits. Only receipts
authenticated and rechecked by the local arm dispatcher enter the learner.
No prompts, generated chat messages, or training examples are persisted here.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import statistics
import tempfile
import threading
import time
from typing import Callable
import uuid

MAX_CONTEXTS = 256
MAX_OBSERVATIONS = 4096
MAX_STATE_BYTES = 2_000_000
HISTORY_LIMIT = 32
TIMING_WINDOW = 9
MIN_TIMING_BASELINE_MS = 0.01
TIMING_GAIN_MARGIN = 0.03
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _digest(value):
    return sha256(_canonical(value)).hexdigest()


def _finite(value, minimum=0.0, maximum=1e18):
    if type(value) not in (int, float) or not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError("expected bounded finite number")
    return float(value)


def _name(value):
    if type(value) is not str or not NAME.fullmatch(value):
        raise ValueError("expected short strategy/context identifier")
    return value


def _context(value):
    if isinstance(value, str):
        return _name(value)
    if type(value) is not dict or not 1 <= len(value) <= 16:
        raise ValueError("task context must be a short identifier or bounded descriptor")
    for key, item in value.items():
        _name(key)
        if type(item) is str:
            _name(item)
        elif type(item) in (int, float):
            _finite(item, -1e12, 1e12)
        elif type(item) is not bool:
            raise ValueError("task context contains unsupported feature")
    return "context:" + _digest(value)


def _atomic(path, payload):
    raw = _canonical(payload)
    if len(raw) > MAX_STATE_BYTES:
        raise ValueError("state byte limit exceeded")
    fd, temp = tempfile.mkstemp(prefix=".learning-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _seal(state):
    state = deepcopy(state)
    state.pop("sha256", None)
    state["sha256"] = _digest(state)
    return state


def _read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_STATE_BYTES + 1)
    if len(raw) > MAX_STATE_BYTES:
        raise ValueError("state byte limit exceeded")
    state = json.loads(raw)
    if type(state) is not dict:
        raise ValueError("invalid strategy state")
    expected = state.pop("sha256", None)
    if expected != _digest(state):
        raise ValueError("strategy state checksum mismatch")
    if state.get("schema_version") != 1 or type(state.get("revision")) is not int:
        raise ValueError("unsupported strategy state")
    if type(state.get("contexts")) is not dict or len(state["contexts"]) > MAX_CONTEXTS:
        raise ValueError("invalid contexts")
    if type(state.get("seen")) is not list or len(state["seen"]) > MAX_OBSERVATIONS:
        raise ValueError("invalid receipt history")
    state["sha256"] = expected
    return state


class StrategyLearner:
    """A local, versioned dispatch policy with an always-available baseline.

    `verifier` defaults to arms.verify_receipt. Supplying a different verifier
    establishes a trusted local extension boundary, not a model-facing API.
    `explore=True` selects experimental strategies only when the caller opts in.
    """

    def __init__(self, state_dir, verifier: Callable | None = None,
                 *, learning_rate=0.2, min_observations=3, lock_timeout=5.0):
        self.directory = Path(state_dir)
        self.path = self.directory / "strategy-state.json"
        self.history = self.directory / "strategy-versions"
        self.verifier = verifier
        self.learning_rate = _finite(learning_rate, 0.001, 0.25)
        if type(min_observations) is not int or not 3 <= min_observations <= 100:
            raise ValueError("min_observations must be an integer from 3 to 100")
        self.min_observations = min_observations
        self.lock_timeout = _finite(lock_timeout, 0.01, 10.0)
        self._cache_lock = threading.Lock()
        self._cached_token = None
        self._cached_policy = None
        self._lease_lock = threading.RLock()
        self._audit_leases = {}
        self._consolidation = None

    def _active_consolidation(self):
        active = self._consolidation
        return active if active is not None and active["owner"] == threading.get_ident() else None

    @contextmanager
    def _lock(self):
        if self._active_consolidation() is not None:
            yield
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / ".strategy.lock"
        token = str(uuid.uuid4())
        deadline = time.monotonic() + self.lock_timeout
        while True:
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except (FileExistsError, PermissionError):
                # Windows can report EACCES while another thread's deleted
                # lock still has an outstanding filesystem handle.
                if time.monotonic() >= deadline:
                    raise TimeoutError("strategy state is locked; no update was performed")
                time.sleep(0.01)
        try:
            with os.fdopen(fd, "w", encoding="ascii") as stream:
                stream.write(json.dumps({"pid": os.getpid(), "token": token}))
            yield
        finally:
            # Never remove a lock which has been replaced by another writer.
            if path.exists():
                owner = json.loads(path.read_text(encoding="ascii"))
                if owner.get("token") == token:
                    path.unlink()

    def _load(self):
        active = self._active_consolidation()
        if active is not None:
            return active["state"]
        if self.path.exists():
            return _read(self.path)
        return self._initial_policy()

    @staticmethod
    def _initial_policy():
        return _seal({"schema_version": 1, "revision": 0, "previous_good": None,
                      "weight_scope": "verified_task_dispatch_only", "contexts": {},
                      "seen": [], "last_change": {"kind": "initial"}})

    def _commit(self, state, prior, *, revision=None):
        active = self._active_consolidation()
        if active is not None:
            if active["updates"] >= 256:
                raise ValueError("consolidation exceeds 256 verified updates")
            staged = deepcopy(state)
            staged["revision"] = prior["revision"] + 1
            staged["previous_good"] = active["prior"]["revision"]
            active["state"] = _seal(staged)
            active["updates"] += 1
            return active["state"]
        self.history.mkdir(parents=True, exist_ok=True)
        previous_revision = prior["revision"]
        state["revision"] = previous_revision + 1 if revision is None else revision
        state["previous_good"] = previous_revision
        state = _seal(state)
        # Save the prior snapshot before replacing the current pointer. A crash
        # can leave an unused version, but cannot publish a half-written state.
        _atomic(self.history / f"{previous_revision:08d}.json", prior)
        _atomic(self.path, state)
        self._cache_policy(state)
        versions = sorted(self.history.glob("[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].json"))
        for path in versions[:-HISTORY_LIMIT]:
            path.unlink()
        return state

    def snapshot(self):
        with self._lock():
            state = self._load()
            self._cache_policy(state)
            return deepcopy(state)

    def _policy_token(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        # Atomic replacements normally change the file identity as well as its
        # timestamp. Including it detects equal-size, equal-mtime replacement.
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size

    def _cache_policy(self, state):
        """Called while holding the writer lock; cached objects stay private."""
        if self._active_consolidation() is not None:
            return
        token = self._policy_token()
        with self._cache_lock:
            self._cached_policy = state
            self._cached_token = token

    def _policy_for_choice(self, *, read_only=False):
        active = self._active_consolidation()
        if active is not None:
            return active["state"]
        # The common read-only path does one metadata read and no filesystem
        # writes. No public API returns this private snapshot for mutation.
        with self._cache_lock:
            if self._cached_policy is not None and self._policy_token() == self._cached_token:
                return self._cached_policy
        if read_only:
            # Holdout reads never create a directory or lock file. Atomic
            # replacement plus stable metadata binds the checked snapshot.
            for _ in range(3):
                before = self._policy_token()
                state = self._initial_policy() if before is None else _read(self.path)
                after = self._policy_token()
                if before == after:
                    with self._cache_lock:
                        self._cached_policy, self._cached_token = state, after
                    return state
            raise RuntimeError("strategy policy changed repeatedly during read-only selection")
        # Never wait for the writer lock while holding _cache_lock: writers
        # publish their completed snapshot under the reverse lock order.
        with self._lock():
            state = self._load()
            self._cache_policy(state)
            return state

    def _schedule_load(self):
        active = self._active_consolidation()
        if active is not None and active["schedule"] is not None:
            return deepcopy(active["schedule"])
        path = self.directory / "strategy-schedule.json"
        if not path.exists():
            return {"schema_version": 2, "contexts": {}}
        with path.open("rb") as stream:
            raw = stream.read(MAX_STATE_BYTES + 1)
        if len(raw) > MAX_STATE_BYTES:
            raise ValueError("schedule byte limit exceeded")
        state = json.loads(raw)
        if type(state) is not dict or state.pop("sha256", None) != _digest(state):
            raise ValueError("schedule checksum mismatch")
        if set(state) != {"schema_version", "contexts"} or state["schema_version"] not in (1, 2):
            raise ValueError("invalid schedule state")
        if type(state["contexts"]) is not dict or len(state["contexts"]) > MAX_CONTEXTS:
            raise ValueError("invalid schedule contexts")
        for context, record in state["contexts"].items():
            _name(context)
            counter = "requests" if state["schema_version"] == 1 else "reserved_requests"
            if type(record) is not dict or set(record) != {counter, "challenger_attempts"}:
                raise ValueError("invalid schedule record")
            if type(record[counter]) is not int or record[counter] < 0:
                raise ValueError("invalid request counter")
            if type(record["challenger_attempts"]) is not dict or len(record["challenger_attempts"]) > 64:
                raise ValueError("invalid challenger counters")
            for name, count in record["challenger_attempts"].items():
                _name(name)
                if type(count) is not int or count < 0:
                    raise ValueError("invalid challenger attempt count")
            if counter == "requests":
                record["reserved_requests"] = record.pop("requests")
        state["schema_version"] = 2
        return state

    def _save_schedule(self, schedule):
        active = self._active_consolidation()
        if active is not None:
            active["schedule"] = deepcopy(schedule)
        else:
            _atomic(self.directory / "strategy-schedule.json", _seal(schedule))

    @contextmanager
    def consolidation(self):
        """Stage one bounded caller-owned block and publish its policy once.

        The owning thread may choose using its verified pending observations;
        other readers see the last committed policy. Exceptions discard pending
        weights. Schedule reservations and policy are separate atomic files,
        so a flush failure is reported as uncertain, never silently rolled back.
        """
        if self._active_consolidation() is not None:
            raise RuntimeError("nested learner consolidation is unsupported")
        with self._lease_lock:
            with self._lock():
                prior = self._load()
                active = {"owner": threading.get_ident(), "prior": prior,
                          "state": deepcopy(prior), "schedule": None, "updates": 0}
                report = {"status": "pending", "updates": 0, "flush_ms": 0.0,
                          "revision": prior["revision"]}
                self._consolidation = active
                try:
                    yield report
                except BaseException:
                    self._consolidation = None
                    self._audit_leases.clear()
                    report.update(status="discarded", updates=active["updates"])
                    raise
                else:
                    self._consolidation = None
                    flush_started = time.perf_counter()
                    try:
                        if active["schedule"] is not None:
                            self._save_schedule(active["schedule"])
                        if active["updates"]:
                            self._commit(active["state"], prior, revision=active["state"]["revision"])
                        report.update(status="committed", updates=active["updates"],
                                      revision=active["state"]["revision"])
                    except BaseException:
                        self._audit_leases.clear()
                        report.update(status="uncertain", updates=active["updates"])
                        raise
                    finally:
                        report["flush_ms"] = (time.perf_counter()-flush_started)*1000
                finally:
                    self._consolidation = None

    @staticmethod
    def _schedule_context(schedule, context):
        if context not in schedule["contexts"] and len(schedule["contexts"]) >= MAX_CONTEXTS:
            raise ValueError("schedule context capacity reached")
        return schedule["contexts"].setdefault(context, {"reserved_requests": 0, "challenger_attempts": {}})

    def schedule_task(self, task_context, *, interval=16):
        """Consume an audit slot, reserving one block of slots per interval.

        The first request on every instance/restart audits immediately. Up to
        interval-1 following requests use the in-memory lease without writes.
        Persisted counters count reserved slots, not attempts or completions;
        a restart may leave unused gaps. Weight rollback leaves them intact.
        """
        context = _context(task_context)
        if type(interval) is not int or not 1 <= interval <= 1024:
            raise ValueError("audit interval must be an integer in [1, 1024]")
        with self._lease_lock:
            lease = self._audit_leases.get(context)
            reserve = lease is None or lease["interval"] != interval or lease["next"] > lease["end"]
            if reserve:
                with self._lock():
                    schedule = self._schedule_load()
                    record = self._schedule_context(schedule, context)
                    start = record["reserved_requests"] + 1
                    record["reserved_requests"] += interval
                    self._save_schedule(schedule)
                    lease = {"next": start, "end": record["reserved_requests"], "interval": interval}
                    self._audit_leases[context] = lease
            count = lease["next"]
            lease["next"] += 1
            return {"request_count": count, "audit_due": reserve,
                    "interval": interval, "weight_update": False,
                    "counter_scope": "reserved_request_slot", "reserved_through": lease["end"]}

    @staticmethod
    def _strategy_names(strategies, baseline):
        if type(strategies) not in (list, tuple) or not 1 <= len(strategies) <= 64:
            raise ValueError("provide one to 64 installed strategy names")
        names = list(dict.fromkeys(_name(x) for x in strategies))
        baseline = _name(baseline)
        if baseline not in names:
            raise ValueError("deterministic baseline must be in installed strategies")
        return names, baseline

    def suggest_challenger(self, task_context, strategies, *, baseline="baseline", exclude=()):
        """Reserve one least-tried nonbaseline strategy for a bounded scout.

        Attempts are counted even if dispatch later fails, so a failing arm
        cannot starve other challengers. The caller still decides when to run.
        """
        context = _context(task_context)
        names, baseline = self._strategy_names(strategies, baseline)
        if type(exclude) not in (list, tuple, set) or len(exclude) > 64:
            raise ValueError("exclude must contain at most 64 strategy names")
        excluded = {_name(x) for x in exclude} | {baseline}
        candidates = [name for name in names if name not in excluded]
        if not candidates:
            return {"strategy": None, "reason": "no_unselected_challenger"}
        with self._lock():
            state = self._load()
            stats = state["contexts"].get(context, {})
            schedule = self._schedule_load()
            record = self._schedule_context(schedule, context)
            attempts = record["challenger_attempts"]
            name = min(candidates, key=lambda x: (attempts.get(x, 0),
                       stats.get(x, {}).get("observations", 0), names.index(x)))
            if name not in attempts and len(attempts) >= 64:
                raise ValueError("challenger counter capacity reached")
            attempts[name] = attempts.get(name, 0) + 1
            self._save_schedule(schedule)
            return {"strategy": name, "attempt": attempts[name],
                    "reason": "least_attempted_installed_challenger", "weight_update": False}

    def _eligible(self, record):
        if record.get("observations", 0) < self.min_observations or record.get("utility", 0) <= 0:
            return False
        if record.get("metric") == "independently_verified_evaluation_work":
            return True
        if record.get("metric") != "repeated_verified_elapsed_ms":
            # Old unchecked-count policy records must gather fresh evidence.
            return False
        ratios = record.get("recent_timing_ratios", [])
        return (len(ratios) >= self.min_observations and
                statistics.median(ratios) <= 1.0 - TIMING_GAIN_MARGIN and
                sum(r < 1.0 for r in ratios) > len(ratios) / 2)

    def choose(self, task_context, strategies, *, baseline="baseline", explore=False, read_only=False):
        context = _context(task_context)
        names, baseline = self._strategy_names(strategies, baseline)
        if type(explore) is not bool or type(read_only) is not bool:
            raise ValueError("explore and read_only must be boolean")
        state = self._policy_for_choice(read_only=read_only)
        stats = state["contexts"].get(context, {})
        if explore:
            strategy = min(names, key=lambda x: (stats.get(x, {}).get("observations", 0), names.index(x)))
            mode = "explicit_experiment"
        else:
            eligible = [name for name in names if name != baseline and self._eligible(stats.get(name, {}))]
            def rank(name):
                record = stats[name]
                utility = (1 - statistics.median(record["recent_timing_ratios"]) if
                           record["metric"] == "repeated_verified_elapsed_ms" else record["utility"])
                return utility, -names.index(name)
            strategy = max(eligible, key=rank) if eligible else baseline
            mode = "learned" if eligible else "baseline"
        return {"strategy": strategy, "baseline": baseline, "mode": mode,
                "revision": state["revision"], "weight_scope": "verified_task_dispatch_only",
                "weights": {name: stats.get(name, {}).get("weight", 1.0) for name in names},
                "observations": {name: stats.get(name, {}).get("observations", 0) for name in names},
                "utilities": {name: stats.get(name, {}).get("utility", 0.0) for name in names},
                "metrics": {name: stats.get(name, {}).get("metric") for name in names}}

    def observe(self, task_context, receipt, strategy=None):
        context = _context(task_context)
        if type(receipt) is not dict or receipt.get("schema_version") != 1 or receipt.get("status") != "verified":
            return {"updated": False, "reason": "receipt_not_verified"}
        verification = receipt.get("verification", {})
        if type(verification) is not dict or verification.get("passed") is not True or verification.get("independent") is not True:
            return {"updated": False, "reason": "independent_verification_required"}
        verifier = self.verifier
        if verifier is None:
            from .arms import verify_receipt
            verifier = verify_receipt
        try:
            valid = verifier(deepcopy(receipt)) is True
        except (ValueError, TypeError, KeyError, OverflowError):
            valid = False
        if not valid:
            return {"updated": False, "reason": "receipt_authentication_or_recheck_failed"}
        arm = receipt.get("arm", {})
        name = _name(arm.get("strategy"))
        if strategy is not None and strategy != name:
            return {"updated": False, "reason": "strategy_identity_mismatch"}
        if type(task_context) is dict and "kind" in task_context and task_context["kind"] != receipt.get("kind"):
            return {"updated": False, "reason": "task_kind_mismatch"}
        job_id = receipt.get("job_id")
        if type(job_id) is not str or not re.fullmatch("[0-9a-f]{64}", job_id):
            return {"updated": False, "reason": "bound_job_identity_required"}
        cost = receipt.get("cost", {})
        baseline = receipt.get("baseline", {})
        if type(baseline) is not dict or baseline.get("status") != "verified":
            return {"updated": False, "reason": "verified_baseline_required"}
        base_cost = baseline.get("cost", {})
        try:
            work = _finite(cost["verified_evaluations"])
            reference = _finite(base_cost["verified_evaluations"])
            elapsed = _finite(cost["verified_elapsed_ms"])
            reference_elapsed = _finite(base_cost["verified_elapsed_ms"])
            work_unit = _name(cost["work_unit"])
            baseline_unit = _name(base_cost["work_unit"])
            verified_unit = _name(cost["verified_work_unit"])
            baseline_verified_unit = _name(base_cost["verified_work_unit"])
        except (KeyError, TypeError, ValueError):
            return {"updated": False, "reason": "comparable_verified_cost_required"}
        # Every factor arm competes on the same measured wall-time metric.
        # A division test, Fermat step and rho multiplication are not equal work.
        count_comparable = (receipt.get("kind") == "bounded_integer_minimization" and
                            work_unit == baseline_unit and verified_unit == baseline_verified_unit)
        metric = "independently_verified_evaluation_work" if count_comparable else "repeated_verified_elapsed_ms"
        timing_informative = reference_elapsed >= MIN_TIMING_BASELINE_MS and elapsed > 0
        timing_ratio = elapsed / reference_elapsed if timing_informative else None
        utility = ((reference - work) / max(reference, 1.0) if count_comparable else
                   1.0 - timing_ratio if timing_ratio is not None else 0.0)
        utility = max(-1.0, min(1.0, utility))
        identity = _digest({"job": job_id, "strategy": name, "arm_version": arm.get("version"),
                            "metric_policy": 2, "metric": metric,
                            "work_unit": work_unit, "verified_work_unit": verified_unit})
        with self._lock():
            prior = self._load()
            if identity in prior["seen"]:
                return {"updated": False, "reason": "duplicate_job_strategy", "revision": prior["revision"]}
            if len(prior["seen"]) >= MAX_OBSERVATIONS:
                return {"updated": False, "reason": "observation_capacity_reached", "revision": prior["revision"]}
            state = deepcopy(prior)
            if context not in state["contexts"] and len(state["contexts"]) >= MAX_CONTEXTS:
                return {"updated": False, "reason": "context_capacity_reached"}
            stats = state["contexts"].setdefault(context, {})
            if name not in stats and len(stats) >= 8:
                return {"updated": False, "reason": "strategy_capacity_reached"}
            old = stats.get(name, {})
            # Changing measurement semantics invalidates earlier admission;
            # retain the old policy in version history, then gather fresh data.
            if (old.get("metric") != metric or old.get("verified_work_unit") != verified_unit or
                    old.get("arm_version") != arm.get("version")):
                old = {"observations": 0, "utility": 0.0, "weight": 1.0,
                       "verified_evaluations": 0.0, "baseline_evaluations": 0.0,
                       "verified_elapsed_ms": 0.0, "baseline_elapsed_ms": 0.0,
                       "metric": metric, "work_unit": work_unit, "verified_work_unit": verified_unit,
                       "arm_version": arm.get("version"), "recent_timing_ratios": []}
            record = deepcopy(old)
            record["observations"] += 1
            record["utility"] = max(-1.0, min(1.0, old["utility"] + self.learning_rate * (utility - old["utility"])))
            record["weight"] = math.exp(2.0 * record["utility"])
            record["verified_evaluations"] += work
            record["baseline_evaluations"] += reference
            record["verified_elapsed_ms"] += elapsed
            record["baseline_elapsed_ms"] += reference_elapsed
            if timing_ratio is not None:
                record["recent_timing_ratios"] = (record["recent_timing_ratios"] + [timing_ratio])[-TIMING_WINDOW:]
            stats[name] = record
            state["seen"].append(identity)
            state["last_change"] = {"kind": "verified_observation", "receipt_id": identity,
                                    "context": context, "strategy": name, "utility": utility, "metric": metric}
            state = self._commit(state, prior)
            return {"updated": True, "revision": state["revision"], "strategy": name,
                    "observations": record["observations"], "weight": record["weight"],
                    "utility": record["utility"], "metric": metric,
                    "timing_observations": len(record["recent_timing_ratios"]),
                    "timing_baseline_floor_ms": MIN_TIMING_BASELINE_MS,
                    "eligible": self._eligible(record),
                    "native_model_weights_changed": False}

    def rollback(self):
        if self._active_consolidation() is not None:
            raise RuntimeError("rollback cannot run inside a pending consolidation")
        with self._lock():
            prior = self._load()
            target = prior["previous_good"]
            if target is None:
                return {"rolled_back": False, "reason": "no_previous_version"}
            state = _read(self.history / f"{target:08d}.json")
            # Keep the anti-replay history monotonic when reverting weights.
            state["seen"] = prior["seen"]
            state["last_change"] = {"kind": "rollback", "restored_revision": target}
            state = self._commit(state, prior)
            return {"rolled_back": True, "restored_revision": target, "revision": state["revision"]}


class PromotionGate:
    """Evaluate a fixed paired replay; this does not deploy an adapter.

    Rows are {id, passed, quality, costs}. `costs` contains at least three
    independently measured end-to-end costs in the same declared unit.
    Frozen IDs must be held out from training by the caller. The gate checks
    the supplied manifests; it cannot establish dataset provenance itself.
    """

    def __init__(self, *, min_speedup=0.03, max_cost_regression=0.10):
        self.min_speedup = _finite(min_speedup, 0.001, 0.5)
        self.max_cost_regression = _finite(max_cost_regression, 0.0, 0.25)

    @staticmethod
    def _rows(rows):
        if type(rows) is not list or not 1 <= len(rows) <= 1024:
            raise ValueError("paired replay requires 1..1024 rows")
        result = {}
        for row in rows:
            if type(row) is not dict or set(row) != {"id", "passed", "quality", "costs"}:
                raise ValueError("invalid evaluation row")
            key = _name(row["id"])
            if key in result or type(row["passed"]) is not bool:
                raise ValueError("duplicate case or invalid pass flag")
            quality = _finite(row["quality"], 0.0, 1.0)
            costs = row["costs"]
            if type(costs) is not list or not 3 <= len(costs) <= 100:
                raise ValueError("each case needs 3..100 repeated costs")
            values = [_finite(x, 1e-12) for x in costs]
            result[key] = {"passed": row["passed"], "quality": quality, "costs": values}
        return result

    def evaluate(self, baseline_rows, candidate_rows, *, protected_ids, frozen_ids,
                 training_ids=(), cost_unit="wall_ms", candidate_version="candidate",
                 baseline_version="baseline"):
        baseline = self._rows(baseline_rows)
        candidate = self._rows(candidate_rows)
        _name(cost_unit)
        _name(candidate_version)
        _name(baseline_version)
        protected = set(_name(x) for x in protected_ids)
        frozen = set(_name(x) for x in frozen_ids)
        training = set(_name(x) for x in training_ids)
        if not protected or not frozen:
            raise ValueError("nonempty protected and frozen manifests are required")
        if set(baseline) != set(candidate):
            raise ValueError("baseline and candidate case IDs differ")
        if not protected | frozen <= set(baseline):
            raise ValueError("manifest IDs missing from replay")
        if frozen & training:
            raise ValueError("frozen holdout overlaps training")
        if any(len(baseline[k]["costs"]) != len(candidate[k]["costs"]) for k in baseline):
            raise ValueError("matched cases need equal repeat counts")
        regressions = [k for k in baseline if baseline[k]["passed"] and not candidate[k]["passed"]]
        quality_regressions = [k for k in baseline if candidate[k]["quality"] < baseline[k]["quality"]]
        improvements = [k for k in baseline if candidate[k]["quality"] > baseline[k]["quality"] or
                        candidate[k]["passed"] and not baseline[k]["passed"]]
        comparable = [k for k in baseline if baseline[k]["passed"] and candidate[k]["passed"]]
        ratios = {k: statistics.median(candidate[k]["costs"]) / statistics.median(baseline[k]["costs"])
                  for k in comparable}
        median_ratio = statistics.median(ratios.values()) if ratios else None
        # Repeated wins must hold for a majority of the paired measurements on
        # every frozen comparable case, not only in the aggregate median.
        frozen_comparable = frozen & set(comparable)
        repeated_wins = {k: sum(c < b for b, c in zip(baseline[k]["costs"], candidate[k]["costs"]))
                         for k in frozen_comparable}
        reliable_speedup = bool(frozen_comparable) and all(
            wins > len(baseline[k]["costs"]) / 2 for k, wins in repeated_wins.items())
        cost_regressions = [k for k, ratio in ratios.items() if ratio > 1 + self.max_cost_regression]
        reasons = []
        if regressions:
            reasons.append("previous_pass_regression")
        if quality_regressions:
            reasons.append("quality_regression")
        if cost_regressions:
            reasons.append("per_case_cost_regression")
        faster = median_ratio is not None and median_ratio <= 1 - self.min_speedup and reliable_speedup
        if not improvements and not faster:
            reasons.append("no_repeatable_quality_or_cost_gain")
        return {"promote": not reasons, "reasons": reasons, "action": "evaluation_only",
                "candidate_version": candidate_version, "baseline_version": baseline_version,
                "cost_unit": cost_unit, "median_cost_ratio": median_ratio,
                "repeatable_cost_gain": faster, "quality_improvements": improvements,
                "pass_regressions": regressions, "protected_regressions": sorted(set(regressions) & protected),
                "quality_regressions": quality_regressions, "cost_regressions": cost_regressions,
                "frozen_ids": sorted(frozen), "protected_ids": sorted(protected),
                "training_manifest_sha256": _digest(sorted(training)),
                "replay_sha256": _digest({"baseline": baseline_rows, "candidate": candidate_rows}),
                "limitation": "Caller supplies measured costs and dataset provenance; no deployment performed."}
