"""Bounded online integer weights for selecting exact residue search plans.

These Q14 policy weights are not Qwen tensors. Updates require a current-process
authenticated, independently checked residue experiment with matched plain
baseline timing. Frozen inputs can be reserved before training; their receipts
cannot update the policy. Selection never changes a running task's budget.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
import uuid

SCALE = 16384
MAX_OBSERVATIONS = 4096
MAX_INPUTS = 4096
MAX_BYTES = 2_000_000
MIN_OBSERVATIONS = 3
MIN_TIMING_MS = 0.02
MIN_GAIN_Q14 = 492  # Slightly more than 3 percent after integer rounding.
HISTORY_LIMIT = 32
FEATURE_KEYS = ("bias",) + tuple("bits:" + str(i) for i in range(8)) + tuple("mod8:" + str(i) for i in range(8)) + tuple("mod3:" + str(i) for i in range(3))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _input(n):
    if type(n) is not int or n < 2:
        raise ValueError("Policy input must be an integer >= 2")
    return n


def features(n):
    n = _input(n)
    return ("bias", "bits:" + str((n.bit_length() - 1) // 4), "mod8:" + str(n % 8), "mod3:" + str(n % 3))


def _input_id(n):
    return _digest({"n": _input(n)})


def _packed(weights):
    return struct.pack("<" + "h" * len(FEATURE_KEYS), *(weights.get(key, 0) for key in FEATURE_KEYS))


def _finite(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Measured positive finite milliseconds required")
    return float(value)


def _seal(state):
    result = deepcopy(state)
    result.pop("sha256", None)
    result["sha256"] = _digest(result)
    return result


def _write(path, state):
    raw = _canonical(state)
    if len(raw) > MAX_BYTES:
        raise ValueError("Residue policy state size exceeded")
    fd, name = tempfile.mkstemp(prefix=".residue-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ResiduePolicy:
    def __init__(self, state_dir):
        self.directory = Path(state_dir)
        self.path = self.directory / "residue-policy.json"
        self.history = self.directory / "residue-policy-versions"

    @staticmethod
    def _views(available=None):
        from .residue_factor import fixed_views
        registered = tuple(fixed_views())
        choices = registered if available is None else available
        if type(choices) is dict:
            choices = tuple(choices)
        if type(choices) not in (tuple, list) or not choices or len(choices) > 16:
            raise ValueError("Provide one through sixteen registered views")
        if any(type(view) is not str or view not in registered for view in choices) or len(set(choices)) != len(choices):
            raise ValueError("Unknown or duplicate residue view")
        if "plain" not in choices:
            raise ValueError("The unchanged plain baseline must remain available")
        return tuple(choices)

    def _load(self):
        if not self.path.exists():
            return _seal({"schema_version": 1, "revision": 0, "previous_good": None,
                          "weight_scope": "residue_view_selection_only", "integer_format": "signed_int16_Q14",
                          "views": {}, "seen": [], "training_inputs": [], "evaluation_inputs": [],
                          "experiment_version": None, "measurement_budget": None,
                          "last_change": {"kind": "initial"}})
        with self.path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("Residue policy state size exceeded")
        state = json.loads(raw)
        expected = state.pop("sha256", None)
        if expected != _digest(state) or state.get("schema_version") != 1:
            raise ValueError("Residue policy checksum or schema mismatch")
        if type(state.get("revision")) is not int or state["revision"] < 0:
            raise ValueError("Invalid policy revision")
        for key in ("seen", "training_inputs", "evaluation_inputs"):
            values = state.get(key)
            if type(values) is not list or len(values) > MAX_OBSERVATIONS or len(values) != len(set(values)):
                raise ValueError("Invalid bounded policy history")
        if type(state.get("views")) is not dict or len(state["views"]) > 16:
            raise ValueError("Invalid policy view table")
        for record in state["views"].values():
            weights = record.get("weights")
            if type(weights) is not dict or not set(weights) <= set(FEATURE_KEYS) or any(type(w) is not int or not -32768 <= w <= 32767 for w in weights.values()):
                raise ValueError("Policy weights must be bounded int16 values")
            if record.get("packed_int16_le", _packed(weights).hex()) != _packed(weights).hex():
                raise ValueError("Serialized int16 weights disagree with policy values")
        state["sha256"] = expected
        return state

    @contextmanager
    def _lock(self, deadline=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        lock = self.directory / ".residue-policy.lock"
        token = uuid.uuid4().hex
        until = min(time.perf_counter() + 2.0, deadline) if deadline is not None else time.perf_counter() + 2.0
        while True:
            try:
                fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                break
            except (FileExistsError, PermissionError):
                if time.perf_counter() >= until:
                    raise TimeoutError("Residue policy lock deadline exceeded")
                time.sleep(0.005)
        try:
            with os.fdopen(fd, "w", encoding="ascii") as stream:
                stream.write(token)
            if deadline is not None and time.perf_counter() >= deadline:
                raise TimeoutError("Residue update deadline exceeded")
            yield
        finally:
            if lock.exists() and lock.read_text(encoding="ascii") == token:
                lock.unlink()

    def _commit(self, state, previous):
        self.history.mkdir(parents=True, exist_ok=True)
        state["revision"] = previous["revision"] + 1
        state["previous_good"] = previous["revision"]
        state = _seal(state)
        _write(self.history / f"{previous['revision']:08d}.json", previous)
        _write(self.path, state)
        old = sorted(self.history.glob("[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].json"))
        for file in old[:-HISTORY_LIMIT]:
            file.unlink()
        return state

    def snapshot(self):
        # Writers publish one complete checksummed file with atomic replace.
        # Readers need no lockfile or directory, including an absent policy.
        return deepcopy(self._load())

    @staticmethod
    def _eligible(record):
        recent = record.get("recent_wins", [])
        return (record.get("timing_observations", 0) >= MIN_OBSERVATIONS and len(recent) >= MIN_OBSERVATIONS
                and sum(recent) > len(recent) / 2)

    def choose(self, n, available_views=None, *, explore=False):
        started = time.perf_counter()
        identifiers = features(n)
        choices = self._views(available_views)
        if type(explore) is not bool:
            raise ValueError("explore must be boolean")
        state = self.snapshot()
        scores = {view: sum(state["views"].get(view, {}).get("weights", {}).get(key, 0) for key in identifiers) // len(identifiers) for view in choices}
        if explore:
            view = min(choices, key=lambda v: (state["views"].get(v, {}).get("observations", 0), choices.index(v)))
            mode = "explicit_training_exploration"
        else:
            eligible = [v for v in choices if v != "plain" and self._eligible(state["views"].get(v, {})) and scores[v] >= MIN_GAIN_Q14]
            view = max(eligible, key=lambda v: (scores[v], -choices.index(v))) if eligible else "plain"
            mode = "learned_integer_policy" if eligible else "plain_baseline"
        return {"view": view, "revision": state["revision"], "mode": mode, "features": list(identifiers),
                "scores_q14": scores, "integer_scale": SCALE, "measurement_budget": state["measurement_budget"],
                "selection_elapsed_ms": (time.perf_counter() - started) * 1000,
                "native_model_weights_changed": False, "task_budget_modified": False}

    def fixed_best(self, available_views=None):
        choices = self._views(available_views)
        state = self.snapshot()
        scores = {view: (state["views"][view]["reward_q14_sum"] // state["views"][view]["timing_observations"]
                         if state["views"].get(view, {}).get("timing_observations", 0) else 0) for view in choices}
        eligible = [v for v in choices if v != "plain" and self._eligible(state["views"].get(v, {})) and scores[v] >= MIN_GAIN_Q14]
        view = max(eligible, key=lambda v: (scores[v], -choices.index(v))) if eligible else "plain"
        return {"view": view, "revision": state["revision"], "metric": "mean_training_verified_wall_reward_q14", "scores_q14": scores,
                "limitation": "Training-selected fixed view, not proof of held-out superiority"}

    def reserve_evaluation(self, inputs):
        if type(inputs) not in (list, tuple, set) or not 1 <= len(inputs) <= MAX_INPUTS:
            raise ValueError("Reserve one through 4096 finite evaluation inputs")
        reserved = {_input_id(n) for n in inputs}
        with self._lock():
            previous = self._load()
            if reserved & set(previous["training_inputs"]):
                raise ValueError("Evaluation inputs already used for training")
            union = reserved | set(previous["evaluation_inputs"])
            if len(union) > MAX_INPUTS:
                raise ValueError("Evaluation reservation capacity exceeded")
            if union == set(previous["evaluation_inputs"]):
                return {"reserved": len(union), "revision": previous["revision"], "updated": False}
            state = deepcopy(previous)
            state["evaluation_inputs"] = sorted(union)
            state["last_change"] = {"kind": "reserve_evaluation", "manifest_sha256": _digest(sorted(union))}
            state = self._commit(state, previous)
            return {"reserved": len(union), "revision": state["revision"], "updated": True}

    def observe(self, measurement_receipt, *, split="training", timeout_ms=1000):
        started = time.perf_counter()
        def result(**values):
            return dict(values, training_elapsed_ms=(time.perf_counter() - started) * 1000, native_model_weights_changed=False)
        if split != "training":
            return result(updated=False, reason="evaluation_feedback_cannot_train")
        if type(timeout_ms) not in (int, float) or not math.isfinite(timeout_ms) or not 0 < timeout_ms <= 30_000:
            raise ValueError("timeout_ms must be finite and in (0,30000]")
        deadline = started + timeout_ms / 1000
        if type(measurement_receipt) is not dict:
            return result(updated=False, reason="invalid_measured_feedback")
        try:
            receipt = deepcopy(measurement_receipt)
        except (TypeError, ValueError, RuntimeError, RecursionError):
            return result(updated=False, reason="invalid_measured_feedback")
        from .residue_factor import verify_experiment_receipt
        remaining = (deadline - time.perf_counter()) * 1000
        if remaining <= 0 or not verify_experiment_receipt(receipt, timeout_ms=remaining):
            return result(updated=False, reason="receipt_authentication_or_independent_check_failed")
        try:
            if receipt.get("job", {}).get("split") != "training":
                return result(updated=False, reason="signed_measurement_is_not_training")
            n = _input(receipt["n"])
            view = receipt["view"]
            self._views(["plain", view] if view != "plain" else ["plain"])
            baseline = receipt["baseline"]
            if receipt["status"] != "verified" or not baseline or baseline["status"] != "verified" or baseline.get("view") != "plain":
                return result(updated=False, reason="verified_matched_plain_baseline_required")
            actual = _finite(receipt["cost"]["verified_elapsed_ms"])
            reference = _finite(baseline["cost"]["verified_elapsed_ms"])
            measurement_total = _finite(receipt["cost"]["total_elapsed_ms"])
            version = receipt["version"]
            if type(version) is not str or not 1 <= len(version) <= 128:
                raise ValueError("Invalid residue experiment version")
            budget = {key: receipt["job"][key] for key in ("max_positions", "max_evaluations", "timeout_ms")}
            if any(type(value) is not int or value <= 0 for value in budget.values()):
                raise ValueError("Invalid measurement budget")
            budget["cache_mode"] = receipt["job"]["cache_mode"]
            if budget["cache_mode"] not in ("off", "cold", "warm"):
                raise ValueError("Invalid measurement cache mode")
        except (KeyError, TypeError, ValueError) as exc:
            return result(updated=False, reason="invalid_measured_feedback", detail=str(exc))
        input_id = _input_id(n)
        identity = _digest({"n": n, "view": view, "version": version})
        informative = reference >= MIN_TIMING_MS
        reward = max(-SCALE, min(SCALE, round((1 - actual / reference) * SCALE))) if informative else 0
        try:
            with self._lock(deadline):
                previous = self._load()
                if input_id in previous["evaluation_inputs"]:
                    return result(updated=False, reason="reserved_evaluation_input")
                if identity in previous["seen"]:
                    return result(updated=False, reason="duplicate_input_view", revision=previous["revision"])
                if len(previous["seen"]) >= MAX_OBSERVATIONS or len(set(previous["training_inputs"]) | {input_id}) > MAX_INPUTS:
                    return result(updated=False, reason="bounded_history_capacity_reached")
                if previous["experiment_version"] not in (None, version) or previous["measurement_budget"] not in (None, budget):
                    return result(updated=False, reason="measurement_version_or_budget_changed")
                state = deepcopy(previous)
                record = state["views"].setdefault(view, {"weights": {}, "observations": 0, "timing_observations": 0,
                                                         "recent_wins": [], "reward_q14_sum": 0,
                                                         "candidate_verified_ms_total": 0.0, "baseline_verified_ms_total": 0.0})
                original_weights = dict(record["weights"])
                record["observations"] += 1
                record["candidate_verified_ms_total"] += actual
                record["baseline_verified_ms_total"] += reference
                if informative:
                    record["timing_observations"] += 1
                    record["recent_wins"] = (record["recent_wins"] + [actual <= reference * 0.97])[-9:]
                    record["reward_q14_sum"] += reward
                    for key in features(n):
                        old = record["weights"].get(key, 0)
                        delta = reward - old
                        step = (abs(delta) + 7) // 8
                        record["weights"][key] = max(-32768, min(32767, old + (step if delta > 0 else -step)))
                packed_before, packed_after = _packed(original_weights), _packed(record["weights"])
                changed_bits = sum((before ^ after).bit_count() for before, after in zip(packed_before, packed_after))
                record["packed_int16_le"] = packed_after.hex()
                state["seen"].append(identity)
                state["training_inputs"] = sorted(set(state["training_inputs"]) | {input_id})
                state["experiment_version"] = version
                state["measurement_budget"] = budget
                state["last_change"] = {"kind": "checked_runtime_feedback", "input_view_id": identity, "view": view, "reward_q14": reward,
                                        "timing_informative": informative, "input_features": list(features(n)), "changed_bitcount": changed_bits}
                if time.perf_counter() >= deadline:
                    return result(updated=False, reason="update_deadline_exceeded")
                state = self._commit(state, previous)
            return result(updated=True, revision=state["revision"], view=view, reward_q14=reward,
                          timing_informative=informative, observations=record["observations"],
                          timing_observations=record["timing_observations"], weights=deepcopy(record["weights"]),
                          weights_before=original_weights, changed_bitcount=changed_bits, weight_encoding="signed_int16_Q14",
                          weight_feature_order=list(FEATURE_KEYS), packed_weights_before=packed_before.hex(), packed_weights_after=packed_after.hex(),
                          metric="independently_verified_wall_ms_vs_matched_plain", measurement_cost_ms=measurement_total,
                          candidate_verified_ms=actual, baseline_verified_ms=reference,
                          measurement_cost_scope="reported experiment total includes paired baseline once; receipt signing excluded",
                          persistence_exceeded_deadline=time.perf_counter() >= deadline)
        except TimeoutError:
            return result(updated=False, reason="update_lock_or_deadline_exceeded")

    def rollback(self):
        started = time.perf_counter()
        with self._lock():
            previous = self._load()
            target = previous["previous_good"]
            if target is None:
                return {"rolled_back": False, "reason": "no_previous_version"}
            path = self.history / f"{target:08d}.json"
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:
                raise ValueError("Oversized rollback snapshot")
            state = json.loads(raw)
            digest = state.pop("sha256", None)
            if digest != _digest(state):
                raise ValueError("Rollback snapshot integrity failure")
            # Rollback changes weights, never permits replay or holdout leakage.
            for key in ("seen", "training_inputs", "evaluation_inputs"):
                state[key] = previous[key]
            state["experiment_version"] = previous["experiment_version"]
            state["measurement_budget"] = previous["measurement_budget"]
            state["last_change"] = {"kind": "rollback", "restored_revision": target}
            state = self._commit(state, previous)
        return {"rolled_back": True, "restored_revision": target, "revision": state["revision"], "elapsed_ms": (time.perf_counter() - started) * 1000}
