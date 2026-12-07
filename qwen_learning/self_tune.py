"""Self-tuning: every default becomes a named, bounded knob.

Each registered setting has a default, bounds, a step, and a scope
(kind + optional band). The harness grades its own jobs through a
weighted grading function - and the grading weights are themselves a
learned setting, adjusted from explicit feedback (/grade) with the same
strict-improvement rule.

The house contract applies at every layer:
- OFF by default (HELIX_SELF_TUNE=on arms it);
- per-scenario values apply only after the bucket has >= MIN_EVIDENCE
  graded records;
- a proposal is APPLIED only when the current and candidate values each
  have at least MIN_EVIDENCE measurements taken AT that value and the
  candidate strictly beats the current one (ties and regressions never
  apply; a value-blind replay is never used as an improvement test);
- the grading weights move only on strict improvement over the labeled
  feedback set.

Nothing here fabricates evidence: grades come from verified receipts
and explicit confirmations only.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

VERSION = 1
MIN_EVIDENCE = 8
MAX_RECORDS = 256
MAX_FEEDBACK = 128

SETTINGS = {
    "siqs.max_a": {"default": 4000, "low": 500, "high": 6000, "step": 500,
                   "kind": "integer_factorization", "band": "bits:133-144"},
    "siqs.factor_base": {"default": 20000, "low": 4000, "high": 30000, "step": 2000,
                         "kind": "integer_factorization", "band": "bits:133-144"},
    "ecm.b1_divisor": {"default": 8, "low": 4, "high": 64, "step": 4,
                       "kind": "integer_factorization", "band": "any"},
    "prompt.max_evals_guidance": {"default": 10000, "low": 1000, "high": 1000000, "step": 1000,
                                  "kind": "prompt", "band": "any"},
    "finetune.max_steps": {"default": 20, "low": 5, "high": 200, "step": 5,
                           "kind": "finetune", "band": "any"},
    "finetune.learning_rate": {"default": 2e-4, "low": 1e-5, "high": 1e-3, "step": 2e-5,
                               "kind": "finetune", "band": "any"},
    "memory.overlap": {"default": 0.0, "low": -1.0, "high": 1.0, "step": 0.05,
                       "kind": "memory", "band": "any"},
    "memory.recency": {"default": 0.0, "low": -1.0, "high": 1.0, "step": 0.05,
                       "kind": "memory", "band": "any"},
    "portfolio.floor": {"default": 0.1, "low": 0.0, "high": 0.3, "step": 0.02,
                        "kind": "portfolio", "band": "any"},
    "finetune.grad_accum": {"default": 1, "low": 1, "high": 8, "step": 1,
                            "kind": "finetune", "band": "any"},
    "finetune.seq_len": {"default": 256, "low": 64, "high": 1024, "step": 64,
                         "kind": "finetune", "band": "any"},
    "torch.threads": {"default": 8, "low": 1, "high": 32, "step": 1,
                      "kind": "torch", "band": "any"},
    "cuda.matmul_precision": {"default": 1, "low": 1, "high": 3, "step": 1,
                              "kind": "torch", "band": "any"},
    "cuda.cudnn_benchmark": {"default": 0, "low": 0, "high": 1, "step": 1,
                             "kind": "torch", "band": "any"},
    "torch.compile": {"default": 0, "low": 0, "high": 1, "step": 1,
                      "kind": "torch", "band": "any"},
    "expert.portfolio": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.prompt_ab": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.adaptive_params": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.guided_budgets": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.note_policy": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.gpu_ecm": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.live_ab": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
    "expert.harness_tools": {"default": 0, "low": 0, "high": 1, "step": 1, "kind": "expert", "band": "any"},
}

DEFAULT_GRADE_WEIGHTS = {"verified": 1.0, "cost": -0.25, "latency": -0.1}


def _clamp_step(value, low, high, step):
    steps = round((value - low) / step)
    return max(low, min(high, low + steps * step))


def value_key(value) -> str:
    """A stable string key for one bounded value (steps can be fractional)."""
    number = float(value)
    if number == int(number):
        return str(int(number))
    return format(number, ".10g")


def _state_path(state_dir) -> Path:
    return Path(state_dir) / "self-tune.json"


class SelfTune:
    def __init__(self, state_dir):
        self.path = _state_path(state_dir)
        payload = self._load()
        self.buckets = payload.get("buckets", {}) if isinstance(payload, dict) else {}
        self.grade_weights = dict(DEFAULT_GRADE_WEIGHTS,
                                  **((payload.get("grade_weights") or {}) if isinstance(payload, dict) else {}))
        self.feedback = payload.get("feedback", []) if isinstance(payload, dict) else []

    def _load(self):
        if not self.path.is_file():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (ValueError, OSError):
            return {}

    def _save(self):
        payload = {"version": VERSION, "buckets": self.buckets,
                   "grade_weights": self.grade_weights, "feedback": self.feedback[-MAX_FEEDBACK:]}
        handle, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, separators=(",", ":"), sort_keys=True)
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @staticmethod
    def _key(kind, band="any"):
        return str(kind) + ":" + str(band)

    def current(self, name, kind, band="any"):
        """The learned value for a setting in a scenario, else its default."""
        spec = SETTINGS[name]
        value = self.buckets.get(self._key(kind, band), {}).get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return spec["default"]
        return _clamp_step(float(value), spec["low"], spec["high"], spec["step"])

    @staticmethod
    def grade(receipt, weights=None):
        """The grading function: verified success plus measured cost and
        latency penalties. Grades are what every tuning decision replays."""
        weights = dict(DEFAULT_GRADE_WEIGHTS, **(weights or {}))
        score = 0.0
        verified = isinstance(receipt, dict) and receipt.get("status") == "verified"
        score += weights["verified"] if verified else 0.0
        cost = None
        if isinstance(receipt, dict) and isinstance(receipt.get("cost"), dict):
            for key in ("verified_evaluations", "evaluations"):
                if isinstance(receipt["cost"].get(key), (int, float)) and receipt["cost"][key] > 0:
                    cost = receipt["cost"][key]
                    break
        if cost is not None:
            score += weights["cost"] * math.log1p(float(cost)) / math.log1p(1e7)
        elapsed = None
        if isinstance(receipt, dict) and isinstance(receipt.get("elapsed_ms"), (int, float)):
            elapsed = receipt["elapsed_ms"]
        if elapsed is not None:
            score += weights["latency"] * math.log1p(float(elapsed)) / math.log1p(3.6e6)
        return round(score, 6)

    def propose(self, name, kind, band="any"):
        """Candidate adjustments for one setting in one scenario, or None
        until the bucket holds >= MIN_EVIDENCE graded records."""
        spec = SETTINGS[name]
        bucket = self.buckets.setdefault(self._key(kind, band), {})
        records = bucket.get("records", [])
        if len(records) < MIN_EVIDENCE:
            return None
        current = self.current(name, kind, band)
        candidates = []
        for delta in (spec["step"], -spec["step"]):
            candidate = _clamp_step(current + delta, spec["low"], spec["high"], spec["step"])
            if candidate != current:
                candidates.append(candidate)
        measured = {}
        evidence = bucket.get("evidence") if isinstance(bucket, dict) else None
        slots = evidence.get(name) if isinstance(evidence, dict) else None
        if isinstance(slots, dict):
            measured = {str(key): len(samples) if isinstance(samples, list) else 0
                        for key, samples in slots.items()}
        return {"name": name, "kind": kind, "band": band,
                "current": current, "candidates": candidates,
                "records": len(records), "measured": measured}

    def observe(self, kind, band, receipt, values=None):
        """Record one graded outcome for a scenario bucket.

        values maps setting name -> the knob value that was in effect for
        this outcome; each supplied value gains one measurement in that
        setting's per-value evidence slot (the only evidence replay_grade
        will compare)."""
        if not isinstance(receipt, dict):
            raise ValueError("observe needs a receipt dict")
        bucket = self.buckets.setdefault(self._key(kind, band), {})
        records = bucket.setdefault("records", [])
        entry = {"grade": self.grade(receipt, self.grade_weights),
                 "verified": receipt.get("status") == "verified",
                 "at": round(time.time())}
        records.append(entry)
        bucket["records"] = records[-MAX_RECORDS:]
        if isinstance(values, dict):
            for name, raw in values.items():
                spec = SETTINGS.get(name)
                if spec is None:
                    continue
                try:
                    value = _clamp_step(float(raw), spec["low"], spec["high"], spec["step"])
                except (TypeError, ValueError):
                    continue
                slots = bucket.setdefault("evidence", {}).setdefault(name, {})
                key = value_key(value)
                samples = slots.setdefault(key, [])
                samples.append({"grade": entry["grade"], "at": entry["at"]})
                slots[key] = samples[-MAX_RECORDS:]
        self._save()

    def record_measurement(self, name, kind, band, value, grade):
        """Record one measured outcome at an explicit knob value.

        This is the measured-study hook: a sweep, a benchmark, or an
        operator trial records a grade for each candidate value it really
        measured, and apply() later compares those measurements."""
        spec = SETTINGS[name]
        value = _clamp_step(float(value), spec["low"], spec["high"], spec["step"])
        score = float(grade)
        if not math.isfinite(score):
            raise ValueError("grade must be a finite number")
        score = max(-10.0, min(10.0, score))
        bucket = self.buckets.setdefault(self._key(kind, band), {})
        slots = bucket.setdefault("evidence", {}).setdefault(name, {})
        key = value_key(value)
        samples = slots.setdefault(key, [])
        samples.append({"grade": round(score, 6), "at": round(time.time()),
                        "source": "measurement"})
        slots[key] = samples[-MAX_RECORDS:]
        self._save()
        return {"recorded": True, "name": name, "value": value,
                "samples": len(slots[key])}

    def replay_grade(self, name, kind, band, value):
        """The mean measured grade AT one candidate value, or None when
        fewer than MIN_EVIDENCE measurements exist for that exact value.

        Value-sensitive by construction: a measurement counts only for the
        knob value it was taken at (record_measurement, or observe with
        values={name: value}). Records without that attribution are never
        used to claim an improvement for a different value."""
        spec = SETTINGS[name]
        bucket = self.buckets.get(self._key(kind, band), {})
        evidence = bucket.get("evidence") if isinstance(bucket, dict) else None
        slots = evidence.get(name) if isinstance(evidence, dict) else None
        if not isinstance(slots, dict):
            return None
        try:
            key = value_key(_clamp_step(float(value), spec["low"],
                                        spec["high"], spec["step"]))
        except (TypeError, ValueError):
            return None
        samples = slots.get(key)
        if not isinstance(samples, list) or len(samples) < MIN_EVIDENCE:
            return None
        total = sum(max(-10.0, min(10.0, float(record.get("grade", 0.0))))
                    for record in samples if isinstance(record, dict))
        return round(total / len(samples), 6)

    def apply(self, name, kind, band, value):
        """Apply a candidate value ONLY on strict improvement between
        measurements taken at the current and candidate values. Missing
        evidence, ties and regressions never apply."""
        spec = SETTINGS[name]
        value = _clamp_step(float(value), spec["low"], spec["high"], spec["step"])
        key = self._key(kind, band)
        current = self.current(name, kind, band)
        before = self.replay_grade(name, kind, band, current)
        if before is None:
            return {"applied": False,
                    "reason": f"insufficient measured evidence at the current "
                              f"value {current}",
                    "current": current, "candidate": value}
        after = self.replay_grade(name, kind, band, value)
        if after is None:
            return {"applied": False,
                    "reason": f"no measured evidence at candidate value {value}",
                    "grade_before": before, "current": current,
                    "candidate": value}
        if after <= before:
            return {"applied": False, "reason": "no strict measured improvement",
                    "grade_before": before, "grade_after": after}
        self.buckets.setdefault(key, {})[name] = value
        self._save()
        try:
            from .audit import append_audit
            append_audit(Path(self.path).parent, "self_tune_applied",
                         {"name": name, "kind": kind, "band": band,
                          "value": value, "grade_before": before,
                          "grade_after": after})
        except ImportError:
            pass  # the audit trail is optional for the tuning store
        return {"applied": True, "name": name, "kind": kind, "band": band,
                "value": value, "grade_before": before, "grade_after": after}

    @staticmethod
    def _extract_receipt_features(receipt):
        if not isinstance(receipt, dict):
            return None
        inner = receipt.get("receipt") if isinstance(receipt.get("receipt"), dict) else receipt
        if not isinstance(inner, dict):
            return None
        status = inner.get("status")
        cost = inner.get("cost") if isinstance(inner.get("cost"), dict) else {}
        evaluations = None
        for key in ("verified_evaluations", "evaluations"):
            val = cost.get(key)
            if type(val) in (int, float) and math.isfinite(val) and val > 0:
                evaluations = float(val)
                break
        elapsed = inner.get("elapsed_ms")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            elapsed = cost.get("verified_elapsed_ms")
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                elapsed = None
        else:
            elapsed = float(elapsed)
        if status is None and evaluations is None and elapsed is None:
            return None
        return {"verified": status == "verified",
                "evaluations": evaluations,
                "elapsed_ms": elapsed}

    def _lookup_receipt_features(self, record_id):
        name = str(record_id).strip()
        if not name or len(name) > 128 or any(ch in name for ch in ("/", "\\", "\x00")) or name in (".", ".."):
            return None
        stem = name[:-5] if name.endswith(".json") else name
        path = self.path.parent / "receipts" / (stem + ".json")
        try:
            if not path.is_file() or path.stat().st_size > 262_144:
                return None
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return self._extract_receipt_features(payload)

    def record_feedback(self, record_id, label, receipt=None):
        """Explicit grading feedback: label a stored outcome good (1) or
        bad (0). Captures real receipt features when supplied or found in
        <state>/receipts so learn_grades optimizes over real evidence."""
        if label not in (0, 1):
            raise ValueError("feedback labels are 0 or 1")
        features = (self._extract_receipt_features(receipt) if receipt is not None
                    else self._lookup_receipt_features(record_id))
        entry = {"record_id": str(record_id), "label": label, "at": round(time.time())}
        if features is not None:
            entry["features"] = features
        self.feedback.append(entry)
        self.feedback = self.feedback[-MAX_FEEDBACK:]
        self._save()
        return {"recorded": True, "feedback": len(self.feedback),
                "has_features": features is not None}

    def learn_grades(self):
        """Coordinate-ascent over the grading weights using explicit
        receipt-backed feedback only; strict improvement over the labeled
        set, ties never move. Returns the report; writes on improvement."""
        if len(self.feedback) < 4:
            return {"updated": False, "reason": "insufficient feedback (need >= 4)"}
        featured = [item for item in self.feedback if isinstance(item.get("features"), dict)]
        if len(featured) < 4:
            return {"updated": False,
                    "reason": "insufficient receipt-backed feedback (need >= 4 with features)",
                    "feedback": len(self.feedback),
                    "featured_feedback": len(featured)}

        def _receipt_for(item):
            feat = item["features"]
            rec = {"status": "verified" if feat.get("verified") else "budget_exhausted"}
            if feat.get("evaluations") is not None:
                rec["cost"] = {"verified_evaluations": feat["evaluations"]}
            if feat.get("elapsed_ms") is not None:
                rec["elapsed_ms"] = feat["elapsed_ms"]
            return rec

        pairs = [(item["label"], _receipt_for(item)) for item in featured]

        def mismatch(weights):
            total = 0.0
            for label, receipt in pairs:
                predicted = max(0.0, min(1.0, self.grade(receipt, weights)))
                total += abs(label - predicted)
            return total

        current = dict(self.grade_weights)
        initial_score = mismatch(current)
        best, best_score = dict(current), initial_score
        for _ in range(8):
            step_improved = False
            for axis in ("cost", "latency"):
                for delta in (0.05, -0.05):
                    candidate = dict(best)
                    candidate[axis] = round(max(-1.0, min(0.0, candidate[axis] + delta)), 4)
                    if candidate[axis] == best[axis]:
                        continue
                    score = mismatch(candidate)
                    if score < best_score - 1e-9:
                        best, best_score = candidate, score
                        step_improved = True
            if not step_improved:
                break
        if best_score >= initial_score - 1e-9:
            return {"updated": False, "reason": "no strict improvement over feedback",
                    "featured_feedback": len(featured),
                    "mismatch_before": round(initial_score, 6)}
        self.grade_weights = best
        self._save()
        return {"updated": True, "grade_weights": self.grade_weights,
                "featured_feedback": len(featured),
                "mismatch_before": round(initial_score, 6),
                "mismatch_after": round(best_score, 6)}


def armed():
    return os.environ.get("HELIX_SELF_TUNE") == "on"


def expert_gate(name, *, kind="expert", band="any", env_var=None, state_dir=None):
    """Learned activation for an expert: when the self-tuning store is
    armed, the per-scenario learned 0/1 knob decides; otherwise the
    expert's own env switch decides. Off by default everywhere - an
    expert fires only when something measured turned it on."""
    if env_var and os.environ.get(env_var):
        return True  # an explicitly set env switch is the operator's override
    if armed() and state_dir:
        try:
            return int(SelfTune(state_dir).current(name, kind, band)) == 1
        except (OSError, ValueError):
            pass
    return False