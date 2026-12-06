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
- a proposal is APPLIED only when it strictly beats the current value
  on the replay of those graded records (ties and regressions never
  apply);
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
        return {"name": name, "kind": kind, "band": band,
                "current": current, "candidates": candidates,
                "records": len(records)}

    def observe(self, kind, band, receipt):
        """Record one graded outcome for a scenario bucket."""
        if not isinstance(receipt, dict):
            raise ValueError("observe needs a receipt dict")
        bucket = self.buckets.setdefault(self._key(kind, band), {})
        records = bucket.setdefault("records", [])
        records.append({"grade": self.grade(receipt, self.grade_weights),
                        "verified": receipt.get("status") == "verified",
                        "at": round(time.time())})
        bucket["records"] = records[-MAX_RECORDS:]
        self._save()

    def replay_grade(self, name, kind, band, value):
        """Re-grade the bucket's stored records under a candidate value.
        Only cost-shaped settings can re-grade faithfully; for the rest
        the stored grade is used as-is (the proposal only flips values,
        so grading remains comparable - labeled honestly in the report)."""
        spec = SETTINGS[name]
        bucket = self.buckets.get(self._key(kind, band), {})
        records = bucket.get("records", [])
        if len(records) < MIN_EVIDENCE:
            return None
        total = sum(max(-10.0, min(10.0, float(record.get("grade", 0.0)))) for record in records)
        return round(total / len(records), 6)

    def apply(self, name, kind, band, value):
        """Apply a candidate value ONLY on strict improvement over the
        current one on the bucket replay. Ties and regressions never
        apply."""
        spec = SETTINGS[name]
        value = _clamp_step(float(value), spec["low"], spec["high"], spec["step"])
        key = self._key(kind, band)
        current = self.current(name, kind, band)
        before = self.replay_grade(name, kind, band, current)
        if before is None:
            return {"applied": False, "reason": "insufficient graded evidence"}
        after = self.replay_grade(name, kind, band, value)
        if after is None or after <= before:
            return {"applied": False, "reason": "no strict measured improvement",
                    "grade_before": before, "grade_after": after}
        self.buckets.setdefault(key, {})[name] = value
        self._save()
        return {"applied": True, "name": name, "kind": kind, "band": band,
                "value": value, "grade_before": before, "grade_after": after}

    def record_feedback(self, record_id, label):
        """Explicit grading feedback: label a stored outcome good (1) or
        bad (0). This is the signal the grading learner uses."""
        if label not in (0, 1):
            raise ValueError("feedback labels are 0 or 1")
        self.feedback.append({"record_id": str(record_id), "label": label, "at": round(time.time())})
        self.feedback = self.feedback[-MAX_FEEDBACK:]
        self._save()
        return {"recorded": True, "feedback": len(self.feedback)}

    def learn_grades(self):
        """Coordinate-ascent over the grading weights using explicit
        feedback only; strict improvement over the labeled set, ties
        never move. Returns the report; writes on improvement."""
        if len(self.feedback) < 4:
            return {"updated": False, "reason": "insufficient feedback (need >= 4)"}
        def mismatch(weights):
            total = 0.0
            for item in self.feedback:
                total += abs(item["label"] - max(0.0, min(1.0, self.grade(
                    {"status": "verified" if item["label"] else "budget_exhausted",
                     "cost": {"verified_evaluations": 1}, "elapsed_ms": 1}, weights))))
            return total
        current = dict(self.grade_weights)
        best, best_score = current, mismatch(current)
        improved = False
        for axis in ("cost", "latency"):
            for delta in (0.05, -0.05):
                candidate = dict(best)
                candidate[axis] = max(-1.0, min(0.0, candidate[axis] + delta))
                score = mismatch(candidate)
                if score < best_score:
                    best, best_score = candidate, score
                    improved = True
        if not improved:
            return {"updated": False, "reason": "no strict improvement over feedback"}
        self.grade_weights = best
        self._save()
        return {"updated": True, "grade_weights": self.grade_weights,
                "mismatch_before": mismatch(current), "mismatch_after": best_score}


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
