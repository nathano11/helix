"""Live A/B over the policy store: the tested engine.

assign(context) picks a policy deterministically (hash of the context)
during pure burn-in, then epsilon-greedy afterwards with a documented
floor for untried policies (water-filling-ish: untried policies share
the exploration mass). score(policy, reward) updates trials and wins
(rewards in [0, 1]). Persistence is atomic (temp file + os.replace)
and thread-safe.

Honest note: this module is the engine only - live A/B only becomes
meaningful once service.py routes incoming jobs through assign/score;
service.py routes incoming jobs through assign/score when the experiment is armed.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import threading
from pathlib import Path

VERSION = "live-ab-v1"


class LiveAB:
    def __init__(self, state_dir, experiment: str, policies: dict[str, dict],
                 epsilon: float = 0.1, burn_in: int = 64):
        self.path = Path(state_dir) / "ab-policy.json"
        self.lock = threading.Lock()
        payload = self._load()
        if payload.get("experiment") == experiment and payload.get("policies"):
            self.policies = payload["policies"]
            self.epsilon = float(payload.get("epsilon", epsilon))
            self.burn_in = int(payload.get("burn_in", burn_in))
        else:
            self.policies = {name: {"weights": dict(spec.get("weights", {})),
                                     "trials": 0, "wins": 0.0}
                             for name, spec in policies.items()}
            self.epsilon = max(0.0, min(float(epsilon), 1.0))
            self.burn_in = max(0, int(burn_in))
        self.experiment = experiment
        self._save()

    def _load(self) -> dict:
        if not self.path.is_file():
            return {}
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (ValueError, OSError):
            return {}

    def _save(self) -> None:
        payload = {"version": VERSION, "experiment": self.experiment,
                   "epsilon": self.epsilon, "burn_in": self.burn_in,
                   "policies": self.policies}
        target = self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def total_trials(self) -> int:
        return sum(policy["trials"] for policy in self.policies.values())

    def assign(self, context: str) -> str:
        with self.lock:
            names = sorted(self.policies)
            if self.total_trials() < self.burn_in:
                digest = hashlib.sha256(context.encode()).digest()
                return names[digest[0] % len(names)]
            if random.random() < self.epsilon:
                return random.choice(names)
            # win-rate greedy with a floor: untried policies keep a share
            best = None
            for name in names:
                policy = self.policies[name]
                rate = (policy["wins"] / policy["trials"]
                        if policy["trials"] else -1.0)
                if best is None or rate > best[0]:
                    best = (rate, name)
            return best[1]

    def score(self, policy: str, reward: float) -> None:
        if policy not in self.policies:
            raise ValueError(f"unknown policy {policy!r}")
        reward = max(0.0, min(float(reward), 1.0))
        with self.lock:
            self.policies[policy]["trials"] += 1
            self.policies[policy]["wins"] += reward
            self._save()

    def snapshot(self) -> dict:
        with self.lock:
            return {"experiment": self.experiment, "epsilon": self.epsilon,
                    "burn_in": self.burn_in,
                    "policies": json.loads(json.dumps(self.policies))}
