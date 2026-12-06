"""Live A/B engine tests (tmp dirs only; the real store is never touched)."""
import tempfile
from pathlib import Path

from qwen_learning.ab import LiveAB


def test_burn_in_assignment_is_deterministic():
    with tempfile.TemporaryDirectory() as tmp:
        engine = LiveAB(tmp, "exp", {"a": {}, "b": {}}, epsilon=0.0, burn_in=8)
        first = engine.assign("context-one")
        second = engine.assign("context-one")
        assert first == second


def test_scoring_updates_trials_and_wins():
    with tempfile.TemporaryDirectory() as tmp:
        engine = LiveAB(tmp, "exp", {"a": {}, "b": {}}, epsilon=0.0, burn_in=0)
        engine.score("a", 1.0)
        engine.score("a", 0.0)
        snapshot = engine.snapshot()
        assert snapshot["policies"]["a"]["trials"] == 2
        assert snapshot["policies"]["a"]["wins"] == 1.0


def test_persistence_round_trip_and_no_clobber():
    with tempfile.TemporaryDirectory() as tmp:
        engine = LiveAB(tmp, "exp", {"a": {}, "b": {}}, epsilon=0.0, burn_in=0)
        engine.score("b", 1.0)
        reloaded = LiveAB(tmp, "exp", {"a": {}, "b": {}})
        assert reloaded.policies["b"]["trials"] == 1
        # a second construction with the same experiment preserves state
        again = LiveAB(tmp, "exp", {"a": {}, "b": {}})
        assert again.policies["b"]["wins"] == 1.0


def test_greedy_prefers_the_measured_winner():
    with tempfile.TemporaryDirectory() as tmp:
        engine = LiveAB(tmp, "exp", {"a": {}, "b": {}}, epsilon=0.0, burn_in=0)
        for _ in range(10):
            engine.score("a", 1.0)
            engine.score("b", 0.0)
        assert engine.assign("anything") == "a"


def test_unknown_policy_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        engine = LiveAB(tmp, "exp", {"a": {}}, epsilon=0.0, burn_in=0)
        try:
            engine.score("nope", 1.0)
            raise AssertionError("unknown policy should raise")
        except ValueError:
            pass
