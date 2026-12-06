"""Options learner: candidate macros from chain history, solo baselines,
provisional suggestions with strict floors, and a factual replay gate."""
import json
import tempfile
import unittest
from pathlib import Path

from sympy import nextprime

from qwen_learning.options import (load_options, load_solo_baselines,
                                   suggest_option, replay_gate, MIN_TRIALS,
                                   MIN_REPLAY)


def _write_chains(tmp, buckets):
    Path(tmp, "chains.json").write_text(json.dumps(
        {"version": "chains-v1", "buckets": buckets}))


class OptionsTests(unittest.TestCase):
    def _state(self, tmp):
        return _write_chains(tmp, {
            "32|p0|f0": {"chain": [["ecm", 0.33], ["pminus1", 0.33], ["siqs", 0.34]],
                         "evaluations": 100, "generations": 12},
            "64|p0|f2": {"chain": [["fermat_wheel", 1.0]],
                         "evaluations": 10, "generations": 10},
            "96|p1|f1": {"chain": [["rho_wheel", 0.5], ["rho_wheel", 0.5]],
                         "evaluations": 10, "generations": 8},
        })

    def test_load_preserves_sequence_and_derives_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._state(tmp)
            options = load_options(tmp)
            self.assertEqual(len(options), 1)  # 2-stage repeat is not a macro
            option = options[0]
            self.assertEqual(option["sequence"], ["ecm", "pminus1", "siqs"])
            self.assertEqual(option["fractions"], [0.33, 0.33, 0.34])
            self.assertEqual(option["trials"], 12)
            self.assertEqual(option["wins"], 1)
            self.assertTrue(option["derived_from_champion_history"])

    def test_solos_carry_measured_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._state(tmp)
            solos = load_solo_baselines(tmp)
            self.assertIn("fermat_wheel", solos)
            self.assertAlmostEqual(solos["fermat_wheel"], 0.1)

    def test_suggestion_matches_bucket_and_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._state(tmp)
            options = load_options(tmp)
            solos = load_solo_baselines(tmp)
            n = int(nextprime(2**31 + 12345))  # 32-bit prime -> 32|p0|f0
            hit = suggest_option("unused", ["ecm", "pminus1", "siqs", "fermat_wheel"],
                                 options, solos=solos, n=n, baseline=0.0)
            self.assertIsNotNone(hit)
            self.assertEqual(hit["sequence"], ["ecm", "pminus1", "siqs"])
            self.assertFalse(hit["baseline_measured"])  # explicit unmeasured floor
            self.assertGreater(hit["win_rate"], 0.0)
            # A missing strategy disqualifies the macro.
            self.assertIsNone(suggest_option("unused", ["ecm", "pminus1"], options,
                                             solos=solos, n=n))
            # A different bucket never matches.
            self.assertIsNone(suggest_option("unused", ["ecm", "pminus1", "siqs"],
                                             options, solos=solos, n=int(nextprime(2**63 + 99))))

    def test_suggestion_refuses_below_min_trials_and_below_measured_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_chains(tmp, {
                "32|p0|f0": {"chain": [["ecm", 0.5], ["pminus1", 0.5]],
                             "evaluations": 10, "generations": 3},
                "64|p0|f1": {"chain": [["ecm", 1.0]], "evaluations": 10, "generations": 2},
            })
            options = load_options(tmp)
            solos = load_solo_baselines(tmp)
            n = int(nextprime(2**31 + 54321))
            self.assertIsNone(suggest_option("unused", ["ecm", "pminus1"], options,
                                             solos=solos, n=n))  # 3 < MIN_TRIALS
            # An explicit baseline at 0.0 still refuses: trials too thin.
            self.assertIsNone(suggest_option("unused", ["ecm", "pminus1"], options,
                                             solos=solos, n=n, baseline=0.0))
        # Measured solo baseline blocks a weak macro.
        with tempfile.TemporaryDirectory() as tmp2:
            _write_chains(tmp2, {
                "32|p0|f0": {"chain": [["ecm", 0.5], ["pminus1", 0.5]],
                             "evaluations": 10, "generations": 12},
                "96|p0|f1": {"chain": [["ecm", 1.0]], "evaluations": 10, "generations": 2},
            })
            options = load_options(tmp2)
            solos = load_solo_baselines(tmp2)
            self.assertAlmostEqual(solos["ecm"], 0.5)
            n = int(nextprime(2**31 + 777))
            # win_rate = 1/12 < 0.5 measured baseline -> None.
            self.assertIsNone(suggest_option("unused", ["ecm", "pminus1"], options,
                                             solos=solos, n=n))

    def test_replay_gate_is_strict(self):
        items = [{"option_verified": False, "baseline_verified": True}] * 3
        items += [{"option_verified": True, "baseline_verified": False}] * 5
        items += [{"option_verified": True, "baseline_verified": True}] * 3
        report = replay_gate(items)
        self.assertTrue(report["switch"])
        self.assertEqual(report["option_missed"], 5)
        self.assertEqual(report["baseline_missed"], 3)
        tied = [{"option_verified": True, "baseline_verified": False}] * 4
        tied += [{"option_verified": False, "baseline_verified": True}] * 4
        self.assertFalse(replay_gate(tied)["switch"])
        thin = [{"option_verified": True, "baseline_verified": False}] * (MIN_REPLAY - 1)
        self.assertFalse(replay_gate(thin)["switch"])
        self.assertIn("insufficient", replay_gate(thin)["reason"])

    def test_missing_or_hostile_state_is_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_options(tmp), [])
            self.assertEqual(load_solo_baselines(tmp), {})
            Path(tmp, "chains.json").write_text("not json")
            with self.assertRaises(ValueError):
                load_options(tmp)
            with self.assertRaises(ValueError):
                load_solo_baselines(tmp)



class AdversarialOptionsTests(unittest.TestCase):
    def _chains(self, tmp, buckets):
        import json
        (Path(tmp) / "chains.json").write_text(json.dumps(
            {"version": "chains-v1", "buckets": buckets}))

    def test_corrupt_chains_state_contract(self):
        # The intended contract: a MISSING file degrades to empty; a
        # PRESENT-but-corrupt file raises (the caller decides how to
        # degrade) - pinned to match the landing's own tests.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_options(tmp), [])
            self.assertEqual(load_solo_baselines(tmp), {})
            (Path(tmp) / "chains.json").write_text("{not json")
            with self.assertRaises(ValueError):
                load_options(tmp)
            with self.assertRaises(ValueError):
                load_solo_baselines(tmp)
            (Path(tmp) / "chains.json").write_text('{"version": "wrong", "buckets": {}}')
            with self.assertRaises(ValueError):
                load_options(tmp)

    def test_replay_gate_ignores_non_dict_items_as_evidence(self):
        replay = [None, "junk", 3] * 5
        report = replay_gate(replay)
        self.assertFalse(report["switch"])
        self.assertIn("insufficient", report["reason"])
        self.assertEqual(report["compared"], 0)

    def test_suggest_never_returns_outside_strategies(self):
        option = {"name": "o", "sequence": ["ecm", "siqs"], "fractions": [0.5, 0.5],
                  "context_bucket": "bucket", "trials": 20, "wins": 15}
        suggestion = suggest_option("bucket", ["ecm", "pminus1"], [option])
        self.assertIsNone(suggestion)
        suggestion2 = suggest_option("bucket", ["ecm", "siqs", "pminus1"], [option],
                                     baseline=0.0)
        self.assertIsNotNone(suggestion2)
        self.assertEqual(suggestion2["sequence"], ["ecm", "siqs"])

if __name__ == "__main__":
    unittest.main()
