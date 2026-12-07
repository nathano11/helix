"""The measured prompt-delta gate: proposals never live-change the prompt;
promotion requires strict measured wins over a recorded baseline."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning.prompt_gate import (propose_prompt, record_baseline,
                                       record_outcomes, promote_after_replay,
                                       list_candidates, validate_delta)


class PromptGateTests(unittest.TestCase):
    def test_validation_blocks_command_injection(self):
        for bad in ("", "   ", "/clear", "line\n/status", "\\", "\\/act",
                    "x" * 501, "/quantum cost 15"):
            with self.subTest(bad=bad[:20]):
                with self.assertRaises(ValueError):
                    validate_delta(bad)
        self.assertEqual(validate_delta("  be more precise  "), "be more precise")

    def test_proposal_records_candidate_and_never_accepts(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = propose_prompt(tmp, "be more precise")
            self.assertFalse(report["accepted"])
            self.assertIn("measured wins", report["reason"])
            entries = list_candidates(tmp)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "proposed")
            self.assertEqual(entries[0]["delta"], "be more precise")

    def test_promotion_is_strict_and_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = propose_prompt(tmp, "better prompt")["candidate_id"]
            record_baseline(tmp, verified=3, jobs=10)
            # Thin candidate evidence: refused.
            thin = promote_after_replay(tmp, candidate, [True, True])
            self.assertFalse(thin["promoted"])
            self.assertIn("insufficient", thin["reason"])
            # Ties never promote: candidate reaches 3 wins on 8 jobs vs
            # baseline 3 wins on 10 jobs - MIN_JOBS cleared, still a tie.
            tied = promote_after_replay(tmp, candidate, [True, False, False, False, False, False])
            self.assertFalse(tied["promoted"])
            self.assertIn("no strict", tied["reason"])
            # Strict improvement promotes: candidate 4 wins > baseline 3.
            won = promote_after_replay(tmp, candidate, [True, False])
            self.assertTrue(won["promoted"])
            self.assertEqual(won["candidate_wins"], 4)
            self.assertEqual(won["baseline_wins"], 3)
            statuses = {e["id"]: e["status"] for e in list_candidates(tmp)}
            self.assertEqual(statuses[candidate], "promoted")

    def test_promote_without_baseline_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = propose_prompt(tmp, "x")["candidate_id"]
            record_outcomes(tmp, candidate, [True] * 9)
            report = promote_after_replay(tmp, candidate)
            self.assertFalse(report["promoted"])
            self.assertIn("baseline", report["reason"])

    def test_hostile_log_lines_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompt-gate.jsonl"
            path.write_text("garbage line\n[1,2,3]\n" + json.dumps({"id": "junk"}) + "\n",
                            encoding="utf-8")
            entries = list_candidates(tmp)
            self.assertEqual([e["id"] for e in entries], ["junk"])
            for index in range(70):
                propose_prompt(tmp, f"delta {index}")
            self.assertLessEqual(len(list_candidates(tmp)), 64)

    def test_outcome_recording_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = propose_prompt(tmp, "d")["candidate_id"]
            record_outcomes(tmp, candidate, [True, False, {"verified": True}])
            entry = next(e for e in list_candidates(tmp) if e["id"] == candidate)
            self.assertEqual(entry["jobs_run"], 3)
            self.assertEqual(entry["verified"], 2)

    def test_volume_gaming_lower_win_rate_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = propose_prompt(tmp, "verbose variant")["candidate_id"]
            record_baseline(tmp, verified=8, jobs=8)  # 100% win rate
            # Candidate has 9 wins (> 8) but out of 20 jobs (45% win rate) -> must reject.
            report = promote_after_replay(tmp, candidate, [True] * 9 + [False] * 11)
            self.assertFalse(report["promoted"])
            self.assertEqual(report["candidate_wins"], 9)
            self.assertEqual(report["baseline_wins"], 8)
            self.assertLess(report["candidate_rate"], report["baseline_rate"])


if __name__ == "__main__":
    unittest.main()
