"""Peer conversations, the neverending mode, and the autopilot."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.agent import GoalStore
from qwen_learning.peer import _extract_reply, converse, send_message
from qwen_learning.sentinel import Autopilot, Sentinel, load_conversation


class PeerTests(unittest.TestCase):
    def test_converse_validates(self):
        with self.assertRaises(ValueError):
            converse("ftp://nope", "t", "seed")
        with self.assertRaises(ValueError):
            converse("http://x", "t", "   ")

    def test_converse_handles_unreachable_peer(self):
        result = converse("http://127.0.0.1:1", "t", "seed", max_turns=2)
        self.assertFalse(result["completed"])
        self.assertEqual(result["transcript"][0]["status"], 0)

    def test_extract_reply_variants(self):
        self.assertEqual(_extract_reply({"reply": "hello"}), "hello")
        self.assertEqual(_extract_reply({"choices": [{"message": {"content": "hi"}}]}), "hi")
        self.assertEqual(_extract_reply({"command_result": {"a": 1}}), '{"a": 1}')

    def test_send_message_bounds(self):
        result = send_message("http://127.0.0.1:1", "t", [{"role": "user", "content": "x"}],
                              timeout=2)
        self.assertIn("error", result["payload"])


class SentinelTests(unittest.TestCase):
    def test_step_rolls_the_conversation_and_notes_verified_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = []

            def chat(messages):
                return {"choices": [{"message": {"content": "the job was verified, good"}}]}

            sentinel = Sentinel(tmp, chat, lambda text: notes.append(text))
            result = sentinel.step()
            self.assertEqual(result["cycle"], 1)
            self.assertEqual(result["notes"], ["verified"])
            self.assertEqual(len(notes), 1)
            self.assertEqual(len(load_conversation(tmp)), 1)
            self.assertEqual(sentinel.status()["context_turns"], 1)

    def test_autopilot_runs_the_verified_job_until_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = []
            goal = {"objective": "factor a known semiprime"}
            job = {"kind": "integer_factorization",
                   "problem": {"n": 10007 * 10009},
                   "budget": {"max_evaluations": 200_000, "timeout_ms": 5_000},
                   "verify": "independent_prime_product"}
            autopilot = Autopilot(tmp, lambda m: {"choices": []},
                                  lambda text: notes.append(text),
                                  goal=goal, job=job, cycle_seconds=1)
            result = autopilot.step()
            self.assertTrue(result["dispatch"])
            self.assertEqual(result["status"], "verified")
            self.assertTrue(autopilot.completed)
            self.assertTrue(autopilot.verified)
            self.assertEqual(notes, ["Autopilot verified the task: " + json.dumps(
                {"factors": sorted([10007, 10009])})])

    def test_budget_aware_window_keeps_turns_until_full(self):
        # With a large model window the old 64-turn cap no longer applies:
        # many turns stay in the conversation, and only an overflowing
        # window drops the oldest turns.
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict("os.environ",
                                 {"HELIX_MODEL_MAX_CONTEXT_TOKENS": "1000000"}):
                sentinel = Sentinel(tmp, lambda m: {"choices": []}, None)
                for _ in range(80):
                    sentinel.step()
                turns = load_conversation(tmp)
                # 80 assistant turns all fit a 1M-token window (roughly
                # 20k tokens), so none were dropped.
                self.assertEqual(len(turns), 80)
            with mock.patch.dict("os.environ",
                                 {"HELIX_MODEL_MAX_CONTEXT_TOKENS": "4096"}):
                def chat_filling(m):
                    return {"choices": [{"message": {"content": "x" * 800}}]}
                sentinel2 = Sentinel(tmp, chat_filling, None)
                for _ in range(20):
                    sentinel2.step()
                turns2 = load_conversation(tmp)
                # 20 turns of ~200 tokens exceed the 4k window's fill;
                # the oldest turns were dropped by the budget, not a
                # fixed turn count.
                self.assertLess(len(turns2), 20)

    def test_autopilot_status_carries_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            autopilot = Autopilot(tmp, lambda m: {"choices": []}, None,
                                  goal={"objective": "x"}, job=None)
            status = autopilot.status()
            self.assertEqual(status["goal"], "x")
            self.assertFalse(status["running"])


    def test_note_policy_prunes_unused_markers_with_audit(self):
        import os
        from unittest import mock
        from qwen_learning.audit import read_audit
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "note-policy.json").write_text(json.dumps({
                "active": ["verified", "goal", "learned"],
                "markers": {"verified": {"noted": 8}},
                "note_ids": {"verified": ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"]}}))
            (Path(tmp) / "memory-picks.jsonl").write_text("")

            def chat_fn(messages):
                return {"choices": [{"message": {"content": "verified! something happened"}}]}

            with mock.patch.dict(os.environ, {"HELIX_NOTE_POLICY": "on"}):
                sentinel = Sentinel(tmp, chat_fn, None)
                sentinel.cycles = 7
                sentinel.step()  # cycles -> 8: the prune pass runs
            data = json.loads((Path(tmp) / "note-policy.json").read_text())
            self.assertNotIn("verified", data["active"])
            entries = read_audit(tmp)
            self.assertTrue(any(e["event"] == "note_policy_pruned"
                                and e["detail"]["marker"] == "verified" for e in entries))

    def test_note_policy_off_keeps_keyword_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            def chat_fn(messages):
                return {"choices": [{"message": {"content": "verified result"}}]}
            notes_seen = []
            sentinel = Sentinel(tmp, chat_fn,
                                lambda note: notes_seen.append(note))
            sentinel.step()
            self.assertTrue(any("verified" in n for n in notes_seen))
            self.assertFalse((Path(tmp) / "note-policy.json").exists())

class NotePolicyTests(unittest.TestCase):
    def _sentinel(self, tmp, reply_content="verified result"):
        def chat_fn(messages):
            return {"choices": [{"message": {"content": reply_content}}]}

        def note_fn(text):
            return {"id": "note-" + str(abs(hash(text)) % 10**6)}

        return Sentinel(tmp, chat_fn, note_fn)

    def test_hostile_note_policy_file_never_crashes_the_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "note-policy.json").write_text(json.dumps(
                {"markers": {"verified": 42}, "note_ids": {"verified": 42},
                 "active": ["verified", "goal", "learned"]}))
            with mock.patch.dict("os.environ", {"HELIX_NOTE_POLICY": "on"}):
                sentinel = self._sentinel(tmp)
                report = sentinel.step()
                self.assertIn("cycle", report)
                # After the hostile cell, the marker still notes: normalized.
                payload = json.loads((Path(tmp) / "note-policy.json").read_text())
                cell = payload["markers"]["verified"]
                self.assertIsInstance(cell, dict)
                self.assertGreaterEqual(cell["noted"], 1)

    def test_note_policy_off_is_exact_keyword_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict("os.environ", {}, clear=True):
                sentinel = self._sentinel(tmp)
                report = sentinel.step()
                self.assertEqual(report["notes"], ["verified"])
                self.assertFalse((Path(tmp) / "note-policy.json").exists())

    def test_prune_is_measured_and_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "note-policy.json").write_text(json.dumps(
                {"markers": {"goal": {"noted": 8}},
                 "note_ids": {"goal": ["n1", "n2"]},
                 "active": ["goal", "learned"]}))
            sentinel = Sentinel(tmp, lambda m: {"choices": []}, None)
            sentinel.cycles = 7  # the 8th cycle just completed
            with mock.patch.dict("os.environ", {"HELIX_NOTE_POLICY": "on"}):
                sentinel._note_policy_cycle()
            payload = json.loads((Path(tmp) / "note-policy.json").read_text())
            self.assertEqual(payload["active"], ["learned"])
            from qwen_learning.audit import read_audit
            events = [entry["event"] for entry in read_audit(tmp)]
            self.assertIn("note_policy_pruned", events)

    def test_prune_never_fires_below_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "note-policy.json").write_text(json.dumps(
                {"markers": {"goal": {"noted": 7}},
                 "note_ids": {"goal": ["n1"]},
                 "active": ["goal", "learned"]}))
            sentinel = Sentinel(tmp, lambda m: {"choices": []}, None)
            sentinel.cycles = 7
            with mock.patch.dict("os.environ", {"HELIX_NOTE_POLICY": "on"}):
                sentinel._note_policy_cycle()
            payload = json.loads((Path(tmp) / "note-policy.json").read_text())
            self.assertEqual(payload["active"], ["goal", "learned"])

    def test_empty_trim_and_tracked_window_note_policy_denominator(self):
        from qwen_learning.sentinel import save_conversation
        with tempfile.TemporaryDirectory() as tmp:
            # Oversized turn exceeding budget must trim to [] (never keep all via -0 slice).
            with mock.patch.dict("os.environ", {"HELIX_MODEL_MAX_CONTEXT_TOKENS": "1024"}):
                save_conversation(tmp, [{"role": "assistant", "content": "a" * 10000}])
                self.assertEqual(load_conversation(tmp), [])
            # A healthy marker with 1000 lifetime notes and 100% pick rate on its
            # tracked 64-ID window must NOT be falsely pruned.
            ids = [f"n{i}" for i in range(64)]
            (Path(tmp) / "note-policy.json").write_text(json.dumps({
                "markers": {"verified": {"noted": 1000}},
                "note_ids": {"verified": ids},
                "active": ["verified", "goal"],
            }))
            (Path(tmp) / "memory-picks.jsonl").write_text(
                "\n".join(json.dumps({"winner": nid}) for nid in ids[:20]) + "\n"
            )
            sentinel = Sentinel(tmp, lambda m: {"choices": []}, None)
            sentinel.cycles = 7
            with mock.patch.dict("os.environ", {"HELIX_NOTE_POLICY": "on"}):
                sentinel._note_policy_cycle()
            payload = json.loads((Path(tmp) / "note-policy.json").read_text())
            self.assertIn("verified", payload["active"])

if __name__ == "__main__":
    unittest.main()
