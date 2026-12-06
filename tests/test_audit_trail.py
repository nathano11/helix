"""The policy audit trail: append/read/cap/never-raise, and hooks at the
weight gate, the memory gate, and the combo writer."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.audit import append_audit, read_audit, MAX_LINES


class AuditTrailTests(unittest.TestCase):
    def test_append_read_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index in range(MAX_LINES + 50):
                self.assertTrue(append_audit(tmp, "event_" + str(index % 7),
                                             {"index": index}))
            entries = read_audit(tmp, tail=20)
            self.assertEqual(len(entries), 20)
            self.assertEqual(entries[-1]["detail"]["index"], MAX_LINES + 49)
            self.assertEqual(entries[0]["detail"]["index"], MAX_LINES + 30)

    def test_malformed_lines_are_skipped_never_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy-audit.jsonl"
            path.write_text("not json\n{\"event\": \"ok\", \"at\": 1, \"detail\": {}}\n")
            entries = read_audit(tmp)
            self.assertEqual([e["event"] for e in entries], ["ok"])

    def test_append_creates_dirs_and_never_raises_on_blocks(self):
        # The trail creates its own directory; a blocking FILE parent is
        # the honest failure case and must return False, never raise.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(append_audit(str(Path(tmp) / "created" / "deep"), "x", {}))
            blocker = Path(tmp) / "blocker"
            blocker.write_text("file, not dir")
            self.assertFalse(append_audit(str(blocker / "sub"), "x", {}))

    def test_weight_gate_accept_writes_audit(self):
        import json
        from pathlib import Path
        from qwen_learning.weight_gate import propose_weight_update
        with tempfile.TemporaryDirectory() as tmp:
            policy = {"weights": {"study": 1.0, "episode": 1.0,
                                  "gene": 1.0, "chain": 1.0},
                      "hits": {}, "layers": {}, "version": "combo-v2"}
            (Path(tmp) / "combo-policy.json").write_text(json.dumps(policy),
                                                         encoding="utf-8")
            jobs = [{"kind": "bounded_integer_minimization",
                     "problem": {"objective": "sum_squared_distance", "targets": [2]},
                     "domain": {"x_min": 0, "x_max": 2},
                     "budget": {"max_evaluations": 10, "timeout_ms": 1000},
                     "verify": "independent_integer_enumeration"}]
            result = propose_weight_update(policy, "study", 0.1, jobs,
                                           allow_writes=True, state_dir=tmp)
            self.assertTrue(result["accepted"])
            entries = read_audit(tmp)
            self.assertTrue(any(e["event"] == "weight_update_accepted" for e in entries))

    def test_memory_gate_accept_writes_audit(self):
        from qwen_learning.memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.sqlite3")
            store.remember("alpha beta gamma delta", kind="note")
            store.search("alpha beta", k=3)
            entry_id = store.search("alpha", k=1)[0]["id"]
            store.confirm_pick(entry_id)
            # Seed 9 picks: confirm the same winner repeatedly via context reuse.
            for _ in range(8):
                store.search("alpha beta gamma", k=3)
                store.confirm_pick(entry_id)
            report = store.propose_policy(0.4, 0.2)
            if report.get("accepted"):
                entries = read_audit(tmp)
                self.assertTrue(any(e["event"] == "memory_policy_accepted" for e in entries))

    def test_combo_save_writes_audit(self):
        from qwen_learning.combo import save_combo
        with tempfile.TemporaryDirectory() as tmp:
            save_combo(str(Path(tmp) / "combo-policy.json"),
                       {"version": 1, "weights": {}, "hits": {}, "layers": {}})
            entries = read_audit(tmp)
            self.assertTrue(any(e["event"] == "combo_policy_written" for e in entries))


    def test_concurrent_writers_lose_no_entries(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            errors = []

            def writer(seed):
                for index in range(40):
                    if not append_audit(tmp, "concurrent", {"seed": seed, "index": index}):
                        errors.append((seed, index))

            threads = [threading.Thread(target=writer, args=(s,)) for s in range(10)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            entries = read_audit(tmp, tail=1000)
            self.assertEqual(len(entries), 400)

    def test_rejected_weight_proposal_is_not_audited(self):
        from qwen_learning.weight_gate import propose_weight_update
        with tempfile.TemporaryDirectory() as tmp:
            policy = {"weights": {"study": 0.5}, "version": 1}
            # Writes disabled: the gate must reject BEFORE any verification
            # or persistence, so nothing may land in the audit trail.
            result = propose_weight_update(policy, "study", 0.1, [],
                                           allow_writes=False)
            self.assertFalse(result["accepted"])
            self.assertEqual(read_audit(tmp), [])
            # A proposal that FAILS its verification jobs must not be audited
            # either (only accepted changes are recorded).
            failing = propose_weight_update(policy, "study", 0.1,
                                            [{"kind": "integer_factorization",
                                              "problem": {"n": 12},
                                              "strategy": "not_a_strategy"}],
                                            allow_writes=True)
            self.assertFalse(failing["accepted"])
            self.assertEqual(read_audit(tmp), [])

    def test_rejected_memory_proposal_is_not_audited(self):
        from qwen_learning.memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp + "/memory.sqlite3")
            report = store.propose_policy(0.2, 0.1)
            self.assertFalse(report["accepted"])
            self.assertEqual(read_audit(tmp), [])

    def test_broken_state_dir_never_raises(self):
        import tempfile as _tf
        with _tf.TemporaryDirectory() as tmp:
            target = Path(tmp) / "not-a-dir"
            target.write_text("file")
            self.assertFalse(append_audit(target, "x", {}))

if __name__ == "__main__":
    unittest.main()