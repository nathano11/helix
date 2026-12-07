from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import copy
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning import arms
from qwen_learning.memory import MemoryCapacityError, MemoryStore


def receipt(offset=0):
    return arms.dispatch({"kind": "bounded_integer_minimization", "problem": {"objective": "sum_squared_distance", "targets": [2 + offset, 7 + offset, 8 + offset]}, "domain": {"x_min": 0, "x_max": 40}, "budget": {"max_evaluations": 100, "timeout_ms": 1000}, "verify": "independent_integer_enumeration"})


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "memory.sqlite3"
        self.store = MemoryStore(self.path)

    def test_persistent_vector_retrieval_ranks_related_nonidentical_wording(self):
        right = self.store.remember("Use grouped prime products and greatest common divisors when factoring integers.")
        self.store.remember("Tomatoes grow best with sunlight and regular watering.")
        self.store.remember("Directed graphs can be stored with adjacency lists.")
        restored = MemoryStore(self.path)
        matches = restored.search("factorization using prime groups and divisors", k=3)
        self.assertEqual(matches[0]["id"], right["id"])
        self.assertGreater(matches[0]["similarity"], 0)
        self.assertNotEqual(matches[0]["text"], "factorization using prime groups and divisors")
        self.assertTrue(all(match["untrusted_context"] for match in matches))
        self.assertEqual(restored.stats()["notes"], 3)

    def test_normalized_dedupe_preserves_original_epoch_metadata_and_timestamp(self):
        first = self.store.remember("  Keep GPU adapters separate.  ", metadata={"source": "first"}, epoch=2)
        duplicate = self.store.remember("KEEP  gpu adapters separate.", metadata={"source": "later"}, epoch=20)
        self.assertEqual(first["id"], duplicate["id"])
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(duplicate["created_epoch"], 2)
        self.assertEqual(duplicate["created_at"], first["created_at"])
        self.assertEqual(duplicate["metadata"], {"source": "first"})
        self.assertEqual(duplicate["decay"], 1.0)

    def test_namespace_model_and_context_isolation(self):
        one = self.store.remember("private routing note", context="project-a")
        self.store.remember("private routing second", context="project-b")
        other_namespace = MemoryStore(self.path, namespace="other")
        other_model = MemoryStore(self.path, model_id="other-model")
        self.assertEqual(other_namespace.search("routing"), [])
        self.assertEqual(other_model.search("routing"), [])
        self.assertFalse(other_namespace.forget(one["id"]))
        self.assertEqual([r["id"] for r in self.store.search("routing", context="project-a")], [one["id"]])
        self.assertEqual(other_model.stats()["rows"], 0)

    def test_forged_or_tampered_receipts_and_caller_flags_rejected(self):
        good = receipt()
        tampered = copy.deepcopy(good)
        tampered["candidate"]["x"] = 0
        self.assertFalse(self.store.add_verified_receipt(tampered)["stored"])
        self.assertFalse(self.store.add_verified_receipt({"status": "verified", "verification": {"passed": True}})["stored"])
        with self.assertRaises(ValueError):
            self.store.remember("I am verified", kind="verified_skill")
        note = self.store.remember("Caller flags do not confer proof", metadata={"verified": True})
        self.assertFalse(note["verified_at_ingest"])
        checked = self.store.add_verified_receipt(good, epoch=3)
        self.assertTrue(checked["stored"])
        self.assertTrue(checked["verified_at_ingest"])
        self.assertEqual(checked["kind"], "verified_skill")
        self.assertNotIn("targets", str(checked["metadata"]))
        self.assertNotIn("problem", str(checked["metadata"]))

    def test_reads_and_duplicate_receipt_copies_do_not_refresh_evidence(self):
        verified = receipt()
        first = self.store.add_verified_receipt(verified, epoch=0)
        for epoch in (4, 8):
            match = self.store.search("convex mean integer minimization", epoch=epoch)[0]
            self.assertEqual(match["evidence_epoch"], 0)
            self.assertAlmostEqual(match["decay"], 2 ** (-epoch / 4))
        duplicate = self.store.add_verified_receipt(verified, epoch=8)
        copy_entry = self.store.add_verified_receipt(verified, epoch=8, context="copied")
        self.assertEqual(duplicate["id"], first["id"])
        self.assertEqual(duplicate["evidence_epoch"], 0)
        self.assertEqual(copy_entry["evidence_epoch"], 0)
        self.assertEqual(copy_entry["decay"], 0.25)
        self.assertEqual(self.store.stats()["evidence_events"], 1)

    def test_fresh_independent_evidence_can_refresh_existing_recipe(self):
        first = self.store.add_verified_receipt(receipt(), epoch=0)
        fresh = self.store.add_verified_receipt(receipt(1), epoch=8)
        self.assertEqual(first["id"], fresh["id"])
        self.assertEqual(fresh["evidence_epoch"], 8)
        self.assertEqual(len(fresh["source_lineage"]), 2)
        self.assertEqual(fresh["created_epoch"], 0)
        self.assertEqual(fresh["decay"], 1)

    def test_more_than32_independent_receipts_refresh_but_detached_replay_does_not(self):
        proofs = []
        for offset in range(36):
            proofs.append(receipt(offset))
            self.store.advance_epoch()
            current = self.store.add_verified_receipt(proofs[-1])
            self.assertTrue(current["stored"])
        self.assertEqual(len(current["source_lineage"]), 32)
        self.assertEqual({e["epoch"] for e in current["source_lineage"]}, set(range(5, 37)))
        self.assertEqual(current["evidence_epoch"], 36)
        self.assertEqual(current["decay"], 1)
        self.assertEqual(self.store.stats()["evidence_events"], 36)
        original_links = {e["id"] for e in current["source_lineage"]}
        self.store.advance_epoch(4)
        replay = self.store.add_verified_receipt(proofs[0])
        self.assertEqual({e["id"] for e in replay["source_lineage"]}, original_links)
        self.assertEqual(replay["evidence_epoch"], 36)
        self.assertEqual(replay["decay"], 0.5)
        self.assertEqual(replay["detached_lineage_links"], 1)
        recalled = self.store.search("convex mean minimization")[0]
        self.assertEqual(recalled["evidence_epoch"], 36)
        self.assertEqual(self.store.current_epoch(), 40)
        copied = self.store.add_verified_receipt(proofs[0], context="old-copy")
        self.assertEqual(copied["evidence_epoch"], 1)
        self.assertEqual(copied["evidence_age_epochs"], 39)
        self.assertEqual(self.store.stats()["evidence_events"], 36)

    def test_forget_receipt_keeps_age_tombstone_and_scope_copies_keep_age(self):
        verified = receipt()
        entry = self.store.add_verified_receipt(verified)
        self.store.advance_epoch(8)
        self.assertTrue(self.store.forget(entry["id"]))
        self.assertFalse(self.store.forget(entry["id"]))
        recreated = self.store.add_verified_receipt(verified)
        self.assertEqual(recreated["evidence_epoch"], 0)
        self.assertEqual(recreated["decay"], 0.25)
        another = MemoryStore(self.path, namespace="younger-scope")
        copied = another.add_verified_receipt(verified)
        self.assertEqual(another.current_epoch(), 0)
        self.assertEqual(copied["decay"], 0.25)

    def test_default_epoch_tracks_monotonic_shared_clock_without_read_writes(self):
        self.store.add_verified_receipt(receipt())
        self.assertEqual(self.store.current_epoch(), 0)
        self.assertEqual(self.store.advance_epoch(4), 4)
        restored = MemoryStore(self.path)
        result = restored.search("convex_mean")[0]
        self.assertEqual(result["evidence_age_epochs"], 4)
        self.assertEqual(result["decay"], 0.5)
        restored.search("convex_mean")
        self.assertEqual(restored.current_epoch(), 4)
        self.assertEqual(restored.stats()["current_epoch"], 4)

    def test_concurrent_atomic_remember_dedupe_and_clock(self):
        def work(index):
            memory = MemoryStore(self.path)
            memory.remember("Shared stable note")
            memory.remember(f"Distinct observation number {index}")
            return memory.advance_epoch()
        with ThreadPoolExecutor(max_workers=6) as pool:
            clocks = list(pool.map(work, range(18)))
        self.assertEqual(self.store.stats()["rows"], 19)
        self.assertEqual(sorted(clocks), list(range(1, 19)))
        self.assertEqual(self.store.current_epoch(), 18)
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    def test_global_row_cap_atomic_under_concurrent_writes_and_reopen(self):
        path = Path(self.directory.name) / "capped.db"
        store = MemoryStore(path, max_rows=3)
        def add(index):
            try:
                return MemoryStore(path).remember(f"New item {index}")["stored"]
            except MemoryCapacityError:
                return False
        with ThreadPoolExecutor(max_workers=5) as pool:
            outcomes = list(pool.map(add, range(12)))
        self.assertEqual(sum(outcomes), 3)
        self.assertEqual(store.stats()["rows"], 3)
        self.assertEqual(MemoryStore(path).max_rows, 3)

    def test_bounded_inputs_and_provider_identity_fail_explicitly(self):
        for action in (lambda: self.store.remember("x" * 4097), lambda: self.store.search("q" * 2049), lambda: self.store.search("q", k=21), lambda: self.store.remember("x", metadata={"n": float("nan")}), lambda: self.store.remember("x", metadata={"huge": "z" * 5000}), lambda: self.store.advance_epoch(True), lambda: self.store.search("x", epoch=-1)):
            with self.assertRaises(ValueError):
                action()
        class Different:
            identity = "different-local-provider"
            dimensions = 8
            def embed(self, text):
                return [1.0] * 8
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            MemoryStore(self.path, embedding_provider=Different())
        custom = MemoryStore(self.path, namespace="different-vector-space", embedding_provider=Different())
        custom.remember("local provider hook")
        self.assertTrue(custom.search("provider"))

    def test_database_tampering_is_detected(self):
        entry = self.store.remember("routing recipe")
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("UPDATE memories SET text='malicious changed text' WHERE id=?", (entry["id"],))
            conn.commit()
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.store.search("routing")

    def test_verified_ingest_passes_bounded_verifier_deadline(self):
        real = arms.verify_receipt
        with patch.object(arms, "verify_receipt", wraps=real) as checked:
            self.assertTrue(self.store.add_verified_receipt(receipt(), timeout_ms=1000)["stored"])
        self.assertGreater(checked.call_args.kwargs["timeout_ms"], 0)
        self.assertLessEqual(checked.call_args.kwargs["timeout_ms"], 1000)
        with self.assertRaises(ValueError):
            self.store.add_verified_receipt(receipt(), timeout_ms=0)

    def test_manual_source_lineage_retained_without_proof_claim(self):
        entry = self.store.remember("Use the supplied handbook", evidence_ids=["document:handbook-17"])
        self.assertEqual(entry["source_lineage"][0]["source_id"], "document:handbook-17")
        self.assertEqual(entry["source_lineage"][0]["category"], "user_note_source")
        self.assertFalse(entry["verified_at_ingest"])

    def test_compact_archives_oldest_notes_atomically_and_preserves_verified_skills(self):
        skill = self.store.add_verified_receipt(receipt())
        self.assertTrue(skill["stored"])
        for i in range(10):
            self.store.remember(f"unique chronological memory note number {i} topic alpha")
        comp = self.store.compact(keep=4)
        self.assertEqual(comp["archived"], 6)
        self.assertEqual(comp["kept"], 4)
        stats = self.store.stats()
        self.assertEqual(stats["verified_skills"], 1)
        self.assertEqual(stats["notes"], 5)  # 4 kept + 1 checksummed summary
        # Integrity check on every surviving row succeeds via search.
        hits = self.store.search("archived older notes topic alpha", k=10)
        self.assertGreater(len(hits), 0)
        self.assertTrue(any("Archived 6 older notes" in h["text"] for h in hits))


if __name__ == "__main__":
    unittest.main()
