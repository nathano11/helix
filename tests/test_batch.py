import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from qwen_learning import arms
from qwen_learning.learning import StrategyLearner
from qwen_learning.memory import MemoryStore
from qwen_learning.workflow import BatchConsolidationError, Workflow


def make_job(index=0):
    return {"kind": "bounded_integer_minimization",
            "problem": {"objective": "sum_squared_distance", "targets": [47+index, 132-index, 29+2*index]},
            "domain": {"x_min": 0, "x_max": 200},
            "budget": {"max_evaluations": 201, "timeout_ms": 1000},
            "verify": "independent_integer_enumeration"}


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_batch_matches_immediate_choices_weights_checks_and_memory(self):
        jobs = [make_job(i) for i in range(8)]
        immediate, batched = Workflow(self.root / "immediate"), Workflow(self.root / "batched")
        original = arms.verify_receipt
        with patch("qwen_learning.arms.verify_receipt", wraps=original) as verifier:
            singles = [immediate.run_job(job) for job in jobs]
            immediate_checks = verifier.call_count
        with patch("qwen_learning.arms.verify_receipt", wraps=original) as verifier:
            result = batched.run_batch(jobs)
            self.assertEqual(verifier.call_count, immediate_checks)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["background_work"])
        self.assertEqual([row["selection"]["strategy"] for row in singles],
                         [row["selection"]["strategy"] for row in result["results"]])
        for expected, actual, job in zip(singles, result["results"], jobs):
            self.assertEqual(expected["receipt"]["candidate"], actual["receipt"]["candidate"])
            self.assertEqual(actual["receipt"]["job"], job)
            self.assertEqual(actual["persistence"]["status"], "committed")
        before, after = immediate.learner.snapshot(), batched.learner.snapshot()
        self.assertEqual(before["seen"], after["seen"])
        self.assertEqual(before["revision"], after["revision"])
        for context, strategies in before["contexts"].items():
            for strategy, record in strategies.items():
                compare = after["contexts"][context][strategy]
                for key in ("observations", "utility", "weight", "verified_evaluations", "baseline_evaluations", "metric"):
                    self.assertEqual(record[key], compare[key])
        for key in ("rows", "evidence_events", "current_epoch"):
            self.assertEqual(immediate.memory.stats()[key], batched.memory.stats()[key])
        bundle = json.loads(Path(result["blocks"][0]["receipt_path"]).read_text())
        self.assertEqual(bundle["status"], "committed")
        self.assertEqual(len(bundle["results"]), len(jobs))

    def test_learner_pending_read_isolation_and_abort(self):
        folder = self.root / "learner"
        learner, reader = StrategyLearner(folder), StrategyLearner(folder)
        choices = ["enumerate", "convex_mean"]
        with learner.consolidation() as report:
            for i in range(3):
                job = make_job(i)
                self.assertTrue(learner.observe("math", arms.dispatch(job, strategy="convex_mean"))["updated"])
            self.assertEqual(learner.choose("math", choices, baseline="enumerate")["strategy"], "convex_mean")
            self.assertEqual(reader.choose("math", choices, baseline="enumerate", read_only=True)["strategy"], "enumerate")
            self.assertEqual(report["status"], "pending")
        self.assertEqual(report["status"], "committed")
        self.assertEqual(reader.choose("math", choices, baseline="enumerate", read_only=True)["strategy"], "convex_mean")
        snapshot = learner.snapshot()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with learner.consolidation() as aborted:
                job = make_job(50)
                learner.observe("math", arms.dispatch(job, strategy="convex_mean"))
                learner.schedule_task("math")
                raise RuntimeError("abort")
        self.assertEqual(aborted["status"], "discarded")
        self.assertEqual(snapshot, learner.snapshot())
        self.assertTrue(learner.schedule_task("math")["audit_due"])

    def test_memory_pending_read_isolation_and_rollback(self):
        path = self.root / "memory.sqlite3"
        store, reader = MemoryStore(path), MemoryStore(path)
        receipt = arms.dispatch(make_job(), strategy="convex_mean")
        with store.consolidation() as report:
            epoch = store.advance_epoch()
            self.assertTrue(store.add_verified_receipt(receipt, epoch=epoch)["stored"])
            self.assertEqual(store.stats()["rows"], 1)
            self.assertEqual(reader.stats()["rows"], 0)
            self.assertEqual(reader.current_epoch(), 0)
        self.assertEqual(report["status"], "committed")
        self.assertEqual(reader.current_epoch(), 1)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with store.consolidation() as aborted:
                store.advance_epoch()
                store.remember("Only pending in this transaction")
                raise RuntimeError("abort")
        self.assertEqual(aborted["status"], "discarded")
        self.assertEqual(reader.current_epoch(), 1)
        self.assertEqual(reader.stats()["rows"], 1)

    def test_prepared_bundle_survives_failed_final_publication(self):
        work = Workflow(self.root / "pending")
        real_write = work._write_batch_bundle
        calls = 0
        def failing(path, value):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated final publication failure")
            return real_write(path, value)
        with patch.object(work, "_write_batch_bundle", side_effect=failing):
            with self.assertRaises(BatchConsolidationError) as caught:
                work.run_batch([make_job(i) for i in range(3)])
        report = caught.exception.report
        self.assertTrue(report["partial_commit_possible"])
        self.assertEqual(report["policy"]["status"], "committed")
        self.assertEqual(report["memory"]["status"], "committed")
        pending = json.loads(Path(report["prepared_receipt_path"]).read_text())
        self.assertEqual(pending["status"], "prepared")
        self.assertTrue(all(row["persistence"]["status"] == "pending" for row in pending["results"]))
        self.assertEqual(work.learner.snapshot()["revision"], 6)

    def test_failed_preparation_discards_weights_memory_and_clock(self):
        work = Workflow(self.root / "abort")
        with patch.object(work, "_write_batch_bundle", side_effect=OSError("disk full")):
            with self.assertRaises(BatchConsolidationError) as caught:
                work.run_batch([make_job(i) for i in range(3)])
        report = caught.exception.report
        self.assertFalse(report["partial_commit_possible"])
        self.assertIsNone(report["prepared_receipt_path"])
        self.assertEqual(report["policy"]["status"], "discarded")
        self.assertEqual(report["memory"]["status"], "discarded")
        self.assertEqual(work.learner.snapshot()["revision"], 0)
        self.assertEqual(work.memory.current_epoch(), 0)
        self.assertEqual(work.memory.stats()["rows"], 0)

    def test_prior_completed_blocks_remain_when_later_block_fails(self):
        work = Workflow(self.root / "partial")
        real_write, count = work._write_batch_bundle, 0
        def failing(path, value):
            nonlocal count
            count += 1
            if count == 3:
                raise OSError("second block preparation failed")
            return real_write(path, value)
        with patch.object(work, "_write_batch_bundle", side_effect=failing):
            with self.assertRaises(BatchConsolidationError) as caught:
                work.run_batch([make_job(i) for i in range(4)], batch_size=2)
        report = caught.exception.report
        self.assertEqual(len(report["completed_blocks"]), 1)
        self.assertEqual(work.learner.snapshot()["revision"], 4)
        self.assertEqual(work.memory.current_epoch(), 2)

    def test_holdout_has_no_learning_memory_or_schedule_writes(self):
        folder = self.root / "holdout"
        work = Workflow(folder)
        jobs = [make_job(i) for i in range(3)]
        result = work.run_batch(jobs, phase="holdout", persist=False)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["learning_enabled"])
        self.assertFalse(folder.exists())
        result = work.run_batch(jobs, phase="holdout", persist=True)
        self.assertTrue((folder / "batch_receipts").is_dir())
        self.assertFalse((folder / "learner").exists())
        self.assertFalse((folder / "memory.sqlite3").exists())
        self.assertTrue(all(not row["learning"]["updated"] and not row["memory_updates"] for row in result["results"]))

    def test_existing_holdout_policy_and_memory_bytes_do_not_change(self):
        work = Workflow(self.root / "trained")
        work.run_batch([make_job(i) for i in range(3)])
        state_path = work.learner.path
        before = state_path.read_bytes()
        epoch, events = work.memory.current_epoch(), work.memory.stats()["evidence_events"]
        work.run_batch([make_job(i) for i in range(80, 84)], phase="holdout")
        self.assertEqual(state_path.read_bytes(), before)
        self.assertEqual(work.memory.current_epoch(), epoch)
        self.assertEqual(work.memory.stats()["evidence_events"], events)

    def test_all_bundle_flushes_are_in_returned_wall_time(self):
        work = Workflow(self.root / "timing")
        real_write = work._write_batch_bundle
        def slow(path, value):
            time.sleep(.01)
            return real_write(path, value)
        with patch.object(work, "_write_batch_bundle", side_effect=slow):
            result = work.run_batch([make_job(), make_job(1)], phase="holdout", batch_size=1)
        self.assertGreaterEqual(result["cost"]["flush_ms"], 40)
        self.assertGreaterEqual(result["cost"]["total_elapsed_ms"], result["cost"]["execution_ms"] + result["cost"]["flush_ms"])

    def test_bounds_and_invalid_jobs_fail_before_any_write(self):
        work = Workflow(self.root / "invalid")
        for jobs, kwargs in [([], {}), ([make_job()]*129, {}), ([make_job()], {"batch_size": True}),
                             ([make_job()], {"batch_size": 33}), ([make_job()], {"phase": "holdout", "explore": True}),
                             ([{"kind": "bad"}], {})]:
            with self.assertRaises(ValueError):
                work.run_batch(jobs, **kwargs)
        self.assertFalse(work.state_dir.exists())


if __name__ == "__main__":
    unittest.main()
