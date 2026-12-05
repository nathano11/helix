"""Cross-module evidence, bounded branching and service API regressions."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_learning.arms import dispatch
from qwen_learning.demo import make_job
from qwen_learning.evaluation import pattern_job
from qwen_learning.memory import MemoryStore
from qwen_learning.organism import OrganismRunner
from qwen_learning.service import ServiceApp
from qwen_learning.workflow import Workflow


class ProposalClient:
    model = "harness-test-double"
    base_url = "http://127.0.0.1:8091"

    def __init__(self, job=None):
        self.job = job
        self.messages = []

    def chat(self, messages, **settings):
        self.messages.append(copy.deepcopy(messages))
        if self.job is None:
            return {"choices": [{"finish_reason": "stop", "message": {"content": "Hello."}}]}
        return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{
            "id": "harness-call", "type": "function", "function": {
                "name": "solve_" + self.job["kind"], "arguments": json.dumps(self.job)}}]}}]}


class HarnessIntegrationTests(unittest.TestCase):
    @staticmethod
    def request(app, path, payload=None):
        headers = {"Host": "127.0.0.1:8092", "X-Qwen-Token": app.token,
                   "Content-Type": "application/json"}
        method = "GET" if payload is None else "POST"
        status, media, body = app.handle(method, path, headers,
                                        b"" if payload is None else json.dumps(payload).encode())
        return status, json.loads(body)

    def test_recalled_job_cannot_supply_current_pattern_holdout(self):
        task = pattern_job()
        prompt = "2, 4, 6: what might come next? These are my only observations."
        client = ProposalClient(task)
        with tempfile.TemporaryDirectory() as directory:
            work = Workflow(directory, client)
            note = work.memory.remember(prompt + " Historical unrelated job: " + json.dumps(task))
            before = work.memory.stats()
            result = work.run_auto(prompt)
            self.assertEqual(result["status"], "needs_data")
            self.assertFalse(result["arm_deployed"])
            self.assertFalse(result["learning"]["updated"])
            self.assertEqual(work.memory.stats(), before)
            self.assertFalse((Path(directory) / "receipts").exists())
            self.assertFalse((Path(directory) / "learner" / "strategy-state.json").exists())
            sent = client.messages[-1]
            self.assertEqual(sent[-1]["content"], prompt)
            self.assertEqual(len(sent), 3)
            self.assertIn(note["id"], sent[1]["content"])
            self.assertIn("numeric_pattern_fit", sent[1]["content"])
            self.assertIn("untrusted", sent[1]["content"])

    def test_ordinary_reply_with_memory_does_not_create_new_evidence(self):
        client = ProposalClient()
        with tempfile.TemporaryDirectory() as directory:
            work = Workflow(directory, client)
            work.memory.remember("Hello is a greeting.")
            before = work.memory.stats()
            result = work.run_auto("Hello")
            self.assertEqual(result["status"], "answered")
            self.assertEqual(work.memory.stats(), before)
            self.assertFalse((Path(directory) / "receipts").exists())
            self.assertFalse((Path(directory) / "learner" / "strategy-state.json").exists())

    def test_service_memory_routes_use_real_workflow_property(self):
        with tempfile.TemporaryDirectory() as directory:
            app = ServiceApp(Workflow(directory, ProposalClient()))
            status, stored = self.request(app, "/api/memory/remember", {"text": "Look for an exact factor before estimating."})
            self.assertEqual(status, 200, stored)
            self.assertEqual(stored["entry"]["kind"], "note")
            status, searched = self.request(app, "/api/memory/search", {"query": "exact factor"})
            self.assertEqual(status, 200, searched)
            self.assertEqual(searched["matches"][0]["id"], stored["entry"]["id"])
            status, state = self.request(app, "/api/status")
            self.assertEqual(status, 200, state)
            self.assertEqual(state["memory"]["notes"], 1)
            status, rejected = self.request(app, "/api/memory/remember", {"text": "claim", "kind": "verified_skill"})
            self.assertEqual(status, 400, rejected)
            status, forgotten = self.request(app, "/api/memory/forget", {"id": stored["entry"]["id"]})
            self.assertEqual(status, 200, forgotten)
            self.assertTrue(forgotten["forgotten"])

    def test_recalled_receipt_keeps_original_evidence_age_after_forget_and_readd(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryStore(Path(directory) / "memory.sqlite3")
            epoch = memory.advance_epoch()
            receipt = dispatch(make_job([2, 7, 8]), compare_baseline=False)
            first = memory.add_verified_receipt(receipt, epoch=epoch)
            self.assertTrue(first["stored"])
            memory.advance_epoch(steps=8)
            later = memory.search("bounded integer minimization", k=1)[0]
            self.assertEqual(later["evidence_age_epochs"], 8)
            self.assertAlmostEqual(later["decay"], 0.25)
            self.assertTrue(memory.forget(first["id"]))
            copied = memory.add_verified_receipt(receipt)
            self.assertTrue(copied["stored"])
            self.assertEqual(copied["evidence_epoch"], first["evidence_epoch"])
            self.assertEqual(copied["evidence_age_epochs"], 8)
            forged = copy.deepcopy(receipt)
            forged["candidate"]["x"] = 999
            self.assertFalse(memory.add_verified_receipt(forged)["stored"])

    def test_organism_bounds_deduplicate_equivalent_strategies_and_recertify_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryStore(Path(directory) / "memory.sqlite3")
            runner = OrganismRunner(Path(directory) / "organism", memory)
            options = dict(generations=3, branching=2, max_nodes=7, seed=7, timeout_ms=5000)
            first = runner.run(make_job([2, 7, 8]), **options)
            self.assertEqual(first["status"], "completed")
            self.assertEqual(len(first["nodes"]), 7)
            self.assertEqual(first["champion_candidate"], {"x": 6, "objective": 21})
            unique = [node for node in first["nodes"] if node["status"] != "duplicate"]
            self.assertEqual(len(unique), 2)
            self.assertEqual(first["cost"]["dispatch_calls"], 2)
            for node in first["nodes"]:
                if node["status"] == "duplicate":
                    self.assertFalse(node["certified_this_run"])
                    self.assertIsNone(node["receipt"])
            before = memory.stats()
            second = runner.run(make_job([2, 7, 8]), resume=True, **options)
            self.assertEqual(second["champion_candidate"], {"x": 6, "objective": 21})
            self.assertEqual(second["cost"]["revalidation_calls"], 2)
            self.assertEqual(memory.stats(), before)
            self.assertFalse(second["native_policy_promoted"])
            self.assertFalse(second["strategy_policy_promoted"])

    def test_paused_and_resumed_recipe_tree_matches_uninterrupted_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            job = make_job([2, 7, 8])
            options = dict(generations=3, branching=2, max_nodes=7, seed=31, timeout_ms=5000)
            whole = OrganismRunner(Path(directory) / "whole").run(job, **options)
            runner = OrganismRunner(Path(directory) / "split")
            paused = runner.run(job, stop_after_generation=0, **options)
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(paused["completed_generations"], 1)
            resumed = runner.run(job, resume=True, **options)
            self.assertEqual(resumed["logical_digest"], whole["logical_digest"])

    def test_resume_learns_new_strategies_without_relearning_recovered_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryStore(Path(directory) / "memory.sqlite3")
            runner = OrganismRunner(Path(directory) / "organism", memory)
            job = make_job([2, 7, 8])
            options = dict(generations=3, branching=2, max_nodes=7, seed=31, timeout_ms=5000)
            paused = runner.run(job, stop_after_generation=0, **options)
            self.assertEqual(paused["status"], "paused")
            self.assertEqual(memory.current_epoch(), 1)
            initial = runner.gene_memory.learner.snapshot()
            initial_stats = next(iter(initial["contexts"].values()))
            self.assertEqual(initial_stats["enumerate"]["observations"], 1)
            self.assertNotIn("convex_mean", initial_stats)

            resumed = runner.run(job, resume=True, **options)
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["cost"]["revalidation_calls"], 1)
            self.assertEqual(memory.current_epoch(), 3)
            learned = runner.gene_memory.learner.snapshot()
            stats = next(iter(learned["contexts"].values()))
            self.assertEqual(stats["enumerate"]["observations"], 1)
            self.assertEqual(stats["convex_mean"]["observations"], 1)

            runner.run(job, resume=True, **options)
            self.assertEqual(memory.current_epoch(), 3)
            self.assertEqual(runner.gene_memory.learner.snapshot(), learned)

    def test_failed_independent_recheck_cannot_win_or_enter_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = MemoryStore(Path(directory) / "memory.sqlite3")
            runner = OrganismRunner(Path(directory) / "organism", memory)
            with patch("qwen_learning.arms.verify_receipt", return_value=False):
                result = runner.run(make_job([2, 7, 8]), generations=1, max_nodes=1)
            self.assertIsNone(result["champion_candidate"])
            self.assertFalse(result["nodes"][0]["certified_this_run"])
            self.assertEqual(memory.stats()["verified_skills"], 0)

    def test_service_can_run_small_real_organism_without_model_call(self):
        client = ProposalClient()
        with tempfile.TemporaryDirectory() as directory:
            app = ServiceApp(Workflow(directory, client))
            status, result = self.request(app, "/api/organism", {
                "job": make_job([2, 7, 8]), "generations": 1, "branching": 1,
                "max_nodes": 1, "seed": 0, "timeout_ms": 5000})
            self.assertEqual(status, 200, result)
            self.assertEqual(result["champion_candidate"], {"x": 6, "objective": 21})
            self.assertEqual(client.messages, [])

    def test_service_organism_and_task_routes_share_authenticated_strategy_learning(self):
        training = ([2, 7, 8], [1, 5, 9], [3, 6, 10])
        for source in ("organism", "task"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                client = ProposalClient()
                workflow = Workflow(directory, client)
                app = ServiceApp(workflow)
                for targets in training:
                    if source == "organism":
                        status, result = self.request(app, "/api/organism", {
                            "job": make_job(list(targets)), "generations": 2, "max_nodes": 3,
                            "seed": 0, "timeout_ms": 5000})
                        self.assertEqual(status, 200, result)
                        self.assertEqual(result["status"], "completed")
                    else:
                        status, result = self.request(app, "/api/job", {"job": make_job(list(targets))})
                        self.assertEqual(status, 200, result)
                        self.assertEqual(result["receipt"]["status"], "verified")
                heldout = make_job([4, 8, 12])
                if source == "organism":
                    before = workflow.learner.snapshot()
                    result = workflow.run_job(heldout, learn=False)
                    self.assertEqual(result["selection"]["mode"], "learned")
                    self.assertEqual(result["selection"]["strategy"], "convex_mean")
                    self.assertEqual(result["receipt"]["arm"]["strategy"], "convex_mean")
                    self.assertEqual(workflow.learner.snapshot(), before)
                else:
                    status, result = self.request(app, "/api/organism", {
                        "job": heldout, "generations": 2, "max_nodes": 3,
                        "seed": 0, "timeout_ms": 5000})
                    self.assertEqual(status, 200, result)
                    self.assertEqual(result["gene_selection"]["strategy"], "convex_mean")
                    self.assertTrue(result["gene_selection"]["evidence"]["strategy_gene_admitted"])
                    self.assertTrue(any(n["origin"] == "learned_strategy" for n in result["nodes"]))
                self.assertEqual(client.messages, [])


    def test_sweep_swarm_runs_seeds_in_parallel_processes(self):
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        # The picklable worker produces an episode directly.
        with tempfile.TemporaryDirectory() as directory:
            from qwen_learning.organism import sweep_episode
            job = {"kind": "integer_factorization", "problem": {"n": 143},
                   "budget": {"max_evaluations": 1000, "timeout_ms": 1000},
                   "verify": "independent_prime_product"}
            episodes = [sweep_episode((directory, job, seed, 2, 2, 6, 20000, 1))
                        for seed in range(2)]
            self.assertEqual([episode["seed"] for episode in episodes], [0, 1])
            self.assertTrue(all(episode["status"] == "completed" for episode in episodes))
            self.assertTrue(all(episode["champion_candidate"] == {"factors": [11, 13]}
                                for episode in episodes))
            self.assertTrue((Path(directory) / "swarm" / "seed-000" / "organism").exists())
            self.assertTrue((Path(directory) / "learner").exists())
        # The CLI end-to-end runs seeds in parallel worker processes.
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "qwen_learning", "--state", directory,
                 "sweep", str(root / "examples" / "factor.json"),
                 "--seeds", "3", "--swarm-workers", "2", "--generations", "2",
                 "--max-nodes", "6", "--timeout-ms", "20000"],
                capture_output=True, text=True, timeout=180, cwd=str(root))
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["swarm"]["seeds"], 3)
            self.assertEqual(payload["swarm"]["swarm_workers"], 2)
            self.assertEqual(len(payload["swarm"]["episodes"]), 3)
            self.assertTrue(all(episode["status"] == "completed"
                                for episode in payload["swarm"]["episodes"]))


if __name__ == "__main__":
    unittest.main()
