import copy
import json
import math
from pathlib import Path
import random
import tempfile
import time
import unittest
from unittest.mock import patch

from qwen_learning import arms
from qwen_learning.organism import OrganismRunner, breed_recipe, decode_recipe, pack_recipe, recipe_dna, unpack_recipe


def job():
    return {"kind": "bounded_integer_minimization", "problem": {"objective": "sum_squared_distance", "targets": [2, 7, 8]},
            "domain": {"x_min": 0, "x_max": 20}, "budget": {"max_evaluations": 100, "timeout_ms": 1000},
            "verify": "independent_integer_enumeration"}


class OrganismTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_recipe_codec_retains_fixed_fields(self):
        for strategy in (0, 1, 3, 255):
            for mutation, exploration in ((0, 1), (17, 32), (255, 255)):
                dna = recipe_dna(strategy, mutation, exploration)
                self.assertEqual(len(dna), 16)
                self.assertEqual(decode_recipe(dna), {"version": 2, "strategy_id": strategy,
                                                     "mutation_rate": mutation, "exploration_rate": exploration})
                self.assertEqual(len(pack_recipe(dna)), 4)
                self.assertEqual(unpack_recipe(pack_recipe(dna)), dna)
        for args in ((True, 0), (256, 0), (0, -1), (0, 64, 0)):
            with self.assertRaises(ValueError):
                recipe_dna(*args)
        with self.assertRaises(ValueError):
            decode_recipe("AAAA")
        with self.assertRaises(ValueError):
            unpack_recipe(b"\x01\x00\x40\x20")

    def test_branching_graph_reconsolidates_only_verified_candidates(self):
        report = OrganismRunner(self.root).run(job(), generations=3, branching=2, max_nodes=16)
        self.assertEqual(report["status"], "completed")
        self.assertLessEqual(len(report["nodes"]), 16)
        self.assertGreaterEqual(len(report["nodes"]), 7)
        self.assertEqual(report["completed_generations"], 3)
        self.assertEqual(report["champion_candidate"], {"x": 6, "objective": 21})
        self.assertEqual(report["cost"]["dispatch_calls"], 2)
        self.assertEqual(sum(n["status"] == "duplicate" for n in report["nodes"]), len(report["nodes"])-2)
        self.assertFalse(report["native_policy_promoted"])
        self.assertFalse(report["strategy_policy_promoted"])
        ids = {n["id"] for n in report["nodes"]}
        self.assertIn(report["baseline_id"], ids)
        for node in report["nodes"]:
            self.assertTrue(node["parent"] is None or node["parent"] in ids)
            self.assertEqual(decode_recipe(node["dna"])["strategy_id"], node["strategy_id"])
            if node["status"] == "duplicate":
                self.assertIsNone(node["receipt"])
                self.assertFalse(node["certified_this_run"])
        self.assertEqual([frame["phase"] for frame in report["events"]], ["expanding", "evaluating", "consolidating"]*3)
        self.assertGreaterEqual(report["cost"]["total_elapsed_ms"], sum(n["wall_ms"] or 0 for n in report["nodes"]))
        self.assertEqual(report["effective_job"], job())
        receipt_costs = [node["receipt"]["cost"]["total_evaluations"] for node in report["nodes"] if node["receipt"]]
        self.assertEqual(report["cost"]["dispatch_total_evaluations"], sum(receipt_costs))

    def test_rate_genes_change_executed_breeding_behavior(self):
        low, high = recipe_dna(0, 0, 1), recipe_dna(0, 255, 255)
        low_rng, high_rng = random.Random(71), random.Random(71)
        low_trace = [breed_recipe(low, low_rng, 4) for _ in range(256)]
        high_trace = [breed_recipe(high, high_rng, 4) for _ in range(256)]
        self.assertGreater(sum(trace["operator"] == "explore" for _, trace in high_trace), 240)
        self.assertLess(sum(trace["operator"] == "explore" for _, trace in low_trace), 8)
        self.assertTrue(any(decode_recipe(dna)["mutation_rate"] != 255 for dna, _ in high_trace))
        self.assertTrue(all(decode_recipe(dna)["mutation_rate"] == 0 for dna, _ in low_trace))
        for dna, trace in high_trace + low_trace:
            self.assertTrue(0 <= decode_recipe(dna)["strategy_id"] < 4)
            self.assertTrue(1 <= decode_recipe(dna)["exploration_rate"] <= 255)

    def test_inherited_nodes_execute_parent_genes_and_newcomers_have_slots(self):
        report = OrganismRunner(self.root).run(job(), generations=3, max_nodes=12)
        by_id = {node["id"]: node for node in report["nodes"]}
        inherited = [n for n in report["nodes"] if n["origin"] == "inherited"]
        self.assertTrue(inherited)
        for node in inherited:
            self.assertEqual(node["breeding"]["parent_genes"], by_id[node["parent"]]["genes"])
            self.assertEqual(node["breeding"]["child_genes"], node["genes"])
        self.assertTrue(any(n["origin"] in ("newcomer", "learned_strategy") for n in report["nodes"] if n["generation"] == 1))

    def test_three_distinct_tasks_seed_the_fourth_with_learned_strategy_dna(self):
        from qwen_learning.genome_learning import StrategyGeneMemory
        shared = StrategyGeneMemory(self.root / "shared-learner")
        runner = OrganismRunner(self.root / "first-organism", gene_memory=shared)
        for offset in range(3):
            original = job()
            original["problem"]["targets"] = [2+offset, 7+offset, 8+offset]
            original["domain"]["x_max"] = 50
            report = runner.run(original, generations=2, max_nodes=3)
            self.assertEqual(report["effective_job"], original)
        fourth = job()
        fourth["problem"]["targets"] = [5, 10, 11]
        fourth["domain"]["x_max"] = 50
        report = OrganismRunner(self.root / "new-organism", gene_memory=StrategyGeneMemory(self.root / "shared-learner")).run(fourth, generations=2, max_nodes=3)
        self.assertEqual(report["policy_scope"], "shared_authenticated_strategy_learner")
        self.assertEqual(report["gene_selection"]["strategy"], "convex_mean")
        self.assertTrue(report["gene_selection"]["evidence"]["strategy_gene_admitted"])
        learned = [node for node in report["nodes"] if node["origin"] == "learned_strategy"]
        self.assertEqual(len(learned), 1)
        self.assertEqual(decode_recipe(learned[0]["dna"])["strategy_id"], 1)
        if learned[0]["receipt"] is None:
            actual = next(node for node in report["nodes"] if node["id"] == learned[0]["duplicate_of"])
        else:
            actual = learned[0]
        self.assertEqual(actual["receipt"]["arm"]["strategy"], "convex_mean")
        self.assertEqual(actual["receipt"]["job"], fourth)

    def test_resume_new_generations_advance_existing_memory_clock(self):
        class Memory:
            def __init__(self):
                self.epoch, self.calls = 7, []
            def advance_epoch(self):
                self.epoch += 1
                return self.epoch
            def add_verified_receipt(self, receipt, **kwargs):
                self.calls.append((receipt["arm"]["strategy"], kwargs["epoch"]))
                return {"status": "remembered"}
        memory = Memory()
        runner = OrganismRunner(self.root, memory)
        first = runner.run(job(), generations=2, max_nodes=3, stop_after_generation=0)
        self.assertEqual(memory.epoch, 8)
        self.assertEqual(memory.calls, [("enumerate", 8)])
        report = runner.run(job(), generations=2, max_nodes=3, resume=True)
        self.assertEqual(memory.epoch, 9)
        self.assertEqual(sum(strategy == "enumerate" for strategy, _ in memory.calls), 1)
        self.assertTrue(any(row["node_id"] != first["baseline_id"] and row.get("updated") for row in report["gene_observations"]))
        runner.run(job(), generations=2, max_nodes=3, resume=True)
        self.assertEqual(memory.epoch, 9)

    def test_optional_memory_overrun_never_reports_completed(self):
        class SlowMemory:
            def advance_epoch(self):
                time.sleep(.5)
                return 1
            def add_verified_receipt(self, receipt, **kwargs):
                return {"status": "remembered"}
        short_job = job()
        short_job["budget"]["timeout_ms"] = 1
        # Isolate the timing contract from import-time initialization cost and
        # make the overrun unambiguous: the 500 ms memory call starts inside a
        # 100 ms runner budget, then ends budget_exhausted with charged memory.
        runner = OrganismRunner(self.root, SlowMemory())
        runner._initialization_charged = True
        report = runner.run(short_job, generations=1, max_nodes=1, timeout_ms=100)
        self.assertEqual(report["status"], "budget_exhausted")
        self.assertGreater(report["cost"]["memory_ms"], 20)
        self.assertGreater(report["cost"]["deadline_overrun_ms"], 0)

    def test_interrupted_resume_preserves_logical_sequence_and_rechecks(self):
        config = {"generations": 3, "branching": 2, "max_nodes": 7, "seed": 71, "timeout_ms": 5000}
        complete = OrganismRunner(self.root / "full").run(job(), **config)
        first = OrganismRunner(self.root / "resumed").run(job(), stop_after_generation=0, **config)
        self.assertEqual(first["status"], "paused")
        self.assertEqual(first["completed_generations"], 1)
        resumed = OrganismRunner(self.root / "resumed").run(job(), resume=True, **config)
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(resumed["logical_digest"], complete["logical_digest"])
        self.assertEqual(resumed["champion_candidate"], complete["champion_candidate"])
        self.assertEqual(resumed["cost"]["revalidation_calls"], 1)
        self.assertEqual(resumed["cost"]["dispatch_calls"], complete["cost"]["dispatch_calls"] + 1)
        self.assertGreater(resumed["cost"]["episode_elapsed_ms"], resumed["cost"]["total_elapsed_ms"])

    def test_saved_receipt_never_certifies_after_resume_without_rerun(self):
        runner = OrganismRunner(self.root)
        first = runner.run(job(), generations=1, max_nodes=1)
        with patch("qwen_learning.organism.arms.verify_receipt", return_value=False):
            resumed = runner.run(job(), generations=1, max_nodes=1, resume=True)
        self.assertIsNone(resumed["champion"])
        self.assertIsNone(resumed["champion_candidate"])
        self.assertEqual(resumed["cost"]["revalidation_calls"], 1)
        self.assertNotEqual(first["nodes"][0]["status"], resumed["nodes"][0]["status"])

    def test_forged_success_cannot_become_champion(self):
        forged = {"status": "verified", "candidate": {"x": 0, "objective": 0},
                  "verification": {"passed": True}, "cost": {"evaluations": 1}}
        with patch("qwen_learning.organism.arms.dispatch", return_value=forged):
            report = OrganismRunner(self.root).run(job(), generations=1, max_nodes=1)
        self.assertIsNone(report["champion_candidate"])
        self.assertEqual(report["nodes"][0]["status"], "rejected")

    def test_failed_novelty_retains_verified_baseline(self):
        real_dispatch = arms.dispatch
        def dispatch(candidate_job, strategy=None, **kwargs):
            return real_dispatch(candidate_job, strategy="invalid" if strategy == "convex_mean" else strategy, **kwargs)
        with patch("qwen_learning.organism.arms.dispatch", side_effect=dispatch):
            report = OrganismRunner(self.root).run(job(), generations=2, max_nodes=3)
        self.assertEqual(report["champion_id"], report["baseline_id"])
        self.assertEqual(report["champion_candidate"], {"x": 6, "objective": 21})

    def test_factor_pair_solution_dna_is_actual_coordinates(self):
        factor_job = {"kind": "integer_factorization", "problem": {"n": 143},
                      "budget": {"max_evaluations": 1000, "timeout_ms": 1000}, "verify": "independent_prime_product"}
        report = OrganismRunner(self.root).run(factor_job, generations=2, branching=3, max_nodes=4)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["champion_candidate"], {"factors": [11, 13]})
        from qwen_learning.dyadic import encode
        for node in report["nodes"]:
            if node["solution_genome"]:
                genome = node["solution_genome"]
                point = encode(genome["dna"])
                self.assertEqual(point.x * point.y, 143)
                self.assertEqual(point.depth, genome["depth"])

    def test_node_and_parameter_caps(self):
        report = OrganismRunner(self.root).run(job(), generations=6, branching=4, max_nodes=5)
        self.assertLessEqual(len(report["nodes"]), 5)
        self.assertEqual(report["status"], "node_limit_reached")
        for kwargs in ({"generations": 13}, {"max_nodes": 257}, {"seed": 2**32},
                       {"seed": True}, {"branching": 0}, {"timeout_ms": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OrganismRunner(self.root).run(job(), **kwargs)

    def test_checkpoint_tampering_and_mismatched_configuration_rejected(self):
        runner = OrganismRunner(self.root)
        report = runner.run(job(), generations=1)
        path = Path(report["checkpoint_path"])
        payload = json.loads(path.read_text())
        payload["state"]["nodes"][0]["dna"] = "A"*16
        path.write_text(json.dumps(payload))
        with self.assertRaises(ValueError):
            runner.run(job(), generations=1, resume=True)
        with self.assertRaises(ValueError):
            runner.run(job(), generations=2, resume=True)

    def test_offspring_slots_spread_fairly_across_survivors(self):
        factor_job = {"kind": "integer_factorization", "problem": {"n": 143},
                      "budget": {"max_evaluations": 1000, "timeout_ms": 1000},
                      "verify": "independent_prime_product"}
        forced = iter((1, 2, 3, 4, 5, 6, 7))

        def forced_breed(dna, rng, strategy_count, prefer=None):
            child = recipe_dna(next(forced), 64, 32)
            return child, {"operator": "explore", "parent_genes": decode_recipe(dna),
                           "child_genes": decode_recipe(child)}

        with patch("qwen_learning.organism.breed_recipe", side_effect=forced_breed):
            report = OrganismRunner(self.root).run(factor_job, generations=3, branching=2, max_nodes=7, seed=0)
        self.assertEqual(report["status"], "completed")
        inherited = [n for n in report["nodes"] if n["generation"] == 2 and n["origin"] == "inherited"]
        parents = sorted({n["parent"] for n in inherited})
        # Round-robin gives all three survivor parents one slot each;
        # the old greedy loop gave every slot to the first parent.
        self.assertEqual(len(parents), 3, report["nodes"])
        counts = {parent: sum(1 for n in inherited if n["parent"] == parent) for parent in parents}
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_adaptive_exploration_boost_records_failed_parents(self):
        from qwen_learning.organism import _offspring_dna
        parent = recipe_dna(3, 0, 1)  # never mutates; exploration floor 1
        rng = random.Random(9)
        dna, breeding = _offspring_dna(parent, rng, 8, child_statuses=("rejected", "budget_exhausted"), prefer=[0])
        self.assertIn("adaptive", breeding)
        self.assertEqual(breeding["adaptive"]["boosted_from"], parent)
        self.assertEqual(breeding["adaptive"]["boosted_exploration_rate"], 65)
        self.assertIn(decode_recipe(dna)["strategy_id"], (0, 3))
        _, calm = _offspring_dna(parent, rng, 8, child_statuses=("verified",), prefer=[])
        self.assertNotIn("adaptive", calm)
        _, fresh_parent = _offspring_dna(parent, rng, 8, child_statuses=(), prefer=[])
        self.assertNotIn("adaptive", fresh_parent)

    def test_champion_ranking_is_deterministic_work_first(self):
        factor_job = {"kind": "integer_factorization", "problem": {"n": 143},
                      "budget": {"max_evaluations": 1000, "timeout_ms": 1000},
                      "verify": "independent_prime_product"}
        first = OrganismRunner(self.root / "a").run(factor_job, generations=2, branching=2, max_nodes=9, seed=11)
        second = OrganismRunner(self.root / "b").run(factor_job, generations=2, branching=2, max_nodes=9, seed=11)
        self.assertEqual(first["champion_id"], second["champion_id"])
        self.assertEqual(first["observed_ranking"], second["observed_ranking"])
        fresh = [n for n in first["nodes"] if n["id"] in first["observed_ranking"]]
        order = {node_id: index for index, node_id in enumerate(first["observed_ranking"])}
        evaluations = [n["receipt"]["cost"]["evaluations"] for n in sorted(fresh, key=lambda n: order[n["id"]])]
        self.assertEqual(evaluations, sorted(n["receipt"]["cost"]["evaluations"] for n in fresh))

    def test_parallel_workers_match_serial_results_exactly(self):
        factor_job = {"kind": "integer_factorization", "problem": {"n": 143},
                      "budget": {"max_evaluations": 1000, "timeout_ms": 1000},
                      "verify": "independent_prime_product"}
        def make_forced_breed():
            values = iter((2, 3, 4, 5, 6, 7, 8, 1) * 3)

            def forced_breed(dna, rng, strategy_count, prefer=None):
                child = recipe_dna(next(values), 64, 32)
                return child, {"operator": "explore", "parent_genes": decode_recipe(dna),
                               "child_genes": decode_recipe(child)}
            return forced_breed

        with patch("qwen_learning.organism.breed_recipe", side_effect=make_forced_breed()):
            serial = OrganismRunner(self.root / "serial").run(factor_job, generations=3, branching=2, max_nodes=9, seed=11)
        with patch("qwen_learning.organism.breed_recipe", side_effect=make_forced_breed()):
            parallel = OrganismRunner(self.root / "parallel").run(factor_job, generations=3, branching=2, max_nodes=9, seed=11, workers=2)
        self.assertEqual(serial["status"], parallel["status"])
        self.assertEqual(serial["logical_digest"], parallel["logical_digest"])
        self.assertEqual(serial["champion_candidate"], parallel["champion_candidate"])
        self.assertEqual(serial["observed_ranking"], parallel["observed_ranking"])
        def structural(receipt):
            return {key: value for key, value in receipt.items()
                    if key not in ("authentication", "cost", "verification", "baseline")}
        for first, second in zip(serial["nodes"], parallel["nodes"]):
            self.assertEqual(first["status"], second["status"])
            if first["receipt"] is None or second["receipt"] is None:
                self.assertIs(first["receipt"], second["receipt"])
                continue
            self.assertEqual(structural(first["receipt"]), structural(second["receipt"]))
            self.assertEqual(first["receipt"]["candidate"], second["receipt"]["candidate"])
            self.assertEqual(first["receipt"]["status"], second["receipt"]["status"])
            # Worker-signed receipts still authenticate in the parent process.
            self.assertTrue(arms.verify_receipt(second["receipt"]))
        self.assertEqual(parallel["cost"]["workers_configured"], 2)
        self.assertGreaterEqual(parallel["cost"]["parallel_workers_used"], 2)
        for invalid in (0, 33, True):
            with self.subTest(workers=invalid), self.assertRaises(ValueError):
                OrganismRunner(self.root).run(factor_job, workers=invalid)

    def test_organism_factors_beyond_old_32_bit_cap(self):
        factor_job = {"kind": "integer_factorization", "problem": {"n": 2**32 + 1},
                      "budget": {"max_evaluations": 100_000, "timeout_ms": 1000},
                      "verify": "independent_prime_product"}
        report = OrganismRunner(self.root).run(factor_job, generations=2, branching=2, max_nodes=6, seed=3)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["champion_candidate"], {"factors": [641, 6700417]})

    def test_no_unverified_budget_exhausted_champion(self):
        limited = job()
        limited["budget"]["max_evaluations"] = 1
        report = OrganismRunner(self.root).run(limited, generations=2, max_nodes=3)
        self.assertIsNone(report["champion_candidate"])
        self.assertTrue(all(n["status"] in ("budget_exhausted", "duplicate") for n in report["nodes"]))


if __name__ == "__main__":
    unittest.main()
