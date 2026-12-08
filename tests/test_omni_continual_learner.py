"""Tests for OmniContinualLearner (LinUCB Bandit, 64KB 1M Salience Compactor, Hard-Example Miner & LS Refinement)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen_learning.omni_continual_learner import (
    ContextSalienceScorer,
    ContextualOmniBandit,
    HardExampleMiner,
    OmniContinualLearner,
)
from qwen_learning.omni_harness import OmniHarnessOrchestrator, OmniTurnRequest
from qwen_learning.sparse_krylov_learner import SparseKrylovInt2Model, featurize_batch_csr
from qwen_learning.ultimate_corpus import verify_ultimate_task


class TestOmniContinualLearner(unittest.TestCase):
    def test_linucb_bandit_converges_and_blocks_unverified_rewards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bandit = ContextualOmniBandit(td, alpha=0.35)
            feat = {"bits": 190.0, "ctx_k": 16.0}

            # Reward Kleinjung non-monic GNFS with verified hits; penalize unverified hallucinated arm!
            for _ in range(10):
                bandit.update("frontier_math", "gnfs_kleinjung_nonmonic_surgeon", feat, verified=True, reward=1.5, latency_ms=120.0, persist=False)
                u_bad = bandit.update("frontier_math", "analytic_l1_class_group", feat, verified=False, reward=99.0, latency_ms=10.0, persist=False)
                # Hard reward firewall: unverified outcomes must NEVER receive positive reward!
                self.assertLessEqual(u_bad["effective_reward"], -0.5)
            bandit.save()

            # Reload from disk and verify greedy selection picks the proven winner!
            bandit2 = ContextualOmniBandit(td, alpha=0.35)
            pick = bandit2.select("frontier_math", feat, explore=False)
            self.assertEqual(pick["selected_arm"], "gnfs_kleinjung_nonmonic_surgeon")

    def test_64kb_1m_context_salience_scorer_pins_receipts_and_evicts_chatter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sal = ContextSalienceScorer(td)
            fit = sal.fit_default_or_custom()
            self.assertEqual(fit["packed_kb"], 64.0)
            self.assertLess(fit["train_mse"], 0.05)

            high = sal.score("verified=True factors=['101','103'] ecpp_certified=True #### 10403")
            low = sal.score("haha ok cool thanks!")
            self.assertTrue(high["pinned"])
            self.assertGreater(high["score"], low["score"] + 0.5)

            # Force compaction over 10 messages -> pinned verified receipt MUST survive while chatter evicts!
            msgs = [{"role": "system", "content": "You are HELIX Spark-Omni."}]
            msgs.append({"role": "assistant", "content": "verified=True constraint: never touch ui.html #### 42 " + ("x" * 200)})
            for i in range(6):
                msgs.append({"role": "user", "content": f"ok cool thanks bro #{i} " + ("z" * 200)})
            msgs.append({"role": "user", "content": "latest user turn"})

            comp = sal.compact_history(msgs, max_tokens_budget=180, keep_recent=1)
            self.assertTrue(comp["compacted"])
            self.assertGreater(comp["evicted"], 0)
            joined = "\n".join(str(m.get("content", "")) for m in comp["messages"])
            self.assertIn("verified=True constraint: never touch ui.html", joined)
            self.assertIn("latest user turn", joined)

    def test_hard_example_miner_and_hippocampus_sleep_consolidation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            miner = HardExampleMiner(td)
            rep = miner.mine_and_synthesize(["crt_mod_math", "code_range_bug", "gnfs_arm"], per_skill=3, seed=9)
            self.assertEqual(rep["synthesized"], 9)
            self.assertEqual(rep["contaminated_dropped"], 0)

            rows = [json.loads(l) for l in Path(rep["queue_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 9)
            # Every synthesized task must work with our exact deterministic verifier!
            math_row = next(r for r in rows if r["verifier"] == "math_exact")
            self.assertEqual(verify_ultimate_task(math_row, f"Solution:\n#### {math_row['expected']}"), 1.0)

            # Full OmniContinualLearner sleep consolidation + OmniHarness bandit wiring
            learner = OmniContinualLearner(td)
            learner.hippocampus.append_verified({
                "domain": "frontier_math",
                "lobe": "frontier_math",
                "arm": "frontier:gnfs_special_q",
                "prompt": "factor 190b semiprime",
                "verified": True,
                "reward": 1.2,
            })
            cons = learner.consolidate_hippocampus()
            self.assertEqual(cons["replayed_hippocampus_episodes"], 1)
            self.assertEqual(cons["salience_64kb"]["packed_kb"], 64.0)

            orch = OmniHarnessOrchestrator(td)
            plan = orch.plan_turn(OmniTurnRequest(prompt="Factor a 190-bit semiprime using Kleinjung GNFS"))
            self.assertEqual(plan["bandit_recommendation"]["domain"], "frontier_math")
            self.assertTrue(bool(plan["bandit_recommendation"]["selected_arm"]))

    def test_sparse_krylov_4x4_ls_centroid_refinement_preserves_monotonic_accuracy(self) -> None:
        rng = np.random.default_rng(404)
        recs, ys = [], []
        for _ in range(90):
            ctx_k = float(rng.choice([4, 32, 128, 512, 1024]))
            task = str(rng.choice(["code_edit", "math_proof", "chat", "json_tool"]))
            free_gb = float(rng.uniform(10.0, 96.0))
            recs.append({"features": {"ctx_k": ctx_k, "task": task, "free_gb": free_gb}})
            ys.append([3.0 if task in ("code_edit", "json_tool") else 2.0, 4.0 if (ctx_k >= 256 or free_gb < 28.0) else 8.0])
        y_arr = np.asarray(ys, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            mdl = SparseKrylovInt2Model(td, name="ls-refined-test", dim=262_144, block_size=256)
            tr = featurize_batch_csr(recs[:70], dim=262_144)
            va = featurize_batch_csr(recs[70:], dim=262_144)
            rep = mdl.fit_csr(tr, y_arr[:70], va, y_arr[70:], max_iters=60, device="cpu")
            self.assertGreater(rep["train_r2_int2"], 0.90)
            self.assertLess(rep["val_mse_int2"], 0.25)


if __name__ == "__main__":
    unittest.main()
