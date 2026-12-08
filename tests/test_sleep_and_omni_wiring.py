"""Tests for ModelSleepConsolidator, Woodbury Fast-Memory/GF(2)/Whisper Omni Wiring, & YaRN 5-Domain Corpus."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning.omni_harness import OmniHarnessOrchestrator, OmniTurnRequest
from qwen_learning.sleep_consolidator import (
    ModelSleepConsolidator,
    evaluate_sleep_gate,
    harvest_verified_sleep_batch,
)
from qwen_learning.ultimate_corpus import generate_ultimate_corpus, verify_ultimate_task


class TestSleepAndOmniWiring(unittest.TestCase):
    def test_sleep_consolidator_gate_promotion_rejection_and_rollback(self) -> None:
        # 1. Pure gate math checks
        g_ok = evaluate_sleep_gate(val_loss_before=1.20, val_loss_after=1.05, pass_rate_before=0.70, pass_rate_after=0.75, max_nullspace_drift=1e-6)
        self.assertTrue(g_ok["promote"])
        g_reg = evaluate_sleep_gate(val_loss_before=1.20, val_loss_after=1.05, pass_rate_before=0.70, pass_rate_after=0.65, max_nullspace_drift=1e-6)
        self.assertFalse(g_reg["promote"])
        g_drift = evaluate_sleep_gate(val_loss_before=1.20, val_loss_after=1.00, pass_rate_before=0.70, pass_rate_after=0.80, max_nullspace_drift=0.05)
        self.assertFalse(g_drift["promote"])

        # 2. End-to-end harvest firewall + promotion + rejection + instant rollback
        with tempfile.TemporaryDirectory() as td:
            ep_p = Path(td) / "split-brain" / "episodes" / "surgeon_rlvr.jsonl"
            ep_p.parent.mkdir(parents=True, exist_ok=True)
            ep_p.write_text("\n".join([
                json.dumps({"split": "train", "verified": True, "n": "10403", "p": "101", "q": "103", "engine": "gnfs_surgeon"}),
                json.dumps({"split": "frozen_eval", "verified": True, "n": "10403", "p": "101", "q": "103"}),
                json.dumps({"split": "train", "verified": False, "prompt": "hallucinated"}),
            ]) + "\n", encoding="utf-8")

            h = harvest_verified_sleep_batch(td)
            self.assertEqual(h["harvested_count"], 1)
            self.assertEqual(h["skipped_frozen_eval"], 1)
            self.assertEqual(h["skipped_unverified"], 1)

            cons = ModelSleepConsolidator(td)
            # Cycle 1: Promoted!
            c1 = cons.run_sleep_cycle(train_fn=lambda eps, cdir: {
                "val_loss_before": 1.5, "val_loss_after": 1.2,
                "pass_rate_before": 0.6, "pass_rate_after": 0.72,
                "max_nullspace_drift": 1e-7, "adapter_path": str(cdir / "a1"),
            })
            self.assertTrue(c1["promoted"])
            self.assertEqual(cons.ledger.data["active_adapter_id"], c1["cycle_id"])

            # Cycle 2: Better -> Promoted! (previous becomes c1)
            c2 = cons.run_sleep_cycle(train_fn=lambda eps, cdir: {
                "val_loss_before": 1.2, "val_loss_after": 1.0,
                "pass_rate_before": 0.72, "pass_rate_after": 0.80,
                "max_nullspace_drift": 1e-7, "adapter_path": str(cdir / "a2"),
            })
            self.assertTrue(c2["promoted"])
            self.assertEqual(cons.ledger.data["active_adapter_id"], c2["cycle_id"])
            self.assertEqual(cons.ledger.data["previous_adapter_id"], c1["cycle_id"])

            # Cycle 3: Regressed -> REJECTED! (active stays c2!)
            c3 = cons.run_sleep_cycle(train_fn=lambda eps, cdir: {
                "val_loss_before": 1.0, "val_loss_after": 1.3,
                "pass_rate_before": 0.80, "pass_rate_after": 0.75,
                "max_nullspace_drift": 1e-7,
            })
            self.assertFalse(c3["promoted"])
            self.assertEqual(cons.ledger.data["active_adapter_id"], c2["cycle_id"])

            # Instant rollback returns cleanly to c1!
            rb = cons.ledger.rollback_to_previous()
            self.assertTrue(rb["ok"])
            self.assertEqual(cons.ledger.data["active_adapter_id"], c1["cycle_id"])

    def test_omni_harness_woodbury_fast_memory_gf2_and_whisper_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orch = OmniHarnessOrchestrator(td)
            # 1. Zero-backprop Woodbury remember / recall / forget live inside OmniHarness!
            orch.fast_memory.remember("spark_ctx_policy", "Use Q8_0 K and Q4_0 V for 9.4GB 1M context on DGX Spark")
            orch.fast_memory.remember("ui_constraint", "Never edit qwen_learning/ui.html because Fable owns it")
            rec = orch.fast_memory.recall("spark_ctx_policy")
            self.assertTrue(rec["hits"])
            self.assertIn("Q8_0 K", rec["hits"][0]["fact"])
            # Surface inside plan_turn automatically!
            plan = orch.plan_turn(OmniTurnRequest(prompt="spark_ctx_policy"))
            self.assertTrue(plan["fast_memory_hits"])
            # Exact rank-1 forget erases the fact cleanly!
            fg = orch.fast_memory.forget("spark_ctx_policy")
            self.assertTrue(fg["forgotten"])
            self.assertTrue(fg["rank1_downdated"])

            # 2. Exact GF(2) XOR-SAT parity dispatch through omni_math_surgeon!
            # x0 ^ x1 = 1, x1 ^ x2 = 0, x0 ^ x2 = 1 -> valid solution e.g. [1, 0, 0] or [0, 1, 1]
            gf2 = orch.dispatch_tool("omni_math_surgeon", {
                "op": "solve_gf2",
                "matrix_a": [[1, 1, 0], [0, 1, 1], [1, 0, 1]],
                "vector_b": [1, 0, 1],
            })
            self.assertTrue(gf2["ok"])
            self.assertTrue(gf2["verified_exact"])
            self.assertEqual(gf2["nullspace_dim"], 1)

            # 3. Whisper STT abstains honestly when HELIX_WHISPER_URL unset
            stt = orch.dispatch_tool("omni_audio_transcribe", {"audio_uri": "voice.wav"})
            self.assertFalse(stt["available"])

    def test_five_domain_corpus_includes_yarn_long_context_needles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rep = generate_ultimate_corpus(td, per_domain_train=10, per_domain_val=4, per_domain_grpo=4, haystack_blocks=16)
            self.assertEqual(rep["contaminated_dropped"], 0)
            self.assertIn("long_context_yarn", rep["domains"])
            self.assertEqual(rep["domains"]["long_context_yarn"]["train"], 10)
            rows = [
                json.loads(l)
                for l in (Path(td) / "ultimate-corpus" / "long_context_yarn_grpo.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            self.assertEqual(len(rows), 4)
            self.assertEqual(verify_ultimate_task(rows[0], f"Located needle.\n#### {rows[0]['expected']}"), 1.0)
            self.assertEqual(verify_ultimate_task(rows[0], "Wrong guess #### NOPE"), 0.0)


if __name__ == "__main__":
    unittest.main()
