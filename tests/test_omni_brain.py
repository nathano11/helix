"""Tests for CorticalOmniBrain: multi-lobe forward, EWC continual anchor, Hippocampus, and live HELIX arms."""
from __future__ import annotations

import tempfile
import unittest

from qwen_learning.omni_brain import (
    CORTICAL_LOBES,
    HELIX_ARMS,
    EWCPlasticityAnchor,
    HippocampalReplayBuffer,
    build_cortical_modules,
    canonical_arm_for_problem,
    execute_verified_helix_arm,
)


class TestCorticalOmniBrain(unittest.TestCase):
    def test_all_five_cortical_lobes_forward_shapes(self) -> None:
        import torch

        shell = build_cortical_modules(
            llm_dim=128,
            dinov3_dim=64,
            zimage_cond_dim=256,
            audio_mel_dim=40,
            meta_queries=8,
            rvq_codebooks=4,
            rvq_vocab=32,
            device="cpu",
        )
        h_seq = torch.randn(2, 12, 128)
        h_pool = h_seq.mean(dim=1)

        routed = shell.route(h_pool)
        self.assertEqual(tuple(routed["lobe_logits"].shape), (2, len(CORTICAL_LOBES)))
        self.assertEqual(tuple(routed["arm_logits"].shape), (2, len(HELIX_ARMS)))
        self.assertEqual(tuple(routed["ctrl_params"].shape), (2, 4))

        vis_llm = shell.see(torch.randn(2, 16, 64))
        self.assertEqual(tuple(vis_llm.shape), (2, 16, 128))

        dit_cond = shell.imagine(h_seq)
        self.assertEqual(tuple(dit_cond.shape), (2, 8, 256))

        aud_llm = shell.hear(torch.randn(2, 20, 40))
        self.assertEqual(tuple(aud_llm.shape), (2, 10, 128))

        talk = shell.speak(h_pool)
        self.assertEqual(tuple(talk["rvq_logits"].shape), (2, 4, 32))
        self.assertEqual(tuple(talk["prosody"].shape), (2, 3))

        counts = shell.parameter_breakdown()
        self.assertGreater(counts["total_cortical_bridges"], 100_000)

    def test_ewc_anchor_penalizes_weight_drift(self) -> None:
        import torch

        shell = build_cortical_modules(llm_dim=64, dinov3_dim=32, zimage_cond_dim=64, audio_mel_dim=16, meta_queries=4)
        anchor = EWCPlasticityAnchor(ewc_lambda=10.0)
        named = list(shell.thalamus.named_parameters())
        grad_sq = {name: torch.ones_like(p) for name, p in named}
        info = anchor.consolidate(named, grad_sq, steps=1)
        self.assertGreater(info["anchored_tensors"], 0)
        # Zero drift -> zero penalty
        p0 = anchor.penalty(named)
        self.assertIsNotNone(p0)
        self.assertAlmostEqual(float(p0.item()), 0.0, places=6)
        # Perturb weights -> strictly positive penalty
        with torch.no_grad():
            named[0][1].add_(0.2)
        p1 = anchor.penalty(named)
        self.assertGreater(float(p1.item()), 0.1)

    def test_hippocampus_enforces_soundness_firewall_and_balanced_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hip = HippocampalReplayBuffer(td)
            with self.assertRaises(ValueError):
                hip.append_verified({"domain": "math", "verified": False})
            hip.append_verified({"domain": "math", "lobe": "math_arms", "arm": "factor:siqs", "verified": True})
            hip.append_verified({"domain": "media", "lobe": "visual_gen_image", "arm": "media:zimage_turbo_6b", "verified": True})
            sample = hip.sample_balanced(k=4, seed=0)
            self.assertEqual(len(sample), 2)
            self.assertEqual({r["domain"] for r in sample}, {"math", "media"})

    def test_live_helix_arm_deployment_and_canonical_mapping(self) -> None:
        lobe, arm = canonical_arm_for_problem({"kind": "semiprime", "bits": 240})
        self.assertEqual((lobe, arm), ("frontier_math", "frontier:spsc_gpu"))
        lobe2, arm2 = canonical_arm_for_problem({"kind": "image_gen"})
        self.assertEqual((lobe2, arm2), ("visual_gen_image", "media:zimage_turbo_6b"))

        # Execute real bounded HELIX arms (exact independent verification!)
        r_fac = execute_verified_helix_arm({"kind": "integer_factorization", "n": 104729 * 104743}, "factor:squfof")
        self.assertTrue(r_fac["verified"], r_fac)
        r_sat = execute_verified_helix_arm({"kind": "sat"}, "sat:multipath")
        self.assertTrue(r_sat["verified"], r_sat)
        r_min = execute_verified_helix_arm({"kind": "bounded_integer_minimization"}, "minimize:convex_mean")
        self.assertTrue(r_min["verified"], r_min)


if __name__ == "__main__":
    unittest.main()
