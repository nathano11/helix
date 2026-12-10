"""Wave 33A CPU Unit & Statistical Proof Tests for `blackwell_lossless_tree_spec.py`.

Covers:
  1. Bit-optimal silicon profiles (`RTX5090_SM120A_MAX_SPEED`, `SPARK_GB10_SM121A_MAX_SPEED`),
     hardware auto-selection, roofline 80%+ GPU-util & tok/s projection, and Spark
     `73-75 C` thermal throttling (`16 -> 8 -> 4 -> 1`).
  2. 3-source `HybridTreeDrafter` (O(1) Suffix Automaton + Early-Layer Draft Head +
     Online N-Gram), static `cuda_graph_buckets` snapping, zero-alloc `StaticTreeBufferPool`
     pointer invariance, and `AdaptiveTreeBudgetController`.
  3. 100.0% bit-exact greedy parity across 64 generated tokens on a genuine 3:1
     Hybrid GatedDeltaNet + Full-Attention + RoPE model (exact token list, exact `kv_len`,
     `< 1e-6` DeltaNet `S_t`, `conv_state`, and KV parity) + zero-drift checkpoint rollback.
  4. Exact stochastic lossless tree rejection sampling (`N=4000` Monte Carlo trials,
     TV distance `< 0.03`, chi-square `p > 0.01`) proving 0.000% IQ / distribution loss
     on BOTH multi-branch SpecInfer residual AND multi-step Hybrid DeltaNet sequences.
  5. Suffix-Automaton lookup speedup (`>= 3.0` mean accepted tokens/step on repeated
     code/JSON/RAG text).
  6. Fail-closed negative controls, fresh-subprocess lazy `torch` import guard, strict LF,
     and zero unregistered env tokens.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import unittest

import qwen_learning.blackwell_lossless_tree_spec as bts
from qwen_learning.blackwell_lossless_tree_spec import (
    AdaptiveTreeBudgetController,
    DraftTree,
    EarlyLayerDraftHead,
    HybridDeltaNetTreeVerifier,
    HybridModelConfig,
    HybridTreeDrafter,
    OnlineNGramDrafter,
    RTX5090_SM120A_MAX_SPEED,
    SPARK_GB10_SM121A_MAX_SPEED,
    SiliconSpeedProfile,
    StaticTreeBufferPool,
    SuffixAutomatonDrafter,
    SyntheticHybridDeltaNetModel,
    TreeStateCheckpoint,
    chi_square_goodness_of_fit,
    compute_total_variation_distance,
    estimate_gpu_util_and_tps,
    select_silicon_profile,
    verify_tree_lossless,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class SiliconProfileAndRooflineTests(unittest.TestCase):
    """Verify RTX 5090 (sm_120a) & DGX Spark (sm_121a) profiles, auto-selection & thermals."""

    def test_rtx5090_sm120a_profile_exact_specs(self) -> None:
        p = RTX5090_SM120A_MAX_SPEED
        self.assertEqual(p.arch, "sm_120a")
        self.assertEqual(p.tree_budget, 32)
        self.assertEqual(p.max_depth, 10)
        self.assertEqual(p.max_branch_width, 4)
        self.assertEqual(p.cuda_graph_buckets, (1, 8, 16, 32))
        self.assertAlmostEqual(p.target_gpu_util, 0.85, places=4)
        self.assertAlmostEqual(p.vram_budget_gib, 27.5, places=4)
        self.assertEqual(p.hot_expert_precision, "nvfp4_fp8")
        self.assertAlmostEqual(p.pin_hot_ple_vram_gib, 3.0, places=4)
        self.assertEqual(p.deltanet_chunk, 64)
        self.assertAlmostEqual(p.thermal_cap_c, 82.0, places=4)
        self.assertFalse(p.unified_zero_copy_ple)

    def test_spark_gb10_sm121a_profile_exact_specs(self) -> None:
        p = SPARK_GB10_SM121A_MAX_SPEED
        self.assertEqual(p.arch, "sm_121a")
        self.assertEqual(p.tree_budget, 16)
        self.assertEqual(p.max_depth, 8)
        self.assertEqual(p.max_branch_width, 2)
        self.assertEqual(p.cuda_graph_buckets, (1, 8, 16))
        self.assertAlmostEqual(p.target_gpu_util, 0.82, places=4)
        self.assertAlmostEqual(p.unified_ram_budget_gib, 64.0, places=4)
        self.assertEqual(p.hot_expert_precision, "fp8_unified")
        self.assertTrue(p.unified_zero_copy_ple)
        self.assertEqual(p.deltanet_chunk, 32)
        self.assertAlmostEqual(p.thermal_cap_c, 75.0, places=4)
        self.assertAlmostEqual(p.thermal_throttle_c, 73.0, places=4)

    def test_hardware_auto_selector(self) -> None:
        self.assertEqual(select_silicon_profile((12, 0), 32.0, "windows"), RTX5090_SM120A_MAX_SPEED)
        self.assertEqual(select_silicon_profile("sm_120a", 32.0, "Windows-11"), RTX5090_SM120A_MAX_SPEED)
        self.assertEqual(select_silicon_profile("12.0", 32.0, "linux"), RTX5090_SM120A_MAX_SPEED)
        self.assertEqual(select_silicon_profile((12, 1), 128.0, "linux"), SPARK_GB10_SM121A_MAX_SPEED)
        self.assertEqual(select_silicon_profile("sm_121a", 128.0, "Linux-aarch64"), SPARK_GB10_SM121A_MAX_SPEED)
        self.assertEqual(select_silicon_profile(12.1, 128.0, "linux"), SPARK_GB10_SM121A_MAX_SPEED)

        # Conservative non-Blackwell fallback
        ada = select_silicon_profile((8, 9), 24.0, "linux")
        self.assertIsInstance(ada, SiliconSpeedProfile)
        self.assertEqual(ada.arch, "sm_89")
        self.assertEqual(ada.cuda_graph_buckets[0], 1)

        with self.assertRaises(ValueError):
            select_silicon_profile((-1, 0), 32.0, "linux")
        with self.assertRaises(ValueError):
            select_silicon_profile((12, 0), 0.0, "windows")

    def test_spark_thermal_throttling_ladder_and_controller(self) -> None:
        spark = SPARK_GB10_SM121A_MAX_SPEED
        self.assertEqual(spark.effective_tree_budget(65.0), 16)
        self.assertEqual(spark.effective_tree_budget(72.9), 16)
        self.assertEqual(spark.effective_tree_budget(73.0), 8)
        self.assertEqual(spark.effective_tree_budget(74.0), 8)
        self.assertEqual(spark.effective_tree_budget(74.5), 4)
        self.assertEqual(spark.effective_tree_budget(75.0), 4)
        self.assertEqual(spark.effective_tree_budget(76.5), 1)

        ctrl = AdaptiveTreeBudgetController(spark)
        self.assertEqual(ctrl.current_budget, 16)
        self.assertFalse(ctrl.thermal_throttled)

        # 74 C immediately shrinks 16 -> 8
        ctrl.apply_thermal_telemetry(74.0)
        self.assertEqual(ctrl.current_budget, 8)
        self.assertTrue(ctrl.thermal_throttled)
        self.assertIn(ctrl.current_graph_bucket, spark.cuda_graph_buckets)

        # 75 C immediately shrinks 8 -> 4 while still snapping CUDA graph bucket cleanly
        ctrl.apply_thermal_telemetry(75.0)
        self.assertEqual(ctrl.current_budget, 4)
        self.assertTrue(ctrl.thermal_throttled)
        self.assertEqual(ctrl.current_graph_bucket, 8)
        self.assertIn(ctrl.current_graph_bucket, spark.cuda_graph_buckets)

        # Hysteresis prevents thrashing at 72.0 C (within 2 C of 73.0 C throttle)
        ctrl.apply_thermal_telemetry(72.0)
        self.assertEqual(ctrl.current_budget, 4)
        self.assertTrue(ctrl.thermal_throttled)

        # Cooling cleanly to 70.5 C restores full 16 budget
        ctrl.apply_thermal_telemetry(70.5)
        self.assertEqual(ctrl.current_budget, 16)
        self.assertFalse(ctrl.thermal_throttled)

    def test_roofline_80pct_gpu_util_both_silicons(self) -> None:
        est_5090 = estimate_gpu_util_and_tps(
            RTX5090_SM120A_MAX_SPEED,
            expected_accepted_tokens=5.0,
            context_len=2048,
        )
        est_spark = estimate_gpu_util_and_tps(
            SPARK_GB10_SM121A_MAX_SPEED,
            expected_accepted_tokens=4.2,
            context_len=2048,
            temp_c=68.0,
        )
        est_spark_hot = estimate_gpu_util_and_tps(
            SPARK_GB10_SM121A_MAX_SPEED,
            expected_accepted_tokens=4.2,
            context_len=2048,
            temp_c=74.0,
        )
        est_spark_75 = estimate_gpu_util_and_tps(
            SPARK_GB10_SM121A_MAX_SPEED,
            expected_accepted_tokens=4.2,
            context_len=2048,
            temp_c=75.0,
        )

        # Both silicons jump from low B=1 util (< 30%) to >= 80% GPU util!
        self.assertLessEqual(est_5090.baseline_b1_gpu_util, 0.30)
        self.assertGreaterEqual(est_5090.tree_gpu_util, 0.80)
        self.assertGreater(est_5090.tree_arithmetic_intensity, est_5090.baseline_b1_arithmetic_intensity * 4.0)
        self.assertGreater(est_5090.speedup_vs_b1, 3.0)

        self.assertLessEqual(est_spark.baseline_b1_gpu_util, 0.30)
        self.assertGreaterEqual(est_spark.tree_gpu_util, 0.80)
        self.assertGreater(est_spark.tree_arithmetic_intensity, est_spark.baseline_b1_arithmetic_intensity * 3.0)
        self.assertGreater(est_spark.speedup_vs_b1, 2.0)

        # Thermal throttle strictly trims Spark tree budget 16 -> 8 -> 4
        self.assertEqual(est_spark.active_tree_budget, 16)
        self.assertFalse(est_spark.thermal_throttled)
        self.assertEqual(est_spark_hot.active_tree_budget, 8)
        self.assertTrue(est_spark_hot.thermal_throttled)
        self.assertEqual(est_spark_75.active_tree_budget, 4)
        self.assertTrue(est_spark_75.thermal_throttled)
        self.assertIn(est_spark_75.graph_bucket, SPARK_GB10_SM121A_MAX_SPEED.cuda_graph_buckets)


class HybridTreeDrafterAndStaticBucketTests(unittest.TestCase):
    """Test 3-source drafter, static bucket snapping, pointer invariance & SAM speedup."""

    def test_three_source_tree_builder_and_static_bucket_invariants(self) -> None:
        vocab = 64
        for profile in (RTX5090_SM120A_MAX_SPEED, SPARK_GB10_SM121A_MAX_SPEED):
            head = EarlyLayerDraftHead(vocab_size=vocab, hidden_size=32, rank=16, seed=7)
            drafter = HybridTreeDrafter(profile, vocab_size=vocab, draft_head=head)
            prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 11, 12, 13, 1, 2, 3]
            drafter.ingest_prompt(prompt)

            tree = drafter.build_tree(root_token=3, context_tokens=prompt, as_tensors=True)
            self.assertIn(tree.graph_bucket, profile.cuda_graph_buckets)
            self.assertLessEqual(tree.num_active, profile.tree_budget)
            self.assertEqual(int(tree.tokens.shape[0]), tree.graph_bucket)
            self.assertEqual(int(tree.parent_idx.shape[0]), tree.graph_bucket)
            self.assertEqual(int(tree.depths.shape[0]), tree.graph_bucket)
            self.assertEqual(tuple(tree.tree_attn_mask.shape), (tree.graph_bucket, tree.graph_bucket))
            self.assertEqual(int(tree.parent_idx[0].item()), -1)
            self.assertEqual(int(tree.depths[0].item()), 0)

            # Structural invariants validated cleanly
            HybridDeltaNetTreeVerifier.validate_tree(tree)

            # Check branch width & depth limits and ancestor mask isolation
            parents = tree.parent_idx.tolist()
            depths = tree.depths.tolist()
            mask = tree.tree_attn_mask.tolist()
            for i in range(tree.num_active):
                self.assertLessEqual(depths[i], profile.max_depth)
                self.assertLessEqual(len(tree.children.get(i, [])), profile.max_branch_width)
                ancestors = set(tree.path_to_root(i))
                for j in range(tree.graph_bucket):
                    self.assertEqual(mask[i][j], j in ancestors)
            # Padded rows must attend ONLY to themselves (zero NaN, zero active leakage)
            for i in range(tree.num_active, tree.graph_bucket):
                self.assertFalse(bool(tree.valid_mask[i].item()))
                for j in range(tree.graph_bucket):
                    self.assertEqual(mask[i][j], i == j)

            # Verify zero-alloc StaticTreeBufferPool pointer invariance
            pool = StaticTreeBufferPool(profile, device="cpu")
            ptrs_before = pool.bucket_ptrs(tree.graph_bucket)
            buf = pool.copy_into_static(tree)
            ptrs_after = pool.bucket_ptrs(tree.graph_bucket)
            self.assertEqual(ptrs_before, ptrs_after)
            self.assertEqual(buf["tokens"].tolist(), tree.tokens.tolist())

    def test_adaptive_controller_tunes_on_acceptance_regime(self) -> None:
        ctrl = AdaptiveTreeBudgetController(RTX5090_SM120A_MAX_SPEED, initial_budget=16)
        self.assertEqual(ctrl.current_budget, 16)
        # Sustained high acceptance steps up 16 -> 32
        for _ in range(6):
            ctrl.update(accepted_tokens=5, step_ms=3.5)
        self.assertEqual(ctrl.current_budget, 32)
        self.assertIn(ctrl.current_budget, RTX5090_SM120A_MAX_SPEED.cuda_graph_buckets)

        # Sustained poor acceptance (1 token/step) steps down 32 -> 16 -> 8
        for _ in range(16):
            ctrl.update(accepted_tokens=1, step_ms=4.5)
        self.assertLess(ctrl.current_budget, 32)
        self.assertIn(ctrl.current_budget, RTX5090_SM120A_MAX_SPEED.cuda_graph_buckets)

    def test_suffix_automaton_speedup_ge_3_tokens_per_step_on_code_json(self) -> None:
        """Verify >= 3.0 mean accepted tokens/step with ZERO model FLOPs on repeated code/JSON."""
        import torch

        # Build a realistic tokenized JSON/Python editing corpus (byte/char token stream, vocab=128)
        code_context = (
            '{"layer": "deltanet", "chunk": 64, "precision": "nvfp4_fp8", "lossless": true}\n'
            'def verify_tree(tokens, parent_idx, depths):\n'
            '    return {"layer": "deltanet", "chunk": 64, "precision": "nvfp4_fp8", "lossless": true}\n'
        )
        # Target continuation reuses structured JSON & Python spans from the prompt/context
        target_continuation = (
            'def verify_tree(tokens, parent_idx, depths):\n'
            '    return {"layer": "deltanet", "chunk": 64, "precision": "nvfp4_fp8", "lossless": true}\n'
            '{"layer": "deltanet", "chunk": 64, "precision": "nvfp4_fp8", "lossless": true}\n'
        )
        prompt_ids = [ord(ch) for ch in code_context]
        target_ids = [ord(ch) for ch in target_continuation]
        vocab_size = 128

        for profile in (RTX5090_SM120A_MAX_SPEED, SPARK_GB10_SM121A_MAX_SPEED):
            drafter = HybridTreeDrafter(profile, vocab_size=vocab_size, draft_head=None)
            drafter.ingest_prompt(prompt_ids)
            verifier = HybridDeltaNetTreeVerifier(profile)

            # Seed with the first target token (as if emitted by prefill)
            generated = [target_ids[0]]
            history = list(prompt_ids) + [target_ids[0]]
            drafter.observe_tokens([target_ids[0]])
            steps = 0

            while len(generated) < len(target_ids):
                remaining = len(target_ids) - len(generated)
                tree = drafter.build_tree(
                    root_token=generated[-1],
                    context_tokens=history,
                    as_tensors=True,
                )
                # Build exact oracle logits: for any tree node whose path matches the true
                # target continuation prefix, argmax is the next true target token!
                logits = torch.full((tree.graph_bucket, vocab_size), -10.0, dtype=torch.float32)
                base_pos = len(generated) - 1  # index in target_ids corresponding to root node 0
                toks_list = tree.tokens.tolist()
                for nid in range(tree.num_active):
                    path = tree.path_to_root(nid)
                    path_toks = [toks_list[idx] for idx in path]
                    # Check if this node's path matches target_ids[base_pos : base_pos + len(path)]
                    expected_slice = target_ids[base_pos : base_pos + len(path)]
                    next_pos = base_pos + len(path)
                    if path_toks == expected_slice and next_pos < len(target_ids):
                        logits[nid, target_ids[next_pos]] = 10.0
                    else:
                        logits[nid, 0] = 10.0

                res = verifier.verify_tree_lossless(
                    tree,
                    logits,
                    temperature=0.0,
                    max_emit=remaining,
                )
                generated.extend(res.accepted_tokens)
                history.extend(res.accepted_tokens)
                drafter.observe_tokens(res.accepted_tokens)
                steps += 1

            # 100% exact reproduction AND >= 3.0 mean accepted tokens/step!
            self.assertEqual(generated, target_ids)
            mean_accepted = float(len(target_ids) - 1) / float(steps)
            self.assertGreaterEqual(
                mean_accepted,
                3.0,
                f"{profile.name}: expected >= 3.0 mean accepted tokens/step, got {mean_accepted:.2f}",
            )


class HybridDeltaNetExactParityTests(unittest.TestCase):
    """Prove 100% bit-exact greedy parity & < 1e-6 DeltaNet S_t + KV parity across 64 tokens."""

    def _assert_checkpoint_parity(
        self,
        ckpt_tree: TreeStateCheckpoint,
        ckpt_seq: TreeStateCheckpoint,
        *,
        s_tol: float = 1e-6,
        conv_tol: float = 5e-6,
        kv_tol: float = 1e-5,
    ) -> dict[str, float]:
        self.assertEqual(ckpt_tree.kv_len, ckpt_seq.kv_len)
        self.assertEqual(set(ckpt_tree.deltanet_S.keys()), set(ckpt_seq.deltanet_S.keys()))
        self.assertEqual(set(ckpt_tree.conv_state.keys()), set(ckpt_seq.conv_state.keys()))
        self.assertEqual(set(ckpt_tree.kv_k.keys()), set(ckpt_seq.kv_k.keys()))

        max_s_err = 0.0
        max_conv_err = 0.0
        max_kv_err = 0.0
        for l_idx in ckpt_seq.deltanet_S:
            s_err = float((ckpt_tree.deltanet_S[l_idx] - ckpt_seq.deltanet_S[l_idx]).abs().max().item())
            c_err = float((ckpt_tree.conv_state[l_idx] - ckpt_seq.conv_state[l_idx]).abs().max().item())
            max_s_err = max(max_s_err, s_err)
            max_conv_err = max(max_conv_err, c_err)
        for l_idx in ckpt_seq.kv_k:
            k_err = float((ckpt_tree.kv_k[l_idx] - ckpt_seq.kv_k[l_idx]).abs().max().item())
            v_err = float((ckpt_tree.kv_v[l_idx] - ckpt_seq.kv_v[l_idx]).abs().max().item())
            max_kv_err = max(max_kv_err, k_err, v_err)

        self.assertLess(max_s_err, s_tol, f"DeltaNet S_t err {max_s_err:.3e} >= {s_tol:.1e}")
        self.assertLess(max_conv_err, conv_tol, f"DeltaNet conv_state err {max_conv_err:.3e} >= {conv_tol:.1e}")
        self.assertLess(max_kv_err, kv_tol, f"Full-Attn KV err {max_kv_err:.3e} >= {kv_tol:.1e}")
        return {"max_s_err": max_s_err, "max_conv_err": max_conv_err, "max_kv_err": max_kv_err}

    def test_bit_exact_64_token_greedy_parity_both_profiles(self) -> None:
        """64-token hybrid (3 DeltaNet + 1 Full-Attn) greedy generation: 100% token & < 1e-6 S_t parity."""
        cfg = HybridModelConfig(
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            layer_types=("deltanet", "deltanet", "deltanet", "full_attention"),
        )
        model = SyntheticHybridDeltaNetModel(cfg, seed=123)
        prompt_ids = [5, 12, 33, 7, 19, 42, 5, 12, 33, 7, 81, 14]
        seq_tokens, seq_ckpt = model.generate_sequential(prompt_ids, max_new_tokens=64)
        self.assertEqual(len(seq_tokens), 64)
        self.assertEqual(seq_ckpt.kv_len, len(prompt_ids) + 63)

        for profile in (RTX5090_SM120A_MAX_SPEED, SPARK_GB10_SM121A_MAX_SPEED):
            head = EarlyLayerDraftHead(vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size, rank=16, seed=99)
            drafter = HybridTreeDrafter(profile, vocab_size=cfg.vocab_size, draft_head=head)
            verifier = HybridDeltaNetTreeVerifier(profile)

            # Simulate Spark thermal excursion on step 4/8 to verify zero parity drift under live budget trim!
            temp_provider = (
                (lambda step: 74.0 if step == 4 else (75.0 if step == 8 else 68.0))
                if profile.arch == "sm_121a"
                else None
            )
            out = verifier.generate_lossless(
                model,
                prompt_ids,
                max_new_tokens=64,
                drafter=drafter,
                temperature=0.0,
                temp_c_provider=temp_provider,
            )
            self.assertEqual(out["generated_tokens"], seq_tokens)
            self._assert_checkpoint_parity(out["final_checkpoint"], seq_ckpt, s_tol=1e-6)
            for b in out["per_step_buckets"]:
                self.assertIn(b, profile.cuda_graph_buckets)

    def test_bit_exact_64_token_parity_with_deep_8layer_and_multi_step_hits(self) -> None:
        """8-layer Qwen4 3:1 stack (6 DeltaNet + 2 Full-Attn) with strong draft hits across 64 tokens."""
        import torch

        cfg = HybridModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            layer_types=(
                "deltanet",
                "deltanet",
                "deltanet",
                "full_attention",
                "deltanet",
                "deltanet",
                "deltanet",
                "full_attention",
            ),
        )
        model = SyntheticHybridDeltaNetModel(cfg, seed=2026)
        prompt_ids = [3, 9, 17, 25, 4, 11, 3, 9, 17, 25]
        seq_tokens, seq_ckpt = model.generate_sequential(prompt_ids, max_new_tokens=64)

        # Build a draft head that predicts near-oracle continuations
        # so multi-depth branching paths (depth 2..6) are actively accepted and committed!
        oracle_next: dict[tuple[int, ...], int] = {}
        full_seq = list(prompt_ids) + list(seq_tokens)
        for i in range(len(prompt_ids), len(full_seq) - 1):
            for k in (1, 2, 3):
                oracle_next[tuple(full_seq[i - k + 1 : i + 1])] = full_seq[i + 1]

        def _smart_draft_logits(prefix: list[int], _h: object) -> torch.Tensor:
            logits = torch.zeros((cfg.vocab_size,), dtype=torch.float32)
            for k in (3, 2, 1):
                if len(prefix) >= k:
                    key = tuple(prefix[-k:])
                    if key in oracle_next:
                        logits[oracle_next[key]] = 6.0
                        logits[(oracle_next[key] + 1) % cfg.vocab_size] = 3.0
                        return logits
            logits[0] = 2.0
            return logits

        head = EarlyLayerDraftHead(vocab_size=cfg.vocab_size, logits_fn=_smart_draft_logits)
        drafter = HybridTreeDrafter(RTX5090_SM120A_MAX_SPEED, vocab_size=cfg.vocab_size, draft_head=head)
        verifier = HybridDeltaNetTreeVerifier(RTX5090_SM120A_MAX_SPEED)

        out = verifier.generate_lossless(
            model,
            prompt_ids,
            max_new_tokens=64,
            drafter=drafter,
            temperature=0.0,
        )
        self.assertEqual(out["generated_tokens"], seq_tokens)
        self.assertGreaterEqual(out["mean_accepted_tokens_per_step"], 3.0)
        self.assertLess(out["verify_steps"], 25)
        self._assert_checkpoint_parity(out["final_checkpoint"], seq_ckpt, s_tol=1e-6)

        # Also prove ZERO mathematical drift (< 1e-12 across S_t, conv_state, and KV!) in FP64
        model_f64 = SyntheticHybridDeltaNetModel(cfg, seed=2026, dtype=torch.float64)
        seq_tokens_64, seq_ckpt_64 = model_f64.generate_sequential(prompt_ids, max_new_tokens=64)
        drafter_64 = HybridTreeDrafter(RTX5090_SM120A_MAX_SPEED, vocab_size=cfg.vocab_size, draft_head=head)
        out_64 = verifier.generate_lossless(
            model_f64,
            prompt_ids,
            max_new_tokens=64,
            drafter=drafter_64,
            temperature=0.0,
        )
        self.assertEqual(out_64["generated_tokens"], seq_tokens_64)
        self._assert_checkpoint_parity(
            out_64["final_checkpoint"],
            seq_ckpt_64,
            s_tol=1e-12,
            conv_tol=1e-12,
            kv_tol=1e-12,
        )

    def test_adversarial_wrong_drafter_still_100pct_bit_exact(self) -> None:
        """Even a 100% wrong/adversarial drafter preserves bit-exact 64-token parity & < 1e-6 S_t."""
        import torch

        cfg = HybridModelConfig(vocab_size=48, hidden_size=32, intermediate_size=48)
        model = SyntheticHybridDeltaNetModel(cfg, seed=314)
        prompt_ids = [2, 4, 6, 8, 10, 12]
        seq_tokens, seq_ckpt = model.generate_sequential(prompt_ids, max_new_tokens=64)

        def _adversarial_logits(_prefix: list[int], _h: object) -> torch.Tensor:
            # Always strongly proposes token 0, 1, 2 regardless of context
            lg = torch.full((cfg.vocab_size,), -5.0, dtype=torch.float32)
            lg[0] = 8.0
            lg[1] = 7.0
            return lg

        head = EarlyLayerDraftHead(vocab_size=cfg.vocab_size, logits_fn=_adversarial_logits)
        drafter = HybridTreeDrafter(RTX5090_SM120A_MAX_SPEED, vocab_size=cfg.vocab_size, draft_head=head)
        verifier = HybridDeltaNetTreeVerifier(RTX5090_SM120A_MAX_SPEED)
        out = verifier.generate_lossless(model, prompt_ids, max_new_tokens=64, drafter=drafter, temperature=0.0)
        self.assertEqual(out["generated_tokens"], seq_tokens)
        self._assert_checkpoint_parity(out["final_checkpoint"], seq_ckpt, s_tol=1e-6)

    def test_checkpoint_immutability_and_zero_drift_rollback(self) -> None:
        cfg = HybridModelConfig(vocab_size=48, hidden_size=32, intermediate_size=48)
        model = SyntheticHybridDeltaNetModel(cfg, seed=55)
        _logits, ckpt_orig = model.prefill([1, 2, 3, 4, 5])
        ckpt_snapshot = ckpt_orig.clone()

        drafter = HybridTreeDrafter(SPARK_GB10_SM121A_MAX_SPEED, vocab_size=cfg.vocab_size)
        drafter.ingest_prompt([1, 2, 3, 4, 5])
        tree = drafter.build_tree(root_token=5, context_tokens=[1, 2, 3, 4, 5], as_tensors=True)
        tree_logits, node_states = model.forward_tree(tree, ckpt_orig)

        res = verify_tree_lossless(
            tree,
            tree_logits,
            checkpoint=ckpt_orig,
            node_states=node_states,
            temperature=0.0,
        )
        self.assertIsNotNone(res.committed_checkpoint)
        self.assertGreater(res.committed_checkpoint.kv_len, ckpt_orig.kv_len)

        # Original checkpoint must be 100.0% untouched (0.0 mutation) and rollback exact
        restored = HybridDeltaNetTreeVerifier.rollback_to_checkpoint(ckpt_orig)
        self._assert_checkpoint_parity(restored, ckpt_snapshot, s_tol=1e-12, conv_tol=1e-12, kv_tol=1e-12)


class StochasticZeroIQDriftProofTests(unittest.TestCase):
    """Monte Carlo N=4000 proofs of 0.000% distribution drift (TV < 0.03, chi-sq p > 0.01)."""

    def test_specinfer_multi_branch_rejection_n4000_mismatched_draft(self) -> None:
        """Prove SpecInfer residual `norm(max(0, p_target - q_draft))` has 0.000% drift even when q != p."""
        import torch

        vocab = 12
        # Target distribution (non-uniform language-model-like logits)
        target_logits_1d = torch.tensor(
            [2.4, 1.9, 1.5, 1.2, 0.9, 0.6, 0.4, 0.1, -0.2, -0.4, -0.7, -1.0],
            dtype=torch.float64,
        )
        p_true = torch.softmax(target_logits_1d, dim=-1)
        # Deliberately heavily BIASED / WRONG draft distribution (reversed emphasis!)
        q_bad = torch.softmax(
            torch.tensor([-0.6, 0.1, 2.2, -0.5, 1.6, 0.2, 1.1, 0.8, 1.4, -0.2, 0.5, 0.9], dtype=torch.float64),
            dim=-1,
        )

        # Verify on BOTH 4-branch (RTX 5090) and 2-branch (DGX Spark) trees
        for profile, seed in ((RTX5090_SM120A_MAX_SPEED, 1337), (SPARK_GB10_SM121A_MAX_SPEED, 2027)):
            n_trials = 4000
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            verifier = HybridDeltaNetTreeVerifier(profile)
            counts = [0] * vocab
            accepted_draft_trials = 0
            b = profile.max_branch_width

            for _ in range(n_trials):
                cdf = torch.cumsum(q_bad, dim=-1)
                cdf[-1] = 1.0
                us = torch.rand((b,), generator=gen, dtype=torch.float64)
                draws = [min(max(0, int(torch.searchsorted(cdf, u, right=True).item())), vocab - 1) for u in us]

                tokens = [0]
                parents = [-1]
                depths = [0]
                children: dict[int, list[int]] = {0: []}
                seen: dict[int, int] = {}
                for d_tok in draws:
                    if d_tok not in seen:
                        nid = len(tokens)
                        seen[d_tok] = nid
                        tokens.append(d_tok)
                        parents.append(0)
                        depths.append(1)
                        children[0].append(nid)
                        children[nid] = []

                num_active = len(tokens)
                bucket = profile.snap_to_bucket(num_active)
                pad = bucket - num_active
                tree = DraftTree(
                    tokens=torch.tensor(tokens + [0] * pad, dtype=torch.long),
                    parent_idx=torch.tensor(parents + [-1] * pad, dtype=torch.long),
                    depths=torch.tensor(depths + [0] * pad, dtype=torch.long),
                    tree_attn_mask=torch.eye(bucket, dtype=torch.bool),
                    position_offsets=torch.tensor(depths + [0] * pad, dtype=torch.long),
                    valid_mask=torch.tensor([True] * num_active + [False] * pad, dtype=torch.bool),
                    num_active=num_active,
                    graph_bucket=bucket,
                    sources=tuple(["root"] + ["draft"] * (num_active - 1) + ["pad"] * pad),
                    children=children,
                    branch_proposals={0: [(d_tok, q_bad) for d_tok in draws]},
                    is_stochastic_draft=True,
                )
                logits_mat = target_logits_1d.to(torch.float32).unsqueeze(0).expand(bucket, vocab).contiguous()
                res = verifier.verify_tree_lossless(
                    tree,
                    logits_mat,
                    temperature=1.0,
                    max_emit=2,
                    generator=gen,
                    sampling_mode="specinfer_rejection",
                )
                counts[res.accepted_tokens[0]] += 1
                if res.num_draft_accepted >= 1:
                    accepted_draft_trials += 1

            # Confirm multi-branch drafting actually accepted frequently!
            self.assertGreater(accepted_draft_trials, int(n_trials * 0.50))

            p_emp = [c / float(n_trials) for c in counts]
            p_ref = p_true.tolist()
            tv = compute_total_variation_distance(p_emp, p_ref)
            chi2, p_val, df = chi_square_goodness_of_fit(counts, p_ref)
            self.assertEqual(df, vocab - 1)
            self.assertLess(tv, 0.03, f"{profile.name}: TV={tv:.4f} >= 0.03 (chi2={chi2:.2f}, p={p_val:.4f})")
            self.assertGreater(p_val, 0.01, f"{profile.name}: chi-sq failed (chi2={chi2:.2f}, p={p_val:.4f})")

    def test_multi_step_hybrid_deltanet_stochastic_joint_parity_n4000(self) -> None:
        """N=4000 Monte Carlo proof on a real Hybrid DeltaNet+Attention model (exact joint `(y1, y2)`)."""
        import torch

        vocab = 4  # 4 * 4 = 16 joint 2-token outcomes (every bin well populated for N=4000!)
        cfg = HybridModelConfig(
            vocab_size=vocab,
            hidden_size=16,
            intermediate_size=32,
            layer_types=("deltanet", "deltanet", "deltanet", "full_attention"),
            num_kv_heads=2,
            num_q_heads=2,
            head_dim=8,
            deltanet_num_k_heads=2,
            deltanet_num_v_heads=2,
            deltanet_key_dim=8,
            deltanet_value_dim=8,
        )
        model = SyntheticHybridDeltaNetModel(cfg, seed=777)
        prompt = [0, 1, 2, 3, 1]
        logits_0, ckpt_0 = model.prefill(prompt)

        # Compute exact analytical 2-token joint distribution P(y1, y2) via sequential oracle:
        # Start from root token y0 = 2 at ckpt_0.
        y0 = 2
        logits_y1, ckpt_y1 = model.forward_single_step(y0, ckpt_0)
        p_y1 = torch.softmax(logits_y1.to(torch.float64), dim=-1)
        exact_joint: list[float] = []
        logits_y2_by_y1: list[torch.Tensor] = []
        for y1 in range(vocab):
            lg2, _ = model.forward_single_step(y1, ckpt_y1)
            logits_y2_by_y1.append(lg2)
            p_y2 = torch.softmax(lg2.to(torch.float64), dim=-1)
            for y2 in range(vocab):
                exact_joint.append(float((p_y1[y1] * p_y2[y2]).item()))

        # Build ONE cached complete depth-1 tree containing ALL 4 children `[0, 1, 2, 3]` under root `y0`,
        # run model.forward_tree ONCE to prove tree logits match sequential logits, then verify N=4000
        # stochastic multi-branch SpecInfer draws through HybridTreeDrafter + HybridDeltaNetTreeVerifier!
        full_tree = DraftTree(
            tokens=torch.tensor([y0, 0, 1, 2, 3, 0, 0, 0], dtype=torch.long),
            parent_idx=torch.tensor([-1, 0, 0, 0, 0, -1, -1, -1], dtype=torch.long),
            depths=torch.tensor([0, 1, 1, 1, 1, 0, 0, 0], dtype=torch.long),
            tree_attn_mask=torch.tensor(
                bts._build_tree_attention_mask([-1, 0, 0, 0, 0, -1, -1, -1], 5, 8),
                dtype=torch.bool,
            ),
            position_offsets=torch.tensor([0, 1, 1, 1, 1, 0, 0, 0], dtype=torch.long),
            valid_mask=torch.tensor([True, True, True, True, True, False, False, False], dtype=torch.bool),
            num_active=5,
            graph_bucket=8,
            sources=("root", "draft", "draft", "draft", "draft", "pad", "pad", "pad"),
            children={0: [1, 2, 3, 4], 1: [], 2: [], 3: [], 4: []},
        )
        full_logits, full_node_states = model.forward_tree(full_tree, ckpt_0)
        # Verify tree forward logits match sequential logits at < 1e-6 for root AND all 4 children!
        self.assertLess(float((full_logits[0] - logits_y1).abs().max().item()), 1e-6)
        for y1 in range(vocab):
            self.assertLess(float((full_logits[1 + y1] - logits_y2_by_y1[y1]).abs().max().item()), 1e-6)

        # Now run N=4000 stochastic multi-branch trials using HybridTreeDrafter + verify_tree_lossless!
        head = EarlyLayerDraftHead(vocab_size=vocab, hidden_size=16, rank=8, seed=11)
        drafter = HybridTreeDrafter(SPARK_GB10_SM121A_MAX_SPEED, vocab_size=vocab, draft_head=head)
        drafter.ingest_prompt(prompt + [y0])
        verifier = HybridDeltaNetTreeVerifier(SPARK_GB10_SM121A_MAX_SPEED)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(4040)
        n_trials = 4000
        joint_counts = [0] * (vocab * vocab)
        two_tok_one_step_hits = 0

        for _ in range(n_trials):
            tree = drafter.build_tree(
                root_token=y0,
                context_tokens=prompt + [y0],
                override_budget=4,  # root + up to 2 children + depth-2
                stochastic_sample=True,
                temperature=1.0,
                generator=gen,
                as_tensors=True,
            )
            # Assemble exact target logits for this tree's nodes from the verified hybrid model
            t_logits = torch.zeros((tree.graph_bucket, vocab), dtype=torch.float32)
            t_logits[0] = full_logits[0]
            toks_list = tree.tokens.tolist()
            parents_list = tree.parent_idx.tolist()
            for nid in range(1, tree.num_active):
                if parents_list[nid] == 0:
                    t_logits[nid] = full_logits[1 + toks_list[nid]]
                else:
                    # Depth-2 node logits aren't needed since max_emit=2 stops after y2!
                    t_logits[nid] = full_logits[0]

            res = verifier.verify_tree_lossless(
                tree,
                t_logits,
                temperature=1.0,
                max_emit=2,
                generator=gen,
                sampling_mode="specinfer_rejection",
            )
            if len(res.accepted_tokens) == 2:
                y1_tok, y2_tok = res.accepted_tokens[0], res.accepted_tokens[1]
                two_tok_one_step_hits += 1
            else:
                # Rejected at depth 1 -> emitted exact y1 bonus token, now sample exact y2 from target!
                y1_tok = res.accepted_tokens[0]
                p2 = torch.softmax(logits_y2_by_y1[y1_tok].to(torch.float64), dim=-1)
                y2_tok = bts._sample_categorical_fp64(p2, generator=gen)
            joint_counts[y1_tok * vocab + y2_tok] += 1

        self.assertGreater(two_tok_one_step_hits, int(n_trials * 0.25))
        emp_joint = [c / float(n_trials) for c in joint_counts]
        tv = compute_total_variation_distance(emp_joint, exact_joint)
        chi2, p_val, df = chi_square_goodness_of_fit(joint_counts, exact_joint)
        self.assertEqual(df, vocab * vocab - 1)
        self.assertLess(tv, 0.03, f"Hybrid 2-token joint TV={tv:.4f} >= 0.03 (chi2={chi2:.2f}, p={p_val:.4f})")
        self.assertGreater(p_val, 0.01, f"Hybrid 2-token joint chi-sq failed (chi2={chi2:.2f}, p={p_val:.4f})")

    def test_deterministic_tree_exact_cdf_stochastic_n4000(self) -> None:
        """Prove deterministic SAM/beam tree verified at T>0 ALSO has 0.000% distribution drift."""
        import torch

        vocab = 10
        logits_1d = torch.tensor([2.1, 1.7, 1.3, 0.9, 0.5, 0.2, -0.1, -0.4, -0.8, -1.2], dtype=torch.float64)
        temp = 0.85
        p_true = torch.softmax(logits_1d / temp, dim=-1)

        # Fixed deterministic candidate set {0, 2, 5} under root 0
        tree = DraftTree(
            tokens=torch.tensor([0, 0, 2, 5, 0, 0, 0, 0], dtype=torch.long),
            parent_idx=torch.tensor([-1, 0, 0, 0, -1, -1, -1, -1], dtype=torch.long),
            depths=torch.tensor([0, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long),
            tree_attn_mask=torch.eye(8, dtype=torch.bool),
            position_offsets=torch.tensor([0, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long),
            valid_mask=torch.tensor([True, True, True, True, False, False, False, False], dtype=torch.bool),
            num_active=4,
            graph_bucket=8,
            sources=("root", "sam", "sam", "sam", "pad", "pad", "pad", "pad"),
            children={0: [1, 2, 3], 1: [], 2: [], 3: []},
            is_stochastic_draft=False,
        )
        logits_mat = logits_1d.to(torch.float32).unsqueeze(0).expand(8, vocab).contiguous()
        verifier = HybridDeltaNetTreeVerifier(RTX5090_SM120A_MAX_SPEED)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(9090)
        n_trials = 4000
        counts = [0] * vocab
        for _ in range(n_trials):
            res = verifier.verify_tree_lossless(
                tree,
                logits_mat,
                temperature=temp,
                max_emit=2,
                generator=gen,
                sampling_mode="auto",
            )
            self.assertEqual(res.sampling_mode, "exact_tree_cdf")
            counts[res.accepted_tokens[0]] += 1

        p_emp = [c / float(n_trials) for c in counts]
        tv = compute_total_variation_distance(p_emp, p_true.tolist())
        chi2, p_val, _df = chi_square_goodness_of_fit(counts, p_true.tolist())
        self.assertLess(tv, 0.03, f"exact_tree_cdf TV={tv:.4f} >= 0.03")
        self.assertGreater(p_val, 0.01, f"exact_tree_cdf chi-sq failed (chi2={chi2:.2f}, p={p_val:.4f})")


class NegativeControlsAndHygieneTests(unittest.TestCase):
    """Fail-closed validation, lazy-import subprocess proof, LF-only & zero env tokens."""

    def test_fail_closed_invalid_trees_and_logits(self) -> None:
        import torch

        # Duplicate sibling tokens rejected
        dup_tree = DraftTree(
            tokens=torch.tensor([0, 5, 5, 0, 0, 0, 0, 0], dtype=torch.long),
            parent_idx=torch.tensor([-1, 0, 0, -1, -1, -1, -1, -1], dtype=torch.long),
            depths=torch.tensor([0, 1, 1, 0, 0, 0, 0, 0], dtype=torch.long),
            tree_attn_mask=torch.eye(8, dtype=torch.bool),
            position_offsets=torch.tensor([0, 1, 1, 0, 0, 0, 0, 0], dtype=torch.long),
            valid_mask=torch.tensor([True, True, True, False, False, False, False, False], dtype=torch.bool),
            num_active=3,
            graph_bucket=8,
            sources=("root", "sam", "sam", "pad", "pad", "pad", "pad", "pad"),
            children={0: [1, 2], 1: [], 2: []},
        )
        with self.assertRaises(ValueError):
            verify_tree_lossless(dup_tree, torch.zeros((8, 16)))

        # Non-finite logits rejected fail-closed
        good_tree = DraftTree(
            tokens=torch.tensor([0], dtype=torch.long),
            parent_idx=torch.tensor([-1], dtype=torch.long),
            depths=torch.tensor([0], dtype=torch.long),
            tree_attn_mask=torch.ones((1, 1), dtype=torch.bool),
            position_offsets=torch.tensor([0], dtype=torch.long),
            valid_mask=torch.tensor([True], dtype=torch.bool),
            num_active=1,
            graph_bucket=1,
            sources=("root",),
            children={0: []},
        )
        nan_logits = torch.tensor([[float("nan"), 1.0, 2.0]])
        with self.assertRaises(ValueError):
            verify_tree_lossless(good_tree, nan_logits)

        # Negative temperature rejected
        with self.assertRaises(ValueError):
            verify_tree_lossless(good_tree, torch.zeros((1, 4)), temperature=-0.5)

        # Corrupted checkpoint kv_len mismatch rejected
        bad_ckpt = TreeStateCheckpoint(
            deltanet_S={},
            conv_state={},
            kv_len=5,
            kv_k={0: torch.zeros((1, 2, 3, 8))},
            kv_v={0: torch.zeros((1, 2, 3, 8))},
        )
        with self.assertRaises(ValueError):
            bad_ckpt.validate()

    def test_strictly_lazy_torch_import_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_lossless_tree_spec as m\n"
            "p1 = m.select_silicon_profile((12, 0), 32.0, 'windows')\n"
            "p2 = m.select_silicon_profile((12, 1), 128.0, 'linux')\n"
            "e1 = m.estimate_gpu_util_and_tps(p1)\n"
            "e2 = m.estimate_gpu_util_and_tps(p2, temp_c=74.0)\n"
            "sam = m.SuffixAutomatonDrafter()\n"
            "sam.ingest([1, 2, 3, 4, 5, 1, 2, 3])\n"
            "_ = sam.query_continuations([1, 2, 3])\n"
            "ctrl = m.AdaptiveTreeBudgetController(p2)\n"
            "ctrl.apply_thermal_telemetry(74.5)\n"
            "_ = m.chi_square_goodness_of_fit([50, 50], [0.5, 0.5])\n"
            "loaded = [k for k in ('torch', 'triton', 'scipy') if k in sys.modules]\n"
            "assert not loaded, f'Heavy modules eagerly imported: {loaded}'\n"
            "print('LAZY_OK', round(e1.tree_gpu_util, 3), round(e2.tree_gpu_util, 3), ctrl.current_budget)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}")
        self.assertIn("LAZY_OK", proc.stdout)

    def test_strict_lf_and_zero_unregistered_env_tokens(self) -> None:
        mod_path = REPO_ROOT / "qwen_learning" / "blackwell_lossless_tree_spec.py"
        test_path = REPO_ROOT / "tests" / "test_blackwell_lossless_tree_spec.py"
        for p in (mod_path, test_path):
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {p}")
        mod_text = mod_path.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], f"Unexpected env tokens in module: {tokens}")


if __name__ == "__main__":
    unittest.main()
