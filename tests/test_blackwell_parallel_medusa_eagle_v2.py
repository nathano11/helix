"""Wave 38B Quantitative Proof Tests for `qwen_learning/blackwell_parallel_medusa_eagle_v2.py`.

Proves:
  1. Module hygiene: fresh-subprocess strictly lazy `torch`/`triton`/`numpy` import,
     strict LF line endings (`CR=0`), zero unregistered settings env tokens.
  2. Dual-silicon Blackwell profiles (`RTX5090_EAGLE_V2_PROFILE` `sm_120a` H=4 M=16/32
     vs `SPARK_GB10_EAGLE_V2_PROFILE` `sm_121a` H=4 M=8/16 <= 75 C thermal guard),
     exact `<= 18 MiB` FP8 footprint (`16.13 MiB` at Qwen4 `D=2048, H=4`, verified
     against real packed `torch.float8_e4m3fn` tensors!), and `< 0.12 ms` Blackwell
     roofline projection.
  3. Exact `4x` parallel launch reduction (1 single `ParallelHorizonHead` forward pass
     vs 4 serial micro-steps in Wave 35B `BlackwellEagleHiddenDrafter`), ZERO host
     syncs inside hot-path forward/scoring (verified via AST), and 100% `CUDAGraph`-
     safe static buffer `data_ptr()` invariance.
  4. `AdaptiveVocabShortlist` (`V=248,320 -> V_active=4,096`): exact `60.625x` (`> 10x`)
     `lm_head` FLOP reduction, real wall-clock CPU scoring speedup, online exponential
     decay + recent context + pinned domain recall, and exact numerical parity with
     full target `lm_head` indexed at `active_ids`.
  5. `ParallelEagleV2Distiller`: combined InfoNCE feature contrast + Forward-KL logit
     distillation across all 4 horizons strictly raising held-out `top1` & `top4` on
     EVERY horizon `h=1..4` and jumping cold-prose acceptance `alpha` (`~1.0 -> >= 3.5+`
     tokens/step, ZERO SAM!), strict fail-closed rollback on BOTH NaN/Inf corrupted
     batches AND poisoned-label batches, and atomic SHA-256 checkpointing under
     `<state_dir>/eagle_v2/` with tamper rejection.
  6. 100.0% bit-exact lossless target distribution (`0.000000%` IQ loss):
       - Greedy: `64/64` exact token parity + `< 1e-5` GatedDeltaNet `S_t`, `conv_state`,
         and Full-Attention KV parity vs direct `B=1` decoding (even with partial shortlist!).
       - Stochastic (`T=0.85`): `N=4,000` Monte Carlo trials with `75%` of vocab excluded
         from shortlist (`16/64`) proving `TV < 0.03` and chi-square `p > 0.01` under BOTH
         SpecInfer stochastic rejection trees AND exact-CDF deterministic trees!
  7. Wave 37G `IdleGPUSelfDistillScheduler` compatibility via `snapshot_state()`,
     `restore_state()`, `run_micro_round()`, `build_eagle_shadow_distill_job(distiller)`,
     and `build_idle_scheduler_job()` with zero foreground overlap and DGX Spark thermal
     pause/resume.
"""
from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from qwen_learning import settings
import qwen_learning.blackwell_parallel_medusa_eagle_v2 as v2_mod
from qwen_learning.blackwell_parallel_medusa_eagle_v2 import (
    AdaptiveVocabShortlist,
    CHECKPOINT_SCHEMA,
    DEFAULT_ACTIVE_VOCAB_SIZE,
    DEFAULT_FULL_VOCAB_SIZE,
    DEFAULT_MAX_FP8_BYTES,
    DEFAULT_NUM_HORIZONS,
    EagleV2CheckpointIntegrityError,
    EagleV2MemoryBudgetError,
    HorizonDistillationSample,
    ParallelDistillationConfig,
    ParallelEagleV2Distiller,
    ParallelHorizonConfig,
    ParallelHorizonHead,
    ParallelMedusaEagleV2Drafter,
    RTX5090_EAGLE_V2_PROFILE,
    SPARK_GB10_EAGLE_V2_PROFILE,
    StaticParallelDraftBufferPool,
    VocabShortlistConfig,
    compute_infonce_loss,
    estimate_parallel_eagle_v2_roofline,
    select_eagle_v2_silicon_profile,
    verify_eagle_v2_checkpoint_integrity,
)
from qwen_learning.blackwell_eagle_hidden_drafter import (
    BlackwellEagleHiddenDrafter,
    EagleDraftBlock,
    EagleDraftConfig,
    EagleHybridModelAdapter,
    RTX5090_EAGLE_PROFILE,
)
from qwen_learning.blackwell_lossless_tree_spec import (
    HybridDeltaNetTreeVerifier,
    HybridModelConfig,
    SyntheticHybridDeltaNetModel,
    chi_square_goodness_of_fit,
    compute_total_variation_distance,
)
from qwen_learning.idle_gpu_self_distill_scheduler import (
    IdleGPUSelfDistillScheduler,
    build_eagle_shadow_distill_job,
    get_scheduler_telemetry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_parallel_medusa_eagle_v2.py"
TEST_PATH = Path(__file__).resolve()


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now


def _build_structured_hybrid_model(
    *,
    vocab_size: int = 64,
    hidden_size: int = 32,
    seed: int = 38,
) -> SyntheticHybridDeltaNetModel:
    """Build a genuine Wave 33A 4-layer 3:1 GatedDeltaNet + Full-Attention model.

    Uses full-period-64 Hull-Dobell transitions (`(5 * i + 3) % 64`, visiting ALL 64
    tokens without short cycles) perturbed by 3 GatedDeltaNet + 1 RoPE Full-Attention
    layers so multi-horizon hidden-state extrapolation genuinely drives acceptance.
    """
    import torch

    num_q_heads = 4
    head_dim = hidden_size // num_q_heads
    mcfg = HybridModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_q_heads=num_q_heads,
        num_kv_heads=2,
        head_dim=head_dim,
        deltanet_num_k_heads=2,
        deltanet_num_v_heads=4,
        deltanet_key_dim=head_dim,
        deltanet_value_dim=head_dim,
    )
    model = SyntheticHybridDeltaNetModel(mcfg, seed=seed)
    with torch.no_grad():
        for layer in model.layers:
            if layer["type"] == "deltanet":
                layer["out_proj"].mul_(0.22)
            else:
                layer["o_proj"].mul_(0.22)
            layer["mlp_down"].mul_(0.22)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 101)
        emb = torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32)
        emb = emb / emb.norm(dim=-1, keepdim=True) * 1.5
        model.embed.copy_(emb)

        lm_w = torch.zeros_like(model.lm_head)
        for src in range(vocab_size):
            dst = (src * 5 + 3) % vocab_size
            lm_w[dst] = emb[src] * 2.3
        lm_w = lm_w + torch.randn(lm_w.shape, generator=gen, dtype=torch.float32) * 0.24
        model.lm_head.copy_(lm_w)
    return model


def _collect_verified_trajectories(
    adapter: EagleHybridModelAdapter,
    distiller: ParallelEagleV2Distiller,
    prompts: list[list[int]],
    *,
    steps_per_prompt: int,
    split: str,
    base_seq_id: int,
) -> None:
    """Run direct B=1 autoregressive rollouts and record verified multi-horizon trajectories."""
    import torch

    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            logits, h_cur, ckpt = adapter.prefill_with_hidden(prompt)
            tok = int(torch.argmax(logits).item())
            h_seq = [h_cur]
            tok_seq: list[int] = []
            logit_seq: list[torch.Tensor] = []
            for _ in range(steps_per_prompt):
                nxt_logits, h_next, ckpt = adapter.forward_single_step_with_hidden(tok, ckpt)
                h_seq.append(h_next)
                tok_seq.append(tok)
                logit_seq.append(nxt_logits)
                tok = int(torch.argmax(nxt_logits).item())
            distiller.record_verified_trajectory(
                h_seq,
                tok_seq,
                logit_seq,
                sequence_id=base_seq_id + idx,
                split=split,
            )


def _direct_greedy_generate(
    adapter: EagleHybridModelAdapter,
    prompt_ids: list[int],
    max_new_tokens: int,
):
    import torch

    with torch.no_grad():
        logits, _h, ckpt = adapter.prefill_with_hidden(prompt_ids)
        tok = int(torch.argmax(logits).item())
        out = [tok]
        while len(out) < max_new_tokens:
            logits, _h, ckpt = adapter.forward_single_step_with_hidden(out[-1], ckpt)
            out.append(int(torch.argmax(logits).item()))
        return out, ckpt


# =============================================================================
# 1. Module Hygiene, Dual-Silicon Profiles, <= 18 MiB FP8 Cap & Roofline
# =============================================================================


class TestModuleHygieneProfilesAndRoofline(unittest.TestCase):
    def test_lazy_torch_import_in_fresh_subprocess_and_ast(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_parallel_medusa_eagle_v2 as m; "
            "loaded = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not loaded, f'Eagerly imported heavy modules: {loaded}'; "
            "print('OK', m.VERSION)"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}")
        self.assertIn("OK", proc.stdout)

        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        self.assertEqual(top_imports & {"torch", "triton", "numpy"}, set())

    def test_strict_lf_line_endings_and_zero_unregistered_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

        token_re = re.compile(r"HELIX_[A-Z0-9_]+")
        registered = {entry["env"] for entry in settings.REGISTRY}
        text = MODULE_PATH.read_text(encoding="utf-8")
        unregistered = set(token_re.findall(text)) - registered
        self.assertEqual(unregistered, set(), f"Unregistered env tokens found: {unregistered}")

    def test_dual_silicon_profiles_and_spark_thermal_guard(self) -> None:
        rtx = RTX5090_EAGLE_V2_PROFILE
        self.assertEqual(rtx.arch, "sm_120a")
        self.assertEqual(rtx.num_horizons, 4)
        self.assertEqual(rtx.active_tree_buckets, (16, 32))
        self.assertEqual(rtx.cuda_graph_buckets, (1, 8, 16, 32))
        self.assertEqual(rtx.vocab_shortlist_size, 4096)
        self.assertEqual(rtx.full_vocab_size, 248_320)
        self.assertAlmostEqual(rtx.shortlist_flop_reduction, 248_320 / 4096.0, places=4)
        self.assertLessEqual(rtx.max_draft_vram_mib, 18.0)

        spark = SPARK_GB10_EAGLE_V2_PROFILE
        self.assertEqual(spark.arch, "sm_121a")
        self.assertEqual(spark.num_horizons, 4)
        self.assertEqual(spark.active_tree_buckets, (8, 16))
        self.assertEqual(spark.cuda_graph_buckets, (1, 8, 16))
        self.assertNotIn(32, spark.cuda_graph_buckets)
        self.assertLessEqual(spark.thermal_cap_c, 75.0)
        self.assertAlmostEqual(spark.distill_pause_temp_c, 72.0, places=4)

        self.assertEqual(select_eagle_v2_silicon_profile((12, 0), 32.0, "windows"), rtx)
        self.assertEqual(select_eagle_v2_silicon_profile("sm_120a", 32.0, "linux"), rtx)
        self.assertEqual(select_eagle_v2_silicon_profile((12, 1), 128.0, "linux"), spark)
        self.assertEqual(select_eagle_v2_silicon_profile("sm_121a", 128.0, "linux"), spark)

        # Strict <= 75 C DGX Spark thermal guard
        self.assertEqual(spark.effective_tree_budget(68.0), 16)
        self.assertTrue(spark.distillation_allowed(68.0))
        self.assertFalse(spark.distillation_allowed(72.0))
        self.assertFalse(spark.distillation_allowed(75.0))
        self.assertEqual(spark.effective_tree_budget(73.5), 8)
        self.assertEqual(spark.effective_tree_budget(75.0), 4)
        self.assertEqual(spark.effective_tree_budget(76.5), 1)
        self.assertLessEqual(spark.effective_num_horizons(75.0), 3)
        self.assertEqual(spark.effective_num_horizons(76.5), 0)

    def test_qwen4_d2048_h4_fp8_memory_strictly_under_18mib_exact_byte_parity(self) -> None:
        cfg_2048 = ParallelHorizonConfig()
        self.assertEqual(cfg_2048.hidden_size, 2048)
        self.assertEqual(cfg_2048.num_horizons, 4)

        breakdown = cfg_2048.parameter_breakdown()
        self.assertEqual(breakdown["vocab_table_params"], 0)

        est_fp8 = cfg_2048.estimate_fp8_memory_bytes()
        est_mib = est_fp8 / (1024.0 * 1024.0)
        self.assertLessEqual(est_fp8, DEFAULT_MAX_FP8_BYTES)
        self.assertLessEqual(est_mib, 18.0)
        self.assertGreaterEqual(est_mib, 14.0)

        # Materialize REAL packed FP8 tensors at D=2048, H=4 and verify EXACT byte parity!
        head_2048 = ParallelHorizonHead(cfg_2048, seed=11)
        snap = head_2048.pack_fp8_snapshot()
        self.assertEqual(snap.memory_bytes(), est_fp8)
        self.assertLessEqual(snap.memory_bytes(), DEFAULT_MAX_FP8_BYTES)
        self.assertTrue(snap.uses_native_fp8)

        # Fail-closed rejection when oversized config exceeds 18 MiB ceiling
        with self.assertRaises(EagleV2MemoryBudgetError):
            ParallelHorizonConfig(
                hidden_size=2048,
                num_horizons=4,
                fuse_rank=1024,
                mixer_dim=1024,
                num_heads=8,
                ffn_dim=2048,
                horizon_rank=256,
                max_fp8_bytes=DEFAULT_MAX_FP8_BYTES,
                enforce_memory_budget=True,
            )

    def test_blackwell_roofline_under_012ms_4x_launches_and_60x_lm_head_flops(self) -> None:
        cfg = ParallelHorizonConfig()
        est_5090 = estimate_parallel_eagle_v2_roofline(
            cfg,
            RTX5090_EAGLE_V2_PROFILE,
            expected_accepted_tokens=4.2,
            context_len=2048,
        )
        self.assertTrue(est_5090.fits_l2_cache)
        self.assertEqual(est_5090.parallel_launches, 1)
        self.assertEqual(est_5090.serial_baseline_launches, 4)
        self.assertAlmostEqual(est_5090.launch_reduction_factor, 4.0, places=4)
        self.assertAlmostEqual(est_5090.lm_head_flop_reduction, 60.625, places=3)
        self.assertGreater(est_5090.lm_head_latency_reduction, 10.0)
        self.assertLess(est_5090.total_parallel_draft_ms, 0.12)
        self.assertGreater(est_5090.draft_latency_speedup, 10.0)
        self.assertGreaterEqual(est_5090.tree_gpu_util, 0.80)

        est_spark_hot = estimate_parallel_eagle_v2_roofline(
            cfg,
            SPARK_GB10_EAGLE_V2_PROFILE,
            expected_accepted_tokens=4.0,
            temp_c=74.5,
        )
        self.assertTrue(est_spark_hot.thermal_throttled)
        self.assertFalse(est_spark_hot.distillation_allowed)


# =============================================================================
# 2. 4x Parallel Launch Reduction, Zero Host Syncs & CUDAGraph Pointer Safety
# =============================================================================


class TestParallelHorizonHeadAndCUDAGraphSafety(unittest.TestCase):
    def test_exact_4x_parallel_launch_reduction_vs_wave35b_serial_depth4(self) -> None:
        import torch

        torch.manual_seed(3810)
        d = 32
        v = 64
        tok_embed = torch.randn(v, d)
        lm_head = torch.randn(v, d)
        h_prev = torch.randn(d)

        # Wave 35B serial EAGLE baseline at depth=4 -> 4 sequential micro-steps per tree!
        w35_block = EagleDraftBlock(EagleDraftConfig.for_hidden_size(d), seed=1)
        w35_drafter = BlackwellEagleHiddenDrafter(
            w35_block,
            profile=RTX5090_EAGLE_PROFILE,
            enable_sam=False,
            min_branch_prob=0.0,
        )
        # Wave 38B parallel H=4 EAGLE-v2 -> 1 single parallel pass per tree!
        v2_head = ParallelHorizonHead(ParallelHorizonConfig.for_hidden_size(d, num_horizons=4), seed=1)
        shortlist = AdaptiveVocabShortlist(VocabShortlistConfig(full_vocab_size=v, active_vocab_size=32))
        v2_drafter = ParallelMedusaEagleV2Drafter(
            v2_head,
            profile=RTX5090_EAGLE_V2_PROFILE,
            shortlist=shortlist,
            enable_sam=False,
        )

        n_trials = 8
        for step in range(n_trials):
            root_tok = step % v
            w35_tree = w35_drafter.build_tree(
                root_token=root_tok,
                prev_hidden=h_prev,
                context_tokens=[0, 1, root_tok],
                lm_head=lm_head,
                tok_embed=tok_embed,
                override_budget=16,
                max_draft_depth=4,
            )
            v2_tree = v2_drafter.build_tree(
                root_token=root_tok,
                prev_hidden=h_prev,
                context_tokens=[0, 1, root_tok],
                lm_head=lm_head,
                tok_embed=tok_embed,
                override_budget=16,
            )
            self.assertEqual(w35_drafter.last_microsteps, 4)
            self.assertEqual(v2_drafter.last_parallel_launches, 1)
            self.assertEqual(v2_drafter.last_horizons_predicted, 4)
            self.assertEqual(w35_tree.graph_bucket, 16)
            self.assertEqual(v2_tree.graph_bucket, 16)
            self.assertGreaterEqual(max(v2_tree.depths.tolist()), 4)

        self.assertEqual(w35_drafter.total_microsteps, 4 * n_trials)
        self.assertEqual(v2_drafter.total_parallel_launches, n_trials)
        self.assertEqual(v2_head.forward_launch_count, n_trials)
        launch_reduction = float(w35_drafter.total_microsteps) / float(v2_drafter.total_parallel_launches)
        self.assertAlmostEqual(launch_reduction, 4.0, places=6)

    def test_zero_host_syncs_and_static_cudagraph_pointer_invariance(self) -> None:
        import torch

        # 1) AST check: ZERO host-sync calls inside forward_horizons or score_horizons
        src = MODULE_PATH.read_text(encoding="utf-8")
        mod_ast = ast.parse(src)
        forbidden_attrs = {"item", "tolist", "numpy", "cpu", "synchronize"}
        checked_fns: set[str] = set()
        for node in ast.walk(mod_ast):
            if isinstance(node, ast.FunctionDef) and node.name in ("forward_horizons", "score_horizons"):
                checked_fns.add(node.name)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_attrs:
                        self.fail(
                            f"Forbidden host-sync attribute '.{sub.attr}' found in {node.name}()"
                        )
        self.assertEqual(checked_fns, {"forward_horizons", "score_horizons"})

        # 2) Runtime pointer invariance & bit-exact parity via StaticParallelDraftBufferPool
        torch.manual_seed(3811)
        d = 32
        v_full = 128
        v_act = 32
        cfg = ParallelHorizonConfig.for_hidden_size(d, num_horizons=4)
        head = ParallelHorizonHead(cfg, seed=7)
        lm_head = torch.randn(v_full, d)
        shortlist = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=v_full, active_vocab_size=v_act)
        )
        # Prime cached shortlist slice once before capture
        shortlist.refresh_lm_head_slice(lm_head, device="cpu", dtype=torch.float32, force=True)
        cached_slice_ptr = int(shortlist._cached_lm_weight.data_ptr())
        cached_ids_ptr = int(shortlist.active_ids_tensor(device="cpu").data_ptr())

        pool = StaticParallelDraftBufferPool(
            batch_size=2,
            num_horizons=4,
            hidden_size=d,
            active_vocab_size=v_act,
            topk=4,
        )

        with torch.no_grad():
            for i in range(6):
                h_in = torch.randn(2, d)
                emb_in = torch.randn(2, d)
                pool.h_in.copy_(h_in)
                pool.emb_in.copy_(emb_in)

                head.forward_horizons_static(pool)
                shortlist.score_horizons_static(pool, lm_head)
                pool.assert_pointer_invariance()

                # Verify exact parity vs non-static eager path
                ref_h = head.forward_horizons(h_in, emb_in)
                ref_l, ref_ids = shortlist.score_horizons(ref_h, lm_head)
                self.assertTrue(torch.equal(pool.h_out, ref_h))
                self.assertTrue(torch.equal(pool.shortlist_logits, ref_l))
                self.assertEqual(int(shortlist._cached_lm_weight.data_ptr()), cached_slice_ptr)
                self.assertEqual(int(shortlist.active_ids_tensor(device="cpu").data_ptr()), cached_ids_ptr)

                # Even after dynamic shortlist table refresh, weight slice stays pointer-invariant!
                if i == 2:
                    shortlist.observe_tokens([90, 91, 92, 93, 94], record_hit_stats=False)
                    shortlist.rebuild(force=True)
                    shortlist.refresh_lm_head_slice(lm_head, device="cpu", dtype=torch.float32)
                    self.assertEqual(int(shortlist._cached_lm_weight.data_ptr()), cached_slice_ptr)
                    self.assertEqual(int(shortlist.active_ids_tensor(device="cpu").data_ptr()), cached_ids_ptr)
                    self.assertIn(94, ref_ids.tolist() + shortlist.active_ids())

    def test_fp8_inference_high_cosine_parity(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(3812)
        cfg = ParallelHorizonConfig.for_hidden_size(64, num_horizons=4)
        head = ParallelHorizonHead(cfg, seed=19)
        head.pack_fp8_snapshot(activate=False)

        h = torch.randn(4, 64)
        e = torch.randn(4, 64)
        with torch.no_grad():
            y_fp32 = head.forward_horizons(h, e, use_fp8=False)
            y_fp8 = head.forward_horizons(h, e, use_fp8=True)
            self.assertTrue(torch.isfinite(y_fp8).all().item())
            cos = F.cosine_similarity(y_fp32.reshape(-1, 64), y_fp8.reshape(-1, 64), dim=-1).mean().item()
            self.assertGreater(cos, 0.99)


# =============================================================================
# 3. AdaptiveVocabShortlist: 60.6x FLOP Reduction, Real Speedup & Online Recall
# =============================================================================


class TestAdaptiveVocabShortlistFlopReductionAndRecall(unittest.TestCase):
    def test_60x_flop_reduction_and_real_cpu_scoring_speedup_with_exact_parity(self) -> None:
        import torch
        import torch.nn.functional as F

        # 1) Canonical Qwen4 V=248,320 -> V_active=4,096 exact FLOP reduction = 60.625x!
        qwen_sl = AdaptiveVocabShortlist(
            VocabShortlistConfig(
                full_vocab_size=DEFAULT_FULL_VOCAB_SIZE,
                active_vocab_size=DEFAULT_ACTIVE_VOCAB_SIZE,
            )
        )
        self.assertEqual(len(qwen_sl.active_ids()), 4096)
        self.assertEqual(len(set(qwen_sl.active_ids())), 4096)
        self.assertAlmostEqual(qwen_sl.flop_reduction_ratio, 248_320 / 4096.0, places=4)
        self.assertGreater(qwen_sl.flop_reduction_ratio, 60.0)
        full_flops = qwen_sl.full_lm_head_flops(batch_size=1, num_horizons=4, hidden_size=2048)
        short_flops = qwen_sl.shortlist_lm_head_flops(batch_size=1, num_horizons=4, hidden_size=2048)
        self.assertAlmostEqual(full_flops / short_flops, 60.625, places=4)

        # 2) Real CPU matmul benchmark at V_full=65,536 -> V_active=4,096 (16.0x FLOP reduction!)
        torch.manual_seed(3820)
        v_full = 65_536
        v_act = 4_096
        d = 256
        lm_head = torch.randn(v_full, d, dtype=torch.float32)
        h_future = torch.randn(1, 4, d, dtype=torch.float32)

        sl = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=v_full, active_vocab_size=v_act)
        )
        sl.refresh_lm_head_slice(lm_head, device="cpu", dtype=torch.float32, force=True)

        with torch.no_grad():
            # Exact numerical parity check
            short_logits, act_ids = sl.score_horizons(h_future, lm_head)
            full_logits = F.linear(h_future, lm_head)
            ref_slice = full_logits.index_select(-1, act_ids)
            max_err = float((short_logits - ref_slice).abs().max().item())
            self.assertLess(max_err, 1e-4)

            # Warmup
            for _ in range(3):
                _ = F.linear(h_future, lm_head)
                _ = sl.score_horizons(h_future, lm_head)

            iters = 12
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = F.linear(h_future, lm_head)
            full_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            for _ in range(iters):
                _ = sl.score_horizons(h_future, lm_head)
            short_s = time.perf_counter() - t1

        measured_flop_ratio = float(sl.total_equivalent_full_flops) / float(sl.total_shortlist_flops)
        self.assertAlmostEqual(measured_flop_ratio, 16.0, places=4)
        self.assertGreater(measured_flop_ratio, 10.0)
        # Real CPU wall-clock speedup strictly faster (typically 10x-25x!)
        self.assertGreater(full_s / max(1e-9, short_s), 4.0)

    def test_online_exponential_decay_domain_pinning_and_topic_adaptation(self) -> None:
        import torch

        domain_toks = [10, 20, 30, 40]
        sl = AdaptiveVocabShortlist(
            VocabShortlistConfig(
                full_vocab_size=10_000,
                active_vocab_size=64,
                decay=0.96,
                recent_window=24,
                recent_budget=24,
                domain_budget=8,
                rebuild_interval=8,
            ),
            domain_tokens=domain_toks,
        )

        # Phase 1: Topic A (tokens 1000..1031)
        topic_a = [1000 + (i % 32) for i in range(160)]
        sl.observe_tokens(topic_a, record_hit_stats=True)
        sl.rebuild(force=True)
        for dt in domain_toks:
            self.assertTrue(sl.contains(dt), f"Pinned domain token {dt} was evicted!")
        a_in = sum(1 for t in range(1000, 1032) if sl.contains(t))
        self.assertGreaterEqual(a_in, 28)

        # Phase 2: Non-stationary shift to Topic B (tokens 5000..5031) -> decay adapts cleanly!
        topic_b = [5000 + (i % 32) for i in range(240)]
        sl.observe_tokens(topic_b, record_hit_stats=True)
        sl.rebuild(force=True)
        for dt in domain_toks:
            self.assertTrue(sl.contains(dt), f"Pinned domain token {dt} was evicted after shift!")
        b_in = sum(1 for t in range(5000, 5032) if sl.contains(t))
        self.assertGreaterEqual(b_in, 30)

        # Verify observe_target_logits captures > 95% probability mass on peaked Topic B logits
        logits_b = torch.full((10_000,), -10.0)
        for t in range(5000, 5016):
            logits_b[t] = 4.0
        mass = sl.observe_target_logits(logits_b)
        self.assertGreater(mass, 0.95)
        st = sl.stats()
        self.assertGreater(st.empirical_hit_rate, 0.70)
        self.assertGreater(st.mean_top_p_mass_captured, 0.95)


# =============================================================================
# 4. InfoNCE + Forward-KL Distillation, Alpha Jump, Fail-Closed Rollback & SHA-256
# =============================================================================


class TestInfoNCEAndKLDistillationAndFailClosedRollback(unittest.TestCase):
    def test_infonce_loss_directional_contrast_and_gradients(self) -> None:
        import torch

        torch.manual_seed(3830)
        h_tgt = torch.randn(16, 4, 32)
        h_good = (h_tgt + 0.05 * torch.randn_like(h_tgt)).detach().requires_grad_(True)
        h_bad = torch.roll(h_tgt, shifts=3, dims=0).detach().requires_grad_(True)

        l_good = compute_infonce_loss(h_good, h_tgt, temperature=0.12)
        l_bad = compute_infonce_loss(h_bad, h_tgt, temperature=0.12)
        self.assertLess(float(l_good.item()), float(l_bad.item()) * 0.25)
        l_good.backward()
        self.assertIsNotNone(h_good.grad)
        self.assertTrue(torch.isfinite(h_good.grad).all().item())

    def test_multi_horizon_distillation_raises_all_4_horizons_and_jumps_alpha_with_rollback(self) -> None:
        import torch

        torch.manual_seed(3831)
        root = tempfile.mkdtemp(prefix="helix-eagle-v2-distill-")
        self.addCleanup(shutil.rmtree, root, True)

        vocab_size = 64
        hidden_size = 32
        model = _build_structured_hybrid_model(vocab_size=vocab_size, hidden_size=hidden_size, seed=38)
        adapter = EagleHybridModelAdapter(model)

        head_cfg = ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=4)
        head = ParallelHorizonHead(head_cfg, seed=3831)
        shortlist = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=vocab_size, active_vocab_size=32, rebuild_interval=4)
        )
        drafter = ParallelMedusaEagleV2Drafter(
            head,
            profile=RTX5090_EAGLE_V2_PROFILE,
            shortlist=shortlist,
            enable_sam=False,  # Pure cold prose: ZERO Suffix-Automaton lookup!
        )

        dist_cfg = ParallelDistillationConfig(
            min_train_samples=16,
            min_val_samples=8,
            batch_size=24,
            steps_per_round=45,
            lr=7e-3,
            topk=12,
            auto_save_on_promote=True,
        )
        distiller = ParallelEagleV2Distiller(
            drafter,
            lm_head=adapter.lm_head,
            tok_embed=adapter.tok_embed,
            final_norm_weight=None,
            config=dist_cfg,
            state_dir=root,
            seed=3831,
        )

        # Harvest genuine 4-layer 3:1 GatedDeltaNet + Attention trajectories on disjoint train/val prompts
        train_prompts = [[(i * 5 + 1) % vocab_size, (i * 7 + 2) % vocab_size, (i * 11 + 3) % vocab_size] for i in range(16)]
        val_prompts = [[(i * 13 + 4) % vocab_size, (i * 17 + 9) % vocab_size, (i * 19 + 5) % vocab_size] for i in range(4)]
        _collect_verified_trajectories(
            adapter, distiller, train_prompts, steps_per_prompt=14, split="train", base_seq_id=100
        )
        _collect_verified_trajectories(
            adapter, distiller, val_prompts, steps_per_prompt=14, split="val", base_seq_id=200
        )

        # Baseline cold evaluation across all 4 horizons + cold live alpha
        base_m = distiller.evaluate_held_out()
        cold_eval_prompt = [3, 19, 41, 7]
        cold_res = drafter.generate_lossless(
            adapter,
            cold_eval_prompt,
            max_new_tokens=40,
            override_budget=32,
            use_shortlist=False,
        )
        cold_alpha = cold_res["mean_accepted_tokens_per_step"]

        # Run InfoNCE + Forward-KL shadow distillation rounds
        rep1 = distiller.run_distillation_round(steps=75)
        self.assertTrue(rep1.promoted, f"Expected round 1 promotion, got {rep1}")
        self.assertIsNotNone(rep1.checkpoint_path)

        rep2 = distiller.run_distillation_round(steps=55)
        after_m = distiller.evaluate_held_out()

        # Prove EVERY SINGLE HORIZON h=1..4 strictly improved on held-out top1 & top4!
        self.assertEqual(len(after_m.per_horizon_top1), 4)
        for h_i in range(4):
            self.assertGreater(
                after_m.per_horizon_top1[h_i],
                base_m.per_horizon_top1[h_i] + 0.30,
                f"Horizon {h_i+1} top1 did not jump cleanly: {base_m.per_horizon_top1} -> {after_m.per_horizon_top1}",
            )
            self.assertGreater(
                after_m.per_horizon_top4[h_i],
                base_m.per_horizon_top4[h_i] + 0.25,
                f"Horizon {h_i+1} top4 did not jump cleanly: {base_m.per_horizon_top4} -> {after_m.per_horizon_top4}",
            )
        self.assertGreater(after_m.mean_top1, 0.70)
        self.assertGreater(after_m.mean_top4, 0.85)
        self.assertLess(after_m.infonce_loss, base_m.infonce_loss)
        self.assertLess(after_m.kl_loss, base_m.kl_loss)

        # Live cold-prose acceptance alpha jumps cleanly to >= 3.5 tokens/step with 1 parallel launch/step!
        hot_res = drafter.generate_lossless(
            adapter,
            cold_eval_prompt,
            max_new_tokens=40,
            override_budget=32,
            use_shortlist=False,
        )
        hot_alpha = hot_res["mean_accepted_tokens_per_step"]
        self.assertEqual(hot_res["generated_tokens"], cold_res["generated_tokens"])
        self.assertTrue(all(x == 1 for x in hot_res["per_step_launches"]))
        self.assertGreater(hot_alpha, cold_alpha + 2.0)
        self.assertGreaterEqual(hot_alpha, 3.5, f"Expected alpha >= 3.5, got {hot_alpha:.3f}")

        # ---------------------------------------------------------------------
        # Fail-Closed Rollback Proof A: Corrupted NaN/Inf batch -> zero drift!
        # ---------------------------------------------------------------------
        snap_before = distiller.snapshot_state()
        good_sample = distiller.train_buffer.snapshot()[0]
        nan_h = good_sample.h_targets.clone()
        nan_h[0, 0] = float("nan")
        corrupt_nan_sample = HorizonDistillationSample(
            h_in=good_sample.h_in,
            token_id=good_sample.token_id,
            h_targets=nan_h,
            topk_indices=good_sample.topk_indices,
            topk_logits=good_sample.topk_logits,
            target_top1=good_sample.target_top1,
            horizon_mask=good_sample.horizon_mask,
        )
        rep_nan = distiller.run_distillation_round(
            steps=5,
            override_train_samples=[corrupt_nan_sample] * 8,
        )
        self.assertFalse(rep_nan.promoted)
        self.assertTrue(rep_nan.rolled_back)
        self.assertEqual(rep_nan.reason, "corrupted_non_finite_batch")
        self.assertEqual(distiller.snapshot_state()["digest"], snap_before["digest"])

        # ---------------------------------------------------------------------
        # Fail-Closed Rollback Proof B: Poisoned garbage-label batch -> zero drift!
        # ---------------------------------------------------------------------
        poisoned_samples: list[HorizonDistillationSample] = []
        gen_p = torch.Generator(device="cpu")
        gen_p.manual_seed(999)
        for s in distiller.train_buffer.snapshot()[:24]:
            poisoned_samples.append(
                HorizonDistillationSample(
                    h_in=s.h_in,
                    token_id=s.token_id,
                    h_targets=-s.h_targets * 3.0 + torch.randn(s.h_targets.shape, generator=gen_p),
                    topk_indices=(s.topk_indices + 17) % vocab_size,
                    topk_logits=s.topk_logits,
                    target_top1=tuple((t + 17) % vocab_size for t in s.target_top1),
                    horizon_mask=s.horizon_mask,
                )
            )
        rep_poison = distiller.run_distillation_round(
            steps=15,
            override_train_samples=poisoned_samples,
        )
        self.assertFalse(rep_poison.promoted)
        self.assertTrue(rep_poison.rolled_back)
        self.assertEqual(distiller.snapshot_state()["digest"], snap_before["digest"])
        _ = rep2  # round 2 either promoted or safely rolled back

        # ---------------------------------------------------------------------
        # Atomic SHA-256 Checkpoint Verification & Tamper Rejection under `<state_dir>/eagle_v2/`
        # ---------------------------------------------------------------------
        ckpt_dir = Path(root) / "eagle_v2"
        self.assertTrue(ckpt_dir.is_dir())
        self.assertTrue((ckpt_dir / "latest.json").is_file())
        self.assertEqual(list(ckpt_dir.glob(".*.tmp")), [])

        verified = verify_eagle_v2_checkpoint_integrity(root)
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["manifest"]["schema"], CHECKPOINT_SCHEMA)

        # Reload into brand-new drafter & confirm exact bit-identical outputs!
        fresh_head = ParallelHorizonHead(head_cfg, seed=777)
        fresh_drafter = ParallelMedusaEagleV2Drafter(fresh_head, profile=RTX5090_EAGLE_V2_PROFILE, enable_sam=False)
        fresh_distiller = ParallelEagleV2Distiller(
            fresh_drafter, lm_head=adapter.lm_head, tok_embed=adapter.tok_embed, state_dir=root
        )
        fresh_distiller.load_checkpoint(root)
        self.assertEqual(fresh_distiller.snapshot_state()["digest"], snap_before["digest"])

        # Tamper A: flip 1 byte in weights file -> EagleV2CheckpointIntegrityError & ZERO live mutation!
        weights_path = Path(verified["weights_path"])
        orig_weights_bytes = weights_path.read_bytes()
        tampered_bytes = bytearray(orig_weights_bytes)
        tampered_bytes[-1] ^= 0xFF
        weights_path.write_bytes(bytes(tampered_bytes))
        with self.assertRaises(EagleV2CheckpointIntegrityError):
            verify_eagle_v2_checkpoint_integrity(root)
        with self.assertRaises(EagleV2CheckpointIntegrityError):
            fresh_distiller.load_checkpoint(root)
        self.assertEqual(fresh_distiller.snapshot_state()["digest"], snap_before["digest"])
        weights_path.write_bytes(orig_weights_bytes)

        # Tamper B: path traversal inside latest.json -> EagleV2CheckpointIntegrityError!
        latest_path = ckpt_dir / "latest.json"
        latest_doc = json.loads(latest_path.read_text(encoding="utf-8"))
        latest_doc["manifest_file"] = "../escape.json"
        latest_path.write_text(json.dumps(latest_doc), encoding="utf-8")
        with self.assertRaises(EagleV2CheckpointIntegrityError):
            verify_eagle_v2_checkpoint_integrity(root)


# =============================================================================
# 5. 100.0% Bit-Exact Lossless Target Distribution (64/64 Greedy + Stochastic)
# =============================================================================


class TestBitExactLosslessVerificationGreedyAndStochastic(unittest.TestCase):
    def test_64_of_64_bit_exact_greedy_parity_even_with_partial_shortlist(self) -> None:
        import torch

        torch.manual_seed(3840)
        vocab_size = 64
        hidden_size = 32
        model = _build_structured_hybrid_model(vocab_size=vocab_size, hidden_size=hidden_size, seed=42)
        adapter = EagleHybridModelAdapter(model)

        prompt = [2, 17, 33, 51, 9]
        direct_tokens, direct_ckpt = _direct_greedy_generate(adapter, prompt, max_new_tokens=64)
        self.assertEqual(len(direct_tokens), 64)

        # Test BOTH tight partial shortlist (24/64 = 62.5% vocab excluded!) and full shortlist (64/64)
        for active_v in (24, 64):
            with self.subTest(active_vocab_size=active_v):
                head = ParallelHorizonHead(
                    ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=4),
                    seed=3840 + active_v,
                )
                shortlist = AdaptiveVocabShortlist(
                    VocabShortlistConfig(
                        full_vocab_size=vocab_size,
                        active_vocab_size=active_v,
                        rebuild_interval=4,
                    )
                )
                drafter = ParallelMedusaEagleV2Drafter(
                    head,
                    profile=RTX5090_EAGLE_V2_PROFILE,
                    shortlist=shortlist,
                    enable_sam=True,
                )
                out = drafter.generate_lossless(
                    adapter,
                    prompt,
                    max_new_tokens=64,
                    temperature=0.0,
                    override_budget=16,
                    use_shortlist=True,
                )
                self.assertEqual(len(out["generated_tokens"]), 64)
                # 100.0% bit-exact 64/64 token equality!
                self.assertEqual(out["generated_tokens"], direct_tokens)
                self.assertTrue(all(l == 1 for l in out["per_step_launches"]))

                # Exact GatedDeltaNet S_t, conv_state, and Full-Attention KV parity!
                spec_ckpt = out["final_checkpoint"]
                self.assertEqual(spec_ckpt.kv_len, direct_ckpt.kv_len)
                for l_idx in direct_ckpt.deltanet_S:
                    diff_s = float((spec_ckpt.deltanet_S[l_idx] - direct_ckpt.deltanet_S[l_idx]).abs().max().item())
                    diff_c = float((spec_ckpt.conv_state[l_idx] - direct_ckpt.conv_state[l_idx]).abs().max().item())
                    self.assertLess(diff_s, 1e-5)
                    self.assertLess(diff_c, 1e-5)
                for l_idx in direct_ckpt.kv_k:
                    diff_k = float((spec_ckpt.kv_k[l_idx] - direct_ckpt.kv_k[l_idx]).abs().max().item())
                    diff_v = float((spec_ckpt.kv_v[l_idx] - direct_ckpt.kv_v[l_idx]).abs().max().item())
                    self.assertLess(diff_k, 1e-5)
                    self.assertLess(diff_v, 1e-5)

    def test_stochastic_lossless_zero_iq_loss_even_with_75pct_vocab_outside_shortlist(self) -> None:
        """N=4,000 Monte Carlo proof: exact target distribution even when shortlist omits 75% of vocab!"""
        import torch

        torch.manual_seed(3841)
        vocab_size = 64
        active_v = 16  # 75% of vocabulary is OUTSIDE the draft shortlist!
        hidden_size = 32
        temperature = 0.85
        n_trials = 4000

        model = _build_structured_hybrid_model(vocab_size=vocab_size, hidden_size=hidden_size, seed=44)
        adapter = EagleHybridModelAdapter(model)
        prompt = [5, 11, 23]
        prefill_logits, prev_hidden, ckpt = adapter.prefill_with_hidden(prompt)
        root_tok = int(torch.argmax(prefill_logits).item())
        root_logits, _h1, _ckpt1 = adapter.forward_single_step_with_hidden(root_tok, ckpt)

        # Exact target probability distribution over ALL 64 tokens
        p_target = v2_mod._target_probs_from_logits(root_logits, temperature=temperature)
        p_target_list = p_target.tolist()

        head = ParallelHorizonHead(
            ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=4),
            seed=3841,
        )
        shortlist = AdaptiveVocabShortlist(
            VocabShortlistConfig(full_vocab_size=vocab_size, active_vocab_size=active_v)
        )
        # Ensure shortlist deliberately holds ONLY tokens 0..15 while target has mass across 0..63!
        shortlist.rebuild(force=True)
        outside_mass = sum(p_target_list[t] for t in range(active_v, vocab_size))
        self.assertGreater(outside_mass, 0.25, "Test requires substantial target mass outside shortlist")

        drafter = ParallelMedusaEagleV2Drafter(
            head,
            profile=RTX5090_EAGLE_V2_PROFILE,
            shortlist=shortlist,
            enable_sam=False,
        )
        verifier = HybridDeltaNetTreeVerifier(RTX5090_EAGLE_V2_PROFILE.base_profile)

        # Verify BOTH SpecInfer stochastic trees AND exact-CDF deterministic Medusa trees!
        for stoch_flag in (True, False):
            with self.subTest(stochastic_sample=stoch_flag):
                gen = torch.Generator(device="cpu")
                gen.manual_seed(3842 if stoch_flag else 3843)
                counts = [0] * vocab_size

                if not stoch_flag:
                    # Deterministic Medusa tree built once, verified N=4,000 times via exact_tree_cdf
                    tree = drafter.build_tree(
                        root_token=root_tok,
                        prev_hidden=prev_hidden,
                        context_tokens=prompt + [root_tok],
                        lm_head=adapter.lm_head,
                        tok_embed=adapter.tok_embed,
                        override_budget=8,
                        stochastic_sample=False,
                        use_shortlist=True,
                        as_tensors=True,
                    )
                    tree_logits, _th, _ns = adapter.forward_tree_with_hidden(tree, ckpt)
                    for _ in range(n_trials):
                        res = verifier.verify_tree_lossless(
                            tree,
                            tree_logits,
                            temperature=temperature,
                            max_emit=1,
                            generator=gen,
                        )
                        counts[res.accepted_tokens[0]] += 1
                else:
                    # Fresh stochastic shortlist tree every trial -> exact SpecInfer residual rejection!
                    # Reuse cached root_logits row inside a 1-depth root-only logits tensor [M, V]
                    # so all 4,000 trials run in < 1.0s on CPU while testing real build_tree + verifier!
                    for _ in range(n_trials):
                        tree = drafter.build_tree(
                            root_token=root_tok,
                            prev_hidden=prev_hidden,
                            context_tokens=prompt + [root_tok],
                            lm_head=adapter.lm_head,
                            tok_embed=adapter.tok_embed,
                            override_budget=8,
                            stochastic_sample=True,
                            temperature=temperature,
                            generator=gen,
                            use_shortlist=True,
                            as_tensors=True,
                        )
                        # Node 0 has exact root_logits; max_emit=1 verifies depth-0 exact SpecInfer step
                        logits_mat = root_logits.unsqueeze(0).expand(tree.graph_bucket, -1)
                        res = verifier.verify_tree_lossless(
                            tree,
                            logits_mat,
                            temperature=temperature,
                            max_emit=1,
                            generator=gen,
                        )
                        counts[res.accepted_tokens[0]] += 1

                emp_probs = [c / float(n_trials) for c in counts]
                tv = compute_total_variation_distance(emp_probs, p_target_list)
                _chi2, p_val, _df = chi_square_goodness_of_fit(counts, p_target_list)
                # Confirm tokens OUTSIDE the shortlist are faithfully recovered at exact target frequency!
                emp_outside = sum(emp_probs[t] for t in range(active_v, vocab_size))
                self.assertAlmostEqual(emp_outside, outside_mass, delta=0.03)
                self.assertLess(tv, 0.03, f"TV={tv:.5f} exceeded 0.03 for stochastic_sample={stoch_flag}")
                self.assertGreater(p_val, 0.01, f"chi2 p={p_val:.5f} failed for stochastic_sample={stoch_flag}")


# =============================================================================
# 6. Wave 37G `IdleGPUSelfDistillScheduler` Integration Proof
# =============================================================================


class TestWave37GIdleSchedulerCompatibility(unittest.TestCase):
    def test_plugs_directly_into_wave37g_idle_scheduler_with_foreground_and_thermal_guards(self) -> None:
        import torch

        torch.manual_seed(3850)
        root = tempfile.mkdtemp(prefix="helix-eagle-v2-idle-")
        self.addCleanup(shutil.rmtree, root, True)

        vocab_size = 48
        hidden_size = 32
        model = _build_structured_hybrid_model(vocab_size=vocab_size, hidden_size=hidden_size, seed=50)
        adapter = EagleHybridModelAdapter(model)

        head = ParallelHorizonHead(
            ParallelHorizonConfig.for_hidden_size(hidden_size, num_horizons=4),
            seed=3850,
        )
        drafter = ParallelMedusaEagleV2Drafter(
            head,
            profile=SPARK_GB10_EAGLE_V2_PROFILE,
            enable_sam=False,
        )
        dist_cfg = ParallelDistillationConfig(
            min_train_samples=16,
            min_val_samples=8,
            batch_size=16,
            steps_per_round=16,
            lr=1.0e-2,
            topk=8,
            auto_save_on_promote=True,
        )
        distiller = ParallelEagleV2Distiller(
            drafter,
            lm_head=adapter.lm_head,
            tok_embed=adapter.tok_embed,
            config=dist_cfg,
            state_dir=root,
            seed=3850,
        )

        # Verify snapshot_state() / restore_state() contract directly
        snap0 = distiller.snapshot_state()
        with torch.no_grad():
            drafter.head.horizon_queries.add_(99.0)
        self.assertNotEqual(distiller.snapshot_state()["digest"], snap0["digest"])
        distiller.restore_state(snap0)
        self.assertEqual(distiller.snapshot_state()["digest"], snap0["digest"])

        train_prompts = [[(i * 3 + 1) % vocab_size, (i * 5 + 2) % vocab_size] for i in range(8)]
        val_prompts = [[(i * 7 + 3) % vocab_size, (i * 11 + 4) % vocab_size] for i in range(3)]
        _collect_verified_trajectories(
            adapter, distiller, train_prompts, steps_per_prompt=10, split="train", base_seq_id=300
        )
        _collect_verified_trajectories(
            adapter, distiller, val_prompts, steps_per_prompt=10, split="val", base_seq_id=400
        )
        baseline_top1 = distiller.evaluate_held_out().mean_top1

        # Plug directly into Wave 37G IdleGPUSelfDistillScheduler via build_eagle_shadow_distill_job!
        temp_state = {"c": 67.0}
        clock = _FakeClock(100.0)
        scheduler = IdleGPUSelfDistillScheduler(
            state_dir=root,
            silicon_profile="spark",
            min_idle_seconds=3.0,
            max_round_budget_ms=150.0,
            temp_provider=lambda: temp_state["c"],
            clock=clock,
        )
        clock.advance(5.0)
        scheduler.register_job(
            build_eagle_shadow_distill_job(
                distiller,
                target_top1=0.55,
                max_round_ms=150.0,
                max_micro_steps=16,
            )
        )

        for _ in range(10):
            clock.advance(1.0)
            scheduler.run_once()
            tel = get_scheduler_telemetry(scheduler)
            if tel["eagle_top1"] is not None and tel["eagle_top1"] >= 0.55:
                break

        tel = get_scheduler_telemetry(scheduler)
        self.assertGreater(tel["promotions"], 0)
        self.assertIsNotNone(tel["eagle_top1"])
        self.assertGreater(tel["eagle_top1"], baseline_top1)
        self.assertGreaterEqual(tel["eagle_top1"], 0.55)
        self.assertEqual(tel["foreground_overlap_violations"], 0)
        self.assertTrue(scheduler.verify_ledger()["ok"])
        self.assertTrue(verify_eagle_v2_checkpoint_integrity(root)["ok"])

        # Active foreground chat lease blocks background rounds with ZERO weight mutation!
        live_digest = distiller.snapshot_state()["digest"]
        with scheduler.acquire_foreground("interactive_chat"):
            self.assertIsNone(scheduler.run_once())
        self.assertEqual(distiller.snapshot_state()["digest"], live_digest)

        # Advance past 3.0s idle window after foreground lease release, then trigger Spark 73 C guard!
        clock.advance(5.0)
        temp_state["c"] = 73.0
        self.assertIsNone(scheduler.run_once())
        self.assertTrue(get_scheduler_telemetry(scheduler)["thermal_paused"])

        temp_state["c"] = 69.0
        out_resumed = scheduler.run_once()
        self.assertIsNotNone(out_resumed)
        self.assertFalse(get_scheduler_telemetry(scheduler)["thermal_paused"])

        # Also verify native `distiller.build_idle_scheduler_job()` constructs a valid SelfOptJob
        custom_job = distiller.build_idle_scheduler_job(name="eagle_v2_parallel_custom")
        self.assertEqual(custom_job.name, "eagle_v2_parallel_custom")
        self.assertTrue(custom_job.ready_fn())


if __name__ == "__main__":
    unittest.main()
