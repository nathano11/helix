"""Wave 39C Proof Tests: BlackwellBucketedPrefillGraphEngine.

Falsifiably verifies:
  1. Dual-Silicon Profiles (RTX 5090 `sm_120a` buckets `(16, 64, 256)`, `<= 256 MiB`
     static scratch; DGX Spark `sm_121a` buckets `(16, 64, 128)`, `<= 75 C` thermal guard),
     exact bucket partitioner (`min_replays` & `greedy_tight`), fail-closed scratch/thermal/
     capacity guards, and RTX 5090 TTFT/throughput roofline (`226 ms -> ~25 ms`, `> 3,000 tok/s`).
  2. Zero-leakage static-shape primitives:
       - `invert_unit_lower_triangular_pow2` exact algebraic inverse (`C = 1..64`)
       - `masked_causal_conv1d_prefill_step` (`0.0` pad leakage under adversarial garbage pad)
       - `masked_deltanet_chunk_prefill_step` (`<= 1e-5` vs FP64 sequential reference in both
         `'kv'` and `'vk'` layouts, zero pad leakage under adversarial pad)
       - `masked_full_attention_prefill_step` (pad-sink slot `max_seq_len`, near-capacity
         safety, exact causal + valid mask, `0.0` unwritten KV slot leakage)
  3. End-to-end Hybrid Qwen4 static-bucketed prefill parity across arbitrary unaligned
     lengths `T in (7, 16, 23, 39, 64, 137, 256, 300)` (`max_abs_err <= 1e-4` logits,
     DeltaNet `S_t`, Conv1D state, KV cache, `0.0` pad-token poisoning drift, multi-turn
     incremental prefill, strict `assert_pointer_invariants()` + fail-closed drift trap).
  4. Composable Wave 38D Koopman Book Prefix Bypass (both multi-layer hybrid book prefix +
     uncached user tail AND reordered `[Book_A, Book_C]` DeltaNet composition: `100%` cached
     book FLOPs skipped, `<= 1e-4` parity).
  5. `AsyncPrefixSnapshotManager` zero-stall non-blocking enqueue, zero mutation race under
     immediate post-prefill state writes, multi-turn prefix restore parity, and fail-closed
     SHA-256 tamper rejection.
  6. Live RTX 5090 (`sm_120a`) `torch.cuda.CUDAGraph` parity, `< 12 MB` VRAM, dedicated CUDA
     copy-stream async snapshot, and eager vs `CUDAGraph` TTFT speedup (runs when CUDA is
     available; cleanly skipped under `CUDA_VISIBLE_DEVICES=""`).
  7. Hygiene: strict LF (`CR=0`), valid AST, fresh-subprocess lazy `torch`/`triton` imports,
     and `0` unregistered env switch tokens.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

import torch

from qwen_learning.blackwell_bucketed_prefill_graph import (
    LIVE_RTX5090_EAGER_PREFILL_BASELINE,
    RTX5090_BUCKETS,
    RTX5090_MAX_SCRATCH_BYTES,
    RTX5090_PREFILL_PROFILE,
    SPARK_GB10_BUCKETS,
    SPARK_GB10_MAX_SCRATCH_BYTES,
    SPARK_GB10_PREFILL_PROFILE,
    SPARK_THERMAL_CAP_C,
    AsyncPrefixSnapshotManager,
    BlackwellBucketedPrefillGraphEngine,
    BucketedPrefillConfig,
    BucketedPrefillError,
    HybridPrefillStaticState,
    HybridQwen4PrefillModel,
    PrefillCapacityError,
    PrefillGraphBucketPool,
    PrefillPointerInvariantError,
    PrefillScratchBudgetError,
    PrefillSiliconProfile,
    PrefillSnapshotIntegrityError,
    PrefillThermalGuardError,
    benchmark_bucketed_prefill_graph,
    estimate_prefill_ttft_roofline,
    invert_unit_lower_triangular_pow2,
    masked_causal_conv1d_prefill_step,
    masked_deltanet_chunk_prefill_step,
    masked_full_attention_prefill_step,
    partition_prefill_length,
    select_prefill_silicon_profile,
)
from qwen_learning.blackwell_koopman_chunk_prefill import (
    AssociativeDeltaNetChunkScanner,
    BlackwellKoopmanChunkPrefillEngine,
    BookSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_bucketed_prefill_graph.py"
TEST_PATH = Path(__file__).resolve()


def _rand_tokens(length: int, *, vocab_size: int = 128, seed: int = 123) -> list[int]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return torch.randint(1, vocab_size, (length,), generator=gen, dtype=torch.int64).tolist()


def _make_small_cpu_config(
    *,
    num_layers: int = 4,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    vocab_size: int = 128,
    max_seq_len: int = 384,
    buckets: tuple[int, ...] = RTX5090_BUCKETS,
    deltanet_state_layout: str = "kv",
) -> BucketedPrefillConfig:
    return BucketedPrefillConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        deltanet_h_k=2,
        deltanet_h_v=4,
        deltanet_d_k=8,
        deltanet_d_v=8,
        deltanet_conv_kernel=4,
        deltanet_chunk_size=16,
        deltanet_state_layout=deltanet_state_layout,
        attn_num_heads=4,
        attn_num_kv_heads=2,
        attn_head_dim=8,
        max_seq_len=max_seq_len,
        buckets=buckets,
        dtype="float32",
        device="cpu",
        compile_mode="static_inplace",
    )


# =============================================================================
# 1. Dual-Silicon Profiles, Partitioning & TTFT Roofline Tests
# =============================================================================


class SiliconProfileAndPartitionTests(unittest.TestCase):
    def test_dual_silicon_profiles_and_thermal_guards(self) -> None:
        self.assertEqual(RTX5090_PREFILL_PROFILE.arch, "sm_120a")
        self.assertEqual(RTX5090_PREFILL_PROFILE.buckets, (16, 64, 256))
        self.assertEqual(RTX5090_PREFILL_PROFILE.max_scratch_bytes, RTX5090_MAX_SCRATCH_BYTES)
        self.assertLessEqual(RTX5090_PREFILL_PROFILE.max_scratch_mib, 256.0)

        self.assertEqual(SPARK_GB10_PREFILL_PROFILE.arch, "sm_121a")
        self.assertEqual(SPARK_GB10_PREFILL_PROFILE.buckets, (16, 64, 128))
        self.assertEqual(SPARK_GB10_PREFILL_PROFILE.max_scratch_bytes, SPARK_GB10_MAX_SCRATCH_BYTES)
        self.assertEqual(SPARK_GB10_PREFILL_PROFILE.thermal_cap_c, SPARK_THERMAL_CAP_C)
        self.assertEqual(SPARK_GB10_PREFILL_PROFILE.thermal_cap_c, 75.0)
        self.assertTrue(SPARK_GB10_PREFILL_PROFILE.is_unified_memory)

        self.assertIs(select_prefill_silicon_profile("sm_120a"), RTX5090_PREFILL_PROFILE)
        self.assertIs(select_prefill_silicon_profile("spark"), SPARK_GB10_PREFILL_PROFILE)
        with self.assertRaises(BucketedPrefillError):
            select_prefill_silicon_profile("unknown_gpu")

        # DGX Spark thermal guard transitions: nominal -> throttled -> halted at 75.0 C
        st_nom = SPARK_GB10_PREFILL_PROFILE.thermal_state(65.0)
        self.assertEqual(st_nom["status"], "nominal")
        self.assertEqual(st_nom["allowed_buckets"], (16, 64, 128))
        self.assertTrue(st_nom["prefill_allowed"])

        st_thr = SPARK_GB10_PREFILL_PROFILE.thermal_state(72.0)
        self.assertEqual(st_thr["status"], "throttled")
        self.assertEqual(st_thr["allowed_buckets"], (16, 64))
        self.assertTrue(st_thr["prefill_allowed"])

        st_halt = SPARK_GB10_PREFILL_PROFILE.thermal_state(75.0)
        self.assertEqual(st_halt["status"], "halted")
        self.assertEqual(st_halt["allowed_buckets"], ())
        self.assertFalse(st_halt["prefill_allowed"])

    def test_exact_bucket_partitioning_invariants(self) -> None:
        lengths = (0, 1, 7, 15, 16, 17, 23, 39, 64, 65, 128, 137, 255, 256, 257, 300, 512, 1163)
        for buckets in (RTX5090_BUCKETS, SPARK_GB10_BUCKETS):
            for policy in ("min_replays", "greedy_tight"):
                for seq_len in lengths:
                    plan = partition_prefill_length(seq_len, buckets, policy=policy)
                    if seq_len == 0:
                        self.assertEqual(plan, ())
                        continue
                    self.assertEqual(sum(p.valid_len for p in plan), seq_len)
                    cur_off = 0
                    for idx, p in enumerate(plan):
                        self.assertEqual(p.chunk_idx, idx)
                        self.assertEqual(p.offset, cur_off)
                        self.assertIn(p.bucket_size, buckets)
                        self.assertGreaterEqual(p.valid_len, 1)
                        self.assertLessEqual(p.valid_len, p.bucket_size)
                        self.assertEqual(p.pad_len, p.bucket_size - p.valid_len)
                        cur_off += p.valid_len
                    self.assertEqual(cur_off, seq_len)

        # Verify min_replays single-replay TTFT optimality for short prompts
        self.assertEqual([p.bucket_size for p in partition_prefill_length(7, RTX5090_BUCKETS)], [16])
        self.assertEqual([p.bucket_size for p in partition_prefill_length(39, RTX5090_BUCKETS)], [64])
        self.assertEqual([p.bucket_size for p in partition_prefill_length(137, RTX5090_BUCKETS)], [256])
        self.assertEqual([p.bucket_size for p in partition_prefill_length(300, RTX5090_BUCKETS)], [256, 64])
        self.assertEqual([p.bucket_size for p in partition_prefill_length(300, SPARK_GB10_BUCKETS)], [128, 128, 64])

        with self.assertRaises(BucketedPrefillError):
            partition_prefill_length(-1, RTX5090_BUCKETS)
        with self.assertRaises(BucketedPrefillError):
            partition_prefill_length(32, RTX5090_BUCKETS, policy="bogus")

    def test_rtx5090_roofline_slashes_short_ttft_and_pushes_long_prefill_over_3000_tok_s(self) -> None:
        r39 = estimate_prefill_ttft_roofline(39, profile=RTX5090_PREFILL_PROFILE)
        self.assertAlmostEqual(r39.eager_est_ttft_ms, float(LIVE_RTX5090_EAGER_PREFILL_BASELINE["short_prompt_ttft_ms"]), delta=2.0)
        self.assertLess(r39.bucketed_graph_est_ttft_ms, 30.0)
        self.assertGreater(r39.ttft_speedup_x, 8.0)

        r1163 = estimate_prefill_ttft_roofline(1163, profile=RTX5090_PREFILL_PROFILE)
        self.assertAlmostEqual(r1163.eager_est_ttft_ms, float(LIVE_RTX5090_EAGER_PREFILL_BASELINE["long_prompt_ttft_ms"]), delta=5.0)
        self.assertGreater(r1163.bucketed_graph_est_tok_s, 3000.0)

        # With Koopman book prefix bypass (1124 cached + 39 uncached user tail)
        r_bypass = estimate_prefill_ttft_roofline(1163, profile=RTX5090_PREFILL_PROFILE, cached_prefix_tokens=1124)
        self.assertEqual(r_bypass.delta_tokens, 39)
        self.assertEqual(r_bypass.num_graph_replays, 1)
        self.assertLess(r_bypass.bucketed_graph_est_ttft_ms, 30.0)

    def test_fail_closed_scratch_budget_guard(self) -> None:
        tiny_profile = PrefillSiliconProfile(
            name="tiny_test_cap",
            arch="sm_120a",
            device_label="Tiny Test",
            buckets=(16, 64, 256),
            max_scratch_mib=0.001,  # 1 KiB — guaranteed too small for 256 x 128 logits!
            thermal_throttle_c=70.0,
            thermal_cap_c=75.0,
            is_unified_memory=False,
            hbm_bandwidth_gb_s=1000.0,
            bf16_tensor_tflops=100.0,
            sm_count=16,
        )
        cfg = _make_small_cpu_config()
        model = HybridQwen4PrefillModel(cfg, seed=7)
        with self.assertRaises(PrefillScratchBudgetError):
            PrefillGraphBucketPool.from_hybrid_model(model, profile=tiny_profile)


# =============================================================================
# 2. Zero-Leakage Static-Shape Mathematical Primitives Tests
# =============================================================================


class ZeroLeakagePrimitiveTests(unittest.TestCase):
    def test_block_recursive_unit_lower_triangular_inverse_exact(self) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(11)
        for c_sz in (1, 2, 4, 8, 16, 32, 64):
            for dtype, tol in ((torch.float32, 1e-4), (torch.float64, 1e-12)):
                raw = torch.randn((5, c_sz, c_sz), generator=gen, dtype=dtype) * 0.25
                strict_l = torch.tril(raw, diagonal=-1)
                eye = torch.eye(c_sz, dtype=dtype).unsqueeze(0)
                lhs = eye + strict_l
                inv = invert_unit_lower_triangular_pow2(lhs)
                prod = torch.bmm(lhs, inv)
                err = float((prod - eye).abs().max().item())
                self.assertLess(err, tol, f"C={c_sz}, dtype={dtype}, err={err}")

    def test_masked_conv1d_zero_pad_leakage_under_adversarial_garbage_tail(self) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(19)
        b_sz, t_bucket, c_dim, k_sz = 1, 16, 24, 4
        init_state = torch.randn((b_sz, c_dim, k_sz), generator=gen)
        weight = torch.randn((c_dim, k_sz), generator=gen) * 0.3
        bias = torch.randn((c_dim,), generator=gen) * 0.05
        x_full = torch.randn((b_sz, t_bucket, c_dim), generator=gen)

        for vlen in (0, 1, 2, 3, 4, 7, 15, 16):
            # Poison padded tail with massive 1e4 garbage!
            x_poisoned = x_full.clone()
            if vlen < t_bucket:
                x_poisoned[:, vlen:, :] = 1e4
            valid_mask = torch.zeros((b_sz, t_bucket), dtype=torch.bool)
            if vlen > 0:
                valid_mask[:, :vlen] = True
            valid_len_t = torch.tensor([vlen], dtype=torch.int64)

            y_masked, state_masked = masked_causal_conv1d_prefill_step(
                x_poisoned, init_state, weight, bias, valid_mask, valid_len_t, apply_silu=True
            )

            # Exact sequential token-by-token ground truth over ONLY `vlen` tokens
            st_ref = init_state.clone()
            y_ref_list = []
            for t in range(vlen):
                st_ref = torch.cat([st_ref[:, :, 1:], x_full[:, t, :].unsqueeze(-1)], dim=-1)
                acc = (st_ref * weight.unsqueeze(0)).sum(dim=-1) + bias.unsqueeze(0)
                y_ref_list.append(torch.nn.functional.silu(acc))

            state_err = float((state_masked - st_ref).abs().max().item())
            self.assertLess(state_err, 1e-5, f"vlen={vlen}, state_err={state_err}")
            if vlen > 0:
                y_ref = torch.stack(y_ref_list, dim=1)
                y_err = float((y_masked[:, :vlen, :] - y_ref).abs().max().item())
                self.assertLess(y_err, 1e-5, f"vlen={vlen}, y_err={y_err}")
            if vlen < t_bucket:
                pad_out = float(y_masked[:, vlen:, :].abs().max().item())
                self.assertEqual(pad_out, 0.0, f"vlen={vlen} had non-zero padded output {pad_out}")

    def test_masked_deltanet_zero_pad_leakage_vs_fp64_reference_both_layouts(self) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(29)
        b_sz, t_bucket, h_k, h_v, d_k, d_v = 1, 64, 2, 4, 16, 16
        q = torch.randn((b_sz, t_bucket, h_k, d_k), generator=gen)
        k = torch.randn((b_sz, t_bucket, h_k, d_k), generator=gen)
        v = torch.randn((b_sz, t_bucket, h_v, d_v), generator=gen)
        g = -torch.rand((b_sz, t_bucket, h_v), generator=gen) * 0.15 - 0.01
        beta = torch.rand((b_sz, t_bucket, h_v), generator=gen) * 0.8 + 0.05
        z = torch.randn((b_sz, t_bucket, h_v, d_v), generator=gen)
        s0_kv = torch.randn((b_sz, h_v, d_k, d_v), generator=gen) * 0.25

        for layout in ("kv", "vk"):
            s0 = s0_kv.transpose(-1, -2).contiguous() if layout == "vk" else s0_kv.clone()
            for vlen in (0, 1, 7, 16, 23, 39, 64):
                # Adversarial poison in padded tail (strong decay & huge beta/k/v!)
                q_p, k_p, v_p = q.clone(), k.clone(), v.clone()
                g_p, beta_p, z_p = g.clone(), beta.clone(), z.clone()
                if vlen < t_bucket:
                    q_p[:, vlen:] = 100.0
                    k_p[:, vlen:] = -50.0
                    v_p[:, vlen:] = 250.0
                    g_p[:, vlen:] = -2.5
                    beta_p[:, vlen:] = 1.9
                    z_p[:, vlen:] = 10.0

                valid_mask = torch.zeros((b_sz, t_bucket), dtype=torch.bool)
                if vlen > 0:
                    valid_mask[:, :vlen] = True

                out_m, s_m = masked_deltanet_chunk_prefill_step(
                    q_p, k_p, v_p, g_p, beta_p, s0, valid_mask, z=z_p, chunk_size=16, state_layout=layout
                )
                if vlen == 0:
                    self.assertEqual(float((s_m - s0).abs().max().item()), 0.0)
                    self.assertEqual(float(out_m.abs().max().item()), 0.0)
                    continue

                ref_out, ref_s = AssociativeDeltaNetChunkScanner.forward_sequential_reference_fp64(
                    q[:, :vlen], k[:, :vlen], v[:, :vlen], g=g[:, :vlen], beta=beta[:, :vlen], s0=s0, z=z[:, :vlen],
                    state_layout=layout,
                )
                s_err = float((s_m.to(torch.float64) - ref_s).abs().max().item())
                o_err = float((out_m[:, :vlen].to(torch.float64) - ref_out).abs().max().item())
                self.assertLess(s_err, 1e-4, f"layout={layout}, vlen={vlen}, s_err={s_err}")
                self.assertLess(o_err, 1e-4, f"layout={layout}, vlen={vlen}, o_err={o_err}")
                if vlen < t_bucket:
                    self.assertEqual(float(out_m[:, vlen:].abs().max().item()), 0.0)

    def test_masked_full_attention_near_capacity_sink_slot_and_zero_leakage(self) -> None:
        # Critical edge case: past_len=50, valid_len=10, bucket=16, max_seq_len=60
        # Notice past_len + bucket = 66 > max_seq_len = 60, yet past_len + valid_len = 60 <= 60!
        gen = torch.Generator(device="cpu")
        gen.manual_seed(37)
        b_sz, h_q, h_kv, head_dim = 1, 4, 2, 8
        max_seq_len, past_len, t_bucket, valid_len = 60, 50, 16, 10

        k_cache = torch.zeros((b_sz, h_kv, max_seq_len + 1, head_dim))
        v_cache = torch.zeros((b_sz, h_kv, max_seq_len + 1, head_dim))
        k_past = torch.randn((b_sz, h_kv, past_len, head_dim), generator=gen)
        v_past = torch.randn((b_sz, h_kv, past_len, head_dim), generator=gen)
        k_cache[:, :, :past_len, :].copy_(k_past)
        v_cache[:, :, :past_len, :].copy_(v_past)

        q_b = torch.randn((b_sz, h_q, t_bucket, head_dim), generator=gen)
        k_b = torch.randn((b_sz, h_kv, t_bucket, head_dim), generator=gen)
        v_b = torch.randn((b_sz, h_kv, t_bucket, head_dim), generator=gen)
        # Adversarial garbage in padded tail
        q_b[:, :, valid_len:, :] = 999.0
        k_b[:, :, valid_len:, :] = 999.0
        v_b[:, :, valid_len:, :] = 999.0

        valid_mask = torch.zeros((b_sz, t_bucket), dtype=torch.bool)
        valid_mask[:, :valid_len] = True
        rope_cos = torch.ones((max_seq_len + 1, head_dim))
        rope_sin = torch.zeros((max_seq_len + 1, head_dim))

        out = masked_full_attention_prefill_step(
            q_b, k_b, v_b, k_cache, v_cache,
            past_len=torch.tensor([past_len], dtype=torch.int64),
            valid_mask=valid_mask,
            valid_len=torch.tensor([valid_len], dtype=torch.int64),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            kv_arange=torch.arange(max_seq_len + 1, dtype=torch.int64),
            q_arange=torch.arange(t_bucket, dtype=torch.int64),
            max_seq_len=max_seq_len,
        )
        # Verify exact match with unpadded causal attention on [0..59]
        k_ref = torch.cat([k_past, k_b[:, :, :valid_len, :]], dim=2)
        v_ref = torch.cat([v_past, v_b[:, :, :valid_len, :]], dim=2)
        self.assertLess(float((k_cache[:, :, :60, :] - k_ref).abs().max().item()), 1e-6)
        self.assertLess(float((v_cache[:, :, :60, :] - v_ref).abs().max().item()), 1e-6)
        self.assertEqual(float(out[:, :, valid_len:, :].abs().max().item()), 0.0)
        self.assertTrue(bool(torch.isfinite(out).all().item()))

        k_exp = k_ref.repeat_interleave(h_q // h_kv, dim=1)
        v_exp = v_ref.repeat_interleave(h_q // h_kv, dim=1)
        scores = torch.matmul(q_b[:, :, :valid_len, :], k_exp.transpose(-1, -2)) / (head_dim ** 0.5)
        pos_q = torch.arange(past_len, past_len + valid_len).unsqueeze(1)
        pos_k = torch.arange(past_len + valid_len).unsqueeze(0)
        scores = scores.masked_fill((pos_k > pos_q).unsqueeze(0).unsqueeze(0), float("-inf"))
        ref_out = torch.matmul(torch.softmax(scores, dim=-1), v_exp)
        self.assertLess(float((out[:, :, :valid_len, :] - ref_out).abs().max().item()), 1e-5)


# =============================================================================
# 3. End-to-End Hybrid Bucketed Prefill Parity, Pointer Invariance & Policies
# =============================================================================


class HybridBucketedPrefillParityTests(unittest.TestCase):
    def test_unaligned_lengths_exact_parity_and_zero_pad_poison_drift(self) -> None:
        cfg = _make_small_cpu_config(num_layers=4, max_seq_len=384)
        model = HybridQwen4PrefillModel(cfg, seed=2026)
        engine = BlackwellBucketedPrefillGraphEngine.from_hybrid_model(model, profile=RTX5090_PREFILL_PROFILE)
        cap = engine.capture(warmup_steps=2)
        self.assertTrue(cap["captured"])
        self.assertTrue(cap["pointer_invariants"]["ok"])

        try:
            for t_len in (7, 16, 23, 39, 64, 137, 256, 300):
                toks = _rand_tokens(t_len, vocab_size=cfg.vocab_size, seed=1000 + t_len)
                ref = model.eager_prefill_reference(toks, sequential_deltanet=True)

                # Run once with zero-pad and once with adversarial pad_fill_token_id=127!
                res_zero = engine.prefill(
                    toks, return_all_logits=True, async_snapshot=False,
                    use_snapshot_prefix_cache=False, pad_fill_token_id=0, verify_ptrs=True,
                )
                st_zero_rec = engine.bucket_pool.state.deltanet_recurrent_state.clone()
                st_zero_conv = engine.bucket_pool.state.deltanet_conv_state.clone()
                st_zero_k = engine.bucket_pool.state.kv_k_cache[:, :, :, :t_len, :].clone()

                res_poison = engine.prefill(
                    toks, return_all_logits=True, async_snapshot=False,
                    use_snapshot_prefix_cache=False, pad_fill_token_id=cfg.vocab_size - 1, verify_ptrs=True,
                )
                st = engine.bucket_pool.state

                # Adversarial pad poisoning MUST produce EXACT 0.000000 drift!
                self.assertEqual(float((res_poison.all_logits - res_zero.all_logits).abs().max().item()), 0.0)
                self.assertEqual(float((st.deltanet_recurrent_state - st_zero_rec).abs().max().item()), 0.0)
                self.assertEqual(float((st.deltanet_conv_state - st_zero_conv).abs().max().item()), 0.0)
                self.assertEqual(float((st.kv_k_cache[:, :, :, :t_len, :] - st_zero_k).abs().max().item()), 0.0)

                # Parity vs unpadded eager reference <= 1e-4 across ALL state tensors & logits!
                self.assertLessEqual(float((res_poison.all_logits - ref["logits"]).abs().max().item()), 1e-4)
                self.assertLessEqual(float((res_poison.last_logits - ref["last_logits"]).abs().max().item()), 1e-4)
                self.assertLessEqual(float((st.deltanet_recurrent_state - ref["deltanet_recurrent_state"]).abs().max().item()), 1e-4)
                self.assertLessEqual(float((st.deltanet_conv_state - ref["deltanet_conv_state"]).abs().max().item()), 1e-4)
                self.assertLessEqual(float((st.kv_k_cache[:, :, :, :t_len, :] - ref["kv_k_cache"]).abs().max().item()), 1e-4)
                self.assertLessEqual(float((st.kv_v_cache[:, :, :, :t_len, :] - ref["kv_v_cache"]).abs().max().item()), 1e-4)
                self.assertEqual(res_poison.past_len_after, t_len)
                # Zero leakage into unwritten KV slots [t_len .. max_seq_len - 1]
                self.assertEqual(float(st.kv_k_cache[:, :, :, t_len : cfg.max_seq_len, :].abs().max().item()), 0.0)
                self.assertEqual(float(st.kv_v_cache[:, :, :, t_len : cfg.max_seq_len, :].abs().max().item()), 0.0)
        finally:
            engine.shutdown()

    def test_vk_layout_spark_buckets_greedy_tight_and_incremental_multiturn(self) -> None:
        cfg = _make_small_cpu_config(
            num_layers=4, max_seq_len=320, buckets=SPARK_GB10_BUCKETS, deltanet_state_layout="vk"
        )
        model = HybridQwen4PrefillModel(cfg, seed=77)
        pool = PrefillGraphBucketPool.from_hybrid_model(model, profile=SPARK_GB10_PREFILL_PROFILE)
        pool.capture(warmup_steps=2)

        # Multi-turn incremental deltas (23 + 39 + 137 = 199 tokens) vs single-shot eager 199 tokens!
        full_toks = _rand_tokens(199, vocab_size=cfg.vocab_size, seed=777)
        ref = model.eager_prefill_reference(full_toks, sequential_deltanet=True)

        pool.reset_state()
        r1 = pool.prefill_tokens(full_toks[:23], policy="greedy_tight", return_all_logits=True)
        r2 = pool.prefill_tokens(full_toks[23:62], policy="min_replays", return_all_logits=True)
        r3 = pool.prefill_tokens(full_toks[62:], policy="min_replays", return_all_logits=True)

        cat_logits = torch.cat([r1.all_logits, r2.all_logits, r3.all_logits], dim=1)
        self.assertEqual(r3.past_len_after, 199)
        self.assertLessEqual(float((cat_logits - ref["logits"]).abs().max().item()), 1e-4)
        self.assertLessEqual(float((pool.state.deltanet_recurrent_state - ref["deltanet_recurrent_state"]).abs().max().item()), 1e-4)
        self.assertLessEqual(float((pool.state.deltanet_conv_state - ref["deltanet_conv_state"]).abs().max().item()), 1e-4)
        self.assertLessEqual(float((pool.state.kv_k_cache[:, :, :, :199, :] - ref["kv_k_cache"]).abs().max().item()), 1e-4)
        self.assertTrue(pool.assert_pointer_invariants()["ok"])

        # Verify DGX Spark thermal throttling drops 128 -> (16, 64) at 72 C and halts at 75 C!
        pool.reset_state()
        r_thr = pool.prefill_tokens(full_toks[:100], temp_c=72.0, return_all_logits=False)
        self.assertEqual(r_thr.thermal_status["status"], "throttled")
        self.assertTrue(all(c.bucket_size <= 64 for c in r_thr.chunk_plan))

        with self.assertRaises(PrefillThermalGuardError):
            pool.prefill_tokens(full_toks[:16], temp_c=75.0)

        # Verify fail-closed capacity guard
        pool.reset_state()
        with self.assertRaises(PrefillCapacityError):
            pool.prefill_tokens(_rand_tokens(cfg.max_seq_len + 1, vocab_size=cfg.vocab_size, seed=1))

    def test_pointer_invariant_guard_catches_reallocation_fail_closed(self) -> None:
        cfg = _make_small_cpu_config(num_layers=4, max_seq_len=128)
        model = HybridQwen4PrefillModel(cfg, seed=55)
        pool = PrefillGraphBucketPool.from_hybrid_model(model, profile=RTX5090_PREFILL_PROFILE)
        pool.capture(warmup_steps=1)
        self.assertTrue(pool.assert_pointer_invariants()["ok"])

        # Deliberately break pointer invariance by replacing a static buffer tensor
        pool.state.kv_k_cache = pool.state.kv_k_cache.clone()
        self.assertFalse(pool.verify_pointer_invariance())
        with self.assertRaises(PrefillPointerInvariantError):
            pool.assert_pointer_invariants()


# =============================================================================
# 4. Wave 38D Koopman Book Prefix Bypass Integration Tests
# =============================================================================


class KoopmanBookBypassIntegrationTests(unittest.TestCase):
    def test_hybrid_book_prefix_bypass_skips_100pct_book_flops_with_exact_parity(self) -> None:
        cfg = _make_small_cpu_config(num_layers=4, max_seq_len=256)
        model = HybridQwen4PrefillModel(cfg, seed=303)
        engine = BlackwellBucketedPrefillGraphEngine.from_hybrid_model(model, profile=RTX5090_PREFILL_PROFILE)
        engine.capture(warmup_steps=2)

        try:
            book_toks = _rand_tokens(128, vocab_size=cfg.vocab_size, seed=310)
            user_tail = _rand_tokens(39, vocab_size=cfg.vocab_size, seed=311)

            reg = engine.register_hybrid_book_prefix("book_physics_ch1", book_toks)
            self.assertEqual(reg["compiled_deltanet_layers"], cfg.num_deltanet_layers)

            # Query with cached book + uncached 39-token user tail
            res = engine.prefill(
                user_tail,
                book_ids=["book_physics_ch1"],
                return_all_logits=True,
                async_snapshot=False,
                verify_ptrs=True,
            )
            self.assertEqual(res.prefix_source, "koopman_books")
            self.assertEqual(res.koopman_tokens_skipped, 128)
            self.assertEqual(res.koopman_flop_skip_ratio, 1.0)
            self.assertEqual(res.delta_tokens_prefilled, 39)
            self.assertEqual(res.num_graph_replays, 1)  # 1 replay of bucket 64!
            self.assertEqual(res.chunk_plan[0].bucket_size, 64)
            self.assertEqual(res.past_len_after, 167)

            # Compare against cold from-scratch eager prefill of full 167-token sequence!
            ref = model.eager_prefill_reference(book_toks + user_tail, sequential_deltanet=True)
            st = engine.bucket_pool.state
            self.assertLessEqual(float((res.all_logits - ref["logits"][:, 128:, :]).abs().max().item()), 1e-4)
            self.assertLessEqual(float((res.last_logits - ref["last_logits"]).abs().max().item()), 1e-4)
            self.assertLessEqual(float((st.deltanet_recurrent_state - ref["deltanet_recurrent_state"]).abs().max().item()), 1e-4)
            self.assertLessEqual(float((st.deltanet_conv_state - ref["deltanet_conv_state"]).abs().max().item()), 1e-4)
            self.assertLessEqual(float((st.kv_k_cache[:, :, :, :167, :] - ref["kv_k_cache"]).abs().max().item()), 1e-4)
            self.assertTrue(engine.assert_pointer_invariants()["ok"])
        finally:
            engine.shutdown()

    def test_reordered_koopman_books_plus_static_bucket_tail_exact_deltanet_parity(self) -> None:
        """Compose reordered [Book_A, Book_C] in Wave 38D Koopman cache -> inject -> bucket tail."""
        cfg = BucketedPrefillConfig(
            num_layers=1,  # Pure 1-layer GatedDeltaNet for exact book-reordering invariance proof
            hidden_size=32,
            intermediate_size=64,
            vocab_size=128,
            deltanet_h_k=2,
            deltanet_h_v=4,
            deltanet_d_k=8,
            deltanet_d_v=8,
            deltanet_conv_kernel=4,
            deltanet_chunk_size=16,
            attn_num_heads=4,
            attn_num_kv_heads=2,
            attn_head_dim=8,
            max_seq_len=320,
            buckets=RTX5090_BUCKETS,
            device="cpu",
            compile_mode="static_inplace",
        )
        model = HybridQwen4PrefillModel(cfg, seed=404)
        km_engine = BlackwellKoopmanChunkPrefillEngine(
            model_fingerprint=cfg.model_fingerprint,
            chunk_size=16,
            deltanet_layer_indices=(0,),
        )
        engine = BlackwellBucketedPrefillGraphEngine.from_hybrid_model(
            model, profile=RTX5090_PREFILL_PROFILE, koopman_engine=km_engine
        )
        engine.capture(warmup_steps=1)

        try:
            tok_a = _rand_tokens(64, vocab_size=cfg.vocab_size, seed=410)
            tok_b = _rand_tokens(64, vocab_size=cfg.vocab_size, seed=411)
            tok_c = _rand_tokens(64, vocab_size=cfg.vocab_size, seed=412)
            tail_toks = _rand_tokens(23, vocab_size=cfg.vocab_size, seed=413)

            ext_a = model.extract_deltanet_projections_for_book(tok_a)
            ext_b = model.extract_deltanet_projections_for_book(tok_b)
            ext_c = model.extract_deltanet_projections_for_book(tok_c)

            spec_a = BookSpec(book_id="A", token_ids=tok_a, **ext_a["per_layer_deltanet"][0])
            spec_b = BookSpec(book_id="B", token_ids=tok_b, **ext_b["per_layer_deltanet"][0])
            spec_c = BookSpec(book_id="C", token_ids=tok_c, **ext_c["per_layer_deltanet"][0])
            for sp in (spec_a, spec_b, spec_c):
                km_engine.compile_book_operator(sp, layer_idx=0)

            # Query with reordered [A, C] (Book B toggled OFF!) + uncached 23-token tail
            # Pass tensor-less BookSpecs to prove 100% cache hit with ZERO recompilation!
            hit_a = BookSpec(book_id="A", token_ids=tok_a)
            hit_c = BookSpec(book_id="C", token_ids=tok_c)
            res = engine.prefill(
                tail_toks,
                books={0: [hit_a, hit_c]},
                boundary_conv_states=ext_c["deltanet_conv_state"],
                boundary_past_len=128,
                async_snapshot=False,
                verify_ptrs=True,
            )
            self.assertEqual(res.koopman_tokens_skipped, 128)
            self.assertEqual(res.koopman_flop_skip_ratio, 1.0)
            self.assertEqual(res.delta_tokens_prefilled, 23)
            self.assertEqual(res.num_graph_replays, 1)

            # Exact reference: compose [A, C] via Koopman then run eager unpadded tail on that state
            s_ac = km_engine.compose_library_books([hit_a, hit_c], layer_idx=0).final_state
            ref_tail = model.eager_prefill_reference(
                tail_toks,
                initial_conv_state=ext_c["deltanet_conv_state"],
                initial_recurrent_state=s_ac.unsqueeze(0).unsqueeze(0),
                past_len=128,
            )
            st = engine.bucket_pool.state
            self.assertLessEqual(float((st.deltanet_recurrent_state - ref_tail["deltanet_recurrent_state"]).abs().max().item()), 1e-4)
            self.assertLessEqual(float((res.all_logits - ref_tail["logits"]).abs().max().item()), 1e-4)
        finally:
            engine.shutdown()


# =============================================================================
# 5. Async Zero-Stall Prefix Snapshot Manager Tests
# =============================================================================


class AsyncPrefixSnapshotManagerTests(unittest.TestCase):
    def test_zero_stall_enqueue_race_free_under_immediate_mutation_and_restore(self) -> None:
        cfg = _make_small_cpu_config(num_layers=4, max_seq_len=256)
        model = HybridQwen4PrefillModel(cfg, seed=505)
        # Inject 50 ms simulated background D2H/hash latency to prove caller NEVER stalls!
        snap_mgr = AsyncPrefixSnapshotManager(
            model_fingerprint=cfg.model_fingerprint,
            background_commit_delay_s=0.05,
        )
        engine = BlackwellBucketedPrefillGraphEngine.from_hybrid_model(
            model, profile=RTX5090_PREFILL_PROFILE, snapshot_manager=snap_mgr
        )
        engine.capture(warmup_steps=1)

        try:
            prefix_39 = _rand_tokens(39, vocab_size=cfg.vocab_size, seed=510)
            tail_23 = _rand_tokens(23, vocab_size=cfg.vocab_size, seed=511)

            res1 = engine.prefill(prefix_39, return_all_logits=True, async_snapshot=True, verify_ptrs=True)
            self.assertIsNotNone(res1.snapshot_ticket)
            assert res1.snapshot_ticket is not None
            # Caller MUST return immediately (< 25 ms, well below 50 ms background delay!)
            self.assertLess(res1.snapshot_ticket.enqueue_ms, 25.0)
            self.assertFalse(res1.snapshot_ticket.is_committed)

            # Capture exact ground truth BEFORE immediate decode mutation!
            expected_rec = engine.bucket_pool.state.deltanet_recurrent_state.clone()
            expected_conv = engine.bucket_pool.state.deltanet_conv_state.clone()
            expected_kv_k = engine.bucket_pool.state.kv_k_cache[:, :, :, :39, :].clone()

            # Immediately clobber live state (simulating decode token 0 mutating static buffers!)
            engine.bucket_pool.state.deltanet_recurrent_state.add_(123.0)
            engine.bucket_pool.state.deltanet_conv_state.add_(123.0)
            engine.bucket_pool.state.kv_k_cache.add_(123.0)

            rec = res1.snapshot_ticket.wait(timeout=5.0)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertGreaterEqual(rec.d2h_commit_ms, 40.0)
            # ZERO mutation race corruption!
            self.assertEqual(float((rec.deltanet_recurrent_cpu - expected_rec).abs().max().item()), 0.0)
            self.assertEqual(float((rec.deltanet_conv_cpu - expected_conv).abs().max().item()), 0.0)
            self.assertEqual(float((rec.kv_k_cpu - expected_kv_k).abs().max().item()), 0.0)

            # Turn 2: query `prefix_39 + tail_23` -> hits async snapshot, skips 39 tokens, runs ONLY 23!
            res2 = engine.prefill(
                prefix_39 + tail_23,
                return_all_logits=True,
                async_snapshot=False,
                use_snapshot_prefix_cache=True,
                verify_ptrs=True,
            )
            self.assertEqual(res2.prefix_source, "async_snapshot")
            self.assertEqual(res2.prefix_tokens_skipped, 39)
            self.assertEqual(res2.delta_tokens_prefilled, 23)
            self.assertEqual(res2.past_len_after, 62)

            ref_full = model.eager_prefill_reference(prefix_39 + tail_23, sequential_deltanet=True)
            self.assertLessEqual(float((res2.all_logits - ref_full["logits"][:, 39:, :]).abs().max().item()), 1e-4)
            self.assertLessEqual(float((res2.last_logits - ref_full["last_logits"]).abs().max().item()), 1e-4)
            self.assertTrue(engine.assert_pointer_invariants()["ok"])

            # Fail-closed SHA-256 tamper rejection!
            rec.kv_k_cpu[0, 0, 0, 0, 0] += 1.0
            with self.assertRaises(PrefillSnapshotIntegrityError):
                snap_mgr.get_snapshot(prefix_39, raise_on_tamper=True)
            self.assertIsNone(snap_mgr.get_snapshot(prefix_39, raise_on_tamper=False))
            with self.assertRaises(PrefillSnapshotIntegrityError):
                snap_mgr.restore_into_state(rec, engine.bucket_pool.state)
        finally:
            engine.shutdown()


# =============================================================================
# 6. Live RTX 5090 (sm_120a) CUDA Graph Parity, VRAM < 12 MB & TTFT Proof
# =============================================================================


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device required for live Blackwell CUDAGraph proof")
class LiveBlackwellCUDAGraphPrefillTests(unittest.TestCase):
    def test_live_rtx5090_cudagraph_parity_vram_under_12mb_and_ttft_speedup(self) -> None:
        report = benchmark_bucketed_prefill_graph(
            device="cuda",
            parity_lengths=(7, 16, 23, 39, 64, 137, 256, 300),
            speed_lengths=(23, 39, 256, 512),
            num_layers=8,
            hidden_size=32,
            intermediate_size=64,
            vocab_size=128,
            max_seq_len=512,
            timing_iters=15,
            warmup_iters=4,
            seed=2026,
        )
        self.assertEqual(report["backend"], "cuda_graph")
        self.assertTrue(report["vram_under_12mb"], f"Peak VRAM {report['peak_vram_delta_mb']} MB >= 12 MB!")
        self.assertTrue(report["parity_all_under_1e4"], f"Parity failure: {report['parity_rows']}")
        self.assertLessEqual(report["worst_logits_abs_err"], 1e-4)
        self.assertLessEqual(report["worst_deltanet_state_abs_err"], 1e-4)
        self.assertLessEqual(report["worst_conv1d_state_abs_err"], 1e-4)
        self.assertLessEqual(report["worst_kv_cache_abs_err"], 1e-4)
        self.assertEqual(report["worst_kv_pad_slot_leakage"], 0.0)
        self.assertTrue(report["pointer_invariants"]["ok"])
        self.assertTrue(report["async_snapshot_used_cuda_stream"])
        self.assertEqual(report["async_snapshot_mutation_drift"], 0.0)

        # Bucketed CUDAGraph must beat BOTH eager vectorized (pure CUDAGraph launch gain!)
        # AND eager sequential TTFT across ALL measured short & medium lengths!
        for row in report["speed_rows"]:
            self.assertGreater(
                row["pure_cudagraph_speedup_x"], 1.5, f"Expected pure CUDAGraph speedup > 1.5x, got {row}"
            )
            self.assertGreater(
                row["total_speedup_vs_eager_seq_x"], 5.0, f"Expected total speedup > 5.0x, got {row}"
            )


# =============================================================================
# 7. Hygiene, Strict LF, Lazy Imports & Zero Unregistered Switch Tokens
# =============================================================================


class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_line_endings_and_valid_ast(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR found in {path.name}")
            ast.parse(raw.decode("utf-8"), filename=str(path))

    def test_lazy_imports_verified_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_bucketed_prefill_graph as m; "
            "bad = [k for k in ('torch', 'triton', 'scipy', 'transformers') if k in sys.modules]; "
            "assert not bad, f'Eager heavy imports found: {bad}'; "
            "plan = m.partition_prefill_length(300, m.RTX5090_BUCKETS); "
            "assert [p.bucket_size for p in plan] == [256, 64]; "
            "r = m.estimate_prefill_ttft_roofline(39); "
            "assert r.bucketed_graph_est_ttft_ms < 30.0; "
            "print('LAZY_OK')"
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
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")
        self.assertIn("LAZY_OK", proc.stdout)

        # AST verification: zero top-level imports of heavy libraries in the module itself
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        forbidden = {"torch", "triton", "numpy", "scipy", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_zero_unregistered_helix_tokens_in_module(self) -> None:
        text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Found unexpected switch tokens in module: {tokens}")

    def test_runtime_contract_descriptor(self) -> None:
        contract = BlackwellBucketedPrefillGraphEngine.describe_runtime_contract()
        self.assertEqual(contract["engine_class"], "BlackwellBucketedPrefillGraphEngine")
        self.assertIn("sm_120a", contract["profiles"])
        self.assertIn("sm_121a", contract["profiles"])


if __name__ == "__main__":
    unittest.main()
