"""Wave 38D Proof Tests: BlackwellKoopmanChunkPrefillEngine.

Falsifiably verifies:
  1. `AssociativeDeltaNetChunkScanner` matches exact FP64 sequential token-by-token
     GatedDeltaNet recurrence across `L = 512..2048` (`max_abs_err < 1e-4`, both outputs
     and final recurrent state) in exact `ceil(log2(N_chunks))` parallel tree depth
     (including `N_chunks = 1024 -> 10` parallel stages, non-multiple-of-64 lengths, GQA,
     non-square `(D_k, D_v)`, output gate `z`, and `'vk'` runtime state layout).
  2. Composable Book Reordering (`[Book_A, Book_B, Book_C] -> [Book_A, Book_C]` and
     `[Book_A, Book_C, Book_B]` + section toggling): cached `(A_C, B_C) o S_A` matches
     from-scratch prefill to `< 1e-4` while skipping `100%` of Book C's token prefill
     FLOPs and achieving `> 20x` measured wall-clock speedup on CPU.
  3. Online Spectral Low-Rank Operator Compressor: enforces strict `>= 0.999` spectral
     energy gate, learns intrinsic cold-book rank online (`sketch_hits >= 1`), falls back
     fail-closed on incompressible matrices, and preserves active needles at exact full-rank.
  4. Dual-Silicon Profiles (`RTX 5090 sm_120a <= 1.5 GiB` vs `DGX Spark sm_121a <= 12 GiB`,
     `<= 75 C` thermal guard), strict memory-budget LRU eviction with atomic NVMe spill &
     reload, and fail-closed SHA-256 tamper rejection on `.pt` payload, `.manifest.json`,
     truncation, partial deletion, wrong fingerprint/layer, and path traversal.
  5. Strict LF (`CR=0`), fresh-subprocess lazy `torch`/`triton` imports, and `0`
     unregistered `HELIX_*` tokens.
"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

import torch

from qwen_learning.blackwell_koopman_chunk_prefill import (
    CACHE_SUBDIR_NAME,
    MANIFEST_SCHEMA,
    QWEN4_DELTANET_LAYER_INDICES,
    RTX5090_KOOPMAN_PROFILE,
    RTX5090_MAX_CACHE_BYTES,
    SPARK_GB10_KOOPMAN_PROFILE,
    SPARK_GB10_MAX_CACHE_BYTES,
    AffineChunkOperator,
    AssociativeDeltaNetChunkScanner,
    BlackwellKoopmanChunkPrefillEngine,
    BookSpec,
    KoopmanCacheBudgetError,
    KoopmanDiskOperatorStore,
    KoopmanIntegrityError,
    KoopmanSpectralGateError,
    KoopmanThermalGuardError,
    LibraryChunkOperatorCache,
    OnlineSpectralOperatorCompressor,
    SpectralCompressionConfig,
    apply_affine_operator,
    compose_affine_operators,
    compute_book_merkle_key,
    compute_chunk_operator_key,
    estimate_koopman_prefill_roofline,
    select_koopman_silicon_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_koopman_chunk_prefill.py"
TEST_PATH = Path(__file__).resolve()


def _make_deltanet_inputs(
    seq_len: int,
    *,
    h_k: int = 2,
    h_v: int = 4,
    d_k: int = 64,
    d_v: int = 64,
    batch_size: int | None = None,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    shape_qk = (seq_len, h_k, d_k) if batch_size is None else (batch_size, seq_len, h_k, d_k)
    shape_v = (seq_len, h_v, d_v) if batch_size is None else (batch_size, seq_len, h_v, d_v)
    shape_s = (seq_len, h_v) if batch_size is None else (batch_size, seq_len, h_v)

    q = torch.randn(shape_qk, generator=gen, dtype=dtype)
    k = torch.randn(shape_qk, generator=gen, dtype=dtype)
    v = torch.randn(shape_v, generator=gen, dtype=dtype)
    g = (-torch.rand(shape_s, generator=gen, dtype=dtype) * 0.12 - 0.002)
    beta = torch.rand(shape_s, generator=gen, dtype=dtype) * 0.80 + 0.05
    z = torch.randn(shape_v, generator=gen, dtype=dtype)
    return q, k, v, g, beta, z


def _make_book(
    book_id: str,
    seq_len: int,
    *,
    seed: int,
    h_k: int = 4,
    h_v: int = 8,
    d_k: int = 64,
    d_v: int = 64,
    section_id: str | None = None,
    is_needle: bool = False,
    persist_to_disk: bool = False,
) -> BookSpec:
    _, k, v, g, beta, _ = _make_deltanet_inputs(
        seq_len, h_k=h_k, h_v=h_v, d_k=d_k, d_v=d_v, seed=seed
    )
    token_ids = list(range(seed * 100_000, seed * 100_000 + seq_len))
    return BookSpec(
        book_id=book_id,
        token_ids=token_ids,
        k=k,
        v=v,
        g=g,
        beta=beta,
        section_id=section_id,
        is_needle=is_needle,
        persist_to_disk=persist_to_disk,
    )


class TestAssociativeDeltaNetChunkScanner(unittest.TestCase):
    """Exact O(log N) Blelloch parallel-scan equivalence vs FP64 sequential DeltaNet."""

    def test_exact_parity_vs_fp64_sequential_across_lengths_512_to_2048(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=64)
        for idx, seq_len in enumerate((512, 1024, 1500, 2048)):
            with self.subTest(seq_len=seq_len):
                q, k, v, g, beta, z = _make_deltanet_inputs(
                    seq_len, h_k=2, h_v=4, d_k=64, d_v=64, seed=100 + idx
                )
                gen = torch.Generator().manual_seed(900 + idx)
                s0 = torch.randn(4, 64, 64, generator=gen) * 0.15

                o_ref, s_ref = scanner.forward_sequential_reference_fp64(
                    q, k, v, g=g, beta=beta, s0=s0, z=z
                )
                res = scanner.forward_parallel_scan(q, k, v, g=g, beta=beta, s0=s0, z=z)

                assert o_ref is not None and res.outputs is not None
                out_err = float((res.outputs.double() - o_ref).abs().max().item())
                state_err = float((res.final_state.double() - s_ref).abs().max().item())
                self.assertLess(out_err, 1e-4, f"L={seq_len} output max_abs_err={out_err}")
                self.assertLess(state_err, 1e-4, f"L={seq_len} state max_abs_err={state_err}")

                expected_chunks = math.ceil(seq_len / 64)
                expected_depth = math.ceil(math.log2(expected_chunks))
                self.assertEqual(res.telemetry.num_chunks, expected_chunks)
                self.assertEqual(res.telemetry.parallel_tree_depth, expected_depth)
                self.assertEqual(res.telemetry.upsweep_compositions, expected_chunks - 1)
                self.assertEqual(res.telemetry.downsweep_applications, expected_chunks - 1)

                # Also verify FP64 accumulation achieves near-machine precision (< 1e-11)
                if seq_len == 512:
                    res64 = scanner.forward_parallel_scan(
                        q.double(), k.double(), v.double(), g=g.double(), beta=beta.double(), s0=s0.double(), z=z.double()
                    )
                    assert res64.outputs is not None
                    self.assertLess(float((res64.outputs - o_ref).abs().max().item()), 1e-11)
                    self.assertLess(float((res64.final_state - s_ref).abs().max().item()), 1e-11)

    def test_blelloch_depth_scaling_1024_chunks_equals_10_parallel_stages(self) -> None:
        """1024 chunks (= 65,536 tokens at C=64) must scan in exact 10 parallel stages."""
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=64)
        n_chunks = 1024
        b_sz, h_v, d = 1, 1, 8
        gen = torch.Generator().manual_seed(2026)

        # Construct 1024 stable contractive chunk operators directly
        raw = torch.randn(b_sz, n_chunks, h_v, d, d, generator=gen, dtype=torch.float64) * 0.04
        a_chunks = 0.96 * torch.eye(d, dtype=torch.float64).view(1, 1, 1, d, d) + raw
        b_chunks = torch.randn(b_sz, n_chunks, h_v, d, d, generator=gen, dtype=torch.float64) * 0.1
        s0 = torch.randn(b_sz, h_v, d, d, generator=gen, dtype=torch.float64)

        entry_states, s_final, a_tot, b_tot, meta = scanner.blelloch_scan_exclusive_states(
            a_chunks, b_chunks, s0=s0
        )
        self.assertEqual(meta["parallel_tree_depth"], 10)
        self.assertEqual(meta["upsweep_compositions"], 1023)
        self.assertEqual(meta["downsweep_applications"], 1023)

        # Sequential ground-truth verification across all 1024 chunks
        s_seq = s0.clone()
        max_entry_err = 0.0
        for c_idx in range(n_chunks):
            err_c = float((entry_states[:, c_idx] - s_seq).abs().max().item())
            if err_c > max_entry_err:
                max_entry_err = err_c
            s_seq = torch.matmul(a_chunks[:, c_idx], s_seq) + b_chunks[:, c_idx]

        final_err = float((s_final - s_seq).abs().max().item())
        apply_tot_err = float((apply_affine_operator(a_tot, b_tot, s0) - s_seq).abs().max().item())
        self.assertLess(max_entry_err, 1e-11)
        self.assertLess(final_err, 1e-11)
        self.assertLess(apply_tot_err, 1e-11)

    def test_exact_associativity_and_exclusive_prefix_operators(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=16)
        gen = torch.Generator().manual_seed(77)
        # Non-power-of-two N = 7 chunks
        a_c = 0.9 * torch.eye(16, dtype=torch.float64).view(1, 1, 1, 16, 16) + 0.03 * torch.randn(
            1, 7, 2, 16, 16, generator=gen, dtype=torch.float64
        )
        b_c = 0.1 * torch.randn(1, 7, 2, 16, 12, generator=gen, dtype=torch.float64)

        # Associativity check: ((T2 o T1) o T0) == (T2 o (T1 o T0))
        a10, b10 = compose_affine_operators(a_c[:, 1], b_c[:, 1], a_c[:, 0], b_c[:, 0])
        lhs_a, lhs_b = compose_affine_operators(a_c[:, 2], b_c[:, 2], a10, b10)
        a21, b21 = compose_affine_operators(a_c[:, 2], b_c[:, 2], a_c[:, 1], b_c[:, 1])
        rhs_a, rhs_b = compose_affine_operators(a21, b21, a_c[:, 0], b_c[:, 0])
        self.assertLess(float((lhs_a - rhs_a).abs().max().item()), 1e-13)
        self.assertLess(float((lhs_b - rhs_b).abs().max().item()), 1e-13)

        # Exclusive prefix operator scan across N = 7
        pref_a, pref_b, tot_a, tot_b, meta = scanner.blelloch_scan_exclusive_operators(a_c, b_c)
        self.assertEqual(meta["parallel_tree_depth"], 3)  # ceil(log2(7)) == 3
        cur_a = torch.eye(16, dtype=torch.float64).view(1, 1, 16, 16).expand(1, 2, 16, 16).clone()
        cur_b = torch.zeros(1, 2, 16, 12, dtype=torch.float64)
        for i in range(7):
            self.assertLess(float((pref_a[:, i] - cur_a).abs().max().item()), 1e-12)
            self.assertLess(float((pref_b[:, i] - cur_b).abs().max().item()), 1e-12)
            cur_a, cur_b = compose_affine_operators(a_c[:, i], b_c[:, i], cur_a, cur_b)
        self.assertLess(float((tot_a - cur_a).abs().max().item()), 1e-12)
        self.assertLess(float((tot_b - cur_b).abs().max().item()), 1e-12)

    def test_batched_gqa_alpha_non_square_and_vk_layout_parity(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=32)
        q, k, v, g, beta, z = _make_deltanet_inputs(
            195, h_k=2, h_v=4, d_k=32, d_v=48, batch_size=2, seed=55
        )
        alpha = torch.exp(g)
        gen = torch.Generator().manual_seed(56)
        s0_vk = torch.randn(2, 4, 48, 32, generator=gen) * 0.1

        o_ref, s_ref = scanner.forward_sequential_reference_fp64(
            q, k, v, alpha=alpha, beta=beta, s0=s0_vk, z=z, state_layout="vk"
        )
        res = scanner.forward_parallel_scan(
            q, k, v, alpha=alpha, beta=beta, s0=s0_vk, z=z, state_layout="vk"
        )
        assert o_ref is not None and res.outputs is not None
        self.assertEqual(tuple(res.final_state.shape), (2, 4, 48, 32))
        self.assertLess(float((res.outputs.double() - o_ref).abs().max().item()), 1e-4)
        self.assertLess(float((res.final_state.double() - s_ref).abs().max().item()), 1e-4)

    def test_empty_single_and_boundary_lengths(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=64)
        s0 = torch.randn(2, 16, 16)
        # Empty T = 0 returns exact identity operator & preserves s0
        q0, k0, v0, g0, b0, _ = _make_deltanet_inputs(0, h_k=2, h_v=2, d_k=16, d_v=16, seed=1)
        res0 = scanner.forward_parallel_scan(q0, k0, v0, g=g0, beta=b0, s0=s0)
        self.assertEqual(res0.telemetry.num_chunks, 0)
        self.assertEqual(res0.telemetry.parallel_tree_depth, 0)
        self.assertEqual(float((res0.final_state - s0).abs().max().item()), 0.0)
        self.assertEqual(float((res0.total_operator.apply(s0) - s0).abs().max().item()), 0.0)

        for t_len in (1, 63, 64, 65):
            q, k, v, g, b, _ = _make_deltanet_inputs(t_len, h_k=2, h_v=2, d_k=16, d_v=16, seed=10 + t_len)
            o_ref, s_ref = scanner.forward_sequential_reference_fp64(q, k, v, g=g, beta=b, s0=s0)
            res = scanner.forward_parallel_scan(q, k, v, g=g, beta=b, s0=s0)
            assert o_ref is not None and res.outputs is not None
            self.assertLess(float((res.outputs.double() - o_ref).abs().max().item()), 1e-5)
            self.assertLess(float((res.final_state.double() - s_ref).abs().max().item()), 1e-5)

    def test_fail_closed_stability_and_validation_guards(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=16)
        q, k, v, g, b, _ = _make_deltanet_inputs(32, h_k=2, h_v=4, d_k=16, d_v=16, seed=9)
        with self.assertRaises(ValueError):
            scanner.forward_parallel_scan(q, k, v, g=torch.full_like(g, 0.25), beta=b)
        with self.assertRaises(ValueError):
            scanner.forward_parallel_scan(q, k, v, g=g, beta=torch.full_like(b, -0.1))
        with self.assertRaises(ValueError):
            scanner.forward_parallel_scan(q, k, v, g=g, beta=torch.full_like(b, 2.5))
        k_nan = k.clone()
        k_nan[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            scanner.forward_parallel_scan(q, k_nan, v, g=g, beta=b)
        with self.assertRaises(ValueError):
            scanner.forward_parallel_scan(q, k, v, g=g, alpha=torch.exp(g), beta=b)


class TestComposableLibraryBookReordering(unittest.TestCase):
    """Composable Book/Section Merkle Operator Cache: 100% FLOP skip, < 1e-4 parity, > 20x speedup."""

    def test_composable_book_reordering_ac_matches_scratch_and_exceeds_20x_speedup(self) -> None:
        h_k, h_v, d = 4, 8, 64
        l_book = 1536  # 24 chunks per book -> 3072 tokens for [Book_A, Book_C]
        book_a = _make_book("book_A", l_book, seed=11, h_k=h_k, h_v=h_v, d_k=d, d_v=d, is_needle=True)
        book_b = _make_book("book_B", l_book, seed=22, h_k=h_k, h_v=h_v, d_k=d, d_v=d)
        book_c = _make_book("book_C", l_book, seed=33, h_k=h_k, h_v=h_v, d_k=d, d_v=d)

        with tempfile.TemporaryDirectory() as td:
            engine = BlackwellKoopmanChunkPrefillEngine(
                model_fingerprint="Qwen/Qwen4-35B-A3B-test",
                profile=RTX5090_KOOPMAN_PROFILE,
                chunk_size=64,
                state_dir=td,
            )

            # 1. Initial library load: [Book_A, Book_B, Book_C]
            r_abc = engine.compose_library_books([book_a, book_b, book_c], layer_idx=0)
            self.assertEqual(r_abc.books_compiled_fresh, 3)
            self.assertEqual(r_abc.tokens_total, 3 * l_book)

            # 2. Reorder to [Book_A, Book_C] WITHOUT passing token tensors (structurally proves
            #    100% of Book C's token prefill FLOPs are skipped!).
            ref_a = BookSpec(book_id=book_a.book_id, token_ids=book_a.token_ids, is_needle=True)
            ref_c = BookSpec(book_id=book_c.book_id, token_ids=book_c.token_ids)

            # Warmup once, then measure mean cached composition latency
            warm = engine.compose_library_books([ref_a, ref_c], layer_idx=0, cache_prefix_states=False)
            self.assertEqual(warm.books_compiled_fresh, 0)
            self.assertEqual(warm.books_from_prefix_state, 1)
            self.assertEqual(warm.books_composed_from_cache, 1)
            self.assertEqual(warm.steps[0].source, "prefix_state_hit")
            self.assertEqual(warm.steps[1].source, "operator_cache_hit")
            self.assertTrue(warm.steps[1].flops_skipped)
            self.assertEqual(warm.flop_skip_ratio, 1.0)

            n_cached_runs = 20
            t0 = time.perf_counter()
            r_ac_cached = warm
            for _ in range(n_cached_runs):
                r_ac_cached = engine.compose_library_books(
                    [ref_a, ref_c], layer_idx=0, cache_prefix_states=False
                )
            cached_ms = (time.perf_counter() - t0) * 1e3 / float(n_cached_runs)

            # 3. Full from-scratch prefill of [Book_A, Book_C]
            k_ac = torch.cat([book_a.k, book_c.k], dim=0)
            v_ac = torch.cat([book_a.v, book_c.v], dim=0)
            g_ac = torch.cat([book_a.g, book_c.g], dim=0)
            b_ac = torch.cat([book_a.beta, book_c.beta], dim=0)

            n_full_runs = 3
            t1 = time.perf_counter()
            r_ac_full = None
            for _ in range(n_full_runs):
                r_ac_full = engine.prefill_sequence(None, k_ac, v_ac, g=g_ac, beta=b_ac)
            full_ms = (time.perf_counter() - t1) * 1e3 / float(n_full_runs)
            assert r_ac_full is not None

            # 4. Exactness vs from-scratch prefill AND FP64 sequential reference
            err_vs_full = float((r_ac_cached.final_state - r_ac_full.final_state).abs().max().item())
            self.assertLess(err_vs_full, 1e-4, f"cached vs full max_abs_err={err_vs_full}")

            _, s_fp64 = AssociativeDeltaNetChunkScanner.forward_sequential_reference_fp64(
                None, k_ac, v_ac, g=g_ac, beta=b_ac
            )
            err_vs_fp64 = float((r_ac_cached.final_state.double() - s_fp64).abs().max().item())
            self.assertLess(err_vs_fp64, 1e-4, f"cached vs FP64 max_abs_err={err_vs_fp64}")

            # 5. Speedup strictly > 20x!
            speedup = full_ms / max(1e-6, cached_ms)
            self.assertGreater(
                speedup,
                20.0,
                f"Expected > 20x speedup on cached [A, C] vs full prefill, got {speedup:.2f}x "
                f"(cached={cached_ms:.4f} ms, full={full_ms:.3f} ms)",
            )

    def test_reordering_acb_section_toggle_and_live_tail_prefill_exactness(self) -> None:
        h_k, h_v, d = 2, 4, 32
        sec1 = _make_book("manual", 256, seed=101, h_k=h_k, h_v=h_v, d_k=d, d_v=d, section_id="sec_1")
        sec2 = _make_book("manual", 256, seed=102, h_k=h_k, h_v=h_v, d_k=d, d_v=d, section_id="sec_2")
        sec3 = _make_book("manual", 256, seed=103, h_k=h_k, h_v=h_v, d_k=d, d_v=d, section_id="sec_3")
        q_tail, k_tail, v_tail, g_tail, b_tail, z_tail = _make_deltanet_inputs(
            96, h_k=h_k, h_v=h_v, d_k=d, d_v=d, seed=104
        )

        engine = BlackwellKoopmanChunkPrefillEngine(chunk_size=64)
        # Compile [sec1, sec2, sec3]
        engine.compose_library_books([sec1, sec2, sec3], layer_idx=2)

        # Reorder to [sec1, sec3, sec2] using cached operators only
        r_132 = engine.compose_library_books(
            [
                BookSpec("manual", sec1.token_ids, section_id="sec_1"),
                BookSpec("manual", sec3.token_ids, section_id="sec_3"),
                BookSpec("manual", sec2.token_ids, section_id="sec_2"),
            ],
            layer_idx=2,
        )
        self.assertEqual(r_132.books_compiled_fresh, 0)
        self.assertEqual(r_132.flop_skip_ratio, 1.0)
        tail_132 = engine.prefill_tail_on_composed_state(
            r_132.final_state, q_tail, k_tail, v_tail, g_tail=g_tail, beta_tail=b_tail, z_tail=z_tail
        )

        # Ground-truth FP64 sequential on concatenated [sec1, sec3, sec2, tail]
        k_all = torch.cat([sec1.k, sec3.k, sec2.k, k_tail], dim=0)
        v_all = torch.cat([sec1.v, sec3.v, sec2.v, v_tail], dim=0)
        g_all = torch.cat([sec1.g, sec3.g, sec2.g, g_tail], dim=0)
        b_all = torch.cat([sec1.beta, sec3.beta, sec2.beta, b_tail], dim=0)
        q_all = torch.cat([torch.zeros_like(sec1.k), torch.zeros_like(sec3.k), torch.zeros_like(sec2.k), q_tail], dim=0)
        z_all = torch.cat([torch.zeros_like(sec1.v), torch.zeros_like(sec3.v), torch.zeros_like(sec2.v), z_tail], dim=0)
        o_ref, s_ref = AssociativeDeltaNetChunkScanner.forward_sequential_reference_fp64(
            q_all, k_all, v_all, g=g_all, beta=b_all, z=z_all
        )
        assert o_ref is not None and tail_132.outputs is not None
        tail_o_err = float((tail_132.outputs.double() - o_ref[-96:]).abs().max().item())
        tail_s_err = float((tail_132.final_state.double() - s_ref).abs().max().item())
        self.assertLess(tail_o_err, 1e-4)
        self.assertLess(tail_s_err, 1e-4)

        # Section toggle OFF: [sec1, sec3] skips 100% of tokens and stays exact
        r_13 = engine.compose_library_books(
            [
                BookSpec("manual", sec1.token_ids, section_id="sec_1"),
                BookSpec("manual", sec3.token_ids, section_id="sec_3"),
            ],
            layer_idx=2,
        )
        self.assertEqual(r_13.books_compiled_fresh, 0)
        _, s_13_ref = AssociativeDeltaNetChunkScanner.forward_sequential_reference_fp64(
            None,
            torch.cat([sec1.k, sec3.k], dim=0),
            torch.cat([sec1.v, sec3.v], dim=0),
            g=torch.cat([sec1.g, sec3.g], dim=0),
            beta=torch.cat([sec1.beta, sec3.beta], dim=0),
        )
        self.assertLess(float((r_13.final_state.double() - s_13_ref).abs().max().item()), 1e-4)

    def test_multi_layer_30_qwen4_deltanet_layers_and_merkle_key_isolation(self) -> None:
        self.assertEqual(len(QWEN4_DELTANET_LAYER_INDICES), 30)
        engine = BlackwellKoopmanChunkPrefillEngine(chunk_size=32)

        per_layer_abc: dict[int, list[BookSpec]] = {}
        per_layer_ac_refs: dict[int, list[BookSpec]] = {}
        for l_idx in QWEN4_DELTANET_LAYER_INDICES:
            ba = _make_book("book_A", 64, seed=1000 + l_idx * 3, h_k=1, h_v=2, d_k=16, d_v=16)
            bb = _make_book("book_B", 64, seed=1001 + l_idx * 3, h_k=1, h_v=2, d_k=16, d_v=16)
            bc = _make_book("book_C", 64, seed=1002 + l_idx * 3, h_k=1, h_v=2, d_k=16, d_v=16)
            per_layer_abc[l_idx] = [ba, bb, bc]
            per_layer_ac_refs[l_idx] = [
                BookSpec(ba.book_id, ba.token_ids),
                BookSpec(bc.book_id, bc.token_ids),
            ]

        r_init = engine.compose_multi_layer_library(per_layer_abc)
        self.assertEqual(len(r_init.layer_states), 30)
        r_reordered = engine.compose_multi_layer_library(per_layer_ac_refs)
        self.assertEqual(r_reordered.flop_skip_ratio, 1.0)
        self.assertEqual(len(r_reordered.layer_states), 30)

        # Spot-check layer 0 and layer 38 against from-scratch FP64 reference
        for l_check in (QWEN4_DELTANET_LAYER_INDICES[0], QWEN4_DELTANET_LAYER_INDICES[-1]):
            ba, _, bc = per_layer_abc[l_check]
            _, s_ref = AssociativeDeltaNetChunkScanner.forward_sequential_reference_fp64(
                None,
                torch.cat([ba.k, bc.k], dim=0),
                torch.cat([ba.v, bc.v], dim=0),
                g=torch.cat([ba.g, bc.g], dim=0),
                beta=torch.cat([ba.beta, bc.beta], dim=0),
            )
            self.assertLess(
                float((r_reordered.layer_states[l_check].double() - s_ref).abs().max().item()),
                1e-4,
            )

        # Merkle key sensitivity across all 4 required dimensions
        toks = [10, 20, 30, 40]
        k0 = compute_chunk_operator_key("book1", toks, 0, "fp_a")
        self.assertNotEqual(k0, compute_chunk_operator_key("book2", toks, 0, "fp_a"))
        self.assertNotEqual(k0, compute_chunk_operator_key("book1", [10, 20, 31, 40], 0, "fp_a"))
        self.assertNotEqual(k0, compute_chunk_operator_key("book1", toks, 1, "fp_a"))
        self.assertNotEqual(k0, compute_chunk_operator_key("book1", toks, 0, "fp_b"))

    def test_bf16_inputs_chunk_cache_api_and_compile_missing_callback(self) -> None:
        # 1. BF16 inputs accumulate in FP32 and match FP64 reference cleanly
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=64)
        q, k, v, g, b, z = _make_deltanet_inputs(
            256, h_k=2, h_v=4, d_k=32, d_v=32, seed=303, dtype=torch.bfloat16
        )
        o_ref, s_ref = scanner.forward_sequential_reference_fp64(q, k, v, g=g, beta=b, z=z)
        res_bf16 = scanner.forward_parallel_scan(q, k, v, g=g, beta=b, z=z)
        assert o_ref is not None and res_bf16.outputs is not None
        self.assertEqual(res_bf16.outputs.dtype, torch.bfloat16)
        self.assertLess(float((res_bf16.final_state.double() - s_ref).abs().max().item()), 1e-4)
        self.assertLess(float((res_bf16.outputs.double() - o_ref).abs().max().item()), 2e-2)

        # 2. Chunk-level put/get cache API + compile_missing_fn lazy callback
        engine = BlackwellKoopmanChunkPrefillEngine(chunk_size=64)
        op, _ = scanner.compile_operator(k.float(), v.float(), g=g.float(), beta=b.float())
        chunk_toks = list(range(64))
        c_entry = engine.cache.put_chunk_operator(
            book_id="ch_book", chunk_tokens=chunk_toks, layer_idx=3, operator=op, chunk_idx=2
        )
        c_hit = engine.cache.get_chunk_operator(
            book_id="ch_book", chunk_tokens=chunk_toks, layer_idx=3, chunk_idx=2
        )
        self.assertIsNotNone(c_hit)
        assert c_hit is not None
        self.assertEqual(c_hit.cache_key, c_entry.cache_key)

        compiled_calls: list[tuple[str, int]] = []
        full_b = _make_book("lazy_book", 128, seed=707, h_k=2, h_v=4, d_k=32, d_v=32)

        def _compile_cb(spec: BookSpec, layer_idx: int) -> BookSpec:
            compiled_calls.append((spec.book_id, layer_idx))
            return full_b

        lazy_ref = BookSpec(book_id=full_b.book_id, token_ids=full_b.token_ids)
        r1 = engine.compose_library_books([lazy_ref], layer_idx=5, compile_missing_fn=_compile_cb)
        self.assertEqual(compiled_calls, [("lazy_book", 5)])
        self.assertEqual(r1.books_compiled_fresh, 1)
        r2 = engine.compose_library_books([lazy_ref], layer_idx=5, compile_missing_fn=_compile_cb)
        self.assertEqual(len(compiled_calls), 1)  # Never called again on cache hit!
        self.assertEqual(r2.flop_skip_ratio, 1.0)
        self.assertEqual(float((r1.final_state - r2.final_state).abs().max().item()), 0.0)


class TestOnlineSpectralOperatorCompressor(unittest.TestCase):
    """Strict >= 0.999 spectral-energy gate, online rank learning, and needle preservation."""

    def test_spectral_gate_rejects_threshold_below_0999(self) -> None:
        with self.assertRaises(KoopmanSpectralGateError):
            SpectralCompressionConfig(energy_threshold=0.998)
        with self.assertRaises(KoopmanSpectralGateError):
            SpectralCompressionConfig(energy_threshold=0.95)
        cfg = SpectralCompressionConfig(energy_threshold=0.999)
        self.assertEqual(cfg.energy_threshold, 0.999)

    def test_cold_books_compress_learn_rank_online_and_needles_stay_full_rank(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=64)
        comp = OnlineSpectralOperatorCompressor(SpectralCompressionConfig(energy_threshold=0.999))
        h_v, d = 4, 64
        gen = torch.Generator().manual_seed(314)
        s_in = torch.randn(h_v, d, d, generator=gen)

        sketch_hits = 0
        for b_idx in range(4):
            u_k = torch.randn(h_v, 8, d, generator=gen)
            u_v = torch.randn(h_v, 8, d, generator=gen)
            k = torch.einsum("thr,hrd->thd", torch.randn(384, h_v, 8, generator=gen), u_k) + 0.005 * torch.randn(
                384, h_v, d, generator=gen
            )
            v = torch.einsum("thr,hrd->thd", torch.randn(384, h_v, 8, generator=gen), u_v) + 0.005 * torch.randn(
                384, h_v, d, generator=gen
            )
            g = torch.full((384, h_v), -0.02)
            beta = torch.full((384, h_v), 0.35)
            op, _ = scanner.compile_operator(k, v, g=g, beta=beta)

            is_needle = (b_idx == 3)
            c_op = comp.compress(op, layer_idx=5, is_needle=is_needle, seed=500 + b_idx)
            y_exact = op.apply(s_in)
            y_comp = c_op.apply(s_in)

            if is_needle:
                self.assertFalse(c_op.is_compressed)
                self.assertEqual(c_op.min_spectral_energy, 1.0)
                self.assertEqual(float((y_comp - y_exact).abs().max().item()), 0.0)
            else:
                self.assertTrue(c_op.is_compressed)
                self.assertGreater(c_op.compression_ratio, 2.5)
                self.assertGreaterEqual(c_op.min_spectral_energy, 0.999)
                rel_err = float((y_comp - y_exact).norm().item() / max(1e-12, float(y_exact.norm().item())))
                self.assertLess(rel_err, 5e-3)
                if c_op.used_online_sketch:
                    sketch_hits += 1

        self.assertGreaterEqual(sketch_hits, 2)
        stats = comp.get_learned_rank_stats()
        self.assertIn("L5_A", stats)
        self.assertIn("L5_B", stats)
        self.assertGreaterEqual(stats["L5_A"]["sketch_hits"], 2)
        self.assertGreaterEqual(stats["L5_B"]["sketch_hits"], 2)

    def test_incompressible_full_rank_matrix_falls_back_fail_closed(self) -> None:
        comp = OnlineSpectralOperatorCompressor(SpectralCompressionConfig(energy_threshold=0.999))
        gen = torch.Generator().manual_seed(99)
        # Orthogonal/isotropic random matrices have flat singular spectrum -> no low-rank shortcut
        a_full = torch.linalg.qr(torch.randn(2, 32, 32, generator=gen))[0]
        b_full = torch.linalg.qr(torch.randn(2, 32, 32, generator=gen))[0]
        op = AffineChunkOperator(a=a_full, b=b_full, num_tokens=64, chunk_size=64, num_chunks=1)
        c_op = comp.compress(op, layer_idx=1, is_needle=False)
        self.assertFalse(c_op.is_compressed)
        self.assertEqual(c_op.min_spectral_energy, 1.0)
        self.assertEqual(float((c_op.reconstruct().a - a_full).abs().max().item()), 0.0)


class TestDualSiliconBudgetsThermalPersistenceAndTamper(unittest.TestCase):
    """Dual-silicon caps, <= 75 C Spark guard, LRU eviction, NVMe spill, SHA-256 tamper rejection."""

    def test_dual_silicon_profiles_and_roofline_metrics(self) -> None:
        self.assertEqual(RTX5090_KOOPMAN_PROFILE.arch, "sm_120a")
        self.assertEqual(RTX5090_KOOPMAN_PROFILE.max_cache_bytes, RTX5090_MAX_CACHE_BYTES)
        self.assertAlmostEqual(RTX5090_KOOPMAN_PROFILE.max_cache_gib, 1.5)
        self.assertTrue(RTX5090_KOOPMAN_PROFILE.nvme_spill_enabled)
        self.assertFalse(RTX5090_KOOPMAN_PROFILE.is_unified_memory)

        self.assertEqual(SPARK_GB10_KOOPMAN_PROFILE.arch, "sm_121a")
        self.assertEqual(SPARK_GB10_KOOPMAN_PROFILE.max_cache_bytes, SPARK_GB10_MAX_CACHE_BYTES)
        self.assertAlmostEqual(SPARK_GB10_KOOPMAN_PROFILE.max_cache_gib, 12.0)
        self.assertEqual(SPARK_GB10_KOOPMAN_PROFILE.thermal_cap_c, 75.0)
        self.assertTrue(SPARK_GB10_KOOPMAN_PROFILE.is_unified_memory)

        self.assertEqual(select_koopman_silicon_profile((12, 0), 32.0), RTX5090_KOOPMAN_PROFILE)
        self.assertEqual(select_koopman_silicon_profile("sm_121a", 128.0), SPARK_GB10_KOOPMAN_PROFILE)

        roof_5090 = estimate_koopman_prefill_roofline(65536, profile=RTX5090_KOOPMAN_PROFILE)
        roof_spark = estimate_koopman_prefill_roofline(65536, profile=SPARK_GB10_KOOPMAN_PROFILE)
        self.assertEqual(roof_5090.num_chunks, 1024)
        self.assertEqual(roof_5090.parallel_tree_depth, 10)
        self.assertGreater(roof_5090.depth_reduction_vs_chunks_x, 100.0)
        self.assertGreater(roof_5090.compose_speedup_vs_prefill_x, 20.0)
        self.assertGreater(roof_spark.max_resident_fullrank_books, roof_5090.max_resident_fullrank_books)

    def test_spark_75c_thermal_guard_throttles_and_blocks_over_cap(self) -> None:
        engine = BlackwellKoopmanChunkPrefillEngine(profile=SPARK_GB10_KOOPMAN_PROFILE, chunk_size=64)
        nom = engine.check_thermal_status(68.0, enforce=True)
        self.assertEqual(nom["status"], "nominal")
        self.assertTrue(nom["background_compression_allowed"])
        self.assertEqual(nom["effective_chunk_size"], 64)

        thr = engine.check_thermal_status(73.5, enforce=True)
        self.assertEqual(thr["status"], "throttled")
        self.assertFalse(thr["background_compression_allowed"])
        self.assertEqual(thr["effective_chunk_size"], 32)

        with self.assertRaises(KoopmanThermalGuardError):
            engine.check_thermal_status(75.5, enforce=True)

        q, k, v, g, b, _ = _make_deltanet_inputs(64, h_k=1, h_v=2, d_k=16, d_v=16, seed=7)
        with self.assertRaises(KoopmanThermalGuardError):
            engine.prefill_sequence(q, k, v, g=g, beta=b, temp_c=76.0)

    def test_memory_budget_lru_eviction_and_nvme_spill_reload(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=32)
        h_v, d = 4, 32
        # Each full-rank fp32 operator pair (A, B) = 2 * 4 * 32 * 32 * 4 = 32,768 bytes
        single_op_bytes = 2 * h_v * d * d * 4
        budget_bytes = int(single_op_bytes * 2.5)  # Holds at most 2 operators!

        with tempfile.TemporaryDirectory() as td:
            # Reject budgets above profile cap
            with self.assertRaises(KoopmanCacheBudgetError):
                LibraryChunkOperatorCache(
                    profile=RTX5090_KOOPMAN_PROFILE,
                    max_memory_bytes=RTX5090_MAX_CACHE_BYTES + 1,
                )

            cache = LibraryChunkOperatorCache(
                model_fingerprint="Qwen/Qwen4-35B-A3B",
                profile=RTX5090_KOOPMAN_PROFILE,
                max_memory_bytes=budget_bytes,
                state_dir=td,
                nvme_spill=True,
            )

            ops = []
            keys = []
            for idx in range(3):
                _, k, v, g, b, _ = _make_deltanet_inputs(64, h_k=h_v, h_v=h_v, d_k=d, d_v=d, seed=200 + idx)
                op, _ = scanner.compile_operator(k, v, g=g, beta=b)
                toks = list(range(idx * 100, idx * 100 + 64))
                entry = cache.put_book_operator(book_id=f"b{idx}", token_ids=toks, layer_idx=0, operator=op)
                ops.append((op, toks))
                keys.append(entry.cache_key)
                self.assertLessEqual(cache.current_memory_bytes, budget_bytes)

                # Touch b0 right after inserting b1 so b1 becomes LRU before b2 arrives!
                if idx == 1:
                    hit0 = cache.get_book_operator_by_key(keys[0], layer_idx=0)
                    self.assertIsNotNone(hit0)

            # b1 MUST be evicted from RAM and spilled to NVMe; b0 & b2 stay resident!
            self.assertTrue(cache.contains_in_memory(keys[0]))
            self.assertFalse(cache.contains_in_memory(keys[1]))
            self.assertTrue(cache.contains_in_memory(keys[2]))
            self.assertLessEqual(cache.current_memory_bytes, budget_bytes)
            st = cache.stats()
            self.assertGreaterEqual(st["evictions"], 1)
            self.assertGreaterEqual(st["spills_to_disk"], 1)

            # Fetching b1 reloads from `<state_dir>/koopman_prefill_cache/` bit-exact!
            reloaded = cache.get_book_operator_by_key(keys[1], layer_idx=0, raise_on_tamper=True)
            self.assertIsNotNone(reloaded)
            assert reloaded is not None
            self.assertEqual(cache.disk_reloads, 1)
            self.assertEqual(float((reloaded.to_dense_operator().a - ops[1][0].a).abs().max().item()), 0.0)
            self.assertEqual(float((reloaded.to_dense_operator().b - ops[1][0].b).abs().max().item()), 0.0)
            self.assertLessEqual(cache.current_memory_bytes, budget_bytes)

            # Oversized entry alone exceeding tight budget fails closed
            tiny_cache = LibraryChunkOperatorCache(
                profile=RTX5090_KOOPMAN_PROFILE,
                max_memory_bytes=single_op_bytes // 2,
            )
            with self.assertRaises(KoopmanCacheBudgetError):
                tiny_cache.put_book_operator(book_id="too_big", token_ids=ops[0][1], layer_idx=0, operator=ops[0][0])

    def test_sha256_tamper_rejection_and_atomic_disk_store(self) -> None:
        scanner = AssociativeDeltaNetChunkScanner(chunk_size=32)
        h_v, d = 2, 32
        _, k, v, g, b, _ = _make_deltanet_inputs(64, h_k=h_v, h_v=h_v, d_k=d, d_v=d, seed=808)
        op, _ = scanner.compile_operator(k, v, g=g, beta=b)
        toks = list(range(500, 564))

        with tempfile.TemporaryDirectory() as td:
            cache = LibraryChunkOperatorCache(
                model_fingerprint="Qwen/Qwen4-35B-A3B",
                profile=SPARK_GB10_KOOPMAN_PROFILE,
                state_dir=td,
                nvme_spill=True,
            )
            entry = cache.put_book_operator(
                book_id="vault_book",
                token_ids=toks,
                layer_idx=4,
                operator=op,
                persist_to_disk=True,
            )
            cache_dir = Path(td) / CACHE_SUBDIR_NAME
            pt_path = cache_dir / f"{entry.cache_key}.pt"
            mf_path = cache_dir / f"{entry.cache_key}.manifest.json"
            self.assertTrue(pt_path.is_file())
            self.assertTrue(mf_path.is_file())
            # No leftover atomic temp files
            self.assertEqual(list(cache_dir.glob(".*.tmp")), [])

            store = KoopmanDiskOperatorStore(td)
            doc = store.verify_entry(entry.cache_key, expected_model_fingerprint="Qwen/Qwen4-35B-A3B", expected_layer_idx=4)
            self.assertEqual(doc["schema"], MANIFEST_SCHEMA)
            loaded = store.load_operator(entry.cache_key, expected_model_fingerprint="Qwen/Qwen4-35B-A3B", expected_layer_idx=4)
            self.assertEqual(float((loaded.to_dense_operator().a - op.a).abs().max().item()), 0.0)

            orig_pt = pt_path.read_bytes()
            orig_mf = mf_path.read_bytes()

            # 1. Wrong model fingerprint / layer rejected fail-closed
            with self.assertRaises(KoopmanIntegrityError):
                store.verify_entry(entry.cache_key, expected_model_fingerprint="other/model")
            with self.assertRaises(KoopmanIntegrityError):
                store.verify_entry(entry.cache_key, expected_layer_idx=9)

            # 2. 1-byte flip in payload `.pt` rejected by SHA-256!
            flipped = bytearray(orig_pt)
            flipped[len(flipped) // 2] ^= 0xFF
            pt_path.write_bytes(bytes(flipped))
            with self.assertRaises(KoopmanIntegrityError):
                store.load_operator(entry.cache_key)

            # Also verify LibraryChunkOperatorCache rejects tampered disk entry on fresh cache instance
            fresh_cache = LibraryChunkOperatorCache(
                model_fingerprint="Qwen/Qwen4-35B-A3B",
                profile=SPARK_GB10_KOOPMAN_PROFILE,
                state_dir=td,
            )
            self.assertIsNone(
                fresh_cache.get_book_operator_by_key(entry.cache_key, layer_idx=4, raise_on_tamper=False)
            )
            self.assertEqual(fresh_cache.tamper_rejections, 1)
            with self.assertRaises(KoopmanIntegrityError):
                fresh_cache.get_book_operator_by_key(entry.cache_key, layer_idx=4, raise_on_tamper=True)

            # 3. Payload truncation rejected
            pt_path.write_bytes(orig_pt[:-5])
            with self.assertRaises(KoopmanIntegrityError):
                store.verify_entry(entry.cache_key)
            pt_path.write_bytes(orig_pt)

            # 4. Manifest metadata tampering rejected
            tampered_doc = json.loads(orig_mf.decode("utf-8"))
            tampered_doc["book_id"] = "evil_book"
            mf_path.write_text(json.dumps(tampered_doc), encoding="utf-8")
            with self.assertRaises(KoopmanIntegrityError):
                store.verify_entry(entry.cache_key)
            mf_path.write_bytes(orig_mf)

            # 5. Deleting payload while leaving manifest triggers tamper rejection (not silent miss)
            pt_path.unlink()
            self.assertTrue(store.has_entry(entry.cache_key))
            with self.assertRaises(KoopmanIntegrityError):
                fresh_cache.get_book_operator_by_key(entry.cache_key, layer_idx=4, raise_on_tamper=True)

            # 6. Path traversal key rejected
            with self.assertRaises(KoopmanIntegrityError):
                store.verify_entry("../escape")

            # 7. Compressed spectral low-rank operator roundtrips atomically through disk store!
            gen = torch.Generator().manual_seed(404)
            u_k = torch.randn(h_v, 4, d, generator=gen)
            u_v = torch.randn(h_v, 4, d, generator=gen)
            k_lr = torch.einsum("thr,hrd->thd", torch.randn(192, h_v, 4, generator=gen), u_k)
            v_lr = torch.einsum("thr,hrd->thd", torch.randn(192, h_v, 4, generator=gen), u_v)
            op_lr, _ = scanner.compile_operator(
                k_lr, v_lr, g=torch.full((192, h_v), -0.02), beta=torch.full((192, h_v), 0.4)
            )
            lr_entry = cache.put_book_operator(
                book_id="cold_book_lr",
                token_ids=list(range(192)),
                layer_idx=6,
                operator=op_lr,
                is_needle=False,
                compress=True,
                persist_to_disk=True,
            )
            self.assertTrue(lr_entry.is_compressed)
            lr_loaded = store.load_operator(lr_entry.cache_key, expected_layer_idx=6)
            self.assertTrue(lr_loaded.is_compressed)
            self.assertEqual(
                float((lr_loaded.to_dense_operator().a - lr_entry.to_dense_operator().a).abs().max().item()),
                0.0,
            )


class TestHygieneAndLazyImports(unittest.TestCase):
    """Strict LF (CR=0), fresh-subprocess lazy torch/triton imports, 0 unregistered HELIX_* tokens."""

    def test_fresh_subprocess_strictly_lazy_torch_and_triton_imports(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_koopman_chunk_prefill as m\n"
            "_ = m.RTX5090_KOOPMAN_PROFILE.to_dict()\n"
            "_ = m.SPARK_GB10_KOOPMAN_PROFILE.to_dict()\n"
            "_ = m.estimate_koopman_prefill_roofline(65536).to_dict()\n"
            "_ = m.compute_book_merkle_key('b', [1, 2, 3, 4], 0, 'Qwen/Qwen4-35B-A3B')\n"
            "leaked = [k for k in ('torch', 'triton', 'scipy', 'transformers') if k in sys.modules]\n"
            "assert not leaked, f'Heavy modules leaked at import: {leaked}'\n"
            "print('LAZY_KOOPMAN_OK')\n"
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
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("LAZY_KOOPMAN_OK", proc.stdout)

        # AST verification: zero top-level imports of heavy libraries in the module itself
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        forbidden = {"torch", "triton", "numpy", "scipy", "transformers"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}; strict LF required")
        src = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", src)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens in {MODULE_PATH.name}: {tokens}")


if __name__ == "__main__":
    unittest.main()
