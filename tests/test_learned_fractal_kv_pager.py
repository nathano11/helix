"""Wave 37D Quantitative Proof & Fail-Closed Tests for `qwen_learning/learned_fractal_kv_pager.py`.

Covers:
  1. Dual-silicon hardware profiles (`RTX5090_KV_PAGER_PROFILE` sm_120a <= 2.0 GiB / 256 pages,
     `SPARK_GB10_KV_PAGER_PROFILE` sm_121a <= 16.0 GiB / 2048 pages / <= 75 C thermal guard),
     fail-closed `KVBudgetExceededError`, and latency collapse projections.
  2. Online Fixed-Share Hedge `AttentionEntropyPagePredictor`: deterministic SimHash64 cosine
     preservation, online expert specialization across semantic/stride/Markov regimes, and
     non-stationary regime shift tracking.
  3. `CUDAGraph`-safe `StaticGraphKVPageTable` & `DoubleBufferedDMARing`: strict `data_ptr()`
     invariance across RTX 5090 and DGX Spark allocations, concurrent async double-buffered DMA
     overlap, and mixed KV / DeltaNet / Koopman spectral summary round-trips.
  4. Zero-recall-loss automatic needle pinning across `10,000,000,000` virtual token coordinates
     under adversarial distractor thrashing (`100%` exact byte-for-byte needle recall).
  5. Fail-closed SHA-256 corrupt-page rejection on cold RAM, 4 KiB-aligned NVMe files, truncation,
     cross-page swaps, and async DMA staging (never corrupting static GPU slots).
  6. Quantitative `1B-10B` benchmarks vs static LRU & FIFO proving `>= 90%` predictive hit rate
     on multi-needle, long-book, and coding workloads, `100%` exact needle recall, strict
     `data_ptr()` invariance, and `< 0.5 ms` p99 lookup latency (including 10,000-page `O(1)` test).
  7. Fresh-subprocess lazy `torch`/`numpy`/`triton` import check, strict LF (`CR=0`), and zero
     unregistered environment switches.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import qwen_learning.learned_fractal_kv_pager as pager_mod
from qwen_learning.learned_fractal_kv_pager import (
    AttentionEntropyPagePredictor,
    ChecksummedColdPageStore,
    CorruptPageIntegrityError,
    DoubleBufferedDMARing,
    EXPERT_NAMES,
    KVBudgetExceededError,
    KVPagerError,
    LearnedFractalKVPager,
    LearnedFractalKVPagerConfig,
    PAGE_ALIGNMENT_BYTES,
    PAGE_KIND_DELTANET,
    PAGE_KIND_KOOPMAN,
    PAGE_KIND_KV,
    PointerInvarianceError,
    PredictorConfig,
    RTX5090_KV_PAGER_PROFILE,
    SPARK_GB10_KV_PAGER_PROFILE,
    StaticFIFOPager,
    StaticGraphKVPageTable,
    StaticLRUPager,
    TEN_BILLION_CONTEXT_TOKENS,
    TIER_L1_PINNED_NEEDLE,
    benchmark_pager_vs_baselines,
    compute_page_sha256,
    compute_simhash64,
    estimate_pager_latency_profile,
    generate_coding_callgraph_workload,
    generate_long_book_workload,
    generate_multi_needle_10b_workload,
    select_kv_pager_profile,
    simhash64_similarity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSiliconProfilesAndBudgets(unittest.TestCase):
    def test_rtx5090_and_spark_profiles_match_wave37d_specs(self):
        # RTX 5090 sm_120a: <= 2.0 GiB GDDR7 KV cache, 256 active pages, discrete pinned DMA
        p5090 = RTX5090_KV_PAGER_PROFILE
        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(p5090.max_kv_cache_bytes, 2 * (1024 ** 3))
        self.assertEqual(p5090.max_active_pages, 256)
        self.assertFalse(p5090.zero_copy_unified)
        self.assertEqual(p5090.dma_ring_slots, 2)
        self.assertTrue(32 <= p5090.prefetch_window_tokens <= 64)

        # DGX Spark sm_121a: <= 16.0 GiB zero-copy unified KV cache, 2048 active pages, <= 75 C
        pspark = SPARK_GB10_KV_PAGER_PROFILE
        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(pspark.max_kv_cache_bytes, 16 * (1024 ** 3))
        self.assertEqual(pspark.max_active_pages, 2048)
        self.assertTrue(pspark.zero_copy_unified)
        self.assertLessEqual(pspark.thermal_cap_c, 75.0)
        self.assertEqual(pspark.dma_ring_slots, 2)
        self.assertTrue(32 <= pspark.prefetch_window_tokens <= 64)

        self.assertEqual(select_kv_pager_profile("5090"), p5090)
        self.assertEqual(select_kv_pager_profile("sm_120a"), p5090)
        self.assertEqual(select_kv_pager_profile("spark"), pspark)
        self.assertEqual(select_kv_pager_profile("sm_121a"), pspark)
        self.assertIn(select_kv_pager_profile("auto"), (p5090, pspark))
        with self.assertRaises(ValueError):
            select_kv_pager_profile("unknown_gpu_xyz")

    def test_fail_closed_kv_budget_guards_for_5090_and_spark(self):
        # Active page count overflow rejected fail-closed
        with self.assertRaises(KVBudgetExceededError):
            StaticGraphKVPageTable(profile=RTX5090_KV_PAGER_PROFILE, max_active_pages=257, page_payload_bytes=64)
        with self.assertRaises(KVBudgetExceededError):
            StaticGraphKVPageTable(profile=SPARK_GB10_KV_PAGER_PROFILE, max_active_pages=2049, page_payload_bytes=64)

        # Analytical memory budget overflow (> 2.0 GiB on 5090, > 16.0 GiB on Spark) rejected fail-closed
        with self.assertRaises(KVBudgetExceededError):
            StaticGraphKVPageTable(
                profile=RTX5090_KV_PAGER_PROFILE,
                max_active_pages=256,
                page_payload_bytes=256,
                analytical_bytes_per_page=10 * 1024 * 1024,  # 2.5 GiB > 2.0 GiB!
            )
        with self.assertRaises(KVBudgetExceededError):
            StaticGraphKVPageTable(
                profile=SPARK_GB10_KV_PAGER_PROFILE,
                max_active_pages=2048,
                page_payload_bytes=256,
                analytical_bytes_per_page=10 * 1024 * 1024,  # 20 GiB > 16.0 GiB!
            )

        # Realistic Qwen4 10-layer BF16 64-token pages (1.25 MiB/page) fit cleanly on BOTH
        t5090 = StaticGraphKVPageTable(
            profile=RTX5090_KV_PAGER_PROFILE,
            max_active_pages=256,
            page_payload_bytes=256,
            analytical_bytes_per_page=1_310_720,  # 320 MiB <= 2.0 GiB
        )
        tspark = StaticGraphKVPageTable(
            profile=SPARK_GB10_KV_PAGER_PROFILE,
            max_active_pages=2048,
            page_payload_bytes=256,
            analytical_bytes_per_page=1_310_720,  # 2.5 GiB <= 16.0 GiB
        )
        self.assertTrue(t5090.assert_pointer_invariance())
        self.assertTrue(tspark.assert_pointer_invariance())

    def test_spark_thermal_guard_enforces_75c_cap(self):
        cfg = LearnedFractalKVPagerConfig(
            profile=SPARK_GB10_KV_PAGER_PROFILE,
            max_active_pages=32,
            l1_pinned_needle_slots=8,
            page_payload_bytes=128,
            async_dma=False,
        )
        with LearnedFractalKVPager(cfg) as pager:
            for pid in range(10):
                pager.ingest_page(pid, bytes([pid % 256]) * 128, salience_score=0.2)

            cool = pager.update_thermal_state(68.0)
            self.assertFalse(cool["throttled"])
            self.assertEqual(cool["effective_prefetch_depth"], SPARK_GB10_KV_PAGER_PROFILE.prefetch_depth)

            warm = pager.update_thermal_state(73.0)
            self.assertTrue(warm["throttled"])
            self.assertFalse(warm["prefetch_paused"])
            self.assertLess(warm["effective_prefetch_depth"], SPARK_GB10_KV_PAGER_PROFILE.prefetch_depth)

            hot = pager.update_thermal_state(76.0)
            self.assertTrue(hot["throttled"])
            self.assertTrue(hot["prefetch_paused"])
            self.assertEqual(hot["effective_prefetch_depth"], 0)
            # Speculative prefetch pauses at > 75 C while demand reads still succeed cleanly
            self.assertEqual(pager.prefetch_ahead(current_page_id=0, wait=True), [])
            res = pager.access_page(0, auto_prefetch=True, sync_prefetch=True)
            self.assertEqual(res.payload_bytes, bytes([0]) * 128)

            # Cooling back below throttle resumes full prefetch depth
            resumed = pager.update_thermal_state(69.0)
            self.assertFalse(resumed["throttled"])
            self.assertEqual(resumed["effective_prefetch_depth"], SPARK_GB10_KV_PAGER_PROFILE.prefetch_depth)

    def test_latency_profile_collapses_cold_restore_stall(self):
        est_5090 = estimate_pager_latency_profile(RTX5090_KV_PAGER_PROFILE, hit_rate=0.96)
        est_spark = estimate_pager_latency_profile(SPARK_GB10_KV_PAGER_PROFILE, hit_rate=0.96)
        self.assertGreater(est_5090["stall_reduction_x"], 100.0)
        self.assertGreater(est_spark["stall_reduction_x"], 100.0)
        self.assertTrue(est_5090["cuda_graph_safe"])
        self.assertTrue(est_spark["zero_copy_unified"])


class TestOnlineHedgePredictor(unittest.TestCase):
    def test_simhash64_preserves_cosine_proximity_and_rejects_nonfinite(self):
        base = [math.sin(0.37 * i + 1.0) for i in range(32)]
        near = [b + (0.04 if i % 2 == 0 else -0.04) for i, b in enumerate(base)]
        opposite = [-b for b in base]

        h_base = compute_simhash64(base)
        h_near = compute_simhash64(near)
        h_opp = compute_simhash64(opposite)

        self.assertEqual(h_base, compute_simhash64(base))
        self.assertGreaterEqual(simhash64_similarity(h_base, h_near), 0.85)
        self.assertLessEqual(simhash64_similarity(h_base, h_opp), 0.05)

        with self.assertRaises(ValueError):
            compute_simhash64([1.0, float("nan"), 0.5])
        with self.assertRaises(ValueError):
            compute_simhash64([1.0, float("inf"), 0.5])

    def test_fixed_share_hedge_tracks_nonstationary_regime_shifts(self):
        pred = AttentionEntropyPagePredictor(PredictorConfig(hedge_eta=0.65, fixed_share_alpha=0.04))

        # Register 40 sequential pages with diverse hashes (so pure stride drives Phase 1)
        for p in range(1000, 1040):
            vec = [math.sin(0.73 * p + 0.41 * i) for i in range(16)]
            pred.register_page(p, query_centroid_hash=compute_simhash64(vec))

        # Register 6 non-contiguous call-graph pages with orthogonal hashes (Phase 2: Markov)
        callgraph = [5_000_000, 9_123_456, 2_345_678, 17_890_123, 4_567_890, 11_111_111]
        for idx, p in enumerate(callgraph):
            vec = [1.0 if i == (idx % 16) else 0.0 for i in range(16)]
            pred.register_page(p, query_centroid_hash=compute_simhash64(vec))

        # Register 36 non-contiguous semantic-topic pages sharing one topic centroid (Phase 3: SimHash64)
        topic_base = [math.cos(0.55 * i + 0.2) for i in range(16)]
        topic_pages = [30_000_000 + k * 7919 for k in range(36)]
        for k, p in enumerate(topic_pages):
            vec = [b + (0.03 if (i + k) % 2 == 0 else -0.03) for i, b in enumerate(topic_base)]
            pred.register_page(p, query_centroid_hash=compute_simhash64(vec))

        # Phase 1: pure sequential book reading -> koopman_stride must dominate
        for p in range(1000, 1035):
            pred.observe_access(p, attention_mass=0.1, attention_entropy=0.5)
        w1 = pred.get_weights()
        self.assertAlmostEqual(sum(w1.values()), 1.0, places=6)
        self.assertEqual(max(w1, key=w1.__getitem__), "koopman_stride")
        self.assertGreater(w1["koopman_stride"], 0.60)

        # Phase 2: abrupt shift to non-contiguous cyclic call-graph -> co_retrieval_markov must take over!
        for _ in range(10):
            for p in callgraph:
                pred.observe_access(p, attention_mass=0.1, attention_entropy=0.8)
        w2 = pred.get_weights()
        self.assertAlmostEqual(sum(w2.values()), 1.0, places=6)
        self.assertEqual(max(w2, key=w2.__getitem__), "co_retrieval_markov")
        self.assertGreater(w2["co_retrieval_markov"], 0.60)

        # Phase 3: abrupt shift to first-visit non-contiguous semantic-topic pages -> semantic_topic takes over!
        q_topic = compute_simhash64(topic_base)
        for p in topic_pages:
            pred.observe_access(p, attention_mass=0.1, attention_entropy=0.7, query_hash=q_topic)
        w3 = pred.get_weights()
        self.assertAlmostEqual(sum(w3.values()), 1.0, places=6)
        self.assertEqual(max(w3, key=w3.__getitem__), "semantic_topic")
        self.assertGreater(w3["semantic_topic"], 0.60)
        for name in EXPERT_NAMES:
            self.assertGreater(w3[name], 0.0)


class TestCUDAGraphStaticPageTableAndDMARing(unittest.TestCase):
    def test_static_data_ptr_invariance_on_5090_and_spark_profiles(self):
        for profile, active_cap in (
            (RTX5090_KV_PAGER_PROFILE, 256),
            (SPARK_GB10_KV_PAGER_PROFILE, 2048),
        ):
            with self.subTest(arch=profile.arch):
                cfg = LearnedFractalKVPagerConfig(
                    profile=profile,
                    max_active_pages=active_cap,
                    page_payload_bytes=128,
                    koopman_summary_dim=8,
                    async_dma=False,
                )
                with LearnedFractalKVPager(cfg) as pager:
                    init_table_ptrs = pager.page_table.buffer_pointers()
                    init_ring_ptrs = pager.dma_ring.ring_buffer_pointers()

                    self.assertEqual(tuple(pager.page_table.page_slot_ids.shape), (active_cap,))
                    self.assertEqual(tuple(pager.page_table.page_valid_mask.shape), (active_cap,))

                    # Exercise inserts, needles, evictions, DMA commits, and reset
                    total_pages = min(active_cap + 64, 420) if active_cap == 256 else active_cap + 48
                    for i in range(total_pages):
                        vpid = i * 71_111
                        summary = [float((i + j) % 13) * 0.1 for j in range(8)]
                        pager.ingest_page(
                            vpid,
                            bytes([(i + b) & 0xFF for b in range(128)]),
                            koopman_summary=summary,
                            is_needle=(i < 4),
                            page_kind=(
                                PAGE_KIND_KOOPMAN
                                if i % 3 == 0
                                else (PAGE_KIND_DELTANET if i % 3 == 1 else PAGE_KIND_KV)
                            ),
                        )

                    for i in range(total_pages):
                        vpid = i * 71_111
                        res = pager.access_page(vpid, auto_prefetch=True, sync_prefetch=True)
                        self.assertEqual(res.payload_bytes, bytes([(i + b) & 0xFF for b in range(128)]))

                    self.assertEqual(pager.page_table.buffer_pointers(), init_table_ptrs)
                    self.assertEqual(pager.dma_ring.ring_buffer_pointers(), init_ring_ptrs)
                    self.assertTrue(pager.assert_cuda_graph_invariants()["pointer_invariant"])

                    # In-place reset also preserves every single data_ptr()
                    pager.page_table.reset_inplace()
                    self.assertEqual(pager.page_table.buffer_pointers(), init_table_ptrs)
                    self.assertTrue(pager.page_table.assert_pointer_invariance())

    def test_pointer_invariance_guard_fails_closed_if_buffer_reallocated(self):
        import torch

        table = StaticGraphKVPageTable(profile=RTX5090_KV_PAGER_PROFILE, max_active_pages=16, page_payload_bytes=64)
        self.assertTrue(table.assert_pointer_invariance())
        # Simulate accidental out-of-place reallocation
        table.page_slot_ids = torch.full((16,), -1, dtype=torch.int64)
        with self.assertRaises(PointerInvarianceError):
            table.assert_pointer_invariance()

    def test_real_async_double_buffered_dma_overlap_and_koopman_summary_roundtrip(self):
        cfg = LearnedFractalKVPagerConfig(
            profile=RTX5090_KV_PAGER_PROFILE,
            max_active_pages=24,
            l1_pinned_needle_slots=4,
            page_payload_bytes=256,
            koopman_summary_dim=8,
            async_dma=True,
        )
        with LearnedFractalKVPager(cfg) as pager:
            init_ptrs = pager.assert_cuda_graph_invariants()
            for pid in range(10_000, 10_060):
                payload = bytes([(pid + k) & 0xFF for k in range(256)])
                summary = [float(pid - 10_000) + 0.1 * j for j in range(8)]
                pager.ingest_page(
                    pid,
                    payload,
                    koopman_summary=summary,
                    page_kind=PAGE_KIND_KOOPMAN,
                )

            # Prime sequential reading with simulated ~1.5 ms GPU compute window so async DMA lands ahead
            for pid in range(10_000, 10_045):
                res = pager.access_page(pid, auto_prefetch=True, sync_prefetch=False)
                expected_payload = bytes([(pid + k) & 0xFF for k in range(256)])
                self.assertEqual(res.payload_bytes, expected_payload)
                # Verify Koopman spectral summary landed accurately in static slot
                got_summary = pager.page_table.koopman_summary_pool[res.slot_idx].tolist()
                expected_summary = [float(pid - 10_000) + 0.1 * j for j in range(8)]
                for a, b in zip(got_summary, expected_summary):
                    self.assertAlmostEqual(a, b, places=4)
                time.sleep(0.0015)

            telem = pager.get_pager_telemetry()
            self.assertGreater(telem["dma_batches_submitted"], 10)
            self.assertGreater(telem["dma_pages_committed"], 20)
            self.assertGreater(telem["prefetch_hits"], 25)
            self.assertGreaterEqual(telem["hit_rate"], 0.85)
            self.assertEqual(pager.assert_cuda_graph_invariants(), init_ptrs)


class TestZeroRecallLossNeedlePinning10B(unittest.TestCase):
    def test_100_percent_needle_recall_across_10b_coordinates_under_adversarial_thrashing(self):
        cfg = LearnedFractalKVPagerConfig(
            profile=RTX5090_KV_PAGER_PROFILE,
            max_active_pages=32,
            l1_pinned_needle_slots=12,
            page_payload_bytes=256,
            koopman_summary_dim=8,
            async_dma=False,
        )
        page_tokens = cfg.profile.page_size_tokens
        # 16 needles spanning [0 .. 9,999,999,936] (12 explicit/L1 + 4 overflow/auto-promoted)
        needle_coords = [
            int(round((i / 15.0) * (TEN_BILLION_CONTEXT_TOKENS - page_tokens)))
            for i in range(16)
        ]
        needle_payloads: dict[int, bytes] = {}

        with LearnedFractalKVPager(cfg) as pager:
            for idx, vcoord in enumerate(needle_coords):
                pid = vcoord // page_tokens
                payload = (f"NEEDLE-{idx:02d}-COORD-{vcoord:011d}-".encode("ascii") * 10)[:256]
                needle_payloads[pid] = payload
                if idx < 10:
                    # Explicit high-salience needle at ingest -> immediately pinned in L1
                    info = pager.ingest_page(
                        pid,
                        payload,
                        virtual_token_start=vcoord,
                        salience_score=0.95,
                        attention_entropy=3.5,
                        is_needle=True,
                    )
                    self.assertEqual(info["pinned_tier"], "L1")
                elif idx < 12:
                    # Auto-promoted via high attention-mass + entropy spike during live access
                    pager.ingest_page(pid, payload, virtual_token_start=vcoord, salience_score=0.1, is_needle=False)
                    res = pager.access_page(pid, attention_mass=0.72, attention_entropy=3.4, auto_prefetch=False)
                    self.assertTrue(res.needle_pinned)
                    self.assertTrue(bool(pager.page_table.page_pinned_mask[res.slot_idx].item()))
                    self.assertEqual(int(pager.page_table.page_tier_ids[res.slot_idx].item()), TIER_L1_PINNED_NEEDLE)
                else:
                    # Overflow needles beyond L1 cap (12) lock cleanly into L2 priority registry
                    info = pager.ingest_page(
                        pid,
                        payload,
                        virtual_token_start=vcoord,
                        salience_score=0.98,
                        is_needle=True,
                    )
                    self.assertEqual(info["pinned_tier"], "L2")

            l1_pinned_before = {
                int(pager.page_table.page_slot_ids[s].item())
                for s in range(pager.page_table.max_active_pages)
                if bool(pager.page_table.page_pinned_mask[s].item())
            }
            self.assertEqual(len(l1_pinned_before), 12)

            # Attempting to evict/invalidate any L1 pinned slot must fail closed!
            pinned_slot = pager.lookup_slot(next(iter(l1_pinned_before)))
            assert pinned_slot is not None
            with self.assertRaises(KVPagerError):
                pager.page_table.invalidate_slot(pinned_slot)

            # Flood with 400 cold distractors (> 12x active page capacity!)
            for d in range(400):
                dpid = 500_000 + d * 131
                dpayload = bytes([(d + b) & 0xFF for b in range(256)])
                pager.ingest_page(dpid, dpayload, salience_score=0.05, attention_entropy=0.3, is_needle=False)
                pager.access_page(dpid, attention_mass=0.04, attention_entropy=0.3, auto_prefetch=True, sync_prefetch=True)

            # Verify ZERO L1 needles were evicted during the entire distractor flood!
            l1_pinned_after = {
                int(pager.page_table.page_slot_ids[s].item())
                for s in range(pager.page_table.max_active_pages)
                if bool(pager.page_table.page_pinned_mask[s].item())
            }
            self.assertEqual(l1_pinned_after, l1_pinned_before)

            # Verify 100.0% (16/16) byte-exact needle recall across 0..10,000,000,000 virtual coordinates!
            for pid, expected in needle_payloads.items():
                self.assertEqual(pager.retrieve_needle(pid), expected)
                if pid in l1_pinned_before:
                    res = pager.access_page(pid, auto_prefetch=False)
                    self.assertTrue(res.hit)
                    self.assertEqual(res.payload_bytes, expected)

            self.assertTrue(pager.assert_cuda_graph_invariants()["pointer_invariant"])


class TestFailClosedSHA256Integrity(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp(prefix="helix-kv-pager-")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_corrupt_cold_ram_page_rejected_fail_closed_without_touching_gpu_table(self):
        cfg = LearnedFractalKVPagerConfig(
            profile=RTX5090_KV_PAGER_PROFILE,
            max_active_pages=16,
            l1_pinned_needle_slots=4,
            page_payload_bytes=256,
            async_dma=False,
        )
        with LearnedFractalKVPager(cfg) as pager:
            good_payload = bytes(range(256))
            pager.ingest_page(42, good_payload, virtual_token_start=42 * 64)
            ptrs_before = pager.page_table.buffer_pointers()
            active_before = pager.page_table.active_count()

            # Flip 1 single bit in cold RAM storage
            pager.cold_store._ram_payloads[42][137] ^= 0x01

            with self.assertRaises(CorruptPageIntegrityError):
                pager.access_page(42, auto_prefetch=False)

            # GPU static page table must remain untouched & pointer-invariant!
            self.assertIsNone(pager.lookup_slot(42))
            self.assertEqual(pager.page_table.active_count(), active_before)
            self.assertEqual(pager.page_table.buffer_pointers(), ptrs_before)
            self.assertEqual(pager.cold_store.integrity_failures, 1)

    def test_corrupt_nvme_page_bitflip_truncation_swap_and_dma_rejection(self):
        nvme_path = Path(self.tmpdir) / "cold_kv_10b.bin"
        cfg = LearnedFractalKVPagerConfig(
            profile=RTX5090_KV_PAGER_PROFILE,
            max_active_pages=16,
            l1_pinned_needle_slots=4,
            page_payload_bytes=512,
            koopman_summary_dim=8,
            nvme_backing_path=nvme_path,
            async_dma=False,
        )
        with LearnedFractalKVPager(cfg) as pager:
            self.assertEqual(pager.cold_store.nvme_stride_bytes % PAGE_ALIGNMENT_BYTES, 0)
            p100 = bytes([(100 + i) & 0xFF for i in range(512)])
            p101 = bytes([(200 + i) & 0xFF for i in range(512)])
            p102 = bytes([(55 + i) & 0xFF for i in range(512)])
            pager.ingest_page(100, p100, koopman_summary=[1.0] * 8, cold_tier="nvme")
            pager.ingest_page(101, p101, koopman_summary=[2.0] * 8, cold_tier="nvme")
            pager.ingest_page(102, p102, koopman_summary=[3.0] * 8, cold_tier="nvme")

            # Clean NVMe read succeeds byte-exact
            res100 = pager.access_page(100, auto_prefetch=False)
            self.assertEqual(res100.payload_bytes, p100)

            # Corrupt 1 bit inside NVMe payload of page 101 directly on disk
            rec101 = pager.cold_store.get_record(101)
            assert rec101 is not None and rec101.file_offset is not None
            with open(nvme_path, "r+b") as fh:
                fh.seek(rec101.file_offset + 64 + 17)
                orig = fh.read(1)
                fh.seek(rec101.file_offset + 64 + 17)
                fh.write(bytes([orig[0] ^ 0x80]))

            # Async/sync DMA prefetch rejects corrupt page 101 while staging clean sibling page 102!
            pager.dma_ring.submit_prefetch_batch([101, 102], pager.cold_store, wait=True)
            committed = pager.drain_prefetch_ring(wait=True)
            self.assertNotIn(101, committed)
            self.assertIn(102, committed)
            self.assertIsNone(pager.lookup_slot(101))
            self.assertIsNotNone(pager.lookup_slot(102))
            self.assertGreaterEqual(pager.dma_ring.integrity_rejections, 1)

            # Direct demand access of corrupt NVMe page 101 raises CorruptPageIntegrityError
            with self.assertRaises(CorruptPageIntegrityError):
                pager.access_page(101, auto_prefetch=False)

            # Cross-page payload swap test: copy page 102's entire valid frame onto page 101's offset
            rec102 = pager.cold_store.get_record(102)
            assert rec102 is not None and rec102.file_offset is not None
            with open(nvme_path, "r+b") as fh:
                fh.seek(rec102.file_offset)
                valid_102_frame = fh.read(pager.cold_store.nvme_stride_bytes)
                fh.seek(rec101.file_offset)
                fh.write(valid_102_frame)
            with self.assertRaises(CorruptPageIntegrityError):
                pager.cold_store.read_verified_page(101)

            # Truncation test: truncate file before page 102's end
            with open(nvme_path, "r+b") as fh:
                fh.truncate(rec102.file_offset + 32)
            with self.assertRaises(CorruptPageIntegrityError):
                pager.cold_store.read_verified_page(102)

            self.assertTrue(pager.assert_cuda_graph_invariants()["pointer_invariant"])


class TestQuantitativeBenchmarks1BTo10B(unittest.TestCase):
    def test_multi_needle_10b_workload_beats_lru_and_fifo_above_90pct(self):
        wl = generate_multi_needle_10b_workload()
        self.assertGreaterEqual(wl.max_virtual_token_coord, TEN_BILLION_CONTEXT_TOKENS - 64)
        res = benchmark_pager_vs_baselines(wl, active_page_capacity=32, l1_pinned_needle_slots=12)

        self.assertGreaterEqual(res["learned_pager_hit_rate"], 0.90)
        self.assertGreater(res["learned_pager_hit_rate"], res["lru_hit_rate"] + 0.25)
        self.assertGreater(res["learned_pager_hit_rate"], res["fifo_hit_rate"] + 0.25)
        self.assertEqual(res["needle_recall"], 1.0)
        self.assertTrue(res["pointer_invariant"])
        self.assertLess(res["p99_lookup_ms"], 0.5)
        self.assertEqual(res["integrity_failures"], 0)
        self.assertGreater(res["prefetch_hits"], 100)
        # Hedge must have learned semantic_topic as top expert on non-contiguous multi-topic jumps
        self.assertEqual(max(res["hedge_weights"], key=res["hedge_weights"].__getitem__), "semantic_topic")

    def test_long_book_10b_workload_beats_lru_and_fifo_above_90pct(self):
        wl = generate_long_book_workload()
        self.assertGreater(wl.max_virtual_token_coord, 9_000_000_000)
        res = benchmark_pager_vs_baselines(wl, active_page_capacity=32, l1_pinned_needle_slots=10)

        self.assertGreaterEqual(res["learned_pager_hit_rate"], 0.90)
        self.assertGreater(res["learned_pager_hit_rate"], res["lru_hit_rate"] + 0.50)
        self.assertGreater(res["learned_pager_hit_rate"], res["fifo_hit_rate"] + 0.50)
        self.assertEqual(res["needle_recall"], 1.0)
        self.assertTrue(res["pointer_invariant"])
        self.assertLess(res["p99_lookup_ms"], 0.5)
        self.assertEqual(max(res["hedge_weights"], key=res["hedge_weights"].__getitem__), "koopman_stride")

    def test_coding_callgraph_10b_workload_beats_lru_and_fifo_above_90pct(self):
        wl = generate_coding_callgraph_workload()
        self.assertGreater(wl.max_virtual_token_coord, 9_000_000_000)
        # Even from cold start (warmup_steps=0!), online Hedge + Markov clears >= 90%
        res_cold = benchmark_pager_vs_baselines(wl, active_page_capacity=32, l1_pinned_needle_slots=10, warmup_steps=0)
        self.assertGreaterEqual(res_cold["learned_pager_hit_rate"], 0.90)
        self.assertGreater(res_cold["learned_pager_hit_rate"], res_cold["lru_hit_rate"] + 0.50)
        self.assertGreater(res_cold["learned_pager_hit_rate"], res_cold["fifo_hit_rate"] + 0.50)
        self.assertEqual(res_cold["needle_recall"], 1.0)
        self.assertTrue(res_cold["pointer_invariant"])
        self.assertLess(res_cold["p99_lookup_ms"], 0.5)
        self.assertEqual(max(res_cold["hedge_weights"], key=res_cold["hedge_weights"].__getitem__), "co_retrieval_markov")

    def test_o1_lookup_p99_under_0_5ms_at_10000_virtual_pages(self):
        cfg = LearnedFractalKVPagerConfig(
            profile=RTX5090_KV_PAGER_PROFILE,
            max_active_pages=128,
            l1_pinned_needle_slots=16,
            page_payload_bytes=256,
            koopman_summary_dim=8,
            async_dma=False,
        )
        with LearnedFractalKVPager(cfg) as pager:
            # Register 10,000 virtual pages spread up to 10B token coordinates!
            payload = bytes(range(256))
            for i in range(10_000):
                pid = i * 15_620
                pager.predictor.register_page(
                    pid,
                    virtual_token_start=pid * 64,
                    query_centroid_hash=(pid * 0x9E3779B97F4A7C15) & ((1 << 64) - 1),
                    salience_score=0.9 if i < 8 else 0.1,
                    is_needle=(i < 8),
                )
                if i < 200:
                    pager.ingest_page(
                        pid,
                        payload,
                        virtual_token_start=pid * 64,
                        is_needle=(i < 8),
                    )

            # Measure lookup latency across 500 accesses with 10,000 tracked virtual pages
            latencies_ms: list[float] = []
            for step in range(500):
                pid = (step % 100) * 15_620
                res = pager.access_page(pid, auto_prefetch=True, sync_prefetch=True)
                latencies_ms.append(res.lookup_latency_ms)

            latencies_ms.sort()
            p99_ms = latencies_ms[int(math.ceil(0.99 * len(latencies_ms))) - 1]
            self.assertLess(p99_ms, 0.5)
            self.assertTrue(pager.assert_cuda_graph_invariants()["pointer_invariant"])


class TestHygieneLazyImportsLFAndSettings(unittest.TestCase):
    def test_lazy_torch_and_ml_imports_in_fresh_subprocess(self):
        code = "\n".join([
            "import ast, pathlib, sys",
            "import qwen_learning.learned_fractal_kv_pager as m",
            "assert m.RTX5090_KV_PAGER_PROFILE.max_active_pages == 256",
            "assert m.SPARK_GB10_KV_PAGER_PROFILE.max_active_pages == 2048",
            "h = m.compute_simhash64([1.0, -0.5, 0.25, 0.75])",
            "assert isinstance(h, int)",
            "leaked = [mod for mod in ('torch', 'scipy', 'triton') if mod in sys.modules]",
            "assert not leaked, f'Eagerly imported heavy modules: {leaked}'",
            "tree = ast.parse(pathlib.Path(m.__file__).read_text(encoding='utf-8'))",
            "top_imps = []",
            "for node in tree.body:",
            "    if isinstance(node, ast.Import):",
            "        top_imps.extend(a.name for a in node.names)",
            "    elif isinstance(node, ast.ImportFrom) and node.module:",
            "        top_imps.append(node.module)",
            "bad = [x for x in top_imps if x.split('.')[0] in ('torch', 'numpy', 'scipy', 'triton')]",
            "assert not bad, f'Top-level heavy imports in AST: {bad}'",
            "print('LAZY_IMPORT_OK')",
        ])
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("LAZY_IMPORT_OK", proc.stdout)

    def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens(self):
        mod_path = REPO_ROOT / "qwen_learning" / "learned_fractal_kv_pager.py"
        test_path = REPO_ROOT / "tests" / "test_learned_fractal_kv_pager.py"
        for p in (mod_path, test_path):
            raw = p.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, msg=f"CR found in {p}")

        mod_text = mod_path.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], msg=f"Unexpected unregistered env tokens in module: {tokens}")


if __name__ == "__main__":
    unittest.main()
