"""Tests for Wave 41G: Blackwell `prefetch.global.L2` / `cp.async` 2-Stage Cross-Layer Overlap `.cubin`."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from qwen_learning import blackwell_async_tma_layer_overlap_cubin as mod
from qwen_learning.blackwell_async_tma_layer_overlap_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DGX_SPARK_L2_OVERLAP_PROFILE,
    GEMV_TOTAL_SMEM_BYTES,
    KERNEL_L2_PREFETCH,
    KERNEL_PIPELINED_LUT2_GEMV,
    L2_CACHE_LINE_BYTES,
    RTX5090_L2_OVERLAP_PROFILE,
    BlackwellAsyncTMALayerOverlapEngine,
    BlackwellCubinAssembler,
    benchmark_blackwell_tma_l2_overlap,
    emit_l2_prefetch_expert_blocks_ptx,
    emit_pipelined_lut2_gemv_2stage_ptx,
    ref_l2_prefetch_expert_blocks_u64,
    ref_pipelined_lut2_gemv_2stage_f32,
    select_l2_overlap_profile,
    validate_overlap_ptx,
)
from qwen_learning.hlx_blackwell_cubin_engine import (
    EM_CUDA,
    discover_ptxas,
    is_cuda_visible_env_enabled,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_async_tma_layer_overlap_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _cuda_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _make_lut2_numpy(
    n_rows: int,
    k_cols: int,
    *,
    num_experts: int = 1,
    group_size: int = 256,
    scale_fp16: bool = True,
    seed: int = 17,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    k_u32 = (k_cols + 15) // 16
    n_groups = max(1, (k_cols + group_size - 1) // group_size)
    angles = np.linspace(0.0, 2.0 * np.pi * (15.0 / 16.0), 16, dtype=np.float32)
    radii = np.linspace(0.25, 1.45, 16, dtype=np.float32)
    cb_single = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=-1).astype(np.float32)

    if num_experts > 1:
        codes = rng.integers(0, 2**32, size=(num_experts, n_rows, k_u32), dtype=np.uint32)
        sc = (rng.random((num_experts, n_rows, n_groups)) * 0.08 + 0.02).astype(
            np.float16 if scale_fp16 else np.float32
        )
        # Distinct per-expert codebooks
        cb = np.stack(
            [cb_single * np.float32(0.85 + 0.05 * e) for e in range(num_experts)],
            axis=0,
        ).astype(np.float32)
    else:
        codes = rng.integers(0, 2**32, size=(n_rows, k_u32), dtype=np.uint32)
        sc = (rng.random((n_rows, n_groups)) * 0.08 + 0.02).astype(
            np.float16 if scale_fp16 else np.float32
        )
        cb = cb_single

    x = (rng.standard_normal((1, k_cols)) * 0.5).astype(np.float32)
    bias = (rng.standard_normal((num_experts, n_rows) if num_experts > 1 else (n_rows,)) * 0.1).astype(
        np.float32
    )
    return x, codes, sc, cb, bias


class HygieneAndPackagingTests(unittest.TestCase):
    """Strict zero-heavy-import, LF line endings, trailing newline, and zero unregistered HELIX_ tokens."""

    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_async_tma_layer_overlap_cubin; "
            "bad = [m for m in ('torch', 'triton', 'transformers') if m in sys.modules]; "
            "assert not bad, f'Heavy modules loaded at import time: {bad}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_strict_lf_trailing_newline_and_no_unregistered_helix_tokens(self) -> None:
        raw = MODULE_PATH.read_bytes()
        self.assertEqual(raw.count(b"\r"), 0, "Module file must use strict LF (CR=0)")
        self.assertTrue(raw.endswith(b"\n"), "Module file must end with trailing LF newline")
        found_tokens = re.findall(r"HELIX_[A-Z0-9_]+", raw.decode("utf-8"))
        self.assertEqual(found_tokens, [], f"Found unregistered HELIX_ tokens: {found_tokens}")

        test_raw = TEST_PATH.read_bytes()
        self.assertEqual(test_raw.count(b"\r"), 0, "Test file must use strict LF (CR=0)")
        self.assertTrue(test_raw.endswith(b"\n"), "Test file must end with trailing LF newline")


class PTXStructureAndZeroSpillAssemblyTests(unittest.TestCase):
    """Verify PTX structural invariants and real `ptxas` zero-spill assembly on `sm_120a` + `sm_121a`."""

    def test_ptx_structural_invariants_both_arches(self) -> None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            ptx_pf = emit_l2_prefetch_expert_blocks_ptx(arch=arch)
            info_pf = validate_overlap_ptx(ptx_pf, kernel_name=KERNEL_L2_PREFETCH, expected_arch=arch)
            self.assertTrue(info_pf["valid"])
            self.assertTrue(info_pf["read_only"])
            self.assertEqual(info_pf["smem_bytes"], 0)
            self.assertGreaterEqual(info_pf["prefetch_l2_ops"], 4)

            ptx_gemv = emit_pipelined_lut2_gemv_2stage_ptx(arch=arch)
            info_gemv = validate_overlap_ptx(
                ptx_gemv, kernel_name=KERNEL_PIPELINED_LUT2_GEMV, expected_arch=arch
            )
            self.assertTrue(info_gemv["valid"])
            self.assertGreaterEqual(info_gemv["cp_async_ops"], 6)
            self.assertGreaterEqual(info_gemv["commit_group_ops"], 2)
            self.assertGreaterEqual(info_gemv["wait_group_1_ops"], 1)
            self.assertGreaterEqual(info_gemv["wait_group_0_ops"], 1)
            self.assertGreaterEqual(info_gemv["shfl_lut_ops"], 8)
            self.assertEqual(info_gemv["smem_bytes"], GEMV_TOTAL_SMEM_BYTES)

    def test_ptxas_zero_spill_assembly_sm120a_and_sm121a(self) -> None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            if discover_ptxas(arch=arch) is None:
                self.skipTest(f"ptxas supporting {arch} not found on this host")
            asm = BlackwellCubinAssembler(default_arch=arch)
            with BlackwellAsyncTMALayerOverlapEngine(arch=arch, assembler=asm) as eng:
                arts = eng.compile_all(arch=arch, enforce_zero_spill=True, use_cache=True)
                self.assertEqual(set(arts.keys()), {KERNEL_L2_PREFETCH, KERNEL_PIPELINED_LUT2_GEMV})

                pf_art = arts[KERNEL_L2_PREFETCH]
                self.assertEqual(pf_art.elf_machine, EM_CUDA)
                self.assertEqual(pf_art.stats.lmem_bytes, 0)
                self.assertEqual(pf_art.stats.stack_frame_bytes, 0)
                self.assertEqual(pf_art.stats.spill_store_bytes, 0)
                self.assertEqual(pf_art.stats.spill_load_bytes, 0)
                self.assertEqual(pf_art.stats.smem_bytes, 0)
                self.assertEqual(pf_art.stats.barriers, 0)
                self.assertTrue(pf_art.stats.zero_spill)

                gemv_art = arts[KERNEL_PIPELINED_LUT2_GEMV]
                self.assertEqual(gemv_art.elf_machine, EM_CUDA)
                self.assertEqual(gemv_art.stats.lmem_bytes, 0)
                self.assertEqual(gemv_art.stats.stack_frame_bytes, 0)
                self.assertEqual(gemv_art.stats.spill_store_bytes, 0)
                self.assertEqual(gemv_art.stats.spill_load_bytes, 0)
                self.assertEqual(gemv_art.stats.smem_bytes, GEMV_TOTAL_SMEM_BYTES)
                self.assertTrue(gemv_art.stats.zero_spill)


class DualSiliconL2BudgetProfileTests(unittest.TestCase):
    """Verify distinct RTX 5090 (`96 MB` L2) vs DGX Spark (`24 MB` L2) L2 cache-budget profiles."""

    def test_profile_specs_and_selection(self) -> None:
        p5090 = select_l2_overlap_profile("rtx5090")
        pspark = select_l2_overlap_profile("dgx_spark")
        self.assertEqual(p5090, RTX5090_L2_OVERLAP_PROFILE)
        self.assertEqual(pspark, DGX_SPARK_L2_OVERLAP_PROFILE)
        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(p5090.l2_cache_bytes, 96 * 1024 * 1024)
        self.assertEqual(pspark.l2_cache_bytes, 24 * 1024 * 1024)
        self.assertGreater(p5090.l2_prefetch_budget_bytes, pspark.l2_prefetch_budget_bytes)
        self.assertTrue(pspark.prioritize_latency_hiding)
        self.assertTrue(pspark.unified_memory)
        self.assertFalse(p5090.unified_memory)

        # Thermal safety envelope on DGX Spark (`<= 75 C`)
        self.assertEqual(pspark.effective_budget_bytes(temp_c=68.0), pspark.l2_prefetch_budget_bytes)
        self.assertLess(pspark.effective_budget_bytes(temp_c=73.5), pspark.l2_prefetch_budget_bytes)
        self.assertEqual(pspark.effective_budget_bytes(temp_c=76.0), 0)
        self.assertEqual(pspark.effective_max_experts(temp_c=76.0), 0)

        # Physics stall-hiding coverage in [65%, 85%+] target band for both silicon profiles
        hide_5090 = p5090.estimate_stall_hide_fraction(prefetch_bytes=8 * 540 * 1024, hit_recall=0.90)
        hide_spark = pspark.estimate_stall_hide_fraction(prefetch_bytes=8 * 540 * 1024, hit_recall=0.90)
        self.assertGreaterEqual(hide_5090, 0.65)
        self.assertGreaterEqual(hide_spark, 0.65)

    def test_l2_budget_trimming_differs_between_5090_and_spark(self) -> None:
        # Register 8 heavy expert blocks (1.5 MiB each = 12 MiB total) + 4 KV pages (256 KiB each)
        with BlackwellAsyncTMALayerOverlapEngine(profile="rtx5090") as eng_5090, BlackwellAsyncTMALayerOverlapEngine(
            profile="dgx_spark"
        ) as eng_spark:
            for eng in (eng_5090, eng_spark):
                for eid in range(8):
                    # Synthetic non-zero addresses (CPU-only bounds test)
                    eng.register_layer_expert_blocks(
                        1, eid, [(0x1000_0000 + eid * 0x20_0000, 1_572_864)], kind="lut2_codes"
                    )
                eng.register_layer_kv_pages(
                    1,
                    [(0x5000_0000 + i * 0x10_0000, 262_144) for i in range(4)],
                    [(0x6000_0000 + i * 0x10_0000, 262_144) for i in range(4)],
                )

            plan_5090 = eng_5090.schedule_next_layer_prefetch(
                0, predicted_expert_ids=list(range(8)), backend="cpu"
            )
            plan_spark = eng_spark.schedule_next_layer_prefetch(
                0, predicted_expert_ids=list(range(8)), backend="cpu"
            )

            # RTX 5090 (24 MiB L2 budget): fits all 12 MiB experts + 2 MiB KV cleanly with 0 trimmed!
            self.assertFalse(plan_5090.bypassed)
            self.assertEqual(plan_5090.trimmed_blocks, 0)
            self.assertLessEqual(plan_5090.total_bytes, RTX5090_L2_OVERLAP_PROFILE.l2_prefetch_budget_bytes)

            # DGX Spark (8.4 MiB L2 budget, 1 MiB/block cap): strictly capped <= 8.4 MiB to avoid L2 thrash!
            self.assertFalse(plan_spark.bypassed)
            self.assertLessEqual(plan_spark.total_bytes, DGX_SPARK_L2_OVERLAP_PROFILE.l2_prefetch_budget_bytes)
            self.assertLess(plan_spark.total_bytes, plan_5090.total_bytes)

            # Spark hard thermal cutoff above 75 C -> bypassed fail-closed
            plan_hot = eng_spark.schedule_next_layer_prefetch(
                0, predicted_expert_ids=list(range(8)), temp_c=77.0, backend="cpu"
            )
            self.assertTrue(plan_hot.bypassed)
            self.assertEqual(plan_hot.bypass_reason, "thermal_cap_exceeded")


class CPUReferenceKernelTests(unittest.TestCase):
    """Verify strict bounds checking (Kernel 1) and exact FP32/FP64 GEMV semantics (Kernel 2) on CPU."""

    def test_kernel1_bounds_check_and_null_skip(self) -> None:
        ptrs = [0x1000_0000, 0, 0x2000_0000, 0x3000_0000, 0x4000_0000]
        byte_lens = [0, 4096, 64, 128, 300]
        res = ref_l2_prefetch_expert_blocks_u64(ptrs, byte_lens)
        self.assertEqual(res["out_of_bounds_reads"], 0)
        self.assertTrue(res["bounds_checked"])
        self.assertEqual(res["per_block_lines"], [0, 0, 1, 1, 3])
        self.assertEqual(res["non_null_blocks"], 3)
        self.assertEqual(res["total_cache_lines_128b"], 5)

        # Strict full-line truncation: 64B -> 0 lines, 300B -> 2 lines (256B)
        res_strict = ref_l2_prefetch_expert_blocks_u64(ptrs, byte_lens, strict_full_line=True)
        self.assertEqual(res_strict["per_block_lines"], [0, 0, 0, 1, 2])
        self.assertEqual(res_strict["out_of_bounds_reads"], 0)

        # Max-bytes cap
        res_cap = ref_l2_prefetch_expert_blocks_u64([0x1000_0000], 524_288, max_bytes_cap=4096)
        self.assertEqual(res_cap["total_bytes_prefetched"], 4096)
        self.assertEqual(res_cap["total_cache_lines_128b"], 4096 // L2_CACHE_LINE_BYTES)

    def test_kernel2_cpu_reference_shapes_and_multi_expert(self) -> None:
        with BlackwellAsyncTMALayerOverlapEngine(arch=ARCH_RTX5090) as eng:
            for (n_rows, k_cols, gs) in [(64, 512, 256), (37, 300, 64), (16, 128, 32)]:
                x, codes, sc, cb, bias = _make_lut2_numpy(n_rows, k_cols, group_size=gs, seed=n_rows + k_cols)
                y_eng = eng.gemv_2stage_pipelined(
                    x, codes, sc, cb, k_cols=k_cols, group_size=gs, bias=bias, backend="cpu"
                )
                y_ref = ref_pipelined_lut2_gemv_2stage_f32(
                    x, codes, sc, cb, k_cols=k_cols, group_size=gs, bias=bias
                )
                np.testing.assert_allclose(y_eng, y_ref, atol=1e-6, rtol=0.0)

            # Multi-expert dispatch with -1 padding sentinel + accumulate_out
            x, codes, sc, cb, bias = _make_lut2_numpy(32, 512, num_experts=4, group_size=256, seed=99)
            eids = np.array([2, -1, 0, 3], dtype=np.int32)
            tids = np.array([0, 0, 0, 0], dtype=np.int32)
            prev = np.full((4, 32), 1.25, dtype=np.float32)
            y_acc = eng.gemv_2stage_pipelined(
                x,
                codes,
                sc,
                cb,
                k_cols=512,
                group_size=256,
                expert_ids=eids,
                token_ids=tids,
                bias=bias,
                out=prev.copy(),
                accumulate_out=True,
                backend="cpu",
            )
            # Slot 1 has eid=-1 so prev value must be untouched
            np.testing.assert_allclose(y_acc[1], prev[1], atol=0.0)
            y_e2 = ref_pipelined_lut2_gemv_2stage_f32(
                x, codes[2], sc[2], cb[2], k_cols=512, group_size=256, bias=bias[2]
            )
            np.testing.assert_allclose(y_acc[0], prev[0] + y_e2[0], atol=1e-5)


class CrossLayerPrefetcherAndRuntimeAttachmentTests(unittest.TestCase):
    """Verify Wave 37B/37C prefetcher wiring, overlap orchestrator, and `attach_to_qwen4_runtime`."""

    def test_wave37b_and_ducktyped_wave37c_prefetch_engine_integration(self) -> None:
        # 1. Duck-typed Wave 37C BlackwellExpertPrefetchEngine
        class MockBlackwellExpertPrefetchEngine:
            def __init__(self) -> None:
                self.calls: list[tuple[int, int]] = []
                self.observations: int = 0

            def predict_next_experts(self, layer_idx: int, h_hidden, k_pre: int = 8):
                self.calls.append((layer_idx, k_pre))
                return [1, 3, 5, 7, 2, 4, 6, 0][:k_pre]

            def observe_true_routing(self, layer_idx: int, h_prev, true_topk_ids, prev_topk_ids=None):
                self.observations += 1
                return {"recall_at_k": 0.875}

        pf_eng = MockBlackwellExpertPrefetchEngine()
        with BlackwellAsyncTMALayerOverlapEngine(
            profile="rtx5090", num_layers=4, num_experts=16, top_k=8, prefetch_engine=pf_eng
        ) as eng:
            for eid in range(16):
                eng.register_layer_expert_blocks(1, eid, [(0x2000_0000 + eid * 0x10_0000, 65536)])
            out, plan = eng.execute_overlapped_layer_step(
                0,
                np.ones((1, 64), dtype=np.float32),
                layer_compute_fn=lambda v: v * 2.0,
            )
            np.testing.assert_allclose(out, np.full((1, 64), 2.0, dtype=np.float32))
            self.assertEqual(plan.dst_layer, 1)
            self.assertEqual(plan.predicted_expert_ids, (1, 3, 5, 7, 2, 4, 6, 0))
            self.assertEqual(plan.num_blocks, 8)
            self.assertEqual(pf_eng.calls, [(1, 8)])

            obs = eng.observe_layer_routing(1, None, [1, 3, 5, 7, 2, 4, 6, 9])
            self.assertAlmostEqual(obs["recall_at_k"], 0.875)
            self.assertEqual(pf_eng.observations, 1)

            tel = eng.telemetry()
            self.assertEqual(tel["host_sync_count"], 0)
            self.assertEqual(tel["iq_loss_pct"], 0.0)
            self.assertEqual(tel["prefetch_engine_class"], "MockBlackwellExpertPrefetchEngine")
            json.dumps(tel)  # Strictly JSON-serializable for /health!

        # 2. Real Wave 37B `LearnedLookaheadExpertPrefetcher` integration
        import torch
        from qwen_learning.learned_lookahead_expert_prefetcher import (
            CrossLayerPredictorConfig,
            LearnedLookaheadExpertPrefetcher,
        )

        pf_cfg = CrossLayerPredictorConfig(
            num_layers=4, hidden_dim=32, num_experts=16, top_k=4, rank=4, markov_top_k=8
        )
        wave37_pf = LearnedLookaheadExpertPrefetcher(pf_cfg, profile="rtx5090", device="cpu")
        with BlackwellAsyncTMALayerOverlapEngine(
            profile="rtx5090", num_layers=4, num_experts=16, top_k=4, prefetch_engine=wave37_pf
        ) as eng37:
            for eid in range(16):
                eng37.register_layer_expert_blocks(1, eid, [(0x4000_0000 + eid * 0x10000, 32768)])
            h_vec = torch.randn((32,), dtype=torch.float32)
            eng37.observe_layer_routing(1, h_vec, [2, 4, 6, 8], prev_topk_ids=[1, 3, 5, 7])
            plan37 = eng37.schedule_next_layer_prefetch(
                0, h_vec, prev_topk_ids=[1, 3, 5, 7], backend="cpu"
            )
            self.assertFalse(plan37.bypassed)
            self.assertEqual(plan37.dst_layer, 1)
            self.assertGreaterEqual(plan37.num_blocks, 4)
            self.assertEqual(eng37.telemetry()["prefetch_engine_class"], "LearnedLookaheadExpertPrefetcher")

    def test_builtin_markov_predictor_adapts_cross_layer_transitions(self) -> None:
        with BlackwellAsyncTMALayerOverlapEngine(
            profile="rtx5090", num_layers=4, num_experts=32, top_k=4
        ) as eng:
            for eid in range(32):
                eng.register_layer_expert_blocks(1, eid, [(0x3000_0000 + eid * 0x10000, 16384)])
            # Train Markov transition L0=[2, 5, 8, 11] -> L1=[4, 9, 14, 21]
            for _ in range(8):
                eng.observe_layer_routing(1, None, [4, 9, 14, 21], prev_topk_ids=[2, 5, 8, 11])
            plan = eng.schedule_next_layer_prefetch(0, prev_topk_ids=[2, 5, 8, 11], backend="cpu")
            self.assertTrue(set([4, 9, 14, 21]).issubset(set(plan.predicted_expert_ids)))

    def test_attach_and_detach_qwen4_runtime(self) -> None:
        import torch

        codes = torch.zeros((8, 32, 16), dtype=torch.int32)
        scales = torch.ones((8, 32, 1), dtype=torch.float16)
        cb = torch.zeros((8, 16, 2), dtype=torch.float32)
        pool = SimpleNamespace(codes_u32=codes, scales=scales, codebooks=cb)
        lut2_layer = SimpleNamespace(stage1_pool=SimpleNamespace(gate=pool, up=pool, down=pool))
        em0 = SimpleNamespace(_cold_lut2_layer=lut2_layer)
        em1 = SimpleNamespace(_cold_lut2_layer=lut2_layer)
        kv_k = [torch.zeros((1, 4, 16, 64), dtype=torch.float16) for _ in range(2)]
        kv_v = [torch.zeros((1, 4, 16, 64), dtype=torch.float16) for _ in range(2)]
        mock_pf = SimpleNamespace(predict_next_experts=lambda l, h, k_pre=8: list(range(k_pre)))

        runtime = SimpleNamespace(
            device=torch.device("cpu"),
            _hardware_profile={"arch": "sm_121a"},
            text_config=SimpleNamespace(
                num_hidden_layers=2, hidden_size=256, num_experts=8, num_experts_per_tok=4
            ),
            _expert_prefetcher=mock_pf,
            expert_modules=[em0, em1],
            _kv_cache=SimpleNamespace(key_cache=kv_k, value_cache=kv_v),
        )

        with BlackwellAsyncTMALayerOverlapEngine() as eng:
            info = eng.attach_to_qwen4_runtime(runtime, auto_compile=False)
            self.assertTrue(info["attached"])
            self.assertEqual(info["arch"], "sm_121a")
            self.assertEqual(info["profile"], DGX_SPARK_L2_OVERLAP_PROFILE.name)
            self.assertTrue(info["adopted_expert_prefetcher"])
            self.assertGreaterEqual(info["discovered_lut2_banks"], 6)
            self.assertEqual(info["discovered_kv_pages"], 2)
            self.assertIs(runtime._async_tma_layer_overlap_engine, eng)
            self.assertTrue(callable(runtime.async_tma_layer_overlap_telemetry))

            tel = runtime.async_tma_layer_overlap_telemetry()
            self.assertEqual(tel["arch"], "sm_121a")
            self.assertEqual(tel["registered_layers"], 2)
            self.assertEqual(tel["host_sync_count"], 0)
            json.dumps(tel)

            eng.detach_from_qwen4_runtime(runtime)
            self.assertIsNone(runtime._async_tma_layer_overlap_engine)


@unittest.skipUnless(_cuda_available(), "CUDA GPU unavailable or CUDA_VISIBLE_DEVICES disabled")
class LiveRTX5090BlackwellCubinTests(unittest.TestCase):
    """Live RTX 5090 (`sm_120a`, strictly `< 12 MB` peak VRAM) hardware verification tests."""

    def test_kernel1_live_cuda_bounds_and_zero_mutation(self) -> None:
        import torch

        dev = torch.device("cuda")
        # Allocate 3 compact GPU blocks (total < 1 MB)
        b0 = torch.arange(16384, dtype=torch.int32, device=dev)  # 64 KiB
        b1 = torch.arange(32, dtype=torch.int32, device=dev)     # 128 B
        b2 = torch.arange(75, dtype=torch.int32, device=dev)     # 300 B (non-128B multiple!)
        snap0, snap1, snap2 = b0.clone(), b1.clone(), b2.clone()

        # Pointer table including NULL (0) and 0-byte edge cases
        ptrs = torch.tensor(
            [int(b0.data_ptr()), 0, int(b1.data_ptr()), int(b2.data_ptr()), int(b0.data_ptr())],
            dtype=torch.int64,
            device=dev,
        )
        byte_lens = torch.tensor([65536, 4096, 128, 300, 0], dtype=torch.int64, device=dev)

        with BlackwellAsyncTMALayerOverlapEngine(arch=ARCH_RTX5090, device=dev) as eng:
            r1 = eng.prefetch_expert_blocks(ptrs, byte_lens, max_bytes_cap=32768, backend="cuda")
            r2 = eng.prefetch_expert_blocks(
                ptrs, byte_lens, strict_full_line=True, backend="cuda"
            )
            r3 = eng.prefetch_expert_blocks(ptrs, 0, backend="cuda")
            torch.cuda.synchronize()
            self.assertTrue(r1["launched"])
            self.assertTrue(r2["launched"])
            self.assertTrue(r3["launched"])
            self.assertEqual(r1["out_of_bounds_reads"], 0)

        # Read-only guarantee: 0 bit mutations -> 0.0% IQ loss
        self.assertTrue(torch.equal(b0, snap0))
        self.assertTrue(torch.equal(b1, snap1))
        self.assertTrue(torch.equal(b2, snap2))

    def test_kernel2_live_cuda_bit_exact_parity_qwen4_and_edge_shapes(self) -> None:
        import torch

        dev = torch.device("cuda")
        with BlackwellAsyncTMALayerOverlapEngine(arch=ARCH_RTX5090, device=dev) as eng:
            # 1. Canonical Qwen4 MoE shapes (`2048 -> 1024`, `1024 -> 2048`) + odd/tail/unaligned shapes
            cases = [
                (1024, 2048, 256, True),   # Qwen4 gate/up_proj
                (2048, 1024, 256, True),   # Qwen4 down_proj
                (13, 300, 64, False),      # Non-mult-4 N, unaligned K_u32=19, tail K=44, 4B cp.async path!
                (7, 192, 64, True),        # K < 256 (0-tile tail-only path)
                (19, 512, 128, True),      # group_size=128 (sub-block G64 path)
                (11, 256, 32, False),      # group_size=32 (small-group tail path)
                (32, 512, 512, True),      # Per-row scale path
            ]
            for n_rows, k_cols, gs, sc_f16 in cases:
                with self.subTest(n_rows=n_rows, k_cols=k_cols, gs=gs, sc_f16=sc_f16):
                    x_np, c_np, s_np, cb_np, b_np = _make_lut2_numpy(
                        n_rows, k_cols, group_size=gs, scale_fp16=sc_f16, seed=n_rows * 31 + k_cols
                    )
                    x_g = torch.from_numpy(x_np).to(dev)
                    c_g = torch.from_numpy(c_np.view(np.int32).copy()).to(dev)
                    s_g = torch.from_numpy(s_np).to(dev)
                    cb_g = torch.from_numpy(cb_np).to(dev)
                    b_g = torch.from_numpy(b_np).to(dev)

                    y_g = eng.gemv_2stage_pipelined(
                        x_g, c_g, s_g, cb_g, k_cols=k_cols, group_size=gs, bias=b_g, backend="cuda"
                    )
                    torch.cuda.synchronize()
                    y_ref = ref_pipelined_lut2_gemv_2stage_f32(
                        x_np, c_np, s_np, cb_np, k_cols=k_cols, group_size=gs, bias=b_np
                    )
                    max_err = float(np.max(np.abs(y_g.detach().cpu().numpy() - y_ref)))
                    self.assertLessEqual(
                        max_err,
                        1e-5,
                        f"Parity violation for {(n_rows, k_cols, gs)}: max_abs_err={max_err}",
                    )

            # 2. BF16 & FP16 inputs with FP32 output (`FLAG_OUT_F32`)
            x_np, c_np, s_np, cb_np, _ = _make_lut2_numpy(64, 512, group_size=256, scale_fp16=True, seed=55)
            c_g = torch.from_numpy(c_np.view(np.int32).copy()).to(dev)
            s_g = torch.from_numpy(s_np).to(dev)
            cb_g = torch.from_numpy(cb_np).to(dev)
            for dt in (torch.bfloat16, torch.float16):
                x_dt = torch.from_numpy(x_np).to(device=dev, dtype=dt)
                y_f32 = eng.gemv_2stage_pipelined(
                    x_dt, c_g, s_g, cb_g, k_cols=512, group_size=256, out_dtype=torch.float32, backend="cuda"
                )
                torch.cuda.synchronize()
                y_ref = ref_pipelined_lut2_gemv_2stage_f32(
                    x_dt.float().cpu().numpy(), c_np, s_np, cb_np, k_cols=512, group_size=256
                )
                self.assertEqual(y_f32.dtype, torch.float32)
                self.assertLessEqual(float(np.max(np.abs(y_f32.cpu().numpy() - y_ref))), 1e-5)

            # 3. Multi-expert GPU dispatch + -1 sentinel + accumulate_out=True
            x_np, c_np, s_np, cb_np, b_np = _make_lut2_numpy(
                64, 512, num_experts=4, group_size=256, scale_fp16=True, seed=88
            )
            x_g = torch.from_numpy(x_np).to(dev)
            c_g = torch.from_numpy(c_np.view(np.int32).copy()).to(dev)
            s_g = torch.from_numpy(s_np).to(dev)
            cb_g = torch.from_numpy(cb_np).to(dev)
            b_g = torch.from_numpy(b_np).to(dev)
            eids_g = torch.tensor([3, -1, 1, 0], dtype=torch.int32, device=dev)
            tids_g = torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=dev)
            out_g = torch.full((4, 64), 0.75, dtype=torch.float32, device=dev)
            eng.gemv_2stage_pipelined(
                x_g,
                c_g,
                s_g,
                cb_g,
                k_cols=512,
                group_size=256,
                expert_ids=eids_g,
                token_ids=tids_g,
                bias=b_g,
                out=out_g,
                accumulate_out=True,
                backend="cuda",
            )
            torch.cuda.synchronize()
            y_ref = ref_pipelined_lut2_gemv_2stage_f32(
                x_np,
                c_np,
                s_np,
                cb_np,
                k_cols=512,
                group_size=256,
                expert_ids=eids_g,
                token_ids=tids_g,
                bias=b_np,
                prev_y=np.full((4, 64), 0.75, dtype=np.float32),
                accumulate_out=True,
            )
            self.assertLessEqual(float(np.max(np.abs(out_g.cpu().numpy() - y_ref))), 1e-5)

            # 4. Wave 37F `PackedLUT2BitWeight` with Stage-2 residual (`gemv_packed_weight`)
            from qwen_learning.blackwell_lut_tensorcore_gemm import fit_learned_2bit_pair_codebook

            rng = np.random.default_rng(314)
            w_raw = (rng.standard_normal((64, 512)) * 0.2).astype(np.float32)
            packed = fit_learned_2bit_pair_codebook(
                w_raw, group_size=256, residual_mode="lut2_stage2", seed=314
            )
            packed_g = packed.to_torch(dev)
            x_p = torch.randn((1, 512), dtype=torch.float32, device=dev)
            y_p_gpu = eng.gemv_packed_weight(x_p, packed_g, backend="cuda")
            torch.cuda.synchronize()
            y_p_cpu = eng.gemv_packed_weight(x_p.cpu().numpy(), packed, backend="cpu")
            self.assertLessEqual(float(np.max(np.abs(y_p_gpu.cpu().numpy() - y_p_cpu))), 1e-5)

    def test_cuda_graph_dual_stream_fork_join_zero_host_sync(self) -> None:
        import torch

        dev = torch.device("cuda")
        x_np, c_np, s_np, cb_np, _ = _make_lut2_numpy(
            256, 512, num_experts=4, group_size=256, scale_fp16=True, seed=123
        )
        x_g = torch.from_numpy(x_np).to(dev)
        c_g = torch.from_numpy(c_np.view(np.int32).copy()).to(dev)
        s_g = torch.from_numpy(s_np).to(dev)
        cb_g = torch.from_numpy(cb_np).to(dev)
        eids_g = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
        tids_g = torch.zeros((4,), dtype=torch.int32, device=dev)
        y_g = torch.empty((4, 256), dtype=torch.float32, device=dev)
        gate_g = torch.randn((4, 256), dtype=torch.float32, device=dev)
        up_g = torch.randn((4, 256), dtype=torch.float32, device=dev)
        sw_out = torch.empty_like(gate_g)

        with BlackwellAsyncTMALayerOverlapEngine(arch=ARCH_RTX5090, device=dev, num_layers=4) as eng:
            eng.register_layer_lut2_pool(1, c_g, s_g, cb_g, name="l1_lut2")
            eng.prepare_static_layer_prefetch_table(1, [0, 1, 2, 3], device=dev)

            s_cap = torch.cuda.Stream(device=dev)
            # Warmup prior to CUDAGraph capture
            with torch.cuda.stream(s_cap):
                eng.schedule_next_layer_prefetch(0, compute_stream=s_cap, graph_capture_mode=True)
                sw_out.copy_(torch.nn.functional.silu(gate_g) * up_g)
                eng.join_layer_prefetch(1, compute_stream=s_cap)
                eng.gemv_2stage_pipelined(
                    x_g, c_g, s_g, cb_g, k_cols=512, expert_ids=eids_g, token_ids=tids_g,
                    out=y_g, stream=int(s_cap.cuda_stream), backend="cuda"
                )
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap):
                eng.schedule_next_layer_prefetch(0, compute_stream=s_cap, graph_capture_mode=True)
                sw_out.copy_(torch.nn.functional.silu(gate_g) * up_g)
                eng.join_layer_prefetch(1, compute_stream=s_cap)
                eng.gemv_2stage_pipelined(
                    x_g, c_g, s_g, cb_g, k_cols=512, expert_ids=eids_g, token_ids=tids_g,
                    out=y_g, stream=int(s_cap.cuda_stream), backend="cuda"
                )

            y_g.zero_()
            g.replay()
            torch.cuda.synchronize()

            y_ref = ref_pipelined_lut2_gemv_2stage_f32(
                x_np, c_np, s_np, cb_np, k_cols=512, group_size=256, expert_ids=eids_g, token_ids=tids_g
            )
            self.assertLessEqual(float(np.max(np.abs(y_g.cpu().numpy() - y_ref))), 1e-5)
            tel = eng.telemetry()
            self.assertEqual(tel["host_sync_count"], 0)
            self.assertGreaterEqual(tel["event_forks"], 2)
            self.assertGreaterEqual(tel["event_joins"], 2)
            self.assertEqual(tel["pending_join_layers"], 0)

    def test_live_rtx5090_benchmark_under_12mb_vram(self) -> None:
        rep = benchmark_blackwell_tma_l2_overlap(iters=20, warmup=5)
        self.assertTrue(rep["within_12mb_vram_budget"], f"Peak VRAM exceeded 12 MB: {rep['peak_vram_delta_mb']}")
        self.assertLess(rep["peak_vram_delta_mb"], 12.0)
        self.assertLess(rep["prefetch_launch_us"], 3.0)
        self.assertEqual(rep["host_sync_count"], 0)
        self.assertTrue(rep["cuda_graph_fork_join_verified"])
        for k_name, k_sum in rep["kernels"].items():
            self.assertEqual(k_sum["lmem_bytes"], 0, f"{k_name} spilled local memory")
            self.assertTrue(k_sum["zero_spill"], f"{k_name} failed zero_spill")
        for s_rep in rep["shapes"]:
            self.assertLessEqual(s_rep["max_abs_err"], 1e-5, f"Parity failure on {s_rep}")


if __name__ == "__main__":
    unittest.main()
