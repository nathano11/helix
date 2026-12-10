"""Comprehensive CPU & Live RTX 5090 CUDA tests for Wave 41C Batched MoE Expert Coalescer `.cubin`.

Covers:
  - Strict zero-heavy-import hygiene (`torch`, `triton`, `transformers` absent at import time)
  - Strict LF (`CR=0`), trailing newline, and zero unregistered env tokens
  - Dual-silicon profiles (`sm_120a` RTX 5090 GDDR7 vs `sm_121a` DGX Spark LPDDR5X)
  - Real `ptxas` zero-spill (`lmem == 0, stack == 0, spill == 0`) compilation on BOTH `sm_120a` & `sm_121a`
  - Bit-exact coalescer parity across `M in {1, 4, 8, 16, 32}`, `E=256`, `K=8` and all edge distributions
  - Exact grouped LUT2 (`f32` & `f16x2` LUT) and FP8 E4M3fn parity (`max_abs_err <= 1e-5`)
  - Non-aligned tail geometries, BF16/FP16 I/O, bias, per-slot SwiGLU, and Wave 38C `DualStageLUT2ProjectionPool`
  - True zero-sync `CUDAGraph` capture & mutated-routing replay + GPU atomic telemetry
  - Live RTX 5090 benchmark strictly under `< 12 MB` peak VRAM
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from qwen_learning import blackwell_batched_moe_expert_coalescer_cubin as mod
from qwen_learning.blackwell_lut_tensorcore_gemm import (
    PackedLUT2BitMoEExpertPool,
    _pack_codebook_f16x2_u32,
)
from qwen_learning.blackwell_lut2_moe_hotconverter import (
    DualStageLUT2ProjectionPool,
    quantize_fp8_e4m3_per_row,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_batched_moe_expert_coalescer_cubin.py"
TEST_PATH = Path(__file__).resolve()


def _has_live_cuda() -> bool:
    if not mod.is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _has_ptxas() -> bool:
    try:
        return mod.discover_ptxas() is not None
    except Exception:
        return False


def _make_synthetic_lut2_pool(
    num_experts: int,
    d_out: int,
    d_in: int,
    *,
    group_size: int = 256,
    scale_dtype: str = "fp16",
    codebook_per_expert: bool = True,
    seed: int = 17,
) -> PackedLUT2BitMoEExpertPool:
    rng = np.random.default_rng(int(seed))
    k_u32 = (d_in // 2 + mod.PAIRS_PER_U32 - 1) // mod.PAIRS_PER_U32
    eff_gs = min(int(group_size), int(d_in))
    n_groups = (d_in + eff_gs - 1) // eff_gs
    codes = rng.integers(0, 0xFFFFFFFF, size=(num_experts, d_out, k_u32), dtype=np.uint32)
    sc_dt = np.float16 if scale_dtype == "fp16" else np.float32
    scales = rng.uniform(0.02, 0.08, size=(num_experts, d_out, n_groups)).astype(sc_dt)
    cb_n = num_experts if codebook_per_expert else 1
    cb = (rng.standard_normal((cb_n, mod.CODEBOOK_SIZE, mod.CODEBOOK_DIM)) * 0.65).astype(np.float32)
    cb16 = _pack_codebook_f16x2_u32(cb)
    return PackedLUT2BitMoEExpertPool(
        codes_u32=np.ascontiguousarray(codes),
        scales=np.ascontiguousarray(scales),
        codebooks=np.ascontiguousarray(cb),
        codebooks_f16x2=np.ascontiguousarray(cb16),
        num_experts=num_experts,
        n_rows=d_out,
        k_cols=d_in,
        k_u32=k_u32,
        group_size=eff_gs,
        n_groups=n_groups,
        scale_dtype=scale_dtype,
        codebook_per_expert=codebook_per_expert,
    )


def _make_synthetic_fp8_bank(
    num_experts: int,
    d_out: int,
    d_in: int,
    *,
    group_size: int | None = None,
    scale_dtype: str = "fp32",
    seed: int = 29,
) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(int(seed))
    # Finite OCP FP8 E4M3fn bytes (magnitudes 0..126, never 127 NaN)
    mag = rng.integers(0, 120, size=(num_experts, d_out, d_in), dtype=np.uint8)
    sgn = rng.integers(0, 2, size=(num_experts, d_out, d_in), dtype=np.uint8) << np.uint8(7)
    w_u8 = np.ascontiguousarray(mag | sgn)
    sc_dt = np.float16 if scale_dtype == "fp16" else np.float32
    if group_size is None or group_size >= d_in:
        scales = rng.uniform(0.01, 0.05, size=(num_experts, d_out)).astype(sc_dt)
        eff_gs = d_in
    else:
        eff_gs = int(group_size)
        n_groups = (d_in + eff_gs - 1) // eff_gs
        scales = rng.uniform(0.01, 0.05, size=(num_experts, d_out, n_groups)).astype(sc_dt)
    return w_u8, np.ascontiguousarray(scales), eff_gs


def _verify_plan_invariants(
    tc: unittest.TestCase,
    ids_np: np.ndarray,
    num_experts: int,
    uniq: np.ndarray,
    offs: np.ndarray,
    n_uniq: int,
    st: np.ndarray,
    ss: np.ndarray,
    *,
    slot_lut: np.ndarray | None = None,
) -> None:
    m, k = ids_np.shape
    max_pairs = m * k
    tc.assertEqual(uniq.shape, (max_pairs,))
    tc.assertEqual(offs.shape, (max_pairs + 1,))
    tc.assertEqual(st.shape, (max_pairs,))
    tc.assertEqual(ss.shape, (max_pairs,))

    # Build expected mapping from input ids
    expected_bins: dict[int, list[tuple[int, int]]] = {}
    for tok in range(m):
        for slot in range(k):
            raw = int(ids_np[tok, slot])
            if raw < 0 or raw >= num_experts:
                continue
            eid = int(slot_lut[raw]) if slot_lut is not None else raw
            if 0 <= eid < mod.MAX_EXPERTS:
                expected_bins.setdefault(eid, []).append((tok, slot))

    exp_sorted_e = sorted(expected_bins.keys())
    tot_valid = sum(len(v) for v in expected_bins.values())
    tc.assertEqual(n_uniq, len(exp_sorted_e))
    tc.assertEqual(list(uniq[:n_uniq]), exp_sorted_e)
    tc.assertTrue(np.all(uniq[n_uniq:] == -1))
    tc.assertEqual(int(offs[0]), 0)
    tc.assertEqual(int(offs[n_uniq]), tot_valid)
    tc.assertTrue(np.all(offs[n_uniq:] == tot_valid))
    tc.assertTrue(np.all(st[tot_valid:] == -1))
    tc.assertTrue(np.all(ss[tot_valid:] == -1))

    for u_idx, eid in enumerate(exp_sorted_e):
        beg = int(offs[u_idx])
        end = int(offs[u_idx + 1])
        got_pairs = [(int(st[p]), int(ss[p])) for p in range(beg, end)]
        tc.assertEqual(got_pairs, expected_bins[eid])


# =============================================================================
# 1. Hygiene, Profiles, and Static Invariants (Always Runs)
# =============================================================================
class TestWave41CHygieneAndProfiles(unittest.TestCase):
    def test_zero_heavy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_batched_moe_expert_coalescer_cubin as m\n"
            "for forbidden in ('torch', 'triton', 'transformers'):\n"
            "    assert forbidden not in sys.modules, f'Eager heavy import: {forbidden}'\n"
            "assert m.VERSION.startswith('wave41c-')\n"
            "print('HYGIENE_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("HYGIENE_OK", proc.stdout)

    def test_strict_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_PATH, TEST_PATH):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path}")

        mod_text = MODULE_PATH.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", mod_text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens in module: {tokens}")

    def test_dual_silicon_profiles_sm120a_vs_sm121a(self) -> None:
        p5090 = mod.select_moe_coalescer_profile("sm_120a")
        pspark = mod.select_moe_coalescer_profile("sm_121a")
        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.sm_count, 170)
        self.assertEqual(p5090.max_grid_z, 4)
        self.assertFalse(p5090.prefer_lut2_over_fp8)

        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.sm_count, 48)
        self.assertEqual(pspark.max_grid_z, 1)
        self.assertTrue(pspark.prefer_lut2_over_fp8)
        self.assertEqual(pspark.memory_tech, "LPDDR5X-Unified")

        self.assertEqual(mod.select_moe_coalescer_profile(compute_capability=(12, 0)).arch, "sm_120a")
        self.assertEqual(mod.select_moe_coalescer_profile(compute_capability=(12, 1)).arch, "sm_121a")
        with self.assertRaises(ValueError):
            mod.select_moe_coalescer_profile("sm_999x")

    def test_ptx_emission_all_kernels_both_arches(self) -> None:
        for arch, exp_ver in (("sm_120a", "8.7"), ("sm_121a", "8.8")):
            for kname in mod.MOE_COALESCER_KERNELS:
                ptx = mod.emit_moe_coalescer_kernel_ptx(kname, arch=arch)
                self.assertIn(f".version {exp_ver}", ptx)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn(f".visible .entry {kname}(", ptx)
        with self.assertRaises(ValueError):
            mod.emit_moe_coalescer_kernel_ptx("hlx_nonexistent_kernel")


# =============================================================================
# 2. PTXAS Zero-Spill Assembly Tests (`sm_120a` + `sm_121a`, 0 B VRAM!)
# =============================================================================
class TestWave41CPtxasZeroSpill(unittest.TestCase):
    @unittest.skipUnless(_has_ptxas(), "ptxas binary not available in this environment")
    def test_ptxas_zero_spill_both_blackwell_arches(self) -> None:
        eng = mod.BatchedMoEExpertCoalescerEngine(enforce_zero_spill=True)
        for arch in ("sm_120a", "sm_121a"):
            arts = eng.compile_all(arch=arch, enforce_zero_spill=True, use_cache=True)
            self.assertEqual(set(arts.keys()), set(mod.MOE_COALESCER_KERNELS))
            for kname, art in arts.items():
                self.assertEqual(art.arch, arch)
                self.assertEqual(art.elf_class, mod.ELFCLASS64)
                self.assertEqual(art.elf_machine, mod.EM_CUDA)
                self.assertGreater(art.cubin_size_bytes, 1024)
                self.assertTrue(art.stats.zero_spill, f"{arch} {kname} spilled: {art.stats}")
                self.assertEqual(art.stats.lmem_bytes, 0)
                self.assertEqual(art.stats.stack_frame_bytes, 0)
                self.assertEqual(art.stats.spill_store_bytes, 0)
                self.assertEqual(art.stats.spill_load_bytes, 0)
                self.assertGreater(art.stats.registers, 0)


# =============================================================================
# 3. CPU Coalescer, Grouped MoE, SwiGLU, Dual-Stage, and Runtime Hook Tests
# =============================================================================
class TestWave41CCPUReferenceAndEngine(unittest.TestCase):
    def test_coalescer_all_m_and_edge_distributions_cpu(self) -> None:
        distributions = ("zipf_tree", "zipf", "single_expert", "all_single", "all_disjoint", "uniform")
        for dist in distributions:
            for m in (1, 4, 8, 16, 32):
                ids_np, _ = mod.generate_speculative_tree_routing(
                    m, 8, 256, distribution=dist, seed=200 + m
                )
                plan = mod.ref_moe_radix_coalesce_u32(ids_np, 256)
                _verify_plan_invariants(
                    self,
                    ids_np,
                    256,
                    plan.unique_experts,
                    plan.expert_offsets,
                    int(plan.num_unique[0]),
                    plan.sorted_token_idx,
                    plan.sorted_slot_idx,
                )
                if dist == "single_expert":
                    self.assertEqual(int(plan.num_unique[0]), 1)
                    self.assertAlmostEqual(plan.dedup_factor_cpu or 0.0, float(m * 8), places=5)
                elif dist == "all_disjoint":
                    self.assertEqual(int(plan.num_unique[0]), min(256, m * 8))

    def test_zipf_tree_realistic_dedup_savings(self) -> None:
        for m, min_dedup in ((8, 2.5), (16, 3.5), (32, 4.5)):
            ids_np, _ = mod.generate_speculative_tree_routing(
                m, 8, 256, distribution="zipf_tree", zipf_alpha=1.35, tree_coherence=0.72, seed=77 + m
            )
            plan = mod.ref_moe_radix_coalesce_u32(ids_np, 256)
            sav = mod.compute_dedup_savings(m * 8, int(plan.num_unique[0]), weight_bytes_per_expert=528 * 1024)
            self.assertGreaterEqual(sav["dedup_factor"], min_dedup)
            self.assertGreaterEqual(sav["dram_bytes_saved_pct"], 55.0)
            self.assertGreater(sav["dram_bytes_saved"], 0)

    def test_coalescer_invalid_sentinel_and_slot_lut_remapping(self) -> None:
        ids = np.array([[0, -1, 5, 256], [5, 2, -3, 0]], dtype=np.int32)
        lut = np.full((256,), -1, dtype=np.int32)
        lut[0] = 3
        lut[5] = 1
        # expert 2 is unmanaged (-1) in this tier
        plan = mod.ref_moe_radix_coalesce_u32(ids, 256, slot_lut=lut, slot_e_limit=8)
        _verify_plan_invariants(
            self,
            ids,
            256,
            plan.unique_experts,
            plan.expert_offsets,
            int(plan.num_unique[0]),
            plan.sorted_token_idx,
            plan.sorted_slot_idx,
            slot_lut=lut,
        )
        self.assertEqual(int(plan.num_unique[0]), 2)
        self.assertEqual(list(plan.unique_experts[:2]), [1, 3])

        # All invalid sentinel edge case -> 0 unique experts
        all_neg = np.full((4, 4), -1, dtype=np.int32)
        plan0 = mod.ref_moe_radix_coalesce_u32(all_neg, 16)
        self.assertEqual(int(plan0.num_unique[0]), 0)
        self.assertTrue(np.all(plan0.unique_experts == -1))
        self.assertTrue(np.all(plan0.expert_offsets == 0))

    def test_cpu_engine_lut2_fp8_swiglu_dual_stage_and_runtime_hook(self) -> None:
        eng = mod.BatchedMoEExpertCoalescerEngine(default_arch="sm_120a")
        rng = np.random.default_rng(123)
        e_num, d_out, d_in = 16, 24, 64
        m, k = 8, 4
        ids, wts = mod.generate_speculative_tree_routing(m, k, e_num, distribution="zipf_tree", seed=5)
        x = (rng.standard_normal((m, d_in)) * 0.4).astype(np.float32)

        # LUT2 CPU forward
        pool = _make_synthetic_lut2_pool(e_num, d_out, d_in, group_size=32, seed=11)
        bias = (rng.standard_normal((e_num, d_out)) * 0.1).astype(np.float32)
        y_cpu = eng.grouped_lut2_moe_forward(
            x, pool, ids, wts, bias=bias, use_f16x2_lut=True, backend="cpu"
        )
        y_ref = mod.ref_uncoalesced_lut2_moe_f32(
            x, pool, ids, wts, bias=bias, use_f16x2_lut=True
        )
        self.assertLessEqual(float(np.max(np.abs(y_cpu - y_ref))), 1e-6)

        # FP8 CPU forward
        w_u8, sc_fp8, gs_fp8 = _make_synthetic_fp8_bank(e_num, d_out, d_in, group_size=32, seed=19)
        y_fp8 = eng.grouped_fp8_moe_forward(
            x, w_u8, sc_fp8, ids, wts, group_size=gs_fp8, bias=bias, backend="cpu"
        )
        y_fp8_ref = mod.ref_uncoalesced_fp8_moe_f32(
            x, w_u8, sc_fp8, ids, wts, group_size=gs_fp8, bias=bias
        )
        self.assertLessEqual(float(np.max(np.abs(y_fp8 - y_fp8_ref))), 1e-6)

        # Full SwiGLU MoE CPU forward
        gate_p = _make_synthetic_lut2_pool(e_num, 32, d_in, group_size=32, seed=21)
        up_p = _make_synthetic_lut2_pool(e_num, 32, d_in, group_size=32, seed=22)
        down_p = _make_synthetic_lut2_pool(e_num, d_in, 32, group_size=32, seed=23)
        y_sw = eng.grouped_swiglu_moe_forward(
            x, gate_p, up_p, down_p, ids, wts, use_f16x2_lut=False, backend="cpu"
        )
        y_sw_ref = mod.ref_swiglu_lut2_moe_f32(
            x, gate_p, up_p, down_p, ids, wts, use_f16x2_lut=False
        )
        self.assertLessEqual(float(np.max(np.abs(y_sw - y_sw_ref))), 1e-5)

        # Wave 38C DualStageLUT2ProjectionPool mixed-tier CPU forward
        s1_pool = _make_synthetic_lut2_pool(12, d_out, d_in, group_size=32, seed=31)
        s2_pool = _make_synthetic_lut2_pool(4, d_out, d_in, group_size=32, seed=32)
        fp8_w_raw = (rng.standard_normal((4, d_out, d_in)) * 0.25).astype(np.float32)
        fp8_u8_tier, fp8_sc_tier = quantize_fp8_e4m3_per_row(fp8_w_raw)
        s1_lut = np.array([i if i < 12 else -1 for i in range(e_num)], dtype=np.int32)
        s2_lut = np.array([i - 8 if 8 <= i < 12 else -1 for i in range(e_num)], dtype=np.int32)
        fp8_lut = np.array([i - 12 if i >= 12 else -1 for i in range(e_num)], dtype=np.int32)
        dual = DualStageLUT2ProjectionPool(
            proj_name="up",
            num_experts=e_num,
            n_rows=d_out,
            k_cols=d_in,
            group_size=32,
            scale_dtype="fp16",
            stage1_pool=s1_pool,
            stage2_pool=s2_pool,
            warm_fp8_weights_u8=fp8_u8_tier,
            warm_fp8_scales_f32=fp8_sc_tier,
            stage1_slot_lut=s1_lut,
            stage2_slot_lut=s2_lut,
            warm_fp8_slot_lut=fp8_lut,
        )
        y_dual = eng.grouped_dual_stage_lut2_pool_forward(
            x, dual, ids, wts, use_f16x2_lut=True, backend="cpu"
        )
        # Verify against manual per-expert dequantization
        y_dual_ref = np.zeros((m, d_out), dtype=np.float64)
        for ti in range(m):
            for si in range(k):
                w_e = dual.dequantize_expert(int(ids[ti, si]), use_f16_codebook=True).astype(np.float64)
                y_dual_ref[ti] += float(wts[ti, si]) * (w_e @ x[ti].astype(np.float64))
        self.assertLessEqual(float(np.max(np.abs(y_dual - y_dual_ref.astype(np.float32)))), 1e-5)

        # attach_to_qwen4_runtime & telemetry()
        mock_rt = SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": "sm_121a"},
            text_config=SimpleNamespace(
                num_experts=256,
                num_experts_per_tok=8,
                hidden_size=2048,
                moe_intermediate_size=1024,
            ),
            model=None,
        )
        attach_info = eng.attach_to_qwen4_runtime(mock_rt, auto_warmup=False)
        self.assertTrue(attach_info["attached"])
        self.assertTrue(attach_info["coalescer_eligible"])
        self.assertEqual(attach_info["arch"], "sm_121a")
        self.assertIs(getattr(mock_rt, "_batched_moe_coalescer"), eng)
        self.assertTrue(callable(getattr(mock_rt, "batched_moe_coalescer_telemetry")))

        tel = mock_rt.batched_moe_coalescer_telemetry()
        self.assertGreater(tel["mean_dedup_factor"], 1.0)
        self.assertGreater(tel["dram_bytes_saved_pct"], 0.0)
        self.assertIn("cubin_launches", tel)
        self.assertEqual(tel["arch"], "sm_121a")

        eng.detach_from_qwen4_runtime(mock_rt)
        self.assertIsNone(getattr(mock_rt, "_batched_moe_coalescer"))


# =============================================================================
# 4. Live RTX 5090 CUDA Tests (`sm_120a`, strictly `< 12 MB` PEAK VRAM!)
# =============================================================================
@unittest.skipUnless(_has_live_cuda(), "Live Blackwell CUDA GPU not available")
class TestWave41CLiveRTX5090CUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        cls.torch = torch
        cls.dev = torch.device("cuda:0")
        cls.eng = mod.BatchedMoEExpertCoalescerEngine()
        cls.warm = cls.eng.warmup(device_ordinal=0)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.eng.close()
        cls.torch.cuda.empty_cache()

    def test_gpu_coalescer_bit_exact_all_m_and_edge_cases(self) -> None:
        torch = self.torch
        distributions = ("zipf_tree", "zipf", "single_expert", "all_single", "all_disjoint", "uniform")
        for dist in distributions:
            for m in (1, 4, 8, 16, 32):
                ids_np, _ = mod.generate_speculative_tree_routing(
                    m, 8, 256, distribution=dist, seed=500 + m
                )
                ref = mod.ref_moe_radix_coalesce_u32(ids_np, 256)
                ids_gpu = torch.from_numpy(ids_np).to(device=self.dev, dtype=torch.int32)
                plan = self.eng.coalesce_experts(
                    ids_gpu, 256, record_gpu_telemetry=False, synchronize=True
                )
                self.assertEqual(int(plan.num_unique.item()), int(ref.num_unique[0]))
                self.assertTrue(np.array_equal(plan.unique_experts.cpu().numpy(), ref.unique_experts))
                self.assertTrue(np.array_equal(plan.expert_offsets.cpu().numpy(), ref.expert_offsets))
                self.assertTrue(np.array_equal(plan.sorted_token_idx.cpu().numpy(), ref.sorted_token_idx))
                self.assertTrue(np.array_equal(plan.sorted_slot_idx.cpu().numpy(), ref.sorted_slot_idx))

        # Test negative sentinels, slot_lut remapping, and fused zero_out_f32 (odd numel!)
        ids_mask = np.array([[0, -1, 10, 255], [10, 4, -2, 0], [-1, -1, -1, -1]], dtype=np.int32)
        lut = np.full((256,), -1, dtype=np.int32)
        lut[0] = 7
        lut[10] = 2
        lut[255] = 0
        ref_lut = mod.ref_moe_radix_coalesce_u32(ids_mask, 256, slot_lut=lut, slot_e_limit=16)
        zero_buf = torch.full((3, 19), 99.5, dtype=torch.float32, device=self.dev)  # 57 floats (not % 4!)
        plan_lut = self.eng.coalesce_experts(
            torch.from_numpy(ids_mask).to(device=self.dev),
            256,
            slot_lut=torch.from_numpy(lut).to(device=self.dev),
            slot_e_limit=16,
            zero_out_f32=zero_buf,
            record_gpu_telemetry=False,
            synchronize=True,
        )
        self.assertTrue(np.array_equal(plan_lut.unique_experts.cpu().numpy(), ref_lut.unique_experts))
        self.assertTrue(np.array_equal(plan_lut.expert_offsets.cpu().numpy(), ref_lut.expert_offsets))
        self.assertTrue(np.array_equal(plan_lut.sorted_token_idx.cpu().numpy(), ref_lut.sorted_token_idx))
        self.assertTrue(np.array_equal(plan_lut.sorted_slot_idx.cpu().numpy(), ref_lut.sorted_slot_idx))
        self.assertEqual(float(zero_buf.abs().max().item()), 0.0)

    def test_gpu_grouped_lut2_parity_across_m_edge_cases_and_dtypes(self) -> None:
        torch = self.torch
        torch.cuda.reset_peak_memory_stats(self.dev)
        vram_before = int(torch.cuda.memory_allocated(self.dev))
        rng = np.random.default_rng(707)

        # E=256, (128, 512) LUT2 pool = ~4.2 MiB (< 12 MB!)
        e_num, d_out, d_in = 256, 128, 512
        pool_cpu = _make_synthetic_lut2_pool(e_num, d_out, d_in, group_size=256, seed=71)
        pool_gpu = pool_cpu.to_torch(self.dev)
        bias_np = (rng.standard_normal((e_num, d_out)) * 0.05).astype(np.float32)
        bias_gpu = torch.from_numpy(bias_np).to(device=self.dev)

        for dist in ("zipf_tree", "single_expert", "all_disjoint"):
            for m in (1, 4, 8, 16, 32):
                ids_np, wts_np = mod.generate_speculative_tree_routing(
                    m, 8, e_num, distribution=dist, seed=800 + m
                )
                x_np = (rng.standard_normal((m, d_in)) * 0.35).astype(np.float32)
                ids_g = torch.from_numpy(ids_np).to(device=self.dev)
                wts_g = torch.from_numpy(wts_np).to(device=self.dev)

                for use_f16x2 in (False, True):
                    # Check FP32, BF16 (on M=8/16), and FP16 (on M=8)
                    dtypes = [torch.float32]
                    if m in (8, 16) and dist == "zipf_tree":
                        dtypes.extend([torch.bfloat16, torch.float16])
                    for dt in dtypes:
                        x_g = torch.from_numpy(x_np).to(device=self.dev, dtype=dt)
                        use_b = bias_gpu if (m == 8 and dt == torch.float32) else None
                        y_ref = mod.ref_uncoalesced_lut2_moe_f32(
                            x_g,
                            pool_cpu,
                            ids_np,
                            wts_np,
                            bias=bias_np if use_b is not None else None,
                            use_f16x2_lut=use_f16x2,
                        )
                        out_f32 = torch.empty((m, d_out), dtype=torch.float32, device=self.dev)
                        self.eng.grouped_lut2_moe_forward(
                            x_g,
                            pool_gpu,
                            ids_g,
                            wts_g,
                            bias=use_b,
                            out=out_f32,
                            use_f16x2_lut=use_f16x2,
                            synchronize=True,
                        )
                        max_err = float(np.max(np.abs(out_f32.cpu().numpy() - y_ref)))
                        self.assertLessEqual(
                            max_err,
                            1e-5,
                            f"LUT2 parity fail dist={dist} M={m} f16x2={use_f16x2} dt={dt}: err={max_err}",
                        )

        del pool_gpu, bias_gpu
        torch.cuda.empty_cache()

        # Non-aligned tail geometry (D_out=19 not div by 2/4/8, D_in=530 triggers K=512 + pair tail,
        # shared codebook, per-row fp32 scale!)
        pool_tail_cpu = _make_synthetic_lut2_pool(
            32, 19, 530, group_size=530, scale_dtype="fp32", codebook_per_expert=False, seed=89
        )
        pool_tail_gpu = pool_tail_cpu.to_torch(self.dev)
        ids_t, wts_t = mod.generate_speculative_tree_routing(11, 6, 32, distribution="zipf_tree", seed=99)
        x_t = (rng.standard_normal((11, 530)) * 0.3).astype(np.float32)
        for use_f16x2 in (False, True):
            y_ref_t = mod.ref_uncoalesced_lut2_moe_f32(
                x_t, pool_tail_cpu, ids_t, wts_t, use_f16x2_lut=use_f16x2
            )
            y_gpu_t = self.eng.grouped_lut2_moe_forward(
                torch.from_numpy(x_t).to(device=self.dev),
                pool_tail_gpu,
                torch.from_numpy(ids_t).to(device=self.dev),
                torch.from_numpy(wts_t).to(device=self.dev),
                use_f16x2_lut=use_f16x2,
                synchronize=True,
            )
            self.assertLessEqual(float(np.max(np.abs(y_gpu_t.cpu().numpy() - y_ref_t))), 1e-5)

        del pool_tail_gpu
        torch.cuda.empty_cache()
        peak_mb = max(0.0, (int(torch.cuda.max_memory_allocated(self.dev)) - vram_before) / (1024.0 * 1024.0))
        self.assertLess(peak_mb, 12.0, f"Peak VRAM {peak_mb:.2f} MB exceeded 12 MB budget!")

    def test_gpu_grouped_fp8_swiglu_and_dual_stage_parity(self) -> None:
        torch = self.torch
        rng = np.random.default_rng(909)

        # 1. FP8 across K=512, K=128 (D_in=256), and scalar tail (D_in=133, odd D_out=17)
        for d_out, d_in, gs, sc_dt in (
            (64, 512, 256, "fp16"),
            (64, 256, 256, "fp32"),
            (17, 133, 133, "fp32"),
        ):
            e_n = 32
            w_u8, sc_np, eff_gs = _make_synthetic_fp8_bank(
                e_n, d_out, d_in, group_size=gs, scale_dtype=sc_dt, seed=d_in
            )
            ids_np, wts_np = mod.generate_speculative_tree_routing(12, 8, e_n, distribution="zipf_tree", seed=d_out)
            x_np = (rng.standard_normal((12, d_in)) * 0.3).astype(np.float32)
            for dt in (torch.float32, torch.bfloat16):
                x_g = torch.from_numpy(x_np).to(device=self.dev, dtype=dt)
                y_ref = mod.ref_uncoalesced_fp8_moe_f32(
                    x_g, w_u8, sc_np, ids_np, wts_np, group_size=eff_gs
                )
                out_g = torch.empty((12, d_out), dtype=torch.float32, device=self.dev)
                self.eng.grouped_fp8_moe_forward(
                    x_g,
                    torch.from_numpy(w_u8).to(device=self.dev),
                    torch.from_numpy(sc_np).to(device=self.dev),
                    torch.from_numpy(ids_np).to(device=self.dev),
                    torch.from_numpy(wts_np).to(device=self.dev),
                    group_size=eff_gs,
                    out=out_g,
                    synchronize=True,
                )
                self.assertLessEqual(
                    float(np.max(np.abs(out_g.cpu().numpy() - y_ref))),
                    1e-5,
                    f"FP8 parity failed for ({d_out}, {d_in}, gs={gs}, dt={dt})",
                )

        # 2. Full GPU SwiGLU MoE (`coalesce ONCE -> gate + up per-slot -> SiLU*up -> down scatter-add`)
        e_sw, d_hid, d_ff = 16, 128, 256
        g_cpu = _make_synthetic_lut2_pool(e_sw, d_ff, d_hid, group_size=128, seed=401)
        u_cpu = _make_synthetic_lut2_pool(e_sw, d_ff, d_hid, group_size=128, seed=402)
        d_cpu = _make_synthetic_lut2_pool(e_sw, d_hid, d_ff, group_size=128, seed=403)
        ids_sw, wts_sw = mod.generate_speculative_tree_routing(8, 4, e_sw, distribution="zipf_tree", seed=404)
        x_sw = (rng.standard_normal((8, d_hid)) * 0.35).astype(np.float32)
        y_sw_ref = mod.ref_swiglu_lut2_moe_f32(x_sw, g_cpu, u_cpu, d_cpu, ids_sw, wts_sw, use_f16x2_lut=True)
        y_sw_gpu = self.eng.grouped_swiglu_moe_forward(
            torch.from_numpy(x_sw).to(device=self.dev),
            g_cpu.to_torch(self.dev),
            u_cpu.to_torch(self.dev),
            d_cpu.to_torch(self.dev),
            torch.from_numpy(ids_sw).to(device=self.dev),
            torch.from_numpy(wts_sw).to(device=self.dev),
            use_f16x2_lut=True,
            synchronize=True,
        )
        self.assertLessEqual(float(np.max(np.abs(y_sw_gpu.cpu().numpy() - y_sw_ref))), 1e-5)

        # 3. Wave 38C DualStageLUT2ProjectionPool (Stage-1 LUT2 + Stage-2 LUT2 + Warm FP8) on GPU!
        e_ds, d_o, d_i = 16, 64, 128
        s1_c = _make_synthetic_lut2_pool(12, d_o, d_i, group_size=128, seed=501)
        s2_c = _make_synthetic_lut2_pool(4, d_o, d_i, group_size=128, seed=502)
        fp8_raw = (rng.standard_normal((4, d_o, d_i)) * 0.2).astype(np.float32)
        fp8_u8, fp8_sc = quantize_fp8_e4m3_per_row(fp8_raw)
        dual_cpu = DualStageLUT2ProjectionPool(
            proj_name="up",
            num_experts=e_ds,
            n_rows=d_o,
            k_cols=d_i,
            group_size=128,
            scale_dtype="fp16",
            stage1_pool=s1_c,
            stage2_pool=s2_c,
            warm_fp8_weights_u8=fp8_u8,
            warm_fp8_scales_f32=fp8_sc,
            stage1_slot_lut=np.array([i if i < 12 else -1 for i in range(e_ds)], dtype=np.int32),
            stage2_slot_lut=np.array([i - 8 if 8 <= i < 12 else -1 for i in range(e_ds)], dtype=np.int32),
            warm_fp8_slot_lut=np.array([i - 12 if i >= 12 else -1 for i in range(e_ds)], dtype=np.int32),
        )
        dual_gpu = dual_cpu.to_torch(self.dev)
        ids_ds, wts_ds = mod.generate_speculative_tree_routing(8, 4, e_ds, distribution="zipf_tree", seed=505)
        x_ds = (rng.standard_normal((8, d_i)) * 0.3).astype(np.float32)
        y_ds_gpu = self.eng.grouped_dual_stage_lut2_pool_forward(
            torch.from_numpy(x_ds).to(device=self.dev),
            dual_gpu,
            torch.from_numpy(ids_ds).to(device=self.dev),
            torch.from_numpy(wts_ds).to(device=self.dev),
            use_f16x2_lut=True,
            synchronize=True,
        )
        y_ds_ref = np.zeros((8, d_o), dtype=np.float64)
        for ti in range(8):
            for si in range(4):
                w_e = dual_cpu.dequantize_expert(int(ids_ds[ti, si]), use_f16_codebook=True).astype(np.float64)
                y_ds_ref[ti] += float(wts_ds[ti, si]) * (w_e @ x_ds[ti].astype(np.float64))
        self.assertLessEqual(float(np.max(np.abs(y_ds_gpu.cpu().numpy() - y_ds_ref.astype(np.float32)))), 1e-5)

    def test_cudagraph_zero_sync_capture_and_dynamic_routing_replay(self) -> None:
        torch = self.torch
        rng = np.random.default_rng(1234)
        e_num, d_out, d_in, m, k = 64, 128, 512, 16, 8
        pool_cpu = _make_synthetic_lut2_pool(e_num, d_out, d_in, group_size=256, seed=601)
        pool_gpu = pool_cpu.to_torch(self.dev)

        self.eng.reset_telemetry()
        sc = self.eng._get_or_alloc_scratch(self.dev)
        ids_buf = torch.zeros((m, k), dtype=torch.int32, device=self.dev)
        wts_buf = torch.ones((m, k), dtype=torch.float32, device=self.dev)
        x_buf = torch.randn((m, d_in), dtype=torch.float32, device=self.dev)
        out_buf = torch.zeros((m, d_out), dtype=torch.float32, device=self.dev)

        # Warmup on side stream before CUDAGraph capture
        torch.cuda.synchronize(self.dev)
        s = torch.cuda.Stream(device=self.dev)
        with torch.cuda.stream(s):
            for _ in range(2):
                p = self.eng.coalesce_experts(
                    ids_buf, e_num, zero_out_f32=out_buf, scratch=sc, stream=int(s.cuda_stream)
                )
                self.eng.grouped_lut2_moe_forward(
                    x_buf,
                    pool_gpu,
                    ids_buf,
                    wts_buf,
                    plan=p,
                    out=out_buf,
                    accum_out=True,
                    use_f16x2_lut=True,
                    scratch=sc,
                    stream=int(s.cuda_stream),
                )
        torch.cuda.synchronize(self.dev)
        self.eng.reset_telemetry()

        # Capture entire coalesce + grouped LUT2 MoE into ONE CUDAGraph (ZERO host syncs!)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            p = self.eng.coalesce_experts(
                ids_buf, e_num, zero_out_f32=out_buf, scratch=sc, stream=int(s.cuda_stream)
            )
            self.eng.grouped_lut2_moe_forward(
                x_buf,
                pool_gpu,
                ids_buf,
                wts_buf,
                plan=p,
                out=out_buf,
                accum_out=True,
                use_f16x2_lut=True,
                scratch=sc,
                stream=int(s.cuda_stream),
            )
        torch.cuda.synchronize(self.dev)

        # Replay the SAME CUDAGraph across wildly different routing topologies!
        for step_idx, dist in enumerate(("single_expert", "all_disjoint", "zipf_tree")):
            ids_np, wts_np = mod.generate_speculative_tree_routing(
                m, k, e_num, distribution=dist, seed=700 + step_idx
            )
            x_np = (rng.standard_normal((m, d_in)) * 0.35).astype(np.float32)
            ids_buf.copy_(torch.from_numpy(ids_np))
            wts_buf.copy_(torch.from_numpy(wts_np))
            x_buf.copy_(torch.from_numpy(x_np))
            g.replay()
            torch.cuda.synchronize(self.dev)
            y_ref = mod.ref_uncoalesced_lut2_moe_f32(
                x_np, pool_cpu, ids_np, wts_np, use_f16x2_lut=True
            )
            err = float(np.max(np.abs(out_buf.cpu().numpy() - y_ref)))
            self.assertLessEqual(err, 1e-5, f"CUDAGraph replay fail on dist={dist}: err={err}")

        tel = self.eng.telemetry()
        self.assertGreaterEqual(tel["gpu_coalesce_events"], 3)
        self.assertGreater(tel["mean_dedup_factor"], 1.5)
        self.assertGreater(tel["dram_bytes_saved_pct"], 30.0)
        self.assertTrue(tel["zero_spill_verified"])
        del g, s, pool_gpu
        torch.cuda.empty_cache()

    def test_live_gpu_benchmark_under_12mb_vram_and_speedup(self) -> None:
        res = self.eng.benchmark_live_gpu(
            m_values=(8, 16),
            top_k=8,
            num_experts=256,
            lut2_shape=(256, 512),
            fp8_shape=(128, 256),
            graph_reps=20,
            replay_iters=6,
            seed=42,
        )
        self.assertEqual(len(res), 2)
        for r in res:
            self.assertTrue(r.zero_spill_verified)
            self.assertLess(r.peak_vram_mb, 12.0, f"Peak VRAM {r.peak_vram_mb} MB >= 12 MB!")
            self.assertLess(r.coalesce_us, 15.0)
            self.assertLessEqual(r.max_abs_err_lut2, 1e-5)
            self.assertIsNotNone(r.max_abs_err_fp8)
            self.assertLessEqual(float(r.max_abs_err_fp8), 1e-5)
            self.assertGreater(r.dedup_factor, 2.5)
            self.assertGreater(r.speedup_lut2, 1.0)


if __name__ == "__main__":
    unittest.main()
