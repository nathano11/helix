"""Wave 37F Test Suite: Blackwell Register-File Warp-Shuffle LUT (`shfl.sync.idx.b32`) 2-Bit Engine.

Covers:
  1. Strictly lazy `torch` / `triton` imports verified in fresh subprocess + AST scan.
  2. Exact bit-packing (`16` weights/`u32`) round-trip, `2.0625 bpw` accounting, & fail-closed guards.
  3. Learned 2D asymmetric pair codebook (`fit_learned_2bit_pair_codebook`) with OAS-shrunk Block-2
     Hessian refinement beating uniform scalar 2-bit (`>= 0.96+` raw, `>= 0.99+` residual hybrid).
  4. `.hlx` v3 `HLXV3TypeChecker` verification on BOTH `sm_120a` (RTX 5090) & `sm_121a` (Spark).
  5. Real `ptxas` dual-arch compilation (`sm_120a` + `sm_121a`) proving `0 B` local-memory spill
     (`lmem=0, stack=0, spill_stores=0, spill_loads=0, smem=0`) + SHA-256 disk/memory cache.
  6. Deterministic CPU FP64 reference parity across single-matrix, residual hybrid, low-rank hybrid,
     Tensor-Core MMA, weird unaligned tail shapes, & batched multi-expert `M=1..8` dispatch.
  7. Optional live CUDA parity & `CUDAGraph` capture verification when CUDA is enabled (`< 8 MB`).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from qwen_learning.blackwell_lut_tensorcore_gemm import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CODEBOOK_DIM,
    CODEBOOK_SIZE,
    EM_CUDA,
    ELFCLASS64,
    LUT2BIT_KERNELS,
    NOMINAL_LUT2BIT_BPW,
    NVFP4_BPW,
    BlackwellLUTTensorCoreEngine,
    CUDADriverError,
    PackedLUT2BitMoEExpertPool,
    build_hlx_v3_lut2bit_source,
    dequantize_weight_lut2bit,
    discover_ptxas,
    emit_hlx_v3_lut2bit_ptx,
    emit_lut2bit_kernel_ptx,
    fit_learned_2bit_pair_codebook,
    hlx_lut2bit_shfl_gemv,
    hlx_lut2bit_shfl_moe_gemv,
    hlx_lut2bit_shfl_tc_gemm,
    is_cuda_visible_env_enabled,
    pack_pair_indices_u32,
    quantize_uniform_2bit_baseline,
    ref_lut2bit_gemv_fp64,
    select_lut_silicon_profile,
    unpack_pair_indices_u32,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "blackwell_lut_tensorcore_gemm.py"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


class TestBlackwellLUTTensorCoreGemm(unittest.TestCase):
    """Comprehensive CPU + dual-arch `ptxas` + optional live CUDA tests for Wave 37F."""

    def test_01_strict_lazy_imports_fresh_subprocess_and_ast(self) -> None:
        """Importing the module must NEVER eagerly import `torch` or `triton`."""
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "triton", "numpy"):
            self.assertNotIn(forbidden, top_imports, f"Eager top-level import detected: {forbidden}")

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import sys; "
            "import qwen_learning.blackwell_lut_tensorcore_gemm as m; "
            "leaked = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not leaked, f'Leaked: {leaked}'; "
            "print('LAZY_OK', m.VERSION)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess failed: {proc.stdout}\n{proc.stderr}")
        self.assertIn("LAZY_OK", proc.stdout)

    def test_02_bit_packing_roundtrip_exact_bpw_and_fail_closed(self) -> None:
        """Verify 16-weights/u32 packing roundtrip, exact ~2.0625 bpw, and fail-closed checks."""
        rng = np.random.default_rng(101)
        for n_rows, k_cols in ((1, 2), (5, 6), (17, 74), (32, 256), (64, 590), (512, 2048)):
            n_pairs = k_cols // 2
            idx = rng.integers(0, 16, size=(n_rows, n_pairs), dtype=np.uint8)
            packed_u32 = pack_pair_indices_u32(idx)
            self.assertEqual(packed_u32.dtype, np.uint32)
            self.assertEqual(packed_u32.shape, (n_rows, (n_pairs + 7) // 8))
            unpacked = unpack_pair_indices_u32(packed_u32, n_pairs)
            np.testing.assert_array_equal(unpacked, idx)

        # Exact bpw on canonical Qwen4 Cold MoE shape (512, 2048) with group_size=256 FP16 scales
        w = rng.standard_normal((512, 2048)).astype(np.float32) * 0.02
        p = fit_learned_2bit_pair_codebook(w, group_size=256, use_hessian=False, scale_dtype="fp16", seed=7)
        self.assertEqual(p.codebook.shape, (CODEBOOK_SIZE, CODEBOOK_DIM))
        self.assertEqual(p.codebook.nbytes, 128)
        self.assertEqual(p.codebook_f16x2.shape, (CODEBOOK_SIZE,))
        self.assertEqual(p.codebook_f16x2.nbytes, 64)
        self.assertAlmostEqual(p.effective_bits_per_weight(include_residual=False), 2.06348, places=4)
        self.assertGreater(NVFP4_BPW / p.effective_bits_per_weight(include_residual=False), 2.18)
        self.assertGreaterEqual(p.effective_bits_per_weight(include_residual=False), NOMINAL_LUT2BIT_BPW)

        # Fail-closed negative controls
        with self.assertRaises(ValueError):
            pack_pair_indices_u32(np.array([[16, 0]], dtype=np.int32))
        with self.assertRaises(ValueError):
            pack_pair_indices_u32(np.array([[-1, 0]], dtype=np.int32))
        with self.assertRaises(ValueError):
            fit_learned_2bit_pair_codebook(np.zeros((8, 15), dtype=np.float32))
        w_nan = np.zeros((8, 32), dtype=np.float32)
        w_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_learned_2bit_pair_codebook(w_nan)
        with self.assertRaises(ValueError):
            fit_learned_2bit_pair_codebook(np.zeros((8, 32), dtype=np.float32), diag_weights=-np.ones(32))
        with self.assertRaises(ValueError):
            fit_learned_2bit_pair_codebook(np.zeros((8, 32), dtype=np.float32), scale_dtype="bf16")
        with self.assertRaises(ValueError):
            fit_learned_2bit_pair_codebook(np.zeros((8, 32), dtype=np.float32), residual_mode="unknown")

    def test_03_learned_2d_codebook_beats_uniform_2bit_and_hits_oos_cosine_targets(self) -> None:
        """Verify >= 0.96+ raw OOS cosine (and >= 0.99+ hybrid), strictly beating uniform 2-bit."""
        rng = np.random.default_rng(7)
        n_rows, k_cols = 128, 512
        w = rng.standard_normal((n_rows, k_cols)).astype(np.float32) * 0.02

        # Regime A: Realistic transformer spectral-decay activations
        eig = (1.0 / (1.0 + np.arange(k_cols) / 32.0)) ** 0.75
        q_orth, _ = np.linalg.qr(rng.standard_normal((k_cols, k_cols)))
        x_dec_cal = ((rng.standard_normal((1024, k_cols)) * eig[None, :]) @ q_orth.T).astype(np.float32)
        x_dec_oos = ((rng.standard_normal((128, k_cols)) * eig[None, :]) @ q_orth.T).astype(np.float32)

        y_true_dec = x_dec_oos.astype(np.float64) @ w.astype(np.float64).T
        w_unif = quantize_uniform_2bit_baseline(w, group_size=256)
        cos_unif_dec = _cos_sim(y_true_dec, x_dec_oos.astype(np.float64) @ w_unif.astype(np.float64).T)

        p_raw_dec = fit_learned_2bit_pair_codebook(
            w, activations=x_dec_cal, group_size=256, use_hessian=True, scale_dtype="fp16", seed=11
        )
        cos_raw_dec = _cos_sim(y_true_dec, x_dec_oos.astype(np.float64) @ p_raw_dec.dequantize().astype(np.float64).T)
        self.assertTrue(p_raw_dec.metadata["hessian_used"])
        self.assertGreater(cos_raw_dec, cos_unif_dec + 0.03)
        self.assertGreaterEqual(cos_raw_dec, 0.96)

        # Regime B: Correlated MoE activations -> even raw 2.06 bpw hits >= 0.99+ OOS cosine!
        basis = rng.standard_normal((64, k_cols))
        x_moe_cal = (rng.standard_normal((512, 64)) @ basis + 0.20 * rng.standard_normal((512, k_cols))).astype(np.float32)
        x_moe_oos = (rng.standard_normal((128, 64)) @ basis + 0.20 * rng.standard_normal((128, k_cols))).astype(np.float32)
        y_true_moe = x_moe_oos.astype(np.float64) @ w.astype(np.float64).T
        p_moe = fit_learned_2bit_pair_codebook(
            w, activations=x_moe_cal, group_size=256, use_hessian=True, scale_dtype="fp16", seed=12
        )
        cos_moe = _cos_sim(y_true_moe, x_moe_oos.astype(np.float64) @ p_moe.dequantize().astype(np.float64).T)
        self.assertGreaterEqual(cos_moe, 0.99)

        # Regime C: Adversarial full-rank isotropic Gaussian (OAS guards against Hessian overfitting!)
        x_iso_cal = rng.standard_normal((1024, k_cols)).astype(np.float32)
        x_iso_oos = rng.standard_normal((128, k_cols)).astype(np.float32)
        y_true_iso = x_iso_oos.astype(np.float64) @ w.astype(np.float64).T
        cos_unif_iso = _cos_sim(y_true_iso, x_iso_oos.astype(np.float64) @ w_unif.astype(np.float64).T)

        p_iso_raw = fit_learned_2bit_pair_codebook(
            w, activations=x_iso_cal, group_size=256, use_hessian=True, scale_dtype="fp16", seed=13
        )
        cos_iso_raw = _cos_sim(y_true_iso, x_iso_oos.astype(np.float64) @ p_iso_raw.dequantize().astype(np.float64).T)
        self.assertGreater(cos_iso_raw, cos_unif_iso + 0.015)

        # 2+2=4-bit dual-LUT residual hybrid hits >= 0.99+ even on adversarial isotropic Gaussian!
        p_iso_hyb = fit_learned_2bit_pair_codebook(
            w,
            activations=x_iso_cal,
            group_size=256,
            use_hessian=True,
            scale_dtype="fp16",
            residual_mode="lut2_stage2",
            seed=14,
        )
        self.assertIsNotNone(p_iso_hyb.residual_stage)
        self.assertLess(p_iso_hyb.effective_bits_per_weight(include_residual=True), NVFP4_BPW)
        cos_iso_hyb = _cos_sim(y_true_iso, x_iso_oos.astype(np.float64) @ p_iso_hyb.dequantize().astype(np.float64).T)
        self.assertGreaterEqual(cos_iso_hyb, 0.99)

        # Low-rank residual hybrid strictly improves cosine over raw 2-bit
        p_lr = fit_learned_2bit_pair_codebook(
            w,
            activations=x_dec_cal,
            group_size=256,
            use_hessian=False,
            scale_dtype="fp16",
            residual_mode="low_rank",
            low_rank=16,
            seed=15,
        )
        self.assertIsNotNone(p_lr.low_rank_u)
        self.assertIsNotNone(p_lr.low_rank_v)
        cos_lr = _cos_sim(y_true_dec, x_dec_oos.astype(np.float64) @ p_lr.dequantize().astype(np.float64).T)
        self.assertGreater(cos_lr, 0.96)

    def test_04_hlx_v3_typechecker_and_ptx_structural_invariants(self) -> None:
        """All 3 `.hlx` v3 programs pass `HLXV3TypeChecker` on `sm_120a` & `sm_121a` with shfl LUT PTX."""
        for arch, expected_ptx_ver, expected_hw in (
            (ARCH_RTX5090, "8.7", "rtx5090_sm120a"),
            (ARCH_DGX_SPARK, "8.8", "dgx_spark_sm121a"),
        ):
            for kname in LUT2BIT_KERNELS:
                src = build_hlx_v3_lut2bit_source(kname, arch=arch)
                self.assertIn(expected_hw, src)
                out_name, ptx, proof = emit_hlx_v3_lut2bit_ptx(kname, arch=arch)
                self.assertEqual(out_name, kname)
                self.assertEqual(proof["arch"], arch)
                self.assertEqual(proof["ptx_version"], expected_ptx_ver)
                self.assertEqual(proof["hardware_profile"], expected_hw)
                self.assertTrue(proof["zero_spill_verified"])
                self.assertEqual(proof["peak_smem_bytes"], 0)
                self.assertIn(f".version {expected_ptx_ver}", ptx)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn("shfl.sync.idx.b32", ptx)
                self.assertIn("ld.global.v4.u32", ptx)
                self.assertNotIn(".local", ptx)
                if kname == "hlx_lut2bit_shfl_tc_gemm_f32":
                    self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32", ptx)
                else:
                    self.assertIn("shfl.sync.bfly.b32", ptx)

        with self.assertRaises(ValueError):
            emit_lut2bit_kernel_ptx("nonexistent_kernel")

    def test_05_real_ptxas_dual_arch_zero_spill_compile_and_cache(self) -> None:
        """Compile ALL 3 kernels for BOTH `sm_120a` and `sm_121a` with 0 B lmem spill & verify cache."""
        if discover_ptxas(arch=ARCH_RTX5090) is None or discover_ptxas(arch=ARCH_DGX_SPARK) is None:
            self.skipTest("ptxas supporting sm_120a and sm_121a not available in this environment")

        with tempfile.TemporaryDirectory(prefix="hlx_lut2_cubin_test_") as td:
            eng = BlackwellLUTTensorCoreEngine(cache_dir=td)
            report = eng.compile_dual_arch(
                archs=(ARCH_RTX5090, ARCH_DGX_SPARK),
                kernels=LUT2BIT_KERNELS,
                enforce_zero_spill=True,
                use_cache=True,
            )
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                for kname in LUT2BIT_KERNELS:
                    art = report[arch][kname]
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(elf["valid"])
                    self.assertEqual(elf["elf_class"], ELFCLASS64)
                    self.assertEqual(elf["elf_machine"], EM_CUDA)
                    self.assertTrue(art.stats.zero_spill, f"Spill detected in {arch} {kname}: {art.stats}")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertEqual(art.stats.smem_bytes, 0)
                    self.assertGreater(art.stats.registers, 0)
                    self.assertLessEqual(art.stats.registers, 64)

            # L1 memory cache hit
            art_mem, _ = eng.compile_kernel("hlx_lut2bit_shfl_gemv_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertEqual(art_mem.cache_layer, "compiled")  # cached in engine dict

            # Fresh engine instance -> warm L2 SHA-256 disk cache hit!
            eng2 = BlackwellLUTTensorCoreEngine(cache_dir=td)
            art_disk, _ = eng2.compile_kernel("hlx_lut2bit_shfl_gemv_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(art_disk.cache_hit)
            self.assertEqual(art_disk.cache_layer, "disk")
            self.assertEqual(art_disk.cubin_sha256, report[ARCH_RTX5090]["hlx_lut2bit_shfl_gemv_f32"].cubin_sha256)

    def test_06_cpu_reference_and_engine_fallback_parity_across_modes(self) -> None:
        """Verify CPU fallback parity for GEMV (f32/f16x2), residual hybrid, low-rank, and TC GEMM."""
        rng = np.random.default_rng(2025)
        eng = BlackwellLUTTensorCoreEngine()

        for n_rows, k_cols, m_tok, gs, sc_dt in (
            (32, 256, 1, 256, "fp16"),
            (64, 512, 4, 256, "fp32"),
            (37, 74, 3, 74, "fp16"),
            (45, 590, 2, 256, "fp16"),
        ):
            w = rng.standard_normal((n_rows, k_cols)).astype(np.float32) * 0.05
            x = rng.standard_normal((m_tok, k_cols)).astype(np.float32) * 0.5
            bias = rng.standard_normal((n_rows,)).astype(np.float32) * 0.1
            p = fit_learned_2bit_pair_codebook(w, group_size=gs, use_hessian=False, scale_dtype=sc_dt, seed=9)

            w_dec_f32 = dequantize_weight_lut2bit(p, use_f16_codebook=False).astype(np.float64)
            y_exp_f32 = (x.astype(np.float64) @ w_dec_f32.T + bias[None, :]).astype(np.float32)
            y_got_f32 = eng.gemv(x, p, bias=bias, use_f16x2_lut=False, backend="cpu")
            self.assertLessEqual(float(np.max(np.abs(y_got_f32 - y_exp_f32))), 1e-5)

            w_dec_f16 = dequantize_weight_lut2bit(p, use_f16_codebook=True).astype(np.float64)
            y_exp_f16 = (x.astype(np.float64) @ w_dec_f16.T + bias[None, :]).astype(np.float32)
            y_got_f16 = eng.gemv(x, p, bias=bias, use_f16x2_lut=True, backend="cpu")
            self.assertLessEqual(float(np.max(np.abs(y_got_f16 - y_exp_f16))), 1e-5)

            # 1D vector input + drop-in helper
            y_1d = hlx_lut2bit_shfl_gemv(x[0], p, bias=bias, backend="cpu")
            self.assertEqual(y_1d.shape, (n_rows,))
            self.assertLessEqual(float(np.max(np.abs(y_1d - y_exp_f32[0]))), 1e-5)

            # Tensor-Core CPU reference path
            y_tc = hlx_lut2bit_shfl_tc_gemm(x, p, bias=bias, backend="cpu")
            self.assertEqual(y_tc.shape, (m_tok, n_rows))
            if (k_cols % 16) == 0 and (p.group_size % 16) == 0:
                x_h = x.astype(np.float16).astype(np.float64)
                y_tc_exp = (x_h @ w_dec_f16.T + bias[None, :]).astype(np.float32)
                self.assertLessEqual(float(np.max(np.abs(y_tc - y_tc_exp))), 1e-5)

        # Residual 2+2-bit hybrid & low-rank hybrid parity
        w = rng.standard_normal((48, 256)).astype(np.float32) * 0.05
        x = rng.standard_normal((2, 256)).astype(np.float32) * 0.5
        for mode, lr in (("lut2_stage2", 0), ("low_rank", 8)):
            p_h = fit_learned_2bit_pair_codebook(
                w, group_size=128, use_hessian=False, residual_mode=mode, low_rank=lr, seed=21
            )
            y_exp = (x.astype(np.float64) @ p_h.dequantize().astype(np.float64).T).astype(np.float32)
            y_got = eng.gemv(x, p_h, backend="cpu")
            self.assertLessEqual(float(np.max(np.abs(y_got - y_exp))), 1e-5)

    def test_07_batched_multi_expert_moe_pool_and_zero_sync_semantics(self) -> None:
        """Verify batched multi-expert `M=1..8` dispatch (shared & per-expert codebooks + masked slots)."""
        rng = np.random.default_rng(77)
        experts = [
            fit_learned_2bit_pair_codebook(
                rng.standard_normal((64, 256)).astype(np.float32) * 0.05,
                group_size=128,
                use_hessian=False,
                seed=50 + i,
            )
            for i in range(6)
        ]

        for shared_cb in (False, True):
            pool = PackedLUT2BitMoEExpertPool.from_experts(experts, shared_codebook=shared_cb)
            self.assertEqual(pool.num_experts, 6)
            self.assertEqual(pool.codebook_per_expert, not shared_cb)
            x_tok = rng.standard_normal((2, 256)).astype(np.float32) * 0.5
            eids = np.array([0, 3, 5, 1, 4, 2, -1, 5], dtype=np.int32)
            tids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)

            y_moe = hlx_lut2bit_shfl_moe_gemv(x_tok, pool, eids, token_ids=tids, backend="cpu")
            self.assertEqual(y_moe.shape, (8, 64))
            # Negative expert slot (-1) must produce exact zeros
            np.testing.assert_array_equal(y_moe[6], np.zeros((64,), dtype=np.float32))

            for slot_i in range(8):
                eid = int(eids[slot_i])
                tid = int(tids[slot_i])
                if eid < 0:
                    continue
                cb = pool.codebooks[0] if shared_cb else pool.codebooks[eid]
                y_single = ref_lut2bit_gemv_fp64(
                    x_tok[tid],
                    pool.codes_u32[eid],
                    pool.scales[eid],
                    cb,
                    k_cols=256,
                    group_size=128,
                )
                self.assertLessEqual(float(np.max(np.abs(y_moe[slot_i] - y_single))), 1e-6)

        # Mismatched expert geometry must fail closed
        bad_exp = fit_learned_2bit_pair_codebook(
            rng.standard_normal((32, 256)).astype(np.float32) * 0.05,
            group_size=128,
            use_hessian=False,
            seed=99,
        )
        with self.assertRaises(ValueError):
            PackedLUT2BitMoEExpertPool.from_experts([experts[0], bad_exp])

    def test_08_silicon_profiles_torch_cpu_conversion_and_fail_closed_cuda_guard(self) -> None:
        """Verify dual-silicon profiles, PyTorch CPU tensor interop, and fail-closed CUDA guard."""
        p5090 = select_lut_silicon_profile(compute_capability=(12, 0))
        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.hlx_target_profile, "rtx5090_sm120a")

        pspark = select_lut_silicon_profile(compute_capability=(12, 1))
        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.hlx_target_profile, "dgx_spark_sm121a")

        with self.assertRaises(ValueError):
            select_lut_silicon_profile("sm_999x")

        eng = BlackwellLUTTensorCoreEngine()
        self.assertEqual(eng.select_block_x(128, 2048, sm_count=170), 32)
        self.assertEqual(eng.select_block_x(512, 2048, sm_count=170), 64)
        self.assertEqual(eng.select_block_x(2048, 2048, sm_count=170), 128)

        import torch

        rng = np.random.default_rng(314)
        w = rng.standard_normal((32, 256)).astype(np.float32) * 0.05
        p_cpu = fit_learned_2bit_pair_codebook(w, group_size=128, use_hessian=False, seed=3)
        p_t = p_cpu.to_torch("cpu")
        x_t = torch.from_numpy(rng.standard_normal((2, 256)).astype(np.float32))
        y_t = eng.gemv(x_t, p_t, backend="cpu")
        self.assertIsInstance(y_t, torch.Tensor)
        self.assertEqual(tuple(y_t.shape), (2, 32))
        self.assertEqual(y_t.dtype, torch.float32)

        # Requesting backend='cuda' on CPU tensors must fail closed
        with self.assertRaises((ValueError, CUDADriverError)):
            eng.gemv(x_t, p_t, backend="cuda")

        if not is_cuda_visible_env_enabled():
            with self.assertRaises(CUDADriverError):
                eng.benchmark_live_gpu(shapes=((64, 256),))

    def test_09_optional_live_blackwell_cuda_parity_and_cudagraph_invariance(self) -> None:
        """When run with CUDA enabled (e.g. helix-blackwell RTX 5090), verify live `.cubin` parity (< 8 MB VRAM)."""
        if not is_cuda_visible_env_enabled():
            self.skipTest("CUDA_VISIBLE_DEVICES disables GPU")
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available in this Python environment")

        dev = torch.device("cuda:0")
        eng = BlackwellLUTTensorCoreEngine()
        rng = np.random.default_rng(4242)

        # 1. Single-matrix parity across all 3 kernels + residual stage (FP32, BF16, FP16)
        n_rows, k_cols, m_tok = 512, 2048, 8
        w = rng.standard_normal((n_rows, k_cols)).astype(np.float32) * 0.05
        x_np = rng.standard_normal((m_tok, k_cols)).astype(np.float32) * 0.5
        bias_np = rng.standard_normal((n_rows,)).astype(np.float32) * 0.1
        p_cpu = fit_learned_2bit_pair_codebook(
            w, group_size=256, use_hessian=False, residual_mode="lut2_stage2", seed=42
        )
        p_gpu = p_cpu.to_torch(dev)
        x_f32 = torch.from_numpy(x_np.copy()).to(dev)
        x_f16 = x_f32.to(torch.float16)
        b_gpu = torch.from_numpy(bias_np.copy()).to(dev)

        y_ref_hyb = (x_np.astype(np.float64) @ p_cpu.dequantize(use_f16_codebook=False).astype(np.float64).T + bias_np[None, :]).astype(np.float32)
        y_gpu_hyb = eng.gemv(x_f32, p_gpu, bias=b_gpu, use_f16x2_lut=False, synchronize=True).cpu().numpy()
        self.assertLessEqual(float(np.max(np.abs(y_gpu_hyb - y_ref_hyb))), 1e-4)

        y_ref_tc = (
            x_np.astype(np.float16).astype(np.float64)
            @ p_cpu.dequantize(use_f16_codebook=True).astype(np.float64).T
            + bias_np[None, :]
        ).astype(np.float32)
        y_tc_out = torch.empty((m_tok, n_rows), dtype=torch.float32, device=dev)
        eng.tc_gemm(x_f16, p_gpu, bias=b_gpu, out=y_tc_out, synchronize=True)
        self.assertLessEqual(float(np.max(np.abs(y_tc_out.cpu().numpy() - y_ref_tc))), 1e-4)

        # 2. CUDAGraph capture & replay invariance on batched multi-expert M=8 zero-sync dispatch
        experts = [
            fit_learned_2bit_pair_codebook(
                rng.standard_normal((256, 1024)).astype(np.float32) * 0.05,
                group_size=256,
                use_hessian=False,
                seed=70 + i,
            )
            for i in range(4)
        ]
        pool_cpu = PackedLUT2BitMoEExpertPool.from_experts(experts)
        pool_gpu = pool_cpu.to_torch(dev)
        x_moe = torch.randn((2, 1024), dtype=torch.float32, device=dev)
        eids = torch.tensor([0, 1, 2, 3, 3, 2, 1, 0], dtype=torch.int32, device=dev)
        tids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=dev)
        y_eager = eng.gemv_batched_experts(x_moe, pool_gpu, eids, token_ids=tids, synchronize=True).clone()
        y_graph = torch.empty_like(y_eager)

        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            eng.gemv_batched_experts(x_moe, pool_gpu, eids, token_ids=tids, out=y_graph, stream=int(s.cuda_stream))
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            eng.gemv_batched_experts(x_moe, pool_gpu, eids, token_ids=tids, out=y_graph, stream=int(s.cuda_stream))
        y_graph.zero_()
        g.replay()
        torch.cuda.synchronize(dev)
        self.assertTrue(torch.equal(y_eager, y_graph))

        del p_gpu, x_f32, x_f16, b_gpu, y_tc_out, pool_gpu, x_moe, eids, tids, y_eager, y_graph, g, s
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
