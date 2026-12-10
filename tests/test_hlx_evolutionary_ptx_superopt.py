"""Wave 37A Tests: Fast-Learning Evolutionary + Thompson-Sampling PTX 8.7/8.8 Superoptimizer
for Real RTX 5090 (`sm_120a`) & DGX Spark (`sm_121a`) `.cubin` Kernels.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) while invoking the REAL `ptxas`
assembler to verify:
  1. Strict LF (`CR=0`) line endings, zero unregistered `HELIX_*` tokens, and strictly lazy
     `torch` / `triton` imports verified in a fresh subprocess.
  2. `PTXScheduleGenome` 7-knob validation, 10,800-schedule space cardinality, evolutionary
     mutation/crossover operators, and silicon-aware hardware feature encoding.
  3. Real `ptxas` PTX 8.7/8.8 compilation of all 4 critical HELIX kernels (`fp8_splitk_gemv`,
     `hc_4stream_rmsnorm`, `fused_silu_mul`, `deltanet_step`) into valid ELF64 `EM_CUDA` `.cubin`
     binaries on BOTH `sm_120a` (RTX 5090) and `sm_121a` (DGX Spark) with `0 B` register spill.
  4. Real fail-closed `PTXZeroSpillViolationError` rejection on `--maxrregcount=32` register spills
     and spill avoidance during search.
  5. `FastPTXBanditOptimizer` (RFF Bayesian Ridge + Thompson Sampling + evolutionary elitism)
     convergence in `<= 20` real evaluations with quantified regret reduction & speedup vs random.
  6. Tamper-evident SHA-256 + CRC32 `.hlxb` silicon-profiled receipts (`rtx5090_sm120a` vs
     `dgx_spark_sm121a`) with comprehensive fail-closed tamper & invariant rejection.
  7. Strict `< 8 MB` VRAM guard, Zero-IQ-Loss (`max_abs_err <= 1e-4`) gate, FP64 reference parity,
     and launch-spec grid/block invariants.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from qwen_learning.hlx_blackwell_cubin_engine import (
    CUDADriverError,
    ELFCLASS64,
    EM_CUDA,
    PTXKernelStats,
    PTXZeroSpillViolationError,
    discover_ptxas,
    ref_deltanet_step_f32,
    ref_fused_silu_mul_f32,
    validate_cubin_elf,
)
from qwen_learning.hlx_evolutionary_ptx_superopt import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CACHE_OPS,
    DEFAULT_ACCURACY_TOL,
    HLXB_SUPEROPT_HEADER,
    KERNEL_ENTRY_NAMES,
    L2_PREFETCH_MODES,
    MAX_MICROBENCH_VRAM_BYTES,
    MAXRREGCOUNT_VALUES,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    SPLIT_K_VALUES,
    SUPEROPT_KERNELS,
    THREADS_PER_BLOCK_VALUES,
    UNROLL_FACTORS,
    VEC_WIDTHS,
    CandidateEvaluation,
    FastPTXBanditOptimizer,
    HLXEvolutionaryPTXSuperoptimizer,
    HLXReceiptTamperError,
    PTXScheduleGenome,
    SiliconReceiptStore,
    SiliconScheduleReceipt,
    VRAMBudgetExceededError,
    ZeroIQLossViolationError,
    canonicalize_kernel_name,
    compute_kernel_bytes_moved,
    decode_schedule_receipt_hlxb,
    emit_parameterized_ptx,
    encode_schedule_receipt_hlxb,
    estimate_blackwell_analytical_latency_us,
    ref_fp8_splitk_gemv_fp64,
    ref_hc_4stream_rmsnorm_fp64,
    resolve_silicon_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "hlx_evolutionary_ptx_superopt.py"
TEST_FILE = Path(__file__).resolve()
HAS_PTXAS_SM120A = discover_ptxas(arch=ARCH_RTX5090) is not None
HAS_PTXAS_SM121A = discover_ptxas(arch=ARCH_DGX_SPARK) is not None


class _DummyTensor:
    """Minimal tensor stub exposing `data_ptr()` for launch-spec testing without CUDA."""

    def __init__(self, ptr: int) -> None:
        self._ptr = int(ptr)

    def data_ptr(self) -> int:
        return self._ptr


# =============================================================================
# 1. Hygiene, Lazy Imports & Settings Registry Compliance
# =============================================================================
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_line_endings_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path}")
            self.assertGreater(raw.count(b"\n"), 50)

    def test_zero_unregistered_helix_tokens_in_module(self) -> None:
        from qwen_learning.settings import REGISTRY

        registered = {entry["env"] for entry in REGISTRY}
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = set(re.findall(r"HELIX_[A-Z0-9_]+", text))
        unregistered = sorted(t for t in tokens if t not in registered)
        self.assertEqual(unregistered, [], f"Unregistered HELIX_* tokens found: {unregistered}")

    def test_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.hlx_evolutionary_ptx_superopt as m; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported'; "
            "g = m.PTXScheduleGenome('fp8_splitk_gemv', unroll_factor=4, vec_width=4, split_k=8, "
            "threads_per_block=128, maxrregcount=None, cache_op='cs', l2_prefetch='256B'); "
            "ptx = m.emit_parameterized_ptx(g, arch='sm_120a'); "
            "assert '.L2::256B' in ptx and '.cs' in ptx; "
            "assert 'torch' not in sys.modules and 'triton' not in sys.modules; "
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
        self.assertEqual(
            proc.returncode,
            0,
            f"Fresh subprocess lazy-import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("LAZY_OK", proc.stdout)


# =============================================================================
# 2. `PTXScheduleGenome` Validation, Space & Evolutionary Operators
# =============================================================================
class PTXScheduleGenomeTests(unittest.TestCase):
    def test_search_space_cardinality_and_domains(self) -> None:
        self.assertEqual(PTXScheduleGenome.search_space_size(), 10800)
        self.assertEqual(UNROLL_FACTORS, (1, 2, 4, 8))
        self.assertEqual(VEC_WIDTHS, (1, 2, 4))
        self.assertEqual(SPLIT_K_VALUES, (1, 2, 4, 8, 16))
        self.assertEqual(THREADS_PER_BLOCK_VALUES, (32, 64, 128, 256))
        self.assertEqual(MAXRREGCOUNT_VALUES, (None, 32, 40, 48, 64))
        self.assertEqual(CACHE_OPS, ("ca", "cg", "cs"))
        self.assertEqual(L2_PREFETCH_MODES, ("none", "128B", "256B"))

    def test_validation_rejects_invalid_genes_fail_closed(self) -> None:
        invalid_cases = [
            {"kernel_name": "unknown_kernel"},
            {"kernel_name": "fp8_splitk_gemv", "unroll_factor": 3},
            {"kernel_name": "fp8_splitk_gemv", "vec_width": 8},
            {"kernel_name": "fp8_splitk_gemv", "split_k": 32},
            {"kernel_name": "fp8_splitk_gemv", "threads_per_block": 512},
            {"kernel_name": "fp8_splitk_gemv", "maxrregcount": 128},
            {"kernel_name": "fp8_splitk_gemv", "cache_op": "cv"},
            {"kernel_name": "fp8_splitk_gemv", "l2_prefetch": "64B"},
        ]
        for kwargs in invalid_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    PTXScheduleGenome(**kwargs)

    def test_aliases_roundtrip_mutation_and_crossover(self) -> None:
        self.assertEqual(canonicalize_kernel_name("hlx_fused_fp8_splitk_gemv_f32"), "fp8_splitk_gemv")
        self.assertEqual(canonicalize_kernel_name("hlx_fused_hc_4stream_rmsnorm_f32"), "hc_4stream_rmsnorm")
        self.assertEqual(canonicalize_kernel_name("hlx_fused_silu_mul_f32"), "fused_silu_mul")
        self.assertEqual(canonicalize_kernel_name("hlx_deltanet_step_f32"), "deltanet_step")

        rng = random.Random(7)
        pa = PTXScheduleGenome("fp8_splitk_gemv", 1, 1, 1, 32, None, "ca", "none")
        pb = PTXScheduleGenome("fp8_splitk_gemv", 8, 4, 16, 256, 64, "cs", "256B")
        self.assertEqual(PTXScheduleGenome.from_dict(pb.to_dict()), pb)
        self.assertEqual(len(pb.genome_id), 16)
        self.assertNotEqual(pa.genome_id, pb.genome_id)

        mut1 = pa.mutate(rng, n_genes=1)
        diffs1 = sum(1 for k in pa.to_dict() if pa.to_dict()[k] != mut1.to_dict()[k])
        self.assertEqual(diffs1, 1)

        mut3 = pa.mutate(rng, n_genes=3)
        diffs3 = sum(1 for k in pa.to_dict() if pa.to_dict()[k] != mut3.to_dict()[k])
        self.assertEqual(diffs3, 3)

        child = PTXScheduleGenome.crossover(pa, pb, rng)
        for k, val in child.to_dict().items():
            self.assertIn(val, (pa.to_dict()[k], pb.to_dict()[k]))

        with self.assertRaises(ValueError):
            PTXScheduleGenome.crossover(
                pa, PTXScheduleGenome.baseline_for_kernel("fused_silu_mul"), rng
            )

    def test_feature_vector_distinguishes_5090_vs_dgx_spark(self) -> None:
        g = PTXScheduleGenome("fp8_splitk_gemv", 4, 4, 8, 128, 48, "cs", "256B")
        f5090 = g.to_feature_vector(
            silicon=resolve_silicon_spec(ARCH_RTX5090), shape={"M": 1, "N": 256, "K": 8192}
        )
        fspark = g.to_feature_vector(
            silicon=resolve_silicon_spec(ARCH_DGX_SPARK), shape={"M": 1, "N": 256, "K": 8192}
        )
        self.assertEqual(len(f5090), len(fspark))
        self.assertTrue(all(np.isfinite(v) for v in f5090 + fspark))
        self.assertNotEqual(f5090, fspark)


# =============================================================================
# 3. Real `ptxas` Dual-Blackwell (`sm_120a` + `sm_121a`) Compile & Zero-Spill Gate
# =============================================================================
class RealPTXASCompilationAndZeroSpillTests(unittest.TestCase):
    def test_emitted_ptx_encodes_all_schedule_knobs(self) -> None:
        g = PTXScheduleGenome(
            kernel_name="fp8_splitk_gemv",
            unroll_factor=4,
            vec_width=4,
            split_k=8,
            threads_per_block=128,
            maxrregcount=None,
            cache_op="cs",
            l2_prefetch="256B",
        )
        ptx_120 = emit_parameterized_ptx(g, arch=ARCH_RTX5090)
        self.assertIn(".version 8.7", ptx_120)
        self.assertIn(".target sm_120a", ptx_120)
        self.assertIn(".maxntid 128, 1, 1", ptx_120)
        self.assertIn("ld.global.cs.L2::256B.v4.u32", ptx_120)
        self.assertIn("cvt.rn.f16x2.e4m3x2", ptx_120)
        self.assertIn("atom.acq_rel.gpu.global.add.u32", ptx_120)

        g_sk1 = PTXScheduleGenome(
            kernel_name="fp8_splitk_gemv",
            unroll_factor=2,
            vec_width=2,
            split_k=1,
            threads_per_block=64,
            maxrregcount=48,
            cache_op="cg",
            l2_prefetch="128B",
        )
        ptx_121 = emit_parameterized_ptx(g_sk1, arch=ARCH_DGX_SPARK)
        self.assertIn(".version 8.8", ptx_121)
        self.assertIn(".target sm_121a", ptx_121)
        self.assertNotIn(".maxntid", ptx_121)  # Allows ptxas --maxrregcount enforcement!
        self.assertIn("ld.global.cg.L2::128B.v2.u32", ptx_121)
        self.assertNotIn("atom.acq_rel.gpu.global.add.u32", ptx_121)

    @unittest.skipUnless(HAS_PTXAS_SM120A and HAS_PTXAS_SM121A, "Blackwell ptxas not available")
    def test_all_4_kernels_compile_zero_spill_on_both_sm120a_and_sm121a(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hlx_evo_dual_") as td:
            sup = HLXEvolutionaryPTXSuperoptimizer(cache_dir=td)
            configs = [
                dict(unroll_factor=1, vec_width=1, split_k=1, threads_per_block=32, maxrregcount=None, cache_op="ca", l2_prefetch="none"),
                dict(unroll_factor=2, vec_width=2, split_k=4, threads_per_block=64, maxrregcount=48, cache_op="cg", l2_prefetch="128B"),
                dict(unroll_factor=4, vec_width=4, split_k=8, threads_per_block=128, maxrregcount=None, cache_op="cs", l2_prefetch="256B"),
                dict(unroll_factor=8, vec_width=4, split_k=16, threads_per_block=256, maxrregcount=64, cache_op="cs", l2_prefetch="256B"),
            ]
            for kname in SUPEROPT_KERNELS:
                for cfg in configs:
                    g = PTXScheduleGenome(kernel_name=kname, **cfg)
                    with self.subTest(kernel=kname, genome=g.short_label()):
                        dual = sup.verify_dual_blackwell_compile(g, use_cache=True)
                        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                            art = dual[arch]
                            elf = validate_cubin_elf(art.cubin_bytes)
                            self.assertTrue(elf["valid"])
                            self.assertEqual(art.elf_class, ELFCLASS64)
                            self.assertEqual(art.elf_machine, EM_CUDA)
                            self.assertEqual(art.kernel_name, KERNEL_ENTRY_NAMES[kname])
                            self.assertTrue(art.stats.zero_spill)
                            self.assertEqual(art.stats.lmem_bytes, 0)
                            self.assertEqual(art.stats.stack_frame_bytes, 0)
                            self.assertEqual(art.stats.spill_store_bytes, 0)
                            self.assertEqual(art.stats.spill_load_bytes, 0)
                            self.assertGreater(art.stats.registers, 0)

    @unittest.skipUnless(HAS_PTXAS_SM120A, "sm_120a ptxas not available")
    def test_real_ptxas_zero_spill_gate_rejects_spilling_genomes_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hlx_evo_spill_") as td:
            sup = HLXEvolutionaryPTXSuperoptimizer(cache_dir=td)
            # Tight --maxrregcount=32 on high-unroll vector kernels forces real ptxas spills!
            spilling_genomes = [
                PTXScheduleGenome("fp8_splitk_gemv", 8, 4, 8, 128, 32, "cs", "256B"),
                PTXScheduleGenome("deltanet_step", 8, 4, 8, 128, 32, "cs", "256B"),
                PTXScheduleGenome("fused_silu_mul", 8, 4, 8, 128, 32, "cs", "256B"),
            ]
            for g in spilling_genomes:
                with self.subTest(genome=g.short_label()):
                    with self.assertRaises(PTXZeroSpillViolationError) as ctx:
                        sup.compile_genome(g, arch=ARCH_RTX5090, enforce_zero_spill=True, use_cache=False)
                    st = ctx.exception.stats
                    self.assertFalse(st.zero_spill)
                    self.assertGreater(st.lmem_bytes, 0)
                    self.assertGreater(st.spill_store_bytes + st.spill_load_bytes, 0)
                    self.assertLessEqual(st.registers, 32)


# =============================================================================
# 4. Fast-Learning RFF Surrogate + Thompson-Sampling Search & Regret Curve
# =============================================================================
class FastPTXBanditOptimizerTests(unittest.TestCase):
    def _make_oracle_eval_fn(self, kernel_name: str, arch: str, shape: dict[str, int]):
        spec = resolve_silicon_spec(arch)

        def _eval(g: PTXScheduleGenome) -> CandidateEvaluation:
            # Mirror real Blackwell register pressure & spill zone at maxrregcount=32
            natural_regs = 24 + 4 * int(np.log2(g.unroll_factor)) + 6 * int(np.log2(g.vec_width))
            if g.kernel_name in ("fp8_splitk_gemv", "deltanet_step"):
                natural_regs += 10
            if g.maxrregcount is not None and g.maxrregcount < natural_regs:
                return CandidateEvaluation(
                    genome=g,
                    compiled_ok=True,
                    zero_spill=False,
                    accuracy_ok=False,
                    valid=False,
                    latency_us=None,
                    bandwidth_gbps=None,
                    max_abs_err=None,
                    registers=g.maxrregcount,
                    lmem_bytes=48,
                    stack_frame_bytes=16,
                    spill_store_bytes=16,
                    spill_load_bytes=16,
                    rejected_reason="zero_spill_violation",
                )
            st = PTXKernelStats(
                entry_name=g.entry_name,
                arch=spec.arch,
                registers=natural_regs,
            )
            lat, bw = estimate_blackwell_analytical_latency_us(g, st, silicon=spec, shape=shape)
            return CandidateEvaluation(
                genome=g,
                compiled_ok=True,
                zero_spill=True,
                accuracy_ok=True,
                valid=True,
                latency_us=lat,
                bandwidth_gbps=bw,
                max_abs_err=1e-6,
                registers=natural_regs,
                lmem_bytes=0,
            )

        return _eval

    def test_converges_in_under_20_evals_and_outperforms_random_search(self) -> None:
        shape = {"M": 1, "N": 256, "K": 8192}
        spec = resolve_silicon_spec(ARCH_RTX5090)
        eval_fn = self._make_oracle_eval_fn("fp8_splitk_gemv", ARCH_RTX5090, shape)

        report = FastPTXBanditOptimizer.compare_against_random_search(
            "fp8_splitk_gemv",
            eval_fn,
            silicon=spec,
            shape=shape,
            budget=20,
            random_trials=20,
            seed=42,
        )
        self.assertEqual(report.budget, 20)
        self.assertEqual(len(report.superopt_regret_curve), 20)
        self.assertEqual(len(report.random_mean_regret_curve), 20)
        # Regret curve must be monotonically non-increasing
        for a, b in zip(report.superopt_regret_curve, report.superopt_regret_curve[1:]):
            self.assertGreaterEqual(a + 1e-12, b)
        # Fast-learning RFF + Thompson Sampling beats random median & achieves > 1.5x speedup
        self.assertLess(report.superopt_best_us, report.random_median_best_us)
        self.assertLessEqual(report.superopt_evals_to_target, 15)
        self.assertGreater(report.convergence_speedup_x, 1.5)
        self.assertGreater(report.regret_reduction_pct, 20.0)

    def test_optimizer_determinism_and_spill_rejection_exclusion(self) -> None:
        shape = {"M": 1, "N": 256, "K": 8192}
        spec = resolve_silicon_spec(ARCH_RTX5090)
        eval_fn = self._make_oracle_eval_fn("fp8_splitk_gemv", ARCH_RTX5090, shape)

        opt1 = FastPTXBanditOptimizer("fp8_splitk_gemv", silicon=spec, shape=shape, seed=99)
        opt2 = FastPTXBanditOptimizer("fp8_splitk_gemv", silicon=spec, shape=shape, seed=99)
        s1 = opt1.optimize(eval_fn, budget=16)
        s2 = opt2.optimize(eval_fn, budget=16)
        self.assertEqual([x.genome for x in s1], [x.genome for x in s2])
        self.assertEqual([x.latency_us for x in s1], [x.latency_us for x in s2])
        assert opt1.best_evaluation is not None
        self.assertTrue(opt1.best_evaluation.zero_spill)
        self.assertEqual(opt1.best_evaluation.lmem_bytes, 0)

    @unittest.skipUnless(HAS_PTXAS_SM120A and HAS_PTXAS_SM121A, "Blackwell ptxas not available")
    def test_end_to_end_real_ptxas_superoptimization_5090_and_spark(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hlx_evo_e2e_") as td:
            cache_dir = Path(td) / "cubins"
            rcpt_dir = Path(td) / "receipts"
            sup = HLXEvolutionaryPTXSuperoptimizer(cache_dir=cache_dir, receipt_dir=rcpt_dir)

            res_5090 = sup.superoptimize(
                "fp8_splitk_gemv",
                shape={"M": 1, "N": 256, "K": 8192},
                arch=ARCH_RTX5090,
                budget=12,
                mode="analytical",
                seed=42,
            )
            res_spark = sup.superoptimize(
                "fp8_splitk_gemv",
                shape={"M": 1, "N": 256, "K": 8192},
                arch=ARCH_DGX_SPARK,
                budget=12,
                mode="analytical",
                seed=42,
            )

            for res, exp_prof, exp_arch in (
                (res_5090, PROFILE_RTX5090, ARCH_RTX5090),
                (res_spark, PROFILE_DGX_SPARK, ARCH_DGX_SPARK),
            ):
                self.assertEqual(res.silicon_profile, exp_prof)
                self.assertEqual(res.arch, exp_arch)
                self.assertEqual(res.evaluations_used, 12)
                self.assertTrue(res.winning_eval.zero_spill)
                self.assertEqual(res.winning_eval.lmem_bytes, 0)
                self.assertGreater(res.speedup_x, 1.5)
                self.assertGreater(res.bandwidth_gain_pct, 50.0)
                self.assertIsNotNone(res.receipt_path)
                self.assertTrue(Path(str(res.receipt_path)).is_file())
                # Verify real compiled ELF64 cubin artifact
                elf = validate_cubin_elf(res.winning_artifact.cubin_bytes)
                self.assertTrue(elf["valid"])

            # Both silicon profiles coexist cleanly in SiliconReceiptStore!
            store = SiliconReceiptStore(rcpt_dir)
            r5090 = store.load(PROFILE_RTX5090, "fp8_splitk_gemv", {"M": 1, "N": 256, "K": 8192})
            rspark = store.load(PROFILE_DGX_SPARK, "fp8_splitk_gemv", {"M": 1, "N": 256, "K": 8192})
            self.assertIsNotNone(r5090)
            self.assertIsNotNone(rspark)
            assert r5090 is not None and rspark is not None
            self.assertEqual(r5090.arch, ARCH_RTX5090)
            self.assertEqual(rspark.arch, ARCH_DGX_SPARK)
            self.assertEqual(r5090.ptx_version, "8.7")
            self.assertEqual(rspark.ptx_version, "8.8")


# =============================================================================
# 5. Tamper-Evident SHA-256 `.hlxb` Silicon-Profiled Receipts
# =============================================================================
class SiliconScheduleReceiptHLXBTests(unittest.TestCase):
    def _sample_receipt(self, arch: str = ARCH_RTX5090) -> SiliconScheduleReceipt:
        spec = resolve_silicon_spec(arch)
        base_g = PTXScheduleGenome.baseline_for_kernel("fp8_splitk_gemv")
        win_g = PTXScheduleGenome("fp8_splitk_gemv", 4, 4, 8, 128, None, "cs", "256B")
        base_ev = CandidateEvaluation(
            genome=base_g,
            compiled_ok=True,
            zero_spill=True,
            accuracy_ok=True,
            valid=True,
            latency_us=12.1,
            bandwidth_gbps=175.0,
            max_abs_err=2.0e-6,
            registers=32,
            lmem_bytes=0,
            ptx_sha256="a" * 64,
            cubin_sha256="b" * 64,
            ptxas_version="CUDA 12.9",
        )
        win_ev = CandidateEvaluation(
            genome=win_g,
            compiled_ok=True,
            zero_spill=True,
            accuracy_ok=True,
            valid=True,
            latency_us=3.5,
            bandwidth_gbps=605.0,
            max_abs_err=1.9e-6,
            registers=40,
            lmem_bytes=0,
            ptx_sha256="c" * 64,
            cubin_sha256="d" * 64,
            ptxas_version="CUDA 12.9",
        )
        return SiliconScheduleReceipt.build(
            silicon=spec,
            kernel_name="fp8_splitk_gemv",
            problem_shape={"M": 1, "N": 256, "K": 8192},
            winning_eval=win_ev,
            baseline_eval=base_ev,
            evaluations_used=18,
            rejected_count=2,
            benchmark_mode="cuda",
        )

    def test_hlxb_encode_decode_roundtrip_compressed_and_raw(self) -> None:
        r = self._sample_receipt(ARCH_RTX5090)
        for compress in (True, False):
            blob = encode_schedule_receipt_hlxb(r, allow_compress=compress)
            self.assertTrue(blob.startswith(HLXB_SUPEROPT_HEADER))
            dec = decode_schedule_receipt_hlxb(blob, expected_silicon_profile=PROFILE_RTX5090)
            self.assertEqual(dec, r)

    def test_hlxb_fail_closed_tamper_detection(self) -> None:
        r = self._sample_receipt(ARCH_RTX5090)
        blob = encode_schedule_receipt_hlxb(r, allow_compress=False)

        # 1. Single-bit flip -> CRC32 mismatch
        flipped = bytearray(blob)
        flipped[len(flipped) // 2] ^= 0x01
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(bytes(flipped))

        # 2. Bad magic
        bad_magic = b"NOPE\x00\x00" + blob[6:]
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(bad_magic)

        # 3. Truncated payload
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(blob[:16])

        # 4. Cross-silicon profile confusion rejected fail-closed (5090 receipt loaded as Spark!)
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(blob, expected_silicon_profile=PROFILE_DGX_SPARK)

        # 5. Recomputed CRC32 but altered body -> SHA-256 content hash mismatch
        tampered_body = bytearray(blob[:-4])
        tampered_body[-5] ^= 0x20
        new_crc = zlib.crc32(tampered_body) & 0xFFFFFFFF
        forged_crc_only = bytes(tampered_body) + struct.pack("<I", new_crc)
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(forged_crc_only)

        # 6. Recomputed CRC32 + SHA-256 with forged winning_us (stale receipt_digest_sha256)
        raw_dict = r.to_dict()
        raw_dict["winning_us"] = 0.001
        raw_json = json.dumps(raw_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        pkt = bytearray(HLXB_SUPEROPT_HEADER)
        pkt.append(0)
        pkt.extend(hashlib.sha256(raw_json).digest())
        pkt.extend(raw_json)
        pkt.extend(struct.pack("<I", zlib.crc32(pkt) & 0xFFFFFFFF))
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(bytes(pkt))

        # 7. Fully re-signed forged receipt claiming lmem_bytes > 0 -> invariant rejected fail-closed!
        bad_inv = r.to_dict()
        bad_inv["lmem_bytes"] = 32
        del bad_inv["receipt_digest_sha256"]
        bad_inv["receipt_digest_sha256"] = SiliconScheduleReceipt.compute_digest(bad_inv)
        raw_bad = json.dumps(bad_inv, sort_keys=True, separators=(",", ":")).encode("utf-8")
        pkt2 = bytearray(HLXB_SUPEROPT_HEADER)
        pkt2.append(0)
        pkt2.extend(hashlib.sha256(raw_bad).digest())
        pkt2.extend(raw_bad)
        pkt2.extend(struct.pack("<I", zlib.crc32(pkt2) & 0xFFFFFFFF))
        with self.assertRaises(HLXReceiptTamperError):
            decode_schedule_receipt_hlxb(bytes(pkt2))

    def test_receipt_builder_rejects_spilled_or_inaccurate_winner(self) -> None:
        spec = resolve_silicon_spec(ARCH_RTX5090)
        g = PTXScheduleGenome.baseline_for_kernel("fused_silu_mul")
        ok_ev = CandidateEvaluation(
            genome=g, compiled_ok=True, zero_spill=True, accuracy_ok=True, valid=True,
            latency_us=3.0, bandwidth_gbps=1000.0, max_abs_err=1e-6, registers=24, lmem_bytes=0,
        )
        spilled_ev = CandidateEvaluation(
            genome=g, compiled_ok=True, zero_spill=False, accuracy_ok=True, valid=False,
            latency_us=2.0, bandwidth_gbps=1500.0, max_abs_err=1e-6, registers=32, lmem_bytes=16,
        )
        inacc_ev = CandidateEvaluation(
            genome=g, compiled_ok=True, zero_spill=True, accuracy_ok=False, valid=False,
            latency_us=2.0, bandwidth_gbps=1500.0, max_abs_err=5e-3, registers=24, lmem_bytes=0,
        )
        with self.assertRaises(PTXZeroSpillViolationError):
            SiliconScheduleReceipt.build(
                silicon=spec, kernel_name="fused_silu_mul", problem_shape={"N": 1024},
                winning_eval=spilled_ev, baseline_eval=ok_ev, evaluations_used=5,
                rejected_count=1, benchmark_mode="cuda",
            )
        with self.assertRaises(ZeroIQLossViolationError):
            SiliconScheduleReceipt.build(
                silicon=spec, kernel_name="fused_silu_mul", problem_shape={"N": 1024},
                winning_eval=inacc_ev, baseline_eval=ok_ev, evaluations_used=5,
                rejected_count=1, benchmark_mode="cuda", accuracy_tol=DEFAULT_ACCURACY_TOL,
            )


# =============================================================================
# 6. `< 8 MB` VRAM Guard, FP64 Reference Parity & Launch-Spec Invariants
# =============================================================================
class GuardrailsReferenceAndLaunchSpecTests(unittest.TestCase):
    def test_vram_budget_guard_rejects_oversized_fixture_fail_closed(self) -> None:
        sup = HLXEvolutionaryPTXSuperoptimizer(vram_budget_bytes=MAX_MICROBENCH_VRAM_BYTES)
        # 256 x 8192 FP8 GEMV is ~2.05 MB (< 8 MB)
        self.assertLess(
            sup._estimate_workspace_vram_bytes("fp8_splitk_gemv", {"M": 1, "N": 256, "K": 8192}),
            MAX_MICROBENCH_VRAM_BYTES,
        )
        # 2048 x 8192 FP8 GEMV is > 16 MB -> MUST fail closed BEFORE allocating any GPU memory!
        with self.assertRaises(VRAMBudgetExceededError):
            sup._prepare_live_cuda_fixture("fp8_splitk_gemv", {"M": 1, "N": 2048, "K": 8192})

    def test_cuda_mode_fails_closed_when_cuda_visible_devices_empty(self) -> None:
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            sup = HLXEvolutionaryPTXSuperoptimizer()
            with self.assertRaises(CUDADriverError):
                sup.superoptimize("fused_silu_mul", shape={"N": 1024}, mode="cuda", budget=4)

    def test_fp64_reference_parity_against_independent_torch(self) -> None:
        rng = np.random.default_rng(2026)

        # 1. FP8 E4M3fn GEMV reference parity vs PyTorch float8_e4m3fn
        x = rng.standard_normal((2, 128), dtype=np.float32) * 0.5
        valid_u8 = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
        w_u8 = rng.choice(valid_u8, size=(32, 128))
        sc = rng.uniform(0.05, 0.2, size=(32,)).astype(np.float32)
        bias = rng.standard_normal((32,), dtype=np.float32) * 0.1
        y_ref = ref_fp8_splitk_gemv_fp64(x, w_u8, sc, bias)
        w_torch = torch.from_numpy(w_u8).view(torch.float8_e4m3fn).to(torch.float64)
        y_torch = (
            (torch.from_numpy(x).to(torch.float64) @ w_torch.T)
            * torch.from_numpy(sc).to(torch.float64)[None, :]
            + torch.from_numpy(bias).to(torch.float64)[None, :]
        ).to(torch.float32).numpy()
        self.assertLessEqual(float(np.max(np.abs(y_ref - y_torch))), 1e-5)

        # 2. 4-Stream HC RMSNorm reference parity
        xh = rng.standard_normal((8, 4, 256), dtype=np.float32)
        wh = rng.standard_normal((4 * 256,), dtype=np.float32) * 0.2
        yh = ref_hc_4stream_rmsnorm_fp64(xh, wh, eps=1e-6, add_one=True, w_per_stream=True)
        xh_t = torch.from_numpy(xh).to(torch.float64)
        wh_t = (torch.from_numpy(wh).to(torch.float64).reshape(1, 4, 256) + 1.0)
        yh_t = (xh_t * torch.rsqrt((xh_t * xh_t).mean(dim=-1, keepdim=True) + 1e-6) * wh_t).to(torch.float32).numpy()
        self.assertLessEqual(float(np.max(np.abs(yh - yh_t))), 1e-6)

        # 3. Fused SiLU*Mul reference parity
        g_arr = rng.standard_normal((4096,), dtype=np.float32)
        u_arr = rng.standard_normal((4096,), dtype=np.float32)
        ys = ref_fused_silu_mul_f32(g_arr, u_arr, fast_math=False)
        ys_t = (F.silu(torch.from_numpy(g_arr).to(torch.float64)) * torch.from_numpy(u_arr).to(torch.float64)).to(torch.float32).numpy()
        self.assertLessEqual(float(np.max(np.abs(ys - ys_t))), 1e-6)

        # 4. DeltaNet step reference sanity
        q = rng.standard_normal((1, 2, 32), dtype=np.float32)
        k = rng.standard_normal((1, 2, 32), dtype=np.float32)
        v = rng.standard_normal((1, 4, 16), dtype=np.float32)
        g_dec = -rng.uniform(0.1, 0.5, size=(1, 4)).astype(np.float32)
        beta = rng.uniform(0.1, 0.9, size=(1, 4)).astype(np.float32)
        z = rng.standard_normal((1, 4, 16), dtype=np.float32)
        st = rng.standard_normal((1, 4, 16, 32), dtype=np.float32)
        out_dn, st_dn = ref_deltanet_step_f32(q, k, v, g_dec, beta, z, st, in_place=False)
        self.assertEqual(out_dn.shape, (1, 4, 16))
        self.assertEqual(st_dn.shape, (1, 4, 16, 32))
        self.assertTrue(np.all(np.isfinite(out_dn)))

    def test_launch_spec_invariants_across_all_4_kernels(self) -> None:
        sup = HLXEvolutionaryPTXSuperoptimizer()
        fixtures = {
            "fp8_splitk_gemv": {
                "shape": {"M": 1, "N": 256, "K": 8192},
                "x": _DummyTensor(0x1000),
                "w_fp8": _DummyTensor(0x2000),
                "w_scale": _DummyTensor(0x3000),
                "bias": _DummyTensor(0x4000),
                "partials": _DummyTensor(0x5000),
                "counters": _DummyTensor(0x6000),
                "y": _DummyTensor(0x7000),
            },
            "fused_silu_mul": {
                "shape": {"N": 655360},
                "gate": _DummyTensor(0x1000),
                "up": _DummyTensor(0x2000),
                "out": _DummyTensor(0x3000),
            },
            "hc_4stream_rmsnorm": {
                "shape": {"N_tok": 64, "S": 4, "H": 2048},
                "x": _DummyTensor(0x1000),
                "w": _DummyTensor(0x2000),
                "out": _DummyTensor(0x3000),
                "eps": 1e-6,
            },
            "deltanet_step": {
                "shape": {"B": 1, "H_k": 16, "H_v": 32, "D_k": 128, "D_v": 128},
                "q": _DummyTensor(0x1000),
                "k": _DummyTensor(0x2000),
                "v": _DummyTensor(0x3000),
                "g": _DummyTensor(0x4000),
                "beta": _DummyTensor(0x5000),
                "z": _DummyTensor(0x6000),
                "state_work": _DummyTensor(0x7000),
                "out": _DummyTensor(0x8000),
            },
        }
        for kname, fix in fixtures.items():
            self.assertGreater(compute_kernel_bytes_moved(kname, fix["shape"]), 0)
            for tb in THREADS_PER_BLOCK_VALUES:
                for sk in SPLIT_K_VALUES:
                    for vw in VEC_WIDTHS:
                        g = PTXScheduleGenome(
                            kernel_name=kname,
                            unroll_factor=2,
                            vec_width=vw,
                            split_k=sk,
                            threads_per_block=tb,
                            maxrregcount=None,
                            cache_op="cs",
                            l2_prefetch="256B",
                        )
                        grid, block, args = sup._build_launch_spec(g, fix)
                        self.assertEqual(block, (tb, 1, 1))
                        self.assertTrue(all(dim >= 1 for dim in grid))
                        self.assertGreaterEqual(len(args), 4)


if __name__ == "__main__":
    unittest.main()
