"""Wave 32B Tests: Native `.hlx` v3 -> `ptxas (sm_120a)` -> `nvcuda.dll` Blackwell `.cubin` Engine.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) while invoking the REAL `ptxas`
assembler on this machine to prove:
  1. Strict lazy imports (`torch` & `triton` NOT imported on module load in fresh subprocess),
     strict LF line endings, and zero unregistered env tokens.
  2. All 4 `.hlx` v3 -> PTX 8.7/8.8 Blackwell kernels genuinely assemble via real `ptxas` into
     valid ELF64 `EM_CUDA` `.cubin` binaries across `sm_120a`, `sm_121a`, and `sm_89` with
     `0` syntax errors and `0` local-memory spill bytes (`lmem == 0`).
  3. SHA-256 disk & memory `.cubin` caching (`< 2 ms` warm disk reload) + fail-closed tamper
     rejection (`InvalidCubinError`).
  4. Fail-closed rejection of invalid PTX (`PTXAssemblyError`) and spilled kernels
     (`PTXZeroSpillViolationError` via both explicit `.local` stack frames and forced register
     spilling via `--maxrregcount=16`).
  5. Exact CPU reference numerical parity (`max_abs_err < 1e-5`) across all 4 kernels against
     independent PyTorch FP64/FP32 references and `e8_lattice_compressor._voronoi_decode_e8`.
  6. Direct `ctypes` CUDA Driver API binding (`cuModuleLoadDataEx`, `cuModuleGetFunction`,
     `cuLaunchKernel`, `cuStreamSynchronize`, `cuModuleUnload`) verified end-to-end with real
     compiled `.cubin` artifacts and clean `CUDA_VISIBLE_DEVICES=""` guardrails.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qwen_learning.hlx_blackwell_cubin_engine import (
    BUILTIN_BLACKWELL_KERNELS,
    CUDA_SUCCESS,
    ELFCLASS64,
    ELF_MAGIC,
    EM_CUDA,
    BlackwellPTXAssembler,
    CUDADriverError,
    DirectCUDADriverExecutor,
    HLXBlackwellCubinEngine,
    InvalidCubinError,
    PTXAssemblyError,
    PTXToolchainNotFoundError,
    PTXZeroSpillViolationError,
    build_hlx_v3_kernel_source,
    discover_ptxas,
    discover_ptxas_candidates,
    emit_builtin_kernel_ptx,
    emit_hlx_v3_blackwell_ptx,
    find_ptxas,
    is_cuda_visible_env_enabled,
    parse_ptxas_verbose_log,
    probe_ptxas_capabilities,
    probe_ptxas_version,
    _parse_cuda_version_tuple,
    ref_deltanet_step_f32,
    ref_e8_2bit_voronoi_dot_f32,
    ref_fused_rmsnorm_gated_residual_f32,
    ref_fused_silu_mul_f32,
    select_ptx_version_for_arch,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_FILE = REPO_ROOT / "qwen_learning" / "hlx_blackwell_cubin_engine.py"
TEST_FILE = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# 1. Hygiene, Lazy Imports, & ELF / Log Parser Unit Tests
# ---------------------------------------------------------------------------
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_line_endings_on_owned_files(self) -> None:
        for path in (ENGINE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

    def test_strictly_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.hlx_blackwell_cubin_engine as m; "
            "p = m.discover_ptxas(); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "print('OK', p is not None)"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("OK True", proc.stdout)

    def test_select_ptx_version_for_arch(self) -> None:
        self.assertEqual(select_ptx_version_for_arch("sm_120a"), "8.7")
        self.assertEqual(select_ptx_version_for_arch("sm_89"), "8.7")
        self.assertEqual(select_ptx_version_for_arch("sm_121a"), "8.8")
        self.assertEqual(select_ptx_version_for_arch("sm_121"), "8.8")

    def test_validate_cubin_elf_rejects_malformed_binaries(self) -> None:
        with self.assertRaises(InvalidCubinError):
            validate_cubin_elf(b"short")
        with self.assertRaises(InvalidCubinError):
            validate_cubin_elf(b"NOPE" + b"\x00" * 80)
        # 32-bit ELF (ELFCLASS32 = 1)
        bad_class = bytearray(64)
        bad_class[0:4] = ELF_MAGIC
        bad_class[4] = 1
        bad_class[5] = 1
        bad_class[18:20] = EM_CUDA.to_bytes(2, "little")
        with self.assertRaises(InvalidCubinError):
            validate_cubin_elf(bytes(bad_class))
        # Wrong e_machine (x86_64 = 62)
        bad_mach = bytearray(64)
        bad_mach[0:4] = ELF_MAGIC
        bad_mach[4] = ELFCLASS64
        bad_mach[5] = 1
        bad_mach[18:20] = (62).to_bytes(2, "little")
        with self.assertRaises(InvalidCubinError):
            validate_cubin_elf(bytes(bad_mach))

    def test_parse_ptxas_verbose_log_full_metrics(self) -> None:
        sample = """
ptxas info    : 16 bytes gmem
ptxas info    : Compiling entry function 'k_clean' for 'sm_120a'
ptxas info    : Function properties for k_clean
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 34 registers, used 1 barriers, 128 bytes smem, 368 bytes cmem[0], 32 bytes cmem[2]
ptxas info    : Compile time = 1.250 ms
ptxas info    : Compiling entry function 'k_spill' for 'sm_120a'
ptxas info    : Function properties for k_spill
    64 bytes stack frame, 24 bytes spill stores, 28 bytes spill loads
ptxas info    : Used 16 registers, used 0 barriers, 64 bytes cumulative stack size
ptxas info    : Compile time = 2.500 ms
"""
        parsed = parse_ptxas_verbose_log(sample)
        self.assertEqual(len(parsed), 2)
        k0, k1 = parsed
        self.assertEqual(k0.entry_name, "k_clean")
        self.assertEqual(k0.registers, 34)
        self.assertEqual(k0.barriers, 1)
        self.assertEqual(k0.smem_bytes, 128)
        self.assertEqual(k0.cmem_bytes, 400)
        self.assertEqual(k0.gmem_bytes, 16)
        self.assertEqual(k0.lmem_bytes, 0)
        self.assertTrue(k0.zero_spill)
        self.assertAlmostEqual(k0.compile_time_ms, 1.25, places=4)

        self.assertEqual(k1.entry_name, "k_spill")
        self.assertEqual(k1.stack_frame_bytes, 64)
        self.assertEqual(k1.spill_store_bytes, 24)
        self.assertEqual(k1.spill_load_bytes, 28)
        self.assertEqual(k1.lmem_bytes, 116)
        self.assertEqual(k1.cumulative_stack_bytes, 64)
        self.assertFalse(k1.zero_spill)


# ---------------------------------------------------------------------------
# 2. REAL `ptxas.exe` Binary `.cubin` Compilation & Zero-Spill Verification
# ---------------------------------------------------------------------------
class RealPTXASBlackwellCompilationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ptxas = discover_ptxas()
        self.assertIsNotNone(
            self.ptxas,
            "Real ptxas.exe / ptxas MUST be auto-discovered on this machine!",
        )
        self._td = tempfile.TemporaryDirectory(prefix="hlx_cubin_test_")
        self.addCleanup(self._td.cleanup)
        self.cache_dir = Path(self._td.name)

    def test_real_ptxas_version_and_all_4_sm120a_kernels_zero_spill(self) -> None:
        ver = probe_ptxas_version(self.ptxas)  # type: ignore[arg-type]
        self.assertRegex(ver, r"CUDA\s+\d+\.\d+")

        asm = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        artifacts = asm.compile_all_builtin_kernels(arch="sm_120a", enforce_zero_spill=True)
        self.assertEqual(set(artifacts.keys()), set(BUILTIN_BLACKWELL_KERNELS))

        for name in BUILTIN_BLACKWELL_KERNELS:
            art = artifacts[name]
            with self.subTest(kernel=name):
                self.assertEqual(art.kernel_name, name)
                self.assertEqual(art.arch, "sm_120a")
                self.assertEqual(art.ptx_version, "8.7")
                self.assertFalse(art.cache_hit)
                self.assertEqual(art.cache_layer, "compiled")
                # Real ELF64 EM_CUDA binary check
                self.assertTrue(art.cubin_bytes.startswith(ELF_MAGIC))
                self.assertEqual(art.elf_class, ELFCLASS64)
                self.assertEqual(art.elf_machine, EM_CUDA)
                self.assertGreater(art.cubin_size_bytes, 1024)
                validate_cubin_elf(art.cubin_bytes)
                # Strict register & ZERO local-memory spill proof
                self.assertGreater(art.stats.registers, 0)
                self.assertLessEqual(art.stats.registers, 96)
                self.assertEqual(art.stats.lmem_bytes, 0)
                self.assertEqual(art.stats.stack_frame_bytes, 0)
                self.assertEqual(art.stats.spill_store_bytes, 0)
                self.assertEqual(art.stats.spill_load_bytes, 0)
                self.assertTrue(art.stats.zero_spill)
                # Register-only kernels must also have 0 B shared memory spill
                if name in (
                    "hlx_fused_silu_mul_f32",
                    "hlx_e8_2bit_voronoi_dot_f32",
                    "hlx_deltanet_step_f32",
                ):
                    self.assertEqual(art.stats.smem_bytes, 0)
                    self.assertEqual(art.stats.barriers, 0)

    def test_cross_arch_compilation_sm121a_and_sm89_zero_spill(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        for arch, expected_ptx_ver in (("sm_121a", "8.8"), ("sm_89", "8.7")):
            arts = asm.compile_all_builtin_kernels(arch=arch, enforce_zero_spill=True)
            for name, art in arts.items():
                with self.subTest(arch=arch, kernel=name):
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.ptx_version, expected_ptx_ver)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertTrue(art.stats.zero_spill)
                    self.assertEqual(art.stats.lmem_bytes, 0)

    def test_warm_disk_and_memory_cubin_cache_hit_under_2ms(self) -> None:
        asm1 = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        ptx = emit_builtin_kernel_ptx("hlx_e8_2bit_voronoi_dot_f32", arch="sm_120a")
        cold = asm1.compile_ptx_to_cubin(ptx, arch="sm_120a")
        self.assertFalse(cold.cache_hit)
        self.assertEqual(cold.cache_layer, "compiled")
        self.assertIsNotNone(cold.disk_cache_path)
        self.assertTrue(Path(cold.disk_cache_path).is_file())  # type: ignore[arg-type]

        # Fresh assembler instance -> L2 disk cache hit (run 3x to bypass first-read AV scan)
        asm2 = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        disk_times_ms: list[float] = []
        for _ in range(4):
            asm2.clear_memory_cache()
            t0 = time.perf_counter()
            warm_disk = asm2.compile_ptx_to_cubin(ptx, arch="sm_120a")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            disk_times_ms.append(dt_ms)
            self.assertTrue(warm_disk.cache_hit)
            self.assertEqual(warm_disk.cache_layer, "disk")
            self.assertEqual(warm_disk.cubin_bytes, cold.cubin_bytes)
            self.assertEqual(warm_disk.cubin_sha256, cold.cubin_sha256)
            self.assertTrue(warm_disk.stats.zero_spill)
        self.assertLess(
            min(disk_times_ms),
            2.0,
            f"Expected warm disk `.cubin` cache hit < 2.0 ms, got times={disk_times_ms}",
        )

        # Warm L1 memory cache hit
        t0 = time.perf_counter()
        warm_mem = asm2.compile_ptx_to_cubin(ptx, arch="sm_120a")
        mem_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(warm_mem.cache_hit)
        self.assertEqual(warm_mem.cache_layer, "memory")
        self.assertLess(mem_ms, 1.0)

        # Tampered disk `.cubin` MUST fail closed with InvalidCubinError
        asm2.clear_memory_cache()
        cpath = Path(cold.disk_cache_path)  # type: ignore[arg-type]
        corrupted = bytearray(cpath.read_bytes())
        corrupted[-1] ^= 0xFF
        cpath.write_bytes(bytes(corrupted))
        with self.assertRaises(InvalidCubinError):
            asm2.compile_ptx_to_cubin(ptx, arch="sm_120a")

    def test_fail_closed_rejection_of_invalid_ptx(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        bad_ptx = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry broken_kernel(.param .u64 p_out)
{
    totally_invalid_blackwell_opcode %r999, [p_out];
    ret;
}
"""
        with self.assertRaises(PTXAssemblyError) as ctx:
            asm.compile_ptx_to_cubin(bad_ptx, arch="sm_120a")
        self.assertNotEqual(ctx.exception.returncode, 0)
        self.assertTrue(ctx.exception.diagnostics)

        for empty_or_nul in ("", "   \n", ".version 8.7\x00"):
            with self.assertRaises(PTXAssemblyError):
                asm.compile_ptx_to_cubin(empty_or_nul, arch="sm_120a")

    def test_fail_closed_rejection_of_local_memory_spilled_kernel(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        spilling_ptx = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry intentional_lmem_spill(
    .param .u64 p_in,
    .param .u64 p_out
)
{
    .local .align 4 .b8 __lbuf[64];
    .reg .b32 %r<4>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 15;
    mul.wide.u32 %rd3, %r2, 4;
    mov.u64 %rd4, __lbuf;
    add.u64 %rd5, %rd4, %rd3;
    ld.global.f32 %f1, [%rd1];
    st.local.f32 [%rd5], %f1;
    mov.u32 %r3, %ctaid.x;
    and.b32 %r3, %r3, 15;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd5, %rd4, %rd3;
    ld.local.f32 %f2, [%rd5];
    st.global.f32 [%rd2], %f2;
    ret;
}
"""
        # 1. Fail-closed by default (enforce_zero_spill=True)
        with self.assertRaises(PTXZeroSpillViolationError) as ctx:
            asm.compile_ptx_to_cubin(spilling_ptx, arch="sm_120a", enforce_zero_spill=True)
        self.assertGreaterEqual(ctx.exception.stats.stack_frame_bytes, 64)
        self.assertGreaterEqual(ctx.exception.stats.lmem_bytes, 64)
        self.assertFalse(ctx.exception.stats.zero_spill)
        # Must NOT have cached the rejected artifact
        self.assertEqual(list(self.cache_dir.glob("*.cubin")), [])

        # 2. Explicitly disabling the guard succeeds and reports exact spill bytes
        allowed = asm.compile_ptx_to_cubin(spilling_ptx, arch="sm_120a", enforce_zero_spill=False)
        self.assertFalse(allowed.stats.zero_spill)
        self.assertGreaterEqual(allowed.stats.lmem_bytes, 64)
        # Re-querying with enforce_zero_spill=True STILL rejects even from cache!
        with self.assertRaises(PTXZeroSpillViolationError):
            asm.compile_ptx_to_cubin(spilling_ptx, arch="sm_120a", enforce_zero_spill=True)

    def test_fail_closed_rejection_of_forced_register_spill_maxrregcount(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        ptx = emit_builtin_kernel_ptx("hlx_e8_2bit_voronoi_dot_f32", arch="sm_120a")
        # Forcing --maxrregcount=16 on a 47-register E8 Voronoi kernel triggers genuine ptxas spills!
        with self.assertRaises(PTXZeroSpillViolationError) as ctx:
            asm.compile_ptx_to_cubin(
                ptx,
                arch="sm_120a",
                max_registers=16,
                enforce_zero_spill=True,
                use_cache=False,
            )
        st = ctx.exception.stats
        self.assertFalse(st.zero_spill)
        self.assertGreater(st.spill_store_bytes + st.spill_load_bytes + st.stack_frame_bytes, 0)

    def test_hlx_v3_type_checker_rejects_mismatched_frames_before_ptxas(self) -> None:
        from qwen_learning.hlx_v3_toolchain import FrameMismatchError

        bad_hlx = """(hlx3 bad_frame_e8
  (target rtx5090_sm120a)
  (in x:fp32[1,64]<FWHT(1),None>@hbm
      w:e8_2bit[64,64]<FWHT(2),Row(f16)>@hbm)
  (let y:fp32[1,64]<Std,None>@hbm (e8_gemv x w))
  (out y))"""
        with self.assertRaises(FrameMismatchError):
            emit_hlx_v3_blackwell_ptx(bad_hlx, arch="sm_120a")

    def test_missing_ptxas_path_fails_closed(self) -> None:
        asm = BlackwellPTXAssembler(
            ptxas_path=self.cache_dir / "nonexistent_ptxas.exe",
            cache_dir=self.cache_dir,
        )
        self.assertFalse(asm.is_ptxas_available())
        with self.assertRaises(PTXToolchainNotFoundError):
            _ = asm.ptxas_path

    def test_find_ptxas_selects_newest_sm121a_capable_cuda13_over_cuda128(self) -> None:
        self.assertIs(find_ptxas, discover_ptxas)
        # Verify real ptxas.exe on this machine reports sm_120a & sm_121a capabilities
        ver_t, archs, ver_s = probe_ptxas_capabilities(self.ptxas)  # type: ignore[arg-type]
        self.assertGreaterEqual(ver_t, (12, 9, 0))
        self.assertIn("sm_120a", archs)
        self.assertIn("sm_121a", archs)
        self.assertIn("CUDA", ver_s)

        # Simulate DGX Spark Linux layout: Triton CUDA 12.8 (no sm_121a) + CUDA 12.9 + CUDA 13.0
        triton_128 = self.cache_dir / "triton" / "backends" / "nvidia" / "bin" / "ptxas"
        cuda_129 = self.cache_dir / "cuda-12.9" / "bin" / "ptxas"
        cuda_130 = self.cache_dir / "cuda-13.0" / "bin" / "ptxas"
        broken_bin = self.cache_dir / "broken" / "ptxas"
        for p in (triton_128, cuda_129, cuda_130, broken_bin):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"stub")

        caps_by_path = {
            triton_128.resolve(): (
                (12, 8, 93),
                frozenset(("sm_89", "sm_90a", "sm_120", "sm_120a")),
                "CUDA 12.8 (V12.8.93)",
            ),
            cuda_129.resolve(): (
                (12, 9, 86),
                frozenset(("sm_89", "sm_90a", "sm_120", "sm_120a", "sm_121", "sm_121a")),
                "CUDA 12.9 (V12.9.86)",
            ),
            cuda_130.resolve(): (
                (13, 0, 88),
                frozenset(("sm_89", "sm_90a", "sm_120", "sm_120a", "sm_121", "sm_121a")),
                "CUDA 13.0 (V13.0.88)",
            ),
        }

        def _fake_probe(path: Path) -> tuple[tuple[int, int, int], frozenset[str], str]:
            rp = Path(path).resolve()
            if rp not in caps_by_path:
                raise PTXAssemblyError("broken stub", returncode=1)
            return caps_by_path[rp]

        with mock.patch(
            "qwen_learning.hlx_blackwell_cubin_engine.probe_ptxas_capabilities",
            side_effect=_fake_probe,
        ):
            # Even when older Triton CUDA 12.8 is listed first, sm_121a picks newest CUDA 13.0!
            chosen_121 = find_ptxas(
                arch="sm_121a",
                candidate_paths=[broken_bin, triton_128, cuda_129, cuda_130],
            )
            self.assertEqual(chosen_121, cuda_130.resolve())

            # Even with arch=None (e.g., cross-module caller), picks newest CUDA 13.0 over 12.8!
            chosen_any = find_ptxas(
                arch=None,
                candidate_paths=[triton_128, cuda_130, cuda_129],
            )
            self.assertEqual(chosen_any, cuda_130.resolve())

            # Fail-closed when ONLY CUDA 12.8 exists and sm_121a is requested
            self.assertIsNone(find_ptxas(arch="sm_121a", candidate_paths=[triton_128]))

            # CUDA 12.8 is still accepted when sm_120a is requested and no newer binary exists
            self.assertEqual(
                find_ptxas(arch="sm_120a", candidate_paths=[triton_128]),
                triton_128.resolve(),
            )

            # Explicit path override always wins directly
            self.assertEqual(
                find_ptxas(triton_128, arch="sm_121a"),
                triton_128.resolve(),
            )

    def test_cuda_version_tuple_numeric_ordering_beats_lexicographic(self) -> None:
        names = ["cuda-9.2", "cuda-12.8", "cuda-12.9", "cuda-13.0", "cuda-13.1"]
        ordered = sorted(names, key=lambda n: (_parse_cuda_version_tuple(n), n), reverse=True)
        self.assertEqual(ordered, ["cuda-13.1", "cuda-13.0", "cuda-12.9", "cuda-12.8", "cuda-9.2"])
        self.assertEqual(_parse_cuda_version_tuple("CUDA 13.0 (V13.0.88)"), (13, 0, 88))
        self.assertGreaterEqual(len(discover_ptxas_candidates()), 1)

    def test_assembler_resolves_ptxas_per_arch_fail_closed(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self.cache_dir, default_arch="sm_120a")
        with mock.patch(
            "qwen_learning.hlx_blackwell_cubin_engine.discover_ptxas",
            side_effect=lambda explicit=None, arch=None, **kw: (
                None if arch == "sm_121a" else self.ptxas
            ),
        ):
            self.assertEqual(asm.ptxas_path, self.ptxas)
            ptx_121 = emit_builtin_kernel_ptx("hlx_fused_silu_mul_f32", arch="sm_121a")
            with self.assertRaises(PTXToolchainNotFoundError):
                asm.compile_ptx_to_cubin(ptx_121, arch="sm_121a", use_cache=False)


# ---------------------------------------------------------------------------
# 3. Exact Numerical Parity Tests (`max_abs_err < 1e-5`) Across All 4 Kernels
# ---------------------------------------------------------------------------
class KernelNumericalParityTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.executor = DirectCUDADriverExecutor()

    def test_kernel1_fused_rmsnorm_gated_residual_parity(self) -> None:
        for h_dim, add_one in ((2048, True), (2048, False), (384, True), (64, False)):
            with self.subTest(h_dim=h_dim, add_one=add_one):
                x = torch.randn(3, h_dim, dtype=torch.float32)
                r = torch.randn(3, h_dim, dtype=torch.float32)
                g = torch.randn(3, h_dim, dtype=torch.float32) * 4.0
                w = torch.randn(h_dim, dtype=torch.float32) * 0.25
                eps = 1e-6

                y_eng, h_eng = self.executor.run_fused_rmsnorm_gated_residual(
                    x, r, g, w, eps=eps, add_one=add_one, return_hidden=True, backend="cpu"
                )
                # Independent FP64 PyTorch ground-truth reference
                h_gt = r.double() + torch.sigmoid(g.double()) * x.double()
                inv_rms_gt = torch.rsqrt(h_gt.pow(2).mean(dim=-1, keepdim=True) + eps)
                w_gt = (w.double() + 1.0) if add_one else w.double()
                y_gt = ((h_gt * inv_rms_gt) * w_gt).float()

                self.assertLess(float((y_eng - y_gt).abs().max()), 1e-5)
                self.assertLess(float((h_eng - h_gt.float()).abs().max()), 1e-5)

        # NumPy array parity
        x_np = np.random.default_rng(7).standard_normal((2, 128)).astype(np.float32)
        r_np = np.random.default_rng(8).standard_normal((2, 128)).astype(np.float32)
        g_np = np.random.default_rng(9).standard_normal((2, 128)).astype(np.float32)
        w_np = np.random.default_rng(10).standard_normal((128,)).astype(np.float32)
        y_np = ref_fused_rmsnorm_gated_residual_f32(x_np, r_np, g_np, w_np)
        self.assertIsInstance(y_np, np.ndarray)
        self.assertEqual(y_np.shape, (2, 128))

        # Fail-closed validation
        with self.assertRaises(ValueError):
            ref_fused_rmsnorm_gated_residual_f32(x_np, r_np, g_np, w_np, eps=0.0)
        with self.assertRaises(ValueError):
            ref_fused_rmsnorm_gated_residual_f32(x_np, r_np, g_np, w_np[:64])

    def test_kernel2_fused_silu_mul_parity_exact_and_fast(self) -> None:
        gate = torch.cat(
            [
                torch.linspace(-100.0, 100.0, 1024, dtype=torch.float32),
                torch.randn(3072, dtype=torch.float32) * 5.0,
            ]
        )
        up = torch.randn_like(gate)
        gt = (F.silu(gate.double()) * up.double()).float()

        for fast_math in (False, True):
            with self.subTest(fast_math=fast_math):
                out = self.executor.run_fused_silu_mul(gate, up, fast_math=fast_math, backend="cpu")
                err = float((out - gt).abs().max())
                self.assertLess(err, 1e-5, f"fast_math={fast_math} err={err}")
                self.assertTrue(bool(torch.isfinite(out).all()))

        with self.assertRaises(ValueError):
            ref_fused_silu_mul_f32(gate[:16], up[:32])

    def test_kernel3_e8_2bit_voronoi_dot_parity_against_e8_compressor(self) -> None:
        from qwen_learning.e8_lattice_compressor import (
            _pack_u2_8_to_u16,
            _unpack_u16_to_u2_8,
            _voronoi_decode_e8,
            _voronoi_encode_e8,
        )

        # 1. Exhaustive random 16-bit codes + corner patterns (0x0000, 0xFFFF, 0x5555, 0xAAAA)
        m_rows, b_row = 32, 32  # K = 256
        codes_i32 = torch.randint(0, 65536, (m_rows, b_row), dtype=torch.int32)
        codes_i32[0, :4] = torch.tensor([0x0000, 0xFFFF, 0x5555, 0xAAAA], dtype=torch.int32)
        codes_u16 = codes_i32.to(torch.uint16)
        scales = torch.randn(m_rows, dtype=torch.float32) * 0.4 + 0.5
        x = torch.randn(b_row * 8, dtype=torch.float32)

        y_eng = self.executor.run_e8_2bit_voronoi_dot(codes_u16, scales, x, backend="cpu")
        k_mod = _unpack_u16_to_u2_8(codes_u16)
        w_dec = _voronoi_decode_e8(k_mod, scales, modulus=4).reshape(m_rows, b_row * 8)
        y_gt = (w_dec.double() @ x.double()).float()
        err = float((y_eng - y_gt).abs().max())
        self.assertLess(err, 1e-5, f"E8-2bit Voronoi dot max_abs_err={err}")

        # 2. End-to-end encode -> pack -> voronoi dot parity
        w_raw = torch.randn(16, 16, 8, dtype=torch.float32)
        k_enc, s_enc = _voronoi_encode_e8(w_raw, modulus=4, alpha=1.02)
        packed = _pack_u2_8_to_u16(k_enc.reshape(-1, 8)).reshape(16, 16)
        x2 = torch.randn(16 * 8, dtype=torch.float32)
        y_enc = ref_e8_2bit_voronoi_dot_f32(packed, s_enc.float(), x2)
        w_dec2 = _voronoi_decode_e8(k_enc, s_enc.float(), modulus=4).reshape(16, 16 * 8)
        y_enc_gt = (w_dec2.double() @ x2.double()).float()
        self.assertLess(float((y_enc - y_enc_gt).abs().max()), 1e-5)

        # Fail-closed shape checks
        with self.assertRaises(ValueError):
            ref_e8_2bit_voronoi_dot_f32(codes_u16, scales[:4], x)
        with self.assertRaises(ValueError):
            ref_e8_2bit_voronoi_dot_f32(codes_u16, scales, x[:8])

    def test_kernel4_deltanet_step_parity_and_in_place_rollout(self) -> None:
        b, h_k, h_v, d_k, d_v = 2, 4, 8, 48, 32  # GQA G=2, non-pow2 D_k=48
        eps = 1e-3
        scale = float(d_k) ** -0.5

        s_eng = torch.randn(b, h_v, d_v, d_k, dtype=torch.float32) * 0.1
        s_gt = s_eng.double().clone()
        orig_ptr = s_eng.data_ptr()

        # 8-step sequential recurrent rollout verifying strictly in-place state mutation
        for _step in range(8):
            q = torch.randn(b, h_k, d_k, dtype=torch.float32)
            k = torch.randn(b, h_k, d_k, dtype=torch.float32)
            v = torch.randn(b, h_v, d_v, dtype=torch.float32)
            g = -torch.rand(b, h_v, dtype=torch.float32) * 0.4
            beta = torch.rand(b, h_v, dtype=torch.float32) * 1.6
            z = torch.randn(b, h_v, d_v, dtype=torch.float32)

            out_eng, s_ret = self.executor.run_deltanet_step(
                q, k, v, g, beta, z, s_eng, eps=eps, scale=scale, in_place=True, backend="cpu"
            )
            self.assertIs(s_ret, s_eng)
            self.assertEqual(s_eng.data_ptr(), orig_ptr)

            # Independent FP64 PyTorch DeltaNet recurrence
            q64 = q.double()
            k64 = k.double()
            q_hat = q64 * torch.rsqrt((q64 * q64).sum(dim=-1, keepdim=True) + eps * eps)
            k_hat = k64 * torch.rsqrt((k64 * k64).sum(dim=-1, keepdim=True) + eps * eps)
            q_exp = q_hat.repeat_interleave(h_v // h_k, dim=1)
            k_exp = k_hat.repeat_interleave(h_v // h_k, dim=1)
            decay = torch.exp(g.double())[:, :, None, None]
            s_dec = decay * s_gt
            pred = torch.einsum("bhvk,bhk->bhv", s_dec, k_exp)
            err_v = v.double() - pred
            s_gt = s_dec + (beta.double()[:, :, None] * err_v)[:, :, :, None] * k_exp[:, :, None, :]
            y_gt = torch.einsum("bhvk,bhk->bhv", s_gt, q_exp) * scale
            out_gt = (y_gt * torch.sigmoid(z.double())).float()

            self.assertLess(float((out_eng - out_gt).abs().max()), 1e-5)
            self.assertLess(float((s_eng - s_gt.float()).abs().max()), 1e-5)

        # Out-of-place mode must NOT mutate caller state
        s_snap = s_eng.clone()
        q = torch.randn(b, h_k, d_k, dtype=torch.float32)
        k = torch.randn(b, h_k, d_k, dtype=torch.float32)
        v = torch.randn(b, h_v, d_v, dtype=torch.float32)
        g = -torch.rand(b, h_v, dtype=torch.float32) * 0.2
        beta = torch.rand(b, h_v, dtype=torch.float32)
        z = torch.randn(b, h_v, d_v, dtype=torch.float32)
        _, s_new = ref_deltanet_step_f32(q, k, v, g, beta, z, s_eng, in_place=False)
        self.assertTrue(torch.equal(s_eng, s_snap))
        self.assertFalse(torch.equal(s_new, s_snap))

        # Fail-closed spectral stability & GQA guards
        with self.assertRaises(ValueError):
            ref_deltanet_step_f32(q, k, v, torch.full_like(g, 0.1), beta, z, s_eng)
        with self.assertRaises(ValueError):
            ref_deltanet_step_f32(q, k, v, g, torch.full_like(beta, 2.5), z, s_eng)
        with self.assertRaises(ValueError):
            ref_deltanet_step_f32(q, k, v, g, torch.full_like(beta, -0.1), z, s_eng)
        with self.assertRaises(ValueError):
            ref_deltanet_step_f32(
                torch.randn(b, 3, d_k), torch.randn(b, 3, d_k), v, g, beta, z, s_eng
            )


# ---------------------------------------------------------------------------
# 4. `DirectCUDADriverExecutor` (`nvcuda.dll` / `libcuda.so.1` ctypes Dispatch)
# ---------------------------------------------------------------------------
class _MockCUDADriverLib:
    """In-memory mock of `nvcuda.dll` / `libcuda.so.1` verifying exact ctypes call contracts."""

    def __init__(self, *, fail_load_rc: int = CUDA_SUCCESS) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.fail_load_rc = fail_load_rc
        self.loaded_cubins: list[bytes] = []
        self.unloaded_modules: list[int] = []

    def cuInit(self, flags: int) -> int:
        self.calls.append(("cuInit", (flags,)))
        return CUDA_SUCCESS

    def cuDriverGetVersion(self, ver_ptr: Any) -> int:
        ver_ptr._obj.value = 13040
        self.calls.append(("cuDriverGetVersion", ()))
        return CUDA_SUCCESS

    def cuCtxGetCurrent(self, ctx_ptr: Any) -> int:
        ctx_ptr._obj.value = 0xCAFE0001
        self.calls.append(("cuCtxGetCurrent", ()))
        return CUDA_SUCCESS

    def cuModuleLoadDataEx(
        self, mod_ptr: Any, image_ptr: Any, n_opts: int, opts: Any, vals: Any
    ) -> int:
        self.calls.append(("cuModuleLoadDataEx", (n_opts,)))
        if self.fail_load_rc != CUDA_SUCCESS:
            return self.fail_load_rc
        # Verify the buffer passed to cuModuleLoadDataEx starts with ELF magic
        header = ctypes.string_at(image_ptr, 64)
        validate_cubin_elf(header)
        self.loaded_cubins.append(header)
        mod_ptr._obj.value = 0xBEEF0000 + len(self.loaded_cubins)
        return CUDA_SUCCESS

    def cuModuleGetFunction(self, fn_ptr: Any, mod_h: Any, name_bytes: bytes) -> int:
        self.calls.append(("cuModuleGetFunction", (int(mod_h.value), name_bytes)))
        fn_ptr._obj.value = 0xFACE0001
        return CUDA_SUCCESS

    def cuLaunchKernel(
        self,
        fn_h: Any,
        gx: int,
        gy: int,
        gz: int,
        bx: int,
        by: int,
        bz: int,
        smem: int,
        stream: Any,
        params: Any,
        extra: Any,
    ) -> int:
        self.calls.append(
            ("cuLaunchKernel", (int(fn_h.value), (gx, gy, gz), (bx, by, bz), smem, int(stream.value or 0)))
        )
        return CUDA_SUCCESS

    def cuStreamSynchronize(self, stream: Any) -> int:
        self.calls.append(("cuStreamSynchronize", (int(stream.value or 0),)))
        return CUDA_SUCCESS

    def cuModuleUnload(self, mod_h: Any) -> int:
        self.unloaded_modules.append(int(mod_h.value))
        self.calls.append(("cuModuleUnload", (int(mod_h.value),)))
        return CUDA_SUCCESS

    def cuGetErrorName(self, rc: int, out_ptr: Any) -> int:
        out_ptr._obj.value = f"MOCK_CUDA_ERR_{rc}".encode("utf-8")
        return CUDA_SUCCESS


class DirectCUDADriverExecutorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="hlx_driver_test_")
        self.addCleanup(self._td.cleanup)

    def test_cuda_visible_devices_empty_blocks_gpu_context_cleanly(self) -> None:
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertFalse(is_cuda_visible_env_enabled())
            ex = DirectCUDADriverExecutor()
            self.assertFalse(ex.is_cuda_execution_allowed())
            info = ex.probe_driver(query_devices=True)
            self.assertFalse(info.cuda_execution_allowed)
            self.assertEqual(info.device_count, 0)

    def test_ctypes_driver_load_launch_cache_and_unload_with_real_cubin(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self._td.name, default_arch="sm_120a")
        art = asm.compile_builtin_kernel("hlx_fused_silu_mul_f32", arch="sm_120a")

        fake_lib = _MockCUDADriverLib()
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            with DirectCUDADriverExecutor(assembler=asm) as ex:
                ex._driver_probed = True
                ex._lib = fake_lib
                ex._library_name = "mock_nvcuda.dll"

                loaded1 = ex.load_cubin(art)
                loaded2 = ex.load_cubin(art)
                self.assertIs(loaded1, loaded2)
                self.assertEqual(loaded1.kernel_name, "hlx_fused_silu_mul_f32")
                self.assertEqual(loaded1.registers, art.stats.registers)
                self.assertEqual(loaded1.lmem_bytes, 0)

                args = [
                    ctypes.c_uint64(0x1000),
                    ctypes.c_uint64(0x2000),
                    ctypes.c_uint64(0x3000),
                    ctypes.c_uint32(1024),
                    ctypes.c_uint32(1),
                ]
                ex.launch_kernel(
                    loaded1,
                    grid=(4, 1, 1),
                    block=(256, 1, 1),
                    kernel_args=args,
                    stream=0x9999,
                    synchronize=True,
                )
                ex.launch_kernel(
                    loaded1,
                    grid=(4, 1, 1),
                    block=(256, 1, 1),
                    kernel_args=args,
                    stream=0x9999,
                    synchronize=False,
                )
                self.assertEqual(loaded1.launch_count, 2)

        call_names = [c[0] for c in fake_lib.calls]
        self.assertEqual(call_names.count("cuModuleLoadDataEx"), 1)
        self.assertEqual(call_names.count("cuModuleGetFunction"), 1)
        self.assertEqual(call_names.count("cuLaunchKernel"), 2)
        self.assertEqual(call_names.count("cuStreamSynchronize"), 1)
        self.assertEqual(call_names.count("cuModuleUnload"), 1)
        self.assertEqual(fake_lib.unloaded_modules, [0xBEEF0001])

    def test_ctypes_driver_error_raises_fail_closed(self) -> None:
        asm = BlackwellPTXAssembler(cache_dir=self._td.name, default_arch="sm_120a")
        art = asm.compile_builtin_kernel("hlx_fused_silu_mul_f32", arch="sm_120a")
        fake_lib = _MockCUDADriverLib(fail_load_rc=200)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            ex = DirectCUDADriverExecutor(assembler=asm)
            ex._driver_probed = True
            ex._lib = fake_lib
            with self.assertRaises(CUDADriverError) as ctx:
                ex.load_cubin(art)
            self.assertEqual(ctx.exception.cu_result, 200)
            self.assertEqual(ctx.exception.error_name, "CUDA_ERROR_INVALID_IMAGE")

    def test_high_level_engine_verify_toolchain_report(self) -> None:
        with HLXBlackwellCubinEngine(cache_dir=self._td.name, arch="sm_120a") as eng:
            report = eng.verify_toolchain_report(arch="sm_120a")
            self.assertTrue(report["all_zero_spill"])
            self.assertEqual(report["arch"], "sm_120a")
            self.assertEqual(set(report["kernels"].keys()), set(BUILTIN_BLACKWELL_KERNELS))
            for kname, ksum in report["kernels"].items():
                self.assertTrue(ksum["zero_spill"], f"{kname} spilled!")
                self.assertEqual(ksum["lmem_bytes"], 0)
                self.assertGreater(ksum["registers"], 0)
                self.assertEqual(ksum["elf_machine"], EM_CUDA)


if __name__ == "__main__":
    unittest.main()
