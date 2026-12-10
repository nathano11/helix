"""Wave 43C Tests: Zipf/BPE Hot-65K PLE Pre-Warmer + Zero-Sync Device-Resident Burst-8 Engine `.cubin`.

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`) AND live RTX 5090 CUDA (`sm_120a`, `< 512 MiB` VRAM):
  1. Hygiene & lazy imports: strict LF (`CR=0`), trailing `\n`, clean AST, zero unregistered env
     tokens, and zero eager `torch` / `numpy` / `triton` / `transformers` imports in a fresh subprocess.
  2. Separate silicon profiles (`rtx5090_sm120a` `<= 16 MiB` FP8 vs `dgx_spark_sm121a` unified zero-copy).
  3. Real `ptxas -v` compilation of BOTH `hlx_ple_hot65k_direct_gather_f32` AND
     `hlx_burst8_step_controller_i32` on BOTH `sm_120a` (PTX 8.7) AND `sm_121a` (PTX 8.8) with `0 B` spill.
  4. Hot-65K Pre-Warmer & dual-SHA-256 `.hlx_ple` persistence (`< 40 ms` load, `oos_cos >= 0.999`,
     fail-closed tamper/IQ-gate rejection).
  5. Bit-faithful CPU reference parity across `M = 1..16`, branchless direct (`0` probes!),
     promoted high-ID hash + online LFU/LRU eviction, fused residual add (`out += ple_row`),
     cold-miss fallback, and Burst-K (`K = 1..16`) sticky-stop controller semantics.
  6. `attach_to_qwen4_runtime(runtime)` + `detach_from_qwen4_runtime(runtime)` + JSON-safe `telemetry()`.
  7. Live RTX 5090 CUDA verification: `0.0` GPU-vs-CPU parity, `hit_rate >= 98.5%` (vs `~6.7%` cold-start),
     `CUDAGraph` 8-step device-resident burst loop (`1` host sync per `8` tokens = `8.0x` sync reduction,
     `0` extra tokens leaked past stop, 100% bit-exact parity vs step-by-step CPU sync!).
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
import types
import unittest
from unittest import mock

import numpy as np
import torch

from qwen_learning.blackwell_ple_hot65k_burst8_engine import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    AUTO_STEP_SENTINEL,
    BURST8_CONTROLLER_KERNEL_NAME,
    DEFAULT_BURST_K,
    DEFAULT_MIN_OOS_COS,
    DGX_SPARK_HOT_VRAM_BUDGET_MIB,
    ELFCLASS64,
    EM_CUDA,
    EMPTY_KEY,
    HOT65K_DIRECT_SIZE,
    PLE_DIRECT_GATHER_KERNEL_NAME,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_PLE_DIM,
    QWEN4_VOCAB_SIZE,
    QWEN_DEFAULT_SPECIAL_TOKEN_IDS,
    RTX5090_HOT_VRAM_BUDGET_MIB,
    WAVE43C_CUBIN_KERNELS,
    BlackwellPLEHot65KBurst8Engine,
    Burst8DeviceState,
    ColdPLERowDecoder,
    Hot65KDirectPLETable,
    PLEArtifactIntegrityError,
    PLEArtifactIQGateError,
    build_hot65k_ple_artifact,
    build_promoted_hash_table,
    compute_ple_quant_quality_metrics,
    dequantize_ple_e4m3fn_np,
    detect_runtime_arch,
    discover_ptxas,
    e4m3fn_u8_to_f32_scalar,
    emit_wave43c_kernel_ptx,
    estimate_hot65k_vram_bytes,
    generate_realistic_bpe_token_stream,
    is_cuda_visible_env_enabled,
    load_hlx_ple_artifact,
    lookup_promoted_hash_table,
    ple_artifact_filename,
    ple_lowbias32_hash,
    quantize_ple_e4m3fn_np,
    ref_burst8_step_controller_i32,
    ref_ple_hot65k_direct_gather_f32,
    save_hlx_ple_artifact,
    select_optimal_hot65k_tokens,
    select_ple_burst8_profile,
    validate_cubin_elf,
    verify_hlx_ple_artifact_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_ple_hot65k_burst8_engine.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _live_cuda_profile_and_arch() -> tuple[str, str]:
    arch = detect_runtime_arch(default=ARCH_RTX5090)
    prof = PROFILE_DGX_SPARK if arch == ARCH_DGX_SPARK else PROFILE_RTX5090
    return prof, arch


def _make_synth_ple_decoder(vocab_size: int, ple_dim: int, *, seed: int = 4303):
    """Lightweight deterministic PLE row generator (models 248K vocab without 38 GiB alloc)."""
    rng = np.random.default_rng(int(seed))
    basis = (rng.standard_normal((1024, ple_dim)).astype(np.float32) * 0.045)

    def _decode(ids):
        idx = np.asarray(ids, dtype=np.int64)
        rows = basis[idx & 1023] + (((idx >> 10) & 255).astype(np.float32)[:, None] * 1.25e-4)
        return np.ascontiguousarray(rows, dtype=np.float32)

    return _decode


class _FakeCompressedPLEModule:
    """Simulated compressed PLE module (0-byte weight marker matching Qwen4CompressedPLEModule)."""

    def __init__(self, vocab_size: int, ple_dim: int, *, seed: int = 4303) -> None:
        self.num_embeddings = int(vocab_size)
        self.embedding_dim = int(ple_dim)
        self.weight = torch.empty((0,), dtype=torch.bfloat16, device="cpu")
        self.shards = ["simulated_compressed_ple_shard"]
        self._dec = _make_synth_ple_decoder(vocab_size, ple_dim, seed=seed)
        self.lookup_calls = 0

    def lookup_cpu_ids_to_gpu(self, gids):
        self.lookup_calls += 1
        return torch.from_numpy(self._dec(gids)).to(dtype=torch.bfloat16)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 151645
        self.bos_token_id = 151643
        self.all_special_ids = [151643, 151644, 151645, 248044, 248045]

    def get_vocab(self) -> dict[str, int]:
        return {
            "the": 279,
            "return": 471,
            "def": 755,
            "class": 70001,
            "async": 70002,
            "lambda": 70003,
        }


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Env Vars & Lazy Heavy Imports
# =============================================================================
class TestWave43CHygieneAndLazyImports(unittest.TestCase):
    def test_strict_lf_ast_and_zero_unregistered_env_tokens(self) -> None:
        env_pat = re.compile(r"H" + r"ELIX_[A-Z0-9_]+")
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"{path.name} contains CR bytes")
            self.assertTrue(raw.endswith(b"\n"), f"{path.name} missing trailing LF")
            txt = raw.decode("utf-8")
            ast.parse(txt)
            self.assertEqual(env_pat.findall(txt), [], f"{path.name} contains unregistered env tokens")

    def test_lazy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys\n"
            "import qwen_learning.blackwell_ple_hot65k_burst8_engine as m\n"
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]\n"
            "assert bad == [], f'Eagerly imported heavy modules: {bad}'\n"
            "assert m._TORCH is None and m._NUMPY is None\n"
            "assert m.select_ple_burst8_profile('rtx5090_sm120a').arch == 'sm_120a'\n"
            "assert m.select_ple_burst8_profile('dgx_spark_sm121a').unified_zero_copy is True\n"
            "assert m.ple_lowbias32_hash(42) != 42\n"
            "assert abs(m.e4m3fn_u8_to_f32_scalar(0x38) - 1.0) < 1e-6\n"
            "assert m._TORCH is None and m._NUMPY is None\n"
            "print('LAZY_OK')\n"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("LAZY_OK", res.stdout)

    def test_pure_stdlib_artifact_verifier_without_torch_or_numpy(self) -> None:
        dec = _make_synth_ple_decoder(1024, 64, seed=11)
        art = build_hot65k_ple_artifact(dec, vocab_size=1024, ple_dim=64, direct_size=512, promo_capacity=64)
        with tempfile.TemporaryDirectory() as td:
            p = save_hlx_ple_artifact(art, Path(td) / "verify_test.hlx_ple")
            code = (
                "import sys\n"
                "import qwen_learning.blackwell_ple_hot65k_burst8_engine as m\n"
                f"out = m.verify_hlx_ple_artifact_file({str(p)!r})\n"
                "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]\n"
                "assert bad == [], f'Verifier imported {bad}'\n"
                "assert m._TORCH is None and m._NUMPY is None\n"
                "assert out['verified'] is True\n"
                "print('STDLIB_VERIFY_OK')\n"
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("STDLIB_VERIFY_OK", res.stdout)


# =============================================================================
# 2. Silicon Profiles & Memory Budget Accounting
# =============================================================================
class TestWave43CSiliconProfilesAndBudget(unittest.TestCase):
    def test_separate_rtx5090_and_dgx_spark_profiles(self) -> None:
        p5090 = select_ple_burst8_profile(PROFILE_RTX5090)
        pspark = select_ple_burst8_profile(PROFILE_DGX_SPARK)

        self.assertEqual(p5090.arch, ARCH_RTX5090)
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.hot_vram_budget_mib, RTX5090_HOT_VRAM_BUDGET_MIB)
        self.assertFalse(p5090.unified_zero_copy)
        self.assertEqual(p5090.direct_storage_dtype, "fp8_e4m3fn")
        self.assertEqual(p5090.thermal_cap_c, 82.0)

        self.assertEqual(pspark.arch, ARCH_DGX_SPARK)
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.hot_vram_budget_mib, DGX_SPARK_HOT_VRAM_BUDGET_MIB)
        self.assertTrue(pspark.unified_zero_copy)
        self.assertEqual(pspark.direct_storage_dtype, "fp16")
        self.assertEqual(pspark.thermal_cap_c, 75.0)

        self.assertEqual(ple_artifact_filename(p5090), "ple_hot65k_rtx5090_sm120a.hlx_ple")
        self.assertEqual(ple_artifact_filename(pspark), "ple_hot65k_dgx_spark_sm121a.hlx_ple")

        with self.assertRaises(ValueError):
            select_ple_burst8_profile("unknown_gpu_arch")
        with self.assertRaises(ValueError):
            select_ple_burst8_profile(PROFILE_RTX5090, default_burst_k=0)

    def test_rtx5090_hot65k_fits_strictly_within_16_mib(self) -> None:
        est = estimate_hot65k_vram_bytes(
            direct_size=HOT65K_DIRECT_SIZE,
            ple_dim=QWEN4_PLE_DIM,
            promo_capacity=4096,
            direct_storage_dtype="fp8_e4m3fn",
            direct_all_valid=True,
            unified_zero_copy=False,
            budget_mib=RTX5090_HOT_VRAM_BUDGET_MIB,
        )
        self.assertTrue(est["within_budget"])
        self.assertLessEqual(est["total_mib"], 16.0)
        self.assertLess(est["total_mib"], 10.0)  # ~8.73 MiB actual!

        # DGX Spark unified zero-copy direct bank incurs 0 discrete direct VRAM bytes
        est_spark = estimate_hot65k_vram_bytes(
            direct_size=HOT65K_DIRECT_SIZE,
            ple_dim=QWEN4_PLE_DIM,
            promo_capacity=0,
            unified_zero_copy=True,
            budget_mib=DGX_SPARK_HOT_VRAM_BUDGET_MIB,
        )
        self.assertEqual(est_spark["direct_vals_bytes"], 0)
        self.assertTrue(est_spark["within_budget"])

    def test_auto_detect_sm120a_and_sm121a_via_capability_mock(self) -> None:
        with (
            mock.patch(
                "qwen_learning.blackwell_ple_hot65k_burst8_engine.is_cuda_visible_env_enabled",
                return_value=True,
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 1)),
        ):
            self.assertEqual(detect_runtime_arch(), ARCH_DGX_SPARK)
            prof_auto = select_ple_burst8_profile("auto")
            self.assertEqual(prof_auto.name, PROFILE_DGX_SPARK)
            self.assertEqual(prof_auto.arch, ARCH_DGX_SPARK)
            eng_auto = BlackwellPLEHot65KBurst8Engine()
            self.assertEqual(eng_auto.profile.name, PROFILE_DGX_SPARK)
            self.assertEqual(eng_auto.default_arch, ARCH_DGX_SPARK)
            self.assertEqual(eng_auto._resolve_live_load_arch(None), ARCH_DGX_SPARK)
            # Even when RTX 5090 FP8 profile is chosen explicitly, live kernel load resolves sm_121a on GB10!
            eng_fp8 = BlackwellPLEHot65KBurst8Engine(profile=PROFILE_RTX5090)
            self.assertEqual(eng_fp8._resolve_live_load_arch(None), ARCH_DGX_SPARK)

        with (
            mock.patch(
                "qwen_learning.blackwell_ple_hot65k_burst8_engine.is_cuda_visible_env_enabled",
                return_value=True,
            ),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
        ):
            self.assertEqual(detect_runtime_arch(), ARCH_RTX5090)
            prof_auto = select_ple_burst8_profile("auto")
            self.assertEqual(prof_auto.name, PROFILE_RTX5090)
            self.assertEqual(prof_auto.arch, ARCH_RTX5090)
            eng_auto = BlackwellPLEHot65KBurst8Engine()
            self.assertEqual(eng_auto.profile.name, PROFILE_RTX5090)
            self.assertEqual(eng_auto.default_arch, ARCH_RTX5090)
            self.assertEqual(eng_auto._resolve_live_load_arch(None), ARCH_RTX5090)


# =============================================================================
# 3. Real `ptxas -v` Zero-Spill Compilation (`sm_120a` + `sm_121a`)
# =============================================================================
class TestWave43CPTXZeroSpillCompilation(unittest.TestCase):
    def test_ptx_emission_headers_and_validation(self) -> None:
        for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            for kname in WAVE43C_CUBIN_KERNELS:
                ptx = emit_wave43c_kernel_ptx(kname, arch=arch)
                self.assertIn(f".version {exp_ver}", ptx)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn(f".visible .entry {kname}", ptx)
        with self.assertRaises(ValueError):
            emit_wave43c_kernel_ptx("no_such_kernel")

    def test_real_ptxas_zero_spill_both_kernels_dual_blackwell(self) -> None:
        ptxas = discover_ptxas()
        if ptxas is None:
            self.skipTest("ptxas not found in PATH or triton backends")
        with tempfile.TemporaryDirectory() as td:
            eng = BlackwellPLEHot65KBurst8Engine(cache_dir=td)
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                arts = eng.compile_all(arch=arch, force_recompile=True)
                self.assertEqual(set(arts.keys()), set(WAVE43C_CUBIN_KERNELS))
                for kname, art in arts.items():
                    elf_info = validate_cubin_elf(art.cubin_bytes)
                    self.assertEqual(elf_info["elf_class"], ELFCLASS64)
                    self.assertEqual(elf_info["elf_machine"], EM_CUDA)
                    self.assertTrue(art.stats.zero_spill, f"{arch} {kname} spilled!")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertEqual(art.stats.smem_bytes, 0)
                    self.assertGreater(art.stats.registers, 0)


# =============================================================================
# 4. Hot-65K Pre-Warmer, OCP FP8 Quality Gate & Dual-SHA-256 `.hlx_ple` Disk Shard
# =============================================================================
class TestWave43CPreWarmerAndDiskArtifact(unittest.TestCase):
    def test_optimal_token_selector_and_hash_table(self) -> None:
        tok = _FakeTokenizer()
        sel = select_optimal_hot65k_tokens(
            QWEN4_VOCAB_SIZE,
            direct_size=HOT65K_DIRECT_SIZE,
            promo_capacity=128,
            tokenizer=tok,
            token_frequencies={90001: 500.0, 90002: 250.0, 120000: 100.0},
            extra_priority_ids=[200000],
        )
        self.assertEqual(sel["direct_size"], HOT65K_DIRECT_SIZE)
        self.assertTrue(sel["tokenizer_inspected"])
        promo_set = set(sel["promoted_ids"])
        for must_have in (151643, 151645, 248044, 248045, 70001, 90001, 90002, 200000):
            self.assertIn(must_have, promo_set)

        keys, slots, slot_toks, stats = build_promoted_hash_table(sel["promoted_ids"], promo_capacity=128)
        self.assertLessEqual(stats["load_factor"], 0.5)
        self.assertLess(stats["mean_probe_length"], 2.0)
        for tid in sel["promoted_ids"]:
            sl, probes = lookup_promoted_hash_table(tid, keys, slots)
            self.assertGreaterEqual(sl, 0)
            self.assertEqual(slot_toks[sl], tid)
            self.assertGreaterEqual(probes, 1)
        sl_miss, _ = lookup_promoted_hash_table(247999, keys, slots)
        self.assertEqual(sl_miss, -1)

    def test_ocp_fp8_quantization_oos_cos_and_fail_closed_iq_gate(self) -> None:
        rng = np.random.default_rng(123)
        rows_fp16 = (rng.standard_normal((2048, 128)) * 0.05).astype(np.float16)
        codes, scales = quantize_ple_e4m3fn_np(rows_fp16.astype(np.float32))
        metrics = compute_ple_quant_quality_metrics(rows_fp16, codes, scales)
        self.assertGreaterEqual(metrics["oos_cos"], DEFAULT_MIN_OOS_COS)
        self.assertGreaterEqual(metrics["mean_row_cos"], 0.999)
        self.assertEqual(e4m3fn_u8_to_f32_scalar(0), 0.0)
        self.assertTrue(math.isnan(e4m3fn_u8_to_f32_scalar(0x7F)))

        # Fail-closed IQ gate must reject impossible threshold
        with self.assertRaises(PLEArtifactIQGateError):
            build_hot65k_ple_artifact(
                rows_fp16,
                vocab_size=2048,
                ple_dim=128,
                direct_size=2048,
                promo_capacity=0,
                min_oos_cos=0.9999999,
                fail_closed_iq_gate=True,
            )

    def test_dual_sha256_save_load_speed_and_tamper_rejection(self) -> None:
        # Full 65,536 x 128 RTX 5090 shard to verify real < 40 ms boot load speed!
        dec = _make_synth_ple_decoder(QWEN4_VOCAB_SIZE, QWEN4_PLE_DIM, seed=99)
        art = build_hot65k_ple_artifact(
            dec,
            vocab_size=QWEN4_VOCAB_SIZE,
            ple_dim=QWEN4_PLE_DIM,
            profile=PROFILE_RTX5090,
            direct_size=HOT65K_DIRECT_SIZE,
            promo_capacity=64,
            tokenizer=_FakeTokenizer(),
        )
        self.assertGreaterEqual(art.quality_receipt["oos_cos"], DEFAULT_MIN_OOS_COS)

        with tempfile.TemporaryDirectory() as td:
            p = save_hlx_ple_artifact(art, Path(td) / ple_artifact_filename(PROFILE_RTX5090))
            self.assertTrue(p.is_file())
            self.assertLess(p.stat().st_size, 10 * 1024 * 1024)  # < 10 MiB on disk!

            with load_hlx_ple_artifact(
                p,
                expected_profile=PROFILE_RTX5090,
                expected_vocab_size=QWEN4_VOCAB_SIZE,
                expected_ple_dim=QWEN4_PLE_DIM,
                expected_config_fingerprint=art.config_fingerprint,
            ) as loaded:
                self.assertTrue(loaded.dual_sha256_verified)
                self.assertLess(loaded.load_time_ms, 40.0)
                np.testing.assert_array_equal(loaded.direct_vals, art.direct_vals)
                np.testing.assert_array_equal(loaded.direct_scales, art.direct_scales)
                np.testing.assert_array_equal(loaded.promoted_token_ids, art.promoted_token_ids)
                np.testing.assert_array_equal(loaded.promoted_vals, art.promoted_vals)

            # Wrong profile / vocab / dim / fingerprint must fail closed!
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(p, expected_profile=PROFILE_DGX_SPARK)
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(p, expected_vocab_size=QWEN4_VOCAB_SIZE + 1)
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(p, expected_ple_dim=64)
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(p, expected_config_fingerprint="deadbeef")

            # 1-byte tamper in header JSON -> fail closed
            orig_bytes = bytearray(p.read_bytes())
            bad_hdr = Path(td) / "tamper_hdr.hlx_ple"
            tampered1 = bytearray(orig_bytes)
            tampered1[120] ^= 0x01
            bad_hdr.write_bytes(tampered1)
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(bad_hdr)

            # 1-byte tamper in binary payload -> fail closed
            bad_pay = Path(td) / "tamper_pay.hlx_ple"
            tampered2 = bytearray(orig_bytes)
            tampered2[-17] ^= 0x80
            bad_pay.write_bytes(tampered2)
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(bad_pay)

            # 1-bit tamper in fixed header flags -> fail closed
            bad_fl = Path(td) / "tamper_flags.hlx_ple"
            tampered3 = bytearray(orig_bytes)
            tampered3[12] ^= 0x08
            bad_fl.write_bytes(tampered3)
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(bad_fl)

            # Truncated file -> fail closed
            bad_trunc = Path(td) / "trunc.hlx_ple"
            bad_trunc.write_bytes(orig_bytes[:64])
            with self.assertRaises(PLEArtifactIntegrityError):
                load_hlx_ple_artifact(bad_trunc)


# =============================================================================
# 5. CPU Reference Parity, Hit Rate (`>= 98.5%` vs `~6.7%`) & Burst-K Stop Semantics
# =============================================================================
class TestWave43CCPUReferenceParityAndHitRate(unittest.TestCase):
    def test_kernel1_cpu_direct_promo_miss_residual_and_online_promotion(self) -> None:
        V, D, D_SZ = 4096, 64, 1024
        dec = _make_synth_ple_decoder(V, D, seed=55)
        eng = BlackwellPLEHot65KBurst8Engine(profile=PROFILE_RTX5090)
        tbl, _ = eng.prewarm_from_source(
            dec,
            vocab_size=V,
            ple_dim=D,
            direct_size=D_SZ,
            promo_capacity=16,
            extra_priority_ids=[2000, 3000],
            include_qwen_specials=False,
            device="cpu",
        )
        # Direct hits (0, 511, 1023) -> 0 hash probes!
        toks_dir = torch.tensor([0, 511, 1023], dtype=torch.int32)
        out_dir, mm_dir = eng.gather_ple_direct(toks_dir, backend="cpu")
        self.assertEqual(int(mm_dir.item()), 0)
        tel0 = tbl.read_gpu_telemetry()
        self.assertEqual(tel0["direct_hits"], 3)
        self.assertEqual(tel0["hash_probes"], 0)

        # Mixed direct (42), promoted high-ID (2000), cold misses (2500, 3500), OOB (-1, V)
        mixed = torch.tensor([42, 2000, 2500, 3500, -1, V], dtype=torch.int64)
        resid_init = torch.randn((6, D), dtype=torch.float32)
        out_add = resid_init.clone()
        out_add, mm_mix = eng.gather_ple_direct(mixed, out=out_add, residual_add=True, backend="cpu")
        # Bits 2, 3, 4, 5 must be set (0b111100 = 0x3C)
        self.assertEqual(int(mm_mix.item()), 0x3C)
        # Cold-miss rows MUST keep original residual completely untouched!
        for miss_idx in (2, 3, 4, 5):
            torch.testing.assert_close(out_add[miss_idx], resid_init[miss_idx], atol=0.0, rtol=0.0)
        # Hit rows must equal resid + dequantized FP8 row
        exp_42 = torch.from_numpy(
            dequantize_ple_e4m3fn_np(tbl.direct_vals_dev[42:43].numpy(), tbl.direct_scales_dev[42:43].numpy())[0]
        )
        torch.testing.assert_close(out_add[0], resid_init[0] + exp_42, atol=1e-6, rtol=0.0)

        # gather_with_cold_fallback must patch misses bit-exact AND queue online high-ID promotions!
        out_fb = resid_init[:4].clone()
        out_fb, mm_fb = eng.gather_with_cold_fallback(
            torch.tensor([42, 2000, 2500, 3500], dtype=torch.int32),
            out=out_fb,
            residual_add=True,
            backend="cpu",
        )
        self.assertEqual(mm_fb, 0x0C)
        cold_2500 = torch.from_numpy(dec([2500])[0])
        torch.testing.assert_close(out_fb[2], resid_init[2] + cold_2500, atol=1e-6, rtol=0.0)

        # Flush online promotion -> 2500 & 3500 become promoted GPU hits!
        pres = eng.flush_online_promotions(max_promote=16, force=True)
        self.assertEqual(pres["promoted"], 2)
        _, mm_after = eng.gather_ple_direct(torch.tensor([2500, 3500], dtype=torch.int32), backend="cpu")
        self.assertEqual(int(mm_after.item()), 0)

        # Fill promo capacity (16) and trigger LFU/LRU eviction + tombstone compaction
        fill_ids = list(range(2100, 2135))
        ev_res = tbl.promote_high_id_tokens(fill_ids, dec, cand_freqs=[50] * len(fill_ids), force=True)
        self.assertGreater(ev_res["evicted"], 0)
        self.assertLessEqual(tbl.promo_entries, 16)

    def test_realistic_bpe_hit_rate_exceeds_98_5_pct_vs_cold_start(self) -> None:
        stream = generate_realistic_bpe_token_stream(4096, vocab_size=QWEN4_VOCAB_SIZE, seed=2026)
        dec = _make_synth_ple_decoder(QWEN4_VOCAB_SIZE, 32, seed=2026)
        eng = BlackwellPLEHot65KBurst8Engine(profile=PROFILE_RTX5090)

        # 1) Cold-start baseline (only 1136 low/sparse entries populated -> mirrors live ~6.7% hit rate!)
        cold_tbl = Hot65KDirectPLETable(
            vocab_size=QWEN4_VOCAB_SIZE,
            direct_size=HOT65K_DIRECT_SIZE,
            ple_dim=32,
            promo_capacity=0,
            direct_all_valid=False,
            device="cpu",
        )
        # Seed only rare scattered entries mimicking cold session warmup
        cold_tbl.set_direct_subset_valid_ids(list(range(2000, 3136)))
        for i in range(0, len(stream), 16):
            eng.gather_ple_direct(stream[i : i + 16], hot_table=cold_tbl, backend="cpu")
        cold_hr = cold_tbl.read_gpu_telemetry()["hit_rate"]
        self.assertLess(cold_hr, 0.25)

        # 2) Wave 43C Pre-Warmed Hot-65K + online promotion -> >= 98.5% hit rate!
        tbl, _ = eng.prewarm_from_source(
            dec,
            vocab_size=QWEN4_VOCAB_SIZE,
            ple_dim=32,
            direct_size=HOT65K_DIRECT_SIZE,
            promo_capacity=512,
            device="cpu",
        )
        for i in range(0, len(stream), 16):
            eng.gather_with_cold_fallback(stream[i : i + 16], backend="cpu")
            if (i // 16) % 16 == 15:
                eng.flush_online_promotions(max_promote=64)
        warm_tel = tbl.read_gpu_telemetry()
        self.assertGreaterEqual(warm_tel["hit_rate"], 0.985)
        self.assertLess(warm_tel["mean_hash_probes"], 0.05)

    def test_kernel2_burst_k_controller_stop_semantics_and_cpu_parity(self) -> None:
        eng = BlackwellPLEHot65KBurst8Engine(profile=PROFILE_RTX5090)
        stops = [151645, 151643]
        stop_set = set(stops)

        scenarios = [
            ("no_stop_24_toks", [10 + i for i in range(24)], True),
            ("stop_at_step_0_inc", [151645, 11, 12, 13, 14, 15, 16, 17], True),
            ("stop_at_step_0_exc", [151645, 11, 12, 13, 14, 15, 16, 17], False),
            ("stop_mid_burst_inc", [10, 20, 30, 151643, 99, 88, 77, 66], True),
            ("stop_mid_burst_exc", [10, 20, 30, 151643, 99, 88, 77, 66], False),
            ("stop_last_step_inc", [1, 2, 3, 4, 5, 6, 7, 151645], True),
            ("stop_second_burst", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 151645, 99, 98, 97, 96, 95], True),
        ]

        for name, seq, inc_stop in scenarios:
            with self.subTest(scenario=name):
                # Step-by-step CPU oracle
                oracle: list[int] = []
                for t in seq:
                    if t in stop_set:
                        if inc_stop:
                            oracle.append(t)
                        break
                    oracle.append(t)

                st = eng.create_burst_state(burst_k=8, device="cpu", bind=False)
                st.reset_sequence(start_pos=16, start_kv_len=16, initial_tok=0, stop_token_ids=stops)
                collected: list[int] = []
                cursor = 0
                syncs = 0
                while cursor < len(seq):
                    def _step(s_i: int, s_obj: Burst8DeviceState) -> None:
                        nonlocal cursor
                        tok = seq[cursor] if cursor < len(seq) else 777
                        cursor += 1
                        s_obj.next_tok_dev[0] = tok

                    res = eng.run_device_resident_burst_k(
                        _step,
                        st,
                        burst_k=8,
                        max_kv_len=64,
                        include_stop_token=inc_stop,
                        reset_before_step0=True,
                        backend="cpu",
                    )
                    syncs += res.host_syncs
                    collected.extend(res.tokens)
                    if res.stopped:
                        break
                self.assertEqual(collected, oracle)
                if name == "no_stop_24_toks":
                    self.assertEqual(syncs, 3)  # 24 tokens / 3 syncs = 8.0x!
                    self.assertEqual(int(st.pos_dev.item()), 16 + 24)
                    self.assertEqual(int(st.kv_len_dev.item()), 16 + 24)


# =============================================================================
# 6. Runtime Attachment (`attach_to_qwen4_runtime`) & JSON-Safe Telemetry
# =============================================================================
class TestWave43CRuntimeAttachmentAndTelemetry(unittest.TestCase):
    def test_attach_detach_and_disk_autodiscovery(self) -> None:
        V, D = 2048, 64
        fake_mod = _FakeCompressedPLEModule(V, D, seed=77)
        with tempfile.TemporaryDirectory() as td:
            rt = types.SimpleNamespace(
                device="cpu",
                _hardware_profile={"arch": ARCH_RTX5090},
                text_config=types.SimpleNamespace(vocab_size=V, ple_embed_dim=D),
                tokenizer=_FakeTokenizer(),
                _ple_fast_info={
                    "ple_layers": [(0, fake_mod)],
                    "ple_cpu_descs": {0: {"ngram_embedding": fake_mod}},
                },
                model_dir=td,
                _state_dir=Path(td),
                _gpu_ple_gather_can_burst8=False,
                _gpu_ple_gather_reason="cold_init",
                _gpu_ple_gather_hot_mib=0.0,
            )

            # First attach pre-warms live and saves `ple_hot65k_rtx5090_sm120a.hlx_ple`!
            eng1 = BlackwellPLEHot65KBurst8Engine(profile=PROFILE_RTX5090)
            info1 = eng1.attach_to_qwen4_runtime(
                rt,
                auto_prewarm=True,
                save_prewarmed_artifact=True,
                direct_size=1024,
                promo_capacity=64,
            )
            self.assertTrue(info1["attached"])
            self.assertEqual(info1["source_mode"], "prewarmed_live")
            self.assertTrue(info1["burst8_ple_unlocked"])
            self.assertTrue(rt._gpu_ple_gather_can_burst8)
            self.assertEqual(rt._gpu_ple_gather_reason, "wave43c_ple_hot65k_burst8_ready")
            self.assertTrue((Path(td) / ple_artifact_filename(PROFILE_RTX5090)).is_file())

            tel_json = json.dumps(rt.ple_hot65k_burst8_telemetry())
            self.assertIn("burst8_ple_unlocked", tel_json)

            eng1.detach_from_qwen4_runtime(rt)
            self.assertFalse(rt._gpu_ple_gather_can_burst8)
            self.assertEqual(rt._gpu_ple_gather_reason, "cold_init")

            # Second attach auto-discovers the saved `.hlx_ple` shard cleanly!
            eng2 = BlackwellPLEHot65KBurst8Engine(profile=PROFILE_RTX5090)
            info2 = eng2.attach_to_qwen4_runtime(rt, direct_size=1024, promo_capacity=64)
            self.assertEqual(info2["source_mode"], "disk_artifact")
            self.assertTrue(info2["load_info"]["dual_sha256_verified"])
            self.assertTrue(info2["burst8_ple_unlocked"])
            eng2.detach_from_qwen4_runtime(rt)


# =============================================================================
# 7. Live RTX 5090 CUDA Verification, CUDAGraph Burst-8 Loop & Benchmarks
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA Blackwell GPU not available")
class TestWave43CLiveRTX5090CUDA(unittest.TestCase):
    def test_01_live_full_hot65k_prewarm_reload_and_kernel1_parity(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        V, D = QWEN4_VOCAB_SIZE, QWEN4_PLE_DIM
        dec = _make_synth_ple_decoder(V, D, seed=4301)
        live_prof, live_arch = _live_cuda_profile_and_arch()
        is_spark = live_arch == ARCH_DGX_SPARK

        with tempfile.TemporaryDirectory() as td:
            # Default profile="auto" MUST auto-detect sm_121a on DGX Spark GB10 and sm_120a on RTX 5090!
            eng = BlackwellPLEHot65KBurst8Engine(cache_dir=td)
            self.assertEqual(eng.default_arch, live_arch)
            self.assertEqual(eng.profile.name, live_prof)
            warmed = eng.warmup()
            self.assertEqual(set(warmed.keys()), set(WAVE43C_CUBIN_KERNELS))

            # Verify BOTH the native profile AND the compact FP8 <= 16 MiB RTX 5090 table format on live GPU!
            for prof_to_test in (live_prof, PROFILE_RTX5090 if is_spark else PROFILE_DGX_SPARK):
                eng_p = BlackwellPLEHot65KBurst8Engine(profile=prof_to_test, cache_dir=td)
                eng_p.warmup()  # Auto-loads native sm_121a on GB10 / sm_120a on RTX 5090!
                art_path = Path(td) / ple_artifact_filename(prof_to_test)
                tbl, art = eng_p.prewarm_from_source(
                    dec,
                    vocab_size=V,
                    ple_dim=D,
                    tokenizer=_FakeTokenizer(),
                    save_path=art_path,
                    device="cuda",
                )
                self.assertGreaterEqual(art.quality_receipt["oos_cos"], DEFAULT_MIN_OOS_COS)
                self.assertLessEqual(tbl.vram_mib, eng_p.profile.hot_vram_budget_mib)
                if prof_to_test == PROFILE_RTX5090:
                    self.assertLessEqual(tbl.vram_mib, RTX5090_HOT_VRAM_BUDGET_MIB)

                # Fast dual-SHA-256 disk reload
                tbl_gpu, load_info = eng_p.load_prewarmed_artifact(art_path, cold_source=dec, device="cuda")
                torch.cuda.synchronize()
                self.assertTrue(load_info["dual_sha256_verified"])
                max_load_ms = 160.0 if (is_spark or prof_to_test == PROFILE_DGX_SPARK) else 40.0
                self.assertLess(load_info["total_load_ms"], max_load_ms)
                self.assertLessEqual(tbl_gpu.vram_mib, eng_p.profile.hot_vram_budget_mib)

                tbl_cpu, _ = eng_p.load_prewarmed_artifact(art_path, cold_source=dec, device="cpu", bind=False)

                # Parity across M in {1, 4, 8, 16}, FP32/BF16/FP16, residual_add True/False, direct+promo+miss
                base_ids = [0, 1, 42, 65535, 151645, 70001, 200000, 247000, 123, 456, 151643, 248044, -5, V + 3, 999, 65534]
                for m in (1, 4, 8, 16):
                    for out_dt in (torch.float32, torch.bfloat16, torch.float16):
                        for radd in (False, True):
                            toks_c = torch.tensor(base_ids[:m], dtype=torch.int32)
                            toks_g = toks_c.cuda()
                            resid_c = torch.randn((m, D), dtype=out_dt)
                            out_c = resid_c.clone() if radd else None
                            out_g = resid_c.cuda().clone() if radd else None

                            out_g, mm_g = eng_p.gather_ple_direct(
                                toks_g,
                                hot_table=tbl_gpu,
                                out=out_g,
                                residual_add=radd,
                                out_dtype=out_dt,
                                synchronize=True,
                            )
                            out_c, mm_c = ref_ple_hot65k_direct_gather_f32(
                                toks_c,
                                tbl_cpu,
                                out=out_c,
                                residual_add=radd,
                                out_dtype=out_dt,
                            )
                            self.assertEqual(
                                int(mm_g.item()),
                                mm_c,
                                f"miss_mask mismatch prof={prof_to_test} m={m} dt={out_dt} radd={radd}",
                            )
                            max_err = float((out_g.float().cpu() - out_c.float()).abs().max().item())
                            tol = 0.0 if out_dt == torch.float32 else 1e-3
                            self.assertLessEqual(
                                max_err,
                                tol,
                                f"parity err={max_err} prof={prof_to_test} m={m} dt={out_dt} radd={radd}",
                            )

                # Verify 0 hash probes on pure direct-indexed tokens (< 65536)
                tbl_gpu.reset_telemetry()
                direct_batch = torch.tensor([0, 7, 128, 4095, 32768, 65535], dtype=torch.int32, device="cuda")
                _, mm_d = eng_p.gather_ple_direct(direct_batch, hot_table=tbl_gpu, synchronize=True)
                self.assertEqual(int(mm_d.item()), 0)
                tel_d = tbl_gpu.read_gpu_telemetry()
                self.assertEqual(tel_d["direct_hits"], 6)
                self.assertEqual(tel_d["hash_probes"], 0)

            # Verify DGX Spark unified zero-copy FP16 direct path on live GPU
            full_fp16 = torch.randn((2048, D), dtype=torch.float16, device="cuda")
            spark_tbl = eng.bind_unified_spark_ple(full_fp16, bind=False)
            self.assertTrue(spark_tbl.unified_zero_copy)
            self.assertEqual(
                spark_tbl.vram_bytes,
                spark_tbl.miss_mask_dev.numel() * 4
                + spark_tbl.miss_tokens_dev.numel() * 4
                + spark_tbl.telemetry_dev.numel() * 4,
            )
            sp_toks = torch.tensor([5, 500, 2047], dtype=torch.int32, device="cuda")
            sp_out, sp_mm = eng.gather_ple_direct(sp_toks, hot_table=spark_tbl, out_dtype=torch.float32, synchronize=True)
            self.assertEqual(int(sp_mm.item()), 0)
            torch.testing.assert_close(sp_out, full_fp16[sp_toks.long()].float(), atol=0.0, rtol=0.0)

        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        self.assertLess(peak_mib, 512.0)

    def test_02_live_kernel2_burst8_cudagraph_8x_sync_reduction_and_exact_stop(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        V, D = 65536, QWEN4_PLE_DIM
        dec = _make_synth_ple_decoder(V, D, seed=4302)
        STOP_EOS = 65500
        STOP_IM_END = 65501
        stops = [STOP_EOS, STOP_IM_END]

        with tempfile.TemporaryDirectory() as td:
            eng = BlackwellPLEHot65KBurst8Engine(profile="auto", cache_dir=td)
            eng.warmup()
            tbl, _ = eng.prewarm_from_source(dec, vocab_size=V, ple_dim=D, promo_capacity=0, device="cuda")

            # Build deterministic GPU token lookup schedule simulating an 8-step device-resident model
            def _run_cudagraph_sequence(token_schedule: list[int], *, include_stop: bool) -> tuple[list[int], int, int, int]:
                sched_gpu = torch.tensor(token_schedule + [9999] * 16, dtype=torch.int32, device="cuda")
                st = eng.create_burst_state(burst_k=8, device="cuda", bind=True)
                st.reset_sequence(start_pos=0, start_kv_len=0, initial_tok=1, stop_token_ids=stops)
                hidden_dev = torch.zeros((1, D), dtype=torch.float32, device="cuda")
                step_counter = torch.zeros((1,), dtype=torch.int64, device="cuda")
                one_i64 = torch.ones((1,), dtype=torch.int64, device="cuda")

                # Warmup before CUDAGraph capture (reset state afterwards!)
                for s in range(8):
                    eng.gather_ple_direct(st.next_input_tok_dev, out=hidden_dev, residual_add=True)
                    st.next_tok_dev.copy_(sched_gpu.index_select(0, step_counter))
                    step_counter.add_(one_i64)
                    eng.step_burst_state(
                        st,
                        step_idx=s,
                        max_kv_len=256,
                        include_stop_token=include_stop,
                        reset_before_step0=(s == 0),
                    )
                torch.cuda.synchronize()

                # Capture ONE 8-step device-resident CUDAGraph (ZERO host syncs across all 8 steps!)
                st.reset_sequence(start_pos=0, start_kv_len=0, initial_tok=1, stop_token_ids=stops)
                step_counter.zero_()
                hidden_dev.zero_()
                g_burst8 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_burst8):
                    for s in range(8):
                        eng.gather_ple_direct(
                            st.next_input_tok_dev,
                            out=hidden_dev,
                            miss_mask_dev=st.ple_miss_mask_dev,
                            residual_add=True,
                            or_miss_mask=(s > 0),
                        )
                        st.next_tok_dev.copy_(sched_gpu.index_select(0, step_counter))
                        step_counter.add_(one_i64)
                        eng.step_burst_state(
                            st,
                            step_idx=s,
                            max_kv_len=256,
                            include_stop_token=include_stop,
                            reset_before_step0=(s == 0),
                        )
                torch.cuda.synchronize()

                # Replay graph cleanly from fresh sequence state!
                st.reset_sequence(start_pos=0, start_kv_len=0, initial_tok=1, stop_token_ids=stops)
                step_counter.zero_()
                hidden_dev.zero_()
                emitted_all: list[int] = []
                host_syncs = 0
                n_bursts = (len(token_schedule) + 7) // 8
                for _ in range(n_bursts):
                    g_burst8.replay()
                    res = eng.flush_burst_state(st)
                    host_syncs += res.host_syncs
                    emitted_all.extend(res.tokens)
                    if res.stopped:
                        break
                final_pos = int(st.pos_dev.item())
                final_kv = int(st.kv_len_dev.item())
                return emitted_all, host_syncs, final_pos, final_kv

            # Case 1: Full 64-token decode with NO stop -> EXACTLY 8 host syncs = 8.00x WDDM sync reduction!
            seq_64 = [(100 + i * 7) % 60000 for i in range(64)]
            got_64, syncs_64, pos_64, kv_64 = _run_cudagraph_sequence(seq_64, include_stop=True)
            self.assertEqual(got_64, seq_64)
            self.assertEqual(syncs_64, 8)
            self.assertAlmostEqual(len(got_64) / float(syncs_64), 8.0, places=6)
            self.assertEqual(pos_64, 64)
            self.assertEqual(kv_64, 64)

            # Case 2: Stop hits mid-3rd-burst at token index 19 -> 0 extra tokens leaked!
            seq_stop19 = [(200 + i * 3) % 60000 for i in range(19)] + [STOP_IM_END, 501, 502, 503, 504]
            got_inc, syncs_inc, pos_inc, kv_inc = _run_cudagraph_sequence(seq_stop19, include_stop=True)
            self.assertEqual(got_inc, seq_stop19[:20])  # Exact stop at index 19, 0 tokens leaked past stop!
            self.assertEqual(syncs_inc, 3)
            self.assertEqual(pos_inc, 19)  # Frozen at stop step!
            self.assertEqual(kv_inc, 19)

            got_exc, syncs_exc, pos_exc, kv_exc = _run_cudagraph_sequence(seq_stop19, include_stop=False)
            self.assertEqual(got_exc, seq_stop19[:19])  # Exclude stop token, 0 tokens leaked!
            self.assertEqual(syncs_exc, 3)
            self.assertEqual(pos_exc, 19)
            self.assertEqual(kv_exc, 19)

            # Case 3: Stop at step 0 (very first token is EOS!) -> 0 extra tokens leaked!
            seq_stop0 = [STOP_EOS, 11, 22, 33, 44, 55, 66, 77]
            got_s0_inc, syncs_s0, _, _ = _run_cudagraph_sequence(seq_stop0, include_stop=True)
            self.assertEqual(got_s0_inc, [STOP_EOS])
            self.assertEqual(syncs_s0, 1)
            got_s0_exc, _, _, _ = _run_cudagraph_sequence(seq_stop0, include_stop=False)
            self.assertEqual(got_s0_exc, [])

        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        self.assertLess(peak_mib, 512.0)

    def test_03_live_rtx5090_realistic_bpe_hit_rate_ge_98_5_pct(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        V, D = QWEN4_VOCAB_SIZE, QWEN4_PLE_DIM
        dec = _make_synth_ple_decoder(V, D, seed=4303)
        stream = generate_realistic_bpe_token_stream(8192, vocab_size=V, seed=4303)

        with tempfile.TemporaryDirectory() as td:
            eng = BlackwellPLEHot65KBurst8Engine(profile="auto", cache_dir=td)
            eng.warmup()
            tbl, _ = eng.prewarm_from_source(dec, vocab_size=V, ple_dim=D, tokenizer=_FakeTokenizer(), device="cuda")
            tbl.reset_telemetry()
            for i in range(0, len(stream), 16):
                chunk = torch.tensor(stream[i : i + 16], dtype=torch.int32, device="cuda")
                eng.gather_with_cold_fallback(chunk)
                if (i // 16) % 32 == 31:
                    eng.flush_online_promotions(max_promote=64)
            torch.cuda.synchronize()
            tel = eng.telemetry()
            self.assertGreaterEqual(tel["hit_rate"], 0.985)
            self.assertTrue(tel["within_vram_budget"])
            self.assertTrue(tel["kernels_zero_spill"])
            self.assertLessEqual(tel["vram_mib"], eng.profile.hot_vram_budget_mib)

        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        self.assertLess(peak_mib, 512.0)

    def test_04_live_kernel1_partial_bitmask_strided_and_kernel2_int64_autostep_clamp(self) -> None:
        torch.cuda.reset_peak_memory_stats()
        V, D = 4096, 128
        dec = _make_synth_ple_decoder(V, D, seed=4304)

        with tempfile.TemporaryDirectory() as td:
            eng = BlackwellPLEHot65KBurst8Engine(profile="auto", cache_dir=td)
            eng.warmup()
            tbl_g, art = eng.prewarm_from_source(
                dec, vocab_size=V, ple_dim=D, direct_size=1024, promo_capacity=64,
                extra_priority_ids=[2048, 3072], include_qwen_specials=False, device="cuda",
            )
            tbl_c, _ = eng.prewarm_from_source(
                dec, vocab_size=V, ple_dim=D, direct_size=1024, promo_capacity=64,
                extra_priority_ids=[2048, 3072], include_qwen_specials=False, device="cpu", bind=False,
            )
            # Partial direct_valid_bits bitmask: only even tokens in [0..1023] valid!
            even_ids = list(range(0, 1024, 2))
            tbl_g.set_direct_subset_valid_ids(even_ids)
            tbl_c.set_direct_subset_valid_ids(even_ids)

            toks_i64 = torch.tensor([0, 1, 2, 3, 2048, 2999], dtype=torch.int64)
            # Strided wider residual buffer [6, 256] (out_stride=256 > ple_dim=128)
            wide_c = torch.randn((6, 256), dtype=torch.float32)
            wide_g = wide_c.cuda().clone()
            _, mm_g = eng.gather_ple_direct(
                toks_i64.cuda(), hot_table=tbl_g, out=wide_g, residual_add=True, synchronize=True
            )
            _, mm_c = ref_ple_hot65k_direct_gather_f32(
                toks_i64, tbl_c, out=wide_c, residual_add=True
            )
            # Indices 1, 3 (odd direct -> invalid bit!) and 5 (cold high-ID 2999) must miss -> 0b101010 = 0x2A
            self.assertEqual(int(mm_g.item()), 0x2A)
            self.assertEqual(int(mm_g.item()), mm_c)
            torch.testing.assert_close(wide_g.cpu(), wide_c, atol=0.0, rtol=0.0)

            # Kernel 2: int64 tokens/pos + AUTO_STEP_SENTINEL + max_kv_len clamp + sticky stop
            st_g = eng.create_burst_state(burst_k=8, tok_dtype="int64", pos_dtype="int64", device="cuda", bind=False)
            st_c = eng.create_burst_state(burst_k=8, tok_dtype="int64", pos_dtype="int64", device="cpu", bind=False)
            st_g.reset_sequence(start_pos=61, start_kv_len=61, initial_tok=10, stop_token_ids=[999])
            st_c.reset_sequence(start_pos=61, start_kv_len=61, initial_tok=10, stop_token_ids=[999])
            for tok in (10, 20, 30, 40, 999, 50, 60, 70):
                st_g.next_tok_dev.fill_(tok)
                st_c.next_tok_dev.fill_(tok)
                eng.step_burst_state(st_g, step_idx=AUTO_STEP_SENTINEL, max_kv_len=64, reset_before_step0=False)
                eng.step_burst_state(
                    st_c, step_idx=AUTO_STEP_SENTINEL, max_kv_len=64, reset_before_step0=False, backend="cpu"
                )
            res_g = eng.flush_burst_state(st_g)
            res_c = eng.flush_burst_state(st_c)
            self.assertEqual(res_g.tokens, res_c.tokens)
            self.assertEqual(res_g.tokens, (10, 20, 30, 40, 999))
            self.assertTrue(res_g.stopped)
            self.assertEqual(res_g.stop_token_id, 999)
            # Clamped safely: start=61 + 4 non-stop steps -> pos clamped to 63 (max_kv_len-1), kv_len clamped to 64!
            self.assertEqual(int(st_g.pos_dev.item()), 63)
            self.assertEqual(int(st_g.kv_len_dev.item()), 64)
            self.assertEqual(int(st_g.pos_dev.item()), int(st_c.pos_dev.item()))
            self.assertEqual(int(st_g.kv_len_dev.item()), int(st_c.kv_len_dev.item()))

        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        self.assertLess(peak_mib, 512.0)


if __name__ == "__main__":
    unittest.main()
