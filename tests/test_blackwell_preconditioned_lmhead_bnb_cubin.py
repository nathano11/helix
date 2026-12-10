"""Wave 44A Tests: Exact Diagonal-Preconditioned + Holder-Bound Hierarchical `lm_head` `.cubin`.

Covers both CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) and live RTX 5090
(`sm_120a`, strictly `< 512 MiB` peak CUDA VRAM even at full Qwen4 `248,320 x 2048` scale!):
  1. Strict LF (`CR=0`), trailing newline, zero unregistered env tokens, and strictly lazy
     `"torch"`, `"triton"`, `"transformers"` imports in a fresh subprocess.
  2. Dual-Blackwell silicon auto-detection (`(12, 1) -> sm_121a` vs `(12, 0) -> sm_120a`),
     separate `rtx5090_sm120a` & `dgx_spark_sm121a` profiles, and roofline bandwidth model.
  3. Real `ptxas -v` compilation of BOTH kernels (`hlx_precond_lmhead_bounds_f32` and
     `hlx_precond_lmhead_refine_fp8_f32`) on BOTH `sm_120a` (PTX 8.7) and `sm_121a` (PTX 8.8)
     into verified ELF64 `EM_CUDA` `.cubin` binaries with strictly `0 B` local-memory spill,
     native `cvt.rn.f16x2.e4m3x2`, SHA-256 cache roundtrip, and tamper rejection.
  4. Mathematical exactness proofs: bit-exact `W_tilde @ h_tilde == W @ h` preconditioning,
     0 upper-bound violations across normal/sparse/adversarial/unseen-outlier/zero queries,
     strict Holder `L1/Linf` & per-coordinate box tightening, online RMS tracking, all 4
     dtypes (`FP8-E4M3fn`, `FP32`, `BF16`, `FP16`), odd `D = 131`, `k > 32`, and exact ties.
  5. Runtime drop-in attachment (`attach_to_qwen4_runtime`) and structured `telemetry()`.
  6. Live RTX 5090 empirical proof on `||h|| = 65` `50x+`-outlier Qwen4 distribution
     (`V = 248,320, D = 2048`, strictly `< 512 MiB` VRAM): unpreconditioned `< 5%` prune ->
     preconditioned + `r_g=16` + `r_c=4` + Holder `>= 85%-95%+` prune with `0/64` exact
     argmax & top-k mismatches, `CUDAGraph` replay invariance, and real latency speedup!
"""
from __future__ import annotations

import gc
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

from qwen_learning.blackwell_preconditioned_lmhead_bnb_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_VOCAB_SIZE,
    ELFCLASS64,
    EM_CUDA,
    PRECOND_LMHEAD_CUBIN_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    BlackwellCubinAssembler,
    BlackwellPreconditionedLMHeadEngine,
    InvalidCubinError,
    OnlineActivationRMSTracker,
    PreconditionedExactLMHead,
    PreconditionedLMHeadEngine,
    attach_to_qwen4_runtime,
    build_preconditioned_vocab_index,
    compute_diagonal_preconditioner,
    detect_blackwell_arch,
    discover_ptxas,
    emit_preconditioned_lmhead_ptx,
    estimate_preconditioned_lmhead_bandwidth,
    generate_qwen4_outlier_benchmark_distribution,
    is_cuda_visible_env_enabled,
    maybe_auto_build_from_online_rms,
    quantize_weight_fp8_e4m3,
    ref_precond_lmhead_bounds_f32,
    select_hardware_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_preconditioned_lmhead_bnb_cubin.py"
TEST_FILE = Path(__file__).resolve()


def _cuda_live_available() -> bool:
    return bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


def _indep_dense_topk_fp64(
    w_eff: np.ndarray,
    h: np.ndarray,
    k: int,
    bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent FP64 full-vocab dense GEMV + strict lowest-ID tie-broken Top-K."""
    logits = (h.astype(np.float64) @ w_eff.astype(np.float64).T).astype(np.float32)
    if bias is not None:
        logits = (logits + bias.astype(np.float32)[None, :]).astype(np.float32)
    m, v = logits.shape
    k_eff = min(int(k), v)
    out_v = np.empty((m, k_eff), dtype=np.float32)
    out_i = np.empty((m, k_eff), dtype=np.int32)
    ids_all = np.arange(v, dtype=np.int64)
    for mi in range(m):
        order = np.lexsort((ids_all, -logits[mi].astype(np.float64)))
        top = order[:k_eff]
        out_v[mi] = logits[mi, top]
        out_i[mi] = top.astype(np.int32)
    return out_v, out_i


def _decode_fp8_independent_f64(w_u8: np.ndarray, row_scales: np.ndarray | None) -> np.ndarray:
    """Independent FP64 OCP FP8-E4M3fn decoder for ground-truth reference tests."""
    lut = np.empty((256,), dtype=np.float64)
    for b in range(256):
        sign = -1.0 if ((b >> 7) & 1) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    w64 = lut[w_u8]
    if row_scales is not None:
        sc = np.asarray(row_scales, dtype=np.float64).reshape(-1)
        if sc.size == 1:
            w64 = w64 * sc[0]
        else:
            w64 = w64 * sc[:, None]
    return w64


# =============================================================================
# 1. Hygiene, Strict LF, Zero Unregistered Env Tokens & Strictly Lazy Imports
# =============================================================================
class HygieneAndLazyImportTests(unittest.TestCase):
    def test_strict_lf_and_trailing_newline_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing newline in {path}")

    def test_zero_unregistered_helix_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unregistered HELIX_* tokens found: {tokens}")

    def test_strictly_lazy_torch_triton_transformers_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_preconditioned_lmhead_bnb_cubin as m; "
            "assert m.detect_blackwell_arch(device_capability=(12, 1)) == 'sm_121a'; "
            "assert m.detect_blackwell_arch(device_capability=(12, 0)) == 'sm_120a'; "
            "p = m.discover_ptxas(); "
            "ptx1 = m.emit_preconditioned_lmhead_ptx('hlx_precond_lmhead_bounds_f32', arch='sm_120a'); "
            "ptx2 = m.emit_preconditioned_lmhead_ptx('hlx_precond_lmhead_refine_fp8_f32', arch='sm_121a'); "
            "assert '.version 8.7' in ptx1 and '.version 8.8' in ptx2; "
            "assert 'cvt.rn.f16x2.e4m3x2' in ptx1 and 'cvt.rn.f16x2.e4m3x2' in ptx2; "
            "est = m.estimate_preconditioned_lmhead_bandwidth(prune_ratio=0.92, profile=m.PROFILE_RTX5090); "
            "assert est['bandwidth_reduction_x'] >= 7.0; "
            "eng = m.BlackwellPreconditionedLMHeadEngine(); "
            "res = eng.verify_dual_blackwell_zero_spill(use_cache=False) if p is not None else {}; "
            "assert all(a.stats.zero_spill for km in res.values() for a in km.values()); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "assert 'transformers' not in sys.modules, 'transformers eagerly imported!'; "
            "print('LAZY_PRECOND_LMHEAD_OK', p is not None, len(res))"
        )
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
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
        self.assertIn("LAZY_PRECOND_LMHEAD_OK", proc.stdout)


# =============================================================================
# 2. Dual-Blackwell Silicon Auto-Detection & Hardware Profiles
# =============================================================================
class SiliconAutoDetectAndProfileTests(unittest.TestCase):
    def test_auto_detect_sm121a_vs_sm120a_explicit_and_mocked_capability(self) -> None:
        self.assertIs(PreconditionedLMHeadEngine, BlackwellPreconditionedLMHeadEngine)
        self.assertEqual(detect_blackwell_arch(device_capability=(12, 1)), ARCH_DGX_SPARK)
        self.assertEqual(detect_blackwell_arch(device_capability=(12, 0)), ARCH_RTX5090)
        self.assertEqual(select_hardware_profile(device_capability=(12, 1)), PROFILE_DGX_SPARK)
        self.assertEqual(select_hardware_profile(device_capability=(12, 0)), PROFILE_RTX5090)

        with mock.patch(
            "qwen_learning.blackwell_preconditioned_lmhead_bnb_cubin.is_cuda_visible_env_enabled",
            return_value=True,
        ), mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(12, 1)
        ):
            for dev in (None, 0, "cuda", "cuda:0", torch.device("cuda"), torch.device("cuda:0")):
                self.assertEqual(detect_blackwell_arch(device=dev), ARCH_DGX_SPARK, f"device={dev!r}")
                self.assertEqual(select_hardware_profile(device=dev), PROFILE_DGX_SPARK, f"device={dev!r}")
                self.assertEqual(select_hardware_profile("auto", device=dev), PROFILE_DGX_SPARK, f"device={dev!r}")

            eng = PreconditionedLMHeadEngine()
            # Error-209 prevention: requesting incompatible sm_120a on live (12, 1) GB10 maps to sm_121a!
            self.assertEqual(eng._resolve_live_device_arch(requested_arch=ARCH_RTX5090, device_ordinal=0), ARCH_DGX_SPARK)
            self.assertEqual(eng._resolve_live_device_arch(requested_arch="auto", device_ordinal=0), ARCH_DGX_SPARK)

            w_tiny = np.random.default_rng(7).standard_normal((32, 16)).astype(np.float32)
            idx_tiny = build_preconditioned_vocab_index(w_tiny, num_clusters=4, global_rank=2, cluster_rank=1)
            idx_tiny.device = "cuda"
            head_gb10 = PreconditionedExactLMHead(idx_tiny, engine=eng)
            self.assertEqual(head_gb10.profile, PROFILE_DGX_SPARK)
            if discover_ptxas(arch=ARCH_DGX_SPARK) is not None:
                warm = head_gb10.warmup(verify_dual_arch=False)
                self.assertEqual(warm["arch"], ARCH_DGX_SPARK)
                self.assertIn(ARCH_DGX_SPARK, warm["kernels"])
                self.assertNotIn(ARCH_RTX5090, warm["kernels"])

            rt_auto = types.SimpleNamespace(
                device="cuda",
                _hardware_profile={"arch": "auto"},
                model=types.SimpleNamespace(lm_head=torch.nn.Linear(16, 32, bias=False)),
            )
            att = attach_to_qwen4_runtime(rt_auto, num_clusters=4, global_rank=2, cluster_rank=1)
            self.assertEqual(att["profile"], PROFILE_DGX_SPARK.name)
            self.assertEqual(rt_auto._preconditioned_lmhead.profile.arch, ARCH_DGX_SPARK)

        with mock.patch(
            "qwen_learning.blackwell_preconditioned_lmhead_bnb_cubin.is_cuda_visible_env_enabled",
            return_value=True,
        ), mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(12, 0)
        ):
            for dev in (None, 0, "cuda", "cuda:0", torch.device("cuda"), torch.device("cuda:0")):
                self.assertEqual(detect_blackwell_arch(device=dev), ARCH_RTX5090, f"device={dev!r}")
                self.assertEqual(select_hardware_profile(device=dev), PROFILE_RTX5090, f"device={dev!r}")
                self.assertEqual(select_hardware_profile("auto", device=dev), PROFILE_RTX5090, f"device={dev!r}")
            eng5090 = PreconditionedLMHeadEngine()
            self.assertEqual(eng5090._resolve_live_device_arch(requested_arch=ARCH_DGX_SPARK, device_ordinal=0), ARCH_RTX5090)

    def test_dual_profiles_and_roofline_bandwidth_model(self) -> None:
        self.assertEqual(PROFILE_RTX5090.name, "rtx5090_sm120a")
        self.assertEqual(PROFILE_RTX5090.arch, "sm_120a")
        self.assertEqual(PROFILE_RTX5090.ptx_version, "8.7")
        self.assertLessEqual(PROFILE_RTX5090.target_bounds_us, 15.0)
        self.assertEqual(PROFILE_DGX_SPARK.name, "dgx_spark_sm121a")
        self.assertEqual(PROFILE_DGX_SPARK.arch, "sm_121a")
        self.assertEqual(PROFILE_DGX_SPARK.ptx_version, "8.8")
        self.assertGreater(PROFILE_DGX_SPARK.target_bounds_us, PROFILE_RTX5090.target_bounds_us)
        self.assertGreater(PROFILE_RTX5090.memory_bandwidth_gbps, PROFILE_DGX_SPARK.memory_bandwidth_gbps)

        est_5090 = estimate_preconditioned_lmhead_bandwidth(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            weight_bytes_per_elem=1,
            prune_ratio=0.92,
            num_clusters=1024,
            global_rank=16,
            cluster_rank=4,
            profile=PROFILE_RTX5090,
        )
        self.assertGreaterEqual(est_5090["bandwidth_reduction_x"], 9.0)
        self.assertTrue(est_5090["within_bounds_budget"])

        est_spark = estimate_preconditioned_lmhead_bandwidth(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            weight_bytes_per_elem=1,
            prune_ratio=0.92,
            num_clusters=2048,
            global_rank=16,
            cluster_rank=4,
            profile=PROFILE_DGX_SPARK,
        )
        self.assertGreaterEqual(est_spark["bandwidth_reduction_x"], 6.0)
        self.assertLess(est_spark["total_est_ms"], est_spark["dense_est_ms"])


# =============================================================================
# 3. Real `ptxas -v` Dual-Blackwell (`sm_120a` + `sm_121a`) Zero-Spill Assembly
# =============================================================================
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_both_kernels_assemble_zero_spill_on_sm120a_and_sm121a(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_precond_lmhead_test_") as td:
            asm = BlackwellCubinAssembler(cache_dir=td)
            eng = BlackwellPreconditionedLMHeadEngine(assembler=asm)
            res = eng.verify_dual_blackwell_zero_spill(use_cache=False)
            for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                self.assertIn(arch, res)
                for kname in PRECOND_LMHEAD_CUBIN_KERNELS:
                    art = res[arch][kname]
                    self.assertEqual(art.kernel_name, kname)
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.ptx_version, exp_ver)
                    self.assertEqual(art.elf_class, ELFCLASS64)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertGreater(art.cubin_size_bytes, 1024)
                    self.assertTrue(validate_cubin_elf(art.cubin_bytes)["valid"])
                    self.assertGreater(art.stats.registers, 0)
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    self.assertTrue(art.stats.zero_spill)

    def test_sha256_cache_roundtrip_and_tamper_rejection(self) -> None:
        ptxas = discover_ptxas(arch=ARCH_RTX5090)
        if ptxas is None:
            self.skipTest("ptxas not available on this host")
        with tempfile.TemporaryDirectory(prefix="hlx_precond_cache_") as td:
            eng1 = BlackwellPreconditionedLMHeadEngine(cache_dir=td)
            cold = eng1.compile_kernel("hlx_precond_lmhead_bounds_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertFalse(cold.cache_hit)
            self.assertIsNotNone(cold.disk_cache_path)

            eng2 = BlackwellPreconditionedLMHeadEngine(cache_dir=td)
            hit = eng2.compile_kernel("hlx_precond_lmhead_bounds_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertTrue(hit.cache_hit)
            self.assertEqual(hit.cubin_sha256, cold.cubin_sha256)

            # Corrupt 1 byte on disk -> fail-closed InvalidCubinError
            cubin_path = Path(cold.disk_cache_path)
            corrupted = bytearray(cubin_path.read_bytes())
            corrupted[-1] ^= 0x5A
            cubin_path.write_bytes(bytes(corrupted))
            eng3 = BlackwellPreconditionedLMHeadEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel("hlx_precond_lmhead_bounds_f32", arch=ARCH_RTX5090, use_cache=True)


# =============================================================================
# 4. Mathematical Exactness, Preconditioning Lift, Holder & Box Envelope (CPU)
# =============================================================================
class MathematicalExactnessAndPreconditioningTests(unittest.TestCase):
    def test_diagonal_preconditioning_bit_exact_identity(self) -> None:
        rng = np.random.default_rng(7)
        d = 256
        w = rng.standard_normal((128, d)).astype(np.float32)
        ch_rms = np.ones((d,), dtype=np.float32) * 0.3
        ch_rms[:12] = np.linspace(20.0, 12.0, 12).astype(np.float32)
        h_cal = rng.standard_normal((64, d)).astype(np.float32) * ch_rms[None, :]
        h_test = rng.standard_normal((32, d)).astype(np.float32) * ch_rms[None, :]

        for mode in ("rms", "balanced", "none"):
            w_col = np.sqrt(np.mean(w.astype(np.float64) ** 2, axis=0)).astype(np.float32)
            s_eff64, _, inv_s32 = compute_diagonal_preconditioner(
                d, calibration_hidden=h_cal, weight_col_rms=w_col, mode=mode
            )
            w_tilde64 = w.astype(np.float64) * s_eff64[None, :]
            h_tilde64 = h_test.astype(np.float64) * inv_s32.astype(np.float64)[None, :]
            exact_orig = h_test.astype(np.float64) @ w.astype(np.float64).T
            exact_pre = h_tilde64 @ w_tilde64.T
            self.assertLessEqual(float(np.max(np.abs(exact_orig - exact_pre))), 1.0e-11)

    def test_online_activation_rms_tracker_convergence_and_drift(self) -> None:
        rng = np.random.default_rng(13)
        d = 64
        true_rms = np.ones((d,), dtype=np.float32) * 0.4
        true_rms[:4] = 20.0
        tracker = OnlineActivationRMSTracker(d)
        self.assertEqual(tracker.sample_count, 0)
        for _ in range(16):
            batch = rng.standard_normal((16, d)).astype(np.float32) * true_rms[None, :]
            tracker.update(batch)
        self.assertEqual(tracker.sample_count, 256)
        est = tracker.channel_rms()
        self.assertGreater(float(est[:4].mean()) / float(est[4:].mean()), 35.0)
        self.assertGreater(tracker.drift_ratio(np.ones((d,), dtype=np.float32)), 15.0)
        self.assertLess(tracker.drift_ratio(est), 1.01)

    def test_zero_upper_bound_violations_and_holder_box_tightening(self) -> None:
        dist = generate_qwen4_outlier_benchmark_distribution(
            vocab_size=2048,
            hidden_size=128,
            num_true_clusters=32,
            num_queries=32,
            num_calibration=64,
            target_h_norm=65.0,
            outlier_ratio=55.0,
            global_rank_true=16,
            cluster_rank_true=4,
            quantize_fp8=True,
            seed=101,
        )
        rng = np.random.default_rng(102)
        bias = rng.standard_normal((2048,)).astype(np.float32) * 0.5
        idx = build_preconditioned_vocab_index(
            dist["weight"],
            row_scales=dist["row_scales"],
            bias=bias,
            calibration_hidden=dist["h_cal"],
            precond_mode="rms",
            num_clusters=32,
            global_rank=16,
            cluster_rank=4,
            store_coord_box=True,
            kmeans_iters=8,
            seed=101,
        )

        # Build adversarial stress queries: normal + unseen single-channel spike + bounded + huge + tiny + zero!
        h_adv_list = [dist["h_eval"]]
        h_spike = dist["h_eval"][:4].copy()
        h_spike[:, -1] += 250.0  # Massive unseen outlier channel NOT present in calibration!
        h_adv_list.append(h_spike)
        h_adv_list.append(np.sign(rng.standard_normal((4, 128))).astype(np.float32) * 0.5)  # Small Linf
        h_adv_list.append(dist["h_eval"][:4] * 15.0)  # Huge norm (~975)
        h_adv_list.append(dist["h_eval"][:4] * 1.0e-4)  # Tiny norm
        h_adv_list.append(-dist["h_eval"][:4])  # Negated
        h_adv_list.append(np.zeros((2, 128), dtype=np.float32))  # Exact zero
        h_all = np.vstack(h_adv_list).astype(np.float32)

        # Verify ZERO bound violations against exact FP64 Stage-2 logits for BOTH use_coord_box=False & True!
        w_eff64 = _decode_fp8_independent_f64(dist["weight"], dist["row_scales"])
        logits_all = (h_all.astype(np.float64) @ w_eff64.T).astype(np.float32) + bias[None, :]
        offsets = idx.cluster_offsets
        tids = idx.sorted_token_ids

        for use_box in (False, True):
            _, ub, _ = ref_precond_lmhead_bounds_f32(h_all, idx, use_coord_box=use_box)
            for ci in range(idx.num_clusters):
                c_toks = tids[int(offsets[ci]) : int(offsets[ci + 1])]
                c_max = np.max(logits_all[:, c_toks], axis=1)
                worst_viol = float(np.max(c_max - ub[:, ci]))
                self.assertLessEqual(
                    worst_viol,
                    1.0e-5,
                    f"Upper bound violation in cluster {ci} (use_box={use_box}): {worst_viol:.3e}",
                )

        # Verify decode_box_bounds_f32 returns valid min <= max arrays
        bmin, bmax = idx.decode_box_bounds_f32()
        self.assertEqual(bmin.shape, (idx.num_clusters, 128))
        self.assertTrue(bool(np.all(bmin <= bmax)))

        # Verify Holder L1/Linf strictly beats L2 on sparse residual + bounded Linf query
        w_sparse = np.zeros((256, 128), dtype=np.float32)
        w_sparse[:, :2] = rng.standard_normal((256, 2)).astype(np.float32) * 0.2
        w_sparse[:, 2] = (np.arange(256) // 16).astype(np.float32)
        idx_sp = build_preconditioned_vocab_index(
            w_sparse,
            num_clusters=16,
            global_rank=0,
            cluster_rank=0,
            store_coord_box=True,
            kmeans_iters=6,
            seed=7,
        )
        h_unif = np.ones((1, 128), dtype=np.float32)  # ||h||_2 = sqrt(128)=11.31, ||h||_inf = 1.0!
        # Since residuals live in <= 3 dims, R_1_perp <= sqrt(3)*R_2_perp so R_1*1.0 << R_2*11.31!
        self.assertLess(float(np.mean(idx_sp.r1_perp) * 1.0), float(np.mean(idx_sp.r2_perp) * math.sqrt(128.0)))

        # Verify 100% exact top-k across all adversarial queries (k=1, 8, 32, 48)
        head = PreconditionedExactLMHead(idx, use_coord_box=True)
        report = head.verify_exactness(h_all, k_values=(1, 8, 32, 48), tol=1.0e-4)
        self.assertTrue(report["exact_argmax_verified"])
        self.assertEqual(report["argmax_mismatches"], 0)
        self.assertEqual(report["topk_set_mismatches"], 0)

    def test_cpu_empirical_outlier_65_prune_lift_and_exactness(self) -> None:
        dist = generate_qwen4_outlier_benchmark_distribution(
            vocab_size=4096,
            hidden_size=256,
            num_true_clusters=64,
            num_queries=64,
            num_calibration=96,
            target_h_norm=65.0,
            outlier_ratio=55.0,
            global_rank_true=16,
            cluster_rank_true=4,
            quantize_fp8=True,
            seed=44,
        )
        self.assertGreaterEqual(dist["actual_channel_rms_ratio"], 50.0)
        self.assertAlmostEqual(dist["actual_mean_h_norm"], 65.0, delta=1.5)

        w_eff64 = _decode_fp8_independent_f64(dist["weight"], dist["row_scales"])
        ref_v, ref_i = _indep_dense_topk_fp64(w_eff64, dist["h_eval"], k=32)

        # 1. Unpreconditioned isotropic BnB -> collapses (< 5% prune!)
        idx_un = build_preconditioned_vocab_index(
            dist["weight"],
            row_scales=dist["row_scales"],
            precond_mode="none",
            num_clusters=64,
            global_rank=0,
            cluster_rank=0,
            store_coord_box=False,
            kmeans_iters=8,
            seed=44,
        )
        head_un = PreconditionedExactLMHead(idx_un, use_coord_box=False)
        _, _, st_un = head_un.forward_topk(dist["h_eval"], k=1, return_stats=True)
        self.assertLess(st_un["prune_ratio"], 0.05)

        # 2. Preconditioned + r_g=16 + r_c=4 + Holder BnB -> >= 85%-95%+ prune & 0/64 mismatches!
        idx_pr = build_preconditioned_vocab_index(
            dist["weight"],
            row_scales=dist["row_scales"],
            calibration_hidden=dist["h_cal"],
            precond_mode="rms",
            num_clusters=64,
            global_rank=16,
            cluster_rank=4,
            store_coord_box=True,
            kmeans_iters=8,
            seed=44,
        )
        head_pr = PreconditionedExactLMHead(idx_pr, use_coord_box=False)
        for kv, min_pr in ((1, 0.90), (8, 0.90), (16, 0.85), (32, 0.65)):
            gv, gi, st_pr = head_pr.forward_topk(dist["h_eval"], k=kv, return_stats=True)
            self.assertGreaterEqual(st_pr["prune_ratio"], min_pr)
            self.assertEqual(int(np.sum(gi[:, 0] != ref_i[:, 0])), 0)
            for q in range(64):
                self.assertEqual(set(gi[q].tolist()), set(ref_i[q, :kv].tolist()))
            self.assertLessEqual(float(np.max(np.abs(gv - ref_v[:, :kv]))), 1.0e-4)

    def test_all_weight_dtypes_odd_dim_ties_and_fp16_centroid_overflow_guard(self) -> None:
        rng = np.random.default_rng(303)
        v, d = 512, 131  # Odd non-multiple-of-4 hidden dim!
        w_f32 = rng.standard_normal((v, d)).astype(np.float32) * 0.25
        # Inject exact duplicate rows to stress lowest-ID tie breaking
        w_f32[17] = w_f32[5].copy()
        w_f32[201] = w_f32[5].copy()
        h_q = np.vstack([
            rng.standard_normal((6, d)).astype(np.float32),
            np.zeros((1, d), dtype=np.float32),  # Exact tie across ALL rows!
        ])
        ch_rms = np.linspace(0.2, 10.0, d).astype(np.float32)

        # FP32, BF16, FP16, FP8 (per-row & per-tensor)
        w_fp8_row, sc_row = quantize_weight_fp8_e4m3(torch.from_numpy(w_f32), per_row=True)
        w_fp8_ten, sc_ten = quantize_weight_fp8_e4m3(torch.from_numpy(w_f32), per_row=False)
        cases = [
            ("fp32", torch.from_numpy(w_f32), None),
            ("bf16", torch.from_numpy(w_f32).to(torch.bfloat16), None),
            ("fp16", torch.from_numpy(w_f32).to(torch.float16), None),
            ("fp8_row", w_fp8_row, sc_row),
            ("fp8_tensor", w_fp8_ten, sc_ten),
        ]
        for label, w_in, sc_in in cases:
            with self.subTest(dtype=label):
                head = PreconditionedExactLMHead.from_weight(
                    w_in,
                    row_scales=sc_in,
                    channel_rms=ch_rms,
                    num_clusters=16,
                    global_rank=8,
                    cluster_rank=2,
                    store_coord_box=True,
                    use_coord_box=True,
                    kmeans_iters=4,
                    seed=303,
                )
                rep = head.verify_exactness(torch.from_numpy(h_q), k_values=(1, 8, 40), tol=1.0e-4)
                self.assertTrue(rep["exact_argmax_verified"], f"Failed parity for {label}: {rep}")
                # Check zero-vector returns strictly lowest token IDs 0..7!
                _, ids_zero = head.forward_topk(torch.zeros((1, d), dtype=torch.float32), k=8)
                self.assertEqual(ids_zero[0].tolist(), list(range(8)))

        # Verify automatic FP16 centroid overflow fallback (> 60000 -> FP32 centroids!)
        huge_rms = np.full((32,), 5000.0, dtype=np.float32)
        w_big = np.full((64, 32), 20.0, dtype=np.float32)
        idx_big = build_preconditioned_vocab_index(
            w_big, channel_rms=huge_rms, num_clusters=4, global_rank=2, cluster_rank=1, fp16_centroids=True
        )
        self.assertFalse(idx_big.centroids_fp16)


# =============================================================================
# 5. Drop-In Runtime Attachment (`attach_to_qwen4_runtime`) & Telemetry
# =============================================================================
class RuntimeAttachmentAndTelemetryTests(unittest.TestCase):
    def test_attach_to_qwen4_runtime_and_telemetry(self) -> None:
        torch.manual_seed(44)
        lin = torch.nn.Linear(64, 256, bias=True)
        h_cal = torch.randn(32, 64)
        h_cal[:, :4] *= 25.0

        runtime = types.SimpleNamespace(
            model=types.SimpleNamespace(lm_head=lin),
            device=torch.device("cpu"),
            _hardware_profile={"arch": "sm_120a"},
            _hierarchical_lmhead=None,
            _hierarchical_lmhead_status="pending",
        )
        info = attach_to_qwen4_runtime(
            runtime,
            calibration_hidden=h_cal,
            num_clusters=16,
            global_rank=8,
            cluster_rank=2,
            quantize_fp8=True,
            replace_hierarchical_lmhead=True,
            auto_warmup=False,
        )
        self.assertTrue(info["attached"])
        self.assertTrue(info["replaced_hierarchical_lmhead"])
        self.assertEqual(runtime._hierarchical_lmhead_status, "ready")
        self.assertIs(runtime._preconditioned_lmhead, runtime._hierarchical_lmhead)

        vals, ids = runtime.preconditioned_lmhead_topk(h_cal[:4], k=4)
        self.assertEqual(tuple(vals.shape), (4, 4))
        self.assertEqual(tuple(ids.shape), (4, 4))
        top1 = runtime.preconditioned_lmhead_argmax(h_cal[0])
        self.assertEqual(int(top1.item()), int(ids[0, 0].item()))

        tel = runtime.preconditioned_lmhead_telemetry()
        self.assertEqual(tel["vocab_size"], 256)
        self.assertEqual(tel["hidden_size"], 64)
        self.assertEqual(tel["global_rank"], 8)
        self.assertEqual(tel["cluster_rank"], 2)
        self.assertGreater(tel["channel_rms_ratio"], 10.0)
        self.assertGreaterEqual(tel["total_queries"], 5)
        self.assertGreaterEqual(tel["online_rms_samples"], 5)

        runtime._preconditioned_lmhead.detach_from_qwen4_runtime(runtime)
        self.assertIsNone(runtime._preconditioned_lmhead)
        self.assertIsNone(runtime._hierarchical_lmhead)

    def test_maybe_auto_build_from_online_rms_idempotent_vram_guard_and_rebuild(self) -> None:
        """Verify VRAM-guarded, idempotent `maybe_auto_build_from_online_rms` on 193x-outlier states!"""
        dist = generate_qwen4_outlier_benchmark_distribution(
            vocab_size=1024,
            hidden_size=128,
            num_true_clusters=32,
            num_queries=16,
            num_calibration=24,
            target_h_norm=65.0,
            outlier_ratio=195.0,
            global_rank_true=8,
            cluster_rank_true=2,
            quantize_fp8=False,
            seed=44,
        )
        lin = torch.nn.Linear(128, 1024, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(dist["weight"]))
        tracker = OnlineActivationRMSTracker(128)
        eng = PreconditionedLMHeadEngine()
        flushed = {"count": 0}
        rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": "auto"},
            _precond_lmhead_engine=eng,
            _precond_lmhead_rms_tracker=tracker,
            _precond_lmhead_head=None,
            _precond_lmhead_attach_info={"index_built": False},
            _hierarchical_lmhead=None,
            _hierarchical_lmhead_status="standby",
            _flush_wave44a_rms_tracker=lambda: flushed.__setitem__("count", flushed["count"] + 1),
            model=types.SimpleNamespace(lm_head=lin),
        )

        # 1. Waiting when sample_count < min_samples
        tracker.update(dist["h_cal"][:8])
        r_wait = eng.maybe_auto_build_from_online_rms(runtime=rt, min_samples=16, num_clusters=32, auto_warmup=False)
        self.assertEqual(r_wait["status"], "waiting_for_samples")
        self.assertFalse(r_wait["built"])
        self.assertEqual(r_wait["rms_samples_observed"], 8)
        self.assertGreaterEqual(flushed["count"], 1)

        # 2. VRAM guard skips cleanly when CUDA free memory is too tight
        with mock.patch(
            "qwen_learning.blackwell_preconditioned_lmhead_bnb_cubin.is_cuda_visible_env_enabled",
            return_value=True,
        ), mock.patch.object(torch.cuda, "is_available", return_value=True), mock.patch.object(
            torch.cuda, "mem_get_info", return_value=(128 * 1024 * 1024, 32 * 1024**3)
        ), mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(12, 1)
        ):
            tracker.update(dist["h_cal"][8:22])  # 22 total samples, ~193x outlier ratio!
            self.assertGreater(tracker.channel_rms_ratio, 100.0)
            r_vram = eng.maybe_auto_build_from_online_rms(
                runtime=rt,
                min_samples=16,
                num_clusters=32,
                target_device="cuda",
                min_free_vram_mib=640.0,
                auto_warmup=False,
            )
            self.assertEqual(r_vram["status"], "skipped_vram_guard")
            self.assertFalse(r_vram["built"])
            self.assertIsNone(rt._precond_lmhead_head)

        # 3. Auto-build triggers once samples >= 16 on CPU, attaches cleanly, and achieves >= 90% exact prune!
        r_built = maybe_auto_build_from_online_rms(
            runtime=rt,
            min_samples=16,
            num_clusters=32,
            global_rank=8,
            cluster_rank=2,
            kmeans_iters=8,
            auto_warmup=False,
        )
        self.assertEqual(r_built["status"], "built")
        self.assertTrue(r_built["built"])
        self.assertTrue(r_built["attached"])
        self.assertEqual(r_built["rms_samples_observed"], 22)
        self.assertGreater(r_built["channel_rms_ratio"], 100.0)
        head = r_built["head"]
        self.assertIs(rt._precond_lmhead_head, head)
        self.assertTrue(rt._precond_lmhead_attach_info["index_built"])
        self.assertEqual(rt._hierarchical_lmhead_status, "ready")

        rep = head.verify_exactness(dist["h_eval"], k_values=(1, 8), tol=1.0e-4)
        self.assertTrue(rep["exact_argmax_verified"])
        self.assertEqual(rep["argmax_mismatches"], 0)
        self.assertEqual(rep["topk_set_mismatches"], 0)
        self.assertGreaterEqual(rep["per_k"][1]["prune_ratio"], 0.90)

        # 4. Idempotent second call returns immediately without rebuilding!
        r_again = eng.maybe_auto_build_from_online_rms(runtime=rt, min_samples=16, num_clusters=32, auto_warmup=False)
        self.assertEqual(r_again["status"], "already_built")
        self.assertFalse(r_again["built"])
        self.assertTrue(r_again["already_built"])
        self.assertIs(r_again["head"], head)

        # 5. Standalone PreconditionedExactLMHead.maybe_auto_build_from_online_rms upgrades an unpreconditioned head!
        head_un = PreconditionedExactLMHead.from_weight(
            dist["weight"],
            precond_mode="none",
            num_clusters=32,
            global_rank=0,
            cluster_rank=0,
            store_coord_box=False,
            kmeans_iters=4,
            seed=44,
        )
        _, _, st_before = head_un.forward_topk(dist["h_eval"], k=1, return_stats=True)
        self.assertLess(st_before["prune_ratio"], 0.10)
        # Feeds online RMS via normal inference (16 queries observed!)
        self.assertEqual(head_un.rms_tracker.sample_count, 16)
        r_reb = head_un.maybe_auto_build_from_online_rms(
            min_samples=16,
            num_clusters=32,
            global_rank=8,
            cluster_rank=2,
            kmeans_iters=8,
            auto_warmup=False,
        )
        self.assertEqual(r_reb["status"], "rebuilt")
        self.assertTrue(r_reb["rebuilt"])
        rep_reb = head_un.verify_exactness(dist["h_eval"], k_values=(1, 8), tol=1.0e-4)
        self.assertTrue(rep_reb["exact_argmax_verified"])
        self.assertGreaterEqual(rep_reb["per_k"][1]["prune_ratio"], 0.90)
        # Idempotent repeat call on head_un returns already_built
        r_reb2 = head_un.maybe_auto_build_from_online_rms(min_samples=16, auto_warmup=False)
        self.assertEqual(r_reb2["status"], "already_built")
        self.assertFalse(r_reb2["rebuilt"])
        self.assertTrue(head_un.telemetry()["auto_built_from_online_rms"])


# =============================================================================
# 6. Live RTX 5090 CUDA Tests (`< 512 MiB` VRAM, Real `||h||=65` 248,320 Proof!)
# =============================================================================
class LiveRTX5090PreconditionedCUDATests(unittest.TestCase):
    def setUp(self) -> None:
        if not _cuda_live_available():
            self.skipTest("Live CUDA GPU disabled or unavailable")
        self.active_arch = detect_blackwell_arch(device="cuda")
        self.active_profile = select_hardware_profile(device="cuda")
        if discover_ptxas(arch=self.active_arch) is None:
            self.skipTest(f"ptxas unavailable for active arch {self.active_arch}")

    def test_live_cuda_parity_all_modes_dtypes_and_cudagraph_invariance(self) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        dist = generate_qwen4_outlier_benchmark_distribution(
            vocab_size=4096,
            hidden_size=256,
            num_true_clusters=64,
            num_queries=32,
            num_calibration=64,
            target_h_norm=65.0,
            outlier_ratio=55.0,
            global_rank_true=16,
            cluster_rank_true=4,
            quantize_fp8=True,
            seed=2026,
        )
        rng = np.random.default_rng(2026)
        bias = rng.standard_normal((4096,)).astype(np.float32) * 0.25
        idx = build_preconditioned_vocab_index(
            dist["weight"],
            row_scales=dist["row_scales"],
            bias=bias,
            calibration_hidden=dist["h_cal"],
            precond_mode="rms",
            num_clusters=64,
            global_rank=16,
            cluster_rank=4,
            store_coord_box=True,
            kmeans_iters=8,
            target_device="cuda",
            seed=2026,
        )
        h_gpu_f32 = torch.from_numpy(dist["h_eval"]).to("cuda", dtype=torch.float32)
        h_gpu_bf16 = h_gpu_f32.to(torch.bfloat16)

        for use_box in (False, True):
            head = PreconditionedExactLMHead(idx, use_coord_box=use_box)
            self.assertEqual(head.profile.arch, self.active_arch)
            warm_sub = head.warmup()
            self.assertEqual(warm_sub["arch"], self.active_arch)
            # Kernel 1 GPU vs CPU bit parity
            scr = head._ensure_scratchpad(h_gpu_f32.device)
            dots_c, ub_c, hst_c = ref_precond_lmhead_bounds_f32(dist["h_eval"][:16], idx, use_coord_box=use_box)
            head.engine.launch_precond_bounds(
                h=h_gpu_f32[:16],
                index=idx,
                out_dots=scr.out_dots,
                out_bounds=scr.out_bounds,
                out_h_stats=scr.out_h_stats,
                select_seeds=False,
                use_coord_box=use_box,
                profile=head.profile,
            )
            torch.cuda.synchronize()
            self.assertLessEqual(float(np.max(np.abs(scr.out_dots[:16].cpu().numpy() - dots_c))), 2.0e-5)
            self.assertLessEqual(float(np.max(np.abs(scr.out_bounds[:16].cpu().numpy() - ub_c))), 2.0e-5)
            self.assertLessEqual(float(np.max(np.abs(scr.out_h_stats[:16].cpu().numpy() - hst_c))), 2.0e-5)

            # Full pipeline exactness (k=1, 8, 32, 48 + BF16 h + out_i64)
            rep = head.verify_exactness(h_gpu_f32, k_values=(1, 8, 32, 48), tol=1.0e-4)
            self.assertTrue(rep["exact_argmax_verified"])
            self.assertEqual(rep["argmax_mismatches"], 0)
            self.assertEqual(rep["topk_set_mismatches"], 0)
            self.assertGreaterEqual(rep["per_k"][1]["prune_ratio"], 0.90)
            self.assertGreaterEqual(rep["per_k"][8]["prune_ratio"], 0.85)

            rep_bf16 = head.verify_exactness(h_gpu_bf16, k_values=(1, 8), tol=1.0e-4)
            self.assertTrue(rep_bf16["exact_argmax_verified"])

            _, ids_i64 = head.forward_topk(h_gpu_f32[:4], k=8, out_i64=True)
            self.assertEqual(ids_i64.dtype, torch.int64)

        # CUDAGraph 32-step replay invariance with input mutation + output poisoning (proves non-empty capture!)
        head_g = PreconditionedExactLMHead(idx, use_coord_box=False)
        head_g.warmup()
        h_static = h_gpu_f32[:1].clone()
        ref_v0, ref_i0 = head_g.forward_topk(h_static, k=8, sync_stats=False, copy_output=True)
        ref_v1, ref_i1 = head_g.forward_topk(h_gpu_f32[1:2], k=8, sync_stats=False, copy_output=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_v, g_i = head_g.forward_topk(h_static, k=8, sync_stats=False, copy_output=False)
        for step in range(32):
            use_q1 = (step % 2) == 1
            h_static.copy_(h_gpu_f32[1:2] if use_q1 else h_gpu_f32[:1])
            g_v.fill_(-999.0)
            g_i.fill_(-1)
            g.replay()
            torch.cuda.synchronize()
            exp_v = ref_v1 if use_q1 else ref_v0
            exp_i = ref_i1 if use_q1 else ref_i0
            self.assertEqual(float(torch.max(torch.abs(g_v - exp_v)).item()), 0.0)
            self.assertTrue(bool(torch.equal(g_i, exp_i)))

        # Odd hidden dim D=131 + exact zero-vector tie breaking on CUDA
        w_odd = torch.randn((512, 131), device="cuda", dtype=torch.float32) * 0.2
        w_odd_fp8, sc_odd = quantize_weight_fp8_e4m3(w_odd, per_row=True)
        head_odd = PreconditionedExactLMHead.from_weight(
            w_odd_fp8,
            row_scales=sc_odd,
            channel_rms=np.linspace(0.3, 15.0, 131, dtype=np.float32),
            num_clusters=16,
            global_rank=8,
            cluster_rank=2,
            store_coord_box=True,
            use_coord_box=True,
            kmeans_iters=4,
            target_device="cuda",
        )
        h_odd = torch.cat([torch.randn((6, 131), device="cuda"), torch.zeros((1, 131), device="cuda")], dim=0)
        rep_odd = head_odd.verify_exactness(h_odd, k_values=(1, 8), tol=1.0e-4)
        self.assertTrue(rep_odd["exact_argmax_verified"])
        _, z_ids = head_odd.forward_topk(torch.zeros((1, 131), device="cuda"), k=8)
        self.assertEqual(z_ids[0].cpu().tolist(), list(range(8)))

        # Live CUDA `maybe_auto_build_from_online_rms` (idempotent, VRAM-guarded, auto-arch!)
        eng_auto = PreconditionedLMHeadEngine()
        tr_auto = OnlineActivationRMSTracker(256)
        tr_auto.update(dist["h_cal"][:22])
        lin_fp8 = types.SimpleNamespace(
            weight=torch.from_numpy(dist["weight"]).to("cuda"),
            weight_scale=torch.from_numpy(dist["row_scales"]).to("cuda"),
            bias=None,
        )
        res_auto = eng_auto.maybe_auto_build_from_online_rms(
            lin_fp8,
            rms_tracker=tr_auto,
            min_samples=16,
            num_clusters=64,
            global_rank=16,
            cluster_rank=4,
            kmeans_iters=6,
            target_device="cuda",
            max_temp_vram_mib=512.0,
            min_free_vram_mib=128.0,
            auto_warmup=True,
        )
        self.assertEqual(res_auto["status"], "built")
        self.assertEqual(res_auto["arch"], self.active_arch)
        self.assertLess(res_auto["peak_temp_vram_mib"], 512.0)
        rep_auto = res_auto["head"].verify_exactness(h_gpu_f32[:16], k_values=(1, 8), tol=1.0e-4)
        self.assertTrue(rep_auto["exact_argmax_verified"])
        self.assertGreaterEqual(rep_auto["per_k"][1]["prune_ratio"], 0.90)
        res_auto2 = eng_auto.maybe_auto_build_from_online_rms(lin_fp8, rms_tracker=tr_auto, min_samples=16)
        self.assertEqual(res_auto2["status"], "already_built")
        del res_auto, res_auto2, lin_fp8, head_odd, head_g, idx

        peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
        self.assertLess(peak_mib, 512.0)

    def test_live_rtx5090_qwen4_248320x2048_outlier_65_empirical_proof(self) -> None:
        """Full Qwen4-scale (248,320 x 2048 FP8) live RTX 5090 proof under < 512 MiB VRAM!"""
        gc.collect()
        torch.cuda.empty_cache()

        dist = generate_qwen4_outlier_benchmark_distribution(
            vocab_size=DEFAULT_VOCAB_SIZE,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            num_true_clusters=1024,
            num_queries=64,
            num_calibration=128,
            target_h_norm=65.0,
            outlier_ratio=55.0,
            global_rank_true=16,
            cluster_rank_true=4,
            quantize_fp8=True,
            seed=2026,
        )
        self.assertGreaterEqual(dist["actual_channel_rms_ratio"], 50.0)
        self.assertAlmostEqual(dist["actual_mean_h_norm"], 65.0, delta=1.5)

        # 1. Unpreconditioned isotropic BnB baseline (built on CPU so GPU stays pristine!)
        idx_un = build_preconditioned_vocab_index(
            dist["weight"],
            row_scales=dist["row_scales"],
            precond_mode="none",
            num_clusters=1024,
            global_rank=0,
            cluster_rank=0,
            store_coord_box=False,
            kmeans_iters=4,
            use_gpu_kmeans=True,
            target_device="cpu",
            seed=2026,
        )
        _, ub_un, _ = ref_precond_lmhead_bounds_f32(dist["h_eval"], idx_un, use_coord_box=False)
        head_un_cpu = PreconditionedExactLMHead(idx_un, use_coord_box=False)
        ref_v_all, ref_i_all = head_un_cpu.dense_reference_topk(dist["h_eval"], k=32)
        unprecond_prune_ratio = float(np.mean(ub_un < ref_v_all[:, 0:1]))
        self.assertLess(unprecond_prune_ratio, 0.05, f"Expected unprecond < 5%, got {unprecond_prune_ratio:.4f}")
        del idx_un, head_un_cpu, ub_un
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Preconditioned + r_g=16 + r_c=4 + Holder BnB on live RTX 5090 (< 512 MiB peak VRAM!)
        idx_pr_cpu = build_preconditioned_vocab_index(
            dist["weight"],
            row_scales=dist["row_scales"],
            calibration_hidden=dist["h_cal"],
            precond_mode="rms",
            num_clusters=1024,
            global_rank=16,
            cluster_rank=4,
            store_coord_box=False,
            kmeans_iters=8,
            use_gpu_kmeans=True,
            target_device="cpu",
            seed=2026,
        )
        del dist["weight"], dist["row_scales"]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        idx_pr = idx_pr_cpu.to("cuda")
        del idx_pr_cpu
        gc.collect()

        head = PreconditionedExactLMHead(idx_pr, use_coord_box=False)
        self.assertEqual(head.profile.arch, self.active_arch)
        warm = head.warmup(verify_dual_arch=False)
        self.assertEqual(warm["arch"], self.active_arch)
        for kstats in warm["kernels"][head.profile.arch].values():
            self.assertTrue(kstats["zero_spill"])
            self.assertEqual(kstats["lmem_bytes"], 0)

        h_gpu = torch.from_numpy(dist["h_eval"]).to("cuda", dtype=torch.float32)

        for kv in (1, 8, 32):
            got_v, got_i, st = head.forward_topk(h_gpu, k=kv, return_stats=True, sync_stats=True)
            gv = got_v.cpu().numpy()
            gi = got_i.cpu().numpy()
            arg_mm = int(np.sum(gi[:, 0] != ref_i_all[:, 0]))
            set_mm = sum(1 for q in range(64) if set(gi[q].tolist()) != set(ref_i_all[q, :kv].tolist()))
            max_err = float(np.max(np.abs(gv - ref_v_all[:, :kv])))
            self.assertEqual(arg_mm, 0, f"Argmax mismatch at k={kv}: {arg_mm}/64")
            self.assertEqual(set_mm, 0, f"Top-{kv} set mismatch: {set_mm}/64")
            self.assertLessEqual(max_err, 1.0e-4, f"Logit error at k={kv}: {max_err:.3e}")
            self.assertGreaterEqual(st["prune_ratio"], 0.85, f"Expected >= 85% prune, got {st['prune_ratio']:.4f}")

        # Architecture-aware CUDAGraph latency & speedup verification (RTX 5090 sm_120a vs GB10 sm_121a!)
        h1 = h_gpu[0:1].contiguous()
        for _ in range(3):
            head.forward_topk(h1, k=8, sync_stats=False, copy_output=False)
        torch.cuda.synchronize()
        g_bnb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bnb):
            head.forward_topk(h1, k=8, sync_stats=False, copy_output=False)
        torch.cuda.synchronize()
        bnb_us_list: list[float] = []
        for _ in range(10):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(10):
                g_bnb.replay()
            ev_e.record()
            torch.cuda.synchronize()
            bnb_us_list.append(ev_s.elapsed_time(ev_e) * 1000.0 / 10.0)
        del g_bnb

        scr = head._ensure_scratchpad(h1.device)
        c_cnt = idx_pr.num_clusters
        all_st = idx_pr.cluster_offsets[:c_cnt].to(torch.int32).unsqueeze(0).contiguous()
        all_pf = idx_pr.cluster_offsets[: c_cnt + 1].to(torch.int32).unsqueeze(0).contiguous()
        all_mt = torch.tensor([[c_cnt, idx_pr.vocab_size]], device=h1.device, dtype=torch.int32)
        g_den = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_den):
            head.engine.launch_precond_refine(
                h=h1,
                index=idx_pr,
                active_starts=all_st,
                active_prefix=all_pf,
                active_meta=all_mt,
                out_topk_vals=scr.final_topk_vals,
                out_topk_ids=scr.final_topk_ids_i32,
                scratch_vals=scr.scratch_vals,
                scratch_ids=scr.scratch_ids,
                arrival=scr.arrival_k2_rem,
                k_eff=8,
                active_stride=c_cnt,
                num_ctas=head.profile.stage2_rem_ctas,
                profile=head.profile,
            )
        torch.cuda.synchronize()
        den_us_list: list[float] = []
        for _ in range(8):
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            for _ in range(5):
                g_den.replay()
            ev_e.record()
            torch.cuda.synchronize()
            den_us_list.append(ev_s.elapsed_time(ev_e) * 1000.0 / 5.0)
        del g_den, all_st, all_pf, all_mt

        bnb_min_us = min(bnb_us_list)
        den_min_us = min(den_us_list)
        speedup_x = den_min_us / max(bnb_min_us, 1e-3)
        if self.active_arch == ARCH_DGX_SPARK:
            # DGX Spark GB10 LPDDR5X (273 GB/s): architecture-aware latency & speedup gates!
            self.assertLess(bnb_min_us, 2500.0, f"GB10 BnB latency {bnb_min_us:.1f} us too slow")
            self.assertGreaterEqual(speedup_x, 3.0, f"GB10 speedup {speedup_x:.2f}x < 3.0x")
        else:
            # RTX 5090 GDDR7 (1792 GB/s): strict speedup gate (tolerant of live :8000 GPU contention)
            self.assertLess(bnb_min_us, 1000.0, f"RTX 5090 BnB latency {bnb_min_us:.1f} us too slow")
            self.assertGreaterEqual(speedup_x, 5.0, f"RTX 5090 speedup {speedup_x:.2f}x < 5.0x")

        # Verify strictly < 512 MiB peak allocated GPU VRAM at full 248,320 x 2048!
        peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
        self.assertLess(peak_alloc_mib, 512.0, f"Peak VRAM {peak_alloc_mib:.2f} MiB exceeded 512 MiB cap!")

        tel = head.telemetry()
        self.assertEqual(tel["arch"], self.active_arch)
        self.assertTrue(tel["zero_spill_verified"])
        self.assertGreaterEqual(tel["mean_prune_ratio"], 0.85)
        self.assertGreaterEqual(tel["bandwidth_reduction_x"], 7.0)
        self.assertGreaterEqual(tel["cubin_launches"], 12)


if __name__ == "__main__":
    unittest.main()
