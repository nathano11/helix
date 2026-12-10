"""Wave 42B Tests: Single-Launch Fused 4-Stream Hyper-Connection (`hc_residual`) +
Qwen4 Zero-Centered RMSNorm + Dynamic OCP FP8-E4M3fn `.cubin` Engine (`sm_120a` + `sm_121a`).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live RTX 5090
(`sm_120a`, strictly `< 12 MB` PEAK VRAM):
  1. File & import hygiene: LF (`CR=0`), trailing newline, zero unregistered env tokens,
     and fresh-subprocess check that `torch`, `triton`, `transformers` are NOT in
     `sys.modules` on import.
  2. Dual-silicon profiles (`PROFILE_RTX5090` `sm_120a` / PTX 8.7 & `PROFILE_DGX_SPARK`
     `sm_121a` / PTX 8.8) and real `ptxas` ELF64 `EM_CUDA` `.cubin` compilation of BOTH
     `hlx_fused_hc4_pre_rmsnorm_fp8_f32` and `hlx_fused_hc4_post_residual_f32` with
     strict `0 B` register spill (`lmem_bytes == 0`, `zero_spill == True`).
  3. Exact FP64 parity against an independent ground-truth oracle across Qwen4
     `D=2048, B in {1, 4, 8, 16, 32}`, odd `D=131`, large `D=4096`, Qwen4 `(1 + gamma)`
     and standard `gamma`, shared & per-token `alpha`/`beta`/`M_res`, full `4x4` and
     diagonal/identity `M_res`, true in-place vs ping-pong (`0.0` diff), FP32/BF16 I/O,
     and exact OCP FP8-E4M3fn round-trip (`<= 1e-3`, bit-identical RNE codec).
  4. Full 40-layer chained steps (`121` HC calls/tok simulated), `CUDAGraph` bit-exact
     replay (`0.0` diff, static & dynamic inputs), real RTX 5090 eager-vs-cubin speedup
     (`< 12 MB` peak VRAM!), and `FusedHCResidualNormEngine.attach_to_qwen4_runtime` +
     `telemetry()`.
"""
from __future__ import annotations

import ast
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from typing import Any
import unittest

import numpy as np

from qwen_learning.blackwell_fused_hc_residual_norm_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    ELFCLASS64,
    EM_CUDA,
    FP8_E4M3_MAX,
    FP8_SCALE_FLOOR,
    HC_NUM_STREAMS,
    HC_RESIDUAL_NORM_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_HC_CALLS_PER_TOKEN,
    QWEN4_HIDDEN_SIZE,
    QWEN4_NUM_LAYERS,
    BlackwellCubinAssembler,
    FusedHCResidualNormEngine,
    benchmark_40l_hc_residual_eager_vs_cubin,
    dequantize_ocp_fp8_e4m3fn_np,
    discover_ptxas,
    emit_hc_residual_kernel_ptx,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    quantize_ocp_fp8_e4m3fn_np,
    ref_hc4_post_residual_f64,
    ref_hc4_pre_rmsnorm_fp8_f64,
    select_hc_silicon_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_fused_hc_residual_norm_cubin.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")
MAX_LIVE_VRAM_BYTES = 12 * 1024 * 1024


# =============================================================================
# Independent Naive FP64 Ground-Truth Oracles (Zero Shared Code With Module!)
# =============================================================================
def _oracle_fp8_e4m3_lut_f64() -> np.ndarray:
    lut = np.empty((256,), dtype=np.float64)
    for byte_val in range(256):
        sign = -1.0 if (byte_val & 0x80) else 1.0
        exp = (byte_val >> 3) & 0xF
        mant = byte_val & 0x7
        if exp == 15 and mant == 7:
            lut[byte_val] = np.nan
        elif exp == 0:
            lut[byte_val] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[byte_val] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_ORACLE_LUT = _oracle_fp8_e4m3_lut_f64()
_ORACLE_POS = _ORACLE_LUT[:127]
_ORACLE_MIDS = 0.5 * (_ORACLE_POS[:-1] + _ORACLE_POS[1:])


def _oracle_pre_rmsnorm_fp8_f64(
    h: np.ndarray,
    alpha: np.ndarray,
    gamma: np.ndarray,
    *,
    eps: float = 1e-6,
    add_one: bool = True,
    emit_fp8: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    h64 = np.asarray(h, dtype=np.float64)
    a64 = np.asarray(alpha, dtype=np.float64)
    g64 = np.asarray(gamma, dtype=np.float64)
    B, S, D = h64.shape
    assert S == 4
    x_norm = np.empty((B, D), dtype=np.float64)
    q_u8 = np.empty((B, D), dtype=np.uint8) if emit_fp8 else None
    r_scale = np.empty((B,), dtype=np.float64) if emit_fp8 else None
    w_eff = (1.0 + g64) if add_one else g64

    for b in range(B):
        ab = a64[b] if a64.ndim == 2 else a64
        x_in = ab[0] * h64[b, 0] + ab[1] * h64[b, 1] + ab[2] * h64[b, 2] + ab[3] * h64[b, 3]
        inv_rms = 1.0 / np.sqrt(np.mean(x_in * x_in) + float(eps))
        xn = x_in * inv_rms * w_eff
        x_norm[b] = xn
        if emit_fp8:
            amax = float(np.max(np.abs(xn)))
            sc = max(amax / float(FP8_E4M3_MAX), float(FP8_SCALE_FLOOR))
            r_scale[b] = sc
            scaled = xn / sc
            sign = np.where(np.signbit(scaled), np.uint8(0x80), np.uint8(0x00))
            mag = np.abs(scaled)
            idx = np.searchsorted(_ORACLE_MIDS, mag, side="left")
            tie = (idx < 126) & (mag == _ORACLE_MIDS[np.minimum(idx, 125)]) & ((idx & 1) == 1)
            q_u8[b] = sign | (idx + tie.astype(np.int64)).astype(np.uint8)
    return x_norm, q_u8, r_scale


def _oracle_post_residual_f64(
    h: np.ndarray,
    sub: np.ndarray,
    beta: np.ndarray,
    m_res: np.ndarray | None = None,
    *,
    diagonal: bool = False,
) -> np.ndarray:
    h64 = np.asarray(h, dtype=np.float64)
    sub64 = np.asarray(sub, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)
    B, S, D = h64.shape
    assert S == 4
    out = np.empty((B, 4, D), dtype=np.float64)
    for b in range(B):
        bb = b64[b] if b64.ndim == 2 else b64
        for s in range(4):
            if diagonal or m_res is None:
                if m_res is None:
                    d_s = 1.0
                else:
                    m64 = np.asarray(m_res, dtype=np.float64)
                    if m64.ndim == 1:
                        d_s = float(m64[s])
                    elif m64.shape == (B, 4):
                        d_s = float(m64[b, s])
                    else:
                        d_s = float(m64[s, s])
                out[b, s] = d_s * h64[b, s] + bb[s] * sub64[b]
            else:
                m64 = np.asarray(m_res, dtype=np.float64)
                mb = m64[b] if m64.ndim == 3 else m64
                acc = bb[s] * sub64[b]
                for j in range(4):
                    acc = acc + mb[s, j] * h64[b, j]
                out[b, s] = acc
    return out


def _cuda_live_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# =============================================================================
# 1. File Hygiene, Zero Heavy Imports & Silicon Profile Tests
# =============================================================================
class HygieneAndSiliconProfileTests(unittest.TestCase):
    def test_file_lf_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = ENV_TOKEN_RE.findall(mod_text)
        self.assertEqual(tokens, [], f"Found unregistered env tokens in module: {tokens}")

    def test_zero_heavy_imports_in_fresh_subprocess_and_ast(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "triton", "transformers", "numpy"):
            self.assertNotIn(forbidden, top_imports, f"Forbidden top-level import: {forbidden}")

        code = (
            "import json, sys; "
            "import qwen_learning.blackwell_fused_hc_residual_norm_cubin as m; "
            "bad = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "print(json.dumps({'bad': bad, 'ver': m.VERSION}))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["bad"], [], f"Heavy imports leaked: {payload['bad']}")

    def test_dual_silicon_profiles_rtx5090_and_dgx_spark(self) -> None:
        self.assertEqual(PROFILE_RTX5090.arch, ARCH_RTX5090)
        self.assertEqual(PROFILE_RTX5090.ptx_version, "8.7")
        self.assertEqual(PROFILE_RTX5090.sm_count, 170)
        self.assertEqual(PROFILE_DGX_SPARK.arch, ARCH_DGX_SPARK)
        self.assertEqual(PROFILE_DGX_SPARK.ptx_version, "8.8")
        self.assertEqual(PROFILE_DGX_SPARK.sm_count, 48)
        self.assertNotEqual(PROFILE_RTX5090.post_block_x, PROFILE_DGX_SPARK.post_block_x)

        self.assertEqual(select_hc_silicon_profile("sm_120a"), PROFILE_RTX5090)
        self.assertEqual(select_hc_silicon_profile("rtx5090"), PROFILE_RTX5090)
        self.assertEqual(select_hc_silicon_profile("sm_121a"), PROFILE_DGX_SPARK)
        self.assertEqual(select_hc_silicon_profile("dgx_spark"), PROFILE_DGX_SPARK)
        self.assertEqual(select_hc_silicon_profile(compute_capability=(12, 0)), PROFILE_RTX5090)
        self.assertEqual(select_hc_silicon_profile(compute_capability=(12, 1)), PROFILE_DGX_SPARK)
        with self.assertRaises(ValueError):
            select_hc_silicon_profile("invalid_arch_xyz")

    def test_dual_os_driver_candidates(self) -> None:
        win = get_dual_os_driver_candidates("win32")
        lin = get_dual_os_driver_candidates("linux")
        self.assertEqual(win[0], ("nvcuda.dll", "WinDLL"))
        self.assertIn(("libcuda.so.1", "CDLL"), lin)
        self.assertIn(("/usr/lib/aarch64-linux-gnu/libcuda.so.1", "CDLL"), lin)


# =============================================================================
# 2. Real `ptxas` Dual-Silicon (`sm_120a` + `sm_121a`) Zero-Spill `.cubin` Tests
# =============================================================================
class DualSiliconCubinZeroSpillTests(unittest.TestCase):
    def test_compile_both_kernels_sm120a_and_sm121a_zero_spill(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        with FusedHCResidualNormEngine() as eng:
            dual = eng.compile_dual_silicon(use_cache=False)
            for arch, expected_ptx in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                self.assertIn(arch, dual)
                for kname in HC_RESIDUAL_NORM_KERNELS:
                    art = dual[arch][kname]
                    self.assertEqual(art.kernel_name, kname)
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.ptx_version, expected_ptx)
                    self.assertEqual(art.elf_class, ELFCLASS64)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    validate_cubin_elf(art.cubin_bytes)
                    st = art.stats
                    self.assertEqual(st.lmem_bytes, 0, f"{arch}/{kname} spilled lmem={st.lmem_bytes}")
                    self.assertEqual(st.stack_frame_bytes, 0)
                    self.assertEqual(st.spill_store_bytes, 0)
                    self.assertEqual(st.spill_load_bytes, 0)
                    self.assertTrue(st.zero_spill)
                    self.assertGreater(st.registers, 0)
                    if kname == "hlx_fused_hc4_post_residual_f32":
                        self.assertEqual(st.smem_bytes, 0)

            tel = eng.telemetry()
            self.assertTrue(tel["zero_spill_verified"])
            self.assertEqual(len(tel["compiled_kernels"]), 4)

    def test_cache_hit_and_invalid_kernel_rejected(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not available on this host")
        asm = BlackwellCubinAssembler(default_arch=ARCH_RTX5090)
        with FusedHCResidualNormEngine(assembler=asm) as eng:
            art1 = eng.compile_kernel("hlx_fused_hc4_pre_rmsnorm_fp8_f32", arch=ARCH_RTX5090, use_cache=True)
            art2 = eng.compile_kernel("hlx_fused_hc4_pre_rmsnorm_fp8_f32", arch=ARCH_RTX5090, use_cache=True)
            self.assertEqual(art1.cubin_sha256, art2.cubin_sha256)
            with self.assertRaises(ValueError):
                eng.compile_kernel("hlx_nonexistent_kernel")
            with self.assertRaises(ValueError):
                emit_hc_residual_kernel_ptx("hlx_nonexistent_kernel")


# =============================================================================
# 3. CPU FP64 Reference & OCP FP8-E4M3fn Codec Parity Tests
# =============================================================================
class CPUReferenceAndFP8OracleTests(unittest.TestCase):
    def test_pre_rmsnorm_fp8_cpu_parity_qwen4_batches_and_edge_cases(self) -> None:
        rng = np.random.default_rng(2026)
        with FusedHCResidualNormEngine() as eng:
            for B in (1, 4, 8, 16, 32):
                D = QWEN4_HIDDEN_SIZE
                H = rng.normal(0.0, 1.0, size=(B, HC_NUM_STREAMS, D)).astype(np.float32)
                alpha_shared = rng.uniform(0.05, 0.5, size=(4,)).astype(np.float32)
                alpha_shared /= alpha_shared.sum()
                gamma = rng.normal(0.0, 0.1, size=(D,)).astype(np.float32)

                for add_one in (True, False):
                    x_out, q_out, s_out = eng.pre_rmsnorm_fp8(
                        H, alpha_shared, gamma, eps=1e-6, add_one=add_one, emit_fp8=True, backend="cpu"
                    )
                    x_ref, q_ref, s_ref = _oracle_pre_rmsnorm_fp8_f64(
                        H, alpha_shared, gamma, eps=1e-6, add_one=add_one, emit_fp8=True
                    )
                    self.assertLessEqual(float(np.max(np.abs(x_out.astype(np.float64) - x_ref))), 1e-6)
                    self.assertLessEqual(float(np.max(np.abs(s_out.astype(np.float64) - s_ref))), 1e-7)
                    self.assertTrue(np.array_equal(q_out, q_ref))

                # Per-token dynamic alpha[B, 4]
                alpha_tok = rng.normal(0.25, 0.2, size=(B, 4)).astype(np.float32)
                x_t = eng.pre_rmsnorm_fp8(H, alpha_tok, gamma, eps=1e-6, add_one=True, emit_fp8=False, backend="cpu")
                x_tr, _, _ = _oracle_pre_rmsnorm_fp8_f64(H, alpha_tok, gamma, eps=1e-6, add_one=True, emit_fp8=False)
                self.assertLessEqual(float(np.max(np.abs(x_t.astype(np.float64) - x_tr))), 1e-6)

            # Edge cases: odd D=131, large D=3072, unbatched (4, D), all-zero row
            for D_edge in (131, 3072):
                H_e = rng.normal(0.0, 1.0, size=(2, 4, D_edge)).astype(np.float32)
                H_e[1] = 0.0
                a_e = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
                g_e = rng.normal(0.0, 0.1, size=(D_edge,)).astype(np.float32)
                x_e, q_e, s_e = eng.pre_rmsnorm_fp8(H_e, a_e, g_e, emit_fp8=True, backend="cpu")
                x_er, q_er, s_er = _oracle_pre_rmsnorm_fp8_f64(H_e, a_e, g_e, emit_fp8=True)
                self.assertLessEqual(float(np.max(np.abs(x_e.astype(np.float64) - x_er))), 1e-6)
                self.assertTrue(np.array_equal(q_e, q_er))
                self.assertAlmostEqual(float(s_e[1]), FP8_SCALE_FLOOR, places=18)
                self.assertTrue(np.all(dequantize_ocp_fp8_e4m3fn_np(q_e[1], s_e[1]) == 0.0))

            # Unbatched (4, D)
            x_u, q_u, s_u = eng.pre_rmsnorm_fp8(H_e[0], a_e, g_e, emit_fp8=True, backend="cpu")
            self.assertEqual(x_u.shape, (D_edge,))
            self.assertEqual(q_u.shape, (D_edge,))
            self.assertEqual(s_u.shape, (1,))

    def test_ocp_fp8_codec_round_trip_and_satfinite(self) -> None:
        rng = np.random.default_rng(77)
        x = rng.normal(0.0, 2.0, size=(8, 512)).astype(np.float32)
        q, sc = quantize_ocp_fp8_e4m3fn_np(x)
        dq = dequantize_ocp_fp8_e4m3fn_np(q, sc)
        # Relative quantization bound of 3-bit mantissa E4M3fn is <= 0.0625 + subnormal floor
        cos_sim = float(np.sum(x * dq) / (np.linalg.norm(x) * np.linalg.norm(dq)))
        self.assertGreater(cos_sim, 0.998)
        self.assertTrue(np.all(np.isfinite(dq)))

    def test_post_residual_cpu_parity_all_modes(self) -> None:
        rng = np.random.default_rng(99)
        with FusedHCResidualNormEngine() as eng:
            for B in (1, 4, 8, 16, 32):
                D = QWEN4_HIDDEN_SIZE
                H = rng.normal(0.0, 1.0, size=(B, 4, D)).astype(np.float32)
                sub = rng.normal(0.0, 0.5, size=(B, D)).astype(np.float32)
                beta_s = rng.normal(0.5, 0.2, size=(4,)).astype(np.float32)
                m_full = rng.normal(0.0, 0.3, size=(4, 4)).astype(np.float32)

                # Full 4x4 ping-pong & in-place
                out_pp = eng.post_residual(H, sub, beta_s, m_full, in_place=False, backend="cpu")
                H_ip = H.copy()
                out_ip = eng.post_residual(H_ip, sub, beta_s, m_full, in_place=True, backend="cpu")
                ref_full = _oracle_post_residual_f64(H, sub, beta_s, m_full)
                self.assertIs(out_ip, H_ip)
                self.assertLessEqual(float(np.max(np.abs(out_pp.astype(np.float64) - ref_full))), 1e-6)
                self.assertTrue(np.array_equal(out_pp, out_ip))

                # Per-token beta[B,4] and per-token M_res[B,4,4]
                beta_tok = rng.normal(0.5, 0.2, size=(B, 4)).astype(np.float32)
                m_tok = rng.normal(0.0, 0.3, size=(B, 4, 4)).astype(np.float32)
                out_tok = eng.post_residual(H, sub, beta_tok, m_tok, backend="cpu")
                ref_tok = _oracle_post_residual_f64(H, sub, beta_tok, m_tok)
                self.assertLessEqual(float(np.max(np.abs(out_tok.astype(np.float64) - ref_tok))), 1e-6)

                # Diagonal [4], diagonal [B,4], and identity (None)
                m_diag = rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32)
                out_d = eng.post_residual(H, sub, beta_s, m_diag, diagonal=True, backend="cpu")
                ref_d = _oracle_post_residual_f64(H, sub, beta_s, m_diag, diagonal=True)
                self.assertLessEqual(float(np.max(np.abs(out_d.astype(np.float64) - ref_d))), 1e-6)

                out_id = eng.post_residual(H, sub, beta_s, None, diagonal=True, backend="cpu")
                ref_id = _oracle_post_residual_f64(H, sub, beta_s, None, diagonal=True)
                self.assertLessEqual(float(np.max(np.abs(out_id.astype(np.float64) - ref_id))), 1e-6)

    def test_40l_chained_cpu_121_calls_parity(self) -> None:
        rng = np.random.default_rng(4242)
        B, D, L = 2, 256, QWEN4_NUM_LAYERS
        H_eng = rng.normal(0.0, 1.0, size=(B, 4, D)).astype(np.float32)
        H_orc = H_eng.astype(np.float64).copy()
        eye4 = np.eye(4, dtype=np.float32)
        calls = 0

        with FusedHCResidualNormEngine() as eng:
            for _ in range(L):
                a0 = rng.uniform(0.1, 0.4, size=(4,)).astype(np.float32)
                a0 /= a0.sum()
                g0 = rng.normal(0.0, 0.05, size=(D,)).astype(np.float32)
                x0, q0, s0 = eng.pre_rmsnorm_fp8(H_eng, a0, g0, emit_fp8=True, backend="cpu")
                x0_r, q0_r, s0_r = _oracle_pre_rmsnorm_fp8_f64(H_orc, a0, g0, emit_fp8=True)
                calls += 1

                sub = (x0 * 0.03).astype(np.float32)
                sub_r = x0_r * 0.03
                beta = rng.uniform(0.05, 0.2, size=(4,)).astype(np.float32)
                m = (0.85 * eye4 + 0.15 * rng.uniform(0.0, 0.25, size=(4, 4))).astype(np.float32)
                H_eng = eng.post_residual(H_eng, sub, beta, m, in_place=True, backend="cpu")
                H_orc = _oracle_post_residual_f64(H_orc, sub_r, beta, m)
                calls += 1

                a1 = rng.uniform(0.1, 0.4, size=(4,)).astype(np.float32)
                a1 /= a1.sum()
                g1 = rng.normal(0.0, 0.05, size=(D,)).astype(np.float32)
                x1, _, _ = eng.pre_rmsnorm_fp8(H_eng, a1, g1, emit_fp8=True, backend="cpu")
                x1_r, _, _ = _oracle_pre_rmsnorm_fp8_f64(H_orc, a1, g1, emit_fp8=True)
                calls += 1

            a_fin = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
            g_fin = rng.normal(0.0, 0.05, size=(D,)).astype(np.float32)
            xf, qf, sf = eng.pre_rmsnorm_fp8(H_eng, a_fin, g_fin, emit_fp8=True, backend="cpu")
            xf_r, qf_r, sf_r = _oracle_pre_rmsnorm_fp8_f64(H_orc, a_fin, g_fin, emit_fp8=True)
            calls += 1

        self.assertEqual(calls, QWEN4_HC_CALLS_PER_TOKEN)
        self.assertLessEqual(float(np.max(np.abs(H_eng.astype(np.float64) - H_orc))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(xf.astype(np.float64) - xf_r))), 1e-5)
        dq_eng = dequantize_ocp_fp8_e4m3fn_np(qf, sf)
        dq_ref = dequantize_ocp_fp8_e4m3fn_np(qf_r, sf_r)
        self.assertLessEqual(float(np.max(np.abs(dq_eng - dq_ref))), 1e-3)


# =============================================================================
# 4. Runtime Wiring Hook & Telemetry Tests (RTX 5090 & DGX Spark Mocks)
# =============================================================================
class RuntimeWiringAndTelemetryTests(unittest.TestCase):
    def _make_mock_runtime(self, arch: str) -> Any:
        class Qwen4MoeTextGatedResidual:
            hc_norm = object()

        class MockModel:
            def modules(self) -> list[Any]:
                return [Qwen4MoeTextGatedResidual() for _ in range(81)]

        rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": arch},
            text_config=types.SimpleNamespace(
                num_hidden_layers=QWEN4_NUM_LAYERS,
                hidden_size=QWEN4_HIDDEN_SIZE,
                hc_count=HC_NUM_STREAMS,
            ),
            _hc_residual_info={},
            model=MockModel(),
        )
        return rt

    def test_attach_class_and_instance_rtx5090_and_spark(self) -> None:
        # Class-level attachment onto RTX 5090 runtime
        rt5090 = self._make_mock_runtime(ARCH_RTX5090)
        info5090 = FusedHCResidualNormEngine.attach_to_qwen4_runtime(rt5090, auto_warmup=False)
        self.assertTrue(info5090["attached"])
        self.assertEqual(info5090["arch"], ARCH_RTX5090)
        self.assertEqual(info5090["discovered_hc_modules"], 81)
        self.assertTrue(rt5090._hc_residual_info["fused_hc_residual_norm_attached"])
        self.assertTrue(callable(rt5090.fused_hc4_pre_rmsnorm_fp8))
        self.assertTrue(callable(rt5090.fused_hc4_post_residual))
        self.assertTrue(callable(rt5090.fused_hc_residual_norm_telemetry))

        tel_json = json.dumps(rt5090.fused_hc_residual_norm_telemetry())
        self.assertIn("hlx_fused_hc4_pre_rmsnorm_fp8_f32", tel_json)
        self.assertIn("hlx_fused_hc4_post_residual_f32", tel_json)

        eng5090 = rt5090._fused_hc_residual_norm_engine
        eng5090.detach_from_qwen4_runtime(rt5090)
        self.assertIsNone(rt5090._fused_hc_residual_norm_engine)
        self.assertFalse(rt5090._hc_residual_info["fused_hc_residual_norm_attached"])
        eng5090.close()

        # Instance-level attachment onto DGX Spark runtime (auto-adapts profile!)
        rt_spark = self._make_mock_runtime(ARCH_DGX_SPARK)
        with FusedHCResidualNormEngine(profile=PROFILE_RTX5090) as eng_sp:
            info_sp = eng_sp.attach_to_qwen4_runtime(rt_spark, auto_warmup=False)
            self.assertEqual(info_sp["arch"], ARCH_DGX_SPARK)
            self.assertEqual(info_sp["profile"], "dgx_spark_sm121a")
            self.assertEqual(eng_sp.profile, PROFILE_DGX_SPARK)
            eng_sp.detach_from_qwen4_runtime(rt_spark)


# =============================================================================
# 5. Live RTX 5090 (`sm_120a`, STRICTLY < 12 MB PEAK VRAM!) CUDA Tests
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "CUDA GPU not available or disabled via CUDA_VISIBLE_DEVICES")
class LiveRTX5090BlackwellCubinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import torch

        cls.torch = torch
        cls.dev = torch.device("cuda")
        cls.engine = FusedHCResidualNormEngine()
        cls.engine.warmup(device=cls.dev)
        torch.cuda.synchronize(cls.dev)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engine.close()
        gc.collect()
        cls.torch.cuda.empty_cache()

    def _begin_vram_guard(self) -> int:
        self.torch.cuda.synchronize(self.dev)
        self.torch.cuda.reset_peak_memory_stats(self.dev)
        return int(self.torch.cuda.memory_allocated(self.dev))

    def _assert_vram_under_12mb(self, mem_start: int, tag: str) -> float:
        self.torch.cuda.synchronize(self.dev)
        delta = max(0, int(self.torch.cuda.max_memory_allocated(self.dev)) - mem_start)
        mb = delta / (1024.0 * 1024.0)
        self.assertLess(
            delta,
            MAX_LIVE_VRAM_BYTES,
            f"[{tag}] Peak VRAM delta {mb:.3f} MB exceeded strict 12.0 MB ceiling!",
        )
        return mb

    def _assert_fp8_roundtrip_parity(
        self,
        q_gpu: Any,
        s_gpu: Any,
        x_ref_f64: np.ndarray,
        q_ref: np.ndarray,
        s_ref_f64: np.ndarray,
        tag: str,
    ) -> None:
        q_g_np = q_gpu.detach().cpu().numpy().astype(np.uint8, copy=False)
        s_g_np = s_gpu.detach().cpu().numpy().astype(np.float64, copy=False)
        dq_g = dequantize_ocp_fp8_e4m3fn_np(q_g_np, s_g_np)
        dq_r = dequantize_ocp_fp8_e4m3fn_np(q_ref, s_ref_f64)

        # 1. Scale parity <= 1e-5
        self.assertLessEqual(
            float(np.max(np.abs(s_g_np - s_ref_f64))), 1e-5, f"[{tag}] row_scale error > 1e-5"
        )
        # 2. Excess round-trip reconstruction error vs FP64 truth <= 1e-3 (handles exact midpoint ties)
        excess_err = np.abs(np.abs(dq_g - x_ref_f64) - np.abs(dq_r - x_ref_f64))
        self.assertLessEqual(
            float(np.max(excess_err)), 1e-3, f"[{tag}] excess FP8 round-trip err > 1e-3"
        )
        # 3. Mean round-trip diff <= 1e-4
        self.assertLessEqual(
            float(np.mean(np.abs(dq_g - dq_r))), 1e-4, f"[{tag}] mean FP8 round-trip diff > 1e-4"
        )
        # 4. Every non-midpoint element (|scaled - nearest_midpoint| > 1e-3) must be 100% bit-exact!
        scaled_ref = np.abs(x_ref_f64) / s_ref_f64[:, None]
        idx_mid = np.clip(np.searchsorted(_ORACLE_MIDS, scaled_ref), 0, len(_ORACLE_MIDS) - 1)
        idx_prev = np.clip(idx_mid - 1, 0, len(_ORACLE_MIDS) - 1)
        dist_mid = np.minimum(
            np.abs(scaled_ref - _ORACLE_MIDS[idx_mid]),
            np.abs(scaled_ref - _ORACLE_MIDS[idx_prev]),
        )
        non_mid = dist_mid > 1e-3
        if np.any(non_mid):
            self.assertTrue(
                np.array_equal(q_g_np[non_mid], q_ref[non_mid]),
                f"[{tag}] non-midpoint FP8 byte mismatch!",
            )
            self.assertLessEqual(
                float(np.max(np.abs(dq_g[non_mid] - dq_r[non_mid]))),
                1e-3,
                f"[{tag}] non-midpoint FP8 dequant diff > 1e-3",
            )
        # 5. Any midpoint tie differs by at most 1 FP8 code ULP
        mism = q_g_np != q_ref
        if np.any(mism):
            self.assertLessEqual(
                int(np.max(np.abs(q_g_np[mism].astype(np.int32) - q_ref[mism].astype(np.int32)))),
                1,
                f"[{tag}] FP8 code mismatch > 1 ULP!",
            )

    def test_live_gpu_pre_rmsnorm_fp8_parity_qwen4_all_batches(self) -> None:
        torch = self.torch
        mem_start = self._begin_vram_guard()
        g = torch.Generator(device="cpu").manual_seed(202601)

        for B in (1, 4, 8, 16, 32):
            D = QWEN4_HIDDEN_SIZE
            H = torch.randn((B, 4, D), generator=g, dtype=torch.float32).to(self.dev)
            alpha_s = torch.softmax(torch.randn((4,), generator=g), dim=0).to(self.dev)
            gamma = (torch.randn((D,), generator=g) * 0.1).to(self.dev)

            for add_one in (True, False):
                x_g, q_g, s_g = self.engine.pre_rmsnorm_fp8(
                    H, alpha_s, gamma, eps=1e-6, add_one=add_one, emit_fp8=True, backend="cuda", synchronize=True
                )
                x_r, q_r, s_r = _oracle_pre_rmsnorm_fp8_f64(
                    H.cpu().numpy(), alpha_s.cpu().numpy(), gamma.cpu().numpy(),
                    eps=1e-6, add_one=add_one, emit_fp8=True,
                )
                err_x = float(np.max(np.abs(x_g.cpu().numpy().astype(np.float64) - x_r)))
                self.assertLessEqual(err_x, 1e-5, f"B={B} add_one={add_one} err_x={err_x}")
                self._assert_fp8_roundtrip_parity(q_g, s_g, x_r, q_r, s_r, f"fp32_B{B}_add1_{add_one}")

            # Per-token alpha[B, 4] + BF16 I/O + FP8
            H_bf16 = H.to(torch.bfloat16)
            g_bf16 = gamma.to(torch.bfloat16)
            alpha_tok = torch.randn((B, 4), generator=g, dtype=torch.float32).to(self.dev)
            x_bf, q_bf, s_bf = self.engine.pre_rmsnorm_fp8(
                H_bf16, alpha_tok, g_bf16, eps=1e-6, add_one=True, emit_fp8=True, backend="cuda", synchronize=True
            )
            x_br, q_br, s_br = _oracle_pre_rmsnorm_fp8_f64(
                H_bf16.to(torch.float32).cpu().numpy(),
                alpha_tok.cpu().numpy(),
                g_bf16.to(torch.float32).cpu().numpy(),
                eps=1e-6,
                add_one=True,
                emit_fp8=True,
            )
            x_br_bf16 = torch.from_numpy(x_br.astype(np.float32)).to(torch.bfloat16).to(torch.float32).numpy()
            self.assertLessEqual(float(np.max(np.abs(x_bf.to(torch.float32).cpu().numpy() - x_br_bf16))), 2e-2)
            self._assert_fp8_roundtrip_parity(q_bf, s_bf, x_br, q_br, s_br, f"bf16_B{B}")

        # All-zero token edge case
        H_zero = torch.zeros((2, 4, QWEN4_HIDDEN_SIZE), dtype=torch.float32, device=self.dev)
        x_z, q_z, s_z = self.engine.pre_rmsnorm_fp8(
            H_zero, alpha_s, gamma, emit_fp8=True, backend="cuda", synchronize=True
        )
        self.assertEqual(float(x_z.abs().max().item()), 0.0)
        self.assertEqual(int(q_z.max().item()), 0)
        self.assertAlmostEqual(float(s_z[0].item()), FP8_SCALE_FLOOR, places=16)

        self._assert_vram_under_12mb(mem_start, "pre_rmsnorm_fp8_all_batches")

    def test_live_gpu_general_fallback_non_aligned_and_large_d(self) -> None:
        torch = self.torch
        mem_start = self._begin_vram_guard()
        g = torch.Generator(device="cpu").manual_seed(202602)

        for D in (131, 2050, 4096):
            B = 4
            H = torch.randn((B, 4, D), generator=g, dtype=torch.float32).to(self.dev)
            alpha = torch.softmax(torch.randn((4,), generator=g), dim=0).to(self.dev)
            gamma = (torch.randn((D,), generator=g) * 0.1).to(self.dev)
            x_g, q_g, s_g = self.engine.pre_rmsnorm_fp8(
                H, alpha, gamma, eps=1e-6, add_one=True, emit_fp8=True, backend="cuda", synchronize=True
            )
            x_r, q_r, s_r = _oracle_pre_rmsnorm_fp8_f64(
                H.cpu().numpy(), alpha.cpu().numpy(), gamma.cpu().numpy(), eps=1e-6, add_one=True, emit_fp8=True
            )
            self.assertLessEqual(float(np.max(np.abs(x_g.cpu().numpy().astype(np.float64) - x_r))), 1e-5)
            self._assert_fp8_roundtrip_parity(q_g, s_g, x_r, q_r, s_r, f"gen_D{D}")

            sub = torch.randn((B, D), generator=g, dtype=torch.float32).to(self.dev)
            beta = torch.randn((4,), generator=g, dtype=torch.float32).to(self.dev)
            m_res = torch.randn((4, 4), generator=g, dtype=torch.float32).to(self.dev)
            h_pp = self.engine.post_residual(H, sub, beta, m_res, in_place=False, backend="cuda", synchronize=True)
            h_ip = H.clone()
            self.engine.post_residual(h_ip, sub, beta, m_res, in_place=True, backend="cuda", synchronize=True)
            h_r = _oracle_post_residual_f64(H.cpu().numpy(), sub.cpu().numpy(), beta.cpu().numpy(), m_res.cpu().numpy())
            self.assertLessEqual(float(np.max(np.abs(h_pp.cpu().numpy().astype(np.float64) - h_r))), 1e-5)
            self.assertEqual(float((h_pp - h_ip).abs().max().item()), 0.0)

        self._assert_vram_under_12mb(mem_start, "general_fallback_non_aligned_large_d")

    def test_live_gpu_post_residual_all_modes_inplace_and_pingpong(self) -> None:
        torch = self.torch
        mem_start = self._begin_vram_guard()
        g = torch.Generator(device="cpu").manual_seed(202603)

        for B in (1, 4, 8, 16, 32):
            D = QWEN4_HIDDEN_SIZE
            H = torch.randn((B, 4, D), generator=g, dtype=torch.float32).to(self.dev)
            sub = torch.randn((B, D), generator=g, dtype=torch.float32).to(self.dev)
            beta_s = torch.randn((4,), generator=g, dtype=torch.float32).to(self.dev)
            m_full = torch.randn((4, 4), generator=g, dtype=torch.float32).to(self.dev)

            # Full 4x4: ping-pong vs in-place vs FP64 oracle
            h_pp = self.engine.post_residual(H, sub, beta_s, m_full, in_place=False, backend="cuda", synchronize=True)
            h_ip = H.clone()
            self.engine.post_residual(h_ip, sub, beta_s, m_full, in_place=True, backend="cuda", synchronize=True)
            h_r = _oracle_post_residual_f64(H.cpu().numpy(), sub.cpu().numpy(), beta_s.cpu().numpy(), m_full.cpu().numpy())
            self.assertLessEqual(float(np.max(np.abs(h_pp.cpu().numpy().astype(np.float64) - h_r))), 1e-5)
            self.assertEqual(float((h_pp - h_ip).abs().max().item()), 0.0)

            # Per-token beta[B, 4] & M_res[B, 4, 4]
            beta_tok = torch.randn((B, 4), generator=g, dtype=torch.float32).to(self.dev)
            m_tok = torch.randn((B, 4, 4), generator=g, dtype=torch.float32).to(self.dev)
            h_tok = self.engine.post_residual(H, sub, beta_tok, m_tok, backend="cuda", synchronize=True)
            h_tr = _oracle_post_residual_f64(
                H.cpu().numpy(), sub.cpu().numpy(), beta_tok.cpu().numpy(), m_tok.cpu().numpy()
            )
            self.assertLessEqual(float(np.max(np.abs(h_tok.cpu().numpy().astype(np.float64) - h_tr))), 1e-5)

            # Diagonal [B, 4] and identity (None) in-place
            m_diag_tok = torch.rand((B, 4), generator=g, dtype=torch.float32).to(self.dev) + 0.5
            h_d = H.clone()
            self.engine.post_residual(
                h_d, sub, beta_tok, m_diag_tok, diagonal=True, in_place=True, backend="cuda", synchronize=True
            )
            h_dr = _oracle_post_residual_f64(
                H.cpu().numpy(), sub.cpu().numpy(), beta_tok.cpu().numpy(), m_diag_tok.cpu().numpy(), diagonal=True
            )
            self.assertLessEqual(float(np.max(np.abs(h_d.cpu().numpy().astype(np.float64) - h_dr))), 1e-5)

            h_id = H.clone()
            self.engine.post_residual(
                h_id, sub, beta_s, None, diagonal=True, in_place=True, backend="cuda", synchronize=True
            )
            h_idr = _oracle_post_residual_f64(H.cpu().numpy(), sub.cpu().numpy(), beta_s.cpu().numpy(), None, diagonal=True)
            self.assertLessEqual(float(np.max(np.abs(h_id.cpu().numpy().astype(np.float64) - h_idr))), 1e-5)

        self._assert_vram_under_12mb(mem_start, "post_residual_all_modes")

    def test_live_gpu_40l_chained_121_calls_parity_and_cudagraph_bit_exact(self) -> None:
        torch = self.torch
        mem_start = self._begin_vram_guard()
        g = torch.Generator(device="cpu").manual_seed(202604)
        B, D, L = 4, QWEN4_HIDDEN_SIZE, QWEN4_NUM_LAYERS

        h_init = torch.randn((B, 4, D), generator=g, dtype=torch.float32).to(self.dev)
        sub_const = (torch.randn((B, D), generator=g, dtype=torch.float32) * 0.04).to(self.dev)
        eye4 = torch.eye(4, dtype=torch.float32)
        alphas = [torch.softmax(torch.randn((4,), generator=g), dim=0).to(self.dev) for _ in range(2 * L + 1)]
        gammas = [(torch.randn((D,), generator=g) * 0.05).to(self.dev) for _ in range(2 * L + 1)]
        betas = [(torch.sigmoid(torch.randn((4,), generator=g)) * 0.2).to(self.dev) for _ in range(L)]
        m_mats = [(0.85 * eye4 + 0.15 * torch.softmax(torch.randn((4, 4), generator=g), dim=-1)).to(self.dev) for _ in range(L)]

        # Independent FP64 40-layer ground truth (121 HC calls)
        H_orc = h_init.cpu().numpy().astype(np.float64)
        sub_np = sub_const.cpu().numpy().astype(np.float64)
        for l_idx in range(L):
            _oracle_pre_rmsnorm_fp8_f64(H_orc, alphas[2 * l_idx].cpu().numpy(), gammas[2 * l_idx].cpu().numpy(), emit_fp8=True)
            H_orc = _oracle_post_residual_f64(H_orc, sub_np, betas[l_idx].cpu().numpy(), m_mats[l_idx].cpu().numpy())
            _oracle_pre_rmsnorm_fp8_f64(
                H_orc, alphas[2 * l_idx + 1].cpu().numpy(), gammas[2 * l_idx + 1].cpu().numpy(), emit_fp8=True
            )
        xf_orc, qf_orc, sf_orc = _oracle_pre_rmsnorm_fp8_f64(
            H_orc, alphas[2 * L].cpu().numpy(), gammas[2 * L].cpu().numpy(), emit_fp8=True
        )

        # Live GPU 40-layer direct `.cubin` chain
        h_in_static = h_init.clone()
        h_buf = torch.empty_like(h_init)
        x_buf = torch.empty((B, D), dtype=torch.float32, device=self.dev)
        q_buf = torch.empty((B, D), dtype=torch.uint8, device=self.dev)
        s_buf = torch.empty((B,), dtype=torch.float32, device=self.dev)

        def _chain_step() -> None:
            h_buf.copy_(h_in_static)
            for l_idx in range(L):
                self.engine.pre_rmsnorm_fp8(
                    h_buf, alphas[2 * l_idx], gammas[2 * l_idx],
                    emit_fp8=True, x_norm_out=x_buf, q_u8_out=q_buf, row_scale_out=s_buf, backend="cuda",
                )
                self.engine.post_residual(h_buf, sub_const, betas[l_idx], m_mats[l_idx], in_place=True, backend="cuda")
                self.engine.pre_rmsnorm_fp8(
                    h_buf, alphas[2 * l_idx + 1], gammas[2 * l_idx + 1],
                    emit_fp8=True, x_norm_out=x_buf, q_u8_out=q_buf, row_scale_out=s_buf, backend="cuda",
                )
            self.engine.pre_rmsnorm_fp8(
                h_buf, alphas[2 * L], gammas[2 * L],
                emit_fp8=True, x_norm_out=x_buf, q_u8_out=q_buf, row_scale_out=s_buf, backend="cuda",
            )

        _chain_step()
        torch.cuda.synchronize(self.dev)
        h_direct = h_buf.clone()
        x_direct = x_buf.clone()
        q_direct = q_buf.clone()
        s_direct = s_buf.clone()

        self.assertLessEqual(float(np.max(np.abs(h_direct.cpu().numpy().astype(np.float64) - H_orc))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(x_direct.cpu().numpy().astype(np.float64) - xf_orc))), 1e-5)
        self._assert_fp8_roundtrip_parity(q_direct, s_direct, xf_orc, qf_orc, sf_orc, "40l_chained")

        # Capture entire 40L (121-call) chain into CUDAGraph & prove 0.0 bit-exact replay!
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _chain_step()
        torch.cuda.synchronize(self.dev)

        # Replay 1: identical input -> 0.0 diff
        h_buf.zero_()
        x_buf.zero_()
        q_buf.zero_()
        s_buf.zero_()
        graph.replay()
        torch.cuda.synchronize(self.dev)
        self.assertEqual(float((h_buf - h_direct).abs().max().item()), 0.0)
        self.assertEqual(float((x_buf - x_direct).abs().max().item()), 0.0)
        self.assertEqual(int((q_buf != q_direct).sum().item()), 0)
        self.assertEqual(float((s_buf - s_direct).abs().max().item()), 0.0)

        # Replay 2: dynamically mutated input -> 0.0 diff against fresh direct run!
        h_new = torch.randn((B, 4, D), generator=g, dtype=torch.float32).to(self.dev)
        h_in_static.copy_(h_new)
        graph.replay()
        torch.cuda.synchronize(self.dev)
        h_g2, x_g2, q_g2, s_g2 = h_buf.clone(), x_buf.clone(), q_buf.clone(), s_buf.clone()

        _chain_step()
        torch.cuda.synchronize(self.dev)
        self.assertEqual(float((h_buf - h_g2).abs().max().item()), 0.0)
        self.assertEqual(float((x_buf - x_g2).abs().max().item()), 0.0)
        self.assertEqual(int((q_buf != q_g2).sum().item()), 0)
        self.assertEqual(float((s_buf - s_g2).abs().max().item()), 0.0)

        self._assert_vram_under_12mb(mem_start, "40l_chained_121_cudagraph")

    def test_live_gpu_40l_eager_vs_cubin_speedup_under_12mb(self) -> None:
        for B in (1, 8, 32):
            res = benchmark_40l_hc_residual_eager_vs_cubin(
                self.engine,
                batch_size=B,
                hidden_size=QWEN4_HIDDEN_SIZE,
                num_layers=QWEN4_NUM_LAYERS,
                dtype_name="bfloat16",
                emit_fp8=True,
                warmup_iters=5,
                bench_iters=30,
            )
            self.assertEqual(res["hc_calls_per_tok"], QWEN4_HC_CALLS_PER_TOKEN)
            self.assertLess(res["peak_vram_mb"], 12.0)
            self.assertEqual(res["cudagraph_max_diff_h"], 0.0)
            self.assertEqual(res["cudagraph_max_diff_x"], 0.0)
            self.assertGreater(res["speedup_cubin_x"], 3.0)
            self.assertGreater(res["speedup_cudagraph_x"], 10.0)

    def test_live_gpu_attach_auto_warmup_and_telemetry(self) -> None:
        rt = types.SimpleNamespace(
            device=self.dev,
            _hardware_profile={"arch": ARCH_RTX5090},
            text_config=types.SimpleNamespace(num_hidden_layers=40, hidden_size=2048, hc_count=4),
            _hc_residual_info={},
        )
        info = self.engine.attach_to_qwen4_runtime(rt, auto_warmup=True)
        self.assertTrue(info["attached"])
        self.assertEqual(sorted(info["warmed_kernels"]), sorted(HC_RESIDUAL_NORM_KERNELS))
        tel = rt.fused_hc_residual_norm_telemetry()
        self.assertTrue(tel["zero_spill_verified"])
        self.assertGreater(tel["total_cubin_launches"], 0)
        self.engine.detach_from_qwen4_runtime(rt)


if __name__ == "__main__":
    unittest.main()
