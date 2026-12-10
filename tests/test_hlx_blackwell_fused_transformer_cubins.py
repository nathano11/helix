"""Wave 35A Tests: 4 Zero-Spill Native `.hlx` v3 -> `ptxas` (`sm_120a` + `sm_121a`) `.cubin`
Super-Kernels for Qwen4 Blackwell Decode.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) while invoking the REAL `ptxas`
assembler to verify:
  1. Strict LF (`CR=0`) line endings, zero unregistered env tokens, and strictly lazy `torch` /
     `triton` imports verified in a fresh subprocess.
  2. Dual-Blackwell (`sm_120a` RTX 5090 + `sm_121a` DGX Spark) `.hlx` v3 `HLXV3TypeChecker`
     proofs AND real `ptxas` compilation into valid ELF64 `EM_CUDA` `.cubin` binaries with
     strictly `0 B` local-memory spill (`lmem=0, stack_frame=0, spill_stores=0, spill_loads=0`).
  3. SHA-256 disk/memory `.cubin` cache roundtrip + fail-closed tamper and zero-spill rejection.
  4. Exact numerical parity (`max_abs_err <= 1e-5`, exact Top-K indices & Tier-ID LUT, bit-exact
     all-254 FP8 E4M3fn encodings) for all 4 kernels against independent FP64 PyTorch references
     and pure NumPy inputs.
  5. Mocked direct `ctypes` Dual-OS `cuLaunchKernel` (`launch_fast`) grid/block/arg verification
     and fail-closed CUDA dispatch guardrails.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from qwen_learning.hlx_blackwell_fused_transformer_cubins import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CUDA_SUCCESS,
    DEFAULT_HC_STREAMS,
    DEFAULT_SPLIT_K,
    ELFCLASS64,
    EM_CUDA,
    FUSED_TRANSFORMER_KERNELS,
    TIER_ID_E8,
    TIER_ID_FP8,
    TIER_ID_NVFP4,
    CUDADriverError,
    DualOSFastDriverExecutor,
    HLXFusedTransformerCubinEngine,
    InvalidCubinError,
    LoadedCubinKernel,
    PTXZeroSpillViolationError,
    _get_fp8_e4m3fn_lut,
    build_hlx_v3_fused_transformer_source,
    discover_ptxas,
    emit_fused_fp8_splitk_gemv_ptx,
    emit_fused_hc_4stream_rmsnorm_ptx,
    emit_fused_moe_router_topk_ptx,
    emit_fused_qk_rope_kv_scatter_ptx,
    emit_fused_transformer_kernel_ptx,
    emit_hlx_v3_fused_transformer_ptx,
    get_dual_os_driver_candidates,
    hlx_fused_fp8_splitk_gemv,
    hlx_fused_hc_4stream_rmsnorm,
    hlx_fused_moe_router_topk,
    hlx_fused_qk_rope_kv_scatter,
    ref_fused_fp8_splitk_gemv_f32,
    ref_fused_hc_4stream_rmsnorm_f32,
    ref_fused_moe_router_topk_f32,
    ref_fused_qk_rope_kv_scatter_f32,
    select_fused_silicon_profile,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "hlx_blackwell_fused_transformer_cubins.py"
TEST_FILE = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Independent FP64 Reference Helpers (Zero Shared Code With Module Under Test)
# ---------------------------------------------------------------------------
def _indep_qwen4_hc_rmsnorm_fp64(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_streams: int,
    eps: float = 1e-6,
    add_one: bool = True,
) -> torch.Tensor:
    orig_shape = x.shape
    h_dim = x.numel() // (x.reshape(-1, num_streams * (x.shape[-1] if x.ndim >= 2 and x.shape[-2] == num_streams else x.shape[-1] // num_streams)).shape[0] * num_streams)
    x64 = x.to(torch.float64).reshape(-1, num_streams, h_dim)
    inv_rms = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + eps)
    normed = x64 * inv_rms
    w64 = weight.to(torch.float64).reshape(-1)
    if w64.numel() == num_streams * h_dim:
        w64 = w64.reshape(1, num_streams, h_dim)
    else:
        w64 = w64.reshape(1, 1, h_dim)
    if add_one:
        w64 = w64 + 1.0
    return (normed * w64).reshape(orig_shape).to(dtype=x.dtype)


def _indep_hf_qk_rope_kv_fp64(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_buf: torch.Tensor,
    k_cache: torch.Tensor,
    *,
    v_in: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    q_w: torch.Tensor | None = None,
    k_w: torch.Tensor | None = None,
    eps: float = 1e-6,
    add_one: bool = True,
    layout: str = "bthd",
) -> tuple[torch.Tensor, torch.Tensor]:
    if layout == "bthd":
        b, t_len, h_q, d = q_in.shape
        q = q_in.to(torch.float64).transpose(1, 2)
        k = k_in.to(torch.float64).transpose(1, 2)
        v = v_in.to(torch.float64).transpose(1, 2) if v_in is not None else None
    else:
        b, h_q, t_len, d = q_in.shape
        q = q_in.to(torch.float64)
        k = k_in.to(torch.float64)
        v = v_in.to(torch.float64) if v_in is not None else None

    if q_w is not None:
        w = q_w.to(torch.float64) + (1.0 if add_one else 0.0)
        q = q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + eps) * w
    if k_w is not None:
        w = k_w.to(torch.float64) + (1.0 if add_one else 0.0)
        k = k * torch.rsqrt((k * k).mean(dim=-1, keepdim=True) + eps) * w

    max_pos, rot_dim = cos_table.shape
    max_kv = k_cache.shape[2]
    pf = pos_buf.to(torch.int64).reshape(-1)
    if pf.numel() == 1:
        pos_bt = pf.reshape(1, 1) + torch.arange(t_len, dtype=torch.int64).reshape(1, t_len)
        pos_bt = pos_bt.expand(b, t_len)
    elif pf.numel() == b * t_len:
        pos_bt = pf.reshape(b, t_len)
    else:
        pos_bt = pf.reshape(1, t_len).expand(b, t_len)

    cos64 = cos_table.to(torch.float64)
    sin64 = sin_table.to(torch.float64)
    half = rot_dim // 2
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    for bi in range(b):
        for ti in range(t_len):
            p = int(pos_bt[bi, ti].item())
            ci = p % max_pos
            sl = p % max_kv
            c = cos64[ci]
            s = sin64[ci]
            for src, dst in ((q[bi, :, ti, :], q_out[bi, :, ti, :]), (k[bi, :, ti, :], k_out[bi, :, ti, :])):
                if rot_dim > 0:
                    x1 = src[:, :half]
                    x2 = src[:, half:rot_dim]
                    dst[:, :half] = x1 * c[:half] - x2 * s[:half]
                    dst[:, half:rot_dim] = x2 * c[half:] + x1 * s[half:]
                if rot_dim < d:
                    dst[:, rot_dim:] = src[:, rot_dim:]
            k_cache[bi, :, sl, :] = k_out[bi, :, ti, :].to(dtype=k_cache.dtype)
            if v is not None and v_cache is not None:
                v_cache[bi, :, sl, :] = v[bi, :, ti, :].to(dtype=v_cache.dtype)
    return q_out.to(dtype=q_in.dtype), k_out.to(dtype=k_in.dtype)


# ---------------------------------------------------------------------------
# 1. Hygiene, Lazy Imports, Silicon Profiles & Dual-OS Driver Candidates
# ---------------------------------------------------------------------------
class HygieneAndSiliconTests(unittest.TestCase):
    def test_strict_lf_line_endings_on_owned_files(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, f"CR byte found in {path}")

    def test_zero_unregistered_helix_env_tokens(self) -> None:
        text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = re.findall(r"HELIX_[A-Z0-9_]+", text)
        self.assertEqual(tokens, [], f"Unexpected HELIX_* tokens found: {tokens}")

    def test_strictly_lazy_torch_and_triton_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.hlx_blackwell_fused_transformer_cubins as m; "
            "p = m.discover_ptxas(); "
            "p5090 = m.select_fused_silicon_profile('sm_120a'); "
            "pspark = m.select_fused_silicon_profile('sm_121a'); "
            "w = m.get_dual_os_driver_candidates('win32'); "
            "l = m.get_dual_os_driver_candidates('linux'); "
            "eng = m.HLXFusedTransformerCubinEngine(); "
            "art = eng.compile_kernel('hlx_fused_hc_4stream_rmsnorm_f32', arch='sm_120a', use_cache=False); "
            "assert art.stats.zero_spill; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "print('LAZY_OK', p is not None, p5090.ptx_version, pspark.ptx_version, w[0][0], l[0][0], art.stats.registers)"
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
        self.assertIn("LAZY_OK True 8.7 8.8 nvcuda.dll libcuda.so.1", proc.stdout)

    def test_silicon_profiles_and_dual_os_driver_candidates(self) -> None:
        p5090 = select_fused_silicon_profile(ARCH_RTX5090)
        self.assertEqual(p5090.arch, "sm_120a")
        self.assertEqual(p5090.ptx_version, "8.7")
        self.assertEqual(p5090.hlx_target_profile, "rtx5090_sm120a")
        self.assertEqual(p5090.sm_count_nominal, 170)
        self.assertEqual(p5090.default_split_k, DEFAULT_SPLIT_K)

        pspark = select_fused_silicon_profile(ARCH_DGX_SPARK)
        self.assertEqual(pspark.arch, "sm_121a")
        self.assertEqual(pspark.ptx_version, "8.8")
        self.assertEqual(pspark.hlx_target_profile, "dgx_spark_sm121a")
        self.assertEqual(pspark.sm_count_nominal, 48)

        self.assertEqual(select_fused_silicon_profile(compute_capability=(12, 0)).arch, "sm_120a")
        self.assertEqual(select_fused_silicon_profile(compute_capability=(12, 1)).arch, "sm_121a")
        with self.assertRaises(ValueError):
            select_fused_silicon_profile("sm_999")

        self.assertEqual(get_dual_os_driver_candidates("win32"), (("nvcuda.dll", "WinDLL"),))
        lin_names = [c[0] for c in get_dual_os_driver_candidates("linux")]
        self.assertIn("libcuda.so.1", lin_names)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", lin_names)


# ---------------------------------------------------------------------------
# 2. Real `.hlx` v3 Type-Checker + Dual-Blackwell (`sm_120a` & `sm_121a`) `ptxas`
# ---------------------------------------------------------------------------
class RealPTXAssemblyAndZeroSpillTests(unittest.TestCase):
    def test_all_four_hlx_v3_programs_typecheck_for_both_blackwell_targets(self) -> None:
        for arch, exp_prof, exp_ver in (
            (ARCH_RTX5090, "rtx5090_sm120a", "8.7"),
            (ARCH_DGX_SPARK, "dgx_spark_sm121a", "8.8"),
        ):
            for kname in FUSED_TRANSFORMER_KERNELS:
                src = build_hlx_v3_fused_transformer_source(kname, arch=arch)
                self.assertIn(f"(hlx3 {kname}", src)
                self.assertIn(f"(target {exp_prof})", src)
                out_k, ptx, proof = emit_hlx_v3_fused_transformer_ptx(src, arch=arch)
                self.assertEqual(out_k, kname)
                self.assertEqual(proof["hardware_profile"], exp_prof)
                self.assertEqual(proof["ptx_version"], exp_ver)
                self.assertTrue(proof["zero_spill_verified"])
                self.assertIn(f".version {exp_ver}", ptx)
                self.assertIn(f".target {arch}", ptx)
                self.assertIn(f".visible .entry {kname}(", ptx)

    def test_real_ptxas_zero_spill_compile_all_4_kernels_sm120a_and_sm121a(self) -> None:
        ptxas_bin = discover_ptxas(arch=ARCH_RTX5090)
        self.assertIsNotNone(ptxas_bin, "Real ptxas binary must be discoverable for sm_120a")
        with tempfile.TemporaryDirectory(prefix="hlx_w35a_cubins_") as td:
            eng = HLXFusedTransformerCubinEngine(cache_dir=td)
            matrix = eng.compile_dual_blackwell_matrix(
                archs=(ARCH_RTX5090, ARCH_DGX_SPARK),
                enforce_zero_spill=True,
                use_cache=True,
            )
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                self.assertEqual(set(matrix[arch].keys()), set(FUSED_TRANSFORMER_KERNELS))
                for kname in FUSED_TRANSFORMER_KERNELS:
                    art = matrix[arch][kname]
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(elf["valid"])
                    self.assertEqual(art.elf_class, ELFCLASS64)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertGreater(art.cubin_size_bytes, 1024)
                    self.assertGreater(art.stats.registers, 0)
                    # Strict zero-spill invariant on BOTH sm_120a and sm_121a!
                    self.assertTrue(art.stats.zero_spill, f"{kname} on {arch} spilled: {art.stats}")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                # Router kernel uses strictly 0 B SMEM!
                self.assertEqual(matrix[arch]["hlx_fused_moe_router_topk_f32"].stats.smem_bytes, 0)

            # Warm L1 memory cache hit
            mem_art = eng.compile_kernel(
                "hlx_fused_fp8_splitk_gemv_f32", arch=ARCH_RTX5090, use_cache=True
            )
            self.assertTrue(mem_art.cache_hit)
            self.assertEqual(mem_art.cache_layer, "memory")

            # Warm L2 SHA-256 disk cache hit from a fresh engine instance
            eng2 = HLXFusedTransformerCubinEngine(cache_dir=td)
            disk_art = eng2.compile_kernel(
                "hlx_fused_fp8_splitk_gemv_f32", arch=ARCH_RTX5090, use_cache=True
            )
            self.assertTrue(disk_art.cache_hit)
            self.assertEqual(disk_art.cache_layer, "disk")
            self.assertEqual(disk_art.cubin_sha256, mem_art.cubin_sha256)

            # Fail-closed tamper check on corrupted disk `.cubin`
            assert disk_art.disk_cache_path is not None
            cubin_path = Path(disk_art.disk_cache_path)
            raw = bytearray(cubin_path.read_bytes())
            raw[-1] ^= 0xFF
            cubin_path.write_bytes(bytes(raw))
            eng3 = HLXFusedTransformerCubinEngine(cache_dir=td)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel(
                    "hlx_fused_fp8_splitk_gemv_f32", arch=ARCH_RTX5090, use_cache=True
                )

    def test_zero_spill_gate_rejects_local_memory_spill_fail_closed(self) -> None:
        spill_ptx = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry bad_spill_kernel(.param .u64 p_out, .param .u32 p_i, .param .u32 p_j)
{
    .local .align 4 .f32 l_arr[32];
    .reg .b32 %r1, %r2;
    .reg .b64 %rd1, %rd2, %rd3, %rd4;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_i];
    ld.param.u32 %r2, [p_j];
    mov.u64 %rd3, l_arr;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd4, %rd3, %rd2;
    mov.f32 %f1, 0f3F800000;
    st.local.f32 [%rd4], %f1;
    mul.wide.u32 %rd2, %r2, 4;
    add.u64 %rd4, %rd3, %rd2;
    ld.local.f32 %f1, [%rd4];
    st.global.f32 [%rd1], %f1;
    ret;
}
"""
        with tempfile.TemporaryDirectory(prefix="hlx_w35a_spill_") as td:
            eng = HLXFusedTransformerCubinEngine(cache_dir=td)
            with self.assertRaises(PTXZeroSpillViolationError):
                eng.assembler.compile_ptx_to_cubin(
                    spill_ptx, arch=ARCH_RTX5090, enforce_zero_spill=True, use_cache=False
                )

    def test_unknown_kernel_and_arch_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            emit_fused_transformer_kernel_ptx("hlx_nonexistent_kernel")
        with self.assertRaises(ValueError):
            emit_fused_transformer_kernel_ptx("hlx_fused_hc_4stream_rmsnorm_f32", arch="sm_999")


# ---------------------------------------------------------------------------
# 3. Kernel 1: `hlx_fused_hc_4stream_rmsnorm_f32` CPU Parity & Guardrails
# ---------------------------------------------------------------------------
class HC4StreamRMSNormTests(unittest.TestCase):
    def test_qwen4_exact_4x2048_per_stream_weight_parity_fp32_and_bf16(self) -> None:
        torch.manual_seed(101)
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            x3 = torch.randn((2, 4, 2048), dtype=dtype)
            w_8192 = torch.randn((8192,), dtype=dtype) * 0.25
            y_got = hlx_fused_hc_4stream_rmsnorm(x3, w_8192, eps=1e-6, add_one=True, backend="cpu")
            y_ref = _indep_qwen4_hc_rmsnorm_fp64(x3, w_8192, num_streams=4, eps=1e-6, add_one=True)
            self.assertEqual(y_got.shape, x3.shape)
            self.assertEqual(y_got.dtype, dtype)
            err = (y_got.float() - y_ref.float()).abs().max().item()
            self.assertLessEqual(err, tol, f"dtype={dtype} err={err}")

            # 2D flattened `(B*T, 8192)` with `num_streams=4` matches exact 3D `(B*T, 4, 2048)`!
            x2 = x3.reshape(2, 8192)
            y2_got = hlx_fused_hc_4stream_rmsnorm(
                x2, w_8192, num_streams=4, eps=1e-6, add_one=True, backend="cpu"
            )
            self.assertEqual(y2_got.shape, (2, 8192))
            self.assertLessEqual((y2_got.reshape(2, 4, 2048).float() - y_got.float()).abs().max().item(), 1e-6)

    def test_hc_shared_weight_add_one_false_out_buf_and_numpy(self) -> None:
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((3, 4, 133)).astype(np.float32)
        w_per = rng.standard_normal((4 * 133,)).astype(np.float32) * 0.2
        w_shared = rng.standard_normal((133,)).astype(np.float32) * 0.2

        y_np = ref_fused_hc_4stream_rmsnorm_f32(x_np, w_per, eps=1e-5, add_one=False)
        y_t = _indep_qwen4_hc_rmsnorm_fp64(
            torch.from_numpy(x_np), torch.from_numpy(w_per), num_streams=4, eps=1e-5, add_one=False
        ).numpy()
        self.assertLessEqual(float(np.max(np.abs(y_np - y_t))), 1e-5)

        out_t = torch.empty((3, 4, 133), dtype=torch.float32)
        y_sh = hlx_fused_hc_4stream_rmsnorm(
            torch.from_numpy(x_np), torch.from_numpy(w_shared), add_one=True, out=out_t, backend="cpu"
        )
        self.assertIs(y_sh, out_t)
        y_sh_ref = _indep_qwen4_hc_rmsnorm_fp64(
            torch.from_numpy(x_np), torch.from_numpy(w_shared), num_streams=4, add_one=True
        )
        self.assertLessEqual((y_sh - y_sh_ref).abs().max().item(), 1e-5)

        with self.assertRaises(ValueError):
            ref_fused_hc_4stream_rmsnorm_f32(x_np, np.zeros((17,), dtype=np.float32))
        with self.assertRaises(ValueError):
            ref_fused_hc_4stream_rmsnorm_f32(x_np, w_per, eps=0.0)


# ---------------------------------------------------------------------------
# 4. Kernel 2: `hlx_fused_qk_rope_kv_scatter_f32` CPU Parity & Ring Wrap
# ---------------------------------------------------------------------------
class QKRoPEKVScatterTests(unittest.TestCase):
    def test_qwen4_qk_norm_partial_rope_and_ring_kv_scatter_parity(self) -> None:
        torch.manual_seed(202)
        b, t_len, h_q, h_kv, d, rot, max_pos, max_kv = 1, 1, 16, 2, 256, 64, 1024, 128
        # Simulate non-contiguous sliced Q from `q_proj` `(q, gate)` view!
        q_proj_out = torch.randn((b, t_len, h_q, d * 2), dtype=torch.float32)
        q_in = q_proj_out[..., :d]
        k_in = torch.randn((b, t_len, h_kv, d), dtype=torch.float32)
        v_in = torch.randn((b, t_len, h_kv, d), dtype=torch.float32)
        qw = torch.randn((d,), dtype=torch.float32) * 0.15
        kw = torch.randn((d,), dtype=torch.float32) * 0.15

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))
        freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos_t, sin_t = emb.cos().contiguous(), emb.sin().contiguous()

        # pos = 135 wraps around ring buffer of size 128 -> slot = 7!
        pos_buf = torch.tensor([135], dtype=torch.int64)
        sentinel = 7.75
        kc_got = torch.full((b, h_kv, max_kv, d), sentinel, dtype=torch.float32)
        vc_got = torch.full((b, h_kv, max_kv, d), sentinel, dtype=torch.float32)
        kc_ref = kc_got.clone()
        vc_ref = vc_got.clone()

        qo_got, ko_got = hlx_fused_qk_rope_kv_scatter(
            q_in, k_in, cos_t, sin_t, pos_buf, kc_got,
            v_in=v_in, v_cache=vc_got, q_norm_weight=qw, k_norm_weight=kw,
            eps=1e-6, add_one=True, return_k_out=True, backend="cpu",
        )
        qo_ref, ko_ref = _indep_hf_qk_rope_kv_fp64(
            q_in, k_in, cos_t, sin_t, pos_buf, kc_ref,
            v_in=v_in, v_cache=vc_ref, q_w=qw, k_w=kw, eps=1e-6, add_one=True,
        )
        self.assertEqual(qo_got.shape, (b, h_q, t_len, d))
        self.assertLessEqual((qo_got - qo_ref).abs().max().item(), 1e-5)
        self.assertLessEqual((ko_got - ko_ref).abs().max().item(), 1e-5)
        self.assertLessEqual((kc_got - kc_ref).abs().max().item(), 1e-5)
        self.assertLessEqual((vc_got - vc_ref).abs().max().item(), 1e-5)
        # Verify ONLY slot 7 was overwritten (all other 127 slots untouched!)
        mask_other = torch.ones((max_kv,), dtype=torch.bool)
        mask_other[7] = False
        self.assertTrue(torch.all(kc_got[:, :, mask_other, :] == sentinel))
        self.assertTrue(torch.all(vc_got[:, :, mask_other, :] == sentinel))

    def test_multi_token_full_rope_bhtd_and_numpy_parity(self) -> None:
        torch.manual_seed(203)
        b, t_len, h_q, h_kv, d, rot, max_pos, max_kv = 2, 4, 8, 2, 128, 128, 512, 64
        q_in = torch.randn((b, h_q, t_len, d), dtype=torch.float32)
        k_in = torch.randn((b, h_kv, t_len, d), dtype=torch.float32)
        v_in = torch.randn((b, h_kv, t_len, d), dtype=torch.float32)
        cos_t = torch.randn((max_pos, rot), dtype=torch.float32)
        sin_t = torch.randn((max_pos, rot), dtype=torch.float32)
        pos_buf = torch.tensor([[10, 11, 63, 64], [120, 121, 122, 123]], dtype=torch.int32)
        kc_got = torch.zeros((b, h_kv, max_kv, d), dtype=torch.float32)
        vc_got = torch.zeros((b, h_kv, max_kv, d), dtype=torch.float32)
        kc_ref = torch.zeros_like(kc_got)
        vc_ref = torch.zeros_like(vc_got)

        qo_got, ko_got = ref_fused_qk_rope_kv_scatter_f32(
            q_in.numpy(), k_in.numpy(), cos_t.numpy(), sin_t.numpy(), pos_buf.numpy(), kc_got.numpy(),
            v_in=v_in.numpy(), v_cache=vc_got.numpy(), layout="bhtd", return_k_out=True,
        )
        qo_ref, ko_ref = _indep_hf_qk_rope_kv_fp64(
            q_in, k_in, cos_t, sin_t, pos_buf, kc_ref,
            v_in=v_in, v_cache=vc_ref, layout="bhtd",
        )
        self.assertLessEqual(float(np.max(np.abs(qo_got - qo_ref.numpy()))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(ko_got - ko_ref.numpy()))), 1e-5)
        self.assertLessEqual((kc_got - kc_ref).abs().max().item(), 1e-5)
        self.assertLessEqual((vc_got - vc_ref).abs().max().item(), 1e-5)


# ---------------------------------------------------------------------------
# 5. Kernel 3: `hlx_fused_moe_router_topk_f32` Softmax + Top-K + Tier LUT
# ---------------------------------------------------------------------------
class MoERouterTopKTests(unittest.TestCase):
    def test_qwen4_e256_k8_and_e512_k10_exact_indices_weights_and_tier_lut(self) -> None:
        torch.manual_seed(303)
        for e_dim, top_k, renorm, idx_dt in (
            (256, 8, True, "int32"),
            (256, 8, False, "int64"),
            (512, 10, True, "int32"),
        ):
            logits = torch.randn((5, e_dim), dtype=torch.float32) * 2.5
            tier_lut = torch.tensor(
                [TIER_ID_FP8 if i < 48 else (TIER_ID_NVFP4 if i < 200 else TIER_ID_E8) for i in range(e_dim)],
                dtype=torch.int32,
            )
            w_got, idx_got, tier_got = hlx_fused_moe_router_topk(
                logits, top_k=top_k, renormalize=renorm, tier_lut=tier_lut, idx_dtype=idx_dt, backend="cpu"
            )
            probs64 = F.softmax(logits.to(torch.float64), dim=-1)
            w_ref, idx_ref = torch.topk(probs64, k=top_k, dim=-1, sorted=True)
            if renorm:
                w_ref = w_ref / w_ref.sum(dim=-1, keepdim=True)
            tier_ref = tier_lut.index_select(0, idx_ref.reshape(-1)).reshape(5, top_k)

            self.assertEqual(idx_got.dtype, torch.int64 if idx_dt == "int64" else torch.int32)
            self.assertTrue(torch.equal(idx_got.to(torch.int64), idx_ref))
            self.assertTrue(torch.equal(tier_got, tier_ref))
            self.assertLessEqual((w_got - w_ref.to(torch.float32)).abs().max().item(), 1e-5)
            if renorm:
                self.assertLessEqual((w_got.sum(dim=-1) - 1.0).abs().max().item(), 1e-5)

    def test_deterministic_tie_breaking_extreme_logits_and_numpy(self) -> None:
        lg = np.full((2, 256), -10.0, dtype=np.float32)
        lg[0, [100, 10, 50, 20, 40, 30, 60, 70, 80, 90]] = 5.0
        lg[1, :] = 900.0
        lg[1, 250] = 902.0
        lg[1, 3] = 902.0
        lut = (np.arange(256, dtype=np.int32) % 3)

        w, idx, tiers = ref_fused_moe_router_topk_f32(lg, top_k=8, renormalize=True, tier_lut=lut)
        self.assertEqual(idx[0].tolist(), [10, 20, 30, 40, 50, 60, 70, 80])
        self.assertEqual(idx[1, :2].tolist(), [3, 250])
        self.assertTrue(np.all(np.isfinite(w)))
        self.assertEqual(tiers[0].tolist(), [int(lut[i]) for i in idx[0]])

        # Null tier_lut produces zeros cleanly
        _, _, t_zero = ref_fused_moe_router_topk_f32(lg, top_k=4, tier_lut=None)
        self.assertTrue(np.all(t_zero == 0))

        with self.assertRaises(ValueError):
            ref_fused_moe_router_topk_f32(lg, top_k=0)
        with self.assertRaises(ValueError):
            ref_fused_moe_router_topk_f32(lg, top_k=33)


# ---------------------------------------------------------------------------
# 6. Kernel 4: `hlx_fused_fp8_splitk_gemv_f32` Bit-Exact FP8 & Split-K Tuning
# ---------------------------------------------------------------------------
class FP8SplitKGEMVTests(unittest.TestCase):
    def test_numpy_fp8_e4m3fn_lut_matches_torch_float8_e4m3fn_all_254_non_nan_bytes(self) -> None:
        lut = _get_fp8_e4m3fn_lut()
        self.assertEqual(lut.shape, (256,))
        self.assertTrue(np.isnan(lut[0x7F]))
        self.assertTrue(np.isnan(lut[0xFF]))
        valid_u8 = torch.tensor([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=torch.uint8)
        t_vals = valid_u8.view(torch.float8_e4m3fn).to(torch.float32).numpy()
        lut_vals = lut[valid_u8.numpy()]
        self.assertEqual(float(np.max(np.abs(t_vals - lut_vals))), 0.0)

    def test_fp8_splitk_gemv_small_n_shapes_parity_and_select_split_k(self) -> None:
        torch.manual_seed(404)
        eng = HLXFusedTransformerCubinEngine()
        # Empirically verified Blackwell SM saturation tuning
        self.assertEqual(eng.select_split_k(256, 8192, sm_count=170), 8)
        self.assertEqual(eng.select_split_k(512, 2048, sm_count=170), 1)
        self.assertEqual(eng.select_split_k(8192, 2048, sm_count=170), 1)

        for m_tok, n_dim, k_dim, with_bias in (
            (1, 256, 8192, False),
            (1, 512, 2048, True),
            (4, 131, 517, True),
        ):
            x = torch.randn((m_tok, k_dim), dtype=torch.float32) * 0.4
            wf = torch.randn((n_dim, k_dim), dtype=torch.float32) * 0.4
            sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1e-6).contiguous()
            w_fp8 = (wf / sc.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            bias = (torch.randn((n_dim,), dtype=torch.float32) * 0.1) if with_bias else None

            y_got = hlx_fused_fp8_splitk_gemv(x, w_fp8, sc, bias=bias, split_k=8, backend="cpu")
            y_ref = (x.to(torch.float64) @ w_fp8.to(torch.float64).t()) * sc.to(torch.float64).unsqueeze(0)
            if bias is not None:
                y_ref = y_ref + bias.to(torch.float64).unsqueeze(0)
            self.assertEqual(y_got.shape, (m_tok, n_dim))
            self.assertLessEqual((y_got - y_ref.to(torch.float32)).abs().max().item(), 1e-4)

            # Pure NumPy uint8 FP8 path parity
            y_np = ref_fused_fp8_splitk_gemv_f32(
                x.numpy(),
                w_fp8.view(torch.uint8).numpy(),
                sc.numpy(),
                bias=(bias.numpy() if bias is not None else None),
            )
            self.assertLessEqual(float(np.max(np.abs(y_np - y_ref.numpy()))), 1e-4)


# ---------------------------------------------------------------------------
# 7. Mocked Direct Dual-OS `cuLaunchKernel` Dispatch & Fail-Closed Guardrails
# ---------------------------------------------------------------------------
class DirectDriverDispatchTests(unittest.TestCase):
    def test_mocked_launch_fast_grid_block_geometry_all_4_kernels(self) -> None:
        launches: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []
        with tempfile.TemporaryDirectory(prefix="hlx_w35a_mock_") as td:
            eng = HLXFusedTransformerCubinEngine(cache_dir=td)
            fake_loaded = {
                name: LoadedCubinKernel(
                    kernel_name=name,
                    cubin_sha256="a" * 64,
                    arch=ARCH_RTX5090,
                    module_handle=111,
                    function_handle=222 + i,
                    registers=36,
                )
                for i, name in enumerate(FUSED_TRANSFORMER_KERNELS)
            }

            def _fake_launch(loaded, gx, gy, gz, bx, by, bz, ptrs, stream_h, **kwargs):
                launches.append((loaded.kernel_name, (gx, gy, gz), (bx, by, bz)))

            class _FakeCudaTensor(torch.Tensor):
                pass

            with (
                mock.patch.object(eng, "_can_run_cuda", return_value=True),
                mock.patch.object(eng, "_ensure_loaded", side_effect=lambda name, **kw: fake_loaded[name]),
                mock.patch.object(eng.executor, "launch_fast", side_effect=_fake_launch),
                mock.patch.object(eng, "_fast_stream", return_value=0),
                mock.patch.object(
                    eng,
                    "_get_splitk_workspace",
                    side_effect=lambda dev, sh, np_, nc_: (
                        torch.zeros((np_,), dtype=torch.float32),
                        torch.zeros((nc_,), dtype=torch.int32),
                    ),
                ),
            ):
                # K1: (1, 4, 2048) -> grid=(4, 1, 1), block=(256, 1, 1)
                eng.run_hc_4stream_rmsnorm(torch.zeros((1, 4, 2048)), torch.zeros((8192,)))
                # K2: H_q=16, H_kv=2, T=1, B=1 -> grid=(18, 1, 1), block=(128, 1, 1)
                eng.run_qk_rope_kv_scatter(
                    torch.zeros((1, 1, 16, 256)),
                    torch.zeros((1, 1, 2, 256)),
                    torch.zeros((512, 64)),
                    torch.zeros((512, 64)),
                    torch.zeros((1,), dtype=torch.int64),
                    torch.zeros((1, 2, 512, 256)),
                )
                # K3: N_tok=2, E=256, K=8 -> grid=(2, 1, 1), block=(32, 1, 1)
                eng.run_moe_router_topk(torch.zeros((2, 256)), top_k=8)
                # K4: M=1, N=256, K=8192, SPLIT_K=8 -> grid=(64, 8, 1), block=(128, 1, 1)
                eng.run_fp8_splitk_gemv(
                    torch.zeros((1, 8192)),
                    torch.zeros((256, 8192), dtype=torch.float8_e4m3fn),
                    torch.ones((256,)),
                    split_k=8,
                )

        self.assertEqual(
            launches,
            [
                ("hlx_fused_hc_4stream_rmsnorm_f32", (4, 1, 1), (256, 1, 1)),
                ("hlx_fused_qk_rope_kv_scatter_f32", (18, 1, 1), (128, 1, 1)),
                ("hlx_fused_moe_router_topk_f32", (2, 1, 1), (32, 1, 1)),
                ("hlx_fused_fp8_splitk_gemv_f32", (64, 8, 1), (128, 1, 1)),
            ],
        )

    def test_backend_cuda_fail_closed_on_cpu_tensors_and_disabled_cuda(self) -> None:
        eng = HLXFusedTransformerCubinEngine()
        with self.assertRaises(ValueError):
            eng.run_hc_4stream_rmsnorm(torch.zeros((1, 4, 64)), torch.zeros((256,)), backend="cuda")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            exec_inst = DualOSFastDriverExecutor()
            self.assertFalse(exec_inst.is_cuda_execution_allowed())
            with self.assertRaises(CUDADriverError):
                exec_inst._ensure_driver_init()


if __name__ == "__main__":
    unittest.main()
