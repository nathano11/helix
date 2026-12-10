"""Wave 33B Tests: Native `.hlx` v3 -> `ptxas` (`sm_120a` + `sm_121a`) Fused `causal_conv1d`
& Chunked Gated-DeltaNet Prefill Kernels + Dual-OS Direct CUDA Driver Dispatch.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM!) while invoking the REAL `ptxas`
assembler to verify:
  1. Strict LF line endings, zero unregistered env tokens, and strictly lazy `torch`/`triton`
     imports verified in a fresh subprocess.
  2. Dual-OS `ptxas` and CUDA Driver (`nvcuda.dll` + Linux ARM64 Spark `libcuda.so.1`) discovery
     plus bit-optimal silicon profile defaults (`sm_120a` chunk=64 / PTX 8.7; `sm_121a` chunk=32 /
     PTX 8.8).
  3. All 3 `.hlx` v3 programs pass `HLXV3TypeChecker` and genuinely assemble via real `ptxas`
     for BOTH `sm_120a` (RTX 5090) AND `sm_121a` (DGX Spark) into valid ELF64 `EM_CUDA` `.cubin`
     binaries with `0` syntax errors and `0 B` local-memory spill (`lmem == 0`,
     `stack_frame == 0`, `spill_stores == 0`, `spill_loads == 0`).
  4. Exact numerical parity (`max_abs_err <= 1e-5`) of `helix_causal_conv1d_update`,
     `helix_causal_conv1d_fn`, `helix_causal_conv1d_forward`, and `helix_chunk_gated_delta_rule`
     against independent FP64/FP32 PyTorch references (and pure NumPy arrays), covering GQA,
     `state_len == K` & `K - 1`, short sequences `T < K`, in-place aliasing, multi-chunk splits,
     and BF16 dtype preservation.
  5. Direct `ctypes` Dual-OS `cuLaunchKernel` (`launch_fast`) dispatch verification and fail-closed
     guardrails.
"""
from __future__ import annotations

import ctypes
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
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.hlx_deltanet_conv1d_kernels import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BUILTIN_DELTANET_CONV1D_KERNELS,
    CUDA_SUCCESS,
    DEFAULT_CHUNK_SIZE_SM120A,
    DEFAULT_CHUNK_SIZE_SM121A,
    ELFCLASS64,
    EM_CUDA,
    CUDADriverError,
    DualOSCUDADriverExecutor,
    HLXDeltaNetConv1DEngine,
    InvalidCubinError,
    LoadedCubinKernel,
    PTXZeroSpillViolationError,
    build_hlx_v3_deltanet_conv1d_source,
    default_chunk_size_for_arch,
    discover_dual_os_ptxas,
    emit_causal_conv1d_prefill_silu_ptx,
    emit_causal_conv1d_update_silu_ptx,
    emit_deltanet_chunk_prefill_ptx,
    emit_deltanet_conv1d_kernel_ptx,
    emit_hlx_v3_deltanet_conv1d_ptx,
    get_dual_os_driver_candidates,
    helix_causal_conv1d_fn,
    helix_causal_conv1d_forward,
    helix_causal_conv1d_update,
    helix_chunk_gated_delta_rule,
    select_silicon_kernel_config,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "hlx_deltanet_conv1d_kernels.py"
TEST_FILE = Path(__file__).resolve()


# ---------------------------------------------------------------------------
# Independent FP64 / HF-Exact Reference Helpers
# ---------------------------------------------------------------------------
def _ref_hf_causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    is_2d = x.ndim == 2
    x3 = x.unsqueeze(-1) if is_2d else x
    _, d, t_len = x3.shape
    w2 = weight.squeeze(1) if weight.ndim == 3 else weight
    state_len = conv_state.shape[-1]
    x_new = torch.cat([conv_state, x3], dim=-1).to(torch.float64)
    conv_state.copy_(x_new[:, :, -state_len:].to(dtype=conv_state.dtype))
    b64 = bias.to(torch.float64) if bias is not None else None
    y = F.conv1d(x_new, w2.to(torch.float64).unsqueeze(1), b64, padding=0, groups=d)
    y = y[:, :, -t_len:]
    if activation in ("silu", "swish"):
        y = F.silu(y)
    y = y.to(dtype=x.dtype)
    return y.squeeze(-1) if is_2d else y


def _ref_hf_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    dilation: int = 1,
    initial_states: torch.Tensor | None = None,
) -> torch.Tensor:
    _, d, t_len = x.shape
    w2 = weight.squeeze(1) if weight.ndim == 3 else weight
    k = w2.shape[-1]
    pad = (k - 1) * dilation
    x64 = x.to(torch.float64)
    if initial_states is not None:
        cat = torch.cat([initial_states.to(torch.float64), x64], dim=-1)
        if initial_states.shape[-1] < pad:
            x_in = F.pad(cat, (pad - initial_states.shape[-1], 0), value=0.0)
        else:
            x_in = cat[:, :, -(t_len + pad) :]
    else:
        x_in = F.pad(x64, (pad, 0), value=0.0)
    b64 = bias.to(torch.float64) if bias is not None else None
    y = F.conv1d(x_in, w2.to(torch.float64).unsqueeze(1), b64, padding=0, groups=d, dilation=dilation)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    return y.to(dtype=x.dtype)


def _ref_fp64_recurrent_deltanet(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = True,
    eps: float = 1e-6,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Independent FP64 token-by-token reference matching HF `torch_recurrent_gated_delta_rule`."""
    b, t_len, h_k, d_k = query.shape
    h_v, d_v = value.shape[2], value.shape[3]
    q = query.to(torch.float64)
    k = key.to(torch.float64)
    v = value.to(torch.float64)
    g64 = g.to(torch.float64)
    beta64 = beta.to(torch.float64)
    if h_k != h_v:
        rep = h_v // h_k
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)
    if use_qk_l2norm:
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + eps)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)
    eff_scale = (d_k ** -0.5) if scale is None else scale
    q = q * eff_scale

    if initial_state is None:
        state = torch.zeros((b, h_v, d_k, d_v), dtype=torch.float64)
    else:
        state = initial_state.to(torch.float64).clone()
    out = torch.zeros((b, t_len, h_v, d_v), dtype=torch.float64)
    for t in range(t_len):
        q_t = q[:, t]
        k_t = k[:, t]
        v_t = v[:, t]
        dec_t = torch.exp(g64[:, t])[..., None, None]
        state = state * dec_t
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta64[:, t].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, t] = (state * q_t.unsqueeze(-1)).sum(dim=-2)
    return out.to(dtype=query.dtype), (state.to(torch.float32) if output_final_state else None)


# ---------------------------------------------------------------------------
# 1. Hygiene, Lazy Imports, Dual-OS Discovery & Silicon Config Tests
# ---------------------------------------------------------------------------
class HygieneAndDualOSDiscoveryTests(unittest.TestCase):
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
            "import qwen_learning.hlx_deltanet_conv1d_kernels as m; "
            "p = m.discover_dual_os_ptxas(); "
            "c5090 = m.select_silicon_kernel_config('sm_120a'); "
            "cspark = m.select_silicon_kernel_config('sm_121a'); "
            "cand_win = m.get_dual_os_driver_candidates('win32'); "
            "cand_lin = m.get_dual_os_driver_candidates('linux'); "
            "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
            "assert 'triton' not in sys.modules, 'triton eagerly imported!'; "
            "print('LAZY_OK', p is not None, c5090.default_chunk_size, cspark.default_chunk_size, cand_win[0][0], cand_lin[0][0])"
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
        self.assertIn("LAZY_OK True 64 32 nvcuda.dll libcuda.so.1", proc.stdout)

    def test_silicon_kernel_config_5090_and_dgx_spark(self) -> None:
        cfg_5090 = select_silicon_kernel_config(ARCH_RTX5090)
        self.assertEqual(cfg_5090.arch, "sm_120a")
        self.assertEqual(cfg_5090.ptx_version, "8.7")
        self.assertEqual(cfg_5090.default_chunk_size, DEFAULT_CHUNK_SIZE_SM120A)
        self.assertEqual(cfg_5090.default_chunk_size, 64)
        self.assertEqual(cfg_5090.hlx_target_profile, "rtx5090_sm120a")

        cfg_spark = select_silicon_kernel_config(ARCH_DGX_SPARK)
        self.assertEqual(cfg_spark.arch, "sm_121a")
        self.assertEqual(cfg_spark.ptx_version, "8.8")
        self.assertEqual(cfg_spark.default_chunk_size, DEFAULT_CHUNK_SIZE_SM121A)
        self.assertEqual(cfg_spark.default_chunk_size, 32)
        self.assertEqual(cfg_spark.hlx_target_profile, "dgx_spark_sm121a")

        self.assertEqual(select_silicon_kernel_config(compute_capability=(12, 0)).arch, "sm_120a")
        self.assertEqual(select_silicon_kernel_config(compute_capability=(12, 1)).arch, "sm_121a")
        self.assertEqual(default_chunk_size_for_arch("sm_120a"), 64)
        self.assertEqual(default_chunk_size_for_arch("sm_121a"), 32)

        with self.assertRaises(ValueError):
            select_silicon_kernel_config("sm_999")

    def test_dual_os_driver_candidates_windows_and_linux_spark(self) -> None:
        win = get_dual_os_driver_candidates("win32")
        self.assertEqual(win, (("nvcuda.dll", "WinDLL"),))
        lin = get_dual_os_driver_candidates("linux")
        names = [c[0] for c in lin]
        self.assertIn("libcuda.so.1", names)
        self.assertIn("/usr/lib/aarch64-linux-gnu/libcuda.so.1", names)
        self.assertTrue(all(c[1] == "CDLL" for c in lin))

    def test_discover_dual_os_ptxas_linux_venv_layout(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hlx_spark_ptxas_") as td:
            fake_ptxas = (
                Path(td)
                / "lib"
                / "python3.12"
                / "site-packages"
                / "triton"
                / "backends"
                / "nvidia"
                / "bin"
                / "ptxas"
            )
            fake_ptxas.parent.mkdir(parents=True, exist_ok=True)
            fake_ptxas.write_bytes(b"#!/bin/sh\n")
            with mock.patch.dict(os.environ, {"VIRTUAL_ENV": td}, clear=False):
                found = discover_dual_os_ptxas(platform_name="linux")
            self.assertIsNotNone(found)
            self.assertEqual(found, fake_ptxas.resolve())


# ---------------------------------------------------------------------------
# 2. Real `ptxas` Compilation & Zero-Spill Enforcement (`sm_120a` + `sm_121a`)
# ---------------------------------------------------------------------------
class RealPTXASZeroSpillTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hlx_w33b_cubin_")
        self.cache_dir = Path(self._tmp.name)
        self.engine = HLXDeltaNetConv1DEngine(cache_dir=self.cache_dir, arch=ARCH_RTX5090)

    def tearDown(self) -> None:
        self.engine.close()
        self._tmp.cleanup()

    def test_all_three_kernels_compile_zero_spill_on_sm120a_and_sm121a(self) -> None:
        ptxas = discover_dual_os_ptxas()
        self.assertIsNotNone(ptxas, "Real ptxas binary must be discoverable on this machine")

        for arch, expected_ptx in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
            arts = self.engine.compile_all(arch=arch, enforce_zero_spill=True, use_cache=True)
            self.assertEqual(set(arts.keys()), set(BUILTIN_DELTANET_CONV1D_KERNELS))
            for kname, art in arts.items():
                with self.subTest(arch=arch, kernel=kname):
                    self.assertEqual(art.kernel_name, kname)
                    self.assertEqual(art.arch, arch)
                    self.assertEqual(art.ptx_version, expected_ptx)
                    self.assertEqual(art.elf_class, ELFCLASS64)
                    self.assertEqual(art.elf_machine, EM_CUDA)
                    self.assertGreater(art.cubin_size_bytes, 1024)
                    self.assertGreater(art.stats.registers, 0)
                    # Strict zero-spill proof!
                    self.assertTrue(art.stats.zero_spill, f"{kname} ({arch}) spilled: {art.stats}")
                    self.assertEqual(art.stats.lmem_bytes, 0)
                    self.assertEqual(art.stats.stack_frame_bytes, 0)
                    self.assertEqual(art.stats.spill_store_bytes, 0)
                    self.assertEqual(art.stats.spill_load_bytes, 0)
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertTrue(elf["valid"])

    def test_hlx_v3_typechecker_and_dual_arch_report(self) -> None:
        for arch, expected_chunk in ((ARCH_RTX5090, 64), (ARCH_DGX_SPARK, 32)):
            for kname in BUILTIN_DELTANET_CONV1D_KERNELS:
                src = build_hlx_v3_deltanet_conv1d_source(kname, arch=arch)
                self.assertIn(kname, src)
                out_name, ptx_src, proof = emit_hlx_v3_deltanet_conv1d_ptx(src, arch=arch)
                self.assertEqual(out_name, kname)
                self.assertTrue(proof["zero_spill_verified"])
                self.assertEqual(proof["default_chunk_size"], expected_chunk)
                self.assertIn(f".visible .entry {kname}(", ptx_src)

        rep = self.engine.verify_dual_arch_report(archs=(ARCH_RTX5090, ARCH_DGX_SPARK))
        self.assertTrue(rep["all_zero_spill"])
        self.assertIn("sm_120a", rep["archs"])
        self.assertIn("sm_121a", rep["archs"])

    def test_warm_disk_cache_reload_and_tamper_rejection(self) -> None:
        cold = self.engine.compile_kernel("hlx_causal_conv1d_update_silu_f32", arch=ARCH_RTX5090)
        self.assertFalse(cold.cache_hit)
        self.assertIsNotNone(cold.disk_cache_path)

        # Fresh engine instance -> warm L2 disk cache hit
        with HLXDeltaNetConv1DEngine(cache_dir=self.cache_dir, arch=ARCH_RTX5090) as eng2:
            warm = eng2.compile_kernel("hlx_causal_conv1d_update_silu_f32", arch=ARCH_RTX5090)
            self.assertTrue(warm.cache_hit)
            self.assertEqual(warm.cache_layer, "disk")
            self.assertEqual(warm.cubin_sha256, cold.cubin_sha256)
            self.assertLess(warm.elapsed_ms, 50.0)

        # Corrupt disk .cubin -> fail-closed InvalidCubinError
        cubin_path = Path(str(cold.disk_cache_path))
        corrupted = bytearray(cubin_path.read_bytes())
        corrupted[-1] ^= 0xFF
        cubin_path.write_bytes(bytes(corrupted))
        with HLXDeltaNetConv1DEngine(cache_dir=self.cache_dir, arch=ARCH_RTX5090) as eng3:
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel("hlx_causal_conv1d_update_silu_f32", arch=ARCH_RTX5090)

    def test_forced_spill_rejected_fail_closed(self) -> None:
        ptx = emit_deltanet_chunk_prefill_ptx(arch=ARCH_RTX5090)
        with self.assertRaises(PTXZeroSpillViolationError):
            self.engine.assembler.compile_ptx_to_cubin(
                ptx,
                arch=ARCH_RTX5090,
                kernel_name="hlx_deltanet_chunk_prefill_f32",
                enforce_zero_spill=True,
                max_registers=16,
                use_cache=False,
            )

    def test_emit_unknown_kernel_or_arch_raises(self) -> None:
        with self.assertRaises(ValueError):
            emit_deltanet_conv1d_kernel_ptx("not_a_kernel")
        with self.assertRaises(ValueError):
            emit_deltanet_conv1d_kernel_ptx("hlx_causal_conv1d_update_silu_f32", arch="sm_999")
        self.assertIn(".entry hlx_causal_conv1d_update_silu_f32(", emit_causal_conv1d_update_silu_ptx())
        self.assertIn(".entry hlx_causal_conv1d_prefill_silu_f32(", emit_causal_conv1d_prefill_silu_ptx())


# ---------------------------------------------------------------------------
# 3. `causal_conv1d` Update, Prefill, & HF Forward Parity Tests (CPU)
# ---------------------------------------------------------------------------
class CausalConv1DParityTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        self.engine = HLXDeltaNetConv1DEngine()

    def tearDown(self) -> None:
        self.engine.close()

    def test_conv1d_update_k4_and_general_k_with_bias_and_silu(self) -> None:
        for b, d, k, state_len in ((1, 256, 4, 4), (2, 128, 4, 3), (1, 64, 3, 3), (2, 48, 5, 5), (1, 32, 1, 1)):
            for use_bias in (True, False):
                for act in ("silu", "swish", None):
                    with self.subTest(b=b, d=d, k=k, state_len=state_len, bias=use_bias, act=act):
                        x = torch.randn(b, d, 1, dtype=torch.float32)
                        w = torch.randn(d, k, dtype=torch.float32) * 0.25
                        bias = torch.randn(d, dtype=torch.float32) * 0.1 if use_bias else None
                        cs0 = torch.randn(b, d, state_len, dtype=torch.float32)

                        cs_ref = cs0.clone()
                        y_ref = _ref_hf_causal_conv1d_update(x, cs_ref, w, bias=bias, activation=act)

                        cs_hlx = cs0.clone()
                        y_hlx = helix_causal_conv1d_update(
                            x, cs_hlx, w, bias=bias, activation=act, backend="cpu", engine=self.engine
                        )
                        self.assertEqual(tuple(y_hlx.shape), (b, d, 1))
                        self.assertLessEqual((y_hlx - y_ref).abs().max().item(), 1e-6)
                        self.assertLessEqual((cs_hlx - cs_ref).abs().max().item(), 1e-6)

    def test_conv1d_update_2d_input_3d_weight_out_buf_and_bf16(self) -> None:
        b, d, k = 1, 128, 4
        x2d = torch.randn(b, d, dtype=torch.bfloat16)
        w3d = torch.randn(d, 1, k, dtype=torch.bfloat16) * 0.25
        cs_ref = torch.randn(b, d, k, dtype=torch.bfloat16)
        cs_hlx = cs_ref.clone()
        out_buf = torch.empty_like(x2d)

        y_ref = _ref_hf_causal_conv1d_update(x2d, cs_ref, w3d, bias=None, activation="silu")
        y_hlx = helix_causal_conv1d_update(
            x2d, cs_hlx, w3d, bias=None, activation="silu", out=out_buf, backend="cpu", engine=self.engine
        )
        self.assertIs(y_hlx, out_buf)
        self.assertEqual(y_hlx.dtype, torch.bfloat16)
        self.assertLessEqual((y_hlx.float() - y_ref.float()).abs().max().item(), 2e-2)
        self.assertEqual((cs_hlx - cs_ref).abs().max().item(), 0.0)

    def test_conv1d_prefill_matches_step_by_step_update_and_captures_final_state(self) -> None:
        b, d, t_len, k = 2, 128, 37, 4
        x = torch.randn(b, d, t_len, dtype=torch.float32)
        w = torch.randn(d, k, dtype=torch.float32) * 0.2
        bias = torch.randn(d, dtype=torch.float32) * 0.05

        y_pre, fs_k = helix_causal_conv1d_fn(
            x, w, bias=bias, activation="silu", return_final_states=True, backend="cpu", engine=self.engine
        )
        y_ref = _ref_hf_causal_conv1d_fn(x, w, bias=bias, activation="silu")
        self.assertLessEqual((y_pre - y_ref).abs().max().item(), 1e-6)
        self.assertEqual(tuple(fs_k.shape), (b, d, k))
        self.assertEqual((fs_k - x[:, :, -k:]).abs().max().item(), 0.0)

        # Also test trailing K-1 state length capture
        _, fs_km1 = helix_causal_conv1d_fn(
            x, w, bias=bias, activation="silu", return_final_states=True, final_state_len=k - 1,
            backend="cpu", engine=self.engine,
        )
        self.assertEqual(tuple(fs_km1.shape), (b, d, k - 1))
        self.assertEqual((fs_km1 - x[:, :, -(k - 1) :]).abs().max().item(), 0.0)

        # Step-by-step rollout from zero conv_state must match full prefill AND final state!
        cs = torch.zeros(b, d, k, dtype=torch.float32)
        ys = []
        for t in range(t_len):
            ys.append(
                helix_causal_conv1d_update(
                    x[:, :, t : t + 1], cs, w, bias=bias, activation="silu", backend="cpu", engine=self.engine
                )
            )
        y_seq = torch.cat(ys, dim=-1)
        self.assertLessEqual((y_seq - y_pre).abs().max().item(), 1e-6)
        self.assertEqual((cs - fs_k).abs().max().item(), 0.0)

    def test_conv1d_prefill_short_seq_initial_state_alias_and_dilation(self) -> None:
        b, d, k = 1, 64, 4
        w = torch.randn(d, k, dtype=torch.float32) * 0.2
        # T=2 < K=4 -> left-padded zeros in final_state
        x_short = torch.randn(b, d, 2, dtype=torch.float32)
        y_s, fs_s = helix_causal_conv1d_fn(
            x_short, w, activation="silu", return_final_states=True, backend="cpu", engine=self.engine
        )
        y_s_ref = _ref_hf_causal_conv1d_fn(x_short, w, activation="silu")
        self.assertLessEqual((y_s - y_s_ref).abs().max().item(), 1e-6)
        self.assertEqual((fs_s[:, :, :2]).abs().max().item(), 0.0)
        self.assertEqual((fs_s[:, :, 2:] - x_short).abs().max().item(), 0.0)

        # Continuation with initial_states aliasing final_states_out
        x_next = torch.randn(b, d, 5, dtype=torch.float32)
        y_full = _ref_hf_causal_conv1d_fn(torch.cat([x_short, x_next], dim=-1), w, activation="silu")
        cs_alias = fs_s.clone()
        y_cont = helix_causal_conv1d_fn(
            x_next, w, activation="silu", initial_states=cs_alias, final_states_out=cs_alias,
            backend="cpu", engine=self.engine,
        )
        self.assertLessEqual((y_cont - y_full[:, :, 2:]).abs().max().item(), 1e-6)
        self.assertEqual((cs_alias - x_next[:, :, -k:]).abs().max().item(), 0.0)

        # Dilation=2 fallback parity
        x_d = torch.randn(b, d, 16, dtype=torch.float32)
        y_dil = helix_causal_conv1d_fn(x_d, w, activation="silu", dilation=2, backend="cpu", engine=self.engine)
        y_dil_ref = _ref_hf_causal_conv1d_fn(x_d, w, activation="silu", dilation=2)
        self.assertLessEqual((y_dil - y_dil_ref).abs().max().item(), 1e-6)

    def test_conv1d_forward_hf_cache_dropin_and_numpy_fallback(self) -> None:
        class _MiniLinearCache:
            def __init__(self) -> None:
                self.states: dict[tuple[int, int], torch.Tensor] = {}
                self.counts: dict[tuple[int, int], int] = {}

            def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:
                return self.states.get((layer_idx, state_idx))

            def is_recording_past(self, layer_idx: int) -> bool:
                return False

            def increase_count(self, layer_idx: int, state_idx: int = 0) -> None:
                self.counts[(layer_idx, state_idx)] = self.counts.get((layer_idx, state_idx), 0) + 1

            def update_conv_state(
                self, hidden_states: torch.Tensor, layer_idx: int, state_idx: int = 0, conv_kernel_size: int = 4
            ) -> torch.Tensor:
                key = (layer_idx, state_idx)
                prev = self.states.get(key)
                if prev is None:
                    full = hidden_states
                    if full.shape[-1] < conv_kernel_size:
                        full = F.pad(full, (conv_kernel_size - full.shape[-1], 0), value=0.0)
                    self.states[key] = full[:, :, -conv_kernel_size:].clone()
                    return full
                full = torch.cat([prev, hidden_states], dim=-1)
                self.states[key].copy_(full[:, :, -conv_kernel_size:])
                return full

        conv = nn.Conv1d(32, 32, kernel_size=4, groups=32, padding=3, bias=False)
        cache = _MiniLinearCache()
        x_pre = torch.randn(1, 32, 10)
        x_dec = torch.randn(1, 32, 1)

        y_pre = helix_causal_conv1d_forward(conv, x_pre, cache, layer_idx=0, activation="silu", backend="cpu", engine=self.engine)
        y_dec = helix_causal_conv1d_forward(conv, x_dec, cache, layer_idx=0, activation="silu", backend="cpu", engine=self.engine)
        self.assertEqual(cache.counts[(0, 0)], 1)

        y_all = _ref_hf_causal_conv1d_fn(torch.cat([x_pre, x_dec], dim=-1), conv.weight.squeeze(1), activation="silu")
        self.assertLessEqual((y_pre - y_all[:, :, :10]).abs().max().item(), 1e-6)
        self.assertLessEqual((y_dec - y_all[:, :, 10:]).abs().max().item(), 1e-6)

        # Pure NumPy path
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((1, 16, 12)).astype(np.float32)
        w_np = rng.standard_normal((16, 4)).astype(np.float32) * 0.2
        y_np, fs_np = helix_causal_conv1d_fn(x_np, w_np, activation="silu", return_final_states=True, backend="cpu", engine=self.engine)
        y_t, fs_t = helix_causal_conv1d_fn(torch.from_numpy(x_np), torch.from_numpy(w_np), activation="silu", return_final_states=True, backend="cpu", engine=self.engine)
        self.assertLessEqual(float(np.max(np.abs(y_np - y_t.numpy()))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(fs_np - fs_t.numpy()))), 1e-6)

        cs_np = fs_np.copy()
        x1_np = rng.standard_normal((1, 16, 1)).astype(np.float32)
        y1_np = helix_causal_conv1d_update(x1_np, cs_np, w_np, activation="silu", backend="cpu", engine=self.engine)
        cs_t = torch.from_numpy(fs_np.copy())
        y1_t = helix_causal_conv1d_update(torch.from_numpy(x1_np), cs_t, torch.from_numpy(w_np), activation="silu", backend="cpu", engine=self.engine)
        self.assertLessEqual(float(np.max(np.abs(y1_np - y1_t.numpy()))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs(cs_np - cs_t.numpy()))), 1e-6)


# ---------------------------------------------------------------------------
# 4. Chunked Gated-DeltaNet Prefill Parity Tests (CPU & NumPy)
# ---------------------------------------------------------------------------
class ChunkGatedDeltaNetParityTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)
        self.engine = HLXDeltaNetConv1DEngine()

    def tearDown(self) -> None:
        self.engine.close()

    def test_chunk_gated_delta_rule_matches_fp64_recurrent_across_shapes_and_chunks(self) -> None:
        configs = (
            # (B, T, H_k, H_v, D_k, D_v, chunk_size, use_l2norm, has_init)
            (1, 64, 4, 8, 64, 64, 64, True, True),
            (1, 37, 2, 4, 32, 32, 32, True, False),
            (2, 19, 2, 6, 48, 32, 16, False, True),
            (1, 1, 2, 4, 32, 32, 64, True, True),
        )
        for b, t_len, h_k, h_v, d_k, d_v, cs, use_l2, has_init in configs:
            with self.subTest(b=b, t=t_len, hk=h_k, hv=h_v, dk=d_k, dv=d_v, cs=cs, l2=use_l2, init=has_init):
                q = torch.randn(b, t_len, h_k, d_k) * 0.25
                k = torch.randn(b, t_len, h_k, d_k) * 0.25
                v = torch.randn(b, t_len, h_v, d_v) * 0.25
                g = -F.softplus(torch.randn(b, t_len, h_v)) * 0.1
                beta = torch.sigmoid(torch.randn(b, t_len, h_v))
                s0 = torch.randn(b, h_v, d_k, d_v) * 0.05 if has_init else None
                s0_copy = s0.clone() if s0 is not None else None

                y_ref, s_ref = _ref_fp64_recurrent_deltanet(
                    q, k, v, g, beta, initial_state=s0, output_final_state=True, use_qk_l2norm=use_l2
                )
                y_hlx, s_hlx = helix_chunk_gated_delta_rule(
                    q, k, v, g=g, beta=beta, chunk_size=cs, initial_state=s0,
                    output_final_state=True, use_qk_l2norm_in_kernel=use_l2,
                    in_place_state=False, backend="cpu", engine=self.engine,
                )
                self.assertEqual(tuple(y_hlx.shape), (b, t_len, h_v, d_v))
                self.assertIsNotNone(s_hlx)
                self.assertEqual(tuple(s_hlx.shape), (b, h_v, d_k, d_v))
                self.assertLessEqual((y_hlx - y_ref).abs().max().item(), 1e-5)
                self.assertLessEqual((s_hlx - s_ref).abs().max().item(), 1e-5)
                # Verify in_place_state=False did not mutate caller's s0
                if s0 is not None and s0_copy is not None:
                    self.assertEqual((s0 - s0_copy).abs().max().item(), 0.0)

    def test_two_stage_split_in_place_state_and_bhtd_layout(self) -> None:
        b, t1, t2, h_k, h_v, d_k, d_v = 1, 29, 23, 2, 4, 32, 32
        t_tot = t1 + t2
        q = torch.randn(b, t_tot, h_k, d_k) * 0.25
        k = torch.randn(b, t_tot, h_k, d_k) * 0.25
        v = torch.randn(b, t_tot, h_v, d_v) * 0.25
        g = -F.softplus(torch.randn(b, t_tot, h_v)) * 0.1
        beta = torch.sigmoid(torch.randn(b, t_tot, h_v))
        s0 = torch.randn(b, h_v, d_k, d_v) * 0.05

        y_full, s_full = helix_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, chunk_size=32, initial_state=s0.clone(),
            output_final_state=True, use_qk_l2norm_in_kernel=True, backend="cpu", engine=self.engine,
        )

        # Stage 1 + Stage 2 with strictly in-place state update on [B, H, T, D] layout
        s_running = s0.clone()
        y1_bh, s1 = self.engine.run_deltanet_chunk_prefill(
            q[:, :t1].transpose(1, 2).contiguous(),
            k[:, :t1].transpose(1, 2).contiguous(),
            v[:, :t1].transpose(1, 2).contiguous(),
            g[:, :t1].transpose(1, 2).contiguous(),
            beta[:, :t1].transpose(1, 2).contiguous(),
            chunk_size=16,
            initial_state=s_running,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            in_place_state=True,
            layout="bhtd",
            backend="cpu",
        )
        self.assertIs(s1, s_running)
        y2_bh, s2 = self.engine.run_deltanet_chunk_prefill(
            q[:, t1:].transpose(1, 2).contiguous(),
            k[:, t1:].transpose(1, 2).contiguous(),
            v[:, t1:].transpose(1, 2).contiguous(),
            g[:, t1:].transpose(1, 2).contiguous(),
            beta[:, t1:].transpose(1, 2).contiguous(),
            chunk_size=16,
            initial_state=s_running,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            in_place_state=True,
            layout="bhtd",
            backend="cpu",
        )
        self.assertIs(s2, s_running)
        y_joined = torch.cat([y1_bh, y2_bh], dim=2).transpose(1, 2)
        self.assertLessEqual((y_joined - y_full).abs().max().item(), 1e-5)
        self.assertLessEqual((s_running - s_full).abs().max().item(), 1e-5)

    def test_deltanet_bf16_and_numpy_fallback(self) -> None:
        q = torch.randn(1, 16, 2, 32, dtype=torch.bfloat16) * 0.25
        k = torch.randn(1, 16, 2, 32, dtype=torch.bfloat16) * 0.25
        v = torch.randn(1, 16, 4, 32, dtype=torch.bfloat16) * 0.25
        g = -F.softplus(torch.randn(1, 16, 4, dtype=torch.float32)) * 0.1
        beta = torch.sigmoid(torch.randn(1, 16, 4, dtype=torch.bfloat16))
        y_bf, s_bf = helix_chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, chunk_size=16, output_final_state=False,
            use_qk_l2norm_in_kernel=True, backend="cpu", engine=self.engine,
        )
        self.assertEqual(y_bf.dtype, torch.bfloat16)
        self.assertIsNone(s_bf)

        # Pure NumPy fallback
        y_np, s_np = helix_chunk_gated_delta_rule(
            q.float().numpy(), k.float().numpy(), v.float().numpy(),
            g.numpy(), beta.float().numpy(), chunk_size=16,
            output_final_state=True, use_qk_l2norm_in_kernel=True, backend="cpu", engine=self.engine,
        )
        y_ref, s_ref = _ref_fp64_recurrent_deltanet(
            q.float(), k.float(), v.float(), g, beta.float(), output_final_state=True, use_qk_l2norm=True
        )
        self.assertLessEqual(float(np.max(np.abs(y_np - y_ref.numpy()))), 1e-5)
        self.assertLessEqual(float(np.max(np.abs(s_np - s_ref.numpy()))), 1e-5)


# ---------------------------------------------------------------------------
# 5. Dual-OS Mocked CUDA Driver Launch & Fail-Closed Guardrail Tests (0 B VRAM)
# ---------------------------------------------------------------------------
class MockedDualOSDriverLaunchTests(unittest.TestCase):
    def test_cuda_backend_guardrails_fail_closed(self) -> None:
        eng = HLXDeltaNetConv1DEngine()
        try:
            x = torch.randn(1, 32, 1)
            cs = torch.zeros(1, 32, 4)
            w = torch.randn(32, 4)
            with self.assertRaises(ValueError):
                helix_causal_conv1d_update(x, cs, w, backend="cuda", engine=eng)
            with self.assertRaises(ValueError):
                helix_causal_conv1d_update(x, cs, w, activation="relu", backend="cpu", engine=eng)
            with self.assertRaises(ValueError):
                eng.run_deltanet_chunk_prefill(
                    torch.randn(1, 4, 2, 16), torch.randn(1, 4, 2, 16), torch.randn(1, 4, 4, 16),
                    torch.zeros(1, 4, 4), torch.ones(1, 4, 4), layout="invalid", backend="cpu"
                )
        finally:
            eng.close()

    def test_launch_fast_records_exact_geometry_and_stream_without_gpu(self) -> None:
        calls: list[tuple[int, int, int, int, int, int, int, int]] = []

        def fake_cu_launch(fn_h, gx, gy, gz, bx, by, bz, smem, stream_h, params, extra):
            calls.append((fn_h, gx, gy, gz, bx, by, bz, stream_h))
            return CUDA_SUCCESS

        exec_obj = DualOSCUDADriverExecutor()
        exec_obj._driver_probed = True
        exec_obj._driver_initialized = True
        exec_obj._cu_launch_fn = fake_cu_launch

        loaded = LoadedCubinKernel(
            kernel_name="hlx_deltanet_chunk_prefill_f32",
            cubin_sha256="deadbeef",
            arch=ARCH_DGX_SPARK,
            module_handle=0x1000,
            function_handle=0x2000,
            registers=48,
            smem_bytes=13824,
            lmem_bytes=0,
        )
        dummy_arg = ctypes.c_uint32(1)
        ptrs = (ctypes.c_void_p * 1)(ctypes.c_void_p(ctypes.addressof(dummy_arg)))
        exec_obj.launch_fast(loaded, 8, 32, 1, 256, 1, 1, ptrs, 0xCAFE)
        self.assertEqual(loaded.launch_count, 1)
        self.assertEqual(calls, [(0x2000, 8, 32, 1, 256, 1, 1, 0xCAFE)])

        # Error return code raises CUDADriverError
        exec_obj._cu_launch_fn = lambda *a: 700
        with self.assertRaises(CUDADriverError):
            exec_obj.launch_fast(loaded, 1, 1, 1, 32, 1, 1, ptrs, 0)


if __name__ == "__main__":
    unittest.main()
