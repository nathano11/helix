"""Wave 45D Tests: Blackwell PDL (`griddepcontrol`) Whole-Layer Zero-Bubble Pipeline +
Fused HC-Residual / Qwen4 RMSNorm / Dynamic OCP FP8-E4M3fn `.cubin` Engine
(`sm_120a` RTX 5090 PTX 8.7 + `sm_121a` DGX Spark GB10 PTX 8.8).

Covers BOTH CPU-only CI (`CUDA_VISIBLE_DEVICES=""`, `0 B` GPU VRAM) and live RTX 5090
(`sm_120a`, strictly `< 512 MiB` VRAM):
  1. File hygiene: strict LF (`CR=0`), trailing newline, zero unregistered env tokens,
     and fresh-subprocess + AST check that `torch`, `triton`, `transformers` are NOT
     imported on module load.
  2. Dual-silicon profiles (`sm_120a` RTX 5090 + `sm_121a` DGX Spark GB10), guarded
     `ptxas -v` PDL probe, real ELF64 `EM_CUDA` `.cubin` assembly for BOTH
     `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16` and `hlx_pdl_resid_rmsnorm_fp8quant_bf16`
     with strict `0 B` register spill (`lmem_bytes == 0`, `zero_spill == True`) on BOTH
     `sm_120a` & `sm_121a`, AND verified emission of real `griddepcontrol.wait;` and
     `griddepcontrol.launch_dependents;` instructions.
  3. Driver API `cuLaunchKernelEx` (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`)
     ABI layout & clean fallback to `cuLaunchKernel` when `Ex` is absent or unsupported.
  4. Wave 44D HLX-IR supercompiler recipe export (`export_hlx_ir_recipes()`), E-Graph
     saturation, and exact FP64 IR interpreter equivalence.
  5. Independent naive FP64 ground-truth oracle parity on CPU & live RTX 5090 across
     `M in {1, 4, 8, 16}`, BOTH `zero_centered_gamma in {False, True}`, BF16 (`<= 2e-3`)
     & FP32 (`<= 1e-5`), `100.00%` FP8 byte match on deterministic inputs, odd/large `D`
     (`131`, `512`, `1024`, `2048`, `4096`), shared & per-token `H_res`/`H_post`/`H_pre`,
     identity `H_res=None`, true in-place vs out-of-place (`0.0` diff), and fail-closed
     validation.
  6. `CUDAGraph` 32-step replay invariance with input mutation + output poisoning across
     40 chained layers (`80` sublayer boundaries), live 40-layer RTX 5090 CUDAGraph
     benchmark (`< 512 MiB` VRAM), and `attach_to_qwen4_runtime` + `telemetry()`.
"""
from __future__ import annotations

import ast
import ctypes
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

from qwen_learning.blackwell_pdl_layer_pipeline_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
    ELFCLASS64,
    EM_CUDA,
    FAST_PATH_MAX_D,
    FP8_E4M3_MAX,
    FP8_SCALE_FLOOR,
    HC_NUM_STREAMS,
    MAX_VRAM_BUDGET_BYTES,
    PDL_PIPELINE_KERNELS,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    QWEN4_HIDDEN_SIZE,
    QWEN4_NUM_LAYERS,
    QWEN4_SUBLAYER_BOUNDARIES,
    BlackwellPDLLaunchExecutor,
    BlackwellPDLLayerPipelineEngine,
    LoadedCubinKernel,
    _CUlaunchAttribute,
    _CUlaunchAttributeValue,
    _CUlaunchConfig,
    arch_for_compute_capability,
    arch_supports_pdl,
    attach_to_qwen4_runtime,
    benchmark_40l_pdl_pipeline_cudagraph,
    dequantize_ocp_fp8_e4m3fn_f64,
    detect_blackwell_arch,
    discover_ptxas,
    eager_hc_resid_rmsnorm_fp8quant_torch,
    eager_resid_rmsnorm_fp8quant_torch,
    emit_pdl_pipeline_kernel_ptx,
    export_hlx_ir_recipes,
    get_dual_os_driver_candidates,
    is_cuda_visible_env_enabled,
    probe_ptxas_pdl_support,
    quantize_ocp_fp8_e4m3fn_f64,
    ref_pdl_hc_resid_rmsnorm_fp8quant_f64,
    ref_pdl_resid_rmsnorm_fp8quant_f64,
    select_pdl_silicon_profile,
    validate_cubin_elf,
    verify_ptx_contains_pdl_instructions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_pdl_layer_pipeline_cubin.py"
TEST_FILE = Path(__file__).resolve()
ENV_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


# =============================================================================
# Independent Naive FP64 Ground-Truth Oracles (Zero Shared Code With Module!)
# =============================================================================
def _oracle_e4m3_tables() -> tuple[np.ndarray, np.ndarray]:
    lut = np.empty((256,), dtype=np.float64)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    pos = lut[:127]
    mids = 0.5 * (pos[:-1] + pos[1:])
    return lut, mids


_ORACLE_LUT, _ORACLE_MIDS = _oracle_e4m3_tables()


def _oracle_quant_row_fp8(vec_f64: np.ndarray) -> tuple[np.ndarray, float]:
    amax = float(np.max(np.abs(vec_f64)))
    sc = max(amax / 448.0, 1e-12)
    scaled = vec_f64 / sc
    sign = np.where(np.signbit(scaled), np.uint8(0x80), np.uint8(0x00))
    mag = np.abs(scaled)
    idx = np.searchsorted(_ORACLE_MIDS, mag, side="left")
    tie = (idx < 126) & (mag == _ORACLE_MIDS[np.minimum(idx, 125)]) & ((idx & 1) == 1)
    q = sign | (idx + tie.astype(np.int64)).astype(np.uint8)
    return q, sc


def _oracle_hc_pipeline_f64(
    x_branch: np.ndarray,
    hc_state: np.ndarray,
    h_res: np.ndarray | None,
    h_post: np.ndarray,
    h_pre_next: np.ndarray,
    norm_weight: np.ndarray,
    *,
    eps: float = 1e-6,
    zero_centered_gamma: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xb = np.asarray(x_branch, dtype=np.float64)
    hc = np.asarray(hc_state, dtype=np.float64)
    lead = hc.shape[:-2]
    D = hc.shape[-1]
    N = int(np.prod(lead)) if lead else 1
    xb2 = xb.reshape(N, D)
    hc3 = hc.reshape(N, 4, D)
    w = np.asarray(norm_weight, dtype=np.float64).reshape(D)
    w_eff = (1.0 + w) if zero_centered_gamma else w

    hc_out = np.empty((N, 4, D), dtype=np.float64)
    hn_out = np.empty((N, D), dtype=np.float64)
    q_out = np.empty((N, D), dtype=np.uint8)
    sc_out = np.empty((N,), dtype=np.float64)

    for n in range(N):
        if h_res is None:
            hr = np.eye(4, dtype=np.float64)
        else:
            hr_arr = np.asarray(h_res, dtype=np.float64)
            hr = hr_arr if hr_arr.ndim == 2 else hr_arr.reshape(N, 4, 4)[n]
        hp_arr = np.asarray(h_post, dtype=np.float64)
        hp = hp_arr if hp_arr.ndim == 1 else hp_arr.reshape(N, 4)[n]
        ha_arr = np.asarray(h_pre_next, dtype=np.float64)
        ha = ha_arr if ha_arr.ndim == 1 else ha_arr.reshape(N, 4)[n]

        for s in range(4):
            acc = hp[s] * xb2[n]
            for j in range(4):
                acc = acc + hr[s, j] * hc3[n, j]
            hc_out[n, s] = acc

        h_next = np.zeros((D,), dtype=np.float64)
        for s in range(4):
            h_next = h_next + ha[s] * hc_out[n, s]
        inv_rms = 1.0 / np.sqrt(np.mean(h_next * h_next) + float(eps))
        hn = (h_next * inv_rms) * w_eff
        hn_out[n] = hn
        q_out[n], sc_out[n] = _oracle_quant_row_fp8(hn)

    return (
        hc_out.reshape((*lead, 4, D)),
        hn_out.reshape((*lead, D)),
        q_out.reshape((*lead, D)),
        sc_out.reshape(lead) if lead else sc_out.reshape((1,)),
    )


def _oracle_resid_pipeline_f64(
    x_resid: np.ndarray,
    x_branch: np.ndarray,
    norm_weight: np.ndarray,
    *,
    eps: float = 1e-6,
    zero_centered_gamma: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xr = np.asarray(x_resid, dtype=np.float64)
    xb = np.asarray(x_branch, dtype=np.float64)
    lead = xr.shape[:-1]
    D = xr.shape[-1]
    N = int(np.prod(lead)) if lead else 1
    xr2 = xr.reshape(N, D)
    xb2 = xb.reshape(N, D)
    w = np.asarray(norm_weight, dtype=np.float64).reshape(D)
    w_eff = (1.0 + w) if zero_centered_gamma else w

    r_out = np.empty((N, D), dtype=np.float64)
    hn_out = np.empty((N, D), dtype=np.float64)
    q_out = np.empty((N, D), dtype=np.uint8)
    sc_out = np.empty((N,), dtype=np.float64)

    for n in range(N):
        h = xr2[n] + xb2[n]
        r_out[n] = h
        inv_rms = 1.0 / np.sqrt(np.mean(h * h) + float(eps))
        hn = (h * inv_rms) * w_eff
        hn_out[n] = hn
        q_out[n], sc_out[n] = _oracle_quant_row_fp8(hn)

    return (
        r_out.reshape((*lead, D)),
        hn_out.reshape((*lead, D)),
        q_out.reshape((*lead, D)),
        sc_out.reshape(lead) if lead else sc_out.reshape((1,)),
    )


def _make_deterministic_inputs_np(
    B: int,
    M: int,
    D: int,
    *,
    zero_centered_gamma: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic multi-level inputs covering positive/negative range without FP8 ties."""
    idx_n = np.arange(B * M, dtype=np.int64).reshape(B, M, 1)
    idx_d = np.arange(D, dtype=np.int64).reshape(1, 1, D)
    levels = np.array(
        [-0.40625, -0.28125, -0.15625, -0.0625, 0.09375, 0.21875, 0.34375, 0.46875],
        dtype=np.float32,
    )
    xb = levels[(idx_d * 3 + idx_n * 5) % 8]
    hc = np.stack(
        [levels[(idx_d * (s + 1) + idx_n * (2 * s + 3) + s) % 8] for s in range(4)],
        axis=2,
    )
    h_res = np.array(
        [
            [0.75, 0.125, 0.0625, 0.0625],
            [0.0625, 0.75, 0.125, 0.0625],
            [0.0625, 0.0625, 0.75, 0.125],
            [0.125, 0.0625, 0.0625, 0.75],
        ],
        dtype=np.float32,
    )
    h_post = np.array([0.25, 0.5, 0.125, 0.25], dtype=np.float32)
    h_pre = np.array([0.5, 0.25, 0.125, 0.125], dtype=np.float32)
    w_offs = np.array(
        [-0.0625, -0.03125, 0.0, 0.03125, 0.0625, 0.09375, -0.09375, 0.046875],
        dtype=np.float32,
    )
    base_w = -0.5 if zero_centered_gamma else 0.5
    nw = (base_w + w_offs[np.arange(D) % 8]).astype(np.float32)
    return xb, hc, h_res, h_post, h_pre, nw


def _cuda_live_available() -> bool:
    if not is_cuda_visible_env_enabled():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# =============================================================================
# 1. File Hygiene, Lazy Imports, & Dual-Silicon Profiles
# =============================================================================
class HygieneAndProfileTests(unittest.TestCase):
    def test_lf_line_endings_trailing_newline_and_zero_unregistered_env_tokens(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR byte found in {path.name}")
            self.assertTrue(raw.endswith(b"\n"), f"Missing trailing LF in {path.name}")
        mod_text = MODULE_FILE.read_text(encoding="utf-8")
        tokens = ENV_TOKEN_RE.findall(mod_text)
        self.assertEqual(tokens, [], f"Found unregistered env tokens in module: {tokens}")

    def test_zero_heavy_imports_in_ast_and_fresh_subprocess(self) -> None:
        tree = ast.parse(MODULE_FILE.read_text(encoding="utf-8"))
        forbidden = {"torch", "triton", "transformers", "numpy"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        code = (
            "import json, sys; "
            "import qwen_learning.blackwell_pdl_layer_pipeline_cubin as m; "
            "loaded = [k for k in ('torch', 'triton', 'transformers') if k in sys.modules]; "
            "print(json.dumps({'loaded': loaded, 'arch': m.detect_blackwell_arch()}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["loaded"], [])
        self.assertEqual(payload["arch"], ARCH_RTX5090)

    def test_dual_silicon_profiles_and_arch_mapping(self) -> None:
        self.assertEqual(PROFILE_RTX5090.arch, "sm_120a")
        self.assertEqual(PROFILE_RTX5090.ptx_version, "8.7")
        self.assertEqual(PROFILE_DGX_SPARK.arch, "sm_121a")
        self.assertEqual(PROFILE_DGX_SPARK.ptx_version, "8.8")
        self.assertEqual(arch_for_compute_capability((12, 0)), "sm_120a")
        self.assertEqual(arch_for_compute_capability((12, 1)), "sm_121a")
        self.assertEqual(select_pdl_silicon_profile(compute_capability=(12, 1)), PROFILE_DGX_SPARK)
        self.assertEqual(select_pdl_silicon_profile("gb10"), PROFILE_DGX_SPARK)
        self.assertEqual(select_pdl_silicon_profile("rtx5090"), PROFILE_RTX5090)
        self.assertTrue(arch_supports_pdl("sm_120a"))
        self.assertTrue(arch_supports_pdl("sm_121a"))
        self.assertTrue(arch_supports_pdl("sm_90a"))
        self.assertFalse(arch_supports_pdl("sm_89"))
        self.assertEqual(get_dual_os_driver_candidates("win32")[0][0], "nvcuda.dll")
        self.assertIn("libcuda.so.1", [c[0] for c in get_dual_os_driver_candidates("linux")])


# =============================================================================
# 2. Real `ptxas -v` Zero-Spill Assembly & PDL Instruction Verification
# =============================================================================
class PTXAssemblyAndPDLVerificationTests(unittest.TestCase):
    def test_ptx_contains_real_griddepcontrol_wait_and_launch_dependents(self) -> None:
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            for kname in PDL_PIPELINE_KERNELS:
                ptx = emit_pdl_pipeline_kernel_ptx(kname, arch=arch)
                pdl_check = verify_ptx_contains_pdl_instructions(ptx)
                self.assertTrue(
                    pdl_check["pdl_complete"],
                    f"{kname} ({arch}) missing griddepcontrol instructions: {pdl_check}",
                )
                self.assertGreaterEqual(pdl_check["wait_count"], 1)
                self.assertGreaterEqual(pdl_check["launch_dependents_count"], 1)
                self.assertIn(f".target {arch}", ptx)

        # Older sm_89 must cleanly omit griddepcontrol instructions
        ptx_89 = emit_pdl_pipeline_kernel_ptx(PDL_PIPELINE_KERNELS[0], arch="sm_89")
        pdl_89 = verify_ptx_contains_pdl_instructions(ptx_89)
        self.assertFalse(pdl_89["has_wait"])
        self.assertFalse(pdl_89["has_launch_dependents"])

    def test_real_ptxas_zero_spill_dual_arch_sm120a_and_sm121a(self) -> None:
        if discover_ptxas(arch=ARCH_RTX5090) is None:
            self.skipTest("ptxas not installed on this host")

        eng = BlackwellPDLLayerPipelineEngine(auto_detect=False)
        try:
            for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
                if discover_ptxas(arch=arch) is None:
                    continue
                probe = probe_ptxas_pdl_support(arch=arch, assembler=eng.assembler)
                self.assertTrue(probe["supported"], f"PDL probe failed for {arch}: {probe}")
                self.assertTrue(probe["zero_spill"], f"PDL probe spilled on {arch}: {probe}")

                arts = eng.compile_all(arch=arch, enforce_zero_spill=True, use_cache=False)
                self.assertEqual(set(arts.keys()), set(PDL_PIPELINE_KERNELS))
                for kname, art in arts.items():
                    elf = validate_cubin_elf(art.cubin_bytes)
                    self.assertEqual(elf["elf_class"], ELFCLASS64)
                    self.assertEqual(elf["elf_machine"], EM_CUDA)
                    self.assertEqual(art.stats.lmem_bytes, 0, f"{kname}@{arch} lmem spill!")
                    self.assertEqual(art.stats.stack_frame_bytes, 0, f"{kname}@{arch} stack spill!")
                    self.assertEqual(art.stats.spill_store_bytes, 0, f"{kname}@{arch} spill stores!")
                    self.assertEqual(art.stats.spill_load_bytes, 0, f"{kname}@{arch} spill loads!")
                    self.assertTrue(art.stats.zero_spill, f"{kname}@{arch} zero_spill False!")
                    self.assertGreater(art.stats.registers, 0)
        finally:
            eng.close()


# =============================================================================
# 3. CUDA Driver API `cuLaunchKernelEx` ABI & Clean Fallback Tests (CPU-Safe)
# =============================================================================
class DriverAPIPDLLaunchFallbackTests(unittest.TestCase):
    def test_cuda_launch_config_abi_struct_layout(self) -> None:
        self.assertEqual(CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, 6)
        self.assertEqual(ctypes.sizeof(_CUlaunchAttributeValue), 64)
        self.assertEqual(ctypes.sizeof(_CUlaunchAttribute), 72)
        self.assertEqual(ctypes.sizeof(_CUlaunchConfig), 56)

    def test_launch_ex_and_clean_fallback_to_cu_launch_kernel(self) -> None:
        lk = LoadedCubinKernel(
            kernel_name="hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16",
            cubin_sha256="deadbeef",
            arch=ARCH_RTX5090,
            module_handle=0x1000,
            function_handle=0x2000,
        )
        dummy_arg = ctypes.c_uint64(0)
        param_ptrs = (ctypes.c_void_p * 1)(ctypes.c_void_p(ctypes.addressof(dummy_arg)))

        # Case 1: Driver exposes cuLaunchKernelEx -> uses PDL attribute id=6
        seen_ex: list[dict[str, Any]] = []
        seen_std: list[int] = []

        def _fake_ex(cfg_ptr: Any, fn_h: Any, params: Any, extra: Any) -> int:
            cfg = cfg_ptr._obj
            attr = cfg.attrs[0]
            seen_ex.append(
                {
                    "gridX": cfg.gridDimX,
                    "blockX": cfg.blockDimX,
                    "numAttrs": cfg.numAttrs,
                    "attr_id": attr.id,
                    "pdl_allowed": attr.value.programmaticStreamSerializationAllowed,
                }
            )
            return 0

        def _fake_std(*args: Any) -> int:
            seen_std.append(int(args[1]))
            return 0

        ex1 = BlackwellPDLLaunchExecutor()
        ex1._driver_probed = True
        ex1._driver_initialized = True
        ex1._cu_launch_ex_fn = _fake_ex
        ex1._cu_launch_fn = _fake_std
        mode1 = ex1.launch_pdl(lk, 4, 1, 1, 256, 1, 1, param_ptrs, 0, pdl_programmatic_serialization=True)
        self.assertEqual(mode1, "cuLaunchKernelEx_pdl")
        self.assertEqual(ex1.pdl_ex_launches, 1)
        self.assertEqual(ex1.fallback_launches, 0)
        self.assertEqual(len(seen_ex), 1)
        self.assertEqual(seen_ex[0]["attr_id"], 6)
        self.assertEqual(seen_ex[0]["pdl_allowed"], 1)

        # Case 2: Driver does NOT expose cuLaunchKernelEx -> clean fallback to cuLaunchKernel
        ex2 = BlackwellPDLLaunchExecutor()
        ex2._driver_probed = True
        ex2._driver_initialized = True
        ex2._cu_launch_ex_fn = None
        ex2._cu_launch_fn = _fake_std
        mode2 = ex2.launch_pdl(lk, 8, 1, 1, 256, 1, 1, param_ptrs, 0, pdl_programmatic_serialization=True)
        self.assertEqual(mode2, "cuLaunchKernel_fallback")
        self.assertEqual(ex2.pdl_ex_launches, 0)
        self.assertEqual(ex2.fallback_launches, 1)
        self.assertEqual(seen_std[-1], 8)

        # Case 3: Driver rejects cuLaunchKernelEx (CUDA_ERROR_NOT_SUPPORTED = 801) -> clean fallback!
        def _fake_ex_unsupported(*args: Any) -> int:
            return 801

        ex3 = BlackwellPDLLaunchExecutor()
        ex3._driver_probed = True
        ex3._driver_initialized = True
        ex3._cu_launch_ex_fn = _fake_ex_unsupported
        ex3._cu_launch_fn = _fake_std
        mode3 = ex3.launch_pdl(lk, 16, 1, 1, 256, 1, 1, param_ptrs, 0, pdl_programmatic_serialization=True)
        self.assertEqual(mode3, "cuLaunchKernel_fallback")
        self.assertFalse(ex3.supports_pdl_launch_ex)
        self.assertEqual(ex3.fallback_launches, 1)
        self.assertEqual(seen_std[-1], 16)

        # Case 4: PDL disabled -> standard cuLaunchKernel
        mode4 = ex1.launch_pdl(lk, 2, 1, 1, 256, 1, 1, param_ptrs, 0, pdl_programmatic_serialization=False)
        self.assertEqual(mode4, "cuLaunchKernel")
        self.assertEqual(ex1.standard_launches, 1)


# =============================================================================
# 4. Wave 44D HLX-IR Recipe Export & E-Graph Equivalence Tests
# =============================================================================
class HLXIRRecipeExportTests(unittest.TestCase):
    def test_export_hlx_ir_recipes_parse_optimize_and_match_f64_interpreter(self) -> None:
        from qwen_learning.blackwell_hlx_ir_ptx_supercompiler import (
            interpret_hlx_ir_f64,
            parse_hlx_ir,
        )

        eng = BlackwellPDLLayerPipelineEngine(auto_detect=False)
        try:
            for zcg in (False, True):
                recipes = eng.export_hlx_ir_recipes(
                    dtype="bf16", zero_centered_gamma=zcg, optimize_with_egraph=True
                )
                self.assertEqual(set(recipes.keys()), set(PDL_PIPELINE_KERNELS))
                for kname, rec in recipes.items():
                    self.assertTrue(rec["pdl_enabled"])
                    self.assertEqual(rec["launch_attribute_id"], 6)
                    self.assertEqual(rec["hbm_passes_fast_path"], 1)
                    prog = parse_hlx_ir(rec["hlx_ir_source"])
                    self.assertEqual(prog.name, kname)
                    self.assertEqual(prog.sha256(), rec["hlx_ir_sha256"])
                    self.assertTrue(rec["egraph"]["saturated"])
                    if zcg:
                        self.assertIn(
                            "rmsnorm_qwen4_zero_center_recognize",
                            rec["egraph"]["fired_rules"],
                        )

            # Verify Wave 44D FP64 IR interpreter matches our exact FP64 reference!
            recipes_f32 = export_hlx_ir_recipes(
                dtype="f32", zero_centered_gamma=True, optimize_with_egraph=True
            )
            # 1-stream recipe parity via Wave 44D interpret_hlx_ir_f64
            prog_1s = parse_hlx_ir(recipes_f32["hlx_pdl_resid_rmsnorm_fp8quant_bf16"]["hlx_ir_source"])
            rng = np.random.default_rng(4501)
            xr = rng.standard_normal((4, 64)).astype(np.float32)
            xb = rng.standard_normal((4, 64)).astype(np.float32)
            nw = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
            ir_out = interpret_hlx_ir_f64(prog_1s, {"x_resid": xr, "x_branch": xb, "norm_weight": nw})
            r_ref, hn_ref, q_ref, sc_ref = ref_pdl_resid_rmsnorm_fp8quant_f64(
                xr, xb, nw, zero_centered_gamma=True, emit_fp8=True
            )
            self.assertLessEqual(float(np.max(np.abs(ir_out["resid_out"] - r_ref))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(ir_out["h_norm_out"] - hn_ref))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(ir_out["h_norm_scale"] - sc_ref))), 1e-6)
            self.assertTrue(np.array_equal(ir_out["h_norm_fp8"], q_ref))

            # HC-4 recipe parity via Wave 44D interpret_hlx_ir_f64
            prog_hc = parse_hlx_ir(recipes_f32["hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16"]["hlx_ir_source"])
            xb_hc, hc_hc, h_res, h_post, h_pre, nw_hc = _make_deterministic_inputs_np(
                1, 4, 64, zero_centered_gamma=True
            )
            ir_in: dict[str, Any] = {
                "x_branch": xb_hc.reshape(4, 64),
                "hc0": hc_hc[0, :, 0, :],
                "hc1": hc_hc[0, :, 1, :],
                "hc2": hc_hc[0, :, 2, :],
                "hc3": hc_hc[0, :, 3, :],
                "norm_weight": nw_hc,
            }
            for s in range(4):
                ir_in[f"p{s}"] = np.full((4, 1), h_post[s], dtype=np.float32)
                ir_in[f"a{s}"] = np.full((4, 1), h_pre[s], dtype=np.float32)
                for j in range(4):
                    ir_in[f"r{s}{j}"] = np.full((4, 1), h_res[s, j], dtype=np.float32)
            ir_hc_out = interpret_hlx_ir_f64(prog_hc, ir_in)
            hc_ref, hn_hc_ref, q_hc_ref, sc_hc_ref = ref_pdl_hc_resid_rmsnorm_fp8quant_f64(
                xb_hc.reshape(4, 64),
                hc_hc.reshape(4, 4, 64),
                h_res,
                h_post,
                h_pre,
                nw_hc,
                zero_centered_gamma=True,
                emit_fp8=True,
            )
            for s in range(4):
                self.assertLessEqual(float(np.max(np.abs(ir_hc_out[f"hc_out_{s}"] - hc_ref[:, s, :]))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(ir_hc_out["h_norm_out"] - hn_hc_ref))), 1e-12)
            self.assertTrue(np.array_equal(ir_hc_out["h_norm_fp8"], q_hc_ref))
        finally:
            eng.close()


# =============================================================================
# 5. CPU Reference Parity, Fail-Closed Validation, & Runtime Attachment Tests
# =============================================================================
class CPUReferenceAndAttachmentTests(unittest.TestCase):
    def test_cpu_parity_vs_independent_oracle_all_shapes_and_modes(self) -> None:
        eng = BlackwellPDLLayerPipelineEngine(auto_detect=False)
        try:
            for M in (1, 4, 8, 16):
                for zcg in (False, True):
                    for D in (131, 512, 2048):
                        xb, hc, h_res, h_post, h_pre, nw = _make_deterministic_inputs_np(
                            1, M, D, zero_centered_gamma=zcg
                        )
                        hc_c, hn_c, q_c, sc_c = eng.run_hc_resid_rmsnorm_fp8quant(
                            xb, hc, h_res, h_post, h_pre, nw, zero_centered_gamma=zcg, backend="cpu"
                        )
                        hc_o, hn_o, q_o, sc_o = _oracle_hc_pipeline_f64(
                            xb, hc, h_res, h_post, h_pre, nw, zero_centered_gamma=zcg
                        )
                        self.assertLessEqual(float(np.max(np.abs(hc_c - hc_o))), 1e-6)
                        self.assertLessEqual(float(np.max(np.abs(hn_c - hn_o))), 1e-6)
                        self.assertLessEqual(float(np.max(np.abs(sc_c - sc_o))), 1e-6)
                        self.assertTrue(np.array_equal(q_c, q_o))

                        # 1-stream kernel CPU parity
                        r_c, rhn_c, rq_c, rsc_c = eng.run_resid_rmsnorm_fp8quant(
                            hc[:, :, 0, :], xb, nw, zero_centered_gamma=zcg, backend="cpu"
                        )
                        r_o, rhn_o, rq_o, rsc_o = _oracle_resid_pipeline_f64(
                            hc[:, :, 0, :], xb, nw, zero_centered_gamma=zcg
                        )
                        self.assertLessEqual(float(np.max(np.abs(r_c - r_o))), 1e-6)
                        self.assertLessEqual(float(np.max(np.abs(rhn_c - rhn_o))), 1e-6)
                        self.assertTrue(np.array_equal(rq_c, rq_o))

            # Identity h_res=None + per-token h_res/h_post/h_pre + in-place + emit_fp8=False
            xb, hc, _, _, _, nw = _make_deterministic_inputs_np(2, 4, 64, zero_centered_gamma=True)
            rng = np.random.default_rng(77)
            h_res_pt = rng.normal(0.0, 0.2, size=(2, 4, 4, 4)).astype(np.float32) + np.eye(4, dtype=np.float32)
            h_post_pt = rng.uniform(0.1, 0.5, size=(2, 4, 4)).astype(np.float32)
            h_pre_pt = rng.uniform(0.1, 0.5, size=(2, 4, 4)).astype(np.float32)

            hc_ip = hc.copy()
            hc_out, hn_out = eng.run_hc_resid_rmsnorm_fp8quant(
                xb, hc_ip, h_res_pt, h_post_pt, h_pre_pt, nw, emit_fp8=False, in_place_hc=True, backend="cpu"
            )
            self.assertIs(hc_out, hc_ip)
            hc_o, hn_o, _, _ = _oracle_hc_pipeline_f64(xb, hc, h_res_pt, h_post_pt, h_pre_pt, nw)
            self.assertLessEqual(float(np.max(np.abs(hc_out - hc_o))), 1e-6)
            self.assertLessEqual(float(np.max(np.abs(hn_out - hn_o))), 1e-6)

            # Zero input -> scale floor 1e-12 & exact zeros
            z_q, z_sc = quantize_ocp_fp8_e4m3fn_f64(np.zeros((2, 16), dtype=np.float32))
            self.assertTrue(np.allclose(z_sc, FP8_SCALE_FLOOR))
            self.assertTrue(np.all(z_q == 0))
            dq = dequantize_ocp_fp8_e4m3fn_f64(z_q, z_sc)
            self.assertTrue(np.all(dq == 0.0))
        finally:
            eng.close()

    def test_fail_closed_validation(self) -> None:
        eng = BlackwellPDLLayerPipelineEngine(auto_detect=False)
        try:
            xb = np.zeros((1, 4, 32), dtype=np.float32)
            hc = np.zeros((1, 4, 4, 32), dtype=np.float32)
            w = np.zeros((32,), dtype=np.float32)
            hp = np.ones((4,), dtype=np.float32)

            with self.assertRaises(ValueError):
                eng.run_hc_resid_rmsnorm_fp8quant(xb, hc, None, hp, hp, w, eps=0.0, backend="cpu")
            with self.assertRaises(ValueError):
                eng.run_hc_resid_rmsnorm_fp8quant(xb, hc, None, hp, hp, w, eps=-1e-6, backend="cpu")
            with self.assertRaises(ValueError):
                eng.run_hc_resid_rmsnorm_fp8quant(
                    xb, np.zeros((1, 4, 3, 32), dtype=np.float32), None, hp, hp, w, backend="cpu"
                )
            with self.assertRaises(ValueError):
                eng.run_hc_resid_rmsnorm_fp8quant(
                    xb, hc, None, hp, hp, np.zeros((16,), dtype=np.float32), backend="cpu"
                )
            with self.assertRaises(ValueError):
                eng.run_resid_rmsnorm_fp8quant(xb, np.zeros((1, 2, 32), dtype=np.float32), w, backend="cpu")
            with self.assertRaises(ValueError):
                eng.compile_kernel("nonexistent_kernel")
            with self.assertRaises(ValueError):
                select_pdl_silicon_profile("unknown_gpu_arch_xyz")
            with self.assertRaises(ValueError):
                eng.run_hc_resid_rmsnorm_fp8quant(xb, hc, None, hp, hp, w, backend="cuda")
        finally:
            eng.close()

    def test_attach_to_qwen4_runtime_and_telemetry(self) -> None:
        rt = types.SimpleNamespace(
            device="cpu",
            _hardware_profile={"arch": ARCH_DGX_SPARK},
            text_config=types.SimpleNamespace(
                num_hidden_layers=QWEN4_NUM_LAYERS,
                hidden_size=QWEN4_HIDDEN_SIZE,
                hc_count=HC_NUM_STREAMS,
            ),
            _hc_residual_info={},
        )
        info = attach_to_qwen4_runtime(rt, auto_warmup=False)
        self.assertTrue(info["attached"])
        self.assertEqual(info["arch"], ARCH_DGX_SPARK)
        self.assertTrue(rt._hc_residual_info["pdl_layer_pipeline_attached"])
        self.assertTrue(callable(rt.pdl_hc_resid_rmsnorm_fp8quant))
        self.assertTrue(callable(rt.pdl_resid_rmsnorm_fp8quant))
        self.assertTrue(callable(rt.pdl_export_hlx_ir_recipes))
        self.assertTrue(callable(rt.blackwell_pdl_layer_pipeline_telemetry))

        # Execute through attached runtime hook & verify JSON-serializable telemetry
        xb, hc, h_res, h_post, h_pre, nw = _make_deterministic_inputs_np(1, 2, 64, zero_centered_gamma=True)
        hc_o, hn_o, q_o, sc_o = rt.pdl_hc_resid_rmsnorm_fp8quant(xb, hc, h_res, h_post, h_pre, nw, backend="cpu")
        self.assertEqual(hc_o.shape, (1, 2, 4, 64))
        self.assertEqual(hn_o.shape, (1, 2, 64))
        self.assertEqual(q_o.shape, (1, 2, 64))
        self.assertEqual(sc_o.shape, (1, 2))

        tel = rt.blackwell_pdl_layer_pipeline_telemetry()
        json.dumps(tel)
        self.assertEqual(tel["hc_calls"], 1)
        self.assertEqual(tel["hc_cpu_calls"], 1)
        self.assertEqual(tel["tokens_processed"], 2)

        eng = rt._blackwell_pdl_layer_pipeline
        eng.detach_from_qwen4_runtime(rt)
        self.assertIsNone(rt._blackwell_pdl_layer_pipeline)
        self.assertFalse(rt._hc_residual_info["pdl_layer_pipeline_attached"])

        # Also verify instance-method attachment works cleanly
        info_inst = eng.attach_to_qwen4_runtime(rt, auto_warmup=False)
        self.assertTrue(info_inst["attached"])
        self.assertIs(rt._blackwell_pdl_layer_pipeline, eng)
        eng.detach_from_qwen4_runtime(rt)
        eng.close()


# =============================================================================
# 6. Live RTX 5090 / Blackwell CUDA Proof (`< 512 MiB` VRAM!)
# =============================================================================
@unittest.skipUnless(_cuda_live_available(), "Live CUDA GPU required for Blackwell PDL tests")
class LiveBlackwellPDLCUDATests(unittest.TestCase):
    def setUp(self) -> None:
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self._mem_start = int(torch.cuda.memory_allocated())

    def tearDown(self) -> None:
        import torch

        torch.cuda.synchronize()
        peak_delta = max(0, int(torch.cuda.max_memory_allocated()) - self._mem_start)
        self.assertLess(
            peak_delta,
            MAX_VRAM_BUDGET_BYTES,
            f"Peak VRAM delta {peak_delta / (1024**2):.2f} MiB exceeded 512 MiB cap!",
        )
        gc.collect()
        torch.cuda.empty_cache()

    def test_live_cuda_parity_m1_4_8_16_both_zero_centered_gamma_and_exact_fp8(self) -> None:
        import torch

        dev = torch.device("cuda")
        with BlackwellPDLLayerPipelineEngine(auto_detect=True, pdl_enable=True) as eng:
            for M in (1, 4, 8, 16):
                for zcg in (False, True):
                    xb_np, hc_np, hr_np, hp_np, ha_np, nw_np = _make_deterministic_inputs_np(
                        1, M, QWEN4_HIDDEN_SIZE, zero_centered_gamma=zcg
                    )
                    for dt_name, dt in (("bf16", torch.bfloat16), ("f32", torch.float32)):
                        xb = torch.from_numpy(xb_np).to(device=dev, dtype=dt).contiguous()
                        hc = torch.from_numpy(hc_np).to(device=dev, dtype=dt).contiguous()
                        hr = torch.from_numpy(hr_np).to(device=dev, dtype=torch.float32).contiguous()
                        hp = torch.from_numpy(hp_np).to(device=dev, dtype=torch.float32).contiguous()
                        ha = torch.from_numpy(ha_np).to(device=dev, dtype=torch.float32).contiguous()
                        nw = torch.from_numpy(nw_np).to(device=dev, dtype=dt).contiguous()

                        # Kernel 1: HC-4 PDL fused pipeline
                        hc_g, hn_g, q_g, sc_g = eng.run_hc_resid_rmsnorm_fp8quant(
                            xb,
                            hc,
                            hr,
                            hp,
                            ha,
                            nw,
                            zero_centered_gamma=zcg,
                            emit_fp8=True,
                            backend="cuda",
                            synchronize=True,
                        )
                        hc_pt, hn_pt, q_pt, sc_pt = eager_hc_resid_rmsnorm_fp8quant_torch(
                            xb, hc, hr, hp, ha, nw, zero_centered_gamma=zcg, emit_fp8=True
                        )
                        hc_r, hn_r, q_r, sc_r = ref_pdl_hc_resid_rmsnorm_fp8quant_f64(
                            xb, hc, hr, hp, ha, nw, zero_centered_gamma=zcg, emit_fp8=True
                        )

                        tol = 2e-3 if dt == torch.bfloat16 else 1e-5
                        self.assertLessEqual(
                            float((hc_g.float() - hc_pt.float()).abs().max().item()),
                            tol,
                            f"HC4 hc_out vs PyTorch failed M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertLessEqual(
                            float((hn_g.float() - hn_pt.float()).abs().max().item()),
                            tol,
                            f"HC4 h_norm vs PyTorch failed M={M} zcg={zcg} {dt_name}",
                        )
                        # Exact FP64 cast to target dtype parity
                        hc_r_dt = torch.from_numpy(hc_r).to(dtype=dt).float().numpy()
                        hn_r_dt = torch.from_numpy(hn_r).to(dtype=dt).float().numpy()
                        self.assertLessEqual(
                            float(np.max(np.abs(hc_g.float().cpu().numpy() - hc_r_dt))),
                            tol,
                            f"HC4 hc_out vs FP64 failed M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertLessEqual(
                            float(np.max(np.abs(hn_g.float().cpu().numpy() - hn_r_dt))),
                            tol,
                            f"HC4 h_norm vs FP64 failed M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertLessEqual(float(np.max(np.abs(sc_g.cpu().numpy() - sc_r))), 1e-5)
                        # 100.00% exact FP8 byte match on deterministic inputs!
                        self.assertTrue(
                            np.array_equal(q_g.view(torch.uint8).cpu().numpy(), q_r),
                            f"HC4 FP8 byte mismatch vs FP64 M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertTrue(
                            torch.equal(q_g.view(torch.uint8), q_pt.view(torch.uint8)),
                            f"HC4 FP8 byte mismatch vs PyTorch M={M} zcg={zcg} {dt_name}",
                        )

                        # Kernel 2: Standard 1-stream PDL fused pipeline
                        xr = hc[:, :, 0, :].contiguous()
                        r_g, rhn_g, rq_g, rsc_g = eng.run_resid_rmsnorm_fp8quant(
                            xr,
                            xb,
                            nw,
                            zero_centered_gamma=zcg,
                            emit_fp8=True,
                            backend="cuda",
                            synchronize=True,
                        )
                        r_pt, rhn_pt, rq_pt, rsc_pt = eager_resid_rmsnorm_fp8quant_torch(
                            xr, xb, nw, zero_centered_gamma=zcg, emit_fp8=True
                        )
                        r_r, rhn_r, rq_r, rsc_r = ref_pdl_resid_rmsnorm_fp8quant_f64(
                            xr, xb, nw, zero_centered_gamma=zcg, emit_fp8=True
                        )
                        self.assertLessEqual(
                            float((r_g.float() - r_pt.float()).abs().max().item()),
                            tol,
                            f"1S resid_out vs PyTorch failed M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertLessEqual(
                            float((rhn_g.float() - rhn_pt.float()).abs().max().item()),
                            tol,
                            f"1S h_norm vs PyTorch failed M={M} zcg={zcg} {dt_name}",
                        )
                        r_r_dt = torch.from_numpy(r_r).to(dtype=dt).float().numpy()
                        rhn_r_dt = torch.from_numpy(rhn_r).to(dtype=dt).float().numpy()
                        self.assertLessEqual(
                            float(np.max(np.abs(r_g.float().cpu().numpy() - r_r_dt))),
                            tol,
                            f"1S resid_out vs FP64 failed M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertLessEqual(
                            float(np.max(np.abs(rhn_g.float().cpu().numpy() - rhn_r_dt))),
                            tol,
                            f"1S h_norm vs FP64 failed M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertLessEqual(float(np.max(np.abs(rsc_g.cpu().numpy() - rsc_r))), 1e-5)
                        self.assertTrue(
                            np.array_equal(rq_g.view(torch.uint8).cpu().numpy(), rq_r),
                            f"1S FP8 byte mismatch vs FP64 M={M} zcg={zcg} {dt_name}",
                        )
                        self.assertTrue(
                            torch.equal(rq_g.view(torch.uint8), rq_pt.view(torch.uint8)),
                            f"1S FP8 byte mismatch vs PyTorch M={M} zcg={zcg} {dt_name}",
                        )

            tel = eng.telemetry()
            if tel["supports_pdl_launch_ex"]:
                self.assertGreater(tel["pdl_ex_launches"], 0)

    def test_live_cuda_general_paths_inplace_per_token_and_launch_fallback_parity(self) -> None:
        import torch

        dev = torch.device("cuda")
        g = torch.Generator(device="cpu").manual_seed(4545)

        with (
            BlackwellPDLLayerPipelineEngine(auto_detect=True, pdl_enable=True) as eng_ex,
            BlackwellPDLLayerPipelineEngine(
                auto_detect=True, pdl_enable=True, force_disable_launch_ex=True
            ) as eng_fb,
        ):
            for D in (131, 512, 1024, 2048, 4096):
                xb = (torch.randn((2, 3, D), generator=g) * 0.25).to(device=dev, dtype=torch.bfloat16).contiguous()
                hc = (torch.randn((2, 3, 4, D), generator=g) * 0.25).to(device=dev, dtype=torch.bfloat16).contiguous()
                hr_pt = (
                    0.8 * torch.eye(4).view(1, 1, 4, 4)
                    + 0.2 * torch.softmax(torch.randn((2, 3, 4, 4), generator=g), dim=-1)
                ).to(dev).contiguous()
                hp_pt = torch.sigmoid(torch.randn((2, 3, 4), generator=g)).to(dev).contiguous()
                ha_pt = torch.softmax(torch.randn((2, 3, 4), generator=g), dim=-1).to(dev).contiguous()
                nw = (torch.randn((D,), generator=g) * 0.05).to(device=dev, dtype=torch.float32).contiguous()

                # Out-of-place via cuLaunchKernelEx
                hc_o, hn_o, q_o, sc_o = eng_ex.run_hc_resid_rmsnorm_fp8quant(
                    xb, hc, hr_pt, hp_pt, ha_pt, nw, zero_centered_gamma=True, backend="cuda", synchronize=True
                )
                # True in-place via cuLaunchKernel fallback -> MUST be bit-identical (0.0 diff)!
                hc_ip = hc.clone()
                hc_fb, hn_fb, q_fb, sc_fb = eng_fb.run_hc_resid_rmsnorm_fp8quant(
                    xb,
                    hc_ip,
                    hr_pt,
                    hp_pt,
                    ha_pt,
                    nw,
                    zero_centered_gamma=True,
                    in_place_hc=True,
                    backend="cuda",
                    synchronize=True,
                )
                self.assertIs(hc_fb, hc_ip)
                self.assertEqual(float((hc_o.float() - hc_fb.float()).abs().max().item()), 0.0)
                self.assertEqual(float((hn_o.float() - hn_fb.float()).abs().max().item()), 0.0)
                self.assertEqual(float((sc_o - sc_fb).abs().max().item()), 0.0)
                self.assertTrue(torch.equal(q_o.view(torch.uint8), q_fb.view(torch.uint8)))

                # Verify against PyTorch reference (within 1 BF16 ULP & tiny MAE on random Gaussian inputs)
                hc_pt, hn_pt, _, sc_pt = eager_hc_resid_rmsnorm_fp8quant_torch(
                    xb, hc, hr_pt, hp_pt, ha_pt, nw, zero_centered_gamma=True
                )
                self.assertLessEqual(float((hc_o.float() - hc_pt.float()).abs().max().item()), 1e-2)
                self.assertLessEqual(float((hn_o.float() - hn_pt.float()).abs().max().item()), 1e-2)
                self.assertLessEqual(float((hn_o.float() - hn_pt.float()).abs().mean().item()), 1e-4)
                self.assertLessEqual(float((sc_o - sc_pt).abs().max().item()), 1e-5)

                # Standard 1-stream in-place vs out-of-place across odd/large D
                xr = hc[:, :, 0, :].contiguous()
                r_o, rhn_o, rq_o, rsc_o = eng_ex.run_resid_rmsnorm_fp8quant(
                    xr, xb, nw, zero_centered_gamma=False, backend="cuda", synchronize=True
                )
                xr_ip = xr.clone()
                r_ip, rhn_ip, rq_ip, rsc_ip = eng_fb.run_resid_rmsnorm_fp8quant(
                    xr_ip, xb, nw, zero_centered_gamma=False, in_place_resid=True, backend="cuda", synchronize=True
                )
                self.assertIs(r_ip, xr_ip)
                self.assertEqual(float((r_o.float() - r_ip.float()).abs().max().item()), 0.0)
                self.assertEqual(float((rhn_o.float() - rhn_ip.float()).abs().max().item()), 0.0)
                self.assertTrue(torch.equal(rq_o.view(torch.uint8), rq_ip.view(torch.uint8)))

                # Identity h_res=None + emit_fp8=False
                hc_id, hn_id = eng_ex.run_hc_resid_rmsnorm_fp8quant(
                    xb, hc, None, hp_pt, ha_pt, nw, emit_fp8=False, backend="cuda", synchronize=True
                )
                hc_id_pt, hn_id_pt = eager_hc_resid_rmsnorm_fp8quant_torch(
                    xb, hc, None, hp_pt, ha_pt, nw, emit_fp8=False
                )
                self.assertLessEqual(float((hc_id.float() - hc_id_pt.float()).abs().max().item()), 1e-2)
                self.assertLessEqual(float((hn_id.float() - hn_id_pt.float()).abs().max().item()), 1e-2)
                self.assertLessEqual(float((hn_id.float() - hn_id_pt.float()).abs().mean().item()), 1e-4)

            self.assertGreater(eng_fb.telemetry()["fallback_launches"], 0)
            self.assertEqual(eng_fb.telemetry()["pdl_ex_launches"], 0)

    def test_live_40l_cudagraph_32step_invariance_and_benchmark_under_512mb(self) -> None:
        with BlackwellPDLLayerPipelineEngine(auto_detect=True, pdl_enable=True) as eng:
            rep = benchmark_40l_pdl_pipeline_cudagraph(
                eng,
                batch_size=1,
                seq_m=1,
                hidden_size=QWEN4_HIDDEN_SIZE,
                num_layers=QWEN4_NUM_LAYERS,
                dtype_name="bfloat16",
                zero_centered_gamma=True,
                warmup_iters=6,
                bench_iters=30,
                cudagraph_steps=32,
            )
            self.assertEqual(rep["num_layers"], 40)
            self.assertEqual(rep["sublayer_boundaries"], QWEN4_SUBLAYER_BOUNDARIES)
            self.assertTrue(rep["under_512mb_vram"])
            self.assertLess(rep["peak_vram_mb"], 512.0)
            self.assertEqual(rep["cudagraph_32step_max_diff_hc"], 0.0)
            self.assertEqual(rep["cudagraph_32step_max_diff_hn"], 0.0)
            self.assertEqual(rep["cudagraph_32step_max_diff_scale"], 0.0)
            self.assertEqual(rep["cudagraph_32step_fp8_exact_steps"], 32)
            self.assertGreater(rep["hc4_speedup_pdl_vs_pytorch_x"], 3.0)
            self.assertGreater(rep["resid1s_speedup_pdl_vs_pytorch_x"], 3.0)


if __name__ == "__main__":
    unittest.main()
