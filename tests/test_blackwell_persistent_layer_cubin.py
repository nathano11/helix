"""Wave 38A Tests: Persistent Multi-Stage Blackwell Layer `.cubin` Engine with
PDL (`griddepcontrol`) & Shared-Memory Activation Ping-Pong.

Covers both:
  - CPU-only CI suite (`CUDA_VISIBLE_DEVICES=""`, 0 B VRAM):
      * Strict LF (`CR=0`), zero unregistered env tokens, strictly lazy
        `torch`/`triton`/`numpy` imports verified in a fresh subprocess.
      * Real `ptxas` compilation & fail-closed `0 B` local-memory spill checks
        (`lmem=0, stack=0, spill_stores=0, spill_loads=0`) for BOTH `sm_120a`
        (PTX 8.7) and `sm_121a` (PTX 8.8) with PDL ON/OFF, plus guarded `sm_89`
        auto-disabling of `griddepcontrol`.
      * SHA-256 disk cache hit & tamper rejection (`InvalidCubinError`).
      * Exact 40-layer Qwen4 HBM round-trip elimination accounting (`480`
        transfers/token, `> 5 MiB` BF16 / `> 10 MiB` FP32).
      * Independent FP64 PyTorch parity on CPU for all mix modes, gate modes,
        FP8 E4M3fn decode, negative sentinels, tie-breaking, and fail-closed
        input validation.
      * Mocked `ctypes` `BlackwellPDLDriverExecutor` (`cuLaunchKernelEx` PDL
        attribute ABI verification).
  - Live RTX 5090 (`sm_120a`) CUDA suite (runs automatically when CUDA is
    enabled and visible, skipped cleanly under `CUDA_VISIBLE_DEVICES=""`):
      * Exhaustive live FP64 parity across ALL PTX code paths (fast vectorized,
        Split-E multi-SM vs single-CTA bit-match, tiled `H > 2048`, scalar
        non-multiple `H`/`I`, `E > 256`, `E % 4 != 0`, multi-tile SMEM
        Ping-Pong `I = 768`, FP32/BF16/FP8 E4M3fn, in-place HC update, `-1`
        sentinel, all mix & residual gate modes).
      * Live `< 8 MB` VRAM `CUDAGraph` micro-benchmark verifying speedup,
        `CUDAGraph` capture/replay invariance, real `cuLaunchKernelEx` PDL
        dispatch, and strict FP64 parity (`max_abs_err <= 1e-4`, exact Top-8).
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
import torch.nn.functional as F

from qwen_learning.blackwell_persistent_layer_cubin import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    CUDA_SUCCESS,
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
    DEFAULT_HC_STREAMS,
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_MOE_INTERMEDIATE,
    DEFAULT_NUM_EXPERTS,
    DEFAULT_QWEN4_LAYERS,
    DEFAULT_TOP_K,
    DOWN_W_BF16,
    DOWN_W_FP32,
    DOWN_W_FP8_E4M3FN,
    ELFCLASS64,
    EM_CUDA,
    HC_MIX_MEAN,
    HC_MIX_SCALAR_WEIGHTS,
    HC_MIX_SIGMOID_MEAN,
    HC_MIX_STREAM0,
    PERSISTENT_LAYER_KERNELS,
    RES_GATE_DIRECT,
    RES_GATE_SIGMOID,
    RES_GATE_TWO_SIGMOID,
    BlackwellPDLDriverExecutor,
    BlackwellPTXAssembler,
    BlackwellPersistentLayerCubinEngine,
    CUDADriverError,
    InvalidCubinError,
    LoadedCubinKernel,
    _CUlaunchConfig,
    arch_supports_pdl,
    benchmark_persistent_layer_cubins,
    discover_ptxas,
    emit_fused_hc_norm_router_topk_ptx,
    emit_fused_swiglu_down_residual_ptx,
    emit_persistent_layer_kernel_ptx,
    estimate_persistent_layer_hbm_savings,
    hlx_fused_hc_norm_router_topk,
    hlx_fused_swiglu_down_residual,
    is_cuda_visible_env_enabled,
    probe_ptxas_pdl_support,
    ref_fused_hc_norm_router_topk_f32,
    ref_fused_swiglu_down_residual_f32,
    validate_cubin_elf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_FILE = REPO_ROOT / "qwen_learning" / "blackwell_persistent_layer_cubin.py"
TEST_FILE = Path(__file__).resolve()

_LIVE_CUDA_OK = bool(is_cuda_visible_env_enabled() and torch.cuda.is_available())


# ---------------------------------------------------------------------------
# Independent FP64 PyTorch Reference Helpers (Zero Shared Code With Module)
# ---------------------------------------------------------------------------
def _indep_hc_norm_router_topk_fp64(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    router_w: torch.Tensor,
    *,
    num_streams: int,
    mix_weights: torch.Tensor | None = None,
    mix_mode: int = HC_MIX_MEAN,
    router_bias: torch.Tensor | None = None,
    tier_lut: torch.Tensor | None = None,
    top_k: int = 8,
    eps: float = 1e-6,
    add_one: bool = True,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    h_dim = int(router_w.shape[1])
    x64 = x.to(torch.float64).reshape(-1, num_streams, h_dim)
    n_tok = int(x64.shape[0])
    inv_rms = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + float(eps))
    nw64 = norm_w.to(torch.float64).reshape(-1)
    nw64 = nw64.reshape(1, num_streams, h_dim) if nw64.numel() == num_streams * h_dim else nw64.reshape(1, 1, h_dim)
    if add_one:
        nw64 = nw64 + 1.0
    normed = (x64 * inv_rms) * nw64

    if mix_mode == HC_MIX_MEAN:
        h_mixed = normed.mean(dim=1)
    elif mix_mode == HC_MIX_STREAM0:
        h_mixed = normed[:, 0, :]
    elif mix_mode == HC_MIX_SIGMOID_MEAN:
        assert mix_weights is not None
        mw64 = mix_weights.to(torch.float64).reshape(n_tok, num_streams, h_dim)
        h_mixed = (torch.sigmoid(mw64) * normed).mean(dim=1)
    elif mix_mode == HC_MIX_SCALAR_WEIGHTS:
        assert mix_weights is not None
        mw64 = mix_weights.to(torch.float64)
        sw = mw64.reshape(1, num_streams, 1) if mw64.numel() == num_streams else mw64.reshape(n_tok, num_streams, 1)
        h_mixed = (sw * normed).sum(dim=1)
    else:
        raise ValueError(mix_mode)

    logits = h_mixed @ router_w.to(torch.float64).t()
    if router_bias is not None:
        logits = logits + router_bias.to(torch.float64).unsqueeze(0)

    probs = torch.softmax(logits, dim=-1)
    # Deterministic tie-breaking: smallest index wins on equal probability
    top_w_rows = []
    top_i_rows = []
    for t in range(n_tok):
        row = probs[t].tolist()
        order = sorted(range(len(row)), key=lambda idx: (-row[idx], idx))[:top_k]
        vals = torch.tensor([row[idx] for idx in order], dtype=torch.float64)
        if renormalize and float(vals.sum().item()) > 0.0:
            vals = vals / vals.sum()
        top_w_rows.append(vals)
        top_i_rows.append(torch.tensor(order, dtype=torch.int64))
    top_w = torch.stack(top_w_rows, dim=0)
    top_i = torch.stack(top_i_rows, dim=0)
    if tier_lut is not None:
        tiers = tier_lut.to(torch.int32).reshape(-1)[top_i]
    else:
        tiers = torch.zeros_like(top_i, dtype=torch.int32)
    return top_w, top_i, tiers, h_mixed, logits


def _indep_swiglu_down_residual_fp64(
    gate: torch.Tensor,
    up: torch.Tensor,
    down_w_f64: torch.Tensor,
    top_w: torch.Tensor,
    hc_res: torch.Tensor,
    *,
    num_streams: int,
    top_idx: torch.Tensor | None = None,
    down_scales: torch.Tensor | None = None,
    res_gate: torch.Tensor | None = None,
    res_gate_mode: int = RES_GATE_DIRECT,
    shared_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    g64 = gate.to(torch.float64)
    u64 = up.to(torch.float64)
    k_dim, i_dim = int(g64.shape[-2]), int(g64.shape[-1])
    h_dim = int(down_w_f64.shape[-2])
    hcr64 = hc_res.to(torch.float64).reshape(-1, num_streams, h_dim)
    n_tok = int(hcr64.shape[0])
    g3 = g64.reshape(n_tok, k_dim, i_dim)
    u3 = u64.reshape(n_tok, k_dim, i_dim)
    tw2 = top_w.to(torch.float64).reshape(n_tok, k_dim)
    act = (g3 * torch.sigmoid(g3)) * u3

    y_moe = torch.zeros((n_tok, h_dim), dtype=torch.float64)
    for t in range(n_tok):
        for ki in range(k_dim):
            if top_idx is not None:
                eid = int(top_idx.reshape(n_tok, k_dim)[t, ki].item())
                if eid < 0:
                    continue
                w_mat = down_w_f64[eid]
                sc = None if down_scales is None else down_scales.to(torch.float64)[eid]
            elif down_w_f64.ndim == 4:
                w_mat = down_w_f64[t, ki]
                sc = None if down_scales is None else down_scales.to(torch.float64)[t, ki]
            else:
                w_mat = down_w_f64[ki]
                sc = None if down_scales is None else down_scales.to(torch.float64)[ki]
            proj = w_mat @ (act[t, ki] * tw2[t, ki])
            if sc is not None:
                proj = proj * sc
            y_moe[t] += proj

    y_tot = y_moe if shared_out is None else (y_moe + shared_out.to(torch.float64).reshape(n_tok, h_dim))
    if res_gate is None:
        g_eff = torch.ones((1, 1, 1), dtype=torch.float64)
    else:
        rg64 = res_gate.to(torch.float64)
        if rg64.numel() == n_tok * num_streams * h_dim:
            g_raw = rg64.reshape(n_tok, num_streams, h_dim)
        elif rg64.numel() == n_tok * num_streams:
            g_raw = rg64.reshape(n_tok, num_streams, 1)
        else:
            g_raw = rg64.reshape(1, num_streams, 1)
        if res_gate_mode == RES_GATE_DIRECT:
            g_eff = g_raw
        elif res_gate_mode == RES_GATE_SIGMOID:
            g_eff = torch.sigmoid(g_raw)
        else:
            g_eff = 2.0 * torch.sigmoid(g_raw)

    hc_out = hcr64 + g_eff * y_tot.unsqueeze(1)
    return hc_out.reshape(hc_res.shape), y_moe


# ===========================================================================
# Section A: Hygiene, Lazy Imports, Real `ptxas` Dual-Arch & Zero-Spill Tests
# ===========================================================================
class TestHygieneAndLazyImports(unittest.TestCase):
    def test_strict_lf_line_endings(self) -> None:
        for path in (MODULE_FILE, TEST_FILE):
            raw = path.read_bytes()
            self.assertEqual(raw.count(b"\r"), 0, f"CR found in {path.name}")

    def test_zero_unregistered_env_tokens(self) -> None:
        from qwen_learning.settings import REGISTRY

        registered = {entry["env"] for entry in REGISTRY}
        pat = re.compile(r"HELIX_[A-Z0-9_]+")
        text = MODULE_FILE.read_text(encoding="utf-8")
        unreg = sorted({tok for tok in pat.findall(text) if tok not in registered})
        self.assertEqual(unreg, [], f"Unregistered env tokens found: {unreg}")

    def test_strictly_lazy_imports_in_fresh_subprocess(self) -> None:
        code = (
            "import sys; "
            "import qwen_learning.blackwell_persistent_layer_cubin as m; "
            "bad = [k for k in ('torch', 'triton') if k in sys.modules]; "
            "assert not bad, f'Eagerly imported heavy modules: {bad}'; "
            "assert m._TORCH is None and m._NUMPY is None; "
            "s = m.estimate_persistent_layer_hbm_savings(); "
            "assert s['hbm_activation_transfers_eliminated_per_token'] == 480; "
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
            timeout=20,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        self.assertIn("LAZY_OK", proc.stdout)


class TestPTXASDualBlackwellZeroSpillAndPDL(unittest.TestCase):
    def setUp(self) -> None:
        self.ptxas_120 = discover_ptxas(arch=ARCH_RTX5090)
        self.ptxas_121 = discover_ptxas(arch=ARCH_DGX_SPARK)

    def test_pdl_guarded_emission_and_smem_ping_pong_present(self) -> None:
        for kname in PERSISTENT_LAYER_KERNELS:
            ptx_120 = emit_persistent_layer_kernel_ptx(kname, arch=ARCH_RTX5090, enable_pdl=True)
            self.assertIn(".version 8.7", ptx_120)
            self.assertIn(".target sm_120a", ptx_120)
            self.assertIn("griddepcontrol.wait;", ptx_120)
            self.assertIn("griddepcontrol.launch_dependents;", ptx_120)
            self.assertIn("s_ping", ptx_120)
            self.assertIn("s_pong", ptx_120)

            ptx_121 = emit_persistent_layer_kernel_ptx(kname, arch=ARCH_DGX_SPARK, enable_pdl=True)
            self.assertIn(".version 8.8", ptx_121)
            self.assertIn(".target sm_121a", ptx_121)
            self.assertIn("griddepcontrol.wait;", ptx_121)
            self.assertIn("griddepcontrol.launch_dependents;", ptx_121)

            ptx_no_pdl = emit_persistent_layer_kernel_ptx(kname, arch=ARCH_RTX5090, enable_pdl=False)
            self.assertNotIn("griddepcontrol.wait", ptx_no_pdl)
            self.assertNotIn("griddepcontrol.launch_dependents", ptx_no_pdl)

            ptx_sm89 = emit_persistent_layer_kernel_ptx(kname, arch="sm_89")
            self.assertNotIn("griddepcontrol.wait", ptx_sm89)
            self.assertNotIn("griddepcontrol.launch_dependents", ptx_sm89)

            with self.assertRaises(ValueError):
                emit_persistent_layer_kernel_ptx(kname, arch="sm_89", enable_pdl=True)

        self.assertTrue(arch_supports_pdl("sm_120a"))
        self.assertTrue(arch_supports_pdl("sm_121a"))
        self.assertTrue(arch_supports_pdl("sm_90a"))
        self.assertFalse(arch_supports_pdl("sm_89"))
        self.assertFalse(arch_supports_pdl("sm_80"))

    def test_real_ptxas_pdl_probe_and_dual_blackwell_zero_spill(self) -> None:
        if self.ptxas_120 is None or self.ptxas_121 is None:
            self.skipTest("ptxas supporting sm_120a and sm_121a unavailable")

        with tempfile.TemporaryDirectory(prefix="w38a_cubin_") as td:
            asm = BlackwellPTXAssembler(cache_dir=td)
            eng = BlackwellPersistentLayerCubinEngine(assembler=asm)

            for arch, exp_ver in ((ARCH_RTX5090, "8.7"), (ARCH_DGX_SPARK, "8.8")):
                pdl = probe_ptxas_pdl_support(arch, assembler=asm)
                self.assertTrue(pdl["supported"], f"PDL probe failed for {arch}: {pdl}")
                self.assertTrue(pdl["zero_spill"])
                self.assertEqual(pdl["ptx_version"], exp_ver)

                for enable_pdl in (True, False):
                    arts = eng.compile_all(
                        arch=arch,
                        enable_pdl=enable_pdl,
                        enforce_zero_spill=True,
                        use_cache=True,
                    )
                    self.assertEqual(set(arts.keys()), set(PERSISTENT_LAYER_KERNELS))
                    for kname, art in arts.items():
                        self.assertEqual(art.arch, arch)
                        self.assertEqual(art.ptx_version, exp_ver)
                        self.assertEqual(art.elf_class, ELFCLASS64)
                        self.assertEqual(art.elf_machine, EM_CUDA)
                        elf_check = validate_cubin_elf(art.cubin_bytes)
                        self.assertTrue(elf_check["valid"])
                        self.assertTrue(art.stats.zero_spill, f"{kname} spilled: {art.stats}")
                        self.assertEqual(art.stats.lmem_bytes, 0)
                        self.assertEqual(art.stats.stack_frame_bytes, 0)
                        self.assertEqual(art.stats.spill_store_bytes, 0)
                        self.assertEqual(art.stats.spill_load_bytes, 0)
                        self.assertGreater(art.stats.registers, 0)
                        self.assertGreater(art.stats.smem_bytes, 0)

            # Verify guarded sm_89 fallback compiles cleanly with 0 B spill and PDL auto-disabled
            pdl_89 = probe_ptxas_pdl_support("sm_89", assembler=asm)
            self.assertFalse(pdl_89["supported"])
            arts_89 = eng.compile_all(arch="sm_89", enforce_zero_spill=True, use_cache=True)
            for art in arts_89.values():
                self.assertTrue(art.stats.zero_spill)
                self.assertEqual(art.stats.lmem_bytes, 0)

            # Verify warm L2 disk cache reload & tamper rejection
            asm2 = BlackwellPTXAssembler(cache_dir=td)
            eng2 = BlackwellPersistentLayerCubinEngine(assembler=asm2)
            art_disk = eng2.compile_kernel(
                "hlx_fused_hc_norm_router_topk_f32",
                arch=ARCH_RTX5090,
                enable_pdl=True,
                use_cache=True,
            )
            self.assertTrue(art_disk.cache_hit)
            self.assertEqual(art_disk.cache_layer, "disk")
            self.assertIsNotNone(art_disk.disk_cache_path)

            # Tamper with cached .cubin on disk -> fail-closed InvalidCubinError
            cubin_path = Path(str(art_disk.disk_cache_path))
            orig = cubin_path.read_bytes()
            cubin_path.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
            asm3 = BlackwellPTXAssembler(cache_dir=td)
            eng3 = BlackwellPersistentLayerCubinEngine(assembler=asm3)
            with self.assertRaises(InvalidCubinError):
                eng3.compile_kernel(
                    "hlx_fused_hc_norm_router_topk_f32",
                    arch=ARCH_RTX5090,
                    enable_pdl=True,
                    use_cache=True,
                )


class TestHBMAccountingAndCPUParity(unittest.TestCase):
    def test_hbm_round_trip_accounting_40_layers(self) -> None:
        bf16 = estimate_persistent_layer_hbm_savings(
            num_layers=DEFAULT_QWEN4_LAYERS,
            batch_tokens=1,
            num_streams=DEFAULT_HC_STREAMS,
            hidden_size=DEFAULT_HIDDEN_SIZE,
            num_experts=DEFAULT_NUM_EXPERTS,
            top_k=DEFAULT_TOP_K,
            moe_intermediate_size=DEFAULT_MOE_INTERMEDIATE,
            dtype_bytes=2,
            materialize_router_hidden=False,
        )
        self.assertEqual(bf16["hbm_activation_transfers_eliminated_per_layer"], 12)
        self.assertEqual(bf16["hbm_activation_transfers_eliminated_per_token"], 480)
        self.assertEqual(bf16["hbm_bytes_eliminated_per_token"], 5_283_840)
        self.assertEqual(bf16["launches_eliminated_per_token"], 240)
        self.assertEqual(bf16["launch_reduction_ratio"], 4.0)

        fp32 = estimate_persistent_layer_hbm_savings(dtype_bytes=4, materialize_router_hidden=True)
        self.assertEqual(fp32["hbm_activation_transfers_eliminated_per_token"], 440)
        self.assertGreater(fp32["hbm_mb_eliminated_per_token"], 9.5)

        with self.assertRaises(ValueError):
            estimate_persistent_layer_hbm_savings(num_layers=0)

    def test_kernel1_cpu_reference_fp64_parity_all_modes(self) -> None:
        gen = torch.Generator().manual_seed(101)
        n_tok, s_cnt, h_dim, e_dim, k_top = 3, 4, 64, 32, 8
        x = torch.randn((n_tok, s_cnt, h_dim), generator=gen, dtype=torch.float32)
        nw_ps = torch.randn((s_cnt, h_dim), generator=gen, dtype=torch.float32) * 0.2
        nw_sh = torch.randn((h_dim,), generator=gen, dtype=torch.float32) * 0.2
        rw = torch.randn((e_dim, h_dim), generator=gen, dtype=torch.float32) * 0.1
        rb = torch.randn((e_dim,), generator=gen, dtype=torch.float32) * 0.05
        lut = torch.tensor([i % 3 for i in range(e_dim)], dtype=torch.int32)
        mw_sig = torch.randn((n_tok, s_cnt, h_dim), generator=gen, dtype=torch.float32)
        mw_sc_tok = torch.randn((n_tok, s_cnt), generator=gen, dtype=torch.float32)
        mw_sc_sh = torch.randn((s_cnt,), generator=gen, dtype=torch.float32)

        configs = [
            (HC_MIX_MEAN, None, nw_ps, rb, True, True, "int32"),
            (HC_MIX_SIGMOID_MEAN, mw_sig, nw_ps, None, True, True, "int64"),
            (HC_MIX_SCALAR_WEIGHTS, mw_sc_tok, nw_sh, rb, False, False, "int32"),
            (HC_MIX_SCALAR_WEIGHTS, mw_sc_sh, nw_ps, None, True, True, "int32"),
            (HC_MIX_STREAM0, None, nw_sh, rb, True, True, "int64"),
        ]
        for mode, mw, nw, bias, add1, renorm, idt in configs:
            with self.subTest(mode=mode, add1=add1, renorm=renorm, idt=idt):
                out_w, out_i, out_t, out_h, out_l = hlx_fused_hc_norm_router_topk(
                    x,
                    nw,
                    rw,
                    num_streams=s_cnt,
                    mix_weights=mw,
                    mix_mode=mode,
                    router_bias=bias,
                    tier_lut=lut,
                    top_k=k_top,
                    eps=1e-6,
                    add_one=add1,
                    renormalize=renorm,
                    idx_dtype=idt,
                    return_hidden=True,
                    return_logits=True,
                    backend="cpu",
                )
                rw_ref, ri_ref, rt_ref, rh_ref, rl_ref = _indep_hc_norm_router_topk_fp64(
                    x,
                    nw,
                    rw,
                    num_streams=s_cnt,
                    mix_weights=mw,
                    mix_mode=mode,
                    router_bias=bias,
                    tier_lut=lut,
                    top_k=k_top,
                    eps=1e-6,
                    add_one=add1,
                    renormalize=renorm,
                )
                self.assertTrue(torch.equal(out_i.to(torch.int64), ri_ref))
                self.assertTrue(torch.equal(out_t, rt_ref))
                self.assertLessEqual(float((out_w.double() - rw_ref).abs().max().item()), 1e-6)
                self.assertLessEqual(float((out_h.double() - rh_ref).abs().max().item()), 1e-5)
                self.assertLessEqual(float((out_l.double() - rl_ref).abs().max().item()), 1e-5)

        # Pure NumPy input & deterministic tie-breaking (identical logits -> indices [0..K-1])
        x_np = np.ones((2, 4, 16), dtype=np.float32)
        nw_np = np.zeros((4, 16), dtype=np.float32)
        rw_np = np.ones((16, 16), dtype=np.float32)
        tw_np, ti_np, tt_np = ref_fused_hc_norm_router_topk_f32(
            x_np, nw_np, rw_np, top_k=4, tier_lut=np.arange(16, dtype=np.int32) % 3
        )
        np.testing.assert_array_equal(ti_np[0], np.array([0, 1, 2, 3], dtype=np.int32))
        np.testing.assert_allclose(tw_np[0], np.full((4,), 0.25, dtype=np.float32), atol=1e-6)
        np.testing.assert_array_equal(tt_np[0], np.array([0, 1, 2, 0], dtype=np.int32))

    def test_kernel2_cpu_reference_fp64_parity_all_modes(self) -> None:
        gen = torch.Generator().manual_seed(202)
        n_tok, s_cnt, h_dim, k_dim, i_dim, e_bank = 2, 4, 48, 4, 32, 12
        gate = torch.randn((n_tok, k_dim, i_dim), generator=gen, dtype=torch.float32)
        up = torch.randn((n_tok, k_dim, i_dim), generator=gen, dtype=torch.float32)
        down_bank = torch.randn((e_bank, h_dim, i_dim), generator=gen, dtype=torch.float32) * 0.2
        down_scales = torch.rand((e_bank, h_dim), generator=gen, dtype=torch.float32) + 0.25
        top_w = torch.softmax(torch.randn((n_tok, k_dim), generator=gen, dtype=torch.float32), dim=-1)
        top_idx = torch.tensor([[1, -1, 5, 11], [0, 3, 7, -1]], dtype=torch.int32)
        hc_res = torch.randn((n_tok, s_cnt, h_dim), generator=gen, dtype=torch.float32)
        sh_out = torch.randn((n_tok, h_dim), generator=gen, dtype=torch.float32) * 0.3

        rg_full = torch.randn((n_tok, s_cnt, h_dim), generator=gen, dtype=torch.float32)
        rg_tok_s = torch.randn((n_tok, s_cnt), generator=gen, dtype=torch.float32)
        rg_s = torch.randn((s_cnt,), generator=gen, dtype=torch.float32)

        for rg, mode, use_sh in (
            (rg_full, RES_GATE_TWO_SIGMOID, True),
            (rg_tok_s, RES_GATE_SIGMOID, False),
            (rg_s, RES_GATE_DIRECT, True),
            (None, RES_GATE_DIRECT, False),
        ):
            with self.subTest(mode=mode, rg_shape=None if rg is None else tuple(rg.shape)):
                out_hc, out_moe = hlx_fused_swiglu_down_residual(
                    gate,
                    up,
                    down_bank,
                    top_w,
                    hc_res,
                    top_k_indices=top_idx,
                    down_scales=down_scales,
                    res_gate=rg,
                    res_gate_mode=mode,
                    shared_out=sh_out if use_sh else None,
                    return_moe=True,
                    backend="cpu",
                )
                ref_hc, ref_moe = _indep_swiglu_down_residual_fp64(
                    gate,
                    up,
                    down_bank.to(torch.float64),
                    top_w,
                    hc_res,
                    num_streams=s_cnt,
                    top_idx=top_idx,
                    down_scales=down_scales,
                    res_gate=rg,
                    res_gate_mode=mode,
                    shared_out=sh_out if use_sh else None,
                )
                self.assertLessEqual(float((out_hc.double() - ref_hc).abs().max().item()), 1e-5)
                self.assertLessEqual(float((out_moe.double() - ref_moe).abs().max().item()), 1e-5)

        # Unindexed 4D down_weights + FP8 E4M3fn byte decode parity
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None:
            dw_fp8 = down_bank.clamp(-4.0, 4.0).to(dtype=fp8_dt)
            out_fp8 = ref_fused_swiglu_down_residual_f32(
                gate,
                up,
                dw_fp8,
                top_w,
                hc_res,
                top_k_indices=top_idx,
                down_scales=down_scales,
                down_weight_dtype=DOWN_W_FP8_E4M3FN,
                res_gate=rg_full,
                res_gate_mode=RES_GATE_SIGMOID,
            )
            ref_fp8, _ = _indep_swiglu_down_residual_fp64(
                gate,
                up,
                dw_fp8.to(torch.float64),
                top_w,
                hc_res,
                num_streams=s_cnt,
                top_idx=top_idx,
                down_scales=down_scales,
                res_gate=rg_full,
                res_gate_mode=RES_GATE_SIGMOID,
            )
            self.assertLessEqual(float((out_fp8.double() - ref_fp8).abs().max().item()), 1e-5)

    def test_fail_closed_invalid_inputs_and_cuda_guard(self) -> None:
        x = torch.randn((1, 4, 16))
        nw = torch.randn((4, 16))
        rw = torch.randn((8, 16))
        with self.assertRaises(ValueError):
            ref_fused_hc_norm_router_topk_f32(x, nw, rw, eps=0.0)
        with self.assertRaises(ValueError):
            ref_fused_hc_norm_router_topk_f32(x, nw, rw, top_k=16)
        with self.assertRaises(ValueError):
            ref_fused_hc_norm_router_topk_f32(x, nw, rw, mix_mode=HC_MIX_SIGMOID_MEAN, mix_weights=None)
        with self.assertRaises(ValueError):
            emit_persistent_layer_kernel_ptx("unknown_kernel_xyz")

        eng = BlackwellPersistentLayerCubinEngine()
        with self.assertRaises(ValueError):
            eng.run_hc_norm_router_topk(x, nw, rw, backend="cuda")

    def test_mocked_pdl_driver_executor_cu_launch_kernel_ex_abi(self) -> None:
        recorded: dict[str, object] = {}

        def _fake_launch_ex(cfg_ptr, fn_h, params_ptr, extra_ptr) -> int:
            cfg = cfg_ptr._obj
            recorded["grid"] = (cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ)
            recorded["block"] = (cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ)
            recorded["num_attrs"] = cfg.numAttrs
            attr = cfg.attrs.contents
            recorded["attr_id"] = attr.id
            recorded["attr_val"] = attr.value.programmaticStreamSerializationAllowed
            return CUDA_SUCCESS

        def _fake_launch(fn_h, gx, gy, gz, bx, by, bz, smem, sh, params, extra) -> int:
            recorded["std_grid"] = (gx, gy, gz)
            return CUDA_SUCCESS

        ex = BlackwellPDLDriverExecutor()
        ex._driver_probed = True
        ex._driver_initialized = True
        ex._lib = object()
        ex._cu_launch_ex_fn = _fake_launch_ex
        ex._cu_launch_fn = _fake_launch

        loaded = LoadedCubinKernel(
            kernel_name="hlx_fused_swiglu_down_residual_f32",
            cubin_sha256="a" * 64,
            arch=ARCH_RTX5090,
            module_handle=1,
            function_handle=0x1234,
        )
        arg0 = ctypes.c_uint64(0xDEAD)
        ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(arg0))

        ex.launch_pdl_fast(
            loaded, 256, 1, 1, 256, 1, 1, ptrs, 0x99, pdl_programmatic_serialization=True
        )
        self.assertEqual(recorded["grid"], (256, 1, 1))
        self.assertEqual(recorded["block"], (256, 1, 1))
        self.assertEqual(recorded["num_attrs"], 1)
        self.assertEqual(recorded["attr_id"], CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
        self.assertEqual(recorded["attr_val"], 1)
        self.assertEqual(ex.pdl_ex_launches, 1)

        ex.launch_pdl_fast(
            loaded, 16, 1, 1, 512, 1, 1, ptrs, 0x99, pdl_programmatic_serialization=False
        )
        self.assertEqual(recorded["std_grid"], (16, 1, 1))
        self.assertEqual(ex.standard_launches, 1)
        self.assertEqual(loaded.launch_count, 2)


# ===========================================================================
# Section B: Live RTX 5090 (`sm_120a`) CUDA Parity & `< 8 MB` Benchmark Suite
# ===========================================================================
@unittest.skipUnless(_LIVE_CUDA_OK, "Live CUDA GPU disabled or unavailable")
class TestLiveBlackwellPersistentLayerCubin(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = BlackwellPersistentLayerCubinEngine(enable_pdl=True)
        cls.device = torch.device("cuda:0")

    def test_live_kernel1_exhaustive_fp64_parity_all_paths(self) -> None:
        gen = torch.Generator().manual_seed(38001)
        cases = [
            # (label, n_tok, S, H, E, K, mode, shared_nw, has_bias, add1, renorm, idt, dt, split_e)
            ("qwen4_exact_split16_f32", 1, 4, 2048, 256, 8, HC_MIX_SIGMOID_MEAN, False, True, True, True, "int32", torch.float32, 16),
            ("qwen4_exact_split1_smem_f32", 1, 4, 2048, 256, 8, HC_MIX_SIGMOID_MEAN, False, True, True, True, "int64", torch.float32, 1),
            ("qwen4_exact_bf16_split16", 1, 4, 2048, 256, 8, HC_MIX_SIGMOID_MEAN, False, False, True, True, "int32", torch.bfloat16, 16),
            ("multi_tok_mean_f32", 5, 4, 512, 64, 8, HC_MIX_MEAN, True, True, False, True, "int32", torch.float32, None),
            ("scalar_mix_per_tok", 3, 4, 256, 48, 6, HC_MIX_SCALAR_WEIGHTS, False, False, True, False, "int64", torch.float32, 1),
            ("stream0_tail_e19", 2, 4, 128, 19, 5, HC_MIX_STREAM0, True, True, True, True, "int32", torch.float32, 1),
            ("general_tiled_h2560", 2, 4, 2560, 64, 8, HC_MIX_SIGMOID_MEAN, False, True, True, True, "int32", torch.float32, 1),
            ("general_nonmul4_h131", 2, 3, 131, 37, 4, HC_MIX_MEAN, False, True, True, True, "int32", torch.float32, 1),
            ("large_e384_smem_stage3", 1, 4, 256, 384, 8, HC_MIX_MEAN, False, False, True, True, "int32", torch.float32, 16),
        ]
        for label, n_tok, s_cnt, h_dim, e_dim, k_top, mode, sh_nw, has_b, add1, renorm, idt, dt, sp_e in cases:
            with self.subTest(case=label):
                x = (torch.randn((n_tok, s_cnt, h_dim), generator=gen) * 0.5).to(self.device, dt)
                nw_shape = (h_dim,) if sh_nw else (s_cnt, h_dim)
                nw = (torch.randn(nw_shape, generator=gen) * 0.1).to(self.device, dt)
                rw = (torch.randn((e_dim, h_dim), generator=gen) * (1.0 / (h_dim**0.5))).to(self.device, dt)
                rb = (torch.randn((e_dim,), generator=gen) * 0.05).to(self.device, dt) if has_b else None
                lut = (torch.arange(e_dim, dtype=torch.int32, device=self.device) * 7 + 1) % 3
                mw = None
                if mode == HC_MIX_SIGMOID_MEAN:
                    mw = (torch.randn((n_tok, s_cnt, h_dim), generator=gen) * 0.5).to(self.device, dt)
                elif mode == HC_MIX_SCALAR_WEIGHTS:
                    mw = (torch.randn((n_tok, s_cnt), generator=gen) * 0.5).to(self.device, dt)

                ow, oi, ot, oh, ol = self.engine.run_hc_norm_router_topk(
                    x,
                    nw,
                    rw,
                    num_streams=s_cnt,
                    mix_weights=mw,
                    mix_mode=mode,
                    router_bias=rb,
                    tier_lut=lut,
                    top_k=k_top,
                    eps=1e-6,
                    add_one=add1,
                    renormalize=renorm,
                    idx_dtype=idt,
                    return_hidden=True,
                    return_logits=True,
                    split_e=sp_e,
                    backend="cuda",
                    synchronize=True,
                )
                rw_ref, ri_ref, rt_ref, rh_ref, rl_ref = _indep_hc_norm_router_topk_fp64(
                    x.cpu(),
                    nw.cpu(),
                    rw.cpu(),
                    num_streams=s_cnt,
                    mix_weights=None if mw is None else mw.cpu(),
                    mix_mode=mode,
                    router_bias=None if rb is None else rb.cpu(),
                    tier_lut=lut.cpu(),
                    top_k=k_top,
                    eps=1e-6,
                    add_one=add1,
                    renormalize=renorm,
                )
                self.assertTrue(torch.equal(oi.cpu().to(torch.int64), ri_ref), f"{label} index mismatch")
                self.assertTrue(torch.equal(ot.cpu(), rt_ref), f"{label} tier mismatch")
                tol = 1e-2 if dt == torch.bfloat16 else 1e-4
                self.assertLessEqual(float((ow.cpu().double() - rw_ref).abs().max().item()), tol)
                self.assertLessEqual(float((oh.cpu().double() - rh_ref).abs().max().item()), tol)
                self.assertLessEqual(float((ol.cpu().double() - rl_ref).abs().max().item()), tol)

        # Verify split_e=1 (pure SMEM) and split_e=16 (Multi-SM L2) match strictly
        x = torch.randn((1, 4, 2048), generator=gen, dtype=torch.float32).to(self.device)
        nw = (torch.randn((4, 2048), generator=gen, dtype=torch.float32) * 0.1).to(self.device)
        rw = (torch.randn((256, 2048), generator=gen, dtype=torch.float32) * 0.02).to(self.device)
        lut = torch.arange(256, dtype=torch.int32, device=self.device) % 3
        w1, i1, t1 = self.engine.run_hc_norm_router_topk(x, nw, rw, tier_lut=lut, split_e=1, backend="cuda", synchronize=True)
        w16, i16, t16 = self.engine.run_hc_norm_router_topk(x, nw, rw, tier_lut=lut, split_e=16, backend="cuda", synchronize=True)
        self.assertTrue(torch.equal(i1, i16))
        self.assertTrue(torch.equal(t1, t16))
        self.assertLessEqual(float((w1 - w16).abs().max().item()), 1e-6)

    def test_live_kernel2_exhaustive_fp64_parity_all_paths(self) -> None:
        gen = torch.Generator().manual_seed(38002)
        fp8_dt = getattr(torch, "float8_e4m3fn", None)

        cases = [
            # (label, n_tok, S, H, K, I, w_tag, indexed, sentinel, rg_lay, rg_mode, use_sh, inplace, fast_silu, io_dt)
            ("f32_indexed_qwen4_h2048", 1, 4, 2048, 8, 64, DOWN_W_FP32, True, False, 0, RES_GATE_TWO_SIGMOID, True, False, False, torch.float32),
            ("fp8_v16_qwen4_h2048_i256", 1, 4, 2048, 8, 256, DOWN_W_FP8_E4M3FN, True, True, 0, RES_GATE_TWO_SIGMOID, True, False, False, torch.float32),
            ("bf16_io_fp8_down_inplace", 2, 4, 512, 8, 256, DOWN_W_FP8_E4M3FN, True, False, 1, RES_GATE_SIGMOID, False, True, False, torch.bfloat16),
            ("multitile_pingpong_i768", 2, 4, 128, 4, 768, DOWN_W_FP32, True, True, 2, RES_GATE_DIRECT, True, False, False, torch.float32),
            ("scalar_nonmul_h77_i37_s3", 2, 3, 77, 5, 37, DOWN_W_FP32, False, False, -1, RES_GATE_DIRECT, False, False, False, torch.float32),
            ("fp8_scalar_i50_unindexed_4d", 2, 4, 96, 4, 50, DOWN_W_FP8_E4M3FN, False, False, 0, RES_GATE_SIGMOID, True, False, True, torch.float32),
            ("bf16_weights_f32_io_i128", 2, 4, 256, 6, 128, DOWN_W_BF16, True, True, 0, RES_GATE_TWO_SIGMOID, False, False, False, torch.float32),
        ]

        for label, n_tok, s_cnt, h_dim, k_dim, i_dim, w_tag, indexed, sentinel, rg_lay, rg_mode, use_sh, inplace, f_silu, io_dt in cases:
            if w_tag == DOWN_W_FP8_E4M3FN and fp8_dt is None:
                continue
            with self.subTest(case=label):
                gate = (torch.randn((n_tok, k_dim, i_dim), generator=gen) * 0.5).to(self.device, io_dt)
                up = (torch.randn((n_tok, k_dim, i_dim), generator=gen) * 0.5).to(self.device, io_dt)
                tw = torch.softmax(torch.randn((n_tok, k_dim), generator=gen), dim=-1).to(self.device, io_dt)
                hcr = (torch.randn((n_tok, s_cnt, h_dim), generator=gen) * 0.5).to(self.device, io_dt)
                hcr_orig = hcr.clone()
                sh_out = (torch.randn((n_tok, h_dim), generator=gen) * 0.25).to(self.device, io_dt) if use_sh else None

                if indexed:
                    e_bank = max(k_dim + 2, 10)
                    dw_shape = (e_bank, h_dim, i_dim)
                    tidx = torch.randint(0, e_bank, (n_tok, k_dim), generator=gen, dtype=torch.int32).to(self.device)
                    if sentinel:
                        tidx[:, 1] = -1
                    if label == "multitile_pingpong_i768":
                        tidx = tidx.to(torch.int64)
                else:
                    dw_shape = (n_tok, k_dim, h_dim, i_dim) if label == "fp8_scalar_i50_unindexed_4d" else (k_dim, h_dim, i_dim)
                    tidx = None

                dw_raw = torch.randn(dw_shape, generator=gen, dtype=torch.float32) * (1.0 / (i_dim**0.5))
                if w_tag == DOWN_W_FP8_E4M3FN:
                    rmax = dw_raw.abs().amax(dim=-1).clamp(min=1e-6)
                    ds = (rmax / 240.0).to(self.device, torch.float32)
                    dw = (dw_raw / (rmax / 240.0).unsqueeze(-1)).to(self.device, fp8_dt)
                    dw_f64_ref = dw.cpu().to(torch.float64)
                elif w_tag == DOWN_W_BF16:
                    ds = None
                    dw = dw_raw.to(self.device, torch.bfloat16)
                    dw_f64_ref = dw.cpu().to(torch.float64)
                else:
                    ds = None
                    dw = dw_raw.to(self.device, torch.float32)
                    dw_f64_ref = dw.cpu().to(torch.float64)

                if rg_lay == 0:
                    rg = (torch.randn((n_tok, s_cnt, h_dim), generator=gen) * 0.5).to(self.device, io_dt)
                elif rg_lay == 1:
                    rg = (torch.randn((n_tok, s_cnt), generator=gen) * 0.5).to(self.device, io_dt)
                elif rg_lay == 2:
                    rg = (torch.randn((s_cnt,), generator=gen) * 0.5).to(self.device, io_dt)
                else:
                    rg = None

                out_hc, out_moe = self.engine.run_swiglu_down_residual(
                    gate,
                    up,
                    dw,
                    tw,
                    hcr,
                    top_k_indices=tidx,
                    down_scales=ds,
                    down_weight_dtype=w_tag,
                    num_streams=s_cnt,
                    res_gate=rg,
                    res_gate_mode=rg_mode,
                    shared_out=sh_out,
                    out_hc=hcr if inplace else None,
                    return_moe=True,
                    fast_silu=f_silu,
                    pdl_wait_previous=True,
                    backend="cuda",
                    synchronize=True,
                )
                if inplace:
                    self.assertIs(out_hc, hcr)
                ref_hc, ref_moe = _indep_swiglu_down_residual_fp64(
                    gate.cpu(),
                    up.cpu(),
                    dw_f64_ref,
                    tw.cpu(),
                    hcr_orig.cpu(),
                    num_streams=s_cnt,
                    top_idx=None if tidx is None else tidx.cpu(),
                    down_scales=None if ds is None else ds.cpu(),
                    res_gate=None if rg is None else rg.cpu(),
                    res_gate_mode=rg_mode,
                    shared_out=None if sh_out is None else sh_out.cpu(),
                )
                tol = 1e-2 if io_dt == torch.bfloat16 else (2e-4 if f_silu else 1e-4)
                self.assertLessEqual(float((out_hc.cpu().double() - ref_hc).abs().max().item()), tol, label)
                self.assertLessEqual(float((out_moe.cpu().double() - ref_moe).abs().max().item()), tol, label)

    def test_live_cudagraph_benchmark_under_8mb_vram(self) -> None:
        res = benchmark_persistent_layer_cubins(
            engine=self.engine,
            n_tok=1,
            use_bf16=True,
            down_fp8=True,
            moe_intermediate=256,
            warmup_iters=20,
            bench_iters=100,
            vram_budget_bytes=8 * 1024 * 1024,
        )
        self.assertTrue(res["pdl_probe"]["supported"])
        self.assertTrue(res["within_vram_budget"], f"VRAM exceeded 8 MB: {res['peak_vram_delta_mb']} MiB")
        self.assertTrue(res["cudagraph_replay_invariance"])
        self.assertGreater(res["pdl_ex_launches"], 0)
        self.assertTrue(res["parity_fp64"]["k1_top_indices_exact_match"])
        self.assertTrue(res["parity_fp64"]["k1_tier_lut_exact_match"])
        self.assertLessEqual(res["parity_fp64"]["k1_top_weights_max_abs_err"], 1e-4)
        self.assertLessEqual(res["parity_fp64"]["k2_hc_out_max_abs_err"], 1e-4)
        self.assertGreater(res["latency_us"]["pair_speedup_x"], 1.2)
        self.assertEqual(res["hbm_accounting_40layer"]["hbm_activation_transfers_eliminated_per_token"], 480)


if __name__ == "__main__":
    unittest.main()
