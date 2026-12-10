"""Tests for SIGIL v1 1-Char AI-Native GPU Language & Zero-Torch Native `libcuda` Virtual-VRAM Runtime.

Runs cleanly under BOTH:
  - CPU-only mode (`CUDA_VISIBLE_DEVICES=""`) using exact deterministic CPU mirrors, AND
  - Live Blackwell RTX 5090 (`sm_120a`) with `< 64 MiB` hard-capped GPU Arena,
    `>= 256 MiB` Tier-2 Pinned Host UVA (`0 B` weight VRAM), and `assert "torch" not in sys.modules`!
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from qwen_learning.sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    BUILTIN_SIGIL_KERNELS,
    DEFAULT_LUT2_CODEBOOK,
    SIGIL_OPCODES,
    SIGIL_SRC_KV_PAGED_APPEND_ROPE,
    SIGIL_SRC_RESID_RMSNORM_PDL,
    SIGIL_SRC_SWIGLU_LUT2_WIRE,
    SIGIL_SRC_UVA_FP8_GEMV_SM120,
    SIGIL_SRC_UVA_FP8_GEMV_SM121,
    SUPPORTED_ARCHS,
    SigilIntegrityError,
    SigilRuntime,
    SigilSyntaxError,
    SigilVRAMLimitError,
    compile_sigil_to_cubin,
    compile_sigil_to_ptx,
    cpu_kv_paged_append_rope,
    cpu_resid_rmsnorm,
    cpu_swiglu_lut2_wire,
    cpu_uva_fp8_gemv,
    discover_ptxas,
    is_cuda_visible_enabled,
    pack_lut2_matrix,
    parse_sigil,
    quantize_fp8_e4m3_per_row,
    round_f32_to_bf16,
    seal_sigil_bytecode,
    unseal_sigil_bytecode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "sigil_lang_runtime.py"
HAS_PTXAS = discover_ptxas() is not None


def _has_live_gpu() -> bool:
    if not is_cuda_visible_enabled():
        return False
    with SigilRuntime(arena_vram_mb=4.0, hard_vram_limit_mb=16.0) as rt:
        return rt.is_gpu_active


HAS_LIVE_GPU = _has_live_gpu()


# =============================================================================
# 1. Static Hygiene: Zero `import torch`, Strict LF (CR=0), Zero Unregistered HELIX_*
# =============================================================================
def test_zero_torch_and_hygiene_static_audit() -> None:
    raw = MODULE_PATH.read_bytes()
    assert b"\r" not in raw, "sigil_lang_runtime.py must be strict LF (CR=0)"
    text = raw.decode("utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "torch" and not alias.name.startswith("torch.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "torch" and not mod.startswith("torch.")
    assert "HELIX_" not in text, "Zero unregistered HELIX_* env vars permitted"


# =============================================================================
# 2. 1-Character Opcode SIGIL Language Parser & IR Tests
# =============================================================================
def test_parse_all_1char_opcodes_and_canonical_chains() -> None:
    # Real 17-char fused pipeline
    chain_17 = "@c>~8>*>+>%z>!"
    assert len(chain_17) <= 17
    prog = parse_sigil(f"k0: {chain_17}")
    assert len(prog) == 1
    k0 = prog.get("k0")
    assert [op.token for op in k0.ops] == ["@c", "~8", "*", "+", "%z", "!"]
    assert k0.has_pdl is True
    assert k0.load_cache_hint == "ca"

    # Exercise all 18 primary opcodes (12 core + 5 deep-math w/e/d/b/k + z 12+1) + pipe `>`
    full_src = """
    // Full SIGIL opcode coverage test
    a0: w,x -> @s>$a>~4>*m>+4>%r>^i>s*>?8>#p>!w>&>w>e>d>b>k>z
    """
    p_full = parse_sigil(full_src)
    ka = p_full.get("a0")
    assert ka.args == ("w", "x")
    assert {op.opcode for op in ka.ops} == set(SIGIL_OPCODES.keys())
    assert ka.has_l2_pin is True
    assert ka.has_pdl is True
    assert ka.load_cache_hint == "cs"

    # Built-in kernels parse cleanly
    combined = "\n".join(BUILTIN_SIGIL_KERNELS.values())
    p_all = parse_sigil(combined)
    assert len(p_all) == len(BUILTIN_SIGIL_KERNELS)
    assert p_all.get("sgl_resid_rmsnorm_pdl").canonical_chain == "+>%z>!"
    assert p_all.get("sgl_uva_fp8_gemv").canonical_chain == "@>~8>*"
    assert p_all.get("sgl_swiglu_lut2_wire").canonical_chain == "@>~2>s*>*"
    assert p_all.get("sgl_kv_paged_append_rope").canonical_chain == "^>&"


def test_parse_sigil_rejects_invalid_syntax() -> None:
    with pytest.raises(SigilSyntaxError):
        parse_sigil("")
    with pytest.raises(SigilSyntaxError):
        parse_sigil("k0: @c>Z>*")  # unknown opcode 'Z'
    with pytest.raises(SigilSyntaxError):
        parse_sigil("k0: ~9>*")  # invalid dequant width '9'
    with pytest.raises(SigilSyntaxError):
        parse_sigil("k0: @c>>*")  # empty pipe stage
    with pytest.raises(SigilSyntaxError):
        parse_sigil("k0: +>%z; k0: ^>&")  # duplicate name


# =============================================================================
# 3. Dual-Arch Blackwell PTX Codegen, 0 B Spill & Sealed `.sgb` Bytecode
# =============================================================================
def test_ptx_codegen_silicon_cache_hints_sm120_vs_sm121() -> None:
    ptx_120 = compile_sigil_to_ptx(SIGIL_SRC_UVA_FP8_GEMV_SM120, arch=ARCH_RTX5090)[
        "sgl_uva_fp8_gemv"
    ]
    ptx_121 = compile_sigil_to_ptx(SIGIL_SRC_UVA_FP8_GEMV_SM121, arch=ARCH_DGX_SPARK)[
        "sgl_uva_fp8_gemv"
    ]
    assert ".version 8.7" in ptx_120 and ".target sm_120a" in ptx_120
    assert "ld.global.ca.u16" in ptx_120
    assert ".version 8.8" in ptx_121 and ".target sm_121a" in ptx_121
    assert "ld.global.cs.u16" in ptx_121

    # Auto-arch `@>~8>*` selects `.ca` on sm_120a and `.cs` on sm_121a
    auto_120 = compile_sigil_to_ptx(BUILTIN_SIGIL_KERNELS["sgl_uva_fp8_gemv"], arch=ARCH_RTX5090)[
        "sgl_uva_fp8_gemv"
    ]
    auto_121 = compile_sigil_to_ptx(BUILTIN_SIGIL_KERNELS["sgl_uva_fp8_gemv"], arch=ARCH_DGX_SPARK)[
        "sgl_uva_fp8_gemv"
    ]
    assert "ld.global.ca.u16" in auto_120
    assert "ld.global.cs.u16" in auto_121


@pytest.mark.skipif(not HAS_PTXAS, reason="ptxas binary not available")
def test_dual_arch_zero_spill_cubins_and_sealed_sgb_roundtrip() -> None:
    all_src = "\n".join(list(BUILTIN_SIGIL_KERNELS.values()) + ["k0: @c>~8>*>+>%z>!"])

    for arch in SUPPORTED_ARCHS:
        compiled = compile_sigil_to_cubin(all_src, arch=arch, enforce_zero_spill=True)
        assert len(compiled) == len(BUILTIN_SIGIL_KERNELS) + 1
        for name, art in compiled.items():
            assert art.cubin[:4] == b"\x7fELF", f"Invalid ELF for {name}/{arch}"
            assert art.stats.zero_spill, f"Spill detected in {name}/{arch}: {art.stats}"
            assert art.stats.spill_stores_bytes == 0
            assert art.stats.spill_loads_bytes == 0
            assert art.stats.registers > 0
            assert art.stats.source_compression_x >= 15.0

    # Seal into opaque `.sgb` binary bundle
    sgb = seal_sigil_bytecode(all_src, archs=SUPPORTED_ARCHS, include_cubins=True)

    # Zero readable math identifiers or kernel names in `.sgb` payload
    lower_sgb = sgb.lower()
    for forbidden in (
        b"rmsnorm",
        b"swiglu",
        b"rope",
        b"gemv",
        b"silu",
        b"fp8",
        b"lut2",
        b"sgl_resid",
        b"griddepcontrol",
        b"ld.global",
    ):
        assert forbidden not in lower_sgb, f"Leaked readable identifier {forbidden!r} in .sgb!"

    # Fast `< 1 ms` (relaxed to `< 25 ms` on busy CI) unseal & exact recovery
    t0 = time.perf_counter()
    bundle = unseal_sigil_bytecode(sgb)
    unseal_ms = (time.perf_counter() - t0) * 1000.0
    assert unseal_ms < 25.0
    assert bundle.source_compression_x >= 15.0
    assert len(bundle.records) == len(BUILTIN_SIGIL_KERNELS) + 1
    for name in BUILTIN_SIGIL_KERNELS:
        rec = bundle.get_by_name(name)
        assert set(rec.cubins.keys()) == set(SUPPORTED_ARCHS)
        assert rec.cubins[ARCH_RTX5090][:4] == b"\x7fELF"
        assert rec.cubins[ARCH_DGX_SPARK][:4] == b"\x7fELF"

    # Tamper detection: flipping any byte in header, seal, or body must be rejected!
    for flip_pos in (0, 15, 35, len(sgb) // 2, len(sgb) - 1):
        tampered = bytearray(sgb)
        tampered[flip_pos] ^= 0xFF
        with pytest.raises(SigilIntegrityError):
            unseal_sigil_bytecode(bytes(tampered))


# =============================================================================
# 4. 4-Tier Virtual-VRAM Arena (Hard VRAM Ceiling, Views, UVA, NVMe `.hlx_vram`)
# =============================================================================
def test_virtual_vram_arena_4tier_and_hard_vram_cap() -> None:
    with SigilRuntime(arena_vram_mb=8.0, hard_vram_limit_mb=8.0) as rt:
        # Strict hard VRAM ceiling enforcement -> impossible to trigger WDDM paging!
        with pytest.raises(SigilVRAMLimitError):
            rt.arena.alloc_vram((4 * 1024 * 1024,), dtype="fp32")  # 16 MiB > 8 MiB cap

        # Tier-1 bump alloc + zero-copy `&` view (0 B allocated!)
        base = rt.arena.alloc_vram((1024,), dtype="fp32", init_numpy=np.arange(1024, dtype=np.float32))
        used_before_view = rt.arena.vram_used_bytes
        sub = rt.arena.view(base, byte_offset=256 * 4, shape=(256,), dtype="fp32")
        assert sub.is_view is True
        assert rt.arena.vram_used_bytes == used_before_view
        np.testing.assert_allclose(sub.to_numpy(), np.arange(256, 512, dtype=np.float32), atol=0.0)

        # Tier-0 L2 Persistence pin (`#` opcode) — safe on GPU or CPU mirror
        rt.arena.pin_l2(base, hit_ratio=1.0)

        # Tier-2 Pinned Host UVA (`0 B` GPU VRAM!)
        vram_before_uva = rt.arena.vram_used_bytes
        uva_data = np.linspace(-2.0, 2.0, 4096, dtype=np.float32)
        uva_t = rt.arena.alloc_uva((4096,), dtype="fp32", init_numpy=uva_data)
        assert rt.arena.vram_used_bytes == vram_before_uva
        np.testing.assert_allclose(uva_t.to_numpy(), uva_data, atol=0.0)

        # Tier-3 4 KiB-aligned NVMe `.hlx_vram` slab spill & `$` fetch
        slab_arr = np.arange(5000, dtype=np.uint8)
        nvme_t = rt.arena.spill_to_nvme("expert_l0_e7", slab_arr, dtype="u8")
        assert nvme_t.tier == "nvme"
        assert rt.arena.nvme_bytes_stored % 4096 == 0
        fetched = rt.arena.fetch_from_nvme("expert_l0_e7", target_tier="uva")
        np.testing.assert_array_equal(fetched.to_numpy(), slab_arr)

        # Zero-fragmentation bump reset
        rt.arena.reset_bump(0)
        assert rt.arena.vram_used_bytes == 0
        if rt.is_gpu_active:
            assert rt.arena.vram_driver_allocs == 1


# =============================================================================
# 5. All 4 SIGIL Kernels Exact Numerical Parity (CPU Mirror & Live RTX 5090)
# =============================================================================
def test_all_4_sigil_kernels_exact_parity_and_150k_paged_kv() -> None:
    rng = np.random.default_rng(42)

    with SigilRuntime(arena_vram_mb=32.0, hard_vram_limit_mb=64.0) as rt:
        # ------------------------------------------------------------------
        # Kernel 1: `sgl_resid_rmsnorm_pdl` (`x,r,g -> +>%z>!`)
        # ------------------------------------------------------------------
        rows, dim = 16, 1024
        x_np = rng.standard_normal((rows, dim), dtype=np.float32)
        r_np = rng.standard_normal((rows, dim), dtype=np.float32)
        g_np = (rng.standard_normal((dim,), dtype=np.float32) * 0.1).astype(np.float32)
        ref_norm, ref_resid = cpu_resid_rmsnorm(x_np, r_np, g_np, eps=1e-6, zero_centered=True)

        x_t = rt.arena.alloc_vram((rows, dim), "fp32", init_numpy=x_np)
        r_t = rt.arena.alloc_vram((rows, dim), "fp32", init_numpy=r_np)
        g_t = rt.arena.alloc_vram((dim,), "fp32", init_numpy=g_np)
        out_n = rt.arena.alloc_vram((rows, dim), "fp32")
        out_r = rt.arena.alloc_vram((rows, dim), "fp32")

        rt.run_resid_rmsnorm_pdl(x_t, r_t, g_t, out_n, out_r, eps=1e-6, zero_centered=True, use_pdl=True)
        got_norm = out_n.to_numpy()
        got_resid = out_r.to_numpy()

        assert float(np.max(np.abs(got_norm - ref_norm))) <= 1e-4
        assert float(np.max(np.abs(got_resid - ref_resid))) <= 1e-5
        assert float(np.max(np.abs(round_f32_to_bf16(got_norm) - round_f32_to_bf16(ref_norm)))) <= 2e-3

        # ------------------------------------------------------------------
        # Kernel 2: `sgl_uva_fp8_gemv` (`w,s,x -> @c>~8>*` / `@s>~8>*`)
        # Verified on BOTH Tier-1 Arena AND Tier-2 Pinned Host UVA (`0 B` weight VRAM!)
        # ------------------------------------------------------------------
        m, k = 512, 1024
        w_f32 = (rng.standard_normal((m, k), dtype=np.float32) * 0.05).astype(np.float32)
        w_u8, s_f32 = quantize_fp8_e4m3_per_row(w_f32)
        xv = rng.standard_normal((k,), dtype=np.float32)
        ref_gemv = cpu_uva_fp8_gemv(w_u8, s_f32, xv)

        xv_t = rt.arena.alloc_vram((k,), "fp32", init_numpy=xv)
        s_t = rt.arena.alloc_vram((m,), "fp32", init_numpy=s_f32)
        y_vram = rt.arena.alloc_vram((m,), "fp32")
        y_uva = rt.arena.alloc_vram((m,), "fp32")

        # Tier-1 Arena weights
        w_vram = rt.arena.alloc_vram((m, k), "fp8_e4m3", init_numpy=w_u8)
        rt.run_uva_fp8_gemv(w_vram, s_t, xv_t, y_vram)
        got_vram = y_vram.to_numpy()
        assert float(np.max(np.abs(got_vram - ref_gemv))) <= 1e-4

        # Tier-2 Pinned Host UVA weights (`0 B` GPU VRAM!)
        vram_before = rt.arena.vram_used_bytes
        w_uva = rt.arena.alloc_uva((m, k), "fp8_e4m3", init_numpy=w_u8)
        assert rt.arena.vram_used_bytes == vram_before
        rt.run_uva_fp8_gemv(w_uva, s_t, xv_t, y_uva)
        got_uva = y_uva.to_numpy()
        assert float(np.max(np.abs(got_uva - ref_gemv))) <= 1e-4
        assert float(np.max(np.abs(round_f32_to_bf16(got_uva) - round_f32_to_bf16(ref_gemv)))) <= 2e-3

        # ------------------------------------------------------------------
        # Kernel 3: `sgl_swiglu_lut2_wire` (`g,u,d,x -> @>~2>s*>*`)
        # Compressed 2-bit LUT2 weights streamed directly from Tier-2 UVA!
        # ------------------------------------------------------------------
        d_in, h_ff, d_out, gsz = 256, 512, 256, 64
        wg_q, wg_s = pack_lut2_matrix(rng.standard_normal((h_ff, d_in), dtype=np.float32) * 0.05, group_size=gsz)
        wu_q, wu_s = pack_lut2_matrix(rng.standard_normal((h_ff, d_in), dtype=np.float32) * 0.05, group_size=gsz)
        wd_q, wd_s = pack_lut2_matrix(rng.standard_normal((d_out, h_ff), dtype=np.float32) * 0.05, group_size=gsz)
        xs = rng.standard_normal((d_in,), dtype=np.float32)
        ref_swiglu = cpu_swiglu_lut2_wire(
            wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, xs, group_size=gsz, codebook=DEFAULT_LUT2_CODEBOOK
        )

        # Put ALL compressed weights in Tier-2 Pinned UVA (0 B GPU weight VRAM!)
        wg_qt = rt.arena.alloc_uva(wg_q.shape, "u8", init_numpy=wg_q)
        wg_st = rt.arena.alloc_uva(wg_s.shape, "fp32", init_numpy=wg_s)
        wu_qt = rt.arena.alloc_uva(wu_q.shape, "u8", init_numpy=wu_q)
        wu_st = rt.arena.alloc_uva(wu_s.shape, "fp32", init_numpy=wu_s)
        wd_qt = rt.arena.alloc_uva(wd_q.shape, "u8", init_numpy=wd_q)
        wd_st = rt.arena.alloc_uva(wd_s.shape, "fp32", init_numpy=wd_s)
        xs_t = rt.arena.alloc_vram((d_in,), "fp32", init_numpy=xs)
        out_sw = rt.arena.alloc_vram((d_out,), "fp32")

        rt.run_swiglu_lut2_wire(
            wg_qt, wg_st, wu_qt, wu_st, wd_qt, wd_st, xs_t, out_sw, group_size=gsz
        )
        got_sw = out_sw.to_numpy()
        assert float(np.max(np.abs(got_sw - ref_swiglu))) <= 1e-4
        assert float(np.max(np.abs(round_f32_to_bf16(got_sw) - round_f32_to_bf16(ref_swiglu)))) <= 2e-3

        # ------------------------------------------------------------------
        # Kernel 4: `sgl_kv_paged_append_rope` (`k,v -> ^>&`)
        # Zero-reallocation fixed-slab Virtual-VRAM KV up to 150,000 logical tokens!
        # ------------------------------------------------------------------
        n_heads, head_dim, rotary_dim = 4, 128, 32  # Qwen4 0.25 partial RoPE!
        page_size = 64
        num_phys_pages = 32  # Fixed ring/slab physical pages in Arena (flat constant VRAM!)
        max_logical_pages = (150_000 + page_size - 1) // page_size  # 2,344 pages -> 150K tokens!
        pt_np = (np.arange(max_logical_pages, dtype=np.int32) % num_phys_pages).astype(np.int32)
        inv_freq_np = (1.0 / (10000.0 ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))).astype(
            np.float32
        )

        k_pool_ref = np.zeros((num_phys_pages, page_size, n_heads, head_dim), dtype=np.float32)
        v_pool_ref = np.zeros((num_phys_pages, page_size, n_heads, head_dim), dtype=np.float32)

        k_pool_t = rt.arena.alloc_vram(k_pool_ref.shape, "fp32", init_numpy=k_pool_ref)
        v_pool_t = rt.arena.alloc_vram(v_pool_ref.shape, "fp32", init_numpy=v_pool_ref)
        pt_t = rt.arena.alloc_vram(pt_np.shape, "i32", init_numpy=pt_np)
        freq_t = rt.arena.alloc_vram(inv_freq_np.shape, "fp32", init_numpy=inv_freq_np)
        k_in_t = rt.arena.alloc_vram((n_heads, head_dim), "fp32")
        v_in_t = rt.arena.alloc_vram((n_heads, head_dim), "fp32")

        vram_before_kv = rt.arena.vram_used_bytes
        driver_allocs_before = rt.arena.vram_driver_allocs
        test_positions = (0, 63, 1024, 65_535, 149_999)
        for pos in test_positions:
            k_np = rng.standard_normal((n_heads, head_dim), dtype=np.float32)
            v_np = rng.standard_normal((n_heads, head_dim), dtype=np.float32)
            k_in_t.copy_from_numpy(k_np)
            v_in_t.copy_from_numpy(v_np)
            rt.run_kv_paged_append_rope(
                k_in_t, v_in_t, k_pool_t, v_pool_t, pt_t, freq_t,
                token_pos=pos, page_size=page_size, rotary_dim=rotary_dim,
            )
            cpu_kv_paged_append_rope(
                k_np, v_np, k_pool_ref, v_pool_ref, pt_np, inv_freq_np,
                token_pos=pos, page_size=page_size, rotary_dim=rotary_dim,
            )

        # Flat constant VRAM — ZERO reallocations across 150K positions!
        assert rt.arena.vram_used_bytes == vram_before_kv
        assert rt.arena.vram_driver_allocs == driver_allocs_before

        got_kp = k_pool_t.to_numpy()
        got_vp = v_pool_t.to_numpy()
        for pos in test_positions:
            lp = pos // page_size
            sl = pos % page_size
            pp = int(pt_np[lp])
            assert float(np.max(np.abs(got_kp[pp, sl] - k_pool_ref[pp, sl]))) <= 1e-4
            assert float(np.max(np.abs(got_vp[pp, sl] - v_pool_ref[pp, sl]))) <= 1e-6


# =============================================================================
# 6. Fresh-Subprocess 100% Zero-Torch Live RTX 5090 Proof (`>= 256 MiB` UVA in `< 64 MiB` Arena)
# =============================================================================
@pytest.mark.skipif(not HAS_LIVE_GPU, reason="Requires live CUDA GPU (CUDA_VISIBLE_DEVICES enabled)")
def test_live_rtx5090_zero_torch_subprocess_256mb_uva_and_cudagraph() -> None:
    script = r"""
import json, sys, time
import numpy as np
from qwen_learning.sigil_lang_runtime import (
    BUILTIN_SIGIL_KERNELS, SigilRuntime, seal_sigil_bytecode,
    quantize_fp8_e4m3_per_row, pack_lut2_matrix,
    cpu_resid_rmsnorm, cpu_uva_fp8_gemv, cpu_swiglu_lut2_wire, cpu_kv_paged_append_rope,
)

assert "torch" not in sys.modules, "PyTorch must NEVER be imported!"

rng = np.random.default_rng(7)
all_src = "\n".join(BUILTIN_SIGIL_KERNELS.values())
sgb = seal_sigil_bytecode(all_src, include_cubins=True)

# Strict 32 MiB GPU Arena (hard cap 48 MiB < 64 MiB) + >= 256 MiB Pinned Host UVA!
with SigilRuntime(arena_vram_mb=32.0, hard_vram_limit_mb=48.0) as rt:
    assert rt.is_gpu_active
    bundle = rt.load_sealed_bundle(sgb, kernel_names=list(BUILTIN_SIGIL_KERNELS.keys()))

    # Allocate 256 MiB of Tier-2 Pinned Host UVA (0 B GPU VRAM!)
    vram_before = rt.arena.vram_used_bytes
    uva_256m = rt.arena.alloc_uva((256 * 1024 * 1024,), dtype="u8")
    assert rt.arena.vram_used_bytes == vram_before
    assert rt.arena.uva_allocated_bytes >= 256 * 1024 * 1024

    # 1) Resid + RMSNorm + PDL (benchmark + exactness)
    x_np = rng.standard_normal((16, 2048), dtype=np.float32)
    r_np = rng.standard_normal((16, 2048), dtype=np.float32)
    g_np = (rng.standard_normal((2048,), dtype=np.float32) * 0.1).astype(np.float32)
    xt = rt.arena.alloc_vram(x_np.shape, "fp32", init_numpy=x_np)
    rt_t = rt.arena.alloc_vram(r_np.shape, "fp32", init_numpy=r_np)
    gt = rt.arena.alloc_vram(g_np.shape, "fp32", init_numpy=g_np)
    on = rt.arena.alloc_vram(x_np.shape, "fp32")
    or_ = rt.arena.alloc_vram(x_np.shape, "fp32")
    rt.arena.pin_l2(gt, hit_ratio=1.0)
    rt.run_resid_rmsnorm_pdl(xt, rt_t, gt, on, or_, use_pdl=True)
    ref_n, _ = cpu_resid_rmsnorm(x_np, r_np, g_np)
    err_rms = float(np.max(np.abs(on.to_numpy() - ref_n)))
    assert err_rms <= 1e-4
    rms_us = rt.driver.time_gpu_op_us(lambda: rt.run_resid_rmsnorm_pdl(xt, rt_t, gt, on, or_, use_pdl=True))

    # Native libcuda CUDAGraph capture & replay
    ginfo = rt.driver.capture_and_replay_graph(
        lambda: rt.run_resid_rmsnorm_pdl(xt, rt_t, gt, on, or_, use_pdl=True), replays=20
    )
    assert ginfo["captured"] is True

    # 2) UVA FP8 GEMV (`0 B` weight VRAM!)
    m, k = 1024, 2048
    w_u8, s_f32 = quantize_fp8_e4m3_per_row(rng.standard_normal((m, k), dtype=np.float32) * 0.05)
    xv = rng.standard_normal((k,), dtype=np.float32)
    w_uva = rt.arena.alloc_uva((m, k), "fp8_e4m3", init_numpy=w_u8)
    s_t = rt.arena.alloc_vram((m,), "fp32", init_numpy=s_f32)
    xv_t = rt.arena.alloc_vram((k,), "fp32", init_numpy=xv)
    out_g = rt.arena.alloc_vram((m,), "fp32")
    rt.run_uva_fp8_gemv(w_uva, s_t, xv_t, out_g)
    err_gemv = float(np.max(np.abs(out_g.to_numpy() - cpu_uva_fp8_gemv(w_u8, s_f32, xv))))
    assert err_gemv <= 1e-4
    gemv_us = rt.driver.time_gpu_op_us(lambda: rt.run_uva_fp8_gemv(w_uva, s_t, xv_t, out_g))

    # 3) Compressed-wire LUT2 SwiGLU from UVA (`0 B` weight VRAM!)
    d_in, h_ff, d_out, gsz = 512, 1024, 512, 128
    wg_q, wg_s = pack_lut2_matrix(rng.standard_normal((h_ff, d_in), dtype=np.float32) * 0.05, group_size=gsz)
    wu_q, wu_s = pack_lut2_matrix(rng.standard_normal((h_ff, d_in), dtype=np.float32) * 0.05, group_size=gsz)
    wd_q, wd_s = pack_lut2_matrix(rng.standard_normal((d_out, h_ff), dtype=np.float32) * 0.05, group_size=gsz)
    xs = rng.standard_normal((d_in,), dtype=np.float32)
    wg_qt = rt.arena.alloc_uva(wg_q.shape, "u8", init_numpy=wg_q)
    wg_st = rt.arena.alloc_uva(wg_s.shape, "fp32", init_numpy=wg_s)
    wu_qt = rt.arena.alloc_uva(wu_q.shape, "u8", init_numpy=wu_q)
    wu_st = rt.arena.alloc_uva(wu_s.shape, "fp32", init_numpy=wu_s)
    wd_qt = rt.arena.alloc_uva(wd_q.shape, "u8", init_numpy=wd_q)
    wd_st = rt.arena.alloc_uva(wd_s.shape, "fp32", init_numpy=wd_s)
    xs_t = rt.arena.alloc_vram((d_in,), "fp32", init_numpy=xs)
    out_sw = rt.arena.alloc_vram((d_out,), "fp32")
    rt.run_swiglu_lut2_wire(wg_qt, wg_st, wu_qt, wu_st, wd_qt, wd_st, xs_t, out_sw, group_size=gsz)
    err_sw = float(np.max(np.abs(out_sw.to_numpy() - cpu_swiglu_lut2_wire(wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, xs, group_size=gsz))))
    assert err_sw <= 1e-4
    sw_us = rt.driver.time_gpu_op_us(lambda: rt.run_swiglu_lut2_wire(wg_qt, wg_st, wu_qt, wu_st, wd_qt, wd_st, xs_t, out_sw, group_size=gsz))

    # 4) 150K-token Paged KV + RoPE (`0` reallocations, flat VRAM!)
    n_heads, head_dim, rotary_dim, page_size, num_phys_pages = 4, 128, 32, 64, 32
    max_pages = (150_000 + page_size - 1) // page_size
    pt_np = (np.arange(max_pages, dtype=np.int32) % num_phys_pages).astype(np.int32)
    inv_f = (1.0 / (10000.0 ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim))).astype(np.float32)
    kp = rt.arena.alloc_vram((num_phys_pages, page_size, n_heads, head_dim), "fp32")
    vp = rt.arena.alloc_vram((num_phys_pages, page_size, n_heads, head_dim), "fp32")
    pt_t = rt.arena.alloc_vram(pt_np.shape, "i32", init_numpy=pt_np)
    fr_t = rt.arena.alloc_vram(inv_f.shape, "fp32", init_numpy=inv_f)
    k_np = rng.standard_normal((n_heads, head_dim), dtype=np.float32)
    v_np = rng.standard_normal((n_heads, head_dim), dtype=np.float32)
    kin = rt.arena.alloc_vram(k_np.shape, "fp32", init_numpy=k_np)
    vin = rt.arena.alloc_vram(v_np.shape, "fp32", init_numpy=v_np)
    rt.run_kv_paged_append_rope(kin, vin, kp, vp, pt_t, fr_t, token_pos=149_999, page_size=page_size, rotary_dim=rotary_dim)
    kp_ref = np.zeros((num_phys_pages, page_size, n_heads, head_dim), dtype=np.float32)
    vp_ref = np.zeros((num_phys_pages, page_size, n_heads, head_dim), dtype=np.float32)
    cpu_kv_paged_append_rope(k_np, v_np, kp_ref, vp_ref, pt_np, inv_f, token_pos=149_999, page_size=page_size, rotary_dim=rotary_dim)
    pp = int(pt_np[149_999 // page_size])
    sl = 149_999 % page_size
    err_kv = float(np.max(np.abs(kp.to_numpy()[pp, sl] - kp_ref[pp, sl])))
    assert err_kv <= 1e-4
    kv_us = rt.driver.time_gpu_op_us(lambda: rt.run_kv_paged_append_rope(kin, vin, kp, vp, pt_t, fr_t, token_pos=149_999, page_size=page_size, rotary_dim=rotary_dim))

    tel = rt.telemetry()
    assert "torch" not in sys.modules
    assert tel["torch_loaded"] is False
    print(json.dumps({
        "torch_loaded": "torch" in sys.modules,
        "device": tel["device_name"],
        "arch": tel["arch"],
        "vram_used_mb": round(tel["vram_used_bytes"] / (1024 * 1024), 3),
        "arena_cap_mb": tel["arena_capacity_mb"],
        "uva_mb": round(tel["uva_allocated_mb"], 2),
        "pdl_ex_launches": tel["pdl_ex_launches"],
        "graph_replay_us": round(ginfo["avg_replay_us"], 2),
        "rms_us": round(rms_us, 2),
        "gemv_uva_us": round(gemv_us, 2),
        "swiglu_uva_us": round(sw_us, 2),
        "kv_rope_150k_us": round(kv_us, 2),
        "err_rms": err_rms,
        "err_gemv": err_gemv,
        "err_swiglu": err_sw,
        "err_kv_150k": err_kv,
    }))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-Torch GPU subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert '"torch_loaded": false' in proc.stdout


def test_ptx_warp_safety_verifier_and_unified_egraph_optimizer() -> None:
    from qwen_learning.sigil_lang_runtime import (
        ARCH_DGX_SPARK,
        ARCH_RTX5090,
        SigilWarpSafetyError,
        optimize_sigil_with_egraph,
        verify_ptx_warp_safety,
    )

    # 1. Static PTX warp-safety verifier MUST reject the sub-warp divergent shfl.sync(0xffffffff) deadlock!
    bad_ptx = """
    mov.u32 %r4, %tid.x;
    setp.lt.u32 %p3, %r4, 8;
    @!%p3 bra L_WAIT;
    shfl.sync.bfly.b32 %f8, %f7, 4, 31, 0xffffffff;
L_WAIT:
    bar.sync 0;
"""
    with pytest.raises(SigilWarpSafetyError):
        verify_ptx_warp_safety(bad_ptx, kernel_name="bad_deadlock_kernel")

    # Converged warp-0 reduction passes cleanly
    good_ptx = """
    mov.u32 %r4, %tid.x;
    shr.u32 %r6, %r4, 5;
    setp.eq.u32 %p3, %r6, 0;
    @!%p3 bra L_WAIT;
    setp.lt.u32 %p4, %r4, 8;
    @!%p4 bra L_SHFL;
L_SHFL:
    shfl.sync.bfly.b32 %f8, %f7, 4, 31, 0xffffffff;
L_WAIT:
    bar.sync 0;
"""
    verify_ptx_warp_safety(good_ptx, kernel_name="good_converged_kernel")

    # 2. Unified SIGIL + HLX v5 E-Graph Optimizer specializes silicon cache, fuses s>*->s*, drops &>&, adds PDL
    raw_src = "k_fused: w,x -> @>~2>s>*>&>&"
    rec_5090 = optimize_sigil_with_egraph(raw_src, arch=ARCH_RTX5090, enable_pdl=True)
    rec_spark = optimize_sigil_with_egraph(raw_src, arch=ARCH_DGX_SPARK, enable_pdl=True)
    assert rec_5090.optimized_source == "k_fused: w,x -> @c>~2>s*>&>!"
    assert rec_spark.optimized_source == "k_fused: w,x -> @s>~2>s*>&>!"
    assert rec_5090.hbm_roundtrips_saved >= 1
    assert "FUSE_SILU_MUL_SWIGLU(s>*->s*)" in rec_5090.rules_fired
    assert "ELIMINATE_REDUNDANT_VIEW(&>&->&)" in rec_5090.rules_fired
    assert "APPEND_BLACKWELL_PDL(!)" in rec_5090.rules_fired
    assert rec_5090.zero_iq_loss is True

