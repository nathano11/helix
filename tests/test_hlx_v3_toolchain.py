"""Wave 32A Verification Suite: `.hlx` v3 Compiler Toolchain (`qwen_learning/hlx_v3_toolchain.py`).

CPU-only falsifiable verification proving:
  1. Hygiene: strict LF line endings, zero unregistered uppercase env tokens, strictly lazy
     `torch`/`triton` imports verified in a fresh subprocess.
  2. Lattice-Algebraic, Symmetry-Frame, Gauge & Silicon-Memory-Tier Type System:
     - Exact parsing & formatting for all dtypes, frames, gauges, and silicon tiers.
     - Compile-time fail-closed rejection of mismatched frames (`FWHT(1)` vs `FWHT(2)`,
       `Spin8(r1)` vs `Spin8(r2)`, `Perm(g1)` vs `Perm(g2)`, `FWHT` vs `Std`).
     - Automatic Parseval Frame Cancellation (`0` inverse FWHTs) & Load-Time Gauge Absorption
       (`0` runtime gauge ops) with exact `< 1e-5` PyTorch numerical parity.
     - Linear Zero-Spill Silicon Guarantee (`TierSpillError`) rejecting `@reg -> @hbm` spills,
       and SMEM/register hardware budget enforcement (192 KB TMA pipeline PASSES on RTX 5090
       228 KB and FAILS fail-closed on DGX Spark 164 KB and Apple Metal 32 KB!).
  3. `.hlxb` Bit-Packed Binary Bytecode + `< 5 ms` Persistent Kernel Cache:
     - Exact `b"HLXB\\x03\\x00"` header, 100% lossless IR + proof bundle round-trip,
       `>= 6x` compression vs Python/Triton reference (`~10.5x`), fail-closed tamper detection
       (header, CRC32, SHA-256 content hash, disk cache tamper), and `< 5 ms` cache reload.
  4. 5-Target Multi-Silicon Codegen (`ptx87`, `triton`, `cpp_ggml`, `simd_cpu`, `metal_wgsl`):
     - Syntax-validated, target-specialized code for Qwen4 SwiGLU-E8, DeltaNet WY, PLE E8-2bit,
       and Koopman SIMD kernels (including `ast.parse` + `tl.int64` overflow proofs & Wave 19B
       `validate_ptx_snippet`!).
  5. Proof-Carrying Self-Evolution Registry (`ProofCarryingRuleLedger`):
     - Promotes valid algebraic lemmas (Parseval, Gauge Absorption, FWHT Involution) with
       hash-chained tamper-evident `SHA-256` `LemmaReceipt`s (`max_abs_err < 1e-5`).
     - Rejects all injected bogus, frame-unsound, non-terminating, no-gain, and sandbox-unsafe
       candidate rules fail-closed!
  6. Wave 25B/28C/29D Interop & `hlxc` CLI entrypoint (`check`, `compile`, `inspect`, `benchmark`).
"""
from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import zlib

import pytest

from qwen_learning.blackwell_ptx_microkernels import validate_ptx_snippet
from qwen_learning.helix_lang_ir import parse_hlx
from qwen_learning.hlx_v3_toolchain import (
    APPLE_METAL_PROFILE,
    CANONICAL_HIGH_SMEM_TMA_HLXV3,
    CANONICAL_QWEN4_DELTANET_WY_HLXV3,
    CANONICAL_QWEN4_PLE_E8_2BIT_HLXV3,
    CANONICAL_QWEN4_SWIGLU_E8_HLXV3,
    CPU_SIMD_PROFILE,
    DGX_SPARK_SM121A,
    HLX_V3_CORE_DTYPES,
    HLXB_V3_HEADER,
    MEMORY_TIERS,
    REFERENCE_PYTHON_SWIGLU_E8,
    RTX5090_SM120A,
    STRICT_EQUIV_TOL,
    SUPPORTED_TARGETS,
    FrameMismatchError,
    FrameSpec,
    GaugeSpec,
    HLXBinaryCodec,
    HLXBytecodeTamperError,
    HLXPersistentKernelCache,
    HLXV3CandidateRule,
    HLXV3Compiler,
    HLXV3Node,
    HLXV3Program,
    HLXV3Type,
    HLXV3TypeChecker,
    HLXV3TypeError,
    ProofCarryingRuleLedger,
    TierSpillError,
    benchmark_hlx_v3_toolchain,
    emit_target,
    execute_hlx_v3_torch,
    format_hlx_v3,
    generate_random_v3_inputs,
    hlxc_main,
    lift_v1_v2_to_v3,
    lower_v3_to_v1_v2,
    make_bogus_drop_gauge_rule,
    make_bogus_drop_silu_rule,
    make_bogus_mismatched_parseval_rule,
    make_fwht_involution_rule,
    make_gauge_absorption_rule,
    make_parseval_cancellation_rule,
    measure_hlxb_compression,
    parse_hlx_v3,
    parse_hlx_v3_type,
    validate_cpp_ggml_source,
    validate_metal_msl_source,
    validate_simd_cpu_source,
    validate_triton_v3_source,
    validate_wgsl_source,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "hlx_v3_toolchain.py"
TEST_PATH = Path(__file__).resolve()


# =============================================================================
# 1. Hygiene & Strictly Lazy `torch`/`triton` Import Tests (Fresh Subprocess)
# =============================================================================
def test_strictly_lazy_torch_triton_imports_in_fresh_subprocess() -> None:
    """Importing `qwen_learning.hlx_v3_toolchain` must NEVER eagerly import `torch` or `triton`."""
    script = (
        "import json, sys\n"
        "import qwen_learning.hlx_v3_toolchain as m\n"
        "chk = m.HLXV3TypeChecker().check(m.CANONICAL_QWEN4_SWIGLU_E8_HLXV3)\n"
        "blob = m.HLXBinaryCodec.encode(chk.program, chk.proofs)\n"
        "dec = m.HLXBinaryCodec.decode(blob)\n"
        "arts = {t: m.emit_target(chk, t).validation['valid'] for t in m.SUPPORTED_TARGETS}\n"
        "print(json.dumps({\n"
        "    'torch_loaded': 'torch' in sys.modules,\n"
        "    'triton_loaded': 'triton' in sys.modules,\n"
        "    'all_targets_valid': all(arts.values()),\n"
        "    'hlxb_len': len(blob),\n"
        "    'roundtrip': m.format_hlx_v3(dec.program) == m.format_hlx_v3(chk.program),\n"
        "}))\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["torch_loaded"] is False, "torch must remain strictly lazy across parse/check/encode/decode/codegen!"
    assert data["triton_loaded"] is False, "triton must remain strictly lazy!"
    assert data["all_targets_valid"] is True
    assert data["roundtrip"] is True
    assert data["hlxb_len"] > 0


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Verify strict LF (`\\n`, zero `\\r`) and zero unregistered uppercase `HELIX_*` tokens."""
    for p in (MODULE_PATH, TEST_PATH):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p}"
    src = MODULE_PATH.read_text(encoding="utf-8")
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    assert env_pat.findall(src) == []


# =============================================================================
# 2. First-Class Lattice, Frame, Gauge & Silicon-Memory-Tier Type System Tests
# =============================================================================
def test_v3_type_syntax_all_dtypes_frames_gauges_tiers() -> None:
    """Every required dtype, frame, gauge, and silicon memory tier parses and formats losslessly."""
    for dt in HLX_V3_CORE_DTYPES:
        t = parse_hlx_v3_type(f"{dt}[16,32]<FWHT(42),Col(f16)>@hbm")
        assert t.dtype == dt
        assert t.shape == (16, 32)
        assert t.frame == FrameSpec("FWHT", 42)
        assert t.gauge == GaugeSpec("Col", "f16")
        assert t.tier == "@hbm"
        assert parse_hlx_v3_type(t.format()) == t

    for frame_str in ("Std", "FWHT(0)", "FWHT(7)", "Spin8(r0)", "Perm(grp_a)"):
        for gauge_str in ("None", "Row(f16)", "Col(f16)", "Diag(f16)"):
            for tier in MEMORY_TIERS:
                spec = f"bf16[8,16]<{frame_str},{gauge_str}>{tier}"
                parsed = parse_hlx_v3_type(spec)
                assert parsed.format() == spec


def test_reject_mismatched_frames_fail_closed() -> None:
    """Compile-time `FrameMismatchError` on FWHT(1) vs FWHT(2), Spin8(r1) vs Spin8(r2), Perm, and Std."""
    checker = HLXV3TypeChecker(RTX5090_SM120A)

    # 1. FWHT(1) dot FWHT(2) -> FrameMismatchError!
    bad_fwht_dot = """(hlx3 bad_fwht_dot
      (in x:bf16[8,64]<FWHT(1),None>@hbm w:e8_1p6bit[32,64]<FWHT(2),Col(f16)>@hbm)
      (let y:fp32[8,32]<Std,None>@hbm (dot x w))
      (out y))"""
    with pytest.raises(FrameMismatchError, match=r"FWHT\(1\).*FWHT\(2\)"):
        checker.check(bad_fwht_dot)

    # 2. FWHT(1) + Std addition -> FrameMismatchError!
    bad_fwht_add = """(hlx3 bad_fwht_add
      (in a:bf16[8,64]<FWHT(1),None>@hbm b:bf16[8,64]<Std,None>@hbm)
      (let c:bf16[8,64]<FWHT(1),None>@hbm (add a b))
      (out c))"""
    with pytest.raises(FrameMismatchError):
        checker.check(bad_fwht_add)

    # 3. Spin8(r1) dot Spin8(r2) -> FrameMismatchError!
    bad_spin_dot = """(hlx3 bad_spin
      (in a:fp32[8,64]<Spin8(r1),None>@hbm b:fp32[32,64]<Spin8(r2),None>@hbm)
      (let c:fp32[8,32]<Std,None>@hbm (dot a b))
      (out c))"""
    with pytest.raises(FrameMismatchError, match=r"Spin8\(r1\).*Spin8\(r2\)"):
        checker.check(bad_spin_dot)

    # 4. Perm(g1) + Perm(g2) -> FrameMismatchError!
    bad_perm_add = """(hlx3 bad_perm
      (in a:fp32[8,64]<Perm(g1),None>@hbm b:fp32[8,64]<Perm(g2),None>@hbm)
      (let c:fp32[8,64]<Perm(g1),None>@hbm (add a b))
      (out c))"""
    with pytest.raises(FrameMismatchError, match=r"Perm\(g1\).*Perm\(g2\)"):
        checker.check(bad_perm_add)

    # 5. Coordinate-wise non-linearity SiLU in FWHT frame -> FrameMismatchError!
    bad_silu_frame = """(hlx3 bad_silu
      (in x:bf16[8,64]<FWHT(1),None>@hbm)
      (let y:bf16[8,64]<FWHT(1),None>@hbm (silu x))
      (out y))"""
    with pytest.raises(FrameMismatchError):
        checker.check(bad_silu_frame)

    # 6. Explicit frame transport (`ifwht` seed=1 -> `fwht` seed=2) PASSES!
    explicit_transport = """(hlx3 good_transport
      (in x:fp32[8,64]<FWHT(1),None>@hbm w:fp32[32,64]<FWHT(2),None>@hbm)
      (let x_std:fp32[8,64]<Std,None>@hbm (ifwht x seed=1))
      (let x_fw2:fp32[8,64]<FWHT(2),None>@hbm (fwht x_std seed=2))
      (let y:fp32[8,32]<Std,None>@hbm (dot x_fw2 w))
      (out y))"""
    ok = checker.check(explicit_transport)
    assert len(ok.proofs.parseval_proofs) == 1
    assert ok.proofs.parseval_proofs[0].frame == "FWHT(2)"
    assert ok.proofs.parseval_proofs[0].inverse_fwhts_required == 0


def test_parseval_cancellation_and_gauge_absorption_proofs_with_numeric_parity() -> None:
    """Automatic Parseval Cancellation (0 iFWHT) & Load-Time Gauge Absorption (0 rt ops) match FP32 < 1e-5."""
    import torch

    checker = HLXV3TypeChecker(RTX5090_SM120A)

    # A. Explicit redundant iFWHT pair -> cancelled to direct dot(x, w) with 0 iFWHTs!
    src_parseval = """(hlx3 parseval_demo
      (in x:fp32[8,64]<FWHT(3),None>@hbm w:fp32[32,64]<FWHT(3),None>@hbm)
      (let x0:fp32[8,64]<Std,None>@hbm (ifwht x seed=3))
      (let w0:fp32[32,64]<Std,None>@hbm (ifwht w seed=3))
      (let y:fp32[8,32]<Std,None>@hbm (dot x0 w0))
      (out y))"""
    prog_raw = parse_hlx_v3(src_parseval)
    checked_p = checker.check(prog_raw, auto_cancel_parseval=True)
    assert [nd.op for nd in checked_p.program.nodes] == ["dot"]
    assert any(p.inverse_fwhts_required == 0 and p.transforms_eliminated == 2 for p in checked_p.proofs.parseval_proofs)

    inp_p = generate_random_v3_inputs(prog_raw, seed=77)
    (out_raw,) = execute_hlx_v3_torch(prog_raw, inp_p)
    (out_opt,) = execute_hlx_v3_torch(checked_p.program, inp_p)
    err_p = float((out_raw.to(torch.float64) - out_opt.to(torch.float64)).abs().max().item())
    assert err_p < STRICT_EQUIV_TOL

    # B. Load-Time Gauge Absorption: `dot(gauge_mul(x, signs), w:Col(f16))` -> 0 runtime gauge ops!
    src_gauge = """(hlx3 gauge_demo
      (in x:fp32[8,64]<Std,None>@hbm signs:fp32[64]<Std,Col(f16)>@l2 w:fp32[32,64]<Std,Col(f16)>@hbm)
      (let xs:fp32[8,64]<Std,Col(f16)>@hbm (gauge_mul x signs))
      (let y:fp32[8,32]<Std,None>@hbm (dot xs w))
      (out y))"""
    prog_g = parse_hlx_v3(src_gauge)
    checked_g = checker.check(prog_g, auto_absorb_gauge=True)
    assert [nd.op for nd in checked_g.program.nodes] == ["dot"]
    assert checked_g.program.nodes[0].attr_dict().get("absorbed_gauge") == "signs"
    assert len(checked_g.proofs.gauge_proofs) == 1
    assert checked_g.proofs.gauge_proofs[0].runtime_ops_after == 0

    inp_g = generate_random_v3_inputs(prog_g, seed=88)
    (out_g_raw,) = execute_hlx_v3_torch(prog_g, inp_g)
    (out_g_opt,) = execute_hlx_v3_torch(checked_g.program, inp_g)
    err_g = float((out_g_raw.to(torch.float64) - out_g_opt.to(torch.float64)).abs().max().item())
    assert err_g < STRICT_EQUIV_TOL


def test_linear_zero_spill_and_hardware_smem_register_budgets() -> None:
    """Prove fail-closed `@reg -> @hbm` spill rejection AND 192 KB SMEM pass on 5090 vs fail on Spark & Metal!"""
    # 1. Illegal `@reg -> @hbm` via `store_hbm(gate_acc)` -> TierSpillError!
    illegal_store = """(hlx3 bad_reg_spill_store
      (in x:bf16[16,128]<FWHT(1),None>@hbm Wg:e8_1p6bit[256,128]<FWHT(1),Col(f16)>@hbm)
      (let gate_acc:fp32[16,256]<Std,None>@reg (e8_gemm x Wg))
      (let spilled:fp32[16,256]<Std,None>@hbm (store_hbm gate_acc))
      (out spilled))"""
    with pytest.raises(TierSpillError, match=r"@reg-pinned intermediate 'gate_acc' cannot spill to @hbm"):
        HLXV3TypeChecker(RTX5090_SM120A).check(illegal_store)

    # 2. Illegal `@reg -> @hbm` via `copy_tier(gate_acc, tier=@hbm)` -> TierSpillError!
    illegal_copy = """(hlx3 bad_reg_spill_copy
      (in x:bf16[16,128]<FWHT(1),None>@hbm Wg:e8_1p6bit[256,128]<FWHT(1),Col(f16)>@hbm)
      (let gate_acc:fp32[16,256]<Std,None>@reg (e8_gemm x Wg))
      (let spilled:fp32[16,256]<Std,None>@hbm (copy_tier gate_acc tier=@hbm))
      (out spilled))"""
    with pytest.raises(TierSpillError, match=r"illegal @reg -> @hbm spill"):
        HLXV3TypeChecker(RTX5090_SM120A).check(illegal_copy)

    # 3. Illegal `@reg` intermediate escaping directly in `(out gate_acc)` -> TierSpillError!
    illegal_escape = """(hlx3 bad_reg_escape
      (in x:bf16[16,128]<FWHT(1),None>@hbm Wg:e8_1p6bit[256,128]<FWHT(1),Col(f16)>@hbm)
      (let gate_acc:fp32[16,256]<Std,None>@reg (e8_gemm x Wg))
      (out gate_acc))"""
    with pytest.raises(TierSpillError, match=r"escapes via `\(out"):
        HLXV3TypeChecker(RTX5090_SM120A).check(illegal_escape)

    # 4. 192 KB SMEM TMA Pipeline: PASSES on RTX 5090 (228 KB), FAILS on DGX Spark (164 KB) & Metal (32 KB)!
    chk_5090 = HLXV3TypeChecker(RTX5090_SM120A).check(CANONICAL_HIGH_SMEM_TMA_HLXV3, hardware=RTX5090_SM120A)
    assert chk_5090.proofs.silicon_proof is not None
    assert chk_5090.proofs.silicon_proof.peak_smem_bytes == 196_608  # 192 KB exact
    assert chk_5090.proofs.silicon_proof.smem_budget_bytes == 228 * 1024
    assert chk_5090.proofs.silicon_proof.reg_spills_to_hbm == 0
    assert chk_5090.proofs.silicon_proof.zero_spill_verified is True

    with pytest.raises(TierSpillError, match=r"SMEM overflow on dgx_spark_sm121a"):
        HLXV3TypeChecker(DGX_SPARK_SM121A).check(CANONICAL_HIGH_SMEM_TMA_HLXV3, hardware=DGX_SPARK_SM121A)

    with pytest.raises(TierSpillError, match=r"SMEM overflow on apple_metal"):
        HLXV3TypeChecker(APPLE_METAL_PROFILE).check(CANONICAL_HIGH_SMEM_TMA_HLXV3, hardware=APPLE_METAL_PROFILE)

    # 5. Register pressure budget: 128 regs/thread PASSES on RTX 5090 (192), FAILS on Spark (96) & Metal (64)!
    reg_128_prog = """(hlx3 reg_budget_test
      (in x:bf16[16,128]<FWHT(1),None>@hbm Wg:e8_1p6bit[256,128]<FWHT(1),Col(f16)>@hbm Wu:e8_1p6bit[256,128]<FWHT(1),Col(f16)>@hbm)
      (let gate_acc:fp32[16,256]<Std,None>@reg (e8_gemm x Wg regs_per_thread=64))
      (let up_acc:fp32[16,256]<Std,None>@reg (e8_gemm x Wu regs_per_thread=64))
      (let y:bf16[16,256]<Std,None>@hbm (swiglu_epilogue gate_acc up_acc))
      (out y))"""
    ok_reg = HLXV3TypeChecker(RTX5090_SM120A).check(reg_128_prog, hardware=RTX5090_SM120A)
    assert ok_reg.proofs.silicon_proof is not None
    assert ok_reg.proofs.silicon_proof.peak_regs_per_thread == 128

    with pytest.raises(TierSpillError, match=r"Register spill on dgx_spark_sm121a"):
        HLXV3TypeChecker(DGX_SPARK_SM121A).check(reg_128_prog, hardware=DGX_SPARK_SM121A)

    # 6. DSMEM rejected on Apple Metal (0 B DSMEM budget), allowed on RTX 5090!
    dsmem_prog = """(hlx3 dsmem_test
      (in x:bf16[16,128]<Std,None>@hbm w:bf16[64,128]<Std,None>@hbm)
      (let xt:bf16[16,128]<Std,None>@dsmem (tma_load x tier=@dsmem))
      (let y:fp32[16,64]<Std,None>@hbm (dot xt w))
      (out y))"""
    assert HLXV3TypeChecker(RTX5090_SM120A).check(dsmem_prog, hardware=RTX5090_SM120A).proofs.silicon_proof is not None
    with pytest.raises(TierSpillError, match=r"DSMEM overflow on apple_metal"):
        HLXV3TypeChecker(APPLE_METAL_PROFILE).check(dsmem_prog, hardware=APPLE_METAL_PROFILE)

    # 7. Lattice geometry violations rejected fail-closed!
    with pytest.raises(HLXV3TypeError, match=r"multiple of 8"):
        HLXV3TypeChecker().check("(hlx3 bad_e8 (in x:bf16[4,12]@hbm w:e8_1p6bit[16,12]@hbm) (let y (dot x w)) (out y))")
    with pytest.raises(HLXV3TypeError, match=r"multiple of 16"):
        HLXV3TypeChecker().check("(hlx3 bad_nv4 (in x:nvfp4[4,24]@hbm) (let y (nvfp4_dequant x)) (out y))")

    # 8. PLE E8-2bit proves strictly 0 B VRAM residency!
    chk_ple = HLXV3TypeChecker(CPU_SIMD_PROFILE).check(CANONICAL_QWEN4_PLE_E8_2BIT_HLXV3)
    assert chk_ple.proofs.silicon_proof is not None
    assert chk_ple.proofs.silicon_proof.vram_bytes == 0
    assert chk_ple.proofs.silicon_proof.host_ram_bytes > 0


# =============================================================================
# 3. `.hlxb` Binary Bytecode Round-Trip, Tamper Rejection, Density & `< 5 ms` Cache
# =============================================================================
def test_hlxb_binary_codec_roundtrip_tamper_and_compression(tmp_path: Path) -> None:
    """Verify `b'HLXB\\x03\\x00'` header, 100% lossless round-trip, tamper fail-closed, >= 6x compression & < 5 ms cache."""
    checker = HLXV3TypeChecker(RTX5090_SM120A)

    for src in (
        CANONICAL_QWEN4_SWIGLU_E8_HLXV3,
        CANONICAL_QWEN4_DELTANET_WY_HLXV3,
        CANONICAL_QWEN4_PLE_E8_2BIT_HLXV3,
    ):
        hw = CPU_SIMD_PROFILE if "ple_e8_2bit" in src else RTX5090_SM120A
        checked = checker.check(src, hardware=hw)
        for allow_comp in (False, True):
            blob = HLXBinaryCodec.encode(checked.program, checked.proofs, allow_compress=allow_comp)
            assert blob[:6] == HLXB_V3_HEADER
            dec = HLXBinaryCodec.decode(blob)
            assert format_hlx_v3(dec.program) == format_hlx_v3(checked.program)
            assert dec.proofs == checked.proofs
            assert dec.decode_ms < 5.0

    # Density compression >= 6x vs human-readable Python/Triton source
    checked_sw = checker.check(CANONICAL_QWEN4_SWIGLU_E8_HLXV3)
    comp = measure_hlxb_compression(checked_sw.program, checked_sw.proofs, REFERENCE_PYTHON_SWIGLU_E8)
    assert comp["lossless_roundtrip"] is True
    assert comp["compression_ratio_vs_python"] >= 6.0

    # Tamper detection #1: bad header magic
    blob = HLXBinaryCodec.encode(checked_sw.program, checked_sw.proofs)
    bad_hdr = b"HLXB\x02\x00" + blob[6:]
    with pytest.raises(HLXBytecodeTamperError, match=r"Invalid \.hlxb v3 header"):
        HLXBinaryCodec.decode(bad_hdr)

    # Tamper detection #2: single-bit flip -> CRC32 fail-closed
    flipped = bytearray(blob)
    flipped[len(flipped) // 2] ^= 0x01
    with pytest.raises(HLXBytecodeTamperError, match=r"CRC32 mismatch"):
        HLXBinaryCodec.decode(bytes(flipped))

    # Tamper detection #3: forged SHA-256 content hash WITH recomputed valid CRC32 -> SHA-256 fail-closed!
    forged = bytearray(blob[:-4])
    forged[10] ^= 0xFF  # corrupt stored SHA-256 header field
    new_crc = zlib.crc32(forged) & 0xFFFFFFFF
    forged.extend(struct.pack("<I", new_crc))
    with pytest.raises(HLXBytecodeTamperError, match=r"SHA-256 content hash mismatch"):
        HLXBinaryCodec.decode(bytes(forged))

    # Tamper detection #4: truncated bytecode -> fail-closed
    with pytest.raises(HLXBytecodeTamperError):
        HLXBinaryCodec.decode(blob[:20])

    # Persistent kernel cache: cold write -> warm fresh-instance reload < 5 ms -> disk tamper rejected!
    cache_dir = tmp_path / "hlxb_cache"
    c1 = HLXV3Compiler(hardware=RTX5090_SM120A, cache_dir=cache_dir)
    cold = c1.compile(CANONICAL_QWEN4_SWIGLU_E8_HLXV3, targets=("ptx87",))
    assert cold.cache_hit is False

    c2 = HLXV3Compiler(hardware=RTX5090_SM120A, cache_dir=cache_dir)
    reloads: list[float] = []
    for _ in range(5):
        warm = c2.compile(CANONICAL_QWEN4_SWIGLU_E8_HLXV3, targets=("ptx87",))
        assert warm.cache_hit is True
        assert warm.content_sha256 == cold.content_sha256
        reloads.append(warm.cache_reload_ms)
    reloads.sort()
    assert reloads[len(reloads) // 2] < 5.0

    # Tamper with cached `.hlxb` on disk -> rejected fail-closed!
    cached_files = list(cache_dir.glob("*.hlxb"))
    assert len(cached_files) == 1
    raw_disk = bytearray(cached_files[0].read_bytes())
    raw_disk[-6] ^= 0x80
    cached_files[0].write_bytes(bytes(raw_disk))
    with pytest.raises(HLXBytecodeTamperError):
        c2.compile(CANONICAL_QWEN4_SWIGLU_E8_HLXV3, targets=("ptx87",))


# =============================================================================
# 4. 5-Target Multi-Silicon Codegen Tests (SwiGLU-E8, DeltaNet WY, PLE E8-2bit)
# =============================================================================
@pytest.mark.parametrize(
    "name,src,hw",
    [
        ("swiglu_e8", CANONICAL_QWEN4_SWIGLU_E8_HLXV3, RTX5090_SM120A),
        ("deltanet_wy", CANONICAL_QWEN4_DELTANET_WY_HLXV3, RTX5090_SM120A),
        ("ple_e8_2bit", CANONICAL_QWEN4_PLE_E8_2BIT_HLXV3, CPU_SIMD_PROFILE),
    ],
)
def test_all_5_targets_emit_valid_specialized_code(name: str, src: str, hw) -> None:
    """Every canonical Qwen4 kernel emits valid, specialized code across all 5 silicon targets."""
    checked = HLXV3TypeChecker(hw).check(src, hardware=hw)

    # 1. ptx87 (also verified independently with Wave 19B validate_ptx_snippet!)
    art_ptx = emit_target(checked, "ptx87")
    assert art_ptx.validation["valid"] is True
    assert art_ptx.validation["ptx_version"] == "8.7"
    assert art_ptx.validation["has_tma"] is True
    assert art_ptx.validation["has_lop3"] is True
    assert art_ptx.validation["has_prmt"] is True
    assert art_ptx.validation["has_shfl_sync"] is True
    w19 = validate_ptx_snippet(art_ptx.code, require_zero_smem=True, strict=True)
    assert w19["valid"] is True

    # 2. triton (verified via ast.parse + tl.int64 pointer-overflow proof!)
    art_tri = emit_target(checked, "triton")
    assert art_tri.validation["valid"] is True
    assert art_tri.validation["int64_overflow_proof_passed"] is True
    ast.parse(art_tri.code)
    assert validate_triton_v3_source(art_tri.code, expected_name=checked.program.name)["valid"] is True

    # 3. cpp_ggml (`llama.cpp` C++/CUDA `helix_ggml` snippet)
    art_cpp = emit_target(checked, "cpp_ggml")
    assert art_cpp.validation["valid"] is True
    assert validate_cpp_ggml_source(art_cpp.code, expected_name=checked.program.name)["valid"] is True

    # 4. simd_cpu (AVX-512 + ARM Grace SVE2/NEON C kernel)
    art_simd = emit_target(checked, "simd_cpu")
    assert art_simd.validation["valid"] is True
    assert art_simd.validation["has_avx512"] is True
    assert art_simd.validation["has_arm_sve2"] is True
    assert art_simd.validation["has_arm_neon"] is True
    assert validate_simd_cpu_source(art_simd.code, expected_name=checked.program.name)["valid"] is True

    # 5. metal_wgsl (BOTH Apple Metal MSL AND WebGPU WGSL validated!)
    art_msl = emit_target(checked, "metal_wgsl", dialect="msl")
    assert art_msl.validation["valid"] is True
    assert art_msl.validation["within_apple_32kb_budget"] is True
    assert validate_metal_msl_source(art_msl.code, expected_name=checked.program.name)["valid"] is True
    assert validate_wgsl_source(art_msl.secondary_code, expected_name=checked.program.name)["valid"] is True

    art_wgsl = emit_target(checked, "metal_wgsl", dialect="wgsl")
    assert art_wgsl.dialect == "wgsl"
    assert validate_wgsl_source(art_wgsl.code, expected_name=checked.program.name)["valid"] is True


def test_koopman_0_vram_simd_kernel_and_spark_ptx87_target() -> None:
    """Verify 0-VRAM Koopman spectral op on CPU SIMD and `sm_121a` DGX Spark PTX 8.7 emission."""
    koopman_src = """(hlx3 koopman_edge_step
      (target cpu_simd)
      (in state:fp32[4,32]<Std,None>@ram
          re:fp32[32]<Std,None>@ram
          im:fp32[32]<Std,None>@ram
          proj:fp32[64,32]<Std,None>@ram)
      (let out_y:fp32[4,64]<Std,None>@ram (koopman_step state re im proj))
      (out out_y))"""
    chk = HLXV3TypeChecker(CPU_SIMD_PROFILE).check(koopman_src)
    assert chk.proofs.silicon_proof is not None
    assert chk.proofs.silicon_proof.vram_bytes == 0
    assert emit_target(chk, "simd_cpu").validation["valid"] is True

    # Verify DGX Spark emits `.target sm_121a`
    art_spark = emit_target(CANONICAL_QWEN4_SWIGLU_E8_HLXV3, "ptx87", hardware=DGX_SPARK_SM121A)
    assert ".target sm_121a" in art_spark.code
    assert art_spark.validation["valid"] is True


# =============================================================================
# 5. Proof-Carrying Self-Evolution Registry (`ProofCarryingRuleLedger`) Tests
# =============================================================================
def test_proof_carrying_rule_ledger_accepts_sound_and_rejects_bogus_rules() -> None:
    """Valid lemmas earn tamper-evident SHA-256 receipts; bogus/unsound/cyclic/unsafe rules fail closed."""
    ledger = ProofCarryingRuleLedger(hardware=RTX5090_SM120A)

    # 1. Valid algebraic lemmas: Parseval, Gauge Absorption, FWHT Involution
    res_p = ledger.submit_rule(make_parseval_cancellation_rule())
    res_g = ledger.submit_rule(make_gauge_absorption_rule())
    res_i = ledger.submit_rule(make_fwht_involution_rule())

    for res in (res_p, res_g, res_i):
        assert res.accepted is True, f"{res.rule_name} rejected: {res.rejection_reasons}"
        assert res.promoted is True
        assert res.receipt is not None
        assert res.receipt.symbolic_sound is True
        assert res.receipt.fp32_max_abs_err < STRICT_EQUIV_TOL
        assert res.receipt.bf16_max_abs_err < STRICT_EQUIV_TOL
        assert res.receipt.predicted_speedup_x > 1.0
        assert len(res.receipt.receipt_sha256) == 64
        assert ledger.verify_receipt(res.receipt) is True

    # Hash chain links each receipt to previous receipt!
    assert res_g.receipt is not None and res_p.receipt is not None and res_i.receipt is not None
    assert res_g.receipt.parent_ledger_hash == res_p.receipt.receipt_sha256
    assert res_i.receipt.parent_ledger_hash == res_g.receipt.receipt_sha256
    assert ledger.verify_ledger_integrity()["valid"] is True

    # Tampering with ANY receipt field fails verification fail-closed!
    tampered_receipt = replace(res_p.receipt, predicted_speedup_x=999.0)
    assert ledger.verify_receipt(tampered_receipt) is False

    # 2. Adversarial bogus rule #1: drop SiLU -> rejected by FP32/BF16 numerical fuzz!
    bad_silu = ledger.submit_rule(make_bogus_drop_silu_rule())
    assert bad_silu.accepted is False and bad_silu.promoted is False and bad_silu.receipt is None
    assert any("fp32_equiv_failed" in r for r in bad_silu.rejection_reasons)

    # 3. Adversarial bogus rule #2: mismatched FWHT(1) vs FWHT(2) Parseval -> rejected symbolically!
    bad_frame = ledger.submit_rule(make_bogus_mismatched_parseval_rule())
    assert bad_frame.accepted is False and bad_frame.promoted is False and bad_frame.receipt is None
    assert any("symbolic_frame_unsound" in r for r in bad_frame.rejection_reasons)

    # 4. Adversarial bogus rule #3: drop gauge without absorption -> rejected by numerical fuzz!
    bad_gauge = ledger.submit_rule(make_bogus_drop_gauge_rule())
    assert bad_gauge.accepted is False and bad_gauge.promoted is False and bad_gauge.receipt is None
    assert any("fp32_equiv_failed" in r for r in bad_gauge.rejection_reasons)

    # 5. Adversarial bogus rule #4: non-terminating rewrite loop -> rejected by termination guard!
    def _m_loop(prog: HLXV3Program) -> bool:
        return any(nd.op == "scale" for nd in prog.nodes)

    def _r_loop(prog: HLXV3Program) -> HLXV3Program:
        nodes = list(prog.nodes)
        for i, nd in enumerate(nodes):
            if nd.op == "scale":
                alpha = float(nd.attr_dict().get("alpha", 1.0))
                nodes[i] = HLXV3Node(nd.out, "scale", nd.args, (("alpha", alpha),), nd.type_ann)
                return HLXV3Program(prog.name, prog.inputs, tuple(nodes), prog.outputs, prog.target_hardware)
        return prog

    bad_loop = ledger.submit_rule(
        HLXV3CandidateRule(
            name="bogus_infinite_loop",
            description="Non-terminating cycle",
            lemma_category="adversarial",
            symmetry_group="None",
            frame_invariant="UNSOUND",
            matcher=_m_loop,
            rewriter=_r_loop,
            witness_programs=("(hlx3 w_l (in x:fp32[4,16]<Std,None>@hbm) (let y:fp32[4,16]<Std,None>@hbm (scale x alpha=2.0)) (out y))",),
        )
    )
    assert bad_loop.accepted is False
    assert any("non_terminating" in r for r in bad_loop.rejection_reasons)

    # 6. Adversarial bogus rule #5: forbidden sandbox import -> rejected by code-only audit!
    def _m_unsafe(prog: HLXV3Program) -> bool:
        import os as _os  # noqa: F401
        return True

    bad_unsafe = ledger.submit_rule(
        HLXV3CandidateRule(
            name="bogus_unsafe_import",
            description="Attempts forbidden import in sandbox",
            lemma_category="adversarial",
            symmetry_group="None",
            frame_invariant="UNSOUND",
            matcher=_m_unsafe,
            rewriter=lambda p: p,
            witness_programs=("(hlx3 w_u (in x:fp32[4,16]<Std,None>@hbm) (let y:fp32[4,16]<Std,None>@hbm (scale x alpha=2.0)) (out y))",),
        )
    )
    assert bad_unsafe.accepted is False
    assert any("forbidden import" in r for r in bad_unsafe.rejection_reasons)

    # Ledger still holds ONLY the 3 sound promoted lemmas with intact SHA-256 chain!
    assert len(ledger.promoted_rules) == 3
    assert ledger.verify_ledger_integrity()["valid"] is True


# =============================================================================
# 6. Wave 25B/28C/29D Interop, `hlxc` CLI, & Full End-to-End Benchmark Tests
# =============================================================================
def test_v1_v2_v3_interop_and_egraph_superopt_bridge() -> None:
    """Verify clean round-trip lifting/lowering with Wave 25B IR & Wave 29D E-Graph superoptimizer."""
    v1_prog = parse_hlx("(hlx v1_fwht_pair (in x:F32[4,32]) (let a (fwht x)) (let b (fwht a)) (out b))")
    v3_lifted = lift_v1_v2_to_v3(v1_prog)
    v3_checked = HLXV3TypeChecker(RTX5090_SM120A).check(v3_lifted)
    # Involution `fwht(fwht(x, 0), 0)` auto-cancels in v3!
    assert len(v3_checked.program.nodes) == 0

    # Lower a v3 program with double FWHT to v1/v2 and superoptimize through Wave 29D E-Graph!
    v3_src = """(hlx3 egraph_bridge_demo
      (in x:fp32[8,64]<Std,None>@hbm)
      (let a:fp32[8,64]<FWHT(0),None>@hbm (fwht x seed=0))
      (let b:fp32[8,64]<Std,None>@hbm (fwht a seed=0))
      (out b))"""
    v3_prog = parse_hlx_v3(v3_src)
    v1_lowered = lower_v3_to_v1_v2(v3_prog)
    assert v1_lowered.name == "egraph_bridge_demo"
    compiler = HLXV3Compiler(hardware=RTX5090_SM120A)
    eg_out = compiler.superoptimize_with_egraph(v3_prog, verify_equivalence=True)
    assert eg_out["equivalent_programs_represented"] >= 2
    assert len(eg_out["optimized_v3_program"].nodes) == 0


def test_hlxc_cli_check_compile_inspect_benchmark_and_error_exit(tmp_path: Path, capsys) -> None:
    """Verify `hlxc` CLI subcommands (`check`, `compile`, `inspect`, `benchmark`) and fail-closed exit code."""
    hlx_file = tmp_path / "swiglu.hlx"
    hlx_file.write_text(CANONICAL_QWEN4_SWIGLU_E8_HLXV3, encoding="utf-8", newline="\n")
    hlxb_file = tmp_path / "swiglu.hlxb"
    ptx_file = tmp_path / "swiglu.ptx"
    cache_dir = tmp_path / "cli_cache"

    assert hlxc_main(["check", str(hlx_file), "--hw", "rtx5090_sm120a"]) == 0
    chk_out = json.loads(capsys.readouterr().out)
    assert chk_out["ok"] is True
    assert chk_out["zero_spill_verified"] is True

    assert (
        hlxc_main(
            [
                "compile",
                str(hlx_file),
                "--target",
                "ptx87",
                "-o",
                str(ptx_file),
                "--emit-hlxb",
                str(hlxb_file),
                "--cache-dir",
                str(cache_dir),
            ]
        )
        == 0
    )
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["ok"] is True
    assert hlxb_file.read_bytes()[:6] == HLXB_V3_HEADER
    assert ".version 8.7" in ptx_file.read_text(encoding="utf-8")

    assert hlxc_main(["inspect", str(hlxb_file)]) == 0
    ins_out = json.loads(capsys.readouterr().out)
    assert ins_out["ok"] is True
    assert ins_out["program"] == "qwen4_swiglu_e8"

    # Fail-closed exit code 2 when SMEM overflows on DGX Spark!
    high_smem_file = tmp_path / "tma_192kb.hlx"
    high_smem_file.write_text(CANONICAL_HIGH_SMEM_TMA_HLXV3, encoding="utf-8", newline="\n")
    assert hlxc_main(["check", str(high_smem_file), "--hw", "dgx_spark_sm121a"]) == 2
    err_out = json.loads(capsys.readouterr().err)
    assert err_out["ok"] is False
    assert err_out["error_type"] == "TierSpillError"

    # End-to-end benchmark CLI returns 0 and `ok == True`
    assert hlxc_main(["benchmark"]) == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["ok"] is True


def test_end_to_end_benchmark_summary() -> None:
    """Direct API check of `benchmark_hlx_v3_toolchain()`."""
    rep = benchmark_hlx_v3_toolchain()
    assert rep["ok"] is True
    assert rep["compression"]["compression_ratio_vs_python"] >= 6.0
    assert rep["cache"]["warm_reload_median_ms"] < 5.0
    assert rep["silicon_budgets"]["dgx_spark_192kb_rejected"] is True
    assert rep["silicon_budgets"]["ple_vram_bytes"] == 0
    assert rep["proof_carrying_ledger"]["promoted_count"] == 3
    assert rep["proof_carrying_ledger"]["bogus_rejected_count"] == 3
    assert rep["proof_carrying_ledger"]["integrity_valid"] is True
