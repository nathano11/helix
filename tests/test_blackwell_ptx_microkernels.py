"""Rigorous CPU-verified pytest suite for Wave 19B: Bare-Metal Blackwell PTX Micro-Kernels.

Covers all 4 pillars on CPU (`CUDA_VISIBLE_DEVICES=""`):
  - Lazy `torch` / `triton` / `numpy` import check (all pure-Python PTX simulators, emitters,
    syntax validators, and roofline models execute without importing heavy dependencies)
  - Pillar 1: `lop3.b32` Single-Cycle 3-Input Boolean LUT `E8` Sign/Parity Unpacker
              (`256/256` truth tables, `256/256` E8 patterns across all modes, `14 -> 2` = `7.0x` cut,
              exact agreement with `E8` Shell-1 Type-B codebook)
  - Pillar 2: `prmt.b32` Hardware Byte-Permute `NVFP4 (E2M1)` -> `FP16x2` Unpacker
              (`16/16` codes x `8` nibble positions, exact `-0.0 = 0x8000` & `+/-0.5 = 0x3800/0xB800`,
              `0` SMEM reads/spills/LUTs, cross-verified vs Wave 13C `NVFP4PackedTensor`)
  - Pillar 3: Register-Only Distributed Warp-Shuffle `tANS` Decoder (`1,024` entries across `32`
              lanes x `32` regs/lane, `smem_bytes_read == 0`, `smem_bank_conflicts == 0`,
              `0` bit errors against `tans_lattice_codec`)
  - Pillar 4: PTX 8.7 (`sm_120a`/`sm_121a`) Syntax Validator, Register-Pressure Roofline,
              full benchmark verifier, fail-closed negative controls, and strict LF check.
"""
from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.blackwell_ptx_microkernels import (
    BLACKWELL_PTX_TARGETS,
    DEFAULT_TANS_ENTRIES_PER_LANE,
    DEFAULT_TANS_TABLE_LOG,
    DEFAULT_TANS_TABLE_SIZE,
    E2M1_EXACT_FP16_BITS,
    FP16X2_E2M1_SCALE_2P14,
    FP16_HALF_BITS,
    FP16_ONE_BITS,
    LOP3_BLACKWELL_OPS,
    LOP3_INSTRUCTION_CUT_RATIO,
    LOP3_LUT_AND_OR,
    LOP3_LUT_MUX,
    LOP3_LUT_OR_AND,
    LOP3_LUT_XOR3,
    LOP3_LUT_XOR_AND,
    LOP3_NAIVE_ALU_OPS,
    LOP3_TA,
    LOP3_TB,
    LOP3_TC,
    WARP_SIZE,
    benchmark_blackwell_ptx_microkernels,
    build_warp_shfl_tans_register_table,
    compute_lop3_immlut,
    emit_lop3_e8_signs_ptx,
    emit_prmt_nvfp4_to_fp16x2_ptx,
    emit_warp_shfl_tans_cuda_source,
    emit_warp_shfl_tans_ptx,
    estimate_blackwell_ptx_register_roofline,
    ptx_lop3_b32,
    ptx_lop3_unpack_e8_signs,
    ptx_mul_rn_f16x2,
    ptx_prmt_b32,
    ptx_prmt_unpack_nvfp4_to_fp16x2,
    reference_nvfp4_u32_to_fp16_bits,
    reference_unpack_e8_signs_naive,
    validate_ptx_snippet,
    verify_lop3_e8_signs_exhaustive,
    verify_prmt_nvfp4_exhaustive,
    warp_shfl_tans_decode,
    warp_shfl_tans_decode_py,
    warp_shfl_tans_lookup_step,
)
from qwen_learning.e8_lattice_compressor import build_e8_shell_256_codebook
from qwen_learning.subbyte_blackwell_nvfp4_e8_kernel import (
    pack_nvfp4_e2m1_e4m3,
    unpack_nvfp4_e2m1_e4m3,
)
from qwen_learning.tans_lattice_codec import (
    tans_decode_e8_codes,
    tans_encode_e8_codes,
)


def test_lazy_torch_and_triton_import() -> None:
    """Importing blackwell_ptx_microkernels and running pure-Python PTX APIs must NOT import torch/triton."""
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import qwen_learning.blackwell_ptx_microkernels as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'; "
        "assert 'triton' not in sys.modules, 'triton was imported eagerly'; "
        "p1 = m.verify_lop3_e8_signs_exhaustive(); "
        "assert p1['bit_exact_pct'] == 100.0 and p1['instruction_cut_ratio'] == 7.0; "
        "p2 = m.verify_prmt_nvfp4_exhaustive(); "
        "assert p2['bit_exact_pct'] == 100.0 and p2['smem_reads'] == 0 and p2['smem_spills'] == 0; "
        "tbl = m.build_warp_shfl_tans_register_table(list(range(1024)), table_log=10); "
        "assert tbl.entries_per_lane == 32 and tbl.smem_bytes_allocated == 0; "
        "vals, tel = m.warp_shfl_tans_lookup_step(tbl, [i * 33 % 1024 for i in range(32)]); "
        "assert vals == [i * 33 % 1024 for i in range(32)] and tel['smem_bytes_read'] == 0; "
        "v1 = m.validate_ptx_snippet(m.emit_lop3_e8_signs_ptx('sm_120a'), require_zero_smem=True, strict=True); "
        "v2 = m.validate_ptx_snippet(m.emit_prmt_nvfp4_to_fp16x2_ptx('sm_121a'), require_zero_smem=True, strict=True); "
        "v3 = m.validate_ptx_snippet(m.emit_warp_shfl_tans_ptx('sm_120a'), require_zero_smem=True, strict=True); "
        "assert v1['valid'] and v2['valid'] and v3['valid']; "
        "roof = m.estimate_blackwell_ptx_register_roofline(); "
        "assert roof['kernels']['lop3_e8_sign_parity']['instruction_cut_ratio'] == 7.0; "
        "assert 'torch' not in sys.modules, 'pure-Python helpers imported torch'; "
        "assert 'triton' not in sys.modules, 'pure-Python helpers imported triton'; "
        "print('LAZY_PTX_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_PTX_OK" in proc.stdout


def test_pillar1_lop3_immlut_and_exhaustive_256_e8_patterns() -> None:
    """Pillar 1: Exhaustive 256/256 immLut & 256/256 E8 sign/parity bit-exactness with 14 -> 2 cut."""
    # 1. Verify canonical truth-table immediates
    assert compute_lop3_immlut(lambda a, b, c: a ^ b ^ c) == LOP3_LUT_XOR3 == 0x96
    assert compute_lop3_immlut(lambda a, b, c: (a ^ b) & c) == LOP3_LUT_XOR_AND == 0x28
    assert compute_lop3_immlut(lambda a, b, c: (a | b) & c) == LOP3_LUT_OR_AND == 0xA8
    assert compute_lop3_immlut(lambda a, b, c: (a & b) | c) == LOP3_LUT_AND_OR == 0xEA
    assert compute_lop3_immlut(lambda a, b, c: (a & c) | (b & ~c)) == LOP3_LUT_MUX == 0xE4

    # 2. All 256 immLut values obey the PTX ISA truth-table basis identity (low byte & all 4 bytes)
    for lut in range(256):
        assert (ptx_lop3_b32(LOP3_TA, LOP3_TB, LOP3_TC, lut) & 0xFF) == lut
        assert ptx_lop3_b32(0xF0F0F0F0, 0xCCCCCCCC, 0xAAAAAAAA, lut) == (lut * 0x01010101)
    a_v, b_v, c_v = 0xA5C3F012, 0x3C965A78, 0xF00FF00F
    for lut in (0x00, 0x28, 0x6A, 0x96, 0xA8, 0xE4, 0xEA, 0xFF):
        got = ptx_lop3_b32(a_v, b_v, c_v, lut)
        expected = 0
        for bit_i in range(32):
            idx = (((a_v >> bit_i) & 1) << 2) | (((b_v >> bit_i) & 1) << 1) | ((c_v >> bit_i) & 1)
            expected |= ((lut >> idx) & 1) << bit_i
        assert got == expected

    # 3. Exhaustive 256/256 E8 sign/parity patterns
    rep = verify_lop3_e8_signs_exhaustive()
    assert rep["immlut_truth_tables_verified"] == 256
    assert rep["immlut_mismatches"] == 0
    assert rep["patterns_verified"] == 256
    assert rep["bit_mismatches"] == 0
    assert rep["even_parity_violations"] == 0
    assert rep["unique_even_parity_shell_vectors"] == 256
    assert rep["unique_coset_vectors"] == 256
    assert rep["naive_alu_ops"] == LOP3_NAIVE_ALU_OPS == 14
    assert rep["lop3_instructions"] == LOP3_BLACKWELL_OPS == 2
    assert rep["instruction_cut_ratio"] == pytest.approx(LOP3_INSTRUCTION_CUT_RATIO)
    assert rep["instruction_cut_ratio"] == pytest.approx(7.0)
    assert rep["smem_bytes_read"] == 0
    assert rep["bit_exact_pct"] == 100.0

    # 4. Cross-check the 128 even-parity Shell-1 Type-B vectors directly against E8 codebook[112:240]
    e8_cb = build_e8_shell_256_codebook(device="cpu", dtype=torch.float16)
    cb_type_b_set = {tuple(float(v) for v in row.tolist()) for row in e8_cb[112:240]}
    assert len(cb_type_b_set) == 128
    unpacked_type_b_set = {
        ptx_lop3_unpack_e8_signs(code, mode="even_parity_shell").values_f16
        for code in range(128)
    }
    assert unpacked_type_b_set == cb_type_b_set

    # 5. Upper 128 codes (bit 7 = 1) in even_parity_shell produce exact +/-1.0 even-parity vectors
    for code in range(128, 256):
        res = ptx_lop3_unpack_e8_signs(code, mode="even_parity_shell")
        assert res.shell_bit == 1
        assert res.mag_fp16_bits == FP16_ONE_BITS
        assert bin(res.signs8_bits).count("1") % 2 == 0
        assert all(abs(v) == 1.0 for v in res.values_f16)

    # 6. Zero-lane masking (E8-1p6bit Type-A) guarantees clean +0.0 (0x0000, never -0.0 0x8000!)
    res_sparse = ptx_lop3_unpack_e8_signs(0x7F, mode="even_parity_shell", nz_mask_8=0b0010_0100)
    for lane in range(8):
        if lane in (2, 5):
            assert res_sparse.fp16_bits[lane] in (FP16_HALF_BITS, FP16_HALF_BITS | 0x8000)
        else:
            assert res_sparse.fp16_bits[lane] == 0x0000

    # 7. Torch uint8 tensor API + sequence/bytes API match naive reference bit-for-bit
    u8_grid = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    f16_grid = ptx_lop3_unpack_e8_signs(u8_grid, mode="coset")
    assert f16_grid.shape == (16, 16, 8) and f16_grid.dtype == torch.float16
    bits_grid = (f16_grid.view(torch.int16).to(torch.int32) & 0xFFFF).reshape(256, 8)
    for code in range(256):
        _, _, ref_bits = reference_unpack_e8_signs_naive(code, mode="coset")
        assert tuple(int(x) for x in bits_grid[code].tolist()) == ref_bits

    seq_res = ptx_lop3_unpack_e8_signs([0, 85, 170, 255])
    bytes_res = ptx_lop3_unpack_e8_signs(bytes([0, 85, 170, 255]))
    assert [r.fp16_bits for r in seq_res] == [r.fp16_bits for r in bytes_res]


def test_pillar2_prmt_nvfp4_exhaustive_ieee754_half2() -> None:
    """Pillar 2: Exhaustive 16/16 E2M1 x 8 nibble prmt.b32 IEEE-754 FP16x2 bit-exactness."""
    # 1. Verify ptx_prmt_b32 exact f4e byte permute & bit-3 sign-extension semantics
    assert ptx_prmt_b32(0x11223344, 0xAABBCCDD, 0x7654) == 0xAABBCCDD
    assert ptx_prmt_b32(0x11223344, 0xAABBCCDD, 0x3210) == 0x11223344
    assert ptx_prmt_b32(0x11223344, 0xAABBCCDD, 0x4073) == 0xDD44AA11
    # Sign extension: byte 3 of a = 0x80 (MSB=1 -> 0xFF), byte 0 of a = 0x7F (MSB=0 -> 0x00)
    assert ptx_prmt_b32(0x8000007F, 0x00000000, 0x8B8B) == 0x00FF00FF

    # 2. Verify non-FTZ mul.rn.f16x2 preserves subnormal +/-0.5 and signed -0.0
    assert ptx_mul_rn_f16x2(0x82000200, FP16X2_E2M1_SCALE_2P14) == 0xB8003800  # (+0.5, -0.5)
    assert ptx_mul_rn_f16x2(0x80000000, FP16X2_E2M1_SCALE_2P14) == 0x80000000  # (+0.0, -0.0)

    # 3. Exhaustive 16 codes x 8 nibble positions verification
    rep = verify_prmt_nvfp4_exhaustive()
    assert rep["e2m1_codes_verified"] == 16
    assert rep["nibble_positions_verified"] == 8
    assert rep["exhaustive_code_position_pairs"] == 128
    assert rep["mismatches_contiguous"] == 0
    assert rep["mismatches_strided_mma"] == 0
    assert rep["neg_zero_0x8000_preserved"] is True
    assert rep["subnormal_half_0x3800_0xB800_exact"] is True
    assert rep["smem_reads"] == 0
    assert rep["smem_spills"] == 0
    assert rep["lut_reads"] == 0
    assert rep["prmt_instructions_per_u32"] == 4
    assert rep["bit_exact_pct"] == 100.0

    # 4. Explicit check of every single one of the 16 E2M1 codes packed into 2 uint32 words
    word_pos = 0x76543210  # nibbles 0..7 = +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0
    word_neg = 0xFEDCBA98  # nibbles 8..15 = -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    res_pos = ptx_prmt_unpack_nvfp4_to_fp16x2(word_pos, layout="contiguous")
    res_neg = ptx_prmt_unpack_nvfp4_to_fp16x2(word_neg, layout="contiguous")
    assert res_pos.fp16_bits == E2M1_EXACT_FP16_BITS[:8]
    assert res_neg.fp16_bits == E2M1_EXACT_FP16_BITS[8:]
    assert res_pos.fp16_bits == reference_nvfp4_u32_to_fp16_bits(word_pos)
    assert res_neg.fp16_bits == reference_nvfp4_u32_to_fp16_bits(word_neg)

    # 5. Cross-verify torch int32 & uint8 tensor paths AND live Wave 13C NVFP4PackedTensor!
    t_i32 = torch.tensor([word_pos, word_neg - (1 << 32)], dtype=torch.int32)
    t_f16 = ptx_prmt_unpack_nvfp4_to_fp16x2(t_i32)
    assert t_f16.shape == (2, 8) and t_f16.dtype == torch.float16
    got_bits = (t_f16.view(torch.int16).to(torch.int32) & 0xFFFF).reshape(-1).tolist()
    assert tuple(got_bits) == E2M1_EXACT_FP16_BITS

    # Live integration with Wave 13C pack_nvfp4_e2m1_e4m3 -> unpack via prmt.b32 -> scale!
    g = torch.Generator().manual_seed(1902)
    x = torch.randn((4, 64), generator=g, dtype=torch.float32) * 1.75
    nv_pkg = pack_nvfp4_e2m1_e4m3(x)
    unpacked_nibbles_f16 = ptx_prmt_unpack_nvfp4_to_fp16x2(nv_pkg.packed_u8)
    assert unpacked_nibbles_f16.shape == (4, 64) and unpacked_nibbles_f16.dtype == torch.float16
    # Apply the exact same two-level E4M3FN + tensor_scale from Wave 13C and assert exact parity!
    blk_s = nv_pkg.block_scales_u8.view(torch.float8_e4m3fn).to(torch.float32)
    eff_s = (blk_s * nv_pkg.tensor_scale.reshape(1, 1)).repeat_interleave(16, dim=-1)
    dequant_prmt = unpacked_nibbles_f16.to(torch.float32) * eff_s
    dequant_ref = unpack_nvfp4_e2m1_e4m3(nv_pkg, dtype=torch.float32)
    assert torch.equal(dequant_prmt, dequant_ref)


def test_pillar3_warp_shfl_tans_zero_smem_and_bit_exact() -> None:
    """Pillar 3: Register-only distributed warp-shuffle tANS has 0 bit errors & 0 SMEM reads."""
    # 1. Verify exact 32-lane x 32-reg table distribution (owner = state & 31, slot = state >> 5)
    raw_table = [(s * 2654435761) & 0xFFFFFFFF for s in range(DEFAULT_TANS_TABLE_SIZE)]
    reg_tbl = build_warp_shfl_tans_register_table(raw_table, table_log=DEFAULT_TANS_TABLE_LOG)
    assert reg_tbl.table_size == 1024
    assert reg_tbl.warp_size == WARP_SIZE == 32
    assert reg_tbl.entries_per_lane == DEFAULT_TANS_ENTRIES_PER_LANE == 32
    assert reg_tbl.smem_bytes_allocated == 0
    assert reg_tbl.total_register_table_bytes == 4096
    assert reg_tbl.per_lane_register_bytes == 128

    for state in range(DEFAULT_TANS_TABLE_SIZE):
        assert reg_tbl.lane_registers[state & 31][state >> 5] == raw_table[state]

    # 2. Adversarial 32-way same-bank conflict lookup: ALL 32 lanes hit bank 7 (states 7, 39, ..., 999)!
    # Baseline SMEM suffers 31-way bank conflict; register-only warp shuffle suffers 0!
    same_bank_states = [(k << 5) | 7 for k in range(32)]
    got_entries, step_tel = warp_shfl_tans_lookup_step(reg_tbl, same_bank_states)
    assert got_entries == [raw_table[s] for s in same_bank_states]
    assert step_tel["smem_bytes_read"] == 0
    assert step_tel["smem_bank_conflicts"] == 0
    assert step_tel["baseline_smem_bytes_read"] == 128
    assert step_tel["baseline_smem_bank_conflicts"] == 31

    # 3. Bit-exact parity vs tans_lattice_codec across diverse code distributions & chunk sizes
    g = torch.Generator().manual_seed(1903)
    test_cases = [
        ("heavy_tailed_e8", (torch.randn((64, 64), generator=g).abs() * 18.0).clamp(0, 255).to(torch.uint8), 0),
        ("uniform_all_256", torch.randint(0, 256, (32, 48), generator=g, dtype=torch.uint8), 0),
        ("odd_tail_non_mult32", torch.randint(0, 64, (137,), generator=g, dtype=torch.uint8), 0),
        ("multi_chunk_stream", torch.randint(0, 128, (3000,), generator=g, dtype=torch.uint8), 512),
        ("single_symbol_const", torch.full((128,), 42, dtype=torch.uint8), 0),
    ]

    for name, codes_u8, chunk_syms in test_cases:
        stream = tans_encode_e8_codes(
            codes_u8, num_lanes=32, table_log=10, chunk_symbols=chunk_syms, backend="cpu"
        )
        ref_dec = tans_decode_e8_codes(stream, backend="cpu")
        shfl_dec, tel = warp_shfl_tans_decode(stream, return_telemetry=True)

        assert torch.equal(shfl_dec, codes_u8), f"{name}: mismatch vs original"
        assert torch.equal(shfl_dec, ref_dec), f"{name}: mismatch vs tans_decode_e8_codes"
        assert tel["smem_bytes_allocated"] == 0
        assert tel["smem_bytes_read"] == 0
        assert tel["smem_bank_conflicts"] == 0
        assert tel["entries_per_lane"] == 32
        assert tel["baseline_smem_bytes_read"] == int(codes_u8.numel()) * 4
        assert tel["smem_reads_eliminated_pct"] == 100.0
        if name in ("heavy_tailed_e8", "uniform_all_256", "multi_chunk_stream"):
            assert tel["baseline_smem_bank_conflicts"] > 0

    # 4. Pure-Python warp_shfl_tans_decode_py bit-exact parity on odd_tail_non_mult32
    small_codes = torch.randint(0, 256, (211,), generator=g, dtype=torch.uint8)
    s_small = tans_encode_e8_codes(small_codes, num_lanes=32, table_log=10, backend="cpu")
    py_out, py_tel = warp_shfl_tans_decode_py(
        decode_table_u32=[int(v) & 0xFFFFFFFF for v in s_small.decode_table_i32.tolist()],
        bitstream_u32=[int(v) & 0xFFFFFFFF for v in s_small.bitstream_i32.tolist()],
        init_states=s_small.init_states_i32.tolist(),
        lane_bit_offs=s_small.lane_bit_offs_i64.tolist(),
        lane_sym_counts=s_small.lane_sym_counts_i32.tolist(),
        chunk_out_offs=s_small.chunk_out_offs_i64.tolist(),
        num_symbols=s_small.num_symbols,
        table_log=s_small.table_log,
        payload_bits=s_small.payload_bits,
    )
    assert py_out == small_codes.tolist()
    assert py_tel["smem_bytes_read"] == 0 and py_tel["smem_bank_conflicts"] == 0

    # 5. Emitted CUDA C++ kernel source sanity (uses __shfl_sync, owner_lane, local_idx, ZERO __shared__)
    cuda_src = emit_warp_shfl_tans_cuda_source(table_log=10)
    assert "__shfl_sync(0xFFFFFFFFu, reg_tbl[k], (int)owner_lane)" in cuda_src
    assert "state & 31u" in cuda_src
    assert "state >> 5" in cuda_src
    assert "uint32_t reg_tbl[32];" in cuda_src
    assert "__shared__" not in cuda_src


def test_pillar4_ptx_syntax_validation_roofline_and_benchmark() -> None:
    """Pillar 4: Emitted PTX 8.7 snippets validate cleanly on sm_120a/sm_121a + full benchmark ok."""
    for tgt in BLACKWELL_PTX_TARGETS:
        p1_ptx = emit_lop3_e8_signs_ptx(target=tgt)
        v1 = validate_ptx_snippet(p1_ptx, require_zero_smem=True, strict=True)
        assert v1["valid"] is True
        assert v1["target"] == tgt
        assert v1["lop3_instructions"] == 4  # 2 in parity func + 2 in sign_pair_to_h2 func
        assert v1["smem_load_instructions"] == 0
        assert v1["smem_store_instructions"] == 0

        p2_c_ptx = emit_prmt_nvfp4_to_fp16x2_ptx(target=tgt, layout="contiguous")
        v2_c = validate_ptx_snippet(p2_c_ptx, require_zero_smem=True, strict=True)
        assert v2_c["valid"] is True
        assert v2_c["prmt_instructions"] == 4
        assert v2_c["mul_f16x2_instructions"] == 4
        assert v2_c["lop3_instructions"] == 2
        assert v2_c["smem_load_instructions"] == 0
        assert v2_c["smem_store_instructions"] == 0

        p2_s_ptx = emit_prmt_nvfp4_to_fp16x2_ptx(target=tgt, layout="strided_mma")
        v2_s = validate_ptx_snippet(p2_s_ptx, require_zero_smem=True, strict=True)
        assert v2_s["valid"] is True
        assert v2_s["prmt_instructions"] == 4
        assert v2_s["mul_f16x2_instructions"] == 4
        assert v2_s["total_instructions"] < v2_c["total_instructions"]

        p3_ptx = emit_warp_shfl_tans_ptx(target=tgt, table_log=10)
        v3 = validate_ptx_snippet(p3_ptx, require_zero_smem=True, strict=True)
        assert v3["valid"] is True
        assert v3["shfl_sync_instructions"] == 32
        assert v3["smem_load_instructions"] == 0
        assert v3["smem_store_instructions"] == 0

    # Roofline register-pressure & occupancy model
    roof = estimate_blackwell_ptx_register_roofline()
    for dev_key in ("sm_120a_rtx5090", "sm_121a_spark_gb10"):
        occ = roof["hardware"][dev_key]["kernel_occupancy"]
        for k_name, k_occ in occ.items():
            assert k_occ["spills_to_local_mem"] is False, f"{dev_key}/{k_name} spilled registers"
            assert k_occ["occupancy_pct"] >= 60.0

    # Full end-to-end benchmark verifier
    report = benchmark_blackwell_ptx_microkernels(seed=2026, tans_m_rows=32, tans_n_cols=256)
    assert report["ok"] is True
    assert report["pillar1_lop3_e8_signs"]["bit_exact_pct"] == 100.0
    assert report["pillar1_lop3_e8_signs"]["instruction_cut_ratio"] == pytest.approx(7.0)
    assert report["pillar1_lop3_e8_signs"]["torch_tensor_mismatches"] == 0
    assert report["pillar2_prmt_nvfp4_fp16x2"]["bit_exact_pct"] == 100.0
    assert report["pillar2_prmt_nvfp4_fp16x2"]["smem_reads"] == 0
    assert report["pillar2_prmt_nvfp4_fp16x2"]["smem_spills"] == 0
    assert report["pillar2_prmt_nvfp4_fp16x2"]["torch_tensor_mismatches"] == 0
    assert report["pillar3_warp_shfl_tans"]["bit_exact_pct"] == 100.0
    assert report["pillar3_warp_shfl_tans"]["bit_errors_vs_original"] == 0
    assert report["pillar3_warp_shfl_tans"]["bit_errors_vs_tans_codec"] == 0
    assert report["pillar3_warp_shfl_tans"]["smem_bytes_read"] == 0
    assert report["pillar3_warp_shfl_tans"]["smem_bank_conflicts"] == 0
    assert report["pillar4_ptx_validation"]["all_snippets_valid"] is True
    assert all(report["negative_controls"].values())


def test_fail_closed_negative_controls() -> None:
    """Negative controls: invalid immLut, prmt sel, truncated bitstream, out-of-range state, bad PTX."""
    # 1. Invalid lop3.b32 immLut
    for bad_lut in (-1, 256, 0x1FF, True, False, 1.5, "0x96"):
        with pytest.raises(ValueError):
            ptx_lop3_b32(0, 0, 0, bad_lut)  # type: ignore[arg-type]

    # 2. Invalid E8 code / mode / mag_fp16_bits / tensor dtype
    for bad_code in (-1, 256, True):
        with pytest.raises(ValueError):
            ptx_lop3_unpack_e8_signs(bad_code)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ptx_lop3_unpack_e8_signs(0, mode="invalid_mode")
    with pytest.raises(ValueError):
        ptx_lop3_unpack_e8_signs(0, mag_fp16_bits=0x7C00)  # FP16 +Inf rejected
    with pytest.raises(ValueError):
        ptx_lop3_unpack_e8_signs(torch.zeros((4,), dtype=torch.int32))

    # 3. Invalid prmt.b32 selector & NVFP4 inputs
    for bad_sel in (-1, 0x10000, True):
        with pytest.raises(ValueError):
            ptx_prmt_b32(0, 0, bad_sel)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ptx_prmt_unpack_nvfp4_to_fp16x2(-1)
    with pytest.raises(ValueError):
        ptx_prmt_unpack_nvfp4_to_fp16x2(1 << 32)
    with pytest.raises(ValueError):
        ptx_prmt_unpack_nvfp4_to_fp16x2(0, layout="bad_layout")
    with pytest.raises(ValueError):
        ptx_prmt_unpack_nvfp4_to_fp16x2(torch.zeros((2, 3), dtype=torch.uint8))  # 3 % 4 != 0

    # 4. Truncated bitstream & out-of-range tANS states (initial, lookup step, & transition)
    g = torch.Generator().manual_seed(1904)
    codes = torch.randint(0, 128, (512,), generator=g, dtype=torch.uint8)
    stream = tans_encode_e8_codes(codes, num_lanes=32, table_log=10, backend="cpu")

    # 4a. Truncated bitstream (sliced in half)
    half_words = max(1, int(stream.bitstream_i32.numel()) // 2)
    with pytest.raises(ValueError, match="Truncated"):
        warp_shfl_tans_decode(dc_replace(stream, bitstream_i32=stream.bitstream_i32[:half_words].clone()))

    # 4b. Truncated bitstream (missing 2 trailing pad words)
    with pytest.raises(ValueError, match="Truncated"):
        warp_shfl_tans_decode(dc_replace(stream, bitstream_i32=stream.bitstream_i32[:-2].clone()))

    # 4c. Truncated payload_bits smaller than bits actually read
    with pytest.raises(ValueError, match="Truncated"):
        warp_shfl_tans_decode(dc_replace(stream, payload_bits=max(0, stream.payload_bits - 64)))

    # 4d. Out-of-range initial tANS state (>= 1024 and < 0)
    bad_init_hi = stream.init_states_i32.clone()
    bad_init_hi[0, 5] = 1024
    with pytest.raises(ValueError, match="Out-of-range"):
        warp_shfl_tans_decode(dc_replace(stream, init_states_i32=bad_init_hi))

    bad_init_lo = stream.init_states_i32.clone()
    bad_init_lo[0, 3] = -1
    with pytest.raises(ValueError, match="Out-of-range"):
        warp_shfl_tans_decode(dc_replace(stream, init_states_i32=bad_init_lo))

    # 4e. Out-of-range tANS lookup step state directly
    reg_tbl = build_warp_shfl_tans_register_table(list(range(1024)), table_log=10)
    with pytest.raises(ValueError, match="Out-of-range"):
        warp_shfl_tans_lookup_step(reg_tbl, [0] * 31 + [1024])
    with pytest.raises(ValueError, match="Out-of-range"):
        warp_shfl_tans_lookup_step(reg_tbl, [-5] + [0] * 31)

    # 4f. Corrupted decode_table causing out-of-range transitioned state
    bad_tbl = stream.decode_table_i32.clone()
    st0 = int(stream.init_states_i32[0, 0].item())
    bad_tbl[st0] = (0xFFF << 12)
    with pytest.raises(ValueError, match="Out-of-range"):
        warp_shfl_tans_decode(dc_replace(stream, decode_table_i32=bad_tbl))

    # 4g. Wrong lane count (!= 32)
    with pytest.raises(ValueError, match="32 warp lanes"):
        warp_shfl_tans_decode(dc_replace(stream, num_lanes=16))

    # 5. Malformed PTX snippets rejected cleanly
    bad_immlut_ptx = emit_lop3_e8_signs_ptx("sm_120a").replace("0x96;", "0x1FF;")
    with pytest.raises(ValueError, match="immLut"):
        validate_ptx_snippet(bad_immlut_ptx, strict=True)

    bad_ftz_ptx = emit_prmt_nvfp4_to_fp16x2_ptx("sm_120a").replace("mul.rn.f16x2", "mul.rn.ftz.f16x2")
    with pytest.raises(ValueError, match="ftz"):
        validate_ptx_snippet(bad_ftz_ptx, strict=True)

    bad_smem_ptx = emit_warp_shfl_tans_ptx("sm_120a").replace(
        "mov.b32 r_entry, 0;", "ld.shared.b32 r_entry, [r_state];"
    )
    with pytest.raises(ValueError, match="Zero-SMEM"):
        validate_ptx_snippet(bad_smem_ptx, require_zero_smem=True, strict=True)

    bad_target_ptx = emit_lop3_e8_signs_ptx("sm_120a").replace(".target sm_120a", ".target sm_80")
    with pytest.raises(ValueError, match="Blackwell target"):
        validate_ptx_snippet(bad_target_ptx, strict=True)


def test_strict_lf_line_endings_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 19B files must use strict LF (`\\n`, zero `\\r`) and zero unregistered uppercase tokens."""
    repo_root = Path(__file__).resolve().parents[1]
    mod_path = repo_root / "qwen_learning" / "blackwell_ptx_microkernels.py"
    test_path = repo_root / "tests" / "test_blackwell_ptx_microkernels.py"

    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p.name}; expected strict LF"

    mod_text = mod_path.read_text(encoding="utf-8")
    token_re = re.compile(r"HELIX_[A-Z0-9_]+")
    assert token_re.findall(mod_text) == []
