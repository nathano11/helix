"""Wave 12A Test Suite: Native llama.cpp (ggml) C++/CUDA Structs & GGUF v3 Exporter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen_learning.blackwell_kv_kernel import (
    pack_k_e8_1p6bit,
    pack_v_e8_phi_shell,
    unpack_k_e8_1p6bit,
    unpack_v_e8_phi_shell,
)
from qwen_learning.tans_lattice_codec import (
    tans_decode_e8_codes,
    tans_encode_e8_codes,
)
from scripts.export_helix_gguf import (
    BLOCK_BYTES_E8_1BIT,
    BLOCK_BYTES_E8_1P6BIT,
    BLOCK_BYTES_E8_KV,
    GGML_TYPE_F32,
    GGML_TYPE_HLX_E8_1BIT,
    GGML_TYPE_HLX_E8_1P6BIT,
    GGML_TYPE_HLX_E8_KV,
    GGML_TYPE_HLX_E8_TANS,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUFFormatError,
    GGUFTensorSpec,
    TANS_HEADER_BYTES,
    TANS_MAGIC_U32,
    export_checkpoint_to_gguf,
    main as export_cli_main,
    pack_e8_1bit_blocks,
    pack_e8_1p6bit_blocks,
    pack_e8_kv_blocks,
    pack_e8_tans_stream,
    read_helix_gguf,
    unpack_e8_1bit_blocks,
    unpack_e8_1p6bit_blocks,
    unpack_e8_kv_blocks,
    unpack_e8_tans_stream,
    verify_helix_gguf,
    write_helix_gguf,
)

CPP_DIR = REPO_ROOT / "cpp" / "helix_ggml"
HEADER_PATH = CPP_DIR / "ggml_helix_e8.h"
CPP_PATH = CPP_DIR / "ggml_helix_e8.cpp"
MMVQ_CU_PATH = CPP_DIR / "mmvq_helix_e8.cu"
FATTN_CU_PATH = CPP_DIR / "fattn_helix_e8kv.cu"
README_PATH = CPP_DIR / "README.md"
EXPORTER_PATH = REPO_ROOT / "scripts" / "export_helix_gguf.py"


# =============================================================================
# 1. Exact C/C++ Struct Sizes, Alignment, Enum IDs, CUDA Kernels & LF-Only
# =============================================================================

def test_cpp_header_and_source_exact_struct_sizes_and_enums() -> None:
    hdr = HEADER_PATH.read_text(encoding="utf-8")
    cpp = CPP_PATH.read_text(encoding="utf-8")

    # Verify exact compile-time byte-size constants in ggml_helix_e8.h
    assert "#define HELIX_E8_1BIT_BYTES        34u" in hdr
    assert "#define HELIX_E8_1P6BIT_BYTES      54u" in hdr
    assert "#define HELIX_E8_KV_BYTES          88u" in hdr
    assert "#define HELIX_E8_KV_XNOR_BYTES     120u" in hdr
    assert "#define HELIX_E8_TANS_HDR_BYTES    536u" in hdr

    # Verify GGML_TYPE_HELIX_E8_* enum IDs match Python exporter IDs
    assert f"GGML_TYPE_HELIX_E8_1BIT   = {GGML_TYPE_HLX_E8_1BIT}" in hdr
    assert f"GGML_TYPE_HELIX_E8_1P6BIT = {GGML_TYPE_HLX_E8_1P6BIT}" in hdr
    assert f"GGML_TYPE_HELIX_E8_TANS   = {GGML_TYPE_HLX_E8_TANS}" in hdr
    assert f"GGML_TYPE_HELIX_E8_KV     = {GGML_TYPE_HLX_E8_KV}" in hdr

    # Verify static_assert ABI checks in ggml_helix_e8.cpp
    assert "static_assert(sizeof(block_helix_e8_1bit) == HELIX_E8_1BIT_BYTES" in cpp
    assert "static_assert(sizeof(block_helix_e8_1p6bit) == HELIX_E8_1P6BIT_BYTES" in cpp
    assert "static_assert(sizeof(block_helix_e8_tans) == HELIX_E8_TANS_HDR_BYTES" in cpp
    assert "static_assert(sizeof(block_helix_e8_kv) == HELIX_E8_KV_BYTES" in cpp
    assert "static_assert(sizeof(block_helix_e8_kv_xnor) == HELIX_E8_KV_XNOR_BYTES" in cpp

    # Verify exact Python struct byte sizes match C header constants
    assert BLOCK_BYTES_E8_1BIT == 34
    assert BLOCK_BYTES_E8_1P6BIT == 54
    assert BLOCK_BYTES_E8_KV == 88
    assert TANS_HEADER_BYTES == 536

    # Verify packed binary sizes of 1 block each
    b_1bit = pack_e8_1bit_blocks(np.zeros((1, 32), dtype=np.uint8), np.array([1.0], dtype=np.float16))
    b_1p6 = pack_e8_1p6bit_blocks(np.zeros((1, 52), dtype=np.uint8), np.array([1.0], dtype=np.float16))
    b_kv = pack_e8_kv_blocks(
        np.zeros((1, 52), dtype=np.uint8),
        np.array([1.0], dtype=np.float16),
        np.zeros((1, 32), dtype=np.uint8),
        np.array([1.0], dtype=np.float16),
    )
    assert len(b_1bit) == 34
    assert len(b_1p6) == 54
    assert len(b_kv) == 88


def test_cuda_kernels_and_readme_present_with_lf_only() -> None:
    mmvq = MMVQ_CU_PATH.read_text(encoding="utf-8")
    fattn = FATTN_CU_PATH.read_text(encoding="utf-8")
    readme = README_PATH.read_text(encoding="utf-8")

    # Verify key Blackwell CUDA kernel entry points & register-resident tANS decode
    for sym in (
        "mmvq_helix_e8_1bit_kernel",
        "mmvq_helix_e8_1p6bit_kernel",
        "mmvq_helix_e8_tans_kernel",
        "ggml_cuda_mmvq_helix_e8_tans",
        "__shfl_down_sync",
    ):
        assert sym in mmvq

    for sym in (
        "fattn_helix_l2_xnor_screen_kernel",
        "fattn_helix_e8kv_decode_kernel",
        "ggml_cuda_fattn_helix_e8kv_decode",
        "__popcll",
    ):
        assert sym in fattn

    # Verify README covers both RTX 5090 sm_120a and DGX Spark aarch64 GB10 sm_121a
    assert "sm_120a" in readme
    assert "sm_121a" in readme
    assert "DGX Spark" in readme

    # Strict LF-only check across all Wave 12A deliverables
    for p in (HEADER_PATH, CPP_PATH, MMVQ_CU_PATH, FATTN_CU_PATH, README_PATH, EXPORTER_PATH, Path(__file__)):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p}"


# =============================================================================
# 2. Numerical Parity (< 1e-5 Max Abs Error) & Bit-Exact tANS Round-Trip
# =============================================================================

def test_numerical_parity_e8_1bit_1p6bit_tans_and_e8kv() -> None:
    torch.manual_seed(2026)
    n_blocks = 8
    d = 256
    x = torch.randn(n_blocks, d, dtype=torch.float32)

    # A. E8-1bit (phi-Shell E8-256, 34 B/block) parity
    v_codes, v_scales, v_cb, _ = pack_v_e8_phi_shell(x, orbit_mode="auto")
    v_ref = unpack_v_e8_phi_shell(v_codes, v_scales, v_cb)
    raw_1bit = pack_e8_1bit_blocks(v_codes, v_scales.reshape(-1))
    assert len(raw_1bit) == n_blocks * 34
    dec_codes, dec_scales = unpack_e8_1bit_blocks(raw_1bit, n_blocks)
    v_gguf = unpack_v_e8_phi_shell(
        torch.from_numpy(dec_codes.copy()),
        torch.from_numpy(dec_scales.copy()).reshape(n_blocks, 1),
        v_cb,
    )
    max_err_1bit = float((v_ref - v_gguf).abs().max().item())
    assert max_err_1bit < 1e-5

    # B. E8-1.6bit (E8/(3*E8) Voronoi zero-LUT, 54 B/block) parity
    k_trits, k_scales = pack_k_e8_1p6bit(x)
    k_ref = unpack_k_e8_1p6bit(k_trits, k_scales, head_dim=d)
    raw_1p6 = pack_e8_1p6bit_blocks(k_trits, k_scales.reshape(-1))
    assert len(raw_1p6) == n_blocks * 54
    dec_trits, dec_k_scales = unpack_e8_1p6bit_blocks(raw_1p6, n_blocks)
    k_gguf = unpack_k_e8_1p6bit(
        torch.from_numpy(dec_trits.copy()),
        torch.from_numpy(dec_k_scales.copy()).reshape(n_blocks, 1),
        head_dim=d,
    )
    max_err_1p6 = float((k_ref - k_gguf).abs().max().item())
    assert max_err_1p6 < 1e-5

    # C. E8-tANS (32-way warp-interleaved tANS, L=1024) 0-bit-error round-trip
    flat_codes = v_codes.reshape(-1)
    tans_stream = tans_encode_e8_codes(flat_codes, table_log=10, num_lanes=32)
    ref_syms = tans_decode_e8_codes(tans_stream, backend="cpu").reshape(-1).numpy()
    raw_tans = pack_e8_tans_stream(tans_stream)
    hdr_info, gguf_syms = unpack_e8_tans_stream(raw_tans)
    assert hdr_info["magic"] == TANS_MAGIC_U32
    assert hdr_info["num_symbols"] == int(flat_codes.numel())
    assert np.array_equal(ref_syms, gguf_syms)
    assert np.array_equal(flat_codes.numpy(), gguf_syms)

    # D. Paired E8-KV (88 B/head/tok) round-trip parity
    raw_kv = pack_e8_kv_blocks(k_trits, k_scales.reshape(-1), v_codes, v_scales.reshape(-1))
    assert len(raw_kv) == n_blocks * 88
    rk_t, rk_s, rv_c, rv_s = unpack_e8_kv_blocks(raw_kv, n_blocks)
    k_from_kv = unpack_k_e8_1p6bit(torch.from_numpy(rk_t.copy()), torch.from_numpy(rk_s.copy()).reshape(n_blocks, 1), d)
    v_from_kv = unpack_v_e8_phi_shell(torch.from_numpy(rv_c.copy()), torch.from_numpy(rv_s.copy()).reshape(n_blocks, 1), v_cb)
    assert float((k_ref - k_from_kv).abs().max().item()) < 1e-5
    assert float((v_ref - v_from_kv).abs().max().item()) < 1e-5


# =============================================================================
# 3. Bit-Exact GGUF v3 Round-Trip + Checkpoint CLI Export with --verify
# =============================================================================

def test_gguf_v3_round_trip_all_helix_types_and_metadata(tmp_path: Path) -> None:
    torch.manual_seed(7)
    x = torch.randn(4, 256, dtype=torch.float32)
    v_codes, v_scales, _, _ = pack_v_e8_phi_shell(x, orbit_mode="auto")
    k_trits, k_scales = pack_k_e8_1p6bit(x)
    tans_stream = tans_encode_e8_codes(v_codes.reshape(-1), table_log=10, num_lanes=32)

    raw_1bit = pack_e8_1bit_blocks(v_codes, v_scales.reshape(-1))
    raw_1p6 = pack_e8_1p6bit_blocks(k_trits, k_scales.reshape(-1))
    raw_tans = pack_e8_tans_stream(tans_stream)
    raw_kv = pack_e8_kv_blocks(k_trits, k_scales.reshape(-1), v_codes, v_scales.reshape(-1))
    norm_f32 = np.ones((256,), dtype=np.float32).tobytes()

    specs = [
        GGUFTensorSpec(name="blk.0.ffn_gate.weight", dims=(4, 256), ggml_type=GGML_TYPE_HLX_E8_1BIT, data=raw_1bit),
        GGUFTensorSpec(name="blk.0.attn_k.weight", dims=(4, 256), ggml_type=GGML_TYPE_HLX_E8_1P6BIT, data=raw_1p6),
        GGUFTensorSpec(name="blk.0.ffn_down.tans", dims=(len(raw_tans),), ggml_type=GGML_TYPE_HLX_E8_TANS, data=raw_tans),
        GGUFTensorSpec(name="blk.0.kv_cache.e8kv", dims=(4, 256), ggml_type=GGML_TYPE_HLX_E8_KV, data=raw_kv),
        GGUFTensorSpec(name="blk.0.attn_norm.weight", dims=(256,), ggml_type=GGML_TYPE_F32, data=norm_f32),
    ]
    gguf_path = tmp_path / "qwen4_micro_helix.gguf"
    meta = {
        "general.architecture": "qwen4_moe",
        "general.name": "Qwen4-35B-A3B-E8",
        "helix.kv.max_context_tokens": 100_000_000,
        "helix.kv.pyramid_levels": 3,
    }
    summary = write_helix_gguf(gguf_path, specs, meta)
    assert summary["tensor_count"] == 5
    assert gguf_path.read_bytes()[:4] == GGUF_MAGIC

    ver = verify_helix_gguf(gguf_path, expected_tensors=specs)
    assert ver["verified"] is True
    assert ver["version"] == GGUF_VERSION

    view = read_helix_gguf(gguf_path, verify_integrity=True)
    assert view.metadata["helix.kv.max_context_tokens"] == 100_000_000
    assert view.metadata["helix.kv.pyramid_levels"] == 3
    assert view.metadata["helix.kv.nvme_page_bytes"] == 12288
    assert view.metadata["helix.tans.table_log"] == 10
    assert view.metadata["helix.tans.num_lanes"] == 32
    for exp in specs:
        assert view.tensors[exp.name].data == exp.data
        assert view.tensors[exp.name].ggml_type == exp.ggml_type
        assert view.tensors[exp.name].dims == exp.dims


def test_cli_checkpoint_export_and_verify(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "Qwen4-35B-A3B-E8"
    ckpt_dir.mkdir()
    torch.manual_seed(42)

    # Create a miniature safetensors checkpoint + manifest + config
    tensors = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.randn(4, 256, dtype=torch.float32),
        "model.layers.0.input_layernorm.weight": torch.ones(256, dtype=torch.float32),
    }
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "helix_compression_manifest.json").write_text(
        json.dumps({"schema": "helix.stream_compress_hf_model.v1", "version": "2.2.0"}),
        encoding="utf-8",
    )
    (ckpt_dir / "config.json").write_text(
        json.dumps({"num_hidden_layers": 40, "hidden_size": 2048, "num_experts": 256, "num_experts_per_tok": 8}),
        encoding="utf-8",
    )

    out_gguf = tmp_path / "exported.gguf"
    rc = export_cli_main([
        "--input", str(ckpt_dir),
        "--output", str(out_gguf),
        "--quant-mode", "e8_1bit",
        "--max-context-tokens", "100000000",
        "--pyramid-levels", "3",
        "--verify",
    ])
    assert rc == 0
    assert out_gguf.is_file()

    view = read_helix_gguf(out_gguf, verify_integrity=True)
    assert view.metadata["helix.kv.max_context_tokens"] == 100_000_000
    assert view.metadata["helix.kv.pyramid_levels"] == 3
    assert view.metadata["qwen4_moe.block_count"] == 40
    assert view.tensors["model.layers.0.mlp.experts.0.gate_proj.weight"].ggml_type == GGML_TYPE_HLX_E8_1BIT
    assert len(view.tensors["model.layers.0.mlp.experts.0.gate_proj.weight"].data) == 4 * 34


# =============================================================================
# 4. Negative Controls (Fail-Closed on Corrupt Magic / Version / CRC / Size)
# =============================================================================

def test_negative_controls_fail_closed(tmp_path: Path) -> None:
    torch.manual_seed(99)
    x = torch.randn(2, 256, dtype=torch.float32)
    v_codes, v_scales, _, _ = pack_v_e8_phi_shell(x, orbit_mode="auto")
    raw_1bit = pack_e8_1bit_blocks(v_codes, v_scales.reshape(-1))
    spec = GGUFTensorSpec(name="w0", dims=(2, 256), ggml_type=GGML_TYPE_HLX_E8_1BIT, data=raw_1bit)
    good_path = tmp_path / "good.gguf"
    write_helix_gguf(good_path, [spec])
    good_bytes = good_path.read_bytes()

    # 1. Corrupted GGUF magic -> fail closed
    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + good_bytes[4:])
    with pytest.raises(GGUFFormatError, match="Invalid GGUF magic"):
        read_helix_gguf(bad_magic)

    # 2. Unsupported GGUF version -> fail closed
    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(good_bytes[:4] + struct.pack("<I", 99) + good_bytes[8:])
    with pytest.raises(GGUFFormatError, match="Unsupported GGUF version"):
        read_helix_gguf(bad_ver)

    # 3. Corrupted payload byte (CRC32 / SHA-256 mismatch) -> fail closed
    bad_crc = tmp_path / "bad_crc.gguf"
    flipped = bytearray(good_bytes)
    flipped[-1] ^= 0xFF
    bad_crc.write_bytes(bytes(flipped))
    with pytest.raises(GGUFFormatError, match="CRC32 mismatch"):
        read_helix_gguf(bad_crc)

    # 4. Corrupted tANS magic -> fail closed
    tans_stream = tans_encode_e8_codes(v_codes.reshape(-1), table_log=10, num_lanes=32)
    raw_tans = bytearray(pack_e8_tans_stream(tans_stream))
    raw_tans[0] ^= 0xFF
    with pytest.raises(GGUFFormatError, match="Corrupted tANS magic"):
        unpack_e8_tans_stream(bytes(raw_tans))

    # 5. Truncated block size -> fail closed
    bad_size_spec = GGUFTensorSpec(name="w_bad", dims=(2, 256), ggml_type=GGML_TYPE_HLX_E8_1BIT, data=raw_1bit[:-1])
    with pytest.raises(GGUFFormatError, match="byte size"):
        write_helix_gguf(tmp_path / "bad_size.gguf", [bad_size_spec])


# =============================================================================
# 5. Optional Native C++17 Compiler Parity Check (Skips Gracefully if Absent)
# =============================================================================

def test_optional_cpp_compiler_parity(tmp_path: Path) -> None:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++ compiler (g++/clang++) in PATH; skipping live C++ compile parity step")

    driver = tmp_path / "parity_driver.cpp"
    driver.write_text(
        '#include "ggml_helix_e8.h"\n'
        "#include <cmath>\n"
        "#include <cstdio>\n"
        "int main() {\n"
        "    float x[256];\n"
        "    for (int i = 0; i < 256; ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f);\n"
        "    block_helix_e8_1p6bit blk;\n"
        "    quantize_row_helix_e8_1p6bit_ref(x, &blk, 256, 1.35f);\n"
        "    float dec[256];\n"
        "    dequantize_row_helix_e8_1p6bit(&blk, dec, 256, 0.0f);\n"
        "    float dot_ref = 0.0f, dot_vec = 0.0f;\n"
        "    for (int i = 0; i < 256; ++i) dot_ref += dec[i] * x[i];\n"
        "    ggml_vec_dot_helix_e8_1p6bit(256, &dot_vec, &blk, x, 0.0f);\n"
        "    if (std::fabs(dot_ref - dot_vec) > 1e-5f) return 2;\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    exe = tmp_path / ("parity_driver.exe" if os.name == "nt" else "parity_driver")
    subprocess.run(
        [cxx, "-std=c++17", "-O2", f"-I{CPP_DIR}", str(CPP_PATH), str(driver), "-o", str(exe)],
        check=True,
    )
    res = subprocess.run([str(exe)], check=False)
    assert res.returncode == 0
