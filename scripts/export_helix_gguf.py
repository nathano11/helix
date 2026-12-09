#!/usr/bin/env python3
"""Wave 12A: Pure-Python + NumPy/PyTorch GGUF v3 Exporter for helix E8 / tANS / E8-KV.

Converts a compressed helix checkpoint (`.safetensors` + optional `helix_compression_manifest.json`
and `config.json`) into a valid GGUF v3 binary carrying native `ggml` E8/tANS/E8-KV tensor types
and metadata (`helix.kv.max_context_tokens`, `helix.kv.pyramid_levels`, `helix.e8.*`, `helix.tans.*`),
with `--verify` fail-closed round-trip byte-exactness and CRC32 integrity verification.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any
import zlib

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from safetensors import safe_open

from qwen_learning.blackwell_kv_kernel import (
    pack_k_e8_1p6bit,
    pack_v_e8_phi_shell,
    unpack_k_e8_1p6bit,
    unpack_v_e8_phi_shell,
)
from qwen_learning.e8_lattice_compressor import (
    build_e8_shell_256_codebook,
)
from qwen_learning.tans_lattice_codec import (
    DEFAULT_TANS_NUM_LANES,
    DEFAULT_TANS_TABLE_LOG,
    PackedTANSStream,
    build_tans_tables,
    tans_decode_e8_codes,
    tans_encode_e8_codes,
)

# =============================================================================
# 1. GGUF v3 & Native ggml E8/tANS/E8-KV Constants (Matches ggml_helix_e8.h)
# =============================================================================

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF v3 metadata value type tags
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# Standard upstream ggml_type IDs + Wave 12A E8/tANS/E8-KV extensions (40..43)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30
GGML_TYPE_HLX_E8_1BIT = 40
GGML_TYPE_HLX_E8_1P6BIT = 41
GGML_TYPE_HLX_E8_TANS = 42
GGML_TYPE_HLX_E8_KV = 43

QK_E8_1BIT = 256
QK_E8_1P6BIT = 256
QK_E8_KV = 256

BLOCK_BYTES_E8_1BIT = 34      # 2 B fp16 scale + 32 B uint8 E8-Shell-256 codes
BLOCK_BYTES_E8_1P6BIT = 54    # 2 B fp16 scale + 52 B 5-trits/byte Voronoi payload
BLOCK_BYTES_E8_KV = 88        # 54 B K + 34 B V
BLOCK_BYTES_E8_KV_XNOR = 120  # 88 B E8-KV + 32 B XNOR sign hash
TANS_HEADER_BYTES = 536       # 24 B scalar header + 512 B uint16[256] freqs
TANS_MAGIC_U32 = 0x4854414E   # "HTAN"
NVME_PAGE_BYTES = 12288       # Exact 3 x 4,096 B NVMe physical sectors

GGML_TYPE_BLOCK_SPEC: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_HLX_E8_1BIT: (QK_E8_1BIT, BLOCK_BYTES_E8_1BIT),
    GGML_TYPE_HLX_E8_1P6BIT: (QK_E8_1P6BIT, BLOCK_BYTES_E8_1P6BIT),
    GGML_TYPE_HLX_E8_TANS: (1, 1),  # byte-addressed variable-length tANS stream
    GGML_TYPE_HLX_E8_KV: (QK_E8_KV, BLOCK_BYTES_E8_KV),
}


class GGUFFormatError(ValueError):
    """Raised fail-closed on invalid GGUF magic, version, block size, or CRC/integrity mismatch."""


# =============================================================================
# 2. Byte-Exact Block Packers & Unpackers (Bit-Identical to ggml_helix_e8.h)
# =============================================================================

def pack_e8_1bit_blocks(codes_u8: np.ndarray | torch.Tensor, scales_fp16: np.ndarray | torch.Tensor) -> bytes:
    """Pack `(N_blk, 32)` uint8 E8-Shell-256 codes + `(N_blk,)` fp16 scales -> `N_blk * 34` bytes."""
    c_np = codes_u8.detach().cpu().numpy() if isinstance(codes_u8, torch.Tensor) else np.asarray(codes_u8)
    s_np = scales_fp16.detach().cpu().numpy() if isinstance(scales_fp16, torch.Tensor) else np.asarray(scales_fp16)
    c_np = np.ascontiguousarray(c_np, dtype=np.uint8)
    if c_np.ndim < 1 or c_np.shape[-1] != 32:
        raise ValueError(f"pack_e8_1bit_blocks expects trailing dim 32, got {c_np.shape}")
    c_2d = c_np.reshape(-1, 32)
    s_1d = np.ascontiguousarray(s_np, dtype=np.float16).reshape(-1)
    if c_2d.shape[0] != s_1d.shape[0]:
        raise ValueError(f"Block count mismatch: codes={c_2d.shape[0]}, scales={s_1d.shape[0]}")
    s_bytes = s_1d.view(np.uint8).reshape(-1, 2)
    packed = np.concatenate([s_bytes, c_2d], axis=1)
    assert packed.shape == (c_2d.shape[0], BLOCK_BYTES_E8_1BIT)
    return packed.tobytes()


def unpack_e8_1bit_blocks(raw: bytes, n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `n_blocks * 34` bytes -> `(codes_u8 [n_blocks, 32], scales_fp16 [n_blocks])`."""
    expected = int(n_blocks) * BLOCK_BYTES_E8_1BIT
    if len(raw) != expected:
        raise GGUFFormatError(f"e8_1bit payload size mismatch: got {len(raw)} B, expected {expected} B")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(int(n_blocks), BLOCK_BYTES_E8_1BIT)
    scales = np.ascontiguousarray(arr[:, :2]).view(np.float16).reshape(int(n_blocks))
    codes = np.ascontiguousarray(arr[:, 2:])
    return codes, scales


def pack_e8_1p6bit_blocks(trits_u8: np.ndarray | torch.Tensor, scales_fp16: np.ndarray | torch.Tensor) -> bytes:
    """Pack `(N_blk, 52)` uint8 5-trits/byte Voronoi payload + `(N_blk,)` fp16 scales -> `N_blk * 54` bytes."""
    t_np = trits_u8.detach().cpu().numpy() if isinstance(trits_u8, torch.Tensor) else np.asarray(trits_u8)
    s_np = scales_fp16.detach().cpu().numpy() if isinstance(scales_fp16, torch.Tensor) else np.asarray(scales_fp16)
    t_np = np.ascontiguousarray(t_np, dtype=np.uint8)
    if t_np.ndim < 1 or t_np.shape[-1] != 52:
        raise ValueError(f"pack_e8_1p6bit_blocks expects trailing dim 52, got {t_np.shape}")
    t_2d = t_np.reshape(-1, 52)
    s_1d = np.ascontiguousarray(s_np, dtype=np.float16).reshape(-1)
    if t_2d.shape[0] != s_1d.shape[0]:
        raise ValueError(f"Block count mismatch: trits={t_2d.shape[0]}, scales={s_1d.shape[0]}")
    s_bytes = s_1d.view(np.uint8).reshape(-1, 2)
    packed = np.concatenate([s_bytes, t_2d], axis=1)
    assert packed.shape == (t_2d.shape[0], BLOCK_BYTES_E8_1P6BIT)
    return packed.tobytes()


def unpack_e8_1p6bit_blocks(raw: bytes, n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `n_blocks * 54` bytes -> `(trits_u8 [n_blocks, 52], scales_fp16 [n_blocks])`."""
    expected = int(n_blocks) * BLOCK_BYTES_E8_1P6BIT
    if len(raw) != expected:
        raise GGUFFormatError(f"e8_1p6bit payload size mismatch: got {len(raw)} B, expected {expected} B")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(int(n_blocks), BLOCK_BYTES_E8_1P6BIT)
    scales = np.ascontiguousarray(arr[:, :2]).view(np.float16).reshape(int(n_blocks))
    trits = np.ascontiguousarray(arr[:, 2:])
    return trits, scales


def pack_e8_kv_blocks(
    k_trits_u8: np.ndarray | torch.Tensor,
    k_scales_fp16: np.ndarray | torch.Tensor,
    v_codes_u8: np.ndarray | torch.Tensor,
    v_scales_fp16: np.ndarray | torch.Tensor,
) -> bytes:
    """Pack paired E8-KV blocks (`54 B` K + `34 B` V = `88 B` per kv_head/token @ D=256)."""
    k_raw = pack_e8_1p6bit_blocks(k_trits_u8, k_scales_fp16)
    v_raw = pack_e8_1bit_blocks(v_codes_u8, v_scales_fp16)
    n_k = len(k_raw) // BLOCK_BYTES_E8_1P6BIT
    n_v = len(v_raw) // BLOCK_BYTES_E8_1BIT
    if n_k != n_v:
        raise ValueError(f"E8-KV block count mismatch: K={n_k}, V={n_v}")
    k_arr = np.frombuffer(k_raw, dtype=np.uint8).reshape(n_k, BLOCK_BYTES_E8_1P6BIT)
    v_arr = np.frombuffer(v_raw, dtype=np.uint8).reshape(n_v, BLOCK_BYTES_E8_1BIT)
    paired = np.concatenate([k_arr, v_arr], axis=1)
    assert paired.shape == (n_k, BLOCK_BYTES_E8_KV)
    return paired.tobytes()


def unpack_e8_kv_blocks(raw: bytes, n_blocks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack `n_blocks * 88` bytes -> `(k_trits, k_scales, v_codes, v_scales)`."""
    expected = int(n_blocks) * BLOCK_BYTES_E8_KV
    if len(raw) != expected:
        raise GGUFFormatError(f"e8_kv payload size mismatch: got {len(raw)} B, expected {expected} B")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(int(n_blocks), BLOCK_BYTES_E8_KV)
    k_trits, k_scales = unpack_e8_1p6bit_blocks(arr[:, :BLOCK_BYTES_E8_1P6BIT].tobytes(), n_blocks)
    v_codes, v_scales = unpack_e8_1bit_blocks(arr[:, BLOCK_BYTES_E8_1P6BIT:].tobytes(), n_blocks)
    return k_trits, k_scales, v_codes, v_scales


def pack_e8_tans_stream(stream: PackedTANSStream) -> bytes:
    """Serialize `PackedTANSStream` into the exact `block_helix_e8_tans` binary layout (536 B header + arrays)."""
    freqs = stream.freqs_u16.detach().cpu().numpy().astype(np.uint16).reshape(256)
    table_size = 1 << int(stream.table_log)
    if int(freqs.sum()) != table_size:
        raise ValueError(f"tANS freq sum {int(freqs.sum())} != {table_size}")

    init_states = stream.init_states_i32.detach().cpu().numpy().astype(np.uint16).reshape(-1)
    lane_bit_offs = stream.lane_bit_offs_i64.detach().cpu().numpy().astype(np.uint32).reshape(-1)
    lane_sym_counts = stream.lane_sym_counts_i32.detach().cpu().numpy().astype(np.uint32).reshape(-1)
    chunk_out_offs = stream.chunk_out_offs_i64.detach().cpu().numpy().astype(np.uint64).reshape(-1)
    bitstream = stream.bitstream_i32.detach().cpu().numpy().view(np.uint32).reshape(-1)

    header = struct.pack(
        "<IIHHIII",
        TANS_MAGIC_U32,
        int(stream.num_symbols),
        int(stream.table_log),
        int(stream.num_lanes),
        int(stream.num_chunks),
        int(stream.max_steps_per_chunk),
        int(bitstream.size),
    )
    assert len(header) + freqs.nbytes == TANS_HEADER_BYTES
    return b"".join([
        header,
        freqs.tobytes(),
        init_states.tobytes(),
        lane_bit_offs.tobytes(),
        lane_sym_counts.tobytes(),
        chunk_out_offs.tobytes(),
        bitstream.tobytes(),
    ])


def unpack_e8_tans_stream(raw: bytes) -> tuple[dict[str, Any], np.ndarray]:
    """Validate and decode a serialized `block_helix_e8_tans` binary stream (fail-closed)."""
    if len(raw) < TANS_HEADER_BYTES:
        raise GGUFFormatError(f"Truncated tANS header: {len(raw)} B < {TANS_HEADER_BYTES} B")
    magic, num_symbols, table_log, num_lanes, num_chunks, max_steps, bitstream_words = struct.unpack(
        "<IIHHIII", raw[:24]
    )
    if magic != TANS_MAGIC_U32:
        raise GGUFFormatError(f"Corrupted tANS magic: 0x{magic:08X} != 0x{TANS_MAGIC_U32:08X}")
    if not (8 <= table_log <= 12) or num_lanes == 0 or num_chunks == 0 or bitstream_words < 2:
        raise GGUFFormatError(
            f"Invalid tANS header params: table_log={table_log}, lanes={num_lanes}, "
            f"chunks={num_chunks}, words={bitstream_words}"
        )

    freqs = np.frombuffer(raw, dtype=np.uint16, count=256, offset=24)
    table_size = 1 << int(table_log)
    if int(freqs.sum()) != table_size:
        raise GGUFFormatError(f"tANS freq sum {int(freqs.sum())} != {table_size}")

    total_lanes = int(num_chunks) * int(num_lanes)
    off = TANS_HEADER_BYTES
    need = (
        off
        + total_lanes * 2
        + total_lanes * 4
        + total_lanes * 4
        + int(num_chunks) * 8
        + int(bitstream_words) * 4
    )
    if len(raw) < need:
        raise GGUFFormatError(f"Truncated tANS stream payload: {len(raw)} B < {need} B")

    init_states = np.frombuffer(raw, dtype=np.uint16, count=total_lanes, offset=off).reshape(num_chunks, num_lanes)
    off += total_lanes * 2
    lane_bit_offs = np.frombuffer(raw, dtype=np.uint32, count=total_lanes, offset=off).reshape(num_chunks, num_lanes)
    off += total_lanes * 4
    lane_sym_counts = np.frombuffer(raw, dtype=np.uint32, count=total_lanes, offset=off).reshape(num_chunks, num_lanes)
    off += total_lanes * 4
    chunk_out_offs = np.frombuffer(raw, dtype=np.uint64, count=num_chunks, offset=off)
    off += int(num_chunks) * 8
    bitstream = np.frombuffer(raw, dtype=np.uint32, count=bitstream_words, offset=off)

    decode_table_u32, _, _, _, _ = build_tans_tables(freqs.astype(np.int32), table_log=int(table_log))
    out_syms = np.zeros(int(num_symbols), dtype=np.uint8)
    for c in range(int(num_chunks)):
        c_base = int(chunk_out_offs[c])
        for lane in range(int(num_lanes)):
            state = int(init_states[c, lane])
            bit_pos = int(lane_bit_offs[c, lane])
            lane_len = int(lane_sym_counts[c, lane])
            for step in range(lane_len):
                entry = int(decode_table_u32[state])
                sym = entry & 0xFF
                nb = (entry >> 8) & 0x0F
                new_base = (entry >> 12) & 0xFFF
                w_idx = bit_pos >> 5
                b_off = bit_pos & 31
                if w_idx + 1 >= int(bitstream_words):
                    raise GGUFFormatError("tANS bitstream out-of-bounds read")
                w0 = int(bitstream[w_idx])
                w1 = int(bitstream[w_idx + 1]) & 0x00FFFFFF
                raw64 = w0 | (w1 << 32)
                bits = (raw64 >> b_off) & ((1 << nb) - 1) if nb > 0 else 0
                out_pos = c_base + step * int(num_lanes) + lane
                if out_pos >= int(num_symbols):
                    raise GGUFFormatError("tANS decoded symbol index out of bounds")
                out_syms[out_pos] = sym
                state = new_base + bits
                bit_pos += nb

    header_info = {
        "magic": magic,
        "num_symbols": num_symbols,
        "table_log": table_log,
        "num_lanes": num_lanes,
        "num_chunks": num_chunks,
        "max_steps_chunk": max_steps,
        "bitstream_words": bitstream_words,
    }
    return header_info, out_syms


# =============================================================================
# 3. GGUF v3 Binary Writer, Reader, and Fail-Closed Verifier
# =============================================================================

@dataclass
class GGUFTensorSpec:
    """Single tensor entry to serialize into a GGUF v3 archive."""

    name: str
    dims: tuple[int, ...]
    ggml_type: int
    data: bytes

    def expected_min_bytes(self) -> int:
        if self.ggml_type not in GGML_TYPE_BLOCK_SPEC:
            raise GGUFFormatError(f"Unsupported ggml_type {self.ggml_type} for tensor {self.name!r}")
        blck_size, type_size = GGML_TYPE_BLOCK_SPEC[self.ggml_type]
        if self.ggml_type == GGML_TYPE_HLX_E8_TANS:
            return TANS_HEADER_BYTES
        ne = int(math.prod(self.dims)) if self.dims else 0
        if ne % blck_size != 0:
            raise GGUFFormatError(
                f"Tensor {self.name!r} numel {ne} is not divisible by block size {blck_size}"
            )
        return (ne // blck_size) * type_size


@dataclass
class GGUFFileView:
    """Parsed GGUF v3 file representation returned by `read_helix_gguf`."""

    version: int
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, GGUFTensorSpec] = field(default_factory=dict)
    alignment: int = GGUF_DEFAULT_ALIGNMENT


def _align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_value(val: Any) -> tuple[int, bytes]:
    if isinstance(val, bool):
        return GGUF_TYPE_BOOL, struct.pack("<?", val)
    if isinstance(val, int):
        if 0 <= val <= 0xFFFFFFFF:
            return GGUF_TYPE_UINT32, struct.pack("<I", val)
        if 0 <= val <= 0xFFFFFFFFFFFFFFFF:
            return GGUF_TYPE_UINT64, struct.pack("<Q", val)
        return GGUF_TYPE_INT64, struct.pack("<q", val)
    if isinstance(val, float):
        return GGUF_TYPE_FLOAT32, struct.pack("<f", val)
    if isinstance(val, str):
        return GGUF_TYPE_STRING, _pack_gguf_string(val)
    if isinstance(val, (list, tuple)):
        if not val:
            return GGUF_TYPE_ARRAY, struct.pack("<IQ", GGUF_TYPE_UINT32, 0)
        first = val[0]
        if isinstance(first, float):
            elem_type = GGUF_TYPE_FLOAT32
            body = b"".join(struct.pack("<f", float(x)) for x in val)
        elif isinstance(first, bool):
            elem_type = GGUF_TYPE_BOOL
            body = b"".join(struct.pack("<?", bool(x)) for x in val)
        elif isinstance(first, int):
            elem_type = GGUF_TYPE_UINT32
            body = b"".join(struct.pack("<I", int(x)) for x in val)
        elif isinstance(first, str):
            elem_type = GGUF_TYPE_STRING
            body = b"".join(_pack_gguf_string(str(x)) for x in val)
        else:
            raise TypeError(f"Unsupported GGUF array element type: {type(first)!r}")
        return GGUF_TYPE_ARRAY, struct.pack("<IQ", elem_type, len(val)) + body
    raise TypeError(f"Unsupported GGUF metadata value type: {type(val)!r}")


def _unpack_gguf_string(buf: memoryview, off: int) -> tuple[str, int]:
    if off + 8 > len(buf):
        raise GGUFFormatError("Unexpected EOF reading GGUF string length")
    (nbytes,) = struct.unpack_from("<Q", buf, off)
    off += 8
    if off + nbytes > len(buf):
        raise GGUFFormatError("Unexpected EOF reading GGUF string payload")
    s = bytes(buf[off : off + nbytes]).decode("utf-8")
    return s, off + nbytes


def _unpack_gguf_scalar(buf: memoryview, off: int, vtype: int) -> tuple[Any, int]:
    if vtype == GGUF_TYPE_STRING:
        return _unpack_gguf_string(buf, off)
    fmt_map: dict[int, tuple[str, int]] = {
        GGUF_TYPE_UINT8: ("<B", 1),
        GGUF_TYPE_INT8: ("<b", 1),
        GGUF_TYPE_UINT16: ("<H", 2),
        GGUF_TYPE_INT16: ("<h", 2),
        GGUF_TYPE_UINT32: ("<I", 4),
        GGUF_TYPE_INT32: ("<i", 4),
        GGUF_TYPE_FLOAT32: ("<f", 4),
        GGUF_TYPE_BOOL: ("<?", 1),
        GGUF_TYPE_UINT64: ("<Q", 8),
        GGUF_TYPE_INT64: ("<q", 8),
        GGUF_TYPE_FLOAT64: ("<d", 8),
    }
    if vtype not in fmt_map:
        raise GGUFFormatError(f"Unknown GGUF metadata value type: {vtype}")
    fmt, sz = fmt_map[vtype]
    if off + sz > len(buf):
        raise GGUFFormatError(f"Unexpected EOF reading GGUF scalar type {vtype}")
    (val,) = struct.unpack_from(fmt, buf, off)
    return val, off + sz


def _unpack_gguf_value(buf: memoryview, off: int, vtype: int) -> tuple[Any, int]:
    if vtype == GGUF_TYPE_ARRAY:
        if off + 12 > len(buf):
            raise GGUFFormatError("Unexpected EOF reading GGUF array header")
        elem_type, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        items: list[Any] = []
        for _ in range(count):
            v, off = _unpack_gguf_value(buf, off, elem_type)
            items.append(v)
        return items, off
    return _unpack_gguf_scalar(buf, off, vtype)


def compute_payload_integrity(tensors: list[GGUFTensorSpec]) -> tuple[int, str]:
    """Compute canonical CRC32 and SHA-256 across ordered tensor payloads."""
    crc = 0
    sha = hashlib.sha256()
    for t in tensors:
        name_b = t.name.encode("utf-8")
        crc = zlib.crc32(name_b, crc)
        crc = zlib.crc32(t.data, crc)
        sha.update(name_b)
        sha.update(struct.pack("<I", t.ggml_type))
        sha.update(t.data)
    return crc & 0xFFFFFFFF, sha.hexdigest()


def write_helix_gguf(
    out_path: Path | str,
    tensors: list[GGUFTensorSpec],
    metadata: dict[str, Any] | None = None,
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> dict[str, Any]:
    """Atomically write a valid GGUF v3 binary with 32-byte aligned payloads and CRC32/SHA-256."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of 2, got {alignment}")

    # Validate every tensor block size before touching disk
    for t in tensors:
        min_b = t.expected_min_bytes()
        if t.ggml_type == GGML_TYPE_HLX_E8_TANS:
            if len(t.data) < min_b:
                raise GGUFFormatError(f"tANS tensor {t.name!r} shorter than header ({len(t.data)} < {min_b})")
        elif len(t.data) != min_b:
            raise GGUFFormatError(
                f"Tensor {t.name!r} byte size {len(t.data)} != expected {min_b} for ggml_type={t.ggml_type}"
            )

    crc32_val, sha256_hex = compute_payload_integrity(tensors)
    meta: dict[str, Any] = {
        "general.alignment": int(alignment),
        "helix.format_version": 1,
        "helix.e8.voronoi_shift": 0.25,
        "helix.e8.hadamard_seed": 2026,
        "helix.tans.table_log": int(DEFAULT_TANS_TABLE_LOG),
        "helix.tans.num_lanes": int(DEFAULT_TANS_NUM_LANES),
        "helix.kv.max_context_tokens": 100_000_000,
        "helix.kv.pyramid_levels": 3,
        "helix.kv.nvme_page_bytes": int(NVME_PAGE_BYTES),
    }
    if metadata:
        meta.update(metadata)
    meta["helix.payload_crc32"] = int(crc32_val)
    meta["helix.parity_sha256"] = str(sha256_hex)

    # Encode header + metadata KVs
    parts: list[bytes] = [
        GGUF_MAGIC,
        struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(meta)),
    ]
    for k, v in meta.items():
        vtype, vbytes = _pack_gguf_value(v)
        parts.append(_pack_gguf_string(str(k)))
        parts.append(struct.pack("<I", vtype))
        parts.append(vbytes)

    # Compute relative aligned tensor offsets inside data section
    rel_offsets: list[int] = []
    cur_rel = 0
    for t in tensors:
        cur_rel = _align_up(cur_rel, alignment)
        rel_offsets.append(cur_rel)
        cur_rel += len(t.data)

    # Encode tensor info table
    for t, rel_off in zip(tensors, rel_offsets):
        parts.append(_pack_gguf_string(t.name))
        parts.append(struct.pack("<I", len(t.dims)))
        for d in t.dims:
            parts.append(struct.pack("<Q", int(d)))
        parts.append(struct.pack("<IQ", int(t.ggml_type), int(rel_off)))

    header_blob = b"".join(parts)
    data_start = _align_up(len(header_blob), alignment)
    pad_hdr = b"\x00" * (data_start - len(header_blob))

    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp.open("wb") as fh:
            fh.write(header_blob)
            if pad_hdr:
                fh.write(pad_hdr)
            written_rel = 0
            for t, rel_off in zip(tensors, rel_offsets):
                if rel_off > written_rel:
                    fh.write(b"\x00" * (rel_off - written_rel))
                    written_rel = rel_off
                fh.write(t.data)
                written_rel += len(t.data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass

    return {
        "path": str(out),
        "file_bytes": int(out.stat().st_size),
        "tensor_count": len(tensors),
        "metadata_count": len(meta),
        "payload_crc32": crc32_val,
        "parity_sha256": sha256_hex,
    }


def read_helix_gguf(path: Path | str, *, verify_integrity: bool = True) -> GGUFFileView:
    """Read and validate a GGUF v3 file (fail-closed on bad magic, version, block size, or CRC32)."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 24:
        raise GGUFFormatError(f"Truncated GGUF file ({len(raw)} B < 24 B): {p}")
    buf = memoryview(raw)
    if bytes(buf[:4]) != GGUF_MAGIC:
        raise GGUFFormatError(f"Invalid GGUF magic {bytes(buf[:4])!r}; expected {GGUF_MAGIC!r}")
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", buf, 4)
    if version != GGUF_VERSION:
        raise GGUFFormatError(f"Unsupported GGUF version {version}; expected {GGUF_VERSION}")

    off = 24
    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        key, off = _unpack_gguf_string(buf, off)
        if off + 4 > len(buf):
            raise GGUFFormatError(f"Unexpected EOF reading metadata type for {key!r}")
        (vtype,) = struct.unpack_from("<I", buf, off)
        off += 4
        val, off = _unpack_gguf_value(buf, off, vtype)
        metadata[key] = val

    alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise GGUFFormatError(f"Invalid GGUF alignment {alignment}")

    raw_infos: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(tensor_count):
        tname, off = _unpack_gguf_string(buf, off)
        if off + 4 > len(buf):
            raise GGUFFormatError(f"Unexpected EOF reading n_dims for {tname!r}")
        (n_dims,) = struct.unpack_from("<I", buf, off)
        off += 4
        if off + n_dims * 8 + 12 > len(buf):
            raise GGUFFormatError(f"Unexpected EOF reading tensor info for {tname!r}")
        dims = tuple(struct.unpack_from(f"<{n_dims}Q", buf, off))
        off += n_dims * 8
        ggml_type, rel_off = struct.unpack_from("<IQ", buf, off)
        off += 12
        raw_infos.append((tname, dims, ggml_type, rel_off))

    data_start = _align_up(off, alignment)
    if data_start > len(raw):
        raise GGUFFormatError(f"Truncated GGUF data section: data_start={data_start} > file_size={len(raw)}")

    tensors_ordered: list[GGUFTensorSpec] = []
    tensors_map: dict[str, GGUFTensorSpec] = {}
    for idx, (tname, dims, ggml_type, rel_off) in enumerate(raw_infos):
        if ggml_type not in GGML_TYPE_BLOCK_SPEC:
            raise GGUFFormatError(f"Unknown ggml_type {ggml_type} for tensor {tname!r}")
        abs_start = data_start + rel_off
        if ggml_type == GGML_TYPE_HLX_E8_TANS:
            # Byte-addressed stream: length is dims[0] if 1-D byte tensor
            nbytes = int(math.prod(dims)) if dims else 0
            if nbytes < TANS_HEADER_BYTES:
                raise GGUFFormatError(f"tANS tensor {tname!r} too short: {nbytes} B")
        else:
            blck_size, type_size = GGML_TYPE_BLOCK_SPEC[ggml_type]
            ne = int(math.prod(dims)) if dims else 0
            if ne % blck_size != 0:
                raise GGUFFormatError(
                    f"Tensor {tname!r} numel {ne} not divisible by block size {blck_size}"
                )
            nbytes = (ne // blck_size) * type_size
        abs_end = abs_start + nbytes
        if abs_start < data_start or abs_end > len(raw):
            raise GGUFFormatError(
                f"Tensor {tname!r} byte range [{abs_start}, {abs_end}] exceeds file length {len(raw)}"
            )
        payload = bytes(buf[abs_start:abs_end])
        if verify_integrity and ggml_type == GGML_TYPE_HLX_E8_TANS:
            # Validate tANS header magic and bounds fail-closed
            unpack_e8_tans_stream(payload)
        spec = GGUFTensorSpec(name=tname, dims=dims, ggml_type=ggml_type, data=payload)
        tensors_ordered.append(spec)
        tensors_map[tname] = spec

    if verify_integrity:
        crc32_calc, sha256_calc = compute_payload_integrity(tensors_ordered)
        if "helix.payload_crc32" in metadata:
            expected_crc = int(metadata["helix.payload_crc32"])
            if crc32_calc != expected_crc:
                raise GGUFFormatError(
                    f"GGUF payload CRC32 mismatch: got 0x{crc32_calc:08X}, expected 0x{expected_crc:08X}"
                )
        if "helix.parity_sha256" in metadata:
            expected_sha = str(metadata["helix.parity_sha256"])
            if sha256_calc != expected_sha:
                raise GGUFFormatError(
                    f"GGUF payload SHA-256 mismatch: got {sha256_calc}, expected {expected_sha}"
                )

    return GGUFFileView(
        version=int(version),
        metadata=metadata,
        tensors=tensors_map,
        alignment=alignment,
    )


def verify_helix_gguf(path: Path | str, expected_tensors: list[GGUFTensorSpec] | None = None) -> dict[str, Any]:
    """Fail-closed round-trip verifier for an exported GGUF v3 file."""
    view = read_helix_gguf(path, verify_integrity=True)
    if expected_tensors is not None:
        if len(view.tensors) != len(expected_tensors):
            raise GGUFFormatError(
                f"Tensor count mismatch: read {len(view.tensors)}, expected {len(expected_tensors)}"
            )
        for exp in expected_tensors:
            got = view.tensors.get(exp.name)
            if got is None:
                raise GGUFFormatError(f"Missing tensor {exp.name!r} in GGUF file")
            if got.dims != exp.dims or got.ggml_type != exp.ggml_type or got.data != exp.data:
                raise GGUFFormatError(f"Byte-exact round-trip mismatch for tensor {exp.name!r}")
    return {
        "verified": True,
        "version": view.version,
        "tensor_count": len(view.tensors),
        "metadata_count": len(view.metadata),
        "payload_crc32": view.metadata.get("helix.payload_crc32"),
        "parity_sha256": view.metadata.get("helix.parity_sha256"),
    }


# =============================================================================
# 4. Checkpoint (.safetensors + Manifest) -> GGUF v3 Exporter
# =============================================================================

def _load_safetensors_dir(input_dir: Path) -> dict[str, torch.Tensor]:
    """Load all tensors from a single-file or sharded `.safetensors` directory."""
    tensors: dict[str, torch.Tensor] = {}
    idx_path = input_dir / "model.safetensors.index.json"
    single_path = input_dir / "model.safetensors"
    shard_paths: list[Path] = []
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        seen: set[str] = set()
        for shard_rel in idx.get("weight_map", {}).values():
            if shard_rel not in seen:
                seen.add(shard_rel)
                shard_paths.append(input_dir / shard_rel)
    elif single_path.is_file():
        shard_paths.append(single_path)
    else:
        shard_paths = sorted(input_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {input_dir}")

    for sp in shard_paths:
        with safe_open(str(sp), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                tensors[k] = fh.get_tensor(k)
    return tensors


def _quantize_2d_weight_to_spec(
    name: str,
    w: torch.Tensor,
    quant_mode: str,
    meta: dict[str, Any],
) -> GGUFTensorSpec:
    """Quantize a 2D weight matrix `(M, K)` (K % 256 == 0) into native E8/tANS GGUF tensor."""
    m_rows, k_cols = int(w.shape[0]), int(w.shape[1])
    if k_cols % QK_E8_1BIT != 0:
        raise ValueError(f"Weight {name!r} K={k_cols} must be divisible by {QK_E8_1BIT}")
    w_f32 = w.detach().to("cpu", dtype=torch.float32)
    n_blk = k_cols // QK_E8_1BIT
    w_blk = w_f32.reshape(m_rows * n_blk, QK_E8_1BIT)

    if quant_mode == "e8_1p6bit":
        trits, scales = pack_k_e8_1p6bit(w_blk)
        payload = pack_e8_1p6bit_blocks(trits, scales.reshape(-1))
        return GGUFTensorSpec(name=name, dims=(m_rows, k_cols), ggml_type=GGML_TYPE_HLX_E8_1P6BIT, data=payload)

    # e8_1bit or e8_tans
    codes, scales, _, used_radii = pack_v_e8_phi_shell(w_blk, orbit_mode="auto")
    meta[f"{name}.shell_radii"] = [float(used_radii[0]), float(used_radii[1]), float(used_radii[2])]
    if quant_mode == "e8_tans":
        stream = tans_encode_e8_codes(codes.reshape(-1), table_log=DEFAULT_TANS_TABLE_LOG, num_lanes=DEFAULT_TANS_NUM_LANES)
        payload = pack_e8_tans_stream(stream)
        meta[f"{name}.orig_shape"] = [m_rows, k_cols]
        return GGUFTensorSpec(
            name=name,
            dims=(len(payload),),
            ggml_type=GGML_TYPE_HLX_E8_TANS,
            data=payload,
        )
    payload = pack_e8_1bit_blocks(codes, scales.reshape(-1))
    return GGUFTensorSpec(name=name, dims=(m_rows, k_cols), ggml_type=GGML_TYPE_HLX_E8_1BIT, data=payload)


def export_checkpoint_to_gguf(
    input_dir: Path | str,
    output_path: Path | str,
    *,
    quant_mode: str = "e8_1bit",
    architecture: str = "qwen4_moe",
    model_name: str = "Qwen4-35B-A3B-E8",
    max_context_tokens: int = 100_000_000,
    pyramid_levels: int = 3,
    verify: bool = False,
) -> dict[str, Any]:
    """Convert a `.safetensors` + manifest directory into a GGUF v3 binary."""
    in_dir = Path(input_dir)
    out = Path(output_path)
    raw_tensors = _load_safetensors_dir(in_dir)

    meta: dict[str, Any] = {
        "general.architecture": str(architecture),
        "general.name": str(model_name),
        "helix.kv.max_context_tokens": int(max_context_tokens),
        "helix.kv.pyramid_levels": int(pyramid_levels),
        "helix.kv.nvme_page_bytes": int(NVME_PAGE_BYTES),
    }

    manifest_path = in_dir / "helix_compression_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "version" in manifest:
            meta["helix.manifest_version"] = str(manifest["version"])
        if "schema" in manifest:
            meta["helix.manifest_schema"] = str(manifest["schema"])

    config_path = in_dir / "config.json"
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        for cfg_key, gguf_key in (
            ("num_hidden_layers", f"{architecture}.block_count"),
            ("hidden_size", f"{architecture}.embedding_length"),
            ("num_experts", f"{architecture}.expert_count"),
            ("num_experts_per_tok", f"{architecture}.expert_used_count"),
            ("vocab_size", f"{architecture}.vocab_size"),
        ):
            if cfg_key in cfg:
                meta[gguf_key] = int(cfg[cfg_key])

    specs: list[GGUFTensorSpec] = []
    consumed: set[str] = set()

    # 1. Detect pre-packed E8-1bit (`*.e8_codes` + `*.e8_scales`) and E8-1.6bit (`*.e8_trits` + `*.e8_scales`)
    for key in sorted(raw_tensors.keys()):
        if key in consumed:
            continue
        if key.endswith(".e8_codes"):
            base = key[: -len(".e8_codes")]
            scale_key = f"{base}.e8_scales"
            if scale_key in raw_tensors:
                codes = raw_tensors[key]
                scales = raw_tensors[scale_key]
                payload = pack_e8_1bit_blocks(codes, scales)
                n_blk = codes.numel() // 32
                dims = (int(codes.shape[0]), int(codes.shape[1]) * 8) if codes.ndim == 2 else (n_blk * 256,)
                specs.append(GGUFTensorSpec(name=base, dims=dims, ggml_type=GGML_TYPE_HLX_E8_1BIT, data=payload))
                consumed.update((key, scale_key))
        elif key.endswith(".e8_trits"):
            base = key[: -len(".e8_trits")]
            scale_key = f"{base}.e8_scales"
            if scale_key in raw_tensors:
                trits = raw_tensors[key]
                scales = raw_tensors[scale_key]
                payload = pack_e8_1p6bit_blocks(trits, scales)
                n_blk = trits.numel() // 52
                specs.append(
                    GGUFTensorSpec(name=base, dims=(n_blk, QK_E8_1P6BIT), ggml_type=GGML_TYPE_HLX_E8_1P6BIT, data=payload)
                )
                consumed.update((key, scale_key))

    # 2. Export remaining tensors (quantize 2D weights divisible by 256; pass through norms/biases)
    for key in sorted(raw_tensors.keys()):
        if key in consumed:
            continue
        t = raw_tensors[key].detach().to("cpu").contiguous()
        if t.ndim == 2 and t.shape[1] >= QK_E8_1BIT and (t.shape[1] % QK_E8_1BIT) == 0 and quant_mode != "passthrough":
            specs.append(_quantize_2d_weight_to_spec(key, t, quant_mode, meta))
        elif t.dtype == torch.float16:
            specs.append(
                GGUFTensorSpec(name=key, dims=tuple(int(d) for d in t.shape), ggml_type=GGML_TYPE_F16, data=t.numpy().tobytes())
            )
        elif t.dtype == torch.bfloat16:
            raw_bf16 = t.view(torch.uint16).numpy().tobytes()
            specs.append(
                GGUFTensorSpec(name=key, dims=tuple(int(d) for d in t.shape), ggml_type=GGML_TYPE_BF16, data=raw_bf16)
            )
        else:
            t_f32 = t.to(torch.float32).contiguous()
            specs.append(
                GGUFTensorSpec(
                    name=key, dims=tuple(int(d) for d in t_f32.shape), ggml_type=GGML_TYPE_F32, data=t_f32.numpy().tobytes()
                )
            )

    summary = write_helix_gguf(out, specs, meta)
    if verify:
        summary["verification"] = verify_helix_gguf(out, expected_tensors=specs)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a compressed helix E8/tANS/E8-KV checkpoint to native llama.cpp GGUF v3."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input checkpoint directory (.safetensors + manifest)")
    parser.add_argument("--output", required=True, type=Path, help="Output .gguf file path")
    parser.add_argument(
        "--quant-mode",
        choices=("e8_1bit", "e8_1p6bit", "e8_tans", "passthrough"),
        default="e8_1bit",
        help="Quantization target for dense 2D weights (pre-packed E8 tensors are preserved directly)",
    )
    parser.add_argument("--architecture", default="qwen4_moe", help="GGUF general.architecture string")
    parser.add_argument("--model-name", default="Qwen4-35B-A3B-E8", help="GGUF general.name string")
    parser.add_argument("--max-context-tokens", type=int, default=100_000_000, help="helix.kv.max_context_tokens")
    parser.add_argument("--pyramid-levels", type=int, default=3, help="helix.kv.pyramid_levels")
    parser.add_argument("--verify", action="store_true", help="Perform fail-closed byte-exact round-trip verification")
    args = parser.parse_args(argv)

    result = export_checkpoint_to_gguf(
        args.input,
        args.output,
        quant_mode=args.quant_mode,
        architecture=args.architecture,
        model_name=args.model_name,
        max_context_tokens=args.max_context_tokens,
        pyramid_levels=args.pyramid_levels,
        verify=args.verify,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
