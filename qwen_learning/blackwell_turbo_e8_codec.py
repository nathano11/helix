"""Wave 35C: 20x-50x GPU/CPU-Vectorized E8 + Blocked Block-8 LDLQ + Fast 32-Way tANS Codec.

Eliminates the scalar Python/CPU bottleneck observed during live DGX Spark MoE compression
(where 624 matrices = ~654M symbols/layer spent 16+ min/layer at 151% CPU / 8% GPU inside
scalar per-matrix E8 snapping, unblocked LDLQ loops, and per-matrix tANS encoding):

  1. Batched Blocked Super-Block Cholesky LDLQ (`turbo_ldlq_e8_quantize_batch`):
       - Processes all `N_batch` experts (`B = 1..64`, default `32`) simultaneously in ONE
         batched FWHT + ONE shared `LDLQHessianContext` + ONE cache-blocked super-block
         sweep (`block_cols = 8 | 16 | 32 | 64`) that replaces serial rank-8 updates with
         BLAS-3 / Tensor-Core GEMMs (`E_super @ L_super`) that are algebraically equivalent
         to full Block-8 LDLQ.
       - Initializes every row from a single unlooped vectorized plain-E8 pass, providing
         both the exact optimal L2 starting scale AND a strict per-row monotone Hessian-MSE
         guard (never regresses relative to plain E8).
       - Implements the exact `safe_ldlq_guard` (`cal_tokens >= max(16, n_cols // 2)`) and
         accelerates the guarded plain-E8 fallback path by batching all `N_batch` experts
         in one vectorized FP32/Triton/C99/NumPy pass instead of serial FP64 calls.
       - Supports `e8_1bit`, `e8_1p6bit`, and `e8_2bit`, returning 100% format-compatible
         `PackedE8Weight` objects decoded natively by `ActivationWeightedE8Compressor.dequantize`.

  2. Zero-Python-Loop Vectorized 32-Way tANS Encoder (`turbo_tans32_encode`,
     `turbo_tans32_encode_batch`):
       - 100% bit-exact format compatibility with `PackedTANSStream` and `tans_decode_e8_codes`
         in `qwen_learning.tans_lattice_codec` (exact FSE/Zstd coprime spread, 4 KB SMEM
         `uint32` decode table at `table_log=10`, 32-way warp-interleaved forward bitstream).
       - Multi-tier execution backends:
           * `triton`: fused 2-launch batched multi-stream `@triton.jit` GPU encoder on CUDA.
           * `c99`: auto-JIT-compiled `-O3` native C99 shared library via `ctypes` when
             `gcc`/`cc`/`clang`/`cl` is present (zero Python loop, 100M+ sym/s on CPU).
           * `numpy_turbo`: lockstep batched & in-place pre-allocated NumPy SIMD fallback
             (zero compiler required, 10M-30M+ sym/s on CPU).
           * `python_ref`: delegates to canonical reference for bit-exact parity auditing.

  3. Fast Parallel Streaming Multi-Expert Driver (`turbo_compress_cold_experts_batch`,
     `BlackwellTurboE8Codec`):
       - Batches `B=32` Cold MoE experts through shared mean (`NVFP4`), shared low-rank basis
         `(U, V)`, batched FWHT + E8 Voronoi / Blocked LDLQ, and batched 32-way tANS encoding,
         reporting exact throughput (`M weights/sec`, `M sym/sec`), `bpw`, and OOS cosine.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import numpy as np
    import torch

__all__ = [
    "VERSION",
    "DEFAULT_BLOCK_COLS",
    "DEFAULT_EXPERT_BATCH_SIZE",
    "SUPPORTED_E8_MODES",
    "SUPPORTED_TANS_BACKENDS",
    "TurboLDLQReport",
    "TurboColdExpertRecord",
    "TurboColdBatchResult",
    "BlackwellTurboE8Codec",
    "should_enable_ldlq",
    "turbo_ldlq_e8_quantize_batch",
    "turbo_tans32_encode",
    "turbo_tans32_encode_batch",
    "compress_e8_weights_batch_with_turbo_tans",
    "verify_tans32_bit_exact_roundtrip",
    "turbo_compress_cold_experts_batch",
    "reconstruct_turbo_cold_expert",
    "estimate_frontier_compression_wallclock",
    "get_native_c99_status",
    "emit_c99_turbo_codec_source",
]

VERSION: str = "wave35c-blackwell-turbo-e8-codec-v1"
DEFAULT_BLOCK_COLS: int = 32
DEFAULT_EXPERT_BATCH_SIZE: int = 32
SUPPORTED_E8_MODES: tuple[str, ...] = ("e8_1bit", "e8_1p6bit", "e8_2bit")
SUPPORTED_TANS_BACKENDS: tuple[str, ...] = ("auto", "triton", "c99", "numpy_turbo", "python_ref")
_LN_092: float = math.log(0.92)

# Strictly lazy heavy-dependency handles (zero top-level torch / numpy / triton imports!)
_TORCH: Any = None
_NUMPY: Any = None
_TRITON_PROBED: bool = False
_TRITON_AVAILABLE: bool = False
_TRITON_SNAP_KERNEL: Any = None
_TRITON_TANS_BATCH_PASS1_KERNEL: Any = None
_TRITON_TANS_BATCH_PACK_KERNEL: Any = None

# Cached Voronoi radix-to-digit tables (lazy CPU NumPy arrays)
_KMOD_LUT_3_NP: Any = None
_VORONOI_LUT_NP_CACHE: dict[int, Any] = {}

# Lazy native C99 ctypes library state
_C99_PROBED: bool = False
_C99_LIB: Any = None
_C99_INFO: dict[str, Any] = {
    "available": False,
    "compiler": None,
    "library_path": None,
    "error": None,
}


def _get_torch() -> Any:
    global _TORCH
    if _TORCH is None:
        import torch as _t  # noqa: PLC0415

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np  # noqa: PLC0415

        _NUMPY = _np
    return _NUMPY


# =============================================================================
# 1. Native C99 JIT Shared Library (`ctypes`, optional `-O3` when gcc/clang/cl exists)
# =============================================================================

_C99_TURBO_CODEC_SOURCE: str = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define TURBO_API __declspec(dllexport)
#else
#define TURBO_API __attribute__((visibility("default")))
#endif

static inline int32_t floor_div2_even(int32_t v) {
    /* Exact division by 2 for guaranteed-even signed int32 without shift UB */
    return v / 2;
}

static inline int32_t mod_pos(int32_t a, int32_t m) {
    int32_t r = a % m;
    return r < 0 ? r + m : r;
}

static inline void d8_snap_8f(const float x[8], float out[8]) {
    int32_t p_sum = 0;
    float best_a = -1.0f;
    int best_i = 0;
    float diff[8];
    for (int i = 0; i < 8; ++i) {
        float f = floorf(x[i] + 0.5f);
        out[i] = f;
        p_sum += (int32_t)f;
        float d = x[i] - f;
        diff[i] = d;
        float ad = fabsf(d);
        if (ad > best_a) {
            best_a = ad;
            best_i = i;
        }
    }
    if ((p_sum & 1) != 0) {
        out[best_i] += (diff[best_i] >= 0.0f) ? 1.0f : -1.0f;
    }
}

static inline void e8_snap_8f(const float x[8], float out[8]) {
    float a[8], b[8], xh[8];
    d8_snap_8f(x, a);
    for (int i = 0; i < 8; ++i) xh[i] = x[i] - 0.5f;
    d8_snap_8f(xh, b);
    float da = 0.0f, db = 0.0f;
    for (int i = 0; i < 8; ++i) {
        b[i] += 0.5f;
        float ea = x[i] - a[i];
        float eb = x[i] - b[i];
        da += ea * ea;
        db += eb * eb;
    }
    if (da <= db) {
        for (int i = 0; i < 8; ++i) out[i] = a[i];
    } else {
        for (int i = 0; i < 8; ++i) out[i] = b[i];
    }
}

static inline int32_t e8_q_to_voronoi_idx(const float q[8], int32_t modulus) {
    int32_t q2[8];
    for (int i = 0; i < 8; ++i) {
        q2[i] = (int32_t)floorf(2.0f * q[i] + 0.5f);
    }
    int32_t k7 = q2[7];
    int32_t k6 = floor_div2_even(q2[6] - k7);
    int32_t k5 = floor_div2_even(q2[5] - k7) + k6;
    int32_t k4 = floor_div2_even(q2[4] - k7) + k5;
    int32_t k3 = floor_div2_even(q2[3] - k7) + k4;
    int32_t k2 = floor_div2_even(q2[2] - k7) + k3;
    int32_t k1 = floor_div2_even(q2[1] - k7) + k2;
    int32_t k0 = floor_div2_even(floor_div2_even(q2[0] - k7) + k1);

    if (modulus == 4) {
        return (k0 & 3) | ((k1 & 3) << 2) | ((k2 & 3) << 4) | ((k3 & 3) << 6)
             | ((k4 & 3) << 8) | ((k5 & 3) << 10) | ((k6 & 3) << 12) | ((k7 & 3) << 14);
    }
    int32_t m0 = mod_pos(k0, modulus);
    int32_t m1 = mod_pos(k1, modulus);
    int32_t m2 = mod_pos(k2, modulus);
    int32_t m3 = mod_pos(k3, modulus);
    int32_t m4 = mod_pos(k4, modulus);
    int32_t m5 = mod_pos(k5, modulus);
    int32_t m6 = mod_pos(k6, modulus);
    int32_t m7 = mod_pos(k7, modulus);
    return m0 + modulus * (m1 + modulus * (m2 + modulus * (m3
         + modulus * (m4 + modulus * (m5 + modulus * (m6 + modulus * m7))))));
}

TURBO_API int turbo_e8_voronoi_snap_f32_c(
    const float *u_in,          /* (n_vecs, 8) scaled vectors (w / scale) */
    const float *voronoi_lut,   /* (modulus^8, 8) exact FP64-precomputed Voronoi coset table */
    int64_t n_vecs,
    int32_t modulus,
    float shift_val,
    int32_t max_pullback,
    int32_t *out_idx,           /* (n_vecs,) int32 Voronoi coset index */
    float *out_c                /* (n_vecs, 8) float32 decoded coset + shift_val */
) {
    if (!u_in || !voronoi_lut || !out_idx || !out_c || n_vecs < 0) return -1;
    if (modulus != 3 && modulus != 4) return -2;
    const float rmax = (float)modulus + 1.0f;
    const float rmax2 = rmax * rmax;
    const float inv_ln092 = 1.0f / (-0.08338160893905101f);

    for (int64_t n = 0; n < n_vecs; ++n) {
        const float *src = u_in + n * 8;
        float u[8];
        float r2 = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float v = src[j] - shift_val;
            if (v > 1e5f) v = 1e5f;
            else if (v < -1e5f) v = -1e5f;
            u[j] = v;
            r2 += v * v;
        }
        if (r2 > rmax2) {
            float r = sqrtf(r2);
            float kf = floorf(logf(rmax / r) * inv_ln092);
            if (kf > 0.0f) {
                float sc = powf(0.92f, kf);
                for (int j = 0; j < 8; ++j) u[j] *= sc;
            }
        }

        int32_t best_idx = 0;
        const float *best_c = NULL;
        int ok = 0;
        for (int it = 0; it <= max_pullback; ++it) {
            float q[8];
            e8_snap_8f(u, q);
            int32_t idx = e8_q_to_voronoi_idx(q, modulus);
            const float *cand = voronoi_lut + ((int64_t)idx) * 8;
            float max_d = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float d = fabsf(cand[j] - q[j]);
                if (d > max_d) max_d = d;
            }
            if (max_d <= 0.1f) {
                best_idx = idx;
                best_c = cand;
                ok = 1;
                break;
            }
            for (int j = 0; j < 8; ++j) u[j] *= 0.92f;
        }

        out_idx[n] = ok ? best_idx : 0;
        float *dst = out_c + n * 8;
        if (ok && best_c != NULL) {
            for (int j = 0; j < 8; ++j) dst[j] = best_c[j] + shift_val;
        } else {
            for (int j = 0; j < 8; ++j) dst[j] = shift_val;
        }
    }
    return 0;
}

TURBO_API int turbo_tans32_encode_single_c(
    const uint8_t *flat_codes,
    int64_t n_sym,
    int32_t table_log,
    int32_t num_lanes,
    int32_t c_size,
    int32_t num_chunks,
    const int32_t *freqs,
    const int32_t *state_table,
    const int32_t *sym_offsets,
    const int32_t *k_hi_arr,
    const int32_t *thresh_arr,
    int32_t *out_init_states,
    int64_t *out_lane_bit_offs,
    int32_t *out_lane_sym_cnts,
    int64_t *out_chunk_offs,
    uint32_t *out_bitstream,
    int64_t max_out_words,
    int64_t *out_num_words,
    int64_t *out_total_bits,
    int32_t *out_max_steps
) {
    if (!flat_codes || !freqs || !state_table || !sym_offsets || !k_hi_arr || !thresh_arr) return -1;
    if (!out_init_states || !out_lane_bit_offs || !out_lane_sym_cnts || !out_chunk_offs || !out_bitstream) return -1;
    if (n_sym <= 0 || num_lanes <= 0 || c_size <= 0 || num_chunks <= 0) return -2;

    const int32_t table_size = 1 << table_log;
    int32_t sym_base_off[256];
    for (int s = 0; s < 256; ++s) {
        sym_base_off[s] = sym_offsets[s] - freqs[s];
    }

    int32_t max_lane_cap = (c_size + num_lanes - 1) / num_lanes;
    uint32_t *emit_packed = (uint32_t *)malloc((size_t)max_lane_cap * sizeof(uint32_t));
    if (!emit_packed) return -3;

    uint64_t acc_u64 = 0u;
    int32_t acc_bits = 0;
    int64_t total_bits = 0;
    int64_t word_pos = 0;
    int32_t max_steps = 0;

    for (int32_t cid = 0; cid < num_chunks; ++cid) {
        int64_t c_start = (int64_t)cid * (int64_t)c_size;
        int64_t c_end = c_start + (int64_t)c_size;
        if (c_end > n_sym) c_end = n_sym;
        out_chunk_offs[cid] = c_start;
        int64_t c_len = c_end - c_start;

        for (int32_t lane = 0; lane < num_lanes; ++lane) {
            int64_t idx_cl = (int64_t)cid * (int64_t)num_lanes + (int64_t)lane;
            int32_t l_cnt = (c_len > (int64_t)lane)
                ? (int32_t)(((c_len - 1 - (int64_t)lane) / (int64_t)num_lanes) + 1)
                : 0;
            out_lane_sym_cnts[idx_cl] = l_cnt;
            if (l_cnt > max_steps) max_steps = l_cnt;
            out_lane_bit_offs[idx_cl] = total_bits;

            if (l_cnt == 0) {
                out_init_states[idx_cl] = 0;
                continue;
            }

            int32_t state = table_size;
            for (int32_t step = l_cnt - 1; step >= 0; --step) {
                uint8_t s = flat_codes[c_start + (int64_t)step * (int64_t)num_lanes + (int64_t)lane];
                int32_t nb = k_hi_arr[s] - ((state < thresh_arr[s]) ? 1 : 0);
                uint32_t bits = (nb > 0) ? (uint32_t)(state & ((1 << nb) - 1)) : 0u;
                emit_packed[step] = bits | ((uint32_t)nb << 16);
                int32_t y = state >> nb;
                state = state_table[sym_base_off[s] + y] + table_size;
            }
            out_init_states[idx_cl] = state - table_size;

            for (int32_t step = 0; step < l_cnt; ++step) {
                uint32_t pk = emit_packed[step];
                int32_t nb = (int32_t)(pk >> 16);
                if (nb > 0) {
                    acc_u64 |= ((uint64_t)(pk & 0xFFFFu)) << acc_bits;
                    acc_bits += nb;
                    total_bits += (int64_t)nb;
                    while (acc_bits >= 32) {
                        if (word_pos >= max_out_words - 2) {
                            free(emit_packed);
                            return -4;
                        }
                        out_bitstream[word_pos++] = (uint32_t)(acc_u64 & 0xFFFFFFFFu);
                        acc_u64 >>= 32;
                        acc_bits -= 32;
                    }
                }
            }
        }
    }

    free(emit_packed);
    if (acc_bits > 0) {
        if (word_pos >= max_out_words - 2) return -4;
        out_bitstream[word_pos++] = (uint32_t)(acc_u64 & 0xFFFFFFFFu);
    }
    if (word_pos + 2 > max_out_words) return -4;
    out_bitstream[word_pos++] = 0u;
    out_bitstream[word_pos++] = 0u;
    *out_num_words = word_pos;
    *out_total_bits = total_bits;
    *out_max_steps = max_steps;
    return 0;
}
"""


def emit_c99_turbo_codec_source() -> str:
    """Return the self-contained C99 source compiled lazily when `gcc`/`clang`/`cl` is present."""
    return _C99_TURBO_CODEC_SOURCE


def _find_c99_compiler() -> tuple[str | None, str]:
    cc_env = os.environ.get("CC", "").strip()
    candidates: list[str] = []
    if cc_env:
        candidates.append(cc_env)
    candidates.extend(["gcc", "cc", "clang", "cl"])
    for cand in candidates:
        path = shutil.which(cand)
        if path:
            low = Path(path).name.lower()
            flavor = "msvc" if low.startswith("cl") else "gcc"
            return path, flavor
    return None, "none"


def _load_native_c99_lib() -> Any:
    """Lazily compile & load the native `-O3` C99 turbo codec shared library if a C compiler exists."""
    global _C99_PROBED, _C99_LIB
    if _C99_PROBED:
        return _C99_LIB
    _C99_PROBED = True

    compiler, flavor = _find_c99_compiler()
    _C99_INFO["compiler"] = compiler
    if compiler is None:
        _C99_INFO["available"] = False
        _C99_INFO["error"] = "no_c99_compiler_found"
        return None

    digest = hashlib.sha256(_C99_TURBO_CODEC_SOURCE.encode("utf-8")).hexdigest()[:16]
    ext = ".dll" if os.name == "nt" else ".so"
    cache_dir = Path(tempfile.gettempdir()) / f"turbo_e8_c99_{digest}"
    lib_path = cache_dir / f"libturbo_e8_codec{ext}"
    src_path = cache_dir / "turbo_e8_codec.c"

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not lib_path.is_file():
            tmp_lib = cache_dir / f".libturbo_e8_codec.{os.getpid()}{ext}"
            src_path.write_text(_C99_TURBO_CODEC_SOURCE, encoding="utf-8", newline="\n")
            if flavor == "msvc":
                cmd = [compiler, "/nologo", "/O2", "/LD", str(src_path), f"/Fe:{tmp_lib}"]
            else:
                cmd = [compiler, "-O3", "-std=c99", "-shared", "-fPIC", str(src_path), "-lm", "-o", str(tmp_lib)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if proc.returncode != 0 or not tmp_lib.is_file():
                _C99_INFO["error"] = f"compile_failed: {(proc.stderr or proc.stdout).strip()[:240]}"
                return None
            os.replace(tmp_lib, lib_path)

        lib = ctypes.CDLL(str(lib_path))
        lib.turbo_e8_voronoi_snap_f32_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.turbo_e8_voronoi_snap_f32_c.restype = ctypes.c_int

        lib.turbo_tans32_encode_single_c.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.turbo_tans32_encode_single_c.restype = ctypes.c_int

        _C99_LIB = lib
        _C99_INFO["available"] = True
        _C99_INFO["library_path"] = str(lib_path)
        _C99_INFO["error"] = None
        return lib
    except Exception as exc:
        _C99_INFO["available"] = False
        _C99_INFO["error"] = f"load_failed: {exc}"
        return None


def get_native_c99_status(*, probe: bool = True) -> dict[str, Any]:
    """Return native C99 JIT library availability, compiler path, and shared-lib status."""
    if probe and not _C99_PROBED:
        _load_native_c99_lib()
    return dict(_C99_INFO)


# =============================================================================
# 2. Lazy Blackwell Triton GPU Kernels (Fused Voronoi Snap & Batched 32-Way tANS)
# =============================================================================


def _get_triton_kernels() -> tuple[bool, Any, Any, Any]:
    """Lazily define Triton Blackwell kernels on first CUDA use (0 import cost on CPU)."""
    global _TRITON_PROBED, _TRITON_AVAILABLE
    global _TRITON_SNAP_KERNEL, _TRITON_TANS_BATCH_PASS1_KERNEL, _TRITON_TANS_BATCH_PACK_KERNEL

    if _TRITON_PROBED:
        return (
            _TRITON_AVAILABLE,
            _TRITON_SNAP_KERNEL,
            _TRITON_TANS_BATCH_PASS1_KERNEL,
            _TRITON_TANS_BATCH_PACK_KERNEL,
        )
    _TRITON_PROBED = True
    try:
        import triton  # type: ignore[import-not-found]  # noqa: PLC0415
        import triton.language as tl  # type: ignore[import-not-found]  # noqa: PLC0415

        @triton.jit
        def _triton_turbo_d8_8regs(x0, x1, x2, x3, x4, x5, x6, x7):
            f0 = tl.floor(x0 + 0.5)
            f1 = tl.floor(x1 + 0.5)
            f2 = tl.floor(x2 + 0.5)
            f3 = tl.floor(x3 + 0.5)
            f4 = tl.floor(x4 + 0.5)
            f5 = tl.floor(x5 + 0.5)
            f6 = tl.floor(x6 + 0.5)
            f7 = tl.floor(x7 + 0.5)
            p_sum = (
                f0.to(tl.int32) + f1.to(tl.int32) + f2.to(tl.int32) + f3.to(tl.int32)
                + f4.to(tl.int32) + f5.to(tl.int32) + f6.to(tl.int32) + f7.to(tl.int32)
            )
            odd = (p_sum & 1) != 0
            d0 = x0 - f0
            d1 = x1 - f1
            d2 = x2 - f2
            d3 = x3 - f3
            d4 = x4 - f4
            d5 = x5 - f5
            d6 = x6 - f6
            d7 = x7 - f7
            a0 = tl.abs(d0)
            a1 = tl.abs(d1)
            a2 = tl.abs(d2)
            a3 = tl.abs(d3)
            a4 = tl.abs(d4)
            a5 = tl.abs(d5)
            a6 = tl.abs(d6)
            a7 = tl.abs(d7)
            best_a = a0
            best_i = tl.zeros_like(p_sum)
            c1 = a1 > best_a
            best_a = tl.where(c1, a1, best_a)
            best_i = tl.where(c1, 1, best_i)
            c2 = a2 > best_a
            best_a = tl.where(c2, a2, best_a)
            best_i = tl.where(c2, 2, best_i)
            c3 = a3 > best_a
            best_a = tl.where(c3, a3, best_a)
            best_i = tl.where(c3, 3, best_i)
            c4 = a4 > best_a
            best_a = tl.where(c4, a4, best_a)
            best_i = tl.where(c4, 4, best_i)
            c5 = a5 > best_a
            best_a = tl.where(c5, a5, best_a)
            best_i = tl.where(c5, 5, best_i)
            c6 = a6 > best_a
            best_a = tl.where(c6, a6, best_a)
            best_i = tl.where(c6, 6, best_i)
            c7 = a7 > best_a
            best_i = tl.where(c7, 7, best_i)

            f0 = tl.where(odd & (best_i == 0), f0 + tl.where(d0 >= 0.0, 1.0, -1.0), f0)
            f1 = tl.where(odd & (best_i == 1), f1 + tl.where(d1 >= 0.0, 1.0, -1.0), f1)
            f2 = tl.where(odd & (best_i == 2), f2 + tl.where(d2 >= 0.0, 1.0, -1.0), f2)
            f3 = tl.where(odd & (best_i == 3), f3 + tl.where(d3 >= 0.0, 1.0, -1.0), f3)
            f4 = tl.where(odd & (best_i == 4), f4 + tl.where(d4 >= 0.0, 1.0, -1.0), f4)
            f5 = tl.where(odd & (best_i == 5), f5 + tl.where(d5 >= 0.0, 1.0, -1.0), f5)
            f6 = tl.where(odd & (best_i == 6), f6 + tl.where(d6 >= 0.0, 1.0, -1.0), f6)
            f7 = tl.where(odd & (best_i == 7), f7 + tl.where(d7 >= 0.0, 1.0, -1.0), f7)
            return f0, f1, f2, f3, f4, f5, f6, f7

        @triton.jit
        def _triton_turbo_e8_8regs(x0, x1, x2, x3, x4, x5, x6, x7):
            a0, a1, a2, a3, a4, a5, a6, a7 = _triton_turbo_d8_8regs(x0, x1, x2, x3, x4, x5, x6, x7)
            b0, b1, b2, b3, b4, b5, b6, b7 = _triton_turbo_d8_8regs(
                x0 - 0.5, x1 - 0.5, x2 - 0.5, x3 - 0.5, x4 - 0.5, x5 - 0.5, x6 - 0.5, x7 - 0.5
            )
            b0 += 0.5
            b1 += 0.5
            b2 += 0.5
            b3 += 0.5
            b4 += 0.5
            b5 += 0.5
            b6 += 0.5
            b7 += 0.5
            da = (
                (x0 - a0) * (x0 - a0) + (x1 - a1) * (x1 - a1) + (x2 - a2) * (x2 - a2) + (x3 - a3) * (x3 - a3)
                + (x4 - a4) * (x4 - a4) + (x5 - a5) * (x5 - a5) + (x6 - a6) * (x6 - a6) + (x7 - a7) * (x7 - a7)
            )
            db = (
                (x0 - b0) * (x0 - b0) + (x1 - b1) * (x1 - b1) + (x2 - b2) * (x2 - b2) + (x3 - b3) * (x3 - b3)
                + (x4 - b4) * (x4 - b4) + (x5 - b5) * (x5 - b5) + (x6 - b6) * (x6 - b6) + (x7 - b7) * (x7 - b7)
            )
            pa = da <= db
            return (
                tl.where(pa, a0, b0),
                tl.where(pa, a1, b1),
                tl.where(pa, a2, b2),
                tl.where(pa, a3, b3),
                tl.where(pa, a4, b4),
                tl.where(pa, a5, b5),
                tl.where(pa, a6, b6),
                tl.where(pa, a7, b7),
            )

        @triton.jit
        def _triton_turbo_voronoi_snap_impl(
            w_target_ptr,
            w_orig_ptr,
            scale_cur_ptr,
            scale_safe_ptr,
            voronoi_lut_ptr,
            out_idx_ptr,
            out_c_ptr,
            out_err_ptr,
            n_vecs,
            vecs_per_row,
            stride_wm,
            stride_om,
            stride_cm,
            stride_em,
            shift_val,
            MODULUS: tl.constexpr,
            MAX_PULLBACK: tl.constexpr,
            WRITE_ERR: tl.constexpr,
            BLOCK_N: tl.constexpr,
        ):
            """0-sync Blackwell Voronoi E8 coset-snap with circumsphere ray jump + optional LDLQ error."""
            pid = tl.program_id(0).to(tl.int64)
            offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
            n_vecs64 = n_vecs + tl.zeros((), dtype=tl.int64)
            vpr64 = vecs_per_row + tl.zeros((), dtype=tl.int64)
            mask = offs_n < n_vecs64

            row_id = offs_n // vpr64
            blk_id = offs_n - row_id * vpr64
            s_safe = tl.load(scale_safe_ptr + row_id, mask=mask, other=1.0).to(tl.float32)
            inv_s = 1.0 / s_safe

            base_w = row_id * (stride_wm + tl.zeros((), dtype=tl.int64)) + blk_id * 8
            u0 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 0, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u1 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 1, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u2 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 2, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u3 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 3, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u4 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 4, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u5 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 5, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u6 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 6, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)
            u7 = tl.minimum(tl.maximum(tl.load(w_target_ptr + base_w + 7, mask=mask, other=0.0).to(tl.float32) * inv_s - shift_val, -1e5), 1e5)

            # Exact circumsphere ray jump onto ||u|| <= MODULUS + 1.0 (skips wasted pullback iterations!)
            r2 = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4 + u5 * u5 + u6 * u6 + u7 * u7
            rmax = MODULUS + 1.0
            far = mask & (r2 > (rmax * rmax))
            r_safe = tl.sqrt(tl.maximum(r2, 1e-12))
            k_jump = tl.maximum(tl.floor(tl.log(rmax / r_safe) / (-0.08338160893905101)), 0.0)
            jump_sc = tl.where(far, tl.exp(k_jump * (-0.08338160893905101)), 1.0)
            u0 *= jump_sc
            u1 *= jump_sc
            u2 *= jump_sc
            u3 *= jump_sc
            u4 *= jump_sc
            u5 *= jump_sc
            u6 *= jump_sc
            u7 *= jump_sc

            need = mask
            best_idx = tl.zeros((BLOCK_N,), dtype=tl.int32)
            cr0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr4 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr5 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr6 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            cr7 = tl.zeros((BLOCK_N,), dtype=tl.float32)

            for _it in range(0, MAX_PULLBACK + 1):
                q0, q1, q2, q3, q4, q5, q6, q7 = _triton_turbo_e8_8regs(u0, u1, u2, u3, u4, u5, u6, u7)
                k7 = tl.floor(2.0 * q7 + 0.5).to(tl.int32)
                k6 = tl.floor((q6 - q7) + 0.5).to(tl.int32)
                k5 = tl.floor((q5 - q7) + 0.5).to(tl.int32) + k6
                k4 = tl.floor((q4 - q7) + 0.5).to(tl.int32) + k5
                k3 = tl.floor((q3 - q7) + 0.5).to(tl.int32) + k4
                k2 = tl.floor((q2 - q7) + 0.5).to(tl.int32) + k3
                k1 = tl.floor((q1 - q7) + 0.5).to(tl.int32) + k2
                k0 = tl.floor(0.5 * (q0 - q7 + k1.to(tl.float32)) + 0.5).to(tl.int32)

                m0 = ((k0 % MODULUS) + MODULUS) % MODULUS
                m1 = ((k1 % MODULUS) + MODULUS) % MODULUS
                m2 = ((k2 % MODULUS) + MODULUS) % MODULUS
                m3 = ((k3 % MODULUS) + MODULUS) % MODULUS
                m4 = ((k4 % MODULUS) + MODULUS) % MODULUS
                m5 = ((k5 % MODULUS) + MODULUS) % MODULUS
                m6 = ((k6 % MODULUS) + MODULUS) % MODULUS
                m7 = ((k7 % MODULUS) + MODULUS) % MODULUS
                lut_idx = m0 + MODULUS * (
                    m1 + MODULUS * (
                        m2 + MODULUS * (
                            m3 + MODULUS * (
                                m4 + MODULUS * (m5 + MODULUS * (m6 + MODULUS * m7))
                            )
                        )
                    )
                )
                lut_base = lut_idx.to(tl.int64) * 8
                l0 = tl.load(voronoi_lut_ptr + lut_base + 0, mask=need, other=0.0).to(tl.float32)
                l1 = tl.load(voronoi_lut_ptr + lut_base + 1, mask=need, other=0.0).to(tl.float32)
                l2 = tl.load(voronoi_lut_ptr + lut_base + 2, mask=need, other=0.0).to(tl.float32)
                l3 = tl.load(voronoi_lut_ptr + lut_base + 3, mask=need, other=0.0).to(tl.float32)
                l4 = tl.load(voronoi_lut_ptr + lut_base + 4, mask=need, other=0.0).to(tl.float32)
                l5 = tl.load(voronoi_lut_ptr + lut_base + 5, mask=need, other=0.0).to(tl.float32)
                l6 = tl.load(voronoi_lut_ptr + lut_base + 6, mask=need, other=0.0).to(tl.float32)
                l7 = tl.load(voronoi_lut_ptr + lut_base + 7, mask=need, other=0.0).to(tl.float32)

                md = tl.maximum(
                    tl.maximum(tl.maximum(tl.abs(l0 - q0), tl.abs(l1 - q1)), tl.maximum(tl.abs(l2 - q2), tl.abs(l3 - q3))),
                    tl.maximum(tl.maximum(tl.abs(l4 - q4), tl.abs(l5 - q5)), tl.maximum(tl.abs(l6 - q6), tl.abs(l7 - q7))),
                )
                ok = need & (md <= 0.1)
                best_idx = tl.where(ok, lut_idx, best_idx)
                cr0 = tl.where(ok, l0, cr0)
                cr1 = tl.where(ok, l1, cr1)
                cr2 = tl.where(ok, l2, cr2)
                cr3 = tl.where(ok, l3, cr3)
                cr4 = tl.where(ok, l4, cr4)
                cr5 = tl.where(ok, l5, cr5)
                cr6 = tl.where(ok, l6, cr6)
                cr7 = tl.where(ok, l7, cr7)

                still = need & (md > 0.1)
                u0 = tl.where(still, u0 * 0.92, u0)
                u1 = tl.where(still, u1 * 0.92, u1)
                u2 = tl.where(still, u2 * 0.92, u2)
                u3 = tl.where(still, u3 * 0.92, u3)
                u4 = tl.where(still, u4 * 0.92, u4)
                u5 = tl.where(still, u5 * 0.92, u5)
                u6 = tl.where(still, u6 * 0.92, u6)
                u7 = tl.where(still, u7 * 0.92, u7)
                need = still

            c0 = cr0 + shift_val
            c1 = cr1 + shift_val
            c2 = cr2 + shift_val
            c3 = cr3 + shift_val
            c4 = cr4 + shift_val
            c5 = cr5 + shift_val
            c6 = cr6 + shift_val
            c7 = cr7 + shift_val

            tl.store(out_idx_ptr + offs_n, best_idx, mask=mask)
            base_c = row_id * (stride_cm + tl.zeros((), dtype=tl.int64)) + blk_id * 8
            tl.store(out_c_ptr + base_c + 0, c0, mask=mask)
            tl.store(out_c_ptr + base_c + 1, c1, mask=mask)
            tl.store(out_c_ptr + base_c + 2, c2, mask=mask)
            tl.store(out_c_ptr + base_c + 3, c3, mask=mask)
            tl.store(out_c_ptr + base_c + 4, c4, mask=mask)
            tl.store(out_c_ptr + base_c + 5, c5, mask=mask)
            tl.store(out_c_ptr + base_c + 6, c6, mask=mask)
            tl.store(out_c_ptr + base_c + 7, c7, mask=mask)

            if WRITE_ERR:
                s_cur = tl.load(scale_cur_ptr + row_id, mask=mask, other=0.0).to(tl.float32)
                base_o = row_id * (stride_om + tl.zeros((), dtype=tl.int64)) + blk_id * 8
                base_e = row_id * (stride_em + tl.zeros((), dtype=tl.int64)) + blk_id * 8
                tl.store(out_err_ptr + base_e + 0, c0 * s_cur - tl.load(w_orig_ptr + base_o + 0, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 1, c1 * s_cur - tl.load(w_orig_ptr + base_o + 1, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 2, c2 * s_cur - tl.load(w_orig_ptr + base_o + 2, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 3, c3 * s_cur - tl.load(w_orig_ptr + base_o + 3, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 4, c4 * s_cur - tl.load(w_orig_ptr + base_o + 4, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 5, c5 * s_cur - tl.load(w_orig_ptr + base_o + 5, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 6, c6 * s_cur - tl.load(w_orig_ptr + base_o + 6, mask=mask, other=0.0).to(tl.float32), mask=mask)
                tl.store(out_err_ptr + base_e + 7, c7 * s_cur - tl.load(w_orig_ptr + base_o + 7, mask=mask, other=0.0).to(tl.float32), mask=mask)

        @triton.jit
        def _triton_turbo_tans32_batch_pass1_impl(
            flat_codes_cat_ptr,    # concatenated uint8 codes across all B streams
            state_table_cat_ptr,   # (B * L,) int32
            sym_base_off_cat_ptr,  # (B * 256,) int32
            k_hi_cat_ptr,          # (B * 256,) int32
            thresh_cat_ptr,        # (B * 256,) int32
            chunk_to_stream_ptr,   # (total_chunks,) int32
            chunk_global_offs_ptr, # (total_chunks,) int64 starting index inside flat_codes_cat
            lane_sym_counts_ptr,   # (total_chunks, NUM_LANES) int32
            emit_packed_ptr,       # (total_chunks * NUM_LANES, max_steps_global) int32
            init_states_ptr,       # (total_chunks, NUM_LANES) int32
            lane_bit_counts_ptr,   # (total_chunks, NUM_LANES) int64
            max_steps_global,
            table_size,
            NUM_LANES: tl.constexpr,
        ):
            """Batched multi-stream 32-way LIFO tANS Pass-1 encoder (1 launch encodes all B experts!)."""
            pid_c = tl.program_id(0).to(tl.int64)
            lanes = tl.arange(0, NUM_LANES).to(tl.int64)
            lane_idx = pid_c * NUM_LANES + lanes

            stream_id = tl.load(chunk_to_stream_ptr + pid_c).to(tl.int64)
            chunk_base = tl.load(chunk_global_offs_ptr + pid_c).to(tl.int64)
            lane_len = tl.load(lane_sym_counts_ptr + lane_idx).to(tl.int64)

            max_steps64 = max_steps_global + tl.zeros((), dtype=tl.int64)
            table_size64 = table_size + tl.zeros((), dtype=tl.int64)
            sym_tbl_base = stream_id * 256
            st_tbl_base = stream_id * table_size64
            zero64 = tl.zeros((NUM_LANES,), dtype=tl.int64)
            one64 = tl.full((NUM_LANES,), 1, dtype=tl.int64)

            state = tl.zeros((NUM_LANES,), dtype=tl.int64) + table_size64
            lane_bits = tl.zeros((NUM_LANES,), dtype=tl.int64)

            for r_step in range(0, max_steps_global):
                r_step64 = r_step + tl.zeros((), dtype=tl.int64)
                step64 = (max_steps64 - 1) - r_step64
                active = (step64 >= 0) & (step64 < lane_len)

                sym_pos = chunk_base + step64 * NUM_LANES + lanes
                s = tl.load(flat_codes_cat_ptr + sym_pos, mask=active, other=0).to(tl.int64)
                s_off = sym_tbl_base + s
                k_hi = tl.load(k_hi_cat_ptr + s_off, mask=active, other=0).to(tl.int64)
                thr = tl.load(thresh_cat_ptr + s_off, mask=active, other=0).to(tl.int64)
                base_off = tl.load(sym_base_off_cat_ptr + s_off, mask=active, other=0).to(tl.int64)

                nb = k_hi - tl.where(state < thr, one64, zero64)
                nb_safe = tl.where(active, nb, zero64)
                bits = state & ((one64 << nb_safe) - 1)
                y = state >> nb_safe
                st_idx = tl.where(active, st_tbl_base + base_off + y, zero64)
                next_state = tl.load(state_table_cat_ptr + st_idx, mask=active, other=0).to(tl.int64) + table_size64

                state = tl.where(active, next_state, state)
                packed_val = (bits | (nb_safe << 16)).to(tl.int32)
                tl.store(emit_packed_ptr + lane_idx * max_steps64 + step64, packed_val, mask=active)
                lane_bits = tl.where(active, lane_bits + nb_safe, lane_bits)

            init_st = tl.where(lane_len > 0, state - table_size64, zero64).to(tl.int32)
            tl.store(init_states_ptr + lane_idx, init_st)
            tl.store(lane_bit_counts_ptr + lane_idx, lane_bits)

        @triton.jit
        def _triton_turbo_tans32_batch_pack_impl(
            emit_packed_ptr,
            lane_sym_counts_ptr,
            lane_bit_counts_ptr,
            lane_bit_offs_ptr,
            chunk_to_stream_ptr,
            stream_word_offs_ptr,
            bitstream_cat_ptr,
            max_steps_global,
            NUM_LANES: tl.constexpr,
        ):
            """Batched multi-stream 32-way bit-exact bitstream packer (1 launch packs all B experts!)."""
            pid_c = tl.program_id(0).to(tl.int64)
            lanes = tl.arange(0, NUM_LANES).to(tl.int64)
            lane_idx = pid_c * NUM_LANES + lanes

            stream_id = tl.load(chunk_to_stream_ptr + pid_c).to(tl.int64)
            word_base = tl.load(stream_word_offs_ptr + stream_id).to(tl.int64)
            lane_len = tl.load(lane_sym_counts_ptr + lane_idx).to(tl.int64)
            lane_total_bits = tl.load(lane_bit_counts_ptr + lane_idx).to(tl.int64)
            start_bit = tl.load(lane_bit_offs_ptr + lane_idx).to(tl.int64)
            max_steps64 = max_steps_global + tl.zeros((), dtype=tl.int64)

            cur_w = word_base + (start_bit >> 5)
            acc_bits = start_bit & 31
            acc = tl.zeros((NUM_LANES,), dtype=tl.int64)
            is_first = tl.full((NUM_LANES,), 1, dtype=tl.int32)
            mask_u32 = tl.full((NUM_LANES,), 0xFFFFFFFF, dtype=tl.int64)
            has_bits = lane_total_bits > 0

            for step in range(0, max_steps_global):
                step64 = step + tl.zeros((), dtype=tl.int64)
                active = has_bits & (step64 < lane_len)
                packed = tl.load(emit_packed_ptr + lane_idx * max_steps64 + step64, mask=active, other=0).to(tl.int64)
                bits = packed & 0xFFFF
                nb = (packed >> 16) & 0x0F

                acc = tl.where(active, acc | (bits << acc_bits), acc)
                acc_bits = tl.where(active, acc_bits + nb, acc_bits)

                do_flush = active & (acc_bits >= 32)
                word32 = (acc & mask_u32).to(tl.int32)
                flush_atomic = do_flush & (is_first != 0)
                flush_direct = do_flush & (is_first == 0)

                tl.atomic_or(bitstream_cat_ptr + cur_w, word32, mask=flush_atomic)
                tl.store(bitstream_cat_ptr + cur_w, word32, mask=flush_direct)

                acc = tl.where(do_flush, acc >> 32, acc)
                acc_bits = tl.where(do_flush, acc_bits - 32, acc_bits)
                cur_w = tl.where(do_flush, cur_w + 1, cur_w)
                is_first = tl.where(do_flush, 0, is_first)

            tail_flush = has_bits & (acc_bits > 0)
            tl.atomic_or(bitstream_cat_ptr + cur_w, (acc & mask_u32).to(tl.int32), mask=tail_flush)

        _TRITON_SNAP_KERNEL = _triton_turbo_voronoi_snap_impl
        _TRITON_TANS_BATCH_PASS1_KERNEL = _triton_turbo_tans32_batch_pass1_impl
        _TRITON_TANS_BATCH_PACK_KERNEL = _triton_turbo_tans32_batch_pack_impl
        _TRITON_AVAILABLE = True
    except Exception:
        _TRITON_AVAILABLE = False

    return (
        _TRITON_AVAILABLE,
        _TRITON_SNAP_KERNEL,
        _TRITON_TANS_BATCH_PASS1_KERNEL,
        _TRITON_TANS_BATCH_PACK_KERNEL,
    )


# =============================================================================
# 3. Exact Fast CPU Voronoi E8 Snap & Packing Helpers (C99 + Pure NumPy SIMD)
# =============================================================================


def _get_kmod_lut_3_np() -> Any:
    """Return cached `(6561, 8)` uint8 lookup table mapping base-3 Voronoi index -> 8 trits."""
    global _KMOD_LUT_3_NP
    if _KMOD_LUT_3_NP is None:
        np = _get_numpy()
        idx = np.arange(6561, dtype=np.int32)[:, None]
        powers = np.array([1, 3, 9, 27, 81, 243, 729, 2187], dtype=np.int32)[None, :]
        _KMOD_LUT_3_NP = ((idx // powers) % 3).astype(np.uint8)
    return _KMOD_LUT_3_NP


def _get_voronoi_lut_np(modulus: int) -> Any:
    """Return cached contiguous float32 `(modulus^8, 8)` exact FP64-derived Voronoi coset LUT."""
    m_int = int(modulus)
    cached = _VORONOI_LUT_NP_CACHE.get(m_int)
    if cached is not None:
        return cached
    torch = _get_torch()
    np = _get_numpy()
    from .quality_boost_compression import _get_voronoi_coset_lut  # noqa: PLC0415

    lut_t, _ = _get_voronoi_coset_lut(m_int, torch.device("cpu"), torch.float32)
    lut_np = np.ascontiguousarray(lut_t.detach().to("cpu").numpy(), dtype=np.float32)
    _VORONOI_LUT_NP_CACHE[m_int] = lut_np
    return lut_np


def _pack_trits_from_voronoi_idx_np(idx_2d: Any) -> tuple[Any, int]:
    """Bit-exact fast NumPy 5-trits/byte packer matching `e8_lattice_compressor._pack_trits_base3_u8`."""
    np = _get_numpy()
    kmod_lut = _get_kmod_lut_3_np()
    trits = kmod_lut[np.asarray(idx_2d, dtype=np.int32).reshape(-1)].reshape(-1)
    n_orig = int(trits.size)
    pad = (5 - (n_orig % 5)) % 5
    if pad:
        padded = np.zeros((n_orig + pad,), dtype=np.uint8)
        padded[:n_orig] = trits
        t5 = padded.reshape(-1, 5)
    else:
        t5 = trits.reshape(-1, 5)
    packed = (
        t5[:, 0]
        + (t5[:, 1] * np.uint8(3))
        + (t5[:, 2] * np.uint8(9))
        + (t5[:, 3] * np.uint8(27))
        + (t5[:, 4] * np.uint8(81))
    ).astype(np.uint8, copy=False)
    return np.ascontiguousarray(packed), n_orig


def _np_d8_snap(x: Any) -> Any:
    """Exact Conway-Sloane O(1) D8 nearest-point snap in float32 NumPy."""
    np = _get_numpy()
    f = np.floor(x + np.float32(0.5))
    diff = x - f
    parity = (f.astype(np.int32).sum(axis=1) & 1) != 0
    if bool(parity.any()):
        p_idx = np.flatnonzero(parity)
        dp = diff[p_idx]
        worst = np.abs(dp).argmax(axis=1)
        f[p_idx, worst] += np.where(dp[np.arange(p_idx.size), worst] >= 0.0, np.float32(1.0), np.float32(-1.0))
    return f


def _np_e8_snap(x: Any) -> Any:
    """Exact Conway-Sloane O(1) E8 = D8 U (D8 + 1/2) nearest-point snap in float32 NumPy."""
    np = _get_numpy()
    c0 = _np_d8_snap(x)
    c1 = _np_d8_snap(x - np.float32(0.5)) + np.float32(0.5)
    e0 = x - c0
    e1 = x - c1
    m = (e1 * e1).sum(axis=1) < (e0 * e0).sum(axis=1)
    if bool(m.any()):
        c0[m] = c1[m]
    return c0


def _np_e8_q_to_voronoi_idx(q: Any, modulus: int) -> Any:
    """Exact closed-form integer-bitshift `k = q @ G^{-1} mod M -> lut_idx` (zero matmul!)."""
    np = _get_numpy()
    q2 = np.rint(q * np.float32(2.0)).astype(np.int32)
    k7 = q2[:, 7]
    k6 = (q2[:, 6] - k7) >> 1
    k5 = ((q2[:, 5] - k7) >> 1) + k6
    k4 = ((q2[:, 4] - k7) >> 1) + k5
    k3 = ((q2[:, 3] - k7) >> 1) + k4
    k2 = ((q2[:, 2] - k7) >> 1) + k3
    k1 = ((q2[:, 1] - k7) >> 1) + k2
    k0 = (((q2[:, 0] - k7) >> 1) + k1) >> 1
    if modulus == 4:
        return (
            (k0 & 3)
            | ((k1 & 3) << 2)
            | ((k2 & 3) << 4)
            | ((k3 & 3) << 6)
            | ((k4 & 3) << 8)
            | ((k5 & 3) << 10)
            | ((k6 & 3) << 12)
            | ((k7 & 3) << 14)
        )
    return (
        (k0 % 3)
        + 3 * (
            (k1 % 3)
            + 3 * (
                (k2 % 3)
                + 3 * (
                    (k3 % 3)
                    + 3 * (
                        (k4 % 3)
                        + 3 * ((k5 % 3) + 3 * ((k6 % 3) + 3 * (k7 % 3)))
                    )
                )
            )
        )
    )


def _cpu_voronoi_snap_vectors(
    u_in_np: Any,
    lut_np: Any,
    *,
    modulus: int,
    shift_val: float,
    cubic_gamma: float = 0.0,
    max_pullback: int = 20,
    use_c99: bool = True,
) -> tuple[Any, Any, str]:
    """Snap `(N_vecs, 8)` float32 scaled vectors into exact `E8/(M*E8)` Voronoi coset indices & centroids."""
    np = _get_numpy()
    u_work_in = np.ascontiguousarray(u_in_np, dtype=np.float32)
    n_vecs = int(u_work_in.shape[0])

    if float(cubic_gamma) > 0.0:
        torch = _get_torch()
        from .e8_lattice_compressor import cubic_compand_inverse  # noqa: PLC0415

        u_work_in = np.ascontiguousarray(
            cubic_compand_inverse(torch.from_numpy(u_work_in), float(cubic_gamma)).numpy(),
            dtype=np.float32,
        )

    c99_lib = _load_native_c99_lib() if (use_c99 and float(cubic_gamma) == 0.0) else None
    if c99_lib is not None:
        out_idx = np.empty((n_vecs,), dtype=np.int32)
        out_c = np.empty((n_vecs, 8), dtype=np.float32)
        rc = int(
            c99_lib.turbo_e8_voronoi_snap_f32_c(
                u_work_in.ctypes.data,
                lut_np.ctypes.data,
                ctypes.c_int64(n_vecs),
                ctypes.c_int32(int(modulus)),
                ctypes.c_float(float(shift_val)),
                ctypes.c_int32(int(max_pullback)),
                out_idx.ctypes.data,
                out_c.ctypes.data,
            )
        )
        if rc == 0:
            return out_idx, out_c, "c99"

    # Pure-NumPy SIMD exact Conway-Sloane snap + circumsphere ray jump + exact 0.92 pullback
    u = np.clip(u_work_in - np.float32(shift_val), np.float32(-1e5), np.float32(1e5))
    r2 = (u * u).sum(axis=1)
    rmax = float(modulus) + 1.0
    far = r2 > np.float32(rmax * rmax)
    if bool(far.any()):
        r = np.sqrt(r2[far])
        k_jump = np.floor(np.log(np.float32(rmax) / r) / np.float32(_LN_092))
        u[far] *= (np.float32(0.92) ** k_jump).astype(np.float32)[:, None]

    q = _np_e8_snap(u)
    idx = _np_e8_q_to_voronoi_idx(q, int(modulus))
    c_raw = lut_np[idx].copy()
    outside = np.abs(c_raw - q).max(axis=1) > np.float32(0.1)
    if bool(outside.any()):
        idx_out = np.flatnonzero(outside)
        u_out = u[idx_out]
        for _ in range(int(max_pullback)):
            u_out *= np.float32(0.92)
            q_n = _np_e8_snap(u_out)
            idx_n = _np_e8_q_to_voronoi_idx(q_n, int(modulus))
            cr_n = lut_np[idx_n]
            still = np.abs(cr_n - q_n).max(axis=1) > np.float32(0.1)
            done = ~still
            if bool(done.any()):
                d_idx = idx_out[done]
                idx[d_idx] = idx_n[done]
                c_raw[d_idx] = cr_n[done]
            if not bool(still.any()):
                idx_out = idx_out[:0]
                break
            idx_out = idx_out[still]
            u_out = u_out[still]
        if int(idx_out.size) > 0:
            idx[idx_out] = 0
            c_raw[idx_out] = np.float32(0.0)

    c_raw += np.float32(shift_val)
    if float(cubic_gamma) > 0.0:
        g_c = np.float32(cubic_gamma)
        c_raw = c_raw * (np.float32(1.0) + g_c * c_raw * c_raw)
    return idx, c_raw, "numpy_turbo"


# =============================================================================
# 4. Safe LDLQ Guard & Batched Blocked Super-Block Cholesky LDLQ (`turbo_ldlq_e8_quantize_batch`)
# =============================================================================


def should_enable_ldlq(
    *,
    use_ldlq: bool | None,
    safe_ldlq_guard: bool,
    n_cal_tokens: int,
    n_cols: int,
) -> bool:
    """Exact rank-deficiency LDLQ safety guard matching `scripts/stream_compress_hf_model.py`."""
    if use_ldlq is False:
        return False
    if use_ldlq is True:
        return True
    if safe_ldlq_guard:
        return int(n_cal_tokens) >= max(16, int(n_cols) // 2)
    return True


def _compute_clamped_col_scales_local(
    activations: Any,
    n_cols: int,
    *,
    max_ratio: float | None,
    device: Any,
) -> Any:
    """Compute diagonal activation Hessian column scales with optional max/min ratio clamp."""
    torch = _get_torch()
    if max_ratio is not None and float(max_ratio) <= 1.0:
        return None
    a_2d = activations.detach().to(device=device, dtype=torch.float32).reshape(-1, int(n_cols))
    h_d = a_2d.pow(2).mean(dim=0).clamp_min(1e-6)
    h_sqrt = h_d.sqrt()
    geom_mean = h_sqrt.log().mean().exp().clamp_min(1e-6)
    cs = h_sqrt / geom_mean
    if max_ratio is not None:
        r_lim = math.sqrt(max(1.0, float(max_ratio)))
        cs = cs.clamp(1.0 / r_lim, r_lim)
    else:
        cs = cs.clamp(0.1, 20.0)
    return cs.to(torch.float16).contiguous()


@dataclass
class TurboLDLQReport:
    """Telemetry from `turbo_ldlq_e8_quantize_batch`."""

    num_experts: int
    total_rows: int
    n_cols: int
    n_pad: int
    mode: str
    block_cols: int
    device: str
    snap_backend: str
    ldlq_enabled: bool
    ldlq_guard_triggered: bool
    monotone_guard_enabled: bool
    monotone_fallback_rows: int
    n_refine_passes: int
    elapsed_ms: float
    hessian_ctx_ms: float
    sweep_ms: float
    pack_ms: float
    weights_per_sec: float
    m_weights_per_sec: float


def _pack_e8_from_turbo_outputs(
    *,
    mode: str,
    m_rows: int,
    n_cols: int,
    n_pad: int,
    block_h: int,
    use_hadamard: bool,
    hadamard_seed: int,
    col_scales_fp16: Any,
    so8_rot_q: Any,
    idx_slice_np_or_t: Any,
    scales_fp16_t: Any,
    gamma_use: float,
    resolved_radii: tuple[float, float, float] | None,
    device: Any,
) -> Any:
    """Pack `(m_rows, b_per_row)` raw Voronoi/E8-256 indices into a 100% standard `PackedE8Weight`."""
    torch = _get_torch()
    np = _get_numpy()
    from .e8_lattice_compressor import PackedE8Weight, _VORONOI_SHIFT_VAL  # noqa: PLC0415

    if mode == "e8_1bit":
        if isinstance(idx_slice_np_or_t, torch.Tensor):
            packed_codes = idx_slice_np_or_t.to(device=device, dtype=torch.uint8).reshape(-1).contiguous()
        else:
            packed_codes = torch.from_numpy(
                np.ascontiguousarray(idx_slice_np_or_t, dtype=np.uint8).reshape(-1).copy()
            ).to(device=device)
        trit_count = 0
    elif mode == "e8_2bit":
        if isinstance(idx_slice_np_or_t, torch.Tensor):
            idx_i32 = idx_slice_np_or_t.reshape(-1).to(device=device, dtype=torch.int32)
            packed_codes = (
                idx_i32.to(torch.uint16) if hasattr(torch, "uint16") else idx_i32.to(torch.int16)
            ).contiguous()
        else:
            arr_u16 = np.ascontiguousarray(idx_slice_np_or_t, dtype=np.uint16).reshape(-1)
            if hasattr(torch, "uint16"):
                packed_codes = torch.from_numpy(arr_u16.copy()).to(device=device)
            else:
                packed_codes = torch.from_numpy(arr_u16.view(np.int16).copy()).to(device=device)
        trit_count = 0
    else:  # e8_1p6bit
        if isinstance(idx_slice_np_or_t, torch.Tensor):
            idx_np = idx_slice_np_or_t.detach().to("cpu").numpy()
        else:
            idx_np = idx_slice_np_or_t
        packed_np, trit_count = _pack_trits_from_voronoi_idx_np(idx_np)
        packed_codes = torch.from_numpy(packed_np.copy()).to(device=device)

    return PackedE8Weight(
        mode=mode,
        orig_shape=(int(m_rows), int(n_cols)),
        padded_in_features=int(n_pad),
        fwht_block_size=int(block_h),
        packed_codes=packed_codes,
        packed_trit_count=int(trit_count),
        row_scales=scales_fp16_t.to(device=device, dtype=torch.float16).clone().contiguous(),
        use_hadamard=bool(use_hadamard),
        hadamard_seed=int(hadamard_seed),
        shift_val=_VORONOI_SHIFT_VAL if mode != "e8_1bit" else 0.0,
        tower_rank=0,
        u_tower_bf16=None,
        v_tower_bf16=None,
        col_scales_fp16=col_scales_fp16.to(device=device).clone() if col_scales_fp16 is not None else None,
        so8_rot_q=so8_rot_q.to(device=device).clone() if so8_rot_q is not None else None,
        cubic_gamma=float(gamma_use),
        shell_radii=resolved_radii,
        dual_pkg=None,
    )


def _run_turbo_blocked_ldlq_cpu(
    w_aligned_3d: Any,
    ctx: Any,
    *,
    mode: str,
    alpha_use: float,
    resolved_radii: tuple[float, float, float] | None,
    gamma_use: float,
    block_cols: int,
    n_refine_passes: int,
    monotone_guard: bool,
    run_ldlq: bool,
    use_c99: bool,
) -> tuple[Any, Any, Any, str, int]:
    """CPU-accelerated Blocked Super-Block Cholesky LDLQ + vectorized plain-E8 baseline."""
    torch = _get_torch()
    np = _get_numpy()
    from .e8_lattice_compressor import _VORONOI_SHIFT_VAL, build_e8_shell_256_codebook  # noqa: PLC0415

    m_rows, b_per_row, _ = w_aligned_3d.shape
    n_pad = int(b_per_row * 8)
    w_np = np.ascontiguousarray(w_aligned_3d.detach().to("cpu", dtype=torch.float32).reshape(m_rows, n_pad).numpy())
    row_max = np.abs(w_np).max(axis=1)
    # Match torch.std (ddof=1) for exact parity with ActivationWeightedE8Compressor!
    ddof = 1 if n_pad > 1 else 0
    row_std = np.maximum(w_np.std(axis=1, ddof=ddof), np.float32(1e-7)).astype(np.float32)

    snap_backend = "numpy_turbo"
    if mode == "e8_1bit":
        cb_t = build_e8_shell_256_codebook(
            device="cpu", dtype=torch.float32, shell_radii=resolved_radii, cubic_gamma=gamma_use
        )
        cb_np = np.ascontiguousarray(cb_t.numpy(), dtype=np.float32)
        cb_t_np = np.ascontiguousarray(cb_np.T, dtype=np.float32)
        cb_n2 = (cb_np * cb_np).sum(axis=1)[None, :].astype(np.float32)
        norm_div = 1.0 if resolved_radii is not None else float(alpha_use)
        s0_init = np.where(row_max > 0.0, np.float32(norm_div) * row_std, np.float32(1.0)).astype(np.float32)
        u0 = (w_np / s0_init[:, None]).reshape(-1, 8)
        idx0_chunks: list[Any] = []
        for s_off in range(0, int(u0.shape[0]), 8192):
            uc = u0[s_off : s_off + 8192]
            idx0_chunks.append((cb_n2 - np.float32(2.0) * (uc @ cb_t_np)).argmin(axis=1).astype(np.uint8))
        idx0_flat = np.concatenate(idx0_chunks, axis=0)
        c0 = cb_np[idx0_flat].reshape(m_rows, n_pad)
        snap_backend = "blas_e8_256"
    else:
        mod_int = 4 if mode == "e8_2bit" else 3
        lut_np = _get_voronoi_lut_np(mod_int)
        s0_init = np.where(row_max > 0.0, np.float32(alpha_use) * row_std, np.float32(1.0)).astype(np.float32)
        u0 = (w_np / s0_init[:, None]).reshape(-1, 8)
        idx0_flat, c0_flat, snap_backend = _cpu_voronoi_snap_vectors(
            u0,
            lut_np,
            modulus=mod_int,
            shift_val=_VORONOI_SHIFT_VAL,
            cubic_gamma=gamma_use,
            max_pullback=20,
            use_c99=use_c99,
        )
        c0 = c0_flat.reshape(m_rows, n_pad)

    # Exact optimal L2 per-row scale from vectorized plain-E8 pass (exact match to ActivationWeightedE8Compressor!)
    c0_den = np.maximum((c0 * c0).sum(axis=1), np.float32(1e-12))
    s_l2 = np.where(row_max > 0.0, (w_np * c0).sum(axis=1) / c0_den, np.float32(0.0))
    s_l2_fp16 = np.clip(s_l2, -65000.0, 65000.0).astype(np.float16)
    best_idx = idx0_flat.reshape(m_rows, b_per_row).copy()
    best_scales = s_l2_fp16.copy()
    best_c = c0.copy()

    if not run_ldlq or ctx is None:
        return best_idx, best_scales, best_c, snap_backend, 0

    h_np = np.ascontiguousarray(ctx.h_aligned_work.detach().to("cpu", dtype=torch.float32).numpy())
    l_np = np.ascontiguousarray(ctx.l_blk_gemm_work.detach().to("cpu", dtype=torch.float32).numpy())
    hw_2d = w_np @ h_np

    if monotone_guard:
        hc0 = c0 @ h_np
        s0_f = s_l2_fp16.astype(np.float32)[:, None]
        best_err = ((c0 * s0_f - w_np) * (hc0 * s0_f - hw_2d)).sum(axis=1)
    else:
        best_err = np.full((m_rows,), np.inf, dtype=np.float32)

    s_blk = max(1, min(b_per_row, int(block_cols) // 8))
    s_cur = s_l2_fp16.astype(np.float32).copy()
    w_work = np.empty_like(w_np)
    c_all = np.empty_like(w_np)
    idx_all = np.empty((m_rows, b_per_row), dtype=np.uint8 if mode == "e8_1bit" else np.int32)
    ldlq_ever_improved = np.zeros((m_rows,), dtype=np.bool_)

    for _pass in range(max(1, int(n_refine_passes))):
        s_safe = np.where(np.abs(s_cur) < np.float32(1e-12), np.float32(1.0), s_cur).astype(np.float32)
        inv_s = (np.float32(1.0) / s_safe).astype(np.float32)
        np.copyto(w_work, w_np)

        # Blocked Super-Block Cholesky LDLQ reverse sweep (BLAS-3 GEMM at super-block boundaries!)
        for k_hi in range(b_per_row, 0, -s_blk):
            k_lo = max(0, k_hi - s_blk)
            s_cur_blk = k_hi - k_lo
            col_lo = k_lo * 8
            col_hi = k_hi * 8
            w_sb = w_work[:, col_lo:col_hi].copy()
            e_sb = np.empty((m_rows, s_cur_blk * 8), dtype=np.float32)

            for k in range(k_hi - 1, k_lo - 1, -1):
                lk = k - k_lo
                k8 = k * 8
                wt_k = w_sb[:, lk * 8 : (lk + 1) * 8]
                if mode == "e8_1bit":
                    u_k = wt_k * inv_s[:, None]
                    ik = (cb_n2 - np.float32(2.0) * (u_k @ cb_t_np)).argmin(axis=1).astype(np.uint8)
                    ck = cb_np[ik]
                else:
                    ik, ck, _ = _cpu_voronoi_snap_vectors(
                        wt_k * inv_s[:, None],
                        lut_np,
                        modulus=mod_int,
                        shift_val=_VORONOI_SHIFT_VAL,
                        cubic_gamma=gamma_use,
                        max_pullback=20,
                        use_c99=use_c99,
                    )
                idx_all[:, k] = ik
                c_all[:, k8 : k8 + 8] = ck
                ek = ck * s_cur[:, None] - w_np[:, k8 : k8 + 8]
                e_sb[:, lk * 8 : (lk + 1) * 8] = ek
                if lk > 0:
                    w_sb[:, : lk * 8] -= ek @ l_np[k, :, col_lo:k8]

            if k_lo > 0:
                l_super = l_np[k_lo:k_hi, :, :col_lo].reshape(s_cur_blk * 8, col_lo)
                w_work[:, :col_lo] -= e_sb @ l_super

        # Closed-form Hessian-optimal per-row scale & zero-cancellation FP16 Hessian MSE comparison
        hc_2d = c_all @ h_np
        num_h = (w_np * hc_2d).sum(axis=1)
        den_h = np.maximum((c_all * hc_2d).sum(axis=1), np.float32(1e-12))
        s_opt_raw = np.where(den_h > np.float32(1e-11), num_h / den_h, s_cur)
        s_opt_raw = np.where(np.isfinite(s_opt_raw), np.clip(s_opt_raw, -65000.0, 65000.0), s_cur)
        s_opt_fp16 = s_opt_raw.astype(np.float16)
        s_cur_fp16 = np.clip(s_cur, -65000.0, 65000.0).astype(np.float16)

        sc_f = s_cur_fp16.astype(np.float32)[:, None]
        so_f = s_opt_fp16.astype(np.float32)[:, None]
        e_cur = ((c_all * sc_f - w_np) * (hc_2d * sc_f - hw_2d)).sum(axis=1)
        e_opt = ((c_all * so_f - w_np) * (hc_2d * so_f - hw_2d)).sum(axis=1)
        pick_opt = e_opt < e_cur
        s_pass = np.where(pick_opt, s_opt_fp16, s_cur_fp16)
        e_pass = np.where(pick_opt, e_opt, e_cur)

        s_cur = s_pass.astype(np.float32)
        improve = e_pass < best_err
        best_err = np.where(improve, e_pass, best_err)
        best_scales = np.where(improve, s_pass, best_scales)
        if bool(improve.any()):
            best_idx[improve] = idx_all[improve]
            best_c[improve] = c_all[improve]
            ldlq_ever_improved |= improve

    fallback_rows = int((~ldlq_ever_improved).sum()) if monotone_guard else 0
    return best_idx, best_scales, best_c, snap_backend, fallback_rows


def _run_turbo_blocked_ldlq_cuda(
    w_aligned_3d: Any,
    ctx: Any,
    *,
    mode: str,
    alpha_use: float,
    resolved_radii: tuple[float, float, float] | None,
    gamma_use: float,
    block_cols: int,
    n_refine_passes: int,
    monotone_guard: bool,
    run_ldlq: bool,
) -> tuple[Any, Any, Any, str, int]:
    """CUDA-accelerated Blocked Super-Block Cholesky LDLQ with 0-sync Triton Voronoi kernel."""
    torch = _get_torch()
    from .e8_lattice_compressor import _VORONOI_SHIFT_VAL, _e8_generator_matrices, build_e8_shell_256_codebook  # noqa: PLC0415
    from .quality_boost_compression import _get_voronoi_coset_lut, _voronoi_snap_single_block_fixed_scale  # noqa: PLC0415

    dev = w_aligned_3d.device
    m_rows, b_per_row, _ = w_aligned_3d.shape
    n_pad = int(b_per_row * 8)
    work_dtype = ctx.work_dtype if ctx is not None else torch.float32

    w_2d = w_aligned_3d.to(device=dev, dtype=work_dtype).reshape(m_rows, n_pad).contiguous()
    row_max = w_2d.abs().amax(dim=-1)
    row_std = w_2d.std(dim=-1).clamp_min(1e-7)

    triton_ok, triton_snap, _, _ = _get_triton_kernels()
    use_triton_voronoi = bool(
        mode != "e8_1bit"
        and triton_ok
        and triton_snap is not None
        and dev.type == "cuda"
        and work_dtype == torch.float32
        and float(gamma_use) == 0.0
    )

    cb_1bit = None
    cb_1bit_t = None
    cb_1bit_n2 = None
    voronoi_lut = None
    radix_weights = None
    g_inv = None
    mod_int = 4 if mode == "e8_2bit" else 3

    if mode == "e8_1bit":
        cb_1bit = build_e8_shell_256_codebook(
            device=dev, dtype=work_dtype, shell_radii=resolved_radii, cubic_gamma=gamma_use
        )
        cb_1bit_t = cb_1bit.t().contiguous()
        cb_1bit_n2 = cb_1bit.pow(2).sum(dim=-1).unsqueeze(0)
        norm_div = 1.0 if resolved_radii is not None else float(alpha_use)
        s0_init = torch.where(row_max > 0.0, float(norm_div) * row_std, torch.ones_like(row_std))
        u0 = (w_2d / s0_init.unsqueeze(-1)).reshape(-1, 8)
        idx0 = (cb_1bit_n2 - 2.0 * (u0 @ cb_1bit_t)).argmin(dim=-1).to(torch.uint8)
        c0 = cb_1bit[idx0.to(torch.long)].reshape(m_rows, n_pad)
        snap_backend = "cuda_cublas_e8_256"
    else:
        voronoi_lut, radix_weights = _get_voronoi_coset_lut(mod_int, dev, work_dtype)
        s0_init = torch.where(row_max > 0.0, float(alpha_use) * row_std, torch.ones_like(row_std))
        if use_triton_voronoi:
            n_vecs = m_rows * b_per_row
            idx0 = torch.empty((n_vecs,), dtype=torch.int32, device=dev)
            c0 = torch.empty((m_rows, n_pad), dtype=torch.float32, device=dev)
            dummy_err = torch.empty((1,), dtype=torch.float32, device=dev)
            block_n = 256
            triton_snap[((n_vecs + block_n - 1) // block_n,)](
                w_2d,
                w_2d,
                s0_init,
                s0_init,
                voronoi_lut,
                idx0,
                c0,
                dummy_err,
                int(n_vecs),
                int(b_per_row),
                int(n_pad),
                int(n_pad),
                int(n_pad),
                8,
                float(_VORONOI_SHIFT_VAL),
                MODULUS=int(mod_int),
                MAX_PULLBACK=20,
                WRITE_ERR=False,
                BLOCK_N=block_n,
            )
            snap_backend = "cuda_triton_voronoi"
        else:
            _, g_inv = _e8_generator_matrices(dev, dtype=work_dtype)
            km0, c0_flat = _voronoi_snap_single_block_fixed_scale(
                w_2d.reshape(-1, 8),
                s0_init.repeat_interleave(b_per_row),
                modulus=mod_int,
                shift_val=_VORONOI_SHIFT_VAL,
                cubic_gamma=gamma_use,
                g_inv=g_inv,
                voronoi_lut=voronoi_lut,
                radix_weights=radix_weights,
            )
            idx0 = (km0 * radix_weights).sum(dim=-1).to(torch.int32)
            c0 = c0_flat.reshape(m_rows, n_pad)
            snap_backend = "cuda_torch_voronoi"

    s_l2 = torch.where(
        row_max > 0.0,
        (w_2d * c0).sum(dim=-1) / c0.pow(2).sum(dim=-1).clamp_min(1e-12),
        torch.zeros_like(row_max),
    )
    s_l2_fp16 = s_l2.clamp(-65000.0, 65000.0).to(torch.float16)
    best_idx = idx0.reshape(m_rows, b_per_row).clone()
    best_scales = s_l2_fp16.clone()
    best_c = c0.clone()

    if not run_ldlq or ctx is None:
        return best_idx, best_scales, best_c, snap_backend, 0

    h_work = ctx.h_aligned_work
    l_gemm = ctx.l_blk_gemm_work
    hw_2d = w_2d @ h_work

    if monotone_guard:
        hc0 = c0 @ h_work
        s0_w = s_l2_fp16.to(work_dtype).unsqueeze(-1)
        best_err = ((c0 * s0_w - w_2d) * (hc0 * s0_w - hw_2d)).sum(dim=-1)
    else:
        best_err = torch.full((m_rows,), float("inf"), dtype=work_dtype, device=dev)

    s_blk = max(1, min(b_per_row, int(block_cols) // 8))
    s_cur = s_l2_fp16.to(work_dtype).clone()
    w_work = torch.empty_like(w_2d)
    c_all = torch.empty_like(w_2d)
    idx_all = torch.empty((m_rows, b_per_row), dtype=torch.uint8 if mode == "e8_1bit" else torch.int32, device=dev)
    e_sb_full = torch.empty((m_rows, s_blk * 8), dtype=work_dtype, device=dev)
    idx_k_buf = torch.empty((m_rows,), dtype=torch.int32, device=dev) if use_triton_voronoi else None
    ldlq_ever_improved = torch.zeros((m_rows,), dtype=torch.bool, device=dev)
    block_n = 256
    grid_m = ((m_rows + block_n - 1) // block_n,)

    for _pass in range(max(1, int(n_refine_passes))):
        s_safe = torch.where(s_cur.abs() < 1e-12, torch.ones_like(s_cur), s_cur)
        w_work.copy_(w_2d)

        for k_hi in range(b_per_row, 0, -s_blk):
            k_lo = max(0, k_hi - s_blk)
            s_cur_blk = k_hi - k_lo
            col_lo = k_lo * 8
            col_hi = k_hi * 8
            w_sb = w_work[:, col_lo:col_hi]
            e_sb = e_sb_full[:, : s_cur_blk * 8]

            for k in range(k_hi - 1, k_lo - 1, -1):
                lk = k - k_lo
                k8 = k * 8
                wt_k = w_sb[:, lk * 8 : (lk + 1) * 8]
                wo_k = w_2d[:, k8 : k8 + 8]
                co_k = c_all[:, k8 : k8 + 8]
                ek_view = e_sb[:, lk * 8 : (lk + 1) * 8]

                if mode == "e8_1bit":
                    assert cb_1bit is not None and cb_1bit_t is not None and cb_1bit_n2 is not None
                    u_k = wt_k / s_safe.unsqueeze(-1)
                    ik = (cb_1bit_n2 - 2.0 * (u_k @ cb_1bit_t)).argmin(dim=-1)
                    idx_all[:, k] = ik.to(torch.uint8)
                    ck = cb_1bit[ik]
                    co_k.copy_(ck)
                    torch.mul(ck, s_cur.unsqueeze(-1), out=ek_view)
                    ek_view.sub_(wo_k)
                elif use_triton_voronoi:
                    assert triton_snap is not None and voronoi_lut is not None and idx_k_buf is not None
                    triton_snap[grid_m](
                        wt_k,
                        wo_k,
                        s_cur,
                        s_safe,
                        voronoi_lut,
                        idx_k_buf,
                        co_k,
                        ek_view,
                        int(m_rows),
                        1,
                        int(w_sb.stride(0)),
                        int(n_pad),
                        int(n_pad),
                        int(e_sb.stride(0)),
                        float(_VORONOI_SHIFT_VAL),
                        MODULUS=int(mod_int),
                        MAX_PULLBACK=20,
                        WRITE_ERR=True,
                        BLOCK_N=block_n,
                    )
                    idx_all[:, k] = idx_k_buf
                else:
                    assert g_inv is not None and voronoi_lut is not None and radix_weights is not None
                    km_k, ck = _voronoi_snap_single_block_fixed_scale(
                        wt_k,
                        s_safe,
                        modulus=mod_int,
                        shift_val=_VORONOI_SHIFT_VAL,
                        cubic_gamma=gamma_use,
                        g_inv=g_inv,
                        voronoi_lut=voronoi_lut,
                        radix_weights=radix_weights,
                    )
                    idx_all[:, k] = (km_k * radix_weights).sum(dim=-1).to(torch.int32)
                    co_k.copy_(ck)
                    torch.mul(ck, s_cur.unsqueeze(-1), out=ek_view)
                    ek_view.sub_(wo_k)

                if lk > 0:
                    w_sb[:, : lk * 8].addmm_(ek_view, l_gemm[k, :, col_lo:k8], beta=1.0, alpha=-1.0)

            if k_lo > 0:
                l_super = l_gemm[k_lo:k_hi, :, :col_lo].reshape(s_cur_blk * 8, col_lo)
                w_work[:, :col_lo].addmm_(e_sb, l_super, beta=1.0, alpha=-1.0)

        hc_2d = c_all @ h_work
        num_h = (w_2d * hc_2d).sum(dim=-1)
        den_h = (c_all * hc_2d).sum(dim=-1).clamp_min(1e-12)
        s_opt = torch.where(den_h > 1e-11, num_h / den_h, s_cur)
        s_opt = torch.where(torch.isfinite(s_opt), s_opt.clamp(-65000.0, 65000.0), s_cur)
        s_cur_fp16 = s_cur.clamp(-65000.0, 65000.0).to(torch.float16)
        s_opt_fp16 = s_opt.to(torch.float16)
        sc_w = s_cur_fp16.to(work_dtype).unsqueeze(-1)
        so_w = s_opt_fp16.to(work_dtype).unsqueeze(-1)
        e_cur = ((c_all * sc_w - w_2d) * (hc_2d * sc_w - hw_2d)).sum(dim=-1)
        e_opt = ((c_all * so_w - w_2d) * (hc_2d * so_w - hw_2d)).sum(dim=-1)
        pick_opt = e_opt < e_cur
        s_pass = torch.where(pick_opt, s_opt_fp16, s_cur_fp16)
        e_pass = torch.where(pick_opt, e_opt, e_cur)

        s_cur = s_pass.to(work_dtype)
        improve = e_pass < best_err
        best_err = torch.where(improve, e_pass, best_err)
        best_scales = torch.where(improve, s_pass, best_scales)
        best_idx = torch.where(improve.unsqueeze(-1), idx_all, best_idx)
        best_c = torch.where(improve.unsqueeze(-1), c_all, best_c)
        ldlq_ever_improved = ldlq_ever_improved | improve

    fallback_rows = int((~ldlq_ever_improved).sum().item()) if monotone_guard else 0
    return best_idx, best_scales, best_c, snap_backend, fallback_rows


def turbo_ldlq_e8_quantize_batch(
    weights: Sequence[Any] | Any,
    *,
    hessian_ctx: Any | None = None,
    activations: Any | None = None,
    hessian: Any | None = None,
    mode: str = "e8_1p6bit",
    block_cols: int = DEFAULT_BLOCK_COLS,
    use_hadamard: bool = True,
    so8_rot_q: Any | None = None,
    orbit_radii: tuple[float, float, float] | str | None = None,
    cubic_gamma: float = 0.0,
    damp_ratio: float = 0.01,
    n_refine_passes: int = 2,
    alpha: float | None = None,
    seed: int = 2026,
    use_ldlq: bool | None = None,
    safe_ldlq_guard: bool = True,
    monotone_guard: bool = True,
    max_col_scale_ratio: float | None = None,
    compute_dtype: Any | None = None,
    use_c99: bool = True,
    return_reconstructed: bool = False,
) -> tuple[list[Any], list[Any] | None, Any | None, TurboLDLQReport]:
    """Batched GPU/CPU-vectorized Blocked Super-Block Cholesky LDLQ `E8` quantizer.

    Stacks `B` expert matrices (`(B, M, N)` or `Sequence[(M_i, N)]`) along rows, executes ONE
    batched FWHT + ONE shared Block-8 LDL context + ONE cache-blocked super-block sweep
    (`block_cols = 8 | 16 | 32 | 64`) with exact `safe_ldlq_guard` and strict per-row
    monotone Hessian-MSE protection.

    Returns `(packed_e8_list, reconstructed_list_or_None, hessian_ctx_or_None, report)`.
    """
    t_start = time.perf_counter()
    torch = _get_torch()
    F = torch.nn.functional
    from .e8_lattice_compressor import (  # noqa: PLC0415
        _DEFAULT_ALPHA_BY_MODE,
        _blocked_fwht,
        _fwht_sign_vector,
        _pad_to_fwht_mult8,
        fit_e8_256_orbit_radii,
    )
    from .quality_boost_compression import (  # noqa: PLC0415
        _devices_match,
        _reconstruct_from_ldlq_blocks,
        prepare_ldlq_hessian_context,
    )

    if mode not in SUPPORTED_E8_MODES:
        raise ValueError(f"Unsupported E8 mode {mode!r}; expected one of {SUPPORTED_E8_MODES}")
    bc = int(block_cols)
    if bc < 8 or (bc % 8) != 0:
        raise ValueError(f"block_cols must be a positive multiple of 8 (e.g. 8, 16, 32, 64), got {block_cols}")

    if isinstance(weights, torch.Tensor):
        if weights.ndim == 2:
            w_list = [weights]
        elif weights.ndim == 3:
            w_list = [weights[i] for i in range(int(weights.shape[0]))]
        else:
            raise ValueError(f"Expected 2D or 3D weights tensor, got shape {tuple(weights.shape)}")
    else:
        w_list = list(weights)

    if len(w_list) == 0:
        raise ValueError("turbo_ldlq_e8_quantize_batch requires at least one weight matrix")

    dev = w_list[0].device
    n_cols = int(w_list[0].shape[1])
    row_counts: list[int] = []
    for idx_w, w_i in enumerate(w_list):
        if w_i.ndim != 2 or int(w_i.shape[1]) != n_cols:
            raise ValueError(f"weights[{idx_w}] shape {tuple(w_i.shape)} incompatible with width {n_cols}")
        if not _devices_match(w_i.device, dev):
            raise ValueError(f"weights[{idx_w}] device {w_i.device} != {dev}")
        row_counts.append(int(w_i.shape[0]))

    n_cal_tokens = (
        int(activations.reshape(-1, n_cols).shape[0])
        if activations is not None
        else (n_cols if (hessian is not None or hessian_ctx is not None) else 0)
    )
    has_hessian_input = (hessian_ctx is not None) or (activations is not None) or (hessian is not None)
    guard_allows = should_enable_ldlq(
        use_ldlq=use_ldlq,
        safe_ldlq_guard=safe_ldlq_guard,
        n_cal_tokens=n_cal_tokens,
        n_cols=n_cols,
    )
    run_ldlq = bool(has_hessian_input and guard_allows)
    guard_triggered = bool(has_hessian_input and (use_ldlq is None) and safe_ldlq_guard and (not guard_allows))
    if use_ldlq is True and not has_hessian_input:
        raise ValueError("use_ldlq=True requires `hessian_ctx`, `activations`, or `hessian`")

    t_ctx0 = time.perf_counter()
    ctx = None
    col_scales_fp16 = None
    signs_f32 = None
    q_rot = None

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if run_ldlq:
            if hessian_ctx is not None:
                ctx = hessian_ctx
                if ctx.n_cols != n_cols:
                    raise ValueError(f"hessian_ctx.n_cols ({ctx.n_cols}) != weight width ({n_cols})")
                if not _devices_match(ctx.device, dev):
                    raise ValueError(f"hessian_ctx.device ({ctx.device}) != weight device ({dev})")
                if ctx.use_hadamard != bool(use_hadamard):
                    raise ValueError(f"hessian_ctx.use_hadamard ({ctx.use_hadamard}) != use_hadamard ({use_hadamard})")
            else:
                cs_override = (
                    _compute_clamped_col_scales_local(
                        activations, n_cols, max_ratio=max_col_scale_ratio, device=dev
                    )
                    if (activations is not None and max_col_scale_ratio is not None)
                    else None
                )
                ctx = prepare_ldlq_hessian_context(
                    n_cols=n_cols,
                    activations=activations,
                    hessian=hessian,
                    col_scales_fp16=cs_override,
                    use_col_precond=(cs_override is not None) if max_col_scale_ratio is not None else None,
                    use_hadamard=use_hadamard,
                    seed=seed,
                    so8_rot_q=so8_rot_q,
                    damp_ratio=damp_ratio,
                    device=dev,
                    compute_dtype=torch.float32 if compute_dtype is None else compute_dtype,
                )
            n_pad = int(ctx.n_pad)
            block_h = int(ctx.block_h)
            b_per_row = int(ctx.b_per_row)
            col_scales_fp16 = ctx.col_scales_fp16
            signs_f32 = ctx.signs_f32
            q_rot = ctx.so8_rot_q
        else:
            _, n_pad, block_h = _pad_to_fwht_mult8(torch.zeros((1, n_cols), dtype=torch.float32, device=dev))
            b_per_row = n_pad // 8
            if activations is not None:
                col_scales_fp16 = _compute_clamped_col_scales_local(
                    activations, n_cols, max_ratio=max_col_scale_ratio, device=dev
                )
            signs_f32 = _fwht_sign_vector(n_pad, seed=int(seed), device=dev) if use_hadamard else None
            q_rot = so8_rot_q.detach().to(device=dev, dtype=torch.float32).contiguous() if so8_rot_q is not None else None

        t_ctx1 = time.perf_counter()

        w_stack = torch.cat([w_i.detach().to(torch.float32) for w_i in w_list], dim=0)
        m_total = int(w_stack.shape[0])
        if col_scales_fp16 is not None:
            w_quant_in = w_stack * col_scales_fp16.float().clamp_min(1e-6).unsqueeze(0)
        else:
            w_quant_in = w_stack

        w_pad = F.pad(w_quant_in, (0, n_pad - n_cols), value=0.0) if n_pad > n_cols else w_quant_in
        w_rot = (
            _blocked_fwht(w_pad, block_h=block_h, signs=signs_f32, inverse=False)
            if (use_hadamard and signs_f32 is not None)
            else w_pad
        )
        x_blocks_raw = w_rot.view(m_total, b_per_row, 8)
        w_aligned_3d = (x_blocks_raw @ q_rot) if q_rot is not None else x_blocks_raw

        alpha_use = float(alpha) if alpha is not None else _DEFAULT_ALPHA_BY_MODE[mode]
        gamma_use = float(cubic_gamma)
        resolved_radii: tuple[float, float, float] | None = None
        if mode == "e8_1bit" and orbit_radii is not None:
            if isinstance(orbit_radii, str):
                resolved_radii = fit_e8_256_orbit_radii(w_aligned_3d, mode=orbit_radii)
            else:
                resolved_radii = (float(orbit_radii[0]), float(orbit_radii[1]), float(orbit_radii[2]))

        t_sw0 = time.perf_counter()
        eff_block_cols = max(8, min(n_pad, bc))
        if dev.type == "cuda":
            best_idx_all, best_scales_fp16, best_c_2d, snap_backend, fallback_rows = _run_turbo_blocked_ldlq_cuda(
                w_aligned_3d,
                ctx,
                mode=mode,
                alpha_use=alpha_use,
                resolved_radii=resolved_radii,
                gamma_use=gamma_use,
                block_cols=eff_block_cols,
                n_refine_passes=n_refine_passes,
                monotone_guard=monotone_guard,
                run_ldlq=run_ldlq,
            )
            best_scales_t = best_scales_fp16
            best_c_t = best_c_2d
        else:
            best_idx_all, best_scales_np, best_c_np, snap_backend, fallback_rows = _run_turbo_blocked_ldlq_cpu(
                w_aligned_3d,
                ctx,
                mode=mode,
                alpha_use=alpha_use,
                resolved_radii=resolved_radii,
                gamma_use=gamma_use,
                block_cols=eff_block_cols,
                n_refine_passes=n_refine_passes,
                monotone_guard=monotone_guard,
                run_ldlq=run_ldlq,
                use_c99=use_c99,
            )
            best_scales_t = torch.from_numpy(best_scales_np.copy())
            best_c_t = torch.from_numpy(best_c_np) if return_reconstructed else None
        t_sw1 = time.perf_counter()

        rec_full = None
        if return_reconstructed and best_c_t is not None:
            if ctx is not None:
                rec_full = _reconstruct_from_ldlq_blocks(best_c_t, best_scales_t, ctx)
            else:
                w_rot_hat = best_c_t.float() * best_scales_t.float().unsqueeze(-1)
                if q_rot is not None:
                    w_rot_hat = (w_rot_hat.view(m_total, b_per_row, 8) @ q_rot.t()).reshape(m_total, n_pad)
                w_pad_hat = (
                    _blocked_fwht(w_rot_hat, block_h=block_h, signs=signs_f32, inverse=True)
                    if (use_hadamard and signs_f32 is not None)
                    else w_rot_hat
                )
                rec_full = w_pad_hat[:, :n_cols]
                if col_scales_fp16 is not None:
                    rec_full = rec_full / col_scales_fp16.float().clamp_min(1e-6).unsqueeze(0)

        t_pk0 = time.perf_counter()
        pkgs: list[Any] = []
        recs: list[Any] | None = [] if return_reconstructed else None
        r_off = 0
        for m_i in row_counts:
            r_end = r_off + m_i
            pkg_i = _pack_e8_from_turbo_outputs(
                mode=mode,
                m_rows=m_i,
                n_cols=n_cols,
                n_pad=n_pad,
                block_h=block_h,
                use_hadamard=use_hadamard,
                hadamard_seed=seed,
                col_scales_fp16=col_scales_fp16,
                so8_rot_q=q_rot,
                idx_slice_np_or_t=best_idx_all[r_off:r_end],
                scales_fp16_t=best_scales_t[r_off:r_end],
                gamma_use=gamma_use,
                resolved_radii=resolved_radii,
                device=dev,
            )
            pkgs.append(pkg_i)
            if recs is not None and rec_full is not None:
                recs.append(rec_full[r_off:r_end].contiguous())
            r_off = r_end
        t_pk1 = time.perf_counter()

    elapsed_s = max(1e-9, time.perf_counter() - t_start)
    tot_weights = float(m_total * n_cols)
    report = TurboLDLQReport(
        num_experts=len(w_list),
        total_rows=m_total,
        n_cols=n_cols,
        n_pad=n_pad,
        mode=mode,
        block_cols=eff_block_cols,
        device=str(dev),
        snap_backend=snap_backend,
        ldlq_enabled=run_ldlq,
        ldlq_guard_triggered=guard_triggered,
        monotone_guard_enabled=bool(monotone_guard),
        monotone_fallback_rows=fallback_rows,
        n_refine_passes=max(1, int(n_refine_passes)) if run_ldlq else 0,
        elapsed_ms=round(elapsed_s * 1000.0, 3),
        hessian_ctx_ms=round((t_ctx1 - t_ctx0) * 1000.0, 3),
        sweep_ms=round((t_sw1 - t_sw0) * 1000.0, 3),
        pack_ms=round((t_pk1 - t_pk0) * 1000.0, 3),
        weights_per_sec=round(tot_weights / elapsed_s, 1),
        m_weights_per_sec=round(tot_weights / elapsed_s / 1e6, 4),
    )
    return pkgs, recs, ctx, report


# =============================================================================
# 5. Zero-Python-Loop Vectorized 32-Way tANS Encoder (`turbo_tans32_encode*`)
# =============================================================================


def _resolve_tans_chunk_size(n_sym: int, lanes: int, chunk_symbols: int) -> tuple[int, int]:
    """Exact chunking rule matching `qwen_learning.tans_lattice_codec.tans_encode_e8_codes`."""
    if int(chunk_symbols) > 0:
        c_size = max(lanes, ((int(chunk_symbols) + lanes - 1) // lanes) * lanes)
    else:
        c_size = 65536 if n_sym > 65536 else max(lanes, ((n_sym + lanes - 1) // lanes) * lanes)
    num_chunks = (n_sym + c_size - 1) // c_size
    return c_size, num_chunks


def _make_freqs_tensor(freqs_np: Any, device: Any) -> Any:
    torch = _get_torch()
    np = _get_numpy()
    freqs_t = torch.from_numpy(freqs_np.astype(np.uint16, copy=False).view(np.int16).copy())
    if hasattr(torch, "uint16"):
        freqs_t = freqs_t.view(torch.uint16)
    return freqs_t.to(device)


def _turbo_tans32_encode_single_c99(
    flat_np: Any,
    freqs: Any,
    state_table: Any,
    sym_offsets: Any,
    k_hi_arr: Any,
    thresh_arr: Any,
    *,
    lanes: int,
    table_log: int,
    c_size: int,
    num_chunks: int,
    c99_lib: Any,
) -> tuple[Any, Any, Any, Any, Any, int, int]:
    np = _get_numpy()
    n_sym = int(flat_np.size)
    flat_c = np.ascontiguousarray(flat_np, dtype=np.uint8)
    f_c = np.ascontiguousarray(freqs, dtype=np.int32)
    st_c = np.ascontiguousarray(state_table, dtype=np.int32)
    off_c = np.ascontiguousarray(sym_offsets, dtype=np.int32)
    khi_c = np.ascontiguousarray(k_hi_arr, dtype=np.int32)
    thr_c = np.ascontiguousarray(thresh_arr, dtype=np.int32)

    init_states = np.zeros((num_chunks, lanes), dtype=np.int32)
    lane_bit_offs = np.zeros((num_chunks, lanes), dtype=np.int64)
    lane_sym_counts = np.zeros((num_chunks, lanes), dtype=np.int32)
    chunk_out_offs = np.zeros((num_chunks,), dtype=np.int64)

    max_out_words = (n_sym * int(table_log) + 31) // 32 + 6
    out_bs = np.empty((max_out_words,), dtype=np.uint32)
    out_num_words = ctypes.c_int64(0)
    out_total_bits = ctypes.c_int64(0)
    out_max_steps = ctypes.c_int32(0)

    rc = int(
        c99_lib.turbo_tans32_encode_single_c(
            flat_c.ctypes.data,
            ctypes.c_int64(n_sym),
            ctypes.c_int32(int(table_log)),
            ctypes.c_int32(int(lanes)),
            ctypes.c_int32(int(c_size)),
            ctypes.c_int32(int(num_chunks)),
            f_c.ctypes.data,
            st_c.ctypes.data,
            off_c.ctypes.data,
            khi_c.ctypes.data,
            thr_c.ctypes.data,
            init_states.ctypes.data,
            lane_bit_offs.ctypes.data,
            lane_sym_counts.ctypes.data,
            chunk_out_offs.ctypes.data,
            out_bs.ctypes.data,
            ctypes.c_int64(max_out_words),
            ctypes.byref(out_num_words),
            ctypes.byref(out_total_bits),
            ctypes.byref(out_max_steps),
        )
    )
    if rc != 0:
        raise RuntimeError(f"turbo_tans32_encode_single_c failed with rc={rc}")

    n_words = int(out_num_words.value)
    bs_i32 = np.ascontiguousarray(out_bs[:n_words]).view(np.int32)
    return (
        bs_i32,
        init_states,
        lane_bit_offs,
        lane_sym_counts,
        chunk_out_offs,
        int(out_total_bits.value),
        int(out_max_steps.value),
    )


def _pack_emitted_bits_np(emit_nb_2d: Any, emit_bits_2d: Any) -> tuple[Any, Any, int]:
    """Exact bit-exact vectorized bit-packer for `(k_lanes, max_steps)` emitted streams."""
    np = _get_numpy()
    lane_bits = emit_nb_2d.sum(axis=1, dtype=np.int64)
    total_bits = int(lane_bits.sum())
    lane_bit_offs = np.cumsum(lane_bits, dtype=np.int64) - lane_bits
    if total_bits == 0:
        return np.zeros((2,), dtype=np.uint32).view(np.int32), lane_bit_offs, 0

    num_words = (total_bits + 31) // 32
    nb_flat = emit_nb_2d.reshape(-1)
    nz = nb_flat > 0
    nb_nz = nb_flat[nz].astype(np.int64)
    bits_nz = emit_bits_2d.reshape(-1)[nz].astype(np.uint64)
    g_bit = np.cumsum(nb_nz, dtype=np.int64) - nb_nz
    w_idx = g_bit >> 5
    b_off = (g_bit & 31).astype(np.uint64)
    shifted = bits_nz << b_off
    lo32 = (shifted & np.uint64(0xFFFFFFFF)).astype(np.float64)
    hi32 = (shifted >> np.uint64(32)).astype(np.float64)
    w_lo = np.bincount(w_idx, weights=lo32, minlength=num_words + 2).astype(np.uint64)
    hi_mask = hi32 > 0.0
    if bool(hi_mask.any()):
        w_hi = np.bincount(w_idx[hi_mask] + 1, weights=hi32[hi_mask], minlength=num_words + 2).astype(np.uint64)
        out_words = (w_lo | w_hi).astype(np.uint32)
    else:
        out_words = w_lo.astype(np.uint32)
    return out_words.view(np.int32), lane_bit_offs, total_bits


def _fill_chunk_lane_syms_np(flat_np: Any, lanes: int, c_size: int, num_chunks: int, max_steps: int) -> Any:
    """Reshape 1D symbol array into `(max_steps, num_chunks * lanes)` unit-stride lane matrix."""
    np = _get_numpy()
    n_sym = int(flat_np.size)
    kb = num_chunks * lanes
    syms_t = np.zeros((max_steps, kb), dtype=np.uint8)
    if num_chunks > 1:
        full_n = (num_chunks - 1) * c_size
        full_steps_c = c_size // lanes
        syms_t[:full_steps_c, : (num_chunks - 1) * lanes] = (
            flat_np[:full_n]
            .reshape(num_chunks - 1, full_steps_c, lanes)
            .transpose(1, 0, 2)
            .reshape(full_steps_c, -1)
        )
    last_start = (num_chunks - 1) * c_size
    last_arr = flat_np[last_start:n_sym]
    last_len = int(last_arr.size)
    last_steps = (last_len + lanes - 1) // lanes
    if last_steps > 0:
        if last_len == last_steps * lanes:
            syms_t[:last_steps, (num_chunks - 1) * lanes :] = last_arr.reshape(last_steps, lanes)
        else:
            pad_last = np.zeros((last_steps * lanes,), dtype=np.uint8)
            pad_last[:last_len] = last_arr
            syms_t[:last_steps, (num_chunks - 1) * lanes :] = pad_last.reshape(last_steps, lanes)
    return syms_t


def _turbo_tans32_encode_batch_numpy(
    flat_list: list[Any],
    orig_shapes: list[tuple[int, ...]],
    devices: list[Any],
    *,
    lanes: int,
    table_log: int,
    chunk_symbols: int,
) -> list[Any]:
    """Lockstep in-place SIMD pure-NumPy 32-way tANS encoder across `B` streams simultaneously."""
    torch = _get_torch()
    np = _get_numpy()
    from .tans_lattice_codec import (  # noqa: PLC0415
        PackedTANSStream,
        _entropy_from_counts,
        build_tans_tables,
        normalize_symbol_frequencies,
    )

    n_batch = len(flat_list)
    table_size = 1 << int(table_log)

    st_tables: list[Any] = []
    k_hi_list: list[Any] = []
    thr_list: list[Any] = []
    base_list: list[Any] = []
    meta: list[tuple[int, int, int, int, float, Any, Any, Any, Any]] = []
    counts_all: list[Any] = []
    global_max_steps = 0

    for b, flat_np in enumerate(flat_list):
        n_sym = int(flat_np.size)
        counts = np.bincount(flat_np, minlength=256)
        entropy = _entropy_from_counts(counts, n_sym)
        freqs = normalize_symbol_frequencies(counts, table_log=table_log)
        dec_u32, st_tbl, sym_offs, k_hi_arr, thr_arr = build_tans_tables(freqs, table_log=table_log)
        c_size, num_chunks = _resolve_tans_chunk_size(n_sym, lanes, chunk_symbols)
        max_steps = (min(n_sym, c_size) + lanes - 1) // lanes
        if max_steps > global_max_steps:
            global_max_steps = max_steps

        chunk_out_offs = np.arange(num_chunks, dtype=np.int64) * c_size
        c_lens = np.minimum(c_size, n_sym - chunk_out_offs)
        lane_ar = np.arange(lanes, dtype=np.int64)[None, :]
        lane_sym_counts = np.maximum(0, (c_lens[:, None] - lane_ar + lanes - 1) // lanes).astype(np.int32)

        st_tables.append((st_tbl + table_size).astype(np.int16))
        k_hi_list.append(k_hi_arr.astype(np.int16))
        thr_list.append(thr_arr.astype(np.int16))
        base_list.append((b * table_size + sym_offs - freqs).astype(np.int32))
        meta.append((n_sym, c_size, num_chunks, max_steps, entropy, freqs, dec_u32, chunk_out_offs, lane_sym_counts))
        counts_all.append(lane_sym_counts.reshape(-1))

    counts_1d = np.concatenate(counts_all)
    k_total = int(counts_1d.size)
    st_plus_l_all = np.concatenate(st_tables)

    k_hi_all = np.zeros((global_max_steps, k_total), dtype=np.int16)
    thr_all = np.zeros((global_max_steps, k_total), dtype=np.int16)
    base_all = np.zeros((global_max_steps, k_total), dtype=np.int32)

    col_off = 0
    for b, flat_np in enumerate(flat_list):
        n_sym, c_size, num_chunks, max_steps, _, _, _, _, _ = meta[b]
        kb = num_chunks * lanes
        syms_b = _fill_chunk_lane_syms_np(flat_np, lanes, c_size, num_chunks, max_steps)
        k_hi_all[:max_steps, col_off : col_off + kb] = k_hi_list[b][syms_b]
        thr_all[:max_steps, col_off : col_off + kb] = thr_list[b][syms_b]
        base_all[:max_steps, col_off : col_off + kb] = base_list[b][syms_b]
        col_off += kb

    bit_masks = ((1 << np.arange(14, dtype=np.int32)) - 1).astype(np.int16)
    state = np.full((k_total,), table_size, dtype=np.int16)
    emit_bits_t = np.zeros((global_max_steps, k_total), dtype=np.uint16)
    emit_nb_t = np.zeros((global_max_steps, k_total), dtype=np.uint8)

    full_steps = int(counts_1d.min())
    for step in range(global_max_steps - 1, full_steps - 1, -1):
        idx = np.flatnonzero(step < counts_1d)
        if idx.size == 0:
            continue
        st = state[idx]
        nb = k_hi_all[step, idx] - (st < thr_all[step, idx])
        emit_bits_t[step, idx] = st & bit_masks[nb]
        emit_nb_t[step, idx] = nb
        state[idx] = st_plus_l_all[base_all[step, idx] + (st >> nb)]

    # Pre-allocated in-place scratch buffers eliminate per-step NumPy heap allocations!
    if full_steps > 0:
        lt_buf = np.empty((k_total,), dtype=np.bool_)
        nb_buf = np.empty((k_total,), dtype=np.int16)
        shr_buf = np.empty((k_total,), dtype=np.int16)
        idx_buf = np.empty((k_total,), dtype=np.int32)
        msk_buf = np.empty((k_total,), dtype=np.int16)
        bits_buf = np.empty((k_total,), dtype=np.int16)
        for step in range(full_steps - 1, -1, -1):
            np.less(state, thr_all[step], out=lt_buf)
            np.subtract(k_hi_all[step], lt_buf, out=nb_buf)
            emit_nb_t[step] = nb_buf
            np.take(bit_masks, nb_buf, out=msk_buf)
            np.bitwise_and(state, msk_buf, out=bits_buf)
            emit_bits_t[step] = bits_buf
            np.right_shift(state, nb_buf, out=shr_buf)
            np.add(base_all[step], shr_buf, out=idx_buf)
            np.take(st_plus_l_all, idx_buf, out=state)

    streams: list[Any] = []
    col_off = 0
    for b in range(n_batch):
        n_sym, _, num_chunks, max_steps, entropy, freqs, dec_u32, chunk_out_offs, lane_sym_counts = meta[b]
        kb = num_chunks * lanes
        st_b = state[col_off : col_off + kb]
        cnt_b = counts_1d[col_off : col_off + kb]
        en_b = np.ascontiguousarray(emit_nb_t[:max_steps, col_off : col_off + kb].T)
        eb_b = np.ascontiguousarray(emit_bits_t[:max_steps, col_off : col_off + kb].T)
        col_off += kb

        init_states = (
            np.where(cnt_b > 0, st_b.astype(np.int32) - table_size, 0)
            .astype(np.int32)
            .reshape(num_chunks, lanes)
        )
        bs_i32, lane_bit_offs_1d, total_bits = _pack_emitted_bits_np(en_b, eb_b)
        lane_bit_offs = lane_bit_offs_1d.reshape(num_chunks, lanes)

        dev = devices[b]
        streams.append(
            PackedTANSStream(
                orig_shape=orig_shapes[b],
                num_symbols=n_sym,
                table_log=int(table_log),
                num_lanes=lanes,
                num_chunks=num_chunks,
                max_steps_per_chunk=max_steps,
                freqs_u16=_make_freqs_tensor(freqs, dev),
                decode_table_i32=torch.from_numpy(dec_u32.view(np.int32).copy()).to(dev),
                bitstream_i32=torch.from_numpy(bs_i32.copy()).to(dev),
                init_states_i32=torch.from_numpy(init_states.copy()).to(dev),
                lane_bit_offs_i64=torch.from_numpy(lane_bit_offs.copy()).to(dev),
                lane_sym_counts_i32=torch.from_numpy(lane_sym_counts.copy()).to(dev),
                chunk_out_offs_i64=torch.from_numpy(chunk_out_offs.copy()).to(dev),
                payload_bits=int(total_bits),
                shannon_entropy_bits_per_sym=round(entropy, 6),
            )
        )
    return streams


def _turbo_tans32_encode_batch_triton(
    codes_list: list[Any],
    *,
    lanes: int,
    table_log: int,
    chunk_symbols: int,
) -> list[Any]:
    """2-launch batched GPU Triton 32-way tANS encoder across `B` CUDA uint8 streams."""
    torch = _get_torch()
    np = _get_numpy()
    from .tans_lattice_codec import (  # noqa: PLC0415
        PackedTANSStream,
        _entropy_from_counts,
        build_tans_tables,
        normalize_symbol_frequencies,
    )

    triton_ok, _, pass1_k, pack_k = _get_triton_kernels()
    if not triton_ok or pass1_k is None or pack_k is None:
        raise RuntimeError("Triton batched tANS32 GPU kernels are unavailable")

    dev = codes_list[0].device
    n_batch = len(codes_list)
    table_size = 1 << int(table_log)

    flat_tensors = [c.detach().contiguous().reshape(-1) for c in codes_list]
    # Single batched GPU->CPU histogram transfer (256 * B ints) instead of B separate stalls!
    counts_gpu = torch.stack(
        [torch.bincount(ft.to(torch.int32), minlength=256) for ft in flat_tensors],
        dim=0,
    )
    counts_cpu = counts_gpu.to("cpu").numpy()

    st_list: list[Any] = []
    base_list: list[Any] = []
    khi_list: list[Any] = []
    thr_list: list[Any] = []
    dec_list: list[Any] = []
    freqs_list: list[Any] = []
    ent_list: list[float] = []

    chunk_to_stream: list[int] = []
    chunk_global_offs: list[int] = []
    chunk_local_offs_per_stream: list[Any] = []
    lane_sym_counts_parts: list[Any] = []
    stream_chunk_ranges: list[tuple[int, int, int, int]] = []  # (c0, c1, n_sym, max_steps)

    global_sym_off = 0
    global_max_steps = 0
    chunk_cursor = 0
    for b, ft in enumerate(flat_tensors):
        n_sym = int(ft.numel())
        c_np = counts_cpu[b]
        ent = _entropy_from_counts(c_np, n_sym)
        freqs = normalize_symbol_frequencies(c_np, table_log=table_log)
        dec_u32, st_tbl, sym_offs, k_hi_arr, thr_arr = build_tans_tables(freqs, table_log=table_log)
        st_list.append(st_tbl.astype(np.int32))
        base_list.append((sym_offs - freqs).astype(np.int32))
        khi_list.append(k_hi_arr.astype(np.int32))
        thr_list.append(thr_arr.astype(np.int32))
        dec_list.append(dec_u32)
        freqs_list.append(freqs)
        ent_list.append(ent)

        c_size, num_chunks = _resolve_tans_chunk_size(n_sym, lanes, chunk_symbols)
        max_steps = (min(n_sym, c_size) + lanes - 1) // lanes
        global_max_steps = max(global_max_steps, max_steps)

        local_offs = np.arange(num_chunks, dtype=np.int64) * c_size
        c_lens = np.minimum(c_size, n_sym - local_offs)
        lane_ar = np.arange(lanes, dtype=np.int64)[None, :]
        l_cnts = np.maximum(0, (c_lens[:, None] - lane_ar + lanes - 1) // lanes).astype(np.int32)

        chunk_to_stream.extend([b] * num_chunks)
        chunk_global_offs.extend((local_offs + global_sym_off).tolist())
        chunk_local_offs_per_stream.append(local_offs)
        lane_sym_counts_parts.append(l_cnts)
        stream_chunk_ranges.append((chunk_cursor, chunk_cursor + num_chunks, n_sym, max_steps))
        chunk_cursor += num_chunks
        global_sym_off += n_sym

    total_chunks = chunk_cursor
    flat_cat = torch.cat(flat_tensors, dim=0).contiguous()
    st_cat_t = torch.from_numpy(np.concatenate(st_list).copy()).to(dev)
    base_cat_t = torch.from_numpy(np.concatenate(base_list).copy()).to(dev)
    khi_cat_t = torch.from_numpy(np.concatenate(khi_list).copy()).to(dev)
    thr_cat_t = torch.from_numpy(np.concatenate(thr_list).copy()).to(dev)
    c2s_t = torch.tensor(chunk_to_stream, dtype=torch.int32, device=dev)
    c_goffs_t = torch.tensor(chunk_global_offs, dtype=torch.int64, device=dev)
    lane_cnts_t = torch.from_numpy(np.concatenate(lane_sym_counts_parts, axis=0).copy()).to(dev)

    emit_packed = torch.empty((total_chunks * lanes, global_max_steps), dtype=torch.int32, device=dev)
    init_states = torch.empty((total_chunks, lanes), dtype=torch.int32, device=dev)
    lane_bit_counts = torch.empty((total_chunks, lanes), dtype=torch.int64, device=dev)

    pass1_k[(total_chunks,)](
        flat_cat,
        st_cat_t,
        base_cat_t,
        khi_cat_t,
        thr_cat_t,
        c2s_t,
        c_goffs_t,
        lane_cnts_t,
        emit_packed,
        init_states,
        lane_bit_counts,
        int(global_max_steps),
        int(table_size),
        NUM_LANES=lanes,
    )

    # Compute per-stream exclusive bit offsets on GPU, transfer ONLY B scalars to CPU once!
    lane_bit_offs = torch.empty_like(lane_bit_counts)
    total_bits_gpu_list: list[Any] = []
    for c0, c1, _, _ in stream_chunk_ranges:
        cnt_flat = lane_bit_counts[c0:c1].reshape(-1)
        cum = torch.cumsum(cnt_flat, dim=0)
        lane_bit_offs[c0:c1] = (cum - cnt_flat).reshape(c1 - c0, lanes)
        total_bits_gpu_list.append(cum[-1])
    total_bits_cpu = torch.stack(total_bits_gpu_list, dim=0).to("cpu").tolist()

    stream_word_offs: list[int] = []
    stream_word_lens: list[int] = []
    w_cursor = 0
    for tb in total_bits_cpu:
        nw = (int(tb) + 31) // 32 + 2
        stream_word_offs.append(w_cursor)
        stream_word_lens.append(nw)
        w_cursor += nw

    bs_cat = torch.zeros((w_cursor,), dtype=torch.int32, device=dev)
    if sum(int(tb) for tb in total_bits_cpu) > 0:
        s_wo_t = torch.tensor(stream_word_offs, dtype=torch.int64, device=dev)
        pack_k[(total_chunks,)](
            emit_packed,
            lane_cnts_t,
            lane_bit_counts,
            lane_bit_offs,
            c2s_t,
            s_wo_t,
            bs_cat,
            int(global_max_steps),
            NUM_LANES=lanes,
        )

    streams: list[Any] = []
    for b, (c0, c1, n_sym, max_steps) in enumerate(stream_chunk_ranges):
        w0 = stream_word_offs[b]
        w1 = w0 + stream_word_lens[b]
        streams.append(
            PackedTANSStream(
                orig_shape=tuple(int(d) for d in codes_list[b].shape),
                num_symbols=n_sym,
                table_log=int(table_log),
                num_lanes=lanes,
                num_chunks=c1 - c0,
                max_steps_per_chunk=max_steps,
                freqs_u16=_make_freqs_tensor(freqs_list[b], dev),
                decode_table_i32=torch.from_numpy(dec_list[b].view(np.int32).copy()).to(dev),
                bitstream_i32=bs_cat[w0:w1].clone().contiguous(),
                init_states_i32=init_states[c0:c1].clone().contiguous(),
                lane_bit_offs_i64=lane_bit_offs[c0:c1].clone().contiguous(),
                lane_sym_counts_i32=lane_cnts_t[c0:c1].clone().contiguous(),
                chunk_out_offs_i64=torch.from_numpy(chunk_local_offs_per_stream[b].copy()).to(dev),
                payload_bits=int(total_bits_cpu[b]),
                shannon_entropy_bits_per_sym=round(ent_list[b], 6),
            )
        )
    return streams


def turbo_tans32_encode(
    codes_u8: Any,
    *,
    num_lanes: int = 32,
    table_log: int = 10,
    chunk_symbols: int = 0,
    backend: str = "auto",
) -> Any:
    """Bit-exact fast 32-way tANS encoder compatible with `tans_decode_e8_codes` (`PackedTANSStream`).

    Backends:
      - `"auto"` (default): selects `"triton"` on CUDA when Triton is available, else native
        compiled `"c99"` when a C compiler exists, else `"numpy_turbo"` in-place SIMD.
      - `"triton"`: CUDA batched/single Triton GPU encoder.
      - `"c99"`: native `-O3` C99 `ctypes` shared library (raises `RuntimeError` if unavailable).
      - `"numpy_turbo"`: pure-NumPy in-place vectorized SIMD encoder (zero C compiler needed).
      - `"python_ref"`: canonical pure-Python reference encoder in `tans_lattice_codec`.
    """
    torch = _get_torch()
    if backend not in SUPPORTED_TANS_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {SUPPORTED_TANS_BACKENDS}")
    if not isinstance(codes_u8, torch.Tensor) or codes_u8.dtype != torch.uint8:
        raise ValueError(f"turbo_tans32_encode expects a torch.uint8 tensor, got {type(codes_u8).__name__}")
    lanes = int(num_lanes)
    if lanes < 1 or (lanes & (lanes - 1)) != 0:
        raise ValueError(f"num_lanes must be a power of 2 (e.g. 32), got {lanes}")
    if not (8 <= int(table_log) <= 12):
        raise ValueError(f"table_log must be in [8, 12], got {table_log}")
    if int(codes_u8.numel()) == 0:
        raise ValueError("Cannot tANS-encode an empty code tensor")

    if backend == "python_ref":
        from .tans_lattice_codec import tans_encode_e8_codes  # noqa: PLC0415

        return tans_encode_e8_codes(
            codes_u8, num_lanes=lanes, table_log=int(table_log), chunk_symbols=int(chunk_symbols), backend="python_ref"
        )

    return turbo_tans32_encode_batch(
        [codes_u8],
        num_lanes=lanes,
        table_log=int(table_log),
        chunk_symbols=int(chunk_symbols),
        backend=backend,
    )[0]


def turbo_tans32_encode_batch(
    codes_list: Sequence[Any],
    *,
    num_lanes: int = 32,
    table_log: int = 10,
    chunk_symbols: int = 0,
    backend: str = "auto",
) -> list[Any]:
    """Batch-encode `B` `uint8` E8 code tensors into `list[PackedTANSStream]` (100% bit-exact!)."""
    torch = _get_torch()
    np = _get_numpy()
    if backend not in SUPPORTED_TANS_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {SUPPORTED_TANS_BACKENDS}")
    lanes = int(num_lanes)
    if lanes < 1 or (lanes & (lanes - 1)) != 0:
        raise ValueError(f"num_lanes must be a power of 2 (e.g. 32), got {lanes}")
    if not (8 <= int(table_log) <= 12):
        raise ValueError(f"table_log must be in [8, 12], got {table_log}")

    items = list(codes_list)
    if len(items) == 0:
        return []
    for idx_i, c_i in enumerate(items):
        if not isinstance(c_i, torch.Tensor) or c_i.dtype != torch.uint8:
            raise ValueError(f"codes_list[{idx_i}] must be a torch.uint8 tensor")
        if int(c_i.numel()) == 0:
            raise ValueError(f"codes_list[{idx_i}] is empty")

    if backend == "python_ref":
        from .tans_lattice_codec import tans_encode_e8_codes  # noqa: PLC0415

        return [
            tans_encode_e8_codes(
                c_i, num_lanes=lanes, table_log=int(table_log), chunk_symbols=int(chunk_symbols), backend="python_ref"
            )
            for c_i in items
        ]

    all_cuda = all(c_i.is_cuda for c_i in items) and len({c_i.device for c_i in items}) == 1
    triton_ok, _, _, _ = _get_triton_kernels()
    if backend == "triton":
        if not (all_cuda and triton_ok):
            raise RuntimeError(f"backend='triton' requested but unavailable (triton={triton_ok}, all_cuda={all_cuda})")
        return _turbo_tans32_encode_batch_triton(
            items, lanes=lanes, table_log=int(table_log), chunk_symbols=int(chunk_symbols)
        )
    if backend == "auto" and all_cuda and triton_ok:
        return _turbo_tans32_encode_batch_triton(
            items, lanes=lanes, table_log=int(table_log), chunk_symbols=int(chunk_symbols)
        )

    c99_lib = _load_native_c99_lib() if backend in ("auto", "c99") else None
    if backend == "c99" and c99_lib is None:
        raise RuntimeError(f"backend='c99' requested but native C99 library unavailable ({_C99_INFO.get('error')})")

    flat_list = [c_i.detach().to("cpu").contiguous().numpy().reshape(-1) for c_i in items]
    orig_shapes = [tuple(int(d) for d in c_i.shape) for c_i in items]
    devices = [c_i.device for c_i in items]

    if c99_lib is not None:
        from .tans_lattice_codec import (  # noqa: PLC0415
            PackedTANSStream,
            _entropy_from_counts,
            build_tans_tables,
            normalize_symbol_frequencies,
        )

        streams: list[Any] = []
        for b, flat_np in enumerate(flat_list):
            n_sym = int(flat_np.size)
            counts = np.bincount(flat_np, minlength=256)
            entropy = _entropy_from_counts(counts, n_sym)
            freqs = normalize_symbol_frequencies(counts, table_log=table_log)
            dec_u32, st_tbl, sym_offs, k_hi_arr, thr_arr = build_tans_tables(freqs, table_log=table_log)
            c_size, num_chunks = _resolve_tans_chunk_size(n_sym, lanes, chunk_symbols)
            bs_i32, init_st, lane_bo, lane_cnt, chunk_oo, total_bits, max_steps = _turbo_tans32_encode_single_c99(
                flat_np,
                freqs,
                st_tbl,
                sym_offs,
                k_hi_arr,
                thr_arr,
                lanes=lanes,
                table_log=int(table_log),
                c_size=c_size,
                num_chunks=num_chunks,
                c99_lib=c99_lib,
            )
            dev = devices[b]
            streams.append(
                PackedTANSStream(
                    orig_shape=orig_shapes[b],
                    num_symbols=n_sym,
                    table_log=int(table_log),
                    num_lanes=lanes,
                    num_chunks=num_chunks,
                    max_steps_per_chunk=max_steps,
                    freqs_u16=_make_freqs_tensor(freqs, dev),
                    decode_table_i32=torch.from_numpy(dec_u32.view(np.int32).copy()).to(dev),
                    bitstream_i32=torch.from_numpy(bs_i32.copy()).to(dev),
                    init_states_i32=torch.from_numpy(init_st.copy()).to(dev),
                    lane_bit_offs_i64=torch.from_numpy(lane_bo.copy()).to(dev),
                    lane_sym_counts_i32=torch.from_numpy(lane_cnt.copy()).to(dev),
                    chunk_out_offs_i64=torch.from_numpy(chunk_oo.copy()).to(dev),
                    payload_bits=int(total_bits),
                    shannon_entropy_bits_per_sym=round(entropy, 6),
                )
            )
        return streams

    return _turbo_tans32_encode_batch_numpy(
        flat_list,
        orig_shapes,
        devices,
        lanes=lanes,
        table_log=int(table_log),
        chunk_symbols=int(chunk_symbols),
    )


def compress_e8_weights_batch_with_turbo_tans(
    pkgs: Sequence[Any],
    *,
    num_lanes: int = 32,
    table_log: int = 10,
    chunk_symbols: int = 0,
    backend: str = "auto",
) -> list[Any]:
    """Batch-wrap `list[PackedE8Weight]` (`uint8` codes) into `list[PackedTANSE8Weight]`."""
    torch = _get_torch()
    from .tans_lattice_codec import PackedTANSE8Weight  # noqa: PLC0415

    pkg_list = list(pkgs)
    if not pkg_list:
        return []
    for idx_p, pkg in enumerate(pkg_list):
        if pkg.packed_codes.dtype != torch.uint8:
            raise ValueError(
                f"pkgs[{idx_p}] requires uint8 packed_codes (e8_1bit/e8_1p6bit), got {pkg.packed_codes.dtype}"
            )

    streams = turbo_tans32_encode_batch(
        [p.packed_codes for p in pkg_list],
        num_lanes=num_lanes,
        table_log=table_log,
        chunk_symbols=chunk_symbols,
        backend=backend,
    )
    out: list[Any] = []
    for pkg, stream in zip(pkg_list, streams):
        empty_codes = torch.empty((0,), dtype=torch.uint8, device=pkg.packed_codes.device)
        dual_tans = None
        if pkg.dual_pkg is not None and pkg.dual_pkg.packed_codes.dtype == torch.uint8:
            dual_tans = compress_e8_weights_batch_with_turbo_tans(
                [pkg.dual_pkg],
                num_lanes=num_lanes,
                table_log=table_log,
                chunk_symbols=chunk_symbols,
                backend=backend,
            )[0]
            tpl = replace(pkg, packed_codes=empty_codes, dual_pkg=None)
        else:
            tpl = replace(pkg, packed_codes=empty_codes)
        out.append(PackedTANSE8Weight(e8_template=tpl, tans_stream=stream, dual_tans=dual_tans))
    return out


def verify_tans32_bit_exact_roundtrip(
    codes_u8: Any,
    stream: Any,
    *,
    decode_backend: str = "auto",
) -> dict[str, Any]:
    """Verify bit-exact `tans_decode_e8_codes(stream) == codes_u8` (0 bit errors)."""
    torch = _get_torch()
    from .tans_lattice_codec import rebuild_decode_table_from_freqs, tans_decode_e8_codes  # noqa: PLC0415

    decoded = tans_decode_e8_codes(stream, backend=decode_backend)
    rebuilt_tbl = rebuild_decode_table_from_freqs(stream.freqs_u16, table_log=stream.table_log)
    table_exact = bool(torch.equal(rebuilt_tbl.to(stream.decode_table_i32.device), stream.decode_table_i32))
    shape_exact = tuple(decoded.shape) == tuple(codes_u8.shape)
    mismatches = int((decoded.to(codes_u8.device) != codes_u8).sum().item()) if shape_exact else int(codes_u8.numel())
    return {
        "bit_exact": bool(shape_exact and mismatches == 0 and table_exact),
        "shape_exact": shape_exact,
        "decode_table_rebuilt_exact": table_exact,
        "symbol_mismatches": mismatches,
        "num_symbols": int(codes_u8.numel()),
        "payload_bits": int(stream.payload_bits),
        "payload_bits_per_symbol": stream.payload_bits_per_symbol,
        "effective_bits_per_weight_e8": stream.effective_bits_per_weight_e8,
    }


# =============================================================================
# 6. Fast Parallel Streaming Multi-Expert Driver (`turbo_compress_cold_experts_batch`)
# =============================================================================


@dataclass
class TurboColdExpertRecord:
    """One Cold MoE expert encoded via `turbo_compress_cold_experts_batch`."""

    expert_id: int
    core_bf16: Any
    residual_tans_e8: Any
    weight_cosine: float
    activation_output_cosine: float

    @property
    def per_expert_bytes(self) -> int:
        return int(self.core_bf16.numel() * 2 + self.residual_tans_e8.total_bytes)


@dataclass
class TurboColdBatchResult:
    """Complete result + throughput/quality telemetry from `turbo_compress_cold_experts_batch`."""

    shape: tuple[int, int]
    shared_rank: int
    core_mode: str
    e8_mode: str
    w_mean_nvfp4: dict[str, Any]
    w_mean_pad_cols: int
    u_shared_bf16: Any
    v_shared_bf16: Any
    experts: dict[int, TurboColdExpertRecord]
    shared_overhead_bytes: int
    total_packed_bytes: int
    bf16_bytes: int
    effective_bits_per_weight: float
    payload_bits_per_weight: float
    compression_vs_bf16_x: float
    mean_weight_cosine: float
    min_weight_cosine: float
    mean_activation_output_cosine: float
    min_activation_output_cosine: float
    used_ldlq: bool
    ldlq_guard_triggered: bool
    max_col_scale_ratio_observed: float
    block_cols: int
    batch_size: int
    snap_backend: str
    tans_backend: str
    elapsed_sec: float
    weights_per_sec: float
    m_weights_per_sec: float
    tans_symbols_per_sec: float
    tans_m_symbols_per_sec: float
    stage_timings_ms: dict[str, float]


def _cosine_flat_local(a: Any, b: Any) -> float:
    torch = _get_torch()
    af = a.detach().reshape(-1).to(torch.float32)
    bf = b.detach().reshape(-1).to(torch.float32)
    denom = float((af.norm() * bf.norm()).item())
    if denom <= 1e-12:
        return 1.0 if float((af - bf).norm().item()) <= 1e-12 else 0.0
    return float(torch.dot(af, bf).item() / denom)


def _measure_col_scales_ratio_local(col_scales: Any) -> float:
    torch = _get_torch()
    if col_scales is None or int(col_scales.numel()) == 0:
        return 1.0
    cs = col_scales.detach().to(torch.float32).abs().clamp_min(1e-6)
    return float((cs.max() / cs.min()).item())


def _offload_obj_to_cpu(obj: Any) -> Any:
    torch = _get_torch()
    import dataclasses as _dc  # noqa: PLC0415

    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu") if obj.device.type != "cpu" else obj
    if isinstance(obj, dict):
        return {k: _offload_obj_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_offload_obj_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_offload_obj_to_cpu(v) for v in obj)
    if _dc.is_dataclass(obj) and not isinstance(obj, type):
        updates = {}
        for f in _dc.fields(obj):
            if not f.init:
                continue
            ov = getattr(obj, f.name)
            nv = _offload_obj_to_cpu(ov)
            if nv is not ov:
                updates[f.name] = nv
        return _dc.replace(obj, **updates) if updates else obj
    return obj


def _resolve_expert_accessor(
    expert_ids: Sequence[int] | None,
    weights_or_getter: Any,
) -> tuple[list[int], Callable[[int], Any]]:
    torch = _get_torch()
    if callable(weights_or_getter):
        if expert_ids is None:
            raise ValueError("expert_ids is required when passing a get_expert_weight callable")
        ids = [int(e) for e in expert_ids]
        return ids, weights_or_getter
    if isinstance(weights_or_getter, dict):
        ids = [int(e) for e in (expert_ids if expert_ids is not None else sorted(weights_or_getter.keys()))]
        return ids, lambda eid: weights_or_getter[eid]
    if isinstance(weights_or_getter, torch.Tensor) and weights_or_getter.ndim == 3:
        n_e = int(weights_or_getter.shape[0])
        ids = [int(e) for e in (expert_ids if expert_ids is not None else range(n_e))]
        id_to_pos = {eid: idx for idx, eid in enumerate(ids)}
        return ids, lambda eid: weights_or_getter[id_to_pos[eid]]
    seq = list(weights_or_getter)
    ids = [int(e) for e in (expert_ids if expert_ids is not None else range(len(seq)))]
    id_to_pos = {eid: idx for idx, eid in enumerate(ids)}
    return ids, lambda eid: seq[id_to_pos[eid]]


def turbo_compress_cold_experts_batch(
    weights_or_getter: Any,
    *,
    expert_ids: Sequence[int] | None = None,
    e8_mode: str = "e8_1p6bit",
    shared_rank: int = 16,
    core_mode: str = "diagonal",
    batch_size: int = DEFAULT_EXPERT_BATCH_SIZE,
    block_cols: int = DEFAULT_BLOCK_COLS,
    activations: Any | None = None,
    eval_activations: Any | None = None,
    use_ldlq: bool | None = None,
    safe_ldlq_guard: bool = True,
    monotone_guard: bool = True,
    ldlq_damp_ratio: float = 0.01,
    n_refine_passes: int = 2,
    max_col_scale_ratio: float | None = None,
    tans_num_lanes: int = 32,
    tans_table_log: int = 10,
    tans_chunk_symbols: int = 0,
    tans_backend: str = "auto",
    transform_pass3_weight: Callable[[int, Any], Any] | None = None,
    device: str | Any | None = None,
    seed: int = 2026,
) -> TurboColdBatchResult:
    """Fast batched streaming Cold-MoE compressor (Shared Basis + Blocked LDLQ E8 + Batched 32-Way tANS).

    Produces 100% format-compatible `PackedTANSE8Weight` residuals decodable by
    `qwen_learning.tans_lattice_codec.dequantize_tans_e8_weight` and `reconstruct_turbo_cold_expert`.
    """
    t_all0 = time.perf_counter()
    torch = _get_torch()
    np = _get_numpy()
    from .adaptive_moe_efficiency import (  # noqa: PLC0415
        CrossExpertSharedBasisCompressor,
        _pad_cols_for_nvfp4,
    )
    from .blackwell_final_horizons import BlackwellNVFP4Microscaler  # noqa: PLC0415
    from .quality_boost_compression import prepare_ldlq_hessian_context  # noqa: PLC0415

    if e8_mode not in ("e8_1bit", "e8_1p6bit"):
        raise ValueError(f"turbo_compress_cold_experts_batch requires uint8 E8 mode ('e8_1bit'|'e8_1p6bit'), got {e8_mode!r}")
    if core_mode not in ("diagonal", "tucker"):
        raise ValueError(f"core_mode must be 'diagonal' or 'tucker', got {core_mode!r}")
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    ids, get_exp = _resolve_expert_accessor(expert_ids, weights_or_getter)
    if not ids:
        raise ValueError("expert_ids must be non-empty")

    first = get_exp(ids[0]).detach().to(torch.float32)
    if first.ndim != 2:
        raise ValueError(f"Expected 2D expert matrix, got shape {tuple(first.shape)}")
    m, n = int(first.shape[0]), int(first.shape[1])
    if device is None:
        dev = first.device
    elif isinstance(device, str) and device.strip().lower() == "auto":
        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        dev = torch.device(device)
    del first
    r_eff = max(1, min(int(shared_rank), m, n))

    # Bound batch_size safely by device memory (~128 MiB FP32 on CUDA, ~32 MiB on CPU)
    max_batch_elems = 33_554_432 if dev.type == "cuda" else 8_388_608
    eff_batch = max(1, min(len(ids), int(batch_size), max(1, max_batch_elems // max(1, m * n))))

    # Stage 1: Streaming Cross-Expert Mean W_mean -> NVFP4
    t0 = time.perf_counter()
    w_sum = torch.zeros((m, n), dtype=torch.float32, device=dev)
    for eid in ids:
        w_sum.add_(get_exp(eid).detach().to(device=dev, dtype=torch.float32))
    w_mean = w_sum / float(len(ids))
    del w_sum
    mean_padded, mean_pad = _pad_cols_for_nvfp4(w_mean, block_size=16)
    w_mean_pkg = BlackwellNVFP4Microscaler.pack_nvfp4(
        mean_padded, block_size=16, use_hadamard=True, seed=int(seed)
    )
    w_mean_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(w_mean_pkg)[:, :n]
    del w_mean, mean_padded
    t_mean_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Shared Basis (U_shared, V_shared)
    t0 = time.perf_counter()
    if m <= 1024 and n <= 1024:
        cov_row = torch.zeros((m, m), dtype=torch.float32, device=dev)
        cov_col = torch.zeros((n, n), dtype=torch.float32, device=dev)
        inv_n_exp = 1.0 / float(len(ids))
        for b0 in range(0, len(ids), eff_batch):
            b_ids = ids[b0 : b0 + eff_batch]
            d_batch = torch.stack(
                [get_exp(eid).detach().to(device=dev, dtype=torch.float32) for eid in b_ids], dim=0
            ) - w_mean_rec.unsqueeze(0)
            # Fused batched Gram accumulation: sum_b D_b D_b^T and sum_b D_b^T D_b
            d_row = d_batch.transpose(0, 1).reshape(m, -1)
            d_col = d_batch.reshape(-1, n)
            cov_row.addmm_(d_row, d_row.t(), beta=1.0, alpha=inv_n_exp)
            cov_col.addmm_(d_col.t(), d_col, beta=1.0, alpha=inv_n_exp)
            del d_batch, d_row, d_col
        _, eig_u = torch.linalg.eigh(0.5 * (cov_row + cov_row.t()))
        _, eig_v = torch.linalg.eigh(0.5 * (cov_col + cov_col.t()))
        u_raw = eig_u[:, -r_eff:].flip(dims=[1]).contiguous()
        v_raw = eig_v[:, -r_eff:].flip(dims=[1]).contiguous()
        del cov_row, cov_col, eig_u, eig_v
    else:
        p_dim = min(m, n, r_eff + 8)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 77)
        omega_r = torch.randn((n, p_dim), generator=gen, dtype=torch.float32).to(dev)
        omega_c = torch.randn((m, p_dim), generator=gen, dtype=torch.float32).to(dev)
        probe_w = torch.randn((len(ids), p_dim), generator=gen, dtype=torch.float32).to(dev) / math.sqrt(float(len(ids)))
        sketch_u = torch.zeros((m, p_dim), dtype=torch.float32, device=dev)
        sketch_v = torch.zeros((n, p_dim), dtype=torch.float32, device=dev)
        for idx_i, eid in enumerate(ids):
            delta = get_exp(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
            pw = probe_w[idx_i].unsqueeze(0)
            sketch_u.add_((delta @ omega_r) * pw)
            sketch_v.add_((delta.t() @ omega_c) * pw)
            del delta
        q_u, _ = torch.linalg.qr(sketch_u, mode="reduced")
        q_v, _ = torch.linalg.qr(sketch_v, mode="reduced")
        u_raw = q_u[:, :r_eff].contiguous()
        v_raw = q_v[:, :r_eff].contiguous()
        del sketch_u, sketch_v, q_u, q_v, probe_w

    if core_mode == "diagonal" and r_eff > 1:
        energy = torch.zeros((r_eff, r_eff), dtype=torch.float32, device=dev)
        for b0 in range(0, len(ids), eff_batch):
            b_ids = ids[b0 : b0 + eff_batch]
            d_batch = torch.stack(
                [get_exp(eid).detach().to(device=dev, dtype=torch.float32) for eid in b_ids], dim=0
            ) - w_mean_rec.unsqueeze(0)
            proj_b = torch.matmul(torch.matmul(u_raw.t().unsqueeze(0), d_batch), v_raw.unsqueeze(0))
            energy.add_(proj_b.pow(2).sum(dim=0))
            del d_batch, proj_b
        u_shared, v_shared = CrossExpertSharedBasisCompressor._pair_orthonormal_atoms(u_raw, v_raw, energy)
        del energy
    else:
        u_shared, v_shared = u_raw, v_raw

    u_bf16 = u_shared.to(torch.bfloat16).contiguous()
    v_bf16 = v_shared.to(torch.bfloat16).contiguous()
    u_f = u_bf16.float()
    v_f = v_bf16.float()
    t_basis_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 3: Shared Hessian / LDLQ context (computed ONCE for all Cold experts!)
    t0 = time.perf_counter()
    if activations is not None:
        xf = activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
    else:
        gen_h = torch.Generator(device="cpu").manual_seed(int(seed) + 313)
        xf = torch.randn((max(16, min(64, n)), n), generator=gen_h, dtype=torch.float32).to(dev)
    xf_eval = (
        eval_activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
        if eval_activations is not None
        else xf
    )

    group_hadamard_seed = int(seed) + 12_000
    run_ldlq = should_enable_ldlq(
        use_ldlq=use_ldlq,
        safe_ldlq_guard=safe_ldlq_guard,
        n_cal_tokens=int(xf.shape[0]),
        n_cols=n,
    )
    guard_triggered = bool((use_ldlq is None) and safe_ldlq_guard and (not run_ldlq))
    h_ctx = None
    max_cs_ratio = 1.0
    if run_ldlq:
        cs_fp16 = _compute_clamped_col_scales_local(xf, n, max_ratio=max_col_scale_ratio, device=dev)
        max_cs_ratio = max(max_cs_ratio, _measure_col_scales_ratio_local(cs_fp16))
        h_ctx = prepare_ldlq_hessian_context(
            n_cols=n,
            activations=xf,
            col_scales_fp16=cs_fp16,
            use_col_precond=(cs_fp16 is not None),
            use_hadamard=True,
            seed=group_hadamard_seed,
            damp_ratio=float(ldlq_damp_ratio),
            device=dev,
            compute_dtype=torch.float32,
        )
    t_hess_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 4 + 5: Batched FWHT + E8 / Blocked LDLQ + Batched 32-way tANS + Batched OOS Eval
    packed_map: dict[int, TurboColdExpertRecord] = {}
    w_cos_list: list[float] = []
    o_cos_list: list[float] = []
    t_ldlq_ms = 0.0
    t_tans_ms = 0.0
    t_eval_ms = 0.0
    total_tans_syms = 0
    total_tans_payload_bits = 0
    snap_backend_obs = "unknown"

    # Resolve reported tANS backend cleanly
    triton_ok, _, _, _ = _get_triton_kernels()
    if tans_backend == "auto":
        if dev.type == "cuda" and triton_ok:
            resolved_tans_backend = "triton"
        elif _load_native_c99_lib() is not None:
            resolved_tans_backend = "c99"
        else:
            resolved_tans_backend = "numpy_turbo"
    else:
        resolved_tans_backend = tans_backend

    for b0 in range(0, len(ids), eff_batch):
        b_ids = ids[b0 : b0 + eff_batch]
        w_orig_list = [get_exp(eid).detach().to(device=dev, dtype=torch.float32) for eid in b_ids]
        w_e_batch = torch.stack(w_orig_list, dim=0)
        if transform_pass3_weight is not None:
            w_tgt_batch = torch.stack(
                [
                    transform_pass3_weight(eid, w_orig_list[bi]).detach().to(device=dev, dtype=torch.float32)
                    for bi, eid in enumerate(b_ids)
                ],
                dim=0,
            )
        else:
            w_tgt_batch = w_e_batch
        del w_orig_list

        delta_batch = w_tgt_batch - w_mean_rec.unsqueeze(0)
        proj_batch = torch.matmul(torch.matmul(u_f.t().unsqueeze(0), delta_batch), v_f.unsqueeze(0))
        if core_mode == "diagonal":
            c_bf16_batch = torch.diagonal(proj_batch, dim1=-2, dim2=-1).to(torch.bfloat16).contiguous()
            shared_batch = torch.matmul(u_f.unsqueeze(0) * c_bf16_batch.float().unsqueeze(1), v_f.t().unsqueeze(0))
        else:
            c_bf16_batch = proj_batch.to(torch.bfloat16).contiguous()
            shared_batch = torch.matmul(torch.matmul(u_f.unsqueeze(0), c_bf16_batch.float()), v_f.t().unsqueeze(0))
        res_batch = delta_batch - shared_batch

        t_q0 = time.perf_counter()
        pkgs_batch, res_rec_list, _, q_rep = turbo_ldlq_e8_quantize_batch(
            res_batch,
            hessian_ctx=h_ctx,
            activations=None if run_ldlq else None,
            mode=e8_mode,
            block_cols=block_cols,
            use_hadamard=True,
            seed=group_hadamard_seed,
            use_ldlq=run_ldlq,
            safe_ldlq_guard=False,
            monotone_guard=monotone_guard,
            n_refine_passes=n_refine_passes,
            return_reconstructed=True,
        )
        t_ldlq_ms += (time.perf_counter() - t_q0) * 1000.0
        snap_backend_obs = q_rep.snap_backend
        assert res_rec_list is not None

        t_e0 = time.perf_counter()
        tans_pkgs_batch = compress_e8_weights_batch_with_turbo_tans(
            pkgs_batch,
            num_lanes=tans_num_lanes,
            table_log=tans_table_log,
            chunk_symbols=tans_chunk_symbols,
            backend=tans_backend,
        )
        t_tans_ms += (time.perf_counter() - t_e0) * 1000.0

        t_ev0 = time.perf_counter()
        for bi, eid in enumerate(b_ids):
            p_tans = tans_pkgs_batch[bi]
            total_tans_syms += int(p_tans.tans_stream.num_symbols)
            total_tans_payload_bits += int(p_tans.tans_stream.payload_bits)
            max_cs_ratio = max(max_cs_ratio, _measure_col_scales_ratio_local(p_tans.e8_template.col_scales_fp16))
            if dev.type != "cpu":
                p_tans = _offload_obj_to_cpu(p_tans)

            w_rec = w_mean_rec + shared_batch[bi] + res_rec_list[bi]
            w_cos = _cosine_flat_local(w_rec, w_e_batch[bi])
            o_cos = _cosine_flat_local(xf_eval @ w_rec.t(), xf_eval @ w_e_batch[bi].t())
            w_cos_list.append(w_cos)
            o_cos_list.append(o_cos)
            c_bf16 = c_bf16_batch[bi].clone().contiguous()
            packed_map[eid] = TurboColdExpertRecord(
                expert_id=eid,
                core_bf16=_offload_obj_to_cpu(c_bf16) if dev.type != "cpu" else c_bf16,
                residual_tans_e8=p_tans,
                weight_cosine=round(w_cos, 6),
                activation_output_cosine=round(o_cos, 6),
            )
        t_eval_ms += (time.perf_counter() - t_ev0) * 1000.0
        del w_e_batch, w_tgt_batch, delta_batch, proj_batch, c_bf16_batch, shared_batch, res_batch, pkgs_batch, res_rec_list, tans_pkgs_batch

    shared_bytes = int(
        w_mean_pkg["packed_u8"].numel()
        + w_mean_pkg["block_scales_f32"].numel()
        + (u_bf16.numel() + v_bf16.numel()) * 2
    )
    per_exp_bytes = sum(pe.per_expert_bytes for pe in packed_map.values())
    total_bytes = shared_bytes + per_exp_bytes
    bf16_bytes = len(ids) * m * n * 2
    total_weights = len(ids) * m * n

    if dev.type != "cpu":
        w_mean_pkg = _offload_obj_to_cpu(w_mean_pkg)
        u_bf16 = _offload_obj_to_cpu(u_bf16)
        v_bf16 = _offload_obj_to_cpu(v_bf16)

    elapsed_sec = max(1e-9, time.perf_counter() - t_all0)
    tans_sec = max(1e-9, t_tans_ms / 1000.0)
    return TurboColdBatchResult(
        shape=(m, n),
        shared_rank=r_eff,
        core_mode=core_mode,
        e8_mode=e8_mode,
        w_mean_nvfp4=w_mean_pkg,
        w_mean_pad_cols=mean_pad,
        u_shared_bf16=u_bf16,
        v_shared_bf16=v_bf16,
        experts=packed_map,
        shared_overhead_bytes=shared_bytes,
        total_packed_bytes=total_bytes,
        bf16_bytes=bf16_bytes,
        effective_bits_per_weight=round(8.0 * float(total_bytes) / float(max(1, total_weights)), 4),
        payload_bits_per_weight=round(float(total_tans_payload_bits) / float(max(1, total_weights)), 4),
        compression_vs_bf16_x=round(float(bf16_bytes) / max(1.0, float(total_bytes)), 3),
        mean_weight_cosine=round(float(np.mean(w_cos_list)), 6),
        min_weight_cosine=round(float(np.min(w_cos_list)), 6),
        mean_activation_output_cosine=round(float(np.mean(o_cos_list)), 6),
        min_activation_output_cosine=round(float(np.min(o_cos_list)), 6),
        used_ldlq=bool(run_ldlq),
        ldlq_guard_triggered=guard_triggered,
        max_col_scale_ratio_observed=round(float(max_cs_ratio), 6),
        block_cols=int(block_cols),
        batch_size=eff_batch,
        snap_backend=snap_backend_obs,
        tans_backend=resolved_tans_backend,
        elapsed_sec=round(elapsed_sec, 4),
        weights_per_sec=round(float(total_weights) / elapsed_sec, 1),
        m_weights_per_sec=round(float(total_weights) / elapsed_sec / 1e6, 4),
        tans_symbols_per_sec=round(float(total_tans_syms) / tans_sec, 1),
        tans_m_symbols_per_sec=round(float(total_tans_syms) / tans_sec / 1e6, 4),
        stage_timings_ms={
            "mean_ms": round(t_mean_ms, 2),
            "basis_ms": round(t_basis_ms, 2),
            "hessian_ms": round(t_hess_ms, 2),
            "ldlq_e8_ms": round(t_ldlq_ms, 2),
            "tans_ms": round(t_tans_ms, 2),
            "eval_ms": round(t_eval_ms, 2),
        },
    )


def reconstruct_turbo_cold_expert(
    result: TurboColdBatchResult,
    expert_id: int,
    *,
    tans_decode_backend: str = "auto",
) -> Any:
    """Reconstruct an expert matrix using canonical `dequantize_tans_e8_weight` & `BlackwellNVFP4Microscaler`."""
    from .blackwell_final_horizons import BlackwellNVFP4Microscaler  # noqa: PLC0415
    from .tans_lattice_codec import dequantize_tans_e8_weight  # noqa: PLC0415

    if expert_id not in result.experts:
        raise KeyError(f"expert_id {expert_id} not in TurboColdBatchResult")
    _, n = result.shape
    pe = result.experts[expert_id]
    w_mean = BlackwellNVFP4Microscaler.unpack_nvfp4(result.w_mean_nvfp4)[:, :n]
    u_f = result.u_shared_bf16.float()
    v_f = result.v_shared_bf16.float()
    if result.core_mode == "diagonal":
        shared_part = (u_f * pe.core_bf16.float().unsqueeze(0)) @ v_f.t()
    else:
        shared_part = (u_f @ pe.core_bf16.float()) @ v_f.t()
    res = dequantize_tans_e8_weight(pe.residual_tans_e8, backend=tans_decode_backend)
    return w_mean + shared_part + res


def estimate_frontier_compression_wallclock(
    *,
    measured_m_weights_per_sec: float,
    gpu_roofline_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Project full-checkpoint compression wall-clock for Qwen4-35B-A3B (40L) and Kimi-K3.1-Pro (1T, 76L)."""
    eff_mwps = max(0.01, float(measured_m_weights_per_sec) * max(1.0, float(gpu_roofline_multiplier)))
    # Cold MoE weights per layer:
    # - Qwen4-35B-A3B: 40 layers, ~208 cold experts/layer x 3 projections x (512 * 2048) = 654.3M weights/layer (~26.2B cold)
    # - Kimi-K3.1-Pro: 74 MoE layers, ~800 cold experts/layer x 3 projections x (2048 * 7168) = 35.2B weights/layer (~2.61T -> 1T class uses ~950B cold)
    qwen35b_cold_m = 40.0 * 208.0 * 3.0 * (512.0 * 2048.0) / 1e6
    kimi1t_cold_m = 950_000.0  # ~950B cold MoE weights for a 1-Trillion MoE
    qwen_sec = qwen35b_cold_m / eff_mwps
    kimi_sec = kimi1t_cold_m / eff_mwps
    return {
        "effective_m_weights_per_sec": round(eff_mwps, 3),
        "qwen4_35b_a3b_cold_sec_per_layer": round((qwen35b_cold_m / 40.0) / eff_mwps, 2),
        "qwen4_35b_a3b_cold_total_min": round(qwen_sec / 60.0, 2),
        "kimi_1t_cold_total_hours": round(kimi_sec / 3600.0, 2),
    }


# =============================================================================
# 7. Unified Drop-In Facade (`BlackwellTurboE8Codec`)
# =============================================================================


class BlackwellTurboE8Codec:
    """Unified drop-in turbo E8 + Blocked Block-8 LDLQ + 32-Way tANS encoder facade."""

    def __init__(
        self,
        *,
        block_cols: int = DEFAULT_BLOCK_COLS,
        batch_size: int = DEFAULT_EXPERT_BATCH_SIZE,
        tans_backend: str = "auto",
        tans_num_lanes: int = 32,
        tans_table_log: int = 10,
        tans_chunk_symbols: int = 0,
        safe_ldlq_guard: bool = True,
        monotone_guard: bool = True,
        use_c99: bool = True,
    ) -> None:
        if int(block_cols) < 8 or (int(block_cols) % 8) != 0:
            raise ValueError(f"block_cols must be a positive multiple of 8, got {block_cols}")
        if tans_backend not in SUPPORTED_TANS_BACKENDS:
            raise ValueError(f"Unsupported tans_backend {tans_backend!r}")
        self.block_cols = int(block_cols)
        self.batch_size = max(1, int(batch_size))
        self.tans_backend = str(tans_backend)
        self.tans_num_lanes = int(tans_num_lanes)
        self.tans_table_log = int(tans_table_log)
        self.tans_chunk_symbols = int(tans_chunk_symbols)
        self.safe_ldlq_guard = bool(safe_ldlq_guard)
        self.monotone_guard = bool(monotone_guard)
        self.use_c99 = bool(use_c99)

    @staticmethod
    def backend_capabilities() -> dict[str, Any]:
        """Inspect available GPU Triton, native C99, and NumPy SIMD backends."""
        torch = _get_torch()
        triton_ok, _, _, _ = _get_triton_kernels()
        c99 = get_native_c99_status(probe=True)
        return {
            "version": VERSION,
            "cuda_available": bool(torch.cuda.is_available()),
            "triton_available": bool(triton_ok),
            "c99_available": bool(c99.get("available")),
            "c99_compiler": c99.get("compiler"),
            "numpy_turbo_available": True,
            "recommended_block_cols": DEFAULT_BLOCK_COLS,
            "recommended_batch_size": DEFAULT_EXPERT_BATCH_SIZE,
        }

    def ldlq_quantize_batch(
        self,
        weights: Sequence[Any] | Any,
        *,
        hessian_ctx: Any | None = None,
        activations: Any | None = None,
        hessian: Any | None = None,
        mode: str = "e8_1p6bit",
        use_hadamard: bool = True,
        so8_rot_q: Any | None = None,
        orbit_radii: tuple[float, float, float] | str | None = None,
        cubic_gamma: float = 0.0,
        damp_ratio: float = 0.01,
        n_refine_passes: int = 2,
        alpha: float | None = None,
        seed: int = 2026,
        use_ldlq: bool | None = None,
        max_col_scale_ratio: float | None = None,
        return_reconstructed: bool = False,
    ) -> tuple[list[Any], list[Any] | None, Any | None, TurboLDLQReport]:
        return turbo_ldlq_e8_quantize_batch(
            weights,
            hessian_ctx=hessian_ctx,
            activations=activations,
            hessian=hessian,
            mode=mode,
            block_cols=self.block_cols,
            use_hadamard=use_hadamard,
            so8_rot_q=so8_rot_q,
            orbit_radii=orbit_radii,
            cubic_gamma=cubic_gamma,
            damp_ratio=damp_ratio,
            n_refine_passes=n_refine_passes,
            alpha=alpha,
            seed=seed,
            use_ldlq=use_ldlq,
            safe_ldlq_guard=self.safe_ldlq_guard,
            monotone_guard=self.monotone_guard,
            max_col_scale_ratio=max_col_scale_ratio,
            use_c99=self.use_c99,
            return_reconstructed=return_reconstructed,
        )

    def tans32_encode(self, codes_u8: Any, *, chunk_symbols: int | None = None) -> Any:
        return turbo_tans32_encode(
            codes_u8,
            num_lanes=self.tans_num_lanes,
            table_log=self.tans_table_log,
            chunk_symbols=self.tans_chunk_symbols if chunk_symbols is None else int(chunk_symbols),
            backend=self.tans_backend,
        )

    def tans32_encode_batch(self, codes_list: Sequence[Any], *, chunk_symbols: int | None = None) -> list[Any]:
        return turbo_tans32_encode_batch(
            codes_list,
            num_lanes=self.tans_num_lanes,
            table_log=self.tans_table_log,
            chunk_symbols=self.tans_chunk_symbols if chunk_symbols is None else int(chunk_symbols),
            backend=self.tans_backend,
        )

    @staticmethod
    def tans32_decode(stream: Any, *, backend: str = "auto") -> Any:
        from .tans_lattice_codec import tans_decode_e8_codes  # noqa: PLC0415

        return tans_decode_e8_codes(stream, backend=backend)

    def compress_e8_weight_with_turbo_tans(self, pkg: Any) -> Any:
        return compress_e8_weights_batch_with_turbo_tans(
            [pkg],
            num_lanes=self.tans_num_lanes,
            table_log=self.tans_table_log,
            chunk_symbols=self.tans_chunk_symbols,
            backend=self.tans_backend,
        )[0]

    def compress_e8_weights_batch_with_turbo_tans(self, pkgs: Sequence[Any]) -> list[Any]:
        return compress_e8_weights_batch_with_turbo_tans(
            pkgs,
            num_lanes=self.tans_num_lanes,
            table_log=self.tans_table_log,
            chunk_symbols=self.tans_chunk_symbols,
            backend=self.tans_backend,
        )

    def compress_cold_experts_batch(
        self,
        weights_or_getter: Any,
        *,
        expert_ids: Sequence[int] | None = None,
        e8_mode: str = "e8_1p6bit",
        shared_rank: int = 16,
        core_mode: str = "diagonal",
        activations: Any | None = None,
        eval_activations: Any | None = None,
        use_ldlq: bool | None = None,
        ldlq_damp_ratio: float = 0.01,
        n_refine_passes: int = 2,
        max_col_scale_ratio: float | None = None,
        transform_pass3_weight: Callable[[int, Any], Any] | None = None,
        device: str | Any | None = None,
        seed: int = 2026,
    ) -> TurboColdBatchResult:
        return turbo_compress_cold_experts_batch(
            weights_or_getter,
            expert_ids=expert_ids,
            e8_mode=e8_mode,
            shared_rank=shared_rank,
            core_mode=core_mode,
            batch_size=self.batch_size,
            block_cols=self.block_cols,
            activations=activations,
            eval_activations=eval_activations,
            use_ldlq=use_ldlq,
            safe_ldlq_guard=self.safe_ldlq_guard,
            monotone_guard=self.monotone_guard,
            ldlq_damp_ratio=ldlq_damp_ratio,
            n_refine_passes=n_refine_passes,
            max_col_scale_ratio=max_col_scale_ratio,
            tans_num_lanes=self.tans_num_lanes,
            tans_table_log=self.tans_table_log,
            tans_chunk_symbols=self.tans_chunk_symbols,
            tans_backend=self.tans_backend,
            transform_pass3_weight=transform_pass3_weight,
            device=device,
            seed=seed,
        )

    @staticmethod
    def reconstruct_cold_expert(result: TurboColdBatchResult, expert_id: int, *, backend: str = "auto") -> Any:
        return reconstruct_turbo_cold_expert(result, expert_id, tans_decode_backend=backend)
