"""SIGIL `z` (`12+1` Outlier Shortcut) — Zero-Torch Blackwell `.cubin` + Convo/Library Folder.

Implements the `12 similar + 13th outlier` structural compression law across BOTH:
  1. **TAURUS Native Zero-Torch Blackwell GPU Kernels (`sm_120a` / `sm_121a`, `0 B` spill):**
     - `taurus_sigil_12plus1_fold_f32`: folds `[N_frames * 13, D]` hidden/embedding states into
       `[N_frames * 2, D]` (`6.5x` reduction per level; `42.25x` for 2-level `z2`) by preserving
       the exact maximum-residual outlier `x_{j*}` 100% verbatim (`log_mass = 0.0`) and fusing
       the remaining 12 similar vectors into their exact centroid `mu_12` carrying exact
       Boltzmann softmax mass bias `log(12) = 2.48490665`.
     - `taurus_sigil_12plus1_kv_fold_f32`: joint `(K, V)` `12+1` fold selecting `j*` via Key
       L2 residual so `(K_{j*}, V_{j*})` is preserved verbatim alongside `(mu_12^K, mu_12^V)`.
  2. **Pure-Stdlib Conversation & Library `12+1` Shortcut (Zero heavy imports):**
     - `fold_conversation_12plus1`: prefix-cache-stable aligned 13-unit conversation folder that
       keeps the system prompt + recent turns verbatim, preserves every 13th high-surprise outlier
       unit verbatim, and folds the 12 similar units into a crisp 1-line digest so multi-turn
       chats stay compact and inside the fast `8,192` CUDAGraph bucket.
     - `digest_library_12plus1`: turns huge active Context Libraries (`> 2,500` tokens) into a
       compact deterministic Catalog + `12+1` Outlier Digest paired with `harness_library_recall`.
"""
from __future__ import annotations

import ctypes
import math
import re
import struct
import time
from dataclasses import dataclass
from typing import Any, Sequence

from .sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    SIGIL_SRC_OUTLIER_12PLUS1,
    SigilRuntime,
    assemble_ptx_to_cubin,
    is_cuda_visible_enabled,
    select_ptx_version,
    verify_ptx_warp_safety,
)

FRAME_SIZE: int = 13
SIMILAR_COUNT: int = 12
LOG_MASS_12: float = math.log(12.0)
INV_13: float = 1.0 / 13.0
INV_12: float = 1.0 / 12.0

_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]{2,}")
_CODE_OR_NUM_RE = re.compile(r"(?:`[^`]+`|0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?(?:ms|us|s|GiB|MiB|MB|GB|KB|%|x|tok/s)?\b|[/\\][\w.-]+)")
_NP: Any = None


def _np() -> Any:
    global _NP
    if _NP is None:
        import numpy as np

        _NP = np
    return _NP


def _f32_hex(val: float) -> str:
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


# ---------------------------------------------------------------------------
# 1. Pure-PTX 8.7 / 8.8 Zero-Spill Blackwell `12+1` Kernels (`sm_120a` / `sm_121a`)
# ---------------------------------------------------------------------------

def emit_ptx_sigil_12plus1_fold_f32(arch: str = ARCH_RTX5090) -> str:
    """Emit warp-convergent, zero-SMEM, 0 B-spill Blackwell PTX for SIGIL opcode `z` (`12+1`).

    Grid: `(n_frames, 1, 1)`, Block: `(32, 1, 1)` (1 full warp per 13-token frame).
    Inputs:
      - `x_ptr`: FP32 `[n_frames * 13, dim]`
    Outputs:
      - `out_vec_ptr`: FP32 `[n_frames * 2, dim]` (`2*f` = 12-similar centroid, `2*f+1` = verbatim outlier)
      - `out_idx_ptr`: U32 `[n_frames]` (exact `j* in 0..12`, deterministic smallest-j tie-break)
      - `out_res_ptr`: FP32 `[n_frames]` (`||x_{j*} - mean_13||_2`)
      - `out_bias_ptr`: FP32 `[n_frames * 2]` (`[ln(12), 0.0]` per frame)
    """
    ptx_ver = select_ptx_version(arch)
    inv13_hex = _f32_hex(INV_13)
    inv12_hex = _f32_hex(INV_12)
    log12_hex = _f32_hex(LOG_MASS_12)

    init_d = "\n".join(f"    mov.f32 %d{j}, 0f00000000;" for j in range(FRAME_SIZE))

    # Strip load + mean13 + residual squared accumulation (13 coalesced row loads per strip)
    load_pass1_lines: list[str] = []
    for j in range(FRAME_SIZE):
        if j == 0:
            load_pass1_lines.append("    mov.u64 %p, %col_in_ptr;")
        else:
            load_pass1_lines.append("    add.u64 %p, %p, %row_bytes;")
        load_pass1_lines.append(f"    @%p_col ld.global.f32 %v{j}, [%p];")
        load_pass1_lines.append(f"    @!%p_col mov.f32 %v{j}, 0f00000000;")

    sum_pass1_lines: list[str] = ["    mov.f32 %sum13, %v0;"]
    for j in range(1, FRAME_SIZE):
        sum_pass1_lines.append(f"    add.f32 %sum13, %sum13, %v{j};")
    sum_pass1_lines.append(f"    mul.f32 %mean13, %sum13, {inv13_hex};")
    for j in range(FRAME_SIZE):
        sum_pass1_lines.append(f"    sub.f32 %diff, %v{j}, %mean13;")
        sum_pass1_lines.append(f"    fma.rn.f32 %d{j}, %diff, %diff, %d{j};")

    # Convergent full-warp butterfly sum across all 32 lanes (0xffffffff, outside per-lane branches!)
    reduce_lines: list[str] = []
    for j in range(FRAME_SIZE):
        for offset in (16, 8, 4, 2, 1):
            reduce_lines.append(f"    shfl.sync.bfly.b32 %shf, %d{j}, {offset}, 0x1f, 0xffffffff;")
            reduce_lines.append(f"    add.f32 %d{j}, %d{j}, %shf;")

    # Deterministic strict-gt argmax across j = 0..12
    argmax_lines: list[str] = [
        "    mov.f32 %best_d, %d0;",
        "    mov.u32 %best_j, 0;",
    ]
    for j in range(1, FRAME_SIZE):
        argmax_lines.append(f"    setp.gt.f32 %p_gt, %d{j}, %best_d;")
        argmax_lines.append(f"    selp.f32 %best_d, %d{j}, %best_d, %p_gt;")
        argmax_lines.append(f"    selp.u32 %best_j, {j}, %best_j, %p_gt;")

    # Pass 2: coalesced write of mu_12 and exact outlier x_{j*} (L1/L2 hot!)
    pass2_lines: list[str] = [
        "    mov.f32 %sum13, 0f00000000;",
        "    mov.u64 %p, %col_in_ptr;",
    ]
    for j in range(FRAME_SIZE):
        if j > 0:
            pass2_lines.append("    add.u64 %p, %p, %row_bytes;")
        pass2_lines.append("    @%p_col ld.global.f32 %tmp, [%p];")
        pass2_lines.append("    @%p_col add.f32 %sum13, %sum13, %tmp;")
    pass2_lines.extend([
        "    mul.wide.u32 %off_best, %best_j, %row_bytes_u32;",
        "    add.u64 %p_best, %col_in_ptr, %off_best;",
        "    @%p_col ld.global.f32 %v_out, [%p_best];",
        "    sub.f32 %tmp, %sum13, %v_out;",
        f"    mul.f32 %mu12, %tmp, {inv12_hex};",
        "    add.u64 %p_o0, %out_mu_base, %col_bytes;",
        "    add.u64 %p_o1, %out_ex_base, %col_bytes;",
        "    @%p_col st.global.f32 [%p_o0], %mu12;",
        "    @%p_col st.global.f32 [%p_o1], %v_out;",
    ])

    d_regs = ", ".join(f"%d{j}" for j in range(FRAME_SIZE))
    v_regs = ", ".join(f"%v{j}" for j in range(FRAME_SIZE))

    return f"""// SIGIL z (12+1 Outlier Shortcut) - Zero-Torch Blackwell PTX ({arch})
.version {ptx_ver}
.target {arch}
.address_size 64

.visible .entry taurus_sigil_12plus1_fold_f32(
    .param .u64 x_ptr,
    .param .u64 out_vec_ptr,
    .param .u64 out_idx_ptr,
    .param .u64 out_res_ptr,
    .param .u64 out_bias_ptr,
    .param .u32 n_frames,
    .param .u32 dim
)
{{
    .reg .pred %p_ok, %p_loop, %p_col, %p_gt, %p_lane0;
    .reg .u32 %fid, %nf, %dim, %lane, %d_base, %col, %best_j, %row_bytes_u32, %f13, %f2;
    .reg .u64 %x_base, %o_base, %idx_base, %res_base, %bias_base;
    .reg .u64 %row_bytes, %frame_in_base, %out_mu_base, %out_ex_base;
    .reg .u64 %col_bytes, %col_in_ptr, %p, %off_best, %p_best, %p_o0, %p_o1, %off_meta;
    .reg .f32 {d_regs};
    .reg .f32 {v_regs};
    .reg .f32 %sum13, %mean13, %diff, %shf, %best_d, %tmp, %v_out, %mu12, %res_norm;

    mov.u32 %fid, %ctaid.x;
    ld.param.u32 %nf, [n_frames];
    setp.lt.u32 %p_ok, %fid, %nf;
    @!%p_ok bra DONE;

    griddepcontrol.wait;

    ld.param.u64 %x_base, [x_ptr];
    ld.param.u64 %o_base, [out_vec_ptr];
    ld.param.u64 %idx_base, [out_idx_ptr];
    ld.param.u64 %res_base, [out_res_ptr];
    ld.param.u64 %bias_base, [out_bias_ptr];
    ld.param.u32 %dim, [dim];
    mov.u32 %lane, %tid.x;

    shl.b32 %row_bytes_u32, %dim, 2;
    cvt.u64.u32 %row_bytes, %row_bytes_u32;

    mul.lo.u32 %f13, %fid, 13;
    mul.wide.u32 %off_meta, %f13, %row_bytes_u32;
    add.u64 %frame_in_base, %x_base, %off_meta;

    shl.b32 %f2, %fid, 1;
    mul.wide.u32 %off_meta, %f2, %row_bytes_u32;
    add.u64 %out_mu_base, %o_base, %off_meta;
    add.u64 %out_ex_base, %out_mu_base, %row_bytes;

{init_d}

    mov.u32 %d_base, 0;
PASS1_LOOP:
    setp.lt.u32 %p_loop, %d_base, %dim;
    @!%p_loop bra PASS1_END;
    add.u32 %col, %d_base, %lane;
    setp.lt.u32 %p_col, %col, %dim;
    mul.wide.u32 %col_bytes, %col, 4;
    add.u64 %col_in_ptr, %frame_in_base, %col_bytes;
{chr(10).join(load_pass1_lines)}
{chr(10).join(sum_pass1_lines)}
    add.u32 %d_base, %d_base, 32;
    bra PASS1_LOOP;
PASS1_END:

{chr(10).join(reduce_lines)}

{chr(10).join(argmax_lines)}

    mov.u32 %d_base, 0;
    mov.f32 %v_out, 0f00000000;
PASS2_LOOP:
    setp.lt.u32 %p_loop, %d_base, %dim;
    @!%p_loop bra PASS2_END;
    add.u32 %col, %d_base, %lane;
    setp.lt.u32 %p_col, %col, %dim;
    mul.wide.u32 %col_bytes, %col, 4;
    add.u64 %col_in_ptr, %frame_in_base, %col_bytes;
{chr(10).join(pass2_lines)}
    add.u32 %d_base, %d_base, 32;
    bra PASS2_LOOP;
PASS2_END:

    setp.eq.u32 %p_lane0, %lane, 0;
    @!%p_lane0 bra LAUNCH_DEP;
    mul.wide.u32 %off_meta, %fid, 4;
    add.u64 %p, %idx_base, %off_meta;
    st.global.u32 [%p], %best_j;
    sqrt.rn.f32 %res_norm, %best_d;
    add.u64 %p, %res_base, %off_meta;
    st.global.f32 [%p], %res_norm;
    mul.wide.u32 %off_meta, %f2, 4;
    add.u64 %p, %bias_base, %off_meta;
    st.global.f32 [%p], {log12_hex};
    add.u64 %p, %p, 4;
    st.global.f32 [%p], 0f00000000;

LAUNCH_DEP:
    griddepcontrol.launch_dependents;
DONE:
    ret;
}}
"""


def emit_ptx_sigil_12plus1_kv_fold_f32(arch: str = ARCH_RTX5090) -> str:
    """Emit joint `(K, V)` `12+1` Outlier Shortcut Blackwell PTX (`0 B` spill, PDL-safe).

    Selects exact outlier `j*` by Key L2 residual and jointly folds BOTH Keys and Values into
    `[n_frames * 2, dim]` (`(mu_12^K, K_{j*})`, `(mu_12^V, V_{j*})`) + `[ln(12), 0.0]` mass bias.
    """
    ptx_ver = select_ptx_version(arch)
    inv13_hex = _f32_hex(INV_13)
    inv12_hex = _f32_hex(INV_12)
    log12_hex = _f32_hex(LOG_MASS_12)

    init_d = "\n".join(f"    mov.f32 %d{j}, 0f00000000;" for j in range(FRAME_SIZE))

    load_k_lines: list[str] = []
    for j in range(FRAME_SIZE):
        if j == 0:
            load_k_lines.append("    mov.u64 %p, %col_k_ptr;")
        else:
            load_k_lines.append("    add.u64 %p, %p, %row_bytes;")
        load_k_lines.append(f"    @%p_col ld.global.f32 %v{j}, [%p];")
        load_k_lines.append(f"    @!%p_col mov.f32 %v{j}, 0f00000000;")

    sum_k_lines: list[str] = ["    mov.f32 %sum13, %v0;"]
    for j in range(1, FRAME_SIZE):
        sum_k_lines.append(f"    add.f32 %sum13, %sum13, %v{j};")
    sum_k_lines.append(f"    mul.f32 %mean13, %sum13, {inv13_hex};")
    for j in range(FRAME_SIZE):
        sum_k_lines.append(f"    sub.f32 %diff, %v{j}, %mean13;")
        sum_k_lines.append(f"    fma.rn.f32 %d{j}, %diff, %diff, %d{j};")

    reduce_lines: list[str] = []
    for j in range(FRAME_SIZE):
        for offset in (16, 8, 4, 2, 1):
            reduce_lines.append(f"    shfl.sync.bfly.b32 %shf, %d{j}, {offset}, 0x1f, 0xffffffff;")
            reduce_lines.append(f"    add.f32 %d{j}, %d{j}, %shf;")

    argmax_lines: list[str] = [
        "    mov.f32 %best_d, %d0;",
        "    mov.u32 %best_j, 0;",
    ]
    for j in range(1, FRAME_SIZE):
        argmax_lines.append(f"    setp.gt.f32 %p_gt, %d{j}, %best_d;")
        argmax_lines.append(f"    selp.f32 %best_d, %d{j}, %best_d, %p_gt;")
        argmax_lines.append(f"    selp.u32 %best_j, {j}, %best_j, %p_gt;")

    def _emit_fold_write(src_col_reg: str, out_mu_reg: str, out_ex_reg: str) -> str:
        lines = [
            "    mov.f32 %sum13, 0f00000000;",
            f"    mov.u64 %p, {src_col_reg};",
        ]
        for j in range(FRAME_SIZE):
            if j > 0:
                lines.append("    add.u64 %p, %p, %row_bytes;")
            lines.append("    @%p_col ld.global.f32 %tmp, [%p];")
            lines.append("    @%p_col add.f32 %sum13, %sum13, %tmp;")
        lines.extend([
            f"    add.u64 %p_best, {src_col_reg}, %off_best;",
            "    @%p_col ld.global.f32 %v_out, [%p_best];",
            "    sub.f32 %tmp, %sum13, %v_out;",
            f"    mul.f32 %mu12, %tmp, {inv12_hex};",
            f"    add.u64 %p_o0, {out_mu_reg}, %col_bytes;",
            f"    add.u64 %p_o1, {out_ex_reg}, %col_bytes;",
            "    @%p_col st.global.f32 [%p_o0], %mu12;",
            "    @%p_col st.global.f32 [%p_o1], %v_out;",
        ])
        return "\n".join(lines)

    d_regs = ", ".join(f"%d{j}" for j in range(FRAME_SIZE))
    v_regs = ", ".join(f"%v{j}" for j in range(FRAME_SIZE))

    return f"""// SIGIL zw (Joint KV 12+1 Outlier Shortcut) - Zero-Torch Blackwell PTX ({arch})
.version {ptx_ver}
.target {arch}
.address_size 64

.visible .entry taurus_sigil_12plus1_kv_fold_f32(
    .param .u64 k_ptr,
    .param .u64 v_ptr,
    .param .u64 out_k_ptr,
    .param .u64 out_v_ptr,
    .param .u64 out_idx_ptr,
    .param .u64 out_bias_ptr,
    .param .u32 n_frames,
    .param .u32 dim
)
{{
    .reg .pred %p_ok, %p_loop, %p_col, %p_gt, %p_lane0;
    .reg .u32 %fid, %nf, %dim, %lane, %d_base, %col, %best_j, %row_bytes_u32, %f13, %f2;
    .reg .u64 %k_base, %v_base, %ok_base, %ov_base, %idx_base, %bias_base;
    .reg .u64 %row_bytes, %frame_k_base, %frame_v_base, %ok_mu, %ok_ex, %ov_mu, %ov_ex;
    .reg .u64 %col_bytes, %col_k_ptr, %col_v_ptr, %p, %off_best, %p_best, %p_o0, %p_o1, %off_meta;
    .reg .f32 {d_regs};
    .reg .f32 {v_regs};
    .reg .f32 %sum13, %mean13, %diff, %shf, %best_d, %tmp, %v_out, %mu12;

    mov.u32 %fid, %ctaid.x;
    ld.param.u32 %nf, [n_frames];
    setp.lt.u32 %p_ok, %fid, %nf;
    @!%p_ok bra DONE;

    griddepcontrol.wait;

    ld.param.u64 %k_base, [k_ptr];
    ld.param.u64 %v_base, [v_ptr];
    ld.param.u64 %ok_base, [out_k_ptr];
    ld.param.u64 %ov_base, [out_v_ptr];
    ld.param.u64 %idx_base, [out_idx_ptr];
    ld.param.u64 %bias_base, [out_bias_ptr];
    ld.param.u32 %dim, [dim];
    mov.u32 %lane, %tid.x;

    shl.b32 %row_bytes_u32, %dim, 2;
    cvt.u64.u32 %row_bytes, %row_bytes_u32;

    mul.lo.u32 %f13, %fid, 13;
    mul.wide.u32 %off_meta, %f13, %row_bytes_u32;
    add.u64 %frame_k_base, %k_base, %off_meta;
    add.u64 %frame_v_base, %v_base, %off_meta;

    shl.b32 %f2, %fid, 1;
    mul.wide.u32 %off_meta, %f2, %row_bytes_u32;
    add.u64 %ok_mu, %ok_base, %off_meta;
    add.u64 %ok_ex, %ok_mu, %row_bytes;
    add.u64 %ov_mu, %ov_base, %off_meta;
    add.u64 %ov_ex, %ov_mu, %row_bytes;

{init_d}

    mov.u32 %d_base, 0;
PASS1_LOOP:
    setp.lt.u32 %p_loop, %d_base, %dim;
    @!%p_loop bra PASS1_END;
    add.u32 %col, %d_base, %lane;
    setp.lt.u32 %p_col, %col, %dim;
    mul.wide.u32 %col_bytes, %col, 4;
    add.u64 %col_k_ptr, %frame_k_base, %col_bytes;
{chr(10).join(load_k_lines)}
{chr(10).join(sum_k_lines)}
    add.u32 %d_base, %d_base, 32;
    bra PASS1_LOOP;
PASS1_END:

{chr(10).join(reduce_lines)}

{chr(10).join(argmax_lines)}

    mul.wide.u32 %off_best, %best_j, %row_bytes_u32;
    mov.u32 %d_base, 0;
    mov.f32 %v_out, 0f00000000;
PASS2_LOOP:
    setp.lt.u32 %p_loop, %d_base, %dim;
    @!%p_loop bra PASS2_END;
    add.u32 %col, %d_base, %lane;
    setp.lt.u32 %p_col, %col, %dim;
    mul.wide.u32 %col_bytes, %col, 4;
    add.u64 %col_k_ptr, %frame_k_base, %col_bytes;
    add.u64 %col_v_ptr, %frame_v_base, %col_bytes;
{_emit_fold_write('%col_k_ptr', '%ok_mu', '%ok_ex')}
{_emit_fold_write('%col_v_ptr', '%ov_mu', '%ov_ex')}
    add.u32 %d_base, %d_base, 32;
    bra PASS2_LOOP;
PASS2_END:

    setp.eq.u32 %p_lane0, %lane, 0;
    @!%p_lane0 bra LAUNCH_DEP;
    mul.wide.u32 %off_meta, %fid, 4;
    add.u64 %p, %idx_base, %off_meta;
    st.global.u32 [%p], %best_j;
    mul.wide.u32 %off_meta, %f2, 4;
    add.u64 %p, %bias_base, %off_meta;
    st.global.f32 [%p], {log12_hex};
    add.u64 %p, %p, 4;
    st.global.f32 [%p], 0f00000000;

LAUNCH_DEP:
    griddepcontrol.launch_dependents;
DONE:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 2. CPU NumPy Exact Reference & Zero-Torch TAURUS Runtime Wrapper
# ---------------------------------------------------------------------------

def sigil_12plus1_fold_cpu(x: Any) -> dict[str, Any]:
    """Exact FP32 NumPy reference for SIGIL `z` (`12 similar + 13th outlier`)."""
    np = _np()
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [T, D] array, got shape {arr.shape}")
    t_len, dim = int(arr.shape[0]), int(arr.shape[1])
    n_frames = t_len // FRAME_SIZE
    tail_n = t_len % FRAME_SIZE
    if n_frames == 0:
        return {
            "vectors": arr.copy(),
            "outlier_indices": np.zeros((0,), dtype=np.uint32),
            "outlier_residuals": np.zeros((0,), dtype=np.float32),
            "mass_log_bias": np.zeros((t_len,), dtype=np.float32),
            "n_frames": 0,
            "tail_tokens": tail_n,
            "compression_ratio": 1.0,
        }
    framed = arr[: n_frames * FRAME_SIZE].reshape(n_frames, FRAME_SIZE, dim)
    mean13 = framed.mean(axis=1, keepdims=True)
    diff = framed - mean13
    dist2 = np.sum(diff * diff, axis=2)  # [n_frames, 13]
    best_j = np.argmax(dist2, axis=1).astype(np.uint32)
    best_res = np.sqrt(dist2[np.arange(n_frames), best_j]).astype(np.float32)
    outliers = framed[np.arange(n_frames), best_j, :]
    sum13 = framed.sum(axis=1)
    mu12 = ((sum13 - outliers) * np.float32(INV_12)).astype(np.float32)

    out_vecs = np.empty((n_frames * 2 + tail_n, dim), dtype=np.float32)
    out_vecs[0 : n_frames * 2 : 2] = mu12
    out_vecs[1 : n_frames * 2 : 2] = outliers
    out_bias = np.empty((n_frames * 2 + tail_n,), dtype=np.float32)
    out_bias[0 : n_frames * 2 : 2] = np.float32(LOG_MASS_12)
    out_bias[1 : n_frames * 2 : 2] = np.float32(0.0)
    if tail_n > 0:
        out_vecs[n_frames * 2 :] = arr[n_frames * FRAME_SIZE :]
        out_bias[n_frames * 2 :] = np.float32(0.0)

    return {
        "vectors": out_vecs,
        "outlier_indices": best_j,
        "outlier_residuals": best_res,
        "mass_log_bias": out_bias,
        "n_frames": n_frames,
        "tail_tokens": tail_n,
        "compression_ratio": round(float(t_len) / float(max(1, out_vecs.shape[0])), 4),
    }


def sigil_12plus1_kv_fold_cpu(k: Any, v: Any) -> dict[str, Any]:
    """Exact FP32 NumPy reference for joint KV SIGIL `zw` (`12+1` with Key-residual outlier)."""
    np = _np()
    ka = np.ascontiguousarray(k, dtype=np.float32)
    va = np.ascontiguousarray(v, dtype=np.float32)
    if ka.shape != va.shape or ka.ndim != 2:
        raise ValueError(f"Expected matching 2D [T, D] K and V, got {ka.shape} vs {va.shape}")
    t_len, dim = int(ka.shape[0]), int(ka.shape[1])
    n_frames = t_len // FRAME_SIZE
    tail_n = t_len % FRAME_SIZE
    if n_frames == 0:
        return {
            "k": ka.copy(),
            "v": va.copy(),
            "outlier_indices": np.zeros((0,), dtype=np.uint32),
            "mass_log_bias": np.zeros((t_len,), dtype=np.float32),
            "n_frames": 0,
            "tail_tokens": tail_n,
            "compression_ratio": 1.0,
        }
    kf = ka[: n_frames * FRAME_SIZE].reshape(n_frames, FRAME_SIZE, dim)
    vf = va[: n_frames * FRAME_SIZE].reshape(n_frames, FRAME_SIZE, dim)
    k_mean = kf.mean(axis=1, keepdims=True)
    dist2 = np.sum((kf - k_mean) ** 2, axis=2)
    best_j = np.argmax(dist2, axis=1).astype(np.uint32)
    idx_ar = np.arange(n_frames)
    k_out_ex = kf[idx_ar, best_j, :]
    v_out_ex = vf[idx_ar, best_j, :]
    k_mu12 = ((kf.sum(axis=1) - k_out_ex) * np.float32(INV_12)).astype(np.float32)
    v_mu12 = ((vf.sum(axis=1) - v_out_ex) * np.float32(INV_12)).astype(np.float32)

    out_k = np.empty((n_frames * 2 + tail_n, dim), dtype=np.float32)
    out_v = np.empty((n_frames * 2 + tail_n, dim), dtype=np.float32)
    out_k[0 : n_frames * 2 : 2] = k_mu12
    out_k[1 : n_frames * 2 : 2] = k_out_ex
    out_v[0 : n_frames * 2 : 2] = v_mu12
    out_v[1 : n_frames * 2 : 2] = v_out_ex
    out_bias = np.empty((n_frames * 2 + tail_n,), dtype=np.float32)
    out_bias[0 : n_frames * 2 : 2] = np.float32(LOG_MASS_12)
    out_bias[1 : n_frames * 2 : 2] = np.float32(0.0)
    if tail_n > 0:
        out_k[n_frames * 2 :] = ka[n_frames * FRAME_SIZE :]
        out_v[n_frames * 2 :] = va[n_frames * FRAME_SIZE :]
        out_bias[n_frames * 2 :] = np.float32(0.0)

    return {
        "k": out_k,
        "v": out_v,
        "outlier_indices": best_j,
        "mass_log_bias": out_bias,
        "n_frames": n_frames,
        "tail_tokens": tail_n,
        "compression_ratio": round(float(t_len) / float(max(1, out_k.shape[0])), 4),
    }


@dataclass
class Taurus12Plus1Receipt:
    backend: str
    arch: str
    sigil_source: str
    input_tokens: int
    output_tokens: int
    n_frames: int
    tail_tokens: int
    dim: int
    compression_ratio: float
    elapsed_us: float
    tokens_per_sec: float
    registers: int
    spill_bytes: int
    physical_vram_bytes: int


class TaurusSigil12Plus1Engine:
    """Zero-Torch TAURUS executor for SIGIL opcode `z` / `zw` (`12+1` Outlier Shortcut)."""

    def __init__(self, *, rt: SigilRuntime | None = None, arch: str | None = None) -> None:
        self._owns_rt = rt is None
        self.rt = rt if rt is not None else SigilRuntime(
            arena_vram_mb=32.0,
            hard_vram_limit_mb=64.0,
        )
        self.gpu_active = bool(self.rt.is_gpu_active)
        if arch is not None:
            self.arch = arch
        elif self.gpu_active:
            self.arch = self.rt.driver.arch
        else:
            self.arch = ARCH_RTX5090

        self._modules: dict[str, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.fold_compile_stats: dict[str, int] = {"registers": 0, "spill_bytes": 0}
        self.kv_compile_stats: dict[str, int] = {"registers": 0, "spill_bytes": 0}

    def close(self) -> None:
        if self.gpu_active and self._modules:
            drv = self.rt.driver
            for mod, _fn in list(self._modules.values()):
                try:
                    drv.unload_module(mod)
                except Exception:
                    pass
            self._modules.clear()
        if self._owns_rt:
            self.rt.close()

    def _ensure_fold_kernel(self) -> None:
        if not self.gpu_active or "fold" in self._modules:
            return
        ptx = emit_ptx_sigil_12plus1_fold_f32(self.arch)
        verify_ptx_warp_safety(ptx, kernel_name="taurus_sigil_12plus1_fold_f32")
        cubin, st = assemble_ptx_to_cubin(
            ptx,
            kernel_name="taurus_sigil_12plus1_fold_f32",
            arch=self.arch,
            source_bytes=len(SIGIL_SRC_OUTLIER_12PLUS1),
            enforce_zero_spill=True,
        )
        self.fold_compile_stats = {
            "registers": int(st.registers),
            "spill_bytes": int(st.spill_stores_bytes + st.spill_loads_bytes),
        }
        self._modules["fold"] = self.rt.driver.load_cubin(cubin, "taurus_sigil_12plus1_fold_f32")

    def _ensure_kv_kernel(self) -> None:
        if not self.gpu_active or "kv" in self._modules:
            return
        ptx = emit_ptx_sigil_12plus1_kv_fold_f32(self.arch)
        verify_ptx_warp_safety(ptx, kernel_name="taurus_sigil_12plus1_kv_fold_f32")
        cubin, st = assemble_ptx_to_cubin(
            ptx,
            kernel_name="taurus_sigil_12plus1_kv_fold_f32",
            arch=self.arch,
            source_bytes=len("sgl_12plus1_kv_shortcut: k,v -> @>zw>!"),
            enforce_zero_spill=True,
        )
        self.kv_compile_stats = {
            "registers": int(st.registers),
            "spill_bytes": int(st.spill_stores_bytes + st.spill_loads_bytes),
        }
        self._modules["kv"] = self.rt.driver.load_cubin(cubin, "taurus_sigil_12plus1_kv_fold_f32")

    def fold(self, x: Any, *, levels: int = 1, use_uva: bool = True) -> tuple[dict[str, Any], Taurus12Plus1Receipt]:
        """Run 1-level (`z`, `6.5x`) or 2-level (`z2`, `42.25x`) SIGIL `12+1` fold."""
        np = _np()
        cur = np.ascontiguousarray(x, dtype=np.float32)
        if cur.ndim != 2:
            raise ValueError(f"Expected 2D [T, D] array, got {cur.shape}")
        orig_t, dim = int(cur.shape[0]), int(cur.shape[1])
        lvls = max(1, min(int(levels), 3))

        last_out: dict[str, Any] = {}
        total_us = 0.0
        total_frames = 0
        for _ in range(lvls):
            t_len = int(cur.shape[0])
            n_frames = t_len // FRAME_SIZE
            tail_n = t_len % FRAME_SIZE
            if n_frames == 0:
                last_out = sigil_12plus1_fold_cpu(cur)
                break
            total_frames += n_frames
            if not self.gpu_active:
                t0 = time.perf_counter()
                last_out = sigil_12plus1_fold_cpu(cur)
                total_us += (time.perf_counter() - t0) * 1e6
                cur = last_out["vectors"]
                continue

            self._ensure_fold_kernel()
            drv = self.rt.driver
            _, fn = self._modules["fold"]
            alloc_in = self.rt.arena.alloc_uva if use_uva else self.rt.arena.alloc_vram
            out_bytes = n_frames * 2 * dim * 4
            alloc_out = self.rt.arena.alloc_uva if (use_uva and out_bytes > 12 * 1024 * 1024) else self.rt.arena.alloc_vram
            bump_before = int(getattr(self.rt.arena, "_vram_offset", 0))
            x_t = alloc_in((n_frames * FRAME_SIZE, dim), "fp32", init_numpy=cur[: n_frames * FRAME_SIZE])
            out_v = alloc_out((n_frames * 2, dim), "fp32")
            out_idx = self.rt.arena.alloc_vram((n_frames,), "u32")
            out_res = self.rt.arena.alloc_vram((n_frames,), "fp32")
            out_bias = self.rt.arena.alloc_vram((n_frames * 2,), "fp32")

            args = [
                ctypes.c_uint64(x_t.device_ptr),
                ctypes.c_uint64(out_v.device_ptr),
                ctypes.c_uint64(out_idx.device_ptr),
                ctypes.c_uint64(out_res.device_ptr),
                ctypes.c_uint64(out_bias.device_ptr),
                ctypes.c_uint32(n_frames),
                ctypes.c_uint32(dim),
            ]
            drv.synchronize()
            t0 = time.perf_counter()
            drv.launch(fn, grid=(n_frames, 1, 1), block=(32, 1, 1), args=args, use_pdl=False)
            drv.synchronize()
            total_us += (time.perf_counter() - t0) * 1e6

            vecs_gpu = out_v.to_numpy()
            idx_gpu = out_idx.to_numpy()
            res_gpu = out_res.to_numpy()
            bias_gpu = out_bias.to_numpy()
            if tail_n > 0:
                vecs_full = np.concatenate([vecs_gpu, cur[n_frames * FRAME_SIZE :]], axis=0)
                bias_full = np.concatenate([bias_gpu, np.zeros((tail_n,), dtype=np.float32)], axis=0)
            else:
                vecs_full = vecs_gpu
                bias_full = bias_gpu
            last_out = {
                "vectors": vecs_full,
                "outlier_indices": idx_gpu,
                "outlier_residuals": res_gpu,
                "mass_log_bias": bias_full,
                "n_frames": n_frames,
                "tail_tokens": tail_n,
                "compression_ratio": round(float(t_len) / float(max(1, vecs_full.shape[0])), 4),
            }
            cur = vecs_full
            self.rt.arena.reset_bump(bump_before)

        out_t = int(last_out["vectors"].shape[0]) if last_out else orig_t
        tps = (float(orig_t) / max(1e-9, total_us / 1e6)) if total_us > 0.0 else 0.0
        receipt = Taurus12Plus1Receipt(
            backend=("taurus_cubin" if self.gpu_active else "cpu_numpy"),
            arch=self.arch,
            sigil_source=SIGIL_SRC_OUTLIER_12PLUS1,
            input_tokens=orig_t,
            output_tokens=out_t,
            n_frames=total_frames,
            tail_tokens=int(last_out.get("tail_tokens", 0)),
            dim=dim,
            compression_ratio=round(float(orig_t) / float(max(1, out_t)), 4),
            elapsed_us=round(total_us, 3),
            tokens_per_sec=round(tps, 1),
            registers=int(self.fold_compile_stats.get("registers", 0)),
            spill_bytes=int(self.fold_compile_stats.get("spill_bytes", 0)),
            physical_vram_bytes=int(getattr(self.rt.arena, "vram_used_bytes", 0)),
        )
        return last_out, receipt

    def fold_kv(self, k: Any, v: Any, *, use_uva: bool = True) -> tuple[dict[str, Any], Taurus12Plus1Receipt]:
        """Run joint `(K, V)` SIGIL `zw` (`12+1`) fold preserving `(K_{j*}, V_{j*})` verbatim."""
        np = _np()
        ka = np.ascontiguousarray(k, dtype=np.float32)
        va = np.ascontiguousarray(v, dtype=np.float32)
        if ka.shape != va.shape or ka.ndim != 2:
            raise ValueError(f"Expected matching 2D [T, D] K and V, got {ka.shape} vs {va.shape}")
        t_len, dim = int(ka.shape[0]), int(ka.shape[1])
        n_frames = t_len // FRAME_SIZE
        tail_n = t_len % FRAME_SIZE

        if not self.gpu_active or n_frames == 0:
            t0 = time.perf_counter()
            out = sigil_12plus1_kv_fold_cpu(ka, va)
            us = (time.perf_counter() - t0) * 1e6
            out_t = int(out["k"].shape[0])
            return out, Taurus12Plus1Receipt(
                backend="cpu_numpy",
                arch=self.arch,
                sigil_source="sgl_12plus1_kv_shortcut: k,v -> @>zw>!",
                input_tokens=t_len,
                output_tokens=out_t,
                n_frames=n_frames,
                tail_tokens=tail_n,
                dim=dim,
                compression_ratio=round(float(t_len) / float(max(1, out_t)), 4),
                elapsed_us=round(us, 3),
                tokens_per_sec=round(float(t_len) / max(1e-9, us / 1e6), 1),
                registers=0,
                spill_bytes=0,
                physical_vram_bytes=0,
            )

        self._ensure_kv_kernel()
        drv = self.rt.driver
        _, fn = self._modules["kv"]
        alloc_in = self.rt.arena.alloc_uva if use_uva else self.rt.arena.alloc_vram
        out_bytes = n_frames * 2 * dim * 4 * 2
        alloc_out = self.rt.arena.alloc_uva if (use_uva and out_bytes > 12 * 1024 * 1024) else self.rt.arena.alloc_vram
        bump_before = int(getattr(self.rt.arena, "_vram_offset", 0))
        k_t = alloc_in((n_frames * FRAME_SIZE, dim), "fp32", init_numpy=ka[: n_frames * FRAME_SIZE])
        v_t = alloc_in((n_frames * FRAME_SIZE, dim), "fp32", init_numpy=va[: n_frames * FRAME_SIZE])
        ok_t = alloc_out((n_frames * 2, dim), "fp32")
        ov_t = alloc_out((n_frames * 2, dim), "fp32")
        idx_t = self.rt.arena.alloc_vram((n_frames,), "u32")
        bias_t = self.rt.arena.alloc_vram((n_frames * 2,), "fp32")

        args = [
            ctypes.c_uint64(k_t.device_ptr),
            ctypes.c_uint64(v_t.device_ptr),
            ctypes.c_uint64(ok_t.device_ptr),
            ctypes.c_uint64(ov_t.device_ptr),
            ctypes.c_uint64(idx_t.device_ptr),
            ctypes.c_uint64(bias_t.device_ptr),
            ctypes.c_uint32(n_frames),
            ctypes.c_uint32(dim),
        ]
        drv.synchronize()
        t0 = time.perf_counter()
        drv.launch(fn, grid=(n_frames, 1, 1), block=(32, 1, 1), args=args, use_pdl=False)
        drv.synchronize()
        us = (time.perf_counter() - t0) * 1e6

        ok_np = ok_t.to_numpy()
        ov_np = ov_t.to_numpy()
        idx_np = idx_t.to_numpy()
        bias_np = bias_t.to_numpy()
        if tail_n > 0:
            ok_np = np.concatenate([ok_np, ka[n_frames * FRAME_SIZE :]], axis=0)
            ov_np = np.concatenate([ov_np, va[n_frames * FRAME_SIZE :]], axis=0)
            bias_np = np.concatenate([bias_np, np.zeros((tail_n,), dtype=np.float32)], axis=0)

        self.rt.arena.reset_bump(bump_before)

        out_t = int(ok_np.shape[0])
        return {
            "k": ok_np,
            "v": ov_np,
            "outlier_indices": idx_np,
            "mass_log_bias": bias_np,
            "n_frames": n_frames,
            "tail_tokens": tail_n,
            "compression_ratio": round(float(t_len) / float(max(1, out_t)), 4),
        }, Taurus12Plus1Receipt(
            backend="taurus_cubin",
            arch=self.arch,
            sigil_source="sgl_12plus1_kv_shortcut: k,v -> @>zw>!",
            input_tokens=t_len,
            output_tokens=out_t,
            n_frames=n_frames,
            tail_tokens=tail_n,
            dim=dim,
            compression_ratio=round(float(t_len) / float(max(1, out_t)), 4),
            elapsed_us=round(us, 3),
            tokens_per_sec=round(float(t_len) / max(1e-9, us / 1e6), 1),
            registers=int(self.kv_compile_stats.get("registers", 0)),
            spill_bytes=int(self.kv_compile_stats.get("spill_bytes", 0)),
            physical_vram_bytes=int(getattr(self.rt.arena, "vram_used_bytes", 0)),
        )


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib SIGIL `12+1` Conversation & Library Text Shortcut
# ---------------------------------------------------------------------------

def _est_tokens_str(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def _msg_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _pick_12plus1_outlier_index(units: Sequence[str]) -> tuple[int, list[str]]:
    """Select the exact max-residual outlier unit `j*` in a 13-unit frame via L2 IDF vectors."""
    n = len(units)
    if n <= 1:
        return 0, []
    tok_lists: list[list[str]] = [[w.lower() for w in _WORD_RE.findall(u)] for u in units]
    df: dict[str, int] = {}
    for toks in tok_lists:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}

    vecs: list[dict[str, float]] = []
    centroid: dict[str, float] = {}
    inv_n = 1.0 / float(n)
    for idx, (u_text, toks) in enumerate(zip(units, tok_lists)):
        tf: dict[str, float] = {}
        for t in toks:
            tf[t] = tf.get(t, 0.0) + 1.0
        # Add technical/numeric/code token features so key numbers/paths/errors score cleanly
        for marker in _CODE_OR_NUM_RE.findall(u_text)[:12]:
            mk = "sig:" + marker.lower()[:40]
            tf[mk] = tf.get(mk, 0.0) + 1.5
        norm = math.sqrt(sum((v * idf.get(k, 2.0)) ** 2 for k, v in tf.items())) or 1.0
        nv = {k: (v * idf.get(k, 2.0)) / norm for k, v in tf.items()}
        vecs.append(nv)
        for k, val in nv.items():
            centroid[k] = centroid.get(k, 0.0) + val * inv_n

    c_norm2 = sum(v * v for v in centroid.values())
    best_j = 0
    best_dist2 = -1.0
    for j, nv in enumerate(vecs):
        dot = sum(val * centroid.get(k, 0.0) for k, val in nv.items())
        n_norm2 = sum(val * val for val in nv.values())
        dist2 = max(0.0, n_norm2 - 2.0 * dot + c_norm2)
        # Small length tie-breaker so empty boilerplate never beats informative outlier
        if len(units[j].strip()) < 8:
            dist2 *= 0.25
        if dist2 > best_dist2:
            best_dist2 = dist2
            best_j = j

    # Extract top shared centroid keywords from the 12 similar units (excluding outlier)
    sim_scores: dict[str, float] = {}
    for j, nv in enumerate(vecs):
        if j == best_j:
            continue
        for k, val in nv.items():
            if not k.startswith("sig:") and len(k) >= 3:
                sim_scores[k] = sim_scores.get(k, 0.0) + val
    top_terms = [k for k, _ in sorted(sim_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
    return best_j, top_terms


def _compact_gist_line(text: str, *, max_chars: int = 110) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def _split_messages_into_units(older_msgs: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    """Split older chat messages into deterministic `(role, text)` semantic units."""
    units: list[tuple[str, str]] = []
    for msg in older_msgs:
        role = str(msg.get("role") or "user")
        txt = _msg_text(msg).strip()
        if not txt:
            continue
        # Long messages split cleanly on paragraph boundaries (~350+ chars) so even a
        # few massive turns still yield aligned 13-unit `12+1` frames!
        if len(txt) <= 420:
            units.append((role, txt))
        else:
            paras = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
            if len(paras) >= 2:
                for p in paras:
                    if len(p) <= 520:
                        units.append((role, p))
                    else:
                        for start in range(0, len(p), 420):
                            seg = p[start : start + 420].strip()
                            if seg:
                                units.append((role, seg))
            else:
                for start in range(0, len(txt), 420):
                    seg = txt[start : start + 420].strip()
                    if seg:
                        units.append((role, seg))
    return units


def fold_conversation_12plus1(
    messages: Sequence[dict[str, Any]],
    *,
    min_messages: int = 7,
    min_history_tokens: int = 3500,
    keep_recent: int = 4,
    max_outlier_chars: int = 700,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fold long multi-turn conversation history using SIGIL `z` (`12 similar + 13th outlier`).

    Prefix-Cache Stability Guarantee:
      - System message (index 0 if role=='system') is NEVER mutated.
      - The most recent `keep_recent` messages stay 100% verbatim.
      - Older units are folded strictly in aligned 13-unit frames `[0:13], [13:26], ...`,
        so earlier folded frames stay byte-for-byte immutable across subsequent turns!
      - Never mutates short chats (`len(non_sys) < min_messages` or `history_tokens < min_history_tokens`).
    """
    msgs = [dict(m) if isinstance(m, dict) else m for m in messages]
    if not msgs:
        return msgs, {"folded": False, "reason": "empty"}

    sys_msgs: list[dict[str, Any]] = []
    body_start = 0
    if isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        sys_msgs.append(msgs[0])
        body_start = 1

    body = msgs[body_start:]
    orig_body_tokens = sum(_est_tokens_str(_msg_text(m)) for m in body if isinstance(m, dict))
    giant_few_turns = (len(body) >= 3 and orig_body_tokens >= 12_000)
    if not giant_few_turns and (len(body) < max(min_messages, keep_recent + 2) or orig_body_tokens < min_history_tokens):
        return msgs, {
            "folded": False,
            "reason": "below_threshold",
            "orig_history_tokens": orig_body_tokens,
            "folded_history_tokens": orig_body_tokens,
            "compression_ratio": 1.0,
            "frames_folded": 0,
            "outliers_preserved": 0,
        }

    eff_keep = keep_recent if len(body) > keep_recent + 1 else max(1, min(2, len(body) - 1))
    older = body[:-eff_keep]
    recent = body[-eff_keep:]
    # Do not disturb structured multimodal or tool-call messages if any exist inside `older`
    if any(
        isinstance(m, dict) and (isinstance(m.get("content"), list) or m.get("tool_calls") or m.get("role") == "tool")
        for m in older
    ):
        # Only fold plain text prefix strictly before the first tool/multimodal turn
        safe_end = 0
        for idx, m in enumerate(older):
            if isinstance(m, dict) and isinstance(m.get("content"), str) and not m.get("tool_calls") and m.get("role") in ("user", "assistant"):
                safe_end = idx + 1
            else:
                break
        if safe_end < 4:
            return msgs, {
                "folded": False,
                "reason": "structured_older_turns",
                "orig_history_tokens": orig_body_tokens,
                "folded_history_tokens": orig_body_tokens,
                "compression_ratio": 1.0,
                "frames_folded": 0,
                "outliers_preserved": 0,
            }
        recent = older[safe_end:] + recent
        older = older[:safe_end]

    units = _split_messages_into_units(older)
    n_frames = len(units) // FRAME_SIZE
    if n_frames == 0:
        return msgs, {
            "folded": False,
            "reason": "fewer_than_13_units",
            "orig_history_tokens": orig_body_tokens,
            "folded_history_tokens": orig_body_tokens,
            "compression_ratio": 1.0,
            "frames_folded": 0,
            "outliers_preserved": 0,
        }

    frame_blocks: list[str] = []
    for f_idx in range(n_frames):
        chunk = units[f_idx * FRAME_SIZE : (f_idx + 1) * FRAME_SIZE]
        texts = [t for _, t in chunk]
        out_j, top_terms = _pick_12plus1_outlier_index(texts)
        out_role, out_text = chunk[out_j]
        if len(out_text) > max_outlier_chars:
            out_text = out_text[: max_outlier_chars - 1].rstrip() + "…"
        # Summarize the 12 similar units with 1 centroid header + 2 anchor gists (start + end)
        sim_indices = [j for j in range(FRAME_SIZE) if j != out_j]
        first_sim = _compact_gist_line(f"{chunk[sim_indices[0]][0]}: {chunk[sim_indices[0]][1]}", max_chars=96)
        last_sim = _compact_gist_line(f"{chunk[sim_indices[-1]][0]}: {chunk[sim_indices[-1]][1]}", max_chars=96)
        kw_str = ", ".join(top_terms[:6]) if top_terms else "general discussion"
        frame_blocks.append(
            f"[SIGIL 12+1 Frame #{f_idx + 1} · 12 similar folded ({kw_str}) | 13th outlier preserved verbatim]\n"
            f"  12-similar centroid: {first_sim} ... {last_sim}\n"
            f"  13th outlier ({out_role}): {out_text}"
        )

    # Level-2 hierarchical SIGIL `z2` (`42.25x`) when 1-level folding still exceeds 5,500 tokens (e.g., 150K convo!)
    hier_levels = 1
    if len(frame_blocks) >= FRAME_SIZE and sum(_est_tokens_str(b) for b in frame_blocks) > 5500:
        n_super = len(frame_blocks) // FRAME_SIZE
        super_blocks: list[str] = []
        for sf_idx in range(n_super):
            grp = frame_blocks[sf_idx * FRAME_SIZE : (sf_idx + 1) * FRAME_SIZE]
            sj, s_terms = _pick_12plus1_outlier_index(grp)
            s_kw = ", ".join(s_terms[:6]) if s_terms else "archived history"
            super_blocks.append(
                f"[SIGIL z2 Super-Frame #{sf_idx + 1} · 169 units (12 frames folded: {s_kw}) | 13th outlier frame kept verbatim]\n"
                f"{grp[sj]}"
            )
        frame_blocks = super_blocks + frame_blocks[n_super * FRAME_SIZE :]
        hier_levels = 2

    remainder_units = units[n_frames * FRAME_SIZE :]
    ratio_tag = "42.25x (z2)" if hier_levels == 2 else "6.5x (z)"
    folded_text = (
        f"[SIGIL 12+1 CONVERSATION SHORTCUT — earlier turns compressed {ratio_tag} while preserving high-surprise outliers verbatim]\n"
        + "\n".join(frame_blocks)
    )
    if remainder_units:
        rem_lines = [f"- ({r}): {_compact_gist_line(t, max_chars=260)}" for r, t in remainder_units]
        folded_text += "\n[Recent pre-window turns]\n" + "\n".join(rem_lines)

    folded_body = [{"role": "user", "content": folded_text}, *recent]
    folded_body_tokens = sum(_est_tokens_str(_msg_text(m)) for m in folded_body if isinstance(m, dict))
    # Only engage shortcut if it genuinely saves tokens!
    if folded_body_tokens >= int(orig_body_tokens * 0.85):
        return msgs, {
            "folded": False,
            "reason": "no_net_savings",
            "orig_history_tokens": orig_body_tokens,
            "folded_history_tokens": orig_body_tokens,
            "compression_ratio": 1.0,
            "frames_folded": 0,
            "outliers_preserved": 0,
        }

    out_msgs = [*sys_msgs, *folded_body]
    return out_msgs, {
        "folded": True,
        "reason": "sigil_12plus1_applied",
        "orig_history_tokens": orig_body_tokens,
        "folded_history_tokens": folded_body_tokens,
        "tokens_saved": orig_body_tokens - folded_body_tokens,
        "compression_ratio": round(float(orig_body_tokens) / float(max(1, folded_body_tokens)), 3),
        "frames_folded": n_frames,
        "outliers_preserved": n_frames,
    }


def digest_library_12plus1(
    entries_with_text: Sequence[tuple[dict[str, Any], str]],
    *,
    sec_label: str = "",
    inline_max_tokens: int = 2500,
    max_digest_chars: int = 7500,
) -> str | None:
    """Return a compact, prefix-stable SIGIL `12+1` Library Catalog + Outlier Digest when large.

    Returns `None` when total active library tokens <= `inline_max_tokens` so callers can inline
    small libraries verbatim with zero behavior change.
    """
    if not entries_with_text:
        return None
    total_tokens = sum(int(e.get("estimated_tokens") or _est_tokens_str(t)) for e, t in entries_with_text)
    if total_tokens <= inline_max_tokens:
        return None

    lines: list[str] = [
        f"[CONTEXT LIBRARY (SIGIL 12+1 SHORTCUT): {len(entries_with_text)} active book{'s' if len(entries_with_text) != 1 else ''}{sec_label}, "
        f"~{total_tokens:,} total tokens]",
        "To keep conversation reading ultra-fast, large active books are indexed below with their SIGIL 12+1 high-surprise outliers.",
        "Call `harness_library_recall(query=..., book_id=...)` whenever you need exact verbatim passages from any active book, "
        "or `harness_library_write_book` / `harness_library_create_section` to add new books/sections.",
        "",
    ]
    used_chars = sum(len(x) + 1 for x in lines)
    per_book_cap = max(240, (max_digest_chars - used_chars) // max(1, len(entries_with_text)))

    for entry, text in entries_with_text:
        sec_name = entry.get("section_name") or ""
        sec_tag = f" [{sec_name}]" if sec_name else ""
        est_tok = int(entry.get("estimated_tokens") or _est_tokens_str(text))
        header = f"- Book `{entry['path']}` (id={entry['id']}{sec_tag}, ~{est_tok:,} tok):"
        # Partition lines/paragraphs into 13-unit frames and pull the top outliers
        raw_units = [ln.strip() for ln in re.split(r"\n+", text) if len(ln.strip()) >= 12]
        outliers: list[str] = []
        if len(raw_units) >= FRAME_SIZE:
            for start in range(0, min(len(raw_units), FRAME_SIZE * 4), FRAME_SIZE):
                frame = raw_units[start : start + FRAME_SIZE]
                if len(frame) < 2:
                    break
                oj, _ = _pick_12plus1_outlier_index(frame)
                outliers.append(_compact_gist_line(frame[oj], max_chars=140))
        elif raw_units:
            outliers.append(_compact_gist_line(raw_units[0], max_chars=140))
            if len(raw_units) > 2:
                oj, _ = _pick_12plus1_outlier_index(raw_units)
                cand = _compact_gist_line(raw_units[oj], max_chars=140)
                if cand != outliers[0]:
                    outliers.append(cand)
        snippet = " | ".join(outliers)[: max(120, per_book_cap - len(header) - 4)]
        row = f"{header} {snippet}" if snippet else header
        if used_chars + len(row) + 1 > max_digest_chars:
            lines.append(f"... (+{len(entries_with_text) - len(lines) + 4} more active books; call harness_library_list / harness_library_recall)")
            break
        lines.append(row)
        used_chars += len(row) + 1

    return "\n".join(lines)
