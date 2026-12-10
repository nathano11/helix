"""SIGILTorch: zero-PyTorch tensor, reverse-mode autograd, `nn`, `F` and `optim` engine.

SIGILTorch is a small, torch-ergonomic deep-learning engine that never imports PyTorch
(`"torch" not in sys.modules`). Host math runs on lazily-imported NumPy; GPU work runs
through SIGIL's native `libcuda` runtime (`SigilRuntime`) on TAURUS Virtual-VRAM tiers:

  * `STensor` storage tiers:
      - `"cpu"`  : plain NumPy host array.
      - `"vram"` : TAURUS Tier-1 physical GDDR7 arena slab (`cuMemAlloc` once, bump views)
                   with a host mirror kept in sync for host-side autograd math.
      - `"uva"`  : TAURUS Tier-2 pinned host UVA (`cuMemHostAlloc(DEVICEMAP)`). The NumPy
                   array IS the pinned memory (zero-copy) and kernels read it through its
                   64-bit device pointer, so these weights cost `0 B` of Tier-1 VRAM.
  * Reverse-mode autograd: `requires_grad`, `.grad`, iterative topological `backward()`,
    `no_grad()`, `detach()`, `zero_grad()`, with exact analytical backward passes.
  * Fused Blackwell SIGIL kernels (`sgl_torch_rmsnorm`, `sgl_torch_swiglu`,
    `sgl_torch_adamw_step`, `sgl_torch_fp8_linear`): emitted as PTX 8.7 (`sm_120a`) /
    PTX 8.8 (`sm_121a`), checked by `verify_ptx_warp_safety`, assembled with `ptxas -v`
    under a strict `0 B` spill contract and launched with `libcuda`. On CPU (or with
    `SIGIL_FORCE_CPU=1` / `CUDA_VISIBLE_DEVICES=-1`) the same ops run as NumPy mirrors.
  * `nn` (`Module`, `Parameter`, `Linear` FP32/FP8, `RMSNorm`, `LayerNorm`, `Embedding`,
    `SwiGLU`, `Sequential`, `ModuleList`, `MultiHeadAttention` with GQA + RoPE + causal
    mask, `TransformerBlock`), `F` functional ops, `optim.AdamW` / `optim.SGD`, plus
    `save_safetensors` / `load_safetensors` through `TaurusZeroCopySafetensorsLoader`.

GPU dispatch policy: a fused kernel runs when the SIGIL backend has a live GPU AND an input
already lives on a GPU tier (`vram` / `uva`), or inside `with gpu_fusion():`. Everything
else runs on the host so results stay deterministic and testable on CPU-only machines.

Strictly LF, zero top-level NumPy/PyTorch imports, no new environment variables.
"""
from __future__ import annotations

import atexit
import contextlib
import ctypes
import functools
import json
import math
from pathlib import Path
import sys
import threading
import time
import types
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .sigil_lang_runtime import (
    ARCH_DGX_SPARK,
    ARCH_RTX5090,
    SUPPORTED_ARCHS,
    PTXCompileStats,
    assemble_ptx_to_cubin,
    dequantize_fp8_e4m3_per_row,
    parse_sigil,
    quantize_fp8_e4m3_per_row,
    select_ptx_version,
    verify_ptx_warp_safety,
)

SIGIL_TORCH_VERSION: str = "0.1.0"

TIERS: tuple[str, ...] = ("cpu", "vram", "uva")

_NP: Any = None


def _np() -> Any:
    """Lazily import NumPy (never at module import time)."""
    global _NP
    if _NP is None:
        import numpy as np

        _NP = np
    return _NP


# =============================================================================
# Section 1: Grad mode, RNG, dtype helpers
# =============================================================================
class _GradMode(threading.local):
    def __init__(self) -> None:
        self.enabled = True


_GRAD = _GradMode()


def is_grad_enabled() -> bool:
    return bool(_GRAD.enabled)


class _GradCtx:
    def __init__(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        self._prev: list[bool] = []

    def __enter__(self) -> "_GradCtx":
        self._prev.append(_GRAD.enabled)
        _GRAD.enabled = self._enabled
        return self

    def __exit__(self, *_: Any) -> None:
        _GRAD.enabled = self._prev.pop()

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        enabled = self._enabled

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with _GradCtx(enabled):
                return fn(*args, **kwargs)

        return wrapper


def no_grad() -> _GradCtx:
    """Context manager / decorator disabling graph construction."""
    return _GradCtx(False)


def enable_grad() -> _GradCtx:
    return _GradCtx(True)


_RNG_STATE: dict[str, Any] = {"rng": None, "seed": 0}


def manual_seed(seed: int) -> None:
    np = _np()
    _RNG_STATE["seed"] = int(seed)
    _RNG_STATE["rng"] = np.random.default_rng(int(seed))


def _rng() -> Any:
    if _RNG_STATE["rng"] is None:
        manual_seed(0)
    return _RNG_STATE["rng"]


_DTYPE_ALIASES: dict[str, str] = {
    "float32": "float32",
    "fp32": "float32",
    "f32": "float32",
    "float": "float32",
    "float64": "float64",
    "fp64": "float64",
    "double": "float64",
    "int64": "int64",
    "long": "int64",
    "int32": "int32",
    "uint8": "uint8",
    "u8": "uint8",
    "bool": "bool",
}

_NP_TO_SIGIL_DTYPE: dict[str, str] = {
    "float32": "fp32",
    "uint8": "u8",
    "int32": "i32",
    "int64": "i64",
}


def _resolve_dtype(dtype: Any) -> Any:
    np = _np()
    if dtype is None:
        return None
    if isinstance(dtype, str):
        key = _DTYPE_ALIASES.get(dtype.lower())
        if key is None:
            raise ValueError(f"Unsupported SIGILTorch dtype {dtype!r}")
        return np.dtype(key)
    return np.dtype(dtype)


def _contig(a: Any) -> Any:
    """C-contiguous ndarray that keeps 0-d scalars 0-d (unlike `np.ascontiguousarray`)."""
    np = _np()
    a = np.asarray(a)
    return a if a.flags.c_contiguous else np.ascontiguousarray(a)


def _check_tier(tier: str) -> str:
    if tier not in TIERS:
        raise ValueError(f"Unknown SIGILTorch tier {tier!r}; expected one of {TIERS}")
    return tier


# =============================================================================
# Section 2: SIGIL Blackwell `.cubin` kernels (PTX emitters, compile, backend)
# =============================================================================
SIGIL_TORCH_SOURCES: dict[str, str] = {
    "sgl_torch_rmsnorm": "sgl_torch_rmsnorm: x,g -> @>%r",
    "sgl_torch_swiglu": "sgl_torch_swiglu: g,u -> @>s*",
    "sgl_torch_adamw_step": "sgl_torch_adamw_step: p,g,m,v -> @>*v>+>&",
    "sgl_torch_fp8_linear": "sgl_torch_fp8_linear: x,w,s,b -> @>~8>*m>+",
}

_SHFL_REDUCE_5 = """    shfl.sync.bfly.b32 {t}, {a}, 16, 31, 0xffffffff;
    add.f32 {a}, {a}, {t};
    shfl.sync.bfly.b32 {t}, {a}, 8, 31, 0xffffffff;
    add.f32 {a}, {a}, {t};
    shfl.sync.bfly.b32 {t}, {a}, 4, 31, 0xffffffff;
    add.f32 {a}, {a}, {t};
    shfl.sync.bfly.b32 {t}, {a}, 2, 31, 0xffffffff;
    add.f32 {a}, {a}, {t};
    shfl.sync.bfly.b32 {t}, {a}, 1, 31, 0xffffffff;
    add.f32 {a}, {a}, {t};"""


def _f32_hex(val: float) -> str:
    import struct

    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _cache_for(arch: str) -> str:
    # `@` opcode is silicon-adaptive: L1-cached `.ca` on RTX 5090, streaming `.cs` on GB10 UMA.
    return "cs" if arch == ARCH_DGX_SPARK else "ca"


def emit_ptx_sgl_torch_rmsnorm(arch: str = ARCH_RTX5090) -> str:
    """`y[r, :] = x[r, :] * rsqrt(mean(x[r, :]^2) + eps) * g`. Grid `(rows)`, block `(32)`."""
    ver = select_ptx_version(arch)
    cache = _cache_for(arch)
    reduce = _SHFL_REDUCE_5.format(a="%f2", t="%f4")
    return f""".version {ver}
.target {arch}
.address_size 64

.visible .entry sgl_torch_rmsnorm(
    .param .u64 p_x,
    .param .u64 p_g,
    .param .u64 p_y,
    .param .u32 p_rows,
    .param .u32 p_D,
    .param .f32 p_eps
)
{{
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_g];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_rows];
    ld.param.u32 %r2, [p_D];
    ld.param.f32 %f1, [p_eps];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra L_EXIT;

    mul.wide.u32 %rd4, %r3, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd1, %rd1, %rd4;
    add.u64 %rd3, %rd3, %rd4;

    mov.f32 %f2, {_f32_hex(0.0)};
    mov.u32 %r5, %r4;
L_SQ:
    setp.ge.u32 %p2, %r5, %r2;
    @%p2 bra L_SQ_DONE;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.{cache}.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r5, %r5, 32;
    bra L_SQ;
L_SQ_DONE:
{reduce}
    cvt.rn.f32.u32 %f5, %r2;
    div.rn.f32 %f6, %f2, %f5;
    add.f32 %f6, %f6, %f1;
    sqrt.rn.f32 %f7, %f6;
    rcp.rn.f32 %f7, %f7;

    mov.u32 %r5, %r4;
L_NORM:
    setp.ge.u32 %p2, %r5, %r2;
    @%p2 bra L_EXIT;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    ld.global.{cache}.f32 %f3, [%rd6];
    ld.global.{cache}.f32 %f8, [%rd7];
    mul.f32 %f9, %f3, %f7;
    mul.f32 %f9, %f9, %f8;
    st.global.f32 [%rd8], %f9;
    add.u32 %r5, %r5, 32;
    bra L_NORM;
L_EXIT:
    ret;
}}
"""


def emit_ptx_sgl_torch_swiglu(arch: str = ARCH_RTX5090) -> str:
    """`y = silu(g) * u` elementwise. Grid `(ceil(n/256))`, block `(256)`."""
    ver = select_ptx_version(arch)
    cache = _cache_for(arch)
    return f""".version {ver}
.target {arch}
.address_size 64

.visible .entry sgl_torch_swiglu(
    .param .u64 p_g,
    .param .u64 p_u,
    .param .u64 p_y,
    .param .u32 p_n
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [p_g];
    ld.param.u64 %rd2, [p_u];
    ld.param.u64 %rd3, [p_y];
    ld.param.u32 %r1, [p_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_EXIT;

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.{cache}.f32 %f1, [%rd5];
    ld.global.{cache}.f32 %f2, [%rd6];
    mul.f32 %f3, %f1, {_f32_hex(-1.4426950408889634)};
    ex2.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, {_f32_hex(1.0)};
    div.rn.f32 %f5, %f1, %f4;
    mul.f32 %f6, %f5, %f2;
    st.global.f32 [%rd7], %f6;
L_EXIT:
    ret;
}}
"""


def emit_ptx_sgl_torch_adamw_step(arch: str = ARCH_RTX5090) -> str:
    """In-place decoupled-weight-decay AdamW on `(p, m, v)` with clipped grad `g * gscale`."""
    ver = select_ptx_version(arch)
    one = _f32_hex(1.0)
    return f""".version {ver}
.target {arch}
.address_size 64

.visible .entry sgl_torch_adamw_step(
    .param .u64 p_p,
    .param .u64 p_g,
    .param .u64 p_m,
    .param .u64 p_v,
    .param .u32 p_n,
    .param .f32 p_lr,
    .param .f32 p_b1,
    .param .f32 p_b2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .f32 p_bc1,
    .param .f32 p_bc2,
    .param .f32 p_gscale
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [p_p];
    ld.param.u64 %rd2, [p_g];
    ld.param.u64 %rd3, [p_m];
    ld.param.u64 %rd4, [p_v];
    ld.param.u32 %r1, [p_n];
    ld.param.f32 %f13, [p_lr];
    ld.param.f32 %f14, [p_b1];
    ld.param.f32 %f15, [p_b2];
    ld.param.f32 %f16, [p_eps];
    ld.param.f32 %f17, [p_wd];
    ld.param.f32 %f18, [p_bc1];
    ld.param.f32 %f19, [p_bc2];
    ld.param.f32 %f20, [p_gscale];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_EXIT;

    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd5;
    add.u64 %rd9, %rd4, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd8];
    ld.global.f32 %f4, [%rd9];

    // g <- g * gscale (global-norm clipping coefficient)
    mul.rn.f32 %f2, %f2, %f20;
    // decoupled weight decay: p <- p - (lr * wd) * p
    mul.rn.f32 %f5, %f13, %f17;
    mul.rn.f32 %f5, %f5, %f1;
    sub.rn.f32 %f1, %f1, %f5;
    // m <- b1 * m + (1 - b1) * g
    sub.rn.f32 %f6, {one}, %f14;
    mul.rn.f32 %f3, %f3, %f14;
    mul.rn.f32 %f7, %f6, %f2;
    add.rn.f32 %f3, %f3, %f7;
    // v <- b2 * v + (1 - b2) * g * g
    sub.rn.f32 %f8, {one}, %f15;
    mul.rn.f32 %f9, %f2, %f2;
    mul.rn.f32 %f9, %f8, %f9;
    mul.rn.f32 %f4, %f4, %f15;
    add.rn.f32 %f4, %f4, %f9;
    // p <- p - lr * (m / bc1) / (sqrt(v / bc2) + eps)
    div.rn.f32 %f10, %f3, %f18;
    div.rn.f32 %f11, %f4, %f19;
    sqrt.rn.f32 %f11, %f11;
    add.rn.f32 %f11, %f11, %f16;
    div.rn.f32 %f12, %f10, %f11;
    mul.rn.f32 %f12, %f12, %f13;
    sub.rn.f32 %f1, %f1, %f12;

    st.global.f32 [%rd6], %f1;
    st.global.f32 [%rd8], %f3;
    st.global.f32 [%rd9], %f4;
L_EXIT:
    ret;
}}
"""


def emit_ptx_sgl_torch_fp8_linear(arch: str = ARCH_RTX5090) -> str:
    """`Y[M, N] = X[M, K] @ (W_fp8[N, K] * s[N])^T + b`. Grid `(ceil(N/8), M)`, block `(256)`.

    Each warp owns one output element; lanes stream FP8-E4M3 weight pairs (`u16`) directly
    from Tier-1 VRAM or Tier-2 pinned UVA, dequantize in registers (`cvt.rn.f16x2.e4m3x2`)
    and reduce with full-warp butterflies.
    """
    ver = select_ptx_version(arch)
    cache = _cache_for(arch)
    reduce = _SHFL_REDUCE_5.format(a="%f1", t="%f6")
    return f""".version {ver}
.target {arch}
.address_size 64

.visible .entry sgl_torch_fp8_linear(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .u64 p_b,
    .param .u64 p_y,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_has_bias
)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %rb<2>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_s];
    ld.param.u64 %rd14, [p_b];
    ld.param.u64 %rd4, [p_y];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_N];
    ld.param.u32 %r3, [p_K];
    ld.param.u32 %r12, [p_has_bias];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;
    and.b32 %r8, %r6, 31;
    shl.b32 %r9, %r4, 3;
    add.u32 %r9, %r9, %r7;

    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_EXIT;
    setp.ge.u32 %p1, %r9, %r2;
    @%p1 bra L_EXIT;

    mul.wide.u32 %rd5, %r5, %r3;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd1, %rd1, %rd5;
    mul.wide.u32 %rd6, %r9, %r3;
    add.u64 %rd2, %rd2, %rd6;

    mov.f32 %f1, {_f32_hex(0.0)};
    shl.b32 %r10, %r8, 1;
L_K:
    setp.ge.u32 %p2, %r10, %r3;
    @%p2 bra L_REDUCE;
    cvt.u64.u32 %rd7, %r10;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.{cache}.u16 %h1, [%rd8];
    cvt.rn.f16x2.e4m3x2 %rb1, %h1;
    mov.b32 {{%h2, %h3}}, %rb1;
    cvt.f32.f16 %f2, %h2;
    cvt.f32.f16 %f3, %h3;
    shl.b64 %rd9, %rd7, 2;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.v2.f32 {{%f4, %f5}}, [%rd10];
    fma.rn.f32 %f1, %f2, %f4, %f1;
    fma.rn.f32 %f1, %f3, %f5, %f1;
    add.u32 %r10, %r10, 64;
    bra L_K;
L_REDUCE:
{reduce}
    setp.eq.u32 %p2, %r8, 0;
    @!%p2 bra L_EXIT;
    mul.wide.u32 %rd11, %r9, 4;
    add.u64 %rd12, %rd3, %rd11;
    ld.global.f32 %f7, [%rd12];
    mul.f32 %f1, %f1, %f7;
    setp.ne.u32 %p3, %r12, 0;
    @!%p3 bra L_STORE;
    add.u64 %rd13, %rd14, %rd11;
    ld.global.f32 %f8, [%rd13];
    add.f32 %f1, %f1, %f8;
L_STORE:
    mul.lo.u32 %r11, %r5, %r2;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd13, %r11, 4;
    add.u64 %rd13, %rd4, %rd13;
    st.global.f32 [%rd13], %f1;
L_EXIT:
    ret;
}}
"""


SIGIL_TORCH_EMITTERS: dict[str, Callable[[str], str]] = {
    "sgl_torch_rmsnorm": emit_ptx_sgl_torch_rmsnorm,
    "sgl_torch_swiglu": emit_ptx_sgl_torch_swiglu,
    "sgl_torch_adamw_step": emit_ptx_sgl_torch_adamw_step,
    "sgl_torch_fp8_linear": emit_ptx_sgl_torch_fp8_linear,
}


def sigil_torch_program_info() -> dict[str, dict[str, Any]]:
    """Parse every fused-op SIGIL signature and report its 1-char opcode chain + bytecode."""
    out: dict[str, dict[str, Any]] = {}
    for name, src in SIGIL_TORCH_SOURCES.items():
        prog = parse_sigil(src)
        k = prog.get(name)
        out[name] = {
            "source": src,
            "chain": k.canonical_chain,
            "args": list(k.args),
            "bytecode_hex": k.encode_bytecode().hex(),
            "kernel_id": k.kernel_id.hex(),
        }
    return out


def emit_sigil_torch_ptx(arch: str = ARCH_RTX5090) -> dict[str, str]:
    """Emit PTX for every fused op and run SIGIL's static warp-convergence verifier on it."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported Blackwell arch {arch!r}")
    sigil_torch_program_info()  # validates every 1-char opcode signature
    out: dict[str, str] = {}
    for name, emitter in SIGIL_TORCH_EMITTERS.items():
        ptx = emitter(arch)
        verify_ptx_warp_safety(ptx, kernel_name=name)
        out[name] = ptx
    return out


_COMPILE_CACHE: dict[str, tuple[dict[str, bytes], dict[str, PTXCompileStats]]] = {}
_COMPILE_LOCK = threading.Lock()


def compile_sigil_torch_kernels(
    arch: str = ARCH_RTX5090, *, enforce_zero_spill: bool = True
) -> tuple[dict[str, bytes], dict[str, PTXCompileStats]]:
    """Assemble all fused SIGILTorch kernels to `.cubin` with `ptxas -v` (0 B spill enforced)."""
    with _COMPILE_LOCK:
        cached = _COMPILE_CACHE.get(arch)
        if cached is not None:
            return cached
        ptx_map = emit_sigil_torch_ptx(arch)
        cubins: dict[str, bytes] = {}
        stats: dict[str, PTXCompileStats] = {}
        for name, ptx in ptx_map.items():
            cubin, st = assemble_ptx_to_cubin(
                ptx,
                kernel_name=name,
                arch=arch,
                source_bytes=len(SIGIL_TORCH_SOURCES[name].encode("utf-8")),
                enforce_zero_spill=enforce_zero_spill,
            )
            cubins[name] = cubin
            stats[name] = st
        _COMPILE_CACHE[arch] = (cubins, stats)
        return cubins, stats


class SigilTorchBackend:
    """Owns the shared `SigilRuntime` (libcuda + TAURUS arena) and the fused kernel modules."""

    def __init__(self, *, arena_vram_mb: float = 256.0, hard_vram_limit_mb: float | None = None) -> None:
        from .sigil_lang_runtime import SigilRuntime

        limit = float(hard_vram_limit_mb) if hard_vram_limit_mb is not None else max(24576.0, float(arena_vram_mb))
        self.rt = SigilRuntime(arena_vram_mb=float(arena_vram_mb), hard_vram_limit_mb=limit)
        self.gpu: bool = bool(self.rt.is_gpu_active)
        self.arch: str = self.rt.arch if self.gpu else ARCH_RTX5090
        self.compile_stats: dict[str, PTXCompileStats] = {}
        self._fns: dict[str, Any] = {}
        self._mods: list[Any] = []
        self.launches: dict[str, int] = {name: 0 for name in SIGIL_TORCH_SOURCES}
        self.kernel_time_s: dict[str, float] = {name: 0.0 for name in SIGIL_TORCH_SOURCES}
        self._closed = False

    # --- kernels ---------------------------------------------------------------
    def ensure_kernels(self) -> dict[str, PTXCompileStats]:
        if not self.gpu or self._fns:
            return self.compile_stats
        cubins, stats = compile_sigil_torch_kernels(self.arch, enforce_zero_spill=True)
        self.compile_stats = dict(stats)
        for name, cubin in cubins.items():
            mod, fn = self.rt.driver.load_cubin(cubin, name)
            self._mods.append(mod)
            self._fns[name] = fn
        return self.compile_stats

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[Any]) -> None:
        self.ensure_kernels()
        t0 = time.perf_counter()
        self.rt.driver.launch(self._fns[name], grid, block, args, use_pdl=False)
        self.launches[name] += 1
        self.kernel_time_s[name] += time.perf_counter() - t0

    # --- memory helpers ---------------------------------------------------------
    @contextlib.contextmanager
    def scratch(self) -> Iterator[None]:
        """Bump-arena scratch scope: everything allocated inside is released on exit."""
        arena = self.rt.arena
        mark = arena.vram_used_bytes
        try:
            yield
        finally:
            if self.gpu:
                self.rt.driver.synchronize()
            arena.reset_bump(mark)

    def stage(self, arr: Any) -> Any:
        """Copy a host array into Tier-1 scratch and return its `SigilTensor` handle."""
        np = _np()
        a = np.ascontiguousarray(arr)
        dt = _NP_TO_SIGIL_DTYPE.get(str(a.dtype))
        if dt is None:
            raise TypeError(f"Cannot stage dtype {a.dtype} on SIGIL GPU tiers")
        return self.rt.arena.alloc_vram(a.shape, dt, init_numpy=a)

    def empty(self, shape: Sequence[int], dtype: str = "fp32") -> Any:
        return self.rt.arena.alloc_vram(tuple(int(d) for d in shape), dtype)

    def telemetry(self) -> dict[str, Any]:
        tel = self.rt.telemetry()
        tel.update(
            {
                "sigil_torch_version": SIGIL_TORCH_VERSION,
                "gpu_active": self.gpu,
                "arch": self.arch,
                "torch_loaded": "torch" in sys.modules,
                "launches": dict(self.launches),
                "kernel_launch_wall_ms": {k: round(v * 1e3, 4) for k, v in self.kernel_time_s.items()},
                "kernels": {
                    k: {
                        "registers": s.registers,
                        "spill_stores_bytes": s.spill_stores_bytes,
                        "spill_loads_bytes": s.spill_loads_bytes,
                        "stack_frame_bytes": s.stack_frame_bytes,
                        "smem_bytes": s.smem_bytes,
                        "cubin_bytes": s.cubin_bytes,
                        "zero_spill": s.zero_spill,
                    }
                    for k, s in self.compile_stats.items()
                },
            }
        )
        return tel

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for mod in self._mods:
                self.rt.driver.unload_module(mod)
        except Exception:
            pass
        self._mods.clear()
        self._fns.clear()
        self.rt.close()


_BACKEND: dict[str, Any] = {"be": None, "kwargs": {}}
_FUSION = threading.local()


def get_backend() -> SigilTorchBackend:
    be = _BACKEND["be"]
    if be is None:
        be = SigilTorchBackend(**_BACKEND["kwargs"])
        _BACKEND["be"] = be
    return be


def configure_backend(*, arena_vram_mb: float = 256.0, hard_vram_limit_mb: float | None = None) -> SigilTorchBackend:
    """(Re)create the shared backend. Existing `vram`/`uva` tensors become invalid."""
    close_backend()
    _BACKEND["kwargs"] = {"arena_vram_mb": arena_vram_mb, "hard_vram_limit_mb": hard_vram_limit_mb}
    return get_backend()


def close_backend() -> None:
    be = _BACKEND["be"]
    _BACKEND["be"] = None
    if be is not None:
        be.close()


atexit.register(close_backend)


def gpu_available() -> bool:
    return get_backend().gpu


def backend_telemetry() -> dict[str, Any]:
    return get_backend().telemetry()


@contextlib.contextmanager
def gpu_fusion(enabled: bool = True) -> Iterator[None]:
    """Force fused SIGIL kernels even for host-tier inputs (inputs are staged into scratch)."""
    prev = getattr(_FUSION, "forced", False)
    _FUSION.forced = bool(enabled)
    try:
        yield
    finally:
        _FUSION.forced = prev


def _want_gpu(*tensors: "STensor | None") -> SigilTorchBackend | None:
    """Return the backend when a fused GPU kernel should run for these fp32 inputs."""
    np = _np()
    ts = [t for t in tensors if t is not None]
    if not ts or any(t.dtype != np.float32 for t in ts if t.dtype.kind == "f"):
        return None
    forced = getattr(_FUSION, "forced", False)
    if not forced and all(t.tier == "cpu" for t in ts):
        return None
    be = get_backend()
    return be if be.gpu else None


def _dev_arg(be: SigilTorchBackend, t: "STensor", shape: Sequence[int] | None = None) -> int:
    """Device pointer for `t` (zero-copy for vram/uva tiers, staged into scratch otherwise)."""
    h = t._dev
    if h is not None and h.device_ptr:
        return int(h.device_ptr)
    arr = t.data if shape is None else t.data.reshape(tuple(shape))
    return int(be.stage(arr).device_ptr)


# =============================================================================
# Section 3: STensor + autograd engine
# =============================================================================
def _host_view_of(handle: Any, fallback: Any) -> Any:
    """NumPy array aliasing a SigilTensor's host storage (pinned UVA / CPU mirror)."""
    np = _np()
    if handle.tier == "cpu" and handle._host_backing is not None:
        return handle._host_backing
    if handle.tier == "uva" and handle.host_ptr:
        dt = np.dtype(fallback.dtype)
        n = int(handle.nbytes)
        if n == 0:
            return np.zeros(handle.shape, dtype=dt)
        raw = np.ctypeslib.as_array(ctypes.cast(handle.host_ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(n,))
        return raw.view(dt).reshape(handle.shape)
    return fallback


class STensor:
    """SIGIL tensor: NumPy-backed data on a TAURUS tier plus reverse-mode autograd metadata."""

    __array_priority__ = 1000.0

    def __init__(self, data: Any, *, requires_grad: bool = False, dtype: Any = None, tier: str = "cpu") -> None:
        np = _np()
        if isinstance(data, STensor):
            data = data.data
        dt = _resolve_dtype(dtype)
        arr = np.asarray(data, dtype=dt) if dt is not None else np.asarray(data)
        if dt is None:
            if arr.dtype == np.float64 and not isinstance(data, np.ndarray):
                arr = arr.astype(np.float32)
            elif arr.dtype.kind == "i" and arr.dtype != np.int64 and not isinstance(data, np.ndarray):
                arr = arr.astype(np.int64)
        self._data = _contig(arr)
        self.requires_grad: bool = bool(requires_grad)
        if self.requires_grad and self._data.dtype.kind != "f":
            raise TypeError("Only floating point STensors can require gradients")
        self.grad: STensor | None = None
        self._prev: tuple[STensor, ...] = ()
        self._backward: Callable[[Any], tuple[Any, ...]] | None = None
        self._op: str = ""
        self._retain: bool = False
        self.tier: str = "cpu"
        self._dev: Any = None
        if tier != "cpu":
            self._rebind(_check_tier(tier))

    # --- storage / tiers --------------------------------------------------------
    @property
    def data(self) -> Any:
        return self._data

    @data.setter
    def data(self, value: Any) -> None:
        np = _np()
        arr = value.data if isinstance(value, STensor) else np.asarray(value)
        if self.tier == "cpu":
            self._data = _contig(arr)
            return
        self.copy_(arr)

    def copy_(self, value: Any) -> "STensor":
        """In-place copy that preserves the storage tier (and pushes to device for vram)."""
        np = _np()
        arr = value.data if isinstance(value, STensor) else np.asarray(value)
        if tuple(arr.shape) != tuple(self._data.shape):
            raise ValueError(f"copy_ shape mismatch: {arr.shape} vs {self._data.shape}")
        self._data[...] = arr
        self.sync_to_device()
        return self

    def sync_to_device(self) -> None:
        """Push the host mirror of a Tier-1 `vram` tensor to its arena slab."""
        h = self._dev
        if h is not None and h.tier == "vram":
            h.copy_from_numpy(self._data)

    def sync_from_device(self) -> None:
        h = self._dev
        if h is not None and h.tier == "vram":
            self._data[...] = h.to_numpy()

    def _rebind(self, tier: str) -> None:
        """Move this tensor's storage to `tier` in place (identity is preserved)."""
        np = _np()
        tier = _check_tier(tier)
        arr = np.array(self._data, copy=True, order="C")
        if tier == "cpu":
            self._data, self._dev, self.tier = arr, None, "cpu"
            return
        sdt = _NP_TO_SIGIL_DTYPE.get(str(arr.dtype))
        if sdt is None:
            raise TypeError(f"dtype {arr.dtype} cannot live on TAURUS tier {tier!r} (use float32/uint8/int32/int64)")
        arena = get_backend().rt.arena
        if tier == "vram":
            h = arena.alloc_vram(arr.shape, sdt, init_numpy=arr)
        else:
            h = arena.alloc_uva(arr.shape, sdt, init_numpy=arr)
        self._dev = h
        self._data = _host_view_of(h, arr)
        self.tier = tier

    @property
    def physical_tier(self) -> str:
        """Tier actually backing the data (`cpu` when the SIGIL runtime is a CPU mirror)."""
        return self._dev.tier if self._dev is not None else "cpu"

    @property
    def device_ptr(self) -> int:
        return int(self._dev.device_ptr) if self._dev is not None else 0

    def to(self, tier: str) -> "STensor":
        """Differentiable copy onto `tier` (`cpu` | `vram` | `uva`)."""
        tier = _check_tier(tier)
        if tier == self.tier:
            return self
        out = _make(self._data.copy(), (self,), lambda g: (g,), "to")
        out._rebind(tier)
        return out

    def cpu(self) -> "STensor":
        return self.to("cpu")

    # --- metadata ---------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    @property
    def ndim(self) -> int:
        return int(self._data.ndim)

    def dim(self) -> int:
        return self.ndim

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    def numel(self) -> int:
        return int(self._data.size)

    def __len__(self) -> int:
        return int(self._data.shape[0])

    @property
    def is_leaf(self) -> bool:
        return self._backward is None

    def item(self) -> Any:
        return self._data.item()

    def numpy(self) -> Any:
        return self._data

    def tolist(self) -> Any:
        return self._data.tolist()

    def __repr__(self) -> str:
        g = ", requires_grad=True" if self.requires_grad else ""
        t = f", tier={self.tier!r}" if self.tier != "cpu" else ""
        return f"STensor({self._data!r}{t}{g})"

    def __float__(self) -> float:
        return float(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def __int__(self) -> int:
        return int(self._data)

    # --- autograd ---------------------------------------------------------------
    def detach(self) -> "STensor":
        out = STensor.__new__(STensor)
        out._data = self._data
        out.requires_grad = False
        out.grad = None
        out._prev = ()
        out._backward = None
        out._op = "detach"
        out._retain = False
        out.tier = self.tier
        out._dev = self._dev
        return out

    def requires_grad_(self, flag: bool = True) -> "STensor":
        if flag and self._data.dtype.kind != "f":
            raise TypeError("Only floating point STensors can require gradients")
        self.requires_grad = bool(flag)
        return self

    def retain_grad(self) -> None:
        self._retain = True

    def zero_grad(self) -> None:
        self.grad = None

    def backward(self, gradient: Any = None, *, retain_graph: bool = False) -> None:
        """Reverse-mode accumulation over the topologically sorted graph rooted here."""
        np = _np()
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if gradient is None:
            if self._data.size != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            g0 = np.ones_like(self._data)
        else:
            g0 = np.asarray(gradient.data if isinstance(gradient, STensor) else gradient, dtype=self._data.dtype)
            g0 = np.broadcast_to(g0, self._data.shape)

        topo: list[STensor] = []
        visited: set[int] = set()
        stack: list[tuple[STensor, bool]] = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for p in node._prev:
                if p.requires_grad and id(p) not in visited:
                    stack.append((p, False))

        grads: dict[int, Any] = {id(self): g0}
        for node in reversed(topo):
            g = grads.pop(id(node), None)
            if g is None:
                continue
            if node._backward is None or node._retain:
                _accumulate_grad(node, g)
                if node._backward is None:
                    continue
            pgs = node._backward(g)
            for p, pg in zip(node._prev, pgs):
                if pg is None or not p.requires_grad:
                    continue
                pg = np.asarray(pg)
                if pg.shape != p._data.shape:
                    pg = _unbroadcast(pg, p._data.shape)
                if pg.dtype != p._data.dtype:
                    pg = pg.astype(p._data.dtype)
                key = id(p)
                grads[key] = grads[key] + pg if key in grads else pg
            if not retain_graph:
                node._prev = ()
                node._backward = None

    # --- operators --------------------------------------------------------------
    def __add__(self, o: Any) -> "STensor":
        return add(self, o)

    def __radd__(self, o: Any) -> "STensor":
        return add(o, self)

    def __sub__(self, o: Any) -> "STensor":
        return sub(self, o)

    def __rsub__(self, o: Any) -> "STensor":
        return sub(o, self)

    def __mul__(self, o: Any) -> "STensor":
        return mul(self, o)

    def __rmul__(self, o: Any) -> "STensor":
        return mul(o, self)

    def __truediv__(self, o: Any) -> "STensor":
        return div(self, o)

    def __rtruediv__(self, o: Any) -> "STensor":
        return div(o, self)

    def __matmul__(self, o: Any) -> "STensor":
        return matmul(self, o)

    def __rmatmul__(self, o: Any) -> "STensor":
        return matmul(o, self)

    def __neg__(self) -> "STensor":
        return neg(self)

    def __pow__(self, p: Any) -> "STensor":
        return pow(self, p)

    def __getitem__(self, key: Any) -> "STensor":
        return getitem(self, key)

    def __eq__(self, o: Any) -> Any:  # type: ignore[override]
        return STensor(self._data == _raw(o))

    def __ne__(self, o: Any) -> Any:  # type: ignore[override]
        return STensor(self._data != _raw(o))

    def __lt__(self, o: Any) -> "STensor":
        return STensor(self._data < _raw(o))

    def __le__(self, o: Any) -> "STensor":
        return STensor(self._data <= _raw(o))

    def __gt__(self, o: Any) -> "STensor":
        return STensor(self._data > _raw(o))

    def __ge__(self, o: Any) -> "STensor":
        return STensor(self._data >= _raw(o))

    __hash__ = object.__hash__

    def sum(self, dim: Any = None, keepdim: bool = False) -> "STensor":
        return sum_(self, dim, keepdim)

    def mean(self, dim: Any = None, keepdim: bool = False) -> "STensor":
        return mean(self, dim, keepdim)

    def max(self, dim: Any = None, keepdim: bool = False) -> "STensor":
        return amax(self, dim, keepdim)

    def reshape(self, *shape: Any) -> "STensor":
        return reshape(self, *shape)

    def view(self, *shape: Any) -> "STensor":
        return reshape(self, *shape)

    def flatten(self) -> "STensor":
        return reshape(self, -1)

    def transpose(self, dim0: int = -2, dim1: int = -1) -> "STensor":
        return transpose(self, dim0, dim1)

    def permute(self, *dims: Any) -> "STensor":
        return permute(self, *dims)

    @property
    def T(self) -> "STensor":
        return permute(self, *reversed(range(self.ndim)))

    def slice(self, dim: int, start: int | None = None, stop: int | None = None, step: int | None = None) -> "STensor":
        key = [slice(None)] * self.ndim
        key[dim] = slice(start, stop, step)
        return getitem(self, tuple(key))

    def relu(self) -> "STensor":
        return relu(self)

    def silu(self) -> "STensor":
        return silu(self)

    def gelu(self) -> "STensor":
        return gelu(self)

    def sigmoid(self) -> "STensor":
        return sigmoid(self)

    def tanh(self) -> "STensor":
        return tanh(self)

    def exp(self) -> "STensor":
        return exp(self)

    def log(self) -> "STensor":
        return log(self)

    def sqrt(self) -> "STensor":
        return sqrt(self)

    def pow(self, p: Any) -> "STensor":
        return pow(self, p)

    def softmax(self, dim: int = -1) -> "STensor":
        return softmax(self, dim)

    def log_softmax(self, dim: int = -1) -> "STensor":
        return log_softmax(self, dim)

    def argmax(self, dim: int | None = None) -> "STensor":
        return STensor(_np().argmax(self._data, axis=dim))

    def float(self) -> "STensor":
        return astype(self, "float32")

    def double(self) -> "STensor":
        return astype(self, "float64")

    def long(self) -> "STensor":
        return STensor(self._data.astype(_np().int64))


class Parameter(STensor):
    """Leaf tensor registered by `Module` and optimized by `optim`."""

    def __init__(self, data: Any, requires_grad: bool = True, *, dtype: Any = None) -> None:
        np = _np()
        raw = data.data if isinstance(data, STensor) else data
        super().__init__(np.array(raw, copy=True), requires_grad=requires_grad, dtype=dtype)

    def __repr__(self) -> str:
        return "Parameter containing:\n" + super().__repr__()


def _raw(x: Any) -> Any:
    return x.data if isinstance(x, STensor) else x


def _accumulate_grad(node: STensor, g: Any) -> None:
    np = _np()
    if node.grad is None:
        node.grad = STensor(np.array(g, dtype=node._data.dtype, copy=True, order="C"))
    else:
        node.grad._data = node.grad._data + g


def _unbroadcast(g: Any, shape: tuple[int, ...]) -> Any:
    np = _np()
    g = np.asarray(g)
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)


def _as_t(x: Any, like: STensor | None = None) -> STensor:
    np = _np()
    if isinstance(x, STensor):
        return x
    if like is not None and like.dtype.kind == "f":
        return STensor(np.asarray(x, dtype=like.dtype))
    return STensor(x)


def _make(data: Any, parents: tuple[STensor, ...], backward: Callable[[Any], tuple[Any, ...]], op: str) -> STensor:
    rg = _GRAD.enabled and any(p.requires_grad for p in parents)
    out = STensor.__new__(STensor)
    np = _np()
    out._data = np.asarray(data)
    out.requires_grad = rg
    out.grad = None
    out._retain = False
    out.tier = "cpu"
    out._dev = None
    if rg:
        out._prev = parents
        out._backward = backward
        out._op = op
    else:
        out._prev = ()
        out._backward = None
        out._op = op
    return out


def _norm_axes(axis: Any, ndim: int) -> tuple[int, ...] | None:
    if axis is None:
        return None
    if isinstance(axis, (list, tuple)):
        return tuple(sorted(int(a) % ndim for a in axis))
    return (int(axis) % ndim,)


# =============================================================================
# Section 4: Differentiable ops (exact analytical backward passes)
# =============================================================================
def tensor(data: Any, *, requires_grad: bool = False, dtype: Any = None, tier: str = "cpu") -> STensor:
    return STensor(data, requires_grad=requires_grad, dtype=dtype, tier=tier)


def from_numpy(arr: Any, *, requires_grad: bool = False) -> STensor:
    return STensor(_np().asarray(arr), requires_grad=requires_grad)


def zeros(*shape: Any, dtype: Any = "float32", requires_grad: bool = False) -> STensor:
    shp = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return STensor(_np().zeros(shp, dtype=_resolve_dtype(dtype)), requires_grad=requires_grad)


def ones(*shape: Any, dtype: Any = "float32", requires_grad: bool = False) -> STensor:
    shp = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return STensor(_np().ones(shp, dtype=_resolve_dtype(dtype)), requires_grad=requires_grad)


def randn(*shape: Any, dtype: Any = "float32", requires_grad: bool = False) -> STensor:
    shp = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return STensor(_rng().standard_normal(shp).astype(_resolve_dtype(dtype)), requires_grad=requires_grad)


def rand(*shape: Any, dtype: Any = "float32", requires_grad: bool = False) -> STensor:
    shp = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return STensor(_rng().random(shp).astype(_resolve_dtype(dtype)), requires_grad=requires_grad)


def randint(low: int, high: int, shape: Sequence[int]) -> STensor:
    return STensor(_rng().integers(low, high, size=tuple(shape)).astype(_np().int64))


def arange(*args: Any, dtype: Any = "int64") -> STensor:
    return STensor(_np().arange(*args).astype(_resolve_dtype(dtype)))


def astype(x: STensor, dtype: Any) -> STensor:
    dt = _resolve_dtype(dtype)
    src = x.dtype
    return _make(x.data.astype(dt), (x,), lambda g: (g.astype(src),), "astype")


def add(a: Any, b: Any) -> STensor:
    a = _as_t(a, b if isinstance(b, STensor) else None)
    b = _as_t(b, a)
    sa, sb = a.shape, b.shape
    return _make(a.data + b.data, (a, b), lambda g: (_unbroadcast(g, sa), _unbroadcast(g, sb)), "add")


def sub(a: Any, b: Any) -> STensor:
    a = _as_t(a, b if isinstance(b, STensor) else None)
    b = _as_t(b, a)
    sa, sb = a.shape, b.shape
    return _make(a.data - b.data, (a, b), lambda g: (_unbroadcast(g, sa), _unbroadcast(-g, sb)), "sub")


def mul(a: Any, b: Any) -> STensor:
    a = _as_t(a, b if isinstance(b, STensor) else None)
    b = _as_t(b, a)
    A, B = a.data, b.data
    return _make(A * B, (a, b), lambda g: (_unbroadcast(g * B, A.shape), _unbroadcast(g * A, B.shape)), "mul")


def div(a: Any, b: Any) -> STensor:
    a = _as_t(a, b if isinstance(b, STensor) else None)
    b = _as_t(b, a)
    A, B = a.data, b.data
    return _make(
        A / B,
        (a, b),
        lambda g: (_unbroadcast(g / B, A.shape), _unbroadcast(-g * A / (B * B), B.shape)),
        "div",
    )


def neg(a: STensor) -> STensor:
    return _make(-a.data, (a,), lambda g: (-g,), "neg")


def pow(a: STensor, p: Any) -> STensor:  # noqa: A001 - torch-compatible name
    if isinstance(p, STensor):
        A, P = a.data, p.data
        Y = A**P
        np = _np()
        return _make(
            Y,
            (a, p),
            lambda g: (_unbroadcast(g * P * A ** (P - 1), A.shape), _unbroadcast(g * Y * np.log(A), P.shape)),
            "pow",
        )
    pf = float(p)
    A = a.data
    return _make(A**pf, (a,), lambda g: (g * pf * A ** (pf - 1.0),), "pow")


def exp(x: STensor) -> STensor:
    Y = _np().exp(x.data)
    return _make(Y, (x,), lambda g: (g * Y,), "exp")


def log(x: STensor) -> STensor:
    X = x.data
    return _make(_np().log(X), (x,), lambda g: (g / X,), "log")


def sqrt(x: STensor) -> STensor:
    Y = _np().sqrt(x.data)
    return _make(Y, (x,), lambda g: (g * 0.5 / Y,), "sqrt")


def tanh(x: STensor) -> STensor:
    Y = _np().tanh(x.data)
    return _make(Y, (x,), lambda g: (g * (1.0 - Y * Y),), "tanh")


def _sigmoid_np(X: Any) -> Any:
    np = _np()
    return np.exp(-np.logaddexp(np.zeros((), dtype=X.dtype), -X)).astype(X.dtype)


def sigmoid(x: STensor) -> STensor:
    Y = _sigmoid_np(x.data)
    return _make(Y, (x,), lambda g: (g * Y * (1.0 - Y),), "sigmoid")


def relu(x: STensor) -> STensor:
    X = x.data
    return _make(_np().maximum(X, 0), (x,), lambda g: (g * (X > 0),), "relu")


def silu(x: STensor) -> STensor:
    X = x.data
    S = _sigmoid_np(X)
    return _make(X * S, (x,), lambda g: (g * (S * (1.0 + X * (1.0 - S))),), "silu")


_GELU_C = math.sqrt(2.0 / math.pi)


def gelu(x: STensor, approximate: str = "tanh") -> STensor:
    """GELU (tanh approximation, identical to `torch.nn.functional.gelu(approximate='tanh')`)."""
    np = _np()
    X = x.data
    u = _GELU_C * (X + 0.044715 * X**3)
    t = np.tanh(u)
    Y = 0.5 * X * (1.0 + t)

    def bw(g: Any) -> tuple[Any]:
        du = _GELU_C * (1.0 + 3.0 * 0.044715 * X * X)
        return (g * (0.5 * (1.0 + t) + 0.5 * X * (1.0 - t * t) * du),)

    return _make(Y, (x,), bw, "gelu")


def sum_(x: STensor, dim: Any = None, keepdim: bool = False) -> STensor:
    np = _np()
    X = x.data
    axes = _norm_axes(dim, X.ndim)
    Y = np.sum(X, axis=axes, keepdims=keepdim)

    def bw(g: Any) -> tuple[Any]:
        if axes is not None and not keepdim:
            g = np.expand_dims(g, axes)
        return (np.broadcast_to(g, X.shape),)

    return _make(Y, (x,), bw, "sum")


def mean(x: STensor, dim: Any = None, keepdim: bool = False) -> STensor:
    np = _np()
    X = x.data
    axes = _norm_axes(dim, X.ndim)
    count = X.size if axes is None else int(np.prod([X.shape[a] for a in axes]))
    Y = np.mean(X, axis=axes, keepdims=keepdim)

    def bw(g: Any) -> tuple[Any]:
        if axes is not None and not keepdim:
            g = np.expand_dims(g, axes)
        return (np.broadcast_to(g / count, X.shape),)

    return _make(Y, (x,), bw, "mean")


def amax(x: STensor, dim: Any = None, keepdim: bool = False) -> STensor:
    np = _np()
    X = x.data
    axes = _norm_axes(dim, X.ndim)
    Yk = np.max(X, axis=axes, keepdims=True)
    Y = Yk if keepdim else (np.max(X, axis=axes) if axes is not None else Yk.reshape(()))

    def bw(g: Any) -> tuple[Any]:
        mask = (X == Yk).astype(X.dtype)
        mask = mask / np.sum(mask, axis=axes, keepdims=True)
        gk = g if keepdim else (np.expand_dims(g, axes) if axes is not None else np.reshape(g, Yk.shape))
        return (mask * gk,)

    return _make(Y, (x,), bw, "max")


def reshape(x: STensor, *shape: Any) -> STensor:
    shp = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else tuple(shape)
    src = x.shape
    return _make(x.data.reshape(shp), (x,), lambda g: (g.reshape(src),), "reshape")


def transpose(x: STensor, dim0: int = -2, dim1: int = -1) -> STensor:
    np = _np()
    return _make(np.swapaxes(x.data, dim0, dim1), (x,), lambda g: (np.swapaxes(g, dim0, dim1),), "transpose")


def permute(x: STensor, *dims: Any) -> STensor:
    np = _np()
    d = tuple(dims[0]) if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else tuple(dims)
    inv = tuple(np.argsort(d))
    return _make(np.transpose(x.data, d), (x,), lambda g: (np.transpose(g, inv),), "permute")


def getitem(x: STensor, key: Any) -> STensor:
    np = _np()
    if isinstance(key, STensor):
        key = key.data
    elif isinstance(key, tuple):
        key = tuple(k.data if isinstance(k, STensor) else k for k in key)
    X = x.data

    def bw(g: Any) -> tuple[Any]:
        G = np.zeros_like(X)
        np.add.at(G, key, g)
        return (G,)

    return _make(X[key], (x,), bw, "slice")


def cat(tensors: Sequence[STensor], dim: int = 0) -> STensor:
    np = _np()
    ts = tuple(tensors)
    sizes = [t.shape[dim] for t in ts]
    splits = list(np.cumsum(sizes)[:-1])

    def bw(g: Any) -> tuple[Any, ...]:
        return tuple(np.split(g, splits, axis=dim))

    return _make(np.concatenate([t.data for t in ts], axis=dim), ts, bw, "cat")


def stack(tensors: Sequence[STensor], dim: int = 0) -> STensor:
    np = _np()
    ts = tuple(tensors)

    def bw(g: Any) -> tuple[Any, ...]:
        return tuple(np.take(g, i, axis=dim) for i in range(len(ts)))

    return _make(np.stack([t.data for t in ts], axis=dim), ts, bw, "stack")


def repeat_interleave(x: STensor, repeats: int, dim: int) -> STensor:
    np = _np()
    X = x.data
    ax = dim % X.ndim
    r = int(repeats)

    def bw(g: Any) -> tuple[Any]:
        shp = X.shape[:ax] + (X.shape[ax], r) + X.shape[ax + 1 :]
        return (g.reshape(shp).sum(axis=ax + 1),)

    return _make(np.repeat(X, r, axis=ax), (x,), bw, "repeat_interleave")


def masked_fill(x: STensor, mask: Any, value: float) -> STensor:
    np = _np()
    M = np.broadcast_to(np.asarray(_raw(mask), dtype=bool), x.shape)
    Y = np.where(M, np.asarray(value, dtype=x.dtype), x.data)
    return _make(Y, (x,), lambda g: (np.where(M, 0, g),), "masked_fill")


def matmul(a: Any, b: Any) -> STensor:
    np = _np()
    a = _as_t(a, b if isinstance(b, STensor) else None)
    b = _as_t(b, a)
    A, B = a.data, b.data

    def bw(g: Any) -> tuple[Any, Any]:
        a1, b1 = A.ndim == 1, B.ndim == 1
        A2 = A[None, :] if a1 else A
        B2 = B[:, None] if b1 else B
        G = np.asarray(g)
        if a1 and b1:
            G = G.reshape(1, 1)
        elif a1:
            G = np.expand_dims(G, -2)
        elif b1:
            G = np.expand_dims(G, -1)
        ga = G @ np.swapaxes(B2, -1, -2)
        gb = np.swapaxes(A2, -1, -2) @ G
        if a1:
            ga = ga[..., 0, :]
        if b1:
            gb = gb[..., :, 0]
        return _unbroadcast(ga, A.shape), _unbroadcast(gb, B.shape)

    return _make(A @ B, (a, b), bw, "matmul")


def softmax(x: STensor, dim: int = -1) -> STensor:
    np = _np()
    X = x.data
    Z = X - np.max(X, axis=dim, keepdims=True)
    E = np.exp(Z)
    Y = E / np.sum(E, axis=dim, keepdims=True)
    return _make(Y, (x,), lambda g: (Y * (g - np.sum(g * Y, axis=dim, keepdims=True)),), "softmax")


def log_softmax(x: STensor, dim: int = -1) -> STensor:
    np = _np()
    X = x.data
    Z = X - np.max(X, axis=dim, keepdims=True)
    lse = np.log(np.sum(np.exp(Z), axis=dim, keepdims=True))
    Y = Z - lse
    return _make(Y, (x,), lambda g: (g - np.exp(Y) * np.sum(g, axis=dim, keepdims=True),), "log_softmax")


def _rmsnorm_gpu(be: SigilTorchBackend, x: STensor, w: STensor, eps: float) -> Any:
    np = _np()
    d = int(x.shape[-1])
    rows = int(x.data.size // d)
    with be.scratch():
        px = _dev_arg(be, x, (rows, d))
        pw = _dev_arg(be, w)
        y = be.empty((rows, d))
        args = [
            ctypes.c_uint64(px),
            ctypes.c_uint64(pw),
            ctypes.c_uint64(y.device_ptr),
            ctypes.c_uint32(rows),
            ctypes.c_uint32(d),
            ctypes.c_float(float(eps)),
        ]
        be.launch("sgl_torch_rmsnorm", (rows, 1, 1), (32, 1, 1), args)
        out = y.to_numpy()
    return np.ascontiguousarray(out.reshape(x.shape))


def rmsnorm(x: STensor, weight: STensor | None = None, eps: float = 1e-6) -> STensor:
    """`y = x * rsqrt(mean(x^2, -1) + eps) * weight` (fused `sgl_torch_rmsnorm` on GPU tiers)."""
    np = _np()
    X = x.data
    W = weight.data if weight is not None else None
    be = _want_gpu(x, weight) if weight is not None else None
    rstd = 1.0 / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + eps)
    if be is not None and weight is not None:
        Y = _rmsnorm_gpu(be, x, weight, eps)
    else:
        Y = X * rstd * W if W is not None else X * rstd

    def bw(g: Any) -> tuple[Any, ...]:
        gw = g * W if W is not None else g
        gx = rstd * (gw - X * (rstd * rstd) * np.mean(gw * X, axis=-1, keepdims=True))
        if W is None:
            return (gx,)
        gW = np.sum((g * X * rstd).reshape(-1, X.shape[-1]), axis=0)
        return gx, gW

    parents = (x,) if weight is None else (x, weight)
    return _make(Y, parents, bw, "rmsnorm")


def layer_norm(
    x: STensor, normalized_shape: Any = None, weight: STensor | None = None, bias: STensor | None = None, eps: float = 1e-5
) -> STensor:
    """LayerNorm over the last dimension with exact backward."""
    np = _np()
    X = x.data
    d = X.shape[-1]
    mu = np.mean(X, axis=-1, keepdims=True)
    xc = X - mu
    rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps)
    xhat = xc * rstd
    W = weight.data if weight is not None else None
    B = bias.data if bias is not None else None
    Y = xhat
    if W is not None:
        Y = Y * W
    if B is not None:
        Y = Y + B
    parents: list[STensor] = [x]
    if weight is not None:
        parents.append(weight)
    if bias is not None:
        parents.append(bias)

    def bw(g: Any) -> tuple[Any, ...]:
        gx_hat = g * W if W is not None else g
        gx = rstd * (
            gx_hat - np.mean(gx_hat, axis=-1, keepdims=True) - xhat * np.mean(gx_hat * xhat, axis=-1, keepdims=True)
        )
        out: list[Any] = [gx]
        if W is not None:
            out.append(np.sum((g * xhat).reshape(-1, d), axis=0))
        if B is not None:
            out.append(np.sum(g.reshape(-1, d), axis=0))
        return tuple(out)

    return _make(Y, tuple(parents), bw, "layer_norm")


def _swiglu_gpu(be: SigilTorchBackend, g: STensor, u: STensor) -> Any:
    n = int(g.data.size)
    with be.scratch():
        pg = _dev_arg(be, g, (n,))
        pu = _dev_arg(be, u, (n,))
        y = be.empty((n,))
        args = [ctypes.c_uint64(pg), ctypes.c_uint64(pu), ctypes.c_uint64(y.device_ptr), ctypes.c_uint32(n)]
        be.launch("sgl_torch_swiglu", ((n + 255) // 256, 1, 1), (256, 1, 1), args)
        out = y.to_numpy()
    return out.reshape(g.shape)


def swiglu(gate: STensor, up: STensor) -> STensor:
    """`silu(gate) * up` (fused `sgl_torch_swiglu` on GPU)."""
    G, U = gate.data, up.data
    if G.shape != U.shape:
        raise ValueError(f"swiglu shape mismatch {G.shape} vs {U.shape}")
    S = _sigmoid_np(G)
    silu_g = G * S
    be = _want_gpu(gate, up)
    Y = _swiglu_gpu(be, gate, up) if be is not None else silu_g * U

    def bw(g: Any) -> tuple[Any, Any]:
        return g * U * (S * (1.0 + G * (1.0 - S))), g * silu_g

    return _make(Y, (gate, up), bw, "swiglu")


def linear(x: STensor, weight: STensor, bias: STensor | None = None) -> STensor:
    """`y = x @ weight^T + bias` with fused backward (`dx`, `dW`, `db`)."""
    np = _np()
    X, W = x.data, weight.data
    Y = X @ W.T
    if bias is not None:
        Y = Y + bias.data
    parents = (x, weight) if bias is None else (x, weight, bias)

    def bw(g: Any) -> tuple[Any, ...]:
        g2 = g.reshape(-1, W.shape[0])
        gx = g @ W
        gW = g2.T @ X.reshape(-1, W.shape[1])
        if bias is None:
            return gx, gW
        return gx, gW, np.sum(g2, axis=0)

    return _make(Y, parents, bw, "linear")


def _fp8_linear_gpu(
    be: SigilTorchBackend, x: STensor, w_fp8: STensor, scale: STensor, bias: STensor | None
) -> Any:
    k = int(x.shape[-1])
    n = int(w_fp8.shape[0])
    m = int(x.data.size // k)
    with be.scratch():
        px = _dev_arg(be, x, (m, k))
        pw = _dev_arg(be, w_fp8)
        ps = _dev_arg(be, scale)
        pb = _dev_arg(be, bias) if bias is not None else 0
        y = be.empty((m, n))
        args = [
            ctypes.c_uint64(px),
            ctypes.c_uint64(pw),
            ctypes.c_uint64(ps),
            ctypes.c_uint64(pb),
            ctypes.c_uint64(y.device_ptr),
            ctypes.c_uint32(m),
            ctypes.c_uint32(n),
            ctypes.c_uint32(k),
            ctypes.c_uint32(1 if bias is not None else 0),
        ]
        be.launch("sgl_torch_fp8_linear", ((n + 7) // 8, m, 1), (256, 1, 1), args)
        out = y.to_numpy()
    return out.reshape(tuple(x.shape[:-1]) + (n,))


def fp8_linear(
    x: STensor, w_fp8: STensor, scale: STensor, bias: STensor | None = None, *, w_deq: Any = None
) -> STensor:
    """FP8-E4M3 per-row-scaled linear. Weights are frozen; grads flow to `x` and `bias`."""
    np = _np()
    W = w_deq if w_deq is not None else dequantize_fp8_e4m3_per_row(w_fp8.data, scale.data)
    W = W.astype(x.dtype, copy=False)
    be = _want_gpu(x, w_fp8, scale, bias)
    if be is not None and int(x.shape[-1]) % 2 == 0 and int(x.shape[-1]) > 0:
        Y = _fp8_linear_gpu(be, x, w_fp8, scale, bias)
    else:
        Y = x.data @ W.T
        if bias is not None:
            Y = Y + bias.data
    parents = (x,) if bias is None else (x, bias)

    def bw(g: Any) -> tuple[Any, ...]:
        gx = g @ W
        if bias is None:
            return (gx,)
        return gx, np.sum(g.reshape(-1, W.shape[0]), axis=0)

    return _make(Y, parents, bw, "fp8_linear")


def embedding(idx: Any, weight: STensor) -> STensor:
    np = _np()
    I = np.asarray(_raw(idx)).astype(np.int64)
    W = weight.data

    def bw(g: Any) -> tuple[Any]:
        G = np.zeros_like(W)
        np.add.at(G, I.reshape(-1), g.reshape(-1, W.shape[1]))
        return (G,)

    return _make(W[I], (weight,), bw, "embedding")


def rope_cos_sin(seq_len: int, head_dim: int, *, theta: float = 10000.0, offset: int = 0, dtype: Any = "float32") -> tuple[Any, Any]:
    """Half-split (`rotate_half`) RoPE tables of shape `[seq_len, head_dim]`."""
    np = _np()
    if head_dim % 2:
        raise ValueError("RoPE head_dim must be even")
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    pos = np.arange(offset, offset + seq_len, dtype=np.float64)
    ang = np.outer(pos, inv)
    ang = np.concatenate([ang, ang], axis=-1)
    dt = _resolve_dtype(dtype)
    return np.cos(ang).astype(dt), np.sin(ang).astype(dt)


def apply_rope(x: STensor, cos: Any, sin: Any) -> STensor:
    """`y = x * cos + rotate_half(x) * sin` over the last dim, exact transpose backward."""
    np = _np()
    X = x.data
    C = np.asarray(cos, dtype=X.dtype)
    S = np.asarray(sin, dtype=X.dtype)
    h = X.shape[-1] // 2

    def rot(z: Any) -> Any:
        return np.concatenate([-z[..., h:], z[..., :h]], axis=-1)

    def rot_t(z: Any) -> Any:
        return np.concatenate([z[..., h:], -z[..., :h]], axis=-1)

    Y = X * C + rot(X) * S
    return _make(Y, (x,), lambda g: (g * C + rot_t(g * S),), "rope")


def dropout(x: STensor, p: float = 0.5, training: bool = True) -> STensor:
    if not training or p <= 0.0:
        return x
    np = _np()
    keep = (_rng().random(x.shape) >= p).astype(x.dtype) / (1.0 - p)
    return _make(x.data * keep, (x,), lambda g: (g * keep,), "dropout")


def scaled_dot_product_attention(
    q: STensor,
    k: STensor,
    v: STensor,
    attn_mask: Any = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = True,
) -> STensor:
    """softmax(q k^T * scale + mask) v, with causal masking and GQA head broadcasting."""
    np = _np()
    if enable_gqa and q.ndim >= 3 and k.shape[-3] != q.shape[-3]:
        hq, hkv = q.shape[-3], k.shape[-3]
        if hq % hkv:
            raise ValueError(f"GQA requires q heads ({hq}) divisible by kv heads ({hkv})")
        rep = hq // hkv
        k = repeat_interleave(k, rep, -3)
        v = repeat_interleave(v, rep, -3)
    d = q.shape[-1]
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(d)
    scores = matmul(q, transpose(k, -2, -1)) * sc
    tq, tk = scores.shape[-2], scores.shape[-1]
    if is_causal:
        causal = np.triu(np.ones((tq, tk), dtype=bool), k=1 + (tk - tq))
        scores = masked_fill(scores, causal, -1e9)
    if attn_mask is not None:
        m = _raw(attn_mask)
        m = np.asarray(m)
        if m.dtype == bool:
            scores = masked_fill(scores, ~m, -1e9)
        else:
            scores = scores + STensor(m.astype(scores.dtype))
    attn = softmax(scores, -1)
    if dropout_p > 0.0:
        attn = dropout(attn, dropout_p, True)
    return matmul(attn, v)


def cross_entropy(
    logits: STensor,
    target: Any,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> STensor:
    """Numerically stable fused log-softmax + NLL over the last dim (`[..., C]` vs `[...]`)."""
    np = _np()
    L = logits.data
    C = L.shape[-1]
    L2 = L.reshape(-1, C)
    T = np.asarray(_raw(target)).astype(np.int64).reshape(-1)
    if T.shape[0] != L2.shape[0]:
        raise ValueError(f"cross_entropy target size {T.shape[0]} != logits rows {L2.shape[0]}")
    valid = T != ignore_index
    Tc = np.where(valid, T, 0)
    Z = L2 - np.max(L2, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(Z), axis=1, keepdims=True))
    logp = Z - lse
    rows = np.arange(L2.shape[0])
    nll = -logp[rows, Tc]
    ls = float(label_smoothing)
    per = (1.0 - ls) * nll + ls * (-np.mean(logp, axis=1)) if ls > 0.0 else nll
    per = np.where(valid, per, 0.0).astype(L.dtype)
    n_valid = max(1, int(np.sum(valid)))
    if reduction == "mean":
        Y = np.asarray(np.sum(per) / n_valid, dtype=L.dtype)
    elif reduction == "sum":
        Y = np.asarray(np.sum(per), dtype=L.dtype)
    elif reduction == "none":
        Y = per.reshape(L.shape[:-1])
    else:
        raise ValueError(f"Unknown reduction {reduction!r}")

    def bw(g: Any) -> tuple[Any]:
        P = np.exp(logp)
        tgt = np.zeros_like(P)
        tgt[rows, Tc] = 1.0 - ls
        if ls > 0.0:
            tgt += ls / C
        G = (P - tgt) * valid[:, None]
        if reduction == "mean":
            G = G * (np.asarray(g) / n_valid)
        elif reduction == "sum":
            G = G * np.asarray(g)
        else:
            G = G * np.asarray(g).reshape(-1, 1)
        return (G.reshape(L.shape),)

    return _make(Y, (logits,), bw, "cross_entropy")


def mse_loss(input: STensor, target: Any, reduction: str = "mean") -> STensor:  # noqa: A002
    t = _as_t(target, input)
    d = sub(input, t.detach())
    sq = mul(d, d)
    if reduction == "mean":
        return mean(sq)
    if reduction == "sum":
        return sum_(sq)
    return sq


def rms_norm(x: STensor, normalized_shape: Any = None, weight: STensor | None = None, eps: float = 1e-6) -> STensor:
    return rmsnorm(x, weight, eps)


F = types.SimpleNamespace(
    linear=linear,
    fp8_linear=fp8_linear,
    relu=relu,
    silu=silu,
    gelu=gelu,
    sigmoid=sigmoid,
    tanh=tanh,
    softmax=softmax,
    log_softmax=log_softmax,
    rmsnorm=rmsnorm,
    rms_norm=rms_norm,
    layer_norm=layer_norm,
    swiglu=swiglu,
    embedding=embedding,
    dropout=dropout,
    cross_entropy=cross_entropy,
    mse_loss=mse_loss,
    scaled_dot_product_attention=scaled_dot_product_attention,
    apply_rope=apply_rope,
)


# =============================================================================
# Section 5: nn.Module and layers
# =============================================================================
class Module:
    """torch-ergonomic module base: parameter/buffer/submodule registration + tier moves."""

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_parameters") is None:
            raise AttributeError("Module.__init__() must be called before assigning attributes")
        if isinstance(value, Parameter):
            self._buffers.pop(name, None)
            self._modules.pop(name, None)
            self.__dict__.pop(name, None)
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._parameters.pop(name, None)
            self._buffers.pop(name, None)
            self.__dict__.pop(name, None)
            self._modules[name] = value
        elif name in self._buffers:
            self._buffers[name] = value
        else:
            if name in self._parameters or name in self._modules:
                raise TypeError(f"cannot assign {type(value).__name__} to registered {name!r}")
            object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        for dname in ("_parameters", "_buffers", "_modules"):
            d = self.__dict__.get(dname)
            if d is not None and name in d:
                return d[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        for d in (self._parameters, self._buffers, self._modules):
            if name in d:
                del d[name]
                return
        object.__delattr__(self, name)

    def register_buffer(self, name: str, value: STensor | None) -> None:
        self.__dict__.pop(name, None)
        self._buffers[name] = value

    def register_parameter(self, name: str, value: Parameter | None) -> None:
        if value is None:
            self._parameters.pop(name, None)
        else:
            self._parameters[name] = value

    def add_module(self, name: str, module: "Module") -> None:
        self._modules[name] = module

    # --- traversal ---------------------------------------------------------------
    def named_modules(self, prefix: str = "", _memo: set[int] | None = None) -> Iterator[tuple[str, "Module"]]:
        """Depth-first pre-order traversal (same order as `torch.nn.Module.named_modules`)."""
        memo = set() if _memo is None else _memo
        if id(self) in memo:
            return
        memo.add(id(self))
        yield prefix, self
        for cname, child in self._modules.items():
            yield from child.named_modules(f"{prefix}.{cname}" if prefix else cname, memo)

    def modules(self) -> Iterator["Module"]:
        for _, m in self.named_modules():
            yield m

    def children(self) -> Iterator["Module"]:
        yield from self._modules.values()

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Parameter]]:
        seen: set[int] = set()
        mods = self.named_modules(prefix) if recurse else iter([(prefix, self)])
        for mname, mod in mods:
            for pname, p in mod._parameters.items():
                if p is None or id(p) in seen:
                    continue
                seen.add(id(p))
                yield (f"{mname}.{pname}" if mname else pname), p

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        for _, p in self.named_parameters(recurse=recurse):
            yield p

    def named_buffers(self, prefix: str = "") -> Iterator[tuple[str, STensor]]:
        for mname, mod in self.named_modules(prefix):
            for bname, b in mod._buffers.items():
                if b is not None:
                    yield (f"{mname}.{bname}" if mname else bname), b

    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    # --- state -------------------------------------------------------------------
    def state_dict(self) -> dict[str, STensor]:
        out: dict[str, STensor] = {}
        for name, p in self.named_parameters():
            out[name] = STensor(p.data.copy())
        for name, b in self.named_buffers():
            out[name] = STensor(b.data.copy())
        return out

    def load_state_dict(self, state: Mapping[str, Any], strict: bool = True) -> tuple[list[str], list[str]]:
        np = _np()
        targets: dict[str, STensor] = dict(self.named_parameters())
        targets.update(dict(self.named_buffers()))
        missing = [k for k in targets if k not in state]
        unexpected = [k for k in state if k not in targets]
        if strict and (missing or unexpected):
            raise KeyError(f"load_state_dict mismatch: missing={missing}, unexpected={unexpected}")
        for name, t in targets.items():
            if name not in state:
                continue
            arr = np.asarray(_raw(state[name]))
            if tuple(arr.shape) != t.shape:
                raise ValueError(f"Shape mismatch for {name}: checkpoint {arr.shape} vs model {t.shape}")
            t.copy_(arr.astype(t.dtype, copy=False))
        for m in self.modules():
            m._on_state_change()
        return missing, unexpected

    def _on_state_change(self) -> None:
        """Hook for modules that cache derived tensors (e.g. FP8 dequant caches)."""

    # --- tiers / dtypes / modes ----------------------------------------------------
    def to(self, tier: str) -> "Module":
        """Move every parameter and buffer to `tier` in place (`cpu` | `vram` | `uva`)."""
        tier = _check_tier(tier)
        for t in list(self.parameters()) + [b for _, b in self.named_buffers()]:
            if t.tier != tier:
                t._rebind(tier)
        for m in self.modules():
            m._on_state_change()
        return self

    def _cast(self, dtype: str) -> "Module":
        np = _np()
        dt = _resolve_dtype(dtype)
        for t in list(self.parameters()) + [b for _, b in self.named_buffers()]:
            if t.dtype.kind != "f" or t.dtype == dt:
                continue
            if t.tier != "cpu":
                raise RuntimeError("dtype casts are only supported on cpu-tier modules")
            t._data = _contig(t._data.astype(dt))
            t.grad = None
        for m in self.modules():
            m._on_state_change()
        return self

    def double(self) -> "Module":
        return self._cast("float64")

    def float(self) -> "Module":
        return self._cast("float32")

    def train(self, mode: bool = True) -> "Module":
        for m in self.modules():
            object.__setattr__(m, "training", bool(mode))
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        np = _np()
        for p in self.parameters():
            if set_to_none or p.grad is None:
                p.grad = None
            else:
                p.grad._data = np.zeros_like(p.grad._data)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__}({self.extra_repr()}"]
        for name, m in self._modules.items():
            sub_lines = repr(m).split("\n")
            lines.append(f"  ({name}): " + "\n  ".join(sub_lines))
        return "\n".join(lines) + ")"


def _uniform(shape: Sequence[int], bound: float, dtype: Any) -> Any:
    return _rng().uniform(-bound, bound, size=tuple(shape)).astype(_resolve_dtype(dtype))


class Linear(Module):
    """`y = x W^T + b` with FP32 weights or frozen FP8-E4M3 per-row weights (UVA-friendly)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        fp8: bool = False,
        weight_tier: str = "cpu",
        dtype: Any = "float32",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fp8 = False
        self._w_deq: Any = None
        bound = 1.0 / math.sqrt(max(1, self.in_features))
        self.weight = Parameter(_uniform((self.out_features, self.in_features), bound, dtype))
        if bias:
            self.bias = Parameter(_uniform((self.out_features,), bound, dtype))
        else:
            self.register_parameter("bias", None)
            object.__setattr__(self, "bias", None)
        if fp8:
            self.quantize_fp8_(tier=weight_tier)
        elif weight_tier != "cpu":
            self.weight._rebind(weight_tier)

    def quantize_fp8_(self, *, tier: str = "uva") -> "Linear":
        """Freeze the weight as OCP FP8-E4M3 codes + per-row FP32 scales on `tier`."""
        np = _np()
        if self.fp8:
            return self
        w = np.asarray(self.weight.data, dtype=np.float32)
        codes, scales = quantize_fp8_e4m3_per_row(w)
        del self._parameters["weight"]
        self.register_buffer("weight_fp8", STensor(codes, tier=tier))
        self.register_buffer("weight_scale", STensor(scales.astype(np.float32), tier=tier))
        self.fp8 = True
        self._w_deq = None
        return self

    def _on_state_change(self) -> None:
        self._w_deq = None

    def dequantized_weight(self) -> Any:
        if not self.fp8:
            return self.weight.data
        if self._w_deq is None:
            self._w_deq = dequantize_fp8_e4m3_per_row(self.weight_fp8.data, self.weight_scale.data)
        return self._w_deq

    def forward(self, x: STensor) -> STensor:
        b = self._parameters.get("bias")
        if self.fp8:
            return fp8_linear(x, self.weight_fp8, self.weight_scale, b, w_deq=self.dequantized_weight())
        return linear(x, self.weight, b)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, fp8={self.fp8}"


class RMSNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, dtype: Any = "float32") -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = Parameter(_np().ones((self.dim,), dtype=_resolve_dtype(dtype)))

    def forward(self, x: STensor) -> STensor:
        return rmsnorm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"{self.dim}, eps={self.eps}"


class LayerNorm(Module):
    def __init__(self, dim: int, eps: float = 1e-5, *, dtype: Any = "float32") -> None:
        super().__init__()
        np = _np()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = Parameter(np.ones((self.dim,), dtype=_resolve_dtype(dtype)))
        self.bias = Parameter(np.zeros((self.dim,), dtype=_resolve_dtype(dtype)))

    def forward(self, x: STensor) -> STensor:
        return layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, *, std: float = 1.0, dtype: Any = "float32") -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        w = _rng().standard_normal((self.num_embeddings, self.embedding_dim)) * float(std)
        self.weight = Parameter(w.astype(_resolve_dtype(dtype)))

    def forward(self, idx: Any) -> STensor:
        return embedding(idx, self.weight)

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}"


class SwiGLU(Module):
    """`down(silu(gate(x)) * up(x))` with the fused `sgl_torch_swiglu` activation."""

    def __init__(self, dim: int, hidden: int, *, bias: bool = False, fp8: bool = False, weight_tier: str = "cpu", dtype: Any = "float32") -> None:
        super().__init__()
        kw = {"bias": bias, "fp8": fp8, "weight_tier": weight_tier, "dtype": dtype}
        self.gate = Linear(dim, hidden, **kw)
        self.up = Linear(dim, hidden, **kw)
        self.down = Linear(hidden, dim, **kw)

    def forward(self, x: STensor) -> STensor:
        return self.down(swiglu(self.gate(x), self.up(x)))


class Sequential(Module):
    def __init__(self, *mods: Module) -> None:
        super().__init__()
        for i, m in enumerate(mods):
            self.add_module(str(i), m)

    def forward(self, x: Any) -> Any:
        for m in self._modules.values():
            x = m(x)
        return x

    def __getitem__(self, i: int) -> Module:
        return list(self._modules.values())[i]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())


class ModuleList(Module):
    def __init__(self, mods: Iterable[Module] = ()) -> None:
        super().__init__()
        for m in mods:
            self.append(m)

    def append(self, m: Module) -> None:
        self.add_module(str(len(self._modules)), m)

    def __getitem__(self, i: int) -> Module:
        return list(self._modules.values())[i]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())


class MultiHeadAttention(Module):
    """Causal multi-head attention with grouped-query KV heads (GQA) and RoPE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        *,
        rope_theta: float = 10000.0,
        causal: bool = True,
        bias: bool = False,
        fp8: bool = False,
        weight_tier: str = "cpu",
        dtype: Any = "float32",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads or n_heads)
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.head_dim = self.d_model // self.n_heads
        self.rope_theta = float(rope_theta)
        self.causal = bool(causal)
        kw = {"bias": bias, "fp8": fp8, "weight_tier": weight_tier, "dtype": dtype}
        kv_dim = self.n_kv_heads * self.head_dim
        self.wq = Linear(self.d_model, self.d_model, **kw)
        self.wk = Linear(self.d_model, kv_dim, **kw)
        self.wv = Linear(self.d_model, kv_dim, **kw)
        self.wo = Linear(self.d_model, self.d_model, **kw)
        self._rope_cache: dict[tuple[int, int, str], tuple[Any, Any]] = {}

    def _rope(self, t: int, offset: int, dtype: Any) -> tuple[Any, Any]:
        key = (t, offset, str(dtype))
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_cos_sin(t, self.head_dim, theta=self.rope_theta, offset=offset, dtype=str(dtype))
        return self._rope_cache[key]

    def forward(self, x: STensor, *, start_pos: int = 0, attn_mask: Any = None) -> STensor:
        b, t, c = x.shape
        hd = self.head_dim
        q = transpose(reshape(self.wq(x), b, t, self.n_heads, hd), 1, 2)
        k = transpose(reshape(self.wk(x), b, t, self.n_kv_heads, hd), 1, 2)
        v = transpose(reshape(self.wv(x), b, t, self.n_kv_heads, hd), 1, 2)
        cos, sin = self._rope(t, start_pos, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        o = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=self.causal)
        o = reshape(transpose(o, 1, 2), b, t, c)
        return self.wo(o)

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}"


class TransformerBlock(Module):
    """Pre-norm block: `x + attn(rmsnorm(x))` then `h + swiglu_mlp(rmsnorm(h))`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int | None = None,
        ffn_hidden: int | None = None,
        *,
        eps: float = 1e-6,
        rope_theta: float = 10000.0,
        causal: bool = True,
        fp8: bool = False,
        weight_tier: str = "cpu",
        dtype: Any = "float32",
    ) -> None:
        super().__init__()
        hidden = int(ffn_hidden or 4 * d_model)
        self.attn_norm = RMSNorm(d_model, eps, dtype=dtype)
        self.attn = MultiHeadAttention(
            d_model, n_heads, n_kv_heads, rope_theta=rope_theta, causal=causal, fp8=fp8, weight_tier=weight_tier, dtype=dtype
        )
        self.mlp_norm = RMSNorm(d_model, eps, dtype=dtype)
        self.mlp = SwiGLU(d_model, hidden, fp8=fp8, weight_tier=weight_tier, dtype=dtype)

    def forward(self, x: STensor, *, start_pos: int = 0) -> STensor:
        h = x + self.attn(self.attn_norm(x), start_pos=start_pos)
        return h + self.mlp(self.mlp_norm(h))


def clip_grad_norm_(parameters: Iterable[STensor], max_norm: float) -> float:
    """Scale all grads in place so their global L2 norm is at most `max_norm`."""
    np = _np()
    ps = [p for p in parameters if p.grad is not None]
    total = math.sqrt(sum(float(np.sum(np.square(p.grad.data, dtype=np.float64))) for p in ps))
    coef = float(max_norm) / (total + 1e-6)
    if coef < 1.0:
        for p in ps:
            p.grad._data = p.grad._data * coef
    return total


nn = types.SimpleNamespace(
    Module=Module,
    Parameter=Parameter,
    Linear=Linear,
    RMSNorm=RMSNorm,
    LayerNorm=LayerNorm,
    Embedding=Embedding,
    SwiGLU=SwiGLU,
    Sequential=Sequential,
    ModuleList=ModuleList,
    MultiHeadAttention=MultiHeadAttention,
    TransformerBlock=TransformerBlock,
    functional=F,
    utils=types.SimpleNamespace(clip_grad_norm_=clip_grad_norm_),
)


# =============================================================================
# Section 6: Optimizers
# =============================================================================
class Optimizer:
    def __init__(self, params: Iterable[STensor], defaults: dict[str, Any]) -> None:
        self.params: list[STensor] = [p for p in params]
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
        self.defaults = dict(defaults)
        self.state: dict[int, dict[str, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        np = _np()
        for p in self.params:
            if set_to_none or p.grad is None:
                p.grad = None
            else:
                p.grad._data = np.zeros_like(p.grad._data)

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params: Iterable[STensor], lr: float = 1e-2, momentum: float = 0.0, weight_decay: float = 0.0) -> None:
        super().__init__(params, {"lr": lr, "momentum": momentum, "weight_decay": weight_decay})

    @no_grad()
    def step(self) -> None:
        np = _np()
        lr, mom, wd = self.defaults["lr"], self.defaults["momentum"], self.defaults["weight_decay"]
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.data
            if wd:
                g = g + wd * p.data
            if mom:
                st = self.state.setdefault(id(p), {"buf": np.zeros_like(p.data)})
                st["buf"] = mom * st["buf"] + g
                g = st["buf"]
            p._data -= (lr * g).astype(p.dtype)
            p.sync_to_device()


class AdamW(Optimizer):
    """AdamW: decoupled weight decay, bias correction, optional global-norm grad clipping.

    Parameters on `vram` / `uva` tiers are updated in place on the GPU by the fused
    `sgl_torch_adamw_step` SIGIL kernel (state `m`, `v` live on the same tier); everything
    else uses the bit-for-bit equivalent NumPy update.
    """

    def __init__(
        self,
        params: Iterable[STensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        max_grad_norm: float | None = None,
    ) -> None:
        super().__init__(
            params,
            {"lr": lr, "betas": tuple(betas), "eps": eps, "weight_decay": weight_decay, "max_grad_norm": max_grad_norm},
        )
        self.step_count = 0
        self.last_grad_norm: float = 0.0
        self.gpu_steps = 0
        self.cpu_steps = 0

    def _grad_scale(self) -> float:
        np = _np()
        mx = self.defaults["max_grad_norm"]
        total = math.sqrt(
            sum(float(np.sum(np.square(p.grad.data, dtype=np.float64))) for p in self.params if p.grad is not None)
        )
        self.last_grad_norm = total
        if mx is None:
            return 1.0
        coef = float(mx) / (total + 1e-6)
        return min(1.0, coef)

    @no_grad()
    def step(self) -> None:
        np = _np()
        self.step_count += 1
        t = self.step_count
        lr = float(self.defaults["lr"])
        b1, b2 = (float(b) for b in self.defaults["betas"])
        eps = float(self.defaults["eps"])
        wd = float(self.defaults["weight_decay"])
        bc1 = 1.0 - b1**t
        bc2 = 1.0 - b2**t
        gscale = self._grad_scale()
        for p in self.params:
            if p.grad is None:
                continue
            be = _want_gpu(p) if p.tier != "cpu" else None
            if be is not None and p.dtype == np.float32:
                self._step_gpu(be, p, lr, b1, b2, eps, wd, bc1, bc2, gscale)
                continue
            st = self.state.get(id(p))
            if st is None:
                st = {"m": np.zeros_like(p.data), "v": np.zeros_like(p.data)}
                self.state[id(p)] = st
            dt = p.dtype.type
            g = (p.grad.data * dt(gscale)).astype(p.dtype)
            pd = p._data
            pd -= (dt(lr) * dt(wd)) * pd
            st["m"] = dt(b1) * st["m"] + dt(1.0 - b1) * g
            st["v"] = dt(b2) * st["v"] + dt(1.0 - b2) * (g * g)
            mhat = st["m"] / dt(bc1)
            denom = np.sqrt(st["v"] / dt(bc2)) + dt(eps)
            pd -= (mhat / denom) * dt(lr)
            p.sync_to_device()
            self.cpu_steps += 1

    def _step_gpu(
        self,
        be: SigilTorchBackend,
        p: STensor,
        lr: float,
        b1: float,
        b2: float,
        eps: float,
        wd: float,
        bc1: float,
        bc2: float,
        gscale: float,
    ) -> None:
        np = _np()
        st = self.state.get(id(p))
        if st is None:
            z = np.zeros(p.shape, dtype=np.float32)
            m = STensor(z, tier=p.tier)
            v = STensor(z.copy(), tier=p.tier)
            st = {"m": m, "v": v, "gpu": True}
            self.state[id(p)] = st
        n = int(p.numel())
        with be.scratch():
            gdev = be.stage(np.ascontiguousarray(p.grad.data, dtype=np.float32))
            args = [
                ctypes.c_uint64(p.device_ptr),
                ctypes.c_uint64(gdev.device_ptr),
                ctypes.c_uint64(st["m"].device_ptr),
                ctypes.c_uint64(st["v"].device_ptr),
                ctypes.c_uint32(n),
                ctypes.c_float(lr),
                ctypes.c_float(b1),
                ctypes.c_float(b2),
                ctypes.c_float(eps),
                ctypes.c_float(wd),
                ctypes.c_float(bc1),
                ctypes.c_float(bc2),
                ctypes.c_float(gscale),
            ]
            be.launch("sgl_torch_adamw_step", ((n + 255) // 256, 1, 1), (256, 1, 1), args)
        p.sync_from_device()
        st["m"].sync_from_device()
        st["v"].sync_from_device()
        self.gpu_steps += 1


optim = types.SimpleNamespace(Optimizer=Optimizer, SGD=SGD, AdamW=AdamW)


# =============================================================================
# Section 7: `.safetensors` via TaurusZeroCopySafetensorsLoader
# =============================================================================
def _state_arrays(obj: Any) -> dict[str, Any]:
    np = _np()
    sd = obj.state_dict() if isinstance(obj, Module) else dict(obj)
    out: dict[str, Any] = {}
    for k, v in sd.items():
        arr = np.ascontiguousarray(_raw(v))
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        elif arr.dtype == np.int64:
            arr = arr.astype(np.int32)
        out[k] = arr
    return out


def save_safetensors(obj: Module | Mapping[str, Any], path: str | Path) -> int:
    """Write a module's `state_dict()` (or a name->tensor mapping) as `.safetensors`."""
    from .taurus_deep_math_runtime import TaurusZeroCopySafetensorsLoader

    return int(TaurusZeroCopySafetensorsLoader.write_safetensors(path, _state_arrays(obj)))


def load_safetensors(path: str | Path, *, tier: str = "cpu") -> dict[str, STensor]:
    """Stream a `.safetensors` file through TAURUS into `STensor`s on `tier`.

    `uva` keeps the returned tensors aliased to the pinned Tier-2 slabs the loader filled
    (zero extra copies); `vram` keeps the Tier-1 slab handles; `cpu` copies to NumPy.
    """
    from .taurus_deep_math_runtime import TaurusZeroCopySafetensorsLoader

    np = _np()
    tier = _check_tier(tier)
    be = get_backend()
    handles = TaurusZeroCopySafetensorsLoader.load_into_taurus(path, be.rt, tier="vram" if tier == "vram" else "uva")
    out: dict[str, STensor] = {}
    for name, h in handles.items():
        host = h.to_numpy()
        if tier == "cpu":
            out[name] = STensor(np.array(host, copy=True))
            continue
        t = STensor(np.array(host, copy=True))
        t._dev = h
        t._data = _host_view_of(h, host if h.tier != "vram" else np.array(host, copy=True))
        t.tier = tier
        out[name] = t
    return out


# =============================================================================
# Section 8: Numerical gradient check
# =============================================================================
def gradcheck(
    fn: Callable[..., STensor],
    inputs: Sequence[STensor],
    *,
    eps: float = 1e-6,
    max_checks_per_input: int | None = None,
    seed: int = 0,
) -> float:
    """Return the max |analytic - central-difference| gradient error over `inputs`.

    `fn(*inputs)` must return a scalar STensor. Use float64 inputs for tight tolerances.
    """
    np = _np()
    for t in inputs:
        t.grad = None
    out = fn(*inputs)
    out.backward()
    analytic = [t.grad.data.copy() if t.grad is not None else np.zeros_like(t.data) for t in inputs]
    rng = np.random.default_rng(seed)
    max_err = 0.0
    with no_grad():
        for t, ana in zip(inputs, analytic):
            flat = t._data.reshape(-1)
            if not np.shares_memory(flat, t._data):
                raise ValueError("gradcheck inputs must be C-contiguous leaf tensors")
            n = flat.size
            if max_checks_per_input is not None and n > max_checks_per_input:
                idxs = rng.choice(n, size=max_checks_per_input, replace=False)
            else:
                idxs = range(n)
            ana_flat = ana.reshape(-1)
            for i in idxs:
                orig = flat[i]
                flat[i] = orig + eps
                fp = float(fn(*inputs).data)
                flat[i] = orig - eps
                fm = float(fn(*inputs).data)
                flat[i] = orig
                num = (fp - fm) / (2.0 * eps)
                max_err = max(max_err, abs(num - float(ana_flat[i])))
    return max_err


# =============================================================================
# Section 9: Self-test / telemetry CLI
# =============================================================================
def selftest(*, steps: int = 60, verbose: bool = True) -> dict[str, Any]:
    """Run a tiny end-to-end check (GPU-fused when available) and return telemetry JSON."""
    np = _np()
    manual_seed(7)
    be = get_backend()
    report: dict[str, Any] = {"gpu_active": be.gpu, "arch": be.arch, "device": be.rt.driver.device_name}
    if be.gpu:
        be.ensure_kernels()
    x = randn(64, 256)
    w = Parameter(_np().ones(256, dtype=np.float32) + 0.1 * randn(256).data)
    ref = rmsnorm(x, w)
    with gpu_fusion(be.gpu):
        out = rmsnorm(x, w)
    report["rmsnorm_max_abs_err"] = float(np.max(np.abs(out.data - ref.data)))
    lin = Linear(256, 512, fp8=True, weight_tier="uva")
    with gpu_fusion(be.gpu):
        y = lin(x)
    yref = x.data @ lin.dequantized_weight().T + lin.bias.data
    report["fp8_linear_max_rel_err"] = float(np.max(np.abs(y.data - yref)) / (np.max(np.abs(yref)) + 1e-12))
    report["telemetry"] = be.telemetry()
    report["torch_loaded"] = "torch" in sys.modules
    if verbose:
        print(json.dumps(report, indent=2, default=str))
    return report


__all__ = [
    "AdamW",
    "Embedding",
    "F",
    "LayerNorm",
    "Linear",
    "Module",
    "ModuleList",
    "MultiHeadAttention",
    "Parameter",
    "RMSNorm",
    "SGD",
    "SIGIL_TORCH_SOURCES",
    "SIGIL_TORCH_VERSION",
    "STensor",
    "Sequential",
    "SigilTorchBackend",
    "SwiGLU",
    "TIERS",
    "TransformerBlock",
    "apply_rope",
    "arange",
    "backend_telemetry",
    "cat",
    "clip_grad_norm_",
    "close_backend",
    "compile_sigil_torch_kernels",
    "configure_backend",
    "cross_entropy",
    "emit_sigil_torch_ptx",
    "enable_grad",
    "from_numpy",
    "get_backend",
    "gpu_available",
    "gpu_fusion",
    "gradcheck",
    "is_grad_enabled",
    "load_safetensors",
    "manual_seed",
    "nn",
    "no_grad",
    "ones",
    "optim",
    "rand",
    "randint",
    "randn",
    "rope_cos_sin",
    "save_safetensors",
    "selftest",
    "sigil_torch_program_info",
    "stack",
    "tensor",
    "zeros",
]


if __name__ == "__main__":
    selftest()
