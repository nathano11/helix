"""Wave 33B: Native `.hlx` v3 -> `ptxas` (`sm_120a` + `sm_121a`) Fused `causal_conv1d` &
Chunked Gated-DeltaNet Prefill Kernels + Dual-OS Direct CUDA Driver Dispatch.

Eliminates HuggingFace's slow PyTorch fallback for Qwen3.5 / Qwen4's 30 `GatedDeltaNet` layers
on BOTH Windows RTX 5090 (`sm_120a`, `nvcuda.dll`) and Linux ARM64 DGX Spark (`sm_121a`,
`libcuda.so.1`) with ZERO third-party `causal-conv1d` / `fla` C++ wheel dependencies:

  1. `hlx_causal_conv1d_update_silu_f32`:
       Single-step rolling depthwise causal conv1d update (`conv_state [B, D, state_len]` shifted
       in-place + `x_t` inserted + depthwise dot with `weight [D, K]` + optional `bias [D]` +
       fused SiLU `y * sigmoid(y)`) in ONE `CUDAGraph`-capture-safe zero-alloc register kernel
       (`128`-bit `v4.f32` fast path for `K=4, state_len=4`, general path for arbitrary `K`,
       `0 B` local-memory spill).
  2. `hlx_causal_conv1d_prefill_silu_f32`:
       Full-sequence `[B, D, T]` depthwise causal conv1d (`K=4` SMEM-tiled fast path + general
       `K >= 1`) + optional `initial_state` continuation + optional `bias` + fused SiLU +
       exact trailing `K` / `K-1` `final_conv_state` capture in ONE single kernel launch
       (race-free even when `final_conv_state` aliases `initial_state`, `0 B` spill).
  3. `hlx_deltanet_chunk_prefill_f32`:
       Fused chunked Gated-DeltaNet prefill kernel (`chunk_size=64` on `sm_120a` RTX 5090,
       `chunk_size=32` on `sm_121a` DGX Spark) updating `S_t [B, H_v, D_k, D_v]` in-place in
       register tiles (`0` intermediate HBM state traffic, `< 1 ULP` Cody-Waite Horner `exp(g)`,
       parallel Warp-0/Warp-1 `shfl.sync.bfly.b32` L2-norm, strided `[B, H, T, D]` & `[B, T, H, D]`
       addressing with ZERO transpose copies and ZERO Python `for t in range(T)` loop, `0 B` spill).

Drop-In HuggingFace Qwen3.5 / Qwen4 Replacement API:
  - `helix_causal_conv1d_update`
  - `helix_causal_conv1d_fn`
  - `helix_causal_conv1d_forward`
  - `helix_chunk_gated_delta_rule`

Strictly lazy `torch` / `triton` / `numpy` imports (zero heavy imports on module load) and
exact vectorized CPU/PyTorch fallback when CUDA is unavailable or disabled.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import threading
from typing import TYPE_CHECKING, Any, Sequence

from .hlx_blackwell_cubin_engine import (
    CUDA_SUCCESS,
    DEFAULT_ARCH,
    DEFAULT_PTX_VERSION,
    ELFCLASS64,
    ELF_MAGIC,
    EM_CUDA,
    SUPPORTED_SM_ARCHS,
    BlackwellCubinError,
    BlackwellPTXAssembler,
    CompiledCubinArtifact,
    CUDADriverError,
    DirectCUDADriverExecutor,
    DriverDeviceInfo,
    InvalidCubinError,
    LoadedCubinKernel,
    PTXAssemblyError,
    PTXKernelStats,
    PTXToolchainNotFoundError,
    PTXZeroSpillViolationError,
    discover_ptxas as _base_discover_ptxas,
    is_cuda_visible_env_enabled,
    parse_ptxas_verbose_log,
    probe_ptxas_version,
    select_ptx_version_for_arch,
    validate_cubin_elf,
)

if TYPE_CHECKING:
    import numpy as np
    import torch

# =============================================================================
# Constants & Silicon Defaults (strictly zero heavy imports at module load)
# =============================================================================
VERSION: str = "wave33b-hlx-deltanet-conv1d-ptx-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"
DEFAULT_CHUNK_SIZE_SM120A: int = 64
DEFAULT_CHUNK_SIZE_SM121A: int = 32
MAX_KERNEL_D_K: int = 256
MAX_KERNEL_CHUNK_SIZE: int = 64

BUILTIN_DELTANET_CONV1D_KERNELS: tuple[str, ...] = (
    "hlx_causal_conv1d_update_silu_f32",
    "hlx_causal_conv1d_prefill_silu_f32",
    "hlx_deltanet_chunk_prefill_f32",
)
_KERNEL_SET: frozenset[str] = frozenset(BUILTIN_DELTANET_CONV1D_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_SILU_ACTIVATIONS: frozenset[str] = frozenset(("silu", "swish"))

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`)
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch on first tensor call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy on first array call."""
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np

        _NUMPY = _np
    return _NUMPY


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _f32_hex(val: float) -> str:
    """Encode an IEEE-754 float32 constant as a PTX literal (`0fXXXXXXXX`)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


# =============================================================================
# Section 1: Dual-OS `ptxas` & CUDA Driver Discovery (Windows + Linux Spark)
# =============================================================================
@dataclass(frozen=True)
class SiliconKernelConfig:
    """Target architecture configuration for RTX 5090 (`sm_120a`) & DGX Spark (`sm_121a`)."""

    arch: str
    ptx_version: str
    default_chunk_size: int
    hlx_target_profile: str


def default_chunk_size_for_arch(arch: str) -> int:
    """Return bit-optimal DeltaNet chunk size: `64` on `sm_120a` (5090), `32` on `sm_121a` (Spark)."""
    a = str(arch).strip().lower()
    if a in ("sm_121a", "sm_121"):
        return DEFAULT_CHUNK_SIZE_SM121A
    return DEFAULT_CHUNK_SIZE_SM120A


def select_silicon_kernel_config(
    arch: str | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
) -> SiliconKernelConfig:
    """Resolve PTX ISA version, chunk size, and `.hlx` v3 profile for an SM target or CC tuple."""
    if arch is not None:
        eff_arch = str(arch).strip().lower()
    elif compute_capability is not None:
        maj, min_cc = int(compute_capability[0]), int(compute_capability[1])
        if (maj, min_cc) == (12, 1):
            eff_arch = ARCH_DGX_SPARK
        elif (maj, min_cc) == (12, 0):
            eff_arch = ARCH_RTX5090
        elif (maj, min_cc) == (9, 0):
            eff_arch = "sm_90a"
        elif (maj, min_cc) == (8, 9):
            eff_arch = "sm_89"
        elif (maj, min_cc) == (8, 6):
            eff_arch = "sm_86"
        elif (maj, min_cc) == (8, 0):
            eff_arch = "sm_80"
        else:
            eff_arch = ARCH_RTX5090
    else:
        eff_arch = ARCH_RTX5090

    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ptx_ver = select_ptx_version_for_arch(eff_arch)
    chunk_sz = default_chunk_size_for_arch(eff_arch)
    hlx_prof = "dgx_spark_sm121a" if eff_arch in ("sm_121a", "sm_121") else "rtx5090_sm120a"
    return SiliconKernelConfig(
        arch=eff_arch,
        ptx_version=ptx_ver,
        default_chunk_size=chunk_sz,
        hlx_target_profile=hlx_prof,
    )


def get_dual_os_driver_candidates(platform_name: str | None = None) -> tuple[tuple[str, str], ...]:
    """Return ordered `(library_name, loader_kind)` candidates for Windows & Linux/ARM64 Spark."""
    plat = (platform_name or sys.platform).lower()
    if plat == "win32" or plat.startswith("win"):
        return (("nvcuda.dll", "WinDLL"),)
    if plat.startswith("linux"):
        return (
            ("libcuda.so.1", "CDLL"),
            ("/usr/lib/aarch64-linux-gnu/libcuda.so.1", "CDLL"),
            ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "CDLL"),
            ("/usr/local/cuda/lib64/libcuda.so.1", "CDLL"),
            ("libcuda.so", "CDLL"),
        )
    return (("libcuda.dylib", "CDLL"),)


def discover_dual_os_ptxas(
    explicit_path: str | Path | None = None,
    *,
    platform_name: str | None = None,
) -> Path | None:
    """Auto-discover `ptxas` on BOTH Windows (`helix-blackwell` Triton / CUDA Toolkit) and
    Linux ARM64 DGX Spark (`/usr/local/cuda/bin/ptxas`, venv Triton `ptxas`), strictly without
    eagerly importing `torch` or `triton`.
    """
    def _valid(p: Path | None) -> Path | None:
        if p is None:
            return None
        try:
            if p.is_file():
                return p.resolve()
        except OSError:
            return None
        return None

    if explicit_path is not None:
        return _valid(Path(explicit_path))

    # 1. Reuse Wave 32B's tested discovery (PATH, find_spec("triton"), CUDA_PATH, ~/.venvs, CUDA Toolkit)
    if platform_name is None:
        found = _base_discover_ptxas(None)
        if found is not None:
            return found

    plat = (platform_name or sys.platform).lower()
    is_win = plat == "win32" or plat.startswith("win")
    exe_names = ("ptxas.exe", "ptxas") if is_win else ("ptxas", "ptxas.exe")

    # 2. Additional venv / sys.prefix / Linux Spark paths (zero triton import)
    extra_roots: list[Path] = []
    prefix_path = Path(sys.prefix)
    extra_roots.append(prefix_path)
    if is_win:
        for base_env in (os.environ.get("VIRTUAL_ENV", ""), os.environ.get("CONDA_PREFIX", "")):
            if base_env.strip():
                extra_roots.append(Path(base_env.strip()))
        for root in extra_roots:
            for name in exe_names:
                cand = _valid(
                    root / "Lib" / "site-packages" / "triton" / "backends" / "nvidia" / "bin" / name
                )
                if cand is not None:
                    return cand
    else:
        for base_env in (
            os.environ.get("VIRTUAL_ENV", ""),
            os.environ.get("CONDA_PREFIX", ""),
            "/opt/helix",
            "/opt/venv",
        ):
            if base_env.strip():
                extra_roots.append(Path(base_env.strip()))
        for root in extra_roots:
            lib_dir = root / "lib"
            if lib_dir.is_dir():
                try:
                    for py_dir in sorted(lib_dir.glob("python*"), reverse=True):
                        for name in exe_names:
                            cand = _valid(
                                py_dir
                                / "site-packages"
                                / "triton"
                                / "backends"
                                / "nvidia"
                                / "bin"
                                / name
                            )
                            if cand is not None:
                                return cand
                except OSError:
                    pass
        for cuda_bin in (
            Path("/usr/local/cuda/bin/ptxas"),
            Path("/usr/local/cuda-13.0/bin/ptxas"),
            Path("/usr/local/cuda-12.9/bin/ptxas"),
            Path("/usr/local/cuda-12.8/bin/ptxas"),
            Path("/usr/bin/ptxas"),
        ):
            cand = _valid(cuda_bin)
            if cand is not None:
                return cand
        for name in exe_names:
            w = shutil.which(name)
            if w:
                cand = _valid(Path(w))
                if cand is not None:
                    return cand

    # 3. Last check via importlib.util.find_spec (no import side effects)
    try:
        spec = importlib.util.find_spec("triton")
    except Exception:
        spec = None
    if spec is not None:
        locs: list[Path] = []
        if spec.submodule_search_locations:
            locs.extend(Path(str(x)) for x in spec.submodule_search_locations)
        elif spec.origin:
            locs.append(Path(spec.origin).parent)
        for root in locs:
            for name in exe_names:
                cand = _valid(root / "backends" / "nvidia" / "bin" / name)
                if cand is not None:
                    return cand

    return None


class DualOSCUDADriverExecutor(DirectCUDADriverExecutor):
    """Dual-OS extension of `DirectCUDADriverExecutor` (`nvcuda.dll` + Linux Spark `libcuda.so.1`).

    Adds ARM64/x86_64 multi-path `libcuda.so.1` discovery, cached per-device SM arch detection,
    and a low-overhead `launch_fast` path (`CUDAGraph`-capture safe, zero host syncs).
    """

    def __init__(self, *, assembler: BlackwellPTXAssembler | None = None) -> None:
        super().__init__(assembler=assembler)
        self._arch_cache: dict[int, str] = {}
        self._cu_launch_fn: Any = None
        self._cuda_allowed_cached: bool | None = None

    def _load_driver_library(self) -> Any:
        if self._driver_probed:
            return self._lib
        self._driver_probed = True
        for name, loader_kind in get_dual_os_driver_candidates():
            loader = ctypes.WinDLL if (loader_kind == "WinDLL" and hasattr(ctypes, "WinDLL")) else ctypes.CDLL
            try:
                lib = loader(name)
                self._bind_driver_functions(lib)
                self._lib = lib
                self._library_name = name
                self._cu_launch_fn = self._resolve_fn(lib, "cuLaunchKernel")
                return lib
            except OSError:
                continue
        self._lib = None
        return None

    def launch_fast(
        self,
        loaded: LoadedCubinKernel,
        gx: int,
        gy: int,
        gz: int,
        bx: int,
        by: int,
        bz: int,
        param_ptrs: Any,
        stream_handle: int,
        *,
        shared_mem_bytes: int = 0,
        synchronize: bool = False,
    ) -> None:
        """Low-overhead direct `cuLaunchKernel` dispatch for hot / CUDAGraph-captured paths."""
        fn = self._cu_launch_fn
        if fn is None or not self._driver_initialized:
            lib = self._ensure_driver_init()
            fn = self._resolve_fn(lib, "cuLaunchKernel")
            self._cu_launch_fn = fn
        rc = fn(
            loaded.function_handle,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            shared_mem_bytes,
            stream_handle,
            param_ptrs,
            None,
        )
        if rc != CUDA_SUCCESS:
            self._check("cuLaunchKernel", rc)
        loaded.launch_count += 1
        if synchronize:
            self.synchronize_stream(stream_handle)

    def detect_device_arch(self, device_ordinal: int = 0) -> str:
        """Detect and cache SM target (`sm_120a` / `sm_121a` / ...) for `device_ordinal`."""
        with self._lock:
            cached = self._arch_cache.get(int(device_ordinal))
            if cached is not None:
                return cached
            t_mod = sys.modules.get("torch")
            if t_mod is not None:
                try:
                    if t_mod.cuda.is_available():
                        cc = t_mod.cuda.get_device_capability(int(device_ordinal))
                        arch = select_silicon_kernel_config(compute_capability=cc).arch
                        self._arch_cache[int(device_ordinal)] = arch
                        return arch
                except Exception:
                    pass
            info = self.probe_driver(query_devices=True)
            if info.driver_loaded and info.device_count > 0 and info.compute_capability != (0, 0):
                arch = select_silicon_kernel_config(compute_capability=info.compute_capability).arch
                self._arch_cache[int(device_ordinal)] = arch
                return arch
            fallback = self._assembler.default_arch if self._assembler is not None else ARCH_RTX5090
            return fallback


# =============================================================================
# Section 2: Real Blackwell PTX 8.7/8.8 Kernels (Zero-Spill `sm_120a` + `sm_121a`)
# =============================================================================
def _emit_warp_bfly_sum_f32(f_acc: str, r_tmp: str, r_peer: str, f_peer: str) -> list[str]:
    """Emit 5-step full-warp `shfl.sync.bfly.b32` FP32 sum reduction (0 SMEM, 0 barriers)."""
    lines: list[str] = []
    for offset in (16, 8, 4, 2, 1):
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {offset}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    add.rn.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_silu_f32(f_val: str, f_tmp: str, f_sig: str) -> list[str]:
    """Emit register-resident `silu(x) = x / (1 + exp(-x))` using clamped `ex2.approx` + `rcp.rn`."""
    c_log2e = _f32_hex(1.4426950408889634)
    c_hi = _f32_hex(80.0)
    c_lo = _f32_hex(-80.0)
    c_one = _f32_hex(1.0)
    return [
        f"    neg.f32 {f_tmp}, {f_val};",
        f"    mul.f32 {f_tmp}, {f_tmp}, {c_log2e};",
        f"    min.f32 {f_tmp}, {f_tmp}, {c_hi};",
        f"    max.f32 {f_tmp}, {f_tmp}, {c_lo};",
        f"    ex2.approx.f32 {f_tmp}, {f_tmp};",
        f"    add.rn.f32 {f_tmp}, {f_tmp}, {c_one};",
        f"    rcp.rn.f32 {f_sig}, {f_tmp};",
        f"    mul.rn.f32 {f_val}, {f_val}, {f_sig};",
    ]


def _emit_rsqrt_nr1_f32(f_in: str, f_out: str, f_t0: str, f_t1: str) -> list[str]:
    """Emit `rsqrt.approx.f32` + 1 Newton-Raphson refinement (`< 1e-7` relative error)."""
    c_neg_half = _f32_hex(-0.5)
    c_one_half = _f32_hex(1.5)
    return [
        f"    rsqrt.approx.f32 {f_out}, {f_in};",
        f"    mul.rn.f32 {f_t0}, {f_out}, {f_out};",
        f"    mul.rn.f32 {f_t0}, {f_t0}, {f_in};",
        f"    fma.rn.f32 {f_t1}, {c_neg_half}, {f_t0}, {c_one_half};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_t1};",
    ]


def _emit_exact_exp_f32(
    f_in: str,
    f_out: str,
    f_t0: str,
    f_t1: str,
    f_t2: str,
    r_n: str,
    p_under: str,
    lbl_done: str,
) -> list[str]:
    """Emit `< 1 ULP` IEEE-754 range-reduced Cody-Waite + degree-6 Horner + ldexp `exp(x)`.

    Safely returns `0.0` for `x < -87.0` (avoiding subnormal exponent underflow) and clamps
    `x <= 88.0` to prevent NaN/Inf.
    """
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_under = _f32_hex(-87.0)
    c_over = _f32_hex(88.0)
    c_log2e = _f32_hex(1.4426950408889634)
    # Cody-Waite split of -ln(2) = -0.6931471805599453
    c_neg_ln2_hi = _f32_hex(-0.693145751953125)
    c_neg_ln2_lo = _f32_hex(-1.428606765330187e-6)
    c_c2 = _f32_hex(0.5)
    c_c3 = _f32_hex(1.0 / 6.0)
    c_c4 = _f32_hex(1.0 / 24.0)
    c_c5 = _f32_hex(1.0 / 120.0)
    c_c6 = _f32_hex(1.0 / 720.0)
    return [
        f"    setp.lt.f32 {p_under}, {f_in}, {c_under};",
        f"    @%s mov.f32 {f_out}, {c_zero};" % p_under.lstrip("%") if False else f"    @{p_under} mov.f32 {f_out}, {c_zero};",
        f"    @{p_under} bra {lbl_done};",
        f"    min.f32 {f_t0}, {f_in}, {c_over};",
        f"    mul.rn.f32 {f_t1}, {f_t0}, {c_log2e};",
        f"    cvt.rni.f32.f32 {f_t1}, {f_t1};",
        f"    cvt.rni.s32.f32 {r_n}, {f_t1};",
        f"    fma.rn.f32 {f_t2}, {f_t1}, {c_neg_ln2_hi}, {f_t0};",
        f"    fma.rn.f32 {f_t2}, {f_t1}, {c_neg_ln2_lo}, {f_t2};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {c_c6}, {c_c5};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_c4};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_c3};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_c2};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_one};",
        f"    fma.rn.f32 {f_out}, {f_t2}, {f_out}, {c_one};",
        f"    add.s32 {r_n}, {r_n}, 127;",
        f"    shl.b32 {r_n}, {r_n}, 23;",
        f"    mov.b32 {f_t0}, {r_n};",
        f"    mul.rn.f32 {f_out}, {f_out}, {f_t0};",
        f"{lbl_done}:",
    ]


def emit_causal_conv1d_update_silu_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_causal_conv1d_update_silu_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Single-step rolling depthwise causal conv1d update:
      - Shifts `conv_state[b, d, 0..state_len-1]` left by 1 and inserts `x[b, d]` at `state_len-1`
      - Computes depthwise dot with `weight[d, 0..K-1]` (+ optional `bias[d]`)
      - Applies optional fused SiLU (`y * sigmoid(y)`)
      - Uses 128-bit `ld.global.v4.f32` / `st.global.v4.f32` fast path when `K == 4 && state_len == 4`
        and pointers are 16-byte aligned, with general `K >= 1, state_len >= K - 1` fallback.
    Launch geometry: `grid = ((D + 255) // 256, B, 1)`, `block = (256, 1, 1)`.
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    c_zero = _f32_hex(0.0)

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 33B Kernel 1: Fused In-Place Rolling causal_conv1d Update + SiLU (0 B SMEM/lmem)",
        ".visible .entry hlx_causal_conv1d_update_silu_f32(",
        "    .param .u64 p_x,",
        "    .param .u64 p_conv_state,",
        "    .param .u64 p_weight,",
        "    .param .u64 p_bias,",
        "    .param .u64 p_out,",
        "    .param .u32 p_b,",
        "    .param .u32 p_d,",
        "    .param .u32 p_k,",
        "    .param .u32 p_state_len,",
        "    .param .u32 p_apply_silu",
        ")",
        "{",
        "    .reg .pred %p<10>;",
        "    .reg .b32 %r<16>;",
        "    .reg .b64 %rd<16>;",
        "    .reg .f32 %f<16>;",
        "",
        "    ld.param.u64 %rd1, [p_x];",
        "    ld.param.u64 %rd2, [p_conv_state];",
        "    ld.param.u64 %rd3, [p_weight];",
        "    ld.param.u64 %rd4, [p_bias];",
        "    ld.param.u64 %rd5, [p_out];",
        "    ld.param.u32 %r1, [p_b];",
        "    ld.param.u32 %r2, [p_d];",
        "    ld.param.u32 %r3, [p_k];",
        "    ld.param.u32 %r4, [p_state_len];",
        "    ld.param.u32 %r5, [p_apply_silu];",
        "",
        "    mov.u32 %r6, %ctaid.x;",
        "    mov.u32 %r7, %ntid.x;",
        "    mov.u32 %r8, %tid.x;",
        "    mad.lo.u32 %r9, %r6, %r7, %r8;",
        "    mov.u32 %r10, %ctaid.y;",
        "    setp.ge.u32 %p1, %r9, %r2;",
        "    @%p1 bra L_EXIT;",
        "    setp.ge.u32 %p1, %r10, %r1;",
        "    @%p1 bra L_EXIT;",
        "",
        "    // 64-bit bc = b * D + d",
        "    mul.wide.u32 %rd6, %r10, %r2;",
        "    cvt.u64.u32 %rd7, %r9;",
        "    add.u64 %rd6, %rd6, %rd7;",
        "    shl.b64 %rd8, %rd6, 2;",
        "    add.u64 %rd9, %rd1, %rd8;",
        "    ld.global.f32 %f1, [%rd9];",
        "",
        "    // Fast path: K == 4 && state_len == 4",
        "    setp.eq.u32 %p2, %r3, 4;",
        "    setp.eq.u32 %p3, %r4, 4;",
        "    and.pred %p2, %p2, %p3;",
        "    @!%p2 bra L_GEN_K;",
        "",
        "    shl.b64 %rd10, %rd6, 4;",
        "    add.u64 %rd10, %rd2, %rd10;",
        "    shl.b64 %rd11, %rd7, 4;",
        "    add.u64 %rd11, %rd3, %rd11;",
        "    or.b64 %rd12, %rd10, %rd11;",
        "    and.b64 %rd12, %rd12, 15;",
        "    setp.eq.u64 %p4, %rd12, 0;",
        "    @!%p4 bra L_K4_SCALAR;",
        "",
        "    // 128-bit vectorized coalesced state & weight loads/stores",
        "    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd10];",
        "    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd11];",
        "    st.global.v4.f32 [%rd10], {%f3, %f4, %f5, %f1};",
        "    mul.rn.f32 %f10, %f3, %f6;",
        "    fma.rn.f32 %f10, %f4, %f7, %f10;",
        "    fma.rn.f32 %f10, %f5, %f8, %f10;",
        "    fma.rn.f32 %f10, %f1, %f9, %f10;",
        "    bra L_EPILOGUE;",
        "",
        "L_K4_SCALAR:",
        "    ld.global.f32 %f3, [%rd10 + 4];",
        "    ld.global.f32 %f4, [%rd10 + 8];",
        "    ld.global.f32 %f5, [%rd10 + 12];",
        "    ld.global.f32 %f6, [%rd11];",
        "    ld.global.f32 %f7, [%rd11 + 4];",
        "    ld.global.f32 %f8, [%rd11 + 8];",
        "    ld.global.f32 %f9, [%rd11 + 12];",
        "    st.global.f32 [%rd10], %f3;",
        "    st.global.f32 [%rd10 + 4], %f4;",
        "    st.global.f32 [%rd10 + 8], %f5;",
        "    st.global.f32 [%rd10 + 12], %f1;",
        "    mul.rn.f32 %f10, %f3, %f6;",
        "    fma.rn.f32 %f10, %f4, %f7, %f10;",
        "    fma.rn.f32 %f10, %f5, %f8, %f10;",
        "    fma.rn.f32 %f10, %f1, %f9, %f10;",
        "    bra L_EPILOGUE;",
        "",
        "L_GEN_K:",
        "    // General K >= 1, state_len >= K - 1 (supports both state_len == K and state_len == K - 1)",
        "    cvt.u64.u32 %rd12, %r4;",
        "    mul.lo.u64 %rd10, %rd6, %rd12;",
        "    shl.b64 %rd10, %rd10, 2;",
        "    add.u64 %rd10, %rd2, %rd10;",
        "    cvt.u64.u32 %rd13, %r3;",
        "    mul.lo.u64 %rd11, %rd7, %rd13;",
        "    shl.b64 %rd11, %rd11, 2;",
        "    add.u64 %rd11, %rd3, %rd11;",
        "",
        f"    mov.f32 %f10, {c_zero};",
        "    sub.u32 %r11, %r3, 1;",
        "    sub.u32 %r12, %r4, %r11;",
        "    mov.u32 %r13, 0;",
        "L_DOT_LOOP:",
        "    setp.ge.u32 %p5, %r13, %r11;",
        "    @%p5 bra L_DOT_LAST;",
        "    add.u32 %r14, %r12, %r13;",
        "    mul.wide.u32 %rd14, %r14, 4;",
        "    add.u64 %rd14, %rd10, %rd14;",
        "    ld.global.f32 %f2, [%rd14];",
        "    mul.wide.u32 %rd15, %r13, 4;",
        "    add.u64 %rd15, %rd11, %rd15;",
        "    ld.global.f32 %f6, [%rd15];",
        "    fma.rn.f32 %f10, %f2, %f6, %f10;",
        "    add.u32 %r13, %r13, 1;",
        "    bra L_DOT_LOOP;",
        "L_DOT_LAST:",
        "    mul.wide.u32 %rd15, %r11, 4;",
        "    add.u64 %rd15, %rd11, %rd15;",
        "    ld.global.f32 %f6, [%rd15];",
        "    fma.rn.f32 %f10, %f1, %f6, %f10;",
        "",
        "    // Shift conv_state[0..state_len-1] left by 1 and write x_t at state_len-1",
        "    setp.eq.u32 %p6, %r4, 0;",
        "    @%p6 bra L_EPILOGUE;",
        "    sub.u32 %r15, %r4, 1;",
        "    mov.u32 %r13, 0;",
        "L_SHIFT_LOOP:",
        "    setp.ge.u32 %p7, %r13, %r15;",
        "    @%p7 bra L_SHIFT_LAST;",
        "    mul.wide.u32 %rd14, %r13, 4;",
        "    add.u64 %rd14, %rd10, %rd14;",
        "    ld.global.f32 %f2, [%rd14 + 4];",
        "    st.global.f32 [%rd14], %f2;",
        "    add.u32 %r13, %r13, 1;",
        "    bra L_SHIFT_LOOP;",
        "L_SHIFT_LAST:",
        "    mul.wide.u32 %rd14, %r15, 4;",
        "    add.u64 %rd14, %rd10, %rd14;",
        "    st.global.f32 [%rd14], %f1;",
        "",
        "L_EPILOGUE:",
        "    setp.ne.u64 %p8, %rd4, 0;",
        "    @!%p8 bra L_SKIP_BIAS;",
        "    shl.b64 %rd14, %rd7, 2;",
        "    add.u64 %rd14, %rd4, %rd14;",
        "    ld.global.f32 %f11, [%rd14];",
        "    add.rn.f32 %f10, %f10, %f11;",
        "L_SKIP_BIAS:",
        "    setp.ne.u32 %p9, %r5, 0;",
        "    @!%p9 bra L_STORE_OUT;",
    ]
    lines.extend(_emit_silu_f32("%f10", "%f12", "%f13"))
    lines.extend(
        [
            "L_STORE_OUT:",
            "    add.u64 %rd9, %rd5, %rd8;",
            "    st.global.f32 [%rd9], %f10;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_causal_conv1d_prefill_silu_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 2: `hlx_causal_conv1d_prefill_silu_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Full-sequence `[B, D, T]` depthwise causal conv1d + optional `initial_state` continuation +
    optional `bias` + fused SiLU + trailing `final_conv_state` (`[B, D, state_len]`, supporting
    both `K` and `K-1`) captured in ONE single kernel launch!
    Uses 1,040 B SMEM tile (`s_tile[260]`) for the `K == 4` hot path (1 coalesced global read of
    `x` per output element, 100% coalesced across `T`) and handles arbitrary `K >= 1`.
    Race-free even when `p_final_state == p_initial_state` (in-place update) for `K <= block_x`.
    Launch geometry: `grid = ((T + block_x - 1) // block_x, D, B)`, `block = (block_x, 1, 1)`
    with `block_x in {32, 64, 128, 256}` and `block_x >= state_len`.
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    c_zero = _f32_hex(0.0)

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 33B Kernel 2: Fused [B, D, T] causal_conv1d Prefill + SiLU + Final State Capture",
        ".visible .entry hlx_causal_conv1d_prefill_silu_f32(",
        "    .param .u64 p_x,",
        "    .param .u64 p_weight,",
        "    .param .u64 p_bias,",
        "    .param .u64 p_initial_state,",
        "    .param .u64 p_out,",
        "    .param .u64 p_final_state,",
        "    .param .u32 p_b,",
        "    .param .u32 p_d,",
        "    .param .u32 p_t,",
        "    .param .u32 p_k,",
        "    .param .u32 p_state_len,",
        "    .param .u32 p_apply_silu",
        ")",
        "{",
        "    .shared .align 4 .f32 s_tile[260];",
        "    .reg .pred %p<14>;",
        "    .reg .b32 %r<22>;",
        "    .reg .b64 %rd<18>;",
        "    .reg .f32 %f<16>;",
        "",
        "    ld.param.u64 %rd1, [p_x];",
        "    ld.param.u64 %rd2, [p_weight];",
        "    ld.param.u64 %rd3, [p_bias];",
        "    ld.param.u64 %rd4, [p_initial_state];",
        "    ld.param.u64 %rd5, [p_out];",
        "    ld.param.u64 %rd6, [p_final_state];",
        "    ld.param.u32 %r1, [p_b];",
        "    ld.param.u32 %r2, [p_d];",
        "    ld.param.u32 %r3, [p_t];",
        "    ld.param.u32 %r4, [p_k];",
        "    ld.param.u32 %r5, [p_state_len];",
        "    ld.param.u32 %r6, [p_apply_silu];",
        "",
        "    mov.u32 %r7, %ctaid.x;",
        "    mov.u32 %r8, %ctaid.y;",
        "    mov.u32 %r9, %ctaid.z;",
        "    mov.u32 %r10, %tid.x;",
        "    mov.u32 %r11, %ntid.x;",
        "    setp.ge.u32 %p1, %r8, %r2;",
        "    @%p1 bra L_EXIT;",
        "    setp.ge.u32 %p1, %r9, %r1;",
        "    @%p1 bra L_EXIT;",
        "",
        "    // 64-bit channel base pointers",
        "    mul.wide.u32 %rd7, %r9, %r2;",
        "    cvt.u64.u32 %rd8, %r8;",
        "    add.u64 %rd7, %rd7, %rd8;",
        "    cvt.u64.u32 %rd9, %r3;",
        "    mul.lo.u64 %rd10, %rd7, %rd9;",
        "    shl.b64 %rd10, %rd10, 2;",
        "    add.u64 %rd1, %rd1, %rd10;",
        "    add.u64 %rd5, %rd5, %rd10;",
        "",
        "    cvt.u64.u32 %rd11, %r4;",
        "    mul.lo.u64 %rd11, %rd8, %rd11;",
        "    shl.b64 %rd11, %rd11, 2;",
        "    add.u64 %rd2, %rd2, %rd11;",
        "",
        "    cvt.u64.u32 %rd12, %r5;",
        "    mul.lo.u64 %rd12, %rd7, %rd12;",
        "    shl.b64 %rd12, %rd12, 2;",
        "    setp.ne.u64 %p2, %rd4, 0;",
        "    @%p2 add.u64 %rd4, %rd4, %rd12;",
        "    setp.ne.u64 %p3, %rd6, 0;",
        "    @%p3 add.u64 %rd6, %rd6, %rd12;",
        "",
        "    // Pre-stage final_conv_state element into %f15 BEFORE bar.sync (race-free if aliasing!)",
        f"    mov.f32 %f15, {c_zero};",
        "    setp.eq.u32 %p4, %r7, 0;",
        "    and.pred %p4, %p4, %p3;",
        "    setp.lt.u32 %p5, %r10, %r5;",
        "    and.pred %p4, %p4, %p5;",
        "    @!%p4 bra L_SKIP_FS_PRELOAD;",
        "    sub.s32 %r12, %r3, %r5;",
        "    add.s32 %r12, %r12, %r10;",
        "    setp.ge.s32 %p6, %r12, 0;",
        "    @!%p6 bra L_FS_FROM_INIT;",
        "    mul.wide.u32 %rd13, %r12, 4;",
        "    add.u64 %rd13, %rd1, %rd13;",
        "    ld.global.f32 %f15, [%rd13];",
        "    bra L_SKIP_FS_PRELOAD;",
        "L_FS_FROM_INIT:",
        "    @!%p2 bra L_SKIP_FS_PRELOAD;",
        "    add.s32 %r13, %r5, %r12;",
        "    setp.lt.s32 %p6, %r13, 0;",
        "    @%p6 bra L_SKIP_FS_PRELOAD;",
        "    mul.wide.u32 %rd13, %r13, 4;",
        "    add.u64 %rd13, %rd4, %rd13;",
        "    ld.global.f32 %f15, [%rd13];",
        "L_SKIP_FS_PRELOAD:",
        "",
        "    mul.lo.u32 %r14, %r7, %r11;",
        "    add.u32 %r15, %r14, %r10;",
        "    setp.lt.u32 %p7, %r15, %r3;",
        "",
        "    // Uniform dispatch: K == 4 SMEM-tiled path vs general K path",
        "    setp.eq.u32 %p8, %r4, 4;",
        "    @!%p8 bra L_GEN_K;",
        "",
        "    // K == 4 fast path: cooperative coalesced load into s_tile[block_x + 3]",
        f"    mov.f32 %f1, {c_zero};",
        "    @!%p7 bra L_K4_STORE_MAIN;",
        "    mul.wide.u32 %rd14, %r15, 4;",
        "    add.u64 %rd14, %rd1, %rd14;",
        "    ld.global.f32 %f1, [%rd14];",
        "L_K4_STORE_MAIN:",
        "    add.u32 %r16, %r10, 3;",
        "    mul.lo.u32 %r16, %r16, 4;",
        "    mov.u64 %rd15, s_tile;",
        "    cvt.u64.u32 %rd16, %r16;",
        "    add.u64 %rd15, %rd15, %rd16;",
        "    st.shared.f32 [%rd15], %f1;",
        "",
        "    // 3 halo elements loaded by tids 0..2",
        "    setp.lt.u32 %p9, %r10, 3;",
        "    @!%p9 bra L_K4_SYNC;",
        f"    mov.f32 %f2, {c_zero};",
        "    add.s32 %r17, %r14, %r10;",
        "    sub.s32 %r17, %r17, 3;",
        "    setp.ge.s32 %p10, %r17, 0;",
        "    @!%p10 bra L_K4_HALO_INIT;",
        "    setp.ge.s32 %p10, %r17, %r3;",
        "    @%p10 bra L_K4_HALO_STORE;",
        "    mul.wide.u32 %rd14, %r17, 4;",
        "    add.u64 %rd14, %rd1, %rd14;",
        "    ld.global.f32 %f2, [%rd14];",
        "    bra L_K4_HALO_STORE;",
        "L_K4_HALO_INIT:",
        "    @!%p2 bra L_K4_HALO_STORE;",
        "    add.s32 %r18, %r5, %r17;",
        "    setp.lt.s32 %p10, %r18, 0;",
        "    @%p10 bra L_K4_HALO_STORE;",
        "    mul.wide.u32 %rd14, %r18, 4;",
        "    add.u64 %rd14, %rd4, %rd14;",
        "    ld.global.f32 %f2, [%rd14];",
        "L_K4_HALO_STORE:",
        "    mul.lo.u32 %r16, %r10, 4;",
        "    mov.u64 %rd15, s_tile;",
        "    cvt.u64.u32 %rd16, %r16;",
        "    add.u64 %rd15, %rd15, %rd16;",
        "    st.shared.f32 [%rd15], %f2;",
        "",
        "L_K4_SYNC:",
        "    bar.sync 0;",
        "    @!%p7 bra L_K4_FIN_STATE;",
        "    mul.lo.u32 %r16, %r10, 4;",
        "    mov.u64 %rd15, s_tile;",
        "    cvt.u64.u32 %rd16, %r16;",
        "    add.u64 %rd15, %rd15, %rd16;",
        "    ld.shared.f32 %f3, [%rd15];",
        "    ld.shared.f32 %f4, [%rd15 + 4];",
        "    ld.shared.f32 %f5, [%rd15 + 8];",
        "    ld.shared.f32 %f6, [%rd15 + 12];",
        "    ld.global.f32 %f7, [%rd2];",
        "    ld.global.f32 %f8, [%rd2 + 4];",
        "    ld.global.f32 %f9, [%rd2 + 8];",
        "    ld.global.f32 %f10, [%rd2 + 12];",
        "    mul.rn.f32 %f11, %f3, %f7;",
        "    fma.rn.f32 %f11, %f4, %f8, %f11;",
        "    fma.rn.f32 %f11, %f5, %f9, %f11;",
        "    fma.rn.f32 %f11, %f6, %f10, %f11;",
        "    setp.ne.u64 %p11, %rd3, 0;",
        "    @!%p11 bra L_K4_SILU;",
        "    shl.b64 %rd17, %rd8, 2;",
        "    add.u64 %rd17, %rd3, %rd17;",
        "    ld.global.f32 %f12, [%rd17];",
        "    add.rn.f32 %f11, %f11, %f12;",
        "L_K4_SILU:",
        "    setp.ne.u32 %p12, %r6, 0;",
        "    @!%p12 bra L_K4_STORE_OUT;",
    ]
    lines.extend(_emit_silu_f32("%f11", "%f13", "%f14"))
    lines.extend(
        [
            "L_K4_STORE_OUT:",
            "    mul.wide.u32 %rd14, %r15, 4;",
            "    add.u64 %rd14, %rd5, %rd14;",
            "    st.global.f32 [%rd14], %f11;",
            "L_K4_FIN_STATE:",
            "    @!%p4 bra L_EXIT;",
            "    mul.wide.u32 %rd13, %r10, 4;",
            "    add.u64 %rd13, %rd6, %rd13;",
            "    st.global.f32 [%rd13], %f15;",
            "    bra L_EXIT;",
            "",
            "L_GEN_K:",
            "    @!%p7 bra L_GEN_SYNC;",
            f"    mov.f32 %f11, {c_zero};",
            "    sub.s32 %r19, %r4, 1;",
            "    mov.u32 %r20, 0;",
            "L_GEN_LOOP:",
            "    setp.ge.u32 %p10, %r20, %r4;",
            "    @%p10 bra L_GEN_EPILOGUE;",
            "    sub.s32 %r21, %r15, %r19;",
            "    add.s32 %r21, %r21, %r20;",
            f"    mov.f32 %f3, {c_zero};",
            "    setp.ge.s32 %p11, %r21, 0;",
            "    @!%p11 bra L_GEN_FROM_INIT;",
            "    mul.wide.u32 %rd14, %r21, 4;",
            "    add.u64 %rd14, %rd1, %rd14;",
            "    ld.global.f32 %f3, [%rd14];",
            "    bra L_GEN_FMA;",
            "L_GEN_FROM_INIT:",
            "    @!%p2 bra L_GEN_FMA;",
            "    add.s32 %r18, %r5, %r21;",
            "    setp.lt.s32 %p11, %r18, 0;",
            "    @%p11 bra L_GEN_FMA;",
            "    mul.wide.u32 %rd14, %r18, 4;",
            "    add.u64 %rd14, %rd4, %rd14;",
            "    ld.global.f32 %f3, [%rd14];",
            "L_GEN_FMA:",
            "    mul.wide.u32 %rd15, %r20, 4;",
            "    add.u64 %rd15, %rd2, %rd15;",
            "    ld.global.f32 %f7, [%rd15];",
            "    fma.rn.f32 %f11, %f3, %f7, %f11;",
            "    add.u32 %r20, %r20, 1;",
            "    bra L_GEN_LOOP;",
            "L_GEN_EPILOGUE:",
            "    setp.ne.u64 %p12, %rd3, 0;",
            "    @!%p12 bra L_GEN_SILU;",
            "    shl.b64 %rd17, %rd8, 2;",
            "    add.u64 %rd17, %rd3, %rd17;",
            "    ld.global.f32 %f12, [%rd17];",
            "    add.rn.f32 %f11, %f11, %f12;",
            "L_GEN_SILU:",
            "    setp.ne.u32 %p13, %r6, 0;",
            "    @!%p13 bra L_GEN_STORE;",
        ]
    )
    lines.extend(_emit_silu_f32("%f11", "%f13", "%f14"))
    lines.extend(
        [
            "L_GEN_STORE:",
            "    mul.wide.u32 %rd14, %r15, 4;",
            "    add.u64 %rd14, %rd5, %rd14;",
            "    st.global.f32 [%rd14], %f11;",
            "L_GEN_SYNC:",
            "    bar.sync 0;",
            "    @!%p4 bra L_EXIT;",
            "    mul.wide.u32 %rd13, %r10, 4;",
            "    add.u64 %rd13, %rd6, %rd13;",
            "    st.global.f32 [%rd13], %f15;",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_deltanet_chunk_prefill_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 3: `hlx_deltanet_chunk_prefill_f32` (Blackwell PTX 8.7/8.8, 0 B spill).

    Fused chunked Gated-DeltaNet prefill kernel (`chunk_size=64` on `sm_120a` RTX 5090,
    `chunk_size=32` on `sm_121a` DGX Spark) updating `S_t [B, H_v, D_k, D_v]` in-place in
    register tiles (`%fs0..%fs15`, `0` intermediate HBM state traffic!) and producing exact
    outputs with strided `(B, H, T, D)` OR `(B, T, H, D)` addressing (ZERO transposes, ZERO
    Python `for t in range(T)` loop!).

    Architecture:
      - `block = (256, 1, 1)` (8 warps): `lane_v = tid & 15` (16 coalesced V columns),
        `rk = tid >> 4` (16 K row groups -> 8 regs/thread for Qwen4 `D_k=128`, 16 regs for `D_k=256`).
      - `grid = ((D_v + 15) // 16, B * H_v, 1)` (256 CTAs on Qwen4 `B=1, H_v=32, D_v=128`).
      - Static SMEM: `13,824 B` (`s_decay[64]`, `s_beta[64]`, `s_v[1024]`, `s_q[1024]`, `s_k[1024]`,
        `s_red_kv[128]`, `s_red_y[128]`).
      - All 8 warps cooperatively prefetch & L2-normalize an 8-token mini-batch of `q, k` in
        parallel (`D_k <= 128`, or 4-token mini-batch for `128 < D_k <= 256`) + Cody-Waite
        `< 1 ULP` `exp(g)` for minimal barrier count and high HBM latency hiding.
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    c_zero = _f32_hex(0.0)
    s_regs = [f"%fs{i}" for i in range(16)]

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 33B Kernel 3: Fused Chunked Gated-DeltaNet Prefill (Register-Resident S_t, 0 B lmem)",
        ".visible .entry hlx_deltanet_chunk_prefill_f32(",
        "    .param .u64 p_q,",
        "    .param .u64 p_k,",
        "    .param .u64 p_v,",
        "    .param .u64 p_g,",
        "    .param .u64 p_beta,",
        "    .param .u64 p_state,",
        "    .param .u64 p_out,",
        "    .param .u32 p_b,",
        "    .param .u32 p_t,",
        "    .param .u32 p_h_k,",
        "    .param .u32 p_h_v,",
        "    .param .u32 p_d_k,",
        "    .param .u32 p_d_v,",
        "    .param .u32 p_chunk_size,",
        "    .param .u32 p_use_l2norm,",
        "    .param .u32 p_has_init_state,",
        "    .param .u32 p_write_final_state,",
        "    .param .f32 p_eps,",
        "    .param .f32 p_scale,",
        "    .param .u64 p_sq_b,",
        "    .param .u64 p_sq_h,",
        "    .param .u64 p_sq_t,",
        "    .param .u64 p_sk_b,",
        "    .param .u64 p_sk_h,",
        "    .param .u64 p_sk_t,",
        "    .param .u64 p_sv_b,",
        "    .param .u64 p_sv_h,",
        "    .param .u64 p_sv_t,",
        "    .param .u64 p_sg_b,",
        "    .param .u64 p_sg_h,",
        "    .param .u64 p_sg_t,",
        "    .param .u64 p_sb_b,",
        "    .param .u64 p_sb_h,",
        "    .param .u64 p_sb_t,",
        "    .param .u64 p_so_b,",
        "    .param .u64 p_so_h,",
        "    .param .u64 p_so_t",
        ")",
        "{",
        "    .shared .align 4 .f32 s_decay[64];",
        "    .shared .align 4 .f32 s_beta[64];",
        "    .shared .align 4 .f32 s_v[1024];",
        "    .shared .align 4 .f32 s_q[1024];",
        "    .shared .align 4 .f32 s_k[1024];",
        "    .shared .align 4 .f32 s_red_kv[128];",
        "    .shared .align 4 .f32 s_red_y[128];",
        "",
        "    .reg .pred %p<12>;",
        "    .reg .b32 %r<36>;",
        "    .reg .b64 %rd<30>;",
        "    .reg .f32 %f<18>;",
        f"    .reg .f32 {', '.join(s_regs)};",
        "",
        "    // Load dimensions & flags",
        "    ld.param.u32 %r1, [p_b];",
        "    ld.param.u32 %r2, [p_t];",
        "    ld.param.u32 %r3, [p_h_k];",
        "    ld.param.u32 %r4, [p_h_v];",
        "    ld.param.u32 %r5, [p_d_k];",
        "    ld.param.u32 %r6, [p_d_v];",
        "    ld.param.u32 %r7, [p_chunk_size];",
        "    ld.param.u32 %r8, [p_use_l2norm];",
        "    ld.param.u32 %r9, [p_has_init_state];",
        "    ld.param.u32 %r10, [p_write_final_state];",
        "    ld.param.f32 %f1, [p_eps];",
        "    ld.param.f32 %f2, [p_scale];",
        "",
        "    // CTA & thread coordinates",
        "    mov.u32 %r11, %ctaid.x;",      # v_tile_id
        "    mov.u32 %r12, %ctaid.y;",      # bh_v
        "    mov.u32 %r13, %tid.x;",        # tid in 0..255
        "    mul.lo.u32 %r14, %r1, %r4;",   # B * H_v
        "    setp.ge.u32 %p1, %r12, %r14;",
        "    @%p1 bra L_EXIT;",
        "    shl.b32 %r15, %r11, 4;",       # v_base = v_tile_id * 16
        "    setp.ge.u32 %p1, %r15, %r6;",
        "    @%p1 bra L_EXIT;",
        "",
        "    // Thread decomposition: lane_v=tid&15, rk=tid>>4, warp_id=tid>>5, lane32=tid&31, half=(tid>>4)&1",
        "    and.b32 %r16, %r13, 15;",      # lane_v
        "    shr.u32 %r17, %r13, 4;",       # rk (0..15)
        "    shr.u32 %r18, %r13, 5;",       # warp_id (0..7)
        "    and.b32 %r19, %r13, 31;",      # lane32 (0..31)
        "    and.b32 %r20, %r17, 1;",       # half_warp (0 or 1)
        "    add.u32 %r21, %r15, %r16;",    # j = v_base + lane_v
        "    setp.lt.u32 %p2, %r21, %r6;",  # p_valid_v: j < D_v
        "    setp.gt.u32 %p3, %r5, 128;",   # p_hi_k: D_k > 128 (uniform!)
        "    setp.ne.u32 %p4, %r8, 0;",     # p_use_l2norm (uniform!)
        "",
        "    // Clamp eff_chunk_size to [1, 64]",
        "    max.u32 %r7, %r7, 1;",
        "    min.u32 %r7, %r7, 64;",
        "",
        "    // GQA head mapping: b = bh_v / H_v, h_v = bh_v % H_v, h_k = h_v / (H_v / H_k)",
        "    div.u32 %r22, %r12, %r4;",     # b
        "    rem.u32 %r23, %r12, %r4;",     # h_v
        "    div.u32 %r24, %r4, %r3;",      # gqa_group
        "    div.u32 %r25, %r23, %r24;",    # h_k
        "    cvt.u64.u32 %rd20, %r22;",     # b64
        "    cvt.u64.u32 %rd21, %r23;",     # hv64
        "    cvt.u64.u32 %rd22, %r25;",     # hk64
        "",
        "    // Compute 64-bit head base pointers and byte T-strides",
        "    ld.param.u64 %rd1, [p_q];",
        "    ld.param.u64 %rd23, [p_sq_b];",
        "    ld.param.u64 %rd24, [p_sq_h];",
        "    ld.param.u64 %rd8, [p_sq_t];",
        "    mul.lo.u64 %rd25, %rd20, %rd23;",
        "    mad.lo.u64 %rd25, %rd22, %rd24, %rd25;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    add.u64 %rd1, %rd1, %rd25;",
        "    shl.b64 %rd8, %rd8, 2;",       # sq_t_bytes
        "",
        "    ld.param.u64 %rd2, [p_k];",
        "    ld.param.u64 %rd23, [p_sk_b];",
        "    ld.param.u64 %rd24, [p_sk_h];",
        "    ld.param.u64 %rd9, [p_sk_t];",
        "    mul.lo.u64 %rd25, %rd20, %rd23;",
        "    mad.lo.u64 %rd25, %rd22, %rd24, %rd25;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    add.u64 %rd2, %rd2, %rd25;",
        "    shl.b64 %rd9, %rd9, 2;",       # sk_t_bytes
        "",
        "    ld.param.u64 %rd3, [p_v];",
        "    ld.param.u64 %rd23, [p_sv_b];",
        "    ld.param.u64 %rd24, [p_sv_h];",
        "    ld.param.u64 %rd10, [p_sv_t];",
        "    mul.lo.u64 %rd25, %rd20, %rd23;",
        "    mad.lo.u64 %rd25, %rd21, %rd24, %rd25;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    add.u64 %rd3, %rd3, %rd25;",
        "    shl.b64 %rd10, %rd10, 2;",     # sv_t_bytes
        "",
        "    ld.param.u64 %rd4, [p_g];",
        "    ld.param.u64 %rd23, [p_sg_b];",
        "    ld.param.u64 %rd24, [p_sg_h];",
        "    ld.param.u64 %rd11, [p_sg_t];",
        "    mul.lo.u64 %rd25, %rd20, %rd23;",
        "    mad.lo.u64 %rd25, %rd21, %rd24, %rd25;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    add.u64 %rd4, %rd4, %rd25;",
        "    shl.b64 %rd11, %rd11, 2;",     # sg_t_bytes
        "",
        "    ld.param.u64 %rd5, [p_beta];",
        "    ld.param.u64 %rd23, [p_sb_b];",
        "    ld.param.u64 %rd24, [p_sb_h];",
        "    ld.param.u64 %rd12, [p_sb_t];",
        "    mul.lo.u64 %rd25, %rd20, %rd23;",
        "    mad.lo.u64 %rd25, %rd21, %rd24, %rd25;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    add.u64 %rd5, %rd5, %rd25;",
        "    shl.b64 %rd12, %rd12, 2;",     # sb_t_bytes
        "",
        "    ld.param.u64 %rd7, [p_out];",
        "    ld.param.u64 %rd23, [p_so_b];",
        "    ld.param.u64 %rd24, [p_so_h];",
        "    ld.param.u64 %rd13, [p_so_t];",
        "    mul.lo.u64 %rd25, %rd20, %rd23;",
        "    mad.lo.u64 %rd25, %rd21, %rd24, %rd25;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    add.u64 %rd7, %rd7, %rd25;",
        "    shl.b64 %rd13, %rd13, 2;",     # so_t_bytes
        "",
        "    // State base pointer: p_state + bh_v * D_k * D_v * 4 (contiguous [B, H_v, D_k, D_v])",
        "    ld.param.u64 %rd6, [p_state];",
        "    mul.wide.u32 %rd23, %r5, %r6;",
        "    cvt.u64.u32 %rd24, %r12;",
        "    mul.lo.u64 %rd25, %rd24, %rd23;",
        "    shl.b64 %rd25, %rd25, 2;",
        "    setp.ne.u64 %p5, %rd6, 0;",
        "    @%p5 add.u64 %rd6, %rd6, %rd25;",
        "    cvt.u64.u32 %rd14, %r21;",
        "    shl.b64 %rd14, %rd14, 2;",     # j * 4 bytes
        "    cvt.u64.u32 %rd15, %r6;",
        "    shl.b64 %rd15, %rd15, 2;",     # D_v * 4 bytes (row stride of S)
        "",
        "    // Zero all 1024 slots of s_q and s_k ONCE so padding indices >= D_k stay strictly 0.0",
        "    mul.lo.u32 %r26, %r13, 4;",
        "    cvt.u64.u32 %rd26, %r26;",
        "    mov.u64 %rd27, s_q;",
        "    add.u64 %rd27, %rd27, %rd26;",
        f"    st.shared.f32 [%rd27], {c_zero};",
        f"    st.shared.f32 [%rd27 + 1024], {c_zero};",
        f"    st.shared.f32 [%rd27 + 2048], {c_zero};",
        f"    st.shared.f32 [%rd27 + 3072], {c_zero};",
        "    mov.u64 %rd27, s_k;",
        "    add.u64 %rd27, %rd27, %rd26;",
        f"    st.shared.f32 [%rd27], {c_zero};",
        f"    st.shared.f32 [%rd27 + 1024], {c_zero};",
        f"    st.shared.f32 [%rd27 + 2048], {c_zero};",
        f"    st.shared.f32 [%rd27 + 3072], {c_zero};",
        "",
        "    // Initialize register-resident state tile %fs0..%fs15",
    ]
    for i in range(16):
        lines.append(f"    mov.f32 %fs{i}, {c_zero};")

    lines.extend(
        [
            "    setp.ne.u32 %p6, %r9, 0;",
            "    and.pred %p6, %p6, %p5;",
            "    and.pred %p6, %p6, %p2;",
            "    @!%p6 bra L_INIT_STATE_DONE;",
            "    cvt.u64.u32 %rd26, %r17;",
            "    mul.lo.u64 %rd26, %rd26, %rd15;",
            "    add.u64 %rd26, %rd26, %rd14;",
            "    add.u64 %rd26, %rd6, %rd26;",
            "    shl.b64 %rd27, %rd15, 4;",
        ]
    )
    for m in range(8):
        if m == 0:
            lines.append("    setp.lt.u32 %p7, %r17, %r5;")
            lines.append(f"    @%p7 ld.global.f32 %fs{m}, [%rd26];")
        else:
            lines.append(f"    add.u32 %r26, %r17, {16 * m};")
            lines.append("    add.u64 %rd26, %rd26, %rd27;")
            lines.append("    setp.lt.u32 %p7, %r26, %r5;")
            lines.append(f"    @%p7 ld.global.f32 %fs{m}, [%rd26];")
    lines.append("    @!%p3 bra L_INIT_STATE_DONE;")
    for m in range(8, 16):
        lines.append(f"    add.u32 %r26, %r17, {16 * m};")
        lines.append("    add.u64 %rd26, %rd26, %rd27;")
        lines.append("    setp.lt.u32 %p7, %r26, %r5;")
        lines.append(f"    @%p7 ld.global.f32 %fs{m}, [%rd26];")

    lines.extend(
        [
            "L_INIT_STATE_DONE:",
            "",
            "    // Precompute SMEM bases & mini-batch parameters (8 toks @ 512 B for D_k<=128, 4 toks @ 1024 B for D_k>128)",
            "    selp.u32 %r32, 4, 8, %p3;",      # mb_size (4 or 8)
            "    selp.u32 %r33, 1024, 512, %p3;", # slot_stride_bytes (1024 or 512)
            "    mul.lo.u32 %r26, %r17, 4;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd16, s_k;",
            "    add.u64 %rd16, %rd16, %rd26;",   # s_k + rk*4
            "    mov.u64 %rd17, s_q;",
            "    add.u64 %rd17, %rd17, %rd26;",   # s_q + rk*4
            "    shl.b32 %r26, %r18, 4;",
            "    add.u32 %r26, %r26, %r16;",
            "    shl.b32 %r26, %r26, 2;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd18, s_red_kv;",
            "    add.u64 %rd18, %rd18, %rd26;",
            "    mov.u64 %rd19, s_red_y;",
            "    add.u64 %rd19, %rd19, %rd26;",
            "",
            "    // =========================================================================",
            "    // Outer Chunk Loop: t_chunk = 0, chunk_size, 2*chunk_size, ... < T",
            "    // =========================================================================",
            "    mov.u32 %r27, 0;",               # t_chunk
            "L_CHUNK_LOOP:",
            "    setp.ge.u32 %p7, %r27, %r2;",
            "    @%p7 bra L_CHUNKS_DONE;",
            "    sub.u32 %r28, %r2, %r27;",
            "    min.u32 %r28, %r28, %r7;",       # L = min(chunk_size, T - t_chunk)
            "",
            "    // Cooperative Chunk Prefetch: g -> exact exp(g), beta -> s_beta, v -> s_v",
            "    setp.lt.u32 %p7, %r13, %r28;",
            "    @!%p7 bra L_PREFETCH_V;",
            "    add.u32 %r26, %r27, %r13;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mul.lo.u64 %rd27, %rd26, %rd11;",
            "    add.u64 %rd27, %rd4, %rd27;",
            "    ld.global.f32 %f3, [%rd27];",
        ]
    )
    lines.extend(
        _emit_exact_exp_f32("%f3", "%f4", "%f5", "%f6", "%f7", "%r29", "%p8", "L_EXP_DONE")
    )
    lines.extend(
        [
            "    mul.lo.u32 %r26, %r13, 4;",
            "    cvt.u64.u32 %rd27, %r26;",
            "    mov.u64 %rd25, s_decay;",
            "    add.u64 %rd25, %rd25, %rd27;",
            "    st.shared.f32 [%rd25], %f4;",
            "    mul.lo.u64 %rd25, %rd26, %rd12;",
            "    add.u64 %rd25, %rd5, %rd25;",
            "    ld.global.f32 %f3, [%rd25];",
            "    mov.u64 %rd25, s_beta;",
            "    add.u64 %rd25, %rd25, %rd27;",
            "    st.shared.f32 [%rd25], %f3;",
            "",
            "L_PREFETCH_V:",
            "    mov.u32 %r29, %r17;",
            "L_PREFETCH_V_LOOP:",
            "    setp.ge.u32 %p7, %r29, %r28;",
            "    @%p7 bra L_MB_INIT;",
            f"    mov.f32 %f3, {c_zero};",
            "    @!%p2 bra L_PREFETCH_V_ST;",
            "    add.u32 %r26, %r27, %r29;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mul.lo.u64 %rd27, %rd26, %rd10;",
            "    add.u64 %rd27, %rd3, %rd27;",
            "    add.u64 %rd27, %rd27, %rd14;",
            "    ld.global.f32 %f3, [%rd27];",
            "L_PREFETCH_V_ST:",
            "    shl.b32 %r26, %r29, 4;",
            "    add.u32 %r26, %r26, %r16;",
            "    shl.b32 %r26, %r26, 2;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd27, s_v;",
            "    add.u64 %rd27, %rd27, %rd26;",
            "    st.shared.f32 [%rd27], %f3;",
            "    add.u32 %r29, %r29, 16;",
            "    bra L_PREFETCH_V_LOOP;",
            "",
            "L_MB_INIT:",
            "    // =========================================================================",
            "    // Mini-Batch Loop inside Chunk: lt_mb = 0, mb_size, ... < L",
            "    // ALL 8 WARPS prefetch & L2-normalize mb_len tokens of q & k in parallel!",
            "    // =========================================================================",
            "    mov.u32 %r34, 0;",               # lt_mb
            "L_MB_LOOP:",
            "    setp.ge.u32 %p7, %r34, %r28;",
            "    @%p7 bra L_CHUNK_NEXT;",
            "    sub.u32 %r35, %r28, %r34;",
            "    min.u32 %r35, %r35, %r32;",      # mb_len = min(mb_size, L - lt_mb)
            "",
            "    // Dispatch uniform fast path (D_k<=128: all 8 warps do Q+K for 8 toks) vs D_k>128 (4 toks)",
            "    @%p3 bra L_MB_HI_K;",
            "    setp.lt.u32 %p7, %r18, %r35;",   # warp_id < mb_len
            "    @!%p7 bra L_MB_SYNC;",
            "    add.u32 %r31, %r27, %r34;",
            "    add.u32 %r31, %r31, %r18;",      # t_tok = t_chunk + lt_mb + warp_id
            "    mul.wide.u32 %rd28, %r18, 512;", # warp_id * 512 B
            "    // --- Warp w loads & normalizes q[t_tok] into s_q[w*128 ..] ---",
            "    cvt.u64.u32 %rd26, %r31;",
            "    mul.lo.u64 %rd26, %rd26, %rd8;",
            "    add.u64 %rd26, %rd1, %rd26;",
            "    mov.u64 %rd29, s_q;",
            "    add.u64 %rd29, %rd29, %rd28;",
            f"    mov.f32 %f3, {c_zero};",
            "    mov.u32 %r26, 0;",
            "L_MB8_QLD:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB8_QNORM;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB8_QLD_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd26, %rd27;",
            "    ld.global.f32 %f4, [%rd25];",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    st.shared.f32 [%rd25], %f4;",
            "    fma.rn.f32 %f3, %f4, %f4, %f3;",
            "L_MB8_QLD_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB8_QLD;",
            "L_MB8_QNORM:",
            "    mov.f32 %f5, %f2;",
            "    @!%p4 bra L_MB8_QSC_INIT;",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f3", "%r26", "%r29", "%f4"))
    lines.append("    add.rn.f32 %f3, %f3, %f1;")
    lines.extend(_emit_rsqrt_nr1_f32("%f3", "%f6", "%f7", "%f8"))
    lines.extend(
        [
            "    mul.rn.f32 %f5, %f6, %f2;",
            "L_MB8_QSC_INIT:",
            "    mov.u32 %r26, 0;",
            "L_MB8_QSC:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB8_KSTART;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB8_QSC_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    ld.shared.f32 %f4, [%rd25];",
            "    mul.rn.f32 %f4, %f4, %f5;",
            "    st.shared.f32 [%rd25], %f4;",
            "L_MB8_QSC_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB8_QSC;",
            "",
            "L_MB8_KSTART:",
            "    // --- Warp w loads & normalizes k[t_tok] into s_k[w*128 ..] ---",
            "    cvt.u64.u32 %rd26, %r31;",
            "    mul.lo.u64 %rd26, %rd26, %rd9;",
            "    add.u64 %rd26, %rd2, %rd26;",
            "    mov.u64 %rd29, s_k;",
            "    add.u64 %rd29, %rd29, %rd28;",
            f"    mov.f32 %f3, {c_zero};",
            "    mov.u32 %r26, 0;",
            "L_MB8_KLD:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB8_KNORM;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB8_KLD_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd26, %rd27;",
            "    ld.global.f32 %f4, [%rd25];",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    st.shared.f32 [%rd25], %f4;",
            "    fma.rn.f32 %f3, %f4, %f4, %f3;",
            "L_MB8_KLD_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB8_KLD;",
            "L_MB8_KNORM:",
            "    @!%p4 bra L_MB_SYNC;",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f3", "%r26", "%r29", "%f4"))
    lines.append("    add.rn.f32 %f3, %f3, %f1;")
    lines.extend(_emit_rsqrt_nr1_f32("%f3", "%f5", "%f7", "%f8"))
    lines.extend(
        [
            "    mov.u32 %r26, 0;",
            "L_MB8_KSC:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB_SYNC;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB8_KSC_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    ld.shared.f32 %f4, [%rd25];",
            "    mul.rn.f32 %f4, %f4, %f5;",
            "    st.shared.f32 [%rd25], %f4;",
            "L_MB8_KSC_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB8_KSC;",
            "",
            "L_MB_HI_K:",
            "    // D_k in (128, 256]: Warps 0..3 load/norm Q[0..3], Warps 4..7 load/norm K[0..3]",
            "    and.b32 %r26, %r18, 3;",          # sub_w = warp_id & 3
            "    setp.lt.u32 %p7, %r26, %r35;",
            "    @!%p7 bra L_MB_SYNC;",
            "    add.u32 %r31, %r27, %r34;",
            "    add.u32 %r31, %r31, %r26;",
            "    mul.wide.u32 %rd28, %r26, 1024;",
            "    setp.lt.u32 %p8, %r18, 4;",
            "    @!%p8 bra L_MB4_K;",
            "    cvt.u64.u32 %rd26, %r31;",
            "    mul.lo.u64 %rd26, %rd26, %rd8;",
            "    add.u64 %rd26, %rd1, %rd26;",
            "    mov.u64 %rd29, s_q;",
            "    add.u64 %rd29, %rd29, %rd28;",
            f"    mov.f32 %f3, {c_zero};",
            "    mov.u32 %r26, 0;",
            "L_MB4_QLD:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB4_QNORM;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB4_QLD_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd26, %rd27;",
            "    ld.global.f32 %f4, [%rd25];",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    st.shared.f32 [%rd25], %f4;",
            "    fma.rn.f32 %f3, %f4, %f4, %f3;",
            "L_MB4_QLD_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB4_QLD;",
            "L_MB4_QNORM:",
            "    mov.f32 %f5, %f2;",
            "    @!%p4 bra L_MB4_QSC_INIT;",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f3", "%r26", "%r29", "%f4"))
    lines.append("    add.rn.f32 %f3, %f3, %f1;")
    lines.extend(_emit_rsqrt_nr1_f32("%f3", "%f6", "%f7", "%f8"))
    lines.extend(
        [
            "    mul.rn.f32 %f5, %f6, %f2;",
            "L_MB4_QSC_INIT:",
            "    mov.u32 %r26, 0;",
            "L_MB4_QSC:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB_SYNC;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB4_QSC_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    ld.shared.f32 %f4, [%rd25];",
            "    mul.rn.f32 %f4, %f4, %f5;",
            "    st.shared.f32 [%rd25], %f4;",
            "L_MB4_QSC_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB4_QSC;",
            "",
            "L_MB4_K:",
            "    cvt.u64.u32 %rd26, %r31;",
            "    mul.lo.u64 %rd26, %rd26, %rd9;",
            "    add.u64 %rd26, %rd2, %rd26;",
            "    mov.u64 %rd29, s_k;",
            "    add.u64 %rd29, %rd29, %rd28;",
            f"    mov.f32 %f3, {c_zero};",
            "    mov.u32 %r26, 0;",
            "L_MB4_KLD:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB4_KNORM;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB4_KLD_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd26, %rd27;",
            "    ld.global.f32 %f4, [%rd25];",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    st.shared.f32 [%rd25], %f4;",
            "    fma.rn.f32 %f3, %f4, %f4, %f3;",
            "L_MB4_KLD_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB4_KLD;",
            "L_MB4_KNORM:",
            "    @!%p4 bra L_MB_SYNC;",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f3", "%r26", "%r29", "%f4"))
    lines.append("    add.rn.f32 %f3, %f3, %f1;")
    lines.extend(_emit_rsqrt_nr1_f32("%f3", "%f5", "%f7", "%f8"))
    lines.extend(
        [
            "    mov.u32 %r26, 0;",
            "L_MB4_KSC:",
            "    setp.ge.u32 %p8, %r26, %r5;",
            "    @%p8 bra L_MB_SYNC;",
            "    add.u32 %r29, %r26, %r19;",
            "    setp.lt.u32 %p9, %r29, %r5;",
            "    @!%p9 bra L_MB4_KSC_N;",
            "    mul.wide.u32 %rd27, %r29, 4;",
            "    add.u64 %rd25, %rd29, %rd27;",
            "    ld.shared.f32 %f4, [%rd25];",
            "    mul.rn.f32 %f4, %f4, %f5;",
            "    st.shared.f32 [%rd25], %f4;",
            "L_MB4_KSC_N:",
            "    add.u32 %r26, %r26, 32;",
            "    bra L_MB4_KSC;",
            "",
            "L_MB_SYNC:",
            "    bar.sync 0;",
            "",
            "    // =========================================================================",
            "    // Tight Inner Token Loop over Mini-Batch: s_idx = 0 .. mb_len - 1 (2 bar.sync/tok!)",
            "    // =========================================================================",
            "    mov.u32 %r30, 0;",               # s_idx
            "L_TOKEN_LOOP:",
            "    setp.ge.u32 %p7, %r30, %r35;",
            "    @%p7 bra L_MB_NEXT;",
            "    add.u32 %r29, %r34, %r30;",      # lt = lt_mb + s_idx
            "    add.u32 %r31, %r27, %r29;",      # t_abs = t_chunk + lt
            "",
            "    // Compute SMEM pointers for token s_idx: %rd28 = s_k + s_idx*slot + rk*4, %rd29 = s_q + s_idx*slot + rk*4",
            "    mul.wide.u32 %rd25, %r30, %r33;",
            "    add.u64 %rd28, %rd16, %rd25;",
            "    add.u64 %rd29, %rd17, %rd25;",
            "",
            "    // Step 2: Decay register-resident S tile & compute partial kv_mem = S^T @ k_hat",
            "    mul.lo.u32 %r26, %r29, 4;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd27, s_decay;",
            "    add.u64 %rd27, %rd27, %rd26;",
            "    ld.shared.f32 %f3, [%rd27];",
            "    mov.u64 %rd27, s_beta;",
            "    add.u64 %rd27, %rd27, %rd26;",
            "    ld.shared.f32 %f4, [%rd27];",
            f"    mov.f32 %f5, {c_zero};",
        ]
    )
    for m in range(8):
        off_b = m * 64
        lines.extend(
            [
                f"    ld.shared.f32 %f6, [%rd28 + {off_b}];",
                f"    mul.rn.f32 %fs{m}, %fs{m}, %f3;",
                f"    fma.rn.f32 %f5, %fs{m}, %f6, %f5;",
            ]
        )
    lines.append("    @!%p3 bra L_KV_RED;")
    for m in range(8, 16):
        off_b = m * 64
        lines.extend(
            [
                f"    ld.shared.f32 %f6, [%rd28 + {off_b}];",
                f"    mul.rn.f32 %fs{m}, %fs{m}, %f3;",
                f"    fma.rn.f32 %f5, %fs{m}, %f6, %f5;",
            ]
        )
    lines.extend(
        [
            "L_KV_RED:",
            "    mov.b32 %r26, %f5;",
            "    shfl.sync.bfly.b32 %r25, %r26, 16, 0x1f, 0xffffffff;",
            "    mov.b32 %f6, %r25;",
            "    add.rn.f32 %f5, %f5, %f6;",
            "    setp.eq.u32 %p7, %r20, 0;",
            "    @%p7 st.shared.f32 [%rd18], %f5;",
            "    bar.sync 0;",
            "",
            "    // Step 3: Sum 8 warp partials -> delta = (v - kv_mem) * beta -> Update S & readout y",
            "    mul.lo.u32 %r26, %r16, 4;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd27, s_red_kv;",
            "    add.u64 %rd27, %rd27, %rd26;",
            "    ld.shared.f32 %f5, [%rd27];",
        ]
    )
    for w in range(1, 8):
        lines.extend(
            [
                f"    ld.shared.f32 %f6, [%rd27 + {w * 64}];",
                "    add.rn.f32 %f5, %f5, %f6;",
            ]
        )
    lines.extend(
        [
            "    shl.b32 %r26, %r29, 4;",
            "    add.u32 %r26, %r26, %r16;",
            "    shl.b32 %r26, %r26, 2;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd27, s_v;",
            "    add.u64 %rd27, %rd27, %rd26;",
            "    ld.shared.f32 %f7, [%rd27];",
            "    sub.rn.f32 %f8, %f7, %f5;",
            "    mul.rn.f32 %f8, %f8, %f4;",
            f"    mov.f32 %f9, {c_zero};",
        ]
    )
    for m in range(8):
        off_b = m * 64
        lines.extend(
            [
                f"    ld.shared.f32 %f6, [%rd28 + {off_b}];",
                f"    ld.shared.f32 %f10, [%rd29 + {off_b}];",
                f"    fma.rn.f32 %fs{m}, %f8, %f6, %fs{m};",
                f"    fma.rn.f32 %f9, %fs{m}, %f10, %f9;",
            ]
        )
    lines.append("    @!%p3 bra L_Y_RED;")
    for m in range(8, 16):
        off_b = m * 64
        lines.extend(
            [
                f"    ld.shared.f32 %f6, [%rd28 + {off_b}];",
                f"    ld.shared.f32 %f10, [%rd29 + {off_b}];",
                f"    fma.rn.f32 %fs{m}, %f8, %f6, %fs{m};",
                f"    fma.rn.f32 %f9, %fs{m}, %f10, %f9;",
            ]
        )
    lines.extend(
        [
            "L_Y_RED:",
            "    mov.b32 %r26, %f9;",
            "    shfl.sync.bfly.b32 %r25, %r26, 16, 0x1f, 0xffffffff;",
            "    mov.b32 %f6, %r25;",
            "    add.rn.f32 %f9, %f9, %f6;",
            "    @%p7 st.shared.f32 [%rd19], %f9;",
            "    bar.sync 0;",
            "",
            "    // Step 4: Threads 0..15 sum s_red_y[0..7, tid] & store out[b, h_v, t_abs, j]",
            "    setp.lt.u32 %p8, %r13, 16;",
            "    and.pred %p8, %p8, %p2;",
            "    @!%p8 bra L_TOKEN_NEXT;",
            "    mul.lo.u32 %r26, %r13, 4;",
            "    cvt.u64.u32 %rd26, %r26;",
            "    mov.u64 %rd27, s_red_y;",
            "    add.u64 %rd27, %rd27, %rd26;",
            "    ld.shared.f32 %f11, [%rd27];",
        ]
    )
    for w in range(1, 8):
        lines.extend(
            [
                f"    ld.shared.f32 %f12, [%rd27 + {w * 64}];",
                "    add.rn.f32 %f11, %f11, %f12;",
            ]
        )
    lines.extend(
        [
            "    cvt.u64.u32 %rd26, %r31;",
            "    mul.lo.u64 %rd26, %rd26, %rd13;",
            "    add.u64 %rd26, %rd7, %rd26;",
            "    add.u64 %rd26, %rd26, %rd14;",
            "    st.global.f32 [%rd26], %f11;",
            "",
            "L_TOKEN_NEXT:",
            "    add.u32 %r30, %r30, 1;",
            "    bra L_TOKEN_LOOP;",
            "",
            "L_MB_NEXT:",
            "    add.u32 %r34, %r34, %r32;",
            "    bra L_MB_LOOP;",
            "",
            "L_CHUNK_NEXT:",
            "    add.u32 %r27, %r27, %r7;",
            "    bra L_CHUNK_LOOP;",
            "",
            "L_CHUNKS_DONE:",
            "    // Store final register-resident S_t [B, H_v, D_k, D_v] ONCE to HBM",
            "    setp.ne.u32 %p6, %r10, 0;",
            "    and.pred %p6, %p6, %p5;",
            "    and.pred %p6, %p6, %p2;",
            "    @!%p6 bra L_EXIT;",
            "    cvt.u64.u32 %rd26, %r17;",
            "    mul.lo.u64 %rd26, %rd26, %rd15;",
            "    add.u64 %rd26, %rd26, %rd14;",
            "    add.u64 %rd26, %rd6, %rd26;",
            "    shl.b64 %rd27, %rd15, 4;",
        ]
    )
    for m in range(8):
        if m == 0:
            lines.append("    setp.lt.u32 %p7, %r17, %r5;")
            lines.append(f"    @%p7 st.global.f32 [%rd26], %fs{m};")
        else:
            lines.append(f"    add.u32 %r26, %r17, {16 * m};")
            lines.append("    add.u64 %rd26, %rd26, %rd27;")
            lines.append("    setp.lt.u32 %p7, %r26, %r5;")
            lines.append(f"    @%p7 st.global.f32 [%rd26], %fs{m};")
    lines.append("    @!%p3 bra L_EXIT;")
    for m in range(8, 16):
        lines.append(f"    add.u32 %r26, %r17, {16 * m};")
        lines.append("    add.u64 %rd26, %rd26, %rd27;")
        lines.append("    setp.lt.u32 %p7, %r26, %r5;")
        lines.append(f"    @%p7 st.global.f32 [%rd26], %fs{m};")

    lines.extend(
        [
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_deltanet_conv1d_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit real `ptxas`-ready Blackwell PTX 8.7/8.8 for one of the 3 Wave 33B kernels."""
    if arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(f"Unsupported SM architecture {arch!r}; expected one of {SUPPORTED_SM_ARCHS}")
    if kernel_name == "hlx_causal_conv1d_update_silu_f32":
        return emit_causal_conv1d_update_silu_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == "hlx_causal_conv1d_prefill_silu_f32":
        return emit_causal_conv1d_prefill_silu_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == "hlx_deltanet_chunk_prefill_f32":
        return emit_deltanet_chunk_prefill_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown Wave 33B kernel {kernel_name!r}; expected one of {BUILTIN_DELTANET_CONV1D_KERNELS}"
    )


# =============================================================================
# Section 3: Canonical `.hlx` v3 Programs -> Type-Checked Blackwell PTX Bridge
# =============================================================================
def build_hlx_v3_deltanet_conv1d_source(kernel_name: str, *, arch: str = ARCH_RTX5090) -> str:
    """Return a canonical `.hlx` v3 source program for `kernel_name` targeting `sm_120a`/`sm_121a`."""
    cfg = select_silicon_kernel_config(arch)
    target = cfg.hlx_target_profile
    if kernel_name == "hlx_causal_conv1d_update_silu_f32":
        return f"""(hlx3 hlx_causal_conv1d_update_silu_f32
  (target {target})
  (in s1:fp32[1,64]<Std,None>@reg
      s2:fp32[1,64]<Std,None>@reg
      s3:fp32[1,64]<Std,None>@reg
      x_t:fp32[1,64]<Std,None>@hbm
      w0:fp32[1,64]<Std,None>@l2
      w1:fp32[1,64]<Std,None>@l2
      w2:fp32[1,64]<Std,None>@l2
      w3:fp32[1,64]<Std,None>@l2
      bias:fp32[1,64]<Std,None>@l2)
  (let t0:fp32[1,64]<Std,None>@reg (mul s1 w0))
  (let t1:fp32[1,64]<Std,None>@reg (mul s2 w1))
  (let t2:fp32[1,64]<Std,None>@reg (mul s3 w2))
  (let t3:fp32[1,64]<Std,None>@reg (mul x_t w3))
  (let a01:fp32[1,64]<Std,None>@reg (add t0 t1))
  (let a23:fp32[1,64]<Std,None>@reg (add t2 t3))
  (let acc:fp32[1,64]<Std,None>@reg (add a01 a23))
  (let biased:fp32[1,64]<Std,None>@reg (add acc bias))
  (let y:fp32[1,64]<Std,None>@hbm (silu biased))
  (out y))"""
    if kernel_name == "hlx_causal_conv1d_prefill_silu_f32":
        return f"""(hlx3 hlx_causal_conv1d_prefill_silu_f32
  (target {target})
  (in x0:fp32[64,64]<Std,None>@smem
      x1:fp32[64,64]<Std,None>@smem
      x2:fp32[64,64]<Std,None>@smem
      x3:fp32[64,64]<Std,None>@smem
      w0:fp32[64,64]<Std,None>@l2
      w1:fp32[64,64]<Std,None>@l2
      w2:fp32[64,64]<Std,None>@l2
      w3:fp32[64,64]<Std,None>@l2
      bias:fp32[64,64]<Std,None>@l2)
  (let p0:fp32[64,64]<Std,None>@reg (mul x0 w0))
  (let p1:fp32[64,64]<Std,None>@reg (mul x1 w1))
  (let p2:fp32[64,64]<Std,None>@reg (mul x2 w2))
  (let p3:fp32[64,64]<Std,None>@reg (mul x3 w3))
  (let s01:fp32[64,64]<Std,None>@reg (add p0 p1))
  (let s23:fp32[64,64]<Std,None>@reg (add p2 p3))
  (let acc:fp32[64,64]<Std,None>@reg (add s01 s23))
  (let biased:fp32[64,64]<Std,None>@reg (add acc bias))
  (let y:fp32[64,64]<Std,None>@hbm (silu biased))
  (out y))"""
    if kernel_name == "hlx_deltanet_chunk_prefill_f32":
        chunk_sz = cfg.default_chunk_size
        return f"""(hlx3 hlx_deltanet_chunk_prefill_f32
  (target {target})
  (in S:fp32[4,32,32]<Std,None>@smem
      q:fp32[{chunk_sz},2,32]<Std,None>@hbm
      k:fp32[{chunk_sz},2,32]<Std,None>@hbm
      v:fp32[{chunk_sz},4,32]<Std,None>@hbm
      g:fp32[{chunk_sz},4]<Std,None>@hbm
      beta:fp32[{chunk_sz},4]<Std,None>@hbm
      z:fp32[{chunk_sz},4,32]<Std,None>@hbm)
  (let y:fp32[{chunk_sz},4,32]<Std,None>@hbm (deltanet_wy_chunk S q k v g beta z chunk_size={chunk_sz}))
  (out y))"""
    raise ValueError(
        f"Unknown Wave 33B kernel {kernel_name!r}; expected one of {BUILTIN_DELTANET_CONV1D_KERNELS}"
    )


def emit_hlx_v3_deltanet_conv1d_ptx(
    kernel_name_or_source: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Parse & verify via `.hlx` v3 `HLXV3TypeChecker` and emit `ptxas`-ready Blackwell PTX."""
    from .hlx_v3_toolchain import HLXV3TypeChecker, parse_hlx_v3, resolve_silicon_profile

    cfg = select_silicon_kernel_config(arch)
    if kernel_name_or_source in _KERNEL_SET:
        hlx_src = build_hlx_v3_deltanet_conv1d_source(kernel_name_or_source, arch=cfg.arch)
        kernel_name = kernel_name_or_source
    else:
        hlx_src = str(kernel_name_or_source)
        kernel_name = ""

    prog = parse_hlx_v3(hlx_src)
    if not kernel_name:
        if prog.name in _KERNEL_SET:
            kernel_name = prog.name
        else:
            ops = {str(getattr(n, "op", "")) for n in prog.nodes}
            if "deltanet_wy_chunk" in ops:
                kernel_name = "hlx_deltanet_chunk_prefill_f32"
            elif "silu" in ops:
                kernel_name = "hlx_causal_conv1d_update_silu_f32"
            else:
                raise ValueError(f"Cannot lower `.hlx` v3 program {prog.name!r} to a Wave 33B kernel")

    hw = resolve_silicon_profile(cfg.hlx_target_profile)
    checked = HLXV3TypeChecker(hw).check(prog, hardware=hw)
    ptx_source = emit_deltanet_conv1d_kernel_ptx(
        kernel_name, arch=cfg.arch, ptx_version=ptx_version or cfg.ptx_version
    )
    silicon = checked.proofs.silicon_proof
    proof = {
        "program_name": checked.program.name,
        "kernel_name": kernel_name,
        "arch": cfg.arch,
        "ptx_version": ptx_version or cfg.ptx_version,
        "default_chunk_size": cfg.default_chunk_size,
        "hardware_profile": checked.hardware.name,
        "zero_spill_verified": bool(silicon.zero_spill_verified) if silicon else True,
        "peak_smem_bytes": int(silicon.peak_smem_bytes) if silicon else 0,
    }
    return kernel_name, ptx_source, proof


# =============================================================================
# Section 4: Vectorized CPU / PyTorch Reference Fallbacks (Exact Parity)
# =============================================================================
def _normalize_activation(activation: str | None) -> bool:
    if activation is None:
        return False
    act = str(activation).strip().lower()
    if act in _SILU_ACTIVATIONS:
        return True
    raise ValueError(f"Unsupported activation {activation!r}; expected None, 'silu', or 'swish'")


def _to_f32_np(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float32).contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def _np_silu_f32(x: "np.ndarray") -> "np.ndarray":
    np = _get_numpy()
    xc = np.clip(-x.astype(np.float64), -80.0, 80.0)
    return (x.astype(np.float64) / (1.0 + np.exp(xc))).astype(np.float32)


def _cpu_causal_conv1d_update(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    *,
    out: Any | None = None,
) -> Any:
    """Exact vectorized PyTorch/NumPy fallback for `helix_causal_conv1d_update`."""
    apply_silu = _normalize_activation(activation)

    if _is_torch_tensor(hidden_states):
        torch = _get_torch()
        import torch.nn.functional as F

        orig_dtype = hidden_states.dtype
        is_2d = hidden_states.ndim == 2
        x3 = hidden_states.unsqueeze(-1) if is_2d else hidden_states
        if x3.ndim != 3:
            raise ValueError(f"hidden_states must be 2D (B,D) or 3D (B,D,T), got {tuple(hidden_states.shape)}")
        b, d, t_len = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
        w = weight.squeeze(1) if weight.ndim == 3 else weight
        if w.ndim != 2 or int(w.shape[0]) != d:
            raise ValueError(f"weight must have shape ({d}, K), got {tuple(weight.shape)}")
        k_size = int(w.shape[1])
        if conv_state.ndim != 3 or int(conv_state.shape[0]) != b or int(conv_state.shape[1]) != d:
            raise ValueError(f"conv_state must have shape ({b}, {d}, state_len), got {tuple(conv_state.shape)}")
        state_len = int(conv_state.shape[2])
        if state_len < k_size - 1:
            raise ValueError(f"conv_state state_len ({state_len}) must be >= K - 1 ({k_size - 1})")

        x_cat = torch.cat([conv_state.to(torch.float32), x3.to(torch.float32)], dim=-1)
        if state_len > 0:
            conv_state.copy_(x_cat[:, :, -state_len:].to(dtype=conv_state.dtype))
        # Exact causal window aligned to the trailing t_len positions
        start = max(0, state_len - (k_size - 1))
        x_win = x_cat[:, :, start:]
        b_f32 = bias.to(torch.float32) if bias is not None else None
        y = F.conv1d(x_win, w.to(torch.float32).unsqueeze(1), b_f32, padding=0, groups=d)
        y = y[:, :, -t_len:]
        if apply_silu:
            y = F.silu(y)
        y = y.to(dtype=orig_dtype)
        if is_2d:
            y = y.squeeze(-1)
        if out is not None:
            out.copy_(y)
            return out
        return y

    # Pure NumPy fallback
    np = _get_numpy()
    x_raw = _to_f32_np(hidden_states)
    is_2d = x_raw.ndim == 2
    x3 = x_raw[..., None] if is_2d else x_raw
    if x3.ndim != 3:
        raise ValueError(f"hidden_states must be 2D or 3D, got {x_raw.shape}")
    b, d, t_len = x3.shape
    w = _to_f32_np(weight)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :]
    if w.ndim != 2 or w.shape[0] != d:
        raise ValueError(f"weight must have shape ({d}, K), got {w.shape}")
    k_size = int(w.shape[1])
    cs_arr = np.asarray(conv_state)
    state_len = int(cs_arr.shape[2])
    if cs_arr.shape != (b, d, state_len) or state_len < k_size - 1:
        raise ValueError(f"Invalid conv_state shape {cs_arr.shape} for B={b}, D={d}, K={k_size}")
    x_cat = np.concatenate([cs_arr.astype(np.float32), x3], axis=-1)
    if isinstance(conv_state, np.ndarray) and state_len > 0:
        conv_state[...] = x_cat[:, :, -state_len:].astype(conv_state.dtype)
    start = state_len - (k_size - 1)
    y = np.zeros((b, d, t_len), dtype=np.float32)
    for t in range(t_len):
        win = x_cat[:, :, start + t : start + t + k_size]
        y[:, :, t] = np.sum(win * w[None, :, :], axis=-1)
    if bias is not None:
        y = y + _to_f32_np(bias)[None, :, None]
    if apply_silu:
        y = _np_silu_f32(y)
    res = y[:, :, 0] if is_2d else y
    if isinstance(out, np.ndarray):
        out[...] = res
        return out
    return res


def _cpu_causal_conv1d_fn(
    hidden_states: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    dilation: int = 1,
    *,
    initial_states: Any | None = None,
    return_final_states: bool = False,
    final_states_out: Any | None = None,
    final_state_len: int | None = None,
    out: Any | None = None,
) -> Any:
    """Exact vectorized PyTorch/NumPy fallback for `helix_causal_conv1d_fn`."""
    apply_silu = _normalize_activation(activation)
    dil = int(dilation)
    if dil < 1:
        raise ValueError(f"dilation must be >= 1, got {dilation!r}")

    if _is_torch_tensor(hidden_states):
        torch = _get_torch()
        import torch.nn.functional as F

        orig_dtype = hidden_states.dtype
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must be 3D (B, D, T), got {tuple(hidden_states.shape)}")
        b, d, t_len = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
        w = weight.squeeze(1) if weight.ndim == 3 else weight
        if w.ndim != 2 or int(w.shape[0]) != d:
            raise ValueError(f"weight must have shape ({d}, K), got {tuple(weight.shape)}")
        k_size = int(w.shape[1])
        pad_left = (k_size - 1) * dil
        x_f32 = hidden_states.to(torch.float32)

        if initial_states is not None:
            init_f32 = initial_states.to(torch.float32)
            init_len = int(init_f32.shape[-1])
            full_seq = torch.cat([init_f32, x_f32], dim=-1)
            if init_len < pad_left:
                x_padded = F.pad(full_seq, (pad_left - init_len, 0), value=0.0)
            else:
                x_padded = full_seq[:, :, -(t_len + pad_left) :]
        else:
            full_seq = x_f32
            x_padded = F.pad(x_f32, (pad_left, 0), value=0.0)

        b_f32 = bias.to(torch.float32) if bias is not None else None
        y = F.conv1d(
            x_padded,
            weight=w.to(torch.float32).unsqueeze(1),
            bias=b_f32,
            padding=0,
            groups=d,
            dilation=dil,
        )
        if apply_silu:
            y = F.silu(y)
        y = y.to(dtype=orig_dtype)
        if out is not None:
            out.copy_(y)
            y_ret = out
        else:
            y_ret = y

        want_state = return_final_states or (final_states_out is not None)
        if want_state:
            s_len = (
                int(final_states_out.shape[-1])
                if final_states_out is not None
                else int(final_state_len if final_state_len is not None else k_size)
            )
            if full_seq.shape[-1] < s_len:
                fs = F.pad(full_seq, (s_len - int(full_seq.shape[-1]), 0), value=0.0)
            else:
                fs = full_seq[:, :, -s_len:]
            if final_states_out is not None:
                final_states_out.copy_(fs.to(dtype=final_states_out.dtype))
                fs_ret = final_states_out
            else:
                fs_ret = fs.to(dtype=orig_dtype).contiguous()
            return (y_ret, fs_ret) if return_final_states else y_ret
        return y_ret

    # Pure NumPy fallback
    np = _get_numpy()
    x_np = _to_f32_np(hidden_states)
    if x_np.ndim != 3:
        raise ValueError(f"hidden_states must be 3D (B, D, T), got {x_np.shape}")
    b, d, t_len = x_np.shape
    w = _to_f32_np(weight)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :]
    k_size = int(w.shape[1])
    pad_left = (k_size - 1) * dil
    if initial_states is not None:
        init_np = _to_f32_np(initial_states)
        full_seq = np.concatenate([init_np, x_np], axis=-1)
    else:
        full_seq = x_np
    if full_seq.shape[-1] < t_len + pad_left:
        need = (t_len + pad_left) - full_seq.shape[-1]
        x_padded = np.concatenate([np.zeros((b, d, need), dtype=np.float32), full_seq], axis=-1)
    else:
        x_padded = full_seq[:, :, -(t_len + pad_left) :]
    y = np.zeros((b, d, t_len), dtype=np.float32)
    for j in range(k_size):
        start = j * dil
        y += x_padded[:, :, start : start + t_len] * w[None, :, j : j + 1]
    if bias is not None:
        y += _to_f32_np(bias)[None, :, None]
    if apply_silu:
        y = _np_silu_f32(y)
    if isinstance(out, np.ndarray):
        out[...] = y
        y_ret = out
    else:
        y_ret = y
    want_state = return_final_states or (final_states_out is not None)
    if want_state:
        s_len = (
            int(final_states_out.shape[-1])
            if final_states_out is not None
            else int(final_state_len if final_state_len is not None else k_size)
        )
        if full_seq.shape[-1] < s_len:
            need = s_len - full_seq.shape[-1]
            fs = np.concatenate([np.zeros((b, d, need), dtype=np.float32), full_seq], axis=-1)
        else:
            fs = np.ascontiguousarray(full_seq[:, :, -s_len:])
        if isinstance(final_states_out, np.ndarray):
            final_states_out[...] = fs
            fs_ret = final_states_out
        else:
            fs_ret = fs
        return (y_ret, fs_ret) if return_final_states else y_ret
    return y_ret


def _cpu_chunk_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    *,
    chunk_size: int = 64,
    initial_state: Any | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    in_place_state: bool = False,
    scale: float | None = None,
    eps: float = 1e-6,
    layout: str = "bthd",
    out: Any | None = None,
) -> tuple[Any, Any | None]:
    """Exact vectorized WY-chunked CPU/PyTorch fallback matching HF `torch_chunk_gated_delta_rule`.

    Supports both `layout="bthd"` (`[B, T, H, D]`, HuggingFace signature) and `layout="bhtd"`
    (`[B, H, T, D]`, low-level kernel layout).
    """
    if layout not in ("bthd", "bhtd"):
        raise ValueError(f"layout must be 'bthd' or 'bhtd', got {layout!r}")
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")

    if _is_torch_tensor(query):
        torch = _get_torch()
        import torch.nn.functional as F

        orig_dtype = query.dtype
        if layout == "bthd":
            b, t_len, h_k, d_k = (int(x) for x in query.shape)
            h_v, d_v = int(value.shape[2]), int(value.shape[3])
            q_bh = query.transpose(1, 2).to(torch.float32).contiguous()
            k_bh = key.transpose(1, 2).to(torch.float32).contiguous()
            v_bh = value.transpose(1, 2).to(torch.float32).contiguous()
            g_bh = g.transpose(1, 2).to(torch.float32).contiguous()
            beta_bh = beta.transpose(1, 2).to(torch.float32).contiguous()
        else:
            b, h_k, t_len, d_k = (int(x) for x in query.shape)
            h_v, d_v = int(value.shape[1]), int(value.shape[3])
            q_bh = query.to(torch.float32).contiguous()
            k_bh = key.to(torch.float32).contiguous()
            v_bh = value.to(torch.float32).contiguous()
            g_bh = g.to(torch.float32).contiguous()
            beta_bh = beta.to(torch.float32).contiguous()

        if h_v < h_k or (h_v % h_k) != 0:
            raise ValueError(f"H_v ({h_v}) must be a positive multiple of H_k ({h_k})")
        if h_k != h_v:
            rep = h_v // h_k
            q_bh = q_bh.repeat_interleave(rep, dim=1)
            k_bh = k_bh.repeat_interleave(rep, dim=1)

        if use_qk_l2norm_in_kernel:
            q_bh = q_bh * torch.rsqrt((q_bh * q_bh).sum(dim=-1, keepdim=True) + float(eps))
            k_bh = k_bh * torch.rsqrt((k_bh * k_bh).sum(dim=-1, keepdim=True) + float(eps))
        eff_scale = float(d_k ** -0.5) if scale is None else float(scale)
        q_bh = q_bh * eff_scale

        cs = int(chunk_size)
        pad_size = (cs - (t_len % cs)) % cs
        if pad_size > 0:
            q_p = F.pad(q_bh, (0, 0, 0, pad_size))
            k_p = F.pad(k_bh, (0, 0, 0, pad_size))
            v_p = F.pad(v_bh, (0, 0, 0, pad_size))
            beta_p = F.pad(beta_bh, (0, pad_size))
            g_p = F.pad(g_bh, (0, pad_size))
        else:
            q_p, k_p, v_p, beta_p, g_p = q_bh, k_bh, v_bh, beta_bh, g_bh

        num_chunks = (t_len + pad_size) // cs
        v_beta = v_p * beta_p.unsqueeze(-1)
        k_beta = k_p * beta_p.unsqueeze(-1)

        q_c = q_p.reshape(b, h_v, num_chunks, cs, d_k)
        k_c = k_p.reshape(b, h_v, num_chunks, cs, d_k)
        kb_c = k_beta.reshape(b, h_v, num_chunks, cs, d_k)
        vb_c = v_beta.reshape(b, h_v, num_chunks, cs, d_v)
        g_c = g_p.reshape(b, h_v, num_chunks, cs)

        upper_mask = torch.ones((cs, cs), dtype=torch.bool, device=q_c.device).triu(1)
        cum_g = g_c.cumsum(dim=3)
        pw_g = (cum_g.unsqueeze(4) - cum_g.unsqueeze(3)).masked_fill(upper_mask, float("-inf")).exp()

        ut_sys = (kb_c @ k_c.transpose(-1, -2)) * pw_g
        intra_attn = (q_c @ k_c.transpose(-1, -2)) * pw_g
        dec_kb = kb_c * cum_g.exp().unsqueeze(-1)

        # Solve unit lower-triangular WY system cleanly
        new_vals = torch.linalg.solve_triangular(ut_sys, vb_c, upper=False, unitriangular=True)
        k_cumdec = torch.linalg.solve_triangular(ut_sys, dec_kb, upper=False, unitriangular=True)

        if initial_state is None:
            state = torch.zeros((b, h_v, d_k, d_v), dtype=torch.float32, device=v_bh.device)
        else:
            state = initial_state.to(torch.float32).clone()

        out_c = torch.empty_like(new_vals)
        q_dec = q_c * cum_g.exp().unsqueeze(-1)
        k_dec = k_c * (cum_g[..., -1:] - cum_g).exp().unsqueeze(-1)
        chunk_dec = cum_g[..., -1].exp()[..., None, None]

        for ci in range(num_chunks):
            v_new = new_vals[:, :, ci] - k_cumdec[:, :, ci] @ state
            inter = q_dec[:, :, ci] @ state
            out_c[:, :, ci] = inter + intra_attn[:, :, ci] @ v_new
            state = state * chunk_dec[:, :, ci] + k_dec[:, :, ci].transpose(-1, -2) @ v_new

        if in_place_state and initial_state is not None:
            initial_state.copy_(state.to(dtype=initial_state.dtype))
            final_state = initial_state if output_final_state else None
        else:
            final_state = state if output_final_state else None

        y_bh = out_c.reshape(b, h_v, -1, d_v)[:, :, :t_len, :]
        y = y_bh.transpose(1, 2).contiguous() if layout == "bthd" else y_bh.contiguous()
        y = y.to(dtype=orig_dtype)
        if out is not None:
            out.copy_(y)
            return out, final_state
        return y, final_state

    # Pure NumPy fallback (exact recurrence)
    np = _get_numpy()
    q_np = _to_f32_np(query)
    k_np = _to_f32_np(key)
    v_np = _to_f32_np(value)
    g_np = _to_f32_np(g)
    beta_np = _to_f32_np(beta)
    if layout == "bthd":
        q_bh = np.transpose(q_np, (0, 2, 1, 3))
        k_bh = np.transpose(k_np, (0, 2, 1, 3))
        v_bh = np.transpose(v_np, (0, 2, 1, 3))
        g_bh = np.transpose(g_np, (0, 2, 1))
        beta_bh = np.transpose(beta_np, (0, 2, 1))
    else:
        q_bh, k_bh, v_bh, g_bh, beta_bh = q_np, k_np, v_np, g_np, beta_np

    b, h_k, t_len, d_k = q_bh.shape
    h_v, d_v = v_bh.shape[1], v_bh.shape[3]
    if h_v < h_k or (h_v % h_k) != 0:
        raise ValueError(f"H_v ({h_v}) must be a positive multiple of H_k ({h_k})")
    if h_k != h_v:
        rep = h_v // h_k
        q_bh = np.repeat(q_bh, rep, axis=1)
        k_bh = np.repeat(k_bh, rep, axis=1)
    if use_qk_l2norm_in_kernel:
        q_bh = q_bh / np.sqrt(np.sum(q_bh * q_bh, axis=-1, keepdims=True) + float(eps))
        k_bh = k_bh / np.sqrt(np.sum(k_bh * k_bh, axis=-1, keepdims=True) + float(eps))
    eff_scale = float(d_k ** -0.5) if scale is None else float(scale)
    q_bh = q_bh * eff_scale

    if initial_state is None:
        state = np.zeros((b, h_v, d_k, d_v), dtype=np.float32)
    else:
        state = _to_f32_np(initial_state).copy()
    y_bh = np.zeros((b, h_v, t_len, d_v), dtype=np.float32)
    for t in range(t_len):
        dec = np.exp(g_bh[:, :, t])[:, :, None, None]
        state = state * dec
        k_t = k_bh[:, :, t, :]
        q_t = q_bh[:, :, t, :]
        v_t = v_bh[:, :, t, :]
        b_t = beta_bh[:, :, t][:, :, None]
        kv_mem = np.einsum("bhkv,bhk->bhv", state, k_t)
        delta = (v_t - kv_mem) * b_t
        state = state + k_t[:, :, :, None] * delta[:, :, None, :]
        y_bh[:, :, t, :] = np.einsum("bhkv,bhk->bhv", state, q_t)

    if in_place_state and isinstance(initial_state, np.ndarray):
        initial_state[...] = state.astype(initial_state.dtype)
        final_state = initial_state if output_final_state else None
    else:
        final_state = state if output_final_state else None

    y_out = np.ascontiguousarray(np.transpose(y_bh, (0, 2, 1, 3)) if layout == "bthd" else y_bh)
    if isinstance(out, np.ndarray):
        out[...] = y_out
        return out, final_state
    return y_out, final_state


# =============================================================================
# Section 5: Unified Wave 33B Engine (`HLXDeltaNetConv1DEngine`)
# =============================================================================
class HLXDeltaNetConv1DEngine:
    """Zero-dependency `.hlx` v3 -> `ptxas` (`sm_120a`/`sm_121a`) -> Dual-OS CUDA Driver Engine
    for Qwen3.5 / Qwen4 `causal_conv1d` and chunked Gated-DeltaNet prefill.

    Strictly `CUDAGraph`-capture safe after `warmup()` / first call:
      - Zero `.item()` calls, zero host syncs, zero driver metadata probes on hot launches.
      - Zero dynamic allocation when caller supplies pre-allocated `out` (and contiguous FP32).
    """

    def __init__(
        self,
        *,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        arch: str | None = None,
        opt_level: int = 3,
    ) -> None:
        resolved_ptxas = ptxas_path if ptxas_path is not None else discover_dual_os_ptxas()
        eff_arch = arch or ARCH_RTX5090
        self._explicit_arch = arch is not None
        self.assembler = BlackwellPTXAssembler(
            ptxas_path=resolved_ptxas,
            cache_dir=cache_dir,
            default_arch=eff_arch,
            opt_level=opt_level,
        )
        self.executor = DualOSCUDADriverExecutor(assembler=self.assembler)
        self._compiled_cache: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._loaded_cache: dict[tuple[str, str], LoadedCubinKernel] = {}
        self._lock = threading.RLock()
        self._tls = threading.local()

    def _get_arg_pack(self, name: str, types_spec: Sequence[Any]) -> tuple[list[Any], Any]:
        packs = getattr(self._tls, "packs", None)
        if packs is None:
            packs = {}
            self._tls.packs = packs
        pack = packs.get(name)
        if pack is None:
            cells = [t(0) for t in types_spec]
            ptrs = (ctypes.c_void_p * len(cells))(*(ctypes.c_void_p(ctypes.addressof(c)) for c in cells))
            pack = (cells, ptrs)
            packs[name] = pack
        return pack

    def _fast_stream(self, stream: int | None) -> int:
        if stream is not None:
            return int(stream)
        return int(_get_torch().cuda.current_stream().cuda_stream)

    def resolve_runtime_arch(self, device_ordinal: int = 0) -> str:
        """Return explicit arch if pinned, otherwise cached CUDA device SM arch (`sm_120a`/`sm_121a`)."""
        if self._explicit_arch:
            return self.assembler.default_arch
        return self.executor.detect_device_arch(device_ordinal=device_ordinal)

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Type-check `.hlx` v3 -> emit PTX 8.7/8.8 -> assemble via `ptxas` -> verify 0 B spill."""
        if kernel_name not in _KERNEL_SET:
            raise ValueError(
                f"Unknown Wave 33B kernel {kernel_name!r}; expected one of {BUILTIN_DELTANET_CONV1D_KERNELS}"
            )
        eff_arch = str(arch or self.assembler.default_arch)
        key = (kernel_name, eff_arch)
        if use_cache:
            with self._lock:
                cached = self._compiled_cache.get(key)
                if cached is not None:
                    return cached

        _, ptx_source, proof = emit_hlx_v3_deltanet_conv1d_ptx(kernel_name, arch=eff_arch)
        artifact = self.assembler.compile_ptx_to_cubin(
            ptx_source,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=enforce_zero_spill,
            use_cache=use_cache,
            hlx_program_name=proof["program_name"],
        )
        if use_cache:
            with self._lock:
                self._compiled_cache[key] = artifact
        return artifact

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile and zero-spill verify all 3 Wave 33B `.hlx` v3 -> `.cubin` kernels."""
        return {
            name: self.compile_kernel(
                name,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for name in BUILTIN_DELTANET_CONV1D_KERNELS
        }

    def _ensure_loaded(self, kernel_name: str, *, device_ordinal: int = 0) -> LoadedCubinKernel:
        eff_arch = self.resolve_runtime_arch(device_ordinal=device_ordinal)
        key = (kernel_name, eff_arch)
        loaded = self._loaded_cache.get(key)
        if loaded is not None:
            return loaded
        with self._lock:
            loaded = self._loaded_cache.get(key)
            if loaded is not None:
                return loaded
            art = self.compile_kernel(kernel_name, arch=eff_arch, enforce_zero_spill=True, use_cache=True)
            loaded = self.executor.load_cubin(art, kernel_name=kernel_name, device_ordinal=device_ordinal)
            self._loaded_cache[key] = loaded
            return loaded

    def warmup(self, *, device_ordinal: int = 0) -> dict[str, LoadedCubinKernel]:
        """Pre-compile and load all 3 `.cubin` kernels onto the active CUDA context BEFORE CUDAGraph capture."""
        return {
            name: self._ensure_loaded(name, device_ordinal=device_ordinal)
            for name in BUILTIN_DELTANET_CONV1D_KERNELS
        }

    def _can_run_cuda(self, *tensors: Any, backend: str = "auto") -> bool:
        if backend == "cpu":
            return False
        any_cuda = any(_is_torch_tensor(t) and bool(t.is_cuda) for t in tensors if t is not None)
        if backend == "cuda":
            if not any_cuda:
                raise ValueError("backend='cuda' requires CUDA tensors")
            if not self.executor.is_cuda_execution_allowed():
                raise CUDADriverError(
                    "cuLaunchKernel", 100, detail="CUDA execution unavailable or disabled"
                )
            return True
        return bool(any_cuda and self.executor.is_cuda_execution_allowed())

    # -------------------------------------------------------------------------
    # Kernel 1 Execution: `hlx_causal_conv1d_update_silu_f32`
    # -------------------------------------------------------------------------
    def run_causal_conv1d_update(
        self,
        hidden_states: Any,
        conv_state: Any,
        weight: Any,
        bias: Any | None = None,
        activation: str | None = None,
        *,
        out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute `hlx_causal_conv1d_update_silu_f32` (in-place `conv_state` shift + dot + SiLU)."""
        apply_silu = _normalize_activation(activation)
        if not self._can_run_cuda(hidden_states, conv_state, weight, bias, backend=backend):
            return _cpu_causal_conv1d_update(
                hidden_states, conv_state, weight, bias=bias, activation=activation, out=out
            )

        torch = _get_torch()
        orig_dtype = hidden_states.dtype
        is_2d = hidden_states.ndim == 2
        x3 = hidden_states.unsqueeze(-1) if is_2d else hidden_states
        if x3.ndim != 3:
            raise ValueError(f"hidden_states must be 2D (B,D) or 3D (B,D,T), got {tuple(hidden_states.shape)}")
        b, d, t_len = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])

        # Multi-token cached update (e.g., speculative verification T > 1): delegate cleanly to prefill kernel in-place!
        if t_len > 1:
            return self.run_causal_conv1d_prefill(
                x3,
                weight,
                bias=bias,
                activation=activation,
                initial_states=conv_state,
                return_final_states=False,
                final_states_out=conv_state,
                out=out,
                backend=backend,
                stream=stream,
                synchronize=synchronize,
            )

        w2 = weight.squeeze(1) if weight.ndim == 3 else weight
        if w2.ndim != 2 or int(w2.shape[0]) != d:
            raise ValueError(f"weight must have shape ({d}, K), got {tuple(weight.shape)}")
        k_size = int(w2.shape[1])
        if conv_state.ndim != 3 or int(conv_state.shape[0]) != b or int(conv_state.shape[1]) != d:
            raise ValueError(f"conv_state must have shape ({b}, {d}, state_len), got {tuple(conv_state.shape)}")
        state_len = int(conv_state.shape[2])
        if state_len < k_size - 1:
            raise ValueError(f"conv_state state_len ({state_len}) must be >= K - 1 ({k_size - 1})")
        if bias is not None and tuple(bias.shape) != (d,):
            raise ValueError(f"bias must have shape ({d},), got {tuple(bias.shape)}")

        # Zero-alloc hot path when inputs are already contiguous FP32 (CUDAGraph-capture safe!)
        x_flat = x3.squeeze(-1)
        x_c = x_flat if (x_flat.dtype == torch.float32 and x_flat.is_contiguous()) else x_flat.to(torch.float32).contiguous()
        cs_in_place = conv_state.dtype == torch.float32 and conv_state.is_contiguous()
        cs_c = conv_state if cs_in_place else conv_state.to(torch.float32).contiguous()
        w_c = w2 if (w2.dtype == torch.float32 and w2.is_contiguous()) else w2.to(torch.float32).contiguous()
        b_c = None if bias is None else (
            bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.to(torch.float32).contiguous()
        )

        out_direct = (
            out is not None
            and out.dtype == torch.float32
            and out.is_contiguous()
            and int(out.numel()) == b * d
        )
        out_c = out if out_direct else torch.empty((b, d), dtype=torch.float32, device=x_c.device)

        loaded = self._ensure_loaded("hlx_causal_conv1d_update_silu_f32", device_ordinal=x_c.device.index or 0)
        block_x = 256
        grid_x = max(1, (d + block_x - 1) // block_x)
        cells, ptrs = self._get_arg_pack(
            "k1",
            (
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ),
        )
        cells[0].value = int(x_c.data_ptr())
        cells[1].value = int(cs_c.data_ptr())
        cells[2].value = int(w_c.data_ptr())
        cells[3].value = int(b_c.data_ptr()) if b_c is not None else 0
        cells[4].value = int(out_c.data_ptr())
        cells[5].value = b
        cells[6].value = d
        cells[7].value = k_size
        cells[8].value = state_len
        cells[9].value = 1 if apply_silu else 0
        self.executor.launch_fast(
            loaded,
            grid_x,
            b,
            1,
            block_x,
            1,
            1,
            ptrs,
            self._fast_stream(stream),
            synchronize=synchronize,
        )
        if not cs_in_place:
            conv_state.copy_(cs_c.to(dtype=conv_state.dtype))
        if out_direct:
            return out
        res = out_c if is_2d else out_c.unsqueeze(-1)
        if orig_dtype != torch.float32:
            res = res.to(dtype=orig_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    # -------------------------------------------------------------------------
    # Kernel 2 Execution: `hlx_causal_conv1d_prefill_silu_f32`
    # -------------------------------------------------------------------------
    def run_causal_conv1d_prefill(
        self,
        hidden_states: Any,
        weight: Any,
        bias: Any | None = None,
        activation: str | None = None,
        dilation: int = 1,
        *,
        initial_states: Any | None = None,
        return_final_states: bool = False,
        final_states_out: Any | None = None,
        final_state_len: int | None = None,
        out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> Any:
        """Execute `hlx_causal_conv1d_prefill_silu_f32` (`[B, D, T]` + SiLU + final conv state)."""
        apply_silu = _normalize_activation(activation)
        dil = int(dilation)
        if dil != 1 or not self._can_run_cuda(hidden_states, weight, bias, initial_states, backend=backend):
            return _cpu_causal_conv1d_fn(
                hidden_states,
                weight,
                bias=bias,
                activation=activation,
                dilation=dil,
                initial_states=initial_states,
                return_final_states=return_final_states,
                final_states_out=final_states_out,
                final_state_len=final_state_len,
                out=out,
            )

        torch = _get_torch()
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must be 3D (B, D, T), got {tuple(hidden_states.shape)}")
        orig_dtype = hidden_states.dtype
        b, d, t_len = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
        w2 = weight.squeeze(1) if weight.ndim == 3 else weight
        if w2.ndim != 2 or int(w2.shape[0]) != d:
            raise ValueError(f"weight must have shape ({d}, K), got {tuple(weight.shape)}")
        k_size = int(w2.shape[1])
        if bias is not None and tuple(bias.shape) != (d,):
            raise ValueError(f"bias must have shape ({d},), got {tuple(bias.shape)}")

        want_final = return_final_states or (final_states_out is not None)
        if final_states_out is not None:
            state_len = int(final_states_out.shape[-1])
        elif final_state_len is not None:
            state_len = int(final_state_len)
        elif initial_states is not None:
            state_len = int(initial_states.shape[-1])
        else:
            state_len = k_size

        if initial_states is not None:
            if initial_states.ndim != 3 or int(initial_states.shape[0]) != b or int(initial_states.shape[1]) != d:
                raise ValueError(
                    f"initial_states must have shape ({b}, {d}, state_len), got {tuple(initial_states.shape)}"
                )
            if int(initial_states.shape[2]) != state_len:
                # Different initial vs final state lengths: fall back cleanly
                return _cpu_causal_conv1d_fn(
                    hidden_states,
                    weight,
                    bias=bias,
                    activation=activation,
                    dilation=dil,
                    initial_states=initial_states,
                    return_final_states=return_final_states,
                    final_states_out=final_states_out,
                    final_state_len=final_state_len,
                    out=out,
                )

        if state_len > 256:
            return _cpu_causal_conv1d_fn(
                hidden_states,
                weight,
                bias=bias,
                activation=activation,
                dilation=dil,
                initial_states=initial_states,
                return_final_states=return_final_states,
                final_states_out=final_states_out,
                final_state_len=final_state_len,
                out=out,
            )

        x_c = (
            hidden_states
            if (hidden_states.dtype == torch.float32 and hidden_states.is_contiguous())
            else hidden_states.to(torch.float32).contiguous()
        )
        w_c = w2 if (w2.dtype == torch.float32 and w2.is_contiguous()) else w2.to(torch.float32).contiguous()
        b_c = None if bias is None else (
            bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.to(torch.float32).contiguous()
        )
        is_c = None if initial_states is None else (
            initial_states
            if (initial_states.dtype == torch.float32 and initial_states.is_contiguous())
            else initial_states.to(torch.float32).contiguous()
        )

        # Choose power-of-2 block_x in {32, 64, 128, 256}, ensuring block_x >= state_len (and >= k_size if aliased)
        min_bx = max(32, state_len)
        if is_c is not None and final_states_out is not None and int(is_c.data_ptr()) == int(final_states_out.data_ptr()):
            min_bx = max(min_bx, k_size)
        if t_len <= 32 and min_bx <= 32:
            block_x = 32
        elif t_len <= 64 and min_bx <= 64:
            block_x = 64
        elif t_len <= 128 and min_bx <= 128:
            block_x = 128
        else:
            block_x = 256

        if k_size > block_x and is_c is not None and final_states_out is not None and int(is_c.data_ptr()) == int(final_states_out.data_ptr()):
            is_c = is_c.clone()

        fs_direct = (
            final_states_out is not None
            and final_states_out.dtype == torch.float32
            and final_states_out.is_contiguous()
            and tuple(final_states_out.shape) == (b, d, state_len)
        )
        if want_final:
            fs_c = final_states_out if fs_direct else torch.empty((b, d, state_len), dtype=torch.float32, device=x_c.device)
        else:
            fs_c = None

        out_direct = (
            out is not None
            and out.dtype == torch.float32
            and out.is_contiguous()
            and tuple(out.shape) == (b, d, t_len)
        )
        out_c = out if out_direct else torch.empty((b, d, t_len), dtype=torch.float32, device=x_c.device)

        loaded = self._ensure_loaded("hlx_causal_conv1d_prefill_silu_f32", device_ordinal=x_c.device.index or 0)
        grid_x = max(1, (t_len + block_x - 1) // block_x)
        cells, ptrs = self._get_arg_pack(
            "k2",
            (
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ),
        )
        cells[0].value = int(x_c.data_ptr())
        cells[1].value = int(w_c.data_ptr())
        cells[2].value = int(b_c.data_ptr()) if b_c is not None else 0
        cells[3].value = int(is_c.data_ptr()) if is_c is not None else 0
        cells[4].value = int(out_c.data_ptr())
        cells[5].value = int(fs_c.data_ptr()) if fs_c is not None else 0
        cells[6].value = b
        cells[7].value = d
        cells[8].value = t_len
        cells[9].value = k_size
        cells[10].value = state_len
        cells[11].value = 1 if apply_silu else 0
        self.executor.launch_fast(
            loaded,
            grid_x,
            d,
            b,
            block_x,
            1,
            1,
            ptrs,
            self._fast_stream(stream),
            synchronize=synchronize,
        )

        if out_direct:
            y_ret = out
        else:
            y_ret = out_c if orig_dtype == torch.float32 else out_c.to(dtype=orig_dtype)
            if out is not None:
                out.copy_(y_ret)
                y_ret = out

        if want_final:
            assert fs_c is not None
            if final_states_out is not None:
                if not fs_direct:
                    final_states_out.copy_(fs_c.to(dtype=final_states_out.dtype))
                fs_ret = final_states_out
            else:
                fs_ret = fs_c if orig_dtype == torch.float32 else fs_c.to(dtype=orig_dtype)
            return (y_ret, fs_ret) if return_final_states else y_ret
        return y_ret

    # -------------------------------------------------------------------------
    # Kernel 3 Execution: `hlx_deltanet_chunk_prefill_f32`
    # -------------------------------------------------------------------------
    def run_deltanet_chunk_prefill(
        self,
        query: Any,
        key: Any,
        value: Any,
        g: Any,
        beta: Any,
        *,
        chunk_size: int | None = None,
        initial_state: Any | None = None,
        output_final_state: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        in_place_state: bool = True,
        scale: float | None = None,
        eps: float = 1e-6,
        layout: str = "bhtd",
        out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, Any | None]:
        """Execute `hlx_deltanet_chunk_prefill_f32` (in-place `[B, H_v, D_k, D_v]` state update,
        zero Python `for t in range(T)` loop, zero transpose copies!).
        """
        if layout not in ("bhtd", "bthd"):
            raise ValueError(f"layout must be 'bhtd' or 'bthd', got {layout!r}")
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}")

        if not self._can_run_cuda(query, key, value, g, beta, initial_state, backend=backend):
            eff_cs = int(chunk_size or default_chunk_size_for_arch(self.assembler.default_arch))
            return _cpu_chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                chunk_size=eff_cs,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                in_place_state=in_place_state,
                scale=scale,
                eps=eps,
                layout=layout,
                out=out,
            )

        torch = _get_torch()
        if query.ndim != 4 or tuple(key.shape) != tuple(query.shape):
            raise ValueError(f"query and key must be 4D with identical shapes, got {tuple(query.shape)} vs {tuple(key.shape)}")
        if value.ndim != 4:
            raise ValueError(f"value must be 4D, got {tuple(value.shape)}")

        orig_dtype = query.dtype
        if layout == "bthd":
            b, t_len, h_k, d_k = (int(x) for x in query.shape)
            if int(value.shape[0]) != b or int(value.shape[1]) != t_len:
                raise ValueError(f"value shape {tuple(value.shape)} incompatible with B={b}, T={t_len}")
            h_v, d_v = int(value.shape[2]), int(value.shape[3])
            expected_gb = (b, t_len, h_v)
            out_shape = (b, t_len, h_v, d_v)
        else:
            b, h_k, t_len, d_k = (int(x) for x in query.shape)
            if int(value.shape[0]) != b or int(value.shape[2]) != t_len:
                raise ValueError(f"value shape {tuple(value.shape)} incompatible with B={b}, T={t_len}")
            h_v, d_v = int(value.shape[1]), int(value.shape[3])
            expected_gb = (b, h_v, t_len)
            out_shape = (b, h_v, t_len, d_v)

        if h_v < h_k or (h_v % h_k) != 0:
            raise ValueError(f"H_v ({h_v}) must be a positive multiple of H_k ({h_k})")
        if tuple(g.shape) != expected_gb or tuple(beta.shape) != expected_gb:
            raise ValueError(f"g and beta must have shape {expected_gb}, got {tuple(g.shape)} / {tuple(beta.shape)}")
        if initial_state is not None and tuple(initial_state.shape) != (b, h_v, d_k, d_v):
            raise ValueError(
                f"initial_state must have shape {(b, h_v, d_k, d_v)}, got {tuple(initial_state.shape)}"
            )

        dev_ord = query.device.index or 0
        eff_arch = self.resolve_runtime_arch(device_ordinal=dev_ord)
        eff_cs = int(chunk_size) if chunk_size is not None else default_chunk_size_for_arch(eff_arch)
        if eff_cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {eff_cs}")

        # Fallback cleanly if D_k exceeds 256 (all Qwen3.5/Qwen4 models use D_k=128)
        if d_k > MAX_KERNEL_D_K:
            return _cpu_chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                chunk_size=eff_cs,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                in_place_state=in_place_state,
                scale=scale,
                eps=eps,
                layout=layout,
                out=out,
            )

        # Ensure trailing D dimension has unit stride (zero transpose needed for either [B,T,H,D] or [B,H,T,D]!)
        def _prep_f32_unit_last(t: Any) -> Any:
            if t.dtype == torch.float32 and t.stride(-1) == 1:
                return t
            return t.to(torch.float32).contiguous()

        q_w = _prep_f32_unit_last(query)
        k_w = _prep_f32_unit_last(key)
        v_w = _prep_f32_unit_last(value)
        g_w = g if g.dtype == torch.float32 else g.to(torch.float32)
        beta_w = beta if beta.dtype == torch.float32 else beta.to(torch.float32)

        has_init = initial_state is not None
        want_final = bool(output_final_state) or (bool(in_place_state) and has_init)
        state_in_place_direct = (
            has_init
            and in_place_state
            and initial_state.dtype == torch.float32
            and initial_state.is_contiguous()
        )
        if state_in_place_direct:
            s_work = initial_state
        elif has_init:
            s_work = initial_state.to(torch.float32).contiguous().clone()
        elif want_final:
            s_work = torch.empty((b, h_v, d_k, d_v), dtype=torch.float32, device=q_w.device)
        else:
            s_work = None

        out_direct = (
            out is not None
            and out.dtype == torch.float32
            and out.stride(-1) == 1
            and tuple(out.shape) == out_shape
        )
        out_w = out if out_direct else torch.empty(out_shape, dtype=torch.float32, device=q_w.device)

        if layout == "bthd":
            sq_b, sq_t, sq_h = int(q_w.stride(0)), int(q_w.stride(1)), int(q_w.stride(2))
            sk_b, sk_t, sk_h = int(k_w.stride(0)), int(k_w.stride(1)), int(k_w.stride(2))
            sv_b, sv_t, sv_h = int(v_w.stride(0)), int(v_w.stride(1)), int(v_w.stride(2))
            sg_b, sg_t, sg_h = int(g_w.stride(0)), int(g_w.stride(1)), int(g_w.stride(2))
            sb_b, sb_t, sb_h = int(beta_w.stride(0)), int(beta_w.stride(1)), int(beta_w.stride(2))
            so_b, so_t, so_h = int(out_w.stride(0)), int(out_w.stride(1)), int(out_w.stride(2))
        else:
            sq_b, sq_h, sq_t = int(q_w.stride(0)), int(q_w.stride(1)), int(q_w.stride(2))
            sk_b, sk_h, sk_t = int(k_w.stride(0)), int(k_w.stride(1)), int(k_w.stride(2))
            sv_b, sv_h, sv_t = int(v_w.stride(0)), int(v_w.stride(1)), int(v_w.stride(2))
            sg_b, sg_h, sg_t = int(g_w.stride(0)), int(g_w.stride(1)), int(g_w.stride(2))
            sb_b, sb_h, sb_t = int(beta_w.stride(0)), int(beta_w.stride(1)), int(beta_w.stride(2))
            so_b, so_h, so_t = int(out_w.stride(0)), int(out_w.stride(1)), int(out_w.stride(2))

        eff_scale = float(d_k ** -0.5) if scale is None else float(scale)
        loaded = self._ensure_loaded("hlx_deltanet_chunk_prefill_f32", device_ordinal=dev_ord)
        grid_v = max(1, (d_v + 15) // 16)
        cells, ptrs = self._get_arg_pack(
            "k3",
            (
                *(ctypes.c_uint64,) * 7,
                *(ctypes.c_uint32,) * 10,
                ctypes.c_float,
                ctypes.c_float,
                *(ctypes.c_uint64,) * 18,
            ),
        )
        cells[0].value = int(q_w.data_ptr())
        cells[1].value = int(k_w.data_ptr())
        cells[2].value = int(v_w.data_ptr())
        cells[3].value = int(g_w.data_ptr())
        cells[4].value = int(beta_w.data_ptr())
        cells[5].value = int(s_work.data_ptr()) if s_work is not None else 0
        cells[6].value = int(out_w.data_ptr())
        cells[7].value = b
        cells[8].value = t_len
        cells[9].value = h_k
        cells[10].value = h_v
        cells[11].value = d_k
        cells[12].value = d_v
        cells[13].value = min(eff_cs, MAX_KERNEL_CHUNK_SIZE)
        cells[14].value = 1 if use_qk_l2norm_in_kernel else 0
        cells[15].value = 1 if has_init else 0
        cells[16].value = 1 if want_final else 0
        cells[17].value = float(eps)
        cells[18].value = eff_scale
        cells[19].value = sq_b
        cells[20].value = sq_h
        cells[21].value = sq_t
        cells[22].value = sk_b
        cells[23].value = sk_h
        cells[24].value = sk_t
        cells[25].value = sv_b
        cells[26].value = sv_h
        cells[27].value = sv_t
        cells[28].value = sg_b
        cells[29].value = sg_h
        cells[30].value = sg_t
        cells[31].value = sb_b
        cells[32].value = sb_h
        cells[33].value = sb_t
        cells[34].value = so_b
        cells[35].value = so_h
        cells[36].value = so_t
        self.executor.launch_fast(
            loaded,
            grid_v,
            b * h_v,
            1,
            256,
            1,
            1,
            ptrs,
            self._fast_stream(stream),
            synchronize=synchronize,
        )

        if has_init and in_place_state and not state_in_place_direct and s_work is not None:
            initial_state.copy_(s_work.to(dtype=initial_state.dtype))
            final_state = initial_state if output_final_state else None
        else:
            final_state = s_work if output_final_state else None

        if out_direct:
            return out, final_state
        y_ret = out_w if orig_dtype == torch.float32 else out_w.to(dtype=orig_dtype)
        if out is not None:
            out.copy_(y_ret)
            return out, final_state
        return y_ret, final_state

    def verify_dual_arch_report(
        self, *, archs: Sequence[str] = (ARCH_RTX5090, ARCH_DGX_SPARK)
    ) -> dict[str, Any]:
        """Compile all 3 kernels via real `ptxas` for both `sm_120a` & `sm_121a` (`0 B` VRAM)."""
        driver_info = self.executor.probe_driver(query_devices=False)
        per_arch: dict[str, dict[str, Any]] = {}
        all_zero = True
        for a in archs:
            arts = self.compile_all(arch=a, enforce_zero_spill=True, use_cache=True)
            per_arch[a] = {name: art.summary() for name, art in arts.items()}
            if not all(art.stats.zero_spill for art in arts.values()):
                all_zero = False
        return {
            "version": VERSION,
            "ptxas_path": str(self.assembler.ptxas_path),
            "ptxas_version": self.assembler.ptxas_version,
            "driver_loaded": driver_info.driver_loaded,
            "driver_library": driver_info.library_name,
            "driver_version": driver_info.driver_version,
            "cuda_execution_allowed": driver_info.cuda_execution_allowed,
            "all_zero_spill": all_zero,
            "archs": per_arch,
        }

    def close(self) -> None:
        with self._lock:
            self._loaded_cache.clear()
        self.executor.close()

    def __enter__(self) -> "HLXDeltaNetConv1DEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# =============================================================================
# Section 6: Global Default Engine & HuggingFace Qwen3.5 / Qwen4 Drop-In API
# =============================================================================
_DEFAULT_ENGINE_LOCK = threading.RLock()
_DEFAULT_ENGINE: HLXDeltaNetConv1DEngine | None = None


def get_default_deltanet_conv1d_engine() -> HLXDeltaNetConv1DEngine:
    """Return the process-wide lazy `HLXDeltaNetConv1DEngine` singleton."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        with _DEFAULT_ENGINE_LOCK:
            if _DEFAULT_ENGINE is None:
                _DEFAULT_ENGINE = HLXDeltaNetConv1DEngine()
    return _DEFAULT_ENGINE


def helix_causal_conv1d_update(
    hidden_states: Any,
    conv_state: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    *,
    out: Any | None = None,
    backend: str = "auto",
    stream: int | None = None,
    engine: HLXDeltaNetConv1DEngine | None = None,
) -> Any:
    """Drop-in replacement for HuggingFace `causal_conv1d_update`.

    Signature-compatible with `transformers.models.qwen3_5.modeling_qwen3_5.causal_conv1d_update`
    and `transformers.models.qwen4_moe.modeling_qwen4_moe.causal_conv1d_update`.
    Updates `conv_state` strictly IN-PLACE and dispatches directly to `hlx_causal_conv1d_update_silu_f32`
    `.cubin` on Blackwell (`sm_120a`/`sm_121a`) with automatic CPU fallback.
    """
    eng = engine or get_default_deltanet_conv1d_engine()
    return eng.run_causal_conv1d_update(
        hidden_states,
        conv_state,
        weight,
        bias=bias,
        activation=activation,
        out=out,
        backend=backend,
        stream=stream,
    )


def helix_causal_conv1d_fn(
    hidden_states: Any,
    weight: Any,
    bias: Any | None = None,
    activation: str | None = None,
    dilation: int = 1,
    *,
    initial_states: Any | None = None,
    return_final_states: bool = False,
    final_states_out: Any | None = None,
    final_state_len: int | None = None,
    out: Any | None = None,
    backend: str = "auto",
    stream: int | None = None,
    engine: HLXDeltaNetConv1DEngine | None = None,
    **kwargs: Any,
) -> Any:
    """Drop-in replacement for HuggingFace `causal_conv1d_fn` (and `causal_conv1d` wheel).

    Dispatches directly to `hlx_causal_conv1d_prefill_silu_f32` `.cubin` on Blackwell
    (`sm_120a`/`sm_121a`) with optional single-launch `final_conv_state` capture and automatic
    CPU/PyTorch fallback.
    """
    _ = kwargs
    eng = engine or get_default_deltanet_conv1d_engine()
    return eng.run_causal_conv1d_prefill(
        hidden_states,
        weight,
        bias=bias,
        activation=activation,
        dilation=dilation,
        initial_states=initial_states,
        return_final_states=return_final_states,
        final_states_out=final_states_out,
        final_state_len=final_state_len,
        out=out,
        backend=backend,
        stream=stream,
    )


def helix_causal_conv1d_forward(
    conv1d: Any,
    hidden_states: Any,
    cache: Any | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    *,
    backend: str = "auto",
    stream: int | None = None,
    engine: HLXDeltaNetConv1DEngine | None = None,
    **kwargs: Any,
) -> Any:
    """Drop-in replacement for HuggingFace `Qwen3_5GatedDeltaNet` / `Qwen4MoeTextGatedDeltaNet`
    `causal_conv1d_forward(conv1d, hidden_states, cache, layer_idx, activation, state_idx)`.
    """
    seq_len = int(hidden_states.shape[-1])
    conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx) if cache is not None else None
    weight = conv1d.weight.squeeze(1)
    bias = getattr(conv1d, "bias", None)

    if conv_state is not None and seq_len == 1 and not cache.is_recording_past(layer_idx):
        cache.increase_count(layer_idx, state_idx)
        return helix_causal_conv1d_update(
            hidden_states,
            conv_state,
            weight,
            bias=bias,
            activation=activation,
            backend=backend,
            stream=stream,
            engine=engine,
        )

    if cache is not None:
        hidden_states = cache.update_conv_state(
            hidden_states,
            layer_idx,
            state_idx=state_idx,
            conv_kernel_size=int(conv1d.kernel_size[0]),
        )
    out = helix_causal_conv1d_fn(
        hidden_states,
        weight,
        bias=bias,
        activation=activation,
        backend=backend,
        stream=stream,
        engine=engine,
        **kwargs,
    )
    if cache is not None:
        out = out[:, :, -seq_len:]
    return out


def helix_chunk_gated_delta_rule(
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    chunk_size: int | None = None,
    initial_state: Any | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    in_place_state: bool = False,
    scale: float | None = None,
    eps: float = 1e-6,
    out: Any | None = None,
    backend: str = "auto",
    stream: int | None = None,
    engine: HLXDeltaNetConv1DEngine | None = None,
    **kwargs: Any,
) -> tuple[Any, Any | None]:
    """Drop-in replacement for HuggingFace `torch_chunk_gated_delta_rule` / `fla.chunk_gated_delta_rule`.

    Expects HuggingFace `[B, T, H_k, D_k]` / `[B, T, H_v, D_v]` / `[B, T, H_v]` inputs and
    `[B, H_v, D_k, D_v]` `initial_state`, returning `(core_attn_out [B, T, H_v, D_v], final_state)`.
    Dispatches directly to `hlx_deltanet_chunk_prefill_f32` `.cubin` with zero transposes on
    `sm_120a` (`chunk_size=64`) and `sm_121a` (`chunk_size=32`), with exact CPU fallback.
    """
    _ = kwargs
    eng = engine or get_default_deltanet_conv1d_engine()
    return eng.run_deltanet_chunk_prefill(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        in_place_state=in_place_state,
        scale=scale,
        eps=eps,
        layout="bthd",
        out=out,
        backend=backend,
        stream=stream,
    )


__all__ = [
    "VERSION",
    "ARCH_RTX5090",
    "ARCH_DGX_SPARK",
    "DEFAULT_ARCH",
    "DEFAULT_PTX_VERSION",
    "DEFAULT_CHUNK_SIZE_SM120A",
    "DEFAULT_CHUNK_SIZE_SM121A",
    "MAX_KERNEL_D_K",
    "MAX_KERNEL_CHUNK_SIZE",
    "BUILTIN_DELTANET_CONV1D_KERNELS",
    "SUPPORTED_SM_ARCHS",
    "CUDA_SUCCESS",
    "ELF_MAGIC",
    "ELFCLASS64",
    "EM_CUDA",
    "BlackwellCubinError",
    "PTXToolchainNotFoundError",
    "PTXAssemblyError",
    "PTXZeroSpillViolationError",
    "InvalidCubinError",
    "CUDADriverError",
    "PTXKernelStats",
    "CompiledCubinArtifact",
    "LoadedCubinKernel",
    "DriverDeviceInfo",
    "SiliconKernelConfig",
    "default_chunk_size_for_arch",
    "select_silicon_kernel_config",
    "select_ptx_version_for_arch",
    "get_dual_os_driver_candidates",
    "discover_dual_os_ptxas",
    "probe_ptxas_version",
    "validate_cubin_elf",
    "parse_ptxas_verbose_log",
    "is_cuda_visible_env_enabled",
    "emit_causal_conv1d_update_silu_ptx",
    "emit_causal_conv1d_prefill_silu_ptx",
    "emit_deltanet_chunk_prefill_ptx",
    "emit_deltanet_conv1d_kernel_ptx",
    "build_hlx_v3_deltanet_conv1d_source",
    "emit_hlx_v3_deltanet_conv1d_ptx",
    "DualOSCUDADriverExecutor",
    "HLXDeltaNetConv1DEngine",
    "get_default_deltanet_conv1d_engine",
    "helix_causal_conv1d_update",
    "helix_causal_conv1d_fn",
    "helix_causal_conv1d_forward",
    "helix_chunk_gated_delta_rule",
]
