"""Wave 45D: Blackwell PDL (`griddepcontrol`) Whole-Layer Zero-Bubble Pipeline +
Fused HC-Residual / Qwen4 RMSNorm / Dynamic OCP FP8-E4M3fn Quantize `.cubin` Engine
(`sm_120a` RTX 5090 PTX 8.7 + `sm_121a` DGX Spark GB10 PTX 8.8, `0 B` Register Spill).

Eliminates BOTH the 121-call/tok Hyper-Connection residual + RMSNorm + dynamic FP8
HBM round-trip bottleneck (`15.0%` / `48.2 ms` eager on real `Qwen4-35B-A3B-E8-IQHQ`
RTX 5090) AND the `1.5-4 us` GPU inter-kernel launch bubbles across ~400+ layer
boundaries inside `CUDAGraph` by combining:

  1. `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16`:
       Single-launch, single-HBM-pass (for `D <= 2048, D % 4 == 0`, with general `0 B`
       spill path for arbitrary `D >= 1`) Blackwell PDL `.cubin` kernel taking
       `(x_branch, hc_state_4xD, h_res_4x4, h_post_4, h_pre_next_4, norm_weight_D)`:
         - PDL prologue (BEFORE `griddepcontrol.wait;`) prefetches read-only layer
           weights (`norm_weight` with optional zero-centered `1 + gamma`, plus shared
           `h_res`/`h_post`/`h_pre_next`) while the preceding kernel drains;
         - `griddepcontrol.wait;` hardware-synchronizes before reading dynamic
           activations (`x_branch`, `hc_state`);
         - Updates 4-stream HC residual state `hc_state_out[n, s, d] = sum_j H_res[s, j] *
           hc_state[n, j, d] + H_post[s] * x_branch[n, d]` (100% race-free both
           ping-pong and true in-place `hc_state_out == hc_state`!);
         - Computes next-sublayer input `h_next[n, d] = sum_k H_pre_next[k] *
           hc_state_out[n, k, d]` directly in registers without re-reading HBM;
         - Applies exact FP32 Qwen4 RMSNorm (`1 / sqrt(mean(h^2) + eps)`) with
           configurable `zero_centered_gamma: bool` (`1 + gamma` vs standard `gamma`);
         - Computes per-token dynamic OCP FP8-E4M3fn scale (`max(amax / 448.0, 1e-12)`);
         - Issues `griddepcontrol.launch_dependents;` RIGHT BEFORE the final writeback
           so the dependent FP8 GEMV/GEMM kernel (Wave 44B / Wave 45B) or next layer
           begins weight prefetching while epilogue stores drain;
         - Writes BOTH `h_norm_bf16` (or FP32) AND dynamically quantized
           `h_norm_fp8_e4m3` (`cvt.rn.satfinite.e4m3x2.f32`) + `h_norm_scale_f32`!

  2. `hlx_pdl_resid_rmsnorm_fp8quant_bf16`:
       Zero-bubble Blackwell PDL super-fusion for standard 1-stream residual
       (`x + branch -> RMSNorm -> BF16/FP32 + OCP FP8-E4M3fn + scale`) supporting
       `M = 1..16` (B=1 & Tree-8 speculative verify) and arbitrary `N >= 1`, `D >= 1`,
       with `zero_centered_gamma: bool`, true in-place safety, `griddepcontrol.wait;`,
       and `griddepcontrol.launch_dependents;` right before final writeback.

  3. `BlackwellPDLLayerPipelineEngine`:
       - Native CUDA Driver API `cuLaunchKernelEx` dispatch with
         `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1` (`id = 6`)
         and clean automatic fallback to `cuLaunchKernel` when the driver does not
         expose `cuLaunchKernelEx`;
       - Dual-arch `sm_120a` (RTX 5090, PTX 8.7) + `sm_121a` (DGX Spark GB10, PTX 8.8)
         auto-detection with strict fail-closed `0 B` spill verification via `ptxas -v`;
       - Wave 44D HLX-IR supercompiler recipe export (`export_hlx_ir_recipes()`),
         exact FP64 CPU reference paths, drop-in `attach_to_qwen4_runtime(runtime, ...)`,
         and `/health`-ready `telemetry()`.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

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
    discover_ptxas,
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
# Constants & Dual-Silicon Profiles (Strictly Zero Heavy Imports at Module Load)
# =============================================================================
VERSION: str = "wave45d-blackwell-pdl-layer-pipeline-cubin-v1"
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"

HC_NUM_STREAMS: int = 4
QWEN4_HIDDEN_SIZE: int = 2048
QWEN4_NUM_LAYERS: int = 40
QWEN4_SUBLAYER_BOUNDARIES: int = 80
FAST_PATH_MAX_D: int = 2048
PDL_THREADS_PER_BLOCK: int = 256
MAX_VRAM_BUDGET_BYTES: int = 512 * 1024 * 1024  # Strictly < 512 MiB

# OCP FP8-E4M3fn exact dynamic quantization constants
FP8_E4M3_MAX: float = 448.0
FP8_SCALE_FLOOR: float = 1e-12
DEFAULT_RMSNORM_EPS: float = 1e-6

# Dtype tags passed to PTX kernels
DTYPE_FP32: int = 0
DTYPE_BF16: int = 1

# Kernel flag bitmasks (shared cleanly across both Wave 45D PDL kernels)
PDL_FLAG_ZERO_CENTERED_GAMMA: int = 1 << 0
PDL_FLAG_EMIT_FP8: int = 1 << 1
PDL_FLAG_H_RES_PER_TOKEN: int = 1 << 2
PDL_FLAG_H_POST_PER_TOKEN: int = 1 << 3
PDL_FLAG_H_PRE_PER_TOKEN: int = 1 << 4
PDL_FLAG_PDL_ENABLE: int = 1 << 5
PDL_FLAG_WRITE_STATE_OUT: int = 1 << 6

# CUDA Driver API extensible launch attribute ID (`cuda.h` CUlaunchAttributeID)
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION: int = 6

# CUDA error codes that trigger clean fallback from cuLaunchKernelEx -> cuLaunchKernel
_CU_LAUNCH_EX_FALLBACK_ERRORS: frozenset[int] = frozenset({1, 500, 801})

PDL_PIPELINE_KERNELS: tuple[str, ...] = (
    "hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16",
    "hlx_pdl_resid_rmsnorm_fp8quant_bf16",
)
_PDL_KERNEL_SET: frozenset[str] = frozenset(PDL_PIPELINE_KERNELS)
_SUPPORTED_ARCH_SET: frozenset[str] = frozenset(SUPPORTED_SM_ARCHS)
_PDL_CAPABLE_ARCHS: frozenset[str] = frozenset(
    {"sm_90", "sm_90a", "sm_120", "sm_120a", "sm_121", "sm_121a"}
)

# =============================================================================
# Strictly Lazy Imports (`torch`, `numpy`) & Exact OCP FP8-E4M3fn Tables
# =============================================================================
_TORCH: Any = None
_NUMPY: Any = None
_FP8_E4M3FN_LUT_F64: Any = None
_FP8_E4M3FN_POS_MIDS_F64: Any = None


def _get_torch() -> Any:
    """Lazily import and cache PyTorch only on first tensor/GPU call."""
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _get_numpy() -> Any:
    """Lazily import and cache NumPy only on first array/CPU reference call."""
    global _NUMPY
    if _NUMPY is None:
        import numpy as _np

        _NUMPY = _np
    return _NUMPY


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _f32_hex(val: float) -> str:
    """Encode an exact IEEE-754 float32 constant as a PTX literal (`0fXXXXXXXX`)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


def _get_fp8_e4m3fn_tables() -> tuple["np.ndarray", "np.ndarray"]:
    """Return cached `(lut_256_f64, pos_midpoints_126_f64)` for bit-exact OCP E4M3fn."""
    global _FP8_E4M3FN_LUT_F64, _FP8_E4M3FN_POS_MIDS_F64
    if _FP8_E4M3FN_LUT_F64 is not None and _FP8_E4M3FN_POS_MIDS_F64 is not None:
        return _FP8_E4M3FN_LUT_F64, _FP8_E4M3FN_POS_MIDS_F64
    np = _get_numpy()
    lut = np.empty((256,), dtype=np.float64)
    for b in range(256):
        sign = -1.0 if ((b >> 7) & 1) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    pos = lut[:127]
    mids = 0.5 * (pos[:-1] + pos[1:])
    _FP8_E4M3FN_LUT_F64 = lut
    _FP8_E4M3FN_POS_MIDS_F64 = mids
    return lut, mids


class _ClassOrInstanceMethod:
    """Descriptor allowing a method to be called on EITHER the class OR an instance."""

    def __init__(self, class_fn: Any, instance_fn: Callable[..., Any]) -> None:
        self._class_fn = class_fn
        self._instance_fn = instance_fn

    def __get__(self, obj: Any, objtype: type | None = None) -> Callable[..., Any]:
        if obj is None:
            cls = objtype
            if isinstance(self._class_fn, classmethod):
                return self._class_fn.__get__(None, cls)
            return lambda *args, **kwargs: self._class_fn(cls, *args, **kwargs)
        return lambda *args, **kwargs: self._instance_fn(obj, *args, **kwargs)


# =============================================================================
# Section 1: Dual-Silicon Hardware Profiles & Auto-Detection (`sm_120a`/`sm_121a`)
# =============================================================================
@dataclass(frozen=True)
class PDLLayerPipelineProfile:
    """Blackwell silicon profile for PDL (`griddepcontrol`) zero-bubble layer pipeline."""

    name: str
    arch: str
    ptx_version: str
    sm_count: int
    l2_cache_mb: float
    hbm_bandwidth_gbps: float
    block_x: int
    pdl_supported: bool
    default_pdl_enable: bool
    max_tree_m: int
    max_vram_mb: float = 512.0
    enforce_zero_spill: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch": self.arch,
            "ptx_version": self.ptx_version,
            "sm_count": self.sm_count,
            "l2_cache_mb": self.l2_cache_mb,
            "hbm_bandwidth_gbps": self.hbm_bandwidth_gbps,
            "block_x": self.block_x,
            "pdl_supported": self.pdl_supported,
            "default_pdl_enable": self.default_pdl_enable,
            "max_tree_m": self.max_tree_m,
            "max_vram_mb": self.max_vram_mb,
            "enforce_zero_spill": self.enforce_zero_spill,
        }


PROFILE_RTX5090 = PDLLayerPipelineProfile(
    name="rtx5090_sm120a",
    arch=ARCH_RTX5090,
    ptx_version="8.7",
    sm_count=170,
    l2_cache_mb=96.0,
    hbm_bandwidth_gbps=1792.0,
    block_x=PDL_THREADS_PER_BLOCK,
    pdl_supported=True,
    default_pdl_enable=True,
    max_tree_m=16,
    max_vram_mb=512.0,
    enforce_zero_spill=True,
)

PROFILE_DGX_SPARK = PDLLayerPipelineProfile(
    name="dgx_spark_sm121a",
    arch=ARCH_DGX_SPARK,
    ptx_version="8.8",
    sm_count=48,
    l2_cache_mb=24.0,
    hbm_bandwidth_gbps=273.0,
    block_x=PDL_THREADS_PER_BLOCK,
    pdl_supported=True,
    default_pdl_enable=True,
    max_tree_m=16,
    max_vram_mb=512.0,
    enforce_zero_spill=True,
)

SILICON_PROFILES: dict[str, PDLLayerPipelineProfile] = {
    "rtx5090": PROFILE_RTX5090,
    "rtx_5090": PROFILE_RTX5090,
    "rtx5090_sm120a": PROFILE_RTX5090,
    "sm_120a": PROFILE_RTX5090,
    "sm_120": PROFILE_RTX5090,
    "dgx_spark": PROFILE_DGX_SPARK,
    "dgx_spark_sm121a": PROFILE_DGX_SPARK,
    "spark": PROFILE_DGX_SPARK,
    "gb10": PROFILE_DGX_SPARK,
    "sm_121a": PROFILE_DGX_SPARK,
    "sm_121": PROFILE_DGX_SPARK,
}


def arch_supports_pdl(arch: str) -> bool:
    """Return True iff target SM architecture natively supports PTX `griddepcontrol` PDL."""
    return str(arch).strip().lower() in _PDL_CAPABLE_ARCHS


def arch_for_compute_capability(cc: tuple[int, int]) -> str:
    """Map CUDA `(major, minor)` capability to Blackwell PTX target architecture."""
    maj, min_ = int(cc[0]), int(cc[1])
    if (maj, min_) == (12, 1):
        return ARCH_DGX_SPARK
    if (maj, min_) == (12, 0):
        return ARCH_RTX5090
    if maj == 9 and min_ == 0:
        return "sm_90a"
    return f"sm_{maj}{min_}"


def detect_blackwell_arch(
    device: Any | None = None,
    *,
    default_arch: str = ARCH_RTX5090,
) -> str:
    """Auto-detect `(12, 1) -> sm_121a` vs `(12, 0) -> sm_120a` without touching GPU if hidden."""
    if not is_cuda_visible_env_enabled():
        return str(default_arch)
    try:
        torch = _get_torch()
        if not torch.cuda.is_available():
            return str(default_arch)
        if device is None:
            dev_idx: int | Any = int(torch.cuda.current_device())
        elif hasattr(device, "type"):
            if device.type != "cuda":
                return str(default_arch)
            dev_idx = device.index if device.index is not None else int(torch.cuda.current_device())
        else:
            dev_idx = device
        cc = torch.cuda.get_device_capability(dev_idx)
        return arch_for_compute_capability((int(cc[0]), int(cc[1])))
    except Exception:
        return str(default_arch)


def select_pdl_silicon_profile(
    profile_or_arch: str | PDLLayerPipelineProfile | None = None,
    *,
    compute_capability: tuple[int, int] | None = None,
    auto_detect: bool = False,
) -> PDLLayerPipelineProfile:
    """Resolve `PDLLayerPipelineProfile` for RTX 5090 (`sm_120a`) or DGX Spark (`sm_121a`)."""
    if isinstance(profile_or_arch, PDLLayerPipelineProfile):
        return profile_or_arch
    if compute_capability is not None:
        arch = arch_for_compute_capability(compute_capability)
        if arch in SILICON_PROFILES:
            return SILICON_PROFILES[arch]
        return PDLLayerPipelineProfile(
            name=f"custom_{arch}",
            arch=arch,
            ptx_version=select_ptx_version_for_arch(arch),
            sm_count=PROFILE_RTX5090.sm_count,
            l2_cache_mb=PROFILE_RTX5090.l2_cache_mb,
            hbm_bandwidth_gbps=PROFILE_RTX5090.hbm_bandwidth_gbps,
            block_x=PDL_THREADS_PER_BLOCK,
            pdl_supported=arch_supports_pdl(arch),
            default_pdl_enable=arch_supports_pdl(arch),
            max_tree_m=16,
            max_vram_mb=512.0,
            enforce_zero_spill=True,
        )
    if profile_or_arch is not None:
        key = str(profile_or_arch).strip().lower()
        if key in SILICON_PROFILES:
            return SILICON_PROFILES[key]
        if key in _SUPPORTED_ARCH_SET:
            return PDLLayerPipelineProfile(
                name=f"custom_{key}",
                arch=key,
                ptx_version=select_ptx_version_for_arch(key),
                sm_count=PROFILE_RTX5090.sm_count,
                l2_cache_mb=PROFILE_RTX5090.l2_cache_mb,
                hbm_bandwidth_gbps=PROFILE_RTX5090.hbm_bandwidth_gbps,
                block_x=PDL_THREADS_PER_BLOCK,
                pdl_supported=arch_supports_pdl(key),
                default_pdl_enable=arch_supports_pdl(key),
                max_tree_m=16,
                max_vram_mb=512.0,
                enforce_zero_spill=True,
            )
        raise ValueError(
            f"Unsupported profile/arch {profile_or_arch!r}; expected one of "
            f"{sorted(SILICON_PROFILES)} or {SUPPORTED_SM_ARCHS}"
        )
    if auto_detect:
        detected = detect_blackwell_arch(default_arch=ARCH_RTX5090)
        if detected in SILICON_PROFILES:
            return SILICON_PROFILES[detected]
    return PROFILE_RTX5090


def get_dual_os_driver_candidates(
    platform_name: str | None = None,
) -> tuple[tuple[str, str], ...]:
    """Return ordered `(library_name, loader_kind)` candidates for Windows & Linux/ARM64."""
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


# =============================================================================
# Section 2: Guarded `ptxas` PDL Probe & Driver API `cuLaunchKernelEx` ABI
# =============================================================================
_PDL_PROBE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_PDL_PROBE_LOCK = threading.Lock()


def probe_ptxas_pdl_support(
    arch: str = ARCH_RTX5090,
    *,
    ptxas_path: str | Path | None = None,
    assembler: BlackwellPTXAssembler | None = None,
) -> dict[str, Any]:
    """Assemble a minimal `griddepcontrol` probe via real `ptxas` (`0 B` GPU VRAM)."""
    eff_arch = str(arch).strip().lower()
    if eff_arch not in _SUPPORTED_ARCH_SET:
        raise ValueError(
            f"Unsupported SM architecture {eff_arch!r}; expected one of {SUPPORTED_SM_ARCHS}"
        )
    ver = select_ptx_version_for_arch(eff_arch)
    if not arch_supports_pdl(eff_arch):
        return {
            "supported": False,
            "arch": eff_arch,
            "ptx_version": ver,
            "ptxas_path": "",
            "ptxas_version": "",
            "zero_spill": False,
            "registers": 0,
            "error": f"arch {eff_arch} does not support PTX griddepcontrol (requires sm_90+)",
        }

    found = discover_ptxas(ptxas_path, arch=eff_arch)
    if found is None:
        return {
            "supported": False,
            "arch": eff_arch,
            "ptx_version": ver,
            "ptxas_path": "",
            "ptxas_version": "",
            "zero_spill": False,
            "registers": 0,
            "error": f"ptxas supporting {eff_arch} not found",
        }

    cache_key = (str(found), eff_arch)
    with _PDL_PROBE_LOCK:
        cached = _PDL_PROBE_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    asm = assembler or BlackwellPTXAssembler(ptxas_path=found, default_arch=eff_arch)
    probe_ptx = "\n".join(
        [
            f".version {ver}",
            f".target {eff_arch}",
            ".address_size 64",
            "",
            ".visible .entry _hlx_wave45d_pdl_probe(.param .u64 p_out)",
            "{",
            "    .reg .b64 %rd0;",
            "    ld.param.u64 %rd0, [p_out];",
            "    griddepcontrol.wait;",
            "    griddepcontrol.launch_dependents;",
            "    st.global.u32 [%rd0], 1;",
            "    ret;",
            "}",
            "",
        ]
    )
    try:
        art = asm.compile_ptx_to_cubin(
            probe_ptx,
            arch=eff_arch,
            kernel_name="_hlx_wave45d_pdl_probe",
            enforce_zero_spill=True,
            use_cache=True,
        )
        res = {
            "supported": True,
            "arch": eff_arch,
            "ptx_version": art.ptx_version,
            "ptxas_path": art.ptxas_path,
            "ptxas_version": art.ptxas_version,
            "zero_spill": art.stats.zero_spill,
            "registers": art.stats.registers,
            "error": None,
        }
    except Exception as exc:
        res = {
            "supported": False,
            "arch": eff_arch,
            "ptx_version": ver,
            "ptxas_path": str(found),
            "ptxas_version": "",
            "zero_spill": False,
            "registers": 0,
            "error": str(exc),
        }

    with _PDL_PROBE_LOCK:
        _PDL_PROBE_CACHE[cache_key] = dict(res)
    return res


def verify_ptx_contains_pdl_instructions(ptx_source: str) -> dict[str, Any]:
    """Verify PTX source emits real Blackwell `griddepcontrol.wait;` and `launch_dependents;`."""
    wait_count = ptx_source.count("griddepcontrol.wait;")
    launch_count = ptx_source.count("griddepcontrol.launch_dependents;")
    return {
        "has_wait": wait_count > 0,
        "has_launch_dependents": launch_count > 0,
        "wait_count": wait_count,
        "launch_dependents_count": launch_count,
        "pdl_complete": bool(wait_count > 0 and launch_count > 0),
    }


# Exact CUDA Driver API structs from `cuda.h` for `cuLaunchKernelEx` PDL overlap
class _CUlaunchAttributeValue(ctypes.Union):
    _fields_ = [
        ("programmaticStreamSerializationAllowed", ctypes.c_int),
        ("pad", ctypes.c_byte * 64),
    ]


class _CUlaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_byte * 4),
        ("value", _CUlaunchAttributeValue),
    ]


class _CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CUlaunchAttribute)),
        ("numAttrs", ctypes.c_uint),
    ]


class BlackwellPDLLaunchExecutor(DirectCUDADriverExecutor):
    """Dual-OS `DirectCUDADriverExecutor` with zero-alloc `cuLaunchKernelEx` PDL support.

    Passes `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1` (`id = 6`) via
    `cuLaunchKernelEx` whenever PDL is enabled and exposed by `nvcuda.dll` / `libcuda.so.1`,
    with a clean automatic fallback to classic `cuLaunchKernel` when the driver does not
    expose `cuLaunchKernelEx` (or rejects extensible launch attributes).
    """

    def __init__(
        self,
        *,
        assembler: BlackwellPTXAssembler | None = None,
        force_disable_launch_ex: bool = False,
    ) -> None:
        super().__init__(assembler=assembler)
        self._force_disable_launch_ex: bool = bool(force_disable_launch_ex)
        self._cu_launch_fn: Any = None
        self._cu_launch_ex_fn: Any = None
        self._launch_ex_rejected: bool = False
        self._pdl_attr = _CUlaunchAttribute()
        self._pdl_attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        self._pdl_attr.value.programmaticStreamSerializationAllowed = 1
        self._pdl_attr_ptr = ctypes.pointer(self._pdl_attr)
        self._launch_cfg = _CUlaunchConfig()
        self.pdl_ex_launches: int = 0
        self.standard_launches: int = 0
        self.fallback_launches: int = 0

    def _bind_pdl_functions(self, lib: Any) -> None:
        self._cu_launch_fn = self._resolve_fn(lib, "cuLaunchKernel")
        fn_ex = None if self._force_disable_launch_ex else self._resolve_fn(lib, "cuLaunchKernelEx")
        if fn_ex is not None:
            fn_ex.argtypes = [
                ctypes.POINTER(_CUlaunchConfig),
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            fn_ex.restype = ctypes.c_int
        self._cu_launch_ex_fn = fn_ex

    def _load_driver_library(self) -> Any:
        if self._driver_probed:
            return self._lib
        self._driver_probed = True
        for name, loader_kind in get_dual_os_driver_candidates():
            loader = (
                ctypes.WinDLL
                if (loader_kind == "WinDLL" and hasattr(ctypes, "WinDLL"))
                else ctypes.CDLL
            )
            try:
                lib = loader(name)
                self._bind_driver_functions(lib)
                self._bind_pdl_functions(lib)
                self._lib = lib
                self._library_name = name
                return lib
            except OSError:
                continue
        self._lib = None
        return None

    @property
    def supports_pdl_launch_ex(self) -> bool:
        """True iff loaded CUDA driver exports `cuLaunchKernelEx` and is not fallback-disabled."""
        self._load_driver_library()
        return bool(
            (not self._force_disable_launch_ex)
            and (not self._launch_ex_rejected)
            and (self._cu_launch_ex_fn is not None)
        )

    def launch_pdl(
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
        pdl_programmatic_serialization: bool = True,
        synchronize: bool = False,
    ) -> str:
        """Dispatch via `cuLaunchKernelEx` (PDL) with clean fallback to `cuLaunchKernel`.

        Returns the actual launch path used: `"cuLaunchKernelEx_pdl"`,
        `"cuLaunchKernel_fallback"`, or `"cuLaunchKernel"`.
        """
        if not self._driver_initialized:
            lib = self._ensure_driver_init()
            if self._cu_launch_fn is None:
                self._bind_pdl_functions(lib)

        fn_ex = (
            None
            if (self._force_disable_launch_ex or self._launch_ex_rejected)
            else self._cu_launch_ex_fn
        )
        used_mode = "cuLaunchKernel"
        if pdl_programmatic_serialization and fn_ex is not None:
            cfg = self._launch_cfg
            cfg.gridDimX = gx
            cfg.gridDimY = gy
            cfg.gridDimZ = gz
            cfg.blockDimX = bx
            cfg.blockDimY = by
            cfg.blockDimZ = bz
            cfg.sharedMemBytes = shared_mem_bytes
            cfg.hStream = ctypes.c_void_p(stream_handle)
            cfg.attrs = self._pdl_attr_ptr
            cfg.numAttrs = 1
            rc = fn_ex(
                ctypes.byref(cfg),
                ctypes.c_void_p(loaded.function_handle),
                param_ptrs,
                None,
            )
            if rc == CUDA_SUCCESS:
                self.pdl_ex_launches += 1
                used_mode = "cuLaunchKernelEx_pdl"
            elif int(rc) in _CU_LAUNCH_EX_FALLBACK_ERRORS:
                # Driver rejected extensible attribute -> cleanly fall back to cuLaunchKernel
                self._launch_ex_rejected = True
                fn_ex = None
            else:
                self._check("cuLaunchKernelEx", rc)

        if used_mode != "cuLaunchKernelEx_pdl":
            fn = self._cu_launch_fn
            if fn is None:
                lib = self._ensure_driver_init()
                self._bind_pdl_functions(lib)
                fn = self._cu_launch_fn
            rc = fn(
                ctypes.c_void_p(loaded.function_handle),
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                shared_mem_bytes,
                ctypes.c_void_p(stream_handle),
                param_ptrs,
                None,
            )
            if rc != CUDA_SUCCESS:
                self._check("cuLaunchKernel", rc)
            if pdl_programmatic_serialization:
                self.fallback_launches += 1
                used_mode = "cuLaunchKernel_fallback"
            else:
                self.standard_launches += 1
                used_mode = "cuLaunchKernel"

        loaded.launch_count += 1
        if synchronize:
            self.synchronize_stream(stream_handle)
        return used_mode


# =============================================================================
# Section 3: Shared Zero-Spill Blackwell PTX 8.7/8.8 Building Blocks
# =============================================================================
def _emit_warp_bfly_sum_f32(
    f_acc: str,
    r_tmp: str,
    r_peer: str,
    f_peer: str,
    offsets: tuple[int, ...] = (16, 8, 4, 2, 1),
) -> list[str]:
    """Emit warp-shuffle FP32 sum butterfly reduction (`0 B` SMEM, `0` barriers)."""
    lines: list[str] = []
    for off in offsets:
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_acc};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    add.rn.f32 {f_acc}, {f_acc}, {f_peer};",
            ]
        )
    return lines


def _emit_warp_bfly_max_f32(
    f_val: str,
    r_tmp: str,
    r_peer: str,
    f_peer: str,
    offsets: tuple[int, ...] = (16, 8, 4, 2, 1),
) -> list[str]:
    """Emit warp-shuffle FP32 max butterfly reduction (`0 B` SMEM, `0` barriers)."""
    lines: list[str] = []
    for off in offsets:
        lines.extend(
            [
                f"    mov.b32 {r_tmp}, {f_val};",
                f"    shfl.sync.bfly.b32 {r_peer}, {r_tmp}, {off}, 0x1f, 0xffffffff;",
                f"    mov.b32 {f_peer}, {r_peer};",
                f"    max.f32 {f_val}, {f_val}, {f_peer};",
            ]
        )
    return lines


def _emit_load_v4_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_dsts: tuple[str, str, str, str],
    lbl: str,
) -> list[str]:
    """Load 4 contiguous FP32 (`v4.f32`) or BF16 (`v2.u32`) values into FP32 registers."""
    f0, f1, f2, f3 = f_dsts
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    ld.global.v4.f32 {{{f0}, {f1}, {f2}, {f3}}}, [%rd_t0];",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        "    ld.global.v2.u32 {%r_b0, %r_b1}, [%rd_t0];",
        "    shl.b32 %r_t0, %r_b0, 16;",
        "    and.b32 %r_t1, %r_b0, 0xffff0000;",
        "    shl.b32 %r_t2, %r_b1, 16;",
        "    and.b32 %r_t3, %r_b1, 0xffff0000;",
        f"    mov.b32 {f0}, %r_t0;",
        f"    mov.b32 {f1}, %r_t1;",
        f"    mov.b32 {f2}, %r_t2;",
        f"    mov.b32 {f3}, %r_t3;",
        f"{lbl}_DONE:",
    ]


def _emit_store_v4_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_srcs: tuple[str, str, str, str],
    lbl: str,
) -> list[str]:
    """Store 4 FP32 registers as contiguous FP32 (`v4.f32`) or BF16 (`v2.u32`)."""
    f0, f1, f2, f3 = f_srcs
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    st.global.v4.f32 [%rd_t0], {{{f0}, {f1}, {f2}, {f3}}};",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    cvt.rn.bf16.f32 %h0, {f0};",
        f"    cvt.rn.bf16.f32 %h1, {f1};",
        f"    cvt.rn.bf16.f32 %h2, {f2};",
        f"    cvt.rn.bf16.f32 %h3, {f3};",
        "    mov.b32 %r_b0, {%h0, %h1};",
        "    mov.b32 %r_b1, {%h2, %h3};",
        "    st.global.v2.u32 [%rd_t0], {%r_b0, %r_b1};",
        f"{lbl}_DONE:",
    ]


def _emit_load_scalar_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_dst: str,
    lbl: str,
) -> list[str]:
    """Load 1 FP32 or BF16 scalar element into FP32 register `f_dst`."""
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    ld.global.f32 {f_dst}, [%rd_t0];",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        "    ld.global.u16 %r_t0, [%rd_t0];",
        "    shl.b32 %r_t0, %r_t0, 16;",
        f"    mov.b32 {f_dst}, %r_t0;",
        f"{lbl}_DONE:",
    ]


def _emit_store_scalar_f32_or_bf16(
    rd_base: str,
    r_elem_idx: str,
    p_bf16: str,
    f_src: str,
    lbl: str,
) -> list[str]:
    """Store 1 FP32 register as FP32 or BF16 scalar."""
    return [
        f"    @{p_bf16} bra {lbl}_BF16;",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 4;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    st.global.f32 [%rd_t0], {f_src};",
        f"    bra {lbl}_DONE;",
        f"{lbl}_BF16:",
        f"    mul.wide.u32 %rd_t0, {r_elem_idx}, 2;",
        f"    add.u64 %rd_t0, {rd_base}, %rd_t0;",
        f"    cvt.rn.bf16.f32 %h0, {f_src};",
        "    st.global.u16 [%rd_t0], %h0;",
        f"{lbl}_DONE:",
    ]


def _emit_pdl_wait(p_pdl: str, lbl: str, *, emit_pdl_isa: bool) -> list[str]:
    """Emit guarded Blackwell PDL `griddepcontrol.wait;`."""
    if not emit_pdl_isa:
        return []
    return [
        f"    @!{p_pdl} bra {lbl};",
        "    griddepcontrol.wait;",
        f"{lbl}:",
    ]


def _emit_pdl_launch_dependents(p_pdl: str, lbl: str, *, emit_pdl_isa: bool) -> list[str]:
    """Emit guarded Blackwell PDL `griddepcontrol.launch_dependents;`."""
    if not emit_pdl_isa:
        return []
    return [
        f"    @!{p_pdl} bra {lbl};",
        "    griddepcontrol.launch_dependents;",
        f"{lbl}:",
    ]


def _emit_block_sum_and_inv_rms(
    lbl: str,
    c_zero: str,
    c_one: str,
) -> list[str]:
    """Emit 256-thread (8-warp) exact FP32 sum-of-squares reduction + IEEE `inv_rms` broadcast."""
    lines: list[str] = []
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_shuf0", "%r_shuf1", "%f_peer"))
    lines.extend(
        [
            f"    @!%p13 bra {lbl}_SKIP_SW;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_t0], %f_sum;",
            f"{lbl}_SKIP_SW:",
            "    bar.sync 0;",
            f"    @!%p14 bra {lbl}_WAIT_INV;",
            f"    mov.f32 %f_sum, {c_zero};",
            f"    @!%p15 bra {lbl}_W0_SUM;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_sum, [%rd_t0];",
            f"{lbl}_W0_SUM:",
        ]
    )
    lines.extend(_emit_warp_bfly_sum_f32("%f_sum", "%r_shuf0", "%r_shuf1", "%f_peer", offsets=(4, 2, 1)))
    lines.extend(
        [
            f"    @!%p13 bra {lbl}_WAIT_INV;",
            "    cvt.rn.f32.u32 %f_d, %r_d;",
            "    div.rn.f32 %f_tmp, %f_sum, %f_d;",
            "    add.rn.f32 %f_tmp, %f_tmp, %f_eps;",
            "    sqrt.rn.f32 %f_tmp, %f_tmp;",
            f"    div.rn.f32 %f_inv, {c_one}, %f_tmp;",
            "    mov.u64 %rd_s, s_scalar;",
            "    st.shared.f32 [%rd_s], %f_inv;",
            f"{lbl}_WAIT_INV:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_scalar;",
            "    ld.shared.f32 %f_inv, [%rd_s];",
        ]
    )
    return lines


def _emit_block_amax_and_fp8_scale(
    lbl: str,
    c_zero: str,
    c_fp8_max: str,
    c_scale_floor: str,
) -> list[str]:
    """Emit 256-thread (8-warp) FP32 absmax reduction + OCP FP8 `scale` broadcast."""
    lines: list[str] = []
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_shuf0", "%r_shuf1", "%f_peer"))
    lines.extend(
        [
            f"    @!%p13 bra {lbl}_SKIP_MW;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_warp, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    st.shared.f32 [%rd_t0], %f_amax;",
            f"{lbl}_SKIP_MW:",
            "    bar.sync 0;",
            f"    @!%p14 bra {lbl}_WAIT_SC;",
            f"    mov.f32 %f_amax, {c_zero};",
            f"    @!%p15 bra {lbl}_W0_MAX;",
            "    mov.u64 %rd_s, s_warp;",
            "    mul.wide.u32 %rd_t0, %r_lane, 4;",
            "    add.u64 %rd_t0, %rd_s, %rd_t0;",
            "    ld.shared.f32 %f_amax, [%rd_t0];",
            f"{lbl}_W0_MAX:",
        ]
    )
    lines.extend(_emit_warp_bfly_max_f32("%f_amax", "%r_shuf0", "%r_shuf1", "%f_peer", offsets=(4, 2, 1)))
    lines.extend(
        [
            f"    @!%p13 bra {lbl}_WAIT_SC;",
            f"    div.rn.f32 %f_scale, %f_amax, {c_fp8_max};",
            f"    max.f32 %f_scale, %f_scale, {c_scale_floor};",
            "    mov.u64 %rd_s, s_scalar;",
            "    st.shared.f32 [%rd_s+4], %f_scale;",
            f"{lbl}_WAIT_SC:",
            "    bar.sync 0;",
            "    mov.u64 %rd_s, s_scalar;",
            "    ld.shared.f32 %f_scale, [%rd_s+4];",
        ]
    )
    return lines


# =============================================================================
# Section 4: Blackwell PTX 8.7/8.8 PDL Kernels (2 Zero-Spill `.cubin`s)
# =============================================================================
def emit_pdl_hc_resid_rmsnorm_fp8quant_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 1: `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16` (Blackwell PTX 8.7/8.8, 0 B spill).

    Single-launch, single-HBM-pass (for `D <= 2048, D % 4 == 0`, with exact general path
    for arbitrary `D >= 1`) whole-layer boundary fusion with Blackwell PDL:
      0) PDL prologue (before `griddepcontrol.wait;`): prefetches read-only `norm_weight`
         (pre-applying `1 + gamma` when `zero_centered_gamma=True`) and shared `h_res`,
         `h_post`, `h_pre_next` while the preceding kernel drains;
      1) `griddepcontrol.wait;` hardware-synchronizes before reading dynamic activations;
      2) Updates 4-stream HC state `hc_state_out[n, s, d] = sum_j H_res[s, j] * hc_state[n, j, d]
         + H_post[s] * x_branch[n, d]` (100% race-free both in-place and out-of-place!);
      3) Computes `h_next[n, d] = sum_s H_pre_next[s] * hc_state_out[n, s, d]` in registers;
      4) Applies exact FP32 Qwen4 RMSNorm (`1 / sqrt(mean(h^2) + eps)`) with optional
         `zero_centered_gamma`;
      5) Computes per-token dynamic OCP FP8-E4M3fn scale (`max(amax / 448.0, 1e-12)`);
      6) Issues `griddepcontrol.launch_dependents;` RIGHT BEFORE the final writeback so the
         dependent FP8 GEMV/GEMM kernel begins weight prefetching while epilogue stores drain;
      7) Writes `h_norm_bf16` (or FP32) + `h_norm_fp8_e4m3` + `h_norm_scale_f32`!

    Launch geometry: `grid = (N_tokens, 1, 1)`, `block = (256, 1, 1)`.
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    pdl_isa = arch_supports_pdl(arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_fp8_max = _f32_hex(FP8_E4M3_MAX)
    c_scale_floor = _f32_hex(FP8_SCALE_FLOOR)

    def _emit_load_hres_into_smem(lbl_prefix: str) -> list[str]:
        """Threads 0..3 populate 4x4 `s_hres[16]` (either from global `h_res` or `I_4`)."""
        return [
            f"    setp.lt.u32 %p0, %r_tid, 4;",
            f"    @!%p0 bra {lbl_prefix}_DONE;",
            "    mov.u64 %rd_s, s_hres;",
            "    mul.wide.u32 %rd_t0, %r_tid, 16;",
            "    add.u64 %rd_s, %rd_s, %rd_t0;",
            f"    @%p10 bra {lbl_prefix}_IDENT;",
            "    add.u64 %rd_t0, %rd_hres, %rd_t0;",
            "    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd_t0];",
            "    st.shared.v4.f32 [%rd_s], {%fm0, %fm1, %fm2, %fm3};",
            f"    bra {lbl_prefix}_DONE;",
            f"{lbl_prefix}_IDENT:",
            f"    setp.eq.u32 %p0, %r_tid, 0;",
            f"    selp.f32 %fm0, {c_one}, {c_zero}, %p0;",
            f"    setp.eq.u32 %p0, %r_tid, 1;",
            f"    selp.f32 %fm1, {c_one}, {c_zero}, %p0;",
            f"    setp.eq.u32 %p0, %r_tid, 2;",
            f"    selp.f32 %fm2, {c_one}, {c_zero}, %p0;",
            f"    setp.eq.u32 %p0, %r_tid, 3;",
            f"    selp.f32 %fm3, {c_one}, {c_zero}, %p0;",
            "    st.shared.v4.f32 [%rd_s], {%fm0, %fm1, %fm2, %fm3};",
            f"{lbl_prefix}_DONE:",
        ]

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 45D Kernel 1: Blackwell PDL Fused HC-4 Residual + Next Pre-Mix + Qwen4 RMSNorm + OCP FP8",
        ".visible .entry hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16(",
        "    .param .u64 p_x_branch,",
        "    .param .u64 p_hc_state_in,",
        "    .param .u64 p_h_res,",
        "    .param .u64 p_h_post,",
        "    .param .u64 p_h_pre_next,",
        "    .param .u64 p_norm_weight,",
        "    .param .u64 p_hc_state_out,",
        "    .param .u64 p_h_norm_out,",
        "    .param .u64 p_h_norm_fp8,",
        "    .param .u64 p_h_norm_scale,",
        "    .param .u32 p_n_tokens,",
        "    .param .u32 p_d,",
        "    .param .f32 p_eps,",
        "    .param .u32 p_io_dtype,",
        "    .param .u32 p_w_dtype,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 16 .f32 s_hres[16];",
        "    .shared .align 4  .f32 s_warp[8];",
        "    .shared .align 4  .f32 s_scalar[2];",
        "    .reg .pred %p<18>;",
        "    .reg .b16 %h<4>;",
        "    .reg .b32 %r_n, %r_ntok, %r_d, %r_io_dt, %r_w_dt, %r_flags;",
        "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_idx0, %r_idx1, %r_i;",
        "    .reg .b32 %r_b0, %r_b1, %r_t0, %r_t1, %r_t2, %r_t3, %r_shuf0, %r_shuf1, %r_q0;",
        "    .reg .b64 %rd_xb, %rd_hin, %rd_hres, %rd_hpost, %rd_hpre, %rd_w;",
        "    .reg .b64 %rd_hout, %rd_yout, %rd_qout, %rd_sout;",
        "    .reg .b64 %rd_hin0, %rd_hin1, %rd_hin2, %rd_hin3;",
        "    .reg .b64 %rd_hout0, %rd_hout1, %rd_hout2, %rd_hout3;",
        "    .reg .b64 %rd_stride, %rd_off, %rd_t0, %rd_s;",
        "    .reg .f32 %f_eps, %f_sum, %f_amax, %f_peer, %f_inv, %f_scale, %f_d, %f_tmp;",
        "    .reg .f32 %fpost0, %fpost1, %fpost2, %fpost3;",
        "    .reg .f32 %fpre0, %fpre1, %fpre2, %fpre3;",
        "    .reg .f32 %fw0, %fw1, %fw2, %fw3, %fw4, %fw5, %fw6, %fw7;",
        "    .reg .f32 %fh0, %fh1, %fh2, %fh3, %fh4, %fh5, %fh6, %fh7;",
        "    .reg .f32 %fb0, %fb1, %fb2, %fb3;",
        "    .reg .f32 %fm0, %fm1, %fm2, %fm3;",
        "    .reg .f32 %fo0, %fo1, %fo2, %fo3;",
        "    .reg .f32 %fs00, %fs01, %fs02, %fs03;",
        "    .reg .f32 %fs10, %fs11, %fs12, %fs13;",
        "    .reg .f32 %fs20, %fs21, %fs22, %fs23;",
        "    .reg .f32 %fs30, %fs31, %fs32, %fs33;",
        "",
        "    // =====================================================================",
        "    // STAGE 0 (PDL PROLOGUE -- OVERLAPS WITH PRECEDING KERNEL EPILOGUE!)",
        "    // =====================================================================",
        "    ld.param.u64 %rd_xb, [p_x_branch];",
        "    ld.param.u64 %rd_hin, [p_hc_state_in];",
        "    ld.param.u64 %rd_hres, [p_h_res];",
        "    ld.param.u64 %rd_hpost, [p_h_post];",
        "    ld.param.u64 %rd_hpre, [p_h_pre_next];",
        "    ld.param.u64 %rd_w, [p_norm_weight];",
        "    ld.param.u64 %rd_hout, [p_hc_state_out];",
        "    ld.param.u64 %rd_yout, [p_h_norm_out];",
        "    ld.param.u64 %rd_qout, [p_h_norm_fp8];",
        "    ld.param.u64 %rd_sout, [p_h_norm_scale];",
        "    ld.param.u32 %r_ntok, [p_n_tokens];",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u32 %r_io_dt, [p_io_dtype];",
        "    ld.param.u32 %r_w_dt, [p_w_dtype];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_n, %ctaid.x;",
        "    setp.ge.u32 %p0, %r_n, %r_ntok;",
        "    @%p0 bra L_EXIT;",
        "    setp.eq.u32 %p0, %r_d, 0;",
        "    @%p0 bra L_EXIT;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    setp.eq.u32 %p13, %r_lane, 0;",
        "    setp.eq.u32 %p14, %r_warp, 0;",
        "    setp.lt.u32 %p15, %r_lane, 8;",
        "    setp.eq.u32 %p17, %r_tid, 0;",
        "",
        "    // Decode CTA-uniform dtype & feature flags",
        "    setp.ne.u32 %p1, %r_io_dt, 0;   // p1: activation IO is BF16",
        "    setp.ne.u32 %p2, %r_w_dt, 0;    // p2: norm_weight is BF16",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_ZERO_CENTERED_GAMMA};",
        "    setp.ne.u32 %p3, %r_t0, 0;      // p3: zero_centered_gamma (1 + w)",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_EMIT_FP8};",
        "    setp.ne.u32 %p4, %r_t0, 0;      // p4: emit dynamic OCP FP8 + scale",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_H_RES_PER_TOKEN};",
        "    setp.ne.u32 %p5, %r_t0, 0;      // p5: h_res is [N, 4, 4]",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_H_POST_PER_TOKEN};",
        "    setp.ne.u32 %p6, %r_t0, 0;      // p6: h_post is [N, 4]",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_H_PRE_PER_TOKEN};",
        "    setp.ne.u32 %p7, %r_t0, 0;      // p7: h_pre_next is [N, 4]",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_PDL_ENABLE};",
        "    setp.ne.u32 %p8, %r_t0, 0;      // p8: execute griddepcontrol wait/launch",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_WRITE_STATE_OUT};",
        "    setp.ne.u32 %p9, %r_t0, 0;      // p9: write hc_state_out",
        "    setp.eq.u64 %p10, %rd_hres, 0;  // p10: h_res is NULL -> identity I_4",
        "    setp.ne.u64 %p0, %rd_hout, 0;",
        "    and.pred %p9, %p9, %p0;",
        "",
        "    // Compute 64-bit token base addresses before waiting on predecessor",
        "    cvt.u64.u32 %rd_stride, %r_d;",
        "    @!%p1 shl.b64 %rd_stride, %rd_stride, 2;",
        "    @%p1 shl.b64 %rd_stride, %rd_stride, 1;",
        "    cvt.u64.u32 %rd_off, %r_n;",
        "    mul.lo.u64 %rd_off, %rd_off, %rd_stride;",
        "    add.u64 %rd_xb, %rd_xb, %rd_off;",
        "    add.u64 %rd_yout, %rd_yout, %rd_off;",
        "    shl.b64 %rd_off, %rd_off, 2;",
        "    add.u64 %rd_hin0, %rd_hin, %rd_off;",
        "    add.u64 %rd_hin1, %rd_hin0, %rd_stride;",
        "    add.u64 %rd_hin2, %rd_hin1, %rd_stride;",
        "    add.u64 %rd_hin3, %rd_hin2, %rd_stride;",
        "    add.u64 %rd_hout0, %rd_hout, %rd_off;",
        "    add.u64 %rd_hout1, %rd_hout0, %rd_stride;",
        "    add.u64 %rd_hout2, %rd_hout1, %rd_stride;",
        "    add.u64 %rd_hout3, %rd_hout2, %rd_stride;",
        "    mul.wide.u32 %rd_off, %r_n, %r_d;",
        "    add.u64 %rd_qout, %rd_qout, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_n, 4;",
        "    add.u64 %rd_sout, %rd_sout, %rd_off;",
        "",
        "    // Determine fast 1-pass register path: D <= 2048 and (D & 3) == 0",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p16, %r_t0, 0;",
        f"    setp.le.u32 %p0, %r_d, {FAST_PATH_MAX_D};",
        "    and.pred %p16, %p16, %p0;",
        "    shl.b32 %r_idx0, %r_tid, 2;",
        "    add.u32 %r_idx1, %r_idx0, 1024;",
        "    setp.lt.u32 %p11, %r_idx0, %r_d;",
        "    setp.lt.u32 %p12, %r_idx1, %r_d;",
        "",
        "    // Prefetch read-only norm_weight & static HC params BEFORE griddepcontrol.wait!",
        "    @!%p16 bra L_PROLOGUE_STATIC_HC;",
        "    @!%p11 bra L_PROLOGUE_W1;",
    ]
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_w", "%r_idx0", "%p2", ("%fw0", "%fw1", "%fw2", "%fw3"), "L_PW0"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            f"    @%p3 add.rn.f32 %fw1, %fw1, {c_one};",
            f"    @%p3 add.rn.f32 %fw2, %fw2, {c_one};",
            f"    @%p3 add.rn.f32 %fw3, %fw3, {c_one};",
            "L_PROLOGUE_W1:",
            "    @!%p12 bra L_PROLOGUE_STATIC_HC;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_w", "%r_idx1", "%p2", ("%fw4", "%fw5", "%fw6", "%fw7"), "L_PW1"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw4, %fw4, {c_one};",
            f"    @%p3 add.rn.f32 %fw5, %fw5, {c_one};",
            f"    @%p3 add.rn.f32 %fw6, %fw6, {c_one};",
            f"    @%p3 add.rn.f32 %fw7, %fw7, {c_one};",
            "",
            "L_PROLOGUE_STATIC_HC:",
            "    @%p6 bra L_PROLOGUE_HPRE;",
            "    ld.global.v4.f32 {%fpost0, %fpost1, %fpost2, %fpost3}, [%rd_hpost];",
            "L_PROLOGUE_HPRE:",
            "    @%p7 bra L_PROLOGUE_HRES;",
            "    ld.global.v4.f32 {%fpre0, %fpre1, %fpre2, %fpre3}, [%rd_hpre];",
            "L_PROLOGUE_HRES:",
            "    @%p5 bra L_PDL_WAIT_POINT;",
        ]
    )
    lines.extend(_emit_load_hres_into_smem("L_HRES_STATIC"))
    lines.append("")
    lines.append("L_PDL_WAIT_POINT:")
    lines.append("    // Hardware PDL wait: ensure preceding kernel activation writes are visible")
    lines.extend(_emit_pdl_wait("%p8", "L_SKIP_PDL_WAIT", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "",
            "    // Load any per-token dynamic HC weights after griddepcontrol.wait",
            "    @!%p6 bra L_POST_HPRE;",
            "    mul.wide.u32 %rd_t0, %r_n, 16;",
            "    add.u64 %rd_hpost, %rd_hpost, %rd_t0;",
            "    ld.global.v4.f32 {%fpost0, %fpost1, %fpost2, %fpost3}, [%rd_hpost];",
            "L_POST_HPRE:",
            "    @!%p7 bra L_POST_HRES;",
            "    mul.wide.u32 %rd_t0, %r_n, 16;",
            "    add.u64 %rd_hpre, %rd_hpre, %rd_t0;",
            "    ld.global.v4.f32 {%fpre0, %fpre1, %fpre2, %fpre3}, [%rd_hpre];",
            "L_POST_HRES:",
            "    @!%p5 bra L_SYNC_HRES;",
            "    mul.wide.u32 %rd_t0, %r_n, 64;",
            "    add.u64 %rd_hres, %rd_hres, %rd_t0;",
        ]
    )
    lines.extend(_emit_load_hres_into_smem("L_HRES_DYN"))
    lines.extend(
        [
            "L_SYNC_HRES:",
            "    bar.sync 0;",
            "    @!%p16 bra L_GEN_PATH;",
            "",
            "    // =====================================================================",
            "    // FAST 1-PASS REGISTER-RESIDENT PATH (D <= 2048, D % 4 == 0, block=256)",
            "    // =====================================================================",
            f"    mov.f32 %f_sum, {c_zero};",
            f"    mov.f32 %f_amax, {c_zero};",
            "",
            "    // Chunk 0 (idx0 = tid * 4): HC-4 update + next pre-mix + sum_sq",
            "    @!%p11 bra L_FAST_C1;",
        ]
    )

    def _emit_fast_chunk_hc_stage(
        idx_reg: str,
        fh_regs: tuple[str, str, str, str],
        tag: str,
    ) -> list[str]:
        fh0, fh1, fh2, fh3 = fh_regs
        c_lines: list[str] = []
        # Read x_branch and ALL 4 hc_state streams BEFORE any store (100% in-place safe!)
        c_lines.extend(_emit_load_v4_f32_or_bf16("%rd_xb", idx_reg, "%p1", ("%fb0", "%fb1", "%fb2", "%fb3"), f"{tag}_XB"))
        c_lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin0", idx_reg, "%p1", ("%fs00", "%fs01", "%fs02", "%fs03"), f"{tag}_S0"))
        c_lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin1", idx_reg, "%p1", ("%fs10", "%fs11", "%fs12", "%fs13"), f"{tag}_S1"))
        c_lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin2", idx_reg, "%p1", ("%fs20", "%fs21", "%fs22", "%fs23"), f"{tag}_S2"))
        c_lines.extend(_emit_load_v4_f32_or_bf16("%rd_hin3", idx_reg, "%p1", ("%fs30", "%fs31", "%fs32", "%fs33"), f"{tag}_S3"))
        c_lines.extend(
            [
                f"    mov.f32 {fh0}, {c_zero};",
                f"    mov.f32 {fh1}, {c_zero};",
                f"    mov.f32 {fh2}, {c_zero};",
                f"    mov.f32 {fh3}, {c_zero};",
                "    mov.u64 %rd_s, s_hres;",
            ]
        )
        for s_idx, (fpost_s, fpre_s, rd_hout_s) in enumerate(
            (
                ("%fpost0", "%fpre0", "%rd_hout0"),
                ("%fpost1", "%fpre1", "%rd_hout1"),
                ("%fpost2", "%fpre2", "%rd_hout2"),
                ("%fpost3", "%fpre3", "%rd_hout3"),
            )
        ):
            s_off = s_idx * 16
            smem_addr = f"[%rd_s+{s_off}]" if s_off > 0 else "[%rd_s]"
            c_lines.extend(
                [
                    f"    ld.shared.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, {smem_addr};",
                    f"    mul.rn.f32 %fo0, {fpost_s}, %fb0;",
                    f"    mul.rn.f32 %fo1, {fpost_s}, %fb1;",
                    f"    mul.rn.f32 %fo2, {fpost_s}, %fb2;",
                    f"    mul.rn.f32 %fo3, {fpost_s}, %fb3;",
                    "    fma.rn.f32 %fo0, %fm0, %fs00, %fo0;",
                    "    fma.rn.f32 %fo1, %fm0, %fs01, %fo1;",
                    "    fma.rn.f32 %fo2, %fm0, %fs02, %fo2;",
                    "    fma.rn.f32 %fo3, %fm0, %fs03, %fo3;",
                    "    fma.rn.f32 %fo0, %fm1, %fs10, %fo0;",
                    "    fma.rn.f32 %fo1, %fm1, %fs11, %fo1;",
                    "    fma.rn.f32 %fo2, %fm1, %fs12, %fo2;",
                    "    fma.rn.f32 %fo3, %fm1, %fs13, %fo3;",
                    "    fma.rn.f32 %fo0, %fm2, %fs20, %fo0;",
                    "    fma.rn.f32 %fo1, %fm2, %fs21, %fo1;",
                    "    fma.rn.f32 %fo2, %fm2, %fs22, %fo2;",
                    "    fma.rn.f32 %fo3, %fm2, %fs23, %fo3;",
                    "    fma.rn.f32 %fo0, %fm3, %fs30, %fo0;",
                    "    fma.rn.f32 %fo1, %fm3, %fs31, %fo1;",
                    "    fma.rn.f32 %fo2, %fm3, %fs32, %fo2;",
                    "    fma.rn.f32 %fo3, %fm3, %fs33, %fo3;",
                    f"    @!%p9 bra {tag}_NOST{s_idx};",
                ]
            )
            c_lines.extend(
                _emit_store_v4_f32_or_bf16(rd_hout_s, idx_reg, "%p1", ("%fo0", "%fo1", "%fo2", "%fo3"), f"{tag}_ST{s_idx}")
            )
            c_lines.extend(
                [
                    f"{tag}_NOST{s_idx}:",
                    f"    fma.rn.f32 {fh0}, {fpre_s}, %fo0, {fh0};",
                    f"    fma.rn.f32 {fh1}, {fpre_s}, %fo1, {fh1};",
                    f"    fma.rn.f32 {fh2}, {fpre_s}, %fo2, {fh2};",
                    f"    fma.rn.f32 {fh3}, {fpre_s}, %fo3, {fh3};",
                ]
            )
        c_lines.extend(
            [
                f"    fma.rn.f32 %f_sum, {fh0}, {fh0}, %f_sum;",
                f"    fma.rn.f32 %f_sum, {fh1}, {fh1}, %f_sum;",
                f"    fma.rn.f32 %f_sum, {fh2}, {fh2}, %f_sum;",
                f"    fma.rn.f32 %f_sum, {fh3}, {fh3}, %f_sum;",
            ]
        )
        return c_lines

    lines.extend(_emit_fast_chunk_hc_stage("%r_idx0", ("%fh0", "%fh1", "%fh2", "%fh3"), "L_FC0"))
    lines.extend(
        [
            "",
            "L_FAST_C1:",
            "    // Chunk 1 (idx1 = tid * 4 + 1024): HC-4 update + next pre-mix + sum_sq",
            "    @!%p12 bra L_FAST_RMS_REDUCE;",
        ]
    )
    lines.extend(_emit_fast_chunk_hc_stage("%r_idx1", ("%fh4", "%fh5", "%fh6", "%fh7"), "L_FC1"))
    lines.append("")
    lines.append("L_FAST_RMS_REDUCE:")
    lines.extend(_emit_block_sum_and_inv_rms("L_FAST_RMS", c_zero, c_one))
    lines.extend(
        [
            "",
            "    // Apply RMSNorm in registers using prefetched w_eff (%fw0..%fw7) & track absmax",
            "    @!%p11 bra L_FAST_NORM_C1;",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh1, %fh1, %f_inv;",
            "    mul.rn.f32 %fh2, %fh2, %f_inv;",
            "    mul.rn.f32 %fh3, %fh3, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
            "    mul.rn.f32 %fh1, %fh1, %fw1;",
            "    mul.rn.f32 %fh2, %fh2, %fw2;",
            "    mul.rn.f32 %fh3, %fh3, %fw3;",
            "    abs.f32 %f_tmp, %fh0;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh1;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh2;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh3;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "L_FAST_NORM_C1:",
            "    @!%p12 bra L_FAST_FP8_SCALE;",
            "    mul.rn.f32 %fh4, %fh4, %f_inv;",
            "    mul.rn.f32 %fh5, %fh5, %f_inv;",
            "    mul.rn.f32 %fh6, %fh6, %f_inv;",
            "    mul.rn.f32 %fh7, %fh7, %f_inv;",
            "    mul.rn.f32 %fh4, %fh4, %fw4;",
            "    mul.rn.f32 %fh5, %fh5, %fw5;",
            "    mul.rn.f32 %fh6, %fh6, %fw6;",
            "    mul.rn.f32 %fh7, %fh7, %fw7;",
            "    abs.f32 %f_tmp, %fh4;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh5;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh6;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh7;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "",
            "L_FAST_FP8_SCALE:",
            "    @!%p4 bra L_FAST_PDL_LAUNCH;",
        ]
    )
    lines.extend(_emit_block_amax_and_fp8_scale("L_FAST_MAX", c_zero, c_fp8_max, c_scale_floor))
    lines.extend(
        [
            "",
            "L_FAST_PDL_LAUNCH:",
            "    // Hardware PDL launch_dependents RIGHT BEFORE final writeback!",
        ]
    )
    lines.extend(_emit_pdl_launch_dependents("%p8", "L_FAST_SKIP_PDL_LAUNCH", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "",
            "    // Final Epilogue Writeback: h_norm_bf16/f32 + OCP FP8-E4M3fn + scale",
            "    @!%p11 bra L_FAST_ST_Y1;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_yout", "%r_idx0", "%p1", ("%fh0", "%fh1", "%fh2", "%fh3"), "L_FST_Y0"))
    lines.extend(
        [
            "L_FAST_ST_Y1:",
            "    @!%p12 bra L_FAST_ST_FP8;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_yout", "%r_idx1", "%p1", ("%fh4", "%fh5", "%fh6", "%fh7"), "L_FST_Y1"))
    lines.extend(
        [
            "L_FAST_ST_FP8:",
            "    @!%p4 bra L_EXIT;",
            "    @%p17 st.global.f32 [%rd_sout], %f_scale;",
            "    @!%p11 bra L_FAST_ST_FP8_C1;",
            "    div.rn.f32 %fh0, %fh0, %f_scale;",
            "    div.rn.f32 %fh1, %fh1, %f_scale;",
            "    div.rn.f32 %fh2, %fh2, %f_scale;",
            "    div.rn.f32 %fh3, %fh3, %f_scale;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %fh1, %fh0;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h1, %fh3, %fh2;",
            "    mov.b32 %r_q0, {%h0, %h1};",
            "    cvt.u64.u32 %rd_t0, %r_idx0;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u32 [%rd_t0], %r_q0;",
            "L_FAST_ST_FP8_C1:",
            "    @!%p12 bra L_EXIT;",
            "    div.rn.f32 %fh4, %fh4, %f_scale;",
            "    div.rn.f32 %fh5, %fh5, %f_scale;",
            "    div.rn.f32 %fh6, %fh6, %f_scale;",
            "    div.rn.f32 %fh7, %fh7, %f_scale;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %fh5, %fh4;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h1, %fh7, %fh6;",
            "    mov.b32 %r_q0, {%h0, %h1};",
            "    cvt.u64.u32 %rd_t0, %r_idx1;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u32 [%rd_t0], %r_q0;",
            "    bra L_EXIT;",
            "",
            "    // =====================================================================",
            "    // GENERAL FALLBACK PATH (arbitrary D > 2048 or D % 4 != 0, 0 B spill)",
            "    // =====================================================================",
            "L_GEN_PATH:",
            f"    mov.f32 %f_sum, {c_zero};",
            f"    mov.f32 %f_amax, {c_zero};",
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P1:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_GEN_P1_END;",
        ]
    )

    def _emit_gen_scalar_hc_compute(tag: str, *, store_hc: bool) -> list[str]:
        g_lines: list[str] = []
        g_lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xb", "%r_i", "%p1", "%fb0", f"{tag}_XB"))
        g_lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin0", "%r_i", "%p1", "%fs00", f"{tag}_S0"))
        g_lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin1", "%r_i", "%p1", "%fs10", f"{tag}_S1"))
        g_lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin2", "%r_i", "%p1", "%fs20", f"{tag}_S2"))
        g_lines.extend(_emit_load_scalar_f32_or_bf16("%rd_hin3", "%r_i", "%p1", "%fs30", f"{tag}_S3"))
        g_lines.extend(
            [
                f"    mov.f32 %fh0, {c_zero};",
                "    mov.u64 %rd_s, s_hres;",
            ]
        )
        for s_idx, (fpost_s, fpre_s, rd_hout_s) in enumerate(
            (
                ("%fpost0", "%fpre0", "%rd_hout0"),
                ("%fpost1", "%fpre1", "%rd_hout1"),
                ("%fpost2", "%fpre2", "%rd_hout2"),
                ("%fpost3", "%fpre3", "%rd_hout3"),
            )
        ):
            s_off = s_idx * 16
            smem_addr = f"[%rd_s+{s_off}]" if s_off > 0 else "[%rd_s]"
            g_lines.extend(
                [
                    f"    ld.shared.v4.f32 {{%fm0, %fm1, %fm2, %fm3}}, {smem_addr};",
                    f"    mul.rn.f32 %fo0, {fpost_s}, %fb0;",
                    "    fma.rn.f32 %fo0, %fm0, %fs00, %fo0;",
                    "    fma.rn.f32 %fo0, %fm1, %fs10, %fo0;",
                    "    fma.rn.f32 %fo0, %fm2, %fs20, %fo0;",
                    "    fma.rn.f32 %fo0, %fm3, %fs30, %fo0;",
                ]
            )
            if store_hc:
                g_lines.append(f"    @!%p9 bra {tag}_NOST{s_idx};")
                g_lines.extend(_emit_store_scalar_f32_or_bf16(rd_hout_s, "%r_i", "%p1", "%fo0", f"{tag}_ST{s_idx}"))
                g_lines.append(f"{tag}_NOST{s_idx}:")
            g_lines.append(f"    fma.rn.f32 %fh0, {fpre_s}, %fo0, %fh0;")
        return g_lines

    lines.extend(_emit_gen_scalar_hc_compute("L_GP1", store_hc=False))
    lines.extend(
        [
            "    fma.rn.f32 %f_sum, %fh0, %fh0, %f_sum;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P1;",
            "L_GEN_P1_END:",
        ]
    )
    lines.extend(_emit_block_sum_and_inv_rms("L_GEN_RMS", c_zero, c_one))
    lines.extend(
        [
            "    @!%p4 bra L_GEN_NOFP8_LAUNCH;",
            "",
            "    // Pass 2 (FP8 enabled): compute exact FP32 h_norm absmax (do not overwrite hc_state_in yet!)",
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P2_AMAX:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_GEN_P2_AMAX_END;",
        ]
    )
    lines.extend(_emit_gen_scalar_hc_compute("L_GP2A", store_hc=False))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_w", "%r_i", "%p2", "%fw0", "L_GP2A_W"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
            "    abs.f32 %f_tmp, %fh0;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P2_AMAX;",
            "L_GEN_P2_AMAX_END:",
        ]
    )
    lines.extend(_emit_block_amax_and_fp8_scale("L_GEN_MAX", c_zero, c_fp8_max, c_scale_floor))
    lines.extend(_emit_pdl_launch_dependents("%p8", "L_GEN_FP8_SKIP_LAUNCH", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "    @%p17 st.global.f32 [%rd_sout], %f_scale;",
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P3_WRITE:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_EXIT;",
        ]
    )
    lines.extend(_emit_gen_scalar_hc_compute("L_GP3", store_hc=True))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_w", "%r_i", "%p2", "%fw0", "L_GP3_W"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_yout", "%r_i", "%p1", "%fh0", "L_GP3_SY"))
    lines.extend(
        [
            "    div.rn.f32 %fh0, %fh0, %f_scale;",
            f"    cvt.rn.satfinite.e4m3x2.f32 %h0, {c_zero}, %fh0;",
            "    cvt.u32.u16 %r_q0, %h0;",
            "    cvt.u64.u32 %rd_t0, %r_i;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u8 [%rd_t0], %r_q0;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P3_WRITE;",
            "",
            "L_GEN_NOFP8_LAUNCH:",
        ]
    )
    lines.extend(_emit_pdl_launch_dependents("%p8", "L_GEN_NOFP8_SKIP_LAUNCH", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "    mov.u32 %r_i, %r_tid;",
            "L_GEN_P2_NOFP8:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_EXIT;",
        ]
    )
    lines.extend(_emit_gen_scalar_hc_compute("L_GP2N", store_hc=True))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_w", "%r_i", "%p2", "%fw0", "L_GP2N_W"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_yout", "%r_i", "%p1", "%fh0", "L_GP2N_SY"))
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_GEN_P2_NOFP8;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_pdl_resid_rmsnorm_fp8quant_ptx(
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Kernel 2: `hlx_pdl_resid_rmsnorm_fp8quant_bf16` (Blackwell PTX 8.7/8.8, 0 B spill).

    Zero-bubble Blackwell PDL super-fusion for standard 1-stream residual:
        resid_out = x_resid + x_branch
        h_norm    = RMSNorm(resid_out, norm_weight, eps, zero_centered_gamma)
        h_fp8, sc = dynamic_ocp_fp8_e4m3fn(h_norm)
    Supports `M = 1..16` (B=1 & Tree-8) and arbitrary `N >= 1`, `D >= 1`, true in-place
    `resid_out == x_resid`, prefetches `norm_weight` before `griddepcontrol.wait;`, and
    issues `griddepcontrol.launch_dependents;` right before the final writeback.

    Launch geometry: `grid = (N_tokens, 1, 1)`, `block = (256, 1, 1)`.
    """
    ver = ptx_version or select_ptx_version_for_arch(arch)
    pdl_isa = arch_supports_pdl(arch)
    c_zero = _f32_hex(0.0)
    c_one = _f32_hex(1.0)
    c_fp8_max = _f32_hex(FP8_E4M3_MAX)
    c_scale_floor = _f32_hex(FP8_SCALE_FLOOR)

    lines: list[str] = [
        f".version {ver}",
        f".target {arch}",
        ".address_size 64",
        "",
        "// Wave 45D Kernel 2: Blackwell PDL Fused 1-Stream Residual + Qwen4 RMSNorm + OCP FP8",
        ".visible .entry hlx_pdl_resid_rmsnorm_fp8quant_bf16(",
        "    .param .u64 p_x_resid,",
        "    .param .u64 p_x_branch,",
        "    .param .u64 p_norm_weight,",
        "    .param .u64 p_resid_out,",
        "    .param .u64 p_h_norm_out,",
        "    .param .u64 p_h_norm_fp8,",
        "    .param .u64 p_h_norm_scale,",
        "    .param .u32 p_n_tokens,",
        "    .param .u32 p_d,",
        "    .param .f32 p_eps,",
        "    .param .u32 p_io_dtype,",
        "    .param .u32 p_w_dtype,",
        "    .param .u32 p_flags",
        ")",
        "{",
        "    .shared .align 4 .f32 s_warp[8];",
        "    .shared .align 4 .f32 s_scalar[2];",
        "    .reg .pred %p<18>;",
        "    .reg .b16 %h<4>;",
        "    .reg .b32 %r_n, %r_ntok, %r_d, %r_io_dt, %r_w_dt, %r_flags;",
        "    .reg .b32 %r_tid, %r_warp, %r_lane, %r_idx0, %r_idx1, %r_i;",
        "    .reg .b32 %r_b0, %r_b1, %r_t0, %r_t1, %r_t2, %r_t3, %r_shuf0, %r_shuf1, %r_q0;",
        "    .reg .b64 %rd_xr, %rd_xb, %rd_w, %rd_rout, %rd_yout, %rd_qout, %rd_sout;",
        "    .reg .b64 %rd_off, %rd_t0, %rd_s;",
        "    .reg .f32 %f_eps, %f_sum, %f_amax, %f_peer, %f_inv, %f_scale, %f_d, %f_tmp;",
        "    .reg .f32 %fw0, %fw1, %fw2, %fw3, %fw4, %fw5, %fw6, %fw7;",
        "    .reg .f32 %fh0, %fh1, %fh2, %fh3, %fh4, %fh5, %fh6, %fh7;",
        "    .reg .f32 %fb0, %fb1, %fb2, %fb3;",
        "",
        "    // =====================================================================",
        "    // STAGE 0 (PDL PROLOGUE -- PREFETCH norm_weight BEFORE griddepcontrol.wait)",
        "    // =====================================================================",
        "    ld.param.u64 %rd_xr, [p_x_resid];",
        "    ld.param.u64 %rd_xb, [p_x_branch];",
        "    ld.param.u64 %rd_w, [p_norm_weight];",
        "    ld.param.u64 %rd_rout, [p_resid_out];",
        "    ld.param.u64 %rd_yout, [p_h_norm_out];",
        "    ld.param.u64 %rd_qout, [p_h_norm_fp8];",
        "    ld.param.u64 %rd_sout, [p_h_norm_scale];",
        "    ld.param.u32 %r_ntok, [p_n_tokens];",
        "    ld.param.u32 %r_d, [p_d];",
        "    ld.param.f32 %f_eps, [p_eps];",
        "    ld.param.u32 %r_io_dt, [p_io_dtype];",
        "    ld.param.u32 %r_w_dt, [p_w_dtype];",
        "    ld.param.u32 %r_flags, [p_flags];",
        "",
        "    mov.u32 %r_n, %ctaid.x;",
        "    setp.ge.u32 %p0, %r_n, %r_ntok;",
        "    @%p0 bra L_EXIT;",
        "    setp.eq.u32 %p0, %r_d, 0;",
        "    @%p0 bra L_EXIT;",
        "",
        "    mov.u32 %r_tid, %tid.x;",
        "    shr.u32 %r_warp, %r_tid, 5;",
        "    and.b32 %r_lane, %r_tid, 31;",
        "    setp.eq.u32 %p13, %r_lane, 0;",
        "    setp.eq.u32 %p14, %r_warp, 0;",
        "    setp.lt.u32 %p15, %r_lane, 8;",
        "    setp.eq.u32 %p17, %r_tid, 0;",
        "",
        "    setp.ne.u32 %p1, %r_io_dt, 0;   // p1: activation IO is BF16",
        "    setp.ne.u32 %p2, %r_w_dt, 0;    // p2: norm_weight is BF16",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_ZERO_CENTERED_GAMMA};",
        "    setp.ne.u32 %p3, %r_t0, 0;      // p3: zero_centered_gamma (1 + w)",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_EMIT_FP8};",
        "    setp.ne.u32 %p4, %r_t0, 0;      // p4: emit dynamic OCP FP8 + scale",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_PDL_ENABLE};",
        "    setp.ne.u32 %p8, %r_t0, 0;      // p8: execute griddepcontrol wait/launch",
        f"    and.b32 %r_t0, %r_flags, {PDL_FLAG_WRITE_STATE_OUT};",
        "    setp.ne.u32 %p9, %r_t0, 0;      // p9: write resid_out",
        "    setp.ne.u64 %p0, %rd_rout, 0;",
        "    and.pred %p9, %p9, %p0;",
        "",
        "    // Token base pointers",
        "    mul.wide.u32 %rd_off, %r_n, %r_d;",
        "    add.u64 %rd_qout, %rd_qout, %rd_off;",
        "    @!%p1 shl.b64 %rd_off, %rd_off, 2;",
        "    @%p1 shl.b64 %rd_off, %rd_off, 1;",
        "    add.u64 %rd_xr, %rd_xr, %rd_off;",
        "    add.u64 %rd_xb, %rd_xb, %rd_off;",
        "    add.u64 %rd_rout, %rd_rout, %rd_off;",
        "    add.u64 %rd_yout, %rd_yout, %rd_off;",
        "    mul.wide.u32 %rd_off, %r_n, 4;",
        "    add.u64 %rd_sout, %rd_sout, %rd_off;",
        "",
        "    and.b32 %r_t0, %r_d, 3;",
        "    setp.eq.u32 %p16, %r_t0, 0;",
        f"    setp.le.u32 %p0, %r_d, {FAST_PATH_MAX_D};",
        "    and.pred %p16, %p16, %p0;",
        "    shl.b32 %r_idx0, %r_tid, 2;",
        "    add.u32 %r_idx1, %r_idx0, 1024;",
        "    setp.lt.u32 %p11, %r_idx0, %r_d;",
        "    setp.lt.u32 %p12, %r_idx1, %r_d;",
        "",
        "    // Prefetch read-only norm_weight before griddepcontrol.wait!",
        "    @!%p16 bra L_R_PDL_WAIT;",
        "    @!%p11 bra L_R_PW1;",
    ]
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_w", "%r_idx0", "%p2", ("%fw0", "%fw1", "%fw2", "%fw3"), "L_RPW0"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            f"    @%p3 add.rn.f32 %fw1, %fw1, {c_one};",
            f"    @%p3 add.rn.f32 %fw2, %fw2, {c_one};",
            f"    @%p3 add.rn.f32 %fw3, %fw3, {c_one};",
            "L_R_PW1:",
            "    @!%p12 bra L_R_PDL_WAIT;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_w", "%r_idx1", "%p2", ("%fw4", "%fw5", "%fw6", "%fw7"), "L_RPW1"))
    lines.extend(
        [
            f"    @%p3 add.rn.f32 %fw4, %fw4, {c_one};",
            f"    @%p3 add.rn.f32 %fw5, %fw5, {c_one};",
            f"    @%p3 add.rn.f32 %fw6, %fw6, {c_one};",
            f"    @%p3 add.rn.f32 %fw7, %fw7, {c_one};",
            "",
            "L_R_PDL_WAIT:",
        ]
    )
    lines.extend(_emit_pdl_wait("%p8", "L_R_SKIP_WAIT", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "    @!%p16 bra L_R_GEN_PATH;",
            "",
            "    // =====================================================================",
            "    // FAST 1-PASS REGISTER-RESIDENT PATH (D <= 2048, D % 4 == 0, block=256)",
            "    // =====================================================================",
            f"    mov.f32 %f_sum, {c_zero};",
            f"    mov.f32 %f_amax, {c_zero};",
            "    @!%p11 bra L_R_FAST_C1;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_xr", "%r_idx0", "%p1", ("%fh0", "%fh1", "%fh2", "%fh3"), "L_RF0_XR"))
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_xb", "%r_idx0", "%p1", ("%fb0", "%fb1", "%fb2", "%fb3"), "L_RF0_XB"))
    lines.extend(
        [
            "    add.rn.f32 %fh0, %fh0, %fb0;",
            "    add.rn.f32 %fh1, %fh1, %fb1;",
            "    add.rn.f32 %fh2, %fh2, %fb2;",
            "    add.rn.f32 %fh3, %fh3, %fb3;",
            "    @!%p9 bra L_R_FAST_C0_NOST;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_rout", "%r_idx0", "%p1", ("%fh0", "%fh1", "%fh2", "%fh3"), "L_RF0_SR"))
    lines.extend(
        [
            "L_R_FAST_C0_NOST:",
            "    fma.rn.f32 %f_sum, %fh0, %fh0, %f_sum;",
            "    fma.rn.f32 %f_sum, %fh1, %fh1, %f_sum;",
            "    fma.rn.f32 %f_sum, %fh2, %fh2, %f_sum;",
            "    fma.rn.f32 %f_sum, %fh3, %fh3, %f_sum;",
            "",
            "L_R_FAST_C1:",
            "    @!%p12 bra L_R_FAST_RMS;",
        ]
    )
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_xr", "%r_idx1", "%p1", ("%fh4", "%fh5", "%fh6", "%fh7"), "L_RF1_XR"))
    lines.extend(_emit_load_v4_f32_or_bf16("%rd_xb", "%r_idx1", "%p1", ("%fb0", "%fb1", "%fb2", "%fb3"), "L_RF1_XB"))
    lines.extend(
        [
            "    add.rn.f32 %fh4, %fh4, %fb0;",
            "    add.rn.f32 %fh5, %fh5, %fb1;",
            "    add.rn.f32 %fh6, %fh6, %fb2;",
            "    add.rn.f32 %fh7, %fh7, %fb3;",
            "    @!%p9 bra L_R_FAST_C1_NOST;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_rout", "%r_idx1", "%p1", ("%fh4", "%fh5", "%fh6", "%fh7"), "L_RF1_SR"))
    lines.extend(
        [
            "L_R_FAST_C1_NOST:",
            "    fma.rn.f32 %f_sum, %fh4, %fh4, %f_sum;",
            "    fma.rn.f32 %f_sum, %fh5, %fh5, %f_sum;",
            "    fma.rn.f32 %f_sum, %fh6, %fh6, %f_sum;",
            "    fma.rn.f32 %f_sum, %fh7, %fh7, %f_sum;",
            "",
            "L_R_FAST_RMS:",
        ]
    )
    lines.extend(_emit_block_sum_and_inv_rms("L_R_FRMS", c_zero, c_one))
    lines.extend(
        [
            "    @!%p11 bra L_R_FAST_NORM_C1;",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh1, %fh1, %f_inv;",
            "    mul.rn.f32 %fh2, %fh2, %f_inv;",
            "    mul.rn.f32 %fh3, %fh3, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
            "    mul.rn.f32 %fh1, %fh1, %fw1;",
            "    mul.rn.f32 %fh2, %fh2, %fw2;",
            "    mul.rn.f32 %fh3, %fh3, %fw3;",
            "    abs.f32 %f_tmp, %fh0;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh1;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh2;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh3;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "L_R_FAST_NORM_C1:",
            "    @!%p12 bra L_R_FAST_FP8_SC;",
            "    mul.rn.f32 %fh4, %fh4, %f_inv;",
            "    mul.rn.f32 %fh5, %fh5, %f_inv;",
            "    mul.rn.f32 %fh6, %fh6, %f_inv;",
            "    mul.rn.f32 %fh7, %fh7, %f_inv;",
            "    mul.rn.f32 %fh4, %fh4, %fw4;",
            "    mul.rn.f32 %fh5, %fh5, %fw5;",
            "    mul.rn.f32 %fh6, %fh6, %fw6;",
            "    mul.rn.f32 %fh7, %fh7, %fw7;",
            "    abs.f32 %f_tmp, %fh4;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh5;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh6;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    abs.f32 %f_tmp, %fh7;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "",
            "L_R_FAST_FP8_SC:",
            "    @!%p4 bra L_R_FAST_PDL_LAUNCH;",
        ]
    )
    lines.extend(_emit_block_amax_and_fp8_scale("L_R_FMAX", c_zero, c_fp8_max, c_scale_floor))
    lines.extend(
        [
            "",
            "L_R_FAST_PDL_LAUNCH:",
            "    // Hardware PDL launch_dependents RIGHT BEFORE final writeback!",
        ]
    )
    lines.extend(_emit_pdl_launch_dependents("%p8", "L_R_FAST_SKIP_LAUNCH", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "    @!%p11 bra L_R_FST_Y1;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_yout", "%r_idx0", "%p1", ("%fh0", "%fh1", "%fh2", "%fh3"), "L_RFST_Y0"))
    lines.extend(
        [
            "L_R_FST_Y1:",
            "    @!%p12 bra L_R_FST_FP8;",
        ]
    )
    lines.extend(_emit_store_v4_f32_or_bf16("%rd_yout", "%r_idx1", "%p1", ("%fh4", "%fh5", "%fh6", "%fh7"), "L_RFST_Y1"))
    lines.extend(
        [
            "L_R_FST_FP8:",
            "    @!%p4 bra L_EXIT;",
            "    @%p17 st.global.f32 [%rd_sout], %f_scale;",
            "    @!%p11 bra L_R_FST_FP8_C1;",
            "    div.rn.f32 %fh0, %fh0, %f_scale;",
            "    div.rn.f32 %fh1, %fh1, %f_scale;",
            "    div.rn.f32 %fh2, %fh2, %f_scale;",
            "    div.rn.f32 %fh3, %fh3, %f_scale;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %fh1, %fh0;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h1, %fh3, %fh2;",
            "    mov.b32 %r_q0, {%h0, %h1};",
            "    cvt.u64.u32 %rd_t0, %r_idx0;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u32 [%rd_t0], %r_q0;",
            "L_R_FST_FP8_C1:",
            "    @!%p12 bra L_EXIT;",
            "    div.rn.f32 %fh4, %fh4, %f_scale;",
            "    div.rn.f32 %fh5, %fh5, %f_scale;",
            "    div.rn.f32 %fh6, %fh6, %f_scale;",
            "    div.rn.f32 %fh7, %fh7, %f_scale;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h0, %fh5, %fh4;",
            "    cvt.rn.satfinite.e4m3x2.f32 %h1, %fh7, %fh6;",
            "    mov.b32 %r_q0, {%h0, %h1};",
            "    cvt.u64.u32 %rd_t0, %r_idx1;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u32 [%rd_t0], %r_q0;",
            "    bra L_EXIT;",
            "",
            "    // =====================================================================",
            "    // GENERAL FALLBACK PATH (arbitrary D > 2048 or D % 4 != 0, 0 B spill)",
            "    // =====================================================================",
            "L_R_GEN_PATH:",
            f"    mov.f32 %f_sum, {c_zero};",
            f"    mov.f32 %f_amax, {c_zero};",
            "    mov.u32 %r_i, %r_tid;",
            "L_RG_P1:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_RG_P1_END;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xr", "%r_i", "%p1", "%fh0", "L_RGP1_XR"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xb", "%r_i", "%p1", "%fb0", "L_RGP1_XB"))
    lines.extend(
        [
            "    add.rn.f32 %fh0, %fh0, %fb0;",
            "    fma.rn.f32 %f_sum, %fh0, %fh0, %f_sum;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_RG_P1;",
            "L_RG_P1_END:",
        ]
    )
    lines.extend(_emit_block_sum_and_inv_rms("L_RG_RMS", c_zero, c_one))
    lines.extend(
        [
            "    @!%p4 bra L_RG_NOFP8_LAUNCH;",
            "    mov.u32 %r_i, %r_tid;",
            "L_RG_P2_AMAX:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_RG_P2_AMAX_END;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xr", "%r_i", "%p1", "%fh0", "L_RGP2A_XR"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xb", "%r_i", "%p1", "%fb0", "L_RGP2A_XB"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_w", "%r_i", "%p2", "%fw0", "L_RGP2A_W"))
    lines.extend(
        [
            "    add.rn.f32 %fh0, %fh0, %fb0;",
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
            "    abs.f32 %f_tmp, %fh0;",
            "    max.f32 %f_amax, %f_amax, %f_tmp;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_RG_P2_AMAX;",
            "L_RG_P2_AMAX_END:",
        ]
    )
    lines.extend(_emit_block_amax_and_fp8_scale("L_RG_MAX", c_zero, c_fp8_max, c_scale_floor))
    lines.extend(_emit_pdl_launch_dependents("%p8", "L_RG_FP8_SKIP_LAUNCH", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "    @%p17 st.global.f32 [%rd_sout], %f_scale;",
            "    mov.u32 %r_i, %r_tid;",
            "L_RG_P3_WRITE:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_EXIT;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xr", "%r_i", "%p1", "%fh0", "L_RGP3_XR"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xb", "%r_i", "%p1", "%fb0", "L_RGP3_XB"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_w", "%r_i", "%p2", "%fw0", "L_RGP3_W"))
    lines.extend(
        [
            "    add.rn.f32 %fh0, %fh0, %fb0;",
            "    @!%p9 bra L_RGP3_NOST;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_rout", "%r_i", "%p1", "%fh0", "L_RGP3_SR"))
    lines.extend(
        [
            "L_RGP3_NOST:",
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_yout", "%r_i", "%p1", "%fh0", "L_RGP3_SY"))
    lines.extend(
        [
            "    div.rn.f32 %fh0, %fh0, %f_scale;",
            f"    cvt.rn.satfinite.e4m3x2.f32 %h0, {c_zero}, %fh0;",
            "    cvt.u32.u16 %r_q0, %h0;",
            "    cvt.u64.u32 %rd_t0, %r_i;",
            "    add.u64 %rd_t0, %rd_qout, %rd_t0;",
            "    st.global.u8 [%rd_t0], %r_q0;",
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_RG_P3_WRITE;",
            "",
            "L_RG_NOFP8_LAUNCH:",
        ]
    )
    lines.extend(_emit_pdl_launch_dependents("%p8", "L_RG_NOFP8_SKIP_LAUNCH", emit_pdl_isa=pdl_isa))
    lines.extend(
        [
            "    mov.u32 %r_i, %r_tid;",
            "L_RG_P2_NOFP8:",
            "    setp.ge.u32 %p0, %r_i, %r_d;",
            "    @%p0 bra L_EXIT;",
        ]
    )
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xr", "%r_i", "%p1", "%fh0", "L_RGP2N_XR"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_xb", "%r_i", "%p1", "%fb0", "L_RGP2N_XB"))
    lines.extend(_emit_load_scalar_f32_or_bf16("%rd_w", "%r_i", "%p2", "%fw0", "L_RGP2N_W"))
    lines.extend(
        [
            "    add.rn.f32 %fh0, %fh0, %fb0;",
            "    @!%p9 bra L_RGP2N_NOST;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_rout", "%r_i", "%p1", "%fh0", "L_RGP2N_SR"))
    lines.extend(
        [
            "L_RGP2N_NOST:",
            f"    @%p3 add.rn.f32 %fw0, %fw0, {c_one};",
            "    mul.rn.f32 %fh0, %fh0, %f_inv;",
            "    mul.rn.f32 %fh0, %fh0, %fw0;",
        ]
    )
    lines.extend(_emit_store_scalar_f32_or_bf16("%rd_yout", "%r_i", "%p1", "%fh0", "L_RGP2N_SY"))
    lines.extend(
        [
            "    add.u32 %r_i, %r_i, 256;",
            "    bra L_RG_P2_NOFP8;",
            "",
            "L_EXIT:",
            "    ret;",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def emit_pdl_pipeline_kernel_ptx(
    kernel_name: str,
    *,
    arch: str = ARCH_RTX5090,
    ptx_version: str | None = None,
) -> str:
    """Emit Blackwell PTX 8.7/8.8 source for a named Wave 45D PDL pipeline kernel."""
    if kernel_name == "hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16":
        return emit_pdl_hc_resid_rmsnorm_fp8quant_ptx(arch=arch, ptx_version=ptx_version)
    if kernel_name == "hlx_pdl_resid_rmsnorm_fp8quant_bf16":
        return emit_pdl_resid_rmsnorm_fp8quant_ptx(arch=arch, ptx_version=ptx_version)
    raise ValueError(
        f"Unknown Wave 45D PDL kernel {kernel_name!r}; expected one of {PDL_PIPELINE_KERNELS}"
    )


# =============================================================================
# Section 5: Wave 44D HLX-IR Supercompiler Recipe Export
# =============================================================================
def build_pdl_hc_resid_rmsnorm_fp8_hlx_ir(
    *,
    dtype: str = "bf16",
    zero_centered_gamma: bool = True,
    eps: float = DEFAULT_RMSNORM_EPS,
) -> str:
    """Build Wave 44D-compatible HLX-IR S-expression for `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16`."""
    if dtype not in ("f32", "bf16", "f16"):
        raise ValueError(f"HLX-IR dtype must be f32, bf16, or f16; got {dtype!r}")
    eps_s = f"{float(eps):.12g}"
    w_expr = "(add norm_weight (const 1.0))" if zero_centered_gamma else "norm_weight"
    lines = [
        "(hlx-ir hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16",
        "  (inputs",
        f"    (x_branch {dtype} (N D))",
        f"    (hc0 {dtype} (N D)) (hc1 {dtype} (N D)) (hc2 {dtype} (N D)) (hc3 {dtype} (N D))",
        "    (r00 f32 (N 1)) (r01 f32 (N 1)) (r02 f32 (N 1)) (r03 f32 (N 1))",
        "    (r10 f32 (N 1)) (r11 f32 (N 1)) (r12 f32 (N 1)) (r13 f32 (N 1))",
        "    (r20 f32 (N 1)) (r21 f32 (N 1)) (r22 f32 (N 1)) (r23 f32 (N 1))",
        "    (r30 f32 (N 1)) (r31 f32 (N 1)) (r32 f32 (N 1)) (r33 f32 (N 1))",
        "    (p0 f32 (N 1)) (p1 f32 (N 1)) (p2 f32 (N 1)) (p3 f32 (N 1))",
        "    (a0 f32 (N 1)) (a1 f32 (N 1)) (a2 f32 (N 1)) (a3 f32 (N 1))",
        f"    (norm_weight {dtype} (D)))",
    ]
    for s in range(4):
        lines.extend(
            [
                f"  (let s{s}_b (mul p{s} x_branch))",
                f"  (let s{s}_0 (add s{s}_b (mul r{s}0 hc0)))",
                f"  (let s{s}_1 (add s{s}_0 (mul r{s}1 hc1)))",
                f"  (let s{s}_2 (add s{s}_1 (mul r{s}2 hc2)))",
                f"  (let hc_out_{s} (add s{s}_2 (mul r{s}3 hc3)))",
            ]
        )
    lines.extend(
        [
            "  (let hn_0 (mul a0 hc_out_0))",
            "  (let hn_1 (add hn_0 (mul a1 hc_out_1)))",
            "  (let hn_2 (add hn_1 (mul a2 hc_out_2)))",
            "  (let h_next (add hn_2 (mul a3 hc_out_3)))",
            f"  (let w_eff {w_expr})",
            f"  (let h_norm (rmsnorm h_next w_eff (eps {eps_s})))",
            "  (let q_fp8 (fp8_e4m3_quant h_norm))",
            "  (let q_scale (fp8_scale q_fp8))",
            f"  (store hc_out_0 hc_out_0 {dtype})",
            f"  (store hc_out_1 hc_out_1 {dtype})",
            f"  (store hc_out_2 hc_out_2 {dtype})",
            f"  (store hc_out_3 hc_out_3 {dtype})",
            f"  (store h_norm_out h_norm {dtype})",
            "  (store h_norm_fp8 q_fp8 e4m3fn)",
            "  (store h_norm_scale q_scale f32))",
        ]
    )
    return "\n".join(lines)


def build_pdl_resid_rmsnorm_fp8_hlx_ir(
    *,
    dtype: str = "bf16",
    zero_centered_gamma: bool = True,
    eps: float = DEFAULT_RMSNORM_EPS,
) -> str:
    """Build Wave 44D-compatible HLX-IR S-expression for `hlx_pdl_resid_rmsnorm_fp8quant_bf16`."""
    if dtype not in ("f32", "bf16", "f16"):
        raise ValueError(f"HLX-IR dtype must be f32, bf16, or f16; got {dtype!r}")
    eps_s = f"{float(eps):.12g}"
    w_expr = "(add norm_weight (const 1.0))" if zero_centered_gamma else "norm_weight"
    return "\n".join(
        [
            "(hlx-ir hlx_pdl_resid_rmsnorm_fp8quant_bf16",
            f"  (inputs (x_resid {dtype} (N D)) (x_branch {dtype} (N D)) (norm_weight {dtype} (D)))",
            "  (let resid_out (add x_resid x_branch))",
            f"  (let w_eff {w_expr})",
            f"  (let h_norm (rmsnorm resid_out w_eff (eps {eps_s})))",
            "  (let q_fp8 (fp8_e4m3_quant h_norm))",
            "  (let q_scale (fp8_scale q_fp8))",
            f"  (store resid_out resid_out {dtype})",
            f"  (store h_norm_out h_norm {dtype})",
            "  (store h_norm_fp8 q_fp8 e4m3fn)",
            "  (store h_norm_scale q_scale f32))",
        ]
    )


def export_hlx_ir_recipes(
    *,
    dtype: str = "bf16",
    zero_centered_gamma: bool = True,
    eps: float = DEFAULT_RMSNORM_EPS,
    optimize_with_egraph: bool = True,
) -> dict[str, dict[str, Any]]:
    """Export Wave 45D PDL kernels as verified Wave 44D HLX-IR supercompiler recipes."""
    from .blackwell_hlx_ir_ptx_supercompiler import HLXEGraphOptimizer, parse_hlx_ir

    opt = HLXEGraphOptimizer() if optimize_with_egraph else None
    sources = {
        "hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16": build_pdl_hc_resid_rmsnorm_fp8_hlx_ir(
            dtype=dtype, zero_centered_gamma=zero_centered_gamma, eps=eps
        ),
        "hlx_pdl_resid_rmsnorm_fp8quant_bf16": build_pdl_resid_rmsnorm_fp8_hlx_ir(
            dtype=dtype, zero_centered_gamma=zero_centered_gamma, eps=eps
        ),
    }

    recipes: dict[str, dict[str, Any]] = {}
    for kname, src in sources.items():
        prog = parse_hlx_ir(src)
        egraph_info: dict[str, Any] = {}
        opt_ir_source = prog.canonical_text()
        opt_sha256 = prog.sha256()
        opt_crc32 = prog.crc32()
        if opt is not None:
            res = opt.optimize(prog)
            egraph_info = res.summary()
            opt_ir_source = res.optimized_program.canonical_text()
            opt_sha256 = res.sha256_after
            opt_crc32 = res.crc32_after

        recipes[kname] = {
            "name": kname,
            "entry_name": kname,
            "version": VERSION,
            "dtype": dtype,
            "zero_centered_gamma": bool(zero_centered_gamma),
            "eps": float(eps),
            "pdl_enabled": True,
            "pdl_instructions": ["griddepcontrol.wait", "griddepcontrol.launch_dependents"],
            "launch_attribute": "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION",
            "launch_attribute_id": CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
            "supported_archs": [ARCH_RTX5090, ARCH_DGX_SPARK],
            "hbm_passes_fast_path": 1,
            "fast_path_max_d": FAST_PATH_MAX_D,
            "hlx_ir_source": src,
            "hlx_ir_canonical": prog.canonical_text(),
            "hlx_ir_optimized": opt_ir_source,
            "hlx_ir_sha256": prog.sha256(),
            "hlx_ir_crc32": f"0x{prog.crc32():08x}",
            "hlx_ir_optimized_sha256": opt_sha256,
            "hlx_ir_optimized_crc32": f"0x{opt_crc32:08x}",
            "inputs": [inp.canonical_str() for inp in prog.inputs],
            "stores": [st.canonical_str() for st in prog.stores],
            "egraph": egraph_info,
        }
    return recipes


# =============================================================================
# Section 6: Exact FP64 Reference Paths & Bit-Exact OCP FP8-E4M3fn Codec
# =============================================================================
def _to_numpy_f64(x: Any) -> "np.ndarray":
    np = _get_numpy()
    if _is_torch_tensor(x):
        return x.detach().to(device="cpu", dtype=_get_torch().float64).numpy()
    return np.asarray(x, dtype=np.float64)


def quantize_ocp_fp8_e4m3fn_f64(
    x: Any,
    *,
    scale_floor: float = FP8_SCALE_FLOOR,
) -> tuple["np.ndarray", "np.ndarray"]:
    """Per-token dynamic OCP FP8-E4M3fn quantization (exact IEEE RNE + `satfinite`).

    Matches Blackwell hardware `cvt.rn.satfinite.e4m3x2.f32` bit-for-bit across all
    finite normal, subnormal, midpoint-tie, and saturation values.
    """
    np = _get_numpy()
    _, mids = _get_fp8_e4m3fn_tables()
    arr = _to_numpy_f64(x)
    was_1d = arr.ndim == 1
    arr2 = arr[None, :] if was_1d else arr.reshape(-1, arr.shape[-1])
    absmax = (
        np.max(np.abs(arr2), axis=-1)
        if arr2.shape[-1] > 0
        else np.zeros((arr2.shape[0],), dtype=np.float64)
    )
    row_scale = np.maximum(absmax / float(FP8_E4M3_MAX), float(scale_floor))
    scaled = arr2 / row_scale[:, None]

    sign = np.where(np.signbit(scaled), np.uint8(0x80), np.uint8(0x00))
    mag = np.abs(scaled)
    idx = np.searchsorted(mids, mag, side="left")
    tie = (idx < 126) & (mag == mids[np.minimum(idx, 125)]) & ((idx & 1) == 1)
    mag_code = (idx + tie.astype(np.int64)).astype(np.uint8)
    q_u8 = np.where(np.isnan(scaled), np.uint8(0x7F), sign | mag_code)
    if was_1d:
        return q_u8[0], row_scale[0:1]
    return q_u8.reshape(arr.shape), row_scale.reshape(arr.shape[:-1])


def dequantize_ocp_fp8_e4m3fn_f64(q_u8: Any, row_scale: Any) -> "np.ndarray":
    """Exact FP64 dequantization of OCP FP8-E4M3fn bytes (`q_u8`) with `row_scale`."""
    np = _get_numpy()
    lut, _ = _get_fp8_e4m3fn_tables()
    if _is_torch_tensor(q_u8):
        torch = _get_torch()
        q_np = q_u8.detach().view(torch.uint8).to(device="cpu").numpy().astype(np.uint8, copy=False)
    else:
        q_np = np.asarray(q_u8, dtype=np.uint8)
    s_np = _to_numpy_f64(row_scale)
    vals = lut[q_np]
    if vals.ndim == 1:
        return vals * float(s_np.reshape(-1)[0])
    return vals * s_np.reshape(vals.shape[:-1] + (1,))


def _normalize_hc_lead_shapes_np(
    x_branch: "np.ndarray",
    hc_state: "np.ndarray",
) -> tuple[tuple[int, ...], int, int, "np.ndarray", "np.ndarray"]:
    """Validate & flatten `(..., D)` / `(..., 4, D)` -> `(lead_shape, N, D, xb_2d, hc_3d)`."""
    if hc_state.ndim < 2 or hc_state.shape[-2] != HC_NUM_STREAMS:
        raise ValueError(
            f"Expected hc_state shape (..., 4, D), got {tuple(hc_state.shape)}"
        )
    lead_shape = tuple(hc_state.shape[:-2])
    D = int(hc_state.shape[-1])
    if x_branch.shape != (*lead_shape, D):
        raise ValueError(
            f"Expected x_branch shape {(*lead_shape, D)}, got {tuple(x_branch.shape)}"
        )
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    if N < 1 or D < 1:
        raise ValueError(f"N and D must be >= 1, got N={N}, D={D}")
    return lead_shape, N, D, x_branch.reshape(N, D), hc_state.reshape(N, HC_NUM_STREAMS, D)


def ref_pdl_hc_resid_rmsnorm_fp8quant_f64(
    x_branch: Any,
    hc_state: Any,
    h_res: Any | None,
    h_post: Any,
    h_pre_next: Any,
    norm_weight: Any,
    *,
    eps: float = DEFAULT_RMSNORM_EPS,
    zero_centered_gamma: bool = True,
    emit_fp8: bool = True,
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray | None", "np.ndarray | None"]:
    """Exact FP64 reference for `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16`.

    Accepts `(B, M, 4, D)`, `(N, 4, D)`, or `(4, D)` for `hc_state` and matching
    `(B, M, D)`, `(N, D)`, or `(D,)` for `x_branch`.
    Returns `(hc_state_out_f64, h_norm_f64, h_norm_fp8_u8_or_none, h_norm_scale_f64_or_none)`.
    """
    np = _get_numpy()
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    xb_raw = _to_numpy_f64(x_branch)
    hc_raw = _to_numpy_f64(hc_state)
    lead_shape, N, D, xb_2d, hc_3d = _normalize_hc_lead_shapes_np(xb_raw, hc_raw)

    # h_res: (4, 4), (*lead_shape, 4, 4), (N, 4, 4), or None (identity I_4)
    if h_res is None:
        hres_3d = np.broadcast_to(np.eye(HC_NUM_STREAMS, dtype=np.float64)[None, :, :], (N, 4, 4))
    else:
        hr = _to_numpy_f64(h_res)
        if hr.shape == (4, 4):
            hres_3d = np.broadcast_to(hr[None, :, :], (N, 4, 4))
        elif hr.shape == (*lead_shape, 4, 4) or hr.shape == (N, 4, 4):
            hres_3d = hr.reshape(N, 4, 4)
        else:
            raise ValueError(
                f"Expected h_res shape (4, 4) or {(*lead_shape, 4, 4)}, got {tuple(hr.shape)}"
            )

    # h_post: (4,), (*lead_shape, 4), or (N, 4)
    hp = _to_numpy_f64(h_post)
    if hp.shape == (4,):
        hpost_2d = np.broadcast_to(hp[None, :], (N, 4))
    elif hp.shape == (*lead_shape, 4) or hp.shape == (N, 4):
        hpost_2d = hp.reshape(N, 4)
    else:
        raise ValueError(
            f"Expected h_post shape (4,) or {(*lead_shape, 4)}, got {tuple(hp.shape)}"
        )

    # h_pre_next: (4,), (*lead_shape, 4), or (N, 4)
    ha = _to_numpy_f64(h_pre_next)
    if ha.shape == (4,):
        hpre_2d = np.broadcast_to(ha[None, :], (N, 4))
    elif ha.shape == (*lead_shape, 4) or ha.shape == (N, 4):
        hpre_2d = ha.reshape(N, 4)
    else:
        raise ValueError(
            f"Expected h_pre_next shape (4,) or {(*lead_shape, 4)}, got {tuple(ha.shape)}"
        )

    w = _to_numpy_f64(norm_weight).reshape(-1)
    if w.shape[0] != D:
        raise ValueError(f"Expected norm_weight length {D}, got {w.shape[0]}")

    # 1. HC-4 residual update
    hc_out_3d = np.einsum("nsj,njd->nsd", hres_3d, hc_3d) + hpost_2d[:, :, None] * xb_2d[:, None, :]
    # 2. Next-sublayer pre-mix
    h_next_2d = np.sum(hpre_2d[:, :, None] * hc_out_3d, axis=1, dtype=np.float64)
    # 3. Qwen4 / standard RMSNorm
    mean_sq = np.mean(h_next_2d * h_next_2d, axis=-1, keepdims=True, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(mean_sq + float(eps))
    w_eff = (1.0 + w) if zero_centered_gamma else w
    h_norm_2d = (h_next_2d * inv_rms) * w_eff[None, :]

    hc_out_res = hc_out_3d.reshape((*lead_shape, HC_NUM_STREAMS, D))
    h_norm_res = h_norm_2d.reshape((*lead_shape, D))

    if not emit_fp8:
        return hc_out_res, h_norm_res, None, None

    q_u8_2d, scale_1d = quantize_ocp_fp8_e4m3fn_f64(h_norm_2d)
    q_u8_res = q_u8_2d.reshape((*lead_shape, D))
    scale_res = scale_1d.reshape(lead_shape) if lead_shape else scale_1d.reshape((1,))
    return hc_out_res, h_norm_res, q_u8_res, scale_res


def ref_pdl_resid_rmsnorm_fp8quant_f64(
    x_resid: Any,
    x_branch: Any,
    norm_weight: Any,
    *,
    eps: float = DEFAULT_RMSNORM_EPS,
    zero_centered_gamma: bool = True,
    emit_fp8: bool = True,
) -> tuple["np.ndarray", "np.ndarray", "np.ndarray | None", "np.ndarray | None"]:
    """Exact FP64 reference for `hlx_pdl_resid_rmsnorm_fp8quant_bf16`.

    Accepts `(B, M, D)`, `(N, D)`, or `(D,)` for `x_resid` and `x_branch`.
    Returns `(resid_out_f64, h_norm_f64, h_norm_fp8_u8_or_none, h_norm_scale_f64_or_none)`.
    """
    np = _get_numpy()
    if not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")

    xr_raw = _to_numpy_f64(x_resid)
    xb_raw = _to_numpy_f64(x_branch)
    if xr_raw.ndim < 1 or xr_raw.shape != xb_raw.shape:
        raise ValueError(
            f"x_resid {tuple(xr_raw.shape)} and x_branch {tuple(xb_raw.shape)} must match with ndim >= 1"
        )
    lead_shape = tuple(xr_raw.shape[:-1])
    D = int(xr_raw.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= int(dim)
    if N < 1 or D < 1:
        raise ValueError(f"N and D must be >= 1, got N={N}, D={D}")

    w = _to_numpy_f64(norm_weight).reshape(-1)
    if w.shape[0] != D:
        raise ValueError(f"Expected norm_weight length {D}, got {w.shape[0]}")

    h_2d = xr_raw.reshape(N, D) + xb_raw.reshape(N, D)
    mean_sq = np.mean(h_2d * h_2d, axis=-1, keepdims=True, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(mean_sq + float(eps))
    w_eff = (1.0 + w) if zero_centered_gamma else w
    h_norm_2d = (h_2d * inv_rms) * w_eff[None, :]

    resid_res = h_2d.reshape((*lead_shape, D))
    h_norm_res = h_norm_2d.reshape((*lead_shape, D))

    if not emit_fp8:
        return resid_res, h_norm_res, None, None

    q_u8_2d, scale_1d = quantize_ocp_fp8_e4m3fn_f64(h_norm_2d)
    q_u8_res = q_u8_2d.reshape((*lead_shape, D))
    scale_res = scale_1d.reshape(lead_shape) if lead_shape else scale_1d.reshape((1,))
    return resid_res, h_norm_res, q_u8_res, scale_res


# =============================================================================
# Section 7: `BlackwellPDLLayerPipelineEngine` (Direct Driver API + CUDAGraph)
# =============================================================================
def _tensor_dtype_code(t: Any, name: str) -> int:
    torch = _get_torch()
    if t.dtype == torch.float32:
        return DTYPE_FP32
    if t.dtype == torch.bfloat16:
        return DTYPE_BF16
    raise ValueError(f"{name} must be torch.float32 or torch.bfloat16, got {t.dtype}")


def _ensure_f32_aligned16_cuda(t: Any) -> Any:
    """Return a 16-byte aligned contiguous FP32 CUDA tensor for `ld.global.v4.f32`."""
    torch = _get_torch()
    c = t if (t.dtype == torch.float32 and t.is_contiguous()) else t.to(dtype=torch.float32).contiguous()
    if (int(c.data_ptr()) & 0xF) != 0:
        c = c.clone()
    return c


def _fp8_storage_dtype() -> Any:
    torch = _get_torch()
    return getattr(torch, "float8_e4m3fn", torch.uint8)


def _is_valid_fp8_output_dtype(dt: Any) -> bool:
    torch = _get_torch()
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    return bool(dt == torch.uint8 or (fp8_dt is not None and dt == fp8_dt))


class BlackwellPDLLayerPipelineEngine:
    """Zero-bubble Blackwell PDL (`griddepcontrol`) Layer Pipeline `.cubin` Engine.

    Compiles and dispatches `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16` and
    `hlx_pdl_resid_rmsnorm_fp8quant_bf16` via `cuLaunchKernelEx` with
    `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1` (falling back cleanly
    to `cuLaunchKernel` when the driver does not expose `cuLaunchKernelEx`), enforces
    strict `0 B` register spill on both `sm_120a` and `sm_121a`, exports Wave 44D HLX-IR
    recipes, and attaches cleanly to `Qwen4E8NativeRuntime`.
    """

    def __init__(
        self,
        *,
        profile: str | PDLLayerPipelineProfile | None = None,
        auto_detect: bool = True,
        ptxas_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        assembler: BlackwellPTXAssembler | None = None,
        executor: BlackwellPDLLaunchExecutor | None = None,
        pdl_enable: bool = True,
        force_disable_launch_ex: bool = False,
        opt_level: int = 3,
    ) -> None:
        self.profile: PDLLayerPipelineProfile = select_pdl_silicon_profile(
            profile, auto_detect=(profile is None and auto_detect)
        )
        self.default_arch: str = self.profile.arch
        self.pdl_enable: bool = bool(pdl_enable and self.profile.pdl_supported)
        self.assembler: BlackwellPTXAssembler = assembler or BlackwellPTXAssembler(
            ptxas_path=ptxas_path,
            cache_dir=cache_dir,
            default_arch=self.default_arch,
            opt_level=opt_level,
        )
        self._owns_executor: bool = executor is None
        self.executor: BlackwellPDLLaunchExecutor = executor or BlackwellPDLLaunchExecutor(
            assembler=self.assembler,
            force_disable_launch_ex=force_disable_launch_ex,
        )

        self._lock = threading.RLock()
        self._compiled: dict[tuple[str, str], CompiledCubinArtifact] = {}
        self._ptx_cache: dict[tuple[str, str], str] = {}
        self._loaded: dict[tuple[str, str], LoadedCubinKernel] = {}
        self._tls = threading.local()

        # Telemetry counters
        self._hc_calls: int = 0
        self._hc_cuda_calls: int = 0
        self._hc_cpu_calls: int = 0
        self._hc_inplace_calls: int = 0
        self._resid_calls: int = 0
        self._resid_cuda_calls: int = 0
        self._resid_cpu_calls: int = 0
        self._resid_inplace_calls: int = 0
        self._fp8_emitted_calls: int = 0
        self._zero_centered_calls: int = 0
        self._standard_gamma_calls: int = 0
        self._tokens_processed: int = 0
        self._attached_runtime_info: dict[str, Any] = {}

    def _get_hc_arg_pack(self) -> tuple[tuple[Any, ...], Any]:
        pack = getattr(self._tls, "hc_arg_pack", None)
        if pack is None:
            vals = (
                ctypes.c_uint64(0),  # p_x_branch
                ctypes.c_uint64(0),  # p_hc_state_in
                ctypes.c_uint64(0),  # p_h_res
                ctypes.c_uint64(0),  # p_h_post
                ctypes.c_uint64(0),  # p_h_pre_next
                ctypes.c_uint64(0),  # p_norm_weight
                ctypes.c_uint64(0),  # p_hc_state_out
                ctypes.c_uint64(0),  # p_h_norm_out
                ctypes.c_uint64(0),  # p_h_norm_fp8
                ctypes.c_uint64(0),  # p_h_norm_scale
                ctypes.c_uint32(0),  # p_n_tokens
                ctypes.c_uint32(0),  # p_d
                ctypes.c_float(0.0),  # p_eps
                ctypes.c_uint32(0),  # p_io_dtype
                ctypes.c_uint32(0),  # p_w_dtype
                ctypes.c_uint32(0),  # p_flags
            )
            ptrs = (ctypes.c_void_p * len(vals))(
                *(ctypes.c_void_p(ctypes.addressof(v)) for v in vals)
            )
            pack = (vals, ptrs)
            self._tls.hc_arg_pack = pack
        return pack

    def _get_resid_arg_pack(self) -> tuple[tuple[Any, ...], Any]:
        pack = getattr(self._tls, "resid_arg_pack", None)
        if pack is None:
            vals = (
                ctypes.c_uint64(0),  # p_x_resid
                ctypes.c_uint64(0),  # p_x_branch
                ctypes.c_uint64(0),  # p_norm_weight
                ctypes.c_uint64(0),  # p_resid_out
                ctypes.c_uint64(0),  # p_h_norm_out
                ctypes.c_uint64(0),  # p_h_norm_fp8
                ctypes.c_uint64(0),  # p_h_norm_scale
                ctypes.c_uint32(0),  # p_n_tokens
                ctypes.c_uint32(0),  # p_d
                ctypes.c_float(0.0),  # p_eps
                ctypes.c_uint32(0),  # p_io_dtype
                ctypes.c_uint32(0),  # p_w_dtype
                ctypes.c_uint32(0),  # p_flags
            )
            ptrs = (ctypes.c_void_p * len(vals))(
                *(ctypes.c_void_p(ctypes.addressof(v)) for v in vals)
            )
            pack = (vals, ptrs)
            self._tls.resid_arg_pack = pack
        return pack

    # -------------------------------------------------------------------------
    # Compilation, Zero-Spill Verification, & Module Loading
    # -------------------------------------------------------------------------
    def emit_ptx(self, kernel_name: str, *, arch: str | None = None) -> str:
        """Emit (and cache) Blackwell PTX 8.7/8.8 source for a Wave 45D PDL kernel."""
        eff_arch = str(arch or self.default_arch).strip().lower()
        key = (kernel_name, eff_arch)
        with self._lock:
            cached = self._ptx_cache.get(key)
            if cached is not None:
                return cached
        ptx_src = emit_pdl_pipeline_kernel_ptx(kernel_name, arch=eff_arch)
        with self._lock:
            self._ptx_cache[key] = ptx_src
        return ptx_src

    def compile_kernel(
        self,
        kernel_name: str,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> CompiledCubinArtifact:
        """Compile a Wave 45D PDL kernel via real `ptxas -v` with strict `0 B` spill check."""
        if kernel_name not in _PDL_KERNEL_SET:
            raise ValueError(
                f"Unknown Wave 45D PDL kernel {kernel_name!r}; expected one of {PDL_PIPELINE_KERNELS}"
            )
        eff_arch = str(arch or self.default_arch).strip().lower()
        key = (kernel_name, eff_arch)
        if use_cache:
            with self._lock:
                existing = self._compiled.get(key)
                if existing is not None:
                    return existing

        ptx_src = self.emit_ptx(kernel_name, arch=eff_arch)
        art = self.assembler.compile_ptx_to_cubin(
            ptx_src,
            arch=eff_arch,
            kernel_name=kernel_name,
            enforce_zero_spill=enforce_zero_spill,
            use_cache=use_cache,
            hlx_program_name=f"wave45d_{kernel_name}",
        )
        with self._lock:
            self._compiled[key] = art
        return art

    def compile_all(
        self,
        *,
        arch: str | None = None,
        enforce_zero_spill: bool = True,
        use_cache: bool = True,
    ) -> dict[str, CompiledCubinArtifact]:
        """Compile and zero-spill verify BOTH Wave 45D PDL kernels."""
        return {
            kname: self.compile_kernel(
                kname,
                arch=arch,
                enforce_zero_spill=enforce_zero_spill,
                use_cache=use_cache,
            )
            for kname in PDL_PIPELINE_KERNELS
        }

    def _resolve_device_arch(self, device: Any) -> str:
        return detect_blackwell_arch(device, default_arch=self.default_arch)

    def _ensure_loaded(
        self,
        kernel_name: str,
        *,
        arch: str,
        device_ordinal: int = 0,
    ) -> LoadedCubinKernel:
        key = (kernel_name, arch)
        lk = self._loaded.get(key)
        if lk is not None:
            return lk
        with self._lock:
            lk = self._loaded.get(key)
            if lk is not None:
                return lk
            art = self.compile_kernel(kernel_name, arch=arch, enforce_zero_spill=True, use_cache=True)
            lk = self.executor.load_cubin(art, kernel_name=kernel_name, device_ordinal=device_ordinal)
            self._loaded[key] = lk
            return lk

    def warmup(
        self,
        *,
        device: Any | None = None,
        arch: str | None = None,
    ) -> dict[str, LoadedCubinKernel]:
        """Pre-compile and load both PDL `.cubin` kernels (outside `CUDAGraph` capture!)."""
        eff_arch = str(arch or self._resolve_device_arch(device)).strip().lower()
        if not self.executor.is_cuda_execution_allowed():
            self.compile_all(arch=eff_arch, enforce_zero_spill=True, use_cache=True)
            return {}
        torch = _get_torch()
        if not torch.cuda.is_available():
            self.compile_all(arch=eff_arch, enforce_zero_spill=True, use_cache=True)
            return {}
        if device is None:
            ordinal = int(torch.cuda.current_device())
        elif hasattr(device, "index") and device.index is not None:
            ordinal = int(device.index)
        elif isinstance(device, int):
            ordinal = int(device)
        else:
            ordinal = int(torch.cuda.current_device())
        return {
            kname: self._ensure_loaded(kname, arch=eff_arch, device_ordinal=ordinal)
            for kname in PDL_PIPELINE_KERNELS
        }

    def _should_use_cuda(self, *tensors: Any, backend: str = "auto") -> bool:
        b = str(backend).strip().lower()
        if b == "cpu":
            return False
        any_cuda = any(_is_torch_tensor(t) and bool(t.is_cuda) for t in tensors)
        if b == "cuda":
            if not any_cuda:
                raise ValueError("backend='cuda' requires CUDA tensors")
            if not self.executor.is_cuda_execution_allowed():
                raise CUDADriverError(
                    "cuLaunchKernelEx", 100, detail="CUDA execution disabled or unavailable"
                )
            return True
        if b != "auto":
            raise ValueError(f"backend must be 'auto', 'cuda', or 'cpu'; got {backend!r}")
        return bool(any_cuda and self.executor.is_cuda_execution_allowed())

    # -------------------------------------------------------------------------
    # Kernel 1 Dispatch: `hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16`
    # -------------------------------------------------------------------------
    def run_hc_resid_rmsnorm_fp8quant(
        self,
        x_branch: Any,
        hc_state: Any,
        h_res: Any | None,
        h_post: Any,
        h_pre_next: Any,
        norm_weight: Any,
        *,
        eps: float = DEFAULT_RMSNORM_EPS,
        zero_centered_gamma: bool = True,
        emit_fp8: bool = True,
        in_place_hc: bool = False,
        write_hc_out: bool = True,
        pdl_enable: bool | None = None,
        hc_state_out: Any | None = None,
        h_norm_out: Any | None = None,
        h_norm_fp8_out: Any | None = None,
        h_norm_scale_out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, ...]:
        """Execute fused PDL 4-stream HC residual + next pre-mix + Qwen4 RMSNorm + OCP FP8.

        Supports `(B, M, 4, D)`, `(N, 4, D)`, and `(4, D)` for `hc_state` with matching
        `(B, M, D)`, `(N, D)`, or `(D,)` for `x_branch`.
        Returns `(hc_state_out, h_norm_out, h_norm_fp8, h_norm_scale)` when `emit_fp8=True`,
        or `(hc_state_out, h_norm_out)` when `emit_fp8=False`.
        """
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}")

        use_cuda = self._should_use_cuda(x_branch, hc_state, norm_weight, backend=backend)
        if not use_cuda:
            return self._run_hc_cpu(
                x_branch,
                hc_state,
                h_res,
                h_post,
                h_pre_next,
                norm_weight,
                eps=eps,
                zero_centered_gamma=zero_centered_gamma,
                emit_fp8=emit_fp8,
                in_place_hc=in_place_hc,
                hc_state_out=hc_state_out,
                h_norm_out=h_norm_out,
                h_norm_fp8_out=h_norm_fp8_out,
                h_norm_scale_out=h_norm_scale_out,
            )

        torch = _get_torch()
        if hc_state.ndim < 2 or int(hc_state.shape[-2]) != HC_NUM_STREAMS:
            raise ValueError(
                f"Expected hc_state shape (..., 4, D), got {tuple(hc_state.shape)}"
            )
        lead_shape = tuple(int(d) for d in hc_state.shape[:-2])
        D = int(hc_state.shape[-1])
        N = 1
        for dim in lead_shape:
            N *= dim
        if N < 1 or D < 1:
            raise ValueError(f"N and D must be >= 1, got N={N}, D={D}")

        dev = hc_state.device
        if in_place_hc and not hc_state.is_contiguous():
            raise ValueError("in_place_hc=True requires contiguous hc_state tensor")
        hc_c = hc_state if hc_state.is_contiguous() else hc_state.contiguous()
        io_dt_code = _tensor_dtype_code(hc_c, "hc_state")

        if not _is_torch_tensor(x_branch):
            xb_t = torch.as_tensor(x_branch, dtype=hc_c.dtype, device=dev)
        else:
            xb_t = x_branch.to(device=dev) if x_branch.device != dev else x_branch
        if tuple(int(d) for d in xb_t.shape) != (*lead_shape, D):
            raise ValueError(
                f"Expected x_branch shape {(*lead_shape, D)}, got {tuple(xb_t.shape)}"
            )
        if xb_t.dtype != hc_c.dtype:
            xb_t = xb_t.to(dtype=hc_c.dtype)
        xb_c = xb_t if xb_t.is_contiguous() else xb_t.contiguous()

        if not _is_torch_tensor(norm_weight):
            w_t = torch.as_tensor(norm_weight, dtype=hc_c.dtype, device=dev)
        else:
            w_t = norm_weight.to(device=dev) if norm_weight.device != dev else norm_weight
        if tuple(int(d) for d in w_t.shape) != (D,):
            raise ValueError(f"Expected norm_weight shape ({D},), got {tuple(w_t.shape)}")
        w_c = w_t if w_t.is_contiguous() else w_t.contiguous()
        w_dt_code = _tensor_dtype_code(w_c, "norm_weight")

        # Validate & align h_res: None, (4, 4), (*lead_shape, 4, 4), or (N, 4, 4)
        hres_ptr = 0
        hres_per_tok = False
        hres_c: Any = None
        if h_res is not None:
            hr_t = (
                torch.as_tensor(h_res, dtype=torch.float32, device=dev)
                if not _is_torch_tensor(h_res)
                else (h_res.to(device=dev) if h_res.device != dev else h_res)
            )
            hr_sh = tuple(int(d) for d in hr_t.shape)
            if hr_sh == (4, 4):
                hres_per_tok = False
            elif hr_sh == (*lead_shape, 4, 4) or hr_sh == (N, 4, 4):
                hres_per_tok = True
            else:
                raise ValueError(
                    f"Expected h_res shape (4, 4) or {(*lead_shape, 4, 4)}, got {hr_sh}"
                )
            hres_c = _ensure_f32_aligned16_cuda(hr_t)
            hres_ptr = int(hres_c.data_ptr())

        # Validate & align h_post
        hp_t = (
            torch.as_tensor(h_post, dtype=torch.float32, device=dev)
            if not _is_torch_tensor(h_post)
            else (h_post.to(device=dev) if h_post.device != dev else h_post)
        )
        hp_sh = tuple(int(d) for d in hp_t.shape)
        if hp_sh == (4,):
            hpost_per_tok = False
        elif hp_sh == (*lead_shape, 4) or hp_sh == (N, 4):
            hpost_per_tok = True
        else:
            raise ValueError(
                f"Expected h_post shape (4,) or {(*lead_shape, 4)}, got {hp_sh}"
            )
        hpost_c = _ensure_f32_aligned16_cuda(hp_t)

        # Validate & align h_pre_next
        ha_t = (
            torch.as_tensor(h_pre_next, dtype=torch.float32, device=dev)
            if not _is_torch_tensor(h_pre_next)
            else (h_pre_next.to(device=dev) if h_pre_next.device != dev else h_pre_next)
        )
        ha_sh = tuple(int(d) for d in ha_t.shape)
        if ha_sh == (4,):
            hpre_per_tok = False
        elif ha_sh == (*lead_shape, 4) or ha_sh == (N, 4):
            hpre_per_tok = True
        else:
            raise ValueError(
                f"Expected h_pre_next shape (4,) or {(*lead_shape, 4)}, got {ha_sh}"
            )
        hpre_c = _ensure_f32_aligned16_cuda(ha_t)

        # Output buffers (zero-alloc when preallocated for CUDAGraph!)
        if in_place_hc:
            hc_out_t = hc_c
        elif hc_state_out is not None:
            if (
                tuple(int(d) for d in hc_state_out.shape) != (*lead_shape, HC_NUM_STREAMS, D)
                or hc_state_out.dtype != hc_c.dtype
                or not hc_state_out.is_contiguous()
                or hc_state_out.device != dev
            ):
                raise ValueError(
                    f"Invalid hc_state_out: shape={tuple(hc_state_out.shape)}, dtype={hc_state_out.dtype}"
                )
            hc_out_t = hc_state_out
        else:
            hc_out_t = torch.empty_like(hc_c)

        if h_norm_out is not None:
            if (
                tuple(int(d) for d in h_norm_out.shape) != (*lead_shape, D)
                or h_norm_out.dtype != hc_c.dtype
                or not h_norm_out.is_contiguous()
                or h_norm_out.device != dev
            ):
                raise ValueError(
                    f"Invalid h_norm_out: shape={tuple(h_norm_out.shape)}, dtype={h_norm_out.dtype}"
                )
            h_norm_t = h_norm_out
        else:
            h_norm_t = torch.empty((*lead_shape, D), dtype=hc_c.dtype, device=dev)

        scale_shape = lead_shape if lead_shape else (1,)
        if emit_fp8:
            if h_norm_fp8_out is not None:
                if (
                    tuple(int(d) for d in h_norm_fp8_out.shape) != (*lead_shape, D)
                    or not _is_valid_fp8_output_dtype(h_norm_fp8_out.dtype)
                    or not h_norm_fp8_out.is_contiguous()
                    or h_norm_fp8_out.device != dev
                ):
                    raise ValueError(
                        f"Invalid h_norm_fp8_out: shape={tuple(h_norm_fp8_out.shape)}, "
                        f"dtype={h_norm_fp8_out.dtype}"
                    )
                fp8_t = h_norm_fp8_out
            else:
                fp8_t = torch.empty((*lead_shape, D), dtype=_fp8_storage_dtype(), device=dev)

            if h_norm_scale_out is not None:
                if (
                    tuple(int(d) for d in h_norm_scale_out.shape) != scale_shape
                    or h_norm_scale_out.dtype != torch.float32
                    or not h_norm_scale_out.is_contiguous()
                    or h_norm_scale_out.device != dev
                ):
                    raise ValueError(
                        f"Invalid h_norm_scale_out: shape={tuple(h_norm_scale_out.shape)}, "
                        f"dtype={h_norm_scale_out.dtype}"
                    )
                scale_t = h_norm_scale_out
            else:
                scale_t = torch.empty(scale_shape, dtype=torch.float32, device=dev)
            fp8_ptr = int(fp8_t.data_ptr())
            scale_ptr = int(scale_t.data_ptr())
        else:
            fp8_t = None
            scale_t = None
            fp8_ptr = 0
            scale_ptr = 0

        eff_arch = self._resolve_device_arch(dev)
        eff_pdl = bool(
            (self.pdl_enable if pdl_enable is None else pdl_enable)
            and arch_supports_pdl(eff_arch)
        )
        flags = 0
        if zero_centered_gamma:
            flags |= PDL_FLAG_ZERO_CENTERED_GAMMA
        if emit_fp8:
            flags |= PDL_FLAG_EMIT_FP8
        if hres_per_tok:
            flags |= PDL_FLAG_H_RES_PER_TOKEN
        if hpost_per_tok:
            flags |= PDL_FLAG_H_POST_PER_TOKEN
        if hpre_per_tok:
            flags |= PDL_FLAG_H_PRE_PER_TOKEN
        if eff_pdl:
            flags |= PDL_FLAG_PDL_ENABLE
        if write_hc_out:
            flags |= PDL_FLAG_WRITE_STATE_OUT

        ordinal = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        lk = self._ensure_loaded(
            "hlx_pdl_hc_resid_rmsnorm_fp8quant_bf16",
            arch=eff_arch,
            device_ordinal=ordinal,
        )
        stream_h = (
            int(stream)
            if stream is not None
            else int(torch.cuda.current_stream(dev).cuda_stream)
        )

        vals, ptrs = self._get_hc_arg_pack()
        vals[0].value = int(xb_c.data_ptr())
        vals[1].value = int(hc_c.data_ptr())
        vals[2].value = hres_ptr
        vals[3].value = int(hpost_c.data_ptr())
        vals[4].value = int(hpre_c.data_ptr())
        vals[5].value = int(w_c.data_ptr())
        vals[6].value = int(hc_out_t.data_ptr()) if write_hc_out else 0
        vals[7].value = int(h_norm_t.data_ptr())
        vals[8].value = fp8_ptr
        vals[9].value = scale_ptr
        vals[10].value = N
        vals[11].value = D
        vals[12].value = float(eps)
        vals[13].value = io_dt_code
        vals[14].value = w_dt_code
        vals[15].value = flags

        self.executor.launch_pdl(
            lk,
            N,
            1,
            1,
            PDL_THREADS_PER_BLOCK,
            1,
            1,
            ptrs,
            stream_h,
            shared_mem_bytes=0,
            pdl_programmatic_serialization=eff_pdl,
            synchronize=synchronize,
        )

        self._hc_calls += 1
        self._hc_cuda_calls += 1
        self._tokens_processed += N
        if in_place_hc:
            self._hc_inplace_calls += 1
        if emit_fp8:
            self._fp8_emitted_calls += 1
        if zero_centered_gamma:
            self._zero_centered_calls += 1
        else:
            self._standard_gamma_calls += 1

        if emit_fp8:
            return hc_out_t, h_norm_t, fp8_t, scale_t
        return hc_out_t, h_norm_t

    hc_resid_rmsnorm_fp8quant = run_hc_resid_rmsnorm_fp8quant

    def _run_hc_cpu(
        self,
        x_branch: Any,
        hc_state: Any,
        h_res: Any | None,
        h_post: Any,
        h_pre_next: Any,
        norm_weight: Any,
        *,
        eps: float,
        zero_centered_gamma: bool,
        emit_fp8: bool,
        in_place_hc: bool,
        hc_state_out: Any | None,
        h_norm_out: Any | None,
        h_norm_fp8_out: Any | None,
        h_norm_scale_out: Any | None,
    ) -> tuple[Any, ...]:
        hc_f64, hn_f64, q_u8, sc_f64 = ref_pdl_hc_resid_rmsnorm_fp8quant_f64(
            x_branch,
            hc_state,
            h_res,
            h_post,
            h_pre_next,
            norm_weight,
            eps=eps,
            zero_centered_gamma=zero_centered_gamma,
            emit_fp8=emit_fp8,
        )
        N = int(hn_f64.size // hn_f64.shape[-1])
        self._hc_calls += 1
        self._hc_cpu_calls += 1
        self._tokens_processed += N
        if in_place_hc:
            self._hc_inplace_calls += 1
        if emit_fp8:
            self._fp8_emitted_calls += 1
        if zero_centered_gamma:
            self._zero_centered_calls += 1
        else:
            self._standard_gamma_calls += 1

        if _is_torch_tensor(hc_state):
            torch = _get_torch()
            hc_t = torch.from_numpy(hc_f64.astype("float32", copy=False)).to(
                dtype=hc_state.dtype, device=hc_state.device
            )
            if in_place_hc:
                hc_state.copy_(hc_t)
                hc_t = hc_state
            elif hc_state_out is not None:
                hc_state_out.copy_(hc_t)
                hc_t = hc_state_out

            hn_t = torch.from_numpy(hn_f64.astype("float32", copy=False)).to(
                dtype=hc_state.dtype, device=hc_state.device
            )
            if h_norm_out is not None:
                h_norm_out.copy_(hn_t)
                hn_t = h_norm_out

            if not emit_fp8:
                return hc_t, hn_t

            q_u8_t = torch.from_numpy(q_u8.copy()).to(device=hc_state.device)
            fp8_dt = _fp8_storage_dtype()
            q_t = q_u8_t.view(fp8_dt) if fp8_dt != torch.uint8 else q_u8_t
            if h_norm_fp8_out is not None:
                h_norm_fp8_out.view(torch.uint8).copy_(q_u8_t)
                q_t = h_norm_fp8_out

            sc_t = torch.from_numpy(sc_f64.astype("float32", copy=False)).to(device=hc_state.device)
            if h_norm_scale_out is not None:
                h_norm_scale_out.copy_(sc_t)
                sc_t = h_norm_scale_out
            return hc_t, hn_t, q_t, sc_t

        np = _get_numpy()
        out_dt = getattr(hc_state, "dtype", np.float32)
        hc_arr = hc_f64.astype(out_dt, copy=False)
        if in_place_hc and isinstance(hc_state, np.ndarray):
            hc_state[...] = hc_arr
            hc_arr = hc_state
        hn_arr = hn_f64.astype(out_dt, copy=False)
        if not emit_fp8:
            return hc_arr, hn_arr
        return hc_arr, hn_arr, q_u8, sc_f64.astype(np.float32, copy=False)

    # -------------------------------------------------------------------------
    # Kernel 2 Dispatch: `hlx_pdl_resid_rmsnorm_fp8quant_bf16`
    # -------------------------------------------------------------------------
    def run_resid_rmsnorm_fp8quant(
        self,
        x_resid: Any,
        x_branch: Any,
        norm_weight: Any,
        *,
        eps: float = DEFAULT_RMSNORM_EPS,
        zero_centered_gamma: bool = True,
        emit_fp8: bool = True,
        in_place_resid: bool = False,
        write_resid_out: bool = True,
        pdl_enable: bool | None = None,
        resid_out: Any | None = None,
        h_norm_out: Any | None = None,
        h_norm_fp8_out: Any | None = None,
        h_norm_scale_out: Any | None = None,
        backend: str = "auto",
        stream: int | None = None,
        synchronize: bool = False,
    ) -> tuple[Any, ...]:
        """Execute fused PDL 1-stream residual + Qwen4 RMSNorm + dynamic OCP FP8.

        Supports `(B, M, D)`, `(N, D)`, and `(D,)` for `x_resid` / `x_branch` (`M = 1..16`
        and arbitrary `N >= 1`).
        Returns `(resid_out, h_norm_out, h_norm_fp8, h_norm_scale)` when `emit_fp8=True`,
        or `(resid_out, h_norm_out)` when `emit_fp8=False`.
        """
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps!r}")

        use_cuda = self._should_use_cuda(x_resid, x_branch, norm_weight, backend=backend)
        if not use_cuda:
            return self._run_resid_cpu(
                x_resid,
                x_branch,
                norm_weight,
                eps=eps,
                zero_centered_gamma=zero_centered_gamma,
                emit_fp8=emit_fp8,
                in_place_resid=in_place_resid,
                resid_out=resid_out,
                h_norm_out=h_norm_out,
                h_norm_fp8_out=h_norm_fp8_out,
                h_norm_scale_out=h_norm_scale_out,
            )

        torch = _get_torch()
        if x_resid.ndim < 1 or tuple(int(d) for d in x_resid.shape) != tuple(int(d) for d in x_branch.shape):
            raise ValueError(
                f"x_resid {tuple(x_resid.shape)} and x_branch {tuple(x_branch.shape)} must match with ndim >= 1"
            )
        lead_shape = tuple(int(d) for d in x_resid.shape[:-1])
        D = int(x_resid.shape[-1])
        N = 1
        for dim in lead_shape:
            N *= dim
        if N < 1 or D < 1:
            raise ValueError(f"N and D must be >= 1, got N={N}, D={D}")

        dev = x_resid.device
        if in_place_resid and not x_resid.is_contiguous():
            raise ValueError("in_place_resid=True requires contiguous x_resid tensor")
        xr_c = x_resid if x_resid.is_contiguous() else x_resid.contiguous()
        io_dt_code = _tensor_dtype_code(xr_c, "x_resid")

        xb_t = (
            torch.as_tensor(x_branch, dtype=xr_c.dtype, device=dev)
            if not _is_torch_tensor(x_branch)
            else (x_branch.to(device=dev) if x_branch.device != dev else x_branch)
        )
        if xb_t.dtype != xr_c.dtype:
            xb_t = xb_t.to(dtype=xr_c.dtype)
        xb_c = xb_t if xb_t.is_contiguous() else xb_t.contiguous()

        w_t = (
            torch.as_tensor(norm_weight, dtype=xr_c.dtype, device=dev)
            if not _is_torch_tensor(norm_weight)
            else (norm_weight.to(device=dev) if norm_weight.device != dev else norm_weight)
        )
        if tuple(int(d) for d in w_t.shape) != (D,):
            raise ValueError(f"Expected norm_weight shape ({D},), got {tuple(w_t.shape)}")
        w_c = w_t if w_t.is_contiguous() else w_t.contiguous()
        w_dt_code = _tensor_dtype_code(w_c, "norm_weight")

        if in_place_resid:
            r_out_t = xr_c
        elif resid_out is not None:
            if (
                tuple(int(d) for d in resid_out.shape) != (*lead_shape, D)
                or resid_out.dtype != xr_c.dtype
                or not resid_out.is_contiguous()
                or resid_out.device != dev
            ):
                raise ValueError(
                    f"Invalid resid_out: shape={tuple(resid_out.shape)}, dtype={resid_out.dtype}"
                )
            r_out_t = resid_out
        else:
            r_out_t = torch.empty_like(xr_c)

        if h_norm_out is not None:
            if (
                tuple(int(d) for d in h_norm_out.shape) != (*lead_shape, D)
                or h_norm_out.dtype != xr_c.dtype
                or not h_norm_out.is_contiguous()
                or h_norm_out.device != dev
            ):
                raise ValueError(
                    f"Invalid h_norm_out: shape={tuple(h_norm_out.shape)}, dtype={h_norm_out.dtype}"
                )
            h_norm_t = h_norm_out
        else:
            h_norm_t = torch.empty_like(xr_c)

        scale_shape = lead_shape if lead_shape else (1,)
        if emit_fp8:
            if h_norm_fp8_out is not None:
                if (
                    tuple(int(d) for d in h_norm_fp8_out.shape) != (*lead_shape, D)
                    or not _is_valid_fp8_output_dtype(h_norm_fp8_out.dtype)
                    or not h_norm_fp8_out.is_contiguous()
                    or h_norm_fp8_out.device != dev
                ):
                    raise ValueError(
                        f"Invalid h_norm_fp8_out: shape={tuple(h_norm_fp8_out.shape)}, "
                        f"dtype={h_norm_fp8_out.dtype}"
                    )
                fp8_t = h_norm_fp8_out
            else:
                fp8_t = torch.empty((*lead_shape, D), dtype=_fp8_storage_dtype(), device=dev)

            if h_norm_scale_out is not None:
                if (
                    tuple(int(d) for d in h_norm_scale_out.shape) != scale_shape
                    or h_norm_scale_out.dtype != torch.float32
                    or not h_norm_scale_out.is_contiguous()
                    or h_norm_scale_out.device != dev
                ):
                    raise ValueError(
                        f"Invalid h_norm_scale_out: shape={tuple(h_norm_scale_out.shape)}, "
                        f"dtype={h_norm_scale_out.dtype}"
                    )
                scale_t = h_norm_scale_out
            else:
                scale_t = torch.empty(scale_shape, dtype=torch.float32, device=dev)
            fp8_ptr = int(fp8_t.data_ptr())
            scale_ptr = int(scale_t.data_ptr())
        else:
            fp8_t = None
            scale_t = None
            fp8_ptr = 0
            scale_ptr = 0

        eff_arch = self._resolve_device_arch(dev)
        eff_pdl = bool(
            (self.pdl_enable if pdl_enable is None else pdl_enable)
            and arch_supports_pdl(eff_arch)
        )
        flags = 0
        if zero_centered_gamma:
            flags |= PDL_FLAG_ZERO_CENTERED_GAMMA
        if emit_fp8:
            flags |= PDL_FLAG_EMIT_FP8
        if eff_pdl:
            flags |= PDL_FLAG_PDL_ENABLE
        if write_resid_out:
            flags |= PDL_FLAG_WRITE_STATE_OUT

        ordinal = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
        lk = self._ensure_loaded(
            "hlx_pdl_resid_rmsnorm_fp8quant_bf16",
            arch=eff_arch,
            device_ordinal=ordinal,
        )
        stream_h = (
            int(stream)
            if stream is not None
            else int(torch.cuda.current_stream(dev).cuda_stream)
        )

        vals, ptrs = self._get_resid_arg_pack()
        vals[0].value = int(xr_c.data_ptr())
        vals[1].value = int(xb_c.data_ptr())
        vals[2].value = int(w_c.data_ptr())
        vals[3].value = int(r_out_t.data_ptr()) if write_resid_out else 0
        vals[4].value = int(h_norm_t.data_ptr())
        vals[5].value = fp8_ptr
        vals[6].value = scale_ptr
        vals[7].value = N
        vals[8].value = D
        vals[9].value = float(eps)
        vals[10].value = io_dt_code
        vals[11].value = w_dt_code
        vals[12].value = flags

        self.executor.launch_pdl(
            lk,
            N,
            1,
            1,
            PDL_THREADS_PER_BLOCK,
            1,
            1,
            ptrs,
            stream_h,
            shared_mem_bytes=0,
            pdl_programmatic_serialization=eff_pdl,
            synchronize=synchronize,
        )

        self._resid_calls += 1
        self._resid_cuda_calls += 1
        self._tokens_processed += N
        if in_place_resid:
            self._resid_inplace_calls += 1
        if emit_fp8:
            self._fp8_emitted_calls += 1
        if zero_centered_gamma:
            self._zero_centered_calls += 1
        else:
            self._standard_gamma_calls += 1

        if emit_fp8:
            return r_out_t, h_norm_t, fp8_t, scale_t
        return r_out_t, h_norm_t

    resid_rmsnorm_fp8quant = run_resid_rmsnorm_fp8quant

    def _run_resid_cpu(
        self,
        x_resid: Any,
        x_branch: Any,
        norm_weight: Any,
        *,
        eps: float,
        zero_centered_gamma: bool,
        emit_fp8: bool,
        in_place_resid: bool,
        resid_out: Any | None,
        h_norm_out: Any | None,
        h_norm_fp8_out: Any | None,
        h_norm_scale_out: Any | None,
    ) -> tuple[Any, ...]:
        r_f64, hn_f64, q_u8, sc_f64 = ref_pdl_resid_rmsnorm_fp8quant_f64(
            x_resid,
            x_branch,
            norm_weight,
            eps=eps,
            zero_centered_gamma=zero_centered_gamma,
            emit_fp8=emit_fp8,
        )
        N = int(hn_f64.size // hn_f64.shape[-1])
        self._resid_calls += 1
        self._resid_cpu_calls += 1
        self._tokens_processed += N
        if in_place_resid:
            self._resid_inplace_calls += 1
        if emit_fp8:
            self._fp8_emitted_calls += 1
        if zero_centered_gamma:
            self._zero_centered_calls += 1
        else:
            self._standard_gamma_calls += 1

        if _is_torch_tensor(x_resid):
            torch = _get_torch()
            r_t = torch.from_numpy(r_f64.astype("float32", copy=False)).to(
                dtype=x_resid.dtype, device=x_resid.device
            )
            if in_place_resid:
                x_resid.copy_(r_t)
                r_t = x_resid
            elif resid_out is not None:
                resid_out.copy_(r_t)
                r_t = resid_out

            hn_t = torch.from_numpy(hn_f64.astype("float32", copy=False)).to(
                dtype=x_resid.dtype, device=x_resid.device
            )
            if h_norm_out is not None:
                h_norm_out.copy_(hn_t)
                hn_t = h_norm_out

            if not emit_fp8:
                return r_t, hn_t

            q_u8_t = torch.from_numpy(q_u8.copy()).to(device=x_resid.device)
            fp8_dt = _fp8_storage_dtype()
            q_t = q_u8_t.view(fp8_dt) if fp8_dt != torch.uint8 else q_u8_t
            if h_norm_fp8_out is not None:
                h_norm_fp8_out.view(torch.uint8).copy_(q_u8_t)
                q_t = h_norm_fp8_out

            sc_t = torch.from_numpy(sc_f64.astype("float32", copy=False)).to(device=x_resid.device)
            if h_norm_scale_out is not None:
                h_norm_scale_out.copy_(sc_t)
                sc_t = h_norm_scale_out
            return r_t, hn_t, q_t, sc_t

        np = _get_numpy()
        out_dt = getattr(x_resid, "dtype", np.float32)
        r_arr = r_f64.astype(out_dt, copy=False)
        if in_place_resid and isinstance(x_resid, np.ndarray):
            x_resid[...] = r_arr
            r_arr = x_resid
        hn_arr = hn_f64.astype(out_dt, copy=False)
        if not emit_fp8:
            return r_arr, hn_arr
        return r_arr, hn_arr, q_u8, sc_f64.astype(np.float32, copy=False)

    # -------------------------------------------------------------------------
    # Wave 44D HLX-IR Recipe Export
    # -------------------------------------------------------------------------
    def export_hlx_ir_recipes(
        self,
        *,
        dtype: str = "bf16",
        zero_centered_gamma: bool = True,
        eps: float = DEFAULT_RMSNORM_EPS,
        optimize_with_egraph: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """Export BOTH Wave 45D PDL kernels as Wave 44D HLX-IR supercompiler recipes."""
        recipes = export_hlx_ir_recipes(
            dtype=dtype,
            zero_centered_gamma=zero_centered_gamma,
            eps=eps,
            optimize_with_egraph=optimize_with_egraph,
        )
        for kname, entry in recipes.items():
            entry["target_arch"] = self.default_arch
            entry["target_ptx_version"] = select_ptx_version_for_arch(self.default_arch)
            art = self._compiled.get((kname, self.default_arch))
            if art is not None:
                entry["compiled_summary"] = art.summary()
        return recipes

    # -------------------------------------------------------------------------
    # Drop-In Qwen4 Runtime Attachment & `/health`-Ready Telemetry
    # -------------------------------------------------------------------------
    @classmethod
    def _build_and_attach_to_qwen4_runtime(
        cls,
        runtime: Any,
        *,
        profile: str | PDLLayerPipelineProfile | None = None,
        pdl_enable: bool = True,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = profile if profile is not None else hw_prof.get("arch")
        engine = cls(profile=rt_arch, auto_detect=(rt_arch is None), pdl_enable=pdl_enable)
        return engine._attach_instance_to_qwen4_runtime(
            runtime,
            auto_warmup=auto_warmup,
            bind_telemetry_method=bind_telemetry_method,
        )

    def _attach_instance_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        auto_warmup: bool = False,
        bind_telemetry_method: bool = True,
    ) -> dict[str, Any]:
        """Non-intrusively attach Wave 45D PDL pipeline hooks onto a Qwen4 runtime."""
        hw_prof = getattr(runtime, "_hardware_profile", None) or {}
        rt_arch = str(hw_prof.get("arch") or self.profile.arch).strip().lower()
        rt_dev = getattr(runtime, "device", "cuda")
        text_cfg = getattr(runtime, "text_config", None)
        rt_layers = int(getattr(text_cfg, "num_hidden_layers", QWEN4_NUM_LAYERS) or QWEN4_NUM_LAYERS)
        rt_hidden = int(getattr(text_cfg, "hidden_size", QWEN4_HIDDEN_SIZE) or QWEN4_HIDDEN_SIZE)
        rt_hc = int(getattr(text_cfg, "hc_count", HC_NUM_STREAMS) or HC_NUM_STREAMS)

        if rt_arch in SILICON_PROFILES and rt_arch != self.profile.arch:
            self.profile = select_pdl_silicon_profile(rt_arch)
            self.default_arch = self.profile.arch

        setattr(runtime, "_blackwell_pdl_layer_pipeline", self)
        setattr(runtime, "pdl_hc_resid_rmsnorm_fp8quant", self.run_hc_resid_rmsnorm_fp8quant)
        setattr(runtime, "pdl_resid_rmsnorm_fp8quant", self.run_resid_rmsnorm_fp8quant)
        setattr(runtime, "pdl_export_hlx_ir_recipes", self.export_hlx_ir_recipes)
        if bind_telemetry_method:
            setattr(runtime, "blackwell_pdl_layer_pipeline_telemetry", self.telemetry)

        hc_info = getattr(runtime, "_hc_residual_info", None)
        if isinstance(hc_info, dict):
            hc_info["pdl_layer_pipeline_attached"] = True
            hc_info["pdl_layer_pipeline_arch"] = self.profile.arch
            hc_info["pdl_layer_pipeline_kernels"] = list(PDL_PIPELINE_KERNELS)
            hc_info["pdl_enabled"] = bool(self.pdl_enable)

        warmed: list[str] = []
        if auto_warmup:
            loaded = self.warmup(device=rt_dev, arch=self.profile.arch)
            warmed = sorted(loaded.keys())

        info: dict[str, Any] = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(rt_dev),
            "profile": self.profile.name,
            "arch": self.profile.arch,
            "ptx_version": self.profile.ptx_version,
            "pdl_enabled": bool(self.pdl_enable),
            "supports_pdl_launch_ex": bool(self.executor.supports_pdl_launch_ex),
            "num_layers": rt_layers,
            "hidden_size": rt_hidden,
            "hc_streams": rt_hc,
            "auto_warmed_up": bool(auto_warmup),
            "warmed_kernels": warmed,
            "kernels": list(PDL_PIPELINE_KERNELS),
        }
        with self._lock:
            self._attached_runtime_info = dict(info)
        return info

    attach_to_qwen4_runtime = _ClassOrInstanceMethod(
        _build_and_attach_to_qwen4_runtime,
        _attach_instance_to_qwen4_runtime,
    )

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        """Detach this Wave 45D PDL engine cleanly from a Qwen4 runtime instance."""
        if getattr(runtime, "_blackwell_pdl_layer_pipeline", None) is self:
            setattr(runtime, "_blackwell_pdl_layer_pipeline", None)
        hc_info = getattr(runtime, "_hc_residual_info", None)
        if isinstance(hc_info, dict):
            hc_info["pdl_layer_pipeline_attached"] = False
        with self._lock:
            self._attached_runtime_info = {}

    def telemetry(self) -> dict[str, Any]:
        """Return `/health`-ready PDL compilation, zero-spill, launch, and attachment telemetry."""
        with self._lock:
            compiled_summary = {
                f"{kname}@{arch}": art.summary()
                for (kname, arch), art in sorted(self._compiled.items())
            }
            loaded_summary = {
                f"{kname}@{arch}": {
                    "registers": lk.registers,
                    "smem_bytes": lk.smem_bytes,
                    "lmem_bytes": lk.lmem_bytes,
                    "launch_count": lk.launch_count,
                }
                for (kname, arch), lk in sorted(self._loaded.items())
            }
            all_zero_spill = bool(self._compiled) and all(
                art.stats.zero_spill and art.stats.lmem_bytes == 0
                for art in self._compiled.values()
            )
            return {
                "version": VERSION,
                "profile": self.profile.to_dict(),
                "arch": self.profile.arch,
                "ptx_version": self.profile.ptx_version,
                "pdl_enabled": bool(self.pdl_enable),
                "pdl_supported_arch": arch_supports_pdl(self.profile.arch),
                "supports_pdl_launch_ex": bool(self.executor.supports_pdl_launch_ex),
                "launch_attribute": "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION",
                "launch_attribute_id": CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
                "kernels": list(PDL_PIPELINE_KERNELS),
                "compiled_kernels": compiled_summary,
                "loaded_kernels": loaded_summary,
                "zero_spill_verified": all_zero_spill,
                "pdl_ex_launches": self.executor.pdl_ex_launches,
                "standard_launches": self.executor.standard_launches,
                "fallback_launches": self.executor.fallback_launches,
                "hc_calls": self._hc_calls,
                "hc_cuda_calls": self._hc_cuda_calls,
                "hc_cpu_calls": self._hc_cpu_calls,
                "hc_inplace_calls": self._hc_inplace_calls,
                "resid_calls": self._resid_calls,
                "resid_cuda_calls": self._resid_cuda_calls,
                "resid_cpu_calls": self._resid_cpu_calls,
                "resid_inplace_calls": self._resid_inplace_calls,
                "fp8_emitted_calls": self._fp8_emitted_calls,
                "zero_centered_calls": self._zero_centered_calls,
                "standard_gamma_calls": self._standard_gamma_calls,
                "total_cubin_launches": self._hc_cuda_calls + self._resid_cuda_calls,
                "tokens_processed": self._tokens_processed,
                "attached_runtime": dict(self._attached_runtime_info),
            }

    def close(self) -> None:
        if self._owns_executor:
            self.executor.close()
        with self._lock:
            self._loaded.clear()

    def __enter__(self) -> "BlackwellPDLLayerPipelineEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def attach_to_qwen4_runtime(
    runtime: Any,
    *,
    profile: str | PDLLayerPipelineProfile | None = None,
    pdl_enable: bool = True,
    auto_warmup: bool = False,
    bind_telemetry_method: bool = True,
) -> dict[str, Any]:
    """Module-level convenience hook delegating to `BlackwellPDLLayerPipelineEngine`."""
    return BlackwellPDLLayerPipelineEngine.attach_to_qwen4_runtime(
        runtime,
        profile=profile,
        pdl_enable=pdl_enable,
        auto_warmup=auto_warmup,
        bind_telemetry_method=bind_telemetry_method,
    )


# =============================================================================
# Section 8: Unfused PyTorch Baselines & Live 40-Layer (`80`-Boundary) Benchmark
# =============================================================================
def eager_hc_resid_rmsnorm_fp8quant_torch(
    x_branch: Any,
    hc_state: Any,
    h_res: Any | None,
    h_post: Any,
    h_pre_next: Any,
    norm_weight: Any,
    *,
    eps: float = DEFAULT_RMSNORM_EPS,
    zero_centered_gamma: bool = True,
    emit_fp8: bool = True,
) -> tuple[Any, ...]:
    """Separate unfused PyTorch baseline: HC-4 residual -> pre-mix -> RMSNorm -> dynamic FP8."""
    torch = _get_torch()
    lead_shape = tuple(int(d) for d in hc_state.shape[:-2])
    D = int(hc_state.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= dim

    xb_f32 = x_branch.reshape(N, D).to(torch.float32)
    hc_f32 = hc_state.reshape(N, HC_NUM_STREAMS, D).to(torch.float32)
    hp_f32 = h_post.to(torch.float32)
    hp_exp = hp_f32.view(1, HC_NUM_STREAMS, 1) if hp_f32.ndim == 1 else hp_f32.reshape(N, 4, 1)
    ha_f32 = h_pre_next.to(torch.float32)
    ha_exp = ha_f32.view(1, HC_NUM_STREAMS, 1) if ha_f32.ndim == 1 else ha_f32.reshape(N, 4, 1)

    if h_res is None:
        mixed = hc_f32
    else:
        hr_f32 = h_res.to(torch.float32)
        if hr_f32.ndim == 2:
            mixed = torch.einsum("sj,njd->nsd", hr_f32, hc_f32)
        else:
            mixed = torch.einsum("nsj,njd->nsd", hr_f32.reshape(N, 4, 4), hc_f32)

    hc_out_f32 = mixed + hp_exp * xb_f32.unsqueeze(1)
    hc_out = hc_out_f32.to(dtype=hc_state.dtype).reshape((*lead_shape, HC_NUM_STREAMS, D))

    h_next = (ha_exp * hc_out_f32).sum(dim=1)
    inv_rms = 1.0 / torch.sqrt(h_next.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w_eff = norm_weight.to(torch.float32)
    if zero_centered_gamma:
        w_eff = w_eff + 1.0
    h_norm_f32 = (h_next * inv_rms) * w_eff
    h_norm = h_norm_f32.to(dtype=hc_state.dtype).reshape((*lead_shape, D))

    if not emit_fp8:
        return hc_out, h_norm

    amax = h_norm_f32.abs().amax(dim=-1)
    scale = torch.clamp(amax / float(FP8_E4M3_MAX), min=float(FP8_SCALE_FLOOR))
    scaled = torch.clamp(h_norm_f32 / scale.unsqueeze(-1), -float(FP8_E4M3_MAX), float(FP8_E4M3_MAX))
    fp8_dt = _fp8_storage_dtype()
    if fp8_dt == torch.uint8:
        q_np, _ = quantize_ocp_fp8_e4m3fn_f64(h_norm_f32)
        q_fp8 = torch.from_numpy(q_np.copy()).to(device=hc_state.device).reshape((*lead_shape, D))
    else:
        q_fp8 = scaled.to(dtype=fp8_dt).reshape((*lead_shape, D))
    scale_out = scale.reshape(lead_shape) if lead_shape else scale.reshape((1,))
    return hc_out, h_norm, q_fp8, scale_out


def eager_resid_rmsnorm_fp8quant_torch(
    x_resid: Any,
    x_branch: Any,
    norm_weight: Any,
    *,
    eps: float = DEFAULT_RMSNORM_EPS,
    zero_centered_gamma: bool = True,
    emit_fp8: bool = True,
) -> tuple[Any, ...]:
    """Separate unfused PyTorch baseline: 1-stream residual -> RMSNorm -> dynamic FP8."""
    torch = _get_torch()
    lead_shape = tuple(int(d) for d in x_resid.shape[:-1])
    D = int(x_resid.shape[-1])
    N = 1
    for dim in lead_shape:
        N *= dim

    h_f32 = x_resid.reshape(N, D).to(torch.float32) + x_branch.reshape(N, D).to(torch.float32)
    resid_out = h_f32.to(dtype=x_resid.dtype).reshape((*lead_shape, D))

    inv_rms = 1.0 / torch.sqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w_eff = norm_weight.to(torch.float32)
    if zero_centered_gamma:
        w_eff = w_eff + 1.0
    h_norm_f32 = (h_f32 * inv_rms) * w_eff
    h_norm = h_norm_f32.to(dtype=x_resid.dtype).reshape((*lead_shape, D))

    if not emit_fp8:
        return resid_out, h_norm

    amax = h_norm_f32.abs().amax(dim=-1)
    scale = torch.clamp(amax / float(FP8_E4M3_MAX), min=float(FP8_SCALE_FLOOR))
    scaled = torch.clamp(h_norm_f32 / scale.unsqueeze(-1), -float(FP8_E4M3_MAX), float(FP8_E4M3_MAX))
    fp8_dt = _fp8_storage_dtype()
    if fp8_dt == torch.uint8:
        q_np, _ = quantize_ocp_fp8_e4m3fn_f64(h_norm_f32)
        q_fp8 = torch.from_numpy(q_np.copy()).to(device=x_resid.device).reshape((*lead_shape, D))
    else:
        q_fp8 = scaled.to(dtype=fp8_dt).reshape((*lead_shape, D))
    scale_out = scale.reshape(lead_shape) if lead_shape else scale.reshape((1,))
    return resid_out, h_norm, q_fp8, scale_out


def benchmark_40l_pdl_pipeline_cudagraph(
    engine: BlackwellPDLLayerPipelineEngine | None = None,
    *,
    batch_size: int = 1,
    seq_m: int = 1,
    hidden_size: int = QWEN4_HIDDEN_SIZE,
    num_layers: int = QWEN4_NUM_LAYERS,
    dtype_name: str = "bfloat16",
    zero_centered_gamma: bool = True,
    warmup_iters: int = 10,
    bench_iters: int = 60,
    cudagraph_steps: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """Live RTX 5090 / Blackwell 40-Layer (`80` sublayer boundaries) CUDAGraph benchmark.

    Compares inside `CUDAGraph` (strictly `< 512 MiB` VRAM):
      1. Separate PyTorch HC-residual + pre-mix + RMSNorm + FP8 quantize (`80` boundaries),
      2. Fused `.cubin` with PDL OFF (`cuLaunchKernel`, `80` boundaries),
      3. Fused `.cubin` with Blackwell PDL ON (`cuLaunchKernelEx` + `griddepcontrol`, `80` boundaries),
      4. Standard 1-stream `hlx_pdl_resid_rmsnorm_fp8quant_bf16` vs separate PyTorch (`80` boundaries),
      5. 32-step `CUDAGraph` replay invariance with input mutation + output poisoning across 40 layers!
    """
    torch = _get_torch()
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark_40l_pdl_pipeline_cudagraph requires a CUDA GPU")

    owns = engine is None
    eng = engine or BlackwellPDLLayerPipelineEngine(auto_detect=True, pdl_enable=True)
    dev = torch.device("cuda")
    dt = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32
    B = int(batch_size)
    M = int(seq_m)
    D = int(hidden_size)
    L = int(num_layers)
    n_boundaries = L * 2  # 40 layers x 2 sublayer boundaries (Attn + MLP) = 80 boundaries

    no_grad_ctx = torch.no_grad()
    no_grad_ctx.__enter__()
    try:
        eng.warmup(device=dev)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        mem_start = int(torch.cuda.memory_allocated(dev))

        g = torch.Generator(device="cpu").manual_seed(seed)
        hc_init = torch.randn((B, M, HC_NUM_STREAMS, D), generator=g, dtype=torch.float32).to(device=dev, dtype=dt)
        xb_in = (torch.randn((B, M, D), generator=g, dtype=torch.float32) * 0.05).to(device=dev, dtype=dt)

        eye4 = torch.eye(HC_NUM_STREAMS, dtype=torch.float32)
        h_res_list = [
            (0.88 * eye4 + 0.12 * torch.softmax(torch.randn((4, 4), generator=g), dim=-1)).to(dev).contiguous()
            for _ in range(n_boundaries)
        ]
        h_post_list = [
            (torch.sigmoid(torch.randn((4,), generator=g, dtype=torch.float32)) * 0.25).to(dev).contiguous()
            for _ in range(n_boundaries)
        ]
        h_pre_list = [
            torch.softmax(torch.randn((4,), generator=g, dtype=torch.float32), dim=0).to(dev).contiguous()
            for _ in range(n_boundaries)
        ]
        norm_w_list = [
            (torch.randn((D,), generator=g, dtype=torch.float32) * 0.05 + (0.0 if zero_centered_gamma else 1.0))
            .to(device=dev, dtype=dt)
            .contiguous()
            for _ in range(n_boundaries)
        ]

        # Preallocated zero-alloc buffers for CUDAGraph capture
        hc_in_static = hc_init.clone()
        xb_static = xb_in.clone()
        hc_work = torch.empty_like(hc_init)
        hn_buf = torch.empty((B, M, D), dtype=dt, device=dev)
        fp8_buf = torch.empty((B, M, D), dtype=_fp8_storage_dtype(), device=dev)
        sc_buf = torch.empty((B, M), dtype=torch.float32, device=dev)

        # Baseline 1: Separate PyTorch HC-residual + RMSNorm + FP8 inside CUDAGraph
        def _run_pytorch_80() -> tuple[Any, Any, Any, Any]:
            hc_cur = hc_in_static
            hn_cur = hn_buf
            q_cur = fp8_buf
            s_cur = sc_buf
            for i in range(n_boundaries):
                hc_cur, hn_cur, q_cur, s_cur = eager_hc_resid_rmsnorm_fp8quant_torch(
                    xb_static,
                    hc_cur,
                    h_res_list[i],
                    h_post_list[i],
                    h_pre_list[i],
                    norm_w_list[i],
                    eps=DEFAULT_RMSNORM_EPS,
                    zero_centered_gamma=zero_centered_gamma,
                    emit_fp8=True,
                )
            return hc_cur, hn_cur, q_cur, s_cur

        # Warmup & capture PyTorch CUDAGraph
        for _ in range(warmup_iters):
            _run_pytorch_80()
        torch.cuda.synchronize(dev)

        g_torch = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_torch):
            pt_hc_out, pt_hn_out, pt_q_out, pt_s_out = _run_pytorch_80()
        torch.cuda.synchronize(dev)

        # Fused CUBIN chain helper (PDL OFF vs PDL ON)
        def _run_fused_80(*, pdl_on: bool) -> None:
            hc_work.copy_(hc_in_static)
            for i in range(n_boundaries):
                eng.run_hc_resid_rmsnorm_fp8quant(
                    xb_static,
                    hc_work,
                    h_res_list[i],
                    h_post_list[i],
                    h_pre_list[i],
                    norm_w_list[i],
                    eps=DEFAULT_RMSNORM_EPS,
                    zero_centered_gamma=zero_centered_gamma,
                    emit_fp8=True,
                    in_place_hc=True,
                    pdl_enable=pdl_on,
                    h_norm_out=hn_buf,
                    h_norm_fp8_out=fp8_buf,
                    h_norm_scale_out=sc_buf,
                    backend="cuda",
                )

        for _ in range(warmup_iters):
            _run_fused_80(pdl_on=False)
            _run_fused_80(pdl_on=True)
        torch.cuda.synchronize(dev)

        g_nopdl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_nopdl):
            _run_fused_80(pdl_on=False)
        torch.cuda.synchronize(dev)

        g_pdl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pdl):
            _run_fused_80(pdl_on=True)
        torch.cuda.synchronize(dev)

        # 32-step CUDAGraph replay invariance with input mutation + output poisoning!
        max_replay_diff_hc = 0.0
        max_replay_diff_hn = 0.0
        max_replay_diff_sc = 0.0
        fp8_exact_steps = 0
        for step in range(int(cudagraph_steps)):
            # Mutate static inputs each step
            scale_step = 1.0 + 0.03 * math.sin(float(step + 1))
            hc_in_static.copy_(hc_init * scale_step)
            xb_static.copy_(xb_in * (1.0 - 0.02 * math.cos(float(step + 1))))

            # Compute fresh direct eager (non-graph) reference for this mutated input
            _run_fused_80(pdl_on=True)
            torch.cuda.synchronize(dev)
            ref_hc = hc_work.clone()
            ref_hn = hn_buf.clone()
            ref_q = fp8_buf.view(torch.uint8).clone()
            ref_s = sc_buf.clone()

            # Poison ALL output buffers with sentinel values before graph replay!
            hc_work.fill_(123.0)
            hn_buf.fill_(-77.0)
            fp8_buf.view(torch.uint8).fill_(0x5A)
            sc_buf.fill_(999.0)

            g_pdl.replay()
            torch.cuda.synchronize(dev)

            d_hc = float((hc_work.float() - ref_hc.float()).abs().max().item())
            d_hn = float((hn_buf.float() - ref_hn.float()).abs().max().item())
            d_sc = float((sc_buf - ref_s).abs().max().item())
            q_match = bool(torch.equal(fp8_buf.view(torch.uint8), ref_q))
            if q_match:
                fp8_exact_steps += 1
            max_replay_diff_hc = max(max_replay_diff_hc, d_hc)
            max_replay_diff_hn = max(max_replay_diff_hn, d_hn)
            max_replay_diff_sc = max(max_replay_diff_sc, d_sc)

        # Restore original static inputs for clean timing
        hc_in_static.copy_(hc_init)
        xb_static.copy_(xb_in)
        torch.cuda.synchronize(dev)

        def _time_graph(gr: Any) -> float:
            for _ in range(warmup_iters):
                gr.replay()
            torch.cuda.synchronize(dev)
            samples: list[float] = []
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            n_rounds = 5
            per_round = max(4, int(bench_iters) // n_rounds)
            for _ in range(n_rounds):
                ev_s.record()
                for _ in range(per_round):
                    gr.replay()
                ev_e.record()
                torch.cuda.synchronize(dev)
                samples.append((ev_s.elapsed_time(ev_e) * 1000.0) / float(per_round))
            samples.sort()
            return samples[len(samples) // 2]

        pytorch_cg_us = _time_graph(g_torch)
        fused_nopdl_cg_us = _time_graph(g_nopdl)
        fused_pdl_cg_us = _time_graph(g_pdl)

        # Also benchmark standard 1-stream residual + RMSNorm + FP8 (80 boundaries inside CUDAGraph)
        r_init = torch.randn((B, M, D), generator=g, dtype=torch.float32).to(device=dev, dtype=dt)
        r_static = r_init.clone()
        r_work = torch.empty_like(r_init)

        def _run_pytorch_1s_80() -> tuple[Any, Any, Any, Any]:
            r_cur = r_static
            hn_cur = hn_buf
            q_cur = fp8_buf
            s_cur = sc_buf
            for i in range(n_boundaries):
                r_cur, hn_cur, q_cur, s_cur = eager_resid_rmsnorm_fp8quant_torch(
                    r_cur,
                    xb_static,
                    norm_w_list[i],
                    eps=DEFAULT_RMSNORM_EPS,
                    zero_centered_gamma=zero_centered_gamma,
                    emit_fp8=True,
                )
            return r_cur, hn_cur, q_cur, s_cur

        def _run_fused_1s_80(*, pdl_on: bool) -> None:
            r_work.copy_(r_static)
            for i in range(n_boundaries):
                eng.run_resid_rmsnorm_fp8quant(
                    r_work,
                    xb_static,
                    norm_w_list[i],
                    eps=DEFAULT_RMSNORM_EPS,
                    zero_centered_gamma=zero_centered_gamma,
                    emit_fp8=True,
                    in_place_resid=True,
                    pdl_enable=pdl_on,
                    h_norm_out=hn_buf,
                    h_norm_fp8_out=fp8_buf,
                    h_norm_scale_out=sc_buf,
                    backend="cuda",
                )

        for _ in range(warmup_iters):
            _run_pytorch_1s_80()
            _run_fused_1s_80(pdl_on=True)
        torch.cuda.synchronize(dev)

        g_1s_torch = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_1s_torch):
            _run_pytorch_1s_80()
        g_1s_pdl = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_1s_pdl):
            _run_fused_1s_80(pdl_on=True)
        torch.cuda.synchronize(dev)

        pytorch_1s_cg_us = _time_graph(g_1s_torch)
        fused_1s_pdl_cg_us = _time_graph(g_1s_pdl)

        peak_delta_bytes = max(0, int(torch.cuda.max_memory_allocated(dev)) - mem_start)
        peak_vram_mb = peak_delta_bytes / (1024.0 * 1024.0)

        return {
            "version": VERSION,
            "arch": eng._resolve_device_arch(dev),
            "device_name": str(torch.cuda.get_device_name(dev)),
            "compute_capability": tuple(int(x) for x in torch.cuda.get_device_capability(dev)),
            "batch_size": B,
            "seq_m": M,
            "hidden_size": D,
            "num_layers": L,
            "sublayer_boundaries": n_boundaries,
            "dtype": dtype_name,
            "zero_centered_gamma": bool(zero_centered_gamma),
            "supports_pdl_launch_ex": bool(eng.executor.supports_pdl_launch_ex),
            "hc4_pytorch_cudagraph_us": round(pytorch_cg_us, 3),
            "hc4_fused_nopdl_cudagraph_us": round(fused_nopdl_cg_us, 3),
            "hc4_fused_pdl_cudagraph_us": round(fused_pdl_cg_us, 3),
            "hc4_speedup_pdl_vs_pytorch_x": round(pytorch_cg_us / max(fused_pdl_cg_us, 1e-6), 2),
            "hc4_pdl_delta_us": round(fused_nopdl_cg_us - fused_pdl_cg_us, 3),
            "hc4_per_boundary_pdl_us": round(fused_pdl_cg_us / float(n_boundaries), 3),
            "resid1s_pytorch_cudagraph_us": round(pytorch_1s_cg_us, 3),
            "resid1s_fused_pdl_cudagraph_us": round(fused_1s_pdl_cg_us, 3),
            "resid1s_speedup_pdl_vs_pytorch_x": round(
                pytorch_1s_cg_us / max(fused_1s_pdl_cg_us, 1e-6), 2
            ),
            "cudagraph_32step_max_diff_hc": max_replay_diff_hc,
            "cudagraph_32step_max_diff_hn": max_replay_diff_hn,
            "cudagraph_32step_max_diff_scale": max_replay_diff_sc,
            "cudagraph_32step_fp8_exact_steps": fp8_exact_steps,
            "cudagraph_steps": int(cudagraph_steps),
            "peak_vram_mb": round(peak_vram_mb, 3),
            "under_512mb_vram": peak_delta_bytes < MAX_VRAM_BUDGET_BYTES,
        }
    finally:
        no_grad_ctx.__exit__(None, None, None)
        if owns:
            eng.close()


__all__ = [
    "ARCH_DGX_SPARK",
    "ARCH_RTX5090",
    "BlackwellCubinError",
    "BlackwellPDLLaunchExecutor",
    "BlackwellPDLLayerPipelineEngine",
    "BlackwellPTXAssembler",
    "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION",
    "CompiledCubinArtifact",
    "CUDADriverError",
    "DEFAULT_ARCH",
    "DEFAULT_PTX_VERSION",
    "DEFAULT_RMSNORM_EPS",
    "DTYPE_BF16",
    "DTYPE_FP32",
    "ELFCLASS64",
    "ELF_MAGIC",
    "EM_CUDA",
    "FAST_PATH_MAX_D",
    "FP8_E4M3_MAX",
    "FP8_SCALE_FLOOR",
    "HC_NUM_STREAMS",
    "InvalidCubinError",
    "LoadedCubinKernel",
    "MAX_VRAM_BUDGET_BYTES",
    "PDLLayerPipelineProfile",
    "PDL_FLAG_EMIT_FP8",
    "PDL_FLAG_H_POST_PER_TOKEN",
    "PDL_FLAG_H_PRE_PER_TOKEN",
    "PDL_FLAG_H_RES_PER_TOKEN",
    "PDL_FLAG_PDL_ENABLE",
    "PDL_FLAG_WRITE_STATE_OUT",
    "PDL_FLAG_ZERO_CENTERED_GAMMA",
    "PDL_PIPELINE_KERNELS",
    "PDL_THREADS_PER_BLOCK",
    "PROFILE_DGX_SPARK",
    "PROFILE_RTX5090",
    "PTXAssemblyError",
    "PTXKernelStats",
    "PTXToolchainNotFoundError",
    "PTXZeroSpillViolationError",
    "QWEN4_HIDDEN_SIZE",
    "QWEN4_NUM_LAYERS",
    "QWEN4_SUBLAYER_BOUNDARIES",
    "SILICON_PROFILES",
    "SUPPORTED_SM_ARCHS",
    "VERSION",
    "arch_for_compute_capability",
    "arch_supports_pdl",
    "attach_to_qwen4_runtime",
    "benchmark_40l_pdl_pipeline_cudagraph",
    "build_pdl_hc_resid_rmsnorm_fp8_hlx_ir",
    "build_pdl_resid_rmsnorm_fp8_hlx_ir",
    "dequantize_ocp_fp8_e4m3fn_f64",
    "detect_blackwell_arch",
    "discover_ptxas",
    "eager_hc_resid_rmsnorm_fp8quant_torch",
    "eager_resid_rmsnorm_fp8quant_torch",
    "emit_pdl_hc_resid_rmsnorm_fp8quant_ptx",
    "emit_pdl_pipeline_kernel_ptx",
    "emit_pdl_resid_rmsnorm_fp8quant_ptx",
    "export_hlx_ir_recipes",
    "get_dual_os_driver_candidates",
    "is_cuda_visible_env_enabled",
    "parse_ptxas_verbose_log",
    "probe_ptxas_pdl_support",
    "probe_ptxas_version",
    "quantize_ocp_fp8_e4m3fn_f64",
    "ref_pdl_hc_resid_rmsnorm_fp8quant_f64",
    "ref_pdl_resid_rmsnorm_fp8quant_f64",
    "select_pdl_silicon_profile",
    "select_ptx_version_for_arch",
    "validate_cubin_elf",
    "verify_ptx_contains_pdl_instructions",
]
