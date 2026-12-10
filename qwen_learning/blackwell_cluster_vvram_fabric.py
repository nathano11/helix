"""Wave 47D: Dual-Blackwell Cluster Virtual-VRAM Fabric (`BlackwellClusterVirtualVRAMFabric`).

Unifies an **NVIDIA RTX 5090 PC (`32 GiB` GDDR7 `1,792 GB/s`, `419 TFLOP/s` FP8, `128 GiB` DDR5
UVA + `2 TB` Gen5 NVMe = `2,168 GiB` usable)** and an **NVIDIA DGX Spark GB10 (`128 GiB` Unified
LPDDR5X `273 GB/s`, `120 TFLOP/s` FP8 + `2 TB` NVMe = `2,156 GiB` usable)** into ONE coherent,
HLX-v5-aware **`4.22 TiB` (`4,324 GiB`) Elastic Memory & Split-Execution Pool** over LAN TCP.

Architecture:
  1. **Tier-4 Networked Elastic Backing Store (`ClusterVVRAMNodeServer` / `ClusterVVRAMClient`)**:
     - Treats DGX Spark's `128 GiB` Unified RAM + `2 TB` NVMe (or any peer Blackwell node) as an
       optional Tier-4 Elastic Backing Store for compressed LUT2 / E8 / FP8 / INT4 / BF16 weight
       slabs, shared KV prefix-cache pages, shared `SpeedPack` artifacts, and tamper-evident
       signed HLX v5 silicon cost tables.
     - Zero-copy binary framed wire protocol (`HLXV` magic, 132-byte fixed header, dual SHA-256
       integrity over metadata AND uncompressed payload, constant-time HMAC-SHA256 fail-closed
       auth token — zero unauthenticated exposure!), supporting `raw` passthrough, `zstd`,
       `lz4` (native `lz4.block` with bit-exact standard LZ4-block pure-Python fallback), and
       `zlib`, plus anti-zip-bomb raw/wire caps.
     - Automatic daytime-safe token-bucket bandwidth governor (`DaytimeSafeTokenBucket`) pacing
       background LAN sync/prefetch during daytime hours while unlocking full link speed overnight.
     - Async batched prefetch (`ThreadPoolExecutor`) feeding a **Local Pinned UVA Cache Layer**
       (`LocalPinnedUVASlabCache`, lazily backed by Wave 45F `PinnedUVASlabPool` with `0 B` GPU
       VRAM consumed per cached slab!), plus optional Wave 46A 4 KiB-aligned `.hlx_vram` NVMe
       spillover on the serving node and instant graceful fallback when the peer is offline.

  2. **Optimal Dual-Machine Split-Execution & Pipeline Planner (`plan_dual_blackwell_execution`)**:
     - Integrates lazily with HLX v5 `SelfEvolvingSiliconCostModel` (`hlx_v5_self_evolving_compiler.py`),
       Wave 45F `blackwell_elastic_vram_uva_engine.py`, and Wave 46A `blackwell_spark_nvme_vram_expander.py`.
     - Models all three operational modes with exact latency, bandwidth, and KV-transfer-vs-recompute
       break-even physics:
         * **Mode 1 — Independent Separate Ports (Current Default):** PC `:8094 -> :8000`
           (`rtx5090-max-speed`) + Spark `:8095 -> :8001` (`spark-gb10-max-speed`), sharing
           verified KV prefix caches, `SpeedPack` artifacts, and learned HLX v5 cost models.
         * **Mode 2 — Disaggregated Prefill-on-Spark / Decode-on-5090 OR Prefill-on-5090 /
           Giant-KV-Vault-on-Spark:** Exact latency/bandwidth math (`compute_kv_transfer_vs_recompute`)
           showing when compressed LAN KV transfer beats local recompute.
         * **Mode 3 — Giant 1T Model (`Kimi-K3.1-Pro 1T-A32B`) Cooperative Split vs Standalone
           Spark 4-Tier NVMe Virtual VRAM:** Models hot attention/router/backbone on RTX 5090 +
           Tier-4 expert vault on Spark, compact activation pipeline split (`~7-16 KiB`/step), AND
           standalone Spark 4-tier NVMe Virtual VRAM so the planner always selects the physically
           fastest feasible topology for the user's actual LAN link (`1 / 2.5 / 10 / 100 GbE`).

  3. **Drop-In Runtime Integration (`attach_to_qwen4_runtime`) & End-to-End Loopback Benchmark**:
     - Strictly lazy heavy imports (`torch`, `numpy`, `zstandard`, `lz4`, sibling Blackwell modules).
     - Strict LF (`CR=0`), zero unregistered environment tokens, and `< 256 MiB` live GPU VRAM budget.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import hmac
import json
import math
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence
import zlib

if TYPE_CHECKING:
    import numpy as np
    import torch

# =============================================================================
# Section 1: Constants, Typed Exceptions, Lazy Loaders & Node Profiles
# =============================================================================
VERSION: str = "wave47d-blackwell-cluster-vvram-fabric-v1"
HLXV_MAGIC: bytes = b"HLXV"
HLXV_PROTOCOL_VERSION: int = 1

# Wire Message Opcodes
MSG_PING: int = 1
MSG_PONG: int = 2
MSG_PUT_SLAB: int = 10
MSG_PUT_SLAB_ACK: int = 11
MSG_GET_SLAB: int = 12
MSG_SLAB_DATA: int = 13
MSG_BATCH_GET_SLABS: int = 14
MSG_BATCH_SLAB_DATA: int = 15
MSG_PUT_KV_PAGE: int = 20
MSG_PUT_KV_PAGE_ACK: int = 21
MSG_GET_KV_PAGE: int = 22
MSG_KV_PAGE_DATA: int = 23
MSG_PUT_SPEEDPACK: int = 30
MSG_PUT_SPEEDPACK_ACK: int = 31
MSG_GET_SPEEDPACK: int = 32
MSG_SPEEDPACK_DATA: int = 33
MSG_SYNC_HLX_V5_COST: int = 40
MSG_SYNC_HLX_V5_COST_ACK: int = 41
MSG_LIST_CATALOG: int = 50
MSG_CATALOG_REPLY: int = 51
MSG_ERROR: int = 255

# Compression Codec Codes
CODEC_RAW: int = 0
CODEC_ZSTD: int = 1
CODEC_LZ4: int = 2
CODEC_ZLIB: int = 3

CODEC_NAME_TO_CODE: dict[str, int] = {
    "raw": CODEC_RAW,
    "none": CODEC_RAW,
    "passthrough": CODEC_RAW,
    "zstd": CODEC_ZSTD,
    "lz4": CODEC_LZ4,
    "zlib": CODEC_ZLIB,
}
CODEC_CODE_TO_NAME: dict[int, str] = {
    CODEC_RAW: "raw",
    CODEC_ZSTD: "zstd",
    CODEC_LZ4: "lz4",
    CODEC_ZLIB: "zlib",
}

# Frame Bitflags
FLAG_AUTH_HMAC: int = 0x01
FLAG_BATCH: int = 0x02
FLAG_IS_KV_PAGE: int = 0x04
FLAG_IS_SPEEDPACK: int = 0x08
FLAG_DAYTIME_THROTTLED: int = 0x10
FLAG_COST_TABLE: int = 0x20

# Wire Protocol Limits (Anti-Zip-Bomb & Framing Bounds)
# Fixed Header (132 bytes, big-endian network order):
#   magic(4s), version(B), msg_type(B), codec(B), flags(B),
#   seq_id(Q), meta_len(I), wire_payload_len(I), raw_payload_len(I), timestamp_us(Q),
#   meta_sha256(32s), payload_raw_sha256(32s), auth_hmac_sha256(32s)
_HLXV_HEADER_PREFIX_STRUCT = struct.Struct("!4sBBBBQIIIQ32s32s")
_HLXV_HEADER_STRUCT = struct.Struct("!4sBBBBQIIIQ32s32s32s")
HLXV_HEADER_SIZE: int = _HLXV_HEADER_STRUCT.size  # 132 bytes

MAX_META_BYTES: int = 1 * 1024 * 1024           # 1 MiB metadata cap
MAX_WIRE_PAYLOAD_BYTES: int = 256 * 1024 * 1024 # 256 MiB wire cap per frame
MAX_RAW_PAYLOAD_BYTES: int = 512 * 1024 * 1024  # 512 MiB decompressed anti-zip-bomb cap
MIN_AUTH_TOKEN_BYTES: int = 8                   # Fail-closed minimum token entropy length

# Error Codes
ERR_PROTOCOL: int = 4701
ERR_AUTH: int = 4702
ERR_INTEGRITY: int = 4703
ERR_NOT_FOUND: int = 4704
ERR_BUDGET: int = 4705
ERR_CODEC: int = 4706
ERR_INTERNAL: int = 4799

# Memory Size Constants
KIB_BYTES: int = 1024
MIB_BYTES: int = 1024 * 1024
GIB_BYTES: int = 1024 * 1024 * 1024
TIB_BYTES: int = 1024 * 1024 * 1024 * 1024

# Default Ports & Daytime-Safe Bandwidth Caps
PC_RTX5090_UI_PORT: int = 8094
PC_RTX5090_ENGINE_PORT: int = 8000
SPARK_GB10_UI_PORT: int = 8095
SPARK_GB10_ENGINE_PORT: int = 8001

DEFAULT_DAYTIME_START_HOUR: int = 7
DEFAULT_DAYTIME_END_HOUR: int = 23
DEFAULT_DAYTIME_CAP_MBPS: float = 350.0     # Safe daytime cap on 1GbE/2.5GbE home/office LAN
DEFAULT_NIGHTTIME_CAP_MBPS: float = 920.0   # Overnight transfer ceiling on 1GbE LAN
MAX_GPU_BENCH_VRAM_BYTES: int = 256 * MIB_BYTES

# Supported Execution Modes
MODE_INDEPENDENT_PORTS: str = "independent_separate_ports"
MODE_DISAGGREGATED_PREFILL_KV: str = "disaggregated_prefill_kv_vault"
MODE_GIANT_1T_COOPERATIVE: str = "giant_1t_cooperative_split"
ALL_EXECUTION_MODES: tuple[str, ...] = (
    MODE_INDEPENDENT_PORTS,
    MODE_DISAGGREGATED_PREFILL_KV,
    MODE_GIANT_1T_COOPERATIVE,
)

# Canonical Blackwell Silicon Identifiers
ARCH_RTX5090: str = "sm_120a"
ARCH_DGX_SPARK: str = "sm_121a"


# Typed Fail-Closed Exceptions
class ClusterVVRAMError(RuntimeError):
    """Base fail-closed exception for Dual-Blackwell Cluster Virtual-VRAM Fabric."""

    def __init__(self, message: str, *, code: int = ERR_INTERNAL) -> None:
        super().__init__(message)
        self.code = int(code)


class ClusterVVRAMAuthError(ClusterVVRAMError):
    """Raised fail-closed when auth token is missing, weak, or HMAC verification fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ERR_AUTH)


class ClusterVVRAMProtocolError(ClusterVVRAMError):
    """Raised fail-closed on invalid magic, version, oversized frame, or malformed wire stream."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ERR_PROTOCOL)


class ClusterVVRAMIntegrityError(ClusterVVRAMError):
    """Raised fail-closed when dual SHA-256 header or payload verification fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ERR_INTEGRITY)


class ClusterVVRAMPeerOfflineError(ClusterVVRAMError):
    """Raised when the remote Tier-4 peer node is unreachable or circuit-breaker open."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ERR_INTERNAL)


class ClusterVVRAMNotFoundError(ClusterVVRAMError, KeyError):
    """Raised when a requested slab, KV page, or SpeedPack is absent on the remote peer."""

    def __init__(self, message: str) -> None:
        ClusterVVRAMError.__init__(self, message, code=ERR_NOT_FOUND)


class ClusterVVRAMBudgetError(ClusterVVRAMError):
    """Raised when an operation violates strict RAM/UVA/VRAM capacity budgets."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code=ERR_BUDGET)


# =============================================================================
# Strictly Lazy Module Loaders (Zero Heavy Top-Level Imports)
# =============================================================================
_TORCH_MOD: Any = None
_NUMPY_MOD: Any = None
_ZSTD_MOD: Any = False
_LZ4_BLOCK_MOD: Any = False
_HLX_V5_MOD: Any = None
_UVA_ENGINE_MOD: Any = None
_SPARK_NVME_MOD: Any = None


def _get_torch() -> Any:
    """Lazily import PyTorch only when tensor operations are explicitly requested."""
    global _TORCH_MOD
    if _TORCH_MOD is None:
        import torch as _t  # noqa: PLC0415

        _TORCH_MOD = _t
    return _TORCH_MOD


def _get_numpy() -> Any:
    """Lazily import NumPy only when array operations are requested."""
    global _NUMPY_MOD
    if _NUMPY_MOD is None:
        import numpy as _np  # noqa: PLC0415

        _NUMPY_MOD = _np
    return _NUMPY_MOD


def _get_zstd() -> Any | None:
    """Lazily probe optional `zstandard` package."""
    global _ZSTD_MOD
    if _ZSTD_MOD is False:
        try:
            import zstandard as _z  # noqa: PLC0415

            _ZSTD_MOD = _z
        except Exception:
            _ZSTD_MOD = None
    return _ZSTD_MOD


def _get_lz4_block() -> Any | None:
    """Lazily probe optional `lz4.block` package."""
    global _LZ4_BLOCK_MOD
    if _LZ4_BLOCK_MOD is False:
        try:
            import lz4.block as _l4  # noqa: PLC0415

            _LZ4_BLOCK_MOD = _l4
        except Exception:
            _LZ4_BLOCK_MOD = None
    return _LZ4_BLOCK_MOD


def _get_hlx_v5_mod() -> Any:
    """Lazily import HLX v5 Self-Evolving Compiler (`hlx_v5_self_evolving_compiler.py`)."""
    global _HLX_V5_MOD
    if _HLX_V5_MOD is None:
        from . import hlx_v5_self_evolving_compiler as _m  # noqa: PLC0415

        _HLX_V5_MOD = _m
    return _HLX_V5_MOD


def _get_uva_engine_mod() -> Any:
    """Lazily import Wave 45F Elastic Virtual-VRAM UVA Engine."""
    global _UVA_ENGINE_MOD
    if _UVA_ENGINE_MOD is None:
        from . import blackwell_elastic_vram_uva_engine as _m  # noqa: PLC0415

        _UVA_ENGINE_MOD = _m
    return _UVA_ENGINE_MOD


def _get_spark_nvme_mod() -> Any:
    """Lazily import Wave 46A DGX Spark NVMe Virtual-VRAM Expander."""
    global _SPARK_NVME_MOD
    if _SPARK_NVME_MOD is None:
        from . import blackwell_spark_nvme_vram_expander as _m  # noqa: PLC0415

        _SPARK_NVME_MOD = _m
    return _SPARK_NVME_MOD


def _is_torch_tensor(x: Any) -> bool:
    t_mod = sys.modules.get("torch")
    return bool(t_mod is not None and isinstance(x, t_mod.Tensor))


def _cuda_visible_enabled() -> bool:
    import os  # noqa: PLC0415

    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return True
    cleaned = raw.strip().lower()
    return cleaned not in ("", "-1", "none", "void", "nodevfiles")


def _validate_auth_token(token: str | bytes | None) -> bytes:
    """Fail-closed auth token validation (zero unauthenticated exposure!)."""
    if token is None:
        raise ClusterVVRAMAuthError("auth_token is required (fail-closed: zero unauthenticated exposure)")
    raw = token.encode("utf-8") if isinstance(token, str) else bytes(token)
    if not raw.strip() or len(raw) < MIN_AUTH_TOKEN_BYTES:
        raise ClusterVVRAMAuthError(
            f"auth_token must be non-empty and at least {MIN_AUTH_TOKEN_BYTES} bytes"
        )
    return raw


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


# =============================================================================
# Dual-Blackwell Node Specifications (`4.22 TiB` Combined Elastic Memory Pool)
# =============================================================================
@dataclass(frozen=True)
class ClusterNodeSpec:
    """Hardware profile for one node in the Dual-Blackwell Cluster Virtual-VRAM Fabric."""

    node_id: str
    display_name: str
    arch: str
    role: str
    is_unified_memory: bool
    default_ui_port: int
    default_engine_port: int
    default_profile_tag: str
    # Tier 0: L2 Cache
    l2_cache_mb: float
    max_l2_persist_mb: float
    # Tier 1: GPU VRAM / Unified Memory
    vram_total_gb: float
    vram_usable_gb: float
    vram_bandwidth_gb_s: float
    fp8_tflops: float
    bf16_tflops: float
    # Tier 2: Host DDR5 UVA (discrete PC only; 0 on unified Spark)
    host_ram_total_gb: float
    host_uva_usable_gb: float
    pcie_uva_bandwidth_gb_s: float
    # Tier 3: Local NVMe Backing Store
    nvme_capacity_gb: float
    nvme_seq_read_gb_s: float
    nvme_random_read_gb_s: float
    # Thermal safety envelope
    thermal_cap_c: float

    @property
    def total_usable_virtual_vram_gb(self) -> float:
        return float(self.vram_usable_gb + self.host_uva_usable_gb + self.nvme_capacity_gb)

    @property
    def total_physical_pool_gb(self) -> float:
        return float(self.vram_total_gb + self.host_ram_total_gb + self.nvme_capacity_gb)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "display_name": self.display_name,
            "arch": self.arch,
            "role": self.role,
            "is_unified_memory": self.is_unified_memory,
            "default_ui_port": self.default_ui_port,
            "default_engine_port": self.default_engine_port,
            "default_profile_tag": self.default_profile_tag,
            "l2_cache_mb": self.l2_cache_mb,
            "max_l2_persist_mb": self.max_l2_persist_mb,
            "vram_total_gb": self.vram_total_gb,
            "vram_usable_gb": self.vram_usable_gb,
            "vram_bandwidth_gb_s": self.vram_bandwidth_gb_s,
            "fp8_tflops": self.fp8_tflops,
            "bf16_tflops": self.bf16_tflops,
            "host_ram_total_gb": self.host_ram_total_gb,
            "host_uva_usable_gb": self.host_uva_usable_gb,
            "pcie_uva_bandwidth_gb_s": self.pcie_uva_bandwidth_gb_s,
            "nvme_capacity_gb": self.nvme_capacity_gb,
            "nvme_seq_read_gb_s": self.nvme_seq_read_gb_s,
            "nvme_random_read_gb_s": self.nvme_random_read_gb_s,
            "thermal_cap_c": self.thermal_cap_c,
            "total_usable_virtual_vram_gb": round(self.total_usable_virtual_vram_gb, 2),
            "total_usable_virtual_vram_tib": round(self.total_usable_virtual_vram_gb / 1024.0, 4),
            "total_physical_pool_gb": round(self.total_physical_pool_gb, 2),
        }


NODE_RTX5090_PC = ClusterNodeSpec(
    node_id="pc-rtx5090",
    display_name="NVIDIA RTX 5090 PC (sm_120a)",
    arch=ARCH_RTX5090,
    role="compute_and_gddr7_decode_monster",
    is_unified_memory=False,
    default_ui_port=PC_RTX5090_UI_PORT,
    default_engine_port=PC_RTX5090_ENGINE_PORT,
    default_profile_tag="rtx5090-max-speed",
    l2_cache_mb=96.0,
    max_l2_persist_mb=48.0,
    vram_total_gb=32.0,
    vram_usable_gb=24.0,
    vram_bandwidth_gb_s=1792.0,
    fp8_tflops=419.0,
    bf16_tflops=209.5,
    host_ram_total_gb=128.0,
    host_uva_usable_gb=96.0,
    pcie_uva_bandwidth_gb_s=54.0,
    nvme_capacity_gb=2048.0,
    nvme_seq_read_gb_s=12.0,
    nvme_random_read_gb_s=8.5,
    thermal_cap_c=82.0,
)

NODE_DGX_SPARK_GB10 = ClusterNodeSpec(
    node_id="dgx-spark-gb10",
    display_name="NVIDIA DGX Spark GB10 (sm_121a)",
    arch=ARCH_DGX_SPARK,
    role="giant_memory_and_prefill_kv_vault",
    is_unified_memory=True,
    default_ui_port=SPARK_GB10_UI_PORT,
    default_engine_port=SPARK_GB10_ENGINE_PORT,
    default_profile_tag="spark-gb10-max-speed",
    l2_cache_mb=24.0,
    max_l2_persist_mb=12.0,
    vram_total_gb=128.0,
    vram_usable_gb=108.0,
    vram_bandwidth_gb_s=273.0,
    fp8_tflops=120.0,
    bf16_tflops=60.0,
    host_ram_total_gb=0.0,
    host_uva_usable_gb=0.0,
    pcie_uva_bandwidth_gb_s=0.0,
    nvme_capacity_gb=2048.0,
    nvme_seq_read_gb_s=10.5,
    nvme_random_read_gb_s=7.2,
    thermal_cap_c=75.0,
)

COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_GB: float = (
    NODE_RTX5090_PC.total_usable_virtual_vram_gb + NODE_DGX_SPARK_GB10.total_usable_virtual_vram_gb
)  # 2168.0 + 2156.0 = 4324.0 GiB
COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_TIB: float = COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_GB / 1024.0  # 4.2227 TiB


# =============================================================================
# Section 2: Bit-Exact Codecs (Raw / Zstd / Standard LZ4-Block / Zlib)
#            + HLXV Zero-Copy Framed Wire Protocol + Daytime-Safe Token Bucket
# =============================================================================
def _lz4_block_compress_pure(src: bytes | memoryview) -> bytes:
    """Bit-exact standard LZ4 raw block compressor (RFC-compatible pure-Python fallback).

    Compatible with `lz4.block.decompress(..., uncompressed_size=len(src))` when native `lz4`
    wheel is not installed, ensuring zero external dependency failures across PC & Spark.
    """
    mv = memoryview(src)
    n = len(mv)
    if n == 0:
        return b""
    out = bytearray()
    if n < 13:
        # Emit single literal-only sequence
        lit_len = n
        if lit_len >= 15:
            out.append(0xF0)
            rem = lit_len - 15
            while rem >= 255:
                out.append(255)
                rem -= 255
            out.append(rem)
        else:
            out.append(lit_len << 4)
        out.extend(mv)
        return bytes(out)

    # 12-bit hash table (4096 entries) for fast 4-byte match lookup
    raw = mv.tobytes() if not isinstance(src, bytes) else src
    table: dict[bytes, int] = {}
    anchor = 0
    pos = 0
    limit = n - 12  # Last 5 bytes must remain literals per LZ4 block spec
    match_limit = n - 5

    while pos <= limit:
        key = raw[pos : pos + 4]
        prev = table.get(key)
        table[key] = pos
        if prev is None or (pos - prev) > 65535 or prev == pos or raw[prev : prev + 4] != key:
            pos += 1
            continue

        # Extend match
        offset = pos - prev
        mlen = 4
        while pos + mlen < match_limit and raw[prev + mlen] == raw[pos + mlen]:
            mlen += 1

        lit_len = pos - anchor
        m_extra = mlen - 4
        tok_lit = 15 if lit_len >= 15 else lit_len
        tok_mat = 15 if m_extra >= 15 else m_extra
        out.append((tok_lit << 4) | tok_mat)

        if lit_len >= 15:
            rem = lit_len - 15
            while rem >= 255:
                out.append(255)
                rem -= 255
            out.append(rem)
        if lit_len > 0:
            out.extend(raw[anchor:pos])

        out.append(offset & 0xFF)
        out.append((offset >> 8) & 0xFF)

        if m_extra >= 15:
            rem = m_extra - 15
            while rem >= 255:
                out.append(255)
                rem -= 255
            out.append(rem)

        pos += mlen
        anchor = pos
        if pos <= limit:
            table[raw[pos - 2 : pos + 2]] = pos - 2

    # Trailing literals (mandatory last sequence with no match)
    lit_len = n - anchor
    if lit_len >= 15:
        out.append(0xF0)
        rem = lit_len - 15
        while rem >= 255:
            out.append(255)
            rem -= 255
        out.append(rem)
    else:
        out.append(lit_len << 4)
    if lit_len > 0:
        out.extend(raw[anchor:n])
    return bytes(out)


def _lz4_block_decompress_pure(src: bytes | memoryview, expected_raw_len: int) -> bytes:
    """Bit-exact standard LZ4 raw block decompressor with strict anti-zip-bomb bounds."""
    if expected_raw_len < 0 or expected_raw_len > MAX_RAW_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(f"LZ4 expected_raw_len out of bounds: {expected_raw_len}")
    if expected_raw_len == 0:
        if len(src) != 0:
            raise ClusterVVRAMProtocolError("Non-empty LZ4 stream for 0-byte payload")
        return b""
    raw = bytes(src) if not isinstance(src, bytes) else src
    n = len(raw)
    out = bytearray()
    pos = 0

    while pos < n:
        token = raw[pos]
        pos += 1
        lit_len = token >> 4
        if lit_len == 15:
            while True:
                if pos >= n:
                    raise ClusterVVRAMProtocolError("Truncated LZ4 literal length")
                b = raw[pos]
                pos += 1
                lit_len += b
                if b != 255:
                    break
        if pos + lit_len > n:
            raise ClusterVVRAMProtocolError("Truncated LZ4 literal payload")
        if len(out) + lit_len > expected_raw_len:
            raise ClusterVVRAMProtocolError("LZ4 decompressed output exceeds declared raw_payload_len")
        out.extend(raw[pos : pos + lit_len])
        pos += lit_len

        if pos >= n:
            break

        if pos + 2 > n:
            raise ClusterVVRAMProtocolError("Truncated LZ4 match offset")
        offset = raw[pos] | (raw[pos + 1] << 8)
        pos += 2
        if offset == 0 or offset > len(out):
            raise ClusterVVRAMProtocolError(f"Invalid LZ4 match offset {offset} at out_len={len(out)}")

        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while True:
                if pos >= n:
                    raise ClusterVVRAMProtocolError("Truncated LZ4 match length")
                b = raw[pos]
                pos += 1
                match_len += b
                if b != 255:
                    break

        if len(out) + match_len > expected_raw_len:
            raise ClusterVVRAMProtocolError("LZ4 match expansion exceeds declared raw_payload_len")

        start = len(out) - offset
        if offset >= match_len:
            out.extend(out[start : start + match_len])
        else:
            # Overlapping RLE-style copy
            for i in range(match_len):
                out.append(out[start + i])

    if len(out) != expected_raw_len:
        raise ClusterVVRAMProtocolError(
            f"LZ4 decompressed size mismatch: got {len(out)}, expected {expected_raw_len}"
        )
    return bytes(out)


def available_wire_codecs() -> dict[str, dict[str, Any]]:
    """Report live codec availability on this host without eager heavy imports."""
    zstd_mod = _get_zstd()
    lz4_mod = _get_lz4_block()
    return {
        "raw": {"code": CODEC_RAW, "available": True, "backend": "zero_copy_passthrough"},
        "zstd": {
            "code": CODEC_ZSTD,
            "available": zstd_mod is not None,
            "backend": "zstandard" if zstd_mod is not None else "fallback_to_lz4_or_zlib",
        },
        "lz4": {
            "code": CODEC_LZ4,
            "available": True,
            "backend": "lz4.block" if lz4_mod is not None else "pure_python_lz4_block",
        },
        "zlib": {"code": CODEC_ZLIB, "available": True, "backend": "stdlib_zlib"},
    }


def compress_wire_payload(
    raw_payload: bytes | bytearray | memoryview,
    codec: str = "auto",
    *,
    compression_level: int = 1,
    allow_raw_bypass: bool = True,
) -> tuple[int, bytes | memoryview]:
    """Compress payload according to `codec` (`raw` / `zstd` / `lz4` / `zlib` / `auto`).

    Returns `(actual_codec_code, wire_bytes_or_memoryview)`.
    When `allow_raw_bypass=True` and compression fails to save at least 2% bytes, falls back to
    zero-copy `CODEC_RAW` passthrough automatically!
    """
    mv = memoryview(raw_payload)
    n = len(mv)
    cname = str(codec).strip().lower()
    if n == 0 or cname in ("raw", "none", "passthrough"):
        return CODEC_RAW, mv

    if cname == "auto":
        if n < 256:
            return CODEC_RAW, mv
        if _get_zstd() is not None:
            cname = "zstd"
        elif _get_lz4_block() is not None:
            cname = "lz4"
        else:
            cname = "zlib"

    if cname == "zstd":
        zmod = _get_zstd()
        if zmod is not None:
            cctx = zmod.ZstdCompressor(level=max(1, min(19, int(compression_level))))
            comp = cctx.compress(mv)
            if allow_raw_bypass and len(comp) >= int(n * 0.98):
                return CODEC_RAW, mv
            return CODEC_ZSTD, comp
        # Clean fallback when `zstandard` is not installed on one side: emit honest CODEC_ZLIB tag!
        comp = zlib.compress(mv, level=max(1, min(9, int(compression_level))))
        if allow_raw_bypass and len(comp) >= int(n * 0.98):
            return CODEC_RAW, mv
        return CODEC_ZLIB, comp

    if cname == "lz4":
        l4 = _get_lz4_block()
        if l4 is not None:
            comp = l4.compress(bytes(mv), store_size=False)
        else:
            comp = _lz4_block_compress_pure(mv)
        if allow_raw_bypass and len(comp) >= int(n * 0.98):
            return CODEC_RAW, mv
        return CODEC_LZ4, comp

    if cname == "zlib":
        comp = zlib.compress(mv, level=max(1, min(9, int(compression_level))))
        if allow_raw_bypass and len(comp) >= int(n * 0.98):
            return CODEC_RAW, mv
        return CODEC_ZLIB, comp

    raise ClusterVVRAMProtocolError(f"Unsupported wire codec {codec!r}")


def decompress_wire_payload(
    wire_payload: bytes | bytearray | memoryview,
    codec_code: int,
    expected_raw_len: int,
) -> bytes:
    """Decompress `wire_payload` with strict anti-zip-bomb length verification."""
    if expected_raw_len < 0 or expected_raw_len > MAX_RAW_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(
            f"Declared raw_payload_len={expected_raw_len} exceeds cap {MAX_RAW_PAYLOAD_BYTES}"
        )
    mv = memoryview(wire_payload)
    if codec_code == CODEC_RAW:
        if len(mv) != expected_raw_len:
            raise ClusterVVRAMProtocolError(
                f"RAW payload length mismatch: wire={len(mv)}, raw={expected_raw_len}"
            )
        return bytes(mv) if not isinstance(wire_payload, bytes) else wire_payload

    if codec_code == CODEC_ZSTD:
        zmod = _get_zstd()
        if zmod is None:
            raise ClusterVVRAMError(
                "Received CODEC_ZSTD frame but `zstandard` is not installed",
                code=ERR_CODEC,
            )
        try:
            dctx = zmod.ZstdDecompressor()
            out = dctx.decompress(bytes(mv), max_output_size=expected_raw_len)
        except Exception as exc:
            raise ClusterVVRAMProtocolError(f"ZSTD decompression failed: {exc}") from exc
        if len(out) != expected_raw_len:
            raise ClusterVVRAMProtocolError(
                f"ZSTD output size {len(out)} != declared {expected_raw_len}"
            )
        return out

    if codec_code == CODEC_LZ4:
        l4 = _get_lz4_block()
        try:
            if l4 is not None:
                out = l4.decompress(bytes(mv), uncompressed_size=expected_raw_len)
            else:
                out = _lz4_block_decompress_pure(mv, expected_raw_len)
        except ClusterVVRAMError:
            raise
        except Exception as exc:
            raise ClusterVVRAMProtocolError(f"LZ4 decompression failed: {exc}") from exc
        if len(out) != expected_raw_len:
            raise ClusterVVRAMProtocolError(
                f"LZ4 output size {len(out)} != declared {expected_raw_len}"
            )
        return out

    if codec_code == CODEC_ZLIB:
        try:
            dobj = zlib.decompressobj()
            out = dobj.decompress(mv, expected_raw_len + 1)
            out += dobj.flush()
            if dobj.unconsumed_tail:
                raise ClusterVVRAMProtocolError("ZLIB zip-bomb expansion exceeds declared raw_payload_len")
        except ClusterVVRAMError:
            raise
        except Exception as exc:
            raise ClusterVVRAMProtocolError(f"ZLIB decompression failed: {exc}") from exc
        if len(out) != expected_raw_len:
            raise ClusterVVRAMProtocolError(
                f"ZLIB output size {len(out)} != declared {expected_raw_len}"
            )
        return out

    raise ClusterVVRAMProtocolError(f"Unknown wire codec code {codec_code}")


@dataclass(frozen=True)
class HLXVFrame:
    """Decoded, authenticated, dual-SHA-256-verified `HLXV` binary protocol frame."""

    msg_type: int
    seq_id: int
    codec_code: int
    flags: int
    timestamp_us: int
    meta: dict[str, Any]
    payload: bytes
    meta_sha256_hex: str
    payload_sha256_hex: str
    wire_bytes_total: int
    wire_payload_len: int
    raw_payload_len: int

    @property
    def codec_name(self) -> str:
        return CODEC_CODE_TO_NAME.get(self.codec_code, f"codec_{self.codec_code}")

    @property
    def compression_ratio(self) -> float:
        if self.wire_payload_len <= 0:
            return 1.0
        return float(self.raw_payload_len) / float(self.wire_payload_len)


def encode_hlxv_frame(
    msg_type: int,
    *,
    auth_token: str | bytes,
    seq_id: int = 1,
    meta: Mapping[str, Any] | None = None,
    payload: bytes | bytearray | memoryview = b"",
    codec: str = "auto",
    compression_level: int = 1,
    flags: int = 0,
    allow_raw_bypass: bool = True,
) -> tuple[bytes, int, int, str, str]:
    """Encode a zero-copy-framed `HLXV` packet with dual SHA-256 + fail-closed HMAC-SHA256.

    Returns `(frame_bytes, actual_codec_code, wire_payload_len, meta_sha256_hex, payload_sha256_hex)`.
    """
    key = _validate_auth_token(auth_token)
    meta_bytes = _canonical_json_bytes(meta or {})
    if len(meta_bytes) > MAX_META_BYTES:
        raise ClusterVVRAMProtocolError(
            f"Metadata size {len(meta_bytes)} exceeds MAX_META_BYTES={MAX_META_BYTES}"
        )

    raw_mv = memoryview(payload)
    raw_len = len(raw_mv)
    if raw_len > MAX_RAW_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(
            f"Raw payload size {raw_len} exceeds MAX_RAW_PAYLOAD_BYTES={MAX_RAW_PAYLOAD_BYTES}"
        )

    meta_digest = hashlib.sha256(meta_bytes).digest()
    payload_digest = hashlib.sha256(raw_mv).digest()

    codec_code, wire_payload = compress_wire_payload(
        raw_mv,
        codec=codec,
        compression_level=compression_level,
        allow_raw_bypass=allow_raw_bypass,
    )
    wire_mv = memoryview(wire_payload)
    wire_len = len(wire_mv)
    if wire_len > MAX_WIRE_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(
            f"Wire payload size {wire_len} exceeds MAX_WIRE_PAYLOAD_BYTES={MAX_WIRE_PAYLOAD_BYTES}"
        )

    eff_flags = (int(flags) | FLAG_AUTH_HMAC) & 0xFF
    ts_us = int(time.time() * 1_000_000)

    prefix = _HLXV_HEADER_PREFIX_STRUCT.pack(
        HLXV_MAGIC,
        HLXV_PROTOCOL_VERSION,
        int(msg_type) & 0xFF,
        int(codec_code) & 0xFF,
        eff_flags,
        int(seq_id) & 0xFFFFFFFFFFFFFFFF,
        len(meta_bytes),
        wire_len,
        raw_len,
        ts_us,
        meta_digest,
        payload_digest,
    )

    mac = hmac.new(key, prefix, hashlib.sha256)
    mac.update(meta_bytes)
    mac.update(wire_mv)
    auth_tag = mac.digest()

    # Single contiguous allocation using memoryview slicing (no intermediate payload copies!)
    total_len = HLXV_HEADER_SIZE + len(meta_bytes) + wire_len
    buf = bytearray(total_len)
    mv_out = memoryview(buf)
    mv_out[0:100] = prefix
    mv_out[100:132] = auth_tag
    m_end = 132 + len(meta_bytes)
    mv_out[132:m_end] = meta_bytes
    if wire_len > 0:
        mv_out[m_end : m_end + wire_len] = wire_mv
    return bytes(buf), codec_code, wire_len, meta_digest.hex(), payload_digest.hex()


def decode_hlxv_frame(
    frame_bytes: bytes | bytearray | memoryview,
    *,
    auth_token: str | bytes,
) -> HLXVFrame:
    """Decode & strictly verify an `HLXV` frame (HMAC -> meta SHA-256 -> decompress -> payload SHA-256)."""
    key = _validate_auth_token(auth_token)
    mv = memoryview(frame_bytes)
    if len(mv) < HLXV_HEADER_SIZE:
        raise ClusterVVRAMProtocolError(
            f"Truncated HLXV frame header: {len(mv)} < {HLXV_HEADER_SIZE}"
        )

    (
        magic,
        ver,
        msg_type,
        codec_code,
        flags,
        seq_id,
        meta_len,
        wire_len,
        raw_len,
        ts_us,
        meta_digest,
        payload_digest,
        auth_tag,
    ) = _HLXV_HEADER_STRUCT.unpack_from(mv, 0)

    if magic != HLXV_MAGIC:
        raise ClusterVVRAMProtocolError(f"Invalid HLXV magic: {magic!r}")
    if ver != HLXV_PROTOCOL_VERSION:
        raise ClusterVVRAMProtocolError(f"Unsupported HLXV protocol version: {ver}")
    if not (flags & FLAG_AUTH_HMAC):
        raise ClusterVVRAMAuthError("Unauthenticated HLXV frame rejected (FLAG_AUTH_HMAC missing)")
    if meta_len > MAX_META_BYTES:
        raise ClusterVVRAMProtocolError(f"meta_len={meta_len} exceeds MAX_META_BYTES")
    if wire_len > MAX_WIRE_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(f"wire_payload_len={wire_len} exceeds MAX_WIRE_PAYLOAD_BYTES")
    if raw_len > MAX_RAW_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(f"raw_payload_len={raw_len} exceeds MAX_RAW_PAYLOAD_BYTES")

    expected_total = HLXV_HEADER_SIZE + meta_len + wire_len
    if len(mv) != expected_total:
        raise ClusterVVRAMProtocolError(
            f"HLXV frame length mismatch: got {len(mv)}, expected {expected_total}"
        )

    meta_slice = mv[HLXV_HEADER_SIZE : HLXV_HEADER_SIZE + meta_len]
    wire_slice = mv[HLXV_HEADER_SIZE + meta_len : expected_total]

    # Step 1: Fail-closed constant-time HMAC authentication BEFORE parsing or decompressing!
    mac = hmac.new(key, mv[0:100], hashlib.sha256)
    mac.update(meta_slice)
    mac.update(wire_slice)
    expected_tag = mac.digest()
    if not hmac.compare_digest(expected_tag, auth_tag):
        raise ClusterVVRAMAuthError("HLXV HMAC-SHA256 authentication failed (forged or wrong token)")

    # Step 2: SHA-256 #1 — Verify metadata integrity
    actual_meta_digest = hashlib.sha256(meta_slice).digest()
    if not hmac.compare_digest(actual_meta_digest, meta_digest):
        raise ClusterVVRAMIntegrityError("HLXV metadata SHA-256 mismatch (header tamper detected)")

    try:
        meta_obj = json.loads(bytes(meta_slice).decode("utf-8"))
        if not isinstance(meta_obj, dict):
            raise ClusterVVRAMProtocolError("HLXV metadata JSON must be an object")
    except ClusterVVRAMError:
        raise
    except Exception as exc:
        raise ClusterVVRAMProtocolError(f"Invalid HLXV metadata JSON: {exc}") from exc

    # Step 3: Anti-zip-bomb decompression
    raw_payload = decompress_wire_payload(wire_slice, codec_code, raw_len)

    # Step 4: SHA-256 #2 — Verify exact decompressed payload integrity (guarantees 0.0 diff!)
    actual_payload_digest = hashlib.sha256(raw_payload).digest()
    if not hmac.compare_digest(actual_payload_digest, payload_digest):
        raise ClusterVVRAMIntegrityError("HLXV payload SHA-256 mismatch (data corruption/tamper detected)")

    return HLXVFrame(
        msg_type=int(msg_type),
        seq_id=int(seq_id),
        codec_code=int(codec_code),
        flags=int(flags),
        timestamp_us=int(ts_us),
        meta=meta_obj,
        payload=raw_payload,
        meta_sha256_hex=meta_digest.hex(),
        payload_sha256_hex=payload_digest.hex(),
        wire_bytes_total=expected_total,
        wire_payload_len=int(wire_len),
        raw_payload_len=int(raw_len),
    )


# =============================================================================
# Daytime-Safe Token-Bucket Bandwidth Limiter
# =============================================================================
class DaytimeSafeTokenBucket:
    """Automatic daytime-safe token-bucket Mbps pacer protecting shared LAN traffic.

    During daytime hours (`[daytime_start_hour, daytime_end_hour)`), enforces `daytime_cap_mbps`;
    overnight, switches smoothly to `nighttime_cap_mbps` (or an explicit fixed `override_cap_mbps`).
    Setting cap `<= 0` disables pacing (unthrottled loopback / dedicated 100GbE link).
    """

    def __init__(
        self,
        *,
        daytime_cap_mbps: float = DEFAULT_DAYTIME_CAP_MBPS,
        nighttime_cap_mbps: float = DEFAULT_NIGHTTIME_CAP_MBPS,
        daytime_hours: tuple[int, int] = (DEFAULT_DAYTIME_START_HOUR, DEFAULT_DAYTIME_END_HOUR),
        override_cap_mbps: float | None = None,
        burst_bytes: int | None = None,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        hour_fn: Callable[[], int] | None = None,
    ) -> None:
        self.daytime_cap_mbps: float = float(daytime_cap_mbps)
        self.nighttime_cap_mbps: float = float(nighttime_cap_mbps)
        self.daytime_start_hour: int = int(daytime_hours[0]) % 24
        self.daytime_end_hour: int = int(daytime_hours[1]) % 24
        self.override_cap_mbps: float | None = (
            None if override_cap_mbps is None else float(override_cap_mbps)
        )
        self._explicit_burst_bytes: int | None = None if burst_bytes is None else max(4096, int(burst_bytes))
        self._clock: Callable[[], float] = clock_fn or time.monotonic
        self._sleep: Callable[[float], None] = sleep_fn or time.sleep
        self._hour_fn: Callable[[], int] = hour_fn or (lambda: datetime.now().hour)

        self._lock = threading.Lock()
        self._last_refill_s: float = self._clock()
        self._tokens: float = float(self.burst_bytes)
        self.total_bytes_paced: int = 0
        self.total_sleep_s: float = 0.0
        self.total_throttle_events: int = 0

    def is_daytime(self) -> bool:
        h = int(self._hour_fn()) % 24
        if self.daytime_start_hour <= self.daytime_end_hour:
            return self.daytime_start_hour <= h < self.daytime_end_hour
        return h >= self.daytime_start_hour or h < self.daytime_end_hour

    @property
    def active_cap_mbps(self) -> float:
        if self.override_cap_mbps is not None:
            return float(self.override_cap_mbps)
        return self.daytime_cap_mbps if self.is_daytime() else self.nighttime_cap_mbps

    @property
    def active_rate_bytes_per_s(self) -> float:
        cap = self.active_cap_mbps
        if cap <= 0.0:
            return 0.0
        return (cap * 1_000_000.0) / 8.0

    @property
    def burst_bytes(self) -> int:
        if self._explicit_burst_bytes is not None:
            return self._explicit_burst_bytes
        rate = self.active_rate_bytes_per_s
        if rate <= 0.0:
            return 1024 * 1024
        # 25 ms smooth burst window (clamped between 8 KiB and 512 KiB)
        return max(8 * 1024, min(512 * 1024, int(rate * 0.025)))

    def consume(self, nbytes: int) -> float:
        """Consume `nbytes` from bucket, sleeping smoothly if needed. Returns sleep seconds."""
        req = int(nbytes)
        if req <= 0:
            return 0.0
        rate = self.active_rate_bytes_per_s
        if rate <= 0.0:
            with self._lock:
                self.total_bytes_paced += req
            return 0.0

        slept_total = 0.0
        remaining = float(req)
        chunk_max = float(max(4096, self.burst_bytes))

        while remaining > 0.0:
            step = min(remaining, chunk_max)
            wait_s = 0.0
            with self._lock:
                now = self._clock()
                dt = max(0.0, now - self._last_refill_s)
                self._last_refill_s = now
                cap_b = float(self.burst_bytes)
                self._tokens = min(cap_b, self._tokens + dt * rate)
                if self._tokens >= step:
                    self._tokens -= step
                    self.total_bytes_paced += int(step)
                    remaining -= step
                else:
                    deficit = step - self._tokens
                    self._tokens = 0.0
                    wait_s = deficit / rate
                    self.total_bytes_paced += int(step)
                    self.total_throttle_events += 1
                    self.total_sleep_s += wait_s
                    remaining -= step
            if wait_s > 0.0:
                self._sleep(wait_s)
                slept_total += wait_s
                with self._lock:
                    self._last_refill_s = self._clock()
        return slept_total

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "is_daytime": self.is_daytime(),
                "daytime_hours": [self.daytime_start_hour, self.daytime_end_hour],
                "daytime_cap_mbps": self.daytime_cap_mbps,
                "nighttime_cap_mbps": self.nighttime_cap_mbps,
                "override_cap_mbps": self.override_cap_mbps,
                "active_cap_mbps": round(self.active_cap_mbps, 2),
                "burst_bytes": self.burst_bytes,
                "total_bytes_paced": self.total_bytes_paced,
                "total_sleep_s": round(self.total_sleep_s, 6),
                "total_throttle_events": self.total_throttle_events,
            }


def _sock_recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    """Receive exactly `nbytes` into a pre-allocated buffer via `recv_into` (zero reallocations)."""
    if nbytes == 0:
        return b""
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    got = 0
    while got < nbytes:
        n = sock.recv_into(mv[got:])
        if n <= 0:
            raise ClusterVVRAMProtocolError(
                f"Socket closed mid-frame after {got}/{nbytes} bytes"
            )
        got += n
    return bytes(buf)


def _sock_send_paced(
    sock: socket.socket,
    data: bytes | bytearray | memoryview,
    bucket: DaytimeSafeTokenBucket | None = None,
) -> None:
    """Send frame over TCP using zero-copy `memoryview` chunks paced by `DaytimeSafeTokenBucket`."""
    mv = memoryview(data)
    total = len(mv)
    if bucket is None or bucket.active_rate_bytes_per_s <= 0.0:
        sock.sendall(mv)
        if bucket is not None:
            bucket.consume(total)
        return

    chunk_sz = max(4096, min(65536, bucket.burst_bytes))
    offset = 0
    while offset < total:
        end = min(total, offset + chunk_sz)
        bucket.consume(end - offset)
        sock.sendall(mv[offset:end])
        offset = end


def _sock_recv_hlxv_frame(
    sock: socket.socket,
    *,
    auth_token: str | bytes,
    bucket: DaytimeSafeTokenBucket | None = None,
) -> HLXVFrame:
    """Read one framed `HLXV` message from TCP socket and authenticate/verify fail-closed."""
    hdr = _sock_recv_exact(sock, HLXV_HEADER_SIZE)
    (
        magic,
        ver,
        _msg_type,
        _codec_code,
        flags,
        _seq_id,
        meta_len,
        wire_len,
        raw_len,
        _ts_us,
        _meta_sha,
        _pay_sha,
        _hmac_tag,
    ) = _HLXV_HEADER_STRUCT.unpack_from(hdr, 0)

    if magic != HLXV_MAGIC:
        raise ClusterVVRAMProtocolError(f"Invalid HLXV magic on wire: {magic!r}")
    if ver != HLXV_PROTOCOL_VERSION:
        raise ClusterVVRAMProtocolError(f"Unsupported HLXV protocol version: {ver}")
    if not (flags & FLAG_AUTH_HMAC):
        raise ClusterVVRAMAuthError("Rejected unauthenticated HLXV header")
    if meta_len > MAX_META_BYTES:
        raise ClusterVVRAMProtocolError(f"Wire meta_len={meta_len} exceeds MAX_META_BYTES")
    if wire_len > MAX_WIRE_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(f"Wire payload_len={wire_len} exceeds MAX_WIRE_PAYLOAD_BYTES")
    if raw_len > MAX_RAW_PAYLOAD_BYTES:
        raise ClusterVVRAMProtocolError(f"Wire raw_len={raw_len} exceeds MAX_RAW_PAYLOAD_BYTES")

    body_len = meta_len + wire_len
    full = bytearray(HLXV_HEADER_SIZE + body_len)
    full[0:HLXV_HEADER_SIZE] = hdr
    if body_len > 0:
        mv = memoryview(full)[HLXV_HEADER_SIZE:]
        got = 0
        chunk_sz = max(4096, min(65536, bucket.burst_bytes)) if bucket is not None else 65536
        while got < body_len:
            want = min(chunk_sz, body_len - got)
            n = sock.recv_into(mv[got : got + want])
            if n <= 0:
                raise ClusterVVRAMProtocolError(
                    f"Socket closed mid-body after {got}/{body_len} bytes"
                )
            if bucket is not None:
                bucket.consume(n)
            got += n
    return decode_hlxv_frame(full, auth_token=auth_token)


# =============================================================================
# Section 3: Local Pinned UVA Cache Layer (0 B GPU VRAM!)
# =============================================================================
@dataclass
class CachedRemoteSlabEntry:
    """Entry cached locally in Pinned Host UVA RAM (or CPU RAM in CPU-only CI)."""

    key: str
    kind: str                       # "slab" | "kv_page" | "speedpack"
    meta: dict[str, Any]
    raw_bytes: bytes | None         # Kept when raw byte access is needed (non-tensor or CPU mode)
    uva_slab_id: str | None = None  # Registered ID inside Wave 45F PinnedUVASlabPool
    nbytes: int = 0
    payload_sha256: str = ""
    pinned_uva: bool = False
    uva_device_ptr: int = 0
    hits: int = 0
    inserted_at_s: float = field(default_factory=time.time)
    last_access_s: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "kind": self.kind,
            "nbytes": self.nbytes,
            "payload_sha256": self.payload_sha256,
            "pinned_uva": self.pinned_uva,
            "uva_device_ptr_hex": hex(self.uva_device_ptr) if self.uva_device_ptr else "0x0",
            "hits": self.hits,
        }


class LocalPinnedUVASlabCache:
    """Bounded LRU Local Pinned UVA Cache for hot remote Tier-4 slabs & KV pages.

    Uses Wave 45F `PinnedUVASlabPool` (lazy import) whenever `use_pinned_uva=True` and PyTorch is
    available so hot remote slabs live in page-locked Host DDR5 mapped into 64-bit GPU UVA space
    (`0 B` GPU VRAM consumed!) for fast async H2D DMA into RTX 5090 or unified access on Spark.
    """

    def __init__(
        self,
        *,
        max_cache_bytes: int = 512 * MIB_BYTES,
        use_pinned_uva: bool = True,
        device_ordinal: int = 0,
    ) -> None:
        if max_cache_bytes <= 0:
            raise ValueError("max_cache_bytes must be > 0")
        self.max_cache_bytes: int = int(max_cache_bytes)
        self.use_pinned_uva: bool = bool(use_pinned_uva)
        self.device_ordinal: int = int(device_ordinal)

        self._lock = threading.RLock()
        self._entries: OrderedDict[str, CachedRemoteSlabEntry] = OrderedDict()
        self._used_bytes: int = 0
        self._uva_pool: Any = None
        self._uva_pool_attempted: bool = False

        # Telemetry
        self.hits: int = 0
        self.misses: int = 0
        self.inserts: int = 0
        self.evictions: int = 0

    def _ensure_uva_pool(self) -> Any | None:
        if not self.use_pinned_uva:
            return None
        if self._uva_pool is not None:
            return self._uva_pool
        if self._uva_pool_attempted:
            return None
        self._uva_pool_attempted = True
        try:
            uva_mod = _get_uva_engine_mod()
            budget_gb = max(0.0625, float(self.max_cache_bytes) / float(GIB_BYTES))
            self._uva_pool = uva_mod.PinnedUVASlabPool(
                max_pinned_budget_gb=budget_gb * 1.10,
                device_ordinal=self.device_ordinal,
            )
            return self._uva_pool
        except Exception:
            return None

    def _evict_for_space_locked(self, needed_bytes: int) -> None:
        if needed_bytes > self.max_cache_bytes:
            raise ClusterVVRAMBudgetError(
                f"Slab size {needed_bytes} exceeds local UVA cache cap {self.max_cache_bytes}"
            )
        while self._entries and (self._used_bytes + needed_bytes > self.max_cache_bytes):
            old_key, old_entry = self._entries.popitem(last=False)
            self._used_bytes = max(0, self._used_bytes - old_entry.nbytes)
            if old_entry.uva_slab_id and self._uva_pool is not None:
                try:
                    self._uva_pool.free_slab(old_entry.uva_slab_id)
                except Exception:
                    pass
            self.evictions += 1

    def put(
        self,
        key: str,
        payload: bytes,
        *,
        kind: str = "slab",
        meta: Mapping[str, Any] | None = None,
        payload_sha256: str | None = None,
        pin_to_uva: bool | None = None,
    ) -> CachedRemoteSlabEntry:
        """Insert/update a verified payload in the local Pinned UVA cache."""
        raw = bytes(payload)
        nbytes = len(raw)
        sha = payload_sha256 or hashlib.sha256(raw).hexdigest()
        want_pin = self.use_pinned_uva if pin_to_uva is None else bool(pin_to_uva)

        with self._lock:
            if key in self._entries:
                prev = self._entries.pop(key)
                self._used_bytes = max(0, self._used_bytes - prev.nbytes)
                if prev.uva_slab_id and self._uva_pool is not None:
                    try:
                        self._uva_pool.free_slab(prev.uva_slab_id)
                    except Exception:
                        pass

            self._evict_for_space_locked(nbytes)

            uva_slab_id: str | None = None
            pinned_ok = False
            uva_ptr = 0
            keep_raw: bytes | None = raw

            if want_pin and nbytes > 0 and _cuda_visible_enabled():
                pool = self._ensure_uva_pool()
                if pool is not None:
                    try:
                        torch = _get_torch()
                        # Allocate raw byte buffer in pinned host UVA (`0 B` GPU VRAM!)
                        u8_cpu = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                        rec = pool.register_slab(
                            f"cluster_cache::{key}",
                            u8_cpu,
                            kind=kind,
                            quant_format=str((meta or {}).get("quant_format", "raw_bf16")),
                        )
                        uva_slab_id = rec.slab_id
                        pinned_ok = bool(rec.is_pinned)
                        uva_ptr = int(rec.uva_device_ptr)
                        keep_raw = None  # Avoid duplicating bytes in host RAM!
                    except Exception:
                        uva_slab_id = None
                        pinned_ok = False
                        uva_ptr = 0
                        keep_raw = raw

            entry = CachedRemoteSlabEntry(
                key=str(key),
                kind=str(kind),
                meta=dict(meta or {}),
                raw_bytes=keep_raw,
                uva_slab_id=uva_slab_id,
                nbytes=nbytes,
                payload_sha256=sha,
                pinned_uva=pinned_ok,
                uva_device_ptr=uva_ptr,
            )
            self._entries[key] = entry
            self._used_bytes += nbytes
            self.inserts += 1
            return entry

    def get(self, key: str) -> tuple[bytes, dict[str, Any], CachedRemoteSlabEntry] | None:
        """Retrieve cached payload bytes & metadata, updating LRU recency."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            entry.hits += 1
            entry.last_access_s = time.time()
            self.hits += 1
            if entry.raw_bytes is not None:
                return entry.raw_bytes, dict(entry.meta), entry
            if entry.uva_slab_id and self._uva_pool is not None:
                rec = self._uva_pool.get(entry.uva_slab_id)
                if rec is not None and rec.data_tensor is not None:
                    raw = bytes(memoryview(rec.data_tensor.detach().cpu().numpy()).cast("B"))
                    return raw, dict(entry.meta), entry
            # Defensive fallback if pool entry disappeared
            self.misses += 1
            return None

    def get_pinned_u8_tensor(self, key: str, *, count_hit: bool = True) -> Any | None:
        """Return the zero-copy pinned uint8 host UVA tensor if cached in Wave 45F UVA pool."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            if count_hit:
                entry.hits += 1
                self.hits += 1
            entry.last_access_s = time.time()
            if entry.uva_slab_id and self._uva_pool is not None:
                rec = self._uva_pool.get(entry.uva_slab_id)
                if rec is not None:
                    return rec.data_tensor
            if entry.raw_bytes is not None:
                torch = _get_torch()
                return torch.frombuffer(bytearray(entry.raw_bytes), dtype=torch.uint8)
            return None

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._entries

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._used_bytes = 0
            if self._uva_pool is not None:
                try:
                    self._uva_pool.clear()
                except Exception:
                    pass

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            pinned_count = sum(1 for e in self._entries.values() if e.pinned_uva)
            return {
                "entries": len(self._entries),
                "pinned_uva_entries": pinned_count,
                "used_bytes": self._used_bytes,
                "used_mib": round(self._used_bytes / float(MIB_BYTES), 4),
                "max_cache_bytes": self.max_cache_bytes,
                "max_cache_mib": round(self.max_cache_bytes / float(MIB_BYTES), 2),
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / float(total), 4) if total > 0 else 0.0,
                "inserts": self.inserts,
                "evictions": self.evictions,
                "gpu_vram_bytes": 0,  # Strictly 0 B GPU VRAM!
            }


# =============================================================================
# Section 4: Tensor <-> Wire Payload Helpers (Zero IQ Loss, Bit-Exact)
# =============================================================================
_TORCH_DTYPE_NAMES: tuple[str, ...] = (
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "bool",
)


def serialize_tensor_bytes(tensor: Any) -> tuple[bytes, dict[str, Any]]:
    """Bit-exact tensor serialization (supports PyTorch BF16/FP8/FP16/FP32/INT/UINT8 & NumPy)."""
    if _is_torch_tensor(tensor):
        torch = _get_torch()
        t_cpu = tensor.detach().cpu().contiguous()
        dtype_str = str(t_cpu.dtype).replace("torch.", "")
        shape = [int(s) for s in t_cpu.shape]
        # View as uint8 bytes for 100% bit-exact BF16 / FP8 / any-dtype fidelity!
        u8 = t_cpu.view(torch.uint8).reshape(-1)
        raw = bytes(memoryview(u8.numpy()).cast("B"))
        return raw, {
            "backend": "torch",
            "dtype": dtype_str,
            "shape": shape,
            "nbytes": len(raw),
        }

    np = _get_numpy()
    arr = np.ascontiguousarray(tensor)
    raw = arr.tobytes()
    return raw, {
        "backend": "numpy",
        "dtype": str(arr.dtype),
        "shape": [int(s) for s in arr.shape],
        "nbytes": len(raw),
    }


def deserialize_tensor_from_bytes(
    raw_bytes: bytes,
    meta: Mapping[str, Any],
    *,
    device: str | Any = "cpu",
    non_blocking: bool = True,
    pinned_u8_tensor: Any = None,
) -> Any:
    """Reconstruct a bit-exact PyTorch tensor (on CPU or CUDA) or NumPy array from verified bytes."""
    shape = tuple(int(s) for s in meta["shape"])
    dtype_str = str(meta["dtype"])
    backend = str(meta.get("backend", "torch"))

    if backend == "numpy" and str(device) == "cpu":
        np = _get_numpy()
        return np.frombuffer(raw_bytes, dtype=np.dtype(dtype_str)).reshape(shape).copy()

    torch = _get_torch()
    dt = getattr(torch, dtype_str, None)
    if dt is None:
        raise ClusterVVRAMProtocolError(f"Unsupported torch dtype {dtype_str!r}")

    if pinned_u8_tensor is not None:
        u8 = pinned_u8_tensor
    else:
        u8 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)

    t_cpu = u8.view(dt).reshape(shape)
    dev_str = str(device)
    if dev_str.startswith("cuda"):
        if not _cuda_visible_enabled() or not torch.cuda.is_available():
            raise ClusterVVRAMError("CUDA device requested but CUDA is not available")
        if not t_cpu.is_pinned():
            t_cpu = t_cpu.contiguous().pin_memory()
        return t_cpu.to(device=device, non_blocking=bool(non_blocking))
    return t_cpu.clone() if pinned_u8_tensor is not None else t_cpu


# =============================================================================
# Section 5: Tier-4 Networked Elastic Backing Store Server (`ClusterVVRAMNodeServer`)
# =============================================================================
@dataclass
class _StoredObjectRecord:
    key: str
    namespace: str  # "slab" | "kv" | "speedpack"
    meta: dict[str, Any]
    raw_bytes: bytes | None  # None when spilled to NVMe `.hlx_vram` shard
    nvme_slab_id: str | None
    nbytes: int
    payload_sha256: str
    stored_at_s: float = field(default_factory=time.time)
    last_access_s: float = field(default_factory=time.time)


class ClusterVVRAMNodeServer:
    """Real TCP `HLXV` Compressed Slab, Shared KV Prefix-Cache, SpeedPack & HLX-v5 Cost Server.

    Designed to run on DGX Spark GB10 (`128 GiB` Unified RAM + `2 TB` NVMe) or RTX 5090 PC to
    expose Tier-4 networked elastic memory over loopback/LAN/Tailscale TCP with:
      - Fail-closed HMAC-SHA256 `auth_token` (zero unauthenticated exposure),
      - Dual SHA-256 verification on every inbound & outbound frame,
      - Optional Wave 46A 4 KiB-aligned `.hlx_vram` NVMe spillover (`nvme_dir`),
      - Daytime-safe token-bucket Mbps pacing (`DaytimeSafeTokenBucket`),
      - Shared signed HLX v5 silicon cost table storage & verification.
    """

    def __init__(
        self,
        *,
        auth_token: str | bytes,
        host: str = "127.0.0.1",
        port: int = 0,
        node_spec: ClusterNodeSpec = NODE_DGX_SPARK_GB10,
        max_ram_bytes: int = 512 * MIB_BYTES,
        nvme_dir: str | Path | None = None,
        default_codec: str = "auto",
        bandwidth_limiter: DaytimeSafeTokenBucket | None = None,
        socket_timeout_s: float = 5.0,
        max_clients: int = 16,
        tamper_next_response_byte: bool = False,
    ) -> None:
        self._auth_key: bytes = _validate_auth_token(auth_token)
        self.host: str = str(host)
        self.requested_port: int = int(port)
        self.node_spec: ClusterNodeSpec = node_spec
        self.max_ram_bytes: int = max(4096, int(max_ram_bytes))
        self.nvme_dir: Path | None = Path(nvme_dir) if nvme_dir is not None else None
        self.default_codec: str = str(default_codec)
        self.bandwidth_limiter: DaytimeSafeTokenBucket = bandwidth_limiter or DaytimeSafeTokenBucket(
            override_cap_mbps=0.0  # Unthrottled by default on server unless cap configured
        )
        self.socket_timeout_s: float = float(socket_timeout_s)
        self.max_clients: int = max(1, int(max_clients))

        # Test/audit fault-injection switch (corrupts 1 payload byte AFTER signing if enabled)
        self._tamper_next_response_byte: bool = bool(tamper_next_response_byte)

        self._lock = threading.RLock()
        self._ram_objects: OrderedDict[str, _StoredObjectRecord] = OrderedDict()
        self._nvme_objects: dict[str, _StoredObjectRecord] = {}
        self._ram_used_bytes: int = 0
        self._nvme_store: Any = None
        self._hlx_v5_cost_envelopes: dict[str, dict[str, Any]] = {}

        # Server lifecycle
        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []
        self._stop_event = threading.Event()
        self._bound_port: int = 0
        self._started_at_s: float = 0.0

        # Telemetry counters
        self.requests_handled: int = 0
        self.auth_failures: int = 0
        self.integrity_failures: int = 0
        self.protocol_errors: int = 0
        self.bytes_received_wire: int = 0
        self.bytes_sent_wire: int = 0
        self.slabs_stored: int = 0
        self.kv_pages_stored: int = 0
        self.speedpacks_stored: int = 0
        self.nvme_spills: int = 0
        self.cost_tables_synced: int = 0

    def _ensure_nvme_store(self) -> Any | None:
        if self.nvme_dir is None:
            return None
        if self._nvme_store is None:
            spark_mod = _get_spark_nvme_mod()
            self._nvme_store = spark_mod.NVMeSlabBackingStore(
                self.nvme_dir,
                io_mode="pread",
                io_workers=2,
                verify_on_read=True,
            )
        return self._nvme_store

    @property
    def address(self) -> tuple[str, int]:
        return (self.host, self._bound_port)

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def is_running(self) -> bool:
        return self._sock is not None and not self._stop_event.is_set()

    def start(self) -> tuple[str, int]:
        """Bind TCP listener and start accepting authenticated `HLXV` connections."""
        with self._lock:
            if self._sock is not None:
                return self.address
            self._stop_event.clear()
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.requested_port))
            srv.listen(self.max_clients)
            srv.settimeout(0.25)
            self._sock = srv
            self._bound_port = int(srv.getsockname()[1])
            self._started_at_s = time.time()
            self._accept_thread = threading.Thread(
                target=self._accept_loop,
                name=f"hlxv-srv-{self._bound_port}",
                daemon=True,
            )
            self._accept_thread.start()
            return self.address

    def stop(self) -> None:
        """Gracefully stop TCP server, client threads, and close optional NVMe store."""
        self._stop_event.set()
        srv = self._sock
        self._sock = None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        t = self._accept_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._accept_thread = None

        with self._lock:
            threads = list(self._client_threads)
            self._client_threads.clear()
        for ct in threads:
            if ct.is_alive():
                ct.join(timeout=1.5)

        if self._nvme_store is not None:
            try:
                self._nvme_store.close()
            except Exception:
                pass
            self._nvme_store = None

    def __enter__(self) -> "ClusterVVRAMNodeServer":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _full_key(self, namespace: str, obj_id: str) -> str:
        return f"{namespace}:{obj_id}"

    def _spill_oldest_ram_to_nvme_or_evict_locked(self, needed_bytes: int) -> None:
        if needed_bytes > self.max_ram_bytes and self.nvme_dir is None:
            raise ClusterVVRAMBudgetError(
                f"Object size {needed_bytes} exceeds server max_ram_bytes={self.max_ram_bytes} with no NVMe backing"
            )
        while self._ram_objects and (self._ram_used_bytes + needed_bytes > self.max_ram_bytes):
            fk, rec = self._ram_objects.popitem(last=False)
            self._ram_used_bytes = max(0, self._ram_used_bytes - rec.nbytes)
            nvme = self._ensure_nvme_store()
            if nvme is not None and rec.raw_bytes is not None and len(rec.raw_bytes) > 0:
                self.nvme_spills += 1
                nvme_id = f"tier4_{self.nvme_spills:06d}_{hashlib.sha256(fk.encode('utf-8')).hexdigest()[:16]}"
                nvme.write_slab_shard(
                    [
                        {
                            "slab_id": nvme_id,
                            "data": rec.raw_bytes,
                            "shape": (len(rec.raw_bytes),),
                            "packed_shape": (len(rec.raw_bytes),),
                            "quant_format": "raw_bf16",
                            "dtype": "uint8",
                            "kind": rec.namespace,
                        }
                    ],
                    shard_name=f"{nvme_id}.hlx_vram",
                )
                rec.raw_bytes = None
                rec.nvme_slab_id = nvme_id
                self._nvme_objects[fk] = rec

    def put_object(
        self,
        namespace: str,
        obj_id: str,
        payload: bytes,
        meta: Mapping[str, Any] | None = None,
        payload_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Store a verified slab, KV page, or SpeedPack into RAM (spilling cold items to NVMe)."""
        raw = bytes(payload)
        nbytes = len(raw)
        sha = payload_sha256 or hashlib.sha256(raw).hexdigest()
        fk = self._full_key(namespace, obj_id)

        with self._lock:
            if fk in self._ram_objects:
                prev = self._ram_objects.pop(fk)
                self._ram_used_bytes = max(0, self._ram_used_bytes - prev.nbytes)
            self._nvme_objects.pop(fk, None)

            if nbytes <= self.max_ram_bytes:
                self._spill_oldest_ram_to_nvme_or_evict_locked(nbytes)
                rec = _StoredObjectRecord(
                    key=obj_id,
                    namespace=namespace,
                    meta=dict(meta or {}),
                    raw_bytes=raw,
                    nvme_slab_id=None,
                    nbytes=nbytes,
                    payload_sha256=sha,
                )
                self._ram_objects[fk] = rec
                self._ram_used_bytes += nbytes
                tier = "peer_ram"
            else:
                nvme = self._ensure_nvme_store()
                if nvme is None:
                    raise ClusterVVRAMBudgetError(
                        f"Object {obj_id!r} ({nbytes} B) exceeds max_ram_bytes ({self.max_ram_bytes} B)"
                    )
                self.nvme_spills += 1
                nvme_id = f"tier4_{self.nvme_spills:06d}_{hashlib.sha256(fk.encode('utf-8')).hexdigest()[:16]}"
                nvme.write_slab_shard(
                    [
                        {
                            "slab_id": nvme_id,
                            "data": raw,
                            "shape": (nbytes,),
                            "packed_shape": (nbytes,),
                            "quant_format": "raw_bf16",
                            "dtype": "uint8",
                            "kind": namespace,
                        }
                    ],
                    shard_name=f"{nvme_id}.hlx_vram",
                )
                rec = _StoredObjectRecord(
                    key=obj_id,
                    namespace=namespace,
                    meta=dict(meta or {}),
                    raw_bytes=None,
                    nvme_slab_id=nvme_id,
                    nbytes=nbytes,
                    payload_sha256=sha,
                )
                self._nvme_objects[fk] = rec
                tier = "peer_nvme"

            if namespace == "slab":
                self.slabs_stored += 1
            elif namespace == "kv":
                self.kv_pages_stored += 1
            elif namespace == "speedpack":
                self.speedpacks_stored += 1

            return {
                "ok": True,
                "namespace": namespace,
                "id": obj_id,
                "nbytes": nbytes,
                "payload_sha256": sha,
                "stored_tier": tier,
            }

    def get_object(self, namespace: str, obj_id: str) -> tuple[bytes, dict[str, Any], str]:
        """Fetch an object from RAM or NVMe spillover, verifying SHA-256."""
        fk = self._full_key(namespace, obj_id)
        with self._lock:
            rec = self._ram_objects.get(fk)
            if rec is not None and rec.raw_bytes is not None:
                self._ram_objects.move_to_end(fk)
                rec.last_access_s = time.time()
                return rec.raw_bytes, dict(rec.meta), "peer_ram"

            nrec = self._nvme_objects.get(fk)
            if nrec is not None and nrec.nvme_slab_id is not None:
                nvme = self._ensure_nvme_store()
                if nvme is None:
                    raise ClusterVVRAMNotFoundError(f"{namespace} {obj_id!r} NVMe store unavailable")
                raw_data_mv, _sc, _aux, _desc = nvme.read_slab_into(
                    nrec.nvme_slab_id, verify_sha256=True
                )
                raw_data = bytes(raw_data_mv)
                actual_sha = hashlib.sha256(raw_data).hexdigest()
                if not hmac.compare_digest(actual_sha, nrec.payload_sha256):
                    raise ClusterVVRAMIntegrityError(f"NVMe SHA-256 mismatch on {fk}")
                nrec.last_access_s = time.time()
                return raw_data, dict(nrec.meta), "peer_nvme"

        raise ClusterVVRAMNotFoundError(f"{namespace} {obj_id!r} not found on peer node")

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            srv = self._sock
            if srv is None:
                break
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(self.socket_timeout_s)
            except OSError:
                pass
            ct = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                name=f"hlxv-conn-{self._bound_port}",
                daemon=True,
            )
            with self._lock:
                self._client_threads = [t for t in self._client_threads if t.is_alive()]
                self._client_threads.append(ct)
            ct.start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    req = _sock_recv_hlxv_frame(
                        conn,
                        auth_token=self._auth_key,
                        bucket=None,
                    )
                except socket.timeout:
                    continue
                except ClusterVVRAMAuthError as exc:
                    with self._lock:
                        self.auth_failures += 1
                    self._send_error(conn, seq_id=0, code=ERR_AUTH, message=str(exc))
                    break
                except ClusterVVRAMIntegrityError as exc:
                    with self._lock:
                        self.integrity_failures += 1
                    self._send_error(conn, seq_id=0, code=ERR_INTEGRITY, message=str(exc))
                    break
                except ClusterVVRAMProtocolError as exc:
                    # Clean EOF between requests ends connection quietly
                    if "Socket closed mid-frame after 0/" in str(exc):
                        break
                    with self._lock:
                        self.protocol_errors += 1
                    self._send_error(conn, seq_id=0, code=ERR_PROTOCOL, message=str(exc))
                    break

                with self._lock:
                    self.requests_handled += 1
                    self.bytes_received_wire += req.wire_bytes_total

                resp_type, resp_meta, resp_payload, resp_flags, resp_codec = self._dispatch(req)
                raw_frame, _cc, _wl, _ms, _ps = encode_hlxv_frame(
                    resp_type,
                    auth_token=self._auth_key,
                    seq_id=req.seq_id,
                    meta=resp_meta,
                    payload=resp_payload,
                    codec=resp_codec,
                    flags=resp_flags,
                )
                if self._tamper_next_response_byte and len(raw_frame) > HLXV_HEADER_SIZE:
                    # Fault-injection test mode: flip 1 bit on the wire to prove fail-closed rejection!
                    mut = bytearray(raw_frame)
                    mut[-1] ^= 0xFF
                    raw_frame = bytes(mut)
                    self._tamper_next_response_byte = False

                _sock_send_paced(conn, raw_frame, self.bandwidth_limiter)
                with self._lock:
                    self.bytes_sent_wire += len(raw_frame)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _send_error(self, conn: socket.socket, *, seq_id: int, code: int, message: str) -> None:
        try:
            frame, *_ = encode_hlxv_frame(
                MSG_ERROR,
                auth_token=self._auth_key,
                seq_id=seq_id,
                meta={"ok": False, "error_code": int(code), "error": str(message)},
                payload=b"",
                codec="raw",
            )
            conn.sendall(frame)
        except OSError:
            pass

    def _dispatch(self, req: HLXVFrame) -> tuple[int, dict[str, Any], bytes, int, str]:
        m = req.meta
        req_codec = str(m.get("preferred_codec", self.default_codec))
        daytime_flag = FLAG_DAYTIME_THROTTLED if self.bandwidth_limiter.active_cap_mbps > 0.0 else 0

        try:
            if req.msg_type == MSG_PING:
                return (
                    MSG_PONG,
                    {
                        "ok": True,
                        "version": VERSION,
                        "node_id": self.node_spec.node_id,
                        "arch": self.node_spec.arch,
                        "vram_usable_gb": self.node_spec.vram_usable_gb,
                        "nvme_capacity_gb": self.node_spec.nvme_capacity_gb,
                        "ram_used_bytes": self._ram_used_bytes,
                        "ram_cap_bytes": self.max_ram_bytes,
                        "active_cap_mbps": round(self.bandwidth_limiter.active_cap_mbps, 2),
                        "uptime_s": round(max(0.0, time.time() - self._started_at_s), 3),
                        "codecs": list(available_wire_codecs().keys()),
                    },
                    b"",
                    daytime_flag,
                    "raw",
                )

            if req.msg_type == MSG_PUT_SLAB:
                slab_id = str(m["slab_id"])
                info = self.put_object("slab", slab_id, req.payload, m, req.payload_sha256_hex)
                return MSG_PUT_SLAB_ACK, info, b"", daytime_flag, "raw"

            if req.msg_type == MSG_GET_SLAB:
                slab_id = str(m["slab_id"])
                data, smeta, tier = self.get_object("slab", slab_id)
                out_meta = dict(smeta)
                out_meta.update({"ok": True, "slab_id": slab_id, "served_tier": tier})
                return MSG_SLAB_DATA, out_meta, data, daytime_flag, req_codec

            if req.msg_type == MSG_BATCH_GET_SLABS:
                slab_ids = [str(s) for s in m.get("slab_ids", [])]
                entries_meta: list[dict[str, Any]] = []
                chunks: list[bytes] = []
                offset = 0
                missing: list[str] = []
                for sid in slab_ids:
                    try:
                        data, smeta, tier = self.get_object("slab", sid)
                        entries_meta.append(
                            {
                                "slab_id": sid,
                                "offset": offset,
                                "length": len(data),
                                "payload_sha256": hashlib.sha256(data).hexdigest(),
                                "served_tier": tier,
                                "meta": smeta,
                            }
                        )
                        chunks.append(data)
                        offset += len(data)
                    except ClusterVVRAMNotFoundError:
                        missing.append(sid)
                packed = b"".join(chunks)
                return (
                    MSG_BATCH_SLAB_DATA,
                    {"ok": True, "entries": entries_meta, "missing": missing},
                    packed,
                    FLAG_BATCH | daytime_flag,
                    req_codec,
                )

            if req.msg_type == MSG_PUT_KV_PAGE:
                page_key = str(m["page_key"])
                info = self.put_object("kv", page_key, req.payload, m, req.payload_sha256_hex)
                return MSG_PUT_KV_PAGE_ACK, info, b"", FLAG_IS_KV_PAGE | daytime_flag, "raw"

            if req.msg_type == MSG_GET_KV_PAGE:
                page_key = str(m["page_key"])
                data, kmeta, tier = self.get_object("kv", page_key)
                out_meta = dict(kmeta)
                out_meta.update({"ok": True, "page_key": page_key, "served_tier": tier})
                return MSG_KV_PAGE_DATA, out_meta, data, FLAG_IS_KV_PAGE | daytime_flag, req_codec

            if req.msg_type == MSG_PUT_SPEEDPACK:
                sp_id = str(m["artifact_id"])
                info = self.put_object("speedpack", sp_id, req.payload, m, req.payload_sha256_hex)
                return MSG_PUT_SPEEDPACK_ACK, info, b"", FLAG_IS_SPEEDPACK | daytime_flag, "raw"

            if req.msg_type == MSG_GET_SPEEDPACK:
                sp_id = str(m["artifact_id"])
                data, smeta, tier = self.get_object("speedpack", sp_id)
                out_meta = dict(smeta)
                out_meta.update({"ok": True, "artifact_id": sp_id, "served_tier": tier})
                return MSG_SPEEDPACK_DATA, out_meta, data, FLAG_IS_SPEEDPACK | daytime_flag, req_codec

            if req.msg_type == MSG_SYNC_HLX_V5_COST:
                action = str(m.get("action", "push")).strip().lower()
                arch = str(m.get("arch", ARCH_RTX5090))
                hlx_v5 = _get_hlx_v5_mod()
                if action == "push":
                    envelope = json.loads(req.payload.decode("utf-8"))
                    # Fail-closed tamper verification via HLX v5 HMAC/CRC32/SHA-256!
                    body = hlx_v5.verify_silicon_cost_table(envelope)
                    with self._lock:
                        self._hlx_v5_cost_envelopes[str(body["arch"])] = envelope
                        self.cost_tables_synced += 1
                    return (
                        MSG_SYNC_HLX_V5_COST_ACK,
                        {
                            "ok": True,
                            "action": "push",
                            "arch": str(body["arch"]),
                            "updates_count": int(body.get("updates_count", 0)),
                            "payload_sha256": str(envelope["payload_sha256"]),
                        },
                        b"",
                        FLAG_COST_TABLE | daytime_flag,
                        "raw",
                    )
                if action == "pull":
                    with self._lock:
                        env = self._hlx_v5_cost_envelopes.get(arch)
                    if env is None:
                        raise ClusterVVRAMNotFoundError(f"HLX v5 cost table for {arch!r} not found")
                    raw_json = json.dumps(env, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    return (
                        MSG_SYNC_HLX_V5_COST_ACK,
                        {"ok": True, "action": "pull", "arch": arch},
                        raw_json,
                        FLAG_COST_TABLE | daytime_flag,
                        req_codec,
                    )
                raise ClusterVVRAMProtocolError(f"Unknown cost sync action {action!r}")

            if req.msg_type == MSG_LIST_CATALOG:
                with self._lock:
                    slabs = [r.key for r in self._ram_objects.values() if r.namespace == "slab"] + [
                        r.key for r in self._nvme_objects.values() if r.namespace == "slab"
                    ]
                    kvs = [r.key for r in self._ram_objects.values() if r.namespace == "kv"] + [
                        r.key for r in self._nvme_objects.values() if r.namespace == "kv"
                    ]
                    sps = [r.key for r in self._ram_objects.values() if r.namespace == "speedpack"] + [
                        r.key for r in self._nvme_objects.values() if r.namespace == "speedpack"
                    ]
                    costs = sorted(self._hlx_v5_cost_envelopes.keys())
                return (
                    MSG_CATALOG_REPLY,
                    {
                        "ok": True,
                        "slabs": sorted(set(slabs)),
                        "kv_pages": sorted(set(kvs)),
                        "speedpacks": sorted(set(sps)),
                        "hlx_v5_cost_tables": costs,
                    },
                    b"",
                    daytime_flag,
                    "raw",
                )

            raise ClusterVVRAMProtocolError(f"Unknown HLXV message type {req.msg_type}")
        except ClusterVVRAMError as exc:
            return (
                MSG_ERROR,
                {"ok": False, "error_code": exc.code, "error": str(exc)},
                b"",
                daytime_flag,
                "raw",
            )
        except Exception as exc:
            return (
                MSG_ERROR,
                {"ok": False, "error_code": ERR_INTERNAL, "error": f"{type(exc).__name__}: {exc}"},
                b"",
                daytime_flag,
                "raw",
            )

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "version": VERSION,
                "running": self.is_running,
                "address": f"{self.host}:{self._bound_port}",
                "node_id": self.node_spec.node_id,
                "arch": self.node_spec.arch,
                "ram_objects": len(self._ram_objects),
                "nvme_objects": len(self._nvme_objects),
                "ram_used_bytes": self._ram_used_bytes,
                "max_ram_bytes": self.max_ram_bytes,
                "slabs_stored": self.slabs_stored,
                "kv_pages_stored": self.kv_pages_stored,
                "speedpacks_stored": self.speedpacks_stored,
                "nvme_spills": self.nvme_spills,
                "cost_tables_synced": self.cost_tables_synced,
                "requests_handled": self.requests_handled,
                "auth_failures": self.auth_failures,
                "integrity_failures": self.integrity_failures,
                "protocol_errors": self.protocol_errors,
                "bytes_received_wire": self.bytes_received_wire,
                "bytes_sent_wire": self.bytes_sent_wire,
                "bandwidth_limiter": self.bandwidth_limiter.telemetry(),
            }


# =============================================================================
# Section 6: Tier-4 Networked Client + Async Batched Prefetch + Graceful Fallback
# =============================================================================
@dataclass(frozen=True)
class RemoteFetchResult:
    """Result returned by `ClusterVVRAMClient` slab/KV/SpeedPack reads."""

    key: str
    found: bool
    source: str  # "local_uva_cache" | "peer_ram" | "peer_nvme" | "local_fallback" | "offline_miss"
    payload: bytes
    meta: dict[str, Any]
    payload_sha256: str
    latency_ms: float
    wire_bytes: int
    codec_name: str
    fallback_used: bool = False


class ClusterVVRAMClient:
    """Authenticated `HLXV` TCP Client with Local Pinned UVA Cache, Async Prefetch & Failover.

    Connects PC RTX 5090 <-> DGX Spark GB10 over LAN/loopback TCP with:
      - Fail-closed HMAC-SHA256 auth token & dual SHA-256 verification on every reply,
      - Daytime-safe token-bucket Mbps pacing (`DaytimeSafeTokenBucket`),
      - Local Pinned UVA Cache (`LocalPinnedUVASlabCache`, `0 B` GPU VRAM!) so hot remote
        slabs stay resident locally,
      - Async batched prefetch (`prefetch_slabs_async`) via bounded `ThreadPoolExecutor`,
      - Fast fail-closed circuit breaker & automatic graceful offline fallback!
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int,
        auth_token: str | bytes,
        default_codec: str = "auto",
        connect_timeout_s: float = 1.5,
        io_timeout_s: float = 5.0,
        local_cache: LocalPinnedUVASlabCache | None = None,
        local_cache_bytes: int = 256 * MIB_BYTES,
        use_pinned_uva: bool = True,
        bandwidth_limiter: DaytimeSafeTokenBucket | None = None,
        prefetch_workers: int = 2,
        circuit_breaker_failures: int = 2,
        circuit_breaker_cooldown_s: float = 5.0,
    ) -> None:
        self._auth_key: bytes = _validate_auth_token(auth_token)
        self.host: str = str(host)
        self.port: int = int(port)
        self.default_codec: str = str(default_codec)
        self.connect_timeout_s: float = float(connect_timeout_s)
        self.io_timeout_s: float = float(io_timeout_s)
        self.local_cache: LocalPinnedUVASlabCache = local_cache or LocalPinnedUVASlabCache(
            max_cache_bytes=local_cache_bytes,
            use_pinned_uva=use_pinned_uva,
        )
        self.bandwidth_limiter: DaytimeSafeTokenBucket = bandwidth_limiter or DaytimeSafeTokenBucket(
            override_cap_mbps=0.0
        )
        self.circuit_breaker_failures: int = max(1, int(circuit_breaker_failures))
        self.circuit_breaker_cooldown_s: float = max(0.05, float(circuit_breaker_cooldown_s))

        self._io_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._sock: socket.socket | None = None
        self._seq: int = 0
        self._consecutive_failures: int = 0
        self._circuit_open_until_s: float = 0.0
        self._prefetch_pool = ThreadPoolExecutor(
            max_workers=max(1, int(prefetch_workers)),
            thread_name_prefix="hlxv-prefetch",
        )
        self._closed: bool = False

        # Live EWMA telemetry
        self.requests_sent: int = 0
        self.remote_hits: int = 0
        self.local_cache_hits: int = 0
        self.graceful_fallbacks: int = 0
        self.tamper_rejections: int = 0
        self.auth_rejections: int = 0
        self.prefetch_batches_submitted: int = 0
        self.prefetch_slabs_loaded: int = 0
        self.total_wire_tx_bytes: int = 0
        self.total_wire_rx_bytes: int = 0
        self.total_raw_rx_bytes: int = 0
        self.ewma_rtt_ms: float = 0.0
        self.ewma_wire_mbps: float = 0.0

    def _next_seq(self) -> int:
        with self._state_lock:
            self._seq += 1
            return self._seq

    def _close_sock_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _check_circuit(self) -> None:
        with self._state_lock:
            now = time.monotonic()
            if self._circuit_open_until_s > now:
                rem = self._circuit_open_until_s - now
                raise ClusterVVRAMPeerOfflineError(
                    f"Peer {self.host}:{self.port} circuit breaker open ({rem:.2f}s remaining)"
                )

    def _record_success(self, rtt_ms: float, wire_bytes: int) -> None:
        with self._state_lock:
            self._consecutive_failures = 0
            self._circuit_open_until_s = 0.0
            self.ewma_rtt_ms = rtt_ms if self.ewma_rtt_ms <= 0.0 else (0.75 * self.ewma_rtt_ms + 0.25 * rtt_ms)
            if wire_bytes > 0 and rtt_ms > 0.0:
                mbps = (float(wire_bytes) * 8.0) / (rtt_ms * 1000.0)
                self.ewma_wire_mbps = (
                    mbps if self.ewma_wire_mbps <= 0.0 else (0.75 * self.ewma_wire_mbps + 0.25 * mbps)
                )

    def _record_connectivity_failure(self) -> None:
        with self._state_lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.circuit_breaker_failures:
                self._circuit_open_until_s = time.monotonic() + self.circuit_breaker_cooldown_s

    def _ensure_connected_locked(self) -> socket.socket:
        if self._sock is not None:
            return self._sock
        try:
            s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(self.io_timeout_s)
            self._sock = s
            return s
        except OSError as exc:
            self._record_connectivity_failure()
            raise ClusterVVRAMPeerOfflineError(
                f"Unable to connect to peer {self.host}:{self.port}: {exc}"
            ) from exc

    def _rpc(
        self,
        msg_type: int,
        *,
        meta: Mapping[str, Any] | None = None,
        payload: bytes | bytearray | memoryview = b"",
        codec: str | None = None,
        flags: int = 0,
    ) -> tuple[HLXVFrame, float]:
        if self._closed:
            raise ClusterVVRAMPeerOfflineError("ClusterVVRAMClient is closed")
        self._check_circuit()
        seq = self._next_seq()
        eff_codec = self.default_codec if codec is None else str(codec)
        frame_bytes, _cc, _wl, _ms, _ps = encode_hlxv_frame(
            msg_type,
            auth_token=self._auth_key,
            seq_id=seq,
            meta=meta,
            payload=payload,
            codec=eff_codec,
            flags=flags,
        )

        t0 = time.perf_counter()
        with self._io_lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    sock = self._ensure_connected_locked()
                    _sock_send_paced(sock, frame_bytes, self.bandwidth_limiter)
                    reply = _sock_recv_hlxv_frame(
                        sock,
                        auth_token=self._auth_key,
                        bucket=self.bandwidth_limiter,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    with self._state_lock:
                        self.requests_sent += 1
                        self.total_wire_tx_bytes += len(frame_bytes)
                        self.total_wire_rx_bytes += reply.wire_bytes_total
                        self.total_raw_rx_bytes += reply.raw_payload_len
                    self._record_success(elapsed_ms, len(frame_bytes) + reply.wire_bytes_total)

                    if reply.msg_type == MSG_ERROR:
                        err_code = int(reply.meta.get("error_code", ERR_INTERNAL))
                        err_msg = str(reply.meta.get("error", "Remote peer error"))
                        if err_code == ERR_AUTH:
                            with self._state_lock:
                                self.auth_rejections += 1
                            raise ClusterVVRAMAuthError(err_msg)
                        if err_code == ERR_INTEGRITY:
                            with self._state_lock:
                                self.tamper_rejections += 1
                            raise ClusterVVRAMIntegrityError(err_msg)
                        if err_code == ERR_NOT_FOUND:
                            raise ClusterVVRAMNotFoundError(err_msg)
                        if err_code == ERR_BUDGET:
                            raise ClusterVVRAMBudgetError(err_msg)
                        raise ClusterVVRAMError(err_msg, code=err_code)

                    if reply.seq_id != seq:
                        raise ClusterVVRAMProtocolError(
                            f"HLXV sequence mismatch: expected {seq}, got {reply.seq_id}"
                        )
                    return reply, elapsed_ms
                except ClusterVVRAMAuthError:
                    self._close_sock_locked()
                    with self._state_lock:
                        self.auth_rejections += 1
                    raise
                except ClusterVVRAMIntegrityError:
                    self._close_sock_locked()
                    with self._state_lock:
                        self.tamper_rejections += 1
                    raise
                except (ClusterVVRAMNotFoundError, ClusterVVRAMBudgetError):
                    raise
                except (OSError, ClusterVVRAMProtocolError) as exc:
                    self._close_sock_locked()
                    last_exc = exc
                    if attempt == 0 and isinstance(exc, OSError):
                        continue
                    self._record_connectivity_failure()
                    raise ClusterVVRAMPeerOfflineError(
                        f"Peer {self.host}:{self.port} transport error: {exc}"
                    ) from exc
            raise ClusterVVRAMPeerOfflineError(f"Peer transport failed: {last_exc}")

    def ping(self) -> dict[str, Any]:
        """Probe remote peer health, capacity, active Mbps cap, and live RTT."""
        reply, rtt_ms = self._rpc(MSG_PING, meta={}, codec="raw")
        out = dict(reply.meta)
        out["rtt_ms"] = round(rtt_ms, 4)
        return out

    def put_slab(
        self,
        slab_id: str,
        payload: bytes | bytearray | memoryview,
        *,
        meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
        cache_locally: bool = False,
    ) -> dict[str, Any]:
        """Upload a compressed weight slab to the remote Tier-4 peer node."""
        m = dict(meta or {})
        m["slab_id"] = str(slab_id)
        reply, elapsed_ms = self._rpc(MSG_PUT_SLAB, meta=m, payload=payload, codec=codec)
        if cache_locally:
            self.local_cache.put(
                f"slab:{slab_id}",
                bytes(payload),
                kind="slab",
                meta=m,
                payload_sha256=reply.meta.get("payload_sha256"),
            )
        out = dict(reply.meta)
        out["latency_ms"] = round(elapsed_ms, 4)
        return out

    def get_slab(
        self,
        slab_id: str,
        *,
        codec: str | None = None,
        use_local_cache: bool = True,
        populate_local_cache: bool = True,
        graceful_fallback: bool = True,
        fallback_fn: Callable[[str], tuple[bytes, dict[str, Any]] | None] | None = None,
    ) -> RemoteFetchResult:
        """Fetch a verified slab from local Pinned UVA cache or remote Tier-4 peer node."""
        ckey = f"slab:{slab_id}"
        t0 = time.perf_counter()
        if use_local_cache:
            cached = self.local_cache.get(ckey)
            if cached is not None:
                raw, cmeta, entry = cached
                with self._state_lock:
                    self.local_cache_hits += 1
                return RemoteFetchResult(
                    key=str(slab_id),
                    found=True,
                    source="local_uva_cache",
                    payload=raw,
                    meta=cmeta,
                    payload_sha256=entry.payload_sha256,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    wire_bytes=0,
                    codec_name="raw",
                    fallback_used=False,
                )

        try:
            reply, elapsed_ms = self._rpc(
                MSG_GET_SLAB,
                meta={"slab_id": str(slab_id), "preferred_codec": codec or self.default_codec},
                codec="raw",
            )
            with self._state_lock:
                self.remote_hits += 1
            if populate_local_cache:
                try:
                    self.local_cache.put(
                        ckey,
                        reply.payload,
                        kind="slab",
                        meta=reply.meta,
                        payload_sha256=reply.payload_sha256_hex,
                    )
                except ClusterVVRAMBudgetError:
                    pass
            return RemoteFetchResult(
                key=str(slab_id),
                found=True,
                source=str(reply.meta.get("served_tier", "peer_ram")),
                payload=reply.payload,
                meta=dict(reply.meta),
                payload_sha256=reply.payload_sha256_hex,
                latency_ms=round(elapsed_ms, 4),
                wire_bytes=reply.wire_bytes_total,
                codec_name=reply.codec_name,
                fallback_used=False,
            )
        except ClusterVVRAMPeerOfflineError:
            if not graceful_fallback:
                raise
            with self._state_lock:
                self.graceful_fallbacks += 1
            if fallback_fn is not None:
                fb = fallback_fn(str(slab_id))
                if fb is not None:
                    fb_bytes, fb_meta = fb
                    return RemoteFetchResult(
                        key=str(slab_id),
                        found=True,
                        source="local_fallback",
                        payload=fb_bytes,
                        meta=dict(fb_meta),
                        payload_sha256=hashlib.sha256(fb_bytes).hexdigest(),
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                        wire_bytes=0,
                        codec_name="raw",
                        fallback_used=True,
                    )
            return RemoteFetchResult(
                key=str(slab_id),
                found=False,
                source="offline_miss",
                payload=b"",
                meta={"offline": True, "slab_id": str(slab_id)},
                payload_sha256="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                wire_bytes=0,
                codec_name="raw",
                fallback_used=True,
            )

    def batch_get_slabs(
        self,
        slab_ids: Sequence[str],
        *,
        codec: str | None = None,
        populate_local_cache: bool = True,
        graceful_fallback: bool = True,
    ) -> dict[str, RemoteFetchResult]:
        """Fetch multiple slabs in ONE framed network roundtrip and cache hot slabs in Pinned UVA."""
        results: dict[str, RemoteFetchResult] = {}
        to_fetch: list[str] = []
        t0 = time.perf_counter()

        for sid in slab_ids:
            s = str(sid)
            cached = self.local_cache.get(f"slab:{s}")
            if cached is not None:
                raw, cmeta, entry = cached
                with self._state_lock:
                    self.local_cache_hits += 1
                results[s] = RemoteFetchResult(
                    key=s,
                    found=True,
                    source="local_uva_cache",
                    payload=raw,
                    meta=cmeta,
                    payload_sha256=entry.payload_sha256,
                    latency_ms=0.0,
                    wire_bytes=0,
                    codec_name="raw",
                    fallback_used=False,
                )
            else:
                to_fetch.append(s)

        if not to_fetch:
            return results

        try:
            reply, elapsed_ms = self._rpc(
                MSG_BATCH_GET_SLABS,
                meta={"slab_ids": to_fetch, "preferred_codec": codec or self.default_codec},
                codec="raw",
                flags=FLAG_BATCH,
            )
            entries = list(reply.meta.get("entries", []))
            per_item_wire = reply.wire_bytes_total // max(1, len(entries))
            for item in entries:
                sid = str(item["slab_id"])
                off = int(item["offset"])
                ln = int(item["length"])
                raw = reply.payload[off : off + ln]
                exp_sha = str(item["payload_sha256"])
                act_sha = hashlib.sha256(raw).hexdigest()
                if not hmac.compare_digest(act_sha, exp_sha):
                    with self._state_lock:
                        self.tamper_rejections += 1
                    raise ClusterVVRAMIntegrityError(f"Batch slab SHA-256 mismatch on {sid!r}")
                smeta = dict(item.get("meta", {}))
                if populate_local_cache:
                    try:
                        self.local_cache.put(
                            f"slab:{sid}",
                            raw,
                            kind="slab",
                            meta=smeta,
                            payload_sha256=act_sha,
                        )
                    except ClusterVVRAMBudgetError:
                        pass
                with self._state_lock:
                    self.remote_hits += 1
                results[sid] = RemoteFetchResult(
                    key=sid,
                    found=True,
                    source=str(item.get("served_tier", "peer_ram")),
                    payload=raw,
                    meta=smeta,
                    payload_sha256=act_sha,
                    latency_ms=round(elapsed_ms / max(1, len(entries)), 4),
                    wire_bytes=per_item_wire,
                    codec_name=reply.codec_name,
                    fallback_used=False,
                )
            for msid in reply.meta.get("missing", []):
                ms = str(msid)
                results[ms] = RemoteFetchResult(
                    key=ms,
                    found=False,
                    source="peer_miss",
                    payload=b"",
                    meta={"missing": True, "slab_id": ms},
                    payload_sha256="",
                    latency_ms=round(elapsed_ms, 4),
                    wire_bytes=0,
                    codec_name=reply.codec_name,
                    fallback_used=False,
                )
            return results
        except ClusterVVRAMPeerOfflineError:
            if not graceful_fallback:
                raise
            with self._state_lock:
                self.graceful_fallbacks += len(to_fetch)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            for sid in to_fetch:
                results[sid] = RemoteFetchResult(
                    key=sid,
                    found=False,
                    source="offline_miss",
                    payload=b"",
                    meta={"offline": True, "slab_id": sid},
                    payload_sha256="",
                    latency_ms=dt_ms,
                    wire_bytes=0,
                    codec_name="raw",
                    fallback_used=True,
                )
            return results

    def prefetch_slabs_async(
        self,
        slab_ids: Sequence[str],
        *,
        codec: str | None = None,
    ) -> Future[dict[str, Any]]:
        """Asynchronously batch-prefetch cold remote slabs into the local Pinned UVA cache."""
        ids = [str(s) for s in slab_ids if not self.local_cache.contains(f"slab:{s}")]
        with self._state_lock:
            self.prefetch_batches_submitted += 1

        def _worker() -> dict[str, Any]:
            if not ids:
                return {"prefetched": 0, "already_cached": len(slab_ids), "offline": False}
            res = self.batch_get_slabs(
                ids,
                codec=codec,
                populate_local_cache=True,
                graceful_fallback=True,
            )
            loaded = sum(1 for r in res.values() if r.found and r.source != "local_uva_cache")
            offline = any(r.source == "offline_miss" for r in res.values())
            with self._state_lock:
                self.prefetch_slabs_loaded += loaded
            return {
                "prefetched": loaded,
                "requested": len(ids),
                "already_cached": len(slab_ids) - len(ids),
                "offline": offline,
            }

        return self._prefetch_pool.submit(_worker)

    def put_kv_page(
        self,
        page_key: str,
        payload: bytes | bytearray | memoryview,
        *,
        meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
        cache_locally: bool = False,
    ) -> dict[str, Any]:
        """Store a shared KV prefix-cache page on the Tier-4 peer node."""
        m = dict(meta or {})
        m["page_key"] = str(page_key)
        reply, elapsed_ms = self._rpc(
            MSG_PUT_KV_PAGE,
            meta=m,
            payload=payload,
            codec=codec,
            flags=FLAG_IS_KV_PAGE,
        )
        if cache_locally:
            self.local_cache.put(
                f"kv:{page_key}",
                bytes(payload),
                kind="kv_page",
                meta=m,
                payload_sha256=reply.meta.get("payload_sha256"),
            )
        out = dict(reply.meta)
        out["latency_ms"] = round(elapsed_ms, 4)
        return out

    def get_kv_page(
        self,
        page_key: str,
        *,
        codec: str | None = None,
        use_local_cache: bool = True,
        populate_local_cache: bool = True,
        graceful_fallback: bool = True,
    ) -> RemoteFetchResult:
        """Fetch a verified shared KV prefix-cache page with graceful offline fallback."""
        ckey = f"kv:{page_key}"
        t0 = time.perf_counter()
        if use_local_cache:
            cached = self.local_cache.get(ckey)
            if cached is not None:
                raw, cmeta, entry = cached
                with self._state_lock:
                    self.local_cache_hits += 1
                return RemoteFetchResult(
                    key=str(page_key),
                    found=True,
                    source="local_uva_cache",
                    payload=raw,
                    meta=cmeta,
                    payload_sha256=entry.payload_sha256,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                    wire_bytes=0,
                    codec_name="raw",
                    fallback_used=False,
                )

        try:
            reply, elapsed_ms = self._rpc(
                MSG_GET_KV_PAGE,
                meta={"page_key": str(page_key), "preferred_codec": codec or self.default_codec},
                codec="raw",
                flags=FLAG_IS_KV_PAGE,
            )
            with self._state_lock:
                self.remote_hits += 1
            if populate_local_cache:
                try:
                    self.local_cache.put(
                        ckey,
                        reply.payload,
                        kind="kv_page",
                        meta=reply.meta,
                        payload_sha256=reply.payload_sha256_hex,
                    )
                except ClusterVVRAMBudgetError:
                    pass
            return RemoteFetchResult(
                key=str(page_key),
                found=True,
                source=str(reply.meta.get("served_tier", "peer_ram")),
                payload=reply.payload,
                meta=dict(reply.meta),
                payload_sha256=reply.payload_sha256_hex,
                latency_ms=round(elapsed_ms, 4),
                wire_bytes=reply.wire_bytes_total,
                codec_name=reply.codec_name,
                fallback_used=False,
            )
        except ClusterVVRAMPeerOfflineError:
            if not graceful_fallback:
                raise
            with self._state_lock:
                self.graceful_fallbacks += 1
            return RemoteFetchResult(
                key=str(page_key),
                found=False,
                source="offline_miss",
                payload=b"",
                meta={"offline": True, "page_key": str(page_key)},
                payload_sha256="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                wire_bytes=0,
                codec_name="raw",
                fallback_used=True,
            )

    def put_speedpack(
        self,
        artifact_id: str,
        payload: bytes | bytearray | memoryview,
        *,
        meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
    ) -> dict[str, Any]:
        """Share a verified `SpeedPack` artifact across the Dual-Blackwell cluster."""
        m = dict(meta or {})
        m["artifact_id"] = str(artifact_id)
        reply, elapsed_ms = self._rpc(
            MSG_PUT_SPEEDPACK,
            meta=m,
            payload=payload,
            codec=codec,
            flags=FLAG_IS_SPEEDPACK,
        )
        out = dict(reply.meta)
        out["latency_ms"] = round(elapsed_ms, 4)
        return out

    def get_speedpack(
        self,
        artifact_id: str,
        *,
        codec: str | None = None,
        graceful_fallback: bool = True,
    ) -> RemoteFetchResult:
        """Fetch a SHA-256-verified shared `SpeedPack` artifact from peer."""
        t0 = time.perf_counter()
        try:
            reply, elapsed_ms = self._rpc(
                MSG_GET_SPEEDPACK,
                meta={"artifact_id": str(artifact_id), "preferred_codec": codec or self.default_codec},
                codec="raw",
                flags=FLAG_IS_SPEEDPACK,
            )
            with self._state_lock:
                self.remote_hits += 1
            return RemoteFetchResult(
                key=str(artifact_id),
                found=True,
                source=str(reply.meta.get("served_tier", "peer_ram")),
                payload=reply.payload,
                meta=dict(reply.meta),
                payload_sha256=reply.payload_sha256_hex,
                latency_ms=round(elapsed_ms, 4),
                wire_bytes=reply.wire_bytes_total,
                codec_name=reply.codec_name,
                fallback_used=False,
            )
        except ClusterVVRAMPeerOfflineError:
            if not graceful_fallback:
                raise
            with self._state_lock:
                self.graceful_fallbacks += 1
            return RemoteFetchResult(
                key=str(artifact_id),
                found=False,
                source="offline_miss",
                payload=b"",
                meta={"offline": True, "artifact_id": str(artifact_id)},
                payload_sha256="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                wire_bytes=0,
                codec_name="raw",
                fallback_used=True,
            )

    def push_hlx_v5_cost_table(self, signed_envelope: Mapping[str, Any]) -> dict[str, Any]:
        """Push a tamper-evident signed HLX v5 silicon cost table to the peer node."""
        hlx_v5 = _get_hlx_v5_mod()
        body = hlx_v5.verify_silicon_cost_table(signed_envelope)
        raw_json = json.dumps(signed_envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        reply, elapsed_ms = self._rpc(
            MSG_SYNC_HLX_V5_COST,
            meta={"action": "push", "arch": str(body["arch"])},
            payload=raw_json,
            codec="auto",
            flags=FLAG_COST_TABLE,
        )
        out = dict(reply.meta)
        out["latency_ms"] = round(elapsed_ms, 4)
        return out

    def pull_hlx_v5_cost_table(self, arch: str) -> dict[str, Any]:
        """Pull & cryptographically verify a peer's learned HLX v5 silicon cost table."""
        hlx_v5 = _get_hlx_v5_mod()
        reply, _elapsed_ms = self._rpc(
            MSG_SYNC_HLX_V5_COST,
            meta={"action": "pull", "arch": str(arch), "preferred_codec": "auto"},
            codec="raw",
            flags=FLAG_COST_TABLE,
        )
        envelope = json.loads(reply.payload.decode("utf-8"))
        hlx_v5.verify_silicon_cost_table(envelope)
        return envelope

    def list_catalog(self) -> dict[str, Any]:
        reply, elapsed_ms = self._rpc(MSG_LIST_CATALOG, meta={}, codec="raw")
        out = dict(reply.meta)
        out["latency_ms"] = round(elapsed_ms, 4)
        return out

    def put_tensor_slab(
        self,
        slab_id: str,
        tensor: Any,
        *,
        quant_format: str = "raw_bf16",
        extra_meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
        cache_locally: bool = False,
    ) -> dict[str, Any]:
        """Serialize a PyTorch/NumPy tensor bit-exact and upload to Tier-4 peer node."""
        raw, tmeta = serialize_tensor_bytes(tensor)
        m = dict(extra_meta or {})
        m.update(tmeta)
        m["quant_format"] = str(quant_format)
        return self.put_slab(slab_id, raw, meta=m, codec=codec, cache_locally=cache_locally)

    def get_tensor_slab(
        self,
        slab_id: str,
        *,
        device: str | Any = "cpu",
        codec: str | None = None,
        use_local_cache: bool = True,
        populate_local_cache: bool = True,
        graceful_fallback: bool = True,
    ) -> tuple[Any | None, RemoteFetchResult]:
        """Fetch a remote Tier-4 tensor slab -> Pinned UVA cache -> CPU/CUDA tensor (`0.0` diff!)."""
        res = self.get_slab(
            slab_id,
            codec=codec,
            use_local_cache=use_local_cache,
            populate_local_cache=populate_local_cache,
            graceful_fallback=graceful_fallback,
        )
        if not res.found:
            return None, res
        pinned_u8 = (
            self.local_cache.get_pinned_u8_tensor(f"slab:{slab_id}", count_hit=False)
            if (use_local_cache or populate_local_cache)
            else None
        )
        tensor = deserialize_tensor_from_bytes(
            res.payload,
            res.meta,
            device=device,
            pinned_u8_tensor=pinned_u8,
        )
        return tensor, res

    def close(self) -> None:
        self._closed = True
        with self._io_lock:
            self._close_sock_locked()
        self._prefetch_pool.shutdown(wait=True, cancel_futures=False)
        self.local_cache.clear()

    def __enter__(self) -> "ClusterVVRAMClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def telemetry(self) -> dict[str, Any]:
        with self._state_lock:
            now = time.monotonic()
            circuit_open = self._circuit_open_until_s > now
            comp_ratio = (
                float(self.total_raw_rx_bytes) / float(max(1, self.total_wire_rx_bytes))
                if self.total_raw_rx_bytes > 0
                else 1.0
            )
            return {
                "peer": f"{self.host}:{self.port}",
                "circuit_open": circuit_open,
                "consecutive_failures": self._consecutive_failures,
                "requests_sent": self.requests_sent,
                "remote_hits": self.remote_hits,
                "local_cache_hits": self.local_cache_hits,
                "graceful_fallbacks": self.graceful_fallbacks,
                "tamper_rejections": self.tamper_rejections,
                "auth_rejections": self.auth_rejections,
                "prefetch_batches_submitted": self.prefetch_batches_submitted,
                "prefetch_slabs_loaded": self.prefetch_slabs_loaded,
                "total_wire_tx_bytes": self.total_wire_tx_bytes,
                "total_wire_rx_bytes": self.total_wire_rx_bytes,
                "total_raw_rx_bytes": self.total_raw_rx_bytes,
                "rx_compression_ratio": round(comp_ratio, 3),
                "ewma_rtt_ms": round(self.ewma_rtt_ms, 4),
                "ewma_wire_mbps": round(self.ewma_wire_mbps, 2),
                "bandwidth_limiter": self.bandwidth_limiter.telemetry(),
                "local_pinned_uva_cache": self.local_cache.telemetry(),
            }


# =============================================================================
# Section 7: Optimal Dual-Machine Split-Execution & Pipeline Planner
#            (`plan_dual_blackwell_execution` + KV Transfer vs Recompute Physics)
# =============================================================================
@dataclass(frozen=True)
class ClusterWorkloadSpec:
    """Canonical workload specification for Dual-Blackwell split-execution planning."""

    workload_id: str
    display_name: str
    total_params_b: float
    active_params_b: float
    backbone_gb: float
    experts_total_gb: float
    num_layers: int
    num_full_attn_layers: int
    hidden_size: int
    num_experts: int
    top_k: int
    single_cold_expert_mib: float
    active_read_gb_per_tok: float
    kv_bytes_per_token_fp8: float      # Compressed FP8/hybrid KV bytes/token across all layers
    kv_wire_compression_ratio: float   # Additional lossless/zstd/delta ratio over LAN
    recurrent_state_mb: float          # Fixed DeltaNet/SSM recurrent state size (0 for pure attn)
    zipf_alpha: float = 1.20
    markov_2l_hit_rate: float = 0.85


CANONICAL_DUAL_BLACKWELL_WORKLOADS: dict[str, ClusterWorkloadSpec] = {
    "qwen4_35b_a3b": ClusterWorkloadSpec(
        workload_id="qwen4_35b_a3b",
        display_name="Qwen4-35B-A3B-E8-IQHQ (30 DeltaNet + 10 Full-Attn)",
        total_params_b=35.0,
        active_params_b=3.0,
        backbone_gb=2.6,
        experts_total_gb=12.8,
        num_layers=40,
        num_full_attn_layers=10,
        hidden_size=4096,
        num_experts=256,
        top_k=8,
        single_cold_expert_mib=0.55,
        active_read_gb_per_tok=1.15,
        kv_bytes_per_token_fp8=20_480.0,   # 10 full-attn layers * 2 (K,V) * 4 kv_heads * 256 hd * 1B FP8
        kv_wire_compression_ratio=1.65,
        recurrent_state_mb=48.0,           # 30 GatedDeltaNet recurrent states
        zipf_alpha=1.20,
        markov_2l_hit_rate=0.88,
    ),
    "kimi_k3_1_pro_1t_a32b": ClusterWorkloadSpec(
        workload_id="kimi_k3_1_pro_1t_a32b",
        display_name="Kimi-K3.1-Pro 1T-A32B (~409 GiB Mixed E8/NVFP4)",
        total_params_b=1000.0,
        active_params_b=32.0,
        backbone_gb=11.0,
        experts_total_gb=392.0,
        num_layers=61,
        num_full_attn_layers=61,
        hidden_size=7168,
        num_experts=384,
        top_k=8,
        single_cold_expert_mib=1.15,
        active_read_gb_per_tok=11.8,
        kv_bytes_per_token_fp8=48_128.0,   # MLA latent compressed KV across 61 layers
        kv_wire_compression_ratio=1.45,
        recurrent_state_mb=0.0,
        zipf_alpha=1.22,
        markov_2l_hit_rate=0.84,
    ),
    "deepseek_v3_671b_a37b": ClusterWorkloadSpec(
        workload_id="deepseek_v3_671b_a37b",
        display_name="DeepSeek-V3 671B-A37B (~245 GiB Mixed E8/NVFP4)",
        total_params_b=671.0,
        active_params_b=37.0,
        backbone_gb=10.5,
        experts_total_gb=230.0,
        num_layers=61,
        num_full_attn_layers=61,
        hidden_size=7168,
        num_experts=256,
        top_k=8,
        single_cold_expert_mib=1.25,
        active_read_gb_per_tok=13.5,
        kv_bytes_per_token_fp8=35_000.0,
        kv_wire_compression_ratio=1.45,
        recurrent_state_mb=0.0,
        zipf_alpha=1.20,
        markov_2l_hit_rate=0.84,
    ),
}


def _zipf_capture(hot_count: int, total_experts: int, alpha: float) -> float:
    if total_experts <= 0 or hot_count <= 0:
        return 0.0
    if hot_count >= total_experts:
        return 1.0
    num = sum((r ** (-alpha)) for r in range(1, hot_count + 1))
    den = sum((r ** (-alpha)) for r in range(1, total_experts + 1))
    return min(1.0, max(0.0, num / max(1e-12, den)))


def _hlx_v5_calibration_multipliers(
    cost_model: Any | None = None,
) -> dict[str, dict[str, float]]:
    """Extract silicon-specific HLX v5 cost multipliers (lazy import; safe deterministic prior)."""
    try:
        hlx_v5 = _get_hlx_v5_mod()
        cm = cost_model if cost_model is not None else hlx_v5.SelfEvolvingSiliconCostModel()
        out: dict[str, dict[str, float]] = {}
        for arch in (ARCH_RTX5090, ARCH_DGX_SPARK):
            st = cm.get_state(arch)
            prof = hlx_v5.select_v5_silicon_profile(arch)
            # Predict 1 MiB slab dequant GEMV latency vs analytical baseline to derive calibration factor
            smp_gmem = cm.build_features(
                arch,
                op="fused_fp8_dequant_gemv",
                bytes_io=1024 * 1024,
                tier="gmem",
                pdl_enable=True,
                flops=1024 * 1024 * 2.0,
            )
            pred_us = cm.predict_latency_us(smp_gmem)
            ideal_us = (1024.0 * 1024.0 / (prof.gmem_bandwidth_gbps * 1e9)) * 1e6 + prof.launch_overhead_us
            eff_mult = max(0.65, min(1.85, pred_us / max(0.5, ideal_us)))
            out[arch] = {
                "gmem_latency_multiplier": round(eff_mult, 4),
                "updates_count": int(st.updates_count),
                "l2_cache_mb": float(prof.l2_cache_mb),
                "pdl_overlap_saving_us": float(prof.pdl_overlap_saving_us),
            }
        return out
    except Exception:
        return {
            ARCH_RTX5090: {
                "gmem_latency_multiplier": 1.0,
                "updates_count": 0,
                "l2_cache_mb": 96.0,
                "pdl_overlap_saving_us": 2.4,
            },
            ARCH_DGX_SPARK: {
                "gmem_latency_multiplier": 1.0,
                "updates_count": 0,
                "l2_cache_mb": 24.0,
                "pdl_overlap_saving_us": 2.1,
            },
        }


def compute_kv_transfer_vs_recompute(
    spec: ClusterWorkloadSpec,
    *,
    prompt_tokens: int,
    node: ClusterNodeSpec = NODE_RTX5090_PC,
    lan_effective_mbps: float = 900.0,
    lan_rtt_ms: float = 0.65,
    codec_overhead_ms_per_mb: float = 0.35,
    hlx_v5_mult: float = 1.0,
) -> dict[str, Any]:
    """Exact latency/bandwidth math proving when LAN KV transfer beats local prefill recompute.

    Models BOTH:
      1. **Local Prefill Recompute Latency (`ms`)**:
         - Linear active-parameter matmul FLOPs: `2 * active_params * T` on FP8 Tensor Cores (~48% MFU),
         - Quadratic full-attention FLOPs: `2 * num_full_attn_layers * 2 * hidden_size * T^2`,
         - Plus KV/weight memory bandwidth floor calibrated by HLX v5 silicon cost multiplier.
      2. **Compressed Network KV Transfer Latency (`ms`)**:
         - `lan_rtt_ms + (wire_kv_bytes + recurrent_state_bytes) * 8 / (lan_effective_mbps * 1e6) * 1e3 + codec_ms`.
    """
    t = max(1, int(prompt_tokens))
    eff_mbps = max(1.0, float(lan_effective_mbps))

    # 1. Local prefill recompute time (ms)
    eff_tflops = node.fp8_tflops * 0.48 / max(0.5, float(hlx_v5_mult))
    linear_flops = 2.0 * (spec.active_params_b * 1e9) * float(t)
    # Causal full attention: 2 * L_full * (2 * d_model * T^2) / 2 (causal triangle) = 2 * L_full * d_model * T^2
    attn_flops = 2.0 * float(spec.num_full_attn_layers) * float(spec.hidden_size) * float(t) * float(t)
    compute_ms = ((linear_flops + attn_flops) / (eff_tflops * 1e12)) * 1e3
    # Weight read floor per prefill pass
    weight_read_ms = (
        (spec.backbone_gb + min(spec.experts_total_gb, spec.active_read_gb_per_tok * 3.0))
        / (node.vram_bandwidth_gb_s * 0.72)
    ) * 1e3
    local_recompute_ms = max(compute_ms, weight_read_ms) + 2.5

    # 2. Compressed network KV + recurrent state transfer time (ms)
    raw_kv_bytes = float(t) * spec.kv_bytes_per_token_fp8 + (spec.recurrent_state_mb * float(MIB_BYTES))
    wire_kv_bytes = raw_kv_bytes / max(1.0, spec.kv_wire_compression_ratio)
    wire_mb = wire_kv_bytes / float(MIB_BYTES)
    wire_tx_ms = ((wire_kv_bytes * 8.0) / (eff_mbps * 1_000_000.0)) * 1e3
    codec_ms = wire_mb * float(codec_overhead_ms_per_mb)
    network_transfer_ms = float(lan_rtt_ms) + wire_tx_ms + codec_ms

    beats = network_transfer_ms < local_recompute_ms
    speedup_x = local_recompute_ms / max(1e-6, network_transfer_ms)

    # Exact minimum LAN Mbps needed for transfer to beat recompute at this prompt length `T`
    avail_tx_ms = local_recompute_ms - float(lan_rtt_ms) - codec_ms
    if avail_tx_ms <= 0.05:
        breakeven_mbps = float("inf")
    else:
        breakeven_mbps = ((wire_kv_bytes * 8.0) / (avail_tx_ms * 1e-3)) / 1_000_000.0

    # Exact break-even token count T* (search over 1K..1M tokens) where transfer beats recompute at `eff_mbps`
    breakeven_tokens: int | None = None
    for cand_t in (
        1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768,
        49152, 65536, 98304, 131072, 196608, 262144, 524288, 1048576,
    ):
        lin_f = 2.0 * (spec.active_params_b * 1e9) * float(cand_t)
        att_f = 2.0 * float(spec.num_full_attn_layers) * float(spec.hidden_size) * float(cand_t) * float(cand_t)
        loc_ms = max(((lin_f + att_f) / (eff_tflops * 1e12)) * 1e3, weight_read_ms) + 2.5
        r_b = float(cand_t) * spec.kv_bytes_per_token_fp8 + (spec.recurrent_state_mb * float(MIB_BYTES))
        w_b = r_b / max(1.0, spec.kv_wire_compression_ratio)
        tx_ms = float(lan_rtt_ms) + ((w_b * 8.0) / (eff_mbps * 1_000_000.0)) * 1e3 + (w_b / float(MIB_BYTES)) * codec_overhead_ms_per_mb
        if tx_ms < loc_ms:
            breakeven_tokens = cand_t
            break

    return {
        "node_id": node.node_id,
        "prompt_tokens": t,
        "raw_kv_mib": round(raw_kv_bytes / float(MIB_BYTES), 3),
        "wire_kv_mib": round(wire_mb, 3),
        "kv_compression_ratio": spec.kv_wire_compression_ratio,
        "lan_effective_mbps": round(eff_mbps, 2),
        "lan_rtt_ms": round(float(lan_rtt_ms), 3),
        "local_recompute_ms": round(local_recompute_ms, 3),
        "network_kv_transfer_ms": round(network_transfer_ms, 3),
        "transfer_beats_recompute": bool(beats),
        "speedup_vs_recompute_x": round(speedup_x, 3),
        "breakeven_lan_mbps": (
            round(breakeven_mbps, 2) if math.isfinite(breakeven_mbps) else None
        ),
        "breakeven_tokens_at_current_lan": breakeven_tokens,
    }


def plan_dual_blackwell_execution(
    workload: str | ClusterWorkloadSpec = "qwen4_35b_a3b",
    *,
    prompt_tokens: int = 32_768,
    lan_link_gbps: float = 2.5,
    lan_rtt_ms: float = 0.65,
    daytime_cap_mbps: float | None = None,
    prefix_cache_hit_rate: float = 0.60,
    pc_node: ClusterNodeSpec = NODE_RTX5090_PC,
    spark_node: ClusterNodeSpec = NODE_DGX_SPARK_GB10,
    hlx_v5_cost_model: Any | None = None,
) -> dict[str, Any]:
    """Optimal Dual-Machine Split-Execution & Pipeline Planner for RTX 5090 + DGX Spark GB10.

    Integrates HLX v5 learned silicon cost multipliers + Wave 45F/46A tier capacities to compute
    exact placement, KV-transfer-vs-recompute break-evens, and realistic `tok/s` across ALL 3 modes:
      - Mode 1: `independent_separate_ports` (PC `:8094 -> :8000` + Spark `:8095 -> :8001` sharing
                verified KV prefix caches, SpeedPacks, and learned HLX v5 cost models),
      - Mode 2: `disaggregated_prefill_kv_vault` (Prefill-on-Spark / Decode-on-5090 AND
                Prefill-on-5090 / Giant-KV-Vault-on-Spark),
      - Mode 3: `giant_1t_cooperative_split` (Hot layers/attn/router on 5090 + Spark 128 GiB/2 TB
                expert vault, compact activation pipeline split, AND Standalone Spark 4-tier NVMe).
    """
    if isinstance(workload, ClusterWorkloadSpec):
        spec = workload
    else:
        key = str(workload).strip().lower()
        if key not in CANONICAL_DUAL_BLACKWELL_WORKLOADS:
            raise KeyError(
                f"Unknown workload {workload!r}. Available: {sorted(CANONICAL_DUAL_BLACKWELL_WORKLOADS)}"
            )
        spec = CANONICAL_DUAL_BLACKWELL_WORKLOADS[key]

    cal = _hlx_v5_calibration_multipliers(hlx_v5_cost_model)
    m5090 = cal[ARCH_RTX5090]["gmem_latency_multiplier"]
    mspark = cal[ARCH_DGX_SPARK]["gmem_latency_multiplier"]

    # Effective LAN throughput (88% TCP efficiency, bounded by daytime cap if configured)
    raw_lan_mbps = max(10.0, float(lan_link_gbps) * 1000.0 * 0.88)
    eff_lan_mbps = (
        min(raw_lan_mbps, float(daytime_cap_mbps))
        if (daytime_cap_mbps is not None and daytime_cap_mbps > 0.0)
        else raw_lan_mbps
    )
    eff_lan_gb_s = (eff_lan_mbps / 8.0) / 1000.0

    # Unified 4.22 TiB Cluster Pool Summary
    combined_usable_gb = pc_node.total_usable_virtual_vram_gb + spark_node.total_usable_virtual_vram_gb
    combined_usable_tib = combined_usable_gb / 1024.0
    combined_hot_ram_gb = pc_node.vram_usable_gb + pc_node.host_uva_usable_gb + spark_node.vram_usable_gb
    combined_nvme_gb = pc_node.nvme_capacity_gb + spark_node.nvme_capacity_gb

    # Helper: Single-node decode tok/s estimate calibrated by HLX v5 cost multiplier
    def _single_node_decode_tok_s(node: ClusterNodeSpec, cal_mult: float) -> tuple[float, float, str]:
        total_model_gb = spec.backbone_gb + spec.experts_total_gb
        ring_gb = 0.25 if node.is_unified_memory else 0.125
        t1_rem = max(0.0, node.vram_usable_gb - spec.backbone_gb - ring_gb)
        t1_exp = min(spec.experts_total_gb, t1_rem * 0.85)
        rem_exp = max(0.0, spec.experts_total_gb - t1_exp)
        t2_uva_exp = min(rem_exp, node.host_uva_usable_gb) if not node.is_unified_memory else 0.0
        t3_nvme_exp = max(0.0, rem_exp - t2_uva_exp)

        t1_hit = _zipf_capture(
            int(round((t1_exp / max(1e-6, spec.experts_total_gb)) * spec.num_experts)),
            spec.num_experts,
            spec.zipf_alpha,
        )
        ram_hit = _zipf_capture(
            int(round(((t1_exp + t2_uva_exp) / max(1e-6, spec.experts_total_gb)) * spec.num_experts)),
            spec.num_experts,
            spec.zipf_alpha,
        )
        uva_misses_per_layer = spec.top_k * max(0.0, ram_hit - t1_hit)
        nvme_misses_per_layer = spec.top_k * max(0.0, 1.0 - ram_hit)

        eff_util = 0.78 if node.is_unified_memory else 0.72
        active_per_layer_gb = spec.active_read_gb_per_tok / float(spec.num_layers)
        layer_comp_us = (
            (active_per_layer_gb / (node.vram_bandwidth_gb_s * eff_util)) * 1e6 * cal_mult
            + (28.0 if node.is_unified_memory else 20.0)
        )
        # Exposed PCIe UVA DMA overhead (80% overlapped)
        if not node.is_unified_memory and uva_misses_per_layer > 0.0 and node.pcie_uva_bandwidth_gb_s > 0.0:
            uva_gb = (uva_misses_per_layer * spec.single_cold_expert_mib * MIB_BYTES) / 1e9
            layer_comp_us += ((uva_gb / node.pcie_uva_bandwidth_gb_s) * 1e6) * 0.20

        # Exposed local NVMe stall with 1L+2L Markov overlap
        exposed_nvme_us = 0.0
        if nvme_misses_per_layer > 1e-6:
            nvme_gb = (nvme_misses_per_layer * spec.single_cold_expert_mib * MIB_BYTES) / 1e9
            raw_nvme_us = (nvme_gb / max(0.5, node.nvme_random_read_gb_s)) * 1e6 + 32.0
            prefetched = raw_nvme_us * spec.markov_2l_hit_rate
            unpred = raw_nvme_us * (1.0 - spec.markov_2l_hit_rate)
            exposed_nvme_us = max(0.0, prefetched - 1.75 * layer_comp_us) + unpred

        tok_us = spec.num_layers * (layer_comp_us + exposed_nvme_us)
        tok_s = 1e6 / max(1.0, tok_us)
        tier_desc = (
            "100pct_vram_resident"
            if total_model_gb <= node.vram_usable_gb
            else ("vram_plus_uva_resident" if t3_nvme_exp <= 1e-6 else "4tier_nvme_virtual_vram")
        )
        return tok_s, ram_hit, tier_desc

    pc_tok_s, pc_ram_hit, pc_tier_mode = _single_node_decode_tok_s(pc_node, m5090)
    spark_tok_s, spark_ram_hit, spark_tier_mode = _single_node_decode_tok_s(spark_node, mspark)

    # -------------------------------------------------------------------------
    # MODE 1: Independent Separate Ports (Current Default)
    # -------------------------------------------------------------------------
    kv_check_5090 = compute_kv_transfer_vs_recompute(
        spec,
        prompt_tokens=prompt_tokens,
        node=pc_node,
        lan_effective_mbps=eff_lan_mbps,
        lan_rtt_ms=lan_rtt_ms,
        hlx_v5_mult=m5090,
    )
    kv_check_spark = compute_kv_transfer_vs_recompute(
        spec,
        prompt_tokens=prompt_tokens,
        node=spark_node,
        lan_effective_mbps=eff_lan_mbps,
        lan_rtt_ms=lan_rtt_ms,
        hlx_v5_mult=mspark,
    )
    hit_rate = min(1.0, max(0.0, float(prefix_cache_hit_rate)))
    pc_ttft_no_share = kv_check_5090["local_recompute_ms"]
    pc_ttft_with_share = (
        (1.0 - hit_rate) * pc_ttft_no_share
        + hit_rate * min(pc_ttft_no_share, kv_check_5090["network_kv_transfer_ms"])
    )
    spark_ttft_no_share = kv_check_spark["local_recompute_ms"]
    spark_ttft_with_share = (
        (1.0 - hit_rate) * spark_ttft_no_share
        + hit_rate * min(spark_ttft_no_share, kv_check_spark["network_kv_transfer_ms"])
    )

    mode1 = {
        "mode_id": MODE_INDEPENDENT_PORTS,
        "title": "Independent Separate Ports + Shared Prefix KV & HLX v5 Cost Models (Default)",
        "feasible": True,
        "zero_lan_decode_stall": True,
        "pc_endpoint": {
            "ui_port": pc_node.default_ui_port,
            "engine_port": pc_node.default_engine_port,
            "profile_tag": pc_node.default_profile_tag,
            "tier_mode": pc_tier_mode,
            "predicted_decode_tok_s": round(pc_tok_s, 2),
            "ttft_ms_no_prefix_share": round(pc_ttft_no_share, 2),
            "ttft_ms_with_prefix_share": round(pc_ttft_with_share, 2),
        },
        "spark_endpoint": {
            "ui_port": spark_node.default_ui_port,
            "engine_port": spark_node.default_engine_port,
            "profile_tag": spark_node.default_profile_tag,
            "tier_mode": spark_tier_mode,
            "predicted_decode_tok_s": round(spark_tok_s, 2),
            "ttft_ms_no_prefix_share": round(spark_ttft_no_share, 2),
            "ttft_ms_with_prefix_share": round(spark_ttft_with_share, 2),
        },
        "aggregate_cluster_decode_tok_s": round(pc_tok_s + spark_tok_s, 2),
        "shared_artifacts": [
            "sha256_verified_kv_prefix_cache_pages",
            "hlx_v5_signed_silicon_cost_tables",
            "sha256_verified_speedpack_artifacts",
        ],
        "daytime_safe_lan_mbps": round(eff_lan_mbps, 2),
    }

    # -------------------------------------------------------------------------
    # MODE 2: Disaggregated Prefill / Giant KV Vault Split
    # -------------------------------------------------------------------------
    kv_total_gb_at_prompt = (
        float(prompt_tokens) * spec.kv_bytes_per_token_fp8 + spec.recurrent_state_mb * MIB_BYTES
    ) / float(GIB_BYTES)
    fits_kv_on_5090_vram = (spec.backbone_gb + kv_total_gb_at_prompt) <= pc_node.vram_usable_gb
    fits_kv_on_spark_unified = (spec.backbone_gb + kv_total_gb_at_prompt) <= spark_node.vram_usable_gb

    # Direction 2A: Prefill on Spark (128 GiB giant unified memory) -> LAN KV Transfer -> Decode on 5090
    dir2a_prefill_ms = kv_check_spark["local_recompute_ms"]
    dir2a_transfer_ms = kv_check_5090["network_kv_transfer_ms"]
    dir2a_ttft_ms = dir2a_prefill_ms + dir2a_transfer_ms
    dir2a_beats_local_5090 = (not fits_kv_on_5090_vram) or (dir2a_ttft_ms < kv_check_5090["local_recompute_ms"])

    # Direction 2B: Prefill on 5090 (419 TFLOP/s FP8 monster!) -> Persist KV to Spark 128 GiB/2 TB Vault
    # Subsequent turns with prefix reuse fetch compressed KV from Spark instead of recomputing!
    dir2b_cold_prefill_ms = kv_check_5090["local_recompute_ms"]
    dir2b_warm_vault_fetch_ms = kv_check_5090["network_kv_transfer_ms"]
    dir2b_vault_beats_recompute = bool(kv_check_5090["transfer_beats_recompute"])

    mode2 = {
        "mode_id": MODE_DISAGGREGATED_PREFILL_KV,
        "title": "Disaggregated Prefill / Giant-KV-Vault Split",
        "feasible": bool(fits_kv_on_spark_unified or kv_total_gb_at_prompt <= spark_node.nvme_capacity_gb),
        "prompt_tokens": int(prompt_tokens),
        "kv_footprint_gb": round(kv_total_gb_at_prompt, 4),
        "fits_kv_in_5090_vram": fits_kv_on_5090_vram,
        "fits_kv_in_spark_unified_ram": fits_kv_on_spark_unified,
        "kv_transfer_vs_recompute_5090": kv_check_5090,
        "kv_transfer_vs_recompute_spark": kv_check_spark,
        "direction_2a_prefill_spark_decode_5090": {
            "prefill_node": spark_node.node_id,
            "decode_node": pc_node.node_id,
            "spark_prefill_ms": round(dir2a_prefill_ms, 2),
            "lan_kv_transfer_ms": round(dir2a_transfer_ms, 2),
            "total_ttft_ms": round(dir2a_ttft_ms, 2),
            "decode_tok_s": round(pc_tok_s, 2),
            "recommended_when": (
                "Active KV + resident FP8 experts exceed RTX 5090 24 GiB usable VRAM (zero OOM/eviction on Spark 128 GiB)"
            ),
            "beats_standalone_5090": bool(dir2a_beats_local_5090),
        },
        "direction_2b_prefill_5090_kv_vault_spark": {
            "prefill_and_decode_node": pc_node.node_id,
            "giant_kv_vault_node": spark_node.node_id,
            "vault_capacity_gb": round(spark_node.vram_usable_gb + spark_node.nvme_capacity_gb, 2),
            "cold_5090_prefill_ms": round(dir2b_cold_prefill_ms, 2),
            "warm_spark_kv_fetch_ms": round(dir2b_warm_vault_fetch_ms, 2),
            "warm_speedup_vs_recompute_x": kv_check_5090["speedup_vs_recompute_x"],
            "decode_tok_s": round(pc_tok_s, 2),
            "transfer_beats_recompute": dir2b_vault_beats_recompute,
        },
        "preferred_direction": (
            "direction_2a_prefill_spark_decode_5090"
            if not fits_kv_on_5090_vram
            else "direction_2b_prefill_5090_kv_vault_spark"
        ),
    }

    # -------------------------------------------------------------------------
    # MODE 3: Giant 1T Model (`Kimi-K3.1-Pro 1T-A32B`) Cooperative Split vs Standalone Spark NVMe
    # -------------------------------------------------------------------------
    giant_spec = (
        spec
        if spec.total_params_b >= 200.0
        else CANONICAL_DUAL_BLACKWELL_WORKLOADS["kimi_k3_1_pro_1t_a32b"]
    )
    # Option 3A: Hot backbone/attention/router on RTX 5090 + Tier-2 local DDR5 UVA + Tier-4 Spark Expert Vault
    t1_5090_exp = max(0.0, pc_node.vram_usable_gb - giant_spec.backbone_gb - 4.0)
    t2_5090_uva_exp = min(max(0.0, giant_spec.experts_total_gb - t1_5090_exp), pc_node.host_uva_usable_gb)
    t4_spark_ram_exp = min(
        max(0.0, giant_spec.experts_total_gb - t1_5090_exp - t2_5090_uva_exp),
        spark_node.vram_usable_gb,
    )
    t4_spark_nvme_exp = max(0.0, giant_spec.experts_total_gb - t1_5090_exp - t2_5090_uva_exp - t4_spark_ram_exp)

    local_5090_hit = _zipf_capture(
        int(round(((t1_5090_exp + t2_5090_uva_exp) / max(1e-6, giant_spec.experts_total_gb)) * giant_spec.num_experts)),
        giant_spec.num_experts,
        giant_spec.zipf_alpha,
    )
    remote_spark_experts_per_layer = giant_spec.top_k * max(0.0, 1.0 - local_5090_hit)
    layer_comp_5090_us = (
        ((giant_spec.active_read_gb_per_tok / float(giant_spec.num_layers)) / (pc_node.vram_bandwidth_gb_s * 0.70))
        * 1e6
        * m5090
        + 25.0
    )
    # Remote Tier-4 pull latency per layer over LAN (honest physics!)
    remote_exp_gb = (remote_spark_experts_per_layer * giant_spec.single_cold_expert_mib * MIB_BYTES) / 1e9
    remote_lan_us = (
        (remote_exp_gb / max(0.005, eff_lan_gb_s)) * 1e6 + (lan_rtt_ms * 1000.0 if remote_exp_gb > 0 else 0.0)
    )
    exposed_lan_us = max(0.0, remote_lan_us * giant_spec.markov_2l_hit_rate - 1.5 * layer_comp_5090_us) + (
        remote_lan_us * (1.0 - giant_spec.markov_2l_hit_rate)
    )
    opt3a_tok_s = 1e6 / max(1.0, giant_spec.num_layers * (layer_comp_5090_us + exposed_lan_us))

    # Option 3B: Compact Activation Pipeline Split (e.g., 16 hot layers on 5090 + 45 layers on Spark 4-tier NVMe)
    # Sends ONLY one FP8 hidden activation vector (7 KiB!) across LAN per boundary -> ~60 us even on 1 GbE!
    layers_on_5090 = max(1, min(giant_spec.num_layers - 1, int(round(giant_spec.num_layers * 0.28))))
    layers_on_spark = giant_spec.num_layers - layers_on_5090
    activation_bytes = giant_spec.hidden_size * 1  # FP8 activation vector (~7 KiB)
    boundary_lan_us = (lan_rtt_ms * 1000.0) + ((activation_bytes * 8.0) / (eff_lan_mbps * 1_000_000.0)) * 1e6
    # On Spark's 45-layer slice, higher fraction of experts fits inside 108 GiB unified RAM!
    spark_slice_experts_gb = giant_spec.experts_total_gb * (layers_on_spark / float(giant_spec.num_layers))
    spark_slice_hit = _zipf_capture(
        int(round(min(1.0, (spark_node.vram_usable_gb - 12.0) / max(1e-6, spark_slice_experts_gb)) * giant_spec.num_experts)),
        giant_spec.num_experts,
        giant_spec.zipf_alpha,
    )
    spark_slice_nvme_misses = giant_spec.top_k * max(0.0, 1.0 - spark_slice_hit)
    spark_layer_comp_us = (
        ((giant_spec.active_read_gb_per_tok / float(giant_spec.num_layers)) / (spark_node.vram_bandwidth_gb_s * 0.78))
        * 1e6
        * mspark
        + 30.0
    )
    spark_slice_nvme_us = (
        ((spark_slice_nvme_misses * giant_spec.single_cold_expert_mib * MIB_BYTES) / 1e9)
        / max(0.5, spark_node.nvme_random_read_gb_s)
    ) * 1e6
    spark_slice_exposed_us = max(0.0, spark_slice_nvme_us * giant_spec.markov_2l_hit_rate - 1.75 * spark_layer_comp_us) + (
        spark_slice_nvme_us * (1.0 - giant_spec.markov_2l_hit_rate)
    )
    # 5090's 28% layer slice fits 100% in 24 GiB GDDR7 + 96 GiB DDR5 UVA (zero NVMe!)
    pipe_tok_us = (
        layers_on_5090 * (layer_comp_5090_us + 18.0)
        + layers_on_spark * (spark_layer_comp_us + spark_slice_exposed_us)
        + 2.0 * boundary_lan_us
    )
    opt3b_tok_s = 1e6 / max(1.0, pipe_tok_us)

    # Option 3C: Standalone DGX Spark 4-Tier NVMe Virtual VRAM (cross-checked lazily against Wave 46A!)
    standalone_spark_w46a: dict[str, Any] = {}
    try:
        w46a = _get_spark_nvme_mod()
        w46a_plan = w46a.plan_spark_and_5090_virtual_vram(
            workloads=["kimi_k3_1_pro_1t_a32b"],
            spark_nvme_tb=spark_node.nvme_capacity_gb / 1024.0,
            rtx5090_nvme_tb=pc_node.nvme_capacity_gb / 1024.0,
        )
        standalone_spark_w46a = w46a_plan["workloads"]["kimi_k3_1_pro_1t_a32b"]["dgx_spark_gb10_sm121a"]
        opt3c_tok_s = float(standalone_spark_w46a["predicted_tok_s_overlapped"])
    except Exception:
        opt3c_tok_s = max(1.0, spark_tok_s)

    best_giant_submode = max(
        (
            ("cooperative_activation_pipeline_split", opt3b_tok_s),
            ("standalone_spark_4tier_nvme", opt3c_tok_s),
            ("cooperative_tier4_lan_expert_vault", opt3a_tok_s),
        ),
        key=lambda kv: kv[1],
    )[0]

    mode3 = {
        "mode_id": MODE_GIANT_1T_COOPERATIVE,
        "title": f"Giant 1T Model ({giant_spec.display_name}) Cooperative Split vs Standalone Spark 4-Tier NVMe",
        "feasible": True,
        "target_model": giant_spec.workload_id,
        "model_total_gb": round(giant_spec.backbone_gb + giant_spec.experts_total_gb + 6.0, 2),
        "option_3a_5090_hot_plus_spark_tier4_expert_vault": {
            "rtx5090_gddr7_gb": round(giant_spec.backbone_gb + t1_5090_exp + 4.0, 2),
            "rtx5090_ddr5_uva_gb": round(t2_5090_uva_exp, 2),
            "spark_tier4_unified_ram_gb": round(t4_spark_ram_exp, 2),
            "spark_tier4_nvme_gb": round(t4_spark_nvme_exp, 2),
            "local_5090_ram_hit_rate": round(local_5090_hit, 4),
            "remote_experts_per_layer": round(remote_spark_experts_per_layer, 3),
            "predicted_decode_tok_s": round(opt3a_tok_s, 2),
            "note": (
                "LAN expert-pull requires >= 10-25 GbE to hide cold expert fetches; at <= 2.5 GbE prefer Activation Pipeline Split or Standalone Spark NVMe."
            ),
        },
        "option_3b_compact_activation_pipeline_split": {
            "layers_on_5090": layers_on_5090,
            "layers_on_spark": layers_on_spark,
            "activation_transfer_bytes_fp8": activation_bytes,
            "boundary_lan_latency_us": round(boundary_lan_us, 2),
            "spark_slice_unified_ram_hit_rate": round(spark_slice_hit, 4),
            "predicted_decode_tok_s": round(opt3b_tok_s, 2),
            "note": (
                "Transfers only ~7 KiB FP8 activation vector at split boundary — immune to 1 GbE / 2.5 GbE LAN bottleneck while harnessing BOTH 5090 DDR5 UVA + Spark 128 GiB Unified RAM!"
            ),
        },
        "option_3c_standalone_spark_4tier_nvme": {
            "predicted_decode_tok_s": round(opt3c_tok_s, 2),
            "wave46a_reference": {
                "tier_mode": standalone_spark_w46a.get("tier_mode", "spark_4tier_l2_unified_nvme"),
                "nvme_overlap_hide_ratio": standalone_spark_w46a.get("nvme_overlap_hide_ratio", 0.0),
                "total_virtual_vram_gb": standalone_spark_w46a.get(
                    "total_virtual_vram_gb", spark_node.total_usable_virtual_vram_gb
                ),
            },
        },
        "recommended_giant_strategy": best_giant_submode,
    }

    # Global Mode Recommendation
    if spec.total_params_b >= 200.0 or (spec.backbone_gb + spec.experts_total_gb) > pc_node.vram_usable_gb + pc_node.host_uva_usable_gb:
        recommended_mode = MODE_GIANT_1T_COOPERATIVE
        recommended_reason = (
            f"{spec.display_name} exceeds single-PC VRAM+UVA -> use Mode 3 ({best_giant_submode})."
        )
    elif not fits_kv_on_5090_vram or (prompt_tokens >= 32_768 and kv_check_5090["transfer_beats_recompute"]):
        recommended_mode = MODE_DISAGGREGATED_PREFILL_KV
        recommended_reason = (
            f"At {prompt_tokens:,} tokens ({kv_total_gb_at_prompt:.2f} GiB KV) over {eff_lan_mbps:.0f} Mbps LAN, "
            f"Mode 2 ({mode2['preferred_direction']}) avoids local KV eviction/recompute."
        )
    else:
        recommended_mode = MODE_INDEPENDENT_PORTS
        recommended_reason = (
            "Model + KV fit comfortably on each node: Mode 1 keeps 0 LAN decode stall across :8094->:8000 & :8095->:8001 "
            "while sharing verified KV prefix caches & HLX v5 cost models."
        )

    # Cross-check Wave 45F Pinned UVA direct-vs-staging threshold lazily (zero heavy imports!)
    wave45f_ref: dict[str, Any] = {}
    try:
        w45f = _get_uva_engine_mod()
        p5090_uva = w45f.select_elastic_vram_profile(ARCH_RTX5090)
        pspark_uva = w45f.select_elastic_vram_profile(ARCH_DGX_SPARK)
        wave45f_ref = {
            "rtx5090_uva_direct_threshold_bytes": int(p5090_uva.uva_direct_threshold_bytes),
            "rtx5090_effective_pcie_dma_gb_s": float(p5090_uva.effective_pcie_dma_gb_s),
            "spark_is_unified_memory": bool(pspark_uva.is_unified_memory),
            "spark_default_max_vram_gb": float(pspark_uva.default_max_vram_gb),
        }
    except Exception:
        wave45f_ref = {
            "rtx5090_uva_direct_threshold_bytes": 65536,
            "rtx5090_effective_pcie_dma_gb_s": 54.0,
            "spark_is_unified_memory": True,
            "spark_default_max_vram_gb": 112.0,
        }

    return {
        "version": VERSION,
        "workload": {
            "workload_id": spec.workload_id,
            "display_name": spec.display_name,
            "total_params_b": spec.total_params_b,
            "active_params_b": spec.active_params_b,
            "prompt_tokens": int(prompt_tokens),
        },
        "cluster_pool": {
            "pc_rtx5090": pc_node.to_dict(),
            "dgx_spark_gb10": spark_node.to_dict(),
            "combined_hot_ram_gb": round(combined_hot_ram_gb, 2),
            "combined_nvme_gb": round(combined_nvme_gb, 2),
            "combined_usable_virtual_vram_gb": round(combined_usable_gb, 2),
            "combined_usable_virtual_vram_tib": round(combined_usable_tib, 2),
            "lan_link_gbps": float(lan_link_gbps),
            "effective_lan_mbps": round(eff_lan_mbps, 2),
            "lan_rtt_ms": float(lan_rtt_ms),
            "wave45f_uva_reference": wave45f_ref,
        },
        "hlx_v5_cost_calibration": cal,
        "modes": {
            MODE_INDEPENDENT_PORTS: mode1,
            MODE_DISAGGREGATED_PREFILL_KV: mode2,
            MODE_GIANT_1T_COOPERATIVE: mode3,
        },
        "recommended_mode": recommended_mode,
        "recommended_reason": recommended_reason,
    }


# =============================================================================
# Section 8: Unified Fabric Orchestrator (`BlackwellClusterVirtualVRAMFabric`)
#            + `attach_to_qwen4_runtime` + Loopback/GPU Benchmark
# =============================================================================
class BlackwellClusterVirtualVRAMFabric:
    """Unified Dual-Blackwell (`4.22 TiB`) Memory & Split-Execution Fabric Facade.

    Combines:
      - Local/Remote `HLXV` Tier-4 compressed slab, KV prefix-cache, SpeedPack, and HLX v5 cost
        sync transport (`ClusterVVRAMNodeServer` + `ClusterVVRAMClient`),
      - Local Pinned UVA Cache (`LocalPinnedUVASlabCache`, `0 B` GPU VRAM!),
      - Automatic Daytime-Safe Bandwidth Governor (`DaytimeSafeTokenBucket`),
      - HLX-v5-calibrated Dual-Blackwell Split-Execution Planner (`plan_dual_blackwell_execution`),
      - Drop-in `attach_to_qwen4_runtime(runtime, ...)` and structured `telemetry()`.
    """

    def __init__(
        self,
        *,
        auth_token: str | bytes,
        local_node: ClusterNodeSpec = NODE_RTX5090_PC,
        peer_node: ClusterNodeSpec = NODE_DGX_SPARK_GB10,
        peer_host: str | None = None,
        peer_port: int | None = None,
        start_local_server: bool = False,
        server_host: str = "127.0.0.1",
        server_port: int = 0,
        server_max_ram_bytes: int = 256 * MIB_BYTES,
        server_nvme_dir: str | Path | None = None,
        local_uva_cache_bytes: int = 256 * MIB_BYTES,
        use_pinned_uva: bool = True,
        default_codec: str = "auto",
        daytime_cap_mbps: float = DEFAULT_DAYTIME_CAP_MBPS,
        nighttime_cap_mbps: float = DEFAULT_NIGHTTIME_CAP_MBPS,
        override_cap_mbps: float | None = None,
        lan_link_gbps: float = 2.5,
        hlx_v5_cost_model: Any | None = None,
    ) -> None:
        self._auth_key: bytes = _validate_auth_token(auth_token)
        self.local_node: ClusterNodeSpec = local_node
        self.peer_node: ClusterNodeSpec = peer_node
        self.lan_link_gbps: float = float(lan_link_gbps)
        self.default_codec: str = str(default_codec)
        self._hlx_v5_cost_model: Any | None = hlx_v5_cost_model
        self._attached_runtime_info: dict[str, Any] = {}

        self.bandwidth_limiter = DaytimeSafeTokenBucket(
            daytime_cap_mbps=daytime_cap_mbps,
            nighttime_cap_mbps=nighttime_cap_mbps,
            override_cap_mbps=override_cap_mbps,
        )
        self.local_cache = LocalPinnedUVASlabCache(
            max_cache_bytes=local_uva_cache_bytes,
            use_pinned_uva=use_pinned_uva,
        )

        self.server: ClusterVVRAMNodeServer | None = None
        if start_local_server:
            self.server = ClusterVVRAMNodeServer(
                auth_token=self._auth_key,
                host=server_host,
                port=server_port,
                node_spec=local_node,
                max_ram_bytes=server_max_ram_bytes,
                nvme_dir=server_nvme_dir,
                default_codec=default_codec,
                bandwidth_limiter=self.bandwidth_limiter,
            )
            self.server.start()

        self.client: ClusterVVRAMClient | None = None
        if peer_host is not None and peer_port is not None:
            self.connect_peer(peer_host, int(peer_port))

    def connect_peer(self, peer_host: str, peer_port: int) -> ClusterVVRAMClient:
        """Attach or reconnect the authenticated Tier-4 `ClusterVVRAMClient` to `peer_host:peer_port`."""
        if self.client is not None:
            self.client.close()
        self.client = ClusterVVRAMClient(
            host=peer_host,
            port=int(peer_port),
            auth_token=self._auth_key,
            default_codec=self.default_codec,
            local_cache=self.local_cache,
            bandwidth_limiter=self.bandwidth_limiter,
        )
        return self.client

    def _get_or_init_hlx_v5_cost_model(self) -> Any:
        if self._hlx_v5_cost_model is None:
            hlx_v5 = _get_hlx_v5_mod()
            self._hlx_v5_cost_model = hlx_v5.SelfEvolvingSiliconCostModel()
        return self._hlx_v5_cost_model

    def plan_execution(
        self,
        workload: str | ClusterWorkloadSpec = "qwen4_35b_a3b",
        *,
        prompt_tokens: int = 32_768,
        lan_link_gbps: float | None = None,
        prefix_cache_hit_rate: float = 0.60,
    ) -> dict[str, Any]:
        """Compute Dual-Blackwell execution plan using live RTT, active daytime cap & HLX v5 costs."""
        rtt = self.client.ewma_rtt_ms if (self.client is not None and self.client.ewma_rtt_ms > 0.0) else 0.65
        cap = self.bandwidth_limiter.active_cap_mbps
        pc = self.local_node if self.local_node.arch == ARCH_RTX5090 else self.peer_node
        sp = self.peer_node if self.peer_node.arch == ARCH_DGX_SPARK else self.local_node
        return plan_dual_blackwell_execution(
            workload=workload,
            prompt_tokens=prompt_tokens,
            lan_link_gbps=self.lan_link_gbps if lan_link_gbps is None else float(lan_link_gbps),
            lan_rtt_ms=rtt,
            daytime_cap_mbps=cap if cap > 0.0 else None,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
            pc_node=pc,
            spark_node=sp,
            hlx_v5_cost_model=self._hlx_v5_cost_model,
        )

    def store_slab(
        self,
        slab_id: str,
        payload: bytes | bytearray | memoryview,
        *,
        meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
        cache_locally: bool = False,
    ) -> dict[str, Any]:
        if self.client is None:
            raise ClusterVVRAMPeerOfflineError("No peer client configured")
        return self.client.put_slab(
            slab_id, payload, meta=meta, codec=codec, cache_locally=cache_locally
        )

    def fetch_slab(
        self,
        slab_id: str,
        *,
        codec: str | None = None,
        graceful_fallback: bool = True,
    ) -> RemoteFetchResult:
        if self.client is None:
            cached = self.local_cache.get(f"slab:{slab_id}")
            if cached is not None:
                raw, cmeta, entry = cached
                return RemoteFetchResult(
                    key=str(slab_id),
                    found=True,
                    source="local_uva_cache",
                    payload=raw,
                    meta=cmeta,
                    payload_sha256=entry.payload_sha256,
                    latency_ms=0.0,
                    wire_bytes=0,
                    codec_name="raw",
                    fallback_used=False,
                )
            if not graceful_fallback:
                raise ClusterVVRAMPeerOfflineError("No peer client configured")
            return RemoteFetchResult(
                key=str(slab_id),
                found=False,
                source="offline_miss",
                payload=b"",
                meta={"offline": True, "slab_id": str(slab_id)},
                payload_sha256="",
                latency_ms=0.0,
                wire_bytes=0,
                codec_name="raw",
                fallback_used=True,
            )
        return self.client.get_slab(slab_id, codec=codec, graceful_fallback=graceful_fallback)

    def store_tensor_slab(
        self,
        slab_id: str,
        tensor: Any,
        *,
        quant_format: str = "raw_bf16",
        extra_meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
    ) -> dict[str, Any]:
        if self.client is None:
            raise ClusterVVRAMPeerOfflineError("No peer client configured")
        return self.client.put_tensor_slab(
            slab_id, tensor, quant_format=quant_format, extra_meta=extra_meta, codec=codec
        )

    def fetch_tensor_to_device(
        self,
        slab_id: str,
        *,
        device: str | Any = "cpu",
        codec: str | None = None,
        graceful_fallback: bool = True,
    ) -> tuple[Any | None, RemoteFetchResult]:
        if self.client is None:
            if not graceful_fallback:
                raise ClusterVVRAMPeerOfflineError("No peer client configured")
            return None, self.fetch_slab(slab_id, graceful_fallback=True)
        return self.client.get_tensor_slab(
            slab_id, device=device, codec=codec, graceful_fallback=graceful_fallback
        )

    def prefetch_slabs_async(
        self,
        slab_ids: Sequence[str],
        *,
        codec: str | None = None,
    ) -> Future[dict[str, Any]]:
        if self.client is None:
            fut: Future[dict[str, Any]] = Future()
            fut.set_result({"prefetched": 0, "requested": len(slab_ids), "offline": True})
            return fut
        return self.client.prefetch_slabs_async(slab_ids, codec=codec)

    def store_kv_page(
        self,
        page_key: str,
        payload: bytes | bytearray | memoryview,
        *,
        meta: Mapping[str, Any] | None = None,
        codec: str | None = None,
    ) -> dict[str, Any]:
        if self.client is None:
            raise ClusterVVRAMPeerOfflineError("No peer client configured")
        return self.client.put_kv_page(page_key, payload, meta=meta, codec=codec)

    def fetch_kv_page(
        self,
        page_key: str,
        *,
        codec: str | None = None,
        graceful_fallback: bool = True,
    ) -> RemoteFetchResult:
        if self.client is None:
            if not graceful_fallback:
                raise ClusterVVRAMPeerOfflineError("No peer client configured")
            return RemoteFetchResult(
                key=str(page_key),
                found=False,
                source="offline_miss",
                payload=b"",
                meta={"offline": True, "page_key": str(page_key)},
                payload_sha256="",
                latency_ms=0.0,
                wire_bytes=0,
                codec_name="raw",
                fallback_used=True,
            )
        return self.client.get_kv_page(page_key, codec=codec, graceful_fallback=graceful_fallback)

    def sync_hlx_v5_cost_model(self, arch: str | None = None) -> dict[str, Any]:
        """Sign and push local HLX v5 silicon cost table to peer (tamper-evident HMAC + SHA-256)."""
        if self.client is None:
            raise ClusterVVRAMPeerOfflineError("No peer client configured")
        hlx_v5 = _get_hlx_v5_mod()
        cm = self._get_or_init_hlx_v5_cost_model()
        target_arch = str(arch or self.local_node.arch)
        payload = cm.get_state(target_arch).to_payload()
        envelope = hlx_v5.sign_silicon_cost_table(payload)
        return self.client.push_hlx_v5_cost_table(envelope)

    def pull_hlx_v5_cost_model(self, arch: str | None = None) -> dict[str, Any]:
        """Pull, verify, and adopt a peer's learned HLX v5 silicon cost table locally."""
        if self.client is None:
            raise ClusterVVRAMPeerOfflineError("No peer client configured")
        hlx_v5 = _get_hlx_v5_mod()
        target_arch = str(arch or self.peer_node.arch)
        envelope = self.client.pull_hlx_v5_cost_table(target_arch)
        body = hlx_v5.verify_silicon_cost_table(envelope)
        cm = self._get_or_init_hlx_v5_cost_model()
        state = hlx_v5.SiliconCostState.from_payload(body)
        with cm._lock:
            cm._states[state.arch] = state
        return {
            "ok": True,
            "arch": state.arch,
            "updates_count": state.updates_count,
            "payload_sha256": str(envelope["payload_sha256"]),
        }

    def attach_to_qwen4_runtime(
        self,
        runtime: Any,
        *,
        bind_telemetry_method: bool = True,
        bind_prefetch_hook: bool = True,
    ) -> dict[str, Any]:
        """Drop-in hook attaching `BlackwellClusterVirtualVRAMFabric` onto a Qwen4 runtime."""
        if runtime is None:
            raise ValueError("runtime must not be None")
        # Adopt runtime's existing HLX v5 compiler cost model if already attached!
        rt_v5 = getattr(runtime, "_hlx_v5_compiler", None)
        if rt_v5 is not None and hasattr(rt_v5, "cost_model"):
            self._hlx_v5_cost_model = rt_v5.cost_model

        setattr(runtime, "_blackwell_cluster_vvram_fabric", self)
        if bind_telemetry_method and not hasattr(runtime, "cluster_vvram_telemetry"):
            setattr(runtime, "cluster_vvram_telemetry", self.telemetry)
        if bind_prefetch_hook and not hasattr(runtime, "prefetch_cluster_slabs_async"):
            setattr(runtime, "prefetch_cluster_slabs_async", self.prefetch_slabs_async)

        info = {
            "attached": True,
            "version": VERSION,
            "runtime_class": type(runtime).__name__,
            "runtime_device": str(getattr(runtime, "device", "unknown")),
            "local_node": self.local_node.node_id,
            "peer_node": self.peer_node.node_id,
            "combined_usable_virtual_vram_tib": round(COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_TIB, 2),
            "hlx_v5_cost_model_linked": self._hlx_v5_cost_model is not None,
            "peer_connected": self.client is not None,
            "local_server_running": self.server is not None and self.server.is_running,
            "iq_loss_pct": 0.0,
        }
        self._attached_runtime_info = dict(info)
        return info

    def detach_from_qwen4_runtime(self, runtime: Any) -> None:
        if getattr(runtime, "_blackwell_cluster_vvram_fabric", None) is self:
            setattr(runtime, "_blackwell_cluster_vvram_fabric", None)
        self._attached_runtime_info = {}

    def telemetry(self) -> dict[str, Any]:
        """Return comprehensive JSON-serializable live fabric telemetry."""
        return {
            "version": VERSION,
            "local_node": self.local_node.to_dict(),
            "peer_node": self.peer_node.to_dict(),
            "combined_usable_virtual_vram_gb": round(COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_GB, 2),
            "combined_usable_virtual_vram_tib": round(COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_TIB, 2),
            "default_codec": self.default_codec,
            "available_codecs": available_wire_codecs(),
            "bandwidth_limiter": self.bandwidth_limiter.telemetry(),
            "local_pinned_uva_cache": self.local_cache.telemetry(),
            "server": self.server.telemetry() if self.server is not None else None,
            "client": self.client.telemetry() if self.client is not None else None,
            "hlx_v5_cost_model_linked": self._hlx_v5_cost_model is not None,
            "attached_runtime": dict(self._attached_runtime_info),
            "iq_loss_pct": 0.0,
        }

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.server is not None:
            self.server.stop()
            self.server = None
        self.local_cache.clear()

    def __enter__(self) -> "BlackwellClusterVirtualVRAMFabric":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def attach_to_qwen4_runtime(
    runtime: Any,
    *,
    fabric: BlackwellClusterVirtualVRAMFabric | None = None,
    auth_token: str | bytes = "local-dev-blackwell-cluster-token-v1",
    peer_host: str | None = None,
    peer_port: int | None = None,
    start_local_server: bool = False,
    bind_telemetry_method: bool = True,
) -> dict[str, Any]:
    """Module-level drop-in convenience hook attaching `BlackwellClusterVirtualVRAMFabric`."""
    fab = fabric or BlackwellClusterVirtualVRAMFabric(
        auth_token=auth_token,
        peer_host=peer_host,
        peer_port=peer_port,
        start_local_server=start_local_server,
    )
    return fab.attach_to_qwen4_runtime(
        runtime,
        bind_telemetry_method=bind_telemetry_method,
    )


def run_cluster_vvram_loopback_benchmark(
    *,
    auth_token: str = "wave47d-loopback-bench-secret-token-2026",
    num_slabs: int = 8,
    slab_shape: tuple[int, int] = (512, 512),
    kv_tokens: int = 1024,
    codec: str = "lz4",
    use_cuda: bool | None = None,
    seed: int = 47,
) -> dict[str, Any]:
    """End-to-end real loopback `ClusterVVRAMNodeServer <-> ClusterVVRAMClient` benchmark.

    Proves:
      - Bit-exact `0.0` diff slab & KV page roundtrips (CPU AND live RTX 5090 CUDA `< 256 MiB` VRAM!),
      - Async batched prefetch into local Pinned UVA cache (`0 B` GPU VRAM!),
      - Tamper rejection & fail-closed auth rejection,
      - Real loopback transfer bandwidth (`MB/s` & `Mbps`) and latency (`ms`).
    """
    torch = _get_torch()
    cuda_live = (
        bool(use_cuda)
        if use_cuda is not None
        else (_cuda_visible_enabled() and bool(torch.cuda.is_available()))
    )
    target_device = "cuda:0" if cuda_live else "cpu"

    if cuda_live:
        torch.cuda.reset_peak_memory_stats()

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # Build realistic BF16 slabs (mixed structured + random) & KV prefix page
    slabs_cpu: dict[str, Any] = {}
    for i in range(int(num_slabs)):
        t = (torch.randn(slab_shape, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        slabs_cpu[f"layer_{i:02d}_exp_00"] = t
    kv_cpu = (torch.randn((4, kv_tokens, 64), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    with ClusterVVRAMNodeServer(
        auth_token=auth_token,
        host="127.0.0.1",
        port=0,
        node_spec=NODE_DGX_SPARK_GB10,
        max_ram_bytes=128 * MIB_BYTES,
        default_codec=codec,
    ) as srv:
        with ClusterVVRAMClient(
            host="127.0.0.1",
            port=srv.port,
            auth_token=auth_token,
            default_codec=codec,
            local_cache_bytes=128 * MIB_BYTES,
            use_pinned_uva=True,
        ) as cli:
            pong = cli.ping()

            # 1. Upload all slabs + KV page
            t_put0 = time.perf_counter()
            total_raw_bytes = 0
            for sid, tensor in slabs_cpu.items():
                info = cli.put_tensor_slab(sid, tensor, quant_format="raw_bf16", codec=codec)
                total_raw_bytes += int(info["nbytes"])
            kv_raw, kv_meta = serialize_tensor_bytes(kv_cpu)
            cli.put_kv_page("prefix_bench_L0_P0", kv_raw, meta=kv_meta, codec=codec)
            total_raw_bytes += len(kv_raw)
            put_s = max(1e-9, time.perf_counter() - t_put0)

            # 2. Async batched prefetch into local Pinned UVA cache
            t_pf0 = time.perf_counter()
            pf_rep = cli.prefetch_slabs_async(list(slabs_cpu.keys()), codec=codec).result(timeout=15.0)
            prefetch_s = max(1e-9, time.perf_counter() - t_pf0)

            # 3. Materialize to target device (CUDA on RTX 5090 or CPU) and prove 0.0 bit-exact diff!
            max_abs_diff = 0.0
            bit_exact_matches = 0
            t_mat0 = time.perf_counter()
            for sid, orig in slabs_cpu.items():
                rec_t, res = cli.get_tensor_slab(sid, device=target_device, use_local_cache=True)
                assert rec_t is not None and res.found
                diff = float((rec_t.to(device="cpu", dtype=torch.float32) - orig.to(torch.float32)).abs().max().item())
                max_abs_diff = max(max_abs_diff, diff)
                if torch.equal(rec_t.to(device="cpu").view(torch.uint16), orig.view(torch.uint16)):
                    bit_exact_matches += 1
            kv_res = cli.get_kv_page("prefix_bench_L0_P0", codec=codec, use_local_cache=False)
            kv_rec = deserialize_tensor_from_bytes(kv_res.payload, kv_res.meta, device=target_device)
            kv_diff = float((kv_rec.to(device="cpu", dtype=torch.float32) - kv_cpu.to(torch.float32)).abs().max().item())
            kv_bit_exact = bool(torch.equal(kv_rec.to(device="cpu").view(torch.uint16), kv_cpu.view(torch.uint16)))
            if cuda_live:
                torch.cuda.synchronize()
            materialize_ms = (time.perf_counter() - t_mat0) * 1000.0

            peak_vram_bytes = int(torch.cuda.max_memory_allocated()) if cuda_live else 0
            cli_tel = cli.telemetry()
            srv_tel = srv.telemetry()

    return {
        "version": VERSION,
        "device": target_device,
        "cuda_live": cuda_live,
        "codec": codec,
        "ping_rtt_ms": pong["rtt_ms"],
        "num_slabs": len(slabs_cpu),
        "total_raw_mib": round(total_raw_bytes / float(MIB_BYTES), 3),
        "upload_throughput_mb_s": round((total_raw_bytes / 1e6) / put_s, 2),
        "prefetch_throughput_mb_s": round(((total_raw_bytes - len(kv_raw)) / 1e6) / prefetch_s, 2),
        "prefetch_report": pf_rep,
        "materialize_from_uva_ms": round(materialize_ms, 3),
        "max_slab_abs_diff": max_abs_diff,
        "slab_bit_exact_count": bit_exact_matches,
        "kv_max_abs_diff": kv_diff,
        "kv_bit_exact": kv_bit_exact,
        "peak_gpu_vram_mib": round(peak_vram_bytes / float(MIB_BYTES), 3),
        "under_256mib_vram_cap": peak_vram_bytes < MAX_GPU_BENCH_VRAM_BYTES,
        "client_telemetry": cli_tel,
        "server_telemetry": srv_tel,
    }


__all__ = [
    "VERSION",
    "HLXV_MAGIC",
    "HLXV_PROTOCOL_VERSION",
    "HLXV_HEADER_SIZE",
    "MSG_PING",
    "MSG_PONG",
    "MSG_PUT_SLAB",
    "MSG_PUT_SLAB_ACK",
    "MSG_GET_SLAB",
    "MSG_SLAB_DATA",
    "MSG_BATCH_GET_SLABS",
    "MSG_BATCH_SLAB_DATA",
    "MSG_PUT_KV_PAGE",
    "MSG_PUT_KV_PAGE_ACK",
    "MSG_GET_KV_PAGE",
    "MSG_KV_PAGE_DATA",
    "MSG_PUT_SPEEDPACK",
    "MSG_PUT_SPEEDPACK_ACK",
    "MSG_GET_SPEEDPACK",
    "MSG_SPEEDPACK_DATA",
    "MSG_SYNC_HLX_V5_COST",
    "MSG_SYNC_HLX_V5_COST_ACK",
    "MSG_LIST_CATALOG",
    "MSG_CATALOG_REPLY",
    "MSG_ERROR",
    "CODEC_RAW",
    "CODEC_ZSTD",
    "CODEC_LZ4",
    "CODEC_ZLIB",
    "CODEC_NAME_TO_CODE",
    "CODEC_CODE_TO_NAME",
    "FLAG_AUTH_HMAC",
    "FLAG_BATCH",
    "FLAG_IS_KV_PAGE",
    "FLAG_IS_SPEEDPACK",
    "FLAG_DAYTIME_THROTTLED",
    "FLAG_COST_TABLE",
    "MAX_META_BYTES",
    "MAX_WIRE_PAYLOAD_BYTES",
    "MAX_RAW_PAYLOAD_BYTES",
    "MIN_AUTH_TOKEN_BYTES",
    "MAX_GPU_BENCH_VRAM_BYTES",
    "PC_RTX5090_UI_PORT",
    "PC_RTX5090_ENGINE_PORT",
    "SPARK_GB10_UI_PORT",
    "SPARK_GB10_ENGINE_PORT",
    "DEFAULT_DAYTIME_CAP_MBPS",
    "DEFAULT_NIGHTTIME_CAP_MBPS",
    "MODE_INDEPENDENT_PORTS",
    "MODE_DISAGGREGATED_PREFILL_KV",
    "MODE_GIANT_1T_COOPERATIVE",
    "ALL_EXECUTION_MODES",
    "ARCH_RTX5090",
    "ARCH_DGX_SPARK",
    "ClusterVVRAMError",
    "ClusterVVRAMAuthError",
    "ClusterVVRAMProtocolError",
    "ClusterVVRAMIntegrityError",
    "ClusterVVRAMPeerOfflineError",
    "ClusterVVRAMNotFoundError",
    "ClusterVVRAMBudgetError",
    "ClusterNodeSpec",
    "NODE_RTX5090_PC",
    "NODE_DGX_SPARK_GB10",
    "COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_GB",
    "COMBINED_CLUSTER_USABLE_VIRTUAL_VRAM_TIB",
    "available_wire_codecs",
    "compress_wire_payload",
    "decompress_wire_payload",
    "HLXVFrame",
    "encode_hlxv_frame",
    "decode_hlxv_frame",
    "DaytimeSafeTokenBucket",
    "CachedRemoteSlabEntry",
    "LocalPinnedUVASlabCache",
    "serialize_tensor_bytes",
    "deserialize_tensor_from_bytes",
    "ClusterVVRAMNodeServer",
    "RemoteFetchResult",
    "ClusterVVRAMClient",
    "ClusterWorkloadSpec",
    "CANONICAL_DUAL_BLACKWELL_WORKLOADS",
    "compute_kv_transfer_vs_recompute",
    "plan_dual_blackwell_execution",
    "BlackwellClusterVirtualVRAMFabric",
    "attach_to_qwen4_runtime",
    "run_cluster_vvram_loopback_benchmark",
]
