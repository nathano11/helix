#!/usr/bin/env python3
"""Production Streaming Shard-by-Shard `.safetensors` MoE Compressor CLI (`35B -> 400B+`).

Compresses any Hugging Face sharded (or single-file) BF16/FP16 MoE checkpoint
(`Qwen4-35B-A3B-HF`, `GLM-4.5-355B`, `Qwen-397B-MoE`, `DeepSeek-V3-671B`, Mixtral,
etc.) layer-by-layer on NVMe in `< 10 GiB` peak RAM using:

  1. Zero-mmap `pread` / positioned-read `.safetensors` streaming (eliminates the
     DGX Spark GB10 mmap host-anon shadow documented in `scripts/ngram_loader.py`
     and reads individual experts out of fused 3D expert banks via direct byte
     slicing — strictly O(1) expert matrices resident at any moment!).
  2. `StreamingZeroLossMoECompressor` primitives from
     `qwen_learning.adaptive_moe_efficiency`:
       - Backbone + Dense layers + Top-M Hero Experts -> 2-pass Activation-Weighted
         Hessian SVD Rank-16/32 BF16 Residual Tower + Blackwell FWHT/NVFP4
         (`cos >= 0.9990`, native `F8_E4M3` 1-byte block scales).
       - Cold MoE Experts -> Streaming Cross-Expert Shared-Basis factoring
         (`W_e = W_mean + U diag(c_e) V^T + Q_1.58b(Delta_e)`) + Pass-10
         Hadamard-Incoherent BitNet-1.58b (`~1.8-2.4 b/w`, 6x-8x smaller than BF16).
  3. Fail-closed per-layer verification (Hero cosine, Cold cosine, independent
     O(1)-expert layer output cosine, optional ΔPPL, and additive Python+tensor
     peak RAM budget) — refuses to persist failing shards or manifests.
  4. Crash-safe atomic shard writes (`<shard>.tmp -> fsync -> os.replace`),
     standard `model.safetensors.index.json`, SHA-256 `helix_compression_manifest.json`
     (`activated: false`), and SHA-256-verified `--resume` recovery.
  5. `--dry-run-budget` mode predicting exact DGX Spark GB10 compressed RAM,
     `b/w`, KV-cache headroom, peak streaming RAM, and active decode `tok/s`
     for ANY HF `config.json` (or built-in 35B/355B/397B/671B presets) before
     compressing a single byte.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

# Ensure repo root is importable when invoked as `python scripts/stream_compress_hf_model.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_learning.adaptive_moe_efficiency import (
    ActivationWeightedHessianSVDTower,
    CompressedMoELayer,
    CompressionGateError,
    CrossExpertSharedBasisCompressor,
    EntropyAdaptiveMoERouter,
    PackedColdExpert,
    PackedColdMoEGroup,
    PackedHessianSVDNVFP4,
    StreamingZeroLossMoECompressor,
    _compute_ppl_from_logits,
    _cosine_flat,
    _pad_cols_for_nvfp4,
    _relative_l2_drift,
)
from qwen_learning.blackwell_final_horizons import BlackwellNVFP4Microscaler
from qwen_learning.cross_expert_motif_compressor import (
    CrossExpertMotifCompressor,
    CrossExpertMotifMoELayer,
    PackedCrossExpertMotifLayer,
)
from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    PackedE8Weight,
    _VORONOI_SHIFT_VAL,
    _blocked_fwht,
    _fwht_sign_vector,
    _pack_u2_8_to_u16,
    _pad_to_fwht_mult8,
    _unpack_u16_to_u2_8,
    _voronoi_decode_e8,
    _voronoi_encode_e8,
)
from qwen_learning.leech24_tans_codec import (
    PackedLeech24TANSWeight,
    compress_leech24_with_tans,
    decode_leech24_points_from_tans,
    decompress_leech24_with_tans,
)
from qwen_learning.pass10_impossible_shatter import PackedBitNet158Weight
from qwen_learning.quality_boost_compression import (
    LDLQHessianContext,
    ldlq_e8_quantize,
    ldlq_e8_quantize_batch,
    prepare_ldlq_hessian_context,
)
from qwen_learning.tans_lattice_codec import (
    PackedTANSE8Weight,
    PackedTANSStream,
    _restore_packed_e8_from_tans,
    compress_e8_weight_with_tans,
    dequantize_tans_e8_weight,
    rebuild_decode_table_from_freqs,
    tans_encode_e8_codes,
)
from qwen_learning.vocab_ple_compressor import (
    PackedColdE8TANSTable,
    _solve_deadzone_fraction_for_bpw,
    build_deadzone_e8_256_codebook,
    dequantize_cold_rows_e8_tans,
    lookup_cold_rows_e8_tans,
)

MANIFEST_SCHEMA = "helix.stream_compress_hf_model.v1"
INDEX_FORMAT = "helix.adaptive_moe_hybrid.v1"
VERSION = "2.7.2"

SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
PLE_CODECS: tuple[str, ...] = ("auto", "ple_e8_tans", "ple_e8_2bit")
VORONOI_HEAL_MODES: tuple[str, ...] = ("zero_byte", "mezo", "kfac")
OT_ALIGN_METHODS: tuple[str, ...] = ("auto", "hungarian", "sinkhorn")
SPEED_CODESIGN_MODES: tuple[str, ...] = ("off", "rtx5090", "spark")
DEFAULT_CAL_TOKENS: int = 64
DEFAULT_IQ_HQ_CAL_TOKENS: int = 256
DEFAULT_HELDOUT_EVAL_TOKENS: int = 64
DEFAULT_PLE_TARGET_BPW: float = 1.80
DEFAULT_IQ_HQ_PLE_MIN_COSINE: float = 0.92
DEFAULT_IQ_HQ_MAX_COL_SCALE_RATIO: float = 2.0
DEFAULT_IQ_HQ_LDLQ_DAMP_RATIO: float = 0.10
DEFAULT_FUSED_3D_CACHE_MAX_BYTES: int = 4 * 1024 * 1024 * 1024  # 4.0 GiB per-layer fused-3D single-read cache cap
DEFAULT_VORONOI_BATCH_SIZE: int = 0  # 0 = auto memory-safe (<= 2.0 GiB peak scratch)
DEFAULT_VORONOI_BLOCK_CHUNK: int = 32
DEFAULT_VORONOI_MAX_SCRATCH_BYTES: int = 2 * 1024 * 1024 * 1024  # 2.0 GiB strict peak scratch cap for TurboVoronoi

UNIFIED_CODECS: tuple[str, ...] = (
    "bitnet158",
    "e8_shared_cold",
    "e8_tans_ldlq",
    "leech24_tans",
    "cross_expert_motif",
)
COMPRESS_MODES: tuple[str, ...] = ("llm", "omni")
COLD_CODECS: tuple[str, ...] = (
    "bitnet158",
    "e8_1bit",
    "e8_1p6bit",
    "e8_2bit",
    "e8_tans_ldlq",
    "leech24_tans",
    "cross_expert_motif",
)
WARM_CODECS: tuple[str, ...] = ("nvfp4_lorc", "e8_2bit", "e8_1p6bit")
_COLD_PAYLOAD_BPW: dict[str, float] = {
    "bitnet158": 1.61,
    "e8_1bit": 1.00,
    "e8_1p6bit": 1.60,
    "e8_2bit": 2.00,
    "e8_tans_ldlq": 0.39,
    "leech24_tans": 0.27,
    "cross_expert_motif": 0.155,
}
_WARM_PAYLOAD_BPW: dict[str, float] = {
    "nvfp4_lorc": 4.50,
    "e8_2bit": 2.00,
    "e8_1p6bit": 1.60,
}
_OMNI_CORTEX_RESERVE_GIB = 0.18  # Compact E8-2bit multimodal cortical lobes (vision/video/audio/music/3D/voice)
_OMNI_AUX_KEY_PREFIXES: tuple[str, ...] = (
    "omni_cortex.",
    "wild_cortex.",
    "voice_identity.",
    "vision_encoder.",
    "vision_tower.",
    "audio_encoder.",
    "audio_tower.",
    "video_encoder.",
    "music_encoder.",
    "omni_3d_cortex.",
    "visual.",
    "audio.",
    "model.visual.",
    "model.audio.",
    "model.vision_encoder.",
    "model.vision_tower.",
    "mtp.",
    "model.mtp.",
)
_PLE_EMBEDDING_KEY_TOKENS: tuple[str, ...] = (
    "ple_embedding",
    "ngram_embedding",
    "per_layer_embed",
)


def _is_omni_aux_key(key: str) -> bool:
    """Return True if a tensor key belongs to an optional multimodal Omni or auxiliary MTP module."""
    return key.startswith(_OMNI_AUX_KEY_PREFIXES)


def _is_ple_embedding_key(key: str) -> bool:
    """Return True if a tensor key is a giant Per-Layer / N-Gram Embedding lookup table shard."""
    low = key.lower()
    return any(tok in low for tok in _PLE_EMBEDDING_KEY_TOKENS)


def resolve_compression_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve `--device auto|cpu|cuda` (or `cuda:<idx>`) fail-closed to a `torch.device`."""
    if isinstance(device, torch.device):
        dev = device
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(f"Requested compression device {str(dev)!r}, but CUDA is not available")
            if dev.index is not None and dev.index >= torch.cuda.device_count():
                raise ValueError(f"Requested CUDA device index {dev.index}, available={torch.cuda.device_count()}")
        elif dev.type != "cpu":
            raise ValueError(f"Unsupported compression device {str(dev)!r}; expected 'cpu' or 'cuda'")
        return dev

    raw = str(device).strip().lower()
    if raw == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if raw == "cpu":
        return torch.device("cpu")
    if raw == "cuda" or raw.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested compression device {device!r}, but CUDA is not available")
        try:
            dev = torch.device(raw)
        except Exception as exc:
            raise ValueError(f"Invalid CUDA device specifier {device!r}: {exc}") from exc
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(f"Requested CUDA device index {dev.index}, available={torch.cuda.device_count()}")
        return dev
    raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'")


def _offload_to_cpu(obj: Any) -> Any:
    """Recursively move all non-CPU tensors inside packed compression structures to CPU RAM."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu") if obj.device.type != "cpu" else obj
    if isinstance(obj, dict):
        changed = False
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            nv = _offload_to_cpu(v)
            if nv is not v:
                changed = True
            out[k] = nv
        return out if changed else obj
    if isinstance(obj, list):
        items = [_offload_to_cpu(v) for v in obj]
        return items if any(nv is not ov for nv, ov in zip(items, obj)) else obj
    if isinstance(obj, tuple):
        items = [_offload_to_cpu(v) for v in obj]
        return tuple(items) if any(nv is not ov for nv, ov in zip(items, obj)) else obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        updates: dict[str, Any] = {}
        for f in dataclasses.fields(obj):
            if not f.init:
                continue
            ov = getattr(obj, f.name)
            nv = _offload_to_cpu(ov)
            if nv is not ov:
                updates[f.name] = nv
        return dataclasses.replace(obj, **updates) if updates else obj
    return obj


def _move_packed_e8_device_inplace(pkg: PackedE8Weight, dev: torch.device) -> torch.device:
    """Move all tensor fields of a `PackedE8Weight` onto `dev` in-place and return its prior device."""
    orig_dev = pkg.packed_codes.device
    if orig_dev == dev:
        return orig_dev
    for f in dataclasses.fields(pkg):
        val = getattr(pkg, f.name)
        if isinstance(val, torch.Tensor):
            if val.device != dev:
                setattr(pkg, f.name, val.detach().to(device=dev))
        elif isinstance(val, PackedE8Weight):
            _move_packed_e8_device_inplace(val, dev)
    return orig_dev


def _cleanup_device_cache(dev: torch.device) -> None:
    """Release cached GPU allocations cleanly after each layer/shard without affecting CPU runs."""
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap

# Standard safetensors dtype string -> (torch.dtype, element_size_bytes)
_SAFETENSORS_DTYPES: dict[str, tuple[torch.dtype, int]] = {
    "F64": (torch.float64, 8),
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I64": (torch.int64, 8),
    "I32": (torch.int32, 4),
    "I16": (torch.int16, 2),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),
}
if hasattr(torch, "uint16"):
    _SAFETENSORS_DTYPES["U16"] = (torch.uint16, 2)
if hasattr(torch, "uint32"):
    _SAFETENSORS_DTYPES["U32"] = (torch.uint32, 4)
if hasattr(torch, "uint64"):
    _SAFETENSORS_DTYPES["U64"] = (torch.uint64, 8)
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPES["F8_E4M3"] = (torch.float8_e4m3fn, 1)
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPES["F8_E5M2"] = (torch.float8_e5m2, 1)

# Layer key matching: model.layers.0.*, model.language_model.layers.0.*, transformer.layers.0.*
_LAYER_KEY_RE = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*(?:layers|h))\.(?P<idx>\d+)\.(?P<rest>.+)$"
)
# MoE router gate (excludes shared_expert_gate.weight and experts.*.gate_proj.weight)
_ROUTER_GATE_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.(?:gate|router)\.weight$"
)
# Per-expert 2D weight keys (Qwen2/3-MoE, GLM-4.5, DeepSeek, Mixtral, etc.)
_PER_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.experts\.(?P<eid>\d+)\."
    r"(?P<proj>up_proj|down_proj|gate_proj|gate_up_proj|w1|w2|w3)\.weight$"
)
# Fused 3D expert bank keys (Qwen3/4-MoE, Llama-4, etc.)
_FUSED_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.experts\."
    r"(?P<proj>gate_up_proj|up_proj|down_proj|gate_proj)(?:\.weight)?$"
)

# Canonical DGX Spark GB10 target MoE presets for instant `--dry-run-budget --preset ...`
SPARK_MOE_PRESETS: dict[str, dict[str, Any]] = {
    "qwen4-35b-a3b": {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForCausalLM"],
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "intermediate_size": 2048,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 1024,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "vocab_size": 248320,
        "first_k_dense_replace": 0,
    },
    "glm-355b-moe": {
        "model_type": "glm4_moe",
        "architectures": ["Glm4MoeForCausalLM"],
        "num_hidden_layers": 92,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1536,
        "n_shared_experts": 1,
        "n_routed_experts": 160,
        "num_experts_per_tok": 8,
        "vocab_size": 151552,
        "first_k_dense_replace": 3,
    },
    "qwen-397b-moe": {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": 85,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536,
        "num_experts": 192,
        "num_experts_per_tok": 8,
        "vocab_size": 151936,
        "first_k_dense_replace": 0,
    },
    "deepseek-v3-671b": {
        "model_type": "deepseek_v3",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "vocab_size": 129280,
        "first_k_dense_replace": 3,
    },
    "kimi-k2-1t": {
        "model_type": "kimi_k2",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "vocab_size": 163840,
        "first_k_dense_replace": 1,
    },
    "kimi-k3-1-pro": {
        "model_type": "kimi_k3_pro",
        "architectures": ["DeepseekV3ForCausalLM"],
        "num_hidden_layers": 76,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "n_shared_experts": 1,
        "n_routed_experts": 896,
        "num_experts_per_tok": 8,
        "vocab_size": 163840,
        "first_k_dense_replace": 2,
    },
}


# =============================================================================
# 1. Atomic Persistence, Cryptographic Hashing & Bit-Packed Signs
# =============================================================================

def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_save_safetensors(
    path: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Atomically serialize tensors to `.safetensors`, fsync, replace, and return (nbytes, sha256)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    # Ensure every tensor is contiguous CPU tensor with zero shared-storage aliasing
    clean: dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        t = v.detach().to("cpu").contiguous()
        # Prevent safetensors shared-storage rejection if caller sliced or aliased a tensor
        if t.untyped_storage().size() != t.numel() * t.element_size():
            t = t.clone()
        clean[k] = t
    try:
        save_file(clean, str(tmp), metadata=metadata or {})
        with tmp.open("rb") as fh:
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
        nbytes = int(path.stat().st_size)
        digest = _sha256_file(path)
        return nbytes, digest
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `base_dir` (blocks path traversal / absolute escapes)."""
    raw = str(rel_path).strip()
    if not raw or Path(raw).is_absolute():
        raise ValueError(f"Shard path must be relative to checkpoint root: {rel_path!r}")
    root = base_dir.resolve()
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Shard path escapes checkpoint directory: {rel_path!r}") from exc
    return target


def _pack_signs_bits(signs: torch.Tensor) -> torch.Tensor:
    """Bit-pack `+-1` sign tensor of shape `(..., N)` into `uint8` `(..., ceil(N/8))`."""
    s = (signs.detach().to("cpu") > 0).to(torch.uint8)
    orig_shape = list(s.shape)
    n = int(orig_shape[-1])
    pad = (8 - (n % 8)) % 8
    if pad:
        s = F.pad(s, (0, pad), value=0)
    s_grp = s.reshape(*orig_shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype=torch.uint8)
    return (s_grp << shifts).sum(dim=-1).to(torch.uint8).contiguous()


def _unpack_signs_bits(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Bit-exact unpack from `uint8` `(..., ceil(N/8))` back to float32 `+-1` `(..., N)`."""
    p = packed.detach().to("cpu").to(torch.uint8)
    shifts = torch.arange(8, dtype=torch.uint8)
    bits = ((p.unsqueeze(-1) >> shifts) & 1).reshape(*p.shape[:-1], -1)[..., :n]
    return (bits.to(torch.float32) * 2.0 - 1.0).contiguous()


def _safe_open_supports_pread() -> bool:
    try:
        sig = inspect.signature(safe_open)
        return "backend" in sig.parameters
    except (TypeError, ValueError):
        return False


def _drop_os_page_cache(fd: int) -> None:
    """Advise POSIX kernel to release page-cache pages for a finished source shard."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is not None and dontneed is not None:
        try:
            fadvise(fd, 0, 0, dontneed)
        except OSError:
            pass


# =============================================================================
# 2. Zero-MMAP `pread`/Seek & `safe_open(backend="pread")` Safetensors Reader
# =============================================================================

class _PreadSafetensorsFile:
    """Zero-mmap positioned-read `.safetensors` reader with direct row slicing.

    Reads ONLY the exact byte range of a requested tensor (or a single leading-axis
    slice `tensor[idx]` of a fused 3D expert bank!) via `os.pread` on POSIX or
    positioned `seek+read` on Windows — zero `mmap` VMAs and zero GB10 host-anon
    shadow even across 800 GB checkpoints!
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file_size = int(self.path.stat().st_size)
        if self._file_size < 8:
            raise ValueError(f"Truncated safetensors file ({self._file_size} bytes): {self.path}")
        self._fh = self.path.open("rb")
        self._fd = self._fh.fileno()
        try:
            hdr_len_bytes = self._read_exact(0, 8)
            hdr_len = int(struct.unpack("<Q", hdr_len_bytes)[0])
            if hdr_len <= 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > self._file_size:
                raise ValueError(f"Invalid safetensors header length {hdr_len} in {self.path}")
            hdr_raw = self._read_exact(8, hdr_len)
            header = json.loads(hdr_raw.decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError(f"Malformed safetensors header in {self.path}")
            self._data_base = 8 + hdr_len
            self._metadata: dict[str, str] = {}
            self._tensors: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
            data_bytes_total = self._file_size - self._data_base
            for k, v in header.items():
                if k == "__metadata__":
                    if isinstance(v, dict):
                        self._metadata = {str(mk): str(mv) for mk, mv in v.items()}
                    continue
                if not isinstance(v, dict):
                    raise ValueError(f"Invalid tensor entry {k!r} in {self.path}")
                dtype_str = str(v["dtype"])
                shape = tuple(int(d) for d in v["shape"])
                start, end = int(v["data_offsets"][0]), int(v["data_offsets"][1])
                if start < 0 or end < start or end > data_bytes_total:
                    raise ValueError(
                        f"Out-of-bounds data_offsets [{start}, {end}] for {k!r} in {self.path}"
                    )
                if dtype_str in _SAFETENSORS_DTYPES:
                    _, esize = _SAFETENSORS_DTYPES[dtype_str]
                    expected = int(math.prod(shape)) * esize if shape else esize
                    if end - start != expected:
                        raise ValueError(
                            f"Byte length mismatch for {k!r}: got {end - start}, expected {expected}"
                        )
                self._tensors[k] = (dtype_str, shape, start, end)
        except Exception:
            self.close()
            raise

    def _read_exact(self, offset: int, nbytes: int) -> bytearray:
        if nbytes == 0:
            return bytearray()
        pread = getattr(os, "pread", None)
        if pread is not None:
            out = bytearray(nbytes)
            mv = memoryview(out)
            pos = 0
            while pos < nbytes:
                chunk = pread(self._fd, nbytes - pos, offset + pos)
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {self.path} at offset {offset + pos}")
                mv[pos : pos + len(chunk)] = chunk
                pos += len(chunk)
            return out
        self._fh.seek(offset)
        out = bytearray(nbytes)
        mv = memoryview(out)
        pos = 0
        while pos < nbytes:
            n = self._fh.readinto(mv[pos:])
            if not n:
                raise EOFError(f"Unexpected EOF reading {self.path} at offset {offset + pos}")
            pos += n
        return out

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def metadata(self) -> dict[str, str]:
        return dict(self._metadata)

    def get_info(self, key: str) -> tuple[str, tuple[int, ...], int]:
        """Return `(dtype_str, shape, nbytes)` without reading tensor payload."""
        dtype_str, shape, start, end = self._tensors[key]
        return dtype_str, shape, end - start

    def get_tensor(self, key: str) -> torch.Tensor:
        dtype_str, shape, start, end = self._tensors[key]
        if dtype_str not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key!r}")
        dt, _ = _SAFETENSORS_DTYPES[dtype_str]
        nbytes = end - start
        if nbytes == 0:
            return torch.empty(shape, dtype=dt)
        raw = self._read_exact(self._data_base + start, nbytes)
        return torch.frombuffer(raw, dtype=dt).reshape(shape).clone()

    def get_leading_slice(self, key: str, idx: int) -> torch.Tensor:
        """Read ONLY `tensor[idx]` via exact byte offset — zero full-tensor load!"""
        dtype_str, shape, start, end = self._tensors[key]
        if not shape:
            raise ValueError(f"Cannot slice 0-D tensor {key!r}")
        dim0 = int(shape[0])
        i = int(idx)
        if i < 0:
            i += dim0
        if not (0 <= i < dim0):
            raise IndexError(f"Slice index {idx} out of range for shape {shape}")
        if dtype_str not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key!r}")
        dt, esize = _SAFETENSORS_DTYPES[dtype_str]
        sub_shape = shape[1:]
        row_elems = int(math.prod(sub_shape)) if sub_shape else 1
        row_bytes = row_elems * esize
        if row_bytes == 0:
            return torch.empty(sub_shape, dtype=dt)
        slice_off = self._data_base + start + i * row_bytes
        if start + (i + 1) * row_bytes > end:
            raise ValueError(f"Slice {idx} exceeds tensor bounds for {key!r}")
        raw = self._read_exact(slice_off, row_bytes)
        return torch.frombuffer(raw, dtype=dt).reshape(sub_shape).clone()

    def close(self) -> None:
        fh = getattr(self, "_fh", None)
        if fh is not None and not fh.closed:
            _drop_os_page_cache(self._fd)
            fh.close()

    def __enter__(self) -> _PreadSafetensorsFile:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False


class StreamingCheckpointStore:
    """Layer-streaming shard store supporting `pread` (zero-mmap) and `safe_open(backend='pread')`.

    Opens at most a small bounded LRU of shard handles and provides `release_all()`
    after each layer so zero file descriptors or page-cache shadows linger across layers.
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        reader_backend: str = "auto",
        max_open_shards: int = 4,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        if reader_backend not in ("auto", "pread", "safe_open"):
            raise ValueError(f"reader_backend must be 'auto', 'pread', or 'safe_open', got {reader_backend!r}")
        self._has_native_pread = _safe_open_supports_pread()
        if reader_backend == "auto":
            # Prefer native safetensors pread when installed (e.g., Spark 0.8.0); otherwise pure-Python pread (zero mmap!)
            self.resolved_backend = "safe_open_pread" if self._has_native_pread else "pread"
        elif reader_backend == "pread":
            self.resolved_backend = "pread"
        else:
            self.resolved_backend = "safe_open_pread" if self._has_native_pread else "safe_open_mmap"
        self.zero_mmap = self.resolved_backend in ("pread", "safe_open_pread")
        self.max_open_shards = max(1, int(max_open_shards))
        self._handles: dict[str, Any] = {}
        self._handle_order: list[str] = []

        index_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"
        self.weight_map: dict[str, str] = {}
        self.source_shards: list[str] = []
        if index_path.is_file():
            raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
            wm = raw_idx.get("weight_map")
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Empty or malformed weight_map in {index_path}")
            seen: set[str] = set()
            for k, shard_rel in wm.items():
                resolved = _safe_resolve_under(self.model_dir, str(shard_rel))
                if not resolved.is_file():
                    raise FileNotFoundError(f"Missing shard referenced by index: {shard_rel}")
                self.weight_map[str(k)] = str(shard_rel)
                if str(shard_rel) not in seen:
                    seen.add(str(shard_rel))
                    self.source_shards.append(str(shard_rel))
        elif single_path.is_file():
            with _PreadSafetensorsFile(single_path) as pf:
                for k in pf.keys():
                    self.weight_map[k] = "model.safetensors"
            self.source_shards = ["model.safetensors"]
        else:
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor model.safetensors found in {self.model_dir}"
            )

        # Lightweight shape/dtype cache populated on demand via header reads only
        self._info_cache: dict[str, tuple[str, tuple[int, ...], int]] = {}

    def _open_shard(self, shard_rel: str) -> Any:
        if shard_rel in self._handles:
            return self._handles[shard_rel]
        while len(self._handle_order) >= self.max_open_shards:
            evict = self._handle_order.pop(0)
            h_old = self._handles.pop(evict, None)
            self._close_handle(h_old)
        shard_path = _safe_resolve_under(self.model_dir, shard_rel)
        if self.resolved_backend == "pread":
            handle = _PreadSafetensorsFile(shard_path)
        elif self.resolved_backend == "safe_open_pread":
            handle = safe_open(str(shard_path), framework="pt", device="cpu", backend="pread")  # type: ignore[call-arg]
        else:
            handle = safe_open(str(shard_path), framework="pt", device="cpu")
        self._handles[shard_rel] = handle
        self._handle_order.append(shard_rel)
        return handle

    @staticmethod
    def _close_handle(handle: Any) -> None:
        if handle is None:
            return
        if isinstance(handle, _PreadSafetensorsFile):
            handle.close()
        elif hasattr(handle, "__exit__"):
            try:
                handle.__exit__(None, None, None)
            except Exception:
                pass

    def release_all(self) -> None:
        for h in list(self._handles.values()):
            self._close_handle(h)
        self._handles.clear()
        self._handle_order.clear()

    def get_tensor_info(self, key: str) -> tuple[str, tuple[int, ...], int]:
        """Return `(dtype_str, shape, nbytes)` from header only (zero payload read)."""
        if key in self._info_cache:
            return self._info_cache[key]
        shard_rel = self.weight_map[key]
        shard_path = _safe_resolve_under(self.model_dir, shard_rel)
        with _PreadSafetensorsFile(shard_path) as pf:
            for k in pf.keys():
                self._info_cache[k] = pf.get_info(k)
        return self._info_cache[key]

    def get_tensor(self, key: str) -> torch.Tensor:
        shard_rel = self.weight_map[key]
        handle = self._open_shard(shard_rel)
        return handle.get_tensor(key)

    def get_leading_slice(self, key: str, idx: int) -> torch.Tensor:
        """Read ONLY `tensor[idx]` without materializing the full 3D tensor."""
        shard_rel = self.weight_map[key]
        handle = self._open_shard(shard_rel)
        if isinstance(handle, _PreadSafetensorsFile):
            return handle.get_leading_slice(key, idx)
        # safetensors `safe_open` slice object reads only the requested leading index
        return handle.get_slice(key)[int(idx)].clone()

    def close(self) -> None:
        self.release_all()

    def __enter__(self) -> StreamingCheckpointStore:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False


# =============================================================================
# 3. Universal HF MoE Config Parsing & `--dry-run-budget` Estimator (35B -> 400B+)
# =============================================================================

def _extract_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Unwrap nested `text_config` (VL/Omni checkpoints) while retaining top-level fallbacks."""
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        merged = dict(cfg)
        merged.update(tc)
        return merged
    return dict(cfg)


def parse_hf_moe_config(cfg_raw: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized MoE architectural parameters from any HF `config.json`."""
    cfg = _extract_text_config(cfg_raw)
    num_layers = int(
        cfg.get("num_hidden_layers")
        or cfg.get("n_layer")
        or cfg.get("num_layers")
        or 0
    )
    hidden_size = int(
        cfg.get("hidden_size")
        or cfg.get("d_model")
        or cfg.get("n_embd")
        or 0
    )
    vocab_size = int(cfg.get("vocab_size") or 0)
    num_experts = int(
        cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_routed_experts")
        or cfg.get("moe_num_experts")
        or 0
    )
    top_k = int(
        cfg.get("num_experts_per_tok")
        or cfg.get("num_selected_experts")
        or cfg.get("top_k")
        or cfg.get("n_experts_per_token")
        or (min(8, num_experts) if num_experts > 0 else 0)
    )
    dense_inter = int(cfg.get("intermediate_size") or (hidden_size * 4))
    moe_inter = int(
        cfg.get("moe_intermediate_size")
        or cfg.get("expert_intermediate_size")
        or dense_inter
    )
    shared_inter = int(cfg.get("shared_expert_intermediate_size") or 0)
    if shared_inter == 0 and int(cfg.get("n_shared_experts") or 0) > 0:
        shared_inter = int(cfg["n_shared_experts"]) * moe_inter

    first_k_dense = int(cfg.get("first_k_dense_replace") or 0)
    mlp_only = cfg.get("mlp_only_layers") or []
    decoder_sparse_step = max(1, int(cfg.get("decoder_sparse_step") or 1))
    if num_experts <= 1:
        dense_layers = num_layers
        moe_layers = 0
    else:
        dense_set = set(range(min(first_k_dense, num_layers)))
        for idx in mlp_only:
            if 0 <= int(idx) < num_layers:
                dense_set.add(int(idx))
        for idx in range(num_layers):
            if ((idx + 1) % decoder_sparse_step) != 0:
                dense_set.add(idx)
        dense_layers = len(dense_set)
        moe_layers = num_layers - dense_layers

    tie_embeddings = bool(cfg.get("tie_word_embeddings", False))
    ple_vocab = int(cfg.get("ngram_vocab_size") or 0)
    ple_dim = int(cfg.get("ple_hidden_size") or hidden_size)
    ple_params = ple_vocab * ple_dim if ple_vocab > 0 else 0

    archs = cfg_raw.get("architectures") or cfg.get("architectures") or []
    model_name = (
        str(cfg_raw.get("_name_or_path") or "")
        or (str(archs[0]) if archs else str(cfg.get("model_type") or "hf-moe"))
    )
    return {
        "model_name": Path(model_name).name if ("/" in model_name or "\\" in model_name) else model_name,
        "model_type": str(cfg.get("model_type") or "unknown"),
        "architectures": [str(a) for a in archs],
        "num_layers": num_layers,
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "tie_word_embeddings": tie_embeddings,
        "num_experts": num_experts,
        "top_k": top_k,
        "dense_intermediate_size": dense_inter,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "ple_params": ple_params,
    }


def resolve_unified_codec_preset(
    *,
    codec: str | None = None,
    stack_all: bool = False,
    iq_hq: bool = False,
    cold_codec: str = "bitnet158",
    warm_codec: str = "nvfp4_lorc",
    stack_shared_basis: bool | None = None,
    compress_embeddings: bool = False,
    top_m_hero: int = 16,
    top_m_warm: int = -1,
    compress_mode: str = "llm",
) -> dict[str, Any]:
    """Resolve Wave 6 `--codec`, `--stack-all`, `--iq-hq`, and `--compress-mode` onto 3-tier codec parameters."""
    if compress_mode not in COMPRESS_MODES:
        raise ValueError(f"Unsupported compress_mode {compress_mode!r}; expected one of {COMPRESS_MODES}")
    eff_codec = codec
    if stack_all and eff_codec is None:
        eff_codec = "cross_expert_motif"
    if eff_codec is not None and eff_codec not in UNIFIED_CODECS:
        raise ValueError(f"Unsupported --codec {eff_codec!r}; expected one of {UNIFIED_CODECS}")

    eff_cold = cold_codec
    eff_warm = warm_codec
    eff_shared = stack_shared_basis
    eff_emb = bool(compress_embeddings)
    eff_hero = int(top_m_hero)
    eff_w_cnt = int(top_m_warm)
    backbone_e8_ldlq = False

    if iq_hq and eff_codec is None and not stack_all:
        if cold_codec == "bitnet158":
            eff_cold = "e8_2bit"
        if warm_codec == "nvfp4_lorc":
            eff_warm = "e8_2bit"
        if eff_shared is None:
            eff_shared = True
    elif eff_codec == "bitnet158":
        eff_cold = "bitnet158"
        if eff_shared is None:
            eff_shared = True
    elif eff_codec == "e8_shared_cold":
        eff_cold = "e8_1p6bit"
        if warm_codec == "nvfp4_lorc":
            eff_warm = "e8_2bit"
        if eff_shared is None:
            eff_shared = True
    elif eff_codec == "e8_tans_ldlq":
        eff_cold = "e8_tans_ldlq"
        if warm_codec == "nvfp4_lorc":
            eff_warm = "e8_2bit"
        if eff_shared is None:
            eff_shared = True
    elif eff_codec == "leech24_tans":
        eff_cold = "leech24_tans"
        if warm_codec == "nvfp4_lorc":
            eff_warm = "e8_1p6bit"
        if eff_shared is None:
            eff_shared = True
    elif eff_codec == "cross_expert_motif":
        eff_cold = "cross_expert_motif"
        if warm_codec == "nvfp4_lorc":
            eff_warm = "e8_1p6bit"
        eff_shared = False

    if stack_all:
        eff_emb = True
        backbone_e8_ldlq = True
        if int(top_m_hero) == 16 and eff_cold == "cross_expert_motif":
            eff_hero = 6
        if int(top_m_warm) < 0 and eff_cold == "cross_expert_motif":
            eff_w_cnt = 0

    return {
        "unified_codec": eff_codec,
        "stack_all": bool(stack_all),
        "iq_hq": bool(iq_hq),
        "compress_mode": str(compress_mode),
        "cold_codec": eff_cold,
        "warm_codec": eff_warm,
        "stack_shared_basis": eff_shared,
        "compress_embeddings": eff_emb,
        "top_m_hero": eff_hero,
        "top_m_warm": eff_w_cnt,
        "backbone_e8_ldlq": backbone_e8_ldlq,
    }


def _resolve_codec_options(
    *,
    cold_codec: str = "bitnet158",
    warm_codec: str = "nvfp4_lorc",
    stack_shared_basis: bool | None = None,
    top_m_hero: int = 16,
    top_m_warm: int = -1,
    num_experts: int = 0,
    min_warm_cosine: float | None = None,
    min_cold_cosine: float | None = None,
    min_hero_cosine: float = 0.9990,
) -> dict[str, Any]:
    """Validate and resolve 3-tier Hero/Warm/Cold codec settings cleanly."""
    if cold_codec not in COLD_CODECS:
        raise ValueError(f"Unsupported cold_codec {cold_codec!r}; expected one of {COLD_CODECS}")
    if warm_codec not in WARM_CODECS:
        raise ValueError(f"Unsupported warm_codec {warm_codec!r}; expected one of {WARM_CODECS}")
    if cold_codec == "cross_expert_motif":
        use_shared = False
    elif stack_shared_basis is None:
        use_shared = cold_codec in ("bitnet158", "e8_tans_ldlq", "leech24_tans")
    else:
        use_shared = bool(stack_shared_basis)
    if cold_codec == "bitnet158" and not use_shared:
        raise ValueError(
            "cold_codec='bitnet158' requires shared-basis stacking (--stack-shared-basis); "
            "use e8_1bit, e8_1p6bit, e8_2bit, or cross_expert_motif for unstacked cold codecs"
        )
    if num_experts > 0:
        m_hero = max(0, min(int(top_m_hero), int(num_experts)))
        rem = max(0, int(num_experts) - m_hero)
        if int(top_m_warm) < 0:
            if warm_codec == "nvfp4_lorc" or cold_codec == "cross_expert_motif":
                m_warm = 0
            else:
                m_warm = min(rem, max(max(1, m_hero), int(num_experts) // 8))
        else:
            m_warm = min(rem, max(0, int(top_m_warm)))
        m_cold = max(0, rem - m_warm)
    else:
        m_hero, m_warm, m_cold = 0, 0, 0

    if min_warm_cosine is None:
        if warm_codec == "nvfp4_lorc":
            eff_warm_cos = float(min_hero_cosine)
        elif warm_codec == "e8_2bit":
            eff_warm_cos = 0.980
        else:
            eff_warm_cos = 0.960
    else:
        eff_warm_cos = float(min_warm_cosine)

    if min_cold_cosine is None:
        if cold_codec == "cross_expert_motif":
            eff_cold_cos = 0.960
        elif cold_codec == "e8_tans_ldlq":
            eff_cold_cos = 0.990
        elif cold_codec == "leech24_tans":
            eff_cold_cos = 0.950
        elif cold_codec == "e8_1bit" and not use_shared:
            eff_cold_cos = 0.78
        else:
            eff_cold_cos = 0.85
    else:
        eff_cold_cos = float(min_cold_cosine)

    return {
        "cold_codec": cold_codec,
        "warm_codec": warm_codec,
        "stack_shared_basis": use_shared,
        "m_hero": m_hero,
        "m_warm": m_warm,
        "m_cold": m_cold,
        "min_warm_cosine": eff_warm_cos,
        "min_cold_cosine": eff_cold_cos,
    }


def estimate_hf_model_spark_budget(
    cfg_raw: dict[str, Any],
    *,
    codec: str | None = None,
    stack_all: bool = False,
    iq_hq: bool = False,
    compress_mode: str = "llm",
    top_m_hero: int = 16,
    top_m_warm: int = -1,
    hero_svd_rank: int = 16,
    warm_tower_rank: int = 16,
    cold_shared_rank: int = 16,
    warm_codec: str = "nvfp4_lorc",
    cold_codec: str = "bitnet158",
    stack_shared_basis: bool | None = None,
    compress_embeddings: bool = False,
    mean_adaptive_k: float | None = None,
    spark_bandwidth_gbs: float = 273.0,
    spark_total_ram_gib: float = 128.0,
    spark_os_reserve_gib: float = 8.0,
) -> dict[str, Any]:
    """Predict exact Spark GB10 compressed footprint, `b/w`, peak streaming RAM & decode `tok/s`."""
    uni = resolve_unified_codec_preset(
        codec=codec,
        stack_all=stack_all,
        iq_hq=iq_hq,
        cold_codec=cold_codec,
        warm_codec=warm_codec,
        stack_shared_basis=stack_shared_basis,
        compress_embeddings=compress_embeddings,
        top_m_hero=top_m_hero,
        top_m_warm=top_m_warm,
        compress_mode=compress_mode,
    )
    cold_codec = str(uni["cold_codec"])
    warm_codec = str(uni["warm_codec"])
    stack_shared_basis = uni["stack_shared_basis"]
    compress_embeddings = bool(uni["compress_embeddings"])
    top_m_hero = int(uni["top_m_hero"])
    top_m_warm = int(uni["top_m_warm"])
    backbone_e8_ldlq = bool(uni["backbone_e8_ldlq"])
    eff_mode = str(uni["compress_mode"])

    spec = parse_hf_moe_config(cfg_raw)
    n_layers = spec["num_layers"]
    n_dense = spec["dense_layers"]
    n_moe = spec["moe_layers"]
    d = spec["hidden_size"]
    v = spec["vocab_size"]
    e_cnt = spec["num_experts"]
    top_k = max(1, spec["top_k"]) if e_cnt > 0 else 1
    h_dense = spec["dense_intermediate_size"]
    h_moe = spec["moe_intermediate_size"]
    h_shared = spec["shared_expert_intermediate_size"]
    if n_layers <= 0 or d <= 0:
        raise ValueError(f"Invalid HF config dimensions: num_layers={n_layers}, hidden_size={d}")

    opts = _resolve_codec_options(
        cold_codec=cold_codec,
        warm_codec=warm_codec,
        stack_shared_basis=stack_shared_basis,
        top_m_hero=top_m_hero,
        top_m_warm=top_m_warm,
        num_experts=e_cnt,
    )
    use_shared = bool(opts["stack_shared_basis"])

    # Parameter accounting (3 SwiGLU projections per expert/MLP, 4*D^2 attention/DeltaNet backbone)
    embed_mult = 1 if spec["tie_word_embeddings"] else 2
    embed_params = embed_mult * v * d + spec["ple_params"]
    attn_per_layer = 4 * d * d
    dense_mlp_per_layer = 3 * d * h_dense
    shared_exp_per_layer = 3 * d * h_shared
    expert_mat_elems = d * h_moe
    expert_params_per_e = 3 * expert_mat_elems
    router_params_per_layer = e_cnt * d

    backbone_layer_params = (
        n_layers * attn_per_layer
        + n_dense * dense_mlp_per_layer
        + n_moe * shared_exp_per_layer
    )
    router_params = n_moe * router_params_per_layer
    total_expert_params = n_moe * e_cnt * expert_params_per_e
    total_params = embed_params + backbone_layer_params + router_params + total_expert_params
    full_bf16_gib = (total_params * 2.0) / float(1024 ** 3)

    # Hero / Backbone storage rate: NVFP4+SVD (4.5+ b/w) OR E8-2bit LDLQ (`2.04 b/w`) under `--stack-all`
    r_hero = max(1, int(hero_svd_rank))
    r_warm = max(0, int(warm_tower_rank))
    r_cold = max(1, int(cold_shared_rank))
    if backbone_e8_ldlq:
        backbone_bpw = 2.04
        hero_bpw = 2.04
        hero_bytes_per_mat = int(hero_bpw * expert_mat_elems / 8.0) if expert_mat_elems > 0 else 0
    else:
        if expert_mat_elems > 0:
            hero_bytes_per_mat = int(4.5 * expert_mat_elems / 8.0) + (d + h_moe) * r_hero * 2
            hero_bpw = 8.0 * hero_bytes_per_mat / float(expert_mat_elems)
        else:
            hero_bytes_per_mat = 0
            hero_bpw = 4.5 + 32.0 * r_hero / max(1.0, float(d))
        attn_mat_bytes = int(4.5 * d * d / 8.0) + (2 * d) * r_hero * 2
        backbone_bpw = 8.0 * attn_mat_bytes / float(d * d)

    backbone_bytes = int(backbone_layer_params * (backbone_bpw / 8.0))
    router_bytes = router_params * 2  # lossless BF16

    if compress_embeddings:
        embed_bpw = 4.50 if backbone_e8_ldlq else backbone_bpw
        embed_bytes = int(embed_params * (embed_bpw / 8.0))
    else:
        embed_bytes = embed_params * 2  # lossless BF16 protects logits & ΔPPL

    omni_cortex_bytes = int(_OMNI_CORTEX_RESERVE_GIB * (1024 ** 3)) if eff_mode == "omni" else 0

    # 3-Tier MoE Experts: Top-M Hero + Warm + Cold
    if n_moe > 0 and e_cnt > 0:
        m_hero = int(opts["m_hero"])
        m_warm = int(opts["m_warm"])
        m_cold = int(opts["m_cold"])
        hero_expert_bytes = n_moe * m_hero * 3 * hero_bytes_per_mat

        if m_warm > 0:
            if warm_codec == "nvfp4_lorc":
                warm_bytes_per_mat = int(4.5 * expert_mat_elems / 8.0) + (d + h_moe) * max(1, r_warm) * 2
            else:
                warm_pay_bpw = _WARM_PAYLOAD_BPW[warm_codec]
                warm_bytes_per_mat = (
                    int(warm_pay_bpw * expert_mat_elems / 8.0)
                    + (d + h_moe) * 2
                    + ((d + h_moe) * r_warm * 2 if r_warm > 0 else 0)
                )
            warm_expert_bytes = n_moe * m_warm * 3 * warm_bytes_per_mat
            warm_bpw = 8.0 * warm_bytes_per_mat / float(expert_mat_elems)
        else:
            warm_expert_bytes = 0
            warm_bpw = 0.0

        if m_cold > 0:
            if cold_codec == "cross_expert_motif":
                # Sprint 6B measured asymptotic Cross-Expert Micro-Motif + Block-LDLQ + 32-way tANS:
                # 16-D shared dictionary (8 KB) + 4 KB tANS table + amortized E8-2bit shared mean & Tucker subspace
                base_motif_bpw = 0.145 if m_cold >= 256 else (0.175 if m_cold >= 128 else 0.220)
                shared_mean_b = int(2.04 * expert_mat_elems / 8.0)
                subspace_b = (d + h_moe) * 4 * 2 + m_cold * 16 * 2  # rank-4 shared subspace + tiny FP16 cores
                dict_and_tans_b = 12_288 + 704
                per_cold_mat = int(base_motif_bpw * expert_mat_elems / 8.0) + max(d, h_moe) * 2
                cold_layer_bytes = 3 * (shared_mean_b + subspace_b + dict_and_tans_b + m_cold * per_cold_mat)
            elif use_shared:
                cold_pay_bpw = _COLD_PAYLOAD_BPW[cold_codec]
                shared_per_mat = int(4.5 * expert_mat_elems / 8.0) + (d + h_moe) * r_cold * 2
                if cold_codec == "bitnet158":
                    scale_extra = max(d, h_moe) // 8
                elif cold_codec in ("e8_tans_ldlq", "leech24_tans"):
                    scale_extra = max(d, h_moe) * 2 + 704 + (1152 if cold_codec == "leech24_tans" else 0)
                else:
                    scale_extra = max(d, h_moe) * 2
                per_cold_mat = int(cold_pay_bpw * expert_mat_elems / 8.0) + r_cold * 2 + scale_extra
                cold_layer_bytes = 3 * (shared_per_mat + m_cold * per_cold_mat)
            else:
                cold_pay_bpw = _COLD_PAYLOAD_BPW[cold_codec]
                per_cold_mat = int(cold_pay_bpw * expert_mat_elems / 8.0) + max(d, h_moe) * 2
                cold_layer_bytes = 3 * (m_cold * per_cold_mat)
            cold_expert_bytes = n_moe * cold_layer_bytes
            cold_bpw = 8.0 * cold_layer_bytes / float(m_cold * expert_params_per_e)
        else:
            cold_expert_bytes = 0
            cold_bpw = 0.0
    else:
        m_hero, m_warm, m_cold = 0, 0, 0
        hero_expert_bytes = 0
        warm_expert_bytes = 0
        cold_expert_bytes = 0
        warm_bpw = 0.0
        cold_bpw = 0.0

    total_compressed_bytes = (
        embed_bytes
        + backbone_bytes
        + router_bytes
        + hero_expert_bytes
        + warm_expert_bytes
        + cold_expert_bytes
        + omni_cortex_bytes
    )
    total_compressed_gib = total_compressed_bytes / float(1024 ** 3)
    blended_bpw = 8.0 * total_compressed_bytes / max(1.0, float(total_params))
    compression_x = full_bf16_gib / max(1e-6, total_compressed_gib)

    # Peak streaming RAM during zero-mmap `os.pread` compression (chunked O(16) experts for motif, O(1) for others):
    one_expert_fp32_bytes = 3 * expert_mat_elems * 4 if e_cnt > 0 else 3 * d * h_dense * 4
    one_compressed_layer_bytes = (
        (backbone_bytes + router_bytes + hero_expert_bytes + warm_expert_bytes + cold_expert_bytes)
        // max(1, n_layers)
    )
    if cold_codec == "cross_expert_motif":
        # Chunked streaming motif fit: 16-expert projection window (1 projection at a time = expert_mat_elems * 4 * 16)
        motif_window_bytes = 16 * expert_mat_elems * 4 + (d * d * 8 if d <= 8192 else 0)
        sketch_bytes = motif_window_bytes
    else:
        sketch_bytes = ((d + h_moe) * (r_cold + 8) * 4 * 2) if use_shared else 0
    est_stream_peak_ram_gib = (
        one_expert_fp32_bytes * 2 + one_compressed_layer_bytes * 2 + sketch_bytes + 256 * 1024 * 1024
    ) / float(1024 ** 3)

    # Active decode bandwidth per token (BF16 static Top-K vs 3-Tier Hybrid + Entropy-Adaptive Top-k)
    eff_adaptive_k = float(mean_adaptive_k) if mean_adaptive_k is not None else max(2.0, top_k * 0.525)
    eff_adaptive_k = min(float(top_k), max(1.0, eff_adaptive_k))
    active_static_bf16_bytes = (
        backbone_layer_params * 2
        + router_params * 2
        + (n_moe * top_k * expert_params_per_e * 2 if n_moe > 0 else 0)
    )
    if e_cnt > 0:
        hero_frac = min(0.65, max(0.0, float(m_hero) / float(e_cnt) * 2.5)) if m_hero > 0 else 0.0
        warm_frac = min(1.0 - hero_frac, float(m_warm) / float(e_cnt) * 1.8) if m_warm > 0 else 0.0
        cold_frac = max(0.0, 1.0 - hero_frac - warm_frac)
        active_expert_bpw = (
            hero_frac * hero_bpw
            + warm_frac * (warm_bpw if m_warm > 0 else hero_bpw)
            + cold_frac * (cold_bpw if m_cold > 0 else hero_bpw)
        )
    else:
        active_expert_bpw = backbone_bpw
    active_adapt_comp_bytes = (
        backbone_bytes
        + router_bytes
        + (int(n_moe * eff_adaptive_k * expert_params_per_e * (active_expert_bpw / 8.0)) if n_moe > 0 else 0)
    )
    est_tok_s_bf16 = (spark_bandwidth_gbs * 1e9) / max(1.0, float(active_static_bf16_bytes))
    est_tok_s_hybrid = (spark_bandwidth_gbs * 1e9) / max(1.0, float(active_adapt_comp_bytes))

    usable_ram = float(spark_total_ram_gib) - float(spark_os_reserve_gib)
    free_headroom = float(spark_total_ram_gib) - total_compressed_gib
    fits_resident = total_compressed_gib <= usable_ram

    if fits_resident and free_headroom >= 24.0:
        fit_verdict = f"RESIDENT_128GB_WITH_LARGE_KV ({free_headroom:.1f} GiB free for KV + OS)"
    elif fits_resident:
        fit_verdict = f"RESIDENT_128GB_TIGHT_KV ({free_headroom:.1f} GiB free; use q4/E8-KV cache)"
    else:
        over = total_compressed_gib - usable_ram
        fit_verdict = f"EXCEEDS_128GB_BY_{over:.1f}_GiB (requires Cold-expert NVMe streaming or multi-Spark)"

    cold_scheme = f"{cold_codec}+shared_basis" if use_shared else cold_codec
    return {
        "schema": "helix.spark_moe_budget.v1",
        "model_name": spec["model_name"],
        "model_type": spec["model_type"],
        "compress_mode": eff_mode,
        "unified_codec": uni["unified_codec"],
        "stack_all": bool(stack_all),
        "iq_hq": bool(iq_hq),
        "omni_cortex_gib": round(omni_cortex_bytes / float(1024 ** 3), 3),
        "kv_codec_recommended": "e8_kv_phi_shell" if (eff_mode == "omni" or stack_all) else "k4v2",
        "num_layers": n_layers,
        "moe_layers": n_moe,
        "dense_layers": n_dense,
        "num_experts": e_cnt,
        "top_k_static": top_k,
        "mean_adaptive_k": round(eff_adaptive_k, 3),
        "top_m_hero": m_hero,
        "top_m_warm": m_warm,
        "cold_experts_per_layer": m_cold,
        "hero_codec": "e8_2bit_ldlq" if backbone_e8_ldlq else "nvfp4_lorc",
        "warm_codec": warm_codec,
        "cold_codec": cold_codec,
        "cold_scheme": cold_scheme,
        "stack_shared_basis": use_shared,
        "hero_svd_rank": r_hero,
        "warm_tower_rank": r_warm,
        "cold_shared_rank": r_cold,
        "compress_embeddings": bool(compress_embeddings),
        "total_params_b": round(total_params / 1e9, 3),
        "expert_params_b": round(total_expert_params / 1e9, 3),
        "backbone_params_b": round((backbone_layer_params + embed_params + router_params) / 1e9, 3),
        "full_bf16_gib": round(full_bf16_gib, 3),
        "compressed_total_gib": round(total_compressed_gib, 3),
        "compression_vs_bf16_x": round(compression_x, 3),
        "hero_bits_per_weight": round(hero_bpw, 4),
        "warm_bits_per_weight": round(warm_bpw, 4),
        "cold_bits_per_weight": round(cold_bpw, 4),
        "blended_bits_per_weight": round(blended_bpw, 4),
        "estimated_streaming_peak_ram_gib": round(est_stream_peak_ram_gib, 3),
        "streaming_fits_under_8gb": est_stream_peak_ram_gib < 8.0,
        "streaming_fits_under_10gb": est_stream_peak_ram_gib < 10.0,
        "spark_total_ram_gib": float(spark_total_ram_gib),
        "spark_free_headroom_gib": round(free_headroom, 3),
        "spark_fits_128gb_resident": bool(fits_resident),
        "spark_fit_verdict": fit_verdict,
        "active_expert_reduction_x": round(float(top_k) / max(1e-6, eff_adaptive_k), 3),
        "active_decode_bw_reduction_x": round(active_static_bf16_bytes / max(1.0, float(active_adapt_comp_bytes)), 3),
        "spark_bandwidth_gbs": float(spark_bandwidth_gbs),
        "est_spark_decode_tok_s_bf16_ceiling": round(est_tok_s_bf16, 2),
        "est_spark_decode_tok_s_compressed_adaptive_ceiling": round(est_tok_s_hybrid, 2),
    }


def build_spark_frontier_budget_rows(
    *,
    spark_bandwidth_gbs: float = 273.0,
    spark_total_ram_gib: float = 128.0,
) -> list[dict[str, Any]]:
    """Build canonical Spark 128 GB comparison rows spanning Qwen4-35B -> Kimi-K3-1-Pro (2.94T)."""
    configs: list[tuple[str, dict[str, Any]]] = [
        ("qwen4-35b-a3b", {"top_m_hero": 16, "top_m_warm": 0, "warm_codec": "nvfp4_lorc", "cold_codec": "bitnet158", "stack_shared_basis": True}),
        ("qwen4-35b-a3b", {"top_m_hero": 16, "top_m_warm": 32, "warm_codec": "e8_2bit", "cold_codec": "e8_1p6bit", "stack_shared_basis": True}),
        ("qwen4-35b-a3b", {"top_m_hero": 16, "top_m_warm": 32, "warm_codec": "e8_1p6bit", "cold_codec": "e8_1bit", "stack_shared_basis": True, "compress_embeddings": True}),
        ("glm-355b-moe", {"top_m_hero": 16, "top_m_warm": 24, "warm_codec": "e8_2bit", "cold_codec": "e8_1p6bit", "stack_shared_basis": True}),
        ("qwen-397b-moe", {"top_m_hero": 16, "top_m_warm": 32, "warm_codec": "e8_2bit", "cold_codec": "e8_1p6bit", "stack_shared_basis": True}),
        ("deepseek-v3-671b", {"top_m_hero": 16, "top_m_warm": 0, "warm_codec": "nvfp4_lorc", "cold_codec": "bitnet158", "stack_shared_basis": True}),
        ("deepseek-v3-671b", {"top_m_hero": 8, "top_m_warm": 32, "warm_codec": "e8_1p6bit", "cold_codec": "e8_1bit", "stack_shared_basis": False, "compress_embeddings": True}),
        ("deepseek-v3-671b", {"top_m_hero": 8, "top_m_warm": 32, "warm_codec": "e8_1p6bit", "cold_codec": "e8_1bit", "stack_shared_basis": True, "compress_embeddings": True}),
        # Wave 6 Wall #1 Speed-Racer `--stack-all` frontier rows (671B -> 1.0T -> 2.94T on ONE 128 GB Spark!)
        ("qwen4-35b-a3b", {"stack_all": True, "compress_mode": "omni"}),
        ("deepseek-v3-671b", {"stack_all": True, "compress_mode": "llm"}),
        ("kimi-k2-1t", {"stack_all": True, "compress_mode": "llm"}),
        ("kimi-k3-1-pro", {"stack_all": True, "compress_mode": "llm"}),
        ("kimi-k3-1-pro", {"stack_all": True, "compress_mode": "omni"}),
    ]
    rows: list[dict[str, Any]] = []
    for preset_name, kw in configs:
        cfg = dict(SPARK_MOE_PRESETS[preset_name])
        cfg["_name_or_path"] = preset_name
        rows.append(estimate_hf_model_spark_budget(
            cfg,
            spark_bandwidth_gbs=spark_bandwidth_gbs,
            spark_total_ram_gib=spark_total_ram_gib,
            **kw,
        ))
    return rows


def format_budget_table(b: dict[str, Any]) -> str:
    tier_str = f"Hero={b['top_m_hero']}({b.get('hero_codec', 'nvfp4_lorc')})"
    if int(b.get("top_m_warm", 0)) > 0:
        tier_str += f", Warm={b['top_m_warm']}({b['warm_codec']})"
    tier_str += f", Cold={b['cold_experts_per_layer']}({b.get('cold_scheme', b['cold_codec'])})"
    bpw_str = f"Hero {b['hero_bits_per_weight']:.3f}"
    if int(b.get("top_m_warm", 0)) > 0:
        bpw_str += f" | Warm {b['warm_bits_per_weight']:.3f}"
    bpw_str += f" | Cold {b['cold_bits_per_weight']:.3f}"
    mode_tag = str(b.get("compress_mode", "llm"))
    if b.get("stack_all"):
        mode_tag += " [--stack-all]"
    if b.get("unified_codec"):
        mode_tag += f" codec={b['unified_codec']}"
    stream_badge = (
        "OK < 8 GiB"
        if b.get("streaming_fits_under_8gb")
        else ("OK < 10 GiB" if b["streaming_fits_under_10gb"] else "OVER 10 GiB")
    )
    lines = [
        "=" * 78,
        f"HELIX Spark GB10 Streaming MoE Compression Budget — {b['model_name']} ({b['model_type']})",
        "=" * 78,
        f"  Release Mode / Stack : {mode_tag} | KV={b.get('kv_codec_recommended', 'k4v2')}"
        + (f" | Omni Cortex=+{b['omni_cortex_gib']:.2f} GiB" if float(b.get("omni_cortex_gib", 0.0)) > 0.0 else ""),
        f"  Architecture         : {b['num_layers']} layers ({b['moe_layers']} MoE + {b['dense_layers']} dense) | "
        f"E={b['num_experts']} ({tier_str}) | Top-{b['top_k_static']}",
        f"  Total Parameters     : {b['total_params_b']:.2f}B ({b['expert_params_b']:.2f}B MoE + {b['backbone_params_b']:.2f}B backbone/embed)",
        f"  BF16 Footprint       : {b['full_bf16_gib']:.2f} GiB",
        f"  Compressed Footprint : {b['compressed_total_gib']:.2f} GiB  ({b['compression_vs_bf16_x']:.2f}x smaller vs BF16)",
        f"  Effective Precision  : {b['blended_bits_per_weight']:.3f} b/w blended ({bpw_str} b/w)",
        f"  Stream Peak RAM Est. : {b['estimated_streaming_peak_ram_gib']:.2f} GiB  [{stream_badge}]",
        f"  Spark 128 GiB Fit    : {b['spark_fit_verdict']}",
        f"  Active Decode BW     : {b['active_decode_bw_reduction_x']:.2f}x reduction "
        f"(adaptive Top-{b['mean_adaptive_k']:.2f} vs Top-{b['top_k_static']} = {b['active_expert_reduction_x']:.2f}x experts)",
        f"  Spark Decode Ceiling : {b['est_spark_decode_tok_s_bf16_ceiling']:.1f} tok/s (BF16) -> "
        f"{b['est_spark_decode_tok_s_compressed_adaptive_ceiling']:.1f} tok/s (Hybrid + Adaptive @ {b['spark_bandwidth_gbs']:.0f} GB/s)",
        "=" * 78,
    ]
    return "\n".join(lines)


def format_budget_comparison_table(rows: Sequence[dict[str, Any]]) -> str:
    hdr = (
        f"{'Model':<18} | {'Mode':<4} | {'Warm':<10} | {'Cold Scheme':<22} | {'BF16 GiB':>8} | "
        f"{'Comp GiB':>8} | {'b/w':>5} | {'Stream':>6} | {'Free':>6} | {'Fit':<4} | {'tok/s':>6}"
    )
    sep = "-" * len(hdr)
    lines = ["=" * len(hdr), "HELIX Spark 128 GB Wave 6 Unified Speed-Racer MoE Budget Matrix", "=" * len(hdr), hdr, sep]
    for b in rows:
        fit = "YES" if b["spark_fits_128gb_resident"] else "NO"
        mode_s = str(b.get("compress_mode", "llm"))[:4]
        warm_s = str(b["warm_codec"]) if int(b.get("top_m_warm", 0)) > 0 else "none"
        lines.append(
            f"{b['model_name']:<18} | {mode_s:<4} | {warm_s:<10} | {b['cold_scheme']:<22} | "
            f"{b['full_bf16_gib']:>8.1f} | {b['compressed_total_gib']:>8.2f} | "
            f"{b['blended_bits_per_weight']:>5.2f} | {b['estimated_streaming_peak_ram_gib']:>5.2f}G | "
            f"{b['spark_free_headroom_gib']:>5.1f}G | {fit:<4} | "
            f"{b['est_spark_decode_tok_s_compressed_adaptive_ceiling']:>6.1f}"
        )
    lines.append("=" * len(hdr))
    return "\n".join(lines)


# =============================================================================
# 4. Pure-Safetensors Serialization & Lossless Round-Trip Loader
# =============================================================================

def _pack_nvfp4_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: dict[str, Any],
) -> dict[str, Any]:
    tensors[f"{prefix}.packed_u8"] = pkg["packed_u8"].detach().to("cpu", dtype=torch.uint8).contiguous()
    if pkg.get("block_scales_fp8") is not None and hasattr(torch, "float8_e4m3fn"):
        tensors[f"{prefix}.block_scales"] = pkg["block_scales_fp8"].detach().to("cpu").contiguous()
        scale_dtype = "float8_e4m3fn"
    else:
        tensors[f"{prefix}.block_scales"] = pkg["block_scales_f32"].detach().to("cpu", dtype=torch.float16).contiguous()
        scale_dtype = "float16"
    signs = pkg.get("signs")
    has_signs = signs is not None
    if has_signs:
        tensors[f"{prefix}.signs_bits"] = _pack_signs_bits(signs)
    return {
        "shape": [int(pkg["shape"][0]), int(pkg["shape"][1])],
        "block_size": int(pkg["block_size"]),
        "global_scale": float(pkg["global_scale"]),
        "use_hadamard": bool(pkg["use_hadamard"]),
        "scale_dtype": scale_dtype,
        "has_signs": has_signs,
    }


def _unpack_nvfp4_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    m, n = int(meta["shape"][0]), int(meta["shape"][1])
    packed_u8 = tensors[f"{prefix}.packed_u8"].to(torch.uint8)
    raw_scales = tensors[f"{prefix}.block_scales"]
    scales_f32 = raw_scales.to(torch.float32)
    scales_fp8 = raw_scales if raw_scales.dtype == getattr(torch, "float8_e4m3fn", None) else None
    signs = _unpack_signs_bits(tensors[f"{prefix}.signs_bits"], n) if meta.get("has_signs") else None
    return {
        "packed_u8": packed_u8,
        "block_scales_f32": scales_f32,
        "block_scales_fp8": scales_fp8,
        "global_scale": float(meta["global_scale"]),
        "signs": signs,
        "shape": (m, n),
        "block_size": int(meta["block_size"]),
        "use_hadamard": bool(meta["use_hadamard"]),
    }


def _pack_hero_tower_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: PackedHessianSVDNVFP4,
) -> dict[str, Any]:
    tensors[f"{prefix}.lr_b"] = pkg.lr_b_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    tensors[f"{prefix}.lr_a"] = pkg.lr_a_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    nv_meta = _pack_nvfp4_into_dict(tensors, f"{prefix}.nvfp4", pkg.residual_nvfp4)
    return {
        "kind": "hessian_svd_nvfp4",
        "shape": [int(pkg.shape[0]), int(pkg.shape[1])],
        "svd_rank": int(pkg.svd_rank),
        "pad_cols": int(pkg.pad_cols),
        "used_full_hessian": bool(pkg.used_full_hessian),
        "packed_bytes": int(pkg.packed_bytes),
        "bf16_bytes": int(pkg.bf16_bytes),
        "effective_bits_per_weight": float(pkg.effective_bits_per_weight),
        "compression_vs_bf16_x": float(pkg.compression_vs_bf16_x),
        "weight_cosine": float(pkg.weight_cosine),
        "activation_output_cosine": float(pkg.activation_output_cosine),
        "nvfp4": nv_meta,
    }


def _unpack_hero_tower_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedHessianSVDNVFP4:
    m, n = int(meta["shape"][0]), int(meta["shape"][1])
    nv_pkg = _unpack_nvfp4_from_dict(tensors, f"{prefix}.nvfp4", meta["nvfp4"])
    return PackedHessianSVDNVFP4(
        shape=(m, n),
        svd_rank=int(meta["svd_rank"]),
        lr_b_bf16=tensors[f"{prefix}.lr_b"].to(torch.bfloat16),
        lr_a_bf16=tensors[f"{prefix}.lr_a"].to(torch.bfloat16),
        residual_nvfp4=nv_pkg,
        pad_cols=int(meta["pad_cols"]),
        used_full_hessian=bool(meta["used_full_hessian"]),
        packed_bytes=int(meta["packed_bytes"]),
        bf16_bytes=int(meta["bf16_bytes"]),
        effective_bits_per_weight=float(meta["effective_bits_per_weight"]),
        compression_vs_bf16_x=float(meta["compression_vs_bf16_x"]),
        weight_cosine=float(meta["weight_cosine"]),
        activation_output_cosine=float(meta["activation_output_cosine"]),
    )


def _pack_cold_group_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    grp: PackedColdMoEGroup,
) -> dict[str, Any]:
    mean_meta = _pack_nvfp4_into_dict(tensors, f"{prefix}.mean", grp.w_mean_nvfp4)
    tensors[f"{prefix}.u_shared"] = grp.u_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    tensors[f"{prefix}.v_shared"] = grp.v_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()

    ordered_ids = sorted(grp.experts.keys())
    cores = torch.stack([grp.experts[eid].core_bf16.detach().to("cpu", dtype=torch.bfloat16) for eid in ordered_ids])
    packed_u8 = torch.stack([grp.experts[eid].residual_bitnet.packed_u8.detach().to("cpu", dtype=torch.uint8) for eid in ordered_ids])
    row_scales = torch.stack([grp.experts[eid].residual_bitnet.row_scales.detach().to("cpu", dtype=torch.float32) for eid in ordered_ids])
    tensors[f"{prefix}.cold_cores"] = cores.contiguous()
    tensors[f"{prefix}.cold_packed_u8"] = packed_u8.contiguous()
    tensors[f"{prefix}.cold_row_scales"] = row_scales.contiguous()

    first_res = grp.experts[ordered_ids[0]].residual_bitnet
    use_had = bool(first_res.use_hadamard and first_res.signs is not None)
    if use_had:
        signs_stack = torch.stack([
            grp.experts[eid].residual_bitnet.signs.detach().to("cpu")  # type: ignore[union-attr]
            for eid in ordered_ids
        ])
        tensors[f"{prefix}.cold_signs_bits"] = _pack_signs_bits(signs_stack)

    return {
        "kind": "cold_shared_basis_bitnet158",
        "shape": [int(grp.shape[0]), int(grp.shape[1])],
        "shared_rank": int(grp.shared_rank),
        "core_mode": str(grp.core_mode),
        "w_mean_pad_cols": int(grp.w_mean_pad_cols),
        "expert_ids": ordered_ids,
        "use_hadamard": use_had,
        "mean": mean_meta,
        "shared_overhead_bytes": int(grp.shared_overhead_bytes),
        "total_packed_bytes": int(grp.total_packed_bytes),
        "bf16_bytes": int(grp.bf16_bytes),
        "effective_bits_per_weight": float(grp.effective_bits_per_weight),
        "compression_vs_bf16_x": float(grp.compression_vs_bf16_x),
        "mean_weight_cosine": float(grp.mean_weight_cosine),
        "min_weight_cosine": float(grp.min_weight_cosine),
        "mean_activation_output_cosine": float(grp.mean_activation_output_cosine),
        "per_expert_cosines": {
            str(eid): [float(grp.experts[eid].weight_cosine), float(grp.experts[eid].activation_output_cosine)]
            for eid in ordered_ids
        },
    }


def _unpack_cold_group_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedColdMoEGroup:
    m, n = int(meta["shape"][0]), int(meta["shape"][1])
    w_mean_pkg = _unpack_nvfp4_from_dict(tensors, f"{prefix}.mean", meta["mean"])
    u_bf16 = tensors[f"{prefix}.u_shared"].to(torch.bfloat16)
    v_bf16 = tensors[f"{prefix}.v_shared"].to(torch.bfloat16)
    cores = tensors[f"{prefix}.cold_cores"].to(torch.bfloat16)
    packed_u8 = tensors[f"{prefix}.cold_packed_u8"].to(torch.uint8)
    row_scales = tensors[f"{prefix}.cold_row_scales"].to(torch.float32)
    use_had = bool(meta.get("use_hadamard", False))
    signs_all = _unpack_signs_bits(tensors[f"{prefix}.cold_signs_bits"], n) if use_had else None

    ordered_ids = [int(e) for e in meta["expert_ids"]]
    cos_map = meta.get("per_expert_cosines", {})
    experts: dict[int, PackedColdExpert] = {}
    for pos, eid in enumerate(ordered_ids):
        p_u8 = packed_u8[pos]
        r_sc = row_scales[pos]
        raw_bytes = p_u8.numel() + r_sc.numel() * 2
        bpw = round(8.0 * raw_bytes / max(1.0, float(m * n)), 4)
        pw = PackedBitNet158Weight(
            packed_u8=p_u8,
            row_scales=r_sc,
            signs=signs_all[pos] if signs_all is not None else None,
            shape=(m, n),
            use_hadamard=use_had,
            bits_per_weight=bpw,
            compression_vs_bf16=round((m * n * 2.0) / max(1, raw_bytes), 3),
            compression_vs_fp32=round((m * n * 4.0) / max(1, raw_bytes), 3),
            zero_fraction=0.0,
        )
        c_pair = cos_map.get(str(eid), [float(meta["mean_weight_cosine"]), float(meta["mean_activation_output_cosine"])])
        experts[eid] = PackedColdExpert(
            expert_id=eid,
            core_bf16=cores[pos],
            residual_bitnet=pw,
            weight_cosine=float(c_pair[0]),
            activation_output_cosine=float(c_pair[1]),
        )

    return PackedColdMoEGroup(
        shape=(m, n),
        shared_rank=int(meta["shared_rank"]),
        core_mode=str(meta["core_mode"]),
        w_mean_nvfp4=w_mean_pkg,
        w_mean_pad_cols=int(meta["w_mean_pad_cols"]),
        u_shared_bf16=u_bf16,
        v_shared_bf16=v_bf16,
        experts=experts,
        shared_overhead_bytes=int(meta["shared_overhead_bytes"]),
        total_packed_bytes=int(meta["total_packed_bytes"]),
        bf16_bytes=int(meta["bf16_bytes"]),
        effective_bits_per_weight=float(meta["effective_bits_per_weight"]),
        compression_vs_bf16_x=float(meta["compression_vs_bf16_x"]),
        mean_weight_cosine=float(meta["mean_weight_cosine"]),
        min_weight_cosine=float(meta["min_weight_cosine"]),
        mean_activation_output_cosine=float(meta["mean_activation_output_cosine"]),
    )


@dataclass
class PackedColdE8Expert:
    """One Cold MoE expert encoded as shared-basis core + Gosset `E8` lattice residual."""

    expert_id: int
    core_bf16: torch.Tensor        # (r_s,) diagonal OR (r_s, r_s) Tucker core in bf16
    residual_e8: PackedE8Weight    # e8_1bit (1.0 b/w) | e8_1p6bit (1.6 b/w) | e8_2bit (2.0 b/w)
    weight_cosine: float
    activation_output_cosine: float

    @property
    def per_expert_bytes(self) -> int:
        return int(self.core_bf16.numel() * 2 + self.residual_e8.total_bytes)


@dataclass
class PackedColdE8MoEGroup:
    """Compounding Cold MoE group: `W_mean(NVFP4) + U_shared core_e V_shared^T + Q_E8(Delta_e)`."""

    shape: tuple[int, int]
    shared_rank: int
    core_mode: str
    e8_mode: str                   # "e8_1bit" | "e8_1p6bit" | "e8_2bit"
    w_mean_nvfp4: dict[str, Any]
    w_mean_pad_cols: int
    u_shared_bf16: torch.Tensor
    v_shared_bf16: torch.Tensor
    experts: dict[int, PackedColdE8Expert]
    shared_overhead_bytes: int
    total_packed_bytes: int
    bf16_bytes: int
    effective_bits_per_weight: float
    compression_vs_bf16_x: float
    mean_weight_cosine: float
    min_weight_cosine: float
    mean_activation_output_cosine: float
    turbo_codec_used: bool = False
    turbo_snap_backend: str | None = None


def _compute_clamped_col_scales(
    activations: torch.Tensor | None,
    n_cols: int,
    *,
    max_ratio: float | None = None,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """Compute diagonal activation Hessian column scales with optional fail-closed max/min ratio clamp.

    Prevents rank-deficient calibration batches (e.g. 16 Gaussian vectors in R^2048) from blowing up
    `col_scales` 18x-30x and destroying out-of-sample SwiGLU cosine.
    """
    if activations is None:
        return None
    if max_ratio is not None:
        mr = float(max_ratio)
        if not math.isfinite(mr) or mr < 1.0:
            raise ValueError(f"max_col_scale_ratio must be finite and >= 1.0, got {max_ratio}")
        if mr <= 1.0001:
            return None
    dev = device if device is not None else activations.device
    a_2d = activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, int(n_cols))
    h_sqrt = a_2d.pow(2).mean(dim=0).clamp_min(1e-6).sqrt()
    geom_mean = h_sqrt.log().mean().exp().clamp_min(1e-6)
    raw = h_sqrt / geom_mean
    if max_ratio is None:
        return raw.clamp(0.1, 20.0).to(torch.float16).contiguous()

    mr = float(max_ratio)
    # Apply tight FP16 rounding margin so max/min AFTER float16 cast is strictly <= max_ratio
    hi = math.sqrt(mr) * 0.992
    for _ in range(8):
        lo = 1.0 / max(1.0, hi)
        cs_fp16 = raw.clamp(lo, hi).to(torch.float16).contiguous()
        cs_f = cs_fp16.float()
        obs = float((cs_f.max() / cs_f.min().clamp_min(1e-6)).item())
        if obs <= mr:
            return cs_fp16
        hi = max(1.0, hi * 0.985)
    return torch.ones((int(n_cols),), dtype=torch.float16, device=dev)


def _measure_col_scales_ratio(col_scales: torch.Tensor | None) -> float:
    """Return observed `max(abs(col_scales)) / min(abs(col_scales))` (1.0 when absent)."""
    if col_scales is None or int(col_scales.numel()) == 0:
        return 1.0
    cs = col_scales.detach().to(torch.float32).abs().clamp_min(1e-6)
    return float((cs.max() / cs.min()).item())


def _should_enable_ldlq(
    *,
    use_ldlq: bool | None,
    safe_ldlq_guard: bool,
    n_cal_tokens: int,
    n_cols: int,
) -> bool:
    """Decide whether Hessian LDLQ is safe to execute (blocks rank-deficient Gaussian overfitting)."""
    if use_ldlq is False:
        return False
    if use_ldlq is True:
        return True
    if safe_ldlq_guard:
        # Block uncalibrated rank-deficient Hessians whenever cal_tokens < d_in // 2
        return int(n_cal_tokens) >= max(16, int(n_cols) // 2)
    return True


def _solve_wave20b_proximal_ridge_target(
    w_orig: torch.Tensor,
    u_hat: torch.Tensor,
    y_tgt: torch.Tensor,
    *,
    ridge_frac: float = 0.05,
    max_delta_norm_ratio: float = 0.25,
    u_eval: torch.Tensor | None = None,
    y_eval_tgt: torch.Tensor | None = None,
) -> torch.Tensor:
    """Wave 20B closed-form proximal Ridge optimal target `W*` cancelling accumulated quantization drift.

    Solves `argmin_W (1/N) || u_hat W^T - y_tgt ||_F^2 + lambda || W - W_orig ||_F^2` using exact
    FP64 primal solve when `d_in <= N` or algebraically identical Woodbury dual solve when `N < d_in`
    (`O(N^3)` instead of `O(d_in^3)`!), with conservative rank-deficiency damping, a trust-region
    Frobenius norm clamp, and an optional strictly held-out OOS monotone acceptance guard so unseen
    held-out directions NEVER regress relative to `W_orig`.
    """
    dev = w_orig.device
    wf64 = w_orig.detach().to(device=dev, dtype=torch.float64)
    u64 = u_hat.detach().to(device=dev, dtype=torch.float64)
    y64 = y_tgt.detach().to(device=dev, dtype=torch.float64)
    if u64.ndim != 2 or y64.ndim != 2 or wf64.ndim != 2:
        return w_orig.detach().to(torch.float32)
    n_samples, d_in = int(u64.shape[0]), int(u64.shape[1])
    d_out = int(wf64.shape[0])
    if n_samples <= 0 or d_in != int(wf64.shape[1]) or y64.shape != (n_samples, d_out):
        return w_orig.detach().to(torch.float32)
    if not (
        bool(torch.isfinite(wf64).all().item())
        and bool(torch.isfinite(u64).all().item())
        and bool(torch.isfinite(y64).all().item())
    ):
        return w_orig.detach().to(torch.float32)

    u_energy = float(u64.pow(2).sum().item()) / float(max(1, n_samples * d_in))
    if not math.isfinite(u_energy) or u_energy <= 1e-12:
        return w_orig.detach().to(torch.float32)

    # Scale regularization conservatively when N < d_in so unobserved directions stay anchored to W_orig
    eff_ridge = float(ridge_frac)
    if n_samples < d_in:
        eff_ridge = max(eff_ridge, 0.25 * float(d_in) / float(max(1, n_samples)))
    lam = max(1e-8, eff_ridge * u_energy)

    res_tgt = y64 - (u64 @ wf64.t())  # (N, d_out)
    try:
        if d_in <= n_samples:
            h_mat = (u64.t() @ u64) / float(n_samples)
            h_mat = 0.5 * (h_mat + h_mat.t()) + lam * torch.eye(d_in, dtype=torch.float64, device=dev)
            rhs_t = (u64.t() @ res_tgt) / float(n_samples)
            dw_t = torch.linalg.solve(h_mat, rhs_t)  # (d_in, d_out)
        else:
            # Exact Woodbury dual identity: (U^T U / N + lam I_d)^{-1} (U^T R / N) = U^T (U U^T + N lam I_N)^{-1} R
            gram_n = (u64 @ u64.t()) + (float(n_samples) * lam) * torch.eye(n_samples, dtype=torch.float64, device=dev)
            gram_n = 0.5 * (gram_n + gram_n.t())
            dual = torch.linalg.solve(gram_n, res_tgt)  # (N, d_out)
            dw_t = u64.t() @ dual                       # (d_in, d_out)
    except RuntimeError:
        return w_orig.detach().to(torch.float32)

    dw = dw_t.t()  # (d_out, d_in)
    if not bool(torch.isfinite(dw).all().item()):
        return w_orig.detach().to(torch.float32)

    w_norm = float(torch.linalg.vector_norm(wf64).item())
    dw_norm = float(torch.linalg.vector_norm(dw).item())
    max_dw = float(max_delta_norm_ratio) * max(1e-12, w_norm)
    if dw_norm > max_dw and dw_norm > 1e-12:
        dw = dw * (max_dw / dw_norm)

    w_star64 = wf64 + dw
    if not bool(torch.isfinite(w_star64).all().item()):
        return w_orig.detach().to(torch.float32)

    # Strictly held-out OOS monotone acceptance guard: never accept a Ridge shift that worsens unseen MSE!
    if u_eval is not None and y_eval_tgt is not None:
        ue64 = u_eval.detach().to(device=dev, dtype=torch.float64)
        ye64 = y_eval_tgt.detach().to(device=dev, dtype=torch.float64)
        if ue64.ndim == 2 and ye64.ndim == 2 and int(ue64.shape[1]) == d_in and int(ye64.shape[1]) == d_out:
            mse_before = float((ue64 @ wf64.t() - ye64).pow(2).mean().item())
            mse_after = float((ue64 @ w_star64.t() - ye64).pow(2).mean().item())
            if not (math.isfinite(mse_after) and mse_after < mse_before):
                return w_orig.detach().to(torch.float32)

    return w_star64.to(torch.float32)


class StreamingCrossExpertE8Compressor:
    """O(1)-expert streaming Cross-Expert Shared-Basis stacked with Gosset `E8` lattice residuals."""

    @classmethod
    def compress_experts(
        cls,
        expert_ids: Sequence[int],
        get_expert_weight: Callable[[int], torch.Tensor],
        *,
        e8_mode: str = "e8_1p6bit",
        shared_rank: int = 16,
        core_mode: str = "diagonal",
        activations: torch.Tensor | None = None,
        eval_activations: torch.Tensor | None = None,
        transform_pass3_weight: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
        turbo_codec: bool = True,
        device: str | torch.device | None = None,
        seed: int = 2026,
    ) -> PackedColdE8MoEGroup:
        if e8_mode not in ActivationWeightedE8Compressor.SUPPORTED_MODES:
            raise ValueError(f"Unsupported E8 mode {e8_mode!r}")
        ids = [int(e) for e in expert_ids]
        if not ids:
            raise ValueError("expert_ids must be non-empty")
        if core_mode not in ("diagonal", "tucker"):
            raise ValueError(f"core_mode must be 'diagonal' or 'tucker', got {core_mode!r}")

        first = get_expert_weight(ids[0]).detach().to(torch.float32)
        if first.ndim != 2:
            raise ValueError(f"Expected 2D expert matrix, got {tuple(first.shape)}")
        m, n = int(first.shape[0]), int(first.shape[1])
        dev = resolve_compression_device(device) if device is not None else first.device
        del first
        r_eff = max(1, min(int(shared_rank), m, n))

        use_turbo = bool(turbo_codec) and (str(e8_mode) in ("e8_1bit", "e8_1p6bit", "e8_2bit"))
        max_batch_elems = 33_554_432 if dev.type == "cuda" else 8_388_608
        eff_batch = max(1, min(len(ids), 32, max_batch_elems // max(1, m * n)))

        # Streaming Pass 1: exact cross-expert mean W_mean (O(1) expert resident)
        w_sum = torch.zeros((m, n), dtype=torch.float32, device=dev)
        for eid in ids:
            w_sum.add_(get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32))
        w_mean = w_sum / float(len(ids))
        del w_sum

        mean_padded, mean_pad = _pad_cols_for_nvfp4(w_mean, block_size=16)
        w_mean_pkg = BlackwellNVFP4Microscaler.pack_nvfp4(
            mean_padded, block_size=16, use_hadamard=True, seed=seed,
        )
        w_mean_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(w_mean_pkg)[:, :n]
        del w_mean, mean_padded

        # Streaming Pass 2: exact Gram (<=1024) or randomized range sketch (>1024)
        if m <= 1024 and n <= 1024:
            cov_row = torch.zeros((m, m), dtype=torch.float32, device=dev)
            cov_col = torch.zeros((n, n), dtype=torch.float32, device=dev)
            inv_n_exp = 1.0 / float(len(ids))
            if use_turbo and eff_batch > 1:
                for b0 in range(0, len(ids), eff_batch):
                    b_ids = ids[b0 : b0 + eff_batch]
                    d_batch = torch.stack(
                        [get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) for eid in b_ids],
                        dim=0,
                    ) - w_mean_rec.unsqueeze(0)
                    d_row = d_batch.transpose(0, 1).reshape(m, -1)
                    d_col = d_batch.reshape(-1, n)
                    cov_row.addmm_(d_row, d_row.T, beta=1.0, alpha=inv_n_exp)
                    cov_col.addmm_(d_col.T, d_col, beta=1.0, alpha=inv_n_exp)
                    del d_batch, d_row, d_col
            else:
                for eid in ids:
                    delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                    cov_row.addmm_(delta, delta.T, beta=1.0, alpha=inv_n_exp)
                    cov_col.addmm_(delta.T, delta, beta=1.0, alpha=inv_n_exp)
                    del delta
            _, eig_u = torch.linalg.eigh(0.5 * (cov_row + cov_row.T))
            _, eig_v = torch.linalg.eigh(0.5 * (cov_col + cov_col.T))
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
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                pw = probe_w[idx_i].unsqueeze(0)
                sketch_u.add_((delta @ omega_r) * pw)
                sketch_v.add_((delta.T @ omega_c) * pw)
                del delta
            q_u, _ = torch.linalg.qr(sketch_u, mode="reduced")
            q_v, _ = torch.linalg.qr(sketch_v, mode="reduced")
            u_raw = q_u[:, :r_eff].contiguous()
            v_raw = q_v[:, :r_eff].contiguous()
            del sketch_u, sketch_v, q_u, q_v, probe_w

        if core_mode == "diagonal" and r_eff > 1:
            energy = torch.zeros((r_eff, r_eff), dtype=torch.float32, device=dev)
            if use_turbo and eff_batch > 1:
                for b0 in range(0, len(ids), eff_batch):
                    b_ids = ids[b0 : b0 + eff_batch]
                    d_batch = torch.stack(
                        [get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) for eid in b_ids],
                        dim=0,
                    ) - w_mean_rec.unsqueeze(0)
                    proj_b = torch.matmul(torch.matmul(u_raw.T.unsqueeze(0), d_batch), v_raw.unsqueeze(0))
                    energy.add_(proj_b.pow(2).sum(dim=0))
                    del d_batch, proj_b
            else:
                for eid in ids:
                    delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                    energy.add_(((u_raw.T @ delta) @ v_raw).pow(2))
                    del delta
            u_shared, v_shared = CrossExpertSharedBasisCompressor._pair_orthonormal_atoms(u_raw, v_raw, energy)
            del energy
        else:
            u_shared, v_shared = u_raw, v_raw

        u_bf16 = u_shared.to(torch.bfloat16).contiguous()
        v_bf16 = v_shared.to(torch.bfloat16).contiguous()
        u_f = u_bf16.float()
        v_f = v_bf16.float()

        xf_eval = (
            eval_activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
            if eval_activations is not None
            else (
                activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
                if activations is not None
                else None
            )
        )

        # Streaming Pass 3: per-expert core + Gosset E8 lattice residual
        packed_map: dict[int, PackedColdE8Expert] = {}
        w_cos_list: list[float] = []
        o_cos_list: list[float] = []
        turbo_snap_be: str | None = None
        if use_turbo:
            # Strictly lazy Wave 35C import (zero eager overhead on module load!)
            from qwen_learning.blackwell_turbo_e8_codec import turbo_ldlq_e8_quantize_batch  # noqa: PLC0415
            from qwen_learning.e8_lattice_compressor import (  # noqa: PLC0415
                _choose_fwht_block_and_pad,
                _fwht_sign_vector,
                fwht_torch,
            )

            block_h, n_pad = _choose_fwht_block_and_pad(n)
            for b0 in range(0, len(ids), eff_batch):
                b_ids = ids[b0 : b0 + eff_batch]
                b_cnt = len(b_ids)
                w_orig_list = [get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) for eid in b_ids]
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
                proj_batch = torch.matmul(torch.matmul(u_f.T.unsqueeze(0), delta_batch), v_f.unsqueeze(0))
                if core_mode == "diagonal":
                    c_bf16_batch = torch.diagonal(proj_batch, dim1=-2, dim2=-1).to(torch.bfloat16).contiguous()
                    shared_batch = torch.matmul(u_f.unsqueeze(0) * c_bf16_batch.float().unsqueeze(1), v_f.T.unsqueeze(0))
                else:
                    c_bf16_batch = proj_batch.to(torch.bfloat16).contiguous()
                    shared_batch = torch.matmul(torch.matmul(u_f.unsqueeze(0), c_bf16_batch.float()), v_f.T.unsqueeze(0))
                res_batch = delta_batch - shared_batch

                # Independent per-expert FWHT seeds (decorrelates Top-K quantization error & stays bit-exact with ref!)
                b_seeds = [int(seed) + 10_000 + b0 + bi for bi in range(b_cnt)]
                signs_batch = torch.stack([_fwht_sign_vector(n_pad, seed=s_i, device=dev) for s_i in b_seeds], dim=0)
                res_pad = F.pad(res_batch, (0, n_pad - n), value=0.0) if n_pad > n else res_batch
                res_rot = fwht_torch(
                    (res_pad * signs_batch.unsqueeze(1)).view(b_cnt * m, n_pad // block_h, block_h)
                ).reshape(b_cnt, m, n_pad)

                pkgs_batch, rec_rot_list, _, q_rep = turbo_ldlq_e8_quantize_batch(
                    res_rot,
                    mode=str(e8_mode),
                    use_hadamard=False,
                    seed=b_seeds[0],
                    use_ldlq=False,
                    safe_ldlq_guard=False,
                    return_reconstructed=True,
                )
                turbo_snap_be = str(q_rep.snap_backend)
                assert rec_rot_list is not None
                rec_rot_stack = torch.stack(rec_rot_list, dim=0)
                res_rec_batch = (
                    fwht_torch(rec_rot_stack.view(b_cnt * m, n_pad // block_h, block_h)).reshape(b_cnt, m, n_pad)
                    * signs_batch.unsqueeze(1)
                )[:, :, :n]

                for bi, eid in enumerate(b_ids):
                    p_e8 = dataclasses.replace(
                        pkgs_batch[bi],
                        orig_shape=(m, n),
                        fwht_block_size=int(block_h),
                        use_hadamard=True,
                        hadamard_seed=int(b_seeds[bi]),
                    )
                    w_rec = w_mean_rec + shared_batch[bi] + res_rec_batch[bi]
                    w_cos = _cosine_flat(w_rec, w_e_batch[bi])
                    o_cos = _cosine_flat(xf_eval @ w_rec.T, xf_eval @ w_e_batch[bi].T) if xf_eval is not None else w_cos
                    w_cos_list.append(w_cos)
                    o_cos_list.append(o_cos)
                    c_bf16 = c_bf16_batch[bi].clone().contiguous()
                    packed_map[eid] = PackedColdE8Expert(
                        expert_id=eid,
                        core_bf16=_offload_to_cpu(c_bf16) if dev.type != "cpu" else c_bf16,
                        residual_e8=_offload_to_cpu(p_e8) if dev.type != "cpu" else p_e8,
                        weight_cosine=round(w_cos, 6),
                        activation_output_cosine=round(o_cos, 6),
                    )
                del (
                    w_e_batch, w_tgt_batch, delta_batch, proj_batch, c_bf16_batch,
                    shared_batch, res_batch, signs_batch, res_pad, res_rot,
                    pkgs_batch, rec_rot_list, rec_rot_stack, res_rec_batch,
                )
        else:
            for pos, eid in enumerate(ids):
                w_e = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32)
                w_tgt = (
                    transform_pass3_weight(eid, w_e).detach().to(device=dev, dtype=torch.float32)
                    if transform_pass3_weight is not None
                    else w_e
                )
                delta = w_tgt - w_mean_rec
                proj = (u_f.T @ delta) @ v_f
                if core_mode == "diagonal":
                    c_bf16 = torch.diagonal(proj).to(torch.bfloat16).contiguous()
                    shared_part = (u_f * c_bf16.float().unsqueeze(0)) @ v_f.T
                else:
                    c_bf16 = proj.to(torch.bfloat16).contiguous()
                    shared_part = (u_f @ c_bf16.float()) @ v_f.T
                residual = delta - shared_part
                p_e8 = ActivationWeightedE8Compressor.compress(
                    residual,
                    mode=e8_mode,
                    tower_rank=0,
                    use_hadamard=True,
                    seed=int(seed) + 10_000 + pos,
                )
                res_rec = ActivationWeightedE8Compressor.dequantize(p_e8)
                w_rec = w_mean_rec + shared_part + res_rec
                w_cos = _cosine_flat(w_rec, w_e)
                o_cos = _cosine_flat(xf_eval @ w_rec.T, xf_eval @ w_e.T) if xf_eval is not None else w_cos
                w_cos_list.append(w_cos)
                o_cos_list.append(o_cos)
                packed_map[eid] = PackedColdE8Expert(
                    expert_id=eid,
                    core_bf16=_offload_to_cpu(c_bf16) if dev.type != "cpu" else c_bf16,
                    residual_e8=_offload_to_cpu(p_e8) if dev.type != "cpu" else p_e8,
                    weight_cosine=round(w_cos, 6),
                    activation_output_cosine=round(o_cos, 6),
                )
                del w_e, w_tgt, delta, proj, shared_part, residual, res_rec, w_rec, c_bf16, p_e8

        shared_bytes = (
            w_mean_pkg["packed_u8"].numel()
            + w_mean_pkg["block_scales_f32"].numel()
            + (u_bf16.numel() + v_bf16.numel()) * 2
        )
        per_exp_bytes = sum(pe.per_expert_bytes for pe in packed_map.values())
        total_bytes = shared_bytes + per_exp_bytes
        bf16_bytes = len(ids) * m * n * 2
        total_weights = len(ids) * m * n

        if dev.type != "cpu":
            w_mean_pkg = _offload_to_cpu(w_mean_pkg)
            u_bf16 = _offload_to_cpu(u_bf16)
            v_bf16 = _offload_to_cpu(v_bf16)
        del w_mean_rec, u_f, v_f, xf_eval

        return PackedColdE8MoEGroup(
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
            effective_bits_per_weight=round(8.0 * total_bytes / float(total_weights), 4),
            compression_vs_bf16_x=round(bf16_bytes / max(1.0, float(total_bytes)), 3),
            mean_weight_cosine=round(float(np.mean(w_cos_list)), 6),
            min_weight_cosine=round(float(np.min(w_cos_list)), 6),
            mean_activation_output_cosine=round(float(np.mean(o_cos_list)), 6),
            turbo_codec_used=bool(use_turbo),
            turbo_snap_backend=turbo_snap_be,
        )

    @staticmethod
    def reconstruct_expert(group: PackedColdE8MoEGroup, expert_id: int) -> torch.Tensor:
        if expert_id not in group.experts:
            raise KeyError(f"expert_id {expert_id} not in PackedColdE8MoEGroup")
        _, n = group.shape
        pe = group.experts[expert_id]
        w_mean = BlackwellNVFP4Microscaler.unpack_nvfp4(group.w_mean_nvfp4)[:, :n]
        u_f = group.u_shared_bf16.float()
        v_f = group.v_shared_bf16.float()
        if group.core_mode == "diagonal":
            shared_part = (u_f * pe.core_bf16.float().unsqueeze(0)) @ v_f.T
        else:
            shared_part = (u_f @ pe.core_bf16.float()) @ v_f.T
        res = ActivationWeightedE8Compressor.dequantize(pe.residual_e8)
        return w_mean + shared_part + res


@dataclass
class PackedColdTANSE8Expert:
    """One Cold MoE expert encoded as shared-basis core + Hessian-LDLQ `E8` wrapped in 32-way `tANS`."""

    expert_id: int
    core_bf16: torch.Tensor
    residual_tans_e8: PackedTANSE8Weight
    weight_cosine: float
    activation_output_cosine: float

    @property
    def per_expert_bytes(self) -> int:
        return int(self.core_bf16.numel() * 2 + self.residual_tans_e8.total_bytes)


@dataclass
class PackedColdTANSE8MoEGroup:
    """Wave 6 Cold MoE group: `W_mean(NVFP4) + U_shared core_e V_shared^T + tANS(LDLQ_E8(Delta_e))`."""

    shape: tuple[int, int]
    shared_rank: int
    core_mode: str
    e8_mode: str
    w_mean_nvfp4: dict[str, Any]
    w_mean_pad_cols: int
    u_shared_bf16: torch.Tensor
    v_shared_bf16: torch.Tensor
    experts: dict[int, PackedColdTANSE8Expert]
    shared_overhead_bytes: int
    total_packed_bytes: int
    bf16_bytes: int
    effective_bits_per_weight: float
    compression_vs_bf16_x: float
    mean_weight_cosine: float
    min_weight_cosine: float
    mean_activation_output_cosine: float
    used_ldlq: bool = True
    max_col_scale_ratio_observed: float = 1.0
    turbo_codec_used: bool = False
    turbo_snap_backend: str | None = None
    turbo_tans_backend: str | None = None
    turbo_m_weights_per_sec: float | None = None


class StreamingCrossExpertE8TANSLDLQCompressor:
    """O(1)-expert streaming Cross-Expert Shared-Basis + Block-8 Hessian LDLQ `E8` + 32-way `tANS`."""

    @classmethod
    def compress_experts(
        cls,
        expert_ids: Sequence[int],
        get_expert_weight: Callable[[int], torch.Tensor],
        *,
        e8_mode: str = "e8_1p6bit",
        shared_rank: int = 16,
        core_mode: str = "diagonal",
        activations: torch.Tensor | None = None,
        eval_activations: torch.Tensor | None = None,
        use_ldlq: bool | None = None,
        safe_ldlq_guard: bool = False,
        ldlq_damp_ratio: float = 0.01,
        max_col_scale_ratio: float | None = None,
        transform_pass3_weight: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
        turbo_codec: bool = True,
        device: str | torch.device | None = None,
        seed: int = 2026,
    ) -> PackedColdTANSE8MoEGroup:
        if e8_mode not in ("e8_1bit", "e8_1p6bit"):
            raise ValueError(f"e8_tans_ldlq requires uint8 E8 mode ('e8_1bit'|'e8_1p6bit'), got {e8_mode!r}")
        ids = [int(e) for e in expert_ids]
        if not ids:
            raise ValueError("expert_ids must be non-empty")

        if turbo_codec:
            # Strictly lazy Wave 35C import (zero eager overhead on module load!)
            from qwen_learning.blackwell_turbo_e8_codec import BlackwellTurboE8Codec  # noqa: PLC0415

            turbo_res = BlackwellTurboE8Codec(safe_ldlq_guard=bool(safe_ldlq_guard)).compress_cold_experts_batch(
                get_expert_weight,
                expert_ids=ids,
                e8_mode=e8_mode,
                shared_rank=shared_rank,
                core_mode=core_mode,
                activations=activations,
                eval_activations=eval_activations,
                use_ldlq=use_ldlq,
                ldlq_damp_ratio=float(ldlq_damp_ratio),
                max_col_scale_ratio=max_col_scale_ratio,
                transform_pass3_weight=transform_pass3_weight,
                device=device,
                seed=seed,
            )
            packed_map_turbo: dict[int, PackedColdTANSE8Expert] = {
                int(eid): PackedColdTANSE8Expert(
                    expert_id=int(eid),
                    core_bf16=rec.core_bf16,
                    residual_tans_e8=rec.residual_tans_e8,
                    weight_cosine=float(rec.weight_cosine),
                    activation_output_cosine=float(rec.activation_output_cosine),
                )
                for eid, rec in turbo_res.experts.items()
            }
            return PackedColdTANSE8MoEGroup(
                shape=turbo_res.shape,
                shared_rank=int(turbo_res.shared_rank),
                core_mode=str(turbo_res.core_mode),
                e8_mode=str(turbo_res.e8_mode),
                w_mean_nvfp4=turbo_res.w_mean_nvfp4,
                w_mean_pad_cols=int(turbo_res.w_mean_pad_cols),
                u_shared_bf16=turbo_res.u_shared_bf16,
                v_shared_bf16=turbo_res.v_shared_bf16,
                experts=packed_map_turbo,
                shared_overhead_bytes=int(turbo_res.shared_overhead_bytes),
                total_packed_bytes=int(turbo_res.total_packed_bytes),
                bf16_bytes=int(turbo_res.bf16_bytes),
                effective_bits_per_weight=float(turbo_res.effective_bits_per_weight),
                compression_vs_bf16_x=float(turbo_res.compression_vs_bf16_x),
                mean_weight_cosine=float(turbo_res.mean_weight_cosine),
                min_weight_cosine=float(turbo_res.min_weight_cosine),
                mean_activation_output_cosine=float(turbo_res.mean_activation_output_cosine),
                used_ldlq=bool(turbo_res.used_ldlq),
                max_col_scale_ratio_observed=float(turbo_res.max_col_scale_ratio_observed),
                turbo_codec_used=True,
                turbo_snap_backend=str(turbo_res.snap_backend),
                turbo_tans_backend=str(turbo_res.tans_backend),
                turbo_m_weights_per_sec=float(turbo_res.m_weights_per_sec),
            )
        first = get_expert_weight(ids[0]).detach().to(torch.float32)
        m, n = int(first.shape[0]), int(first.shape[1])
        dev = resolve_compression_device(device) if device is not None else first.device
        del first
        r_eff = max(1, min(int(shared_rank), m, n))

        # Pass 1: exact cross-expert mean W_mean (O(1) expert resident)
        w_sum = torch.zeros((m, n), dtype=torch.float32, device=dev)
        for eid in ids:
            w_sum.add_(get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32))
        w_mean = w_sum / float(len(ids))
        del w_sum
        mean_padded, mean_pad = _pad_cols_for_nvfp4(w_mean, block_size=16)
        w_mean_pkg = BlackwellNVFP4Microscaler.pack_nvfp4(
            mean_padded, block_size=16, use_hadamard=True, seed=seed,
        )
        w_mean_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(w_mean_pkg)[:, :n]
        del w_mean, mean_padded

        # Pass 2: shared basis (U_shared, V_shared)
        if m <= 1024 and n <= 1024:
            cov_row = torch.zeros((m, m), dtype=torch.float32, device=dev)
            cov_col = torch.zeros((n, n), dtype=torch.float32, device=dev)
            for eid in ids:
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                cov_row.addmm_(delta, delta.T, beta=1.0, alpha=1.0 / float(len(ids)))
                cov_col.addmm_(delta.T, delta, beta=1.0, alpha=1.0 / float(len(ids)))
                del delta
            _, eig_u = torch.linalg.eigh(0.5 * (cov_row + cov_row.T))
            _, eig_v = torch.linalg.eigh(0.5 * (cov_col + cov_col.T))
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
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                pw = probe_w[idx_i].unsqueeze(0)
                sketch_u.add_((delta @ omega_r) * pw)
                sketch_v.add_((delta.T @ omega_c) * pw)
                del delta
            q_u, _ = torch.linalg.qr(sketch_u, mode="reduced")
            q_v, _ = torch.linalg.qr(sketch_v, mode="reduced")
            u_raw = q_u[:, :r_eff].contiguous()
            v_raw = q_v[:, :r_eff].contiguous()
            del sketch_u, sketch_v, q_u, q_v, probe_w

        if core_mode == "diagonal" and r_eff > 1:
            energy = torch.zeros((r_eff, r_eff), dtype=torch.float32, device=dev)
            for eid in ids:
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                energy.add_(((u_raw.T @ delta) @ v_raw).pow(2))
                del delta
            u_shared, v_shared = CrossExpertSharedBasisCompressor._pair_orthonormal_atoms(u_raw, v_raw, energy)
            del energy
        else:
            u_shared, v_shared = u_raw, v_raw

        u_bf16 = u_shared.to(torch.bfloat16).contiguous()
        v_bf16 = v_shared.to(torch.bfloat16).contiguous()
        u_f = u_bf16.float()
        v_f = v_bf16.float()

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

        # Pass 3: Safe-guarded Block-8 LDLQ E8 (or plain FWHT E8 when LDLQ is blocked/disabled) + lossless 32-way tANS!
        group_hadamard_seed = int(seed) + 12_000
        run_ldlq = _should_enable_ldlq(
            use_ldlq=use_ldlq,
            safe_ldlq_guard=safe_ldlq_guard,
            n_cal_tokens=int(xf.shape[0]),
            n_cols=n,
        )
        h_ctx: LDLQHessianContext | None = None
        max_cs_ratio = 1.0
        if run_ldlq:
            cs_fp16 = _compute_clamped_col_scales(
                xf, n, max_ratio=max_col_scale_ratio, device=dev,
            )
            max_cs_ratio = max(max_cs_ratio, _measure_col_scales_ratio(cs_fp16))
            h_ctx = prepare_ldlq_hessian_context(
                n_cols=n,
                activations=xf,
                col_scales_fp16=cs_fp16,
                use_col_precond=(cs_fp16 is not None),
                use_hadamard=True,
                seed=group_hadamard_seed,
                damp_ratio=float(ldlq_damp_ratio),
                device=dev,
            )
        # Bound peak batch memory (~128 MiB FP32 on GPU -> 32 experts for 512x2048; ~16 MiB on CPU)
        max_batch_elems = 33_554_432 if dev.type == "cuda" else 4_194_304
        batch_experts = max(1, min(len(ids), 64, max_batch_elems // max(1, m * n)))

        packed_map: dict[int, PackedColdTANSE8Expert] = {}
        w_cos_list: list[float] = []
        o_cos_list: list[float] = []
        for b0 in range(0, len(ids), batch_experts):
            batch_ids = ids[b0 : b0 + batch_experts]
            w_orig_list = [get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) for eid in batch_ids]
            w_e_batch = torch.stack(w_orig_list, dim=0)  # (B_e, m, n)
            if transform_pass3_weight is not None:
                w_tgt_batch = torch.stack(
                    [
                        transform_pass3_weight(eid, w_orig_list[bi]).detach().to(device=dev, dtype=torch.float32)
                        for bi, eid in enumerate(batch_ids)
                    ],
                    dim=0,
                )
            else:
                w_tgt_batch = w_e_batch
            del w_orig_list
            delta_batch = w_tgt_batch - w_mean_rec.unsqueeze(0)
            proj_batch = torch.matmul(torch.matmul(u_f.T.unsqueeze(0), delta_batch), v_f.unsqueeze(0))
            if core_mode == "diagonal":
                c_bf16_batch = torch.diagonal(proj_batch, dim1=-2, dim2=-1).to(torch.bfloat16).contiguous()
                shared_batch = torch.matmul(u_f.unsqueeze(0) * c_bf16_batch.float().unsqueeze(1), v_f.T.unsqueeze(0))
            else:
                c_bf16_batch = proj_batch.to(torch.bfloat16).contiguous()
                shared_batch = torch.matmul(torch.matmul(u_f.unsqueeze(0), c_bf16_batch.float()), v_f.T.unsqueeze(0))
            res_batch = delta_batch - shared_batch

            if run_ldlq and h_ctx is not None:
                pkgs_batch, res_rec_batch, _ = ldlq_e8_quantize_batch(
                    res_batch,
                    hessian_ctx=h_ctx,
                    mode=e8_mode,
                    use_hadamard=True,
                    seed=group_hadamard_seed,
                    return_reconstructed=True,
                )
                assert res_rec_batch is not None
            else:
                pkgs_batch = []
                res_recs: list[torch.Tensor] = []
                for bi in range(len(batch_ids)):
                    p_plain = ActivationWeightedE8Compressor.compress(
                        res_batch[bi],
                        mode=e8_mode,
                        tower_rank=0,
                        use_hadamard=True,
                        seed=group_hadamard_seed,
                    )
                    pkgs_batch.append(p_plain)
                    res_recs.append(ActivationWeightedE8Compressor.dequantize(p_plain))
                res_rec_batch = torch.stack(res_recs, dim=0)
                del res_recs

            for bi, eid in enumerate(batch_ids):
                p_e8_item = pkgs_batch[bi]
                max_cs_ratio = max(max_cs_ratio, _measure_col_scales_ratio(p_e8_item.col_scales_fp16))
                res_rec = res_rec_batch[bi]
                p_tans = compress_e8_weight_with_tans(p_e8_item)
                if dev.type != "cpu":
                    p_tans = _offload_to_cpu(p_tans)
                w_rec = w_mean_rec + shared_batch[bi] + res_rec
                w_cos = _cosine_flat(w_rec, w_e_batch[bi])
                o_cos = _cosine_flat(xf_eval @ w_rec.T, xf_eval @ w_e_batch[bi].T)
                w_cos_list.append(w_cos)
                o_cos_list.append(o_cos)
                c_bf16 = c_bf16_batch[bi].clone().contiguous()
                packed_map[eid] = PackedColdTANSE8Expert(
                    expert_id=eid,
                    core_bf16=_offload_to_cpu(c_bf16) if dev.type != "cpu" else c_bf16,
                    residual_tans_e8=p_tans,
                    weight_cosine=round(w_cos, 6),
                    activation_output_cosine=round(o_cos, 6),
                )
            del w_e_batch, w_tgt_batch, delta_batch, proj_batch, c_bf16_batch, shared_batch, res_batch, pkgs_batch, res_rec_batch

        shared_bytes = (
            w_mean_pkg["packed_u8"].numel()
            + w_mean_pkg["block_scales_f32"].numel()
            + (u_bf16.numel() + v_bf16.numel()) * 2
        )
        per_exp_bytes = sum(pe.per_expert_bytes for pe in packed_map.values())
        total_bytes = shared_bytes + per_exp_bytes
        bf16_bytes = len(ids) * m * n * 2
        total_weights = len(ids) * m * n

        if dev.type != "cpu":
            w_mean_pkg = _offload_to_cpu(w_mean_pkg)
            u_bf16 = _offload_to_cpu(u_bf16)
            v_bf16 = _offload_to_cpu(v_bf16)
        del w_mean_rec, u_f, v_f, xf, xf_eval, h_ctx

        return PackedColdTANSE8MoEGroup(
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
            effective_bits_per_weight=round(8.0 * total_bytes / float(total_weights), 4),
            compression_vs_bf16_x=round(bf16_bytes / max(1.0, float(total_bytes)), 3),
            mean_weight_cosine=round(float(np.mean(w_cos_list)), 6),
            min_weight_cosine=round(float(np.min(w_cos_list)), 6),
            mean_activation_output_cosine=round(float(np.mean(o_cos_list)), 6),
            used_ldlq=bool(run_ldlq),
            max_col_scale_ratio_observed=round(float(max_cs_ratio), 6),
        )

    @staticmethod
    def reconstruct_expert(group: PackedColdTANSE8MoEGroup, expert_id: int) -> torch.Tensor:
        if expert_id not in group.experts:
            raise KeyError(f"expert_id {expert_id} not in PackedColdTANSE8MoEGroup")
        _, n = group.shape
        pe = group.experts[expert_id]
        w_mean = BlackwellNVFP4Microscaler.unpack_nvfp4(group.w_mean_nvfp4)[:, :n]
        u_f = group.u_shared_bf16.float()
        v_f = group.v_shared_bf16.float()
        if group.core_mode == "diagonal":
            shared_part = (u_f * pe.core_bf16.float().unsqueeze(0)) @ v_f.T
        else:
            shared_part = (u_f @ pe.core_bf16.float()) @ v_f.T
        res = dequantize_tans_e8_weight(pe.residual_tans_e8)
        return w_mean + shared_part + res


@dataclass
class PackedColdLeech24Expert:
    """One Cold MoE expert encoded as shared-basis core + 24-D `Lambda_24 + SO(24) + tANS` residual."""

    expert_id: int
    core_bf16: torch.Tensor
    residual_leech24: PackedLeech24TANSWeight
    weight_cosine: float
    activation_output_cosine: float

    @property
    def per_expert_bytes(self) -> int:
        return int(self.core_bf16.numel() * 2 + self.residual_leech24.total_bytes)


@dataclass
class PackedColdLeech24MoEGroup:
    """Wave 6 Cold MoE group: `W_mean(NVFP4) + U_shared core_e V_shared^T + Lambda_24+SO(24)+tANS(Delta_e)`."""

    shape: tuple[int, int]
    shared_rank: int
    core_mode: str
    w_mean_nvfp4: dict[str, Any]
    w_mean_pad_cols: int
    u_shared_bf16: torch.Tensor
    v_shared_bf16: torch.Tensor
    experts: dict[int, PackedColdLeech24Expert]
    shared_overhead_bytes: int
    total_packed_bytes: int
    bf16_bytes: int
    effective_bits_per_weight: float
    compression_vs_bf16_x: float
    mean_weight_cosine: float
    min_weight_cosine: float
    mean_activation_output_cosine: float


class StreamingCrossExpertLeech24TANSCompressor:
    """O(1)-expert streaming Cross-Expert Shared-Basis + exact 24-D `Lambda_24 + SO(24) + 32-way tANS`."""

    @classmethod
    def compress_experts(
        cls,
        expert_ids: Sequence[int],
        get_expert_weight: Callable[[int], torch.Tensor],
        *,
        shared_rank: int = 16,
        core_mode: str = "diagonal",
        target_bpw: float = 0.28,
        activations: torch.Tensor | None = None,
        eval_activations: torch.Tensor | None = None,
        device: str | torch.device | None = None,
        seed: int = 2026,
    ) -> PackedColdLeech24MoEGroup:
        ids = [int(e) for e in expert_ids]
        if not ids:
            raise ValueError("expert_ids must be non-empty")
        first = get_expert_weight(ids[0]).detach().to(torch.float32)
        m, n = int(first.shape[0]), int(first.shape[1])
        dev = resolve_compression_device(device) if device is not None else first.device
        del first
        r_eff = max(1, min(int(shared_rank), m, n))

        # Pass 1: exact cross-expert mean W_mean
        w_sum = torch.zeros((m, n), dtype=torch.float32, device=dev)
        for eid in ids:
            w_sum.add_(get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32))
        w_mean = w_sum / float(len(ids))
        del w_sum
        mean_padded, mean_pad = _pad_cols_for_nvfp4(w_mean, block_size=16)
        w_mean_pkg = BlackwellNVFP4Microscaler.pack_nvfp4(
            mean_padded, block_size=16, use_hadamard=True, seed=seed,
        )
        w_mean_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(w_mean_pkg)[:, :n]
        del w_mean, mean_padded

        # Pass 2: shared basis (U_shared, V_shared)
        if m <= 1024 and n <= 1024:
            cov_row = torch.zeros((m, m), dtype=torch.float32, device=dev)
            cov_col = torch.zeros((n, n), dtype=torch.float32, device=dev)
            for eid in ids:
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                cov_row.addmm_(delta, delta.T, beta=1.0, alpha=1.0 / float(len(ids)))
                cov_col.addmm_(delta.T, delta, beta=1.0, alpha=1.0 / float(len(ids)))
                del delta
            _, eig_u = torch.linalg.eigh(0.5 * (cov_row + cov_row.T))
            _, eig_v = torch.linalg.eigh(0.5 * (cov_col + cov_col.T))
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
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                pw = probe_w[idx_i].unsqueeze(0)
                sketch_u.add_((delta @ omega_r) * pw)
                sketch_v.add_((delta.T @ omega_c) * pw)
                del delta
            q_u, _ = torch.linalg.qr(sketch_u, mode="reduced")
            q_v, _ = torch.linalg.qr(sketch_v, mode="reduced")
            u_raw = q_u[:, :r_eff].contiguous()
            v_raw = q_v[:, :r_eff].contiguous()
            del sketch_u, sketch_v, q_u, q_v, probe_w

        if core_mode == "diagonal" and r_eff > 1:
            energy = torch.zeros((r_eff, r_eff), dtype=torch.float32, device=dev)
            for eid in ids:
                delta = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32) - w_mean_rec
                energy.add_(((u_raw.T @ delta) @ v_raw).pow(2))
                del delta
            u_shared, v_shared = CrossExpertSharedBasisCompressor._pair_orthonormal_atoms(u_raw, v_raw, energy)
            del energy
        else:
            u_shared, v_shared = u_raw, v_raw

        u_bf16 = u_shared.to(torch.bfloat16).contiguous()
        v_bf16 = v_shared.to(torch.bfloat16).contiguous()
        u_f = u_bf16.float()
        v_f = v_bf16.float()
        xf = (
            eval_activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
            if eval_activations is not None
            else (activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n) if activations is not None else None)
        )

        # Pass 3: per-expert core + 24-D Leech Lattice Lambda_24 + SO(24) + 32-way tANS!
        packed_map: dict[int, PackedColdLeech24Expert] = {}
        w_cos_list: list[float] = []
        o_cos_list: list[float] = []
        for pos, eid in enumerate(ids):
            w_e = get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32)
            delta = w_e - w_mean_rec
            proj = (u_f.T @ delta) @ v_f
            if core_mode == "diagonal":
                c_bf16 = torch.diagonal(proj).to(torch.bfloat16).contiguous()
                shared_part = (u_f * c_bf16.float().unsqueeze(0)) @ v_f.T
            else:
                c_bf16 = proj.to(torch.bfloat16).contiguous()
                shared_part = (u_f @ c_bf16.float()) @ v_f.T
            residual = delta - shared_part
            # Leech-24 Golay/tANS codec operates on CPU; pass CPU residual so packed package stays cleanly on CPU
            p_l24 = compress_leech24_with_tans(
                residual.detach().to("cpu"),
                mode="auto",
                target_bpw=float(target_bpw),
                use_so24_alignment=True,
                use_hadamard=False,
                seed=int(seed) + 14_000 + pos,
            )
            res_rec = decompress_leech24_with_tans(p_l24, backend="cpu").to(device=dev)
            w_rec = w_mean_rec + shared_part + res_rec
            w_cos = _cosine_flat(w_rec, w_e)
            o_cos = _cosine_flat(xf @ w_rec.T, xf @ w_e.T) if xf is not None else w_cos
            w_cos_list.append(w_cos)
            o_cos_list.append(o_cos)
            packed_map[eid] = PackedColdLeech24Expert(
                expert_id=eid,
                core_bf16=_offload_to_cpu(c_bf16) if dev.type != "cpu" else c_bf16,
                residual_leech24=p_l24,
                weight_cosine=round(w_cos, 6),
                activation_output_cosine=round(o_cos, 6),
            )
            del w_e, delta, proj, shared_part, residual, res_rec, w_rec, c_bf16

        shared_bytes = (
            w_mean_pkg["packed_u8"].numel()
            + w_mean_pkg["block_scales_f32"].numel()
            + (u_bf16.numel() + v_bf16.numel()) * 2
        )
        per_exp_bytes = sum(pe.per_expert_bytes for pe in packed_map.values())
        total_bytes = shared_bytes + per_exp_bytes
        bf16_bytes = len(ids) * m * n * 2
        total_weights = len(ids) * m * n

        if dev.type != "cpu":
            w_mean_pkg = _offload_to_cpu(w_mean_pkg)
            u_bf16 = _offload_to_cpu(u_bf16)
            v_bf16 = _offload_to_cpu(v_bf16)
        del w_mean_rec, u_f, v_f, xf

        return PackedColdLeech24MoEGroup(
            shape=(m, n),
            shared_rank=r_eff,
            core_mode=core_mode,
            w_mean_nvfp4=w_mean_pkg,
            w_mean_pad_cols=mean_pad,
            u_shared_bf16=u_bf16,
            v_shared_bf16=v_bf16,
            experts=packed_map,
            shared_overhead_bytes=shared_bytes,
            total_packed_bytes=total_bytes,
            bf16_bytes=bf16_bytes,
            effective_bits_per_weight=round(8.0 * total_bytes / float(total_weights), 4),
            compression_vs_bf16_x=round(bf16_bytes / max(1.0, float(total_bytes)), 3),
            mean_weight_cosine=round(float(np.mean(w_cos_list)), 6),
            min_weight_cosine=round(float(np.min(w_cos_list)), 6),
            mean_activation_output_cosine=round(float(np.mean(o_cos_list)), 6),
        )

    @staticmethod
    def reconstruct_expert(group: PackedColdLeech24MoEGroup, expert_id: int) -> torch.Tensor:
        if expert_id not in group.experts:
            raise KeyError(f"expert_id {expert_id} not in PackedColdLeech24MoEGroup")
        _, n = group.shape
        pe = group.experts[expert_id]
        w_mean = BlackwellNVFP4Microscaler.unpack_nvfp4(group.w_mean_nvfp4)[:, :n]
        u_f = group.u_shared_bf16.float()
        v_f = group.v_shared_bf16.float()
        if group.core_mode == "diagonal":
            shared_part = (u_f * pe.core_bf16.float().unsqueeze(0)) @ v_f.T
        else:
            shared_part = (u_f @ pe.core_bf16.float()) @ v_f.T
        res = decompress_leech24_with_tans(pe.residual_leech24)
        return w_mean + shared_part + res


@dataclass
class PackedCrossExpertMotifGroup:
    """Wave 6 Cold MoE group wrapping Sprint 6B `PackedCrossExpertMotifLayer` + FWHT/NVFP4 `W_mean`."""

    expert_ids: list[int]
    motif_layer: PackedCrossExpertMotifLayer
    total_packed_bytes: int
    bf16_bytes: int
    effective_bits_per_weight: float
    compression_vs_bf16_x: float
    mean_weight_cosine: float
    min_weight_cosine: float
    mean_activation_output_cosine: float
    w_mean_nvfp4: dict[str, Any] | None = None
    w_mean_pad_cols: int = 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.motif_layer.out_features, self.motif_layer.in_features)

    @property
    def experts(self) -> dict[int, int]:
        return {eid: idx for idx, eid in enumerate(self.expert_ids)}


class StreamingCrossExpertMotifGroupCompressor:
    """Wave 6 wrapper calling Sprint 6B `CrossExpertMotifCompressor` for `<= 0.30 b/w` Cold MoE tiers."""

    @classmethod
    def compress_experts(
        cls,
        expert_ids: Sequence[int],
        get_expert_weight: Callable[[int], torch.Tensor],
        *,
        shared_subspace_rank: int = 4,
        motif_dim: int = 16,
        dict_size: int = 256,
        deadzone_lambda: float = 1.25,
        activations: torch.Tensor | None = None,
        eval_activations: torch.Tensor | None = None,
        device: str | torch.device | None = None,
        seed: int = 2026,
    ) -> PackedCrossExpertMotifGroup:
        ids = [int(e) for e in expert_ids]
        if not ids:
            raise ValueError("expert_ids must be non-empty")
        first = get_expert_weight(ids[0]).detach().to(torch.float32)
        dev = resolve_compression_device(device) if device is not None else first.device
        w_list = [first.to(device=dev)]
        for eid in ids[1:]:
            w_list.append(get_expert_weight(eid).detach().to(device=dev, dtype=torch.float32))
        del first
        w_stack = torch.stack(w_list, dim=0).contiguous()  # (E_cold, M, N) on `dev` (GPU on GB10!)
        del w_list
        n_exp, m, n = int(w_stack.shape[0]), int(w_stack.shape[1]), int(w_stack.shape[2])
        d_m = 16 if (n >= 16 and int(motif_dim) == 16) else 8
        n_blocks_tot = n_exp * m * max(1, (n + d_m - 1) // d_m)
        k_eff = min(int(dict_size), max(16, n_blocks_tot // 2))
        r_eff = max(0, min(int(shared_subspace_rank), m, n))
        xf = activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n) if activations is not None else None

        # High-fidelity amortized `W_mean`: lossless BF16 when E >= 128 (`<= 0.125 b/w`, 0.018 b/w at E=896,
        # eliminating SwiGLU error cascade across gate*up@down!), or FWHT/NVFP4 when E < 128.
        w_mean_pkg: dict[str, Any] | None = None
        mean_pad = 0
        mean_bytes = 0
        if n_exp >= 128:
            pkg, _ = CrossExpertMotifCompressor.compress(
                w_stack,
                activations=xf,
                motif_dim=d_m,
                dict_size=k_eff,
                shared_mean_mode="bf16",
                shared_subspace_rank=r_eff,
                deadzone_lambda=float(deadzone_lambda),
                use_hadamard=False,
                scale_mode="expert",
                seed=int(seed),
            )
            w_hat = CrossExpertMotifCompressor.dequantize_all(pkg, tans_backend="cpu")
        else:
            w_mean = w_stack.mean(dim=0)
            mean_padded, mean_pad = _pad_cols_for_nvfp4(w_mean, block_size=16)
            w_mean_pkg = BlackwellNVFP4Microscaler.pack_nvfp4(
                mean_padded, block_size=16, use_hadamard=True, seed=int(seed),
            )
            w_mean_rec = BlackwellNVFP4Microscaler.unpack_nvfp4(w_mean_pkg)[:, :n]
            del w_mean, mean_padded
            pkg, _ = CrossExpertMotifCompressor.compress(
                w_stack - w_mean_rec.unsqueeze(0),
                activations=xf,
                motif_dim=d_m,
                dict_size=k_eff,
                shared_mean_mode="none",
                shared_subspace_rank=r_eff,
                deadzone_lambda=float(deadzone_lambda),
                use_hadamard=False,
                scale_mode="expert",
                seed=int(seed),
            )
            w_hat = w_mean_rec.unsqueeze(0) + CrossExpertMotifCompressor.dequantize_all(pkg, tans_backend="cpu")
            mean_bytes = int(w_mean_pkg["packed_u8"].numel() + w_mean_pkg["block_scales_f32"].numel())
            del w_mean_rec

        xf_eval = (
            eval_activations.detach().to(device=dev, dtype=torch.float32).reshape(-1, n)
            if eval_activations is not None
            else xf
        )
        w_cos_list: list[float] = []
        o_cos_list: list[float] = []
        for idx_e in range(n_exp):
            wc = _cosine_flat(w_hat[idx_e], w_stack[idx_e])
            oc = _cosine_flat(xf_eval @ w_hat[idx_e].T, xf_eval @ w_stack[idx_e].T) if xf_eval is not None else wc
            w_cos_list.append(wc)
            o_cos_list.append(oc)
        del w_stack, w_hat, xf_eval

        tot_b = int(pkg.total_bytes) + mean_bytes
        bf16_b = n_exp * m * n * 2
        eff_bpw = round(8.0 * float(tot_b) / float(max(1, n_exp * m * n)), 4)
        if dev.type != "cpu":
            pkg = _offload_to_cpu(pkg)
            if w_mean_pkg is not None:
                w_mean_pkg = _offload_to_cpu(w_mean_pkg)
        del xf
        _cleanup_device_cache(dev)
        return PackedCrossExpertMotifGroup(
            expert_ids=ids,
            motif_layer=pkg,
            total_packed_bytes=tot_b,
            bf16_bytes=bf16_b,
            effective_bits_per_weight=eff_bpw,
            compression_vs_bf16_x=round(bf16_b / max(1.0, float(tot_b)), 3),
            mean_weight_cosine=round(float(np.mean(w_cos_list)), 6),
            min_weight_cosine=round(float(np.min(w_cos_list)), 6),
            mean_activation_output_cosine=round(float(np.mean(o_cos_list)), 6),
            w_mean_nvfp4=w_mean_pkg,
            w_mean_pad_cols=mean_pad,
        )

    @staticmethod
    def reconstruct_all(group: PackedCrossExpertMotifGroup) -> torch.Tensor:
        all_w = CrossExpertMotifCompressor.dequantize_all(group.motif_layer, tans_backend="cpu")
        if group.w_mean_nvfp4 is not None:
            _, n = group.shape
            w_mean = BlackwellNVFP4Microscaler.unpack_nvfp4(group.w_mean_nvfp4)[:, :n].to(
                device=all_w.device, dtype=all_w.dtype
            )
            all_w = all_w + w_mean.unsqueeze(0)
        return all_w

    @staticmethod
    def reconstruct_expert(group: PackedCrossExpertMotifGroup, expert_id: int) -> torch.Tensor:
        pos = group.experts.get(int(expert_id))
        if pos is None:
            raise KeyError(f"expert_id {expert_id} not in PackedCrossExpertMotifGroup")
        return StreamingCrossExpertMotifGroupCompressor.reconstruct_all(group)[pos]


class HybridE8CompressedMoELayer(CompressedMoELayer):
    """3-tier Hero + Warm + Cold (`bitnet158` / `e8_*` / `e8_tans_ldlq` / `leech24_tans` / `cross_expert_motif`) layer."""

    def __init__(
        self,
        *,
        warm_expert_ids: list[int] | None = None,
        warm_codec: str = "nvfp4_lorc",
        cold_codec: str = "bitnet158",
        stack_shared_basis: bool = True,
        warm_up: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] | None = None,
        warm_down: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] | None = None,
        warm_gate: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] | None = None,
        cold_e8_up: Any = None,
        cold_e8_down: Any = None,
        cold_e8_gate: Any = None,
        **base_kwargs: Any,
    ) -> None:
        super().__init__(**base_kwargs)
        self.warm_expert_ids: list[int] = list(warm_expert_ids or [])
        self.warm_codec: str = str(warm_codec)
        self.cold_codec: str = str(cold_codec)
        self.stack_shared_basis: bool = bool(stack_shared_basis)
        self.warm_up: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = dict(warm_up or {})
        self.warm_down: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = dict(warm_down or {})
        self.warm_gate: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = dict(warm_gate or {})
        self.cold_e8_up = cold_e8_up
        self.cold_e8_down = cold_e8_down
        self.cold_e8_gate = cold_e8_gate

    @staticmethod
    def _reconstruct_any_mat(pkg: PackedE8Weight | PackedHessianSVDNVFP4) -> torch.Tensor:
        if isinstance(pkg, PackedE8Weight):
            return ActivationWeightedE8Compressor.dequantize(pkg)
        return ActivationWeightedHessianSVDTower.reconstruct(pkg)

    @staticmethod
    def _reconstruct_cold_frontier_mat(group: Any, expert_id: int) -> torch.Tensor:
        if isinstance(group, PackedColdE8MoEGroup):
            return StreamingCrossExpertE8Compressor.reconstruct_expert(group, expert_id)
        if isinstance(group, PackedColdTANSE8MoEGroup):
            return StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(group, expert_id)
        if isinstance(group, PackedColdLeech24MoEGroup):
            return StreamingCrossExpertLeech24TANSCompressor.reconstruct_expert(group, expert_id)
        if isinstance(group, PackedCrossExpertMotifGroup):
            return StreamingCrossExpertMotifGroupCompressor.reconstruct_expert(group, expert_id)
        if isinstance(group, dict):
            return ActivationWeightedE8Compressor.dequantize(group[expert_id])
        raise TypeError(f"Unsupported cold group type: {type(group).__name__}")

    def reconstruct_expert_mats(self, expert_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if expert_id in self.hero_up:
            return super().reconstruct_expert_mats(expert_id)
        if expert_id in self.warm_up:
            up = self._reconstruct_any_mat(self.warm_up[expert_id])
            dn = self._reconstruct_any_mat(self.warm_down[expert_id])
            gt = self._reconstruct_any_mat(self.warm_gate[expert_id]) if expert_id in self.warm_gate else None
            return up, dn, gt
        if self.cold_e8_up is not None:
            has_eid = (
                (isinstance(self.cold_e8_up, dict) and expert_id in self.cold_e8_up)
                or (hasattr(self.cold_e8_up, "experts") and expert_id in self.cold_e8_up.experts)
            )
            if has_eid:
                up = self._reconstruct_cold_frontier_mat(self.cold_e8_up, expert_id)
                dn = self._reconstruct_cold_frontier_mat(self.cold_e8_down, expert_id)
                gt = (
                    self._reconstruct_cold_frontier_mat(self.cold_e8_gate, expert_id)
                    if self.cold_e8_gate is not None
                    else None
                )
                return up, dn, gt
        return super().reconstruct_expert_mats(expert_id)

    @staticmethod
    def _matmul_cold_e8_group(
        group: PackedColdE8MoEGroup,
        expert_id: int,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Factored `x @ (W_mean + U core V^T + Q_E8(Delta_e))^T` without materializing dense cold weights."""
        _, n = group.shape
        xf = x.to(torch.float32)
        pe = group.experts[expert_id]
        w_mean = BlackwellNVFP4Microscaler.unpack_nvfp4(group.w_mean_nvfp4)[:, :n].to(device=xf.device, dtype=torch.float32)
        u_f = group.u_shared_bf16.to(device=xf.device, dtype=torch.float32)
        v_f = group.v_shared_bf16.to(device=xf.device, dtype=torch.float32)
        v_proj = xf @ v_f
        if group.core_mode == "diagonal":
            shared_out = (v_proj * pe.core_bf16.to(device=xf.device, dtype=torch.float32).unsqueeze(0)) @ u_f.T
        else:
            shared_out = (v_proj @ pe.core_bf16.to(device=xf.device, dtype=torch.float32).T) @ u_f.T
        res_out = ActivationWeightedE8Compressor.linear_forward(xf, pe.residual_e8)
        return F.linear(xf, w_mean) + shared_out + res_out

    def forward_moe(
        self,
        hidden: torch.Tensor,
        *,
        router: EntropyAdaptiveMoERouter | None = None,
        top_k: int = 8,
        use_fused_kernels: bool = True,
        force_torch: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Execute 3-tier Hero/Warm/Cold MoE forward compatible with fused kernel & Wave 6 frontier dispatch."""
        if not use_fused_kernels:
            return super().forward_moe(
                hidden, router=router, top_k=top_k, use_fused_kernels=False, force_torch=force_torch,
            )

        orig_shape = hidden.shape
        d_model = int(hidden.shape[-1])
        x_flat = hidden.to(torch.float32).reshape(-1, d_model)
        logits = F.linear(x_flat, self.router_gate_bf16.to(device=x_flat.device, dtype=torch.float32))

        if router is not None:
            rt = router.route(logits)
            idx_flat = rt.topk_indices
            w_flat = rt.topk_weights
            route_meta: dict[str, Any] = {
                "adaptive": True,
                "mean_active_k": rt.mean_active_k,
                "active_expert_reduction_x": rt.active_expert_reduction_x,
                "tier_counts": rt.tier_counts,
            }
        else:
            k_cap = min(int(top_k), self.num_experts)
            probs = F.softmax(logits, dim=-1)
            vals, idx_flat = torch.topk(probs, k=k_cap, dim=-1, sorted=True)
            w_flat = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            route_meta = {
                "adaptive": False,
                "mean_active_k": float(k_cap),
                "active_expert_reduction_x": 1.0,
            }

        dispatch_counts = {
            "nvfp4_lorc": 0,
            "bitnet158_lut243": 0,
            "e8_lattice": 0,
            "e8_tans_ldlq": 0,
            "leech24_tans": 0,
            "cross_expert_motif": 0,
        }
        out = torch.zeros_like(x_flat)
        active_mask = w_flat > 0.0
        if not bool(active_mask.any().item()):
            route_meta["kernel_dispatch"] = {"fused_kernels_used": True, **dispatch_counts}
            return out.reshape(orig_shape).to(dtype=hidden.dtype), route_meta

        tok_ids, slot_ids = torch.nonzero(active_mask, as_tuple=True)
        exp_ids = idx_flat[tok_ids, slot_ids]
        slot_w = w_flat[tok_ids, slot_ids]

        # Pre-decode shared motif tensors ONCE per forward if cold tier is `cross_expert_motif`
        motif_cache_up = (
            StreamingCrossExpertMotifGroupCompressor.reconstruct_all(self.cold_e8_up).to(x_flat.device)
            if isinstance(self.cold_e8_up, PackedCrossExpertMotifGroup)
            else None
        )
        motif_cache_dn = (
            StreamingCrossExpertMotifGroupCompressor.reconstruct_all(self.cold_e8_down).to(x_flat.device)
            if isinstance(self.cold_e8_down, PackedCrossExpertMotifGroup)
            else None
        )
        motif_cache_gt = (
            StreamingCrossExpertMotifGroupCompressor.reconstruct_all(self.cold_e8_gate).to(x_flat.device)
            if isinstance(self.cold_e8_gate, PackedCrossExpertMotifGroup)
            else None
        )

        def _mm_hero(pkg: PackedHessianSVDNVFP4, x_in: torch.Tensor) -> torch.Tensor:
            dispatch_counts["nvfp4_lorc"] += 1
            try:
                return ActivationWeightedHessianSVDTower.matmul(pkg, x_in, force_torch=force_torch)  # type: ignore[call-arg]
            except TypeError:
                return ActivationWeightedHessianSVDTower.matmul(pkg, x_in)

        def _mm_warm(pkg: PackedE8Weight | PackedHessianSVDNVFP4, x_in: torch.Tensor) -> torch.Tensor:
            if isinstance(pkg, PackedE8Weight):
                dispatch_counts["e8_lattice"] += 1
                return ActivationWeightedE8Compressor.linear_forward(x_in, pkg)
            return _mm_hero(pkg, x_in)

        for eid in torch.unique(exp_ids).tolist():
            sel = exp_ids == eid
            t_sel = tok_ids[sel]
            w_sel = slot_w[sel].unsqueeze(-1)
            x_e = x_flat.index_select(0, t_sel)

            if eid in self.hero_up:
                up_out = _mm_hero(self.hero_up[eid], x_e)
                if eid in self.hero_gate:
                    h_e = F.silu(_mm_hero(self.hero_gate[eid], x_e)) * up_out
                else:
                    h_e = F.silu(up_out)
                y_e = _mm_hero(self.hero_down[eid], h_e)
            elif eid in self.warm_up:
                up_out = _mm_warm(self.warm_up[eid], x_e)
                if eid in self.warm_gate:
                    h_e = F.silu(_mm_warm(self.warm_gate[eid], x_e)) * up_out
                else:
                    h_e = F.silu(up_out)
                y_e = _mm_warm(self.warm_down[eid], h_e)
            elif isinstance(self.cold_e8_up, PackedColdE8MoEGroup) and eid in self.cold_e8_up.experts:
                assert isinstance(self.cold_e8_down, PackedColdE8MoEGroup)
                up_out = self._matmul_cold_e8_group(self.cold_e8_up, eid, x_e)
                dispatch_counts["e8_lattice"] += 1
                if isinstance(self.cold_e8_gate, PackedColdE8MoEGroup):
                    h_e = F.silu(self._matmul_cold_e8_group(self.cold_e8_gate, eid, x_e)) * up_out
                    dispatch_counts["e8_lattice"] += 1
                else:
                    h_e = F.silu(up_out)
                y_e = self._matmul_cold_e8_group(self.cold_e8_down, eid, h_e)
                dispatch_counts["e8_lattice"] += 1
            elif isinstance(self.cold_e8_up, PackedColdTANSE8MoEGroup) and eid in self.cold_e8_up.experts:
                up_w = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(self.cold_e8_up, eid).to(x_e.device)
                dn_w = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(self.cold_e8_down, eid).to(x_e.device)
                if isinstance(self.cold_e8_gate, PackedColdTANSE8MoEGroup):
                    gt_w = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(self.cold_e8_gate, eid).to(x_e.device)
                    h_e = F.silu(F.linear(x_e, gt_w)) * F.linear(x_e, up_w)
                    dispatch_counts["e8_tans_ldlq"] += 3
                else:
                    h_e = F.silu(F.linear(x_e, up_w))
                    dispatch_counts["e8_tans_ldlq"] += 2
                y_e = F.linear(h_e, dn_w)
            elif isinstance(self.cold_e8_up, PackedColdLeech24MoEGroup) and eid in self.cold_e8_up.experts:
                up_w = StreamingCrossExpertLeech24TANSCompressor.reconstruct_expert(self.cold_e8_up, eid).to(x_e.device)
                dn_w = StreamingCrossExpertLeech24TANSCompressor.reconstruct_expert(self.cold_e8_down, eid).to(x_e.device)
                if isinstance(self.cold_e8_gate, PackedColdLeech24MoEGroup):
                    gt_w = StreamingCrossExpertLeech24TANSCompressor.reconstruct_expert(self.cold_e8_gate, eid).to(x_e.device)
                    h_e = F.silu(F.linear(x_e, gt_w)) * F.linear(x_e, up_w)
                    dispatch_counts["leech24_tans"] += 3
                else:
                    h_e = F.silu(F.linear(x_e, up_w))
                    dispatch_counts["leech24_tans"] += 2
                y_e = F.linear(h_e, dn_w)
            elif isinstance(self.cold_e8_up, PackedCrossExpertMotifGroup) and eid in self.cold_e8_up.experts:
                assert motif_cache_up is not None and motif_cache_dn is not None
                pos_m = self.cold_e8_up.experts[eid]
                up_w = motif_cache_up[pos_m]
                dn_w = motif_cache_dn[pos_m]
                if motif_cache_gt is not None:
                    h_e = F.silu(F.linear(x_e, motif_cache_gt[pos_m])) * F.linear(x_e, up_w)
                    dispatch_counts["cross_expert_motif"] += 3
                else:
                    h_e = F.silu(F.linear(x_e, up_w))
                    dispatch_counts["cross_expert_motif"] += 2
                y_e = F.linear(h_e, dn_w)
            elif isinstance(self.cold_e8_up, dict) and eid in self.cold_e8_up:
                assert isinstance(self.cold_e8_down, dict)
                up_out = ActivationWeightedE8Compressor.linear_forward(x_e, self.cold_e8_up[eid])
                dispatch_counts["e8_lattice"] += 1
                if isinstance(self.cold_e8_gate, dict) and eid in self.cold_e8_gate:
                    h_e = F.silu(ActivationWeightedE8Compressor.linear_forward(x_e, self.cold_e8_gate[eid])) * up_out
                    dispatch_counts["e8_lattice"] += 1
                else:
                    h_e = F.silu(up_out)
                y_e = ActivationWeightedE8Compressor.linear_forward(h_e, self.cold_e8_down[eid])
                dispatch_counts["e8_lattice"] += 1
            elif self.cold_up is not None and eid in self.cold_up.experts:
                up, dn, gt = super().reconstruct_expert_mats(eid)
                h_e = F.silu(F.linear(x_e, gt)) * F.linear(x_e, up) if gt is not None else F.silu(F.linear(x_e, up))
                y_e = F.linear(h_e, dn)
                dispatch_counts["bitnet158_lut243"] += 3 if gt is not None else 2
            else:
                raise KeyError(f"expert_id {eid} missing from HybridE8CompressedMoELayer {self.layer_idx}")

            out.index_add_(0, t_sel, y_e * w_sel)

        route_meta["kernel_dispatch"] = {"fused_kernels_used": True, **dispatch_counts}
        return out.reshape(orig_shape).to(dtype=hidden.dtype), route_meta


def _pack_e8_weight_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: PackedE8Weight,
    *,
    weight_cosine: float | None = None,
    activation_output_cosine: float | None = None,
) -> dict[str, Any]:
    tensors[f"{prefix}.packed_codes"] = pkg.packed_codes.detach().to("cpu").contiguous()
    tensors[f"{prefix}.row_scales"] = pkg.row_scales.detach().to("cpu", dtype=torch.float16).contiguous()
    has_tower = pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None
    if has_tower:
        tensors[f"{prefix}.u_tower"] = pkg.u_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
        tensors[f"{prefix}.v_tower"] = pkg.v_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
    has_col_scales = pkg.col_scales_fp16 is not None
    if has_col_scales:
        tensors[f"{prefix}.col_scales"] = pkg.col_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()  # type: ignore[union-attr]
    has_so8 = pkg.so8_rot_q is not None
    if has_so8:
        tensors[f"{prefix}.so8_rot_q"] = pkg.so8_rot_q.detach().to("cpu", dtype=torch.float32).contiguous()  # type: ignore[union-attr]
    return {
        "kind": "e8_lattice",
        "mode": str(pkg.mode),
        "orig_shape": [int(pkg.orig_shape[0]), int(pkg.orig_shape[1])],
        "padded_in_features": int(pkg.padded_in_features),
        "fwht_block_size": int(pkg.fwht_block_size),
        "packed_trit_count": int(pkg.packed_trit_count),
        "use_hadamard": bool(pkg.use_hadamard),
        "hadamard_seed": int(pkg.hadamard_seed),
        "shift_val": float(pkg.shift_val),
        "tower_rank": int(pkg.tower_rank),
        "has_tower": has_tower,
        "has_col_scales": has_col_scales,
        "has_so8": has_so8,
        "cubic_gamma": float(getattr(pkg, "cubic_gamma", 0.0)),
        "shell_radii": [float(r) for r in pkg.shell_radii] if pkg.shell_radii is not None else None,
        "total_bytes": int(pkg.total_bytes),
        "effective_bits_per_weight": float(pkg.effective_bits_per_weight),
        "weight_cosine": float(weight_cosine) if weight_cosine is not None else None,
        "activation_output_cosine": float(activation_output_cosine) if activation_output_cosine is not None else None,
    }


def _unpack_e8_weight_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedE8Weight:
    m, n = int(meta["orig_shape"][0]), int(meta["orig_shape"][1])
    u_t = tensors[f"{prefix}.u_tower"].to(torch.bfloat16) if meta.get("has_tower") else None
    v_t = tensors[f"{prefix}.v_tower"].to(torch.bfloat16) if meta.get("has_tower") else None
    c_s = tensors[f"{prefix}.col_scales"].to(torch.float16) if meta.get("has_col_scales") else None
    so8_q = tensors[f"{prefix}.so8_rot_q"].to(torch.float32) if meta.get("has_so8") else None
    sr_raw = meta.get("shell_radii")
    shell_radii = (float(sr_raw[0]), float(sr_raw[1]), float(sr_raw[2])) if sr_raw is not None else None
    return PackedE8Weight(
        mode=str(meta["mode"]),
        orig_shape=(m, n),
        padded_in_features=int(meta["padded_in_features"]),
        fwht_block_size=int(meta["fwht_block_size"]),
        packed_codes=tensors[f"{prefix}.packed_codes"].contiguous(),
        packed_trit_count=int(meta["packed_trit_count"]),
        row_scales=tensors[f"{prefix}.row_scales"].to(torch.float16).contiguous(),
        use_hadamard=bool(meta["use_hadamard"]),
        hadamard_seed=int(meta["hadamard_seed"]),
        shift_val=float(meta["shift_val"]),
        tower_rank=int(meta["tower_rank"]),
        u_tower_bf16=u_t,
        v_tower_bf16=v_t,
        col_scales_fp16=c_s,
        so8_rot_q=so8_q,
        cubic_gamma=float(meta.get("cubic_gamma", 0.0)),
        shell_radii=shell_radii,
    )


def _pack_tans_stream_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    st: PackedTANSStream,
) -> dict[str, Any]:
    """Serialize compact 32-way `PackedTANSStream` (omits 4 KB decode table, rebuilt on load from 512 B freqs!)."""
    tensors[f"{prefix}.freqs_u16"] = st.freqs_u16.detach().to("cpu").contiguous()
    tensors[f"{prefix}.bitstream_i32"] = st.bitstream_i32.detach().to("cpu", dtype=torch.int32).contiguous()
    tensors[f"{prefix}.init_states_i32"] = st.init_states_i32.detach().to("cpu", dtype=torch.int32).contiguous()
    tensors[f"{prefix}.lane_bit_offs_i64"] = st.lane_bit_offs_i64.detach().to("cpu", dtype=torch.int64).contiguous()
    tensors[f"{prefix}.lane_sym_counts_i32"] = st.lane_sym_counts_i32.detach().to("cpu", dtype=torch.int32).contiguous()
    tensors[f"{prefix}.chunk_out_offs_i64"] = st.chunk_out_offs_i64.detach().to("cpu", dtype=torch.int64).contiguous()
    return {
        "orig_shape": [int(d) for d in st.orig_shape],
        "num_symbols": int(st.num_symbols),
        "table_log": int(st.table_log),
        "num_lanes": int(st.num_lanes),
        "num_chunks": int(st.num_chunks),
        "max_steps_per_chunk": int(st.max_steps_per_chunk),
        "payload_bits": int(st.payload_bits),
        "shannon_entropy_bits_per_sym": float(st.shannon_entropy_bits_per_sym),
    }


def _unpack_tans_stream_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedTANSStream:
    """Bit-identically reconstruct `PackedTANSStream` + 4 KB SMEM decode table from `.safetensors`."""
    freqs = tensors[f"{prefix}.freqs_u16"].contiguous()
    t_log = int(meta["table_log"])
    dec_i32 = rebuild_decode_table_from_freqs(freqs, table_log=t_log)
    return PackedTANSStream(
        orig_shape=tuple(int(d) for d in meta["orig_shape"]),
        num_symbols=int(meta["num_symbols"]),
        table_log=t_log,
        num_lanes=int(meta["num_lanes"]),
        num_chunks=int(meta["num_chunks"]),
        max_steps_per_chunk=int(meta["max_steps_per_chunk"]),
        freqs_u16=freqs,
        decode_table_i32=dec_i32,
        bitstream_i32=tensors[f"{prefix}.bitstream_i32"].to(torch.int32).contiguous(),
        init_states_i32=tensors[f"{prefix}.init_states_i32"].to(torch.int32).contiguous(),
        lane_bit_offs_i64=tensors[f"{prefix}.lane_bit_offs_i64"].to(torch.int64).contiguous(),
        lane_sym_counts_i32=tensors[f"{prefix}.lane_sym_counts_i32"].to(torch.int32).contiguous(),
        chunk_out_offs_i64=tensors[f"{prefix}.chunk_out_offs_i64"].to(torch.int64).contiguous(),
        payload_bits=int(meta["payload_bits"]),
        shannon_entropy_bits_per_sym=float(meta["shannon_entropy_bits_per_sym"]),
    )


def _pack_tans_e8_weight_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: PackedTANSE8Weight,
) -> dict[str, Any]:
    tpl = pkg.e8_template
    tensors[f"{prefix}.row_scales"] = tpl.row_scales.detach().to("cpu", dtype=torch.float16).contiguous()
    has_tower = tpl.u_tower_bf16 is not None and tpl.v_tower_bf16 is not None
    if has_tower:
        tensors[f"{prefix}.u_tower"] = tpl.u_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
        tensors[f"{prefix}.v_tower"] = tpl.v_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
    has_col = tpl.col_scales_fp16 is not None
    if has_col:
        tensors[f"{prefix}.col_scales"] = tpl.col_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()  # type: ignore[union-attr]
    has_so8 = tpl.so8_rot_q is not None
    if has_so8:
        tensors[f"{prefix}.so8_rot_q"] = tpl.so8_rot_q.detach().to("cpu", dtype=torch.float32).contiguous()  # type: ignore[union-attr]
    st_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.tans", pkg.tans_stream)
    dual_meta = (
        _pack_tans_e8_weight_into_dict(tensors, f"{prefix}.dual", pkg.dual_tans)
        if pkg.dual_tans is not None
        else None
    )
    return {
        "mode": str(tpl.mode),
        "orig_shape": [int(tpl.orig_shape[0]), int(tpl.orig_shape[1])],
        "padded_in_features": int(tpl.padded_in_features),
        "fwht_block_size": int(tpl.fwht_block_size),
        "packed_trit_count": int(tpl.packed_trit_count),
        "use_hadamard": bool(tpl.use_hadamard),
        "hadamard_seed": int(tpl.hadamard_seed),
        "shift_val": float(tpl.shift_val),
        "tower_rank": int(tpl.tower_rank),
        "has_tower": has_tower,
        "has_col_scales": has_col,
        "has_so8": has_so8,
        "cubic_gamma": float(getattr(tpl, "cubic_gamma", 0.0)),
        "shell_radii": [float(r) for r in tpl.shell_radii] if tpl.shell_radii is not None else None,
        "tans": st_meta,
        "dual": dual_meta,
    }


def _unpack_tans_e8_weight_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedTANSE8Weight:
    m, n = int(meta["orig_shape"][0]), int(meta["orig_shape"][1])
    sr_raw = meta.get("shell_radii")
    shell_radii = (float(sr_raw[0]), float(sr_raw[1]), float(sr_raw[2])) if sr_raw is not None else None
    tpl = PackedE8Weight(
        mode=str(meta["mode"]),
        orig_shape=(m, n),
        padded_in_features=int(meta["padded_in_features"]),
        fwht_block_size=int(meta["fwht_block_size"]),
        packed_codes=torch.empty((0,), dtype=torch.uint8),
        packed_trit_count=int(meta["packed_trit_count"]),
        row_scales=tensors[f"{prefix}.row_scales"].to(torch.float16).contiguous(),
        use_hadamard=bool(meta["use_hadamard"]),
        hadamard_seed=int(meta["hadamard_seed"]),
        shift_val=float(meta["shift_val"]),
        tower_rank=int(meta["tower_rank"]),
        u_tower_bf16=tensors[f"{prefix}.u_tower"].to(torch.bfloat16) if meta.get("has_tower") else None,
        v_tower_bf16=tensors[f"{prefix}.v_tower"].to(torch.bfloat16) if meta.get("has_tower") else None,
        col_scales_fp16=tensors[f"{prefix}.col_scales"].to(torch.float16) if meta.get("has_col_scales") else None,
        so8_rot_q=tensors[f"{prefix}.so8_rot_q"].to(torch.float32) if meta.get("has_so8") else None,
        cubic_gamma=float(meta.get("cubic_gamma", 0.0)),
        shell_radii=shell_radii,
    )
    st = _unpack_tans_stream_from_dict(tensors, f"{prefix}.tans", meta["tans"])
    dual = _unpack_tans_e8_weight_from_dict(tensors, f"{prefix}.dual", meta["dual"]) if meta.get("dual") is not None else None
    return PackedTANSE8Weight(e8_template=tpl, tans_stream=st, dual_tans=dual)


def _pack_cold_tans_e8_group_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    grp: PackedColdTANSE8MoEGroup,
) -> dict[str, Any]:
    mean_meta = _pack_nvfp4_into_dict(tensors, f"{prefix}.mean", grp.w_mean_nvfp4)
    tensors[f"{prefix}.u_shared"] = grp.u_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    tensors[f"{prefix}.v_shared"] = grp.v_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    ordered_ids = sorted(grp.experts.keys())
    tensors[f"{prefix}.cold_cores"] = torch.stack(
        [grp.experts[eid].core_bf16.detach().to("cpu", dtype=torch.bfloat16) for eid in ordered_ids]
    ).contiguous()
    exp_metas: dict[str, Any] = {}
    for eid in ordered_ids:
        exp_metas[str(eid)] = _pack_tans_e8_weight_into_dict(
            tensors, f"{prefix}.e.{eid}", grp.experts[eid].residual_tans_e8
        )
    return {
        "kind": "cold_shared_basis_e8_tans_ldlq",
        "e8_mode": str(grp.e8_mode),
        "shape": [int(grp.shape[0]), int(grp.shape[1])],
        "shared_rank": int(grp.shared_rank),
        "core_mode": str(grp.core_mode),
        "w_mean_pad_cols": int(grp.w_mean_pad_cols),
        "expert_ids": ordered_ids,
        "mean": mean_meta,
        "experts": exp_metas,
        "shared_overhead_bytes": int(grp.shared_overhead_bytes),
        "total_packed_bytes": int(grp.total_packed_bytes),
        "bf16_bytes": int(grp.bf16_bytes),
        "effective_bits_per_weight": float(grp.effective_bits_per_weight),
        "compression_vs_bf16_x": float(grp.compression_vs_bf16_x),
        "mean_weight_cosine": float(grp.mean_weight_cosine),
        "min_weight_cosine": float(grp.min_weight_cosine),
        "mean_activation_output_cosine": float(grp.mean_activation_output_cosine),
        "per_expert_cosines": {
            str(eid): [float(grp.experts[eid].weight_cosine), float(grp.experts[eid].activation_output_cosine)]
            for eid in ordered_ids
        },
    }


def _unpack_cold_tans_e8_group_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedColdTANSE8MoEGroup:
    m, n = int(meta["shape"][0]), int(meta["shape"][1])
    w_mean_pkg = _unpack_nvfp4_from_dict(tensors, f"{prefix}.mean", meta["mean"])
    u_bf16 = tensors[f"{prefix}.u_shared"].to(torch.bfloat16)
    v_bf16 = tensors[f"{prefix}.v_shared"].to(torch.bfloat16)
    cores = tensors[f"{prefix}.cold_cores"].to(torch.bfloat16)
    ordered_ids = [int(e) for e in meta["expert_ids"]]
    cos_map = meta.get("per_expert_cosines", {})
    experts: dict[int, PackedColdTANSE8Expert] = {}
    for pos, eid in enumerate(ordered_ids):
        tw = _unpack_tans_e8_weight_from_dict(tensors, f"{prefix}.e.{eid}", meta["experts"][str(eid)])
        cp = cos_map.get(str(eid), [float(meta["mean_weight_cosine"]), float(meta["mean_activation_output_cosine"])])
        experts[eid] = PackedColdTANSE8Expert(
            expert_id=eid,
            core_bf16=cores[pos],
            residual_tans_e8=tw,
            weight_cosine=float(cp[0]),
            activation_output_cosine=float(cp[1]),
        )
    return PackedColdTANSE8MoEGroup(
        shape=(m, n),
        shared_rank=int(meta["shared_rank"]),
        core_mode=str(meta["core_mode"]),
        e8_mode=str(meta["e8_mode"]),
        w_mean_nvfp4=w_mean_pkg,
        w_mean_pad_cols=int(meta["w_mean_pad_cols"]),
        u_shared_bf16=u_bf16,
        v_shared_bf16=v_bf16,
        experts=experts,
        shared_overhead_bytes=int(meta["shared_overhead_bytes"]),
        total_packed_bytes=int(meta["total_packed_bytes"]),
        bf16_bytes=int(meta["bf16_bytes"]),
        effective_bits_per_weight=float(meta["effective_bits_per_weight"]),
        compression_vs_bf16_x=float(meta["compression_vs_bf16_x"]),
        mean_weight_cosine=float(meta["mean_weight_cosine"]),
        min_weight_cosine=float(meta["min_weight_cosine"]),
        mean_activation_output_cosine=float(meta["mean_activation_output_cosine"]),
    )


def _pack_leech24_weight_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: PackedLeech24TANSWeight,
) -> dict[str, Any]:
    hdr_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.hdr", pkg.header_tans)
    has_raw_tans = pkg.raw_tans is not None
    raw_tans_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.raw_t", pkg.raw_tans) if pkg.raw_tans is not None else None
    has_raw_u8 = (not has_raw_tans) and int(pkg.active_raw_u8.numel()) > 0
    if has_raw_u8:
        tensors[f"{prefix}.raw_u8"] = pkg.active_raw_u8.detach().to("cpu", dtype=torch.uint8).contiguous()
    has_hi_gid = int(pkg.hi_gid_packed_u8.numel()) > 0
    if has_hi_gid:
        tensors[f"{prefix}.hi_gid"] = pkg.hi_gid_packed_u8.detach().to("cpu", dtype=torch.uint8).contiguous()
    hi_zz_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.hi_zz", pkg.hi_zz_tans) if pkg.hi_zz_tans is not None else None
    tensors[f"{prefix}.row_scales"] = pkg.row_scales.detach().to("cpu", dtype=torch.float16).contiguous()
    has_so24 = pkg.so24_rot_fp16 is not None
    if has_so24:
        tensors[f"{prefix}.so24"] = pkg.so24_rot_fp16.detach().to("cpu", dtype=torch.float16).contiguous()  # type: ignore[union-attr]
    has_col = pkg.col_scales_fp16 is not None
    if has_col:
        tensors[f"{prefix}.col_scales"] = pkg.col_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()  # type: ignore[union-attr]
    has_tower = pkg.u_tower_bf16 is not None and pkg.v_tower_bf16 is not None
    if has_tower:
        tensors[f"{prefix}.u_tower"] = pkg.u_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
        tensors[f"{prefix}.v_tower"] = pkg.v_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
    return {
        "mode": str(pkg.mode),
        "orig_shape": [int(pkg.orig_shape[0]), int(pkg.orig_shape[1])],
        "padded_in_features": int(pkg.padded_in_features),
        "fwht_block_size": int(pkg.fwht_block_size),
        "hdr": hdr_meta,
        "raw_tans": raw_tans_meta,
        "has_raw_u8": has_raw_u8,
        "has_hi_gid": has_hi_gid,
        "hi_zz": hi_zz_meta,
        "shell_radii": [float(r) for r in pkg.shell_radii],
        "use_hadamard": bool(pkg.use_hadamard),
        "hadamard_seed": int(pkg.hadamard_seed),
        "has_so24": has_so24,
        "has_col_scales": has_col,
        "tower_rank": int(pkg.tower_rank),
        "has_tower": has_tower,
        "alpha": float(pkg.alpha),
        "rd_lambda": float(pkg.rd_lambda),
        "active_block_fraction": float(pkg.active_block_fraction),
        "higher_shell_fraction": float(pkg.higher_shell_fraction),
    }


def _unpack_leech24_weight_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedLeech24TANSWeight:
    hdr = _unpack_tans_stream_from_dict(tensors, f"{prefix}.hdr", meta["hdr"])
    raw_t = _unpack_tans_stream_from_dict(tensors, f"{prefix}.raw_t", meta["raw_tans"]) if meta.get("raw_tans") is not None else None
    raw_u8 = tensors[f"{prefix}.raw_u8"].to(torch.uint8).contiguous() if meta.get("has_raw_u8") else torch.empty((0,), dtype=torch.uint8)
    hi_gid = tensors[f"{prefix}.hi_gid"].to(torch.uint8).contiguous() if meta.get("has_hi_gid") else torch.empty((0,), dtype=torch.uint8)
    hi_zz = _unpack_tans_stream_from_dict(tensors, f"{prefix}.hi_zz", meta["hi_zz"]) if meta.get("hi_zz") is not None else None
    return PackedLeech24TANSWeight(
        mode=str(meta["mode"]),
        orig_shape=(int(meta["orig_shape"][0]), int(meta["orig_shape"][1])),
        padded_in_features=int(meta["padded_in_features"]),
        fwht_block_size=int(meta["fwht_block_size"]),
        header_tans=hdr,
        active_raw_u8=raw_u8,
        raw_tans=raw_t,
        hi_gid_packed_u8=hi_gid,
        hi_zz_tans=hi_zz,
        row_scales=tensors[f"{prefix}.row_scales"].to(torch.float16).contiguous(),
        shell_radii=tuple(float(r) for r in meta["shell_radii"]),
        use_hadamard=bool(meta["use_hadamard"]),
        hadamard_seed=int(meta["hadamard_seed"]),
        so24_rot_fp16=tensors[f"{prefix}.so24"].to(torch.float16).contiguous() if meta.get("has_so24") else None,
        col_scales_fp16=tensors[f"{prefix}.col_scales"].to(torch.float16).contiguous() if meta.get("has_col_scales") else None,
        tower_rank=int(meta.get("tower_rank", 0)),
        u_tower_bf16=tensors[f"{prefix}.u_tower"].to(torch.bfloat16) if meta.get("has_tower") else None,
        v_tower_bf16=tensors[f"{prefix}.v_tower"].to(torch.bfloat16) if meta.get("has_tower") else None,
        alpha=float(meta.get("alpha", 0.65)),
        rd_lambda=float(meta.get("rd_lambda", 0.0)),
        active_block_fraction=float(meta.get("active_block_fraction", 0.0)),
        higher_shell_fraction=float(meta.get("higher_shell_fraction", 0.0)),
    )


def _pack_cold_leech24_group_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    grp: PackedColdLeech24MoEGroup,
) -> dict[str, Any]:
    mean_meta = _pack_nvfp4_into_dict(tensors, f"{prefix}.mean", grp.w_mean_nvfp4)
    tensors[f"{prefix}.u_shared"] = grp.u_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    tensors[f"{prefix}.v_shared"] = grp.v_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    ordered_ids = sorted(grp.experts.keys())
    tensors[f"{prefix}.cold_cores"] = torch.stack(
        [grp.experts[eid].core_bf16.detach().to("cpu", dtype=torch.bfloat16) for eid in ordered_ids]
    ).contiguous()
    exp_metas: dict[str, Any] = {}
    for eid in ordered_ids:
        exp_metas[str(eid)] = _pack_leech24_weight_into_dict(
            tensors, f"{prefix}.e.{eid}", grp.experts[eid].residual_leech24
        )
    return {
        "kind": "cold_shared_basis_leech24_tans",
        "shape": [int(grp.shape[0]), int(grp.shape[1])],
        "shared_rank": int(grp.shared_rank),
        "core_mode": str(grp.core_mode),
        "w_mean_pad_cols": int(grp.w_mean_pad_cols),
        "expert_ids": ordered_ids,
        "mean": mean_meta,
        "experts": exp_metas,
        "shared_overhead_bytes": int(grp.shared_overhead_bytes),
        "total_packed_bytes": int(grp.total_packed_bytes),
        "bf16_bytes": int(grp.bf16_bytes),
        "effective_bits_per_weight": float(grp.effective_bits_per_weight),
        "compression_vs_bf16_x": float(grp.compression_vs_bf16_x),
        "mean_weight_cosine": float(grp.mean_weight_cosine),
        "min_weight_cosine": float(grp.min_weight_cosine),
        "mean_activation_output_cosine": float(grp.mean_activation_output_cosine),
        "per_expert_cosines": {
            str(eid): [float(grp.experts[eid].weight_cosine), float(grp.experts[eid].activation_output_cosine)]
            for eid in ordered_ids
        },
    }


def _unpack_cold_leech24_group_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedColdLeech24MoEGroup:
    m, n = int(meta["shape"][0]), int(meta["shape"][1])
    w_mean_pkg = _unpack_nvfp4_from_dict(tensors, f"{prefix}.mean", meta["mean"])
    u_bf16 = tensors[f"{prefix}.u_shared"].to(torch.bfloat16)
    v_bf16 = tensors[f"{prefix}.v_shared"].to(torch.bfloat16)
    cores = tensors[f"{prefix}.cold_cores"].to(torch.bfloat16)
    ordered_ids = [int(e) for e in meta["expert_ids"]]
    cos_map = meta.get("per_expert_cosines", {})
    experts: dict[int, PackedColdLeech24Expert] = {}
    for pos, eid in enumerate(ordered_ids):
        lw = _unpack_leech24_weight_from_dict(tensors, f"{prefix}.e.{eid}", meta["experts"][str(eid)])
        cp = cos_map.get(str(eid), [float(meta["mean_weight_cosine"]), float(meta["mean_activation_output_cosine"])])
        experts[eid] = PackedColdLeech24Expert(
            expert_id=eid,
            core_bf16=cores[pos],
            residual_leech24=lw,
            weight_cosine=float(cp[0]),
            activation_output_cosine=float(cp[1]),
        )
    return PackedColdLeech24MoEGroup(
        shape=(m, n),
        shared_rank=int(meta["shared_rank"]),
        core_mode=str(meta["core_mode"]),
        w_mean_nvfp4=w_mean_pkg,
        w_mean_pad_cols=int(meta["w_mean_pad_cols"]),
        u_shared_bf16=u_bf16,
        v_shared_bf16=v_bf16,
        experts=experts,
        shared_overhead_bytes=int(meta["shared_overhead_bytes"]),
        total_packed_bytes=int(meta["total_packed_bytes"]),
        bf16_bytes=int(meta["bf16_bytes"]),
        effective_bits_per_weight=float(meta["effective_bits_per_weight"]),
        compression_vs_bf16_x=float(meta["compression_vs_bf16_x"]),
        mean_weight_cosine=float(meta["mean_weight_cosine"]),
        min_weight_cosine=float(meta["min_weight_cosine"]),
        mean_activation_output_cosine=float(meta["mean_activation_output_cosine"]),
    )


def _pack_cross_expert_motif_group_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    grp: PackedCrossExpertMotifGroup,
) -> dict[str, Any]:
    ml = grp.motif_layer
    mean_nvfp4_meta = (
        _pack_nvfp4_into_dict(tensors, f"{prefix}.mean_nvfp4", grp.w_mean_nvfp4)
        if grp.w_mean_nvfp4 is not None
        else None
    )
    mean_pkg_meta = (
        _pack_e8_weight_into_dict(tensors, f"{prefix}.mean_e8", ml.shared_mean_pkg)
        if ml.shared_mean_pkg is not None
        else None
    )
    has_mean_bf16 = ml.shared_mean_bf16 is not None
    if has_mean_bf16:
        tensors[f"{prefix}.mean_bf16"] = ml.shared_mean_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
    has_subspace = (
        ml.u_shared_bf16 is not None and ml.v_shared_bf16 is not None and ml.expert_cores_fp16 is not None
    )
    if has_subspace:
        tensors[f"{prefix}.u_shared"] = ml.u_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
        tensors[f"{prefix}.v_shared"] = ml.v_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()  # type: ignore[union-attr]
        tensors[f"{prefix}.cores_fp16"] = ml.expert_cores_fp16.detach().to("cpu", dtype=torch.float16).contiguous()  # type: ignore[union-attr]
    tensors[f"{prefix}.motif_dict"] = ml.motif_dict_fp16.detach().to("cpu", dtype=torch.float16).contiguous()
    tensors[f"{prefix}.scales_fp16"] = ml.scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()
    tans_lo_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.tans_lo", ml.tans_lo)
    tans_hi_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.tans_hi", ml.tans_hi) if ml.tans_hi is not None else None
    return {
        "kind": "cold_cross_expert_motif",
        "expert_ids": [int(e) for e in grp.expert_ids],
        "num_experts": int(ml.num_experts),
        "out_features": int(ml.out_features),
        "in_features": int(ml.in_features),
        "padded_in_features": int(ml.padded_in_features),
        "motif_dim": int(ml.motif_dim),
        "dict_size": int(ml.dict_size),
        "group_rows": int(ml.group_rows),
        "use_hadamard": bool(ml.use_hadamard),
        "fwht_block_size": int(ml.fwht_block_size),
        "hadamard_seed": int(ml.hadamard_seed),
        "shared_mean_mode": str(ml.shared_mean_mode),
        "w_mean_nvfp4": mean_nvfp4_meta,
        "w_mean_pad_cols": int(grp.w_mean_pad_cols),
        "shared_mean_pkg": mean_pkg_meta,
        "has_mean_bf16": has_mean_bf16,
        "shared_subspace_rank": int(ml.shared_subspace_rank),
        "has_subspace": has_subspace,
        "tans_lo": tans_lo_meta,
        "tans_hi": tans_hi_meta,
        "deadzone_skip_fraction": float(ml.deadzone_skip_fraction),
        "shannon_entropy_bits_per_motif": float(ml.shannon_entropy_bits_per_motif),
        "total_packed_bytes": int(grp.total_packed_bytes),
        "bf16_bytes": int(grp.bf16_bytes),
        "effective_bits_per_weight": float(grp.effective_bits_per_weight),
        "compression_vs_bf16_x": float(grp.compression_vs_bf16_x),
        "mean_weight_cosine": float(grp.mean_weight_cosine),
        "min_weight_cosine": float(grp.min_weight_cosine),
        "mean_activation_output_cosine": float(grp.mean_activation_output_cosine),
    }


def _unpack_cross_expert_motif_group_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedCrossExpertMotifGroup:
    mean_nvfp4 = (
        _unpack_nvfp4_from_dict(tensors, f"{prefix}.mean_nvfp4", meta["w_mean_nvfp4"])
        if meta.get("w_mean_nvfp4") is not None
        else None
    )
    mean_pkg = (
        _unpack_e8_weight_from_dict(tensors, f"{prefix}.mean_e8", meta["shared_mean_pkg"])
        if meta.get("shared_mean_pkg") is not None
        else None
    )
    mean_bf16 = tensors[f"{prefix}.mean_bf16"].to(torch.bfloat16) if meta.get("has_mean_bf16") else None
    has_sub = bool(meta.get("has_subspace", False))
    ml = PackedCrossExpertMotifLayer(
        num_experts=int(meta["num_experts"]),
        out_features=int(meta["out_features"]),
        in_features=int(meta["in_features"]),
        padded_in_features=int(meta["padded_in_features"]),
        motif_dim=int(meta["motif_dim"]),
        dict_size=int(meta["dict_size"]),
        group_rows=int(meta["group_rows"]),
        use_hadamard=bool(meta["use_hadamard"]),
        fwht_block_size=int(meta["fwht_block_size"]),
        hadamard_seed=int(meta["hadamard_seed"]),
        shared_mean_mode=str(meta["shared_mean_mode"]),
        shared_mean_pkg=mean_pkg,
        shared_mean_bf16=mean_bf16,
        shared_subspace_rank=int(meta["shared_subspace_rank"]),
        u_shared_bf16=tensors[f"{prefix}.u_shared"].to(torch.bfloat16) if has_sub else None,
        v_shared_bf16=tensors[f"{prefix}.v_shared"].to(torch.bfloat16) if has_sub else None,
        expert_cores_fp16=tensors[f"{prefix}.cores_fp16"].to(torch.float16) if has_sub else None,
        motif_dict_fp16=tensors[f"{prefix}.motif_dict"].to(torch.float16).contiguous(),
        scales_fp16=tensors[f"{prefix}.scales_fp16"].to(torch.float16).contiguous(),
        tans_lo=_unpack_tans_stream_from_dict(tensors, f"{prefix}.tans_lo", meta["tans_lo"]),
        tans_hi=_unpack_tans_stream_from_dict(tensors, f"{prefix}.tans_hi", meta["tans_hi"]) if meta.get("tans_hi") is not None else None,
        deadzone_skip_fraction=float(meta["deadzone_skip_fraction"]),
        shannon_entropy_bits_per_motif=float(meta["shannon_entropy_bits_per_motif"]),
    )
    return PackedCrossExpertMotifGroup(
        expert_ids=[int(e) for e in meta["expert_ids"]],
        motif_layer=ml,
        total_packed_bytes=int(meta["total_packed_bytes"]),
        bf16_bytes=int(meta["bf16_bytes"]),
        effective_bits_per_weight=float(meta["effective_bits_per_weight"]),
        compression_vs_bf16_x=float(meta["compression_vs_bf16_x"]),
        mean_weight_cosine=float(meta["mean_weight_cosine"]),
        min_weight_cosine=float(meta["min_weight_cosine"]),
        mean_activation_output_cosine=float(meta["mean_activation_output_cosine"]),
        w_mean_nvfp4=mean_nvfp4,
        w_mean_pad_cols=int(meta.get("w_mean_pad_cols", 0)),
    )


def _pack_cold_e8_group_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    grp: PackedColdE8MoEGroup,
) -> dict[str, Any]:
    mean_meta = _pack_nvfp4_into_dict(tensors, f"{prefix}.mean", grp.w_mean_nvfp4)
    tensors[f"{prefix}.u_shared"] = grp.u_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    tensors[f"{prefix}.v_shared"] = grp.v_shared_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()

    ordered_ids = sorted(grp.experts.keys())
    first_e8 = grp.experts[ordered_ids[0]].residual_e8
    cores = torch.stack([grp.experts[eid].core_bf16.detach().to("cpu", dtype=torch.bfloat16) for eid in ordered_ids])
    codes = torch.stack([grp.experts[eid].residual_e8.packed_codes.detach().to("cpu") for eid in ordered_ids])
    row_scales = torch.stack([
        grp.experts[eid].residual_e8.row_scales.detach().to("cpu", dtype=torch.float16)
        for eid in ordered_ids
    ])
    tensors[f"{prefix}.cold_cores"] = cores.contiguous()
    tensors[f"{prefix}.cold_e8_codes"] = codes.contiguous()
    tensors[f"{prefix}.cold_e8_row_scales"] = row_scales.contiguous()

    return {
        "kind": "cold_shared_basis_e8",
        "e8_mode": str(grp.e8_mode),
        "shape": [int(grp.shape[0]), int(grp.shape[1])],
        "padded_in_features": int(first_e8.padded_in_features),
        "fwht_block_size": int(first_e8.fwht_block_size),
        "packed_trit_count": int(first_e8.packed_trit_count),
        "use_hadamard": bool(first_e8.use_hadamard),
        "shift_val": float(first_e8.shift_val),
        "hadamard_seeds": [int(grp.experts[eid].residual_e8.hadamard_seed) for eid in ordered_ids],
        "shared_rank": int(grp.shared_rank),
        "core_mode": str(grp.core_mode),
        "w_mean_pad_cols": int(grp.w_mean_pad_cols),
        "expert_ids": ordered_ids,
        "mean": mean_meta,
        "shared_overhead_bytes": int(grp.shared_overhead_bytes),
        "total_packed_bytes": int(grp.total_packed_bytes),
        "bf16_bytes": int(grp.bf16_bytes),
        "effective_bits_per_weight": float(grp.effective_bits_per_weight),
        "compression_vs_bf16_x": float(grp.compression_vs_bf16_x),
        "mean_weight_cosine": float(grp.mean_weight_cosine),
        "min_weight_cosine": float(grp.min_weight_cosine),
        "mean_activation_output_cosine": float(grp.mean_activation_output_cosine),
        "per_expert_cosines": {
            str(eid): [float(grp.experts[eid].weight_cosine), float(grp.experts[eid].activation_output_cosine)]
            for eid in ordered_ids
        },
    }


def _unpack_cold_e8_group_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedColdE8MoEGroup:
    m, n = int(meta["shape"][0]), int(meta["shape"][1])
    w_mean_pkg = _unpack_nvfp4_from_dict(tensors, f"{prefix}.mean", meta["mean"])
    u_bf16 = tensors[f"{prefix}.u_shared"].to(torch.bfloat16)
    v_bf16 = tensors[f"{prefix}.v_shared"].to(torch.bfloat16)
    cores = tensors[f"{prefix}.cold_cores"].to(torch.bfloat16)
    codes = tensors[f"{prefix}.cold_e8_codes"]
    row_scales = tensors[f"{prefix}.cold_e8_row_scales"].to(torch.float16)

    ordered_ids = [int(e) for e in meta["expert_ids"]]
    seeds = [int(s) for s in meta["hadamard_seeds"]]
    cos_map = meta.get("per_expert_cosines", {})
    experts: dict[int, PackedColdE8Expert] = {}
    for pos, eid in enumerate(ordered_ids):
        pe8 = PackedE8Weight(
            mode=str(meta["e8_mode"]),
            orig_shape=(m, n),
            padded_in_features=int(meta["padded_in_features"]),
            fwht_block_size=int(meta["fwht_block_size"]),
            packed_codes=codes[pos].contiguous(),
            packed_trit_count=int(meta["packed_trit_count"]),
            row_scales=row_scales[pos].contiguous(),
            use_hadamard=bool(meta["use_hadamard"]),
            hadamard_seed=seeds[pos],
            shift_val=float(meta["shift_val"]),
            tower_rank=0,
        )
        c_pair = cos_map.get(str(eid), [float(meta["mean_weight_cosine"]), float(meta["mean_activation_output_cosine"])])
        experts[eid] = PackedColdE8Expert(
            expert_id=eid,
            core_bf16=cores[pos],
            residual_e8=pe8,
            weight_cosine=float(c_pair[0]),
            activation_output_cosine=float(c_pair[1]),
        )

    return PackedColdE8MoEGroup(
        shape=(m, n),
        shared_rank=int(meta["shared_rank"]),
        core_mode=str(meta["core_mode"]),
        e8_mode=str(meta["e8_mode"]),
        w_mean_nvfp4=w_mean_pkg,
        w_mean_pad_cols=int(meta["w_mean_pad_cols"]),
        u_shared_bf16=u_bf16,
        v_shared_bf16=v_bf16,
        experts=experts,
        shared_overhead_bytes=int(meta["shared_overhead_bytes"]),
        total_packed_bytes=int(meta["total_packed_bytes"]),
        bf16_bytes=int(meta["bf16_bytes"]),
        effective_bits_per_weight=float(meta["effective_bits_per_weight"]),
        compression_vs_bf16_x=float(meta["compression_vs_bf16_x"]),
        mean_weight_cosine=float(meta["mean_weight_cosine"]),
        min_weight_cosine=float(meta["min_weight_cosine"]),
        mean_activation_output_cosine=float(meta["mean_activation_output_cosine"]),
    )


def _pack_cold_e8_bank_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    bank: dict[int, PackedE8Weight],
) -> dict[str, Any]:
    ordered_ids = sorted(bank.keys())
    first_e8 = bank[ordered_ids[0]]
    codes = torch.stack([bank[eid].packed_codes.detach().to("cpu") for eid in ordered_ids])
    row_scales = torch.stack([bank[eid].row_scales.detach().to("cpu", dtype=torch.float16) for eid in ordered_ids])
    tensors[f"{prefix}.e8_codes"] = codes.contiguous()
    tensors[f"{prefix}.e8_row_scales"] = row_scales.contiguous()
    has_col = first_e8.col_scales_fp16 is not None
    if has_col:
        col_scales = torch.stack([
            bank[eid].col_scales_fp16.detach().to("cpu", dtype=torch.float16)  # type: ignore[union-attr]
            for eid in ordered_ids
        ])
        tensors[f"{prefix}.e8_col_scales"] = col_scales.contiguous()
    return {
        "kind": "e8_lattice",
        "bank": True,
        "e8_mode": str(first_e8.mode),
        "orig_shape": [int(first_e8.orig_shape[0]), int(first_e8.orig_shape[1])],
        "padded_in_features": int(first_e8.padded_in_features),
        "fwht_block_size": int(first_e8.fwht_block_size),
        "packed_trit_count": int(first_e8.packed_trit_count),
        "use_hadamard": bool(first_e8.use_hadamard),
        "shift_val": float(first_e8.shift_val),
        "has_col_scales": has_col,
        "expert_ids": ordered_ids,
        "hadamard_seeds": [int(bank[eid].hadamard_seed) for eid in ordered_ids],
    }


def _unpack_cold_e8_bank_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> dict[int, PackedE8Weight]:
    m, n = int(meta["orig_shape"][0]), int(meta["orig_shape"][1])
    codes = tensors[f"{prefix}.e8_codes"]
    row_scales = tensors[f"{prefix}.e8_row_scales"].to(torch.float16)
    col_scales = tensors[f"{prefix}.e8_col_scales"].to(torch.float16) if meta.get("has_col_scales") else None
    ordered_ids = [int(e) for e in meta["expert_ids"]]
    seeds = [int(s) for s in meta["hadamard_seeds"]]
    out: dict[int, PackedE8Weight] = {}
    for pos, eid in enumerate(ordered_ids):
        out[eid] = PackedE8Weight(
            mode=str(meta["e8_mode"]),
            orig_shape=(m, n),
            padded_in_features=int(meta["padded_in_features"]),
            fwht_block_size=int(meta["fwht_block_size"]),
            packed_codes=codes[pos].contiguous(),
            packed_trit_count=int(meta["packed_trit_count"]),
            row_scales=row_scales[pos].contiguous(),
            use_hadamard=bool(meta["use_hadamard"]),
            hadamard_seed=seeds[pos],
            shift_val=float(meta["shift_val"]),
            tower_rank=0,
            col_scales_fp16=col_scales[pos].contiguous() if col_scales is not None else None,
        )
    return out


def serialize_compressed_layer(
    compressed: CompressedMoELayer,
    *,
    layer_prefix: str,
    router_key: str,
    passthrough_tensors: dict[str, torch.Tensor],
    layer_kind: str = "moe",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert a `CompressedMoELayer` (or `HybridE8CompressedMoELayer`) into flat `.safetensors` tensors + spec."""
    tensors: dict[str, torch.Tensor] = {}
    is_hybrid = isinstance(compressed, HybridE8CompressedMoELayer)
    spec: dict[str, Any] = {
        "schema": INDEX_FORMAT,
        "layer_kind": layer_kind,
        "layer_idx": int(compressed.layer_idx),
        "layer_prefix": layer_prefix,
        "router_key": router_key,
        "num_experts": int(compressed.num_experts),
        "hero_expert_ids": [int(i) for i in compressed.hero_expert_ids],
        "warm_expert_ids": [int(i) for i in compressed.warm_expert_ids] if is_hybrid else [],
        "cold_expert_ids": [int(i) for i in compressed.cold_expert_ids],
        "warm_codec": compressed.warm_codec if is_hybrid else "nvfp4_lorc",
        "cold_codec": compressed.cold_codec if is_hybrid else "bitnet158",
        "stack_shared_basis": bool(compressed.stack_shared_basis) if is_hybrid else True,
        "backbone": {},
        "hero_up": {},
        "hero_down": {},
        "hero_gate": {},
        "warm_up": {},
        "warm_down": {},
        "warm_gate": {},
        "cold_up": None,
        "cold_down": None,
        "cold_gate": None,
        "passthrough_keys": sorted(passthrough_tensors.keys()),
        "layer_report": compressed.layer_report,
    }
    if router_key:
        tensors[router_key] = compressed.router_gate_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()

    for b_key, pkg in sorted(compressed.backbone_packed.items()):
        spec["backbone"][b_key] = _pack_hero_tower_into_dict(tensors, f"{b_key}.__helix_hero", pkg)

    for eid in sorted(compressed.hero_up.keys()):
        p = f"{layer_prefix}.__helix_moe.hero.{eid}"
        spec["hero_up"][str(eid)] = _pack_hero_tower_into_dict(tensors, f"{p}.up", compressed.hero_up[eid])
        spec["hero_down"][str(eid)] = _pack_hero_tower_into_dict(tensors, f"{p}.down", compressed.hero_down[eid])
        if eid in compressed.hero_gate:
            spec["hero_gate"][str(eid)] = _pack_hero_tower_into_dict(tensors, f"{p}.gate", compressed.hero_gate[eid])

    if is_hybrid:
        for eid in sorted(compressed.warm_up.keys()):
            p = f"{layer_prefix}.__helix_moe.warm.{eid}"
            for slot_name, mapping in (
                ("warm_up", compressed.warm_up),
                ("warm_down", compressed.warm_down),
                ("warm_gate", compressed.warm_gate),
            ):
                if eid not in mapping:
                    continue
                item = mapping[eid]
                suffix = slot_name.split("_", 1)[1]
                if isinstance(item, PackedE8Weight):
                    spec[slot_name][str(eid)] = _pack_e8_weight_into_dict(tensors, f"{p}.{suffix}", item)
                else:
                    spec[slot_name][str(eid)] = _pack_hero_tower_into_dict(tensors, f"{p}.{suffix}", item)

    # Cold tier: BitNet-1.58b shared-basis OR E8 shared-basis (`cold_shared_basis_e8`) OR unstacked `e8_lattice` bank
    if compressed.cold_up is not None:
        spec["cold_up"] = _pack_cold_group_into_dict(tensors, f"{layer_prefix}.__helix_moe.cold.up", compressed.cold_up)
    if compressed.cold_down is not None:
        spec["cold_down"] = _pack_cold_group_into_dict(tensors, f"{layer_prefix}.__helix_moe.cold.down", compressed.cold_down)
    if compressed.cold_gate is not None:
        spec["cold_gate"] = _pack_cold_group_into_dict(tensors, f"{layer_prefix}.__helix_moe.cold.gate", compressed.cold_gate)

    if is_hybrid:
        for slot_name, obj in (
            ("cold_up", compressed.cold_e8_up),
            ("cold_down", compressed.cold_e8_down),
            ("cold_gate", compressed.cold_e8_gate),
        ):
            if obj is None:
                continue
            suffix = slot_name.split("_", 1)[1]
            p = f"{layer_prefix}.__helix_moe.cold.{suffix}"
            if isinstance(obj, PackedColdE8MoEGroup):
                spec[slot_name] = _pack_cold_e8_group_into_dict(tensors, p, obj)
            elif isinstance(obj, PackedColdTANSE8MoEGroup):
                spec[slot_name] = _pack_cold_tans_e8_group_into_dict(tensors, p, obj)
            elif isinstance(obj, PackedColdLeech24MoEGroup):
                spec[slot_name] = _pack_cold_leech24_group_into_dict(tensors, p, obj)
            elif isinstance(obj, PackedCrossExpertMotifGroup):
                spec[slot_name] = _pack_cross_expert_motif_group_into_dict(tensors, p, obj)
            elif isinstance(obj, dict):
                spec[slot_name] = _pack_cold_e8_bank_into_dict(tensors, p, obj)
            else:
                raise TypeError(f"Unsupported cold tier object {type(obj).__name__} in {slot_name}")

    for pt_key, pt_val in sorted(passthrough_tensors.items()):
        tensors[pt_key] = pt_val.detach().to("cpu").contiguous()

    return tensors, spec


def load_compressed_layer_from_shard(shard_path: Path) -> tuple[CompressedMoELayer, dict[str, torch.Tensor], dict[str, Any]]:
    """Reload a compressed `.safetensors` layer shard back into an executable `CompressedMoELayer`."""
    with _PreadSafetensorsFile(Path(shard_path)) as pf:
        meta = pf.metadata()
        raw_spec = meta.get("helix_layer_spec")
        if not raw_spec:
            raise ValueError(f"Shard {shard_path} missing 'helix_layer_spec' metadata")
        spec = json.loads(raw_spec)
        tensors = {k: pf.get_tensor(k) for k in pf.keys()}

    layer_prefix = str(spec["layer_prefix"])
    router_key = str(spec.get("router_key") or "")
    router_bf16 = tensors[router_key].to(torch.bfloat16) if router_key and router_key in tensors else torch.empty((0, 0), dtype=torch.bfloat16)

    backbone_packed = {
        b_key: _unpack_hero_tower_from_dict(tensors, f"{b_key}.__helix_hero", b_meta)
        for b_key, b_meta in spec.get("backbone", {}).items()
    }
    hero_up: dict[int, PackedHessianSVDNVFP4] = {}
    hero_down: dict[int, PackedHessianSVDNVFP4] = {}
    hero_gate: dict[int, PackedHessianSVDNVFP4] = {}
    for eid_s, h_meta in spec.get("hero_up", {}).items():
        eid = int(eid_s)
        p = f"{layer_prefix}.__helix_moe.hero.{eid}"
        hero_up[eid] = _unpack_hero_tower_from_dict(tensors, f"{p}.up", h_meta)
        hero_down[eid] = _unpack_hero_tower_from_dict(tensors, f"{p}.down", spec["hero_down"][eid_s])
        if eid_s in spec.get("hero_gate", {}):
            hero_gate[eid] = _unpack_hero_tower_from_dict(tensors, f"{p}.gate", spec["hero_gate"][eid_s])

    warm_up: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = {}
    warm_down: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = {}
    warm_gate: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = {}
    for eid_s, w_meta in spec.get("warm_up", {}).items():
        eid = int(eid_s)
        p = f"{layer_prefix}.__helix_moe.warm.{eid}"
        for slot_name, target in (
            ("warm_up", warm_up),
            ("warm_down", warm_down),
            ("warm_gate", warm_gate),
        ):
            slot_map = spec.get(slot_name, {})
            if eid_s not in slot_map:
                continue
            item_meta = slot_map[eid_s]
            suffix = slot_name.split("_", 1)[1]
            if item_meta.get("kind") == "e8_lattice":
                target[eid] = _unpack_e8_weight_from_dict(tensors, f"{p}.{suffix}", item_meta)
            else:
                target[eid] = _unpack_hero_tower_from_dict(tensors, f"{p}.{suffix}", item_meta)

    def _unpack_cold_slot(slot_key: str) -> tuple[PackedColdMoEGroup | None, Any]:
        c_meta = spec.get(slot_key)
        if c_meta is None:
            return None, None
        suffix = slot_key.split("_", 1)[1]
        p = f"{layer_prefix}.__helix_moe.cold.{suffix}"
        kind = str(c_meta.get("kind", "cold_shared_basis_bitnet158"))
        if kind == "cold_shared_basis_bitnet158":
            return _unpack_cold_group_from_dict(tensors, p, c_meta), None
        if kind == "cold_shared_basis_e8":
            return None, _unpack_cold_e8_group_from_dict(tensors, p, c_meta)
        if kind == "cold_shared_basis_e8_tans_ldlq":
            return None, _unpack_cold_tans_e8_group_from_dict(tensors, p, c_meta)
        if kind == "cold_shared_basis_leech24_tans":
            return None, _unpack_cold_leech24_group_from_dict(tensors, p, c_meta)
        if kind == "cold_cross_expert_motif":
            return None, _unpack_cross_expert_motif_group_from_dict(tensors, p, c_meta)
        if kind == "e8_lattice":
            return None, _unpack_cold_e8_bank_from_dict(tensors, p, c_meta)
        raise ValueError(f"Unsupported cold slot kind {kind!r} in {shard_path}")

    cold_up, cold_e8_up = _unpack_cold_slot("cold_up")
    cold_down, cold_e8_down = _unpack_cold_slot("cold_down")
    cold_gate, cold_e8_gate = _unpack_cold_slot("cold_gate")
    passthrough = {k: tensors[k] for k in spec.get("passthrough_keys", []) if k in tensors}

    needs_hybrid = bool(warm_up or cold_e8_up is not None or spec.get("warm_expert_ids"))
    base_kwargs = {
        "layer_idx": int(spec["layer_idx"]),
        "num_experts": int(spec["num_experts"]),
        "hero_expert_ids": [int(i) for i in spec["hero_expert_ids"]],
        "cold_expert_ids": [int(i) for i in spec["cold_expert_ids"]],
        "router_gate_bf16": router_bf16,
        "backbone_packed": backbone_packed,
        "hero_up": hero_up,
        "hero_down": hero_down,
        "hero_gate": hero_gate,
        "cold_up": cold_up,
        "cold_down": cold_down,
        "cold_gate": cold_gate,
        "layer_report": dict(spec.get("layer_report", {})),
    }
    if needs_hybrid:
        layer: CompressedMoELayer = HybridE8CompressedMoELayer(
            warm_expert_ids=[int(i) for i in spec.get("warm_expert_ids", [])],
            warm_codec=str(spec.get("warm_codec", "nvfp4_lorc")),
            cold_codec=str(spec.get("cold_codec", "bitnet158")),
            stack_shared_basis=bool(spec.get("stack_shared_basis", True)),
            warm_up=warm_up,
            warm_down=warm_down,
            warm_gate=warm_gate,
            cold_e8_up=cold_e8_up,
            cold_e8_down=cold_e8_down,
            cold_e8_gate=cold_e8_gate,
            **base_kwargs,
        )
    else:
        layer = CompressedMoELayer(**base_kwargs)
    return layer, passthrough, spec


# =============================================================================
# 5. Layer Structure Discovery & O(1)-Expert Lazy Accessors
# =============================================================================

@dataclass
class _LayerLayout:
    layer_idx: int
    layer_prefix: str
    router_key: str | None
    expert_layout: str  # "none", "per_expert_2d", "fused_3d"
    num_experts: int
    has_gate_proj: bool
    per_expert_keys: dict[int, dict[str, str]]
    fused_keys: dict[str, str]
    backbone_keys: list[str]
    passthrough_keys: list[str]


def _discover_checkpoint_layers(
    store: StreamingCheckpointStore,
) -> tuple[list[_LayerLayout], list[str]]:
    """Partition all keys in `store.weight_map` into sorted per-layer layouts + global keys."""
    by_layer: dict[int, list[tuple[str, str, str]]] = {}  # idx -> [(full_key, prefix, rest)]
    global_keys: list[str] = []

    for key in sorted(store.weight_map.keys()):
        # Keep auxiliary Omni/MTP modules and giant PLE/N-gram lookup shards out of transformer layers!
        if _is_omni_aux_key(key) or _is_ple_embedding_key(key):
            global_keys.append(key)
            continue
        m = _LAYER_KEY_RE.match(key)
        if m:
            l_idx = int(m.group("idx"))
            prefix = f"{m.group('prefix')}.{l_idx}"
            by_layer.setdefault(l_idx, []).append((key, prefix, m.group("rest")))
        else:
            global_keys.append(key)

    layouts: list[_LayerLayout] = []
    for l_idx in sorted(by_layer.keys()):
        entries = by_layer[l_idx]
        layer_prefix = entries[0][1]
        router_key: str | None = None
        per_expert: dict[int, dict[str, str]] = {}
        fused_keys: dict[str, str] = {}
        remaining: list[str] = []

        for full_key, _, rest in entries:
            if _ROUTER_GATE_RE.match(rest) and router_key is None:
                router_key = full_key
                continue
            em = _PER_EXPERT_RE.match(rest)
            if em:
                eid = int(em.group("eid"))
                proj = em.group("proj")
                norm_proj = {"w3": "up_proj", "w2": "down_proj", "w1": "gate_proj"}.get(proj, proj)
                per_expert.setdefault(eid, {})[norm_proj] = full_key
                continue
            fm = _FUSED_EXPERT_RE.match(rest)
            if fm:
                fused_keys[fm.group("proj")] = full_key
                continue
            remaining.append(full_key)

        backbone_keys: list[str] = []
        passthrough_keys: list[str] = []
        for k in remaining:
            dtype_str, shape, _ = store.get_tensor_info(k)
            is_float = dtype_str in ("BF16", "F16", "F32", "F64")
            if is_float and len(shape) == 2 and min(int(shape[0]), int(shape[1])) >= 16:
                backbone_keys.append(k)
            else:
                passthrough_keys.append(k)

        if router_key is not None and per_expert:
            e_ids = sorted(per_expert.keys())
            first_e = per_expert[e_ids[0]]
            has_gate = ("gate_proj" in first_e) or ("gate_up_proj" in first_e)
            layouts.append(_LayerLayout(
                layer_idx=l_idx,
                layer_prefix=layer_prefix,
                router_key=router_key,
                expert_layout="per_expert_2d",
                num_experts=len(e_ids),
                has_gate_proj=has_gate,
                per_expert_keys=per_expert,
                fused_keys={},
                backbone_keys=backbone_keys,
                passthrough_keys=passthrough_keys,
            ))
        elif router_key is not None and fused_keys and "down_proj" in fused_keys and (
            "gate_up_proj" in fused_keys or "up_proj" in fused_keys
        ):
            _, r_shape, _ = store.get_tensor_info(router_key)
            n_exp = int(r_shape[0])
            has_gate = ("gate_up_proj" in fused_keys) or ("gate_proj" in fused_keys)
            layouts.append(_LayerLayout(
                layer_idx=l_idx,
                layer_prefix=layer_prefix,
                router_key=router_key,
                expert_layout="fused_3d",
                num_experts=n_exp,
                has_gate_proj=has_gate,
                per_expert_keys={},
                fused_keys=fused_keys,
                backbone_keys=backbone_keys,
                passthrough_keys=passthrough_keys,
            ))
        else:
            # Dense-prefix layer (or non-MoE transformer layer): router/stray keys go passthrough
            if router_key is not None:
                passthrough_keys.append(router_key)
            layouts.append(_LayerLayout(
                layer_idx=l_idx,
                layer_prefix=layer_prefix,
                router_key=None,
                expert_layout="none",
                num_experts=0,
                has_gate_proj=False,
                per_expert_keys={},
                fused_keys={},
                backbone_keys=backbone_keys,
                passthrough_keys=passthrough_keys,
            ))

    return layouts, global_keys


def _build_lazy_expert_reader(
    store: StreamingCheckpointStore,
    layout: _LayerLayout,
    d_model: int,
    *,
    device: torch.device | None = None,
    max_fused_cache_bytes: int | None = DEFAULT_FUSED_3D_CACHE_MAX_BYTES,
) -> Callable[[str, int], torch.Tensor]:
    """Return `get_proj(proj_name, eid) -> 2D tensor` with O(1) per-layer fused-3D single-read caching!

    For `fused_3d` expert banks whose total layer byte size fits within `max_fused_cache_bytes`
    (default `4.0 GiB`, covering e.g. Qwen4-35B's `1.6 GB` per layer while keeping giant 2.94T
    layers strictly below RAM caps), each fused 3D tensor (`gate_up_proj`, `down_proj`, etc.) is
    loaded from disk **AT MOST ONCE per layer** via `store.get_tensor(...)`, normalized once,
    placed on `device` once, and sliced in O(1) — cutting I/O from ~5 TB/layer to ~1.6 GB/layer!
    Call `reader.release_cache()` at layer exit to immediately free the layer-local cache.
    """
    move_to_dev = device is not None and device.type != "cpu"

    def _finish(w: torch.Tensor) -> torch.Tensor:
        return w.to(device=device) if move_to_dev else w

    if layout.expert_layout == "per_expert_2d":
        def _read_2d(proj: str, eid: int) -> torch.Tensor:
            ek = layout.per_expert_keys[int(eid)]
            if proj in ek:
                return _finish(store.get_tensor(ek[proj]))
            if proj in ("gate_proj", "up_proj") and "gate_up_proj" in ek:
                fused = store.get_tensor(ek["gate_up_proj"])
                half = int(fused.shape[0]) // 2
                part = fused[:half].contiguous() if proj == "gate_proj" else fused[half:].contiguous()
                return _finish(part)
            raise KeyError(f"Missing projection {proj!r} for expert {eid} in layer {layout.layer_idx}")

        _read_2d.release_cache = lambda: None  # type: ignore[attr-defined]
        _read_2d.cached_bytes = lambda: 0  # type: ignore[attr-defined]
        _read_2d.fused_cache_enabled = False  # type: ignore[attr-defined]
        _read_2d.fused_cache_keys = lambda: ()  # type: ignore[attr-defined]
        return _read_2d

    if layout.expert_layout == "fused_3d":
        unique_fused_keys = list(dict.fromkeys(layout.fused_keys.values()))
        total_fused_bytes = sum(int(store.get_tensor_info(fk)[2]) for fk in unique_fused_keys)
        use_fused_cache = (
            max_fused_cache_bytes is not None
            and int(max_fused_cache_bytes) > 0
            and total_fused_bytes <= int(max_fused_cache_bytes)
        )
        fused_cache: dict[str, torch.Tensor] = {}
        cached_bytes_ref = [0]

        def _load_fused_once(proj_role: str, tensor_key: str) -> torch.Tensor:
            cached = fused_cache.get(tensor_key)
            if cached is not None:
                return cached
            t = store.get_tensor(tensor_key)
            # Normalize 3D orientation ONCE for the whole expert bank:
            # up/gate/gate_up -> (E, H, D), down -> (E, D, H).
            if t.ndim == 3:
                if proj_role in ("up_proj", "gate_proj", "gate_up_proj"):
                    if int(t.shape[2]) != d_model and int(t.shape[1]) == d_model:
                        t = t.transpose(1, 2).contiguous()
                    elif not t.is_contiguous():
                        t = t.contiguous()
                elif proj_role == "down_proj":
                    if int(t.shape[1]) != d_model and int(t.shape[2]) == d_model:
                        t = t.transpose(1, 2).contiguous()
                    elif not t.is_contiguous():
                        t = t.contiguous()
            if move_to_dev:
                t = t.to(device=device)
            fused_cache[tensor_key] = t
            cached_bytes_ref[0] = sum(int(v.numel() * v.element_size()) for v in fused_cache.values())
            return t

        def _release_fused_cache() -> None:
            fused_cache.clear()
            cached_bytes_ref[0] = 0

        def _read_3d(proj: str, eid: int) -> torch.Tensor:
            if use_fused_cache:
                if proj in layout.fused_keys:
                    t3 = _load_fused_once(proj, layout.fused_keys[proj])
                    return t3[int(eid)]
                if proj in ("gate_proj", "up_proj") and "gate_up_proj" in layout.fused_keys:
                    t3 = _load_fused_once("gate_up_proj", layout.fused_keys["gate_up_proj"])
                    fused_e = t3[int(eid)]
                    half = int(fused_e.shape[0]) // 2
                    return fused_e[:half] if proj == "gate_proj" else fused_e[half:]
                raise KeyError(f"Missing fused projection {proj!r} for expert {eid} in layer {layout.layer_idx}")

            if proj in layout.fused_keys:
                w = store.get_leading_slice(layout.fused_keys[proj], int(eid))
                # Normalize orientation: up/gate must be (H, D), down must be (D, H)
                if proj in ("up_proj", "gate_proj") and int(w.shape[1]) != d_model and int(w.shape[0]) == d_model:
                    w = w.T.contiguous()
                elif proj == "down_proj" and int(w.shape[0]) != d_model and int(w.shape[1]) == d_model:
                    w = w.T.contiguous()
                return _finish(w)
            if proj in ("gate_proj", "up_proj") and "gate_up_proj" in layout.fused_keys:
                fused = store.get_leading_slice(layout.fused_keys["gate_up_proj"], int(eid))
                if int(fused.shape[1]) != d_model and int(fused.shape[0]) == d_model:
                    fused = fused.T.contiguous()
                half = int(fused.shape[0]) // 2
                part = fused[:half].contiguous() if proj == "gate_proj" else fused[half:].contiguous()
                return _finish(part)
            raise KeyError(f"Missing fused projection {proj!r} for expert {eid} in layer {layout.layer_idx}")

        _read_3d.release_cache = _release_fused_cache  # type: ignore[attr-defined]
        _read_3d.cached_bytes = lambda: int(cached_bytes_ref[0])  # type: ignore[attr-defined]
        _read_3d.fused_cache_enabled = bool(use_fused_cache)  # type: ignore[attr-defined]
        _read_3d.fused_cache_keys = lambda: tuple(fused_cache.keys())  # type: ignore[attr-defined]
        return _read_3d

    raise ValueError(f"Unsupported expert_layout: {layout.expert_layout!r}")


# =============================================================================
# 6. Streaming Layer Compressor, Resume State & Full Checkpoint Verifier
# =============================================================================

@dataclass
class PackedPLEE82BitTable:
    """High-IQ `E8 / (4 E8)` 2-bit Voronoi PLE / N-gram lookup table (`~2.125 b/w`, `cos >= 0.94`, `0 B` VRAM).

    Supports exact `O(1)` direct row slicing with ZERO tANS chunk decoding overhead, matching
    the locked `ple_e8_2bit` runtime schema (`.codes_u16`, `.row_scales`, `.mean_bf16`, `.signs_i8`).
    """

    num_rows: int
    dim: int
    padded_dim: int
    fwht_block_size: int
    use_hadamard: bool
    hadamard_seed: int
    shift_val: float
    codes_u16: torch.Tensor            # (num_rows, padded_dim // 8) uint16
    row_scales_fp16: torch.Tensor      # (num_rows,) float16
    mean_bf16: torch.Tensor            # (dim,) bfloat16
    signs_i8: torch.Tensor | None      # (padded_dim,) int8 +-1 when use_hadamard=True
    weight_cosine: float = 0.0

    @property
    def total_bytes(self) -> int:
        sign_b = int(self.signs_i8.numel() * self.signs_i8.element_size()) if self.signs_i8 is not None else 0
        return int(
            self.codes_u16.numel() * 2
            + self.row_scales_fp16.numel() * 2
            + self.mean_bf16.numel() * 2
            + sign_b
        )

    @property
    def effective_bits_per_weight(self) -> float:
        return round(8.0 * float(self.total_bytes) / float(max(1, self.num_rows * self.dim)), 4)

    @property
    def compression_vs_bf16_x(self) -> float:
        bf16_b = self.num_rows * self.dim * 2
        return round(float(bf16_b) / float(max(1, self.total_bytes)), 3)


def lookup_ple_rows_e8_2bit(
    pkg: PackedPLEE82BitTable,
    row_indices: torch.Tensor,
) -> torch.Tensor:
    """Exact O(1) direct row-slice decode from a `PackedPLEE82BitTable` (zero tANS chunk decode!)."""
    idx_1d = row_indices.detach().to("cpu", dtype=torch.long).reshape(-1)
    n_q = int(idx_1d.numel())
    dev = pkg.codes_u16.device
    if n_q == 0:
        return torch.empty((0, pkg.dim), dtype=torch.float32, device=dev)
    if int(idx_1d.min().item()) < 0 or int(idx_1d.max().item()) >= pkg.num_rows:
        raise IndexError(f"row_indices out of bounds for num_rows={pkg.num_rows}")

    idx_dev = idx_1d.to(device=dev)
    q_codes = pkg.codes_u16.index_select(0, idx_dev)
    q_scales = pkg.row_scales_fp16.index_select(0, idx_dev)
    b_per_row = pkg.padded_dim // 8
    # Handle either uint16 or int16 storage view identically
    q_u16 = q_codes.view(torch.uint16) if q_codes.dtype == torch.int16 else q_codes
    k_mod = _unpack_u16_to_u2_8(q_u16.reshape(-1)).view(n_q, b_per_row, 8)
    w_rot = _voronoi_decode_e8(
        k_mod,
        row_scales=q_scales,
        modulus=4,
        shift_val=float(pkg.shift_val),
    ).view(n_q, pkg.padded_dim)
    if pkg.use_hadamard:
        if pkg.signs_i8 is not None:
            signs = pkg.signs_i8.to(device=dev, dtype=torch.float32)
        else:
            signs = _fwht_sign_vector(pkg.padded_dim, seed=int(pkg.hadamard_seed), device=dev)
        w_pad = _blocked_fwht(w_rot, block_h=pkg.fwht_block_size, signs=signs, inverse=True)
    else:
        w_pad = w_rot
    return w_pad[:, : pkg.dim] + pkg.mean_bf16.to(device=dev, dtype=torch.float32).unsqueeze(0)


def dequantize_ple_rows_e8_2bit(
    pkg: PackedPLEE82BitTable,
    *,
    row_batch_size: int = 65536,
) -> torch.Tensor:
    """Full-table exact dequantization `(num_rows, dim)` float32 from `PackedPLEE82BitTable`."""
    dev = pkg.codes_u16.device
    n_rows = int(pkg.num_rows)
    if n_rows <= row_batch_size:
        return lookup_ple_rows_e8_2bit(pkg, torch.arange(n_rows, dtype=torch.long))
    out = torch.empty((n_rows, pkg.dim), dtype=torch.float32, device=dev)
    for r0 in range(0, n_rows, max(1024, int(row_batch_size))):
        r1 = min(n_rows, r0 + max(1024, int(row_batch_size)))
        out[r0:r1] = lookup_ple_rows_e8_2bit(pkg, torch.arange(r0, r1, dtype=torch.long))
    return out


def _compress_ple_ngram_shard_e8_2bit(
    weight: torch.Tensor,
    *,
    row_batch_size: int = 65536,
    use_hadamard: bool = True,
    device: torch.device | str | None = None,
    seed: int = 2026,
) -> PackedPLEE82BitTable:
    """0-SVD row-batched `E8 / (4 E8)` 2-bit Voronoi PLE / N-gram shard compressor (`cos >= 0.94`, `0 B` VRAM).

    Compresses giant `[1,250,028, 128]` PLE N-gram lookup shards (`305 MiB` BF16 each) down to
    `~40.5 MiB` (`2.125 b/w`, `7.53x` smaller -> `~5.07 GiB` CPU RAM total, `0 B` VRAM) with
    `cos ~ 0.948+` and O(1) direct row indexing (zero tANS chunk decode overhead!).
    """
    if weight.ndim != 2:
        raise ValueError(f"_compress_ple_ngram_shard_e8_2bit expects 2D tensor, got {tuple(weight.shape)}")
    n_rows, d_cols = int(weight.shape[0]), int(weight.shape[1])
    if n_rows <= 0 or d_cols < 8:
        raise ValueError(f"PLE shard shape {(n_rows, d_cols)} too small for 8-D E8 blocks")
    dev = resolve_compression_device(device) if device is not None else weight.device
    offload_gpu = dev.type != "cpu"
    rb = max(1024, int(row_batch_size))

    with torch.no_grad():
        _, n_pad, block_h = _pad_to_fwht_mult8(torch.zeros((1, d_cols), dtype=torch.float32, device=dev))
        b_per_row = n_pad // 8
        signs_f32 = _fwht_sign_vector(n_pad, seed=int(seed), device=dev) if use_hadamard else None
        signs_i8 = signs_f32.to(torch.int8).contiguous() if signs_f32 is not None else None

        # Pass 1: exact streaming column mean (FP64 accumulation, zero full-matrix FP32 allocation)
        col_sum = torch.zeros((d_cols,), dtype=torch.float64, device=dev)
        for r0 in range(0, n_rows, rb):
            r1 = min(n_rows, r0 + rb)
            col_sum.add_(weight[r0:r1].detach().to(device=dev, dtype=torch.float32).sum(dim=0, dtype=torch.float64))
        mean_bf16 = (col_sum / float(n_rows)).to(torch.bfloat16).contiguous()
        mean_f32 = mean_bf16.float()
        del col_sum

        # Pass 2: row-batched FWHT + E8/(4 E8) Voronoi encode (`uint16` codes + `float16` row scales)
        codes_u16 = torch.empty((n_rows, b_per_row), dtype=torch.uint16, device=dev)
        row_scales_fp16 = torch.empty((n_rows,), dtype=torch.float16, device=dev)
        for r0 in range(0, n_rows, rb):
            r1 = min(n_rows, r0 + rb)
            r_len = r1 - r0
            wc = weight[r0:r1].detach().to(device=dev, dtype=torch.float32) - mean_f32.unsqueeze(0)
            wp = F.pad(wc, (0, n_pad - d_cols), value=0.0) if n_pad > d_cols else wc
            w_rot = (
                _blocked_fwht(wp, block_h=block_h, signs=signs_f32, inverse=False)
                if (use_hadamard and signs_f32 is not None)
                else wp
            )
            k_mod, r_sc = _voronoi_encode_e8(
                w_rot.view(r_len, b_per_row, 8),
                modulus=4,
                alpha=1.02,
                shift_val=_VORONOI_SHIFT_VAL,
            )
            codes_u16[r0:r1] = _pack_u2_8_to_u16(k_mod.reshape(-1, 8)).view(r_len, b_per_row)
            row_scales_fp16[r0:r1] = r_sc.to(torch.float16)
            del wc, wp, w_rot, k_mod, r_sc

        pkg = PackedPLEE82BitTable(
            num_rows=n_rows,
            dim=d_cols,
            padded_dim=n_pad,
            fwht_block_size=block_h,
            use_hadamard=bool(use_hadamard),
            hadamard_seed=int(seed),
            shift_val=float(_VORONOI_SHIFT_VAL),
            codes_u16=codes_u16.contiguous(),
            row_scales_fp16=row_scales_fp16.contiguous(),
            mean_bf16=mean_bf16,
            signs_i8=signs_i8,
            weight_cosine=0.0,
        )
        # Honest reconstruction cosine check (exact on <= 16384 rows, dense strided sample on 1.25M-row shards)
        max_eval = min(n_rows, 16384)
        step = max(1, n_rows // max_eval)
        eval_ids = torch.arange(0, n_rows, step, dtype=torch.long)[:max_eval]
        rec_sub = lookup_ple_rows_e8_2bit(pkg, eval_ids)
        ref_sub = weight.index_select(0, eval_ids.to(device=weight.device)).detach().to(
            device=rec_sub.device, dtype=torch.float32
        )
        pkg.weight_cosine = round(_cosine_flat(rec_sub, ref_sub), 6)
        del rec_sub, ref_sub, eval_ids

        if offload_gpu:
            pkg = _offload_to_cpu(pkg)
            _cleanup_device_cache(dev)
        return pkg


def _pack_ple_e8_2bit_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: PackedPLEE82BitTable,
) -> dict[str, Any]:
    """Serialize `PackedPLEE82BitTable` matching the locked `ple_e8_2bit` runtime schema."""
    tensors[f"{prefix}.codes_u16"] = pkg.codes_u16.detach().to("cpu").contiguous()
    tensors[f"{prefix}.row_scales"] = pkg.row_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()
    tensors[f"{prefix}.mean_bf16"] = pkg.mean_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    has_signs = pkg.use_hadamard and pkg.signs_i8 is not None
    if has_signs:
        assert pkg.signs_i8 is not None
        tensors[f"{prefix}.signs_i8"] = pkg.signs_i8.detach().to("cpu", dtype=torch.int8).contiguous()
    return {
        "kind": "ple_e8_2bit",
        "orig_shape": [int(pkg.num_rows), int(pkg.dim)],
        "num_rows": int(pkg.num_rows),
        "dim": int(pkg.dim),
        "padded_dim": int(pkg.padded_dim),
        "block_size": 8,
        "e8_mode": "e8_2bit",
        "fwht_block_size": int(pkg.fwht_block_size),
        "use_hadamard": bool(pkg.use_hadamard),
        "hadamard_seed": int(pkg.hadamard_seed),
        "shift_val": float(pkg.shift_val),
        "has_signs": has_signs,
        "total_bytes": int(pkg.total_bytes),
        "effective_bits_per_weight": float(pkg.effective_bits_per_weight),
        "weight_cosine": float(pkg.weight_cosine),
    }


def _unpack_ple_e8_2bit_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedPLEE82BitTable:
    """Reconstruct an exact `PackedPLEE82BitTable` from a compressed global shard."""
    orig_sh = meta.get("orig_shape")
    num_rows = int(orig_sh[0]) if orig_sh is not None else int(meta["num_rows"])
    dim = int(orig_sh[1]) if orig_sh is not None else int(meta["dim"])
    padded_dim = int(meta["padded_dim"])
    codes_raw = tensors[f"{prefix}.codes_u16"].contiguous()
    codes_u16 = codes_raw.view(torch.uint16) if codes_raw.dtype == torch.int16 else codes_raw.to(torch.uint16)
    signs_key = f"{prefix}.signs_i8"
    signs_i8 = tensors[signs_key].to(torch.int8).contiguous() if signs_key in tensors else None
    use_had = bool(meta.get("use_hadamard", signs_i8 is not None))
    fwht_blk = int(meta.get("fwht_block_size") or _pad_to_fwht_mult8(torch.zeros((1, dim)))[2])
    return PackedPLEE82BitTable(
        num_rows=num_rows,
        dim=dim,
        padded_dim=padded_dim,
        fwht_block_size=fwht_blk,
        use_hadamard=use_had,
        hadamard_seed=int(meta.get("hadamard_seed", 2026)),
        shift_val=float(meta.get("shift_val", _VORONOI_SHIFT_VAL)),
        codes_u16=codes_u16.contiguous(),
        row_scales_fp16=tensors[f"{prefix}.row_scales"].to(torch.float16).contiguous(),
        mean_bf16=tensors[f"{prefix}.mean_bf16"].to(torch.bfloat16).contiguous(),
        signs_i8=signs_i8,
        weight_cosine=float(meta.get("weight_cosine", 0.0)),
    )


def _measure_ple_e8_tans_cosine(
    weight: torch.Tensor,
    pkg: PackedColdE8TANSTable,
    *,
    max_eval_rows: int = 4096,
) -> float:
    """Measure honest reconstruction cosine of a compressed `PackedColdE8TANSTable` PLE shard."""
    n_rows = int(pkg.num_rows)
    if n_rows <= max_eval_rows:
        rec = dequantize_cold_rows_e8_tans(pkg, backend="cpu")
        ref = weight.detach().to(device=rec.device, dtype=torch.float32)
        return _cosine_flat(rec, ref)
    step = max(1, n_rows // max_eval_rows)
    eval_ids = torch.arange(0, n_rows, step, dtype=torch.long)[:max_eval_rows]
    rec, _ = lookup_cold_rows_e8_tans(pkg, eval_ids)
    ref = weight.index_select(0, eval_ids.to(device=weight.device)).detach().to(device=rec.device, dtype=torch.float32)
    return _cosine_flat(rec, ref)


def _compress_ple_ngram_shard_e8_tans(
    weight: torch.Tensor,
    *,
    target_bpw: float = 0.65,
    min_cosine: float | None = None,
    rows_per_chunk: int = 0,
    row_batch_size: int = 65536,
    use_hadamard: bool = True,
    device: torch.device | str | None = None,
    seed: int = 2026,
) -> PackedColdE8TANSTable:
    """0-SVD row-batched Deadzone `E8-256 + 32-way tANS` PLE / N-gram shard compressor (< 300 MiB VRAM!).

    Compresses giant `[1,250,028, 128]` PLE N-gram lookup shards (`305 MiB` BF16 each) down to
    `~13 MiB` (`~0.65 b/w`, `~23x` smaller) in `< 0.25s` on Blackwell GB10 without SVD or OOM,
    returning an exact Wave 8C `PackedColdE8TANSTable` supporting O(1) random-access chunk lookups!
    When `min_cosine` is provided, automatically tightens the deadzone fraction down toward `0.0`
    if the initial target deadzone yields reconstruction cosine below `min_cosine`.
    """
    if weight.ndim != 2:
        raise ValueError(f"_compress_ple_ngram_shard_e8_tans expects 2D tensor, got {tuple(weight.shape)}")
    n_rows, d_cols = int(weight.shape[0]), int(weight.shape[1])
    if n_rows <= 0 or d_cols < 8:
        raise ValueError(f"PLE shard shape {(n_rows, d_cols)} too small for 8-D E8 blocks")
    dev = resolve_compression_device(device) if device is not None else weight.device
    offload_gpu = dev.type != "cpu"
    rb = max(1024, int(row_batch_size))
    lanes = 32
    table_log = 10

    with torch.no_grad():
        _, n_pad, block_h = _pad_to_fwht_mult8(torch.zeros((1, d_cols), dtype=torch.float32, device=dev))
        b_per_row = n_pad // 8
        signs = _fwht_sign_vector(n_pad, seed=int(seed), device=dev) if use_hadamard else None

        # Choose row-aligned chunk size divisible by 32 warp lanes for O(1) random-access lookups
        if int(rows_per_chunk) > 0:
            rpc = max(1, min(n_rows, int(rows_per_chunk)))
        else:
            rpc = max(32, min(n_rows, (32768 + b_per_row - 1) // b_per_row))
        if rpc < n_rows and ((rpc * b_per_row) % lanes) != 0:
            g = math.gcd(b_per_row, lanes)
            step_r = lanes // g
            rpc = max(step_r, min(n_rows, ((rpc + step_r - 1) // step_r) * step_r))

        num_chunks_est = (n_rows + rpc - 1) // rpc
        fixed_overhead_bytes = n_rows * 2 + d_cols * 2 + 512 + num_chunks_est * (lanes * 16 + 8) + 8
        overhead_bpw = 8.0 * float(fixed_overhead_bytes) / float(n_rows * d_cols)
        eff_payload_bpw = max(0.14, (float(target_bpw) - overhead_bpw - 0.008) * (float(d_cols) / float(n_pad)))

        # Pass 1: exact streaming column mean (zero full-matrix FP32 allocation!)
        col_sum = torch.zeros((d_cols,), dtype=torch.float64, device=dev)
        for r0 in range(0, n_rows, rb):
            r1 = min(n_rows, r0 + rb)
            col_sum.add_(weight[r0:r1].detach().to(device=dev, dtype=torch.float32).sum(dim=0, dtype=torch.float64))
        mean_bf16 = (col_sum / float(n_rows)).to(torch.bfloat16).contiguous()
        mean_f32 = mean_bf16.float()
        del col_sum

        cb_all = build_deadzone_e8_256_codebook(device=dev, dtype=torch.float32)  # (256, 8)
        cb_act = cb_all[1:]                                                      # (255, 8)
        cb_unit_t = (cb_act * cb_act.pow(2).sum(dim=-1).clamp_min(1e-12).rsqrt().unsqueeze(-1)).t().contiguous()

        def _prep_rot(rows_t: torch.Tensor) -> torch.Tensor:
            wc = rows_t.detach().to(device=dev, dtype=torch.float32) - mean_f32.unsqueeze(0)
            wp = F.pad(wc, (0, n_pad - d_cols), value=0.0) if n_pad > d_cols else wc
            return _blocked_fwht(wp, block_h=block_h, signs=signs, inverse=False) if (use_hadamard and signs is not None) else wp

        # Pass 2: fast strided calibration sample (<= 262,144 blocks) to solve exact deadzone threshold `tau_gain`
        max_cal_rows = max(64, min(n_rows, 262144 // max(1, b_per_row)))
        cal_step = max(1, n_rows // max_cal_rows)
        cal_rot = _prep_rot(weight[::cal_step][:max_cal_rows])
        cal_rms = cal_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
        cal_xn = (cal_rot / cal_rms).reshape(-1, 8)
        cal_n = int(cal_xn.shape[0])
        cal_idx = torch.empty((cal_n,), dtype=torch.uint8, device=dev)
        cal_gain = torch.empty((cal_n,), dtype=torch.float32, device=dev)
        for s0 in range(0, cal_n, 16384):
            s1 = min(cal_n, s0 + 16384)
            md, aj = (cal_xn[s0:s1] @ cb_unit_t).max(dim=-1)
            cal_idx[s0:s1] = (aj + 1).to(torch.uint8)
            cal_gain[s0:s1] = md.clamp_min(0.0).pow(2)
        cnt_act = torch.bincount(cal_idx.to(torch.long), minlength=256)[1:].to(torch.float64)
        nz_act = cnt_act[cnt_act > 0]
        p_act = nz_act / float(max(1, cal_n))
        h_act_emp = float(-(p_act * torch.log2(p_act)).sum().item()) if int(nz_act.numel()) > 0 else math.log2(255.0)
        p0_target = _solve_deadzone_fraction_for_bpw(eff_payload_bpw, active_entropy_bits=h_act_emp)
        if min_cosine is not None:
            # Auto-tune deadzone downward on the calibration sample so deadzone never destroys signal below min_cosine!
            cal_rows_n = int(cal_rot.shape[0])
            cal_xb = cal_rot.view(cal_rows_n, b_per_row, 8)
            cal_idx_2d = cal_idx.view(cal_rows_n, b_per_row)
            cal_gain_2d = cal_gain.view(cal_rows_n, b_per_row)
            for cand_p0 in (p0_target, p0_target * 0.5, p0_target * 0.25, 0.0):
                tau_c = -1.0 if cand_p0 <= 0.0 else float(torch.quantile(cal_gain, cand_p0).item())
                c_m = torch.where(cal_gain_2d > tau_c, cal_idx_2d, torch.zeros_like(cal_idx_2d))
                c_s = cb_all[c_m.to(torch.long)]
                nr = (cal_xb * c_s).sum(dim=(1, 2))
                dr = c_s.pow(2).sum(dim=(1, 2)).clamp_min(1e-12)
                sc_c = (nr / dr).to(torch.float16).float()
                rec_c = (c_s * sc_c.view(-1, 1, 1)).reshape(cal_rows_n, n_pad)
                cal_cos = _cosine_flat(rec_c, cal_rot)
                p0_target = cand_p0
                if cal_cos >= float(min_cosine):
                    break
            del cal_xb, cal_idx_2d, cal_gain_2d
        tau_gain = -1.0 if p0_target <= 0.0 else float(torch.quantile(cal_gain, p0_target).item())
        del cal_rot, cal_rms, cal_xn, cal_idx, cal_gain

        # Pass 3: row-batched E8-256 deadzone quantization + closed-form per-row least-squares scales
        codes_u8 = torch.empty((n_rows, b_per_row), dtype=torch.uint8, device=dev)
        row_scales_fp16 = torch.empty((n_rows,), dtype=torch.float16, device=dev)
        zero_count = 0
        for r0 in range(0, n_rows, rb):
            r1 = min(n_rows, r0 + rb)
            r_len = r1 - r0
            w_rot = _prep_rot(weight[r0:r1])
            row_rms = w_rot.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-7)
            x_blocks = w_rot.view(r_len, b_per_row, 8)
            x_norm = (w_rot / row_rms).reshape(-1, 8)
            n_b = int(x_norm.shape[0])
            b_idx = torch.empty((n_b,), dtype=torch.uint8, device=dev)
            b_gain = torch.empty((n_b,), dtype=torch.float32, device=dev)
            for s0 in range(0, n_b, 16384):
                s1 = min(n_b, s0 + 16384)
                md, aj = (x_norm[s0:s1] @ cb_unit_t).max(dim=-1)
                b_idx[s0:s1] = (aj + 1).to(torch.uint8)
                b_gain[s0:s1] = md.clamp_min(0.0).pow(2)

            act_m = (b_gain > tau_gain).view(r_len, b_per_row)
            b_idx_2d = b_idx.view(r_len, b_per_row)
            c_chunk = torch.where(act_m, b_idx_2d, torch.zeros_like(b_idx_2d))
            row_all_zero = (~act_m.any(dim=-1)) & (row_rms.squeeze(-1) > 1e-6)
            if bool(row_all_zero.any().item()):
                best_col = b_gain.view(r_len, b_per_row).argmax(dim=-1)
                rz_ids = torch.nonzero(row_all_zero, as_tuple=False).reshape(-1)
                c_chunk[rz_ids, best_col[rz_ids]] = b_idx_2d[rz_ids, best_col[rz_ids]]

            c_sel = cb_all[c_chunk.to(torch.long)]  # (r_len, B, 8) float32
            num_r = (x_blocks * c_sel).sum(dim=(1, 2))
            den_r = c_sel.pow(2).sum(dim=(1, 2))
            row_scales_fp16[r0:r1] = torch.where(
                den_r > 1e-12,
                num_r / den_r.clamp_min(1e-12),
                torch.zeros_like(num_r),
            ).to(torch.float16)
            codes_u8[r0:r1] = c_chunk
            zero_count += int((c_chunk == 0).sum().item())
            del w_rot, row_rms, x_blocks, x_norm, b_idx, b_gain, act_m, b_idx_2d, c_chunk, c_sel, num_r, den_r

        deadzone_frac = float(zero_count) / float(max(1, n_rows * b_per_row))
        chunk_syms = rpc * b_per_row if rpc < n_rows else 0
        # Hits our 2-pass @triton.jit GPU tANS encoder directly on CUDA with zero CPU copy of codes_u8!
        tans_stream = tans_encode_e8_codes(
            codes_u8.contiguous(),
            num_lanes=lanes,
            table_log=table_log,
            chunk_symbols=chunk_syms,
        )
        del codes_u8
        pkg = PackedColdE8TANSTable(
            num_rows=n_rows,
            dim=d_cols,
            padded_dim=n_pad,
            fwht_block_size=block_h,
            rows_per_chunk=rpc,
            use_hadamard=bool(use_hadamard),
            hadamard_seed=int(seed),
            tans_stream=tans_stream,
            row_scales_fp16=row_scales_fp16.contiguous(),
            mean_bf16=mean_bf16,
            deadzone_fraction=round(deadzone_frac, 4),
            target_bpw=float(target_bpw),
        )
        if offload_gpu:
            pkg = _offload_to_cpu(pkg)
            _cleanup_device_cache(dev)
        return pkg


def _pack_ple_e8_tans_into_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    pkg: PackedColdE8TANSTable,
    *,
    weight_cosine: float | None = None,
) -> dict[str, Any]:
    """Serialize a compressed Wave 8C `PackedColdE8TANSTable` PLE shard into a `.safetensors` dict."""
    tensors[f"{prefix}.row_scales"] = pkg.row_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()
    tensors[f"{prefix}.mean_bf16"] = pkg.mean_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    st_meta = _pack_tans_stream_into_dict(tensors, f"{prefix}.tans", pkg.tans_stream)
    return {
        "kind": "ple_e8_tans",
        "num_rows": int(pkg.num_rows),
        "dim": int(pkg.dim),
        "padded_dim": int(pkg.padded_dim),
        "fwht_block_size": int(pkg.fwht_block_size),
        "rows_per_chunk": int(pkg.rows_per_chunk),
        "use_hadamard": bool(pkg.use_hadamard),
        "hadamard_seed": int(pkg.hadamard_seed),
        "deadzone_fraction": float(pkg.deadzone_fraction),
        "target_bpw": float(pkg.target_bpw),
        "total_bytes": int(pkg.total_bytes),
        "effective_bits_per_weight": float(pkg.effective_bits_per_weight),
        "weight_cosine": float(weight_cosine) if weight_cosine is not None else None,
        "tans": st_meta,
    }


def _unpack_ple_e8_tans_from_dict(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    meta: dict[str, Any],
) -> PackedColdE8TANSTable:
    """Reconstruct an exact Wave 8C `PackedColdE8TANSTable` from a compressed global shard."""
    st = _unpack_tans_stream_from_dict(tensors, f"{prefix}.tans", meta["tans"])
    return PackedColdE8TANSTable(
        num_rows=int(meta["num_rows"]),
        dim=int(meta["dim"]),
        padded_dim=int(meta["padded_dim"]),
        fwht_block_size=int(meta["fwht_block_size"]),
        rows_per_chunk=int(meta["rows_per_chunk"]),
        use_hadamard=bool(meta["use_hadamard"]),
        hadamard_seed=int(meta["hadamard_seed"]),
        tans_stream=st,
        row_scales_fp16=tensors[f"{prefix}.row_scales"].to(torch.float16).contiguous(),
        mean_bf16=tensors[f"{prefix}.mean_bf16"].to(torch.bfloat16).contiguous(),
        deadzone_fraction=float(meta.get("deadzone_fraction", 0.0)),
        target_bpw=float(meta.get("target_bpw", 0.65)),
    )


def _compress_hero_matrix_bounded(
    compressor: StreamingZeroLossMoECompressor,
    w: torch.Tensor,
    activations: torch.Tensor | None,
    *,
    eval_activations: torch.Tensor | None = None,
    w_ref: torch.Tensor | None = None,
    seed: int,
) -> PackedHessianSVDNVFP4:
    """Compress Hero/Backbone matrix with narrow-matrix start-rank guard & held-out OOS rank escalation.

    Prevents narrow high-aspect-ratio projections (e.g. `32x2048` `in_proj_a`, `4x8192`
    `block_inject_weight`) from allocating oversized SVD towers, while stepping smoothly
    (`+8, +16, *2, *3, *4`) on normal matrices and evaluating escalation on strictly held-out
    OOS probes (`eval_activations`) when provided so in-sample overfitting never fools the gate!
    """
    m, n = int(w.shape[0]), int(w.shape[1])
    min_dim = min(m, n)
    max_dim = max(m, n)
    max_r = max(1, min_dim // 2)
    base_r = max(1, int(compressor.hero_svd_rank))
    # Only clamp start_r below base_r on narrow high-aspect-ratio projections (e.g. 32x2048, 16x64)
    is_narrow = (max_dim >= 4 * min_dim) and (min_dim <= 64)
    start_r = min(base_r, max(1, min_dim // 4)) if is_narrow else min(base_r, max_r)
    w_eval_ref = (w_ref if w_ref is not None else w).detach().to(device=w.device, dtype=torch.float32)
    x_eval = (
        eval_activations.detach().to(device=w.device, dtype=torch.float32).reshape(-1, n)
        if eval_activations is not None
        else None
    )

    def _fit_hero(r: int) -> PackedHessianSVDNVFP4:
        p = ActivationWeightedHessianSVDTower.compress(
            w,
            activations=activations,
            svd_rank=r,
            use_full_hessian=compressor.use_full_hessian,
            seed=seed,
        )
        if x_eval is not None or w_ref is not None:
            w_rec = ActivationWeightedHessianSVDTower.reconstruct(p).to(device=w.device, dtype=torch.float32)
            wc = _cosine_flat(w_rec, w_eval_ref)
            oc = _cosine_flat(x_eval @ w_rec.T, x_eval @ w_eval_ref.T) if x_eval is not None else wc
            p = dataclasses.replace(
                p,
                weight_cosine=round(wc, 6),
                activation_output_cosine=round(oc, 6),
            )
            del w_rec
        return p

    pkg = _fit_hero(start_r)
    if compressor.auto_escalate and pkg.activation_output_cosine < compressor.min_hero_cosine:
        raw_cands = (
            (start_r + 2, start_r + 4, start_r * 2, max_r)
            if is_narrow
            else (
                base_r + 8,
                base_r + 16,
                base_r * 2,
                base_r * 3,
                base_r * 4,
                max_r,
            )
        )
        seen: set[int] = {pkg.svd_rank}
        for c_raw in sorted(raw_cands):
            cand_r = min(max_r, int(c_raw))
            if cand_r <= pkg.svd_rank or cand_r in seen:
                continue
            seen.add(cand_r)
            escalated = _fit_hero(cand_r)
            if escalated.activation_output_cosine > pkg.activation_output_cosine:
                pkg = escalated
            if pkg.activation_output_cosine >= compressor.min_hero_cosine:
                break
    return pkg


def _compress_warm_e8_matrix(
    w: torch.Tensor,
    activations: torch.Tensor | None,
    *,
    mode: str,
    tower_rank: int,
    min_cosine: float,
    auto_escalate: bool,
    seed: int,
    hessian_ctx: LDLQHessianContext | None = None,
    eval_activations: torch.Tensor | None = None,
    w_ref: torch.Tensor | None = None,
    use_ldlq: bool | None = None,
    safe_ldlq_guard: bool = False,
    ldlq_damp_ratio: float = 0.01,
    max_col_scale_ratio: float | None = None,
) -> tuple[PackedE8Weight, float, float, LDLQHessianContext | None]:
    """Compress one Warm expert matrix via `E8` + safe-guarded Block-8 LDLQ + bounded rank escalation.

    Guards against rank-deficient Gaussian LDLQ overfitting (`safe_ldlq_guard` disables LDLQ when
    `cal_tokens < n // 2`), enforces clamped `col_scales` (`<= max_col_scale_ratio`), uses well-
    conditioned Hessian damping (`ldlq_damp_ratio`), and evaluates acceptance/escalation on
    strictly held-out unseen `eval_activations` when provided!
    """
    wf = w.detach().to(torch.float32)
    w_eval_ref = (w_ref if w_ref is not None else wf).detach().to(device=wf.device, dtype=torch.float32)
    m, n = int(wf.shape[0]), int(wf.shape[1])
    min_dim = min(m, n)
    xf = (
        activations.detach().to(device=wf.device, dtype=torch.float32).reshape(-1, n)
        if activations is not None
        else None
    )
    xf_eval = (
        eval_activations.detach().to(device=wf.device, dtype=torch.float32).reshape(-1, n)
        if eval_activations is not None
        else xf
    )
    clamped_cs = (
        _compute_clamped_col_scales(xf, n, max_ratio=max_col_scale_ratio, device=wf.device)
        if (xf is not None and max_col_scale_ratio is not None)
        else None
    )
    clamped_h_diag = clamped_cs.float().pow(2) if clamped_cs is not None else None
    h_ctx = hessian_ctx

    def _fit(r: int, *, run_ldlq: bool = False) -> tuple[PackedE8Weight, float, float]:
        nonlocal h_ctx
        if run_ldlq and xf is not None:
            if h_ctx is None:
                cs_for_ctx = (
                    clamped_cs
                    if max_col_scale_ratio is not None
                    else _compute_clamped_col_scales(xf, n, max_ratio=None, device=wf.device)
                )
                h_ctx = prepare_ldlq_hessian_context(
                    n_cols=n,
                    activations=xf,
                    col_scales_fp16=cs_for_ctx,
                    use_col_precond=(cs_for_ctx is not None),
                    use_hadamard=True,
                    seed=seed,
                    damp_ratio=float(ldlq_damp_ratio),
                    device=wf.device,
                )
            pkg, _ = ldlq_e8_quantize(
                wf,
                hessian_ctx=h_ctx,
                mode=mode,
                tower_rank=r,
                use_hadamard=True,
                seed=h_ctx.hadamard_seed,
                skip_baseline_eval=True,
            )
        else:
            if max_col_scale_ratio is not None:
                pkg = ActivationWeightedE8Compressor.compress(
                    wf,
                    mode=mode,
                    tower_rank=r,
                    hessian_diag=clamped_h_diag,
                    activations=None,
                    use_hadamard=True,
                    seed=seed,
                )
            else:
                pkg = ActivationWeightedE8Compressor.compress(
                    wf, mode=mode, tower_rank=r, activations=xf, use_hadamard=True, seed=seed,
                )
        rec = ActivationWeightedE8Compressor.dequantize(pkg)
        w_cos = _cosine_flat(rec, w_eval_ref)
        o_cos = _cosine_flat(xf_eval @ rec.T, xf_eval @ w_eval_ref.T) if xf_eval is not None else w_cos
        return pkg, w_cos, o_cos

    max_r = max(1, min_dim // 2)
    r_start = min(max(0, int(tower_rank)), max_r) if int(tower_rank) > 0 else 0
    pkg, w_cos, o_cos = _fit(r_start, run_ldlq=False)

    # Enable 0-extra-bit Block-8 LDLQ + <=64 rank cap on LLM-scale matrices (`min_dim >= 256`) ONLY when
    # permitted by `_should_enable_ldlq` (blocks rank-deficient Gaussian overfitting!).
    use_ldlq_warm = (
        (min_dim >= 256)
        and (xf is not None)
        and _should_enable_ldlq(
            use_ldlq=use_ldlq,
            safe_ldlq_guard=safe_ldlq_guard,
            n_cal_tokens=int(xf.shape[0]),
            n_cols=n,
        )
    )
    if use_ldlq_warm and o_cos < min_cosine:
        ldlq_pkg, ldlq_w, ldlq_o = _fit(r_start, run_ldlq=True)
        if ldlq_o > o_cos and ldlq_w >= w_cos - 0.015:
            pkg, w_cos, o_cos = ldlq_pkg, ldlq_w, ldlq_o

    if auto_escalate and o_cos < min_cosine:
        base_r = max(8, r_start)
        if use_ldlq_warm:
            warm_cap = min(max_r, max(int(tower_rank), 64))
            cands = sorted({
                min(warm_cap, c)
                for c in (base_r + 8, base_r + 16, base_r * 2, warm_cap)
                if c > pkg.tower_rank
            })
            for cand_r in cands:
                cand_pkg, cand_w, cand_o = _fit(cand_r, run_ldlq=True)
                if cand_w < w_cos - 0.015:
                    cand_pkg, cand_w, cand_o = _fit(cand_r, run_ldlq=False)
                if cand_o > o_cos:
                    pkg, w_cos, o_cos = cand_pkg, cand_w, cand_o
                if o_cos >= min_cosine:
                    break
            # Last-resort fallback only if still below min_cosine after bounded LDLQ
            if o_cos < min_cosine and max_r > warm_cap:
                cand_pkg, cand_w, cand_o = _fit(min(max_r, warm_cap * 2), run_ldlq=True)
                if cand_w < w_cos - 0.015:
                    cand_pkg, cand_w, cand_o = _fit(min(max_r, warm_cap * 2), run_ldlq=False)
                if cand_o > o_cos:
                    pkg, w_cos, o_cos = cand_pkg, cand_w, cand_o
        else:
            cands = sorted({
                min(max_r, c)
                for c in (base_r * 2, base_r * 4, max_r)
                if c > pkg.tower_rank
            })
            for cand_r in cands:
                cand_pkg, cand_w, cand_o = _fit(cand_r, run_ldlq=False)
                if cand_o > o_cos:
                    pkg, w_cos, o_cos = cand_pkg, cand_w, cand_o
                if o_cos >= min_cosine:
                    break
    return pkg, w_cos, o_cos, h_ctx


def _extract_embedding_subspace_factor(
    store: StreamingCheckpointStore,
    global_keys: Sequence[str],
    d_model: int,
    *,
    max_rows: int = 4096,
) -> torch.Tensor | None:
    """Build a compact CPU covariance factor `(R, d_model)` from checkpoint `embed_tokens.weight` if present.

    Used when `--voronoi-heal` runs without explicit external `calibration_activations` so Train/Val/OOS
    probes follow the checkpoint's genuine token representation geometry (instead of isotropic white noise),
    using bounded strided row slicing (`<= 4096` rows -> `< 32 MiB` RAM even on 248K vocab).
    """
    emb_key: str | None = None
    for k in global_keys:
        low = k.lower()
        if "embed_tokens" in low and low.endswith(".weight") and not _is_ple_embedding_key(k):
            dtype_str, sh, _ = store.get_tensor_info(k)
            if dtype_str in ("BF16", "F16", "F32", "F64") and len(sh) == 2 and int(sh[1]) == int(d_model) and int(sh[0]) >= 16:
                emb_key = k
                break
    if emb_key is None:
        return None
    w_emb = store.get_tensor(emb_key).detach().to("cpu", dtype=torch.float32)
    n_rows = int(w_emb.shape[0])
    if n_rows > max_rows:
        step = max(1, n_rows // max_rows)
        w_emb = w_emb[::step][:max_rows]
    w_emb = w_emb - w_emb.mean(dim=0, keepdim=True)
    rms = float(w_emb.pow(2).mean().sqrt().item())
    if not math.isfinite(rms) or rms <= 1e-8:
        return None
    return (w_emb / (rms * math.sqrt(float(w_emb.shape[0])))).contiguous()


def _sample_subspace_probes(
    factor: torch.Tensor,
    n_tokens: int,
    *,
    seed: int,
    noise_floor: float = 0.05,
) -> torch.Tensor:
    """Sample `(n_tokens, d_model)` unit-RMS activations from empirical covariance factor `(R, d_model)`."""
    r_rows, d_model = int(factor.shape[0]), int(factor.shape[1])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn((max(4, int(n_tokens)), r_rows), generator=gen, dtype=torch.float32)
    x = z @ factor
    if noise_floor > 0.0:
        x = x + torch.randn((int(x.shape[0]), d_model), generator=gen, dtype=torch.float32) * float(noise_floor)
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return (x / rms).contiguous()


def _is_voronoi_healable_e8_pkg(pkg: Any) -> bool:
    """Return True iff `pkg` is a dense single-stage `PackedE8Weight` supporting 0-byte Voronoi flipping."""
    return (
        isinstance(pkg, PackedE8Weight)
        and str(pkg.mode) in ("e8_2bit", "e8_1p6bit", "e8_1bit")
        and float(pkg.cubic_gamma) == 0.0
        and pkg.block_nz_mask_u8 is None
        and pkg.dual_pkg is None
    )


def _is_voronoi_healable_tans_pkg(tans_pkg: Any) -> bool:
    """Return True iff `tans_pkg` is a single-stage `PackedTANSE8Weight` decodable to a healable `PackedE8Weight`."""
    if not isinstance(tans_pkg, PackedTANSE8Weight) or tans_pkg.dual_tans is not None:
        return False
    tpl = tans_pkg.e8_template
    return (
        isinstance(tpl, PackedE8Weight)
        and str(tpl.mode) in ("e8_1bit", "e8_1p6bit")
        and float(tpl.cubic_gamma) == 0.0
        and tpl.block_nz_mask_u8 is None
        and tpl.dual_pkg is None
    )


def _refit_e8_row_scales_kfac_zero_byte(
    pkg: PackedE8Weight,
    x_in: torch.Tensor,
    y_target: torch.Tensor,
    *,
    base_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """0-extra-byte closed-form K-FAC / Hessian refit of existing FP16 `pkg.row_scales` (returns original scales)."""
    dev = pkg.packed_codes.device
    orig_rs = pkg.row_scales.detach().clone()
    pkg.row_scales = torch.ones_like(orig_rs)
    w_unit = ActivationWeightedE8Compressor.dequantize(pkg).to(device=dev, dtype=torch.float64)
    pkg.row_scales = orig_rs
    xf64 = x_in.detach().to(device=dev, dtype=torch.float64)
    yt64 = y_target.detach().to(device=dev, dtype=torch.float64)
    if base_weight is not None:
        yt64 = yt64 - (xf64 @ base_weight.detach().to(device=dev, dtype=torch.float64).t())
    z = xf64 @ w_unit.t()
    num = (z * yt64).sum(dim=0)
    den = z.pow(2).sum(dim=0).clamp_min(1e-12)
    s_opt = (num / den).clamp(-65504.0, 65504.0).to(torch.float16)
    s_opt = torch.where(torch.isfinite(s_opt), s_opt, orig_rs).contiguous()
    pkg.row_scales = s_opt
    return orig_rs


def _resolve_memory_safe_voronoi_batch_size(
    m_rows: int,
    n_pad: int,
    *,
    requested_batch_size: int = DEFAULT_VORONOI_BATCH_SIZE,
    block_chunk_size: int = DEFAULT_VORONOI_BLOCK_CHUNK,
    max_scratch_bytes: int = DEFAULT_VORONOI_MAX_SCRATCH_BYTES,
    max_auto_batch: int = 32,
) -> tuple[int, int]:
    """Compute memory-safe `(batch_size, block_chunk_size)` keeping TurboVoronoi peak scratch `<= max_scratch_bytes`.

    When `requested_batch_size == 0` (auto), computes exact per-expert peak footprint combining:
      - Persistent SwiGLU FP32 state (`~48 B/weight` across up/down/gate + shared bases + snapshots), AND
      - Peak 240-root chunk scratch (`~7,168 B` per `(B, M, min(b_blk, block_chunk))` block covering
        `dots_120`/`sd`/`dq_120`, top-16 Voronoi LUT check, and boundary fallback).
    For Qwen4-35B (`2048x512`, `block_chunk=32`), selects `batch_size=4` (`< 1.2 GiB` typical / `<= 2.0 GiB` worst-case).
    For giant frontier models (`7168x2048`), selects `batch_size=1` and halves `block_chunk` down to `8` if needed.
    When `requested_batch_size > 0`, honors the caller's explicit batch override verbatim.
    """
    eff_chunk = max(1, int(block_chunk_size))
    if int(requested_batch_size) > 0:
        return int(requested_batch_size), eff_chunk
    m_eff = max(1, int(m_rows))
    n_eff = max(8, int(n_pad))
    b_blk = max(1, (n_eff + 7) // 8)
    cap = max(64 * 1024 * 1024, int(max_scratch_bytes))
    s_len = min(b_blk, eff_chunk)
    per_expert_bytes = (48 * m_eff * n_eff) + (7_168 * m_eff * s_len)
    while eff_chunk > 8 and per_expert_bytes > cap:
        eff_chunk = max(8, eff_chunk // 2)
        s_len = min(b_blk, eff_chunk)
        per_expert_bytes = (48 * m_eff * n_eff) + (7_168 * m_eff * s_len)
    auto_b = max(1, min(int(max_auto_batch), cap // max(1, per_expert_bytes)))
    return auto_b, eff_chunk


def _voronoi_heal_compressed_layer(
    compressed: CompressedMoELayer,
    get_exp: Callable[[str, int], torch.Tensor],
    *,
    has_gate_proj: bool,
    x_cal_cpu: torch.Tensor,
    x_eval_cpu: torch.Tensor,
    y_ref_eval_cpu: torch.Tensor,
    top_k: int,
    heal_passes: int = 2,
    heal_mode: str = "zero_byte",
    seed: int = 2901,
    train_target_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    val_target_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    turbo_voronoi: bool = True,
    turbo_batch_size: int = DEFAULT_VORONOI_BATCH_SIZE,
    voronoi_block_chunk: int = DEFAULT_VORONOI_BLOCK_CHUNK,
    turbo_codec: bool = True,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Wave 37C/30C: Batched Analytical `BlackwellTurboVoronoiHealer` (+0 B!) with strict held-out OOS rollback gate.

    When `turbo_voronoi=True` (default whenever `--voronoi-heal` runs on CUDA or with `--turbo-codec`),
    lazily imports `qwen_learning.blackwell_turbo_voronoi_healer` and heals Warm, Cold Shared-Basis
    (`PackedColdE8MoEGroup`), Cold Direct E8, AND Cold tANS (`PackedColdTANSE8MoEGroup`) experts in
    GPU/CPU batches of `B = 32` experts with zero SPSA noise and closed-form `+0 B` row-scale polish,
    slashing `stage=voronoi_heal` from ~30+ min/layer to ~5-15s/layer on DGX Spark!
    Falls back to the legacy Wave 29B per-expert healer ONLY when explicitly disabled via `--no-turbo-voronoi`.
    Always enforces a layer-level strictly held-out OOS monotone acceptance gate on `x_eval_cpu` —
    rolling back atomically to bit-identical pre-heal codes on any OOS regression or poisoned targets!
    """
    t_vh0 = time.perf_counter()
    if str(heal_mode) not in VORONOI_HEAL_MODES:
        raise ValueError(f"Unsupported voronoi_heal_mode {heal_mode!r}; expected one of {VORONOI_HEAL_MODES}")
    n_passes = max(1, int(heal_passes))
    dev = torch.device(device)
    cmp_dev = (
        compressed.router_gate_bf16.device
        if int(compressed.router_gate_bf16.numel()) > 0
        else torch.device("cpu")
    )
    use_turbo = bool(turbo_voronoi)

    k_cap = min(int(top_k), max(1, int(compressed.num_experts)))
    x_eval_cmp = x_eval_cpu.to(device=cmp_dev) if cmp_dev != x_eval_cpu.device else x_eval_cpu
    with torch.no_grad():
        y_eval_before_raw, _ = compressed.forward_moe(x_eval_cmp, router=None, top_k=k_cap)
        y_eval_before = y_eval_before_raw.detach().to(device=y_ref_eval_cpu.device, dtype=torch.float32)
        oos_mse_before = float((y_eval_before - y_ref_eval_cpu).pow(2).mean().item())
        oos_cos_before = _cosine_flat(y_eval_before, y_ref_eval_cpu)
        del y_eval_before_raw, y_eval_before

    def _noop_summary(*, rolled_back: bool = False, reason: str = "no_eligible_e8_projections") -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": str(heal_mode),
            "turbo_voronoi": bool(use_turbo),
            "batch_size_used": 0,
            "block_chunk_used": int(max(1, int(voronoi_block_chunk))),
            "device": str(dev),
            "passes": n_passes,
            "flips_accepted": 0,
            "experts_accepted": 0,
            "elapsed_s": round(time.perf_counter() - t_vh0, 3),
            "rolled_back": bool(rolled_back),
            "rollback_reason": reason if rolled_back else "",
            "oos_mse_before": round(oos_mse_before, 8),
            "oos_mse_after": round(oos_mse_before, 8),
            "oos_cos_before": round(oos_cos_before, 6),
            "oos_cos_after": round(oos_cos_before, 6),
            "extra_bytes": 0,
            "tans_byte_delta": 0,
            "all_valid_e8_points": True,
        }

    if not isinstance(compressed, HybridE8CompressedMoELayer):
        return _noop_summary(rolled_back=False, reason="layer_not_hybrid_e8")

    # Collect all eligible (tier_kind, expert_id) specs across Warm, Cold Shared, Cold Direct, and Cold tANS!
    all_target_pkgs: list[PackedE8Weight] = []
    expert_specs: list[tuple[str, int]] = []

    for eid in list(compressed.warm_expert_ids):
        p_u = compressed.warm_up.get(eid)
        p_d = compressed.warm_down.get(eid)
        p_g = compressed.warm_gate.get(eid) if has_gate_proj else None
        projs = [p for p in (p_u, p_d, p_g) if _is_voronoi_healable_e8_pkg(p)]
        if projs:
            all_target_pkgs.extend(projs)
            expert_specs.append(("warm", int(eid)))

    cold_shared_groups: tuple[Any, Any, Any] | None = None
    cold_tans_groups: tuple[Any, Any, Any] | None = None
    tans_target_records: list[tuple[PackedColdTANSE8MoEGroup, int, PackedTANSE8Weight]] = []
    if isinstance(compressed.cold_e8_up, PackedColdE8MoEGroup) and isinstance(compressed.cold_e8_down, PackedColdE8MoEGroup):
        cold_shared_groups = (
            compressed.cold_e8_up,
            compressed.cold_e8_down,
            compressed.cold_e8_gate if isinstance(compressed.cold_e8_gate, PackedColdE8MoEGroup) else None,
        )
        for eid in list(compressed.cold_expert_ids):
            pe_u = compressed.cold_e8_up.experts.get(eid)
            pe_d = compressed.cold_e8_down.experts.get(eid)
            pe_g = cold_shared_groups[2].experts.get(eid) if cold_shared_groups[2] is not None else None
            projs = [
                pe.residual_e8
                for pe in (pe_u, pe_d, pe_g)
                if pe is not None and _is_voronoi_healable_e8_pkg(pe.residual_e8)
            ]
            if projs:
                all_target_pkgs.extend(projs)
                expert_specs.append(("cold_shared", int(eid)))
    elif (
        use_turbo
        and isinstance(compressed.cold_e8_up, PackedColdTANSE8MoEGroup)
        and isinstance(compressed.cold_e8_down, PackedColdTANSE8MoEGroup)
    ):
        cold_tans_groups = (
            compressed.cold_e8_up,
            compressed.cold_e8_down,
            compressed.cold_e8_gate if isinstance(compressed.cold_e8_gate, PackedColdTANSE8MoEGroup) else None,
        )
        for eid in list(compressed.cold_expert_ids):
            pe_u = compressed.cold_e8_up.experts.get(eid)
            pe_d = compressed.cold_e8_down.experts.get(eid)
            pe_g = cold_tans_groups[2].experts.get(eid) if cold_tans_groups[2] is not None else None
            ok_u = pe_u is not None and _is_voronoi_healable_tans_pkg(pe_u.residual_tans_e8)
            ok_d = pe_d is not None and _is_voronoi_healable_tans_pkg(pe_d.residual_tans_e8)
            ok_g = (not has_gate_proj) or (pe_g is not None and _is_voronoi_healable_tans_pkg(pe_g.residual_tans_e8))
            if ok_u and ok_d and ok_g:
                assert pe_u is not None and pe_d is not None
                tans_target_records.append((compressed.cold_e8_up, int(eid), pe_u.residual_tans_e8))
                tans_target_records.append((compressed.cold_e8_down, int(eid), pe_d.residual_tans_e8))
                if cold_tans_groups[2] is not None and pe_g is not None:
                    tans_target_records.append((cold_tans_groups[2], int(eid), pe_g.residual_tans_e8))
                expert_specs.append(("cold_tans", int(eid)))
    elif isinstance(compressed.cold_e8_up, dict) and isinstance(compressed.cold_e8_down, dict):
        for eid in list(compressed.cold_expert_ids):
            p_u = compressed.cold_e8_up.get(eid)
            p_d = compressed.cold_e8_down.get(eid)
            p_g = compressed.cold_e8_gate.get(eid) if isinstance(compressed.cold_e8_gate, dict) else None
            projs = [p for p in (p_u, p_d, p_g) if _is_voronoi_healable_e8_pkg(p)]
            if projs:
                all_target_pkgs.extend(projs)
                expert_specs.append(("cold_direct", int(eid)))

    if not expert_specs or (not all_target_pkgs and not tans_target_records):
        return _noop_summary(rolled_back=False, reason="no_eligible_e8_projections")

    if int(x_cal_cpu.shape[0]) < 8 or not bool(torch.isfinite(x_cal_cpu).all().item()):
        return _noop_summary(rolled_back=True, reason="invalid_or_undersized_cal_batch")

    # Full-layer atomic pre-heal snapshot (guarantees bit-exact rollback at 0 extra bytes!)
    bytes_before_dense = sum(int(p.total_bytes) for p in all_target_pkgs)
    bytes_before_tans = sum(int(tp.total_bytes) for _, _, tp in tans_target_records)
    full_snapshot: list[tuple[PackedE8Weight, torch.Tensor, int, torch.Tensor]] = [
        (p, p.packed_codes.detach().clone(), int(p.packed_trit_count), p.row_scales.detach().clone())
        for p in all_target_pkgs
    ]
    tans_group_snapshot: list[tuple[PackedColdTANSE8MoEGroup, int, float, float]] = []
    if cold_tans_groups is not None:
        for grp_t in cold_tans_groups:
            if grp_t is not None:
                tans_group_snapshot.append((
                    grp_t,
                    int(grp_t.total_packed_bytes),
                    float(grp_t.effective_bits_per_weight),
                    float(grp_t.compression_vs_bf16_x),
                ))

    def _restore_full_snapshot() -> None:
        for p_ref, c_snap, tc_snap, rs_snap in full_snapshot:
            _move_packed_e8_device_inplace(p_ref, c_snap.device)
            p_ref.packed_codes = c_snap.detach().clone()
            p_ref.packed_trit_count = int(tc_snap)
            p_ref.row_scales = rs_snap.detach().clone()
        for grp_t, eid_t, orig_tp in tans_target_records:
            grp_t.experts[eid_t].residual_tans_e8 = orig_tp
        for grp_t, tot_b, eff_bpw, comp_x in tans_group_snapshot:
            grp_t.total_packed_bytes = int(tot_b)
            grp_t.effective_bits_per_weight = float(eff_bpw)
            grp_t.compression_vs_bf16_x = float(comp_x)

    # Pre-unpack W_mean and shared bases onto `dev` ONCE (O(1) shared matrices, freed on exit!)
    cold_w_mean: dict[str, torch.Tensor] = {}
    cold_u_shared: dict[str, torch.Tensor] = {}
    cold_v_shared: dict[str, torch.Tensor] = {}
    active_shared_groups = cold_shared_groups if cold_shared_groups is not None else cold_tans_groups
    if active_shared_groups is not None:
        for name_g, grp_g in zip(("up", "down", "gate"), active_shared_groups):
            if grp_g is not None:
                n_cols_g = int(grp_g.shape[1])
                cold_w_mean[name_g] = BlackwellNVFP4Microscaler.unpack_nvfp4(grp_g.w_mean_nvfp4)[:, :n_cols_g].detach().to(
                    device=dev, dtype=torch.float32
                )
                cold_u_shared[name_g] = grp_g.u_shared_bf16.detach().to(device=dev, dtype=torch.float32)
                cold_v_shared[name_g] = grp_g.v_shared_bf16.detach().to(device=dev, dtype=torch.float32)

    def _shared_base_for_expert(name_g: str, grp: Any, eid: int) -> torch.Tensor:
        pe = grp.experts[eid]
        u_f = cold_u_shared[name_g]
        v_f = cold_v_shared[name_g]
        c_f = pe.core_bf16.detach().to(device=dev, dtype=torch.float32)
        if grp.core_mode == "diagonal":
            shared_part = (u_f * c_f.unsqueeze(0)) @ v_f.T
        else:
            shared_part = (u_f @ c_f) @ v_f.T
        return cold_w_mean[name_g] + shared_part

    def _shared_base_batch(name_g: str, grp: Any, eids: Sequence[int]) -> torch.Tensor:
        u_f = cold_u_shared[name_g]
        v_f = cold_v_shared[name_g]
        c_b = torch.stack(
            [grp.experts[int(eid)].core_bf16.detach().to(device=dev, dtype=torch.float32) for eid in eids],
            dim=0,
        )
        if grp.core_mode == "diagonal":
            shared_b = torch.matmul(u_f.unsqueeze(0) * c_b.unsqueeze(1), v_f.T.unsqueeze(0))
        else:
            shared_b = torch.matmul(torch.matmul(u_f.unsqueeze(0), c_b), v_f.T.unsqueeze(0))
        return (cold_w_mean[name_g].unsqueeze(0) + shared_b).contiguous()

    # Lazy split_train_val_indices import from the active healer module (zero eager import overhead!)
    if use_turbo:
        from qwen_learning.blackwell_turbo_voronoi_healer import (  # noqa: PLC0415
            BlackwellTurboVoronoiHealer,
            TurboVoronoiConfig,
            is_turbo_voronoi_healable,
            split_train_val_indices,
        )
    else:
        from qwen_learning.lattice_voronoi_kl_healer import (  # noqa: PLC0415
            DiscreteE8VoronoiFlipper,
            VoronoiFlipConfig,
            get_e8_quantized_linear_class,
            repack_e8_lattice_codes,
            split_train_val_indices,
            unpack_e8_lattice_state,
        )
        from qwen_learning.e8_lattice_compressor import is_valid_e8_point  # noqa: PLC0415

    train_idx, val_idx = split_train_val_indices(
        int(x_cal_cpu.shape[0]),
        val_fraction=0.25,
        min_val_samples=4,
        seed=int(seed) + 2903 + int(compressed.layer_idx),
    )
    x_tr = x_cal_cpu[train_idx].detach().to(device=dev, dtype=torch.float32).contiguous()
    x_va_cmp = x_cal_cpu[val_idx].detach().to(device=cmp_dev, dtype=torch.float32).contiguous()
    x_va = x_cal_cpu[val_idx].detach().to(device=dev, dtype=torch.float32).contiguous()

    flips_candidate = 0
    experts_accepted_total = 0
    val_rejections = 0
    all_valid_e8 = True
    used_batch_size = 1
    used_block_chunk = max(1, int(voronoi_block_chunk))

    if use_turbo:
        # Wave 37C/v2.7.1 GPU/CPU-Batched Analytical Exact 240-Root Voronoi Healer (auto <= 2.0 GiB peak scratch!)
        # Group eligible experts into homogeneous (tier_kind, mode_triple, shape_triple) buckets for batched GEMMs
        turbo_groups: dict[tuple[Any, ...], list[int]] = {}
        for tier_kind, eid in expert_specs:
            if tier_kind == "warm":
                pu = compressed.warm_up.get(eid)
                pd = compressed.warm_down.get(eid)
                pg = compressed.warm_gate.get(eid) if has_gate_proj else None
                if not (
                    is_turbo_voronoi_healable(pu)
                    and is_turbo_voronoi_healable(pd)
                    and ((not has_gate_proj) or is_turbo_voronoi_healable(pg))
                ):
                    continue
                gkey = (
                    tier_kind,
                    str(pu.mode),
                    str(pd.mode),
                    str(pg.mode) if pg is not None else None,
                    tuple(pu.orig_shape),
                    tuple(pd.orig_shape),
                    int(pu.padded_in_features),
                    int(pd.padded_in_features),
                )
            elif tier_kind == "cold_shared":
                assert cold_shared_groups is not None
                gu, gd, gg = cold_shared_groups
                pu = gu.experts[eid].residual_e8
                pd = gd.experts[eid].residual_e8
                pg = gg.experts[eid].residual_e8 if gg is not None else None
                if not (
                    is_turbo_voronoi_healable(pu)
                    and is_turbo_voronoi_healable(pd)
                    and ((not has_gate_proj) or is_turbo_voronoi_healable(pg))
                ):
                    continue
                gkey = (
                    tier_kind,
                    str(pu.mode),
                    str(pd.mode),
                    str(pg.mode) if pg is not None else None,
                    tuple(pu.orig_shape),
                    tuple(pd.orig_shape),
                    int(pu.padded_in_features),
                    int(pd.padded_in_features),
                )
            elif tier_kind == "cold_direct":
                assert isinstance(compressed.cold_e8_up, dict) and isinstance(compressed.cold_e8_down, dict)
                pu = compressed.cold_e8_up.get(eid)
                pd = compressed.cold_e8_down.get(eid)
                pg = compressed.cold_e8_gate.get(eid) if isinstance(compressed.cold_e8_gate, dict) else None
                if not (
                    is_turbo_voronoi_healable(pu)
                    and is_turbo_voronoi_healable(pd)
                    and ((not has_gate_proj) or is_turbo_voronoi_healable(pg))
                ):
                    continue
                gkey = (
                    tier_kind,
                    str(pu.mode),
                    str(pd.mode),
                    str(pg.mode) if pg is not None else None,
                    tuple(pu.orig_shape),
                    tuple(pd.orig_shape),
                    int(pu.padded_in_features),
                    int(pd.padded_in_features),
                )
            else:
                assert tier_kind == "cold_tans" and cold_tans_groups is not None
                gu, gd, gg = cold_tans_groups
                tu = gu.experts[eid].residual_tans_e8.e8_template
                td = gd.experts[eid].residual_tans_e8.e8_template
                tg = gg.experts[eid].residual_tans_e8.e8_template if gg is not None else None
                gkey = (
                    tier_kind,
                    str(tu.mode),
                    str(td.mode),
                    str(tg.mode) if tg is not None else None,
                    tuple(tu.orig_shape),
                    tuple(td.orig_shape),
                    int(tu.padded_in_features),
                    int(td.padded_in_features),
                )
            turbo_groups.setdefault(gkey, []).append(int(eid))

        with torch.no_grad():
            # Optional layer-level Val target alignment guard when caller injects a `val_target_transform` hook
            val_targets_ok = True
            if val_target_transform is not None:
                rg_dev = compressed.router_gate_bf16.detach().to(device=dev, dtype=torch.float32)
                va_probs = F.softmax(F.linear(x_va, rg_dev), dim=-1)
                va_sv, va_si = torch.topk(va_probs, k=k_cap, dim=-1, sorted=True)
                va_sw = va_sv / va_sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                va_t_ids, va_sl_ids = torch.nonzero(va_sw > 0.0, as_tuple=True)
                va_e_flat = va_si[va_t_ids, va_sl_ids]
                va_w_flat = va_sw[va_t_ids, va_sl_ids]
                y_va_layer_ref = torch.zeros_like(x_va)
                for eid_u in torch.unique(va_e_flat).tolist():
                    sel_v = va_e_flat == eid_u
                    t_s = va_t_ids[sel_v]
                    w_s = va_w_flat[sel_v].unsqueeze(-1)
                    x_es = x_va.index_select(0, t_s)
                    w_u_r = get_exp("up_proj", int(eid_u)).detach().to(device=dev, dtype=torch.float32)
                    w_d_r = get_exp("down_proj", int(eid_u)).detach().to(device=dev, dtype=torch.float32)
                    if has_gate_proj:
                        w_g_r = get_exp("gate_proj", int(eid_u)).detach().to(device=dev, dtype=torch.float32)
                        h_es = F.silu(F.linear(x_es, w_g_r)) * F.linear(x_es, w_u_r)
                        del w_g_r
                    else:
                        h_es = F.silu(F.linear(x_es, w_u_r))
                    y_va_layer_ref.index_add_(0, t_s, F.linear(h_es, w_d_r) * w_s)
                    del w_u_r, w_d_r, h_es
                y_va_layer_ref = val_target_transform(x_va, y_va_layer_ref).detach().to(device=dev, dtype=torch.float32)
                y_va_cur_cmp, _ = compressed.forward_moe(x_va_cmp, router=None, top_k=k_cap)
                y_va_cur = y_va_cur_cmp.detach().to(device=dev, dtype=torch.float32)
                del y_va_cur_cmp
                fin_va = bool(torch.isfinite(y_va_layer_ref).all().item()) and bool(torch.isfinite(y_va_cur).all().item())
                cos_va_align = _cosine_flat(y_va_cur, y_va_layer_ref) if fin_va else -1.0
                if not fin_va or cos_va_align <= 0.0:
                    val_targets_ok = False
                    val_rejections += len(expert_specs)
                del y_va_layer_ref, y_va_cur

            tans_encoder_batch_fn: Any = None
            t_tr_n = int(x_tr.shape[0])
            t_va_n = int(x_va.shape[0])

            for gkey, g_eids in turbo_groups.items():
                if not val_targets_ok:
                    break
                tier_kind = str(gkey[0])
                b_up_s, ch_up_s = _resolve_memory_safe_voronoi_batch_size(
                    int(gkey[4][0]),
                    int(gkey[6]),
                    requested_batch_size=int(turbo_batch_size),
                    block_chunk_size=int(voronoi_block_chunk),
                )
                b_dn_s, ch_dn_s = _resolve_memory_safe_voronoi_batch_size(
                    int(gkey[5][0]),
                    int(gkey[7]),
                    requested_batch_size=int(turbo_batch_size),
                    block_chunk_size=int(voronoi_block_chunk),
                )
                eff_turbo_b = max(1, min(b_up_s, b_dn_s))
                eff_block_chunk = max(1, min(ch_up_s, ch_dn_s))
                used_batch_size = eff_turbo_b
                used_block_chunk = eff_block_chunk
                healer = BlackwellTurboVoronoiHealer(
                    TurboVoronoiConfig(
                        batch_size=eff_turbo_b,
                        block_chunk_size=eff_block_chunk,
                        num_passes=n_passes,
                        enable_row_scale_polish=True,
                        verify_valid_e8=True,
                        seed=int(seed) + int(compressed.layer_idx) * 131,
                    )
                )
                for c0 in range(0, len(g_eids), eff_turbo_b):
                    chunk_eids = g_eids[c0 : c0 + eff_turbo_b]
                    b_cnt = len(chunk_eids)

                    # Compute exact teacher SwiGLU outputs for all B experts in ONE batched GEMM pass!
                    w_up_b = torch.stack(
                        [get_exp("up_proj", eid).detach().to(device=dev, dtype=torch.float32) for eid in chunk_eids],
                        dim=0,
                    )
                    w_dn_b = torch.stack(
                        [get_exp("down_proj", eid).detach().to(device=dev, dtype=torch.float32) for eid in chunk_eids],
                        dim=0,
                    )
                    d_ff_b, d_in_b = int(w_up_b.shape[1]), int(w_up_b.shape[2])
                    u_tr_r = (x_tr @ w_up_b.reshape(b_cnt * d_ff_b, d_in_b).t()).view(t_tr_n, b_cnt, d_ff_b).transpose(0, 1)
                    u_va_r = (x_va @ w_up_b.reshape(b_cnt * d_ff_b, d_in_b).t()).view(t_va_n, b_cnt, d_ff_b).transpose(0, 1)
                    del w_up_b
                    if has_gate_proj:
                        w_gt_b = torch.stack(
                            [get_exp("gate_proj", eid).detach().to(device=dev, dtype=torch.float32) for eid in chunk_eids],
                            dim=0,
                        )
                        g_tr_r = (x_tr @ w_gt_b.reshape(b_cnt * d_ff_b, d_in_b).t()).view(t_tr_n, b_cnt, d_ff_b).transpose(0, 1)
                        g_va_r = (x_va @ w_gt_b.reshape(b_cnt * d_ff_b, d_in_b).t()).view(t_va_n, b_cnt, d_ff_b).transpose(0, 1)
                        del w_gt_b
                        h_tr_r = F.silu(g_tr_r) * u_tr_r
                        h_va_r = F.silu(g_va_r) * u_va_r
                        del g_tr_r, g_va_r
                    else:
                        h_tr_r = F.silu(u_tr_r)
                        h_va_r = F.silu(u_va_r)
                    del u_tr_r, u_va_r
                    y_tr_ref = torch.bmm(h_tr_r, w_dn_b.transpose(1, 2)).contiguous()
                    y_va_ref = torch.bmm(h_va_r, w_dn_b.transpose(1, 2)).contiguous()
                    del w_dn_b, h_tr_r, h_va_r

                    if train_target_transform is not None:
                        y_tr_ref = torch.stack(
                            [
                                train_target_transform(x_tr, y_tr_ref[bi]).detach().to(device=dev, dtype=torch.float32)
                                for bi in range(b_cnt)
                            ],
                            dim=0,
                        ).contiguous()
                    if val_target_transform is not None:
                        y_va_ref = torch.stack(
                            [
                                val_target_transform(x_va, y_va_ref[bi]).detach().to(device=dev, dtype=torch.float32)
                                for bi in range(b_cnt)
                            ],
                            dim=0,
                        ).contiguous()

                    # Resolve chunk packages + optional shared-basis bases, staging strictly this B-chunk onto `dev`
                    base_up_b: torch.Tensor | None = None
                    base_dn_b: torch.Tensor | None = None
                    base_gt_b: torch.Tensor | None = None
                    staged_chunk: list[tuple[PackedE8Weight, torch.device]] = []
                    tans_orig_devs: list[torch.device] = []

                    if tier_kind == "warm":
                        up_pkgs_b = [compressed.warm_up[eid] for eid in chunk_eids]
                        dn_pkgs_b = [compressed.warm_down[eid] for eid in chunk_eids]
                        gt_pkgs_b = [compressed.warm_gate[eid] for eid in chunk_eids] if has_gate_proj else None
                    elif tier_kind == "cold_shared":
                        assert cold_shared_groups is not None
                        gu, gd, gg = cold_shared_groups
                        up_pkgs_b = [gu.experts[eid].residual_e8 for eid in chunk_eids]
                        dn_pkgs_b = [gd.experts[eid].residual_e8 for eid in chunk_eids]
                        gt_pkgs_b = [gg.experts[eid].residual_e8 for eid in chunk_eids] if gg is not None else None
                        base_up_b = _shared_base_batch("up", gu, chunk_eids)
                        base_dn_b = _shared_base_batch("down", gd, chunk_eids)
                        base_gt_b = _shared_base_batch("gate", gg, chunk_eids) if gg is not None else None
                    elif tier_kind == "cold_direct":
                        assert isinstance(compressed.cold_e8_up, dict) and isinstance(compressed.cold_e8_down, dict)
                        up_pkgs_b = [compressed.cold_e8_up[eid] for eid in chunk_eids]
                        dn_pkgs_b = [compressed.cold_e8_down[eid] for eid in chunk_eids]
                        gt_pkgs_b = (
                            [compressed.cold_e8_gate[eid] for eid in chunk_eids]
                            if isinstance(compressed.cold_e8_gate, dict)
                            else None
                        )
                    else:
                        assert tier_kind == "cold_tans" and cold_tans_groups is not None
                        gu, gd, gg = cold_tans_groups
                        up_pkgs_b = []
                        dn_pkgs_b = []
                        gt_pkgs_b = [] if gg is not None else None
                        for eid in chunk_eids:
                            t_u = gu.experts[eid].residual_tans_e8
                            t_d = gd.experts[eid].residual_tans_e8
                            tans_orig_devs.append(t_u.tans_stream.bitstream_i32.device)
                            up_pkgs_b.append(_restore_packed_e8_from_tans(t_u))
                            dn_pkgs_b.append(_restore_packed_e8_from_tans(t_d))
                            if gg is not None and gt_pkgs_b is not None:
                                gt_pkgs_b.append(_restore_packed_e8_from_tans(gg.experts[eid].residual_tans_e8))
                        base_up_b = _shared_base_batch("up", gu, chunk_eids)
                        base_dn_b = _shared_base_batch("down", gd, chunk_eids)
                        base_gt_b = _shared_base_batch("gate", gg, chunk_eids) if gg is not None else None

                    for p_list in (up_pkgs_b, dn_pkgs_b, gt_pkgs_b):
                        if p_list is not None:
                            for p_st in p_list:
                                if isinstance(p_st, PackedE8Weight):
                                    staged_chunk.append((p_st, _move_packed_e8_device_inplace(p_st, dev)))

                    try:
                        _, _, _, rep_b = healer.heal_swiglu_experts_batch(
                            up_pkgs_b,
                            dn_pkgs_b,
                            x_tr,
                            gate_pkgs=gt_pkgs_b,
                            y_ref_train=y_tr_ref,
                            y_ref_val=y_va_ref,
                            x_val=x_va,
                            base_up=base_up_b,
                            base_down=base_dn_b,
                            base_gate=base_gt_b,
                            inplace=True,
                        )
                        flips_candidate += int(rep_b.total_flips_accepted)
                        experts_accepted_total += int(rep_b.experts_accepted)
                        val_rejections += int(rep_b.experts_rolled_back)
                        all_valid_e8 = all_valid_e8 and bool(rep_b.all_valid_e8_points)

                        if tier_kind == "cold_tans" and int(rep_b.experts_accepted) > 0:
                            assert cold_tans_groups is not None
                            gu, gd, gg = cold_tans_groups
                            acc_bis = [bi for bi, ok_i in enumerate(rep_b.per_expert_accepted) if ok_i]
                            if turbo_codec and tans_encoder_batch_fn is None:
                                from qwen_learning.blackwell_turbo_e8_codec import (  # noqa: PLC0415
                                    compress_e8_weights_batch_with_turbo_tans,
                                )
                                tans_encoder_batch_fn = compress_e8_weights_batch_with_turbo_tans

                            def _encode_tans_list(pkgs_in: list[PackedE8Weight]) -> list[PackedTANSE8Weight]:
                                if tans_encoder_batch_fn is not None:
                                    return list(tans_encoder_batch_fn(pkgs_in))
                                return [compress_e8_weight_with_tans(p) for p in pkgs_in]

                            new_u_list = _encode_tans_list([up_pkgs_b[bi] for bi in acc_bis])
                            new_d_list = _encode_tans_list([dn_pkgs_b[bi] for bi in acc_bis])
                            new_g_list = (
                                _encode_tans_list([gt_pkgs_b[bi] for bi in acc_bis])
                                if (gg is not None and gt_pkgs_b is not None)
                                else None
                            )
                            for pos_a, bi in enumerate(acc_bis):
                                eid_a = chunk_eids[bi]
                                orig_d = tans_orig_devs[bi]
                                nu = _offload_to_cpu(new_u_list[pos_a]) if orig_d.type == "cpu" else new_u_list[pos_a]
                                nd = _offload_to_cpu(new_d_list[pos_a]) if orig_d.type == "cpu" else new_d_list[pos_a]
                                gu.experts[eid_a].residual_tans_e8 = nu
                                gd.experts[eid_a].residual_tans_e8 = nd
                                if gg is not None and new_g_list is not None:
                                    ng = _offload_to_cpu(new_g_list[pos_a]) if orig_d.type == "cpu" else new_g_list[pos_a]
                                    gg.experts[eid_a].residual_tans_e8 = ng
                    finally:
                        if tier_kind != "cold_tans":
                            for p_st, orig_d in staged_chunk:
                                _move_packed_e8_device_inplace(p_st, orig_d)
                    del y_tr_ref, y_va_ref, base_up_b, base_dn_b, base_gt_b, up_pkgs_b, dn_pkgs_b, gt_pkgs_b, staged_chunk
                    gc.collect()
                    if dev.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # Refresh `PackedColdTANSE8MoEGroup` byte accounting after accepted tANS re-encodes
            if cold_tans_groups is not None:
                for grp_t in cold_tans_groups:
                    if grp_t is not None:
                        per_e_b = sum(pe.per_expert_bytes for pe in grp_t.experts.values())
                        tot_b = int(grp_t.shared_overhead_bytes) + int(per_e_b)
                        n_w = max(1, len(grp_t.experts) * int(grp_t.shape[0]) * int(grp_t.shape[1]))
                        grp_t.total_packed_bytes = tot_b
                        grp_t.effective_bits_per_weight = round(8.0 * float(tot_b) / float(n_w), 4)
                        grp_t.compression_vs_bf16_x = round(float(grp_t.bf16_bytes) / max(1.0, float(tot_b)), 3)
    else:
        # Legacy Wave 29B per-expert fallback (only when `--no-turbo-voronoi` is explicitly requested!)
        E8Lin = get_e8_quantized_linear_class()
        flipper = DiscreteE8VoronoiFlipper(
            VoronoiFlipConfig(
                grad_mode="mezo" if heal_mode == "mezo" else "exact",
                num_rounds=1,
                curvature_scale=1.35,
                hessian_damping=0.03,
                min_delta_kl=1e-8,
                seed=int(seed) + int(compressed.layer_idx) * 131,
            )
        )

        # Precompute routed validation layer state once on `dev` (O(1) incremental updates per expert, zero `x_eval` leakage!)
        with torch.no_grad():
            rg_dev = compressed.router_gate_bf16.detach().to(device=dev, dtype=torch.float32)
            va_probs = F.softmax(F.linear(x_va, rg_dev), dim=-1)
            va_sv, va_si = torch.topk(va_probs, k=k_cap, dim=-1, sorted=True)
            va_sw = va_sv / va_sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            va_t_ids, va_sl_ids = torch.nonzero(va_sw > 0.0, as_tuple=True)
            va_e_flat = va_si[va_t_ids, va_sl_ids]
            va_w_flat = va_sw[va_t_ids, va_sl_ids]
            va_routes_by_eid: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for eid_u in torch.unique(va_e_flat).tolist():
                sel_v = va_e_flat == eid_u
                va_routes_by_eid[int(eid_u)] = (va_t_ids[sel_v], va_w_flat[sel_v].unsqueeze(-1))

            y_va_layer_ref = torch.zeros_like(x_va)
            for eid_u, (t_s, w_s) in va_routes_by_eid.items():
                x_es = x_va.index_select(0, t_s)
                w_u_r = get_exp("up_proj", eid_u).detach().to(device=dev, dtype=torch.float32)
                w_d_r = get_exp("down_proj", eid_u).detach().to(device=dev, dtype=torch.float32)
                if has_gate_proj:
                    w_g_r = get_exp("gate_proj", eid_u).detach().to(device=dev, dtype=torch.float32)
                    h_es = F.silu(F.linear(x_es, w_g_r)) * F.linear(x_es, w_u_r)
                    del w_g_r
                else:
                    h_es = F.silu(F.linear(x_es, w_u_r))
                y_va_layer_ref.index_add_(0, t_s, F.linear(h_es, w_d_r) * w_s)
                del w_u_r, w_d_r, h_es
            if val_target_transform is not None:
                y_va_layer_ref = val_target_transform(x_va, y_va_layer_ref).detach().to(device=dev, dtype=torch.float32)
            y_va_layer_cur_cmp, _ = compressed.forward_moe(x_va_cmp, router=None, top_k=k_cap)
            y_va_layer_cur = y_va_layer_cur_cmp.detach().to(device=dev, dtype=torch.float32)
            del y_va_layer_cur_cmp
            va_layer_valid = bool(torch.isfinite(y_va_layer_ref).all().item()) and bool(torch.isfinite(y_va_layer_cur).all().item())
            va_layer_mse_cur = float((y_va_layer_cur - y_va_layer_ref).pow(2).mean().item()) if va_layer_valid else float("inf")
            va_layer_cos_cur = _cosine_flat(y_va_layer_cur, y_va_layer_ref) if va_layer_valid else -1.0

        d_out_layer = int(x_tr.shape[1])

        with torch.no_grad():
            for tier_kind, eid in expert_specs:
                if not va_layer_valid:
                    val_rejections += 1
                    continue
                w_up_t = get_exp("up_proj", eid).detach().to(device=dev, dtype=torch.float32)
                w_dn_t = get_exp("down_proj", eid).detach().to(device=dev, dtype=torch.float32)
                w_gt_t = get_exp("gate_proj", eid).detach().to(device=dev, dtype=torch.float32) if has_gate_proj else None

                def _swiglu_eval(
                    x_in: torch.Tensor,
                    wu: torch.Tensor,
                    wg: torch.Tensor | None,
                    wd: torch.Tensor,
                ) -> torch.Tensor:
                    if wg is not None:
                        return F.linear(F.silu(F.linear(x_in, wg)) * F.linear(x_in, wu), wd)
                    return F.linear(F.silu(F.linear(x_in, wu)), wd)

                y_tr_ref = _swiglu_eval(x_tr, w_up_t, w_gt_t, w_dn_t)
                y_va_ref = _swiglu_eval(x_va, w_up_t, w_gt_t, w_dn_t)
                if train_target_transform is not None:
                    y_tr_ref = train_target_transform(x_tr, y_tr_ref).detach().to(device=dev, dtype=torch.float32)
                if val_target_transform is not None:
                    y_va_ref = val_target_transform(x_va, y_va_ref).detach().to(device=dev, dtype=torch.float32)

                if not (bool(torch.isfinite(y_tr_ref).all().item()) and bool(torch.isfinite(y_va_ref).all().item())):
                    val_rejections += 1
                    del w_up_t, w_dn_t, w_gt_t, y_tr_ref, y_va_ref
                    continue

                # Resolve (pkg, base_w) for this expert's up, down, gate projections
                base_up: torch.Tensor | None = None
                base_dn: torch.Tensor | None = None
                base_gt: torch.Tensor | None = None
                if tier_kind == "warm":
                    pkg_up = compressed.warm_up.get(eid)
                    pkg_dn = compressed.warm_down.get(eid)
                    pkg_gt = compressed.warm_gate.get(eid) if has_gate_proj else None
                elif tier_kind == "cold_shared":
                    assert cold_shared_groups is not None
                    grp_u, grp_d, grp_g = cold_shared_groups
                    pkg_up = grp_u.experts[eid].residual_e8
                    pkg_dn = grp_d.experts[eid].residual_e8
                    pkg_gt = grp_g.experts[eid].residual_e8 if grp_g is not None else None
                    base_up = _shared_base_for_expert("up", grp_u, eid)
                    base_dn = _shared_base_for_expert("down", grp_d, eid)
                    base_gt = _shared_base_for_expert("gate", grp_g, eid) if grp_g is not None else None
                else:
                    assert isinstance(compressed.cold_e8_up, dict) and isinstance(compressed.cold_e8_down, dict)
                    pkg_up = compressed.cold_e8_up.get(eid)
                    pkg_dn = compressed.cold_e8_down.get(eid)
                    pkg_gt = compressed.cold_e8_gate.get(eid) if isinstance(compressed.cold_e8_gate, dict) else None

                # Stage strictly this single expert's PackedE8Weights onto `dev` (O(1) GPU memory!)
                staged_pkgs: list[tuple[PackedE8Weight, torch.device]] = []
                for p_stage in (pkg_up, pkg_dn, pkg_gt):
                    if isinstance(p_stage, PackedE8Weight):
                        staged_pkgs.append((p_stage, _move_packed_e8_device_inplace(p_stage, dev)))

                expert_flips_acc = 0
                expert_pol_acc = False
                try:
                    def _rec_one(pkg_x: Any, base_x: torch.Tensor | None) -> torch.Tensor:
                        if isinstance(pkg_x, PackedE8Weight):
                            w_e = ActivationWeightedE8Compressor.dequantize(pkg_x).detach().to(device=dev, dtype=torch.float32)
                            return (base_x + w_e) if base_x is not None else w_e
                        return ActivationWeightedHessianSVDTower.reconstruct(pkg_x).detach().to(device=dev, dtype=torch.float32)

                    def _eval_expert_out(x_b: torch.Tensor) -> torch.Tensor:
                        ru_ = _rec_one(pkg_up, base_up)
                        rd_ = _rec_one(pkg_dn, base_dn)
                        rg_ = _rec_one(pkg_gt, base_gt) if pkg_gt is not None else None
                        return _swiglu_eval(x_b, ru_, rg_, rd_)

                    def _eval_expert_metrics(x_b: torch.Tensor, y_r: torch.Tensor) -> tuple[float, float]:
                        yp_ = _eval_expert_out(x_b)
                        if not bool(torch.isfinite(yp_).all().item()):
                            return float("inf"), -1.0
                        return float((yp_ - y_r).pow(2).mean().item()), _cosine_flat(yp_, y_r)

                    route_va = va_routes_by_eid.get(eid)

                    def _accept_on_val(
                        va_m0: float,
                        va_c0: float,
                        y_va_e_before: torch.Tensor | None,
                    ) -> bool:
                        nonlocal y_va_layer_cur, va_layer_mse_cur, va_layer_cos_cur
                        va_m, va_c = _eval_expert_metrics(x_va, y_va_ref)
                        if not (math.isfinite(va_m) and math.isfinite(va_c) and va_m < va_m0 * 0.9985 and va_c >= va_c0):
                            return False
                        if route_va is not None and y_va_e_before is not None:
                            t_s, w_s = route_va
                            y_va_e_after = _eval_expert_out(x_va.index_select(0, t_s))
                            y_cand = y_va_layer_cur.clone()
                            y_cand.index_add_(0, t_s, (y_va_e_after - y_va_e_before) * w_s)
                            lm = float((y_cand - y_va_layer_ref).pow(2).mean().item())
                            lc = _cosine_flat(y_cand, y_va_layer_ref)
                            if not (math.isfinite(lm) and math.isfinite(lc) and lm <= va_layer_mse_cur * 1.005):
                                return False
                            y_va_layer_cur = y_cand
                            va_layer_mse_cur = lm
                            va_layer_cos_cur = lc
                        return True

                    y_scale = max(1e-12, float(y_tr_ref.pow(2).mean().item()))
                    proj_order: list[tuple[str, Any, torch.Tensor | None]] = [("down", pkg_dn, base_dn), ("up", pkg_up, base_up)]
                    if pkg_gt is not None:
                        proj_order.append(("gate", pkg_gt, base_gt))

                    for pass_idx in range(n_passes):
                        for p_idx, (pname, pkg_p, base_p) in enumerate(proj_order):
                            if not _is_voronoi_healable_e8_pkg(pkg_p):
                                continue
                            ru = _rec_one(pkg_up, base_up)
                            rd = _rec_one(pkg_dn, base_dn)
                            rg = _rec_one(pkg_gt, base_gt) if pkg_gt is not None else None

                            u_pre = F.linear(x_tr, ru)
                            if rg is not None:
                                g_pre = F.linear(x_tr, rg)
                                sg = F.silu(g_pre)
                                hq = sg * u_pre
                            else:
                                g_pre = None
                                sg = None
                                hq = F.silu(u_pre)
                            y_cur = F.linear(hq, rd)
                            n_tr = float(x_tr.shape[0])
                            inv_norm = 1.0 / (n_tr * float(d_out_layer) * y_scale)
                            e_y = (y_cur - y_tr_ref) * inv_norm

                            if heal_mode == "mezo" and pname != "down":
                                x_in = x_tr
                                m_out, n_in = int(pkg_p.orig_shape[0]), int(pkg_p.orig_shape[1])
                                _, _, vh_x = torch.linalg.svd(x_in.float(), full_matrices=False)
                                kr = max(1, min(16, int(vh_x.shape[0])))
                                vb = vh_x[:kr, :]
                                w_cur_full = ru if pname == "up" else rg
                                assert w_cur_full is not None
                                grad_w = torch.zeros((m_out, n_in), device=dev, dtype=torch.float32)
                                curv_acc = 0.0
                                eps = 2e-3
                                l0 = 0.5 * float((y_cur - y_tr_ref).pow(2).mean().item()) / y_scale
                                gen_m = torch.Generator(device="cpu").manual_seed(
                                    int(seed) + int(compressed.layer_idx) * 1009 + eid * 31 + pass_idx * 7 + p_idx
                                )
                                n_probes = 32
                                inv_sqrt_kr = 1.0 / math.sqrt(float(kr))
                                for _ in range(n_probes):
                                    ur = (torch.randint(0, 2, (m_out,), generator=gen_m).float() * 2.0 - 1.0).to(device=dev)
                                    cr = (torch.randint(0, 2, (kr,), generator=gen_m).float() * 2.0 - 1.0).to(device=dev)
                                    v_dir = (cr @ vb) * inv_sqrt_kr
                                    z_mat = torch.outer(ur, v_dir)
                                    if pname == "up":
                                        hp = (sg * F.linear(x_tr, w_cur_full + eps * z_mat)) if sg is not None else F.silu(F.linear(x_tr, w_cur_full + eps * z_mat))
                                        hm = (sg * F.linear(x_tr, w_cur_full - eps * z_mat)) if sg is not None else F.silu(F.linear(x_tr, w_cur_full - eps * z_mat))
                                    else:
                                        hp = F.silu(F.linear(x_tr, w_cur_full + eps * z_mat)) * u_pre
                                        hm = F.silu(F.linear(x_tr, w_cur_full - eps * z_mat)) * u_pre
                                    lp = 0.5 * float((F.linear(hp, rd) - y_tr_ref).pow(2).mean().item()) / y_scale
                                    lm = 0.5 * float((F.linear(hm, rd) - y_tr_ref).pow(2).mean().item()) / y_scale
                                    grad_w.add_(z_mat, alpha=((lp - lm) / (2.0 * eps)) / float(n_probes))
                                    curv_acc += max(0.0, (lp - 2.0 * l0 + lm) / (eps * eps)) / float(n_probes)
                                x_e = float((x_in.float() @ vb.t()).pow(2).sum(dim=-1).mean().clamp_min(1e-6).item()) / float(kr)
                                s_diag = torch.full((m_out,), max(1e-4, curv_acc / max(1e-6, float(m_out) * x_e)), device=dev, dtype=torch.float64)
                            elif pname == "down":
                                grad_w = e_y.t() @ hq
                                x_in = hq
                                s_diag = torch.full((d_out_layer,), 1.0 / (float(d_out_layer) * y_scale), device=dev, dtype=torch.float64)
                            elif pname == "up":
                                g_h = e_y @ rd
                                dn_col_sq = rd.to(torch.float64).pow(2).sum(dim=0)
                                if sg is not None:
                                    g_u = g_h * sg
                                    s_diag = (sg.to(torch.float64).pow(2).mean(dim=0) * dn_col_sq / (float(d_out_layer) * y_scale)).clamp_min(1e-8)
                                else:
                                    sig_u = torch.sigmoid(u_pre)
                                    dsilu_u = sig_u * (1.0 + u_pre * (1.0 - sig_u))
                                    g_u = g_h * dsilu_u
                                    s_diag = (dsilu_u.to(torch.float64).pow(2).mean(dim=0) * dn_col_sq / (float(d_out_layer) * y_scale)).clamp_min(1e-8)
                                grad_w = g_u.t() @ x_tr
                                x_in = x_tr
                            else:
                                assert g_pre is not None
                                g_h = e_y @ rd
                                sig_g = torch.sigmoid(g_pre)
                                dsilu_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                                g_g = g_h * u_pre * dsilu_g
                                grad_w = g_g.t() @ x_tr
                                x_in = x_tr
                                dn_col_sq = rd.to(torch.float64).pow(2).sum(dim=0)
                                s_diag = ((u_pre * dsilu_g).to(torch.float64).pow(2).mean(dim=0) * dn_col_sq / (float(d_out_layer) * y_scale)).clamp_min(1e-8)

                            lin = E8Lin(pkg=pkg_p)
                            st0 = unpack_e8_lattice_state(pkg_p)
                            orig_codes = st0["idx"] if str(pkg_p.mode) == "e8_1bit" else st0["k_mod"]
                            snap_p = lin.snapshot_lattice_state()
                            if str(pkg_p.mode) == "e8_1bit":
                                full_c, flips = flipper._propose_layer_flips_shell256(lin, grad_w, x_in, s_diag)
                            else:
                                full_c, flips = flipper._propose_layer_flips_voronoi(lin, grad_w, x_in, s_diag)
                            if not flips:
                                continue

                            tr_m0, _ = _eval_expert_metrics(x_tr, y_tr_ref)
                            va_m0, va_c0 = _eval_expert_metrics(x_va, y_va_ref)
                            y_va_e_before = _eval_expert_out(x_va.index_select(0, route_va[0])) if route_va is not None else None
                            best_c = None
                            best_cnt = 0
                            best_tr = tr_m0
                            for frac in (1.0, 0.5, 0.25, 0.125, 0.05):
                                cnt = max(1, int(round(len(flips) * frac)))
                                cand = (
                                    full_c
                                    if cnt == len(flips)
                                    else flipper._apply_partial_flips(orig_codes, flips, cnt, str(pkg_p.mode))
                                )
                                repack_e8_lattice_codes(pkg_p, cand)
                                tr_m, _ = _eval_expert_metrics(x_tr, y_tr_ref)
                                if tr_m < best_tr - 1e-12:
                                    best_tr = tr_m
                                    best_c = cand
                                    best_cnt = cnt
                                    if frac == 1.0:
                                        break
                            if best_c is None:
                                lin.restore_lattice_state(snap_p)
                                continue
                            repack_e8_lattice_codes(pkg_p, best_c)
                            if _accept_on_val(va_m0, va_c0, y_va_e_before):
                                flips_candidate += best_cnt
                                expert_flips_acc += best_cnt
                            else:
                                lin.restore_lattice_state(snap_p)
                                val_rejections += 1

                    if heal_mode == "kfac" and _is_voronoi_healable_e8_pkg(pkg_dn):
                        ru = _rec_one(pkg_up, base_up)
                        rg = _rec_one(pkg_gt, base_gt) if pkg_gt is not None else None
                        hq = (F.silu(F.linear(x_tr, rg)) * F.linear(x_tr, ru)) if rg is not None else F.silu(F.linear(x_tr, ru))
                        va_m0, va_c0 = _eval_expert_metrics(x_va, y_va_ref)
                        y_va_e_before = _eval_expert_out(x_va.index_select(0, route_va[0])) if route_va is not None else None
                        orig_rs = _refit_e8_row_scales_kfac_zero_byte(pkg_dn, hq, y_tr_ref, base_weight=base_dn)
                        if _accept_on_val(va_m0, va_c0, y_va_e_before):
                            expert_pol_acc = True
                        else:
                            pkg_dn.row_scales = orig_rs

                    if expert_flips_acc > 0 or expert_pol_acc:
                        experts_accepted_total += 1

                    if all_valid_e8:
                        for p_chk, _ in staged_pkgs:
                            if str(p_chk.mode) != "e8_1bit":
                                st_chk = unpack_e8_lattice_state(p_chk)
                                if not bool(is_valid_e8_point(st_chk["c_raw"]).all().item()):
                                    all_valid_e8 = False
                                    break
                finally:
                    for p_stage, orig_dev in staged_pkgs:
                        _move_packed_e8_device_inplace(p_stage, orig_dev)

                del w_up_t, w_dn_t, w_gt_t, y_tr_ref, y_va_ref, base_up, base_dn, base_gt

    del cold_w_mean, cold_u_shared, cold_v_shared

    with torch.no_grad():
        # Verify zero-byte storage invariant on all dense E8 pkgs (and bounded entropy delta on cold_tans)
        bytes_after_dense = sum(int(p.total_bytes) for p in all_target_pkgs)
        dense_extra_bytes = bytes_after_dense - bytes_before_dense
        bytes_after_tans = sum(int(grp_t.experts[eid_t].residual_tans_e8.total_bytes) for grp_t, eid_t, _ in tans_target_records)
        tans_byte_delta = bytes_after_tans - bytes_before_tans
        tans_budget_ok = (not tans_target_records) or (
            tans_byte_delta <= max(512, int(0.01 * max(1, bytes_before_tans)))
        )
        extra_bytes_eff = dense_extra_bytes + (max(0, tans_byte_delta) if tans_target_records else 0)

        # Final Layer-Level Strictly Held-Out OOS Monotone Acceptance Gate on unseen `x_eval_cpu`!
        y_eval_after_raw, _ = compressed.forward_moe(x_eval_cmp, router=None, top_k=k_cap)
        y_eval_after = y_eval_after_raw.detach().to(device=y_ref_eval_cpu.device, dtype=torch.float32)
        del y_eval_after_raw
        all_finite_after = bool(torch.isfinite(y_eval_after).all().item())
        oos_mse_after = float((y_eval_after - y_ref_eval_cpu).pow(2).mean().item()) if all_finite_after else float("inf")
        oos_cos_after = _cosine_flat(y_eval_after, y_ref_eval_cpu) if all_finite_after else -1.0
        del y_eval_after

        oos_improved = (
            all_finite_after
            and dense_extra_bytes == 0
            and tans_budget_ok
            and all_valid_e8
            and (
                (oos_mse_after < oos_mse_before - 1e-12 and oos_cos_after >= oos_cos_before - 1e-7)
                or (oos_cos_after > oos_cos_before + 1e-7 and oos_mse_after <= oos_mse_before + 1e-12)
            )
        )

        elapsed_s = round(time.perf_counter() - t_vh0, 3)
        if not oos_improved:
            _restore_full_snapshot()
            reason = (
                f"extra_bytes_nonzero:{dense_extra_bytes}"
                if dense_extra_bytes != 0
                else (
                    f"tans_byte_growth_exceeded:{tans_byte_delta}"
                    if not tans_budget_ok
                    else (
                        "invalid_e8_point_detected"
                        if not all_valid_e8
                        else (
                            "val_gate_rejected_all_flips"
                            if flips_candidate == 0 and val_rejections > 0
                            else f"heldout_oos_not_improved(mse:{oos_mse_before:.6f}->{oos_mse_after:.6f},cos:{oos_cos_before:.6f}->{oos_cos_after:.6f})"
                        )
                    )
                )
            )
            return {
                "enabled": True,
                "mode": str(heal_mode),
                "turbo_voronoi": bool(use_turbo),
                "batch_size_used": int(used_batch_size),
                "block_chunk_used": int(used_block_chunk),
                "device": str(dev),
                "passes": n_passes,
                "flips_accepted": 0,
                "experts_accepted": 0,
                "elapsed_s": elapsed_s,
                "rolled_back": True,
                "rollback_reason": reason,
                "oos_mse_before": round(oos_mse_before, 8),
                "oos_mse_after": round(oos_mse_before, 8),
                "oos_cos_before": round(oos_cos_before, 6),
                "oos_cos_after": round(oos_cos_before, 6),
                "extra_bytes": 0,
                "tans_byte_delta": 0,
                "all_valid_e8_points": True,
            }

        return {
            "enabled": True,
            "mode": str(heal_mode),
            "turbo_voronoi": bool(use_turbo),
            "batch_size_used": int(used_batch_size),
            "block_chunk_used": int(used_block_chunk),
            "device": str(dev),
            "passes": n_passes,
            "flips_accepted": int(flips_candidate),
            "experts_accepted": int(experts_accepted_total),
            "elapsed_s": elapsed_s,
            "rolled_back": False,
            "rollback_reason": "",
            "oos_mse_before": round(oos_mse_before, 8),
            "oos_mse_after": round(oos_mse_after, 8),
            "oos_cos_before": round(oos_cos_before, 6),
            "oos_cos_after": round(oos_cos_after, 6),
            "extra_bytes": int(extra_bytes_eff),
            "tans_byte_delta": int(tans_byte_delta),
            "all_valid_e8_points": True,
        }


def _compress_single_layer_streaming(
    store: StreamingCheckpointStore,
    layout: _LayerLayout,
    compressor: StreamingZeroLossMoECompressor,
    *,
    top_k: int,
    cal_tokens: int,
    hidden_size: int,
    warm_codec: str = "nvfp4_lorc",
    cold_codec: str = "bitnet158",
    cold_e8_mode: str = "e8_1p6bit",
    stack_shared_basis: bool | None = None,
    top_m_hero: int | None = None,
    top_m_warm: int = -1,
    warm_tower_rank: int = 16,
    min_warm_cosine: float | None = None,
    min_cold_cosine: float | None = None,
    min_weight_cosine: float | None = None,
    max_cold_bpw: float | None = None,
    use_ldlq: bool | None = None,
    safe_ldlq_guard: bool = True,
    ldlq_damp_ratio: float = 0.01,
    max_col_scale_ratio: float | None = None,
    heldout_eval_tokens: int = DEFAULT_HELDOUT_EVAL_TOKENS,
    cascade_state: dict[str, Any] | None = None,
    ot_align: bool = False,
    ot_align_method: str = "auto",
    voronoi_heal: bool = False,
    voronoi_heal_passes: int = 2,
    voronoi_heal_mode: str = "zero_byte",
    voronoi_probe_factor: torch.Tensor | None = None,
    external_cal_eval: tuple[torch.Tensor, torch.Tensor] | None = None,
    voronoi_train_target_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    voronoi_val_target_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    attribution_scores: list[float] | None = None,
    lm_head: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
    turbo_codec: bool = True,
    turbo_voronoi: bool = True,
    voronoi_batch_size: int = DEFAULT_VORONOI_BATCH_SIZE,
    voronoi_block_chunk: int = DEFAULT_VORONOI_BLOCK_CHUNK,
    speed_codesign: str = "off",
    model_type: str = "",
    device: str | torch.device = "cpu",
    max_fused_cache_bytes: int | None = None,
    verbose: bool = False,
    layer_seq: int = 1,
    total_layers: int = 1,
) -> tuple[CompressedMoELayer, dict[str, torch.Tensor], int]:
    """Compress ONE HF layer strictly O(1)-expert resident and enforce all fail-closed held-out OOS gates.

    Returns `(compressed_layer, passthrough_tensors, peak_tensor_bytes_for_layer)`.
    """
    t0 = time.perf_counter()
    if (lm_head is None) != (target_ids is None):
        raise ValueError("lm_head and target_ids must both be provided together for PPL gating")
    if str(speed_codesign) not in SPEED_CODESIGN_MODES:
        raise ValueError(f"Unsupported speed_codesign {speed_codesign!r}; expected one of {SPEED_CODESIGN_MODES}")
    compute_device = resolve_compression_device(device)
    offload_gpu = compute_device.type != "cpu"

    peak_tensor_bytes = 0
    _active_reader_ref: list[Any] = [None]

    def _track_bytes(live_bytes: int) -> None:
        nonlocal peak_tensor_bytes
        rdr = _active_reader_ref[0]
        cached_b = int(rdr.cached_bytes()) if rdr is not None else 0
        total_live = int(live_bytes) + cached_b
        if total_live > peak_tensor_bytes:
            peak_tensor_bytes = total_live

    passthrough: dict[str, torch.Tensor] = {}
    passthrough_bytes = 0
    for pt_key in layout.passthrough_keys:
        t = store.get_tensor(pt_key)
        passthrough[pt_key] = t
        passthrough_bytes += int(t.numel() * t.element_size())

    is_moe = layout.expert_layout != "none" and layout.router_key is not None
    if is_moe:
        assert layout.router_key is not None
        router_gate_cpu = store.get_tensor(layout.router_key).detach().to(torch.float32)
        router_gate = router_gate_cpu.to(device=compute_device) if offload_gpu else router_gate_cpu
        n_exp, d_model = int(router_gate_cpu.shape[0]), int(router_gate_cpu.shape[1])
    else:
        router_gate_cpu = torch.empty((0, hidden_size), dtype=torch.float32)
        router_gate = router_gate_cpu
        n_exp, d_model = 0, hidden_size

    # Wave 36A: Strictly lazy import of Blackwell Speed Co-Design primitives ONLY when `--speed-codesign != off`!
    sc_active = str(speed_codesign) != "off"
    sc_bp: Any = None
    sc_fold_norm_fn: Any = None
    sc_fold_rot_fn: Any = None
    sc_gauge_fn: Any = None
    sc_coact_fn: Any = None
    sc_l2_fn: Any = None
    sc_sp24_fn: Any = None
    sc_rmsnorm_folded_count = 0
    sc_rmsnorm_fold_max_err = 0.0
    sc_rotation_pairs_folded = 0
    sc_rotation_ortho_max_err = 0.0
    sc_swiglu_gauge_balanced = 0
    sc_sp24_accepted = 0
    sc_sp24_kept_dense = 0
    sc_sp24_accepted_cos_list: list[float] = []
    sc_l2_res: Any = None
    sc_moe_gamma_cpu: torch.Tensor | None = None
    sc_moe_gamma_dev: torch.Tensor | None = None
    sc_folded_backbone_cache: dict[str, torch.Tensor] = {}

    if sc_active:
        from qwen_learning.blackwell_speed_codesign_compressor import (  # noqa: PLC0415
            apply_blackwell_24_sparsity_with_recovery,
            balance_swiglu_quantization_gauge,
            build_coactivation_matrix,
            fold_orthogonal_rotation_pair,
            fold_rmsnorm_into_linear_group,
            get_blackwell_compression_blueprint,
            optimize_expert_l2_locality,
        )
        sc_target_bp = "rtx5090_sm120a" if str(speed_codesign) == "rtx5090" else "spark_sm121a"
        sc_bp = get_blackwell_compression_blueprint(sc_target_bp)
        sc_fold_norm_fn = fold_rmsnorm_into_linear_group
        sc_fold_rot_fn = fold_orthogonal_rotation_pair
        sc_gauge_fn = balance_swiglu_quantization_gauge
        sc_coact_fn = build_coactivation_matrix
        sc_l2_fn = optimize_expert_l2_locality
        sc_sp24_fn = apply_blackwell_24_sparsity_with_recovery

        # Detect Qwen4/Gemma unit-offset (`1 + w`) vs standard (`w`) RMSNorm convention
        sc_qwen4_norm_offset = any(tok in str(model_type).lower() for tok in ("qwen4", "qwen3_5", "gemma"))

        # Wave 36A Pillar 1A: Exact paired orthogonal rotation folding on any direct residual-free linear pairs
        # (e.g. MLA `q_a_proj`->`q_b_proj`, `kv_a_proj`->`kv_b_proj`) with `< 1e-12` error & 0 runtime FWHT ops!
        bb_set = set(layout.backbone_keys)
        for bk_a in layout.backbone_keys:
            if "_a_proj.weight" not in bk_a:
                continue
            bk_b = bk_a.replace("_a_proj.weight", "_b_proj.weight")
            if bk_b not in bb_set or bk_a in sc_folded_backbone_cache or bk_b in sc_folded_backbone_cache:
                continue
            w_a_raw = store.get_tensor(bk_a)
            w_b_raw = store.get_tensor(bk_b)
            if w_a_raw.ndim == 2 and w_b_raw.ndim == 2 and int(w_b_raw.shape[1]) == int(w_a_raw.shape[0]):
                rot_res = sc_fold_rot_fn(
                    w_b_raw,
                    w_a_raw,
                    kind="hadamard",
                    seed=compressor.seed + 3601 + layout.layer_idx * 17 + sc_rotation_pairs_folded,
                )
                sc_folded_backbone_cache[bk_b] = rot_res.w_left_folded
                sc_folded_backbone_cache[bk_a] = rot_res.w_right_folded
                sc_rotation_pairs_folded += 1
                sc_rotation_ortho_max_err = max(sc_rotation_ortho_max_err, float(rot_res.orthogonality_max_err))
                del w_a_raw, w_b_raw

    eff_top_m_hero = compressor.top_m_hero if top_m_hero is None else max(0, int(top_m_hero))
    opts = _resolve_codec_options(
        cold_codec=cold_codec,
        warm_codec=warm_codec,
        stack_shared_basis=stack_shared_basis,
        top_m_hero=eff_top_m_hero,
        top_m_warm=top_m_warm,
        num_experts=n_exp,
        min_warm_cosine=min_warm_cosine,
        min_cold_cosine=min_cold_cosine if min_cold_cosine is not None else compressor.min_cold_cosine,
        min_hero_cosine=compressor.min_hero_cosine,
    )
    use_shared = bool(opts["stack_shared_basis"])
    eff_warm_cos_gate = float(opts["min_warm_cosine"])
    eff_cold_cos_gate = float(opts["min_cold_cosine"])

    # Calibration probes `x_cal` + STRICTLY HELD-OUT unseen probes `x_eval` (disjoint seed!)
    ef_active = (
        cascade_state is not None
        and "h_true_cal" in cascade_state
        and int(cascade_state["h_true_cal"].shape[1]) == d_model
    )
    if ef_active:
        assert cascade_state is not None
        x_cal_true_cpu = cascade_state["h_true_cal"].detach().to("cpu", dtype=torch.float32)
        x_cal_cpu = cascade_state["h_hat_cal"].detach().to("cpu", dtype=torch.float32)
        x_eval_true_cpu = cascade_state["h_true_eval"].detach().to("cpu", dtype=torch.float32)
        x_eval_hat_cpu = cascade_state["h_hat_eval"].detach().to("cpu", dtype=torch.float32)
        ef_alpha = float(cascade_state.get("alpha", 0.25))
        ef_gain = float(cascade_state.get("feedback_gain", 0.65))
        ef_ridge = float(cascade_state.get("ridge_frac", 0.05))
    elif external_cal_eval is not None and int(external_cal_eval[0].shape[1]) == d_model:
        x_cal_cpu = external_cal_eval[0].detach().to("cpu", dtype=torch.float32)
        x_cal_true_cpu = x_cal_cpu
        x_eval_true_cpu = external_cal_eval[1].detach().to("cpu", dtype=torch.float32)
        x_eval_hat_cpu = x_eval_true_cpu
        ef_alpha = 0.25
        ef_gain = 0.0
        ef_ridge = 0.05
    elif voronoi_heal and voronoi_probe_factor is not None and int(voronoi_probe_factor.shape[1]) == d_model:
        x_cal_cpu = _sample_subspace_probes(
            voronoi_probe_factor, max(4, int(cal_tokens)), seed=compressor.seed + layout.layer_idx * 97,
        )
        x_cal_true_cpu = x_cal_cpu
        x_eval_true_cpu = _sample_subspace_probes(
            voronoi_probe_factor, max(16, int(heldout_eval_tokens)), seed=compressor.seed + 7_919_000 + layout.layer_idx * 1013,
        )
        x_eval_hat_cpu = x_eval_true_cpu
        ef_alpha = 0.25
        ef_gain = 0.0
        ef_ridge = 0.05
    else:
        gen = torch.Generator(device="cpu").manual_seed(compressor.seed + layout.layer_idx * 97)
        x_cal_cpu = torch.randn((max(4, int(cal_tokens)), d_model), generator=gen, dtype=torch.float32)
        x_cal_true_cpu = x_cal_cpu
        gen_eval = torch.Generator(device="cpu").manual_seed(compressor.seed + 7_919_000 + layout.layer_idx * 1013)
        x_eval_true_cpu = torch.randn((max(16, int(heldout_eval_tokens)), d_model), generator=gen_eval, dtype=torch.float32)
        x_eval_hat_cpu = x_eval_true_cpu
        ef_alpha = 0.25
        ef_gain = 0.0
        ef_ridge = 0.05

    x_cal = x_cal_cpu.to(device=compute_device) if offload_gpu else x_cal_cpu
    x_cal_true = x_cal_true_cpu.to(device=compute_device) if offload_gpu else x_cal_true_cpu
    x_eval = x_eval_true_cpu.to(device=compute_device) if offload_gpu else x_eval_true_cpu
    x_eval_hat = x_eval_hat_cpu.to(device=compute_device) if offload_gpu else x_eval_hat_cpu
    e_prev_cal = (x_cal - x_cal_true) if ef_active else None
    e_prev_eval = (x_eval_hat - x_eval) if ef_active else None
    ef_applied_count = 0

    # 1. Backbone 2D projections (attention, DeltaNet, shared expert, dense MLP) -> Hero NVFP4+SVD
    backbone_packed: dict[str, PackedHessianSVDNVFP4] = {}
    hero_cosines: list[float] = []
    hero_weight_cosines: list[float] = []
    orig_bf16_bytes = passthrough_bytes + (router_gate_cpu.numel() * 2 if is_moe else 0)
    packed_bytes = passthrough_bytes + (router_gate_cpu.numel() * 2 if is_moe else 0)
    dense_res_key: str | None = None
    dense_y_true_cal: torch.Tensor | None = None
    dense_y_cmp_cal: torch.Tensor | None = None
    dense_y_true_eval: torch.Tensor | None = None
    dense_y_cmp_eval: torch.Tensor | None = None
    if ef_active:
        # Prefer explicit residual-writing attention output projections (`o_proj`/`out_proj`) on ANY layer
        # (both Dense & MoE!) so linear residual drift cancellation runs cleanly without nonlinear SwiGLU noise.
        for bk in reversed(layout.backbone_keys):
            _, sh_b, _ = store.get_tensor_info(bk)
            if len(sh_b) == 2 and int(sh_b[0]) == d_model and int(sh_b[1]) == d_model:
                low_bk = bk.lower()
                if any(tok in low_bk for tok in ("o_proj", "out_proj")):
                    dense_res_key = bk
                    break
        if dense_res_key is None and not is_moe:
            for bk in reversed(layout.backbone_keys):
                _, sh_b, _ = store.get_tensor_info(bk)
                if len(sh_b) == 2 and int(sh_b[0]) == d_model and int(sh_b[1]) == d_model:
                    dense_res_key = bk
                    break

    for b_idx, b_key in enumerate(layout.backbone_keys):
        b_w = sc_folded_backbone_cache.pop(b_key) if b_key in sc_folded_backbone_cache else store.get_tensor(b_key)
        orig_bf16_bytes += int(b_w.numel()) * 2
        _track_bytes(packed_bytes + int(b_w.numel() * b_w.element_size()))
        act_for_b = x_cal if int(b_w.shape[1]) == d_model else None
        eval_for_b = x_eval if int(b_w.shape[1]) == d_model else None
        b_w_dev = b_w.to(device=compute_device) if offload_gpu else b_w
        w_fit = b_w_dev
        w_ref_b: torch.Tensor | None = None
        if (
            sc_active
            and sc_bp is not None
            and sc_bp.enable_24_sparsity
            and sc_sp24_fn is not None
            and int(b_w.shape[1]) == d_model
            and (d_model % 4) == 0
            and int(x_cal_cpu.shape[0]) >= 8
            and not (ef_active and b_key == dense_res_key)
        ):
            sp_b = sc_sp24_fn(
                b_w.detach().to("cpu"),
                x_cal_cpu,
                eval_x=x_eval_true_cpu,
                min_oos_cosine=float(sc_bp.sparsity_min_oos_cosine),
            )
            if sp_b.accepted:
                sc_sp24_accepted += 1
                sc_sp24_accepted_cos_list.append(float(sp_b.oos_cosine))
                w_fit = sp_b.weight_out.to(device=compute_device) if offload_gpu else sp_b.weight_out
                w_ref_b = b_w_dev
            else:
                sc_sp24_kept_dense += 1
        if ef_active and b_key == dense_res_key and e_prev_cal is not None and e_prev_eval is not None:
            y_true_b = F.linear(x_cal_true.float(), b_w_dev.float())
            y_tgt_b = y_true_b - (ef_gain / max(1e-6, ef_alpha)) * e_prev_cal
            y_true_be = F.linear(x_eval.float(), b_w_dev.float())
            y_tgt_be = y_true_be - (ef_gain / max(1e-6, ef_alpha)) * e_prev_eval
            w_fit = _solve_wave20b_proximal_ridge_target(
                b_w_dev,
                x_cal,
                y_tgt_b,
                ridge_frac=ef_ridge,
                u_eval=x_eval_hat,
                y_eval_tgt=y_tgt_be,
            )
            w_ref_b = b_w_dev
            ef_applied_count += 1
        pkg = _compress_hero_matrix_bounded(
            compressor,
            w_fit,
            act_for_b,
            eval_activations=eval_for_b,
            w_ref=w_ref_b,
            seed=compressor.seed + layout.layer_idx * 1009 + b_idx,
        )
        if ef_active and b_key == dense_res_key:
            w_rec_b = ActivationWeightedHessianSVDTower.reconstruct(pkg).to(device="cpu", dtype=torch.float32)
            b_w_cpu_f = b_w.detach().to("cpu", dtype=torch.float32)
            dense_y_true_cal = F.linear(x_cal_true_cpu, b_w_cpu_f)
            dense_y_cmp_cal = F.linear(x_cal_cpu, w_rec_b)
            dense_y_true_eval = F.linear(x_eval_true_cpu, b_w_cpu_f)
            dense_y_cmp_eval = F.linear(x_eval_hat_cpu, w_rec_b)
            del w_rec_b, b_w_cpu_f
        if offload_gpu:
            pkg = _offload_to_cpu(pkg)
        backbone_packed[b_key] = pkg
        hero_cosines.append(pkg.activation_output_cosine)
        hero_weight_cosines.append(pkg.weight_cosine)
        packed_bytes += int(pkg.packed_bytes)
        del b_w, b_w_dev, w_fit

    # If an MoE layer has an attention residual projection (`o_proj`), propagate its residual update before MoE!
    if ef_active and is_moe and dense_y_true_cal is not None and dense_y_cmp_cal is not None:
        assert dense_y_true_eval is not None and dense_y_cmp_eval is not None
        x_cal_true_cpu = x_cal_true_cpu + ef_alpha * dense_y_true_cal
        x_cal_cpu = x_cal_cpu + ef_alpha * dense_y_cmp_cal
        x_eval_true_cpu = x_eval_true_cpu + ef_alpha * dense_y_true_eval
        x_eval_hat_cpu = x_eval_hat_cpu + ef_alpha * dense_y_cmp_eval
        x_cal = x_cal_cpu.to(device=compute_device) if offload_gpu else x_cal_cpu
        x_cal_true = x_cal_true_cpu.to(device=compute_device) if offload_gpu else x_cal_true_cpu
        x_eval = x_eval_true_cpu.to(device=compute_device) if offload_gpu else x_eval_true_cpu
        x_eval_hat = x_eval_hat_cpu.to(device=compute_device) if offload_gpu else x_eval_hat_cpu
        e_prev_cal = x_cal - x_cal_true
        e_prev_eval = x_eval_hat - x_eval

    # 2. 3-Tier MoE Experts (strictly O(1) expert resident at a time!)
    hero_ids: list[int] = []
    warm_ids: list[int] = []
    cold_ids: list[int] = []
    hero_up: dict[int, PackedHessianSVDNVFP4] = {}
    hero_down: dict[int, PackedHessianSVDNVFP4] = {}
    hero_gate: dict[int, PackedHessianSVDNVFP4] = {}
    warm_up: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = {}
    warm_down: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = {}
    warm_gate: dict[int, PackedE8Weight | PackedHessianSVDNVFP4] = {}
    cold_up: PackedColdMoEGroup | None = None
    cold_down: PackedColdMoEGroup | None = None
    cold_gate: PackedColdMoEGroup | None = None
    cold_e8_up: Any = None
    cold_e8_down: Any = None
    cold_e8_gate: Any = None
    warm_cosines: list[float] = []
    warm_weight_cosines: list[float] = []
    cold_cosines: list[float] = []
    cold_weight_cosines: list[float] = []
    cold_bpw_vals: list[float] = []
    cold_swiglu_oos_cos: float | None = None
    layer_max_col_scale_ratio = 1.0
    layer_used_ldlq = False
    layer_out_cos = 1.0
    layer_out_drift = 0.0
    layer_out_insample_cos: float | None = None
    cascade_heldout_cos: float | None = None
    cascade_heldout_drift: float | None = None
    cascade_heldout_mse: float | None = None
    ot_align_summary: dict[str, Any] | None = None
    voronoi_summary: dict[str, Any] | None = None
    fused_3d_cache_enabled = False
    layer_turbo_used = False
    layer_turbo_snap_backend: str | None = None
    layer_turbo_tans_backend: str | None = None
    ppl_ref: float | None = None
    ppl_cmp: float | None = None
    ppl_ratio: float | None = None

    if is_moe:
        if layout.expert_layout == "per_expert_2d":
            expected_eids = list(range(n_exp))
            actual_eids = sorted(layout.per_expert_keys.keys())
            if actual_eids != expected_eids:
                raise ValueError(
                    f"Layer {layout.layer_idx} expert IDs mismatch router_gate E={n_exp}: "
                    f"found {len(actual_eids)} experts"
                )
        eff_fused_cache_cap = (
            int(max_fused_cache_bytes)
            if max_fused_cache_bytes is not None
            else min(
                DEFAULT_FUSED_3D_CACHE_MAX_BYTES,
                int(max(0.0, float(compressor.max_ram_gib) * 0.65) * float(1024 ** 3)),
            )
        )
        base_exp_reader = _build_lazy_expert_reader(
            store,
            layout,
            d_model,
            device=compute_device,
            max_fused_cache_bytes=eff_fused_cache_cap,
        )
        _active_reader_ref[0] = base_exp_reader
        fused_3d_cache_enabled = bool(getattr(base_exp_reader, "fused_cache_enabled", False))
        get_exp: Callable[[str, int], torch.Tensor] = base_exp_reader

        # MoE-input probes (divided by folded RMSNorm `gamma` when Wave 36A folds pre-MoE RMSNorm into router+experts)
        x_cal_moe_cpu = x_cal_cpu
        x_cal_true_moe_cpu = x_cal_true_cpu
        x_eval_moe_cpu = x_eval_true_cpu
        x_eval_hat_moe_cpu = x_eval_hat_cpu
        x_cal_moe = x_cal
        x_cal_true_moe = x_cal_true
        x_eval_moe = x_eval
        x_eval_hat_moe = x_eval_hat
        eff_attr_scores = list(attribution_scores) if attribution_scores is not None else None

        if sc_active and sc_bp is not None:
            # Wave 36A Pillar 1B: Exact Pre-MoE RMSNorm-into-Router+Experts Folding (`< 1e-12` FP64 exact, 0 runtime ops!)
            if sc_bp.fold_rmsnorm and sc_fold_norm_fn is not None:
                moe_norm_key: str | None = None
                for pt_k in sorted(passthrough.keys()):
                    low_k = pt_k.lower()
                    if any(
                        tok in low_k
                        for tok in ("post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "mlp_layernorm.weight")
                    ):
                        t_n = passthrough[pt_k]
                        if t_n.ndim == 1 and t_n.is_floating_point() and int(t_n.shape[0]) == d_model:
                            moe_norm_key = pt_k
                            break
                if moe_norm_key is not None:
                    nw_orig = passthrough[moe_norm_key].detach().to("cpu")
                    if bool(torch.isfinite(nw_orig.float()).all().item()):
                        # Auto-verify gamma is non-degenerate (avoid folding zeroed/broken norms)
                        q4_off = sc_qwen4_norm_offset
                        gamma_chk = (1.0 + nw_orig.to(torch.float64)) if q4_off else nw_orig.to(torch.float64)
                        if float(gamma_chk.abs().min().item()) > 1e-3:
                            r_orig_f64 = router_gate_cpu.to(torch.float64)
                            nf_res = sc_fold_norm_fn(
                                nw_orig,
                                {"router": router_gate_cpu},
                                qwen4_unit_offset=q4_off,
                                out_dtype=torch.float32,
                            )
                            r_folded_f64 = r_orig_f64 * gamma_chk.unsqueeze(0)
                            x_unw_f64 = x_eval_true_cpu.to(torch.float64) / gamma_chk.unsqueeze(0)
                            fold_err_f64 = float(
                                (x_unw_f64 @ r_folded_f64.T - x_eval_true_cpu.to(torch.float64) @ r_orig_f64.T).abs().amax().item()
                            )
                            if math.isfinite(fold_err_f64) and fold_err_f64 < 1e-6:
                                passthrough[moe_norm_key] = nf_res.folded_norm_weight.to(
                                    device=passthrough[moe_norm_key].device, dtype=passthrough[moe_norm_key].dtype
                                ).contiguous()
                                router_gate_cpu = nf_res.folded_linear_weights["router"].detach().to("cpu", dtype=torch.float32)
                                router_gate = router_gate_cpu.to(device=compute_device) if offload_gpu else router_gate_cpu
                                sc_moe_gamma_cpu = nf_res.effective_gamma.detach().to("cpu", dtype=torch.float32)
                                sc_moe_gamma_dev = (
                                    sc_moe_gamma_cpu.to(device=compute_device) if offload_gpu else sc_moe_gamma_cpu
                                )
                                inv_g_cpu = (1.0 / sc_moe_gamma_cpu).unsqueeze(0)
                                x_cal_moe_cpu = (x_cal_cpu * inv_g_cpu).contiguous()
                                x_cal_true_moe_cpu = (x_cal_true_cpu * inv_g_cpu).contiguous()
                                x_eval_moe_cpu = (x_eval_true_cpu * inv_g_cpu).contiguous()
                                x_eval_hat_moe_cpu = (x_eval_hat_cpu * inv_g_cpu).contiguous()
                                x_cal_moe = x_cal_moe_cpu.to(device=compute_device) if offload_gpu else x_cal_moe_cpu
                                x_cal_true_moe = x_cal_true_moe_cpu.to(device=compute_device) if offload_gpu else x_cal_true_moe_cpu
                                x_eval_moe = x_eval_moe_cpu.to(device=compute_device) if offload_gpu else x_eval_moe_cpu
                                x_eval_hat_moe = x_eval_hat_moe_cpu.to(device=compute_device) if offload_gpu else x_eval_hat_moe_cpu
                                sc_rmsnorm_folded_count += 1
                                sc_rmsnorm_fold_max_err = max(sc_rmsnorm_fold_max_err, fold_err_f64)

            # Wave 36A Pillar 2: Spectral Co-Activation L2-Cache Expert Ordering (+0 B, 0 ops, 0.0 exact MoE error!)
            sc_l2_perm: list[int] | None = None
            if sc_bp.enable_l2_expert_ordering and sc_coact_fn is not None and sc_l2_fn is not None and n_exp >= 2:
                with torch.no_grad():
                    r_logits_l2 = F.linear(x_cal_moe_cpu.float(), router_gate_cpu.float())
                    r_probs_l2 = F.softmax(r_logits_l2, dim=-1)
                    k_l2 = min(int(top_k), n_exp)
                    if k_l2 >= 2:
                        tk_w, tk_i = torch.topk(r_probs_l2, k=k_l2, dim=-1, sorted=True)
                        coact = sc_coact_fn(tk_i, num_experts=n_exp, topk_weights=tk_w)
                        sc_l2_res = sc_l2_fn(
                            coact,
                            router_weight=router_gate_cpu,
                            l2_window_slots=min(8, max(2, n_exp // 2)),
                        )
                        sc_l2_perm = list(sc_l2_res.permutation)
                        router_gate_cpu = sc_l2_res.permuted_router_weight.detach().to("cpu", dtype=torch.float32)
                        router_gate = router_gate_cpu.to(device=compute_device) if offload_gpu else router_gate_cpu
                        if eff_attr_scores is not None:
                            if len(eff_attr_scores) != n_exp:
                                raise ValueError(
                                    f"Layer {layout.layer_idx} attribution_scores length {len(eff_attr_scores)} != {n_exp}"
                                )
                            eff_attr_scores = [eff_attr_scores[old_i] for old_i in sc_l2_perm]

            # Compose zero-copy lazy expert wrapper: L2 expert slot permutation + exact folded RMSNorm gamma!
            if sc_l2_perm is not None or sc_moe_gamma_dev is not None:
                _perm_map = sc_l2_perm
                _gamma_row = sc_moe_gamma_dev.unsqueeze(0) if sc_moe_gamma_dev is not None else None

                def _get_exp_codesign(proj: str, eid: int) -> torch.Tensor:
                    orig_eid = _perm_map[int(eid)] if _perm_map is not None else int(eid)
                    w_raw = base_exp_reader(proj, orig_eid)
                    if _gamma_row is not None and proj in ("up_proj", "gate_proj"):
                        g_use = _gamma_row.to(device=w_raw.device, dtype=torch.float32)
                        return (w_raw.to(torch.float32) * g_use).to(dtype=w_raw.dtype).contiguous()
                    return w_raw

                get_exp = _get_exp_codesign

        m_hero = int(opts["m_hero"])
        m_warm = int(opts["m_warm"])
        if eff_attr_scores is not None:
            if len(eff_attr_scores) != n_exp:
                raise ValueError(
                    f"Layer {layout.layer_idx} attribution_scores length {len(eff_attr_scores)} != {n_exp}"
                )
            order = sorted(range(n_exp), key=lambda i: (-float(eff_attr_scores[i]), i))
        else:
            norms = torch.linalg.vector_norm(router_gate_cpu, dim=-1)
            order = sorted(range(n_exp), key=lambda i: (-float(norms[i].item()), i))
        hero_ids = order[:m_hero]
        warm_ids = order[m_hero : m_hero + m_warm]
        top_used = set(hero_ids) | set(warm_ids)
        cold_ids = [i for i in range(n_exp) if i not in top_used]

        # 2a. Top-M Hero experts -> Activation-Weighted Hessian SVD + FWHT/NVFP4 (1 expert at a time)
        for pos, eid in enumerate(hero_ids):
            w_up = get_exp("up_proj", eid)
            w_dn = get_exp("down_proj", eid)
            w_gt = get_exp("gate_proj", eid) if layout.has_gate_proj else None
            if sc_active and sc_gauge_fn is not None and w_gt is not None:
                w_gt, w_up, w_dn, _, _ = sc_gauge_fn(w_gt, w_up, w_dn, sort_for_nvfp4_blocks=True)
                sc_swiglu_gauge_balanced += 1
            exp_raw = int(w_up.numel() + w_dn.numel() + (w_gt.numel() if w_gt is not None else 0))
            orig_bf16_bytes += exp_raw * 2
            _track_bytes(packed_bytes + exp_raw * 4)

            w_up_fit = w_up
            w_up_ref: torch.Tensor | None = None
            w_gt_fit = w_gt
            w_gt_ref: torch.Tensor | None = None
            if (
                sc_active
                and sc_bp is not None
                and sc_bp.enable_24_sparsity
                and sc_sp24_fn is not None
                and (d_model % 4) == 0
                and int(x_cal_moe_cpu.shape[0]) >= 8
            ):
                sp_u = sc_sp24_fn(
                    w_up.detach().to("cpu"),
                    x_cal_moe_cpu,
                    eval_x=x_eval_moe_cpu,
                    min_oos_cosine=float(sc_bp.sparsity_min_oos_cosine),
                )
                if sp_u.accepted:
                    sc_sp24_accepted += 1
                    sc_sp24_accepted_cos_list.append(float(sp_u.oos_cosine))
                    w_up_fit = sp_u.weight_out.to(device=compute_device) if offload_gpu else sp_u.weight_out
                    w_up_ref = w_up
                else:
                    sc_sp24_kept_dense += 1
                if w_gt is not None:
                    sp_g = sc_sp24_fn(
                        w_gt.detach().to("cpu"),
                        x_cal_moe_cpu,
                        eval_x=x_eval_moe_cpu,
                        min_oos_cosine=float(sc_bp.sparsity_min_oos_cosine),
                    )
                    if sp_g.accepted:
                        sc_sp24_accepted += 1
                        sc_sp24_accepted_cos_list.append(float(sp_g.oos_cosine))
                        w_gt_fit = sp_g.weight_out.to(device=compute_device) if offload_gpu else sp_g.weight_out
                        w_gt_ref = w_gt
                    else:
                        sc_sp24_kept_dense += 1

            p_up = _compress_hero_matrix_bounded(
                compressor, w_up_fit, x_cal_moe, eval_activations=x_eval_moe, w_ref=w_up_ref,
                seed=compressor.seed + layout.layer_idx * 1009 + 100 + pos * 3,
            )
            if w_gt_fit is not None and w_gt is not None:
                p_gt = _compress_hero_matrix_bounded(
                    compressor, w_gt_fit, x_cal_moe, eval_activations=x_eval_moe, w_ref=w_gt_ref,
                    seed=compressor.seed + layout.layer_idx * 1009 + 100 + pos * 3 + 1,
                )
                h_act_true = F.silu(F.linear(x_cal_true_moe.float(), w_gt.float())) * F.linear(x_cal_true_moe.float(), w_up.float())
                h_eval = F.silu(F.linear(x_eval_moe.float(), w_gt.float())) * F.linear(x_eval_moe.float(), w_up.float())
                if ef_active:
                    w_up_hat = ActivationWeightedHessianSVDTower.reconstruct(p_up).to(device=compute_device, dtype=torch.float32)
                    w_gt_hat = ActivationWeightedHessianSVDTower.reconstruct(p_gt).to(device=compute_device, dtype=torch.float32)
                    h_act = F.silu(F.linear(x_cal_moe.float(), w_gt_hat)) * F.linear(x_cal_moe.float(), w_up_hat)
                    h_eval_q = F.silu(F.linear(x_eval_hat_moe.float(), w_gt_hat)) * F.linear(x_eval_hat_moe.float(), w_up_hat)
                    del w_up_hat, w_gt_hat
                else:
                    h_act = h_act_true
                    h_eval_q = h_eval
                if offload_gpu:
                    p_gt = _offload_to_cpu(p_gt)
                hero_gate[eid] = p_gt
                hero_cosines.append(p_gt.activation_output_cosine)
                hero_weight_cosines.append(p_gt.weight_cosine)
                packed_bytes += int(p_gt.packed_bytes)
            else:
                h_act_true = F.silu(F.linear(x_cal_true_moe.float(), w_up.float()))
                h_eval = F.silu(F.linear(x_eval_moe.float(), w_up.float()))
                if ef_active:
                    w_up_hat = ActivationWeightedHessianSVDTower.reconstruct(p_up).to(device=compute_device, dtype=torch.float32)
                    h_act = F.silu(F.linear(x_cal_moe.float(), w_up_hat))
                    h_eval_q = F.silu(F.linear(x_eval_hat_moe.float(), w_up_hat))
                    del w_up_hat
                else:
                    h_act = h_act_true
                    h_eval_q = h_eval

            w_dn_fit = w_dn
            w_dn_ref: torch.Tensor | None = None
            if ef_active and e_prev_cal is not None:
                y_true_e = F.linear(h_act_true, w_dn.float())
                y_eval_e = F.linear(h_eval, w_dn.float())
                w_dn_fit = _solve_wave20b_proximal_ridge_target(
                    w_dn, h_act, y_true_e,
                    ridge_frac=max(0.10, ef_ridge),
                    u_eval=h_eval_q,
                    y_eval_tgt=y_eval_e,
                )
                w_dn_ref = w_dn
                ef_applied_count += 1
            p_dn = _compress_hero_matrix_bounded(
                compressor, w_dn_fit, h_act, eval_activations=h_eval, w_ref=w_dn_ref,
                seed=compressor.seed + layout.layer_idx * 1009 + 100 + pos * 3 + 2,
            )
            if offload_gpu:
                p_up = _offload_to_cpu(p_up)
                p_dn = _offload_to_cpu(p_dn)
            hero_up[eid] = p_up
            hero_down[eid] = p_dn
            hero_cosines.extend((p_up.activation_output_cosine, p_dn.activation_output_cosine))
            hero_weight_cosines.extend((p_up.weight_cosine, p_dn.weight_cosine))
            packed_bytes += int(p_up.packed_bytes + p_dn.packed_bytes)
            del w_up, w_dn, w_dn_fit, w_gt, h_act, h_act_true, h_eval

        # 2b. Middle Warm experts -> `warm_codec` (`nvfp4_lorc` | `e8_2bit` | `e8_1p6bit`)
        warm_h_ctx_x: LDLQHessianContext | None = None
        for pos, eid in enumerate(warm_ids):
            w_up = get_exp("up_proj", eid)
            w_dn = get_exp("down_proj", eid)
            w_gt = get_exp("gate_proj", eid) if layout.has_gate_proj else None
            if sc_active and sc_gauge_fn is not None and w_gt is not None:
                w_gt, w_up, w_dn, _, _ = sc_gauge_fn(w_gt, w_up, w_dn, sort_for_nvfp4_blocks=(warm_codec == "nvfp4_lorc"))
                sc_swiglu_gauge_balanced += 1
            exp_raw = int(w_up.numel() + w_dn.numel() + (w_gt.numel() if w_gt is not None else 0))
            orig_bf16_bytes += exp_raw * 2
            _track_bytes(packed_bytes + exp_raw * 4)

            base_seed = compressor.seed + layout.layer_idx * 3037 + 500 + pos * 3
            if warm_codec == "nvfp4_lorc":
                p_up = _compress_hero_matrix_bounded(
                    compressor, w_up, x_cal_moe, eval_activations=x_eval_moe, seed=base_seed,
                )
                if w_gt is not None:
                    p_gt = _compress_hero_matrix_bounded(
                        compressor, w_gt, x_cal_moe, eval_activations=x_eval_moe, seed=base_seed + 1,
                    )
                    h_act_true = F.silu(F.linear(x_cal_true_moe.float(), w_gt.float())) * F.linear(x_cal_true_moe.float(), w_up.float())
                    h_eval = F.silu(F.linear(x_eval_moe.float(), w_gt.float())) * F.linear(x_eval_moe.float(), w_up.float())
                    if ef_active:
                        w_up_hat = ActivationWeightedHessianSVDTower.reconstruct(p_up).to(device=compute_device, dtype=torch.float32)
                        w_gt_hat = ActivationWeightedHessianSVDTower.reconstruct(p_gt).to(device=compute_device, dtype=torch.float32)
                        h_act = F.silu(F.linear(x_cal_moe.float(), w_gt_hat)) * F.linear(x_cal_moe.float(), w_up_hat)
                        h_eval_q = F.silu(F.linear(x_eval_hat_moe.float(), w_gt_hat)) * F.linear(x_eval_hat_moe.float(), w_up_hat)
                        del w_up_hat, w_gt_hat
                    else:
                        h_act = h_act_true
                        h_eval_q = h_eval
                    if offload_gpu:
                        p_gt = _offload_to_cpu(p_gt)
                    warm_gate[eid] = p_gt
                    warm_cosines.append(p_gt.activation_output_cosine)
                    warm_weight_cosines.append(p_gt.weight_cosine)
                    packed_bytes += int(p_gt.packed_bytes)
                else:
                    h_act_true = F.silu(F.linear(x_cal_true_moe.float(), w_up.float()))
                    h_eval = F.silu(F.linear(x_eval_moe.float(), w_up.float()))
                    if ef_active:
                        w_up_hat = ActivationWeightedHessianSVDTower.reconstruct(p_up).to(device=compute_device, dtype=torch.float32)
                        h_act = F.silu(F.linear(x_cal_moe.float(), w_up_hat))
                        h_eval_q = F.silu(F.linear(x_eval_hat_moe.float(), w_up_hat))
                        del w_up_hat
                    else:
                        h_act = h_act_true
                        h_eval_q = h_eval
                w_dn_fit = w_dn
                w_dn_ref = None
                if ef_active and e_prev_cal is not None:
                    y_true_e = F.linear(h_act_true, w_dn.float())
                    y_eval_e = F.linear(h_eval, w_dn.float())
                    w_dn_fit = _solve_wave20b_proximal_ridge_target(
                        w_dn, h_act, y_true_e,
                        ridge_frac=max(0.10, ef_ridge),
                        u_eval=h_eval_q,
                        y_eval_tgt=y_eval_e,
                    )
                    w_dn_ref = w_dn
                    ef_applied_count += 1
                p_dn = _compress_hero_matrix_bounded(
                    compressor, w_dn_fit, h_act, eval_activations=h_eval, w_ref=w_dn_ref, seed=base_seed + 2,
                )
                if offload_gpu:
                    p_up = _offload_to_cpu(p_up)
                    p_dn = _offload_to_cpu(p_dn)
                warm_up[eid] = p_up
                warm_down[eid] = p_dn
                warm_cosines.extend((p_up.activation_output_cosine, p_dn.activation_output_cosine))
                warm_weight_cosines.extend((p_up.weight_cosine, p_dn.weight_cosine))
                packed_bytes += int(p_up.packed_bytes + p_dn.packed_bytes)
            else:
                e_up, w_up_c, o_up, warm_h_ctx_x = _compress_warm_e8_matrix(
                    w_up, x_cal_moe, mode=warm_codec, tower_rank=warm_tower_rank,
                    min_cosine=eff_warm_cos_gate, auto_escalate=compressor.auto_escalate,
                    seed=base_seed, hessian_ctx=warm_h_ctx_x,
                    eval_activations=x_eval_moe, use_ldlq=use_ldlq,
                    safe_ldlq_guard=safe_ldlq_guard, ldlq_damp_ratio=ldlq_damp_ratio,
                    max_col_scale_ratio=max_col_scale_ratio,
                )
                layer_max_col_scale_ratio = max(layer_max_col_scale_ratio, _measure_col_scales_ratio(e_up.col_scales_fp16))
                if warm_h_ctx_x is not None:
                    layer_used_ldlq = True
                if w_gt is not None:
                    e_gt, w_gt_c, o_gt, warm_h_ctx_x = _compress_warm_e8_matrix(
                        w_gt, x_cal_moe, mode=warm_codec, tower_rank=warm_tower_rank,
                        min_cosine=eff_warm_cos_gate, auto_escalate=compressor.auto_escalate,
                        seed=base_seed + 1, hessian_ctx=warm_h_ctx_x,
                        eval_activations=x_eval_moe, use_ldlq=use_ldlq,
                        safe_ldlq_guard=safe_ldlq_guard, ldlq_damp_ratio=ldlq_damp_ratio,
                        max_col_scale_ratio=max_col_scale_ratio,
                    )
                    layer_max_col_scale_ratio = max(layer_max_col_scale_ratio, _measure_col_scales_ratio(e_gt.col_scales_fp16))
                    h_act_true = F.silu(F.linear(x_cal_true_moe.float(), w_gt.float())) * F.linear(x_cal_true_moe.float(), w_up.float())
                    h_eval = F.silu(F.linear(x_eval_moe.float(), w_gt.float())) * F.linear(x_eval_moe.float(), w_up.float())
                    if ef_active:
                        w_up_hat = ActivationWeightedE8Compressor.dequantize(e_up).to(device=compute_device, dtype=torch.float32)
                        w_gt_hat = ActivationWeightedE8Compressor.dequantize(e_gt).to(device=compute_device, dtype=torch.float32)
                        h_act = F.silu(F.linear(x_cal_moe.float(), w_gt_hat)) * F.linear(x_cal_moe.float(), w_up_hat)
                        h_eval_q = F.silu(F.linear(x_eval_hat_moe.float(), w_gt_hat)) * F.linear(x_eval_hat_moe.float(), w_up_hat)
                        del w_up_hat, w_gt_hat
                    else:
                        h_act = h_act_true
                        h_eval_q = h_eval
                    if offload_gpu:
                        e_gt = _offload_to_cpu(e_gt)
                    warm_gate[eid] = e_gt
                    warm_cosines.append(o_gt)
                    warm_weight_cosines.append(w_gt_c)
                    packed_bytes += int(e_gt.total_bytes)
                else:
                    h_act_true = F.silu(F.linear(x_cal_true_moe.float(), w_up.float()))
                    h_eval = F.silu(F.linear(x_eval_moe.float(), w_up.float()))
                    if ef_active:
                        w_up_hat = ActivationWeightedE8Compressor.dequantize(e_up).to(device=compute_device, dtype=torch.float32)
                        h_act = F.silu(F.linear(x_cal_moe.float(), w_up_hat))
                        h_eval_q = F.silu(F.linear(x_eval_hat_moe.float(), w_up_hat))
                        del w_up_hat
                    else:
                        h_act = h_act_true
                        h_eval_q = h_eval
                w_dn_fit = w_dn
                w_dn_ref = None
                if ef_active and e_prev_cal is not None:
                    y_true_e = F.linear(h_act_true, w_dn.float())
                    y_eval_e = F.linear(h_eval, w_dn.float())
                    w_dn_fit = _solve_wave20b_proximal_ridge_target(
                        w_dn, h_act, y_true_e,
                        ridge_frac=max(0.10, ef_ridge),
                        u_eval=h_eval_q,
                        y_eval_tgt=y_eval_e,
                    )
                    w_dn_ref = w_dn
                    ef_applied_count += 1
                e_dn, w_dn_c, o_dn, dn_h_ctx = _compress_warm_e8_matrix(
                    w_dn_fit, h_act, mode=warm_codec, tower_rank=warm_tower_rank,
                    min_cosine=eff_warm_cos_gate, auto_escalate=compressor.auto_escalate,
                    seed=base_seed + 2, eval_activations=h_eval, w_ref=w_dn_ref,
                    use_ldlq=use_ldlq, safe_ldlq_guard=safe_ldlq_guard,
                    ldlq_damp_ratio=ldlq_damp_ratio, max_col_scale_ratio=max_col_scale_ratio,
                )
                layer_max_col_scale_ratio = max(layer_max_col_scale_ratio, _measure_col_scales_ratio(e_dn.col_scales_fp16))
                if dn_h_ctx is not None:
                    layer_used_ldlq = True
                if offload_gpu:
                    e_up = _offload_to_cpu(e_up)
                    e_dn = _offload_to_cpu(e_dn)
                warm_up[eid] = e_up
                warm_down[eid] = e_dn
                warm_cosines.extend((o_up, o_dn))
                warm_weight_cosines.extend((w_up_c, w_dn_c))
                packed_bytes += int(e_up.total_bytes + e_dn.total_bytes)
            del w_up, w_dn, w_dn_fit, w_gt, h_act, h_act_true, h_eval
        del warm_h_ctx_x

        # 2c. Optional Wave 31A Symmetry-Group Quotient OT Expert Alignment (0 extra bytes, 0 extra ops, 0.0 drift!)
        # followed by Cold experts -> BitNet-1.58b / E8 shared-basis (`cold_shared_basis_e8`) / direct E8.
        ot_perm_by_eid: dict[int, torch.Tensor] = {}

        def get_exp_cold(proj: str, eid: int) -> torch.Tensor:
            w_raw = get_exp(proj, eid)
            p_idx = ot_perm_by_eid.get(int(eid))
            if p_idx is None:
                return w_raw
            if proj in ("up_proj", "gate_proj"):
                return w_raw.index_select(0, p_idx).contiguous()
            return w_raw.index_select(1, p_idx).contiguous()

        if cold_ids and ot_align and len(cold_ids) >= 2:
            if str(ot_align_method) not in OT_ALIGN_METHODS:
                raise ValueError(
                    f"Unsupported ot_align_method {ot_align_method!r}; expected one of {OT_ALIGN_METHODS}"
                )
            # Strictly lazy import of Wave 31A OT aligner (zero eager overhead when `--no-ot-align`!)
            from qwen_learning.optimal_transport_expert_aligner import fit_moe_expert_permutations_streaming

            def _get_cold_triple(eid: int) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
                w_g = get_exp("gate_proj", eid) if layout.has_gate_proj else None
                w_u = get_exp("up_proj", eid)
                w_d = get_exp("down_proj", eid)
                return w_g, w_u, w_d

            ot_res = fit_moe_expert_permutations_streaming(
                cold_ids,
                _get_cold_triple,
                method=str(ot_align_method),
                activations=x_cal_moe,
                fisher_damp=0.10,
                sign_symmetry=False,
                activation="silu",
                max_iters=4,
            )
            applied_ot = bool(ot_res.residual_var_after < ot_res.residual_var_before)
            if applied_ot:
                for pos_ot, eid_ot in enumerate(cold_ids):
                    ot_perm_by_eid[int(eid_ot)] = torch.as_tensor(
                        ot_res.permutations[pos_ot], dtype=torch.long, device=compute_device,
                    )
            var_red_pct = (
                100.0 * (ot_res.residual_var_before - ot_res.residual_var_after) / max(1e-12, ot_res.residual_var_before)
                if applied_ot
                else 0.0
            )
            ot_align_summary = {
                "enabled": True,
                "applied": applied_ot,
                "method_used": str(ot_res.method_used),
                "num_experts": int(ot_res.num_experts),
                "variance_reduction_pct": round(float(var_red_pct), 4),
                "residual_norm_reduction_pct": round(float(ot_res.residual_norm_reduction_pct), 4) if applied_ot else 0.0,
                "extra_storage_bytes": 0,
                "extra_runtime_ops": 0,
                "manifest": ot_res.to_manifest_dict(),
            }
            if verbose:
                print(
                    f"[layer {int(layer_seq):02d}/{int(total_layers):02d}] stage=ot_align ({compute_device}) "
                    f"elapsed={time.perf_counter() - t0:.1f}s ot_var=-{float(var_red_pct):.2f}% "
                    f"method={ot_res.method_used} applied={applied_ot}",
                    flush=True,
                )

        if cold_ids:
            if cold_codec == "bitnet158":
                cold_up = CrossExpertSharedBasisCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("up_proj", eid),
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=x_eval_moe,
                    seed=compressor.seed + layout.layer_idx * 2027,
                )
                if offload_gpu:
                    cold_up = _offload_to_cpu(cold_up)
                cold_cosines.append(cold_up.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_up.mean_weight_cosine)
                cold_bpw_vals.append(cold_up.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_up.bf16_bytes)
                packed_bytes += int(cold_up.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_up.shape[0] * cold_up.shape[1] * 4))

                cold_down = CrossExpertSharedBasisCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("down_proj", eid),
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=None,
                    seed=compressor.seed + layout.layer_idx * 2027 + 1,
                )
                if offload_gpu:
                    cold_down = _offload_to_cpu(cold_down)
                cold_cosines.append(cold_down.mean_weight_cosine)
                cold_weight_cosines.append(cold_down.mean_weight_cosine)
                cold_bpw_vals.append(cold_down.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_down.bf16_bytes)
                packed_bytes += int(cold_down.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_down.shape[0] * cold_down.shape[1] * 4))

                if layout.has_gate_proj:
                    cold_gate = CrossExpertSharedBasisCompressor.compress_experts(
                        cold_ids,
                        lambda eid: get_exp_cold("gate_proj", eid),
                        shared_rank=compressor.cold_shared_rank,
                        core_mode=compressor.cold_core_mode,
                        activations=x_eval_moe,
                        seed=compressor.seed + layout.layer_idx * 2027 + 2,
                    )
                    if offload_gpu:
                        cold_gate = _offload_to_cpu(cold_gate)
                    cold_cosines.append(cold_gate.mean_activation_output_cosine)
                    cold_weight_cosines.append(cold_gate.mean_weight_cosine)
                    cold_bpw_vals.append(cold_gate.effective_bits_per_weight)
                    orig_bf16_bytes += int(cold_gate.bf16_bytes)
                    packed_bytes += int(cold_gate.total_packed_bytes)
                    _track_bytes(packed_bytes + int(cold_gate.shape[0] * cold_gate.shape[1] * 4))
            elif cold_codec == "e8_tans_ldlq":
                # Wave 6/35C Frontier: Shared-Basis + Safe-Guarded Block-8 Hessian LDLQ E8 + 32-way tANS
                eff_cold_e8_mode = str(cold_e8_mode)
                cold_e8_up = StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("up_proj", eid),
                    e8_mode=eff_cold_e8_mode,
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=x_cal_moe,
                    eval_activations=x_eval_moe,
                    use_ldlq=use_ldlq,
                    safe_ldlq_guard=safe_ldlq_guard,
                    ldlq_damp_ratio=ldlq_damp_ratio,
                    max_col_scale_ratio=max_col_scale_ratio,
                    turbo_codec=bool(turbo_codec),
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027,
                )
                layer_used_ldlq = layer_used_ldlq or bool(cold_e8_up.used_ldlq)
                layer_max_col_scale_ratio = max(layer_max_col_scale_ratio, float(cold_e8_up.max_col_scale_ratio_observed))
                layer_turbo_used = layer_turbo_used or bool(cold_e8_up.turbo_codec_used)
                if cold_e8_up.turbo_snap_backend:
                    layer_turbo_snap_backend = cold_e8_up.turbo_snap_backend
                if cold_e8_up.turbo_tans_backend:
                    layer_turbo_tans_backend = cold_e8_up.turbo_tans_backend
                cold_cosines.append(cold_e8_up.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_up.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_up.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_up.bf16_bytes)
                packed_bytes += int(cold_e8_up.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_up.shape[0] * cold_e8_up.shape[1] * 4))

                w_mean_up = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_up.w_mean_nvfp4)[:, :d_model].to(
                    device=compute_device, dtype=torch.float32
                )
                if layout.has_gate_proj:
                    cold_e8_gate = StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                        cold_ids,
                        lambda eid: get_exp_cold("gate_proj", eid),
                        e8_mode=eff_cold_e8_mode,
                        shared_rank=compressor.cold_shared_rank,
                        core_mode=compressor.cold_core_mode,
                        activations=x_cal_moe,
                        eval_activations=x_eval_moe,
                        use_ldlq=use_ldlq,
                        safe_ldlq_guard=safe_ldlq_guard,
                        ldlq_damp_ratio=ldlq_damp_ratio,
                        max_col_scale_ratio=max_col_scale_ratio,
                        turbo_codec=bool(turbo_codec),
                        device=compute_device,
                        seed=compressor.seed + layout.layer_idx * 2027 + 2,
                    )
                    layer_used_ldlq = layer_used_ldlq or bool(cold_e8_gate.used_ldlq)
                    layer_max_col_scale_ratio = max(layer_max_col_scale_ratio, float(cold_e8_gate.max_col_scale_ratio_observed))
                    layer_turbo_used = layer_turbo_used or bool(cold_e8_gate.turbo_codec_used)
                    cold_cosines.append(cold_e8_gate.mean_activation_output_cosine)
                    cold_weight_cosines.append(cold_e8_gate.mean_weight_cosine)
                    cold_bpw_vals.append(cold_e8_gate.effective_bits_per_weight)
                    orig_bf16_bytes += int(cold_e8_gate.bf16_bytes)
                    packed_bytes += int(cold_e8_gate.total_packed_bytes)
                    _track_bytes(packed_bytes + int(cold_e8_gate.shape[0] * cold_e8_gate.shape[1] * 4))
                    w_mean_gt = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_gate.w_mean_nvfp4)[:, :d_model].to(
                        device=compute_device, dtype=torch.float32
                    )
                    h_cal_cold = F.silu(F.linear(x_cal_moe.float(), w_mean_gt)) * F.linear(x_cal_moe.float(), w_mean_up)
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_gt)) * F.linear(x_eval_moe.float(), w_mean_up)
                    del w_mean_gt
                else:
                    h_cal_cold = F.silu(F.linear(x_cal_moe.float(), w_mean_up))
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_up))
                del w_mean_up

                def _ef_tans_down_transform(eid: int, w_dn_e: torch.Tensor) -> torch.Tensor:
                    nonlocal ef_applied_count
                    assert e_prev_cal is not None
                    w_up_orig = get_exp_cold("up_proj", eid).float()
                    w_up_hat = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(cold_e8_up, eid).to(
                        device=compute_device, dtype=torch.float32
                    )
                    if layout.has_gate_proj and cold_e8_gate is not None:
                        w_gt_orig = get_exp_cold("gate_proj", eid).float()
                        w_gt_hat = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(cold_e8_gate, eid).to(
                            device=compute_device, dtype=torch.float32
                        )
                        h_t = F.silu(F.linear(x_cal_true_moe.float(), w_gt_orig)) * F.linear(x_cal_true_moe.float(), w_up_orig)
                        h_q = F.silu(F.linear(x_cal_moe.float(), w_gt_hat)) * F.linear(x_cal_moe.float(), w_up_hat)
                        h_et = F.silu(F.linear(x_eval_moe.float(), w_gt_orig)) * F.linear(x_eval_moe.float(), w_up_orig)
                        h_eq = F.silu(F.linear(x_eval_hat_moe.float(), w_gt_hat)) * F.linear(x_eval_hat_moe.float(), w_up_hat)
                        del w_gt_orig, w_gt_hat
                    else:
                        h_t = F.silu(F.linear(x_cal_true_moe.float(), w_up_orig))
                        h_q = F.silu(F.linear(x_cal_moe.float(), w_up_hat))
                        h_et = F.silu(F.linear(x_eval_moe.float(), w_up_orig))
                        h_eq = F.silu(F.linear(x_eval_hat_moe.float(), w_up_hat))
                    del w_up_orig, w_up_hat
                    y_t = F.linear(h_t, w_dn_e.float())
                    y_et = F.linear(h_et, w_dn_e.float())
                    ef_applied_count += 1
                    return _solve_wave20b_proximal_ridge_target(
                        w_dn_e, h_q, y_t,
                        ridge_frac=max(0.10, ef_ridge),
                        u_eval=h_eq,
                        y_eval_tgt=y_et,
                    )

                cold_e8_down = StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("down_proj", eid),
                    e8_mode=eff_cold_e8_mode,
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=h_cal_cold,
                    eval_activations=h_eval_cold,
                    use_ldlq=use_ldlq,
                    safe_ldlq_guard=safe_ldlq_guard,
                    ldlq_damp_ratio=ldlq_damp_ratio,
                    max_col_scale_ratio=max_col_scale_ratio,
                    transform_pass3_weight=(_ef_tans_down_transform if (ef_active and e_prev_cal is not None) else None),
                    turbo_codec=bool(turbo_codec),
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027 + 1,
                )
                layer_used_ldlq = layer_used_ldlq or bool(cold_e8_down.used_ldlq)
                layer_max_col_scale_ratio = max(layer_max_col_scale_ratio, float(cold_e8_down.max_col_scale_ratio_observed))
                layer_turbo_used = layer_turbo_used or bool(cold_e8_down.turbo_codec_used)
                if cold_e8_down.turbo_snap_backend:
                    layer_turbo_snap_backend = cold_e8_down.turbo_snap_backend
                if cold_e8_down.turbo_tans_backend:
                    layer_turbo_tans_backend = cold_e8_down.turbo_tans_backend
                cold_cosines.append(cold_e8_down.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_down.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_down.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_down.bf16_bytes)
                packed_bytes += int(cold_e8_down.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_down.shape[0] * cold_e8_down.shape[1] * 4))
                del h_cal_cold, h_eval_cold
                if verbose:
                    print(
                        f"[layer {int(layer_seq):02d}/{int(total_layers):02d}] stage=cold_compress ({compute_device}) "
                        f"elapsed={time.perf_counter() - t0:.1f}s cold_codec={cold_codec} "
                        f"turbo={layer_turbo_used} snap={layer_turbo_snap_backend} tans={layer_turbo_tans_backend} "
                        f"cold_cos={min(cold_cosines):.4f} bpw={float(np.mean(cold_bpw_vals)):.3f}",
                        flush=True,
                    )
            elif cold_codec == "leech24_tans":
                # Wave 6 Frontier: Shared-Basis + 24-D Conway-Sloane Leech Lattice Lambda_24 + SO(24) + 32-way tANS
                cold_e8_up = StreamingCrossExpertLeech24TANSCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("up_proj", eid),
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=x_cal_moe,
                    eval_activations=x_eval_moe,
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027,
                )
                cold_cosines.append(cold_e8_up.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_up.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_up.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_up.bf16_bytes)
                packed_bytes += int(cold_e8_up.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_up.shape[0] * cold_e8_up.shape[1] * 4))

                w_mean_up = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_up.w_mean_nvfp4)[:, :d_model].to(
                    device=compute_device, dtype=torch.float32
                )
                if layout.has_gate_proj:
                    cold_e8_gate = StreamingCrossExpertLeech24TANSCompressor.compress_experts(
                        cold_ids,
                        lambda eid: get_exp_cold("gate_proj", eid),
                        shared_rank=compressor.cold_shared_rank,
                        core_mode=compressor.cold_core_mode,
                        activations=x_cal_moe,
                        eval_activations=x_eval_moe,
                        device=compute_device,
                        seed=compressor.seed + layout.layer_idx * 2027 + 2,
                    )
                    cold_cosines.append(cold_e8_gate.mean_activation_output_cosine)
                    cold_weight_cosines.append(cold_e8_gate.mean_weight_cosine)
                    cold_bpw_vals.append(cold_e8_gate.effective_bits_per_weight)
                    orig_bf16_bytes += int(cold_e8_gate.bf16_bytes)
                    packed_bytes += int(cold_e8_gate.total_packed_bytes)
                    _track_bytes(packed_bytes + int(cold_e8_gate.shape[0] * cold_e8_gate.shape[1] * 4))
                    w_mean_gt = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_gate.w_mean_nvfp4)[:, :d_model].to(
                        device=compute_device, dtype=torch.float32
                    )
                    h_cal_cold = F.silu(F.linear(x_cal_moe.float(), w_mean_gt)) * F.linear(x_cal_moe.float(), w_mean_up)
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_gt)) * F.linear(x_eval_moe.float(), w_mean_up)
                    del w_mean_gt
                else:
                    h_cal_cold = F.silu(F.linear(x_cal_moe.float(), w_mean_up))
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_up))
                del w_mean_up

                cold_e8_down = StreamingCrossExpertLeech24TANSCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("down_proj", eid),
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=h_cal_cold,
                    eval_activations=h_eval_cold,
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027 + 1,
                )
                cold_cosines.append(cold_e8_down.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_down.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_down.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_down.bf16_bytes)
                packed_bytes += int(cold_e8_down.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_down.shape[0] * cold_e8_down.shape[1] * 4))
                del h_cal_cold, h_eval_cold
            elif cold_codec == "cross_expert_motif":
                # Wave 6 Speed-Racer Frontier: Cross-Expert 16-D Micro-Motif + Block-LDLQ + 32-way tANS (<= 0.30 b/w!)
                motif_rank = min(4, max(1, int(compressor.cold_shared_rank)))
                cold_e8_up = StreamingCrossExpertMotifGroupCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("up_proj", eid),
                    shared_subspace_rank=motif_rank,
                    activations=x_cal_moe,
                    eval_activations=x_eval_moe,
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027,
                )
                cold_cosines.append(cold_e8_up.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_up.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_up.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_up.bf16_bytes)
                packed_bytes += int(cold_e8_up.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_up.shape[0] * cold_e8_up.shape[1] * 4 * min(16, len(cold_ids))))

                ml_up = cold_e8_up.motif_layer
                if cold_e8_up.w_mean_nvfp4 is not None:
                    w_mean_up = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_up.w_mean_nvfp4)[:, :d_model].to(
                        device=compute_device, dtype=torch.float32
                    )
                elif ml_up.shared_mean_pkg is not None:
                    w_mean_up = ActivationWeightedE8Compressor.dequantize(ml_up.shared_mean_pkg).to(
                        device=compute_device, dtype=torch.float32
                    )
                elif ml_up.shared_mean_bf16 is not None:
                    w_mean_up = ml_up.shared_mean_bf16.to(device=compute_device, dtype=torch.float32)
                else:
                    w_mean_up = None

                if layout.has_gate_proj:
                    cold_e8_gate = StreamingCrossExpertMotifGroupCompressor.compress_experts(
                        cold_ids,
                        lambda eid: get_exp_cold("gate_proj", eid),
                        shared_subspace_rank=motif_rank,
                        activations=x_cal_moe,
                        eval_activations=x_eval_moe,
                        device=compute_device,
                        seed=compressor.seed + layout.layer_idx * 2027 + 2,
                    )
                    cold_cosines.append(cold_e8_gate.mean_activation_output_cosine)
                    cold_weight_cosines.append(cold_e8_gate.mean_weight_cosine)
                    cold_bpw_vals.append(cold_e8_gate.effective_bits_per_weight)
                    orig_bf16_bytes += int(cold_e8_gate.bf16_bytes)
                    packed_bytes += int(cold_e8_gate.total_packed_bytes)
                    _track_bytes(packed_bytes + int(cold_e8_gate.shape[0] * cold_e8_gate.shape[1] * 4 * min(16, len(cold_ids))))
                    ml_gt = cold_e8_gate.motif_layer
                    if cold_e8_gate.w_mean_nvfp4 is not None:
                        w_mean_gt = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_gate.w_mean_nvfp4)[:, :d_model].to(
                            device=compute_device, dtype=torch.float32
                        )
                    elif ml_gt.shared_mean_pkg is not None:
                        w_mean_gt = ActivationWeightedE8Compressor.dequantize(ml_gt.shared_mean_pkg).to(
                            device=compute_device, dtype=torch.float32
                        )
                    elif ml_gt.shared_mean_bf16 is not None:
                        w_mean_gt = ml_gt.shared_mean_bf16.to(device=compute_device, dtype=torch.float32)
                    else:
                        w_mean_gt = None
                    if w_mean_up is not None and w_mean_gt is not None:
                        h_cal_cold = F.silu(F.linear(x_cal_moe.float(), w_mean_gt)) * F.linear(x_cal_moe.float(), w_mean_up)
                        h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_gt)) * F.linear(x_eval_moe.float(), w_mean_up)
                    else:
                        h_cal_cold = None
                        h_eval_cold = None
                    del w_mean_gt
                else:
                    h_cal_cold = F.silu(F.linear(x_cal_moe.float(), w_mean_up)) if w_mean_up is not None else None
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_up)) if w_mean_up is not None else None
                del w_mean_up

                cold_e8_down = StreamingCrossExpertMotifGroupCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("down_proj", eid),
                    shared_subspace_rank=motif_rank,
                    activations=h_cal_cold,
                    eval_activations=h_eval_cold,
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027 + 1,
                )
                cold_cosines.append(cold_e8_down.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_down.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_down.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_down.bf16_bytes)
                packed_bytes += int(cold_e8_down.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_down.shape[0] * cold_e8_down.shape[1] * 4 * min(16, len(cold_ids))))
                del h_cal_cold, h_eval_cold
            elif use_shared:
                # Compounding `cold_shared_basis_e8`: W_mean(NVFP4) + U diag(c_e) V^T + Q_E8(Delta_e)
                # Compress `up` and `gate` BEFORE `down` so Wave 20B error-feedback sees actual quantized SwiGLU hidden states!
                cold_e8_up = StreamingCrossExpertE8Compressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("up_proj", eid),
                    e8_mode=cold_codec,
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=x_cal_moe,
                    eval_activations=x_eval_moe,
                    turbo_codec=bool(turbo_codec),
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027,
                )
                layer_turbo_used = layer_turbo_used or bool(cold_e8_up.turbo_codec_used)
                if cold_e8_up.turbo_snap_backend:
                    layer_turbo_snap_backend = cold_e8_up.turbo_snap_backend
                cold_cosines.append(cold_e8_up.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_up.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_up.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_up.bf16_bytes)
                packed_bytes += int(cold_e8_up.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_up.shape[0] * cold_e8_up.shape[1] * 4))

                w_mean_up = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_up.w_mean_nvfp4)[:, :d_model].to(
                    device=compute_device, dtype=torch.float32
                )
                if layout.has_gate_proj:
                    cold_e8_gate = StreamingCrossExpertE8Compressor.compress_experts(
                        cold_ids,
                        lambda eid: get_exp_cold("gate_proj", eid),
                        e8_mode=cold_codec,
                        shared_rank=compressor.cold_shared_rank,
                        core_mode=compressor.cold_core_mode,
                        activations=x_cal_moe,
                        eval_activations=x_eval_moe,
                        turbo_codec=bool(turbo_codec),
                        device=compute_device,
                        seed=compressor.seed + layout.layer_idx * 2027 + 2,
                    )
                    layer_turbo_used = layer_turbo_used or bool(cold_e8_gate.turbo_codec_used)
                    cold_cosines.append(cold_e8_gate.mean_activation_output_cosine)
                    cold_weight_cosines.append(cold_e8_gate.mean_weight_cosine)
                    cold_bpw_vals.append(cold_e8_gate.effective_bits_per_weight)
                    orig_bf16_bytes += int(cold_e8_gate.bf16_bytes)
                    packed_bytes += int(cold_e8_gate.total_packed_bytes)
                    _track_bytes(packed_bytes + int(cold_e8_gate.shape[0] * cold_e8_gate.shape[1] * 4))
                    w_mean_gt = BlackwellNVFP4Microscaler.unpack_nvfp4(cold_e8_gate.w_mean_nvfp4)[:, :d_model].to(
                        device=compute_device, dtype=torch.float32
                    )
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_gt)) * F.linear(x_eval_moe.float(), w_mean_up)
                    del w_mean_gt
                else:
                    h_eval_cold = F.silu(F.linear(x_eval_moe.float(), w_mean_up))
                del w_mean_up

                def _ef_e8_down_transform(eid: int, w_dn_e: torch.Tensor) -> torch.Tensor:
                    nonlocal ef_applied_count
                    assert e_prev_cal is not None
                    w_up_orig = get_exp_cold("up_proj", eid).float()
                    w_up_hat = StreamingCrossExpertE8Compressor.reconstruct_expert(cold_e8_up, eid).to(
                        device=compute_device, dtype=torch.float32
                    )
                    if layout.has_gate_proj and cold_e8_gate is not None:
                        w_gt_orig = get_exp_cold("gate_proj", eid).float()
                        w_gt_hat = StreamingCrossExpertE8Compressor.reconstruct_expert(cold_e8_gate, eid).to(
                            device=compute_device, dtype=torch.float32
                        )
                        h_t = F.silu(F.linear(x_cal_true_moe.float(), w_gt_orig)) * F.linear(x_cal_true_moe.float(), w_up_orig)
                        h_q = F.silu(F.linear(x_cal_moe.float(), w_gt_hat)) * F.linear(x_cal_moe.float(), w_up_hat)
                        h_et = F.silu(F.linear(x_eval_moe.float(), w_gt_orig)) * F.linear(x_eval_moe.float(), w_up_orig)
                        h_eq = F.silu(F.linear(x_eval_hat_moe.float(), w_gt_hat)) * F.linear(x_eval_hat_moe.float(), w_up_hat)
                        del w_gt_orig, w_gt_hat
                    else:
                        h_t = F.silu(F.linear(x_cal_true_moe.float(), w_up_orig))
                        h_q = F.silu(F.linear(x_cal_moe.float(), w_up_hat))
                        h_et = F.silu(F.linear(x_eval_moe.float(), w_up_orig))
                        h_eq = F.silu(F.linear(x_eval_hat_moe.float(), w_up_hat))
                    del w_up_orig, w_up_hat
                    y_t = F.linear(h_t, w_dn_e.float())
                    y_et = F.linear(h_et, w_dn_e.float())
                    ef_applied_count += 1
                    return _solve_wave20b_proximal_ridge_target(
                        w_dn_e, h_q, y_t,
                        ridge_frac=max(0.10, ef_ridge),
                        u_eval=h_eq,
                        y_eval_tgt=y_et,
                    )

                cold_e8_down = StreamingCrossExpertE8Compressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp_cold("down_proj", eid),
                    e8_mode=cold_codec,
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=None,
                    eval_activations=h_eval_cold,
                    transform_pass3_weight=(_ef_e8_down_transform if (ef_active and e_prev_cal is not None) else None),
                    turbo_codec=bool(turbo_codec),
                    device=compute_device,
                    seed=compressor.seed + layout.layer_idx * 2027 + 1,
                )
                layer_turbo_used = layer_turbo_used or bool(cold_e8_down.turbo_codec_used)
                if cold_e8_down.turbo_snap_backend:
                    layer_turbo_snap_backend = cold_e8_down.turbo_snap_backend
                cold_cosines.append(cold_e8_down.mean_activation_output_cosine)
                cold_weight_cosines.append(cold_e8_down.mean_weight_cosine)
                cold_bpw_vals.append(cold_e8_down.effective_bits_per_weight)
                orig_bf16_bytes += int(cold_e8_down.bf16_bytes)
                packed_bytes += int(cold_e8_down.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_e8_down.shape[0] * cold_e8_down.shape[1] * 4))
                del h_eval_cold
                if verbose:
                    print(
                        f"[layer {int(layer_seq):02d}/{int(total_layers):02d}] stage=cold_compress ({compute_device}) "
                        f"elapsed={time.perf_counter() - t0:.1f}s cold_codec={cold_codec} "
                        f"turbo={layer_turbo_used} snap={layer_turbo_snap_backend} "
                        f"cold_cos={min(cold_cosines):.4f} bpw={float(np.mean(cold_bpw_vals)):.3f}",
                        flush=True,
                    )
            else:
                # Direct per-expert Gosset E8 (`e8_lattice`, O(1) expert resident, zero shared-basis overhead!)
                bank_up: dict[int, PackedE8Weight] = {}
                bank_dn: dict[int, PackedE8Weight] = {}
                bank_gt: dict[int, PackedE8Weight] = {}
                up_cos_l, dn_cos_l, gt_cos_l = [], [], []
                up_w_l, dn_w_l, gt_w_l = [], [], []
                c_orig, c_pack = 0, 0
                for pos, eid in enumerate(cold_ids):
                    w_up = get_exp_cold("up_proj", eid).float()
                    w_dn = get_exp_cold("down_proj", eid).float()
                    w_gt = get_exp_cold("gate_proj", eid).float() if layout.has_gate_proj else None
                    exp_raw = int(w_up.numel() + w_dn.numel() + (w_gt.numel() if w_gt is not None else 0))
                    c_orig += exp_raw * 2
                    _track_bytes(packed_bytes + c_pack + exp_raw * 4)

                    s_base = compressor.seed + layout.layer_idx * 4099 + 1000 + pos * 3
                    p_up = ActivationWeightedE8Compressor.compress(
                        w_up, mode=cold_codec, tower_rank=0, use_hadamard=True, seed=s_base,
                    )
                    r_up = ActivationWeightedE8Compressor.dequantize(p_up)
                    up_cos_l.append(_cosine_flat(x_eval_moe @ r_up.T, x_eval_moe @ w_up.T))
                    up_w_l.append(_cosine_flat(r_up, w_up))
                    bank_up[eid] = _offload_to_cpu(p_up) if offload_gpu else p_up
                    c_pack += int(p_up.total_bytes)

                    r_gt: torch.Tensor | None = None
                    if w_gt is not None:
                        p_gt = ActivationWeightedE8Compressor.compress(
                            w_gt, mode=cold_codec, tower_rank=0, use_hadamard=True, seed=s_base + 2,
                        )
                        r_gt = ActivationWeightedE8Compressor.dequantize(p_gt)
                        gt_cos_l.append(_cosine_flat(x_eval_moe @ r_gt.T, x_eval_moe @ w_gt.T))
                        gt_w_l.append(_cosine_flat(r_gt, w_gt))
                        bank_gt[eid] = _offload_to_cpu(p_gt) if offload_gpu else p_gt
                        c_pack += int(p_gt.total_bytes)

                    w_dn_fit = w_dn
                    if ef_active and e_prev_cal is not None:
                        if w_gt is not None and r_gt is not None:
                            h_t = F.silu(F.linear(x_cal_true_moe.float(), w_gt)) * F.linear(x_cal_true_moe.float(), w_up)
                            h_q = F.silu(F.linear(x_cal_moe.float(), r_gt)) * F.linear(x_cal_moe.float(), r_up)
                            h_et = F.silu(F.linear(x_eval_moe.float(), w_gt)) * F.linear(x_eval_moe.float(), w_up)
                            h_eq = F.silu(F.linear(x_eval_hat_moe.float(), r_gt)) * F.linear(x_eval_hat_moe.float(), r_up)
                        else:
                            h_t = F.silu(F.linear(x_cal_true_moe.float(), w_up))
                            h_q = F.silu(F.linear(x_cal_moe.float(), r_up))
                            h_et = F.silu(F.linear(x_eval_moe.float(), w_up))
                            h_eq = F.silu(F.linear(x_eval_hat_moe.float(), r_up))
                        y_t = F.linear(h_t, w_dn)
                        y_et = F.linear(h_et, w_dn)
                        w_dn_fit = _solve_wave20b_proximal_ridge_target(
                            w_dn, h_q, y_t,
                            ridge_frac=max(0.10, ef_ridge),
                            u_eval=h_eq,
                            y_eval_tgt=y_et,
                        )
                        ef_applied_count += 1
                    p_dn = ActivationWeightedE8Compressor.compress(
                        w_dn_fit, mode=cold_codec, tower_rank=0, use_hadamard=True, seed=s_base + 1,
                    )
                    r_dn = ActivationWeightedE8Compressor.dequantize(p_dn)
                    h_eval_e = (
                        F.silu(F.linear(x_eval_moe, w_gt)) * F.linear(x_eval_moe, w_up)
                        if w_gt is not None
                        else F.silu(F.linear(x_eval_moe, w_up))
                    )
                    dn_cos_l.append(_cosine_flat(h_eval_e @ r_dn.T, h_eval_e @ w_dn.T))
                    dn_w_l.append(_cosine_flat(r_dn, w_dn))
                    bank_dn[eid] = _offload_to_cpu(p_dn) if offload_gpu else p_dn
                    c_pack += int(p_dn.total_bytes)
                    del w_up, w_dn, w_dn_fit, w_gt, r_up, r_dn, r_gt, h_eval_e

                cold_e8_up = bank_up
                cold_e8_down = bank_dn
                cold_e8_gate = bank_gt if layout.has_gate_proj else None
                cold_cosines.extend((float(np.mean(up_cos_l)), float(np.mean(dn_cos_l))))
                cold_weight_cosines.extend((float(np.mean(up_w_l)), float(np.mean(dn_w_l))))
                if gt_cos_l:
                    cold_cosines.append(float(np.mean(gt_cos_l)))
                    cold_weight_cosines.append(float(np.mean(gt_w_l)))
                orig_bf16_bytes += c_orig
                packed_bytes += c_pack
                cold_bpw_vals.append(round(8.0 * c_pack / max(1.0, float(c_orig // 2)), 4))

        use_hybrid_cls = bool(warm_ids or cold_codec != "bitnet158")
        base_kwargs = {
            "layer_idx": layout.layer_idx,
            "num_experts": n_exp,
            "hero_expert_ids": hero_ids,
            "cold_expert_ids": cold_ids,
            "router_gate_bf16": router_gate_cpu.to(torch.bfloat16).contiguous(),
            "backbone_packed": backbone_packed,
            "hero_up": hero_up,
            "hero_down": hero_down,
            "hero_gate": hero_gate,
            "cold_up": cold_up,
            "cold_down": cold_down,
            "cold_gate": cold_gate,
            "layer_report": {},
        }
        if use_hybrid_cls:
            compressed: CompressedMoELayer = HybridE8CompressedMoELayer(
                warm_expert_ids=warm_ids,
                warm_codec=warm_codec,
                cold_codec=cold_codec,
                stack_shared_basis=use_shared,
                warm_up=warm_up,
                warm_down=warm_down,
                warm_gate=warm_gate,
                cold_e8_up=cold_e8_up,
                cold_e8_down=cold_e8_down,
                cold_e8_gate=cold_e8_gate,
                **base_kwargs,
            )
        else:
            compressed = CompressedMoELayer(**base_kwargs)

        # 3. Hardened Strictly Held-Out OOS Full-Layer Verification (O(1) expert resident!)
        def _eval_ref_moe(x_probe: torch.Tensor) -> torch.Tensor:
            r_logits = F.linear(x_probe.float(), router_gate.float())
            k_c = min(int(top_k), n_exp)
            r_probs = F.softmax(r_logits, dim=-1)
            sv, si = torch.topk(r_probs, k=k_c, dim=-1, sorted=True)
            sw = sv / sv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            y_out = torch.zeros_like(x_probe)
            t_ids, sl_ids = torch.nonzero(sw > 0.0, as_tuple=True)
            e_flat = si[t_ids, sl_ids]
            w_flat = sw[t_ids, sl_ids]
            for eid_u in torch.unique(e_flat).tolist():
                sel = e_flat == eid_u
                t_s = t_ids[sel]
                w_s = w_flat[sel].unsqueeze(-1)
                x_e = x_probe.index_select(0, t_s)
                w_u = get_exp("up_proj", eid_u).float()
                w_d = get_exp("down_proj", eid_u).float()
                if layout.has_gate_proj:
                    w_g = get_exp("gate_proj", eid_u).float()
                    h_e = F.silu(F.linear(x_e, w_g)) * F.linear(x_e, w_u)
                    del w_g
                else:
                    h_e = F.silu(F.linear(x_e, w_u))
                y_e = F.linear(h_e, w_d)
                y_out.index_add_(0, t_s, y_e * w_s)
                del w_u, w_d, h_e, y_e
            return y_out

        k_cap = min(int(top_k), n_exp)
        y_ref_eval_dev = _eval_ref_moe(x_eval_moe)
        y_ref_eval_cpu = y_ref_eval_dev.detach().to("cpu") if offload_gpu else y_ref_eval_dev
        del y_ref_eval_dev

        # Wave 37C/30C: Optional Batched Analytical `BlackwellTurboVoronoiHealer` (+0 B!) with OOS rollback gate!
        if voronoi_heal:
            voronoi_summary = _voronoi_heal_compressed_layer(
                compressed,
                get_exp_cold,
                has_gate_proj=layout.has_gate_proj,
                x_cal_cpu=x_cal_moe_cpu,
                x_eval_cpu=x_eval_moe_cpu,
                y_ref_eval_cpu=y_ref_eval_cpu,
                top_k=k_cap,
                heal_passes=voronoi_heal_passes,
                heal_mode=voronoi_heal_mode,
                seed=compressor.seed + 2901,
                train_target_transform=voronoi_train_target_transform,
                val_target_transform=voronoi_val_target_transform,
                turbo_voronoi=bool(turbo_voronoi),
                turbo_batch_size=int(voronoi_batch_size),
                voronoi_block_chunk=int(voronoi_block_chunk),
                turbo_codec=bool(turbo_codec),
                device=compute_device,
            )
            if int(voronoi_summary.get("tans_byte_delta", 0)) != 0:
                packed_bytes += int(voronoi_summary["tans_byte_delta"])
            if verbose:
                print(
                    f"[layer {int(layer_seq):02d}/{int(total_layers):02d}] stage=voronoi_heal ({voronoi_summary['device']}) "
                    f"turbo_voronoi={voronoi_summary['turbo_voronoi']} "
                    f"batch_size={voronoi_summary['batch_size_used']} block_chunk={voronoi_summary['block_chunk_used']} "
                    f"elapsed={voronoi_summary['elapsed_s']:.2f}s (layer={time.perf_counter() - t0:.1f}s) "
                    f"flips_accepted={voronoi_summary['flips_accepted']} "
                    f"experts_accepted={voronoi_summary['experts_accepted']} "
                    f"oos_mse={voronoi_summary['oos_mse_before']:.6f}->{voronoi_summary['oos_mse_after']:.6f} "
                    f"oos_cos={voronoi_summary['oos_cos_before']:.4f}->{voronoi_summary['oos_cos_after']:.4f} "
                    f"extra_bytes={voronoi_summary['extra_bytes']} "
                    f"rolled_back={voronoi_summary['rolled_back']}",
                    flush=True,
                )

        y_cmp_eval_cpu, _ = compressed.forward_moe(x_eval_moe_cpu, router=None, top_k=k_cap)
        layer_out_cos = _cosine_flat(y_cmp_eval_cpu, y_ref_eval_cpu)
        layer_out_drift = _relative_l2_drift(y_cmp_eval_cpu, y_ref_eval_cpu)

        # Direct held-out OOS end-to-end SwiGLU cosine on sampled Cold experts (exposes any LDLQ overfitting!)
        if cold_ids:
            sample_n = min(len(cold_ids), 8)
            sample_step = max(1, len(cold_ids) // sample_n)
            sample_cold = cold_ids[::sample_step][:sample_n]
            swiglu_cos_list: list[float] = []
            for s_eid in sample_cold:
                w_u_ref = get_exp("up_proj", s_eid).detach().to("cpu", dtype=torch.float32)
                w_d_ref = get_exp("down_proj", s_eid).detach().to("cpu", dtype=torch.float32)
                w_g_ref = get_exp("gate_proj", s_eid).detach().to("cpu", dtype=torch.float32) if layout.has_gate_proj else None
                w_u_hat, w_d_hat, w_g_hat = compressed.reconstruct_expert_mats(s_eid)
                w_u_hat = w_u_hat.detach().to("cpu", dtype=torch.float32)
                w_d_hat = w_d_hat.detach().to("cpu", dtype=torch.float32)
                if w_g_ref is not None and w_g_hat is not None:
                    w_g_hat = w_g_hat.detach().to("cpu", dtype=torch.float32)
                    y_e_ref = F.linear(F.silu(F.linear(x_eval_moe_cpu, w_g_ref)) * F.linear(x_eval_moe_cpu, w_u_ref), w_d_ref)
                    y_e_hat = F.linear(F.silu(F.linear(x_eval_moe_cpu, w_g_hat)) * F.linear(x_eval_moe_cpu, w_u_hat), w_d_hat)
                else:
                    y_e_ref = F.linear(F.silu(F.linear(x_eval_moe_cpu, w_u_ref)), w_d_ref)
                    y_e_hat = F.linear(F.silu(F.linear(x_eval_moe_cpu, w_u_hat)), w_d_hat)
                swiglu_cos_list.append(_cosine_flat(y_e_hat, y_e_ref))
                del w_u_ref, w_d_ref, w_g_ref, w_u_hat, w_d_hat, w_g_hat, y_e_ref, y_e_hat
            cold_swiglu_oos_cos = float(np.mean(swiglu_cos_list))

        # Propagate Wave 20B Cross-Layer Error-Feedback Cascade state (`h_hat_l -> h_hat_{l+1}`)
        if ef_active and cascade_state is not None:
            y_ref_cal_dev = _eval_ref_moe(x_cal_true_moe)
            y_ref_cal_cpu = y_ref_cal_dev.detach().to("cpu") if offload_gpu else y_ref_cal_dev
            del y_ref_cal_dev
            y_cmp_cal_cpu, _ = compressed.forward_moe(x_cal_moe_cpu, router=None, top_k=k_cap)
            layer_out_insample_cos = _cosine_flat(y_cmp_cal_cpu, y_ref_cal_cpu)
            y_cmp_eval_casc, _ = compressed.forward_moe(x_eval_hat_moe_cpu, router=None, top_k=k_cap)

            h_true_cal_next = x_cal_true_cpu + ef_alpha * y_ref_cal_cpu
            h_hat_cal_next = x_cal_cpu + ef_alpha * y_cmp_cal_cpu
            h_true_eval_next = x_eval_true_cpu + ef_alpha * y_ref_eval_cpu
            h_hat_eval_next = x_eval_hat_cpu + ef_alpha * y_cmp_eval_casc

            # Shared RMS scale guard (applied identically to true & hat -> zero relative drift distortion!)
            cal_rms = float(h_true_cal_next.pow(2).mean().sqrt().item())
            if cal_rms > 4.0:
                s_norm = 1.0 / cal_rms
                h_true_cal_next = h_true_cal_next * s_norm
                h_hat_cal_next = h_hat_cal_next * s_norm
            eval_rms = float(h_true_eval_next.pow(2).mean().sqrt().item())
            if eval_rms > 4.0:
                s_ev = 1.0 / eval_rms
                h_true_eval_next = h_true_eval_next * s_ev
                h_hat_eval_next = h_hat_eval_next * s_ev

            cascade_state["h_true_cal"] = h_true_cal_next
            cascade_state["h_hat_cal"] = h_hat_cal_next
            cascade_state["h_true_eval"] = h_true_eval_next
            cascade_state["h_hat_eval"] = h_hat_eval_next
            cascade_heldout_cos = _cosine_flat(h_hat_eval_next, h_true_eval_next)
            cascade_heldout_drift = _relative_l2_drift(h_hat_eval_next, h_true_eval_next)
            cascade_heldout_mse = float((h_hat_eval_next - h_true_eval_next).pow(2).mean().item())
            del y_ref_cal_cpu, y_cmp_cal_cpu, y_cmp_eval_casc

        if lm_head is not None and target_ids is not None:
            lm_h_cpu = lm_head.detach().to("cpu", dtype=torch.float32)
            tgt_cpu = target_ids.detach().to("cpu")
            n_ppl = min(int(x_eval_true_cpu.shape[0]), int(tgt_cpu.shape[0]))
            ref_logits = F.linear((x_eval_true_cpu[:n_ppl].float() + y_ref_eval_cpu[:n_ppl].float()), lm_h_cpu)
            cmp_logits = F.linear((x_eval_true_cpu[:n_ppl].float() + y_cmp_eval_cpu[:n_ppl].float()), lm_h_cpu)
            ppl_ref = _compute_ppl_from_logits(ref_logits, tgt_cpu[:n_ppl])
            ppl_cmp = _compute_ppl_from_logits(cmp_logits, tgt_cpu[:n_ppl])
            ppl_ratio = ppl_cmp / max(1e-12, ppl_ref)

        # Immediately release layer-local fused-3D cache (~1.6 GiB) before serialization / next layer!
        base_exp_reader.release_cache()  # type: ignore[attr-defined]
        _active_reader_ref[0] = None
        del base_exp_reader, get_exp, get_exp_cold, _eval_ref_moe
    else:
        compressed = CompressedMoELayer(
            layer_idx=layout.layer_idx,
            num_experts=0,
            hero_expert_ids=[],
            cold_expert_ids=[],
            router_gate_bf16=torch.empty((0, 0), dtype=torch.bfloat16),
            backbone_packed=backbone_packed,
            hero_up={},
            hero_down={},
            hero_gate={},
            cold_up=None,
            cold_down=None,
            cold_gate=None,
            layer_report={},
        )
        # Dense layer output cosine across backbone projections (strictly held-out OOS min of compressed matrices)
        layer_out_cos = float(min(hero_cosines)) if hero_cosines else 1.0
        layer_out_drift = 0.0
        if (
            ef_active
            and cascade_state is not None
            and dense_y_true_cal is not None
            and dense_y_cmp_cal is not None
            and dense_y_true_eval is not None
            and dense_y_cmp_eval is not None
        ):
            h_true_cal_next = x_cal_true_cpu + ef_alpha * dense_y_true_cal
            h_hat_cal_next = x_cal_cpu + ef_alpha * dense_y_cmp_cal
            h_true_eval_next = x_eval_true_cpu + ef_alpha * dense_y_true_eval
            h_hat_eval_next = x_eval_hat_cpu + ef_alpha * dense_y_cmp_eval
            cal_rms = float(h_true_cal_next.pow(2).mean().sqrt().item())
            if cal_rms > 4.0:
                h_true_cal_next = h_true_cal_next * (1.0 / cal_rms)
                h_hat_cal_next = h_hat_cal_next * (1.0 / cal_rms)
            eval_rms = float(h_true_eval_next.pow(2).mean().sqrt().item())
            if eval_rms > 4.0:
                h_true_eval_next = h_true_eval_next * (1.0 / eval_rms)
                h_hat_eval_next = h_hat_eval_next * (1.0 / eval_rms)
            cascade_state["h_true_cal"] = h_true_cal_next
            cascade_state["h_hat_cal"] = h_hat_cal_next
            cascade_state["h_true_eval"] = h_true_eval_next
            cascade_state["h_hat_eval"] = h_hat_eval_next
            cascade_heldout_cos = _cosine_flat(h_hat_eval_next, h_true_eval_next)
            cascade_heldout_drift = _relative_l2_drift(h_hat_eval_next, h_true_eval_next)
            cascade_heldout_mse = float((h_hat_eval_next - h_true_eval_next).pow(2).mean().item())

    _track_bytes(packed_bytes)
    total_params = max(1, orig_bf16_bytes // 2)
    eff_bpw = round(8.0 * packed_bytes / float(total_params), 4)
    min_hero_obs = float(min(hero_cosines)) if hero_cosines else 1.0
    mean_hero_obs = float(np.mean(hero_cosines)) if hero_cosines else 1.0
    min_hero_w_obs = float(min(hero_weight_cosines)) if hero_weight_cosines else 1.0
    mean_hero_w_obs = float(np.mean(hero_weight_cosines)) if hero_weight_cosines else 1.0
    min_warm_obs = float(min(warm_cosines)) if warm_cosines else 1.0
    min_warm_w_obs = float(min(warm_weight_cosines)) if warm_weight_cosines else None
    min_cold_obs = float(min(cold_cosines)) if cold_cosines else 1.0
    min_cold_w_obs = float(min(cold_weight_cosines)) if cold_weight_cosines else None
    mean_cold_w_obs = float(np.mean(cold_weight_cosines)) if cold_weight_cosines else None
    all_weight_cos = [
        *hero_weight_cosines,
        *warm_weight_cosines,
        *cold_weight_cosines,
    ]
    min_weight_all_obs = float(min(all_weight_cos)) if all_weight_cos else 1.0
    mean_cold_bpw_obs = float(np.mean(cold_bpw_vals)) if cold_bpw_vals else None

    failures: list[str] = []
    if min_hero_obs < compressor.min_hero_cosine:
        failures.append(f"hero_cosine {min_hero_obs:.6f} < {compressor.min_hero_cosine:.6f}")
    if warm_cosines and min_warm_obs < eff_warm_cos_gate:
        failures.append(f"warm_cosine {min_warm_obs:.6f} < {eff_warm_cos_gate:.6f}")
    if cold_cosines and min_cold_obs < eff_cold_cos_gate:
        failures.append(f"cold_cosine {min_cold_obs:.6f} < {eff_cold_cos_gate:.6f}")
    if min_weight_cosine is not None and min_weight_all_obs < float(min_weight_cosine):
        failures.append(f"weight_space_cosine {min_weight_all_obs:.6f} < {float(min_weight_cosine):.6f}")
    if max_col_scale_ratio is not None and layer_max_col_scale_ratio > float(max_col_scale_ratio) + 1e-4:
        failures.append(
            f"col_scales_max_min_ratio {layer_max_col_scale_ratio:.4f} > {float(max_col_scale_ratio):.4f}"
        )
    if max_cold_bpw is not None and mean_cold_bpw_obs is not None and mean_cold_bpw_obs > float(max_cold_bpw):
        failures.append(f"cold_bits_per_weight {mean_cold_bpw_obs:.4f} > {float(max_cold_bpw):.4f}")
    if layer_out_cos < compressor.min_layer_output_cosine:
        failures.append(f"layer_output_cosine {layer_out_cos:.6f} < {compressor.min_layer_output_cosine:.6f}")
    if ppl_ratio is not None and ppl_ratio > compressor.max_ppl_ratio:
        failures.append(f"ppl_ratio {ppl_ratio:.6f} > {compressor.max_ppl_ratio:.6f}")

    speed_codesign_summary: dict[str, Any] | None = None
    if sc_active and sc_bp is not None:
        speed_codesign_summary = {
            "enabled": True,
            "mode": str(speed_codesign),
            "blueprint": str(sc_bp.name),
            "arch": str(sc_bp.arch),
            "rmsnorm_folded_count": int(sc_rmsnorm_folded_count),
            "rmsnorm_fold_max_err": float(sc_rmsnorm_fold_max_err),
            "rotation_pairs_folded": int(sc_rotation_pairs_folded),
            "rotation_ortho_max_err": float(sc_rotation_ortho_max_err),
            "swiglu_gauge_balanced_experts": int(sc_swiglu_gauge_balanced),
            "l2_ordering_applied": bool(sc_l2_res is not None),
            "l2_method": str(sc_l2_res.method_selected) if sc_l2_res is not None else None,
            "l2_mean_span_before": float(sc_l2_res.mean_span_before) if sc_l2_res is not None else None,
            "l2_mean_span_after": float(sc_l2_res.mean_span_after) if sc_l2_res is not None else None,
            "l2_span_reduction_pct": float(sc_l2_res.span_reduction_pct) if sc_l2_res is not None else 0.0,
            "l2_window_locality_before": float(sc_l2_res.window_locality_before) if sc_l2_res is not None else None,
            "l2_window_locality_after": float(sc_l2_res.window_locality_after) if sc_l2_res is not None else None,
            "sparsity_24_min_oos_cosine": float(sc_bp.sparsity_min_oos_cosine),
            "sparsity_24_accepted": int(sc_sp24_accepted),
            "sparsity_24_kept_dense": int(sc_sp24_kept_dense),
            "sparsity_24_mean_accepted_oos_cos": (
                round(float(np.mean(sc_sp24_accepted_cos_list)), 6) if sc_sp24_accepted_cos_list else None
            ),
            "extra_storage_bytes": 0,
            "extra_runtime_ops": 0,
        }
        if verbose:
            l2_tag = (
                f" l2_span={sc_l2_res.mean_span_before:.2f}->{sc_l2_res.mean_span_after:.2f} "
                f"(-{sc_l2_res.span_reduction_pct:.1f}%)"
                if sc_l2_res is not None
                else ""
            )
            print(
                f"[layer {int(layer_seq):02d}/{int(total_layers):02d}] stage=speed_codesign ({speed_codesign}/{sc_bp.arch}) "
                f"norms_folded={sc_rmsnorm_folded_count} rot_pairs={sc_rotation_pairs_folded} "
                f"gauge={sc_swiglu_gauge_balanced}{l2_tag} "
                f"sp24_acc={sc_sp24_accepted} sp24_dense={sc_sp24_kept_dense}",
                flush=True,
            )

    report = {
        "layer_idx": int(layout.layer_idx),
        "layer_kind": "moe" if is_moe else "dense",
        "expert_layout": layout.expert_layout,
        "fused_3d_cache_enabled": bool(fused_3d_cache_enabled),
        "turbo_codec_enabled": bool(turbo_codec),
        "turbo_codec_used": bool(layer_turbo_used),
        "turbo_snap_backend": layer_turbo_snap_backend,
        "turbo_tans_backend": layer_turbo_tans_backend,
        "device": str(compute_device),
        "warm_codec": warm_codec,
        "cold_codec": cold_codec,
        "stack_shared_basis": use_shared,
        "num_experts": n_exp,
        "hero_count": len(hero_ids),
        "warm_count": len(warm_ids),
        "cold_count": len(cold_ids),
        "backbone_matrices": len(backbone_packed),
        "orig_bf16_bytes": orig_bf16_bytes,
        "packed_bytes": packed_bytes,
        "effective_bits_per_weight": eff_bpw,
        "cold_bits_per_weight": round(mean_cold_bpw_obs, 4) if mean_cold_bpw_obs is not None else None,
        "max_cold_bpw": float(max_cold_bpw) if max_cold_bpw is not None else None,
        "compression_vs_bf16_x": round(orig_bf16_bytes / max(1.0, float(packed_bytes)), 3),
        "heldout_oos_evaluated": True,
        "heldout_eval_tokens": int(x_eval_true_cpu.shape[0]),
        "uses_ldlq": bool(layer_used_ldlq),
        "col_scales_max_min_ratio": round(float(layer_max_col_scale_ratio), 6),
        "hero_min_cosine": round(min_hero_obs, 6),
        "hero_mean_cosine": round(mean_hero_obs, 6),
        "hero_weight_min_cosine": round(min_hero_w_obs, 6),
        "hero_weight_mean_cosine": round(mean_hero_w_obs, 6),
        "warm_min_cosine": round(min_warm_obs, 6) if warm_cosines else None,
        "warm_weight_min_cosine": round(min_warm_w_obs, 6) if min_warm_w_obs is not None else None,
        "cold_min_cosine": round(min_cold_obs, 6) if cold_cosines else None,
        "cold_weight_min_cosine": round(min_cold_w_obs, 6) if min_cold_w_obs is not None else None,
        "cold_weight_mean_cosine": round(mean_cold_w_obs, 6) if mean_cold_w_obs is not None else None,
        "cold_swiglu_oos_cosine": round(cold_swiglu_oos_cos, 6) if cold_swiglu_oos_cos is not None else None,
        "weight_space_min_cosine": round(min_weight_all_obs, 6),
        "layer_output_cosine": round(layer_out_cos, 6),
        "layer_output_drift": round(layer_out_drift, 6),
        "layer_output_insample_cosine": round(layer_out_insample_cos, 6) if layer_out_insample_cos is not None else None,
        "error_feedback_cascade": bool(ef_active),
        "error_feedback_applied_count": int(ef_applied_count),
        "cascade_heldout_cosine": round(cascade_heldout_cos, 6) if cascade_heldout_cos is not None else None,
        "cascade_heldout_drift": round(cascade_heldout_drift, 6) if cascade_heldout_drift is not None else None,
        "cascade_heldout_mse": round(cascade_heldout_mse, 8) if cascade_heldout_mse is not None else None,
        "ot_align_enabled": bool(ot_align),
        "ot_align_applied": bool(ot_align_summary["applied"]) if ot_align_summary is not None else False,
        "ot_align_method": str(ot_align_summary["method_used"]) if ot_align_summary is not None else (str(ot_align_method) if ot_align else None),
        "ot_align_variance_reduction_pct": float(ot_align_summary["variance_reduction_pct"]) if ot_align_summary is not None else 0.0,
        "ot_align_residual_norm_reduction_pct": float(ot_align_summary["residual_norm_reduction_pct"]) if ot_align_summary is not None else 0.0,
        "ot_align_extra_bytes": 0,
        "ot_align_extra_runtime_ops": 0,
        "voronoi_heal_enabled": bool(voronoi_heal),
        "voronoi_heal_mode": str(voronoi_heal_mode) if voronoi_heal else None,
        "voronoi_turbo_enabled": bool(turbo_voronoi),
        "voronoi_turbo_used": bool(voronoi_summary["turbo_voronoi"]) if voronoi_summary is not None else False,
        "voronoi_batch_size_used": int(voronoi_summary["batch_size_used"]) if voronoi_summary is not None else 0,
        "voronoi_block_chunk_used": int(voronoi_summary["block_chunk_used"]) if voronoi_summary is not None else 0,
        "voronoi_heal_device": str(voronoi_summary["device"]) if voronoi_summary is not None else None,
        "voronoi_flips_accepted": int(voronoi_summary["flips_accepted"]) if voronoi_summary is not None else 0,
        "voronoi_experts_accepted": int(voronoi_summary["experts_accepted"]) if voronoi_summary is not None else 0,
        "voronoi_elapsed_s": float(voronoi_summary["elapsed_s"]) if voronoi_summary is not None else 0.0,
        "voronoi_rolled_back": bool(voronoi_summary["rolled_back"]) if voronoi_summary is not None else False,
        "voronoi_rollback_reason": str(voronoi_summary["rollback_reason"]) if voronoi_summary is not None else "",
        "voronoi_oos_mse_before": voronoi_summary["oos_mse_before"] if voronoi_summary is not None else None,
        "voronoi_oos_mse_after": voronoi_summary["oos_mse_after"] if voronoi_summary is not None else None,
        "voronoi_oos_cos_before": voronoi_summary["oos_cos_before"] if voronoi_summary is not None else None,
        "voronoi_oos_cos_after": voronoi_summary["oos_cos_after"] if voronoi_summary is not None else None,
        "voronoi_extra_bytes": int(voronoi_summary["extra_bytes"]) if voronoi_summary is not None else 0,
        "speed_codesign": speed_codesign_summary,
        "ppl_ref": round(ppl_ref, 6) if ppl_ref is not None else None,
        "ppl_compressed": round(ppl_cmp, 6) if ppl_cmp is not None else None,
        "ppl_ratio": round(ppl_ratio, 6) if ppl_ratio is not None else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "gate_passed": len(failures) == 0,
        "gate_failures": failures,
    }
    compressed.layer_report = report
    del x_cal, x_cal_true, x_eval, router_gate
    _cleanup_device_cache(compute_device)
    return compressed, passthrough, peak_tensor_bytes


def _partition_global_keys(
    store: StreamingCheckpointStore,
    global_keys: list[str],
    *,
    max_chunk_bytes: int = 2 * 1024 * 1024 * 1024,
    ple_target_bpw: float = DEFAULT_PLE_TARGET_BPW,
    ple_codec: str = "auto",
) -> list[list[str]]:
    """Group global keys into bounded output chunks (<= 2 GiB each) via header-only size reads.

    Giant PLE/N-gram lookup shards (`_is_ple_embedding_key`) are compressed 1-at-a-time via 0-SVD
    `ple_e8_2bit` (~2.125 b/w, `cos >= 0.94`, O(1) direct row lookup) or legacy Deadzone `ple_e8_tans`,
    so they are bucketed by estimated compressed output size while peak RAM remains strictly bounded!
    """
    if not global_keys:
        return []
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    cap = max(1, int(max_chunk_bytes))
    eff_ple_bpw = 2.15 if (ple_codec == "ple_e8_2bit" or (ple_codec == "auto" and float(ple_target_bpw) > 1.15)) else float(ple_target_bpw)
    ple_ratio = min(1.0, max(0.04, (eff_ple_bpw / 16.0) * 1.25))
    for k in global_keys:
        dtype_str, shape, nbytes = store.get_tensor_info(k)
        is_ple_2d = (
            _is_ple_embedding_key(k)
            and dtype_str in ("BF16", "F16", "F32", "F64")
            and len(shape) == 2
            and min(int(shape[0]), int(shape[1])) >= 8
        )
        eff_bytes = max(4096, int(nbytes * ple_ratio)) if is_ple_2d else int(nbytes)
        if cur and (cur_bytes + eff_bytes > cap):
            chunks.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(k)
        cur_bytes += eff_bytes
    if cur:
        chunks.append(cur)
    return chunks


def compress_hf_model_streaming(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    codec: str | None = None,
    stack_all: bool = False,
    iq_hq: bool = False,
    safe_iq_preset: bool = False,
    compress_mode: str = "llm",
    top_m_hero: int = 16,
    top_m_warm: int = -1,
    hero_svd_rank: int = 16,
    warm_tower_rank: int = 16,
    cold_shared_rank: int = 16,
    cold_core_mode: str = "diagonal",
    warm_codec: str = "nvfp4_lorc",
    cold_codec: str = "bitnet158",
    cold_e8_mode: str = "e8_1p6bit",
    stack_shared_basis: bool | None = None,
    use_full_hessian: bool = False,
    use_ldlq: bool | None = None,
    safe_ldlq_guard: bool = True,
    ldlq_damp_ratio: float | None = None,
    max_col_scale_ratio: float | None = None,
    min_hero_cosine: float = 0.9990,
    min_warm_cosine: float | None = None,
    min_cold_cosine: float | None = None,
    min_weight_cosine: float | None = None,
    min_layer_output_cosine: float | None = None,
    max_cold_bpw: float | None = None,
    max_ppl_ratio: float = 1.02,
    max_ram_gib: float = 10.0,
    auto_escalate: bool = True,
    compress_embeddings: bool = False,
    ple_codec: str = "auto",
    ple_target_bpw: float = DEFAULT_PLE_TARGET_BPW,
    ple_min_cosine: float | None = None,
    error_feedback: bool = False,
    error_feedback_gain: float = 0.65,
    error_feedback_ridge: float = 0.05,
    error_feedback_residual_scale: float = 0.25,
    ot_align: bool | None = None,
    ot_align_method: str = "auto",
    voronoi_heal: bool = False,
    voronoi_heal_passes: int = 2,
    voronoi_heal_mode: str = "zero_byte",
    calibration_activations: torch.Tensor | None = None,
    voronoi_train_target_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    voronoi_val_target_transform: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    max_global_shard_bytes: int = 2 * 1024 * 1024 * 1024,
    cal_tokens: int | None = None,
    heldout_eval_tokens: int = DEFAULT_HELDOUT_EVAL_TOKENS,
    turbo_codec: bool = True,
    turbo_voronoi: bool | None = None,
    voronoi_batch_size: int = DEFAULT_VORONOI_BATCH_SIZE,
    voronoi_block_chunk: int = DEFAULT_VORONOI_BLOCK_CHUNK,
    speed_codesign: str = "off",
    reader_backend: str = "auto",
    device: str = "auto",
    resume: bool = False,
    seed: int = 2026,
    layer_hook: Callable[[int, dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-compress a sharded HF MoE checkpoint layer-by-layer with hardened held-out OOS gates & `--resume`."""
    t0 = time.perf_counter()
    if str(cold_e8_mode) not in ("e8_1p6bit", "e8_1bit"):
        raise ValueError(f"Unsupported cold_e8_mode {cold_e8_mode!r}; expected 'e8_1p6bit' or 'e8_1bit'")
    if str(ple_codec) not in PLE_CODECS:
        raise ValueError(f"Unsupported ple_codec {ple_codec!r}; expected one of {PLE_CODECS}")
    if not (0.35 <= float(ple_target_bpw) <= 2.50):
        raise ValueError(f"ple_target_bpw must be in [0.35, 2.50], got {ple_target_bpw}")
    if not math.isfinite(float(error_feedback_gain)) or not (0.0 <= float(error_feedback_gain) <= 1.5):
        raise ValueError(f"error_feedback_gain must be in [0.0, 1.5], got {error_feedback_gain}")
    if not math.isfinite(float(error_feedback_ridge)) or float(error_feedback_ridge) <= 0.0:
        raise ValueError(f"error_feedback_ridge must be finite and > 0, got {error_feedback_ridge}")
    if not math.isfinite(float(error_feedback_residual_scale)) or float(error_feedback_residual_scale) <= 0.0:
        raise ValueError(
            f"error_feedback_residual_scale must be finite and > 0, got {error_feedback_residual_scale}"
        )
    if str(voronoi_heal_mode) not in VORONOI_HEAL_MODES:
        raise ValueError(f"Unsupported voronoi_heal_mode {voronoi_heal_mode!r}; expected one of {VORONOI_HEAL_MODES}")
    if int(voronoi_heal_passes) < 1:
        raise ValueError(f"voronoi_heal_passes must be >= 1, got {voronoi_heal_passes}")
    if int(voronoi_batch_size) < 0:
        raise ValueError(f"voronoi_batch_size must be >= 0 (0=auto), got {voronoi_batch_size}")
    if int(voronoi_block_chunk) < 1:
        raise ValueError(f"voronoi_block_chunk must be >= 1, got {voronoi_block_chunk}")
    if str(ot_align_method) not in OT_ALIGN_METHODS:
        raise ValueError(f"Unsupported ot_align_method {ot_align_method!r}; expected one of {OT_ALIGN_METHODS}")
    if str(speed_codesign) not in SPEED_CODESIGN_MODES:
        raise ValueError(f"Unsupported speed_codesign {speed_codesign!r}; expected one of {SPEED_CODESIGN_MODES}")
    eff_ot_align = bool(iq_hq) if ot_align is None else bool(ot_align)

    eff_safe_iq = bool(safe_iq_preset or iq_hq)
    eff_safe_ldlq_guard = bool(safe_ldlq_guard or eff_safe_iq)
    eff_ldlq_damp = (
        float(ldlq_damp_ratio)
        if ldlq_damp_ratio is not None
        else (DEFAULT_IQ_HQ_LDLQ_DAMP_RATIO if eff_safe_iq else 0.01)
    )
    if not math.isfinite(eff_ldlq_damp) or eff_ldlq_damp <= 0.0:
        raise ValueError(f"ldlq_damp_ratio must be finite and > 0, got {eff_ldlq_damp}")
    eff_max_col_scale = (
        float(max_col_scale_ratio)
        if max_col_scale_ratio is not None
        else (DEFAULT_IQ_HQ_MAX_COL_SCALE_RATIO if eff_safe_iq else None)
    )
    if eff_max_col_scale is not None and (not math.isfinite(eff_max_col_scale) or eff_max_col_scale < 1.0):
        raise ValueError(f"max_col_scale_ratio must be finite and >= 1.0, got {eff_max_col_scale}")
    eff_ple_codec = "ple_e8_2bit" if (iq_hq and ple_codec == "auto") else str(ple_codec)
    eff_ple_min_cos = (
        float(ple_min_cosine)
        if ple_min_cosine is not None
        else (DEFAULT_IQ_HQ_PLE_MIN_COSINE if eff_safe_iq else None)
    )
    eff_error_feedback = bool(error_feedback or iq_hq)
    eff_cal_tokens = (
        max(4, int(cal_tokens))
        if cal_tokens is not None
        else (DEFAULT_IQ_HQ_CAL_TOKENS if iq_hq else DEFAULT_CAL_TOKENS)
    )
    eff_heldout_tokens = max(16, int(heldout_eval_tokens))

    compute_device = resolve_compression_device(device)
    offload_gpu = compute_device.type != "cpu"
    # Wave 37C: Default ON whenever `--voronoi-heal` runs on CUDA or when `--turbo-codec` is set!
    eff_turbo_voronoi = (
        (compute_device.type == "cuda" or bool(turbo_codec))
        if turbo_voronoi is None
        else bool(turbo_voronoi)
    )
    src_dir = Path(model_dir).resolve()
    dst_dir = Path(output_dir).resolve()
    if src_dir == dst_dir:
        raise ValueError("output_dir must be distinct from model_dir")

    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    parsed_cfg = parse_hf_moe_config(cfg_raw)
    top_k = max(1, int(parsed_cfg["top_k"] or 8))
    hidden_size = int(parsed_cfg["hidden_size"] or 0)

    uni = resolve_unified_codec_preset(
        codec=codec,
        stack_all=stack_all,
        iq_hq=iq_hq,
        cold_codec=cold_codec,
        warm_codec=warm_codec,
        stack_shared_basis=stack_shared_basis,
        compress_embeddings=compress_embeddings,
        top_m_hero=top_m_hero,
        top_m_warm=top_m_warm,
        compress_mode=compress_mode,
    )
    eff_unified_codec = uni["unified_codec"]
    eff_compress_mode = str(uni["compress_mode"])
    cold_codec = str(uni["cold_codec"])
    warm_codec = str(uni["warm_codec"])
    stack_shared_basis = uni["stack_shared_basis"]
    compress_embeddings = bool(uni["compress_embeddings"])
    eff_top_m_hero = max(0, int(uni["top_m_hero"]))
    eff_top_m_warm = int(uni["top_m_warm"])

    iq_hq_cold_floor = 0.88 if (iq_hq and min_cold_cosine is None) else min_cold_cosine
    iq_hq_weight_floor = 0.88 if (iq_hq and min_weight_cosine is None) else min_weight_cosine
    resolved_opts = _resolve_codec_options(
        cold_codec=cold_codec,
        warm_codec=warm_codec,
        stack_shared_basis=stack_shared_basis,
        top_m_hero=eff_top_m_hero,
        top_m_warm=eff_top_m_warm,
        num_experts=int(parsed_cfg["num_experts"] or 0),
        min_warm_cosine=min_warm_cosine,
        min_cold_cosine=iq_hq_cold_floor,
        min_hero_cosine=min_hero_cosine,
    )
    eff_stack_shared = bool(resolved_opts["stack_shared_basis"])
    eff_warm_cos = float(resolved_opts["min_warm_cosine"])
    eff_cold_cos = float(resolved_opts["min_cold_cosine"])
    if min_layer_output_cosine is None:
        if iq_hq:
            eff_layer_out_cos = 0.88
        else:
            eff_layer_out_cos = 0.960 if cold_codec in ("cross_expert_motif", "leech24_tans") else 0.990
    else:
        eff_layer_out_cos = float(min_layer_output_cosine)

    compressor = StreamingZeroLossMoECompressor(
        top_m_hero=max(1, eff_top_m_hero),
        hero_svd_rank=hero_svd_rank,
        cold_shared_rank=cold_shared_rank,
        cold_core_mode=cold_core_mode,
        use_full_hessian=use_full_hessian,
        min_hero_cosine=min_hero_cosine,
        min_cold_cosine=eff_cold_cos,
        min_layer_output_cosine=eff_layer_out_cos,
        max_ppl_ratio=max_ppl_ratio,
        max_ram_gib=max_ram_gib,
        auto_escalate=auto_escalate,
        fail_closed=True,
        seed=seed,
    )

    config_snapshot = {
        "unified_codec": eff_unified_codec,
        "stack_all": bool(stack_all),
        "iq_hq": bool(iq_hq),
        "safe_iq_preset": eff_safe_iq,
        "compress_mode": eff_compress_mode,
        "top_m_hero": eff_top_m_hero,
        "top_m_warm": eff_top_m_warm,
        "hero_svd_rank": compressor.hero_svd_rank,
        "warm_tower_rank": int(warm_tower_rank),
        "cold_shared_rank": compressor.cold_shared_rank,
        "cold_core_mode": compressor.cold_core_mode,
        "warm_codec": warm_codec,
        "cold_codec": cold_codec,
        "cold_e8_mode": str(cold_e8_mode),
        "stack_shared_basis": eff_stack_shared,
        "use_full_hessian": compressor.use_full_hessian,
        "use_ldlq": use_ldlq,
        "safe_ldlq_guard": eff_safe_ldlq_guard,
        "ldlq_damp_ratio": round(eff_ldlq_damp, 6),
        "max_col_scale_ratio": float(eff_max_col_scale) if eff_max_col_scale is not None else None,
        "min_hero_cosine": compressor.min_hero_cosine,
        "min_warm_cosine": eff_warm_cos,
        "min_cold_cosine": eff_cold_cos,
        "min_weight_cosine": float(iq_hq_weight_floor) if iq_hq_weight_floor is not None else None,
        "min_layer_output_cosine": compressor.min_layer_output_cosine,
        "max_cold_bpw": float(max_cold_bpw) if max_cold_bpw is not None else None,
        "max_ppl_ratio": compressor.max_ppl_ratio,
        "max_ram_gib": compressor.max_ram_gib,
        "auto_escalate": compressor.auto_escalate,
        "compress_embeddings": bool(compress_embeddings),
        "ple_codec": eff_ple_codec,
        "ple_target_bpw": float(ple_target_bpw),
        "ple_min_cosine": float(eff_ple_min_cos) if eff_ple_min_cos is not None else None,
        "error_feedback": eff_error_feedback,
        "error_feedback_gain": float(error_feedback_gain) if eff_error_feedback else 0.0,
        "error_feedback_ridge": float(error_feedback_ridge) if eff_error_feedback else 0.0,
        "error_feedback_residual_scale": float(error_feedback_residual_scale) if eff_error_feedback else 0.0,
        "ot_align": bool(eff_ot_align),
        "ot_align_method": str(ot_align_method) if eff_ot_align else "off",
        "voronoi_heal": bool(voronoi_heal),
        "voronoi_heal_passes": int(voronoi_heal_passes) if voronoi_heal else 0,
        "voronoi_heal_mode": str(voronoi_heal_mode) if voronoi_heal else "off",
        "cal_tokens": int(eff_cal_tokens),
        "heldout_eval_tokens": int(eff_heldout_tokens),
        "seed": int(seed),
    }
    if str(speed_codesign) != "off":
        config_snapshot["speed_codesign"] = str(speed_codesign)
    config_fp = _sha256_canonical(config_snapshot)

    dst_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = dst_dir / ".resume_state"
    resume_dir.mkdir(parents=True, exist_ok=True)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    peak_traced_bytes = 0
    peak_tensor_bytes = 0

    try:
        with StreamingCheckpointStore(src_dir, reader_backend=reader_backend) as store:
            layouts, global_keys = _discover_checkpoint_layers(store)
            if not layouts and not global_keys:
                raise ValueError(f"Checkpoint in {src_dir} contains zero tensors")
            if eff_compress_mode == "llm":
                stripped_omni_keys = [k for k in global_keys if _is_omni_aux_key(k)]
                active_global_keys = [k for k in global_keys if not _is_omni_aux_key(k)]
                preserved_omni_keys: list[str] = []
            else:
                stripped_omni_keys = []
                active_global_keys = list(global_keys)
                preserved_omni_keys = [k for k in global_keys if _is_omni_aux_key(k)]
            global_chunks = _partition_global_keys(
                store,
                active_global_keys,
                max_chunk_bytes=max_global_shard_bytes,
                ple_target_bpw=ple_target_bpw,
                ple_codec=eff_ple_codec,
            )
            total_shards = len(layouts) + len(global_chunks)

            weight_map_out: dict[str, str] = {}
            shard_records: list[dict[str, Any]] = []
            layer_reports: list[dict[str, Any]] = []
            resumed_layers: list[int] = []
            compressed_layers: list[int] = []
            total_shard_bytes = 0

            # Optional caller-provided real calibration/OOS activations OR checkpoint embedding subspace factor (Wave 30C)
            external_cal_eval: tuple[torch.Tensor, torch.Tensor] | None = None
            voronoi_probe_factor: torch.Tensor | None = None
            if calibration_activations is not None:
                cal_raw = calibration_activations.detach().to("cpu", dtype=torch.float32)
                if cal_raw.ndim != 2 or int(cal_raw.shape[0]) < 16 or int(cal_raw.shape[1]) != hidden_size:
                    raise ValueError(
                        f"calibration_activations must be 2D (>=16, {hidden_size}), got {tuple(cal_raw.shape)}"
                    )
                if not bool(torch.isfinite(cal_raw).all().item()):
                    raise ValueError("calibration_activations contain NaN or Inf")
                if eff_turbo_voronoi:
                    from qwen_learning.blackwell_turbo_voronoi_healer import split_train_val_indices  # noqa: PLC0415
                else:
                    from qwen_learning.lattice_voronoi_kl_healer import split_train_val_indices  # noqa: PLC0415

                cal_idx, eval_idx = split_train_val_indices(
                    int(cal_raw.shape[0]), val_fraction=0.25, min_val_samples=4, seed=int(seed) + 7_919_000,
                )
                external_cal_eval = (cal_raw[cal_idx].contiguous(), cal_raw[eval_idx].contiguous())
            elif voronoi_heal and hidden_size > 0:
                voronoi_probe_factor = _extract_embedding_subspace_factor(store, active_global_keys, hidden_size)

            # Optional Wave 20B Cross-Layer Error-Feedback Cascade state (O(1) tiny CPU tensors!)
            cascade_state: dict[str, Any] | None = None
            if eff_error_feedback and hidden_size > 0:
                if external_cal_eval is not None:
                    h0_cal = external_cal_eval[0].clone()
                    h0_eval = external_cal_eval[1].clone()
                elif voronoi_heal and voronoi_probe_factor is not None:
                    h0_cal = _sample_subspace_probes(voronoi_probe_factor, eff_cal_tokens, seed=int(seed) + 42_001)
                    h0_eval = _sample_subspace_probes(voronoi_probe_factor, eff_heldout_tokens, seed=int(seed) + 7_919_000)
                else:
                    g_casc_cal = torch.Generator(device="cpu").manual_seed(int(seed) + 42_001)
                    h0_cal = torch.randn((eff_cal_tokens, hidden_size), generator=g_casc_cal, dtype=torch.float32)
                    g_casc_eval = torch.Generator(device="cpu").manual_seed(int(seed) + 7_919_000)
                    h0_eval = torch.randn((eff_heldout_tokens, hidden_size), generator=g_casc_eval, dtype=torch.float32)
                cascade_state = {
                    "h_true_cal": h0_cal,
                    "h_hat_cal": h0_cal.clone(),
                    "h_true_eval": h0_eval,
                    "h_hat_eval": h0_eval.clone(),
                    "alpha": float(error_feedback_residual_scale),
                    "feedback_gain": float(error_feedback_gain),
                    "ridge_frac": float(error_feedback_ridge),
                }

            # Stream every layer ONE AT A TIME
            fresh_layers_done = 0
            fresh_elapsed_total = 0.0
            total_layers_count = len(layouts)
            for seq_i, layout in enumerate(layouts, start=1):
                shard_name = f"model-{seq_i:05d}-of-{total_shards:05d}.safetensors"
                shard_path = dst_dir / shard_name
                rstate_path = resume_dir / f"layer_{layout.layer_idx:05d}.json"
                casc_resume_path = resume_dir / f"cascade_layer_{layout.layer_idx:05d}.safetensors"

                # Check crash-safe SHA-256 verified resume state
                resumed_ok = False
                if resume and rstate_path.is_file():
                    rs = json.loads(rstate_path.read_text(encoding="utf-8"))
                    if rs.get("config_fingerprint") != config_fp:
                        raise ValueError(
                            f"Cannot --resume layer {layout.layer_idx}: compression settings changed "
                            f"(saved={rs.get('config_fingerprint', '')[:12]} vs current={config_fp[:12]})"
                        )
                    if rs.get("shard_file") == shard_name and shard_path.is_file():
                        actual_sha = _sha256_file(shard_path)
                        if actual_sha == rs.get("shard_sha256"):
                            resumed_ok = True
                            if cascade_state is not None and casc_resume_path.is_file():
                                with _PreadSafetensorsFile(casc_resume_path) as cpf:
                                    for ck in ("h_true_cal", "h_hat_cal", "h_true_eval", "h_hat_eval"):
                                        cascade_state[ck] = cpf.get_tensor(ck).to(torch.float32)
                            for tk in rs["tensor_names"]:
                                weight_map_out[tk] = shard_name
                            shard_records.append({
                                "shard_file": shard_name,
                                "kind": "layer",
                                "layer_idx": layout.layer_idx,
                                "bytes": int(rs["shard_bytes"]),
                                "sha256": actual_sha,
                                "tensor_count": len(rs["tensor_names"]),
                                "resumed": True,
                            })
                            total_shard_bytes += int(rs["shard_bytes"])
                            layer_reports.append(rs["layer_report"])
                            resumed_layers.append(layout.layer_idx)
                            if verbose:
                                print(
                                    f"[RESUME SKIP] layer {layout.layer_idx:03d} -> {shard_name} "
                                    f"(sha256={actual_sha[:12]} verified)",
                                    flush=True,
                                )
                            if layer_hook is not None:
                                layer_hook(layout.layer_idx, rs["layer_report"])

                if resumed_ok:
                    continue

                # Fresh streaming compression of this layer
                cmp_layer, passthrough, lyr_tensor_bytes = _compress_single_layer_streaming(
                    store,
                    layout,
                    compressor,
                    top_k=top_k,
                    cal_tokens=eff_cal_tokens,
                    hidden_size=hidden_size,
                    warm_codec=warm_codec,
                    cold_codec=cold_codec,
                    cold_e8_mode=cold_e8_mode,
                    stack_shared_basis=eff_stack_shared,
                    top_m_hero=eff_top_m_hero,
                    top_m_warm=eff_top_m_warm,
                    warm_tower_rank=warm_tower_rank,
                    min_warm_cosine=eff_warm_cos,
                    min_cold_cosine=eff_cold_cos,
                    min_weight_cosine=iq_hq_weight_floor,
                    max_cold_bpw=max_cold_bpw,
                    use_ldlq=use_ldlq,
                    safe_ldlq_guard=eff_safe_ldlq_guard,
                    ldlq_damp_ratio=eff_ldlq_damp,
                    max_col_scale_ratio=eff_max_col_scale,
                    heldout_eval_tokens=eff_heldout_tokens,
                    cascade_state=cascade_state,
                    ot_align=bool(eff_ot_align),
                    ot_align_method=str(ot_align_method),
                    voronoi_heal=bool(voronoi_heal),
                    voronoi_heal_passes=int(voronoi_heal_passes),
                    voronoi_heal_mode=str(voronoi_heal_mode),
                    voronoi_probe_factor=voronoi_probe_factor,
                    external_cal_eval=external_cal_eval,
                    voronoi_train_target_transform=voronoi_train_target_transform,
                    voronoi_val_target_transform=voronoi_val_target_transform,
                    turbo_codec=bool(turbo_codec),
                    turbo_voronoi=bool(eff_turbo_voronoi),
                    voronoi_batch_size=int(voronoi_batch_size),
                    voronoi_block_chunk=int(voronoi_block_chunk),
                    speed_codesign=str(speed_codesign),
                    model_type=str(parsed_cfg["model_type"]),
                    device=compute_device,
                    verbose=verbose,
                    layer_seq=seq_i,
                    total_layers=total_layers_count,
                )
                rep = cmp_layer.layer_report

                if lyr_tensor_bytes > peak_tensor_bytes:
                    peak_tensor_bytes = lyr_tensor_bytes
                _, cur_peak_py = tracemalloc.get_traced_memory()
                if cur_peak_py > peak_traced_bytes:
                    peak_traced_bytes = cur_peak_py
                cur_peak_gib = (peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3)

                failures = list(rep["gate_failures"])
                if cur_peak_gib > compressor.max_ram_gib:
                    failures.append(f"peak_ram_gib {cur_peak_gib:.6f} > {compressor.max_ram_gib:.6f}")

                if failures:
                    del cmp_layer, passthrough
                    store.release_all()
                    gc.collect()
                    _cleanup_device_cache(compute_device)
                    raise CompressionGateError(
                        f"Fail-closed gate rejected layer {layout.layer_idx}: {'; '.join(failures[:6])}"
                    )

                tensors_out, layer_spec = serialize_compressed_layer(
                    cmp_layer,
                    layer_prefix=layout.layer_prefix,
                    router_key=layout.router_key or "",
                    passthrough_tensors=passthrough,
                    layer_kind=rep["layer_kind"],
                )
                meta_out = {
                    "format": INDEX_FORMAT,
                    "helix_layer_spec": json.dumps(layer_spec, separators=(",", ":"), ensure_ascii=False),
                }
                shard_bytes, shard_sha = _atomic_save_safetensors(shard_path, tensors_out, metadata=meta_out)
                tensor_names = sorted(tensors_out.keys())
                for tk in tensor_names:
                    weight_map_out[tk] = shard_name

                if cascade_state is not None:
                    _atomic_save_safetensors(
                        casc_resume_path,
                        {
                            "h_true_cal": cascade_state["h_true_cal"],
                            "h_hat_cal": cascade_state["h_hat_cal"],
                            "h_true_eval": cascade_state["h_true_eval"],
                            "h_hat_eval": cascade_state["h_hat_eval"],
                        },
                    )

                _atomic_write_json(rstate_path, {
                    "schema": "helix.stream_resume_layer.v1",
                    "config_fingerprint": config_fp,
                    "layer_idx": layout.layer_idx,
                    "shard_file": shard_name,
                    "shard_bytes": shard_bytes,
                    "shard_sha256": shard_sha,
                    "tensor_names": tensor_names,
                    "layer_report": rep,
                })

                shard_records.append({
                    "shard_file": shard_name,
                    "kind": "layer",
                    "layer_idx": layout.layer_idx,
                    "bytes": shard_bytes,
                    "sha256": shard_sha,
                    "tensor_count": len(tensor_names),
                    "resumed": False,
                })
                total_shard_bytes += shard_bytes
                layer_reports.append(rep)
                compressed_layers.append(layout.layer_idx)

                fresh_layers_done += 1
                layer_elapsed_s = float(rep["elapsed_ms"]) / 1000.0
                fresh_elapsed_total += layer_elapsed_s
                if verbose:
                    avg_layer_s = fresh_elapsed_total / float(max(1, fresh_layers_done))
                    eta_s = avg_layer_s * float(max(0, total_layers_count - seq_i))
                    ot_var_pct = float(rep.get("ot_align_variance_reduction_pct") or 0.0)
                    v_flips = int(rep.get("voronoi_flips_accepted") or 0)
                    ef_tag = (
                        f" casc_cos={rep['cascade_heldout_cosine']:.4f}"
                        if rep.get("cascade_heldout_cosine") is not None
                        else ""
                    )
                    print(
                        f"[layer {seq_i:02d}/{total_layers_count:02d}] idx={layout.layer_idx:03d} "
                        f"{rep['layer_kind']} ({compute_device}) "
                        f"elapsed={layer_elapsed_s:.1f}s eta={eta_s:.0f}s "
                        f"ot_var=-{ot_var_pct:.2f}% voronoi_flips={v_flips} "
                        f"oos_cos={rep['layer_output_cosine']:.4f} w_cos={rep['weight_space_min_cosine']:.4f} "
                        f"bpw={rep['effective_bits_per_weight']:.3f} ({rep['compression_vs_bf16_x']:.2f}x) "
                        f"ram={cur_peak_gib:.2f}GiB{ef_tag} -> {shard_name} sha256={shard_sha[:12]}",
                        flush=True,
                    )

                # Drop everything for this layer & release source shard handles/page-cache/GPU cache!
                del cmp_layer, passthrough, tensors_out
                store.release_all()
                gc.collect()
                _cleanup_device_cache(compute_device)

                if layer_hook is not None:
                    layer_hook(layout.layer_idx, rep)

            # Final Global Shard(s) bounded to <= max_global_shard_bytes (e.g. 2 GiB) for PLE/huge-vocab safety
            global_orig_bytes = 0
            global_packed_bytes = 0
            ple_cosines_all: list[float] = []
            ple_bpws_all: list[float] = []
            ple_formats_used: set[str] = set()
            for chunk_idx, chunk_keys in enumerate(global_chunks):
                g_seq = len(layouts) + chunk_idx + 1
                g_shard_name = f"model-{g_seq:05d}-of-{total_shards:05d}.safetensors"
                g_shard_path = dst_dir / g_shard_name
                g_rstate_path = resume_dir / f"global_{chunk_idx:05d}.json"
                g_resumed = False
                if resume and g_rstate_path.is_file():
                    grs = json.loads(g_rstate_path.read_text(encoding="utf-8"))
                    if grs.get("config_fingerprint") != config_fp:
                        raise ValueError("Cannot --resume global shard: compression settings changed")
                    if grs.get("shard_file") == g_shard_name and g_shard_path.is_file():
                        actual_g_sha = _sha256_file(g_shard_path)
                        if actual_g_sha == grs.get("shard_sha256"):
                            g_resumed = True
                            for tk in grs["tensor_names"]:
                                weight_map_out[tk] = g_shard_name
                            global_orig_bytes += int(grs["orig_bf16_bytes"])
                            global_packed_bytes += int(grs["packed_bytes"])
                            total_shard_bytes += int(grs["shard_bytes"])
                            for c_val in grs.get("ple_cosines", []):
                                ple_cosines_all.append(float(c_val))
                            for b_val in grs.get("ple_bpws", []):
                                ple_bpws_all.append(float(b_val))
                            for f_val in grs.get("ple_formats", []):
                                ple_formats_used.add(str(f_val))
                            shard_records.append({
                                "shard_file": g_shard_name,
                                "kind": "global",
                                "chunk_idx": chunk_idx,
                                "bytes": int(grs["shard_bytes"]),
                                "sha256": actual_g_sha,
                                "tensor_count": len(grs["tensor_names"]),
                                "resumed": True,
                            })
                            if verbose:
                                print(
                                    f"[RESUME SKIP] global[{chunk_idx}] -> {g_shard_name} "
                                    f"(sha256={actual_g_sha[:12]} verified)",
                                    flush=True,
                                )

                if not g_resumed:
                    g_tensors: dict[str, torch.Tensor] = {}
                    g_compressed_specs: dict[str, Any] = {}
                    g_passthrough_keys: list[str] = []
                    chunk_orig_bytes = 0
                    chunk_packed_bytes = 0
                    ple_count_chunk = 0
                    chunk_ple_cos: list[float] = []
                    chunk_ple_bpw: list[float] = []
                    chunk_ple_fmts: set[str] = set()
                    t_g0 = time.perf_counter()
                    for g_idx, g_key in enumerate(chunk_keys):
                        t = store.get_tensor(g_key)
                        chunk_orig_bytes += int(t.numel()) * 2
                        g_live = chunk_packed_bytes + int(t.numel() * t.element_size())
                        if g_live > peak_tensor_bytes:
                            peak_tensor_bytes = g_live
                        is_ple_2d = (
                            _is_ple_embedding_key(g_key)
                            and t.ndim == 2
                            and t.is_floating_point()
                            and min(int(t.shape[0]), int(t.shape[1])) >= 8
                        )
                        if is_ple_2d:
                            ple_seed = compressor.seed + 950_000 + chunk_idx * 1000 + g_idx
                            want_ple_2bit = (eff_ple_codec == "ple_e8_2bit") or (
                                eff_ple_codec == "auto" and float(ple_target_bpw) > 1.15
                            )
                            if want_ple_2bit:
                                ple2_pkg = _compress_ple_ngram_shard_e8_2bit(
                                    t, device=compute_device, seed=ple_seed,
                                )
                                obs_ple_cos = float(ple2_pkg.weight_cosine)
                                obs_ple_bpw = float(ple2_pkg.effective_bits_per_weight)
                                if eff_ple_min_cos is not None and obs_ple_cos < float(eff_ple_min_cos):
                                    del t, ple2_pkg
                                    _cleanup_device_cache(compute_device)
                                    raise CompressionGateError(
                                        f"Fail-closed gate rejected PLE shard {g_key!r} (ple_e8_2bit): "
                                        f"cosine {obs_ple_cos:.6f} < {float(eff_ple_min_cos):.6f}"
                                    )
                                g_compressed_specs[g_key] = _pack_ple_e8_2bit_into_dict(
                                    g_tensors, f"{g_key}.__helix_ple_e8_2bit", ple2_pkg,
                                )
                                chunk_packed_bytes += int(ple2_pkg.total_bytes)
                                chunk_ple_fmts.add("ple_e8_2bit")
                                del ple2_pkg
                            else:
                                ple_pkg = _compress_ple_ngram_shard_e8_tans(
                                    t,
                                    target_bpw=float(ple_target_bpw),
                                    min_cosine=eff_ple_min_cos,
                                    device=compute_device,
                                    seed=ple_seed,
                                )
                                obs_ple_cos = _measure_ple_e8_tans_cosine(t, ple_pkg)
                                if (
                                    eff_ple_min_cos is not None
                                    and obs_ple_cos < float(eff_ple_min_cos)
                                    and eff_ple_codec == "auto"
                                ):
                                    # Auto-escalate to O(1) `ple_e8_2bit` when 1-stage E8-256 hits its 1.0-bpw ceiling
                                    del ple_pkg
                                    ple2_pkg = _compress_ple_ngram_shard_e8_2bit(
                                        t, device=compute_device, seed=ple_seed,
                                    )
                                    obs_ple_cos = float(ple2_pkg.weight_cosine)
                                    obs_ple_bpw = float(ple2_pkg.effective_bits_per_weight)
                                    if obs_ple_cos < float(eff_ple_min_cos):
                                        del t, ple2_pkg
                                        _cleanup_device_cache(compute_device)
                                        raise CompressionGateError(
                                            f"Fail-closed gate rejected PLE shard {g_key!r} (escalated ple_e8_2bit): "
                                            f"cosine {obs_ple_cos:.6f} < {float(eff_ple_min_cos):.6f}"
                                        )
                                    g_compressed_specs[g_key] = _pack_ple_e8_2bit_into_dict(
                                        g_tensors, f"{g_key}.__helix_ple_e8_2bit", ple2_pkg,
                                    )
                                    chunk_packed_bytes += int(ple2_pkg.total_bytes)
                                    chunk_ple_fmts.add("ple_e8_2bit")
                                    del ple2_pkg
                                else:
                                    if eff_ple_min_cos is not None and obs_ple_cos < float(eff_ple_min_cos):
                                        del t, ple_pkg
                                        _cleanup_device_cache(compute_device)
                                        raise CompressionGateError(
                                            f"Fail-closed gate rejected PLE shard {g_key!r} (ple_e8_tans): "
                                            f"cosine {obs_ple_cos:.6f} < {float(eff_ple_min_cos):.6f}"
                                        )
                                    obs_ple_bpw = float(ple_pkg.effective_bits_per_weight)
                                    g_compressed_specs[g_key] = _pack_ple_e8_tans_into_dict(
                                        g_tensors,
                                        f"{g_key}.__helix_ple_e8_tans",
                                        ple_pkg,
                                        weight_cosine=round(obs_ple_cos, 6),
                                    )
                                    chunk_packed_bytes += int(ple_pkg.total_bytes)
                                    chunk_ple_fmts.add("ple_e8_tans")
                                    del ple_pkg
                            chunk_ple_cos.append(round(obs_ple_cos, 6))
                            chunk_ple_bpw.append(round(obs_ple_bpw, 4))
                            ple_count_chunk += 1
                        elif (
                            compress_embeddings
                            and t.ndim == 2
                            and t.is_floating_point()
                            and min(int(t.shape[0]), int(t.shape[1])) >= 16
                        ):
                            t_dev = t.to(device=compute_device) if offload_gpu else t
                            pkg = _compress_hero_matrix_bounded(
                                compressor, t_dev, None, seed=compressor.seed + 900_000 + chunk_idx * 1000 + g_idx,
                            )
                            del t_dev
                            if offload_gpu:
                                pkg = _offload_to_cpu(pkg)
                            if pkg.activation_output_cosine < compressor.min_hero_cosine:
                                del t, pkg
                                _cleanup_device_cache(compute_device)
                                raise CompressionGateError(
                                    f"Fail-closed gate rejected global tensor {g_key!r}: "
                                    f"cosine {pkg.activation_output_cosine:.6f} < {compressor.min_hero_cosine:.6f}"
                                )
                            g_compressed_specs[g_key] = _pack_hero_tower_into_dict(
                                g_tensors, f"{g_key}.__helix_hero", pkg,
                            )
                            chunk_packed_bytes += int(pkg.packed_bytes)
                            del pkg
                        else:
                            g_tensors[g_key] = t
                            g_passthrough_keys.append(g_key)
                            chunk_packed_bytes += int(t.numel() * t.element_size())
                        if chunk_packed_bytes > peak_tensor_bytes:
                            peak_tensor_bytes = chunk_packed_bytes
                        del t
                    if verbose:
                        g_ms = (time.perf_counter() - t_g0) * 1000.0
                        g_bpw = 8.0 * float(chunk_packed_bytes) / max(1.0, float(chunk_orig_bytes // 2))
                        g_x = float(chunk_orig_bytes) / max(1.0, float(chunk_packed_bytes))
                        ple_cos_tag = f" ple_min_cos={min(chunk_ple_cos):.4f}" if chunk_ple_cos else ""
                        print(
                            f"[GLOBAL {chunk_idx:03d}] {len(chunk_keys)} keys (ple={ple_count_chunk}) -> {g_shard_name} | "
                            f"{g_bpw:.3f} b/w ({g_x:.2f}x){ple_cos_tag} | {chunk_packed_bytes / (1024**2):.1f} MiB | {g_ms:.1f} ms",
                            flush=True,
                        )

                    _, cur_peak_py = tracemalloc.get_traced_memory()
                    if cur_peak_py > peak_traced_bytes:
                        peak_traced_bytes = cur_peak_py
                    if (peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3) > compressor.max_ram_gib:
                        raise CompressionGateError(
                            f"Fail-closed gate rejected global shard {chunk_idx}: peak_ram_gib exceeded {compressor.max_ram_gib}"
                        )

                    g_meta = {
                        "format": INDEX_FORMAT,
                        "helix_global_spec": json.dumps(
                            {"compressed": g_compressed_specs, "passthrough_keys": g_passthrough_keys},
                            separators=(",", ":"),
                            ensure_ascii=False,
                        ),
                    }
                    g_bytes, g_sha = _atomic_save_safetensors(g_shard_path, g_tensors, metadata=g_meta)
                    g_names = sorted(g_tensors.keys())
                    for tk in g_names:
                        weight_map_out[tk] = g_shard_name
                    _atomic_write_json(g_rstate_path, {
                        "schema": "helix.stream_resume_global.v1",
                        "config_fingerprint": config_fp,
                        "chunk_idx": chunk_idx,
                        "shard_file": g_shard_name,
                        "shard_bytes": g_bytes,
                        "shard_sha256": g_sha,
                        "orig_bf16_bytes": chunk_orig_bytes,
                        "packed_bytes": chunk_packed_bytes,
                        "tensor_names": g_names,
                        "ple_cosines": chunk_ple_cos,
                        "ple_bpws": chunk_ple_bpw,
                        "ple_formats": sorted(chunk_ple_fmts),
                    })
                    global_orig_bytes += chunk_orig_bytes
                    global_packed_bytes += chunk_packed_bytes
                    total_shard_bytes += g_bytes
                    ple_cosines_all.extend(chunk_ple_cos)
                    ple_bpws_all.extend(chunk_ple_bpw)
                    ple_formats_used.update(chunk_ple_fmts)
                    shard_records.append({
                        "shard_file": g_shard_name,
                        "kind": "global",
                        "chunk_idx": chunk_idx,
                        "bytes": g_bytes,
                        "sha256": g_sha,
                        "tensor_count": len(g_names),
                        "resumed": False,
                    })
                    del g_tensors
                    store.release_all()
                    gc.collect()
                    _cleanup_device_cache(compute_device)

            reader_resolved = store.resolved_backend
            reader_zero_mmap = store.zero_mmap
    finally:
        if not was_tracing:
            tracemalloc.stop()
        _cleanup_device_cache(compute_device)

    total_orig_bytes = sum(int(r["orig_bf16_bytes"]) for r in layer_reports) + global_orig_bytes
    total_packed_bytes = sum(int(r["packed_bytes"]) for r in layer_reports) + global_packed_bytes
    total_params = max(1, total_orig_bytes // 2)
    blended_bpw = round(8.0 * total_packed_bytes / float(total_params), 4)
    compression_x = round(total_orig_bytes / max(1.0, float(total_packed_bytes)), 3)
    peak_traced_gib = round(peak_traced_bytes / float(1024 ** 3), 6)
    peak_tensor_gib = round(peak_tensor_bytes / float(1024 ** 3), 6)
    peak_ram_gib = round((peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3), 6)

    min_hero_all = round(min((r["hero_min_cosine"] for r in layer_reports), default=1.0), 6)
    warm_cos_vals = [r["warm_min_cosine"] for r in layer_reports if r.get("warm_min_cosine") is not None]
    min_warm_all = round(min(warm_cos_vals), 6) if warm_cos_vals else None
    min_out_all = round(min((r["layer_output_cosine"] for r in layer_reports), default=1.0), 6)
    weight_cos_vals = [r["weight_space_min_cosine"] for r in layer_reports if r.get("weight_space_min_cosine") is not None]
    min_weight_all = round(min(weight_cos_vals), 6) if weight_cos_vals else 1.0
    swiglu_vals = [r["cold_swiglu_oos_cosine"] for r in layer_reports if r.get("cold_swiglu_oos_cosine") is not None]
    min_cold_swiglu_all = round(min(swiglu_vals), 6) if swiglu_vals else None
    col_ratio_vals = [float(r.get("col_scales_max_min_ratio", 1.0)) for r in layer_reports]
    max_col_scale_all = round(max(col_ratio_vals), 6) if col_ratio_vals else 1.0
    any_ldlq_used = any(bool(r.get("uses_ldlq", False)) for r in layer_reports)
    casc_cos_vals = [r["cascade_heldout_cosine"] for r in layer_reports if r.get("cascade_heldout_cosine") is not None]
    casc_drift_vals = [r["cascade_heldout_drift"] for r in layer_reports if r.get("cascade_heldout_drift") is not None]
    casc_mse_vals = [r["cascade_heldout_mse"] for r in layer_reports if r.get("cascade_heldout_mse") is not None]
    final_cascade_cos = round(float(casc_cos_vals[-1]), 6) if casc_cos_vals else None
    final_cascade_drift = round(float(casc_drift_vals[-1]), 6) if casc_drift_vals else None
    final_cascade_mse = round(float(casc_mse_vals[-1]), 8) if casc_mse_vals else None
    ot_layers_aligned = sum(1 for r in layer_reports if bool(r.get("ot_align_applied", False)))
    ot_var_reds = [
        float(r["ot_align_variance_reduction_pct"])
        for r in layer_reports
        if bool(r.get("ot_align_applied", False))
    ]
    ot_mean_var_red_pct = round(float(np.mean(ot_var_reds)), 4) if ot_var_reds else 0.0
    voronoi_flips_total = sum(int(r.get("voronoi_flips_accepted", 0)) for r in layer_reports)
    voronoi_experts_total = sum(int(r.get("voronoi_experts_accepted", 0)) for r in layer_reports)
    voronoi_turbo_used_any = any(bool(r.get("voronoi_turbo_used", False)) for r in layer_reports)
    voronoi_rolled_back_layers = sum(1 for r in layer_reports if bool(r.get("voronoi_rolled_back", False)))
    voronoi_extra_bytes_total = sum(int(r.get("voronoi_extra_bytes", 0)) for r in layer_reports)
    v_mse_b = [float(r["voronoi_oos_mse_before"]) for r in layer_reports if r.get("voronoi_oos_mse_before") is not None]
    v_mse_a = [float(r["voronoi_oos_mse_after"]) for r in layer_reports if r.get("voronoi_oos_mse_after") is not None]
    v_cos_b = [float(r["voronoi_oos_cos_before"]) for r in layer_reports if r.get("voronoi_oos_cos_before") is not None]
    v_cos_a = [float(r["voronoi_oos_cos_after"]) for r in layer_reports if r.get("voronoi_oos_cos_after") is not None]
    voronoi_oos_mse_before = round(float(np.mean(v_mse_b)), 8) if v_mse_b else None
    voronoi_oos_mse_after = round(float(np.mean(v_mse_a)), 8) if v_mse_a else None
    voronoi_oos_cos_before = round(float(np.mean(v_cos_b)), 6) if v_cos_b else None
    voronoi_oos_cos_after = round(float(np.mean(v_cos_a)), 6) if v_cos_a else None
    sc_reports = [r["speed_codesign"] for r in layer_reports if isinstance(r.get("speed_codesign"), dict)]
    speed_codesign_manifest: dict[str, Any] | None = None
    if str(speed_codesign) != "off":
        sc_l2_reds = [
            float(s["l2_span_reduction_pct"])
            for s in sc_reports
            if bool(s.get("l2_ordering_applied"))
        ]
        speed_codesign_manifest = {
            "enabled": True,
            "mode": str(speed_codesign),
            "blueprint": str(sc_reports[0]["blueprint"]) if sc_reports else ("rtx5090_sm120a" if str(speed_codesign) == "rtx5090" else "spark_sm121a"),
            "arch": str(sc_reports[0]["arch"]) if sc_reports else ("sm_120a" if str(speed_codesign) == "rtx5090" else "sm_121a"),
            "rmsnorm_folded_total": sum(int(s.get("rmsnorm_folded_count", 0)) for s in sc_reports),
            "rmsnorm_fold_max_err": max((float(s.get("rmsnorm_fold_max_err", 0.0)) for s in sc_reports), default=0.0),
            "rotation_pairs_folded_total": sum(int(s.get("rotation_pairs_folded", 0)) for s in sc_reports),
            "rotation_ortho_max_err": max((float(s.get("rotation_ortho_max_err", 0.0)) for s in sc_reports), default=0.0),
            "swiglu_gauge_balanced_total": sum(int(s.get("swiglu_gauge_balanced_experts", 0)) for s in sc_reports),
            "l2_layers_ordered": sum(1 for s in sc_reports if bool(s.get("l2_ordering_applied"))),
            "l2_mean_span_reduction_pct": round(float(np.mean(sc_l2_reds)), 4) if sc_l2_reds else 0.0,
            "sparsity_24_accepted_total": sum(int(s.get("sparsity_24_accepted", 0)) for s in sc_reports),
            "sparsity_24_kept_dense_total": sum(int(s.get("sparsity_24_kept_dense", 0)) for s in sc_reports),
            "extra_storage_bytes": 0,
            "extra_runtime_ops": 0,
        }
    cold_bpw_list = [r["cold_bits_per_weight"] for r in layer_reports if r.get("cold_bits_per_weight") is not None]
    mean_cold_bpw = round(float(np.mean(cold_bpw_list)), 4) if cold_bpw_list else None
    ple_format_summary = (
        "+".join(sorted(ple_formats_used))
        if ple_formats_used
        else "none"
    )
    min_ple_cos_all = round(float(min(ple_cosines_all)), 6) if ple_cosines_all else None
    mean_ple_bpw_all = round(float(np.mean(ple_bpws_all)), 4) if ple_bpws_all else None
    cal_source_label = (
        "wave20b_error_feedback_cascade"
        if eff_error_feedback
        else ("synthetic_gaussian_clamped" if eff_max_col_scale is not None else "synthetic_gaussian")
    )

    omni_release_ready = eff_compress_mode == "omni"
    kv_codec_rec = "e8_kv_phi_shell" if (omni_release_ready or stack_all) else "k4v2"

    # Write portable HF `model.safetensors.index.json` atomically
    index_payload = {
        "metadata": {
            "total_size": int(total_shard_bytes),
            "format": INDEX_FORMAT,
            "unified_codec": eff_unified_codec,
            "stack_all": bool(stack_all),
            "iq_hq": bool(iq_hq),
            "compress_mode": eff_compress_mode,
            "omni_release_ready": omni_release_ready,
            "kv_codec_recommended": kv_codec_rec,
            "warm_codec": warm_codec,
            "cold_codec": cold_codec,
            "stack_shared_basis": eff_stack_shared,
            "ple_format": ple_format_summary,
            "error_feedback_cascade": eff_error_feedback,
            "blended_bits_per_weight": blended_bpw,
            "compression_vs_bf16_x": compression_x,
        },
        "weight_map": dict(sorted(weight_map_out.items())),
    }
    _atomic_write_json(dst_dir / "model.safetensors.index.json", index_payload)

    # Write portable augmented `config.json` (strip any host-specific `_name_or_path`!)
    out_cfg = dict(cfg_raw)
    out_cfg.pop("_name_or_path", None)
    out_cfg["helix_moe_compression"] = {
        "format": INDEX_FORMAT,
        "version": VERSION,
        "unified_codec": eff_unified_codec,
        "stack_all": bool(stack_all),
        "iq_hq": bool(iq_hq),
        "compress_mode": eff_compress_mode,
        "omni_release_ready": omni_release_ready,
        "kv_codec_recommended": kv_codec_rec,
        "top_m_hero": eff_top_m_hero,
        "top_m_warm": eff_top_m_warm,
        "hero_svd_rank": compressor.hero_svd_rank,
        "warm_tower_rank": int(warm_tower_rank),
        "cold_shared_rank": compressor.cold_shared_rank,
        "cold_core_mode": compressor.cold_core_mode,
        "warm_codec": warm_codec,
        "cold_codec": cold_codec,
        "stack_shared_basis": eff_stack_shared,
        "ple_format": ple_format_summary,
        "error_feedback_cascade": eff_error_feedback,
        "ot_align_enabled": bool(eff_ot_align),
        "ot_align_method": str(ot_align_method) if eff_ot_align else None,
        "ot_align_layers_aligned": int(ot_layers_aligned),
        "ot_align_mean_variance_reduction_pct": float(ot_mean_var_red_pct),
        "ot_align_extra_bytes": 0,
        "ot_align_extra_runtime_ops": 0,
        "voronoi_heal_enabled": bool(voronoi_heal),
        "voronoi_heal_mode": str(voronoi_heal_mode) if voronoi_heal else None,
        "voronoi_turbo_enabled": bool(eff_turbo_voronoi),
        "voronoi_turbo_used": bool(voronoi_turbo_used_any),
        "voronoi_flips_accepted": int(voronoi_flips_total),
        "voronoi_experts_accepted": int(voronoi_experts_total),
        "voronoi_extra_bytes": int(voronoi_extra_bytes_total),
        "speed_codesign_mode": str(speed_codesign),
        "speed_codesign": speed_codesign_manifest,
        "blended_bits_per_weight": blended_bpw,
        "cold_bits_per_weight": mean_cold_bpw,
        "compression_vs_bf16_x": compression_x,
        "min_hero_cosine": min_hero_all,
        "min_warm_cosine": min_warm_all,
        "min_layer_output_cosine": min_out_all,
        "heldout_oos_cosine": min_out_all,
        "weight_space_cosine": min_weight_all,
        "col_scales_max_min_ratio": max_col_scale_all,
        "ple_min_cosine_observed": min_ple_cos_all,
    }
    _atomic_write_json(dst_dir / "config.json", out_cfg)

    # Copy portable tokenizer JSON assets if present (never overwriting config.json or weights)
    for tok_name in (
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
        "tiktoken.model",
    ):
        src_tok = src_dir / tok_name
        dst_tok = dst_dir / tok_name
        if src_tok.is_file() and not dst_tok.exists():
            tmp_tok = dst_tok.with_name(f".{tok_name}.tmp.{os.getpid()}")
            try:
                tmp_tok.write_bytes(src_tok.read_bytes())
                os.replace(tmp_tok, dst_tok)
            finally:
                if tmp_tok.exists():
                    try:
                        tmp_tok.unlink()
                    except OSError:
                        pass

    manifest_body = {
        "schema": MANIFEST_SCHEMA,
        "version": VERSION,
        "source_model_name": parsed_cfg["model_name"],
        "model_type": parsed_cfg["model_type"],
        "unified_codec": eff_unified_codec,
        "stack_all": bool(stack_all),
        "iq_hq": bool(iq_hq),
        "safe_iq_preset": eff_safe_iq,
        "compress_mode": eff_compress_mode,
        "omni_release_ready": omni_release_ready,
        "kv_codec_recommended": kv_codec_rec,
        "stripped_omni_keys": stripped_omni_keys,
        "preserved_omni_keys": preserved_omni_keys,
        "reader_backend": reader_resolved,
        "reader_zero_mmap": bool(reader_zero_mmap),
        "turbo_codec_enabled": bool(turbo_codec),
        "turbo_codec_used": any(bool(r.get("turbo_codec_used")) for r in layer_reports),
        "turbo_codec_backends": {
            "snap": sorted({str(r["turbo_snap_backend"]) for r in layer_reports if r.get("turbo_snap_backend")}),
            "tans": sorted({str(r["turbo_tans_backend"]) for r in layer_reports if r.get("turbo_tans_backend")}),
        },
        "device_requested": str(device),
        "device_resolved": str(compute_device),
        "config": config_snapshot,
        "config_fingerprint": config_fp,
        "num_layers": len(layer_reports),
        "layers_total": len(layer_reports),
        "layers_compressed_this_run": compressed_layers,
        "layers_resumed": resumed_layers,
        "shards_total": len(shard_records),
        "total_shard_bytes": total_shard_bytes,
        "orig_bf16_bytes": total_orig_bytes,
        "packed_bytes": total_packed_bytes,
        "blended_bits_per_weight": blended_bpw,
        "mean_cold_bits_per_weight": mean_cold_bpw,
        "compression_vs_bf16_x": compression_x,
        "warm_codec": warm_codec,
        "cold_codec": cold_codec,
        "stack_shared_basis": eff_stack_shared,
        "cal_tokens": int(eff_cal_tokens),
        "calibration_source": cal_source_label,
        "uses_ldlq": bool(any_ldlq_used),
        "heldout_oos_evaluated": True,
        "heldout_oos_cosine": min_out_all,
        "weight_space_cosine": min_weight_all,
        "cold_swiglu_oos_min_cosine": min_cold_swiglu_all,
        "col_scales_max_min_ratio": max_col_scale_all,
        "error_feedback_cascade": eff_error_feedback,
        "cascade_final_heldout_cosine": final_cascade_cos,
        "cascade_final_heldout_drift": final_cascade_drift,
        "cascade_final_heldout_mse": final_cascade_mse,
        "ot_align_enabled": bool(eff_ot_align),
        "ot_align_method": str(ot_align_method) if eff_ot_align else None,
        "ot_align_layers_aligned": int(ot_layers_aligned),
        "ot_align_mean_variance_reduction_pct": float(ot_mean_var_red_pct),
        "ot_align_extra_bytes": 0,
        "ot_align_extra_runtime_ops": 0,
        "voronoi_heal_enabled": bool(voronoi_heal),
        "voronoi_heal_mode": str(voronoi_heal_mode) if voronoi_heal else None,
        "voronoi_heal_passes": int(voronoi_heal_passes) if voronoi_heal else 0,
        "voronoi_turbo_enabled": bool(eff_turbo_voronoi),
        "voronoi_turbo_used": bool(voronoi_turbo_used_any),
        "voronoi_flips_accepted": int(voronoi_flips_total),
        "voronoi_experts_accepted": int(voronoi_experts_total),
        "voronoi_layers_rolled_back": int(voronoi_rolled_back_layers),
        "voronoi_oos_mse_before": voronoi_oos_mse_before,
        "voronoi_oos_mse_after": voronoi_oos_mse_after,
        "voronoi_oos_cos_before": voronoi_oos_cos_before,
        "voronoi_oos_cos_after": voronoi_oos_cos_after,
        "voronoi_extra_bytes": int(voronoi_extra_bytes_total),
        "speed_codesign_mode": str(speed_codesign),
        "speed_codesign": speed_codesign_manifest,
        "ple_format": ple_format_summary,
        "ple_min_cosine_observed": min_ple_cos_all,
        "ple_mean_bpw_observed": mean_ple_bpw_all,
        "min_hero_cosine": min_hero_all,
        "min_warm_cosine": min_warm_all,
        "min_layer_output_cosine": min_out_all,
        "peak_traced_python_gib": peak_traced_gib,
        "peak_tensor_working_set_gib": peak_tensor_gib,
        "peak_ram_gib": peak_ram_gib,
        "ram_budget_ok": peak_ram_gib <= compressor.max_ram_gib,
        "gate_passed": True,
        "activated": False,
        "shards": shard_records,
        "layers": layer_reports,
    }
    manifest_sha = _sha256_canonical(manifest_body)
    manifest = {
        **manifest_body,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "manifest_sha256": manifest_sha,
    }
    _atomic_write_json(dst_dir / "helix_compression_manifest.json", manifest)
    return manifest


def verify_compressed_checkpoint(output_dir: str | Path) -> dict[str, Any]:
    """Independently verify `helix_compression_manifest.json`, index, and every shard SHA-256."""
    out_dir = Path(output_dir).resolve()
    manifest_path = out_dir / "helix_compression_manifest.json"
    index_path = out_dir / "model.safetensors.index.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing shard index: {index_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map", {})

    # Verify manifest canonical SHA-256
    recorded_sha = manifest.get("manifest_sha256", "")
    body = {k: v for k, v in manifest.items() if k not in ("elapsed_ms", "manifest_sha256")}
    computed_sha = _sha256_canonical(body)
    errors: list[str] = []
    if recorded_sha != computed_sha:
        errors.append(f"manifest_sha256 mismatch: {recorded_sha} != {computed_sha}")

    # Verify every shard SHA-256 and tensor keys match index
    indexed_shards: dict[str, set[str]] = {}
    for tk, sf in weight_map.items():
        indexed_shards.setdefault(str(sf), set()).add(str(tk))

    manifest_shard_set = {str(s["shard_file"]) for s in manifest.get("shards", [])}
    if set(indexed_shards.keys()) != manifest_shard_set:
        errors.append(
            f"shard set mismatch between index ({len(indexed_shards)}) and manifest ({len(manifest_shard_set)})"
        )

    verified_shards = 0
    for srec in manifest.get("shards", []):
        sf = str(srec["shard_file"])
        sp = _safe_resolve_under(out_dir, sf)
        if not sp.is_file():
            errors.append(f"missing shard: {sf}")
            continue
        actual_sha = _sha256_file(sp)
        if actual_sha != srec.get("sha256"):
            errors.append(f"shard {sf} sha256 mismatch: {actual_sha} != {srec.get('sha256')}")
            continue
        with _PreadSafetensorsFile(sp) as pf:
            actual_keys = set(pf.keys())
        expected_keys = indexed_shards.get(sf, set())
        if actual_keys != expected_keys:
            errors.append(
                f"shard {sf} key mismatch: {len(actual_keys)} on disk vs {len(expected_keys)} in index"
            )
            continue
        verified_shards += 1

    return {
        "ok": len(errors) == 0,
        "verified_shards": verified_shards,
        "expected_shards": len(manifest.get("shards", [])),
        "manifest_sha256_ok": recorded_sha == computed_sha,
        "errors": errors,
    }


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Wave 6 Unified Speed-Racer streaming shard-by-shard `.safetensors` MoE compressor (< 8 GiB peak RAM) "
            "for 35B -> 2.94T HF models on 128 GB DGX Spark."
        )
    )
    p.add_argument("--model-dir", type=Path, default=None, help="Path to HF checkpoint directory.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for compressed shards.")
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional standalone HF config.json path (for --dry-run-budget without weights).",
    )
    p.add_argument(
        "--preset",
        type=str,
        choices=[*sorted(SPARK_MOE_PRESETS.keys()), "all"],
        default=None,
        help="Built-in MoE config preset (or 'all' for full Qwen4-35B -> Kimi-K3-1-Pro 2.94T comparison table).",
    )
    p.add_argument(
        "--dry-run-budget",
        action="store_true",
        help="Print predicted Spark GB10 RAM, b/w, and active decode tok/s without compressing.",
    )
    p.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Verify an existing compressed output directory (manifest + index + all shard SHA-256s).",
    )
    p.add_argument(
        "--codec",
        type=str,
        choices=UNIFIED_CODECS,
        default=None,
        help=(
            "Unified Wave 6 codec selector: bitnet158 | e8_shared_cold | e8_tans_ldlq | "
            "leech24_tans | cross_expert_motif (default: legacy --warm-codec/--cold-codec flags)."
        ),
    )
    p.add_argument(
        "--stack-all",
        action="store_true",
        help=(
            "Enable Wave 6 full Speed-Racer stack (cross_expert_motif cold <= 0.30 b/w + "
            "E8-2bit LDLQ Hero/Backbone + compressed embeddings + E8-KV recommendation)."
        ),
    )
    p.add_argument(
        "--iq-hq",
        action="store_true",
        help=(
            "Genius-grade IQ preset: e8_2bit Cold+Warm with shared basis, col_scales clamped <= 2.0, "
            "rank-guarded LDLQ (damp >= 0.10), O(1) ple_e8_2bit (cos >= 0.92, 0 B VRAM), "
            "strictly held-out OOS gates, and Wave 20B Cross-Layer Error-Feedback Cascade."
        ),
    )
    p.add_argument(
        "--safe-iq-preset",
        action="store_true",
        help=(
            "Enable safe IQ guards without changing codec: disables rank-deficient Gaussian LDLQ "
            "when cal_tokens < d_in // 2, enforces damp >= 0.10, col_scales ratio <= 2.0, "
            "held-out OOS gate, and PLE cosine >= 0.92."
        ),
    )
    p.add_argument(
        "--compress-mode",
        type=str,
        choices=COMPRESS_MODES,
        default="llm",
        help=(
            "Release profile: 'llm' (Pure LLM Release — strips auxiliary omni cortical keys) or "
            "'omni' (Full Omni Release — preserves omni cortical keys + +0.18 GiB budget & E8-KV)."
        ),
    )
    p.add_argument("--top-m-hero", type=int, default=16, help="Top-M Hero experts per MoE layer (default: 16).")
    p.add_argument(
        "--top-m-warm",
        type=int,
        default=-1,
        help="Middle Warm experts per MoE layer (-1=auto: 0 for nvfp4_lorc/cross_expert_motif, else E//8).",
    )
    p.add_argument("--hero-svd-rank", type=int, default=16, help="Hero/Backbone Hessian SVD rank (default: 16).")
    p.add_argument("--warm-tower-rank", type=int, default=16, help="Warm E8 Activation-Weighted SVD tower rank (default: 16).")
    p.add_argument("--cold-shared-rank", type=int, default=16, help="Cold MoE shared basis rank (default: 16).")
    p.add_argument(
        "--cold-core-mode",
        type=str,
        choices=("diagonal", "tucker"),
        default="diagonal",
        help="Cold MoE shared-basis core mode (default: diagonal).",
    )
    p.add_argument(
        "--warm-codec",
        type=str,
        choices=WARM_CODECS,
        default="nvfp4_lorc",
        help="Warm expert tier codec: nvfp4_lorc | e8_2bit | e8_1p6bit (default: nvfp4_lorc).",
    )
    p.add_argument(
        "--cold-codec",
        type=str,
        choices=COLD_CODECS,
        default="bitnet158",
        help=(
            "Cold expert tier codec: bitnet158 | e8_1bit | e8_1p6bit | e8_2bit | "
            "e8_tans_ldlq | leech24_tans | cross_expert_motif (default: bitnet158)."
        ),
    )
    p.add_argument(
        "--cold-e8-mode",
        type=str,
        choices=("e8_1p6bit", "e8_1bit"),
        default="e8_1p6bit",
        help="Inner E8 quantization mode for `--codec e8_tans_ldlq`: e8_1p6bit (default, ultra-fidelity) | e8_1bit (2x smaller).",
    )
    p.add_argument(
        "--ple-codec",
        type=str,
        choices=PLE_CODECS,
        default="auto",
        help="PLE/N-gram lookup shard codec: auto (ple_e8_2bit when bpw > 1.15, else ple_e8_tans) | ple_e8_2bit | ple_e8_tans.",
    )
    p.add_argument(
        "--ple-target-bpw",
        type=float,
        default=DEFAULT_PLE_TARGET_BPW,
        help=f"Target all-bytes bits/weight for 0-SVD streaming PLE/N-gram shards (default: {DEFAULT_PLE_TARGET_BPW:.2f}).",
    )
    p.add_argument(
        "--ple-min-cosine",
        type=float,
        default=None,
        help="Optional fail-closed PLE reconstruction cosine floor (default: 0.92 under --iq-hq/--safe-iq-preset).",
    )
    p.add_argument(
        "--stack-shared-basis",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Stack streaming Cross-Expert Shared-Basis (`W_mean + U core V^T`) underneath Cold residuals "
            "(`cold_shared_basis_e8` for E8 codecs; default: enabled for bitnet158/e8_tans_ldlq/leech24_tans)."
        ),
    )
    p.add_argument(
        "--ldlq",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable (`--ldlq`) or disable (`--no-ldlq`) Hessian LDLQ quantization (default: auto rank-guarded).",
    )
    p.add_argument(
        "--ldlq-damp-ratio",
        type=float,
        default=None,
        help="Hessian damping ratio for LDLQ (default: 0.10 under --iq-hq/--safe-iq-preset, 0.01 legacy).",
    )
    p.add_argument(
        "--max-col-scale-ratio",
        type=float,
        default=None,
        help="Clamp and fail-closed cap on `col_scales` max/min ratio (default: 2.0 under --iq-hq/--safe-iq-preset).",
    )
    p.add_argument(
        "--error-feedback",
        action="store_true",
        help="Enable Wave 20B Cross-Layer Error-Feedback Cascade (`h_hat_l -> h_hat_{l+1}` + proximal Ridge drift cancellation).",
    )
    p.add_argument(
        "--error-feedback-gain",
        type=float,
        default=0.65,
        help="Wave 20B residual-stream error feedback gain in [0.0, 1.5] (default: 0.65).",
    )
    p.add_argument(
        "--error-feedback-ridge",
        type=float,
        default=0.05,
        help="Wave 20B proximal Ridge regularization fraction (default: 0.05).",
    )
    p.add_argument(
        "--turbo-codec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Enable (`--turbo-codec`, default) or disable (`--no-turbo-codec`) Wave 35C "
            "`BlackwellTurboE8Codec` batched GPU/CPU E8 Voronoi + Blocked Block-8 LDLQ + 32-way tANS "
            "(20x-50x faster Cold compression, 100%% bit-exact checkpoint compatibility)."
        ),
    )
    p.add_argument(
        "--ot-align",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable (`--ot-align`, default under `--iq-hq`) or disable (`--no-ot-align`) Wave 31A "
            "Optimal-Transport SwiGLU expert neuron alignment before Shared-Basis/E8 compression "
            "(0 extra storage bytes, 0 extra runtime ops, 0.0 functional error)."
        ),
    )
    p.add_argument(
        "--ot-align-method",
        type=str,
        choices=OT_ALIGN_METHODS,
        default="auto",
        help="Wave 31A OT expert alignment solver: auto (Hungarian <= 1024, Sinkhorn > 1024) | hungarian | sinkhorn.",
    )
    p.add_argument(
        "--voronoi-heal",
        action="store_true",
        help=(
            "Enable Wave 29B Stage 1 Discrete E8 Voronoi Lattice Flipping (+0 B extra storage) "
            "against BF16 teacher activation outputs with a strictly held-out OOS monotone rollback gate."
        ),
    )
    p.add_argument(
        "--voronoi-heal-passes",
        type=int,
        default=2,
        help="Number of Wave 29B Voronoi flipping passes per layer when --voronoi-heal is enabled (default: 2).",
    )
    p.add_argument(
        "--voronoi-heal-mode",
        type=str,
        choices=VORONOI_HEAL_MODES,
        default="zero_byte",
        help="Wave 29B/37C Voronoi healing mode: zero_byte (default) | mezo | kfac (all +0 B extra storage).",
    )
    p.add_argument(
        "--turbo-voronoi",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable (`--turbo-voronoi`, default ON whenever --voronoi-heal runs on CUDA or with --turbo-codec) "
            "or disable (`--no-turbo-voronoi`, legacy per-expert fallback) Wave 37C `BlackwellTurboVoronoiHealer` "
            "memory-bounded GPU/CPU-batched exact analytical 240-root Voronoi healer (+0 B, ~15x-100x+ faster)."
        ),
    )
    p.add_argument(
        "--voronoi-batch-size",
        type=int,
        default=DEFAULT_VORONOI_BATCH_SIZE,
        help=(
            "Expert batch size for Wave 37C `--turbo-voronoi` (default: 0 = auto memory-safe keeping peak "
            "scratch <= 2.0 GiB, e.g. batch_size=4 on Qwen4 2048x512)."
        ),
    )
    p.add_argument(
        "--voronoi-block-chunk",
        type=int,
        default=DEFAULT_VORONOI_BLOCK_CHUNK,
        help=f"8-D E8 block chunk size for Wave 37C `--turbo-voronoi` 240-root scoring (default: {DEFAULT_VORONOI_BLOCK_CHUNK}).",
    )
    p.add_argument(
        "--speed-codesign",
        type=str,
        choices=SPEED_CODESIGN_MODES,
        default="off",
        help=(
            "Wave 36A Blackwell speed co-design preset: off (default) | rtx5090 (sm_120a) | spark (sm_121a). "
            "Applies exact RMSNorm+Rotation folding (<1e-12 lossless), SwiGLU gauge balancing, "
            "Spectral Co-Activation L2 Expert Ordering (+0 B, 0.0 error), and fail-closed Blackwell 2:4 sparsity (>=0.995 OOS cos)."
        ),
    )
    p.add_argument("--full-hessian", action="store_true", help="Use full Cholesky Hessian whitening for Hero SVD.")
    p.add_argument("--min-hero-cosine", type=float, default=0.9990, help="Fail-closed Hero/Backbone held-out OOS cosine floor.")
    p.add_argument("--min-warm-cosine", type=float, default=None, help="Fail-closed Warm tier held-out OOS cosine floor (default: auto).")
    p.add_argument("--min-cold-cosine", type=float, default=None, help="Fail-closed Cold MoE held-out OOS cosine floor (default: auto).")
    p.add_argument("--min-weight-cosine", type=float, default=None, help="Optional fail-closed true weight-space cosine floor.")
    p.add_argument(
        "--min-layer-output-cosine",
        type=float,
        default=None,
        help="Fail-closed strictly held-out OOS layer output cosine floor (default: auto).",
    )
    p.add_argument(
        "--max-cold-bpw",
        type=float,
        default=None,
        help="Optional fail-closed Cold MoE effective bits-per-weight ceiling (e.g. 0.30 for cross_expert_motif).",
    )
    p.add_argument("--max-ram-gib", type=float, default=10.0, help="Fail-closed peak streaming RAM budget in GiB.")
    p.add_argument("--no-auto-escalate", action="store_true", help="Disable Hero/Warm SVD rank auto-escalation.")
    p.add_argument("--compress-embeddings", action="store_true", help="Also compress global 2D embedding/lm_head matrices.")
    p.add_argument(
        "--cal-tokens",
        type=int,
        default=None,
        help=f"Calibration batch tokens per layer (default: {DEFAULT_CAL_TOKENS}, or {DEFAULT_IQ_HQ_CAL_TOKENS} under --iq-hq).",
    )
    p.add_argument(
        "--heldout-eval-tokens",
        type=int,
        default=DEFAULT_HELDOUT_EVAL_TOKENS,
        help=f"Strictly held-out unseen OOS evaluation tokens per layer (default: {DEFAULT_HELDOUT_EVAL_TOKENS}).",
    )
    p.add_argument(
        "--reader-backend",
        type=str,
        choices=("auto", "pread", "safe_open"),
        default="auto",
        help="Safetensors reader backend (default: auto -> zero-mmap pread).",
    )
    p.add_argument(
        "--device",
        type=str,
        choices=SUPPORTED_DEVICES,
        default="auto",
        help=(
            "Compute device for per-layer SVD/LDLQ/E8/Motif compression: "
            "auto (use CUDA GPU if available, else CPU) | cpu | cuda (default: auto)."
        ),
    )
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run, verifying completed shard SHA-256s.")
    p.add_argument("--mean-adaptive-k", type=float, default=None, help="Assumed adaptive active k for --dry-run-budget.")
    p.add_argument("--spark-bw-gbs", type=float, default=273.0, help="Target GB10 bandwidth in GB/s (default: 273).")
    p.add_argument("--spark-ram-gib", type=float, default=128.0, help="Target Spark total RAM in GiB (default: 128).")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic seed (default: 2026).")
    p.add_argument("--json", action="store_true", help="Emit JSON output to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify is not None:
        res = verify_compressed_checkpoint(args.verify)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["ok"] else 2

    if args.dry_run_budget:
        if args.preset == "all":
            rows = build_spark_frontier_budget_rows(
                spark_bandwidth_gbs=args.spark_bw_gbs,
                spark_total_ram_gib=args.spark_ram_gib,
            )
            if args.json:
                print(json.dumps({"schema": "helix.spark_moe_budget_matrix.v1", "rows": rows}, indent=2, sort_keys=True))
            else:
                print(format_budget_comparison_table(rows))
            return 0
        if args.preset is not None:
            cfg_raw = dict(SPARK_MOE_PRESETS[args.preset])
            cfg_raw["_name_or_path"] = args.preset
        elif args.config is not None:
            cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        elif args.model_dir is not None:
            cfg_raw = json.loads((Path(args.model_dir) / "config.json").read_text(encoding="utf-8"))
        else:
            parser.error("--dry-run-budget requires --model-dir, --config, or --preset")
        budget = estimate_hf_model_spark_budget(
            cfg_raw,
            codec=args.codec,
            stack_all=args.stack_all,
            iq_hq=args.iq_hq,
            compress_mode=args.compress_mode,
            top_m_hero=args.top_m_hero,
            top_m_warm=args.top_m_warm,
            hero_svd_rank=args.hero_svd_rank,
            warm_tower_rank=args.warm_tower_rank,
            cold_shared_rank=args.cold_shared_rank,
            warm_codec=args.warm_codec,
            cold_codec=args.cold_codec,
            stack_shared_basis=args.stack_shared_basis,
            compress_embeddings=args.compress_embeddings,
            mean_adaptive_k=args.mean_adaptive_k,
            spark_bandwidth_gbs=args.spark_bw_gbs,
            spark_total_ram_gib=args.spark_ram_gib,
        )
        if args.json:
            print(json.dumps(budget, indent=2, sort_keys=True))
        else:
            print(format_budget_table(budget))
        return 0

    if args.model_dir is None or args.output_dir is None:
        parser.error("Compression requires both --model-dir and --output-dir (or use --dry-run-budget / --verify)")

    try:
        resolve_compression_device(args.device)
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR (device): {exc}", file=sys.stderr)
        return 2

    try:
        manifest = compress_hf_model_streaming(
            args.model_dir,
            args.output_dir,
            codec=args.codec,
            stack_all=args.stack_all,
            iq_hq=args.iq_hq,
            safe_iq_preset=args.safe_iq_preset,
            compress_mode=args.compress_mode,
            top_m_hero=args.top_m_hero,
            top_m_warm=args.top_m_warm,
            hero_svd_rank=args.hero_svd_rank,
            warm_tower_rank=args.warm_tower_rank,
            cold_shared_rank=args.cold_shared_rank,
            cold_core_mode=args.cold_core_mode,
            warm_codec=args.warm_codec,
            cold_codec=args.cold_codec,
            cold_e8_mode=args.cold_e8_mode,
            stack_shared_basis=args.stack_shared_basis,
            use_full_hessian=args.full_hessian,
            use_ldlq=args.ldlq,
            ldlq_damp_ratio=args.ldlq_damp_ratio,
            max_col_scale_ratio=args.max_col_scale_ratio,
            min_hero_cosine=args.min_hero_cosine,
            min_warm_cosine=args.min_warm_cosine,
            min_cold_cosine=args.min_cold_cosine,
            min_weight_cosine=args.min_weight_cosine,
            min_layer_output_cosine=args.min_layer_output_cosine,
            max_cold_bpw=args.max_cold_bpw,
            max_ram_gib=args.max_ram_gib,
            auto_escalate=not args.no_auto_escalate,
            compress_embeddings=args.compress_embeddings,
            ple_codec=args.ple_codec,
            ple_target_bpw=args.ple_target_bpw,
            ple_min_cosine=args.ple_min_cosine,
            error_feedback=args.error_feedback,
            error_feedback_gain=args.error_feedback_gain,
            error_feedback_ridge=args.error_feedback_ridge,
            ot_align=args.ot_align,
            ot_align_method=args.ot_align_method,
            voronoi_heal=args.voronoi_heal,
            voronoi_heal_passes=args.voronoi_heal_passes,
            voronoi_heal_mode=args.voronoi_heal_mode,
            cal_tokens=args.cal_tokens,
            heldout_eval_tokens=args.heldout_eval_tokens,
            turbo_codec=args.turbo_codec,
            turbo_voronoi=args.turbo_voronoi,
            voronoi_batch_size=args.voronoi_batch_size,
            voronoi_block_chunk=args.voronoi_block_chunk,
            speed_codesign=args.speed_codesign,
            reader_backend=args.reader_backend,
            device=args.device,
            resume=args.resume,
            seed=args.seed,
            verbose=not args.json,
        )
    except CompressionGateError as exc:
        print(f"ERROR (fail-closed gate): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        print(
            f"[DONE] mode={manifest['compress_mode']} cold={manifest['cold_codec']} device={manifest['device_resolved']} | "
            f"{manifest['layers_total']} layers -> {manifest['shards_total']} shards | "
            f"{manifest['blended_bits_per_weight']:.3f} b/w ({manifest['compression_vs_bf16_x']:.2f}x vs BF16) | "
            f"min_hero_cos={manifest['min_hero_cosine']:.6f} | peak_ram={manifest['peak_ram_gib']:.3f} GiB | "
            f"manifest_sha256={manifest['manifest_sha256'][:16]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
