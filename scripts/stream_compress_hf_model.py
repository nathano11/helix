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
    _relative_l2_drift,
)
from qwen_learning.blackwell_final_horizons import BlackwellNVFP4Microscaler
from qwen_learning.pass10_impossible_shatter import PackedBitNet158Weight

MANIFEST_SCHEMA = "helix.stream_compress_hf_model.v1"
INDEX_FORMAT = "helix.adaptive_moe_hybrid.v1"
VERSION = "1.0.0"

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


def estimate_hf_model_spark_budget(
    cfg_raw: dict[str, Any],
    *,
    top_m_hero: int = 16,
    hero_svd_rank: int = 16,
    cold_shared_rank: int = 16,
    compress_embeddings: bool = False,
    mean_adaptive_k: float | None = None,
    spark_bandwidth_gbs: float = 273.0,
    spark_total_ram_gib: float = 128.0,
    spark_os_reserve_gib: float = 8.0,
) -> dict[str, Any]:
    """Predict exact Spark GB10 compressed footprint, `b/w`, peak streaming RAM & decode `tok/s`."""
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

    # Hero / Backbone storage rate: NVFP4 (4.5 b/w) + rank-r BF16 SVD residual tower
    r_hero = max(1, int(hero_svd_rank))
    r_cold = max(1, int(cold_shared_rank))
    if expert_mat_elems > 0:
        hero_bytes_per_mat = int(4.5 * expert_mat_elems / 8.0) + (d + h_moe) * r_hero * 2
        hero_bpw = 8.0 * hero_bytes_per_mat / float(expert_mat_elems)
    else:
        hero_bytes_per_mat = 0
        hero_bpw = 4.5 + 32.0 * r_hero / max(1.0, float(d))

    # Backbone attention & dense/shared FFN compressed via Hero NVFP4+SVD
    attn_mat_bytes = int(4.5 * d * d / 8.0) + (2 * d) * r_hero * 2
    backbone_bpw = 8.0 * attn_mat_bytes / float(d * d)
    backbone_bytes = int(backbone_layer_params * (backbone_bpw / 8.0))
    router_bytes = router_params * 2  # lossless BF16

    if compress_embeddings:
        embed_bytes = int(embed_params * (backbone_bpw / 8.0))
    else:
        embed_bytes = embed_params * 2  # lossless BF16 protects logits & ΔPPL

    # MoE Experts: Top-M Hero (NVFP4+SVD) + Remaining Cold (Shared-Basis + BitNet-1.58b 1.61 b/w)
    if n_moe > 0 and e_cnt > 0:
        m_hero = max(1, min(int(top_m_hero), e_cnt))
        m_cold = max(0, e_cnt - m_hero)
        hero_expert_bytes = n_moe * m_hero * 3 * hero_bytes_per_mat
        if m_cold > 0:
            shared_per_mat = int(4.5 * expert_mat_elems / 8.0) + (d + h_moe) * r_cold * 2
            per_cold_mat = int(1.61 * expert_mat_elems / 8.0) + r_cold * 2 + (max(d, h_moe) // 8)
            cold_layer_bytes = 3 * (shared_per_mat + m_cold * per_cold_mat)
            cold_expert_bytes = n_moe * cold_layer_bytes
            cold_bpw = 8.0 * cold_layer_bytes / float(m_cold * expert_params_per_e)
        else:
            cold_expert_bytes = 0
            cold_bpw = 0.0
    else:
        m_hero = 0
        m_cold = 0
        hero_expert_bytes = 0
        cold_expert_bytes = 0
        cold_bpw = 0.0

    total_compressed_bytes = embed_bytes + backbone_bytes + router_bytes + hero_expert_bytes + cold_expert_bytes
    total_compressed_gib = total_compressed_bytes / float(1024 ** 3)
    blended_bpw = 8.0 * total_compressed_bytes / max(1.0, float(total_params))
    compression_x = full_bf16_gib / max(1e-6, total_compressed_gib)

    # Peak streaming RAM during O(1)-expert compression:
    # 1 dense expert (3 matrices in fp32) + 1 packed layer shard + randomized sketch + Python overhead
    one_expert_fp32_bytes = 3 * expert_mat_elems * 4 if e_cnt > 0 else 3 * d * h_dense * 4
    one_compressed_layer_bytes = (
        (backbone_bytes + router_bytes + hero_expert_bytes + cold_expert_bytes) // max(1, n_layers)
    )
    sketch_bytes = (d + h_moe) * (r_cold + 8) * 4 * 2
    est_stream_peak_ram_gib = (
        one_expert_fp32_bytes * 2 + one_compressed_layer_bytes * 2 + sketch_bytes + 256 * 1024 * 1024
    ) / float(1024 ** 3)

    # Active decode bandwidth per token (BF16 static Top-K vs Hybrid Compressed + Entropy-Adaptive Top-k)
    eff_adaptive_k = float(mean_adaptive_k) if mean_adaptive_k is not None else max(2.0, top_k * 0.525)
    eff_adaptive_k = min(float(top_k), max(1.0, eff_adaptive_k))
    active_static_bf16_bytes = (
        backbone_layer_params * 2
        + router_params * 2
        + (n_moe * top_k * expert_params_per_e * 2 if n_moe > 0 else 0)
    )
    # Mix of active experts (approx proportional share of Hero vs Cold active reads)
    if e_cnt > 0:
        hero_frac = min(1.0, max(0.25, float(m_hero) / float(e_cnt) * 2.5))
        active_expert_bpw = hero_frac * hero_bpw + (1.0 - hero_frac) * (cold_bpw if m_cold > 0 else hero_bpw)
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
        fit_verdict = f"RESIDENT_128GB_TIGHT_KV ({free_headroom:.1f} GiB free; use q4 KV cache)"
    else:
        over = total_compressed_gib - usable_ram
        fit_verdict = f"EXCEEDS_128GB_BY_{over:.1f}_GiB (requires Cold-expert NVMe streaming or multi-Spark)"

    return {
        "schema": "helix.spark_moe_budget.v1",
        "model_name": spec["model_name"],
        "model_type": spec["model_type"],
        "num_layers": n_layers,
        "moe_layers": n_moe,
        "dense_layers": n_dense,
        "num_experts": e_cnt,
        "top_k_static": top_k,
        "mean_adaptive_k": round(eff_adaptive_k, 3),
        "top_m_hero": m_hero,
        "cold_experts_per_layer": m_cold,
        "hero_svd_rank": r_hero,
        "cold_shared_rank": r_cold,
        "compress_embeddings": bool(compress_embeddings),
        "total_params_b": round(total_params / 1e9, 3),
        "expert_params_b": round(total_expert_params / 1e9, 3),
        "backbone_params_b": round((backbone_layer_params + embed_params + router_params) / 1e9, 3),
        "full_bf16_gib": round(full_bf16_gib, 3),
        "compressed_total_gib": round(total_compressed_gib, 3),
        "compression_vs_bf16_x": round(compression_x, 3),
        "hero_bits_per_weight": round(hero_bpw, 4),
        "cold_bits_per_weight": round(cold_bpw, 4),
        "blended_bits_per_weight": round(blended_bpw, 4),
        "estimated_streaming_peak_ram_gib": round(est_stream_peak_ram_gib, 3),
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


def format_budget_table(b: dict[str, Any]) -> str:
    lines = [
        "=" * 76,
        f"HELIX Spark GB10 Streaming MoE Compression Budget — {b['model_name']} ({b['model_type']})",
        "=" * 76,
        f"  Architecture         : {b['num_layers']} layers ({b['moe_layers']} MoE + {b['dense_layers']} dense) | "
        f"E={b['num_experts']} (Hero={b['top_m_hero']}, Cold={b['cold_experts_per_layer']}) | Top-{b['top_k_static']}",
        f"  Total Parameters     : {b['total_params_b']:.2f}B ({b['expert_params_b']:.2f}B MoE + {b['backbone_params_b']:.2f}B backbone/embed)",
        f"  BF16 Footprint       : {b['full_bf16_gib']:.2f} GiB",
        f"  Compressed Footprint : {b['compressed_total_gib']:.2f} GiB  ({b['compression_vs_bf16_x']:.2f}x smaller vs BF16)",
        f"  Effective Precision  : {b['blended_bits_per_weight']:.3f} b/w blended "
        f"(Hero {b['hero_bits_per_weight']:.3f} b/w | Cold {b['cold_bits_per_weight']:.3f} b/w)",
        f"  Stream Peak RAM Est. : {b['estimated_streaming_peak_ram_gib']:.2f} GiB  "
        f"[{'OK < 10 GiB' if b['streaming_fits_under_10gb'] else 'OVER 10 GiB'}]",
        f"  Spark 128 GiB Fit    : {b['spark_fit_verdict']}",
        f"  Active Decode BW     : {b['active_decode_bw_reduction_x']:.2f}x reduction "
        f"(adaptive Top-{b['mean_adaptive_k']:.2f} vs Top-{b['top_k_static']} = {b['active_expert_reduction_x']:.2f}x experts)",
        f"  Spark Decode Ceiling : {b['est_spark_decode_tok_s_bf16_ceiling']:.1f} tok/s (BF16) -> "
        f"{b['est_spark_decode_tok_s_compressed_adaptive_ceiling']:.1f} tok/s (Hybrid + Adaptive @ {b['spark_bandwidth_gbs']:.0f} GB/s)",
        "=" * 76,
    ]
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


def serialize_compressed_layer(
    compressed: CompressedMoELayer,
    *,
    layer_prefix: str,
    router_key: str,
    passthrough_tensors: dict[str, torch.Tensor],
    layer_kind: str = "moe",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert a `CompressedMoELayer` + pass-through weights into flat `.safetensors` tensors + spec."""
    tensors: dict[str, torch.Tensor] = {}
    spec: dict[str, Any] = {
        "schema": INDEX_FORMAT,
        "layer_kind": layer_kind,
        "layer_idx": int(compressed.layer_idx),
        "layer_prefix": layer_prefix,
        "router_key": router_key,
        "num_experts": int(compressed.num_experts),
        "hero_expert_ids": [int(i) for i in compressed.hero_expert_ids],
        "cold_expert_ids": [int(i) for i in compressed.cold_expert_ids],
        "backbone": {},
        "hero_up": {},
        "hero_down": {},
        "hero_gate": {},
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

    if compressed.cold_up is not None:
        spec["cold_up"] = _pack_cold_group_into_dict(tensors, f"{layer_prefix}.__helix_moe.cold.up", compressed.cold_up)
    if compressed.cold_down is not None:
        spec["cold_down"] = _pack_cold_group_into_dict(tensors, f"{layer_prefix}.__helix_moe.cold.down", compressed.cold_down)
    if compressed.cold_gate is not None:
        spec["cold_gate"] = _pack_cold_group_into_dict(tensors, f"{layer_prefix}.__helix_moe.cold.gate", compressed.cold_gate)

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

    cold_up = (
        _unpack_cold_group_from_dict(tensors, f"{layer_prefix}.__helix_moe.cold.up", spec["cold_up"])
        if spec.get("cold_up") is not None
        else None
    )
    cold_down = (
        _unpack_cold_group_from_dict(tensors, f"{layer_prefix}.__helix_moe.cold.down", spec["cold_down"])
        if spec.get("cold_down") is not None
        else None
    )
    cold_gate = (
        _unpack_cold_group_from_dict(tensors, f"{layer_prefix}.__helix_moe.cold.gate", spec["cold_gate"])
        if spec.get("cold_gate") is not None
        else None
    )
    passthrough = {k: tensors[k] for k in spec.get("passthrough_keys", []) if k in tensors}

    layer = CompressedMoELayer(
        layer_idx=int(spec["layer_idx"]),
        num_experts=int(spec["num_experts"]),
        hero_expert_ids=[int(i) for i in spec["hero_expert_ids"]],
        cold_expert_ids=[int(i) for i in spec["cold_expert_ids"]],
        router_gate_bf16=router_bf16,
        backbone_packed=backbone_packed,
        hero_up=hero_up,
        hero_down=hero_down,
        hero_gate=hero_gate,
        cold_up=cold_up,
        cold_down=cold_down,
        cold_gate=cold_gate,
        layer_report=dict(spec.get("layer_report", {})),
    )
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
) -> Callable[[str, int], torch.Tensor]:
    """Return `get_proj(proj_name, eid) -> 2D tensor` loading strictly ONE expert at a time!"""
    if layout.expert_layout == "per_expert_2d":
        def _read_2d(proj: str, eid: int) -> torch.Tensor:
            ek = layout.per_expert_keys[int(eid)]
            if proj in ek:
                return store.get_tensor(ek[proj])
            if proj in ("gate_proj", "up_proj") and "gate_up_proj" in ek:
                fused = store.get_tensor(ek["gate_up_proj"])
                half = int(fused.shape[0]) // 2
                return fused[:half].contiguous() if proj == "gate_proj" else fused[half:].contiguous()
            raise KeyError(f"Missing projection {proj!r} for expert {eid} in layer {layout.layer_idx}")
        return _read_2d

    if layout.expert_layout == "fused_3d":
        def _read_3d(proj: str, eid: int) -> torch.Tensor:
            if proj in layout.fused_keys:
                w = store.get_leading_slice(layout.fused_keys[proj], int(eid))
                # Normalize orientation: up/gate must be (H, D), down must be (D, H)
                if proj in ("up_proj", "gate_proj") and int(w.shape[1]) != d_model and int(w.shape[0]) == d_model:
                    w = w.T.contiguous()
                elif proj == "down_proj" and int(w.shape[0]) != d_model and int(w.shape[1]) == d_model:
                    w = w.T.contiguous()
                return w
            if proj in ("gate_proj", "up_proj") and "gate_up_proj" in layout.fused_keys:
                fused = store.get_leading_slice(layout.fused_keys["gate_up_proj"], int(eid))
                if int(fused.shape[1]) != d_model and int(fused.shape[0]) == d_model:
                    fused = fused.T.contiguous()
                half = int(fused.shape[0]) // 2
                return fused[:half].contiguous() if proj == "gate_proj" else fused[half:].contiguous()
            raise KeyError(f"Missing fused projection {proj!r} for expert {eid} in layer {layout.layer_idx}")
        return _read_3d

    raise ValueError(f"Unsupported expert_layout: {layout.expert_layout!r}")


# =============================================================================
# 6. Streaming Layer Compressor, Resume State & Full Checkpoint Verifier
# =============================================================================

def _compress_single_layer_streaming(
    store: StreamingCheckpointStore,
    layout: _LayerLayout,
    compressor: StreamingZeroLossMoECompressor,
    *,
    top_k: int,
    cal_tokens: int,
    hidden_size: int,
    attribution_scores: list[float] | None = None,
    lm_head: torch.Tensor | None = None,
    target_ids: torch.Tensor | None = None,
) -> tuple[CompressedMoELayer, dict[str, torch.Tensor], int]:
    """Compress ONE HF layer strictly O(1)-expert resident and enforce all fail-closed gates.

    Returns `(compressed_layer, passthrough_tensors, peak_tensor_bytes_for_layer)`.
    """
    t0 = time.perf_counter()
    if (lm_head is None) != (target_ids is None):
        raise ValueError("lm_head and target_ids must both be provided together for PPL gating")

    peak_tensor_bytes = 0

    def _track_bytes(live_bytes: int) -> None:
        nonlocal peak_tensor_bytes
        if live_bytes > peak_tensor_bytes:
            peak_tensor_bytes = live_bytes

    passthrough: dict[str, torch.Tensor] = {}
    passthrough_bytes = 0
    for pt_key in layout.passthrough_keys:
        t = store.get_tensor(pt_key)
        passthrough[pt_key] = t
        passthrough_bytes += int(t.numel() * t.element_size())

    is_moe = layout.expert_layout != "none" and layout.router_key is not None
    if is_moe:
        assert layout.router_key is not None
        router_gate = store.get_tensor(layout.router_key).detach().to(torch.float32)
        n_exp, d_model = int(router_gate.shape[0]), int(router_gate.shape[1])
    else:
        router_gate = torch.empty((0, hidden_size), dtype=torch.float32)
        n_exp, d_model = 0, hidden_size

    gen = torch.Generator(device="cpu").manual_seed(compressor.seed + layout.layer_idx * 97)
    x_cal = torch.randn((max(4, int(cal_tokens)), d_model), generator=gen, dtype=torch.float32)

    # 1. Backbone 2D projections (attention, DeltaNet, shared expert, dense MLP) -> Hero NVFP4+SVD
    backbone_packed: dict[str, PackedHessianSVDNVFP4] = {}
    hero_cosines: list[float] = []
    orig_bf16_bytes = passthrough_bytes + (router_gate.numel() * 2 if is_moe else 0)
    packed_bytes = passthrough_bytes + (router_gate.numel() * 2 if is_moe else 0)

    for b_idx, b_key in enumerate(layout.backbone_keys):
        b_w = store.get_tensor(b_key)
        orig_bf16_bytes += int(b_w.numel()) * 2
        _track_bytes(packed_bytes + int(b_w.numel() * b_w.element_size()))
        act_for_b = x_cal if int(b_w.shape[1]) == d_model else None
        pkg = compressor._compress_hero_matrix(
            b_w, act_for_b, seed=compressor.seed + layout.layer_idx * 1009 + b_idx,
        )
        backbone_packed[b_key] = pkg
        hero_cosines.append(pkg.activation_output_cosine)
        packed_bytes += int(pkg.packed_bytes)
        del b_w

    # 2. MoE Experts (strictly O(1) expert resident at a time!)
    hero_ids: list[int] = []
    cold_ids: list[int] = []
    hero_up: dict[int, PackedHessianSVDNVFP4] = {}
    hero_down: dict[int, PackedHessianSVDNVFP4] = {}
    hero_gate: dict[int, PackedHessianSVDNVFP4] = {}
    cold_up: PackedColdMoEGroup | None = None
    cold_down: PackedColdMoEGroup | None = None
    cold_gate: PackedColdMoEGroup | None = None
    cold_cosines: list[float] = []
    layer_out_cos = 1.0
    layer_out_drift = 0.0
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
        get_exp = _build_lazy_expert_reader(store, layout, d_model)
        m_hero = min(compressor.top_m_hero, n_exp)
        if attribution_scores is not None:
            if len(attribution_scores) != n_exp:
                raise ValueError(
                    f"Layer {layout.layer_idx} attribution_scores length {len(attribution_scores)} != {n_exp}"
                )
            order = sorted(range(n_exp), key=lambda i: (-float(attribution_scores[i]), i))
        else:
            norms = torch.linalg.vector_norm(router_gate, dim=-1)
            order = sorted(range(n_exp), key=lambda i: (-float(norms[i].item()), i))
        hero_ids = order[:m_hero]
        hero_set = set(hero_ids)
        cold_ids = [i for i in range(n_exp) if i not in hero_set]

        # 2a. Top-M Hero experts -> Activation-Weighted Hessian SVD + FWHT/NVFP4 (1 expert at a time)
        for pos, eid in enumerate(hero_ids):
            w_up = get_exp("up_proj", eid)
            w_dn = get_exp("down_proj", eid)
            w_gt = get_exp("gate_proj", eid) if layout.has_gate_proj else None
            exp_raw = int(w_up.numel() + w_dn.numel() + (w_gt.numel() if w_gt is not None else 0))
            orig_bf16_bytes += exp_raw * 2
            _track_bytes(packed_bytes + exp_raw * 4)

            p_up = compressor._compress_hero_matrix(
                w_up, x_cal, seed=compressor.seed + layout.layer_idx * 1009 + 100 + pos * 3,
            )
            if w_gt is not None:
                p_gt = compressor._compress_hero_matrix(
                    w_gt, x_cal, seed=compressor.seed + layout.layer_idx * 1009 + 100 + pos * 3 + 1,
                )
                h_act = F.silu(F.linear(x_cal.float(), w_gt.float())) * F.linear(x_cal.float(), w_up.float())
                hero_gate[eid] = p_gt
                hero_cosines.append(p_gt.activation_output_cosine)
                packed_bytes += int(p_gt.packed_bytes)
            else:
                h_act = F.silu(F.linear(x_cal.float(), w_up.float()))
            p_dn = compressor._compress_hero_matrix(
                w_dn, h_act, seed=compressor.seed + layout.layer_idx * 1009 + 100 + pos * 3 + 2,
            )
            hero_up[eid] = p_up
            hero_down[eid] = p_dn
            hero_cosines.extend((p_up.activation_output_cosine, p_dn.activation_output_cosine))
            packed_bytes += int(p_up.packed_bytes + p_dn.packed_bytes)
            del w_up, w_dn, w_gt, h_act

        # 2b. Cold experts -> Streaming O(1)-expert Cross-Expert Shared-Basis + BitNet-1.58b
        if cold_ids:
            cold_up = CrossExpertSharedBasisCompressor.compress_experts(
                cold_ids,
                lambda eid: get_exp("up_proj", eid),
                shared_rank=compressor.cold_shared_rank,
                core_mode=compressor.cold_core_mode,
                activations=x_cal,
                seed=compressor.seed + layout.layer_idx * 2027,
            )
            cold_cosines.append(cold_up.mean_activation_output_cosine)
            orig_bf16_bytes += int(cold_up.bf16_bytes)
            packed_bytes += int(cold_up.total_packed_bytes)
            _track_bytes(packed_bytes + int(cold_up.shape[0] * cold_up.shape[1] * 4))

            cold_down = CrossExpertSharedBasisCompressor.compress_experts(
                cold_ids,
                lambda eid: get_exp("down_proj", eid),
                shared_rank=compressor.cold_shared_rank,
                core_mode=compressor.cold_core_mode,
                activations=None,
                seed=compressor.seed + layout.layer_idx * 2027 + 1,
            )
            cold_cosines.append(cold_down.mean_weight_cosine)
            orig_bf16_bytes += int(cold_down.bf16_bytes)
            packed_bytes += int(cold_down.total_packed_bytes)
            _track_bytes(packed_bytes + int(cold_down.shape[0] * cold_down.shape[1] * 4))

            if layout.has_gate_proj:
                cold_gate = CrossExpertSharedBasisCompressor.compress_experts(
                    cold_ids,
                    lambda eid: get_exp("gate_proj", eid),
                    shared_rank=compressor.cold_shared_rank,
                    core_mode=compressor.cold_core_mode,
                    activations=x_cal,
                    seed=compressor.seed + layout.layer_idx * 2027 + 2,
                )
                cold_cosines.append(cold_gate.mean_activation_output_cosine)
                orig_bf16_bytes += int(cold_gate.bf16_bytes)
                packed_bytes += int(cold_gate.total_packed_bytes)
                _track_bytes(packed_bytes + int(cold_gate.shape[0] * cold_gate.shape[1] * 4))

        compressed = CompressedMoELayer(
            layer_idx=layout.layer_idx,
            num_experts=n_exp,
            hero_expert_ids=hero_ids,
            cold_expert_ids=cold_ids,
            router_gate_bf16=router_gate.to(torch.bfloat16).contiguous(),
            backbone_packed=backbone_packed,
            hero_up=hero_up,
            hero_down=hero_down,
            hero_gate=hero_gate,
            cold_up=cold_up,
            cold_down=cold_down,
            cold_gate=cold_gate,
            layer_report={},
        )

        # 3. Independent Full-Layer Verification (O(1) expert resident!)
        router_logits = F.linear(x_cal.float(), router_gate.float())
        k_cap = min(int(top_k), n_exp)
        probs = F.softmax(router_logits, dim=-1)
        s_vals, s_idx = torch.topk(probs, k=k_cap, dim=-1, sorted=True)
        s_w = s_vals / s_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        y_ref = torch.zeros_like(x_cal)
        tok_ids, slot_ids = torch.nonzero(s_w > 0.0, as_tuple=True)
        exp_ids_flat = s_idx[tok_ids, slot_ids]
        slot_w_flat = s_w[tok_ids, slot_ids]
        for eid in torch.unique(exp_ids_flat).tolist():
            sel = exp_ids_flat == eid
            t_sel = tok_ids[sel]
            w_sel = slot_w_flat[sel].unsqueeze(-1)
            x_e = x_cal.index_select(0, t_sel)
            w_up = get_exp("up_proj", eid).float()
            w_dn = get_exp("down_proj", eid).float()
            if layout.has_gate_proj:
                w_gt = get_exp("gate_proj", eid).float()
                h_e = F.silu(F.linear(x_e, w_gt)) * F.linear(x_e, w_up)
                del w_gt
            else:
                h_e = F.silu(F.linear(x_e, w_up))
            y_e = F.linear(h_e, w_dn)
            y_ref.index_add_(0, t_sel, y_e * w_sel)
            del w_up, w_dn, h_e, y_e

        y_cmp, _ = compressed.forward_moe(x_cal, router=None, top_k=k_cap)
        layer_out_cos = _cosine_flat(y_cmp, y_ref)
        layer_out_drift = _relative_l2_drift(y_cmp, y_ref)

        if lm_head is not None and target_ids is not None:
            ref_logits = F.linear((x_cal.float() + y_ref.float()), lm_head.float())
            cmp_logits = F.linear((x_cal.float() + y_cmp.float()), lm_head.float())
            ppl_ref = _compute_ppl_from_logits(ref_logits, target_ids)
            ppl_cmp = _compute_ppl_from_logits(cmp_logits, target_ids)
            ppl_ratio = ppl_cmp / max(1e-12, ppl_ref)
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
        # Dense layer output cosine across backbone projections (min of compressed matrices)
        layer_out_cos = float(min(hero_cosines)) if hero_cosines else 1.0
        layer_out_drift = 0.0

    _track_bytes(packed_bytes)
    total_params = max(1, orig_bf16_bytes // 2)
    eff_bpw = round(8.0 * packed_bytes / float(total_params), 4)
    min_hero_obs = float(min(hero_cosines)) if hero_cosines else 1.0
    mean_hero_obs = float(np.mean(hero_cosines)) if hero_cosines else 1.0
    min_cold_obs = float(min(cold_cosines)) if cold_cosines else 1.0

    failures: list[str] = []
    if min_hero_obs < compressor.min_hero_cosine:
        failures.append(f"hero_cosine {min_hero_obs:.6f} < {compressor.min_hero_cosine:.6f}")
    if cold_cosines and min_cold_obs < compressor.min_cold_cosine:
        failures.append(f"cold_cosine {min_cold_obs:.6f} < {compressor.min_cold_cosine:.6f}")
    if layer_out_cos < compressor.min_layer_output_cosine:
        failures.append(f"layer_output_cosine {layer_out_cos:.6f} < {compressor.min_layer_output_cosine:.6f}")
    if ppl_ratio is not None and ppl_ratio > compressor.max_ppl_ratio:
        failures.append(f"ppl_ratio {ppl_ratio:.6f} > {compressor.max_ppl_ratio:.6f}")

    cold_bpw_vals = [g.effective_bits_per_weight for g in (cold_up, cold_down, cold_gate) if g is not None]
    report = {
        "layer_idx": int(layout.layer_idx),
        "layer_kind": "moe" if is_moe else "dense",
        "expert_layout": layout.expert_layout,
        "num_experts": n_exp,
        "hero_count": len(hero_ids),
        "cold_count": len(cold_ids),
        "backbone_matrices": len(backbone_packed),
        "orig_bf16_bytes": orig_bf16_bytes,
        "packed_bytes": packed_bytes,
        "effective_bits_per_weight": eff_bpw,
        "cold_bits_per_weight": round(float(np.mean(cold_bpw_vals)), 4) if cold_bpw_vals else None,
        "compression_vs_bf16_x": round(orig_bf16_bytes / max(1.0, float(packed_bytes)), 3),
        "hero_min_cosine": round(min_hero_obs, 6),
        "hero_mean_cosine": round(mean_hero_obs, 6),
        "cold_min_cosine": round(min_cold_obs, 6) if cold_cosines else None,
        "layer_output_cosine": round(layer_out_cos, 6),
        "layer_output_drift": round(layer_out_drift, 6),
        "ppl_ref": round(ppl_ref, 6) if ppl_ref is not None else None,
        "ppl_compressed": round(ppl_cmp, 6) if ppl_cmp is not None else None,
        "ppl_ratio": round(ppl_ratio, 6) if ppl_ratio is not None else None,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "gate_passed": len(failures) == 0,
        "gate_failures": failures,
    }
    compressed.layer_report = report
    return compressed, passthrough, peak_tensor_bytes


def _partition_global_keys(
    store: StreamingCheckpointStore,
    global_keys: list[str],
    *,
    max_chunk_bytes: int = 2 * 1024 * 1024 * 1024,
) -> list[list[str]]:
    """Group global keys into bounded RAM chunks (<= 2 GiB each) via header-only size reads."""
    if not global_keys:
        return []
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    cap = max(1, int(max_chunk_bytes))
    for k in global_keys:
        _, _, nbytes = store.get_tensor_info(k)
        if cur and (cur_bytes + nbytes > cap):
            chunks.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(k)
        cur_bytes += nbytes
    if cur:
        chunks.append(cur)
    return chunks


def compress_hf_model_streaming(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    top_m_hero: int = 16,
    hero_svd_rank: int = 16,
    cold_shared_rank: int = 16,
    cold_core_mode: str = "diagonal",
    use_full_hessian: bool = False,
    min_hero_cosine: float = 0.9990,
    min_cold_cosine: float = 0.85,
    min_layer_output_cosine: float = 0.990,
    max_ppl_ratio: float = 1.02,
    max_ram_gib: float = 10.0,
    auto_escalate: bool = True,
    compress_embeddings: bool = False,
    max_global_shard_bytes: int = 2 * 1024 * 1024 * 1024,
    cal_tokens: int = 16,
    reader_backend: str = "auto",
    resume: bool = False,
    seed: int = 2026,
    layer_hook: Callable[[int, dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream-compress a sharded HF MoE checkpoint layer-by-layer with fail-closed gates & `--resume`."""
    t0 = time.perf_counter()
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

    compressor = StreamingZeroLossMoECompressor(
        top_m_hero=top_m_hero,
        hero_svd_rank=hero_svd_rank,
        cold_shared_rank=cold_shared_rank,
        cold_core_mode=cold_core_mode,
        use_full_hessian=use_full_hessian,
        min_hero_cosine=min_hero_cosine,
        min_cold_cosine=min_cold_cosine,
        min_layer_output_cosine=min_layer_output_cosine,
        max_ppl_ratio=max_ppl_ratio,
        max_ram_gib=max_ram_gib,
        auto_escalate=auto_escalate,
        fail_closed=True,
        seed=seed,
    )

    config_snapshot = {
        "top_m_hero": compressor.top_m_hero,
        "hero_svd_rank": compressor.hero_svd_rank,
        "cold_shared_rank": compressor.cold_shared_rank,
        "cold_core_mode": compressor.cold_core_mode,
        "use_full_hessian": compressor.use_full_hessian,
        "min_hero_cosine": compressor.min_hero_cosine,
        "min_cold_cosine": compressor.min_cold_cosine,
        "min_layer_output_cosine": compressor.min_layer_output_cosine,
        "max_ppl_ratio": compressor.max_ppl_ratio,
        "max_ram_gib": compressor.max_ram_gib,
        "auto_escalate": compressor.auto_escalate,
        "compress_embeddings": bool(compress_embeddings),
        "cal_tokens": int(cal_tokens),
        "seed": int(seed),
    }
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
            global_chunks = _partition_global_keys(
                store, global_keys, max_chunk_bytes=max_global_shard_bytes,
            )
            total_shards = len(layouts) + len(global_chunks)

            weight_map_out: dict[str, str] = {}
            shard_records: list[dict[str, Any]] = []
            layer_reports: list[dict[str, Any]] = []
            resumed_layers: list[int] = []
            compressed_layers: list[int] = []
            total_shard_bytes = 0

            # Stream every layer ONE AT A TIME
            for seq_i, layout in enumerate(layouts, start=1):
                shard_name = f"model-{seq_i:05d}-of-{total_shards:05d}.safetensors"
                shard_path = dst_dir / shard_name
                rstate_path = resume_dir / f"layer_{layout.layer_idx:05d}.json"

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
                    cal_tokens=cal_tokens,
                    hidden_size=hidden_size,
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

                if verbose:
                    print(
                        f"[LAYER {layout.layer_idx:03d}] {rep['layer_kind']} -> {shard_name} | "
                        f"{rep['effective_bits_per_weight']:.3f} b/w ({rep['compression_vs_bf16_x']:.2f}x) | "
                        f"hero_cos={rep['hero_min_cosine']:.6f} out_cos={rep['layer_output_cosine']:.6f} | "
                        f"peak_ram={cur_peak_gib:.3f} GiB | sha256={shard_sha[:12]}",
                        flush=True,
                    )

                # Drop everything for this layer & release source shard handles/page-cache!
                del cmp_layer, passthrough, tensors_out
                store.release_all()
                gc.collect()

                if layer_hook is not None:
                    layer_hook(layout.layer_idx, rep)

            # Final Global Shard(s) bounded to <= max_global_shard_bytes (e.g. 2 GiB) for PLE/huge-vocab safety
            global_orig_bytes = 0
            global_packed_bytes = 0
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
                    g_live = 0
                    for g_idx, g_key in enumerate(chunk_keys):
                        t = store.get_tensor(g_key)
                        chunk_orig_bytes += int(t.numel()) * 2
                        g_live += int(t.numel() * t.element_size())
                        if g_live > peak_tensor_bytes:
                            peak_tensor_bytes = g_live
                        if (
                            compress_embeddings
                            and t.ndim == 2
                            and t.is_floating_point()
                            and min(int(t.shape[0]), int(t.shape[1])) >= 16
                        ):
                            pkg = compressor._compress_hero_matrix(
                                t, None, seed=compressor.seed + 900_000 + chunk_idx * 1000 + g_idx,
                            )
                            if pkg.activation_output_cosine < compressor.min_hero_cosine:
                                del t
                                raise CompressionGateError(
                                    f"Fail-closed gate rejected global tensor {g_key!r}: "
                                    f"cosine {pkg.activation_output_cosine:.6f} < {compressor.min_hero_cosine:.6f}"
                                )
                            g_compressed_specs[g_key] = _pack_hero_tower_into_dict(
                                g_tensors, f"{g_key}.__helix_hero", pkg,
                            )
                            chunk_packed_bytes += int(pkg.packed_bytes)
                        else:
                            g_tensors[g_key] = t
                            g_passthrough_keys.append(g_key)
                            chunk_packed_bytes += int(t.numel() * t.element_size())
                        del t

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
                    })
                    global_orig_bytes += chunk_orig_bytes
                    global_packed_bytes += chunk_packed_bytes
                    total_shard_bytes += g_bytes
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

            reader_resolved = store.resolved_backend
            reader_zero_mmap = store.zero_mmap
    finally:
        if not was_tracing:
            tracemalloc.stop()

    total_orig_bytes = sum(int(r["orig_bf16_bytes"]) for r in layer_reports) + global_orig_bytes
    total_packed_bytes = sum(int(r["packed_bytes"]) for r in layer_reports) + global_packed_bytes
    total_params = max(1, total_orig_bytes // 2)
    blended_bpw = round(8.0 * total_packed_bytes / float(total_params), 4)
    compression_x = round(total_orig_bytes / max(1.0, float(total_packed_bytes)), 3)
    peak_traced_gib = round(peak_traced_bytes / float(1024 ** 3), 6)
    peak_tensor_gib = round(peak_tensor_bytes / float(1024 ** 3), 6)
    peak_ram_gib = round((peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3), 6)

    min_hero_all = round(min((r["hero_min_cosine"] for r in layer_reports), default=1.0), 6)
    min_out_all = round(min((r["layer_output_cosine"] for r in layer_reports), default=1.0), 6)
    cold_bpw_list = [r["cold_bits_per_weight"] for r in layer_reports if r.get("cold_bits_per_weight") is not None]
    mean_cold_bpw = round(float(np.mean(cold_bpw_list)), 4) if cold_bpw_list else None

    # Write portable HF `model.safetensors.index.json` atomically
    index_payload = {
        "metadata": {
            "total_size": int(total_shard_bytes),
            "format": INDEX_FORMAT,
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
        "top_m_hero": compressor.top_m_hero,
        "hero_svd_rank": compressor.hero_svd_rank,
        "cold_shared_rank": compressor.cold_shared_rank,
        "cold_core_mode": compressor.cold_core_mode,
        "blended_bits_per_weight": blended_bpw,
        "cold_bits_per_weight": mean_cold_bpw,
        "compression_vs_bf16_x": compression_x,
        "min_hero_cosine": min_hero_all,
        "min_layer_output_cosine": min_out_all,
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
        "reader_backend": reader_resolved,
        "reader_zero_mmap": bool(reader_zero_mmap),
        "config": config_snapshot,
        "config_fingerprint": config_fp,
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
        "min_hero_cosine": min_hero_all,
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
            "Streaming shard-by-shard `.safetensors` MoE compressor (<10 GiB peak RAM) "
            "for 35B -> 400B+ HF models on 128 GB DGX Spark."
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
        choices=sorted(SPARK_MOE_PRESETS.keys()),
        default=None,
        help="Built-in MoE config preset for instant --dry-run-budget planning.",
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
    p.add_argument("--top-m-hero", type=int, default=16, help="Top-M Hero experts per MoE layer (default: 16).")
    p.add_argument("--hero-svd-rank", type=int, default=16, help="Hero/Backbone Hessian SVD rank (default: 16).")
    p.add_argument("--cold-shared-rank", type=int, default=16, help="Cold MoE shared basis rank (default: 16).")
    p.add_argument(
        "--cold-core-mode",
        type=str,
        choices=("diagonal", "tucker"),
        default="diagonal",
        help="Cold MoE shared-basis core mode (default: diagonal).",
    )
    p.add_argument("--full-hessian", action="store_true", help="Use full Cholesky Hessian whitening for Hero SVD.")
    p.add_argument("--min-hero-cosine", type=float, default=0.9990, help="Fail-closed Hero/Backbone cosine floor.")
    p.add_argument("--min-cold-cosine", type=float, default=0.85, help="Fail-closed Cold MoE mean cosine floor.")
    p.add_argument("--min-layer-output-cosine", type=float, default=0.990, help="Fail-closed layer output cosine floor.")
    p.add_argument("--max-ram-gib", type=float, default=10.0, help="Fail-closed peak streaming RAM budget in GiB.")
    p.add_argument("--no-auto-escalate", action="store_true", help="Disable Hero SVD rank auto-escalation.")
    p.add_argument("--compress-embeddings", action="store_true", help="Also compress global 2D embedding/lm_head matrices.")
    p.add_argument("--cal-tokens", type=int, default=16, help="Calibration batch tokens per layer (default: 16).")
    p.add_argument(
        "--reader-backend",
        type=str,
        choices=("auto", "pread", "safe_open"),
        default="auto",
        help="Safetensors reader backend (default: auto -> zero-mmap pread).",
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
            top_m_hero=args.top_m_hero,
            hero_svd_rank=args.hero_svd_rank,
            cold_shared_rank=args.cold_shared_rank,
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
        manifest = compress_hf_model_streaming(
            args.model_dir,
            args.output_dir,
            top_m_hero=args.top_m_hero,
            hero_svd_rank=args.hero_svd_rank,
            cold_shared_rank=args.cold_shared_rank,
            cold_core_mode=args.cold_core_mode,
            use_full_hessian=args.full_hessian,
            min_hero_cosine=args.min_hero_cosine,
            min_cold_cosine=args.min_cold_cosine,
            min_layer_output_cosine=args.min_layer_output_cosine,
            max_ram_gib=args.max_ram_gib,
            auto_escalate=not args.no_auto_escalate,
            compress_embeddings=args.compress_embeddings,
            cal_tokens=args.cal_tokens,
            reader_backend=args.reader_backend,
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
            f"[DONE] {manifest['layers_total']} layers -> {manifest['shards_total']} shards | "
            f"{manifest['blended_bits_per_weight']:.3f} b/w ({manifest['compression_vs_bf16_x']:.2f}x vs BF16) | "
            f"min_hero_cos={manifest['min_hero_cosine']:.6f} | peak_ram={manifest['peak_ram_gib']:.3f} GiB | "
            f"manifest_sha256={manifest['manifest_sha256'][:16]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
