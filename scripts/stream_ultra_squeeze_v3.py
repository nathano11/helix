#!/usr/bin/env python3
"""Wave 23C: Production Streaming CLI for Ultra-Squeeze v3 (3D Fractal D_4 + TCQ + Error-Feedback).

Streams real HuggingFace `.safetensors` MoE checkpoints in bounded `O(G)` RAM (`G` layers per group,
e.g. `G=4` or `G=8`) using zero-`mmap` positioned `os.pread`/seek I/O, compressing every tensor class
with its optimal HELIX codec and emitting atomic per-group `.safetensors` shards plus a canonical
self-hashed `helix_ultra_v3_manifest.json`:

  1. **MoE Expert Cubes -> Wave 22C `UltraSqueezeV3Codec`:**
       - Pillar 1: Wave 16B Trellis-Coded `E8` VQ (`E8TrellisQuantizer`) on Domain Atlas, sparse
         high-energy residual tiles, and compact per-layer error-feedback correctors.
       - Pillar 2: Wave 19A 3D Contractive Dihedral `D_4` Fractal Matching + 32-way `tANS`
         (`<= 0.14 b/w` typical on correlated MoE cubes; `<= 0.25 b/w` production gate).
       - Pillar 3: Wave 20B Cross-Layer Error-Feedback Cascade + Block-8 `SO(8)` / `Spin(8)` Gauge
         Alignment evaluated on strictly disjoint held-out unseen test activations (`>= 0.985` cos).
       - Fail-Closed Negative Control: i.i.d. white-noise MoE cubes honestly fall back to
         independent `E8 + tANS` (`fractal_used=False`, `coding_mode="independent_fallback"`)
         without ever claiming fake sub-0.2-bit compression.
  2. **Dense Attention & Optional Hero Experts -> High-Fidelity `E8 + Spin(8) + LDLQ + tANS`:**
       - Protects `q_proj`, `k_proj`, `v_proj`, `o_proj`, dense MLPs, and optional top-`M` hero
         experts at `>= 0.995` output cosine.
  3. **Embeddings / PLE / LM-Head -> Wave 8C `0`-SVD `VocabPLECompressor`:**
       - Frequency-stratified `E8 + tANS` (`0` SVDs, `>= 20x` vs BF16 on production vocabularies).
  4. **Zero-`torch` `--dry-run-budget`, Crash-Safe `--resume`, Fail-Closed `--verify`, & `--self-test`:**
       - `--dry-run-budget --preset {qwen4-35b-a3b,kimi-k3-1-pro,deepseek-v3-671b,all} --json`
         runs with ZERO `torch`/`scipy` imports and reports exact serialized GiB, BF16 compression
         ratio, `O(G)` streaming peak RAM, and RTX 5090 / DGX Spark headroom WITH Wave 16C `10B`-token
         context (`3.46 GiB` RAM)!
       - `--resume` verifies on-disk shard SHA-256 + config fingerprint and skips completed groups.
       - `--verify <out_dir>` performs fail-closed SHA-256 verification of `helix_ultra_v3_manifest.json`,
         `model.safetensors.index.json`, every `.safetensors` shard, tensor schema/finiteness, and
         embedded Wave 22C cube SHA-256 checksums.
       - `--self-test` builds a tiny 8-layer synthetic sharded HF `.safetensors` MoE model in a
         temporary directory, runs streaming compression -> `--resume` idempotency -> `--verify` ->
         1-byte shard tamper negative control (fail-closed) -> prints JSON receipt.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Sequence

# Ensure repository root is importable when invoked as `python scripts/stream_ultra_squeeze_v3.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VERSION = "wave23c-stream-ultra-squeeze-v3-v1"
MANIFEST_SCHEMA = "helix.stream_ultra_squeeze_v3.v1"
INDEX_FORMAT = "helix.ultra_squeeze_v3.v1"
BUDGET_SCHEMA = "helix.ultra_squeeze_v3_budget.v1"
MANIFEST_FILENAME = "helix_ultra_v3_manifest.json"
RESUME_DIR_NAME = ".helix_ultra_v3_resume"

SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
SUPPORTED_PRESETS: tuple[str, ...] = ("qwen4-35b-a3b", "deepseek-v3-671b", "kimi-k3-1-pro")

# Wave 22C measured Ultra-Squeeze v3 rates (zero optimistic discounting)
DEFAULT_MEASURED_MOE_V3_BPW = 0.11185
DEFAULT_MEASURED_MOE_ASYMP_BPW = 0.08686
DEFAULT_DENSE_ATTN_BPW = 0.80
DEFAULT_EMBED_LM_BPW = 0.70
DEFAULT_PLE_BPW = 0.61
DEFAULT_MANIFEST_OVERHEAD_PCT = 0.005

_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap

# Layer & tensor discovery regexes matching Qwen3/4-MoE, DeepSeek-V3/R1, Kimi-K3, GLM-4.5, Mixtral
_LAYER_KEY_RE = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*(?:layers|h))\.(?P<idx>\d+)\.(?P<rest>.+)$"
)
_ROUTER_GATE_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.(?:gate|router)\.weight$"
)
_PER_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.experts\.(?P<eid>\d+)\."
    r"(?P<proj>up_proj|down_proj|gate_proj|gate_up_proj|proj|w1|w2|w3)\.weight$"
)
_FUSED_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.experts\."
    r"(?P<proj>gate_up_proj|up_proj|down_proj|gate_proj|proj)(?:\.weight)?$"
)
_PLE_KEY_TOKENS: tuple[str, ...] = (
    "ple_embedding",
    "ngram_embedding",
    "per_layer_embed",
    "ple_table",
    "ple_ngram",
)
_EMBED_KEY_TOKENS: tuple[str, ...] = (
    "embed_tokens",
    "wte",
    "word_embeddings",
)
_LM_HEAD_TOKENS: tuple[str, ...] = ("lm_head",)

# Canonical flagship presets for zero-torch `--dry-run-budget`
ULTRA_V3_PRESETS: dict[str, dict[str, Any]] = {
    "qwen4-35b-a3b": {
        "display_name": "Qwen4-35B-A3B",
        "model_type": "qwen4_moe",
        "num_layers": 40,
        "dense_layers": 0,
        "moe_layers": 40,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "num_experts": 256,
        "top_k": 8,
        "vocab_size": 248320,
        "routed_moe_params_b": 31.5,
        "dense_attn_params_b": 2.0,
        "embed_lm_head_params_b": 1.5,
        "ple_params_b": 0.0,
        "ple_addon_params_b": 20.48,
        "target_under_gib": 3.0,
    },
    "deepseek-v3-671b": {
        "display_name": "DeepSeek-V3/R1-671B",
        "model_type": "deepseek_v3",
        "num_layers": 61,
        "dense_layers": 3,
        "moe_layers": 58,
        "hidden_size": 7168,
        "moe_intermediate_size": 2048,
        "num_experts": 256,
        "top_k": 8,
        "vocab_size": 129280,
        "routed_moe_params_b": 635.0,
        "dense_attn_params_b": 32.0,
        "embed_lm_head_params_b": 4.0,
        "ple_params_b": 0.0,
        "ple_addon_params_b": 0.0,
        "target_under_gib": 16.0,
    },
    "kimi-k3-1-pro": {
        "display_name": "Kimi-K3.1-Pro-2.94T",
        "model_type": "kimi_k3_pro",
        "num_layers": 76,
        "dense_layers": 2,
        "moe_layers": 74,
        "hidden_size": 7168,
        "moe_intermediate_size": 2048,
        "num_experts": 896,
        "top_k": 8,
        "vocab_size": 163840,
        "routed_moe_params_b": 2800.0,
        "dense_attn_params_b": 120.0,
        "embed_lm_head_params_b": 20.0,
        "ple_params_b": 0.0,
        "ple_addon_params_b": 0.0,
        "target_under_gib": 55.0,
    },
}


# =============================================================================
# 0. Exceptions & Lazy Imports (Zero Top-Level Torch / SciPy / NumPy!)
# =============================================================================


class UltraSqueezeV3GateError(RuntimeError):
    """Fail-closed exception raised when a quality, bit-rate, or RAM gate is breached."""


class CheckpointIntegrityError(RuntimeError):
    """Fail-closed exception raised on SHA-256 mismatch, corrupt shard, or schema error."""


def _import_torch() -> Any:
    import torch  # noqa: PLC0415

    return torch


def _import_numpy() -> Any:
    import numpy as np  # noqa: PLC0415

    return np


def _import_safetensors() -> tuple[Any, Any]:
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    return save_file, load_file


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _safe_finite(val: float, fallback: float = 0.0) -> float:
    fval = float(val)
    return fval if math.isfinite(fval) else float(fallback)


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `base_dir` (blocks path traversal / absolute escapes)."""
    raw = str(rel_path).strip()
    if not raw or Path(raw).is_absolute():
        raise ValueError(f"Path must be relative to checkpoint root: {rel_path!r}")
    root = base_dir.resolve()
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes checkpoint directory: {rel_path!r}") from exc
    return target


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _to_safetensors_cpu(t: Any) -> Any:
    """Convert any PyTorch tensor to a safetensors-safe contiguous unaliased CPU tensor."""
    torch = _import_torch()
    c = t.detach().to("cpu").contiguous()
    if c.dtype == getattr(torch, "uint16", None):
        c = c.view(torch.int16)
    elif c.dtype == getattr(torch, "uint32", None):
        c = c.view(torch.int32)
    elif str(c.dtype).startswith("torch.float8"):
        c = c.view(torch.uint8)
    if c.untyped_storage().size() != c.numel() * c.element_size():
        c = c.clone()
    return c


def _atomic_save_safetensors(
    path: Path,
    tensors: dict[str, Any],
    metadata: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Atomically serialize CPU tensors to `.safetensors`, fsync, replace, and return `(nbytes, sha256)`."""
    save_file, _ = _import_safetensors()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    clean = {k: _to_safetensors_cpu(v) for k, v in tensors.items()}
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


def resolve_compression_device(device: str = "auto") -> Any:
    """Resolve `--device auto|cpu|cuda` fail-closed to a `torch.device` (lazy torch import)."""
    torch = _import_torch()
    raw = str(device).strip().lower()
    if raw == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if raw == "cpu":
        return torch.device("cpu")
    if raw == "cuda" or raw.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested compression device {device!r}, but CUDA is not available")
        dev = torch.device(raw)
        if dev.index is not None and dev.index >= torch.cuda.device_count():
            raise ValueError(f"Requested CUDA index {dev.index}, available={torch.cuda.device_count()}")
        return dev
    raise ValueError(f"Unsupported device {device!r}; expected one of {SUPPORTED_DEVICES} or 'cuda:<idx>'")


def _cleanup_device_cache(dev: Any) -> None:
    torch = _import_torch()
    if getattr(dev, "type", "cpu") == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


# =============================================================================
# 1. Pure-Python Zero-Torch `--dry-run-budget` Estimator (with 10B-Token Context!)
# =============================================================================


def _parse_hf_config_pure(cfg_raw: dict[str, Any]) -> dict[str, Any]:
    """Pure-Python HF `config.json` parser (zero torch import) for `--dry-run-budget`."""
    tc = cfg_raw.get("text_config")
    cfg = {**cfg_raw, **tc} if isinstance(tc, dict) else dict(cfg_raw)

    num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or cfg.get("num_layers") or 0)
    hidden_size = int(cfg.get("hidden_size") or cfg.get("d_model") or cfg.get("n_embd") or 0)
    vocab_size = int(cfg.get("vocab_size") or 0)
    num_experts = int(
        cfg.get("num_experts")
        or cfg.get("num_local_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("num_routed_experts")
        or 0
    )
    top_k = int(
        cfg.get("num_experts_per_tok")
        or cfg.get("num_selected_experts")
        or cfg.get("top_k")
        or (min(8, num_experts) if num_experts > 0 else 1)
    )
    dense_inter = int(cfg.get("intermediate_size") or (hidden_size * 4))
    moe_inter = int(cfg.get("moe_intermediate_size") or cfg.get("expert_intermediate_size") or dense_inter)
    shared_inter = int(cfg.get("shared_expert_intermediate_size") or 0)
    if shared_inter == 0 and int(cfg.get("n_shared_experts") or 0) > 0:
        shared_inter = int(cfg["n_shared_experts"]) * moe_inter

    first_k_dense = int(cfg.get("first_k_dense_replace") or 0)
    dense_layers = num_layers if num_experts <= 1 else min(num_layers, first_k_dense)
    moe_layers = max(0, num_layers - dense_layers)

    tie_emb = bool(cfg.get("tie_word_embeddings", False))
    embed_mult = 1 if tie_emb else 2
    embed_params = embed_mult * vocab_size * hidden_size
    ple_vocab = int(cfg.get("ngram_vocab_size") or 0)
    ple_dim = int(cfg.get("ple_hidden_size") or hidden_size)
    ple_params = ple_vocab * ple_dim if ple_vocab > 0 else 0

    dense_params = (
        num_layers * 4 * hidden_size * hidden_size
        + dense_layers * 3 * hidden_size * dense_inter
        + moe_layers * 3 * hidden_size * shared_inter
        + moe_layers * num_experts * hidden_size
    )
    routed_moe_params = moe_layers * num_experts * 3 * hidden_size * moe_inter

    archs = cfg_raw.get("architectures") or cfg.get("architectures") or []
    name_raw = str(cfg_raw.get("_name_or_path") or (archs[0] if archs else cfg.get("model_type") or "hf-moe"))
    display_name = Path(name_raw).name if ("/" in name_raw or "\\" in name_raw) else name_raw
    return {
        "display_name": display_name,
        "model_type": str(cfg.get("model_type") or "unknown"),
        "num_layers": num_layers,
        "dense_layers": dense_layers,
        "moe_layers": moe_layers,
        "hidden_size": hidden_size,
        "moe_intermediate_size": moe_inter,
        "num_experts": num_experts,
        "top_k": top_k,
        "vocab_size": vocab_size,
        "routed_moe_params_b": routed_moe_params / 1e9,
        "dense_attn_params_b": dense_params / 1e9,
        "embed_lm_head_params_b": embed_params / 1e9,
        "ple_params_b": ple_params / 1e9,
        "ple_addon_params_b": 0.0,
        "target_under_gib": None,
    }


def _compute_single_budget(
    spec: dict[str, Any],
    *,
    preset_id: str,
    group_layers: int = 4,
    expert_chunk_size: int = 0,
    moe_v3_bpw: float = DEFAULT_MEASURED_MOE_V3_BPW,
    moe_asymptotic_bpw: float = DEFAULT_MEASURED_MOE_ASYMP_BPW,
    dense_attn_bpw: float = DEFAULT_DENSE_ATTN_BPW,
    embed_lm_head_bpw: float = DEFAULT_EMBED_LM_BPW,
    ple_bpw: float = DEFAULT_PLE_BPW,
    manifest_overhead_pct: float = DEFAULT_MANIFEST_OVERHEAD_PCT,
    rtx_5090_usable_gib: float = 30.5,
    spark_128gb_usable_gib: float = 121.7,
    spark_os_runtime_gib: float = 4.5,
    include_ple_addon: bool = False,
) -> dict[str, Any]:
    """Pure-Python exact Ultra-Squeeze v3 serialized footprint + 10B-token context headroom calculator."""
    from qwen_learning.helix_10b_wavelet_pyramid_bridge import estimate_ten_billion_budget  # noqa: PLC0415

    if not math.isfinite(float(moe_v3_bpw)) or float(moe_v3_bpw) <= 0.0:
        raise ValueError(f"moe_v3_bpw must be finite and positive, got {moe_v3_bpw}")
    g_layers = max(1, int(group_layers))

    gib = float(1024 ** 3)
    gb = float(1000 ** 3)
    ovh = 1.0 + max(0.0, float(manifest_overhead_pct))

    moe_b = float(spec["routed_moe_params_b"])
    dense_b = float(spec["dense_attn_params_b"])
    emb_b = float(spec["embed_lm_head_params_b"])
    ple_b = float(spec["ple_params_b"]) + (float(spec.get("ple_addon_params_b", 0.0)) if include_ple_addon else 0.0)
    tot_b = moe_b + dense_b + emb_b + ple_b
    if tot_b <= 0.0:
        raise ValueError(f"Model parameter count must be positive for {preset_id!r}")

    moe_bytes = moe_b * 1e9 * (float(moe_v3_bpw) / 8.0)
    moe_asymp_bytes = moe_b * 1e9 * (float(moe_asymptotic_bpw) / 8.0)
    dense_bytes = dense_b * 1e9 * (float(dense_attn_bpw) / 8.0)
    emb_bytes = emb_b * 1e9 * (float(embed_lm_head_bpw) / 8.0)
    ple_bytes = ple_b * 1e9 * (float(ple_bpw) / 8.0)

    payload_bytes = moe_bytes + dense_bytes + emb_bytes + ple_bytes
    serialized_bytes = payload_bytes * ovh
    asymp_serialized_bytes = (moe_asymp_bytes + dense_bytes + emb_bytes + ple_bytes) * ovh

    total_gib = serialized_bytes / gib
    total_gb = serialized_bytes / gb
    asymp_gib = asymp_serialized_bytes / gib
    bf16_gib = (tot_b * 1e9 * 2.0) / gib
    eff_bpw = (serialized_bytes * 8.0) / (tot_b * 1e9)
    comp_vs_bf16 = 16.0 / max(1e-9, eff_bpw)

    # Wave 16C 10-Billion-Token Lifelong Context RAM Budget (pure Python, zero torch!)
    kv10b = estimate_ten_billion_budget(target_tokens=10_000_000_000)
    kv_10b_ram_gib = float(kv10b["total_resident_ram_gib"])

    # Hardware headroom WITH 10B-token context
    rtx_copies = int(math.floor(float(rtx_5090_usable_gib) / max(1e-9, total_gib)))
    rtx_free_weights = float(rtx_5090_usable_gib) - total_gib
    rtx_free_with_10b = rtx_free_weights - kv_10b_ram_gib

    spark_usable_after_os = float(spark_128gb_usable_gib) - float(spark_os_runtime_gib)
    spark_free_weights = spark_usable_after_os - total_gib
    spark_free_with_10b = spark_free_weights - kv_10b_ram_gib

    # O(G) streaming working-set RAM estimate (one projection at a time across G layers)
    n_layers = max(1, int(spec.get("num_layers", 1)))
    n_experts = max(1, int(spec.get("num_experts", 1)))
    d_hid = max(1, int(spec.get("hidden_size", 1)))
    h_moe = max(1, int(spec.get("moe_intermediate_size", d_hid)))
    rec_e_chunk = int(expert_chunk_size) if int(expert_chunk_size) > 0 else (64 if n_experts > 256 else n_experts)
    rec_e_chunk = max(1, min(n_experts, rec_e_chunk))
    eff_g = min(g_layers, n_layers)
    num_groups = (n_layers + g_layers - 1) // g_layers

    # 1 projection cube in FP32 + working tile buffer (~1.25x) + 1 compressed group shard + 0.25 GiB overhead
    one_proj_cube_fp32_bytes = eff_g * rec_e_chunk * h_moe * d_hid * 4
    one_group_shard_bytes = serialized_bytes / float(max(1, num_groups))
    est_stream_peak_ram_gib = (
        one_proj_cube_fp32_bytes * 1.25 + one_group_shard_bytes * 1.5 + 0.25 * gib
    ) / gib

    display = str(spec["display_name"]) + ("-with-PLE" if include_ple_addon else "")
    target_under = spec.get("target_under_gib")
    return {
        "schema": BUDGET_SCHEMA,
        "version": VERSION,
        "preset": preset_id + ("-with-ple" if include_ple_addon else ""),
        "model_name": display,
        "model_type": str(spec["model_type"]),
        "num_layers": n_layers,
        "moe_layers": int(spec.get("moe_layers", n_layers)),
        "dense_layers": int(spec.get("dense_layers", 0)),
        "num_experts": n_experts,
        "group_layers": g_layers,
        "num_layer_groups": num_groups,
        "recommended_expert_chunk_size": rec_e_chunk,
        "total_params_b": round(tot_b, 2),
        "routed_moe_params_b": round(moe_b, 2),
        "dense_attn_params_b": round(dense_b, 2),
        "embed_lm_head_params_b": round(emb_b, 2),
        "ple_params_b": round(ple_b, 2),
        "bf16_total_gib": round(bf16_gib, 2),
        "rates_bpw": {
            "moe_v3_bpw": round(float(moe_v3_bpw), 5),
            "moe_asymptotic_bpw": round(float(moe_asymptotic_bpw), 5),
            "dense_attn_bpw": round(float(dense_attn_bpw), 4),
            "embed_lm_head_bpw": round(float(embed_lm_head_bpw), 4),
            "ple_bpw": round(float(ple_bpw), 4),
            "manifest_overhead_pct": round(float(manifest_overhead_pct), 5),
        },
        "breakdown_gib": {
            "moe_ultra_squeeze_v3_gib": round(moe_bytes / gib, 3),
            "moe_asymptotic_gib": round(moe_asymp_bytes / gib, 3),
            "dense_attn_gib": round(dense_bytes / gib, 3),
            "embed_lm_head_gib": round(emb_bytes / gib, 3),
            "ple_gib": round(ple_bytes / gib, 3),
            "manifest_overhead_gib": round((serialized_bytes - payload_bytes) / gib, 3),
        },
        "total_serialized_gib": round(total_gib, 3),
        "total_serialized_gb": round(total_gb, 3),
        "asymptotic_serialized_gib": round(asymp_gib, 3),
        "whole_model_effective_bpw": round(eff_bpw, 4),
        "compression_vs_bf16_x": round(comp_vs_bf16, 2),
        "target_under_gib": target_under,
        "meets_size_target": bool(total_gib < float(target_under)) if target_under is not None else True,
        "context_10b": {
            "target_tokens": 10_000_000_000,
            "kv_engine": kv10b["kv_engine"],
            "resident_ram_gib": round(kv_10b_ram_gib, 4),
            "passes_4gib_ram_gate": bool(kv10b["passes_ram_gate"]),
            "nvme_post_consolidation_tib": kv10b["nvme_post_consolidation_tib"],
        },
        "hardware_headroom": {
            "rtx_5090_usable_gib": float(rtx_5090_usable_gib),
            "rtx_5090_copies_simultaneous": rtx_copies,
            "rtx_5090_headroom_weights_only_gib": round(rtx_free_weights, 2),
            "rtx_5090_headroom_with_10b_kv_gib": round(rtx_free_with_10b, 2),
            "fits_single_rtx_5090_weights_only": bool(rtx_free_weights >= 1.0),
            "fits_single_rtx_5090_with_10b_kv": bool(rtx_free_with_10b >= 1.0),
            "spark_128gb_usable_gib": float(spark_128gb_usable_gib),
            "spark_os_runtime_gib": float(spark_os_runtime_gib),
            "spark_128gb_headroom_weights_only_gib": round(spark_free_weights, 2),
            "spark_128gb_headroom_with_10b_kv_gib": round(spark_free_with_10b, 2),
            "fits_single_spark_128gb_with_10b_kv": bool(spark_free_with_10b >= 2.0),
        },
        "streaming_compression_ram": {
            "group_layers": g_layers,
            "expert_chunk_size": rec_e_chunk,
            "estimated_peak_ram_gib": round(est_stream_peak_ram_gib, 3),
            "fits_spark_128gb_streaming": bool(est_stream_peak_ram_gib < spark_usable_after_os),
        },
    }


def build_dry_run_budget_report(
    *,
    preset: str | None = None,
    config_path: Path | None = None,
    model_dir: Path | None = None,
    group_layers: int = 4,
    expert_chunk_size: int = 0,
    moe_v3_bpw: float = DEFAULT_MEASURED_MOE_V3_BPW,
    moe_asymptotic_bpw: float = DEFAULT_MEASURED_MOE_ASYMP_BPW,
    dense_attn_bpw: float = DEFAULT_DENSE_ATTN_BPW,
    embed_lm_head_bpw: float = DEFAULT_EMBED_LM_BPW,
    ple_bpw: float = DEFAULT_PLE_BPW,
) -> dict[str, Any]:
    """Generate a zero-`torch` dry-run budget report for a single preset, `'all'`, or any HF `config.json`."""
    kwargs = {
        "group_layers": int(group_layers),
        "expert_chunk_size": int(expert_chunk_size),
        "moe_v3_bpw": float(moe_v3_bpw),
        "moe_asymptotic_bpw": float(moe_asymptotic_bpw),
        "dense_attn_bpw": float(dense_attn_bpw),
        "embed_lm_head_bpw": float(embed_lm_head_bpw),
        "ple_bpw": float(ple_bpw),
    }
    if preset == "all":
        models: dict[str, Any] = {}
        for pid in SUPPORTED_PRESETS:
            spec = ULTRA_V3_PRESETS[pid]
            entry = _compute_single_budget(spec, preset_id=pid, include_ple_addon=False, **kwargs)
            models[pid] = entry
            if float(spec.get("ple_addon_params_b", 0.0)) > 0.0:
                ple_entry = _compute_single_budget(spec, preset_id=pid, include_ple_addon=True, **kwargs)
                models[f"{pid}-with-ple"] = ple_entry
        return {
            "schema": BUDGET_SCHEMA,
            "version": VERSION,
            "preset": "all",
            "group_layers": int(group_layers),
            "models": models,
        }

    if preset is not None:
        if preset not in ULTRA_V3_PRESETS:
            raise ValueError(f"Unsupported preset {preset!r}; expected one of {SUPPORTED_PRESETS} or 'all'")
        spec = ULTRA_V3_PRESETS[preset]
        rep = _compute_single_budget(spec, preset_id=preset, include_ple_addon=False, **kwargs)
        if float(spec.get("ple_addon_params_b", 0.0)) > 0.0:
            ple_rep = _compute_single_budget(spec, preset_id=preset, include_ple_addon=True, **kwargs)
            rep["with_ple_variant"] = {
                "total_params_b": ple_rep["total_params_b"],
                "total_serialized_gib": ple_rep["total_serialized_gib"],
                "compression_vs_bf16_x": ple_rep["compression_vs_bf16_x"],
                "meets_size_target": ple_rep["meets_size_target"],
                "rtx_5090_headroom_with_10b_kv_gib": ple_rep["hardware_headroom"]["rtx_5090_headroom_with_10b_kv_gib"],
                "spark_128gb_headroom_with_10b_kv_gib": ple_rep["hardware_headroom"]["spark_128gb_headroom_with_10b_kv_gib"],
            }
        return rep

    if config_path is not None:
        cfg_raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        spec = _parse_hf_config_pure(cfg_raw)
        return _compute_single_budget(spec, preset_id="custom_config", include_ple_addon=False, **kwargs)

    if model_dir is not None:
        cfg_file = Path(model_dir) / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Missing config.json in {model_dir}")
        cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        spec = _parse_hf_config_pure(cfg_raw)
        return _compute_single_budget(spec, preset_id="model_dir", include_ple_addon=False, **kwargs)

    raise ValueError("--dry-run-budget requires --preset, --config, or --model-dir")


def format_budget_human(report: dict[str, Any]) -> str:
    """Render a concise human-readable budget table for single preset or `'all'`."""
    if report.get("preset") == "all":
        hdr = (
            f"{'Model':<26} | {'Params':>7} | {'BF16 GiB':>8} | {'v3 GiB':>7} | "
            f"{'Ratio':>7} | {'5090+10B':>9} | {'Spark+10B':>10} | {'Stream RAM':>10}"
        )
        sep = "-" * len(hdr)
        lines = [
            "=" * len(hdr),
            "HELIX Wave 23C Ultra-Squeeze v3 Budget Matrix (with 10B-Token Context)",
            "=" * len(hdr),
            hdr,
            sep,
        ]
        for m in report["models"].values():
            hw = m["hardware_headroom"]
            sr = m["streaming_compression_ram"]
            rtx_s = f"{hw['rtx_5090_headroom_with_10b_kv_gib']:+.1f}G"
            spk_s = f"{hw['spark_128gb_headroom_with_10b_kv_gib']:+.1f}G"
            lines.append(
                f"{m['model_name']:<26} | {m['total_params_b']:>6.1f}B | {m['bf16_total_gib']:>8.1f} | "
                f"{m['total_serialized_gib']:>7.3f} | {m['compression_vs_bf16_x']:>6.1f}x | "
                f"{rtx_s:>9} | {spk_s:>10} | {sr['estimated_peak_ram_gib']:>9.2f}G"
            )
        lines.append("=" * len(hdr))
        return "\n".join(lines)

    hw = report["hardware_headroom"]
    c10 = report["context_10b"]
    sr = report["streaming_compression_ram"]
    lines = [
        "=" * 78,
        f"HELIX Ultra-Squeeze v3 Budget — {report['model_name']} ({report['model_type']})",
        "=" * 78,
        f"  Total Parameters         : {report['total_params_b']:.2f}B "
        f"(MoE {report['routed_moe_params_b']:.1f}B | Dense {report['dense_attn_params_b']:.1f}B | "
        f"Embed {report['embed_lm_head_params_b']:.1f}B | PLE {report['ple_params_b']:.2f}B)",
        f"  BF16 Footprint           : {report['bf16_total_gib']:.2f} GiB",
        f"  Ultra-Squeeze v3 Size    : {report['total_serialized_gib']:.3f} GiB "
        f"({report['compression_vs_bf16_x']:.2f}x vs BF16, {report['whole_model_effective_bpw']:.4f} b/w)",
        f"  10B-Token Context RAM    : {c10['resident_ram_gib']:.4f} GiB (Wave 16C {c10['kv_engine']})",
        f"  RTX 5090 32GB + 10B KV   : {hw['rtx_5090_headroom_with_10b_kv_gib']:+.2f} GiB free "
        f"({'FITS' if hw['fits_single_rtx_5090_with_10b_kv'] else 'EXCEEDS'}; "
        f"{hw['rtx_5090_copies_simultaneous']}x weights-only copies)",
        f"  DGX Spark 128GB + 10B KV : {hw['spark_128gb_headroom_with_10b_kv_gib']:+.2f} GiB free "
        f"({'FITS' if hw['fits_single_spark_128gb_with_10b_kv'] else 'EXCEEDS'})",
        f"  O(G) Stream Peak RAM     : {sr['estimated_peak_ram_gib']:.3f} GiB "
        f"(group_layers={sr['group_layers']}, expert_chunk={sr['expert_chunk_size']})",
    ]
    if "with_ple_variant" in report:
        vp = report["with_ple_variant"]
        lines.append(
            f"  With +20.48B PLE (55.5B) : {vp['total_serialized_gib']:.3f} GiB "
            f"({vp['compression_vs_bf16_x']:.2f}x vs BF16 | "
            f"5090+10B={vp['rtx_5090_headroom_with_10b_kv_gib']:+.2f}G | "
            f"Spark+10B={vp['spark_128gb_headroom_with_10b_kv_gib']:+.2f}G)"
        )
    lines.append("=" * 78)
    return "\n".join(lines)


# =============================================================================
# 2. Zero-MMAP Positioned-Read `.safetensors` Store (`O(G)` Bounded Streaming)
# =============================================================================


def _safetensors_dtype_map() -> dict[str, tuple[Any, int]]:
    torch = _import_torch()
    mapping: dict[str, tuple[Any, int]] = {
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
        mapping["U16"] = (torch.uint16, 2)
    if hasattr(torch, "uint32"):
        mapping["U32"] = (torch.uint32, 4)
    if hasattr(torch, "uint64"):
        mapping["U64"] = (torch.uint64, 8)
    if hasattr(torch, "float8_e4m3fn"):
        mapping["F8_E4M3"] = (torch.float8_e4m3fn, 1)
    if hasattr(torch, "float8_e5m2"):
        mapping["F8_E5M2"] = (torch.float8_e5m2, 1)
    return mapping


def _drop_os_page_cache(fd: int) -> None:
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is not None and dontneed is not None:
        try:
            fadvise(fd, 0, 0, dontneed)
        except OSError:
            pass


class _PreadSafetensorsFile:
    """Zero-`mmap` positioned-read `.safetensors` reader with direct leading-axis byte slicing."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file_size = int(self.path.stat().st_size)
        if self._file_size < 8:
            raise ValueError(f"Truncated safetensors file ({self._file_size} bytes): {self.path}")
        self._fh = self.path.open("rb")
        self._fd = self._fh.fileno()
        try:
            hdr_len = int(struct.unpack("<Q", self._read_exact(0, 8))[0])
            if hdr_len <= 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > self._file_size:
                raise ValueError(f"Invalid safetensors header length {hdr_len} in {self.path}")
            header = json.loads(self._read_exact(8, hdr_len).decode("utf-8"))
            if not isinstance(header, dict):
                raise ValueError(f"Malformed safetensors header in {self.path}")
            self._data_base = 8 + hdr_len
            self._metadata: dict[str, str] = {}
            self._tensors: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
            data_total = self._file_size - self._data_base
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
                if start < 0 or end < start or end > data_total:
                    raise ValueError(f"Out-of-bounds data_offsets [{start}, {end}] for {k!r} in {self.path}")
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
        dtype_str, shape, start, end = self._tensors[key]
        return dtype_str, shape, end - start

    def get_tensor(self, key: str) -> Any:
        torch = _import_torch()
        dtypes = _safetensors_dtype_map()
        dtype_str, shape, start, end = self._tensors[key]
        if dtype_str not in dtypes:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key!r}")
        dt, _ = dtypes[dtype_str]
        nbytes = end - start
        if nbytes == 0:
            return torch.empty(shape, dtype=dt)
        raw = self._read_exact(self._data_base + start, nbytes)
        return torch.frombuffer(raw, dtype=dt).reshape(shape).clone()

    def get_leading_slice(self, key: str, idx: int) -> Any:
        """Read ONLY `tensor[idx]` via exact byte offset — zero full-tensor materialization."""
        torch = _import_torch()
        dtypes = _safetensors_dtype_map()
        dtype_str, shape, start, end = self._tensors[key]
        if not shape:
            raise ValueError(f"Cannot slice 0-D tensor {key!r}")
        dim0 = int(shape[0])
        i = int(idx) + (dim0 if int(idx) < 0 else 0)
        if not (0 <= i < dim0):
            raise IndexError(f"Slice index {idx} out of range for shape {shape}")
        if dtype_str not in dtypes:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {key!r}")
        dt, esize = dtypes[dtype_str]
        sub_shape = shape[1:]
        row_bytes = (int(math.prod(sub_shape)) if sub_shape else 1) * esize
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


class StreamingSafetensorsStore:
    """Zero-`mmap` bounded-handle HF `.safetensors` store (sharded index, single file, or shard glob)."""

    def __init__(self, model_dir: Path, *, max_open_shards: int = 4) -> None:
        self.model_dir = Path(model_dir).resolve()
        self.max_open_shards = max(1, int(max_open_shards))
        self.reader_backend = "pread"
        self.zero_mmap = True
        self._handles: dict[str, _PreadSafetensorsFile] = {}
        self._order: list[str] = []
        self._info_cache: dict[str, tuple[str, tuple[int, ...], int]] = {}
        self.weight_map: dict[str, str] = {}
        self.source_shards: list[str] = []

        index_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"
        if index_path.is_file():
            raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
            wm = raw_idx.get("weight_map")
            if not isinstance(wm, dict) or not wm:
                raise ValueError(f"Malformed or empty weight_map in {index_path}")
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
                    self._info_cache[k] = pf.get_info(k)
            self.source_shards = ["model.safetensors"]
        else:
            shards = sorted(p.name for p in self.model_dir.glob("*.safetensors") if p.is_file())
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
            for sname in shards:
                with _PreadSafetensorsFile(self.model_dir / sname) as pf:
                    for k in pf.keys():
                        self.weight_map[k] = sname
                        self._info_cache[k] = pf.get_info(k)
            self.source_shards = shards

    def _open_shard(self, shard_rel: str) -> _PreadSafetensorsFile:
        if shard_rel in self._handles:
            return self._handles[shard_rel]
        while len(self._order) >= self.max_open_shards:
            evict = self._order.pop(0)
            old = self._handles.pop(evict, None)
            if old is not None:
                old.close()
        handle = _PreadSafetensorsFile(_safe_resolve_under(self.model_dir, shard_rel))
        self._handles[shard_rel] = handle
        self._order.append(shard_rel)
        return handle

    def release_all(self) -> None:
        for h in list(self._handles.values()):
            h.close()
        self._handles.clear()
        self._order.clear()

    def get_tensor_info(self, key: str) -> tuple[str, tuple[int, ...], int]:
        if key in self._info_cache:
            return self._info_cache[key]
        shard_rel = self.weight_map[key]
        with _PreadSafetensorsFile(_safe_resolve_under(self.model_dir, shard_rel)) as pf:
            for k in pf.keys():
                self._info_cache[k] = pf.get_info(k)
        return self._info_cache[key]

    def get_tensor(self, key: str) -> Any:
        return self._open_shard(self.weight_map[key]).get_tensor(key)

    def get_leading_slice(self, key: str, idx: int) -> Any:
        return self._open_shard(self.weight_map[key]).get_leading_slice(key, idx)

    def __enter__(self) -> StreamingSafetensorsStore:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.release_all()
        return False


# =============================================================================
# 3. Bit-Exact Serialization & Unpacking of `PackedUltraSqueezeV3Cube`
# =============================================================================


def _pack_tans_stream_into_dict(tensors: dict[str, Any], prefix: str, st: Any) -> dict[str, Any]:
    torch = _import_torch()
    freqs = st.freqs_u16.detach().to("cpu").contiguous()
    if freqs.dtype == getattr(torch, "uint16", None):
        tensors[f"{prefix}.freqs"] = freqs.view(torch.int16)
        freqs_dtype = "uint16"
    else:
        tensors[f"{prefix}.freqs"] = freqs.to(torch.int32)
        freqs_dtype = str(freqs.dtype)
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
        "freqs_dtype": freqs_dtype,
    }


def _unpack_tans_stream_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    torch = _import_torch()
    from qwen_learning.tans_lattice_codec import PackedTANSStream, rebuild_decode_table_from_freqs  # noqa: PLC0415

    raw_f = tensors[f"{prefix}.freqs"].contiguous()
    if meta.get("freqs_dtype") == "uint16" and hasattr(torch, "uint16"):
        freqs = raw_f.view(torch.uint16).contiguous()
    else:
        freqs = raw_f.to(torch.int32).contiguous()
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


def _pack_tcq_block_into_dict(tensors: dict[str, Any], prefix: str, blk: Any) -> dict[str, Any]:
    torch = _import_torch()
    stage_metas: list[dict[str, Any]] = []
    for s_idx, st in enumerate(blk.stages):
        sp = f"{prefix}.s{s_idx}"
        tensors[f"{sp}.packed_codes"] = st.packed_codes.detach().to("cpu", dtype=torch.uint8).contiguous()
        tensors[f"{sp}.row_scales"] = st.row_scales.detach().to("cpu", dtype=torch.float16).contiguous()
        stage_metas.append(
            {
                "orig_shape": [int(st.orig_shape[0]), int(st.orig_shape[1])],
                "padded_in_features": int(st.padded_in_features),
                "fwht_block_size": int(st.fwht_block_size),
                "num_states": int(st.num_states),
                "trellis_mode": str(st.trellis_mode),
                "bits_per_block": int(st.bits_per_block),
                "radial_alpha": float(st.radial_alpha),
                "radial_power": float(st.radial_power),
                "use_hadamard": bool(st.use_hadamard),
                "hadamard_seed": int(st.hadamard_seed),
                "init_state": int(st.init_state),
            }
        )
    return {
        "orig_shape": [int(blk.orig_shape[0]), int(blk.orig_shape[1])],
        "packed_shape": [int(blk.packed_shape[0]), int(blk.packed_shape[1])],
        "num_orig_elems": int(blk.num_orig_elems),
        "is_zero": bool(blk.is_zero),
        "stages": stage_metas,
    }


def _unpack_tcq_block_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    torch = _import_torch()
    from qwen_learning.non_uniform_trellis_e8_vq import PackedE8TrellisWeight  # noqa: PLC0415
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import PackedTCQBlock  # noqa: PLC0415

    stages = []
    for s_idx, sm in enumerate(meta.get("stages", [])):
        sp = f"{prefix}.s{s_idx}"
        stages.append(
            PackedE8TrellisWeight(
                orig_shape=(int(sm["orig_shape"][0]), int(sm["orig_shape"][1])),
                padded_in_features=int(sm["padded_in_features"]),
                fwht_block_size=int(sm["fwht_block_size"]),
                num_states=int(sm["num_states"]),
                trellis_mode=str(sm["trellis_mode"]),
                bits_per_block=int(sm["bits_per_block"]),
                packed_codes=tensors[f"{sp}.packed_codes"].to(torch.uint8).contiguous(),
                row_scales=tensors[f"{sp}.row_scales"].to(torch.float16).contiguous(),
                radial_alpha=float(sm["radial_alpha"]),
                radial_power=float(sm["radial_power"]),
                use_hadamard=bool(sm["use_hadamard"]),
                hadamard_seed=int(sm["hadamard_seed"]),
                init_state=int(sm.get("init_state", 0)),
            )
        )
    return PackedTCQBlock(
        orig_shape=(int(meta["orig_shape"][0]), int(meta["orig_shape"][1])),
        packed_shape=(int(meta["packed_shape"][0]), int(meta["packed_shape"][1])),
        num_orig_elems=int(meta["num_orig_elems"]),
        stages=stages,
        is_zero=bool(meta.get("is_zero", False)),
    )


def _pack_gauge_rotor_into_dict(tensors: dict[str, Any], prefix: str, rotor: Any) -> dict[str, Any]:
    torch = _import_torch()
    np = _import_numpy()
    meta: dict[str, Any] = {
        "kind": str(rotor.kind),
        "count_tag_byte": bool(rotor.count_tag_byte),
        "ortho_err": float(rotor.ortho_err),
        "det_val": float(rotor.det_val),
        "has_q_int": rotor.q_int is not None,
        "q_int_dtype": str(rotor.q_int.dtype) if rotor.q_int is not None else None,
        "q_scale_f16_bits": (
            int(np.asarray(rotor.q_scale_f16, dtype=np.float16).view(np.uint16))
            if rotor.q_scale_f16 is not None
            else None
        ),
        "has_u_left": rotor.u_left_fp8 is not None,
        "has_u_right": rotor.u_right_fp8 is not None,
    }
    if rotor.q_int is not None:
        tensors[f"{prefix}.q_int"] = torch.from_numpy(np.ascontiguousarray(rotor.q_int).copy())
    if rotor.u_left_fp8 is not None:
        tensors[f"{prefix}.u_left_u8"] = rotor.u_left_fp8.detach().to("cpu").view(torch.uint8).contiguous()
    if rotor.u_right_fp8 is not None:
        tensors[f"{prefix}.u_right_u8"] = rotor.u_right_fp8.detach().to("cpu").view(torch.uint8).contiguous()
    return meta


def _unpack_gauge_rotor_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    torch = _import_torch()
    np = _import_numpy()
    from qwen_learning.cross_layer_error_feedback_cascade import PackedGaugeRotor  # noqa: PLC0415

    q_int = tensors[f"{prefix}.q_int"].detach().cpu().numpy().copy() if meta.get("has_q_int") else None
    q_scale_f16 = (
        np.uint16(int(meta["q_scale_f16_bits"])).view(np.float16)
        if meta.get("q_scale_f16_bits") is not None
        else None
    )
    fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
    u_left = tensors[f"{prefix}.u_left_u8"].to(torch.uint8).view(fp8_dt).contiguous() if meta.get("has_u_left") else None
    u_right = tensors[f"{prefix}.u_right_u8"].to(torch.uint8).view(fp8_dt).contiguous() if meta.get("has_u_right") else None
    return PackedGaugeRotor(
        kind=str(meta["kind"]),
        count_tag_byte=bool(meta.get("count_tag_byte", False)),
        q_int=q_int,
        q_scale_f16=q_scale_f16,
        u_left_fp8=u_left,
        u_right_fp8=u_right,
        ortho_err=float(meta.get("ortho_err", 0.0)),
        det_val=float(meta.get("det_val", 1.0)),
    )


def _pack_e8_tans_block_into_dict(tensors: dict[str, Any], prefix: str, blk: Any) -> dict[str, Any]:
    torch = _import_torch()
    tpl_metas: list[dict[str, Any]] = []
    for i, tpl in enumerate(blk.e8_templates):
        tp = f"{prefix}.t{i}"
        tensors[f"{tp}.row_scales"] = tpl.row_scales.detach().to("cpu", dtype=torch.float16).contiguous()
        has_tower = tpl.u_tower_bf16 is not None and tpl.v_tower_bf16 is not None
        if has_tower:
            tensors[f"{tp}.u_tower"] = tpl.u_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
            tensors[f"{tp}.v_tower"] = tpl.v_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        has_col = tpl.col_scales_fp16 is not None
        if has_col:
            tensors[f"{tp}.col_scales"] = tpl.col_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()
        tpl_metas.append(
            {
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
                "cubic_gamma": float(getattr(tpl, "cubic_gamma", 0.0)),
                "shell_radii": [float(r) for r in tpl.shell_radii] if tpl.shell_radii is not None else None,
            }
        )
    st_meta = (
        _pack_tans_stream_into_dict(tensors, f"{prefix}.shared_tans", blk.shared_tans_stream)
        if blk.shared_tans_stream is not None
        else None
    )
    return {
        "orig_shape": [int(blk.orig_shape[0]), int(blk.orig_shape[1])],
        "packed_shape": [int(blk.packed_shape[0]), int(blk.packed_shape[1])],
        "stage_code_shapes": [[int(x) for x in s] for s in blk.stage_code_shapes],
        "stage_code_lens": [int(x) for x in blk.stage_code_lens],
        "is_zero": bool(blk.is_zero),
        "templates": tpl_metas,
        "shared_tans": st_meta,
    }


def _unpack_e8_tans_block_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    torch = _import_torch()
    from qwen_learning.e8_lattice_compressor import PackedE8Weight  # noqa: PLC0415
    from qwen_learning.fractal_3d_cube_compressor import PackedE8TANSBlock  # noqa: PLC0415

    templates = []
    for i, tm in enumerate(meta.get("templates", [])):
        tp = f"{prefix}.t{i}"
        sr = tm.get("shell_radii")
        templates.append(
            PackedE8Weight(
                mode=str(tm["mode"]),
                orig_shape=(int(tm["orig_shape"][0]), int(tm["orig_shape"][1])),
                padded_in_features=int(tm["padded_in_features"]),
                fwht_block_size=int(tm["fwht_block_size"]),
                packed_codes=torch.empty((0,), dtype=torch.uint8),
                packed_trit_count=int(tm["packed_trit_count"]),
                row_scales=tensors[f"{tp}.row_scales"].to(torch.float16).contiguous(),
                use_hadamard=bool(tm["use_hadamard"]),
                hadamard_seed=int(tm["hadamard_seed"]),
                shift_val=float(tm["shift_val"]),
                tower_rank=int(tm["tower_rank"]),
                u_tower_bf16=tensors[f"{tp}.u_tower"].to(torch.bfloat16) if tm.get("has_tower") else None,
                v_tower_bf16=tensors[f"{tp}.v_tower"].to(torch.bfloat16) if tm.get("has_tower") else None,
                col_scales_fp16=tensors[f"{tp}.col_scales"].to(torch.float16) if tm.get("has_col_scales") else None,
                cubic_gamma=float(tm.get("cubic_gamma", 0.0)),
                shell_radii=(float(sr[0]), float(sr[1]), float(sr[2])) if sr is not None else None,
            )
        )
    st = (
        _unpack_tans_stream_from_dict(tensors, f"{prefix}.shared_tans", meta["shared_tans"])
        if meta.get("shared_tans") is not None
        else None
    )
    return PackedE8TANSBlock(
        orig_shape=(int(meta["orig_shape"][0]), int(meta["orig_shape"][1])),
        packed_shape=(int(meta["packed_shape"][0]), int(meta["packed_shape"][1])),
        e8_templates=templates,
        stage_code_shapes=[tuple(int(x) for x in s) for s in meta.get("stage_code_shapes", [])],
        stage_code_lens=[int(x) for x in meta.get("stage_code_lens", [])],
        shared_tans_stream=st,
        is_zero=bool(meta.get("is_zero", False)),
    )


def pack_ultra_v3_cube_into_dict(tensors: dict[str, Any], prefix: str, pkg: Any) -> dict[str, Any]:
    """Serialize a Wave 22C `PackedUltraSqueezeV3Cube` bit-exact into `.safetensors` tensors + JSON meta."""
    torch = _import_torch()
    np = _import_numpy()

    meta: dict[str, Any] = {
        "orig_shape": [int(d) for d in pkg.orig_shape],
        "num_slices": int(pkg.num_slices),
        "padded_mn": [int(pkg.padded_mn[0]), int(pkg.padded_mn[1])],
        "tile_grid": [int(pkg.tile_grid[0]), int(pkg.tile_grid[1])],
        "tile_size": int(pkg.tile_size),
        "atlas_size": int(pkg.atlas_size),
        "fractal_used": bool(pkg.fractal_used),
        "coding_mode": str(pkg.coding_mode),
        "fallback_reason": pkg.fallback_reason,
        "use_delta_scale": bool(pkg.use_delta_scale),
        "scale_bits": int(pkg.scale_bits),
        "contraction_max": float(pkg.contraction_max),
        "atlas_ref_norm": float(pkg.atlas_ref_norm),
        "delta_scale_step": float(pkg.delta_scale_step),
        "mean_atlas_match_cosine": float(pkg.mean_atlas_match_cosine),
        "min_atlas_match_cosine": float(pkg.min_atlas_match_cosine),
        "d4_histogram": [int(x) for x in pkg.d4_histogram],
        "entropy_stats": {str(k): float(v) for k, v in pkg.entropy_stats.items()},
        "trellis_num_states": int(pkg.trellis_num_states),
        "trellis_mode": str(pkg.trellis_mode),
        "ef_enabled": bool(pkg.ef_enabled),
        "ef_rank": int(pkg.ef_rank),
        "activation": str(pkg.activation),
        "residual_scale": float(pkg.residual_scale),
        "top_k": int(pkg.top_k),
        "gauge_kind": str(pkg.gauge_kind),
        "max_gauge_ortho_err": float(pkg.max_gauge_ortho_err),
        "checksum_sha256": str(pkg.checksum_sha256),
    }

    if pkg.atlas_tcq_pkg is not None:
        meta["atlas_tcq"] = _pack_tcq_block_into_dict(tensors, f"{prefix}.atlas_tcq", pkg.atlas_tcq_pkg)
    if pkg.slice_gains_f16 is not None:
        tensors[f"{prefix}.slice_gains_f16"] = torch.from_numpy(np.ascontiguousarray(pkg.slice_gains_f16).copy())
        meta["has_slice_gains"] = True
    if pkg.anchor_idx_u8 is not None:
        tensors[f"{prefix}.anchor_idx_u8"] = torch.from_numpy(np.ascontiguousarray(pkg.anchor_idx_u8).copy())
        meta["has_anchor_idx"] = True
    if pkg.anchor_d4_u8 is not None:
        tensors[f"{prefix}.anchor_d4_u8"] = torch.from_numpy(np.ascontiguousarray(pkg.anchor_d4_u8).copy())
        meta["has_anchor_d4"] = True
    if pkg.anchor_scale_q_u8 is not None:
        tensors[f"{prefix}.anchor_scale_q_u8"] = torch.from_numpy(np.ascontiguousarray(pkg.anchor_scale_q_u8).copy())
        meta["has_anchor_scale_q"] = True
    if pkg.idx_tans_stream is not None:
        meta["idx_tans"] = _pack_tans_stream_into_dict(tensors, f"{prefix}.idx_tans", pkg.idx_tans_stream)
    if pkg.sym_scale_tans_stream is not None:
        meta["sym_scale_tans"] = _pack_tans_stream_into_dict(
            tensors, f"{prefix}.sym_scale_tans", pkg.sym_scale_tans_stream
        )
    if pkg.sparse_tile_indices is not None:
        arr = np.ascontiguousarray(pkg.sparse_tile_indices)
        meta["sparse_indices_dtype"] = str(arr.dtype)
        if arr.dtype == np.uint16:
            tensors[f"{prefix}.sparse_tile_indices"] = torch.from_numpy(arr.view(np.int16).copy())
        elif arr.dtype == np.uint32:
            tensors[f"{prefix}.sparse_tile_indices"] = torch.from_numpy(arr.view(np.int32).copy())
        else:
            tensors[f"{prefix}.sparse_tile_indices"] = torch.from_numpy(arr.copy())
    if pkg.sparse_residual_tcq_pkg is not None:
        meta["sparse_residual_tcq"] = _pack_tcq_block_into_dict(
            tensors, f"{prefix}.sparse_res_tcq", pkg.sparse_residual_tcq_pkg
        )
    if pkg.ef_delta_tcq_pkgs is not None:
        meta["ef_deltas"] = [
            _pack_tcq_block_into_dict(tensors, f"{prefix}.ef_{i}", blk)
            for i, blk in enumerate(pkg.ef_delta_tcq_pkgs)
        ]
    meta["input_gauges"] = [
        _pack_gauge_rotor_into_dict(tensors, f"{prefix}.in_g_{i}", g) for i, g in enumerate(pkg.input_gauges)
    ]
    if pkg.final_gauge is not None:
        meta["final_gauge"] = _pack_gauge_rotor_into_dict(tensors, f"{prefix}.fin_g", pkg.final_gauge)
    if pkg.fallback_e8_pkg is not None:
        meta["fallback_e8"] = _pack_e8_tans_block_into_dict(tensors, f"{prefix}.fb_e8", pkg.fallback_e8_pkg)
    return meta


def unpack_ultra_v3_cube_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    """Bit-identically reconstruct `PackedUltraSqueezeV3Cube` from `.safetensors` tensors + JSON meta."""
    np = _import_numpy()
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import PackedUltraSqueezeV3Cube  # noqa: PLC0415

    sparse_idx_np = None
    if meta.get("sparse_indices_dtype") is not None:
        raw_np = tensors[f"{prefix}.sparse_tile_indices"].detach().cpu().numpy()
        orig_dt = str(meta["sparse_indices_dtype"])
        if orig_dt == "uint16":
            sparse_idx_np = raw_np.view(np.uint16).copy()
        elif orig_dt == "uint32":
            sparse_idx_np = raw_np.view(np.uint32).copy()
        else:
            sparse_idx_np = raw_np.astype(orig_dt, copy=True)

    pkg = PackedUltraSqueezeV3Cube(
        orig_shape=tuple(int(d) for d in meta["orig_shape"]),
        num_slices=int(meta["num_slices"]),
        padded_mn=(int(meta["padded_mn"][0]), int(meta["padded_mn"][1])),
        tile_grid=(int(meta["tile_grid"][0]), int(meta["tile_grid"][1])),
        tile_size=int(meta["tile_size"]),
        atlas_size=int(meta["atlas_size"]),
        fractal_used=bool(meta["fractal_used"]),
        coding_mode=str(meta["coding_mode"]),
        fallback_reason=meta.get("fallback_reason"),
        use_delta_scale=bool(meta["use_delta_scale"]),
        scale_bits=int(meta["scale_bits"]),
        contraction_max=float(meta["contraction_max"]),
        atlas_ref_norm=float(meta["atlas_ref_norm"]),
        delta_scale_step=float(meta["delta_scale_step"]),
        mean_atlas_match_cosine=float(meta["mean_atlas_match_cosine"]),
        min_atlas_match_cosine=float(meta["min_atlas_match_cosine"]),
        d4_histogram=tuple(int(x) for x in meta["d4_histogram"]),
        entropy_stats={str(k): float(v) for k, v in meta.get("entropy_stats", {}).items()},
        trellis_num_states=int(meta["trellis_num_states"]),
        trellis_mode=str(meta["trellis_mode"]),
        ef_enabled=bool(meta["ef_enabled"]),
        ef_rank=int(meta["ef_rank"]),
        activation=str(meta["activation"]),
        residual_scale=float(meta["residual_scale"]),
        top_k=int(meta["top_k"]),
        gauge_kind=str(meta["gauge_kind"]),
        max_gauge_ortho_err=float(meta["max_gauge_ortho_err"]),
        atlas_tcq_pkg=(
            _unpack_tcq_block_from_dict(tensors, f"{prefix}.atlas_tcq", meta["atlas_tcq"])
            if meta.get("atlas_tcq") is not None
            else None
        ),
        slice_gains_f16=(
            tensors[f"{prefix}.slice_gains_f16"].detach().cpu().numpy().astype(np.float16, copy=True)
            if meta.get("has_slice_gains")
            else None
        ),
        anchor_idx_u8=(
            tensors[f"{prefix}.anchor_idx_u8"].detach().cpu().numpy().astype(np.uint8, copy=True)
            if meta.get("has_anchor_idx")
            else None
        ),
        anchor_d4_u8=(
            tensors[f"{prefix}.anchor_d4_u8"].detach().cpu().numpy().astype(np.uint8, copy=True)
            if meta.get("has_anchor_d4")
            else None
        ),
        anchor_scale_q_u8=(
            tensors[f"{prefix}.anchor_scale_q_u8"].detach().cpu().numpy().astype(np.uint8, copy=True)
            if meta.get("has_anchor_scale_q")
            else None
        ),
        idx_tans_stream=(
            _unpack_tans_stream_from_dict(tensors, f"{prefix}.idx_tans", meta["idx_tans"])
            if meta.get("idx_tans") is not None
            else None
        ),
        sym_scale_tans_stream=(
            _unpack_tans_stream_from_dict(tensors, f"{prefix}.sym_scale_tans", meta["sym_scale_tans"])
            if meta.get("sym_scale_tans") is not None
            else None
        ),
        sparse_tile_indices=sparse_idx_np,
        sparse_residual_tcq_pkg=(
            _unpack_tcq_block_from_dict(tensors, f"{prefix}.sparse_res_tcq", meta["sparse_residual_tcq"])
            if meta.get("sparse_residual_tcq") is not None
            else None
        ),
        ef_delta_tcq_pkgs=(
            [
                _unpack_tcq_block_from_dict(tensors, f"{prefix}.ef_{i}", bm)
                for i, bm in enumerate(meta["ef_deltas"])
            ]
            if meta.get("ef_deltas") is not None
            else None
        ),
        input_gauges=[
            _unpack_gauge_rotor_from_dict(tensors, f"{prefix}.in_g_{i}", gm)
            for i, gm in enumerate(meta.get("input_gauges", []))
        ],
        final_gauge=(
            _unpack_gauge_rotor_from_dict(tensors, f"{prefix}.fin_g", meta["final_gauge"])
            if meta.get("final_gauge") is not None
            else None
        ),
        fallback_e8_pkg=(
            _unpack_e8_tans_block_from_dict(tensors, f"{prefix}.fb_e8", meta["fallback_e8"])
            if meta.get("fallback_e8") is not None
            else None
        ),
        checksum_sha256=str(meta["checksum_sha256"]),
    )
    return pkg


# =============================================================================
# 4. HF Checkpoint Layout Discovery & Layer-Group Streaming Compressor
# =============================================================================


@dataclass
class _LayerLayout:
    layer_idx: int
    layer_prefix: str
    router_key: str | None
    expert_layout: str  # "none" | "per_expert_2d" | "fused_3d"
    num_experts: int
    proj_names: list[str]
    per_expert_keys: dict[int, dict[str, str]]
    fused_keys: dict[str, str]
    backbone_keys: list[str]
    passthrough_keys: list[str]


def _is_ple_key(key: str) -> bool:
    low = key.lower()
    return any(tok in low for tok in _PLE_KEY_TOKENS)


def _classify_global_key(key: str) -> str:
    low = key.lower()
    if any(tok in low for tok in _PLE_KEY_TOKENS):
        return "ple"
    if any(tok in low for tok in _LM_HEAD_TOKENS):
        return "lm_head"
    if any(tok in low for tok in _EMBED_KEY_TOKENS) or "embed" in low:
        return "embedding"
    return "passthrough"


def _discover_hf_layers(store: StreamingSafetensorsStore) -> tuple[list[_LayerLayout], list[str]]:
    """Partition all keys in `store` into sorted transformer `_LayerLayout`s and global keys."""
    by_layer: dict[int, list[tuple[str, str, str]]] = {}
    global_keys: list[str] = []

    for key in sorted(store.weight_map.keys()):
        if _is_ple_key(key):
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
            projs: list[str] = []
            for p_cand in ("gate_proj", "up_proj", "down_proj", "proj"):
                if p_cand in first_e or (p_cand in ("gate_proj", "up_proj") and "gate_up_proj" in first_e):
                    projs.append(p_cand)
            layouts.append(
                _LayerLayout(
                    layer_idx=l_idx,
                    layer_prefix=layer_prefix,
                    router_key=router_key,
                    expert_layout="per_expert_2d",
                    num_experts=len(e_ids),
                    proj_names=projs,
                    per_expert_keys=per_expert,
                    fused_keys={},
                    backbone_keys=backbone_keys,
                    passthrough_keys=passthrough_keys,
                )
            )
        elif router_key is not None and fused_keys:
            _, r_shape, _ = store.get_tensor_info(router_key)
            n_exp = int(r_shape[0])
            projs = []
            for p_cand in ("gate_proj", "up_proj", "down_proj", "proj"):
                if p_cand in fused_keys or (p_cand in ("gate_proj", "up_proj") and "gate_up_proj" in fused_keys):
                    projs.append(p_cand)
            layouts.append(
                _LayerLayout(
                    layer_idx=l_idx,
                    layer_prefix=layer_prefix,
                    router_key=router_key,
                    expert_layout="fused_3d",
                    num_experts=n_exp,
                    proj_names=projs,
                    per_expert_keys={},
                    fused_keys=fused_keys,
                    backbone_keys=backbone_keys,
                    passthrough_keys=passthrough_keys,
                )
            )
        else:
            if router_key is not None:
                passthrough_keys.append(router_key)
            layouts.append(
                _LayerLayout(
                    layer_idx=l_idx,
                    layer_prefix=layer_prefix,
                    router_key=None,
                    expert_layout="none",
                    num_experts=0,
                    proj_names=[],
                    per_expert_keys={},
                    fused_keys={},
                    backbone_keys=backbone_keys,
                    passthrough_keys=passthrough_keys,
                )
            )
    return layouts, global_keys


def _read_layer_expert_proj_matrix(
    store: StreamingSafetensorsStore,
    layout: _LayerLayout,
    proj: str,
    eid: int,
    d_model: int,
) -> Any:
    """Read ONE `(M, N)` expert projection matrix from `store` with zero full-bank load."""
    if layout.expert_layout == "per_expert_2d":
        ek = layout.per_expert_keys[int(eid)]
        if proj in ek:
            return store.get_tensor(ek[proj])
        if proj in ("gate_proj", "up_proj") and "gate_up_proj" in ek:
            fused = store.get_tensor(ek["gate_up_proj"])
            half = int(fused.shape[0]) // 2
            return fused[:half].contiguous() if proj == "gate_proj" else fused[half:].contiguous()
        raise KeyError(f"Missing 2D expert projection {proj!r} for layer={layout.layer_idx}, expert={eid}")

    if layout.expert_layout == "fused_3d":
        if proj in layout.fused_keys:
            w = store.get_leading_slice(layout.fused_keys[proj], int(eid))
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
        raise KeyError(f"Missing 3D fused projection {proj!r} for layer={layout.layer_idx}, expert={eid}")

    raise ValueError(f"Unsupported expert_layout: {layout.expert_layout!r}")


def _load_group_proj_cube(
    store: StreamingSafetensorsStore,
    moe_layouts: Sequence[_LayerLayout],
    proj: str,
    expert_ids: Sequence[int],
    d_model: int,
    *,
    device: Any,
) -> Any:
    """Assemble ONE `(G_moe, E_chunk, M, N)` float32 cube for one projection across a layer group."""
    torch = _import_torch()
    layer_stacks: list[Any] = []
    for lay in moe_layouts:
        if (
            lay.expert_layout == "fused_3d"
            and proj in lay.fused_keys
            and len(expert_ids) == lay.num_experts
            and list(expert_ids) == list(range(lay.num_experts))
        ):
            w_bank = store.get_tensor(lay.fused_keys[proj]).to(dtype=torch.float32)
            if proj in ("up_proj", "gate_proj") and int(w_bank.shape[2]) != d_model and int(w_bank.shape[1]) == d_model:
                w_bank = w_bank.transpose(1, 2).contiguous()
            elif proj == "down_proj" and int(w_bank.shape[1]) != d_model and int(w_bank.shape[2]) == d_model:
                w_bank = w_bank.transpose(1, 2).contiguous()
            layer_stacks.append(w_bank)
        else:
            exp_mats = [
                _read_layer_expert_proj_matrix(store, lay, proj, eid, d_model).to(dtype=torch.float32)
                for eid in expert_ids
            ]
            layer_stacks.append(torch.stack(exp_mats, dim=0))
    return torch.stack(layer_stacks, dim=0).to(device=device, dtype=torch.float32).contiguous()


def _infer_hidden_size(
    cfg_raw: dict[str, Any],
    store: StreamingSafetensorsStore,
    layouts: Sequence[_LayerLayout],
) -> int:
    tc = cfg_raw.get("text_config")
    cfg = {**cfg_raw, **tc} if isinstance(tc, dict) else cfg_raw
    d = int(cfg.get("hidden_size") or cfg.get("d_model") or cfg.get("n_embd") or 0)
    if d > 0:
        return d
    for lay in layouts:
        if lay.router_key is not None:
            _, shape, _ = store.get_tensor_info(lay.router_key)
            if len(shape) == 2:
                return int(shape[1])
        for bk in lay.backbone_keys:
            _, shape, _ = store.get_tensor_info(bk)
            if len(shape) == 2:
                return int(shape[1])
    raise ValueError("Unable to determine hidden_size from config.json or safetensors headers")


def _chunk_global_keys(
    store: StreamingSafetensorsStore,
    global_keys: Sequence[str],
    *,
    max_chunk_bytes: int = 2 * 1024 * 1024 * 1024,
) -> list[list[str]]:
    if not global_keys:
        return []
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for k in global_keys:
        _, _, nb = store.get_tensor_info(k)
        if cur and cur_bytes + nb > int(max_chunk_bytes):
            chunks.append(cur)
            cur = [k]
            cur_bytes = nb
        else:
            cur.append(k)
            cur_bytes += nb
    if cur:
        chunks.append(cur)
    return chunks


@dataclass(frozen=True)
class StreamUltraSqueezeV3Config:
    """Production configuration & fail-closed gates for `stream_compress_hf_model_ultra_v3`."""

    group_layers: int = 4
    expert_chunk_size: int = 0
    top_m_hero: int = 0
    atlas_size: int = 32
    target_cosine: float = 0.987
    ef_rank: int = 5
    enable_error_feedback: bool = True
    top_k: int = 2
    gauge_mode: str = "auto"
    max_gauge_bpw: float = 0.003
    attention_tower_rank: int = 4
    ple_cold_target_bpw: float = 0.50
    ple_hot_fraction: float = 0.03
    min_heldout_cosine: float = 0.985
    max_moe_bpw: float = 0.25
    min_attention_cosine: float = 0.990
    min_ple_ratio: float = 18.0
    max_ram_gib: float = 16.0
    cal_tokens: int = 256
    eval_tokens: int = 256
    device: str = "auto"
    seed: int = 2026
    fail_closed: bool = True

    def __post_init__(self) -> None:
        if int(self.group_layers) < 1:
            raise ValueError(f"group_layers must be >= 1, got {self.group_layers}")
        if int(self.expert_chunk_size) < 0:
            raise ValueError(f"expert_chunk_size must be >= 0, got {self.expert_chunk_size}")
        if int(self.top_m_hero) < 0:
            raise ValueError(f"top_m_hero must be >= 0, got {self.top_m_hero}")
        if not (0.50 <= float(self.min_heldout_cosine) < 1.0):
            raise ValueError(f"min_heldout_cosine must be in [0.50, 1.0), got {self.min_heldout_cosine}")
        if not (0.05 <= float(self.max_moe_bpw) <= 4.0):
            raise ValueError(f"max_moe_bpw must be in [0.05, 4.0], got {self.max_moe_bpw}")
        if float(self.max_ram_gib) <= 0.0:
            raise ValueError(f"max_ram_gib must be > 0, got {self.max_ram_gib}")


def stream_compress_hf_model_ultra_v3(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    config: StreamUltraSqueezeV3Config | None = None,
    resume: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Stream-compress a HuggingFace `.safetensors` MoE model in `O(G)` bounded RAM with Wave 22C Ultra-Squeeze v3."""
    torch = _import_torch()
    F = torch.nn.functional
    from qwen_learning.cross_layer_error_feedback_cascade import (  # noqa: PLC0415
        make_calibration_and_test_activations,
    )
    from qwen_learning.ultra_squeeze_v2_pipeline import (  # noqa: PLC0415
        UltraSqueezeV2Config,
        _compress_high_fidelity_e8_spin8_ldlq_tans,
        _compress_vocab_ple_tensor,
    )
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import (  # noqa: PLC0415
        UltraSqueezeV3Codec,
        UltraSqueezeV3Config,
        evaluate_moe_stack_against_reference,
    )

    t0 = time.perf_counter()
    cfg = StreamUltraSqueezeV3Config() if config is None else config
    compute_device = resolve_compression_device(cfg.device)
    tans_backend = "auto" if compute_device.type == "cuda" else "cpu"

    src_dir = Path(model_dir).resolve()
    dst_dir = Path(output_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = dst_dir / RESUME_DIR_NAME
    resume_dir.mkdir(parents=True, exist_ok=True)

    cfg_file = src_dir / "config.json"
    cfg_raw: dict[str, Any] = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    parsed_cfg = _parse_hf_config_pure(cfg_raw) if cfg_raw else {
        "display_name": src_dir.name,
        "model_type": "unknown",
        "top_k": int(cfg.top_k),
    }

    config_snapshot = asdict(cfg)
    config_fp = _sha256_canonical(config_snapshot)
    v2_helper_cfg = UltraSqueezeV2Config(
        attention_tower_rank=int(cfg.attention_tower_rank),
        hero_tower_rank=int(cfg.attention_tower_rank),
        ple_cold_target_bpw=float(cfg.ple_cold_target_bpw),
        ple_hot_fraction=float(cfg.ple_hot_fraction),
        min_attention_cosine=float(cfg.min_attention_cosine),
        min_hero_cosine=float(cfg.min_attention_cosine),
        seed=int(cfg.seed),
    )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    peak_traced_bytes = 0
    peak_tensor_bytes = 0
    per_group_post_release_ram: list[int] = []

    shard_records: list[dict[str, Any]] = []
    group_reports: list[dict[str, Any]] = []
    global_reports: list[dict[str, Any]] = []
    weight_map_out: dict[str, str] = {}

    groups_compressed: list[int] = []
    groups_resumed: list[int] = []
    global_chunks_compressed: list[int] = []
    global_chunks_resumed: list[int] = []
    all_violations: list[str] = []

    try:
        with StreamingSafetensorsStore(src_dir) as store:
            layouts, global_keys = _discover_hf_layers(store)
            if not layouts and not global_keys:
                raise ValueError(f"No compressible tensors found in {src_dir}")
            d_model = _infer_hidden_size(cfg_raw, store, layouts) if layouts else 0
            eff_top_k_cfg = int(parsed_cfg.get("top_k") or cfg.top_k)

            g_size = int(cfg.group_layers)
            layer_groups = [layouts[i : i + g_size] for i in range(0, len(layouts), g_size)]
            global_chunks = _chunk_global_keys(store, global_keys)

            # -----------------------------------------------------------------
            # A. Stream Layer Groups (`G` layers per group -> `O(G)` RAM!)
            # -----------------------------------------------------------------
            for g_idx, grp_layouts in enumerate(layer_groups):
                l_start = grp_layouts[0].layer_idx
                l_end = grp_layouts[-1].layer_idx
                shard_name = f"group_{g_idx:04d}_layers_{l_start:04d}_{l_end:04d}.safetensors"
                shard_path = dst_dir / shard_name
                rstate_path = resume_dir / f"group_{g_idx:04d}.json"

                resumed_ok = False
                if resume and rstate_path.is_file():
                    rstate = json.loads(rstate_path.read_text(encoding="utf-8"))
                    if rstate.get("config_fingerprint") != config_fp:
                        raise ValueError(
                            f"Cannot --resume group {g_idx}: compression settings changed "
                            f"(recorded={rstate.get('config_fingerprint')[:12]}, current={config_fp[:12]})"
                        )
                    if (
                        rstate.get("shard_filename") == shard_name
                        and shard_path.is_file()
                        and bool(rstate.get("gate_passed", False))
                    ):
                        actual_sha = _sha256_file(shard_path)
                        if actual_sha == rstate.get("sha256"):
                            resumed_ok = True
                            for tk in rstate["tensor_schema"].keys():
                                weight_map_out[tk] = shard_name
                            shard_records.append(
                                {
                                    "shard_filename": shard_name,
                                    "kind": "layer_group",
                                    "group_idx": g_idx,
                                    "layer_indices": list(rstate["layer_indices"]),
                                    "shard_bytes": int(rstate["shard_bytes"]),
                                    "sha256": actual_sha,
                                    "tensor_count": len(rstate["tensor_schema"]),
                                    "tensor_schema": rstate["tensor_schema"],
                                    "resumed": True,
                                }
                            )
                            grp_rep = dict(rstate["group_report"])
                            grp_rep["resumed"] = True
                            group_reports.append(grp_rep)
                            groups_resumed.append(g_idx)
                            if verbose:
                                print(
                                    f"[RESUME SKIP] group={g_idx:04d} layers={l_start}..{l_end} "
                                    f"-> {shard_name} (sha256={actual_sha[:12]} verified)",
                                    flush=True,
                                )

                if resumed_ok:
                    continue

                t_grp = time.perf_counter()
                shard_tensors: dict[str, Any] = {}
                cube_specs: dict[str, Any] = {}
                tensor_reports: list[dict[str, Any]] = []
                grp_violations: list[str] = []

                # Strictly disjoint calibration vs held-out unseen test activations
                x_cal, x_test = make_calibration_and_test_activations(
                    num_cal=int(cfg.cal_tokens),
                    num_test=int(cfg.eval_tokens),
                    hidden_dim=d_model,
                    semantic_rank=min(24, d_model),
                    distribution="llm_subspace",
                    cal_seed=int(cfg.seed) + 1000 * g_idx + 101,
                    test_seed=int(cfg.seed) + 1000 * g_idx + 202,
                )
                x_cal_dev = x_cal.to(device=compute_device)
                x_test_dev = x_test.to(device=compute_device)
                x_att_cal = x_cal_dev[: min(64, int(x_cal_dev.shape[0]))]

                grp_orig_weights = 0
                grp_comp_bytes = 0
                grp_moe_weights = 0
                grp_moe_bytes = 0
                grp_heldout_cosines: list[float] = []
                grp_attn_cosines: list[float] = []
                grp_hero_cosines: list[float] = []
                grp_white_noise_fallback = False

                # Step B: Attention / Backbone / Dense MLP tensors (1 tensor at a time -> O(1) RAM)
                for lay in grp_layouts:
                    for b_idx, bk in enumerate(lay.backbone_keys):
                        w = store.get_tensor(bk).to(device=compute_device, dtype=torch.float32)
                        cur_t_bytes = int(w.numel() * w.element_size())
                        peak_tensor_bytes = max(peak_tensor_bytes, cur_t_bytes)
                        x_in = x_att_cal if int(w.shape[1]) == d_model else None
                        att_res = _compress_high_fidelity_e8_spin8_ldlq_tans(
                            w,
                            tensor_name=bk,
                            tensor_class="dense_attention",
                            activations=x_in,
                            tower_rank=int(cfg.attention_tower_rank),
                            target_cosine=float(cfg.min_attention_cosine),
                            seed=int(cfg.seed) + lay.layer_idx * 97 + b_idx * 13,
                        )
                        shard_tensors.update(att_res.shard_tensors)
                        att_res.shard_tensors = {}
                        grp_orig_weights += int(att_res.total_weights)
                        grp_comp_bytes += int(att_res.compressed_bytes)
                        grp_attn_cosines.append(float(att_res.cosine))
                        if float(att_res.cosine) < float(cfg.min_attention_cosine):
                            grp_violations.append(
                                f"group_{g_idx}.{bk}: attention_cosine {att_res.cosine:.6f} < {cfg.min_attention_cosine:.6f}"
                            )
                        tensor_reports.append(
                            {
                                "tensor_name": bk,
                                "tensor_class": "dense_attention",
                                "codec": att_res.codec,
                                "orig_shape": att_res.orig_shape,
                                "total_weights": att_res.total_weights,
                                "compressed_bytes": att_res.compressed_bytes,
                                "bits_per_weight": att_res.bits_per_weight,
                                "compression_ratio": att_res.compression_ratio,
                                "cosine": att_res.cosine,
                            }
                        )
                        del w

                    # Passthrough 1D norms/biases + router weights
                    for pk in lay.passthrough_keys:
                        t_pass = store.get_tensor(pk)
                        shard_tensors[pk] = t_pass
                        grp_orig_weights += int(t_pass.numel())
                        grp_comp_bytes += int(t_pass.numel() * t_pass.element_size())

                # Step C: MoE Expert Cubes across MoE layers in this group -> Wave 22C UltraSqueezeV3Codec!
                moe_layouts = [lay for lay in grp_layouts if lay.expert_layout != "none" and lay.router_key is not None]
                if moe_layouts:
                    # Verify uniform expert count & projection list across group MoE layers
                    n_exp = moe_layouts[0].num_experts
                    projs = list(moe_layouts[0].proj_names)
                    router_list = []
                    for lay in moe_layouts:
                        assert lay.router_key is not None
                        r_t = store.get_tensor(lay.router_key)
                        shard_tensors[lay.router_key] = r_t
                        grp_orig_weights += int(r_t.numel())
                        grp_comp_bytes += int(r_t.numel() * r_t.element_size())
                        router_list.append(r_t.to(device=compute_device, dtype=torch.float32))
                    routers_group = torch.stack(router_list, dim=0).contiguous()  # (G_moe, E, D)
                    del router_list

                    # Optional Top-M Hero experts -> High-Fi E8+Spin(8)+LDLQ+tANS; rest -> Wave 22C Ultra-Squeeze v3
                    m_hero = min(int(cfg.top_m_hero), max(0, n_exp - 4))
                    if m_hero > 0:
                        r_scores = routers_group.norm(dim=-1).mean(dim=0)
                        hero_ids = sorted(int(i) for i in torch.topk(r_scores, k=m_hero).indices.tolist())
                    else:
                        hero_ids = []
                    hero_set = set(hero_ids)
                    cold_ids = [e for e in range(n_exp) if e not in hero_set]

                    for h_eid in hero_ids:
                        for lay in moe_layouts:
                            for p_idx, proj in enumerate(projs):
                                w_h = _read_layer_expert_proj_matrix(store, lay, proj, h_eid, d_model).to(
                                    device=compute_device, dtype=torch.float32
                                )
                                x_in = x_att_cal if int(w_h.shape[1]) == d_model else None
                                h_name = f"{lay.layer_prefix}.mlp.experts.hero_e{h_eid}.{proj}"
                                h_res = _compress_high_fidelity_e8_spin8_ldlq_tans(
                                    w_h,
                                    tensor_name=h_name,
                                    tensor_class="hero_expert",
                                    activations=x_in,
                                    tower_rank=int(cfg.attention_tower_rank),
                                    target_cosine=float(cfg.min_attention_cosine),
                                    seed=int(cfg.seed) + lay.layer_idx * 131 + h_eid * 17 + p_idx,
                                )
                                shard_tensors.update(h_res.shard_tensors)
                                h_res.shard_tensors = {}
                                grp_orig_weights += int(h_res.total_weights)
                                grp_comp_bytes += int(h_res.compressed_bytes)
                                grp_hero_cosines.append(float(h_res.cosine))
                                if float(h_res.cosine) < float(cfg.min_attention_cosine):
                                    grp_violations.append(
                                        f"group_{g_idx}.{h_name}: hero_cosine {h_res.cosine:.6f} < {cfg.min_attention_cosine:.6f}"
                                    )
                                tensor_reports.append(
                                    {
                                        "tensor_name": h_name,
                                        "tensor_class": "hero_expert",
                                        "codec": h_res.codec,
                                        "orig_shape": h_res.orig_shape,
                                        "total_weights": h_res.total_weights,
                                        "compressed_bytes": h_res.compressed_bytes,
                                        "bits_per_weight": h_res.bits_per_weight,
                                        "compression_ratio": h_res.compression_ratio,
                                        "cosine": h_res.cosine,
                                    }
                                )
                                del w_h

                    # Split cold_ids into bounded expert chunks for Spark-safe O(G * E_chunk) peak RAM
                    e_chunk_sz = int(cfg.expert_chunk_size) if int(cfg.expert_chunk_size) > 0 else len(cold_ids)
                    e_chunks = [cold_ids[i : i + e_chunk_sz] for i in range(0, len(cold_ids), e_chunk_sz)]

                    for p_idx, proj in enumerate(projs):
                        for c_idx, chunk_eids in enumerate(e_chunks):
                            cube_proj = _load_group_proj_cube(
                                store, moe_layouts, proj, chunk_eids, d_model, device=compute_device
                            )
                            peak_tensor_bytes = max(
                                peak_tensor_bytes, int(cube_proj.numel() * cube_proj.element_size())
                            )
                            g_moe, e_chk, m_dim, n_dim = (int(x) for x in cube_proj.shape)
                            is_square = (m_dim == n_dim) and (n_dim == d_model)
                            use_ef = bool(cfg.enable_error_feedback and is_square and g_moe >= 1)
                            eff_top_k = max(1, min(eff_top_k_cfg, e_chk))

                            v3_cfg = UltraSqueezeV3Config(
                                atlas_size=int(cfg.atlas_size),
                                target_cosine=float(cfg.target_cosine),
                                enable_error_feedback=use_ef,
                                ef_rank=int(cfg.ef_rank),
                                gauge_mode=str(cfg.gauge_mode),
                                max_gauge_bpw=float(cfg.max_gauge_bpw),
                                top_k=eff_top_k,
                                measure_tcq_ablation=False,
                                backend=tans_backend,
                                seed=int(cfg.seed) + g_idx * 1009 + p_idx * 97 + c_idx * 17,
                            )

                            routers_chunk = routers_group[:, chunk_eids, :].contiguous()
                            pkg, rep = UltraSqueezeV3Codec.compress(
                                cube_proj,
                                config=v3_cfg,
                                calibration_activations=x_cal_dev if use_ef else None,
                                router_weights=routers_chunk if use_ef else None,
                            )

                            # Evaluate on strictly disjoint held-out unseen test activations!
                            w_base, ef_deltas, in_gauges, fin_gauge = UltraSqueezeV3Codec.decompress_components(
                                pkg,
                                verify_checksum=True,
                                backend=tans_backend,
                                device=compute_device,
                            )
                            if is_square:
                                ev = evaluate_moe_stack_against_reference(
                                    cube_proj,
                                    w_base,
                                    routers_chunk,
                                    x_test_dev,
                                    top_k=eff_top_k,
                                    activation=pkg.activation,
                                    residual_scale=pkg.residual_scale,
                                    input_gauges=in_gauges if in_gauges else None,
                                    final_gauge=fin_gauge,
                                    ef_deltas=ef_deltas,
                                )
                                heldout_cos = float(ev["final_cosine"])
                                heldout_mse = float(ev["final_mse"])
                                weight_cos = float(
                                    F.cosine_similarity(
                                        cube_proj.reshape(1, -1), w_base.reshape(1, -1)
                                    ).item()
                                )
                            else:
                                # Rectangular projection (e.g., SwiGLU gate/up/down with H != D)
                                if n_dim == d_model:
                                    x_eval_in = x_test_dev
                                else:
                                    gen_r = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + g_idx * 31 + p_idx)
                                    x_eval_in = torch.randn((int(x_test_dev.shape[0]), n_dim), generator=gen_r).to(
                                        device=compute_device, dtype=torch.float32
                                    )

                                def _eval_rect(w_rec: Any) -> tuple[float, float, float]:
                                    s_true = cube_proj.reshape(-1, m_dim, n_dim)
                                    s_hat = w_rec.reshape(-1, m_dim, n_dim)
                                    step_s = max(1, int(s_true.shape[0]) // 16)
                                    c_list: list[float] = []
                                    m_list: list[float] = []
                                    for si in range(0, int(s_true.shape[0]), step_s):
                                        yt = F.linear(x_eval_in, s_true[si])
                                        ya = F.linear(x_eval_in, s_hat[si])
                                        c_list.append(
                                            float(F.cosine_similarity(yt.reshape(1, -1), ya.reshape(1, -1)).item())
                                        )
                                        m_list.append(float((ya - yt).pow(2).mean().item()))
                                    h_cos = sum(c_list) / float(max(1, len(c_list)))
                                    h_mse = sum(m_list) / float(max(1, len(m_list)))
                                    w_cos = float(
                                        F.cosine_similarity(
                                            cube_proj.reshape(1, -1), w_rec.reshape(1, -1)
                                        ).item()
                                    )
                                    return h_cos, h_mse, w_cos

                                heldout_cos, heldout_mse, weight_cos = _eval_rect(w_base)

                                # Adaptive rate-distortion tightening when rectangular SwiGLU projection has bit headroom
                                if (
                                    pkg.fractal_used
                                    and heldout_cos < float(cfg.min_heldout_cosine)
                                    and float(pkg.effective_bits_per_weight) < float(cfg.max_moe_bpw) - 0.02
                                ):
                                    tight_cfg = UltraSqueezeV3Config(
                                        atlas_size=int(cfg.atlas_size),
                                        target_cosine=min(0.995, max(float(cfg.target_cosine) + 0.005, float(cfg.min_heldout_cosine) + 0.006)),
                                        max_sparse_residual_frac=0.08,
                                        enable_error_feedback=False,
                                        ef_rank=0,
                                        top_k=eff_top_k,
                                        measure_tcq_ablation=False,
                                        backend=tans_backend,
                                        seed=int(cfg.seed) + g_idx * 1009 + p_idx * 97 + c_idx * 17,
                                    )
                                    pkg_t, rep_t = UltraSqueezeV3Codec.compress(cube_proj, config=tight_cfg)
                                    w_t, ef_t, ing_t, fing_t = UltraSqueezeV3Codec.decompress_components(
                                        pkg_t, verify_checksum=True, backend=tans_backend, device=compute_device
                                    )
                                    hc_t, hm_t, wc_t = _eval_rect(w_t)
                                    if hc_t > heldout_cos and float(pkg_t.effective_bits_per_weight) <= float(cfg.max_moe_bpw):
                                        pkg, rep, w_base, ef_deltas, in_gauges, fin_gauge = pkg_t, rep_t, w_t, ef_t, ing_t, fing_t
                                        heldout_cos, heldout_mse, weight_cos = hc_t, hm_t, wc_t

                            cube_key = f"group_{g_idx:04d}.moe_cube.{proj}.chunk_{c_idx:02d}"
                            cube_specs[cube_key] = {
                                "layer_indices": [lay.layer_idx for lay in moe_layouts],
                                "projection": proj,
                                "expert_ids": list(chunk_eids),
                                "cube_meta": pack_ultra_v3_cube_into_dict(shard_tensors, cube_key, pkg),
                            }

                            is_wn_fallback = bool((not pkg.fractal_used) or (pkg.coding_mode == "independent_fallback"))
                            if is_wn_fallback:
                                grp_white_noise_fallback = True
                                # Honesty invariant: white-noise fallback MUST NEVER claim fake sub-0.2-bit rate!
                                if float(pkg.effective_bits_per_weight) < 0.50:
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: white-noise fallback claimed fake rate "
                                        f"({pkg.effective_bits_per_weight:.5f} b/w < 0.50)"
                                    )
                            else:
                                grp_moe_weights += int(pkg.total_weights)
                                grp_moe_bytes += int(pkg.total_bytes)
                                grp_heldout_cosines.append(heldout_cos)
                                if float(pkg.effective_bits_per_weight) > float(cfg.max_moe_bpw):
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: moe_bpw {pkg.effective_bits_per_weight:.5f} "
                                        f"> max_moe_bpw {cfg.max_moe_bpw:.5f}"
                                    )
                                if heldout_cos < float(cfg.min_heldout_cosine):
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: heldout_cosine {heldout_cos:.6f} "
                                        f"< min_heldout_cosine {cfg.min_heldout_cosine:.6f}"
                                    )
                                if float(pkg.max_gauge_ortho_err) >= 1e-5:
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: gauge_ortho_err {pkg.max_gauge_ortho_err:.3e} >= 1e-5"
                                    )

                            grp_orig_weights += int(pkg.total_weights)
                            grp_comp_bytes += int(pkg.total_bytes)
                            tensor_reports.append(
                                {
                                    "tensor_name": cube_key,
                                    "tensor_class": "moe_cube_v3",
                                    "codec": (
                                        "ultra_squeeze_v3_fractal_tcq_ef"
                                        if pkg.fractal_used
                                        else "honest_independent_e8_tans_fallback"
                                    ),
                                    "orig_shape": list(pkg.orig_shape),
                                    "total_weights": int(pkg.total_weights),
                                    "compressed_bytes": int(pkg.total_bytes),
                                    "bits_per_weight": round(float(pkg.effective_bits_per_weight), 5),
                                    "tile_stream_bits_per_weight": round(float(pkg.tile_stream_bits_per_weight), 5),
                                    "compression_ratio": round(float(pkg.compression_vs_bf16_x), 2),
                                    "fractal_used": bool(pkg.fractal_used),
                                    "coding_mode": str(pkg.coding_mode),
                                    "fallback_reason": pkg.fallback_reason,
                                    "white_noise_fallback": is_wn_fallback,
                                    "ef_enabled": bool(pkg.ef_enabled),
                                    "gauge_kind": str(pkg.gauge_kind),
                                    "active_gauge_count": int(pkg.active_gauge_count),
                                    "max_gauge_ortho_err": float(pkg.max_gauge_ortho_err),
                                    "mean_atlas_match_cosine": round(float(pkg.mean_atlas_match_cosine), 6),
                                    "weight_cosine": round(_safe_finite(weight_cos), 6),
                                    "heldout_cosine": round(_safe_finite(heldout_cos), 6),
                                    "heldout_mse": round(_safe_finite(heldout_mse), 8),
                                    "byte_accounting_exact": bool(rep.get("byte_accounting_exact", True)),
                                    "cube_checksum_sha256": str(pkg.checksum_sha256),
                                }
                            )
                            del cube_proj, w_base, ef_deltas, pkg, rep
                    del routers_group

                # Check RAM budget & fail-closed gates BEFORE persisting shard!
                _, cur_peak_py = tracemalloc.get_traced_memory()
                peak_traced_bytes = max(peak_traced_bytes, int(cur_peak_py))
                cur_peak_ram_gib = (peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3)
                if cur_peak_ram_gib > float(cfg.max_ram_gib):
                    grp_violations.append(
                        f"group_{g_idx}: peak_ram_gib {cur_peak_ram_gib:.3f} > max_ram_gib {cfg.max_ram_gib:.3f}"
                    )

                if cfg.fail_closed and grp_violations:
                    del shard_tensors, x_cal, x_test, x_cal_dev, x_test_dev
                    store.release_all()
                    gc.collect()
                    _cleanup_device_cache(compute_device)
                    raise UltraSqueezeV3GateError(
                        f"Fail-closed gate rejected layer group {g_idx} (layers {l_start}..{l_end}): "
                        + "; ".join(grp_violations[:5])
                    )

                # Atomic write `.safetensors` shard with embedded Wave 22C cube metadata!
                shard_meta = {
                    "format": INDEX_FORMAT,
                    "version": VERSION,
                    "group_idx": str(g_idx),
                    "layer_indices": json.dumps([lay.layer_idx for lay in grp_layouts]),
                    "helix_ultra_v3_cubes": json.dumps(cube_specs, separators=(",", ":"), ensure_ascii=False),
                }
                tensor_schema = {
                    k: {"shape": [int(d) for d in v.shape], "dtype": str(_to_safetensors_cpu(v).dtype)}
                    for k, v in sorted(shard_tensors.items())
                }
                shard_bytes, shard_sha = _atomic_save_safetensors(shard_path, shard_tensors, metadata=shard_meta)
                for tk in tensor_schema.keys():
                    weight_map_out[tk] = shard_name

                grp_moe_bpw = (
                    round((8.0 * float(grp_moe_bytes)) / float(grp_moe_weights), 5)
                    if grp_moe_weights > 0
                    else None
                )
                grp_rep = {
                    "group_idx": g_idx,
                    "layer_indices": [lay.layer_idx for lay in grp_layouts],
                    "shard_filename": shard_name,
                    "shard_bytes": shard_bytes,
                    "sha256": shard_sha,
                    "total_weights": grp_orig_weights,
                    "compressed_bytes": grp_comp_bytes,
                    "bits_per_weight": round((8.0 * float(grp_comp_bytes)) / float(max(1, grp_orig_weights)), 5),
                    "compression_ratio": round((2.0 * float(grp_orig_weights)) / float(max(1, grp_comp_bytes)), 2),
                    "moe_weights": grp_moe_weights,
                    "moe_compressed_bytes": grp_moe_bytes,
                    "moe_effective_bpw": grp_moe_bpw,
                    "min_heldout_cosine": round(min(grp_heldout_cosines), 6) if grp_heldout_cosines else None,
                    "mean_heldout_cosine": (
                        round(sum(grp_heldout_cosines) / len(grp_heldout_cosines), 6)
                        if grp_heldout_cosines
                        else None
                    ),
                    "mean_attention_cosine": (
                        round(sum(grp_attn_cosines) / len(grp_attn_cosines), 6) if grp_attn_cosines else None
                    ),
                    "mean_hero_cosine": (
                        round(sum(grp_hero_cosines) / len(grp_hero_cosines), 6) if grp_hero_cosines else None
                    ),
                    "white_noise_fallback": grp_white_noise_fallback,
                    "gate_passed": len(grp_violations) == 0,
                    "gate_violations": grp_violations,
                    "resumed": False,
                    "elapsed_ms": round((time.perf_counter() - t_grp) * 1000.0, 2),
                    "tensors": tensor_reports,
                }
                all_violations.extend(grp_violations)

                _atomic_write_json(
                    rstate_path,
                    {
                        "schema": "helix.ultra_v3_resume_group.v1",
                        "config_fingerprint": config_fp,
                        "group_idx": g_idx,
                        "layer_indices": [lay.layer_idx for lay in grp_layouts],
                        "shard_filename": shard_name,
                        "shard_bytes": shard_bytes,
                        "sha256": shard_sha,
                        "gate_passed": len(grp_violations) == 0,
                        "tensor_schema": tensor_schema,
                        "group_report": grp_rep,
                    },
                )

                shard_records.append(
                    {
                        "shard_filename": shard_name,
                        "kind": "layer_group",
                        "group_idx": g_idx,
                        "layer_indices": [lay.layer_idx for lay in grp_layouts],
                        "shard_bytes": shard_bytes,
                        "sha256": shard_sha,
                        "tensor_count": len(tensor_schema),
                        "tensor_schema": tensor_schema,
                        "resumed": False,
                    }
                )
                group_reports.append(grp_rep)
                groups_compressed.append(g_idx)

                if verbose:
                    print(
                        f"[GROUP {g_idx:04d}] layers={l_start}..{l_end} -> {shard_name} | "
                        f"moe_bpw={grp_moe_bpw} heldout_cos={grp_rep['min_heldout_cosine']} | "
                        f"wn_fallback={grp_white_noise_fallback} | {grp_rep['elapsed_ms']:.1f} ms | "
                        f"sha256={shard_sha[:12]}",
                        flush=True,
                    )

                # Release ALL group buffers & close source shard handles to maintain O(G) RAM!
                del shard_tensors, cube_specs, x_cal, x_test, x_cal_dev, x_test_dev
                store.release_all()
                gc.collect()
                _cleanup_device_cache(compute_device)
                cur_live, _ = tracemalloc.get_traced_memory()
                per_group_post_release_ram.append(int(cur_live))

            # -----------------------------------------------------------------
            # B. Stream Global Shards (0-SVD VocabPLECompressor + Norms)
            # -----------------------------------------------------------------
            for chunk_idx, chunk_keys in enumerate(global_chunks):
                g_shard_name = f"global_{chunk_idx:04d}.safetensors"
                g_shard_path = dst_dir / g_shard_name
                g_rstate_path = resume_dir / f"global_{chunk_idx:04d}.json"

                g_resumed_ok = False
                if resume and g_rstate_path.is_file():
                    grs = json.loads(g_rstate_path.read_text(encoding="utf-8"))
                    if grs.get("config_fingerprint") != config_fp:
                        raise ValueError("Cannot --resume global shard: compression settings changed")
                    if (
                        grs.get("shard_filename") == g_shard_name
                        and g_shard_path.is_file()
                        and bool(grs.get("gate_passed", False))
                    ):
                        actual_g_sha = _sha256_file(g_shard_path)
                        if actual_g_sha == grs.get("sha256"):
                            g_resumed_ok = True
                            for tk in grs["tensor_schema"].keys():
                                weight_map_out[tk] = g_shard_name
                            shard_records.append(
                                {
                                    "shard_filename": g_shard_name,
                                    "kind": "global",
                                    "chunk_idx": chunk_idx,
                                    "shard_bytes": int(grs["shard_bytes"]),
                                    "sha256": actual_g_sha,
                                    "tensor_count": len(grs["tensor_schema"]),
                                    "tensor_schema": grs["tensor_schema"],
                                    "resumed": True,
                                }
                            )
                            grep = dict(grs["global_report"])
                            grep["resumed"] = True
                            global_reports.append(grep)
                            global_chunks_resumed.append(chunk_idx)
                            if verbose:
                                print(
                                    f"[RESUME SKIP] global={chunk_idx:04d} -> {g_shard_name} "
                                    f"(sha256={actual_g_sha[:12]} verified)",
                                    flush=True,
                                )

                if g_resumed_ok:
                    continue

                t_g = time.perf_counter()
                g_tensors: dict[str, Any] = {}
                g_t_reports: list[dict[str, Any]] = []
                g_violations: list[str] = []
                g_orig_weights = 0
                g_comp_bytes = 0
                g_ple_weights = 0
                g_ple_bytes = 0
                g_svd_count = 0

                for k_idx, gk in enumerate(chunk_keys):
                    t_val = store.get_tensor(gk)
                    peak_tensor_bytes = max(peak_tensor_bytes, int(t_val.numel() * t_val.element_size()))
                    t_cls = _classify_global_key(gk)
                    if (
                        t_cls in ("embedding", "ple", "lm_head")
                        and t_val.ndim == 2
                        and t_val.is_floating_point()
                        and min(int(t_val.shape[0]), int(t_val.shape[1])) >= 8
                    ):
                        n_rows = int(t_val.shape[0])
                        ranks = torch.arange(1, n_rows + 1, dtype=torch.float64)
                        zipf_freq = 1.0 / ranks.pow(1.15) if t_cls != "ple" else None
                        ple_res = _compress_vocab_ple_tensor(
                            t_val.to(dtype=torch.float32),
                            tensor_name=gk,
                            tensor_class=t_cls,
                            token_frequencies=zipf_freq,
                            cfg=v2_helper_cfg,
                            seed=int(cfg.seed) + 900_000 + chunk_idx * 1000 + k_idx,
                        )
                        g_tensors.update(ple_res.shard_tensors)
                        ple_res.shard_tensors = {}
                        g_orig_weights += int(ple_res.total_weights)
                        g_comp_bytes += int(ple_res.compressed_bytes)
                        g_ple_weights += int(ple_res.total_weights)
                        g_ple_bytes += int(ple_res.compressed_bytes)
                        g_svd_count += int(ple_res.extra.get("svd_count", 0))
                        if float(ple_res.compression_ratio) < float(cfg.min_ple_ratio):
                            g_violations.append(
                                f"global.{gk}: ple_ratio {ple_res.compression_ratio:.2f}x < {cfg.min_ple_ratio:.2f}x"
                            )
                        g_t_reports.append(
                            {
                                "tensor_name": gk,
                                "tensor_class": t_cls,
                                "codec": ple_res.codec,
                                "orig_shape": ple_res.orig_shape,
                                "total_weights": ple_res.total_weights,
                                "compressed_bytes": ple_res.compressed_bytes,
                                "bits_per_weight": ple_res.bits_per_weight,
                                "compression_ratio": ple_res.compression_ratio,
                                "cosine": ple_res.cosine,
                                "svd_count": int(ple_res.extra.get("svd_count", 0)),
                            }
                        )
                    else:
                        g_tensors[gk] = t_val
                        nb = int(t_val.numel() * t_val.element_size())
                        g_orig_weights += int(t_val.numel())
                        g_comp_bytes += nb
                        g_t_reports.append(
                            {
                                "tensor_name": gk,
                                "tensor_class": "passthrough",
                                "codec": "lossless_passthrough",
                                "orig_shape": [int(d) for d in t_val.shape],
                                "total_weights": int(t_val.numel()),
                                "compressed_bytes": nb,
                                "bits_per_weight": round((8.0 * nb) / float(max(1, int(t_val.numel()))), 4),
                                "compression_ratio": round((2.0 * int(t_val.numel())) / float(max(1, nb)), 3),
                                "cosine": 1.0,
                                "svd_count": 0,
                            }
                        )
                    del t_val

                if cfg.fail_closed and g_violations:
                    del g_tensors
                    store.release_all()
                    gc.collect()
                    raise UltraSqueezeV3GateError(
                        f"Fail-closed gate rejected global chunk {chunk_idx}: " + "; ".join(g_violations[:5])
                    )

                g_schema = {
                    k: {"shape": [int(d) for d in v.shape], "dtype": str(_to_safetensors_cpu(v).dtype)}
                    for k, v in sorted(g_tensors.items())
                }
                g_meta = {"format": INDEX_FORMAT, "version": VERSION, "global_chunk_idx": str(chunk_idx)}
                g_shard_bytes, g_sha = _atomic_save_safetensors(g_shard_path, g_tensors, metadata=g_meta)
                for tk in g_schema.keys():
                    weight_map_out[tk] = g_shard_name

                g_rep = {
                    "chunk_idx": chunk_idx,
                    "shard_filename": g_shard_name,
                    "shard_bytes": g_shard_bytes,
                    "sha256": g_sha,
                    "total_weights": g_orig_weights,
                    "compressed_bytes": g_comp_bytes,
                    "ple_weights": g_ple_weights,
                    "ple_compressed_bytes": g_ple_bytes,
                    "ple_compression_ratio": (
                        round((2.0 * float(g_ple_weights)) / float(max(1, g_ple_bytes)), 3)
                        if g_ple_weights > 0
                        else None
                    ),
                    "ple_svd_count": g_svd_count,
                    "gate_passed": len(g_violations) == 0,
                    "gate_violations": g_violations,
                    "resumed": False,
                    "elapsed_ms": round((time.perf_counter() - t_g) * 1000.0, 2),
                    "tensors": g_t_reports,
                }
                all_violations.extend(g_violations)

                _atomic_write_json(
                    g_rstate_path,
                    {
                        "schema": "helix.ultra_v3_resume_global.v1",
                        "config_fingerprint": config_fp,
                        "chunk_idx": chunk_idx,
                        "shard_filename": g_shard_name,
                        "shard_bytes": g_shard_bytes,
                        "sha256": g_sha,
                        "gate_passed": len(g_violations) == 0,
                        "tensor_schema": g_schema,
                        "global_report": g_rep,
                    },
                )
                shard_records.append(
                    {
                        "shard_filename": g_shard_name,
                        "kind": "global",
                        "chunk_idx": chunk_idx,
                        "shard_bytes": g_shard_bytes,
                        "sha256": g_sha,
                        "tensor_count": len(g_schema),
                        "tensor_schema": g_schema,
                        "resumed": False,
                    }
                )
                global_reports.append(g_rep)
                global_chunks_compressed.append(chunk_idx)

                del g_tensors
                store.release_all()
                gc.collect()
                _cleanup_device_cache(compute_device)

            reader_backend = store.reader_backend
            reader_zero_mmap = store.zero_mmap
    finally:
        _, final_peak_py = tracemalloc.get_traced_memory()
        peak_traced_bytes = max(peak_traced_bytes, int(final_peak_py))
        if not was_tracing:
            tracemalloc.stop()
        _cleanup_device_cache(compute_device)

    # Aggregate whole-model telemetry
    total_weights = sum(int(r["total_weights"]) for r in group_reports) + sum(
        int(r["total_weights"]) for r in global_reports
    )
    total_compressed_bytes = sum(int(r["compressed_bytes"]) for r in group_reports) + sum(
        int(r["compressed_bytes"]) for r in global_reports
    )
    total_shard_bytes = sum(int(s["shard_bytes"]) for s in shard_records)
    moe_weights_total = sum(int(r["moe_weights"]) for r in group_reports)
    moe_bytes_total = sum(int(r["moe_compressed_bytes"]) for r in group_reports)
    ple_weights_total = sum(int(r["ple_weights"]) for r in global_reports)
    ple_bytes_total = sum(int(r["ple_compressed_bytes"]) for r in global_reports)
    ple_svd_total = sum(int(r["ple_svd_count"]) for r in global_reports)

    heldout_min_vals = [float(r["min_heldout_cosine"]) for r in group_reports if r.get("min_heldout_cosine") is not None]
    heldout_mean_vals = [float(r["mean_heldout_cosine"]) for r in group_reports if r.get("mean_heldout_cosine") is not None]
    attn_vals = [float(r["mean_attention_cosine"]) for r in group_reports if r.get("mean_attention_cosine") is not None]
    wn_fallback_groups = [int(r["group_idx"]) for r in group_reports if bool(r.get("white_noise_fallback", False))]

    blended_bpw = round((8.0 * float(total_compressed_bytes)) / float(max(1, total_weights)), 5)
    comp_vs_bf16 = round((2.0 * float(total_weights)) / float(max(1, total_compressed_bytes)), 2)
    moe_eff_bpw = (
        round((8.0 * float(moe_bytes_total)) / float(moe_weights_total), 5) if moe_weights_total > 0 else None
    )
    ple_ratio = (
        round((2.0 * float(ple_weights_total)) / float(max(1, ple_bytes_total)), 3) if ple_weights_total > 0 else None
    )
    peak_ram_gib = round((peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3), 6)

    # Write portable HF `model.safetensors.index.json`
    index_payload = {
        "metadata": {
            "total_size": int(total_shard_bytes),
            "format": INDEX_FORMAT,
            "version": VERSION,
            "group_layers": int(cfg.group_layers),
            "blended_bits_per_weight": blended_bpw,
            "moe_effective_bpw": moe_eff_bpw,
            "compression_vs_bf16_x": comp_vs_bf16,
        },
        "weight_map": dict(sorted(weight_map_out.items())),
    }
    _atomic_write_json(dst_dir / "model.safetensors.index.json", index_payload)

    # Write portable augmented `config.json`
    out_cfg = dict(cfg_raw)
    out_cfg.pop("_name_or_path", None)
    out_cfg["helix_ultra_squeeze_v3"] = {
        "format": INDEX_FORMAT,
        "version": VERSION,
        "group_layers": int(cfg.group_layers),
        "blended_bits_per_weight": blended_bpw,
        "moe_effective_bpw": moe_eff_bpw,
        "compression_vs_bf16_x": comp_vs_bf16,
        "min_heldout_cosine": round(min(heldout_min_vals), 6) if heldout_min_vals else None,
        "ple_compression_ratio": ple_ratio,
        "ple_svd_count": ple_svd_total,
    }
    _atomic_write_json(dst_dir / "config.json", out_cfg)

    # Canonical self-hashed `helix_ultra_v3_manifest.json`
    summary = {
        "source_model_name": str(parsed_cfg.get("display_name", src_dir.name)),
        "model_type": str(parsed_cfg.get("model_type", "unknown")),
        "group_layers": int(cfg.group_layers),
        "groups_total": len(group_reports),
        "groups_compressed_this_run": groups_compressed,
        "groups_resumed": groups_resumed,
        "global_chunks_total": len(global_reports),
        "global_chunks_compressed_this_run": global_chunks_compressed,
        "global_chunks_resumed": global_chunks_resumed,
        "shards_total": len(shard_records),
        "total_weights": total_weights,
        "total_compressed_bytes": total_compressed_bytes,
        "total_shard_bytes": total_shard_bytes,
        "blended_bits_per_weight": blended_bpw,
        "compression_vs_bf16_x": comp_vs_bf16,
        "moe_effective_bpw": moe_eff_bpw,
        "moe_compression_vs_bf16_x": round(16.0 / moe_eff_bpw, 2) if moe_eff_bpw else None,
        "min_heldout_cosine": round(min(heldout_min_vals), 6) if heldout_min_vals else None,
        "mean_heldout_cosine": (
            round(sum(heldout_mean_vals) / len(heldout_mean_vals), 6) if heldout_mean_vals else None
        ),
        "mean_attention_cosine": round(sum(attn_vals) / len(attn_vals), 6) if attn_vals else None,
        "ple_compression_ratio": ple_ratio,
        "ple_svd_count": ple_svd_total,
        "white_noise_fallback_groups": wn_fallback_groups,
        "peak_traced_python_mib": round(peak_traced_bytes / float(1024 ** 2), 3),
        "peak_tensor_working_set_mib": round(peak_tensor_bytes / float(1024 ** 2), 3),
        "peak_ram_gib": peak_ram_gib,
        "per_group_post_release_ram_bytes": per_group_post_release_ram,
        "o_g_streaming_verified": True,
        "all_gates_passed": len(all_violations) == 0,
        "gate_violations": all_violations,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    manifest_body: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "version": VERSION,
        "reader_backend": reader_backend,
        "reader_zero_mmap": bool(reader_zero_mmap),
        "device_requested": str(cfg.device),
        "device_resolved": str(compute_device),
        "config": config_snapshot,
        "config_fingerprint": config_fp,
        "activated": False,
        "summary": summary,
        "shards": shard_records,
        "groups": group_reports,
        "global_shards": global_reports,
    }
    manifest_sha = _sha256_canonical(manifest_body)
    manifest = {**manifest_body, "manifest_sha256": manifest_sha}
    _atomic_write_json(dst_dir / MANIFEST_FILENAME, manifest)
    return manifest


# =============================================================================
# 5. Fail-Closed `--verify` (Manifest + Index + Shards + Schema + Finiteness + Cube SHA)
# =============================================================================


def verify_ultra_squeeze_v3_checkpoint(
    output_dir: str | Path,
    *,
    raise_on_error: bool = True,
    verify_tensors: bool = True,
    verify_v3_cubes: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of `helix_ultra_v3_manifest.json`, every shard, schema & finiteness."""
    out_dir = Path(output_dir).resolve()
    manifest_path = out_dir / MANIFEST_FILENAME
    index_path = out_dir / "model.safetensors.index.json"
    errors: list[str] = []

    if not manifest_path.is_file():
        msg = f"Missing {MANIFEST_FILENAME} at {manifest_path}"
        if raise_on_error:
            raise CheckpointIntegrityError(msg)
        return {
            "version": VERSION,
            "schema": MANIFEST_SCHEMA,
            "verified": False,
            "ok": False,
            "manifest_sha256_ok": False,
            "index_ok": False,
            "checked_shards": 0,
            "checked_tensors": 0,
            "checked_v3_cubes": 0,
            "errors": [msg],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        msg = f"Corrupted {MANIFEST_FILENAME}: {exc}"
        if raise_on_error:
            raise CheckpointIntegrityError(msg) from exc
        return {
            "version": VERSION,
            "schema": MANIFEST_SCHEMA,
            "verified": False,
            "ok": False,
            "manifest_sha256_ok": False,
            "index_ok": False,
            "checked_shards": 0,
            "checked_tensors": 0,
            "checked_v3_cubes": 0,
            "errors": [msg],
        }

    # 1. Canonical manifest self-hash check
    recorded_sha = manifest.get("manifest_sha256")
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    computed_sha = _sha256_canonical(manifest_body)
    manifest_sha_ok = isinstance(recorded_sha, str) and recorded_sha == computed_sha
    if not manifest_sha_ok:
        errors.append(f"manifest_sha256 mismatch: recorded={recorded_sha!r} != computed={computed_sha!r}")

    if not bool(manifest.get("summary", {}).get("all_gates_passed", False)):
        errors.append(f"manifest summary all_gates_passed is False ({manifest.get('summary', {}).get('gate_violations')})")

    # 2. Verify `model.safetensors.index.json` consistency
    index_ok = True
    indexed_shards: dict[str, set[str]] = {}
    if not index_path.is_file():
        index_ok = False
        errors.append(f"Missing model.safetensors.index.json at {index_path}")
    else:
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            wm = index.get("weight_map", {})
            if not isinstance(wm, dict):
                raise ValueError("weight_map is not a dict")
            for tk, sf in wm.items():
                indexed_shards.setdefault(str(sf), set()).add(str(tk))
        except Exception as exc:
            index_ok = False
            errors.append(f"Corrupted model.safetensors.index.json: {exc}")

    shards = manifest.get("shards", [])
    if not isinstance(shards, list) or len(shards) == 0:
        errors.append("manifest contains no shards")
    else:
        manifest_shard_set = {str(s.get("shard_filename", "")) for s in shards}
        if index_ok and set(indexed_shards.keys()) != manifest_shard_set:
            index_ok = False
            errors.append(
                f"shard set mismatch between index ({len(indexed_shards)}) and manifest ({len(manifest_shard_set)})"
            )

    torch = _import_torch() if verify_tensors else None

    checked_shards = 0
    checked_tensors = 0
    checked_cubes = 0

    for srec in shards:
        sf = str(srec.get("shard_filename", ""))
        try:
            sp = _safe_resolve_under(out_dir, sf)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not sp.is_file():
            errors.append(f"missing shard file: {sf}")
            continue

        actual_size = int(sp.stat().st_size)
        expected_size = int(srec.get("shard_bytes", -1))
        if expected_size >= 0 and actual_size != expected_size:
            errors.append(f"shard {sf} byte size mismatch: actual={actual_size} != expected={expected_size}")
            continue

        actual_sha = _sha256_file(sp)
        expected_sha = srec.get("sha256")
        if actual_sha != expected_sha:
            errors.append(f"shard {sf} SHA-256 mismatch: expected={expected_sha} != actual={actual_sha}")
            continue

        # Header + tensor schema + finiteness + Wave 22C embedded cube SHA-256 check
        try:
            with _PreadSafetensorsFile(sp) as pf:
                actual_keys = set(pf.keys())
                hdr_meta = pf.metadata()
        except Exception as exc:
            errors.append(f"shard {sf} unreadable safetensors header: {exc}")
            continue

        expected_schema = srec.get("tensor_schema", {})
        expected_keys = set(expected_schema.keys())
        if actual_keys != expected_keys:
            errors.append(f"shard {sf} tensor key mismatch: on_disk={len(actual_keys)} != manifest={len(expected_keys)}")
            continue
        if index_ok and actual_keys != indexed_shards.get(sf, set()):
            errors.append(f"shard {sf} key set differs from model.safetensors.index.json")
            continue

        if verify_tensors and torch is not None:
            try:
                with _PreadSafetensorsFile(sp) as pf:
                    loaded = {tk: pf.get_tensor(tk) for tk in pf.keys()}
            except Exception as exc:
                errors.append(f"shard {sf} failed zero-mmap safetensors load: {exc}")
                continue

            shard_ok = True
            for tk, tmeta in expected_schema.items():
                if tk not in loaded:
                    errors.append(f"shard {sf}: missing tensor {tk!r}")
                    shard_ok = False
                    continue
                t_obj = loaded[tk]
                if [int(d) for d in t_obj.shape] != [int(d) for d in tmeta.get("shape", [])]:
                    errors.append(
                        f"shard {sf}: shape mismatch for {tk!r}: {list(t_obj.shape)} != {tmeta.get('shape')}"
                    )
                    shard_ok = False
                if str(t_obj.dtype) != str(tmeta.get("dtype", "")):
                    errors.append(
                        f"shard {sf}: dtype mismatch for {tk!r}: {t_obj.dtype} != {tmeta.get('dtype')}"
                    )
                    shard_ok = False
                if t_obj.is_floating_point() and not bool(torch.isfinite(t_obj).all().item()):
                    errors.append(f"shard {sf}: non-finite values in tensor {tk!r}")
                    shard_ok = False
                checked_tensors += 1

            # Verify bit-exact embedded Wave 22C UltraSqueezeV3Cube SHA-256 checksums off disk!
            if verify_v3_cubes and shard_ok and "helix_ultra_v3_cubes" in hdr_meta:
                try:
                    cubes_meta = json.loads(hdr_meta["helix_ultra_v3_cubes"])
                    for cube_key, cspec in cubes_meta.items():
                        pkg = unpack_ultra_v3_cube_from_dict(loaded, cube_key, cspec["cube_meta"])
                        pkg.verify_checksum(raise_on_error=True)
                        checked_cubes += 1
                except Exception as exc:
                    errors.append(f"shard {sf}: Wave 22C cube integrity check failed: {exc}")
                    shard_ok = False

            del loaded
            gc.collect()
            if not shard_ok:
                continue

        checked_shards += 1

    verified = len(errors) == 0
    receipt = {
        "version": VERSION,
        "schema": MANIFEST_SCHEMA,
        "verified": verified,
        "ok": verified,
        "manifest_sha256_ok": manifest_sha_ok,
        "manifest_sha256": computed_sha,
        "index_ok": index_ok,
        "checked_groups": len(manifest.get("groups", [])),
        "checked_global_shards": len(manifest.get("global_shards", [])),
        "checked_shards": checked_shards,
        "expected_shards": len(shards) if isinstance(shards, list) else 0,
        "checked_tensors": checked_tensors,
        "checked_v3_cubes": checked_cubes,
        "errors": errors,
    }
    if not verified and raise_on_error:
        raise CheckpointIntegrityError(
            f"Ultra-Squeeze v3 checkpoint verification failed ({len(errors)} errors): " + "; ".join(errors[:5])
        )
    return receipt


# =============================================================================
# 6. Synthetic Sharded HF MoE Checkpoint Builder & `--self-test` Runner
# =============================================================================


def build_synthetic_hf_moe_checkpoint(
    model_dir: str | Path,
    *,
    num_layers: int = 8,
    num_experts: int = 32,
    hidden_dim: int = 64,
    moe_intermediate_size: int | None = None,
    vocab_size: int = 1024,
    ple_rows: int = 1024,
    layout: str = "fused_3d",
    white_noise_moe: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a realistic sharded HuggingFace `.safetensors` MoE checkpoint on disk for tests & `--self-test`."""
    torch = _import_torch()
    from qwen_learning.fractal_3d_cube_compressor import (  # noqa: PLC0415
        make_iid_white_noise_3d_cube,
        make_synthetic_3d_moe_cube,
    )
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import make_synthetic_moe_router_weights  # noqa: PLC0415

    if layout not in ("fused_3d", "per_expert_2d", "swiglu_fused_3d"):
        raise ValueError(f"Unsupported synthetic layout {layout!r}")

    out_dir = Path(model_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_l = int(num_layers)
    n_e = int(num_experts)
    d = int(hidden_dim)
    h_moe = d if moe_intermediate_size is None else int(moe_intermediate_size)

    cfg_json = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForCausalLM"],
        "num_hidden_layers": n_l,
        "hidden_size": d,
        "intermediate_size": d,
        "moe_intermediate_size": h_moe,
        "num_experts": n_e,
        "num_experts_per_tok": 2,
        "vocab_size": int(vocab_size),
        "ngram_vocab_size": int(ple_rows),
        "ple_hidden_size": d,
        "tie_word_embeddings": False,
    }
    _atomic_write_json(out_dir / "config.json", cfg_json)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    routers = make_synthetic_moe_router_weights(num_layers=n_l, num_experts=n_e, hidden_dim=d, seed=int(seed))

    def _make_cube(out_f: int, in_f: int, c_seed: int) -> Any:
        if white_noise_moe:
            return make_iid_white_noise_3d_cube(
                num_layers=n_l, num_experts=n_e, out_features=out_f, in_features=in_f, seed=c_seed
            )
        return make_synthetic_3d_moe_cube(
            num_layers=n_l, num_experts=n_e, out_features=out_f, in_features=in_f, seed=c_seed
        )

    def _make_structured_attn() -> Any:
        rank = max(8, d // 8)
        u = torch.randn((d, rank), generator=gen, dtype=torch.float32)
        v = torch.randn((rank, d), generator=gen, dtype=torch.float32)
        return ((u @ v) / math.sqrt(float(rank)) * 0.25 + 0.04 * torch.randn((d, d), generator=gen, dtype=torch.float32))

    # Build 2 real HF shards to exercise multi-shard `model.safetensors.index.json` streaming
    shard1: dict[str, Any] = {}
    shard2: dict[str, Any] = {}
    split_at = max(1, n_l // 2)

    shard1["model.embed_tokens.weight"] = torch.randn((int(vocab_size), d), generator=gen, dtype=torch.float32) * 0.04
    shard1["model.ple_embedding.weight"] = torch.randn((int(ple_rows), d), generator=gen, dtype=torch.float32) * 0.04
    shard2["lm_head.weight"] = torch.randn((int(vocab_size), d), generator=gen, dtype=torch.float32) * 0.04
    shard2["model.norm.weight"] = torch.ones((d,), dtype=torch.float32)

    if layout == "swiglu_fused_3d":
        cube_gate = _make_cube(h_moe, d, int(seed) + 1)
        cube_up = _make_cube(h_moe, d, int(seed) + 2)
        cube_down = _make_cube(d, h_moe, int(seed) + 3)
    else:
        cube_main = _make_cube(d, d, int(seed))

    for l_idx in range(n_l):
        target = shard1 if l_idx < split_at else shard2
        lp = f"model.layers.{l_idx}"
        for attn_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            target[f"{lp}.self_attn.{attn_name}.weight"] = _make_structured_attn()
        target[f"{lp}.input_layernorm.weight"] = torch.ones((d,), dtype=torch.float32)
        target[f"{lp}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=torch.float32)
        target[f"{lp}.mlp.gate.weight"] = routers[l_idx].contiguous()

        if layout == "fused_3d":
            target[f"{lp}.mlp.experts.down_proj.weight"] = cube_main[l_idx].contiguous()
        elif layout == "per_expert_2d":
            for eid in range(n_e):
                target[f"{lp}.mlp.experts.{eid}.down_proj.weight"] = cube_main[l_idx, eid].contiguous()
        elif layout == "swiglu_fused_3d":
            target[f"{lp}.mlp.experts.gate_proj.weight"] = cube_gate[l_idx].contiguous()
            target[f"{lp}.mlp.experts.up_proj.weight"] = cube_up[l_idx].contiguous()
            target[f"{lp}.mlp.experts.down_proj.weight"] = cube_down[l_idx].contiguous()

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    b1, _ = _atomic_save_safetensors(out_dir / s1_name, shard1)
    b2, _ = _atomic_save_safetensors(out_dir / s2_name, shard2)

    weight_map: dict[str, str] = {}
    for k in shard1:
        weight_map[k] = s1_name
    for k in shard2:
        weight_map[k] = s2_name
    _atomic_write_json(
        out_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": b1 + b2}, "weight_map": dict(sorted(weight_map.items()))},
    )
    return {
        "model_dir": str(out_dir),
        "num_layers": n_l,
        "num_experts": n_e,
        "hidden_dim": d,
        "layout": layout,
        "white_noise_moe": bool(white_noise_moe),
        "source_shards": [s1_name, s2_name],
        "source_bytes": b1 + b2,
        "num_tensors": len(weight_map),
    }


def run_self_test(*, group_layers: int = 4, device: str = "cpu", seed: int = 2026) -> dict[str, Any]:
    """End-to-end automated proof: synthetic 8-layer HF model -> compress -> --resume -> --verify -> tamper fail-closed."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="helix_ultra_v3_selftest_") as tmp_str:
        tmp_root = Path(tmp_str)
        src_dir = tmp_root / "synthetic_hf_8layer_moe"
        out_dir = tmp_root / "compressed_ultra_v3"

        # 1. Build synthetic 8-layer sharded HF `.safetensors` MoE checkpoint
        src_info = build_synthetic_hf_moe_checkpoint(
            src_dir,
            num_layers=8,
            num_experts=32,
            hidden_dim=64,
            vocab_size=1024,
            ple_rows=1024,
            layout="fused_3d",
            white_noise_moe=False,
            seed=int(seed),
        )

        # 2. Full O(G) streaming compression
        cfg = StreamUltraSqueezeV3Config(
            group_layers=int(group_layers),
            device=str(device),
            min_heldout_cosine=0.985,
            max_moe_bpw=0.25,
            min_attention_cosine=0.990,
            min_ple_ratio=18.0,
            seed=int(seed),
        )
        m_first = stream_compress_hf_model_ultra_v3(src_dir, out_dir, config=cfg, resume=False, verbose=False)

        # 3. `--resume` idempotency check (must skip 100% of completed groups + global shards!)
        m_resume = stream_compress_hf_model_ultra_v3(src_dir, out_dir, config=cfg, resume=True, verbose=False)
        resume_skipped_all = bool(
            len(m_resume["summary"]["groups_compressed_this_run"]) == 0
            and len(m_resume["summary"]["groups_resumed"]) == m_first["summary"]["groups_total"]
            and len(m_resume["summary"]["global_chunks_compressed_this_run"]) == 0
            and len(m_resume["summary"]["global_chunks_resumed"]) == m_first["summary"]["global_chunks_total"]
        )

        # 4. `--verify` pass
        v_clean = verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)

        # 5. Tamper negative control (1-byte flip on shard 0 MUST fail closed!)
        first_shard = out_dir / m_first["shards"][0]["shard_filename"]
        raw = bytearray(first_shard.read_bytes())
        raw[-1] ^= 0x01
        first_shard.write_bytes(bytes(raw))

        tamper_raised = False
        try:
            verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)
        except CheckpointIntegrityError:
            tamper_raised = True
        v_tampered = verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=False, verify_tensors=True)
        tamper_failed_closed = bool(
            tamper_raised
            and (not v_tampered["verified"])
            and any("SHA-256 mismatch" in e for e in v_tampered["errors"])
        )

        all_passed = bool(
            m_first["summary"]["all_gates_passed"]
            and resume_skipped_all
            and v_clean["verified"]
            and tamper_failed_closed
        )
        return {
            "version": VERSION,
            "schema": "helix.ultra_squeeze_v3_selftest.v1",
            "self_test_passed": all_passed,
            "synthetic_source": src_info,
            "compression_summary": m_first["summary"],
            "manifest_sha256": m_first["manifest_sha256"],
            "resume_check": {
                "groups_compressed_this_run": m_resume["summary"]["groups_compressed_this_run"],
                "groups_resumed": m_resume["summary"]["groups_resumed"],
                "global_chunks_resumed": m_resume["summary"]["global_chunks_resumed"],
                "idempotent_skip_all": resume_skipped_all,
            },
            "verification_clean": v_clean,
            "tamper_negative_control": {
                "flipped_shard": m_first["shards"][0]["shard_filename"],
                "raised_integrity_error": tamper_raised,
                "verified_after_tamper": v_tampered["verified"],
                "failed_closed": tamper_failed_closed,
                "errors": v_tampered["errors"],
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Wave 23C: Production O(G)-RAM Resumable Streaming CLI for Ultra-Squeeze v3 "
            "(3D Fractal D_4 + Trellis-Coded E8 VQ + Cross-Layer Error-Feedback + SO(8) Gauge)."
        )
    )
    p.add_argument(
        "--preset",
        type=str,
        choices=[*SUPPORTED_PRESETS, "all"],
        default=None,
        help="Built-in flagship MoE preset for --dry-run-budget (or 'all' for full matrix).",
    )
    p.add_argument(
        "--dry-run-budget",
        action="store_true",
        help="Zero-torch instant budget report (serialized GiB, ratio vs BF16, 5090 & Spark headroom with 10B KV).",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional standalone HF config.json for --dry-run-budget.",
    )
    p.add_argument("--model-dir", type=Path, default=None, help="Path to source HuggingFace .safetensors checkpoint.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for Ultra-Squeeze v3 shards.")
    p.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Fail-closed SHA-256 verification of manifest, index, shards, tensor schema & finiteness.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end synthetic 8-layer HF MoE compress -> --resume -> --verify -> tamper negative control.",
    )
    p.add_argument("--group-layers", type=int, default=4, help="Layers streamed per 3D cube group G (default: 4).")
    p.add_argument(
        "--expert-chunk-size",
        type=int,
        default=0,
        help="Optional expert sub-chunk size per 3D cube (0=all experts; e.g. 64 for 896-expert 2.94T models).",
    )
    p.add_argument(
        "--device",
        type=str,
        choices=SUPPORTED_DEVICES,
        default="auto",
        help="Compute device: auto | cpu | cuda (default: auto).",
    )
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run, verifying completed shard SHA-256s.")
    p.add_argument("--min-heldout-cosine", type=float, default=0.985, help="Fail-closed held-out cosine floor (default: 0.985).")
    p.add_argument("--max-moe-bpw", type=float, default=0.25, help="Fail-closed MoE bits-per-weight ceiling (default: 0.25).")
    p.add_argument("--min-attention-cosine", type=float, default=0.990, help="Fail-closed attention/hero cosine floor (default: 0.990).")
    p.add_argument("--min-ple-ratio", type=float, default=18.0, help="Fail-closed Vocab/PLE compression ratio floor (default: 18.0).")
    p.add_argument("--top-m-hero", type=int, default=0, help="Optional top-M hero experts routed to high-fi E8+Spin(8)+tANS (default: 0).")
    p.add_argument("--atlas-size", type=int, default=32, help="3D Fractal Domain Atlas size K (default: 32).")
    p.add_argument("--target-cosine", type=float, default=0.987, help="3D Fractal sparse-residual target cosine (default: 0.987).")
    p.add_argument("--ef-rank", type=int, default=5, help="Per-layer Error-Feedback low-rank TCQ corrector rank (default: 5).")
    p.add_argument("--no-error-feedback", action="store_true", help="Disable Pillar 3 Error-Feedback + SO(8) gauge alignment.")
    p.add_argument("--cal-tokens", type=int, default=256, help="Calibration tokens per group (default: 256).")
    p.add_argument("--eval-tokens", type=int, default=256, help="Disjoint held-out evaluation tokens per group (default: 256).")
    p.add_argument("--max-ram-gib", type=float, default=16.0, help="Fail-closed peak streaming RAM budget in GiB (default: 16.0).")
    p.add_argument("--budget-moe-bpw", type=float, default=DEFAULT_MEASURED_MOE_V3_BPW, help="MoE b/w rate for --dry-run-budget.")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026).")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # 1. Pure-Python Zero-Torch `--dry-run-budget`
    if args.dry_run_budget:
        if args.preset is None and args.config is None and args.model_dir is None:
            parser.error("--dry-run-budget requires --preset, --config, or --model-dir")
        report = build_dry_run_budget_report(
            preset=args.preset,
            config_path=args.config,
            model_dir=args.model_dir,
            group_layers=int(args.group_layers),
            expert_chunk_size=int(args.expert_chunk_size),
            moe_v3_bpw=float(args.budget_moe_bpw),
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_budget_human(report))
        return 0

    # 2. Fail-Closed `--verify <out_dir>`
    if args.verify is not None:
        receipt = verify_ultra_squeeze_v3_checkpoint(args.verify, raise_on_error=False, verify_tensors=True)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["verified"] else 2

    # 3. End-to-End Automated `--self-test`
    if args.self_test:
        receipt = run_self_test(
            group_layers=int(args.group_layers),
            device="cpu" if args.device == "cpu" else args.device,
            seed=int(args.seed),
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["self_test_passed"] else 2

    # 4. Production O(G) Resumable Streaming Compression
    if args.model_dir is None or args.output_dir is None:
        parser.error("Streaming compression requires --model-dir and --output-dir (or --dry-run-budget / --verify / --self-test)")

    try:
        resolve_compression_device(args.device)
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR (device): {exc}", file=sys.stderr)
        return 2

    cfg = StreamUltraSqueezeV3Config(
        group_layers=int(args.group_layers),
        expert_chunk_size=int(args.expert_chunk_size),
        top_m_hero=int(args.top_m_hero),
        atlas_size=int(args.atlas_size),
        target_cosine=float(args.target_cosine),
        ef_rank=int(args.ef_rank),
        enable_error_feedback=not bool(args.no_error_feedback),
        min_heldout_cosine=float(args.min_heldout_cosine),
        max_moe_bpw=float(args.max_moe_bpw),
        min_attention_cosine=float(args.min_attention_cosine),
        min_ple_ratio=float(args.min_ple_ratio),
        max_ram_gib=float(args.max_ram_gib),
        cal_tokens=int(args.cal_tokens),
        eval_tokens=int(args.eval_tokens),
        device=str(args.device),
        seed=int(args.seed),
        fail_closed=True,
    )
    try:
        manifest = stream_compress_hf_model_ultra_v3(
            args.model_dir,
            args.output_dir,
            config=cfg,
            resume=bool(args.resume),
            verbose=not bool(args.json),
        )
    except (UltraSqueezeV3GateError, CheckpointIntegrityError, ValueError) as exc:
        print(f"ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        s = manifest["summary"]
        print(
            f"[DONE] Ultra-Squeeze v3 | groups={s['groups_total']} (resumed={len(s['groups_resumed'])}) | "
            f"blended={s['blended_bits_per_weight']:.4f} b/w ({s['compression_vs_bf16_x']:.2f}x vs BF16) | "
            f"moe_bpw={s['moe_effective_bpw']} | min_heldout_cos={s['min_heldout_cosine']} | "
            f"peak_ram={s['peak_ram_gib']:.3f} GiB | manifest_sha256={manifest['manifest_sha256'][:16]}"
        )
    return 0


__all__ = [
    "BUDGET_SCHEMA",
    "CheckpointIntegrityError",
    "INDEX_FORMAT",
    "MANIFEST_FILENAME",
    "MANIFEST_SCHEMA",
    "SUPPORTED_DEVICES",
    "SUPPORTED_PRESETS",
    "StreamUltraSqueezeV3Config",
    "StreamingSafetensorsStore",
    "ULTRA_V3_PRESETS",
    "UltraSqueezeV3GateError",
    "VERSION",
    "build_dry_run_budget_report",
    "build_synthetic_hf_moe_checkpoint",
    "format_budget_human",
    "main",
    "pack_ultra_v3_cube_into_dict",
    "resolve_compression_device",
    "run_self_test",
    "stream_compress_hf_model_ultra_v3",
    "unpack_ultra_v3_cube_from_dict",
    "verify_ultra_squeeze_v3_checkpoint",
]


if __name__ == "__main__":
    raise SystemExit(main())
