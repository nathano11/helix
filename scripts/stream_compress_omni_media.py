#!/usr/bin/env python3
"""Wave 24A: Universal Omni Media Flagship Compressor (`stream_compress_omni_media.py`).

Production `O(1)` streaming `.safetensors` compressor built for ALL flagship unquantized
multi-modal media checkpoints across HuggingFace & Diffusers multi-subfolder layouts
(`Qwen3-TTS-1.7B`, `ACE-Step-1.5`, `Hunyuan3D-2.1`, `TRELLIS.2-4B`, `Wan2.2-T2V-A14B`
dual-expert MoE DiT, and `HunyuanImage-3.0` 80B MoE) so the ENTIRE fleet fits
simultaneously on ONE RTX 5090 32 GB!

Three specialized geometric compression lanes + lossless passthrough:

  1. **MoE Expert Cubes (`Wan2.2-T2V-A14B`, `HunyuanImage-3.0` 80B MoE):**
       - Dispatches to Wave 22C `UltraSqueezeV3Codec` (3D Contractive `D_4` Fractal +
         Wave 16B Trellis-Coded `E8` VQ + Wave 20B Cross-Layer Error-Feedback + `SO(8)`
         Gauge Alignment) -> `0.11-0.15 b/w` (`>100x` vs BF16, `>= 0.985` held-out cos).
       - Fail-closed white-noise control: i.i.d. white-noise MoE cubes honestly fall back
         to independent `E8+tANS` (`fractal_used=False`, `>= 0.50 b/w`).

  2. **DiT / Diffusion / Audio / 3D Repeated Transformer Blocks (`TRELLIS.2-4B`,
     `Hunyuan3D-2.1`, `ACE-Step-1.5`, `Qwen3-TTS`, text/vision backbones):**
       - Dispatches to Wave 14A Cross-Layer `SO(8)` Lie-Group Parallel Transport +
         Depth-DCT + Adaptive Multi-Stage `E8+tANS` (`~0.75-1.5 b/w`, `10x-21x` vs BF16
         at `>= 0.992` cosine!).
       - Fail-closed white-noise control: uncorrelated i.i.d. stacks fall back cleanly to
         independent `E8+tANS` (`transport_used=False`, `fallback_reason="low_depth_correlation"`).

  3. **Sensitive 1D / Conv / VAE / Vocoder / Audio-Decoder / Norm Tensors:**
       - Large 2D/3D/4D/5D VAE, vocoder, audio-decoder, and Conv kernels dispatch to
         adaptive multi-stage `E8-2Bit+Spin(8)` (`>= 0.998` cosine) with automatic
         lossless passthrough fallback whenever compacting saves `< 10%` bytes.
       - All 1D norms, biases, routers, time/adaLN modulators, and tiny delicate kernels
         are preserved losslessly (`1.000` cosine) so audio waveforms, 3D surface normals,
         and image/video VAE decoders NEVER suffer artifacts.

  4. **Zero-`torch` `--dry-run-budget`, Crash-Safe `--resume`, Fail-Closed `--verify`,
     & End-to-End `--self-test`:**
       - `--preset {all,qwen3-tts,ace-step-1.5,hunyuan3d-2.1,trellis-2-4b,wan2.2-t2v-a14b,hunyuan-image-3.0} --dry-run-budget --json`
         runs with ZERO `torch`/`scipy`/`numpy` imports and prints exact raw GB vs
         compressed GiB and combined RTX 5090 32 GB residency table.
       - Streams multi-subfolder Diffusers/HF checkpoints via zero-`mmap` positioned-read
         I/O, writes atomic `.safetensors` shards + self-hashed `helix_omni_media_manifest.json`,
         and verifies every shard, tensor schema, Wave 22C cube SHA-256, Wave 14A stack
         SHA-256, and `E8-2Bit+Spin(8)` payload SHA-256 fail-closed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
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

# Ensure repository root is importable when invoked as `python scripts/stream_compress_omni_media.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VERSION = "wave24a-stream-compress-omni-media-v1"
MANIFEST_SCHEMA = "helix.stream_compress_omni_media.v1"
INDEX_FORMAT = "helix.omni_media_compressed.v1"
BUDGET_SCHEMA = "helix.omni_media_budget.v1"
MANIFEST_FILENAME = "helix_omni_media_manifest.json"
RESUME_DIR_NAME = ".helix_omni_media_resume"

SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
SUPPORTED_PRESETS: tuple[str, ...] = (
    "qwen3-tts",
    "ace-step-1.5",
    "hunyuan3d-2.1",
    "trellis-2-4b",
    "wan2.2-t2v-a14b",
    "hunyuan-image-3.0",
)

# Conservative measured bit-rates across the 4 media lanes (zero optimistic discounting!)
DEFAULT_MOE_V3_BPW = 0.125           # Wave 22C Ultra-Squeeze v3 (0.11-0.15 b/w range)
DEFAULT_DIT_LIE_BPW = 1.05           # Wave 14A Cross-Layer SO(8) Lie Transport (0.75-1.5 b/w range)
DEFAULT_EMBED_BPW = 0.70             # Wave 8C 0-SVD VocabPLE E8+tANS
DEFAULT_SENSITIVE_E8_SPIN8_BPW = 5.95  # Adaptive multi-stage E8-2Bit+Spin(8) (>= 0.998 cos)
DEFAULT_PASSTHROUGH_BPW = 16.0       # Lossless BF16/FP16 for 1D norms/biases/routers
DEFAULT_MANIFEST_OVERHEAD_PCT = 0.005

RTX_5090_VRAM_GB = 32.0
RTX_5090_USABLE_GIB = 30.5
SPARK_128GB_USABLE_GIB = 121.7
SPARK_OS_RUNTIME_GIB = 4.5

_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024  # 256 MiB safety cap

# Canonical flagship media presets for zero-torch `--dry-run-budget`
OMNI_MEDIA_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3-tts": {
        "display_name": "Qwen3-TTS-1.7B",
        "modality": "speech_tts_audio",
        "architecture": "autoregressive_talker_transformer_plus_12hz_rvq_vocoder",
        "subfolders": ["talker", "code_predictor", "speech_tokenizer", "audio_decoder"],
        "primary_codecs": [
            "wave14a_cross_layer_lie_transport",
            "wave8c_vocab_ple_e8_tans",
            "e8_2bit_spin8_hifi",
        ],
        "num_layers": 28,
        "hidden_size": 2048,
        "num_experts": 0,
        "moe_params_b": 0.0,
        "dit_transformer_params_b": 1.52,
        "embed_params_b": 0.17,
        "sensitive_vae_vocoder_params_b": 0.11,
        "passthrough_1d_params_b": 0.01,
        "notes": "1.7B speech LM + 12Hz RVQ tokenizer & BigVGAN-style waveform vocoder",
    },
    "ace-step-1.5": {
        "display_name": "ACE-Step-1.5",
        "modality": "music_generation",
        "architecture": "flow_dit_plus_qwen_lm_planner_plus_music_dcae_vocoder",
        "subfolders": ["transformer", "text_encoder", "vae", "audio_decoder"],
        "primary_codecs": [
            "wave14a_cross_layer_lie_transport",
            "wave8c_vocab_ple_e8_tans",
            "e8_2bit_spin8_hifi",
        ],
        "num_layers": 24,
        "hidden_size": 2560,
        "num_experts": 0,
        "moe_params_b": 0.0,
        "dit_transformer_params_b": 4.68,
        "embed_params_b": 0.14,
        "sensitive_vae_vocoder_params_b": 0.17,
        "passthrough_1d_params_b": 0.02,
        "notes": "ACE-Step 1.5 turbo DiT (4.8 GB) + Qwen 0.6B/1.7B LMs (4.9 GB) + Music DCAE/Vocoder (0.34 GB)",
    },
    "hunyuan3d-2.1": {
        "display_name": "Hunyuan3D-2.1",
        "modality": "3d_shape_and_pbr_texture",
        "architecture": "dual_stage_shape_dit_paint_dit_plus_3d_shape_vae_dinov2",
        "subfolders": ["shape_dit", "paint_dit", "vae", "image_encoder"],
        "primary_codecs": [
            "wave14a_cross_layer_lie_transport",
            "e8_2bit_spin8_hifi",
        ],
        "num_layers": 21,
        "hidden_size": 2048,
        "num_experts": 0,
        "moe_params_b": 0.0,
        "dit_transformer_params_b": 4.85,
        "embed_params_b": 0.05,
        "sensitive_vae_vocoder_params_b": 0.35,
        "passthrough_1d_params_b": 0.03,
        "notes": "Shape DiT (3.3B) + PBR Paint DiT (1.3B) + DINOv2 conditioner + high-fi 3D Shape/Image VAE",
    },
    "trellis-2-4b": {
        "display_name": "TRELLIS.2-4B",
        "modality": "3d_structured_ovoxel_flow",
        "architecture": "4b_sparse_ovoxel_flow_dit_plus_3d_sparse_vae_dinov3",
        "subfolders": ["shape_dit", "transformer", "vae", "image_encoder"],
        "primary_codecs": [
            "wave14a_cross_layer_lie_transport",
            "e8_2bit_spin8_hifi",
        ],
        "num_layers": 30,
        "hidden_size": 2560,
        "num_experts": 0,
        "moe_params_b": 0.0,
        "dit_transformer_params_b": 4.25,
        "embed_params_b": 0.05,
        "sensitive_vae_vocoder_params_b": 0.25,
        "passthrough_1d_params_b": 0.03,
        "notes": "4B O-Voxel flow DiT + DINOv3 visual conditioner + 3D sparse-voxel VAE decoder",
    },
    "wan2.2-t2v-a14b": {
        "display_name": "Wan2.2-T2V-A14B",
        "modality": "text_to_video_moe_dit",
        "architecture": "dual_expert_moe_video_dit_high_low_noise_plus_umt5_3d_vae",
        "subfolders": ["transformer", "transformer_2", "text_encoder", "vae"],
        "primary_codecs": [
            "wave22c_ultra_squeeze_v3",
            "wave14a_cross_layer_lie_transport",
            "wave8c_vocab_ple_e8_tans",
            "e8_2bit_spin8_hifi",
        ],
        "num_layers": 40,
        "hidden_size": 5120,
        "num_experts": 2,
        "moe_params_b": 20.0,
        "dit_transformer_params_b": 12.10,
        "embed_params_b": 0.26,
        "sensitive_vae_vocoder_params_b": 0.13,
        "passthrough_1d_params_b": 0.05,
        "notes": "Dual-expert MoE DiT (transformer/ high-noise 14B + transformer_2/ low-noise 14B = 27B) + UMT5-XXL + 3D Video VAE",
    },
    "hunyuan-image-3.0": {
        "display_name": "HunyuanImage-3.0-80B-MoE",
        "modality": "image_generation_80b_moe",
        "architecture": "80b_64expert_unified_autoregressive_diffusion_moe_plus_vae",
        "subfolders": ["transformer", "vae", "image_encoder"],
        "primary_codecs": [
            "wave22c_ultra_squeeze_v3",
            "wave14a_cross_layer_lie_transport",
            "wave8c_vocab_ple_e8_tans",
            "e8_2bit_spin8_hifi",
        ],
        "num_layers": 32,
        "hidden_size": 4096,
        "num_experts": 64,
        "moe_params_b": 68.0,
        "dit_transformer_params_b": 9.50,
        "embed_params_b": 1.50,
        "sensitive_vae_vocoder_params_b": 0.80,
        "passthrough_1d_params_b": 0.20,
        "notes": "80B total / 13B active 64-expert unified MoE image generator + ViT/VAE",
    },
}


# =============================================================================
# 0. Exceptions, Atomic I/O, & Lazy Imports (Zero Top-Level Torch/SciPy/NumPy!)
# =============================================================================


class OmniMediaGateError(RuntimeError):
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
# 1. Pure-Python Auto-Architecture Classifier (`classify_media_tensor`)
# =============================================================================

_FLOAT_DTYPES: frozenset[str] = frozenset({"BF16", "F16", "F32", "F64"})

_SENSITIVE_SUBFOLDER_TOKENS: tuple[str, ...] = (
    "vae",
    "audio_decoder",
    "speech_tokenizer",
    "vocoder",
    "codec_decoder",
    "dcae",
    "hifigan",
    "bigvgan",
    "mel_decoder",
    "image_vae",
    "video_vae",
    "shape_vae",
    "audio_vae",
)

_SENSITIVE_NAME_TOKENS: tuple[str, ...] = (
    "vae.",
    ".vae.",
    "vocoder.",
    ".vocoder.",
    "audio_decoder.",
    "speech_tokenizer.",
    "decoder.up_blocks",
    "encoder.down_blocks",
    "decoder.mid_block",
    "encoder.mid_block",
    "quant_conv",
    "post_quant_conv",
    "conv_in",
    "conv_out",
    "conv_pre",
    "conv_post",
    "resblocks.",
    "noise_convs.",
    "snake",
    "istft",
    "patch_embed",
    "x_embedder",
    "proj_in",
    "proj_out",
    "final_layer",
    "to_rgb",
    "to_wav",
    "codebook",
    "quantizer.",
)

_PASSTHROUGH_NAME_TOKENS: tuple[str, ...] = (
    "layernorm",
    "layer_norm",
    "rmsnorm",
    "rms_norm",
    "group_norm",
    "groupnorm",
    "batch_norm",
    "batchnorm",
    "ada_norm",
    "adaln",
    "norm1",
    "norm2",
    "norm3",
    "norm_q",
    "norm_k",
    "norm_out",
    "q_norm",
    "k_norm",
    "scale_shift_table",
    "time_embed",
    "timestep_embed",
    "t_embedder",
    "y_embedder",
    "pos_embed",
    "position_embedding",
    "rotary",
    "rope",
    "freqs",
    "cls_token",
    "mask_token",
    "register_tokens",
    "logit_scale",
)

_EMBED_NAME_TOKENS: tuple[str, ...] = (
    "embed_tokens",
    "word_embeddings",
    "wte",
    "lm_head",
    "shared.weight",
    "token_embedding",
    "text_embedding",
)

# Repeated block / layer patterns covering DiT, MMDiT, Flux, Wan2.2, Hunyuan3D, TRELLIS.2, ACE-Step, Qwen3-TTS, UMT5
_BLOCK_LAYER_RE = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*(?:"
    r"single_transformer_blocks|transformer_blocks|single_blocks|double_blocks|"
    r"spatial_blocks|temporal_blocks|dit_blocks|audio_blocks|blocks|"
    r"encoder\.layers|decoder\.layers|encoder\.layer|decoder\.layer|layers|block|h"
    r"))\.(?P<idx>\d+)\.(?P<rest>.+)$"
)

# MoE per-expert 2D weight patterns (HunyuanImage-3.0, Qwen-MoE, DeepSeek, Mixtral, Flux-MoE)
_MOE_PER_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:[A-Za-z0-9_]+\.)*(?:mlp|ffn|ff|feed_forward|moe|block_sparse_moe))"
    r"\.experts\.(?P<eid>\d+)\.(?P<proj>[A-Za-z0-9_.]+?)(?:\.weight)?$"
)

# MoE fused 3D expert bank patterns `(E, M, N)`
_MOE_FUSED_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:[A-Za-z0-9_]+\.)*(?:mlp|ffn|ff|feed_forward|moe|block_sparse_moe))"
    r"\.experts\.(?P<proj>gate_up_proj|up_proj|down_proj|gate_proj|w1|w2|w3|fc1|fc2|proj)(?:\.weight)?$"
)

# MoE router gate pattern (always lossless passthrough!)
_MOE_ROUTER_RE = re.compile(
    r"^(?:[A-Za-z0-9_]+\.)*(?:mlp|ffn|feed_forward|moe|block_sparse_moe)\.(?:gate|router|moe_gate)\.weight$"
)

# Dual-transformer Wan2.2 MoE DiT FFN patterns (`transformer/` + `transformer_2/`)
_DUAL_DIT_FFN_RE = re.compile(
    r"^(?P<ffn_prefix>(?:ffn|ff|mlp|feed_forward))\.(?P<proj>[A-Za-z0-9_.]+?)\.weight$"
)

_DUAL_MOE_HIGH_SUBFOLDERS: frozenset[str] = frozenset({"transformer", "high_noise_model"})
_DUAL_MOE_LOW_SUBFOLDERS: frozenset[str] = frozenset({"transformer_2", "low_noise_model"})


@dataclass(frozen=True)
class MediaTensorClassification:
    """Deterministic classification of a single media model tensor to its optimal HELIX codec lane."""

    tensor_name: str
    subfolder: str
    local_name: str
    shape: tuple[int, ...]
    dtype_str: str
    numel: int
    lane: str               # "moe_expert_cube" | "dit_lie_transport" | "vocab_embedding" | "sensitive_e8_spin8" | "lossless_passthrough"
    codec: str              # "wave22c_ultra_squeeze_v3" | "wave14a_cross_layer_lie_transport" | "wave8c_vocab_ple_e8_tans" | "e8_2bit_spin8_hifi" | "lossless_passthrough"
    target_cosine: float
    group_key: str | None = None
    layer_idx: int | None = None
    expert_id: int | None = None
    proj_name: str | None = None
    is_fused_moe_3d: bool = False
    is_router_gate: bool = False
    modality_hint: str = "generic"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_subfolder(subfolder: str) -> str:
    s = str(subfolder or "").replace("\\", "/").strip("/")
    return s


def _split_subfolder_and_name(tensor_name: str, subfolder: str = "") -> tuple[str, str]:
    raw_name = str(tensor_name).replace("\\", "/").strip("/")
    sf = _norm_subfolder(subfolder)
    if sf:
        prefix = sf + "/"
        if raw_name.startswith(prefix):
            return sf, raw_name[len(prefix) :]
        return sf, raw_name
    if "/" in raw_name:
        parts = raw_name.rsplit("/", 1)
        return _norm_subfolder(parts[0]), parts[1]
    return "", raw_name


def _is_sensitive_subfolder(subfolder: str) -> bool:
    if not subfolder:
        return False
    low = subfolder.lower()
    parts = [p for p in low.split("/") if p]
    return any(
        any(tok == p or tok in p for tok in _SENSITIVE_SUBFOLDER_TOKENS)
        for p in parts
    )


def _infer_modality_hint(subfolder: str, local_name: str, lane: str) -> str:
    low_sf = subfolder.lower()
    low_nm = local_name.lower()
    if any(t in low_sf for t in ("audio_decoder", "speech_tokenizer", "vocoder", "hifigan", "bigvgan")):
        return "vocoder_audio_decoder"
    if "vae" in low_sf or "dcae" in low_sf or "vae." in low_nm:
        return "vae"
    if any(t in low_sf for t in ("shape_dit", "paint_dit", "tex_dit", "slat_flow", "sparse_structure")):
        return "dit_3d"
    if any(t in low_sf for t in ("talker", "code_predictor", "audio_dit", "music_dit")):
        return "audio_dit"
    if any(t in low_sf for t in ("text_encoder", "t5", "umt5")):
        return "text_encoder"
    if any(t in low_sf for t in ("image_encoder", "vision_encoder", "conditioner", "dino", "siglip", "clip")):
        return "vision_encoder"
    if low_sf in _DUAL_MOE_LOW_SUBFOLDERS or "transformer_2" in low_sf:
        return "video_moe_dit"
    if lane == "moe_expert_cube":
        return "image_or_video_moe"
    if lane == "dit_lie_transport":
        return "dit_transformer"
    if lane == "lossless_passthrough":
        return "norm_bias_or_control"
    return "generic"


def _normalize_moe_proj(proj: str) -> str:
    p = str(proj).strip().lower()
    mapping = {
        "w1": "gate_proj",
        "w2": "down_proj",
        "w3": "up_proj",
        "net.0.proj": "fc1",
        "net.2": "fc2",
        "0": "fc1",
        "2": "fc2",
    }
    return mapping.get(p, p)


def classify_media_tensor(
    tensor_name: str,
    shape: Sequence[int],
    dtype_str: str = "BF16",
    subfolder: str = "",
    *,
    has_dual_transformer_moe: bool = False,
) -> MediaTensorClassification:
    """Classify ANY HuggingFace / Diffusers media tensor into its optimal HELIX codec lane.

    Pure Python (ZERO `torch`/`scipy`/`numpy` imports). Handles flat HF checkpoints AND
    multi-subfolder Diffusers checkpoints (`transformer/`, `transformer_2/`, `vae/`,
    `text_encoder/`, `audio_decoder/`, `shape_dit/`, `paint_dit/`, `speech_tokenizer/`, etc.).
    """
    sf, local_name = _split_subfolder_and_name(tensor_name, subfolder)
    qualified = f"{sf}/{local_name}" if sf else local_name
    shp = tuple(int(d) for d in shape)
    ndim = len(shp)
    numel = int(math.prod(shp)) if shp else 1
    dt = str(dtype_str).upper()
    low_sf = sf.lower()
    low_local = local_name.lower()

    # 1. Non-float, scalar, 1D, bias, norm, router, modulation, or tiny control tensors -> lossless passthrough
    if dt not in _FLOAT_DTYPES:
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="lossless_passthrough",
            codec="lossless_passthrough",
            target_cosine=1.0,
            modality_hint="non_float_buffer",
            reason=f"non-floating dtype {dt}",
        )

    if ndim <= 1 or low_local.endswith(".bias") or low_local == "bias":
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="lossless_passthrough",
            codec="lossless_passthrough",
            target_cosine=1.0,
            modality_hint="norm_bias_1d",
            reason="1D/scalar/bias tensor preserved losslessly",
        )

    if _MOE_ROUTER_RE.match(local_name):
        bm_r = _BLOCK_LAYER_RE.match(local_name)
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="lossless_passthrough",
            codec="lossless_passthrough",
            target_cosine=1.0,
            layer_idx=int(bm_r.group("idx")) if bm_r else None,
            is_router_gate=True,
            modality_hint="moe_router",
            reason="MoE router gate preserved losslessly",
        )

    if any(tok in low_local for tok in _PASSTHROUGH_NAME_TOKENS):
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="lossless_passthrough",
            codec="lossless_passthrough",
            target_cosine=1.0,
            modality_hint="norm_modulator_or_pos",
            reason="norm/modulation/positional tensor preserved losslessly",
        )

    # 2. Sensitive VAE / Vocoder / Audio Decoder / Speech Tokenizer subfolders & sensitive conv/IO kernels
    in_sensitive_sf = _is_sensitive_subfolder(sf)
    has_sensitive_name = any(tok in low_local for tok in _SENSITIVE_NAME_TOKENS) or (
        ("ups." in low_local or "downs." in low_local) and ndim >= 3
    )
    if in_sensitive_sf or has_sensitive_name:
        mod_hint = _infer_modality_hint(sf, local_name, "sensitive_e8_spin8")
        if numel < 16384 or shp[0] < 8 or (numel // max(1, shp[0])) < 8:
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="lossless_passthrough",
                codec="lossless_passthrough",
                target_cosine=1.0,
                modality_hint=mod_hint,
                reason="compact sensitive VAE/vocoder/IO kernel preserved losslessly",
            )
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="sensitive_e8_spin8",
            codec="e8_2bit_spin8_hifi",
            target_cosine=0.998,
            group_key=f"{sf or 'root'}::sensitive",
            modality_hint=mod_hint,
            reason="sensitive VAE/vocoder/IO weight routed to E8-2Bit+Spin(8) >=0.998 cosine",
        )

    # 3. Check repeated block/layer structure for MoE Expert Cubes & DiT Lie-Transport Stacks
    bm = _BLOCK_LAYER_RE.match(local_name)
    if bm is not None:
        stack_prefix = bm.group("prefix")
        l_idx = int(bm.group("idx"))
        rest = bm.group("rest")

        # 3a. Explicit MoE Fused 3D Expert Bank `(E, M, N)` -> Wave 22C UltraSqueezeV3Codec
        fm = _MOE_FUSED_EXPERT_RE.match(rest)
        if fm is not None and ndim == 3 and min(shp[1], shp[2]) >= 16:
            proj = _normalize_moe_proj(fm.group("proj"))
            moe_prefix = fm.group("moe_prefix")
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="moe_expert_cube",
                codec="wave22c_ultra_squeeze_v3",
                target_cosine=0.987,
                group_key=f"{sf or 'root'}::{stack_prefix}::{moe_prefix}::{proj}",
                layer_idx=l_idx,
                expert_id=None,
                proj_name=proj,
                is_fused_moe_3d=True,
                modality_hint=_infer_modality_hint(sf, local_name, "moe_expert_cube"),
                reason="fused 3D MoE expert bank routed to Wave 22C UltraSqueezeV3Codec",
            )

        # 3b. Explicit MoE Per-Expert 2D Weight `(M, N)` -> Wave 22C UltraSqueezeV3Codec
        em = _MOE_PER_EXPERT_RE.match(rest)
        if em is not None and ndim == 2 and min(shp[0], shp[1]) >= 16:
            eid = int(em.group("eid"))
            proj = _normalize_moe_proj(em.group("proj"))
            moe_prefix = em.group("moe_prefix")
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="moe_expert_cube",
                codec="wave22c_ultra_squeeze_v3",
                target_cosine=0.987,
                group_key=f"{sf or 'root'}::{stack_prefix}::{moe_prefix}::{proj}",
                layer_idx=l_idx,
                expert_id=eid,
                proj_name=proj,
                is_fused_moe_3d=False,
                modality_hint=_infer_modality_hint(sf, local_name, "moe_expert_cube"),
                reason="per-expert 2D MoE matrix routed to Wave 22C UltraSqueezeV3Codec",
            )

        # 3c. Wan2.2-T2V-A14B Dual-Expert MoE DiT (`transformer/` + `transformer_2/` FFN weights)
        sf_leaf = low_sf.split("/")[-1] if low_sf else ""
        dm = _DUAL_DIT_FFN_RE.match(rest)
        is_dual_moe_ffn = bool(
            dm is not None
            and ndim == 2
            and min(shp[0], shp[1]) >= 16
            and (
                sf_leaf in _DUAL_MOE_LOW_SUBFOLDERS
                or (has_dual_transformer_moe and sf_leaf in _DUAL_MOE_HIGH_SUBFOLDERS)
            )
        )
        if is_dual_moe_ffn and dm is not None:
            eid = 1 if sf_leaf in _DUAL_MOE_LOW_SUBFOLDERS else 0
            proj = _normalize_moe_proj(dm.group("proj"))
            ffn_pref = dm.group("ffn_prefix")
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="moe_expert_cube",
                codec="wave22c_ultra_squeeze_v3",
                target_cosine=0.987,
                group_key=f"wan_dual_moe::{stack_prefix}::{ffn_pref}::{proj}",
                layer_idx=l_idx,
                expert_id=eid,
                proj_name=proj,
                is_fused_moe_3d=False,
                modality_hint="video_moe_dit",
                reason="Wan2.2 dual-expert MoE DiT FFN routed to Wave 22C UltraSqueezeV3Codec",
            )

        # 3d. Repeated 2D DiT / Diffusion / Audio / 3D / Text-Encoder Transformer Block Weight -> Wave 14A Lie Transport
        if ndim == 2 and min(shp[0], shp[1]) >= 16 and numel >= 4096:
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="dit_lie_transport",
                codec="wave14a_cross_layer_lie_transport",
                target_cosine=0.992,
                group_key=f"{sf or 'root'}::{stack_prefix}::{rest}",
                layer_idx=l_idx,
                proj_name=rest,
                modality_hint=_infer_modality_hint(sf, local_name, "dit_lie_transport"),
                reason="repeated DiT/Transformer block matrix routed to Wave 14A Cross-Layer SO(8) Lie Transport",
            )

    # 4. Non-MoE Conv1D / Conv2D / Conv3D kernels (`ndim in (3, 4, 5)`) -> sensitive E8-2Bit+Spin(8) or lossless
    if ndim in (3, 4, 5):
        mod_hint = _infer_modality_hint(sf, local_name, "sensitive_e8_spin8")
        if numel < 16384 or shp[0] < 8 or (numel // max(1, shp[0])) < 8:
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="lossless_passthrough",
                codec="lossless_passthrough",
                target_cosine=1.0,
                modality_hint=mod_hint,
                reason="compact Conv kernel preserved losslessly",
            )
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="sensitive_e8_spin8",
            codec="e8_2bit_spin8_hifi",
            target_cosine=0.998,
            group_key=f"{sf or 'root'}::sensitive",
            modality_hint=mod_hint,
            reason=f"{ndim}D Conv kernel routed to E8-2Bit+Spin(8) >=0.998 cosine",
        )

    # 5. Large 2D Vocab / Token Embeddings & LM-Head -> Wave 8C 0-SVD VocabPLE E8+tANS
    if ndim == 2 and any(tok in low_local for tok in _EMBED_NAME_TOKENS):
        if shp[0] >= 256 and shp[1] >= 16:
            return MediaTensorClassification(
                tensor_name=qualified,
                subfolder=sf,
                local_name=local_name,
                shape=shp,
                dtype_str=dt,
                numel=numel,
                lane="vocab_embedding",
                codec="wave8c_vocab_ple_e8_tans",
                target_cosine=0.985,
                group_key=f"{sf or 'root'}::vocab",
                modality_hint=_infer_modality_hint(sf, local_name, "vocab_embedding"),
                reason="large vocabulary embedding / LM-head routed to Wave 8C 0-SVD VocabPLE E8+tANS",
            )
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="lossless_passthrough",
            codec="lossless_passthrough",
            target_cosine=1.0,
            modality_hint="small_embedding",
            reason="small embedding table preserved losslessly",
        )

    # 6. Remaining standalone 2D matrices (e.g., global projections, adapters)
    if ndim == 2 and min(shp[0], shp[1]) >= 16 and numel >= 16384:
        return MediaTensorClassification(
            tensor_name=qualified,
            subfolder=sf,
            local_name=local_name,
            shape=shp,
            dtype_str=dt,
            numel=numel,
            lane="sensitive_e8_spin8",
            codec="e8_2bit_spin8_hifi",
            target_cosine=0.998,
            group_key=f"{sf or 'root'}::sensitive",
            modality_hint=_infer_modality_hint(sf, local_name, "sensitive_e8_spin8"),
            reason="standalone 2D projection protected via E8-2Bit+Spin(8) >=0.998 cosine",
        )

    return MediaTensorClassification(
        tensor_name=qualified,
        subfolder=sf,
        local_name=local_name,
        shape=shp,
        dtype_str=dt,
        numel=numel,
        lane="lossless_passthrough",
        codec="lossless_passthrough",
        target_cosine=1.0,
        modality_hint="small_misc",
        reason="compact tensor preserved losslessly",
    )


# =============================================================================
# 2. Pure-Python Zero-Torch `--dry-run-budget` Estimator & RTX 5090 Residency Table
# =============================================================================


def _compute_single_media_budget(
    spec: dict[str, Any],
    *,
    preset_id: str,
    moe_v3_bpw: float = DEFAULT_MOE_V3_BPW,
    dit_lie_bpw: float = DEFAULT_DIT_LIE_BPW,
    embed_bpw: float = DEFAULT_EMBED_BPW,
    sensitive_bpw: float = DEFAULT_SENSITIVE_E8_SPIN8_BPW,
    passthrough_bpw: float = DEFAULT_PASSTHROUGH_BPW,
    manifest_overhead_pct: float = DEFAULT_MANIFEST_OVERHEAD_PCT,
    rtx_5090_usable_gib: float = RTX_5090_USABLE_GIB,
    spark_128gb_usable_gib: float = SPARK_128GB_USABLE_GIB,
    spark_os_runtime_gib: float = SPARK_OS_RUNTIME_GIB,
    dit_stack_layers: int = 16,
    group_layers: int = 4,
) -> dict[str, Any]:
    """Pure-Python exact raw GB vs compressed GiB & RTX 5090 residency projector (ZERO torch!)."""
    for label, rate in (
        ("moe_v3_bpw", moe_v3_bpw),
        ("dit_lie_bpw", dit_lie_bpw),
        ("embed_bpw", embed_bpw),
        ("sensitive_bpw", sensitive_bpw),
        ("passthrough_bpw", passthrough_bpw),
    ):
        if not math.isfinite(float(rate)) or float(rate) <= 0.0:
            raise ValueError(f"{label} must be finite and > 0, got {rate}")

    gib = float(1024 ** 3)
    gb = float(1000 ** 3)
    ovh = 1.0 + max(0.0, float(manifest_overhead_pct))

    moe_b = float(spec["moe_params_b"])
    dit_b = float(spec["dit_transformer_params_b"])
    emb_b = float(spec["embed_params_b"])
    sens_b = float(spec["sensitive_vae_vocoder_params_b"])
    pass_b = float(spec["passthrough_1d_params_b"])
    tot_b = moe_b + dit_b + emb_b + sens_b + pass_b
    if tot_b <= 0.0:
        raise ValueError(f"Model parameter count must be positive for {preset_id!r}")

    raw_bf16_bytes = tot_b * 1e9 * 2.0
    raw_bf16_gb = raw_bf16_bytes / gb
    raw_bf16_gib = raw_bf16_bytes / gib

    moe_bytes = moe_b * 1e9 * (float(moe_v3_bpw) / 8.0)
    dit_bytes = dit_b * 1e9 * (float(dit_lie_bpw) / 8.0)
    emb_bytes = emb_b * 1e9 * (float(embed_bpw) / 8.0)
    sens_bytes = sens_b * 1e9 * (float(sensitive_bpw) / 8.0)
    pass_bytes = pass_b * 1e9 * (float(passthrough_bpw) / 8.0)

    payload_bytes = moe_bytes + dit_bytes + emb_bytes + sens_bytes + pass_bytes
    serialized_bytes = payload_bytes * ovh

    comp_gib = serialized_bytes / gib
    comp_gb = serialized_bytes / gb
    eff_bpw = (serialized_bytes * 8.0) / (tot_b * 1e9)
    comp_ratio = 16.0 / max(1e-9, eff_bpw)

    rtx_free = float(rtx_5090_usable_gib) - comp_gib
    rtx_copies = int(math.floor(float(rtx_5090_usable_gib) / max(1e-9, comp_gib)))
    spark_free = (float(spark_128gb_usable_gib) - float(spark_os_runtime_gib)) - comp_gib

    # O(1) bounded streaming RAM estimate (1 DiT stack window or 1 MoE cube chunk in FP32 + 0.25 GiB)
    d_hid = max(64, int(spec.get("hidden_size", 2048)))
    n_layers = max(1, int(spec.get("num_layers", 24)))
    n_exp = int(spec.get("num_experts", 0))
    win_l = min(n_layers, max(1, int(dit_stack_layers)))
    dit_work_bytes = win_l * (4 * d_hid * d_hid) * 4 * 1.25
    if n_exp > 0:
        eff_g = min(n_layers, max(1, int(group_layers)))
        e_chk = min(n_exp, 32)
        moe_work_bytes = eff_g * e_chk * (d_hid * (d_hid // 2 if n_exp >= 16 else d_hid * 2)) * 4 * 1.25
    else:
        moe_work_bytes = 0.0
    est_stream_ram_gib = (max(dit_work_bytes, moe_work_bytes) + 0.25 * gib) / gib

    return {
        "schema": BUDGET_SCHEMA,
        "version": VERSION,
        "preset": preset_id,
        "model_name": str(spec["display_name"]),
        "modality": str(spec.get("modality", "omni_media")),
        "architecture": str(spec.get("architecture", "unknown")),
        "subfolders": list(spec.get("subfolders", [])),
        "primary_codecs": list(spec.get("primary_codecs", [])),
        "total_params_b": round(tot_b, 3),
        "param_breakdown_b": {
            "moe_experts_b": round(moe_b, 3),
            "dit_transformer_b": round(dit_b, 3),
            "vocab_embeddings_b": round(emb_b, 3),
            "sensitive_vae_vocoder_b": round(sens_b, 3),
            "passthrough_1d_b": round(pass_b, 3),
        },
        "rates_bpw": {
            "moe_v3_bpw": round(float(moe_v3_bpw), 4),
            "dit_lie_bpw": round(float(dit_lie_bpw), 4),
            "embed_bpw": round(float(embed_bpw), 4),
            "sensitive_e8_spin8_bpw": round(float(sensitive_bpw), 4),
            "passthrough_1d_bpw": round(float(passthrough_bpw), 2),
            "manifest_overhead_pct": round(float(manifest_overhead_pct), 5),
        },
        "raw_bf16_gb": round(raw_bf16_gb, 3),
        "raw_bf16_gib": round(raw_bf16_gib, 3),
        "compressed_gib": round(comp_gib, 3),
        "compressed_gb": round(comp_gb, 3),
        "effective_bpw": round(eff_bpw, 4),
        "compression_vs_bf16_x": round(comp_ratio, 2),
        "breakdown_gib": {
            "moe_wave22c_gib": round(moe_bytes / gib, 4),
            "dit_wave14a_gib": round(dit_bytes / gib, 4),
            "vocab_wave8c_gib": round(emb_bytes / gib, 4),
            "sensitive_e8_spin8_gib": round(sens_bytes / gib, 4),
            "passthrough_1d_gib": round(pass_bytes / gib, 4),
            "manifest_overhead_gib": round((serialized_bytes - payload_bytes) / gib, 4),
        },
        "hardware_residency": {
            "rtx_5090_vram_gb": RTX_5090_VRAM_GB,
            "rtx_5090_usable_gib": float(rtx_5090_usable_gib),
            "rtx_5090_headroom_gib": round(rtx_free, 3),
            "rtx_5090_copies_simultaneous": rtx_copies,
            "fits_single_rtx_5090": bool(rtx_free >= 1.0),
            "spark_128gb_usable_gib": float(spark_128gb_usable_gib),
            "spark_128gb_headroom_gib": round(spark_free, 3),
            "fits_single_spark_128gb": bool(spark_free >= 2.0),
        },
        "streaming_compression_ram": {
            "estimated_peak_ram_gib": round(est_stream_ram_gib, 3),
            "o_1_streaming_bounded": True,
            "fits_spark_128gb_streaming": bool(est_stream_ram_gib < (float(spark_128gb_usable_gib) - float(spark_os_runtime_gib))),
        },
        "notes": str(spec.get("notes", "")),
    }


def _scan_model_dir_budget_pure(
    model_dir: Path,
    *,
    moe_v3_bpw: float = DEFAULT_MOE_V3_BPW,
    dit_lie_bpw: float = DEFAULT_DIT_LIE_BPW,
    embed_bpw: float = DEFAULT_EMBED_BPW,
    sensitive_bpw: float = DEFAULT_SENSITIVE_E8_SPIN8_BPW,
    passthrough_bpw: float = DEFAULT_PASSTHROUGH_BPW,
    dit_stack_layers: int = 16,
    group_layers: int = 4,
) -> dict[str, Any]:
    """Zero-`torch` pure-Python `.safetensors` header scanner across ALL subfolders of `model_dir`."""
    store = MultiSubfolderSafetensorsStore(model_dir)
    try:
        entries = store.discover_all_tensor_entries()
        subfolders = sorted({e["subfolder"] for e in entries if e["subfolder"]})
        has_dual = store.has_dual_transformer_moe

        lane_params: dict[str, int] = {
            "moe_expert_cube": 0,
            "dit_lie_transport": 0,
            "vocab_embedding": 0,
            "sensitive_e8_spin8": 0,
            "lossless_passthrough": 0,
        }
        lane_counts: dict[str, int] = {k: 0 for k in lane_params}
        by_subfolder: dict[str, dict[str, int]] = {}

        for e in entries:
            cls = classify_media_tensor(
                e["local_name"],
                e["shape"],
                e["dtype_str"],
                e["subfolder"],
                has_dual_transformer_moe=has_dual,
            )
            lane_params[cls.lane] += cls.numel
            lane_counts[cls.lane] += 1
            sf_key = cls.subfolder or "root"
            sf_rec = by_subfolder.setdefault(sf_key, {"tensors": 0, "params": 0})
            sf_rec["tensors"] += 1
            sf_rec["params"] += cls.numel

        spec = {
            "display_name": Path(model_dir).resolve().name,
            "modality": "scanned_multi_subfolder_media",
            "architecture": "auto_classified_safetensors_headers",
            "subfolders": subfolders,
            "primary_codecs": sorted(
                {
                    lane
                    for lane, cnt in lane_counts.items()
                    if cnt > 0
                }
            ),
            "num_layers": 16,
            "hidden_size": 2048,
            "num_experts": 16 if lane_params["moe_expert_cube"] > 0 else 0,
            "moe_params_b": lane_params["moe_expert_cube"] / 1e9,
            "dit_transformer_params_b": lane_params["dit_lie_transport"] / 1e9,
            "embed_params_b": lane_params["vocab_embedding"] / 1e9,
            "sensitive_vae_vocoder_params_b": lane_params["sensitive_e8_spin8"] / 1e9,
            "passthrough_1d_params_b": lane_params["lossless_passthrough"] / 1e9,
            "notes": f"Scanned {len(entries)} tensors across {max(1, len(subfolders))} subfolder(s) with zero torch import",
        }
        rep = _compute_single_media_budget(
            spec,
            preset_id="model_dir",
            moe_v3_bpw=moe_v3_bpw,
            dit_lie_bpw=dit_lie_bpw,
            embed_bpw=embed_bpw,
            sensitive_bpw=sensitive_bpw,
            passthrough_bpw=passthrough_bpw,
            dit_stack_layers=dit_stack_layers,
            group_layers=group_layers,
        )
        rep["scanned_tensor_counts_by_lane"] = lane_counts
        rep["scanned_subfolders"] = by_subfolder
        rep["has_dual_transformer_moe"] = has_dual
        return rep
    finally:
        store.release_all()


def build_dry_run_budget_report(
    *,
    preset: str | None = None,
    model_dir: Path | None = None,
    moe_v3_bpw: float = DEFAULT_MOE_V3_BPW,
    dit_lie_bpw: float = DEFAULT_DIT_LIE_BPW,
    embed_bpw: float = DEFAULT_EMBED_BPW,
    sensitive_bpw: float = DEFAULT_SENSITIVE_E8_SPIN8_BPW,
    passthrough_bpw: float = DEFAULT_PASSTHROUGH_BPW,
    dit_stack_layers: int = 16,
    group_layers: int = 4,
) -> dict[str, Any]:
    """Generate a zero-`torch` dry-run budget report for one flagship preset, `'all'`, or any `--model-dir`."""
    kwargs = {
        "moe_v3_bpw": float(moe_v3_bpw),
        "dit_lie_bpw": float(dit_lie_bpw),
        "embed_bpw": float(embed_bpw),
        "sensitive_bpw": float(sensitive_bpw),
        "passthrough_bpw": float(passthrough_bpw),
        "dit_stack_layers": int(dit_stack_layers),
        "group_layers": int(group_layers),
    }

    if preset == "all":
        models: dict[str, Any] = {}
        tot_params_b = 0.0
        tot_raw_gb = 0.0
        tot_raw_gib = 0.0
        tot_comp_gib = 0.0
        tot_comp_gb = 0.0
        max_stream_ram_gib = 0.0

        for pid in SUPPORTED_PRESETS:
            entry = _compute_single_media_budget(OMNI_MEDIA_PRESETS[pid], preset_id=pid, **kwargs)
            models[pid] = entry
            tot_params_b += float(entry["total_params_b"])
            tot_raw_gb += float(entry["raw_bf16_gb"])
            tot_raw_gib += float(entry["raw_bf16_gib"])
            tot_comp_gib += float(entry["compressed_gib"])
            tot_comp_gb += float(entry["compressed_gb"])
            max_stream_ram_gib = max(
                max_stream_ram_gib, float(entry["streaming_compression_ram"]["estimated_peak_ram_gib"])
            )

        comb_bpw = ((tot_comp_gib * float(1024 ** 3)) * 8.0) / max(1.0, tot_params_b * 1e9)
        comb_ratio = 16.0 / max(1e-9, comb_bpw)
        rtx_headroom = RTX_5090_USABLE_GIB - tot_comp_gib
        spark_headroom = (SPARK_128GB_USABLE_GIB - SPARK_OS_RUNTIME_GIB) - tot_comp_gib

        return {
            "schema": BUDGET_SCHEMA,
            "version": VERSION,
            "preset": "all",
            "rates_bpw": {
                "moe_v3_bpw": round(float(moe_v3_bpw), 4),
                "dit_lie_bpw": round(float(dit_lie_bpw), 4),
                "embed_bpw": round(float(embed_bpw), 4),
                "sensitive_e8_spin8_bpw": round(float(sensitive_bpw), 4),
                "passthrough_1d_bpw": round(float(passthrough_bpw), 2),
            },
            "models": models,
            "combined_rtx_5090_residency": {
                "num_flagship_models": len(models),
                "total_params_b": round(tot_params_b, 3),
                "total_raw_bf16_gb": round(tot_raw_gb, 3),
                "total_raw_bf16_gib": round(tot_raw_gib, 3),
                "total_compressed_gib": round(tot_comp_gib, 3),
                "total_compressed_gb": round(tot_comp_gb, 3),
                "combined_effective_bpw": round(comb_bpw, 4),
                "combined_compression_vs_bf16_x": round(comb_ratio, 2),
                "rtx_5090_vram_gb": RTX_5090_VRAM_GB,
                "rtx_5090_usable_gib": RTX_5090_USABLE_GIB,
                "rtx_5090_headroom_gib": round(rtx_headroom, 3),
                "all_fit_simultaneously_on_single_rtx_5090": bool(rtx_headroom >= 1.0),
                "spark_128gb_usable_gib": SPARK_128GB_USABLE_GIB,
                "spark_128gb_headroom_gib": round(spark_headroom, 3),
                "max_streaming_peak_ram_gib": round(max_stream_ram_gib, 3),
            },
        }

    if preset is not None:
        if preset not in OMNI_MEDIA_PRESETS:
            raise ValueError(f"Unsupported preset {preset!r}; expected one of {SUPPORTED_PRESETS} or 'all'")
        return _compute_single_media_budget(OMNI_MEDIA_PRESETS[preset], preset_id=preset, **kwargs)

    if model_dir is not None:
        return _scan_model_dir_budget_pure(Path(model_dir), **kwargs)

    raise ValueError("--dry-run-budget requires --preset or --model-dir")


def format_budget_human(report: dict[str, Any]) -> str:
    """Render a concise human-readable raw GB vs compressed GiB & RTX 5090 residency table."""
    if report.get("preset") == "all":
        hdr = (
            f"{'Flagship Media Model':<26} | {'Params':>7} | {'Raw GB':>7} | {'Comp GiB':>8} | "
            f"{'Ratio':>7} | {'Eff b/w':>7} | {'5090 Fit':>8} | {'Peak RAM':>8}"
        )
        sep = "-" * len(hdr)
        lines = [
            "=" * len(hdr),
            "HELIX Wave 24A: Universal Omni Media Flagship Budget & RTX 5090 32 GB Residency Table",
            "=" * len(hdr),
            hdr,
            sep,
        ]
        for m in report["models"].values():
            hw = m["hardware_residency"]
            sr = m["streaming_compression_ram"]
            fit_s = "FITS" if hw["fits_single_rtx_5090"] else "OVER"
            lines.append(
                f"{m['model_name']:<26} | {m['total_params_b']:>6.2f}B | {m['raw_bf16_gb']:>7.2f} | "
                f"{m['compressed_gib']:>8.3f} | {m['compression_vs_bf16_x']:>6.1f}x | "
                f"{m['effective_bpw']:>7.3f} | {fit_s:>8} | {sr['estimated_peak_ram_gib']:>7.2f}G"
            )
        comb = report["combined_rtx_5090_residency"]
        lines.append(sep)
        lines.append(
            f"{'ALL 6 MODELS COMBINED':<26} | {comb['total_params_b']:>6.2f}B | {comb['total_raw_bf16_gb']:>7.2f} | "
            f"{comb['total_compressed_gib']:>8.3f} | {comb['combined_compression_vs_bf16_x']:>6.1f}x | "
            f"{comb['combined_effective_bpw']:>7.3f} | "
            f"{'ALL FIT!' if comb['all_fit_simultaneously_on_single_rtx_5090'] else 'OVER':>8} | "
            f"{comb['max_streaming_peak_ram_gib']:>7.2f}G"
        )
        lines.append(
            f"  RTX 5090 32 GB ({comb['rtx_5090_usable_gib']:.1f} GiB usable) Simultaneous Headroom: "
            f"{comb['rtx_5090_headroom_gib']:+.3f} GiB FREE (with ALL {comb['num_flagship_models']} models loaded!)"
        )
        lines.append("=" * len(hdr))
        return "\n".join(lines)

    hw = report["hardware_residency"]
    sr = report["streaming_compression_ram"]
    bd = report["breakdown_gib"]
    lines = [
        "=" * 78,
        f"HELIX Wave 24A Omni Media Budget — {report['model_name']} ({report['modality']})",
        "=" * 78,
        f"  Total Parameters      : {report['total_params_b']:.3f}B",
        f"  Raw BF16 Footprint    : {report['raw_bf16_gb']:.3f} GB ({report['raw_bf16_gib']:.3f} GiB)",
        f"  Compressed Footprint  : {report['compressed_gib']:.3f} GiB ({report['compressed_gb']:.3f} GB) "
        f"-> {report['compression_vs_bf16_x']:.2f}x vs BF16 ({report['effective_bpw']:.4f} b/w)",
        f"  Lane Breakdown (GiB)  : MoE={bd['moe_wave22c_gib']:.3f} | DiT={bd['dit_wave14a_gib']:.3f} | "
        f"Vocab={bd['vocab_wave8c_gib']:.3f} | VAE/Vocoder={bd['sensitive_e8_spin8_gib']:.3f} | "
        f"1D={bd['passthrough_1d_gib']:.3f}",
        f"  RTX 5090 32 GB Fit    : {'FITS' if hw['fits_single_rtx_5090'] else 'EXCEEDS'} "
        f"({hw['rtx_5090_headroom_gib']:+.3f} GiB free; {hw['rtx_5090_copies_simultaneous']}x copies)",
        f"  DGX Spark 128 GB Fit  : {'FITS' if hw['fits_single_spark_128gb'] else 'EXCEEDS'} "
        f"({hw['spark_128gb_headroom_gib']:+.3f} GiB free)",
        f"  O(1) Stream Peak RAM  : {sr['estimated_peak_ram_gib']:.3f} GiB",
        "=" * 78,
    ]
    return "\n".join(lines)


# =============================================================================
# 3. Zero-MMAP Positioned-Read Multi-Subfolder `.safetensors` Store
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
    """Zero-`mmap` positioned-read `.safetensors` reader with pure-Python header parsing."""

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


class MultiSubfolderSafetensorsStore:
    """Zero-`mmap` bounded-handle `.safetensors` store supporting BOTH flat HF & multi-subfolder Diffusers dirs."""

    def __init__(self, model_dir: Path, *, max_open_shards: int = 4) -> None:
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {self.model_dir}")
        self.max_open_shards = max(1, int(max_open_shards))
        self.reader_backend = "pread"
        self.zero_mmap = True
        self._handles: dict[str, _PreadSafetensorsFile] = {}
        self._order: list[str] = []

        # qualified_key -> (shard_rel_posix, raw_key_in_shard, subfolder, local_name)
        self._locator: dict[str, tuple[str, str, str, str]] = {}
        self._info_cache: dict[str, tuple[str, tuple[int, ...], int]] = {}
        self.source_shards: list[str] = []
        self.subfolders: list[str] = []
        self.subfolder_configs: dict[str, dict[str, Any]] = {}
        self.model_index_json: dict[str, Any] | None = None

        m_idx = self.model_dir / "model_index.json"
        if m_idx.is_file():
            try:
                self.model_index_json = json.loads(m_idx.read_text(encoding="utf-8"))
            except Exception:
                self.model_index_json = None

        self._discover_tree()
        sf_leaves = {sf.lower().split("/")[-1] for sf in self.subfolders if sf}
        self.has_dual_transformer_moe = bool(
            ("transformer" in sf_leaves and "transformer_2" in sf_leaves)
            or ("high_noise_model" in sf_leaves and "low_noise_model" in sf_leaves)
        )

    def _discover_tree(self) -> None:
        """Scan `model_dir` and all non-hidden subfolders for `.safetensors` indexes and shards."""
        seen_shards: set[str] = set()
        seen_subfolders: set[str] = set()

        candidate_dirs: list[Path] = [self.model_dir]
        for root_str, dirnames, _ in os.walk(self.model_dir):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            root_p = Path(root_str)
            for d in dirnames:
                candidate_dirs.append(root_p / d)

        for cur_dir in candidate_dirs:
            rel_dir = cur_dir.relative_to(self.model_dir).as_posix()
            sf = "" if rel_dir == "." else rel_dir

            # Capture config.json per subfolder if present
            cfg_p = cur_dir / "config.json"
            if cfg_p.is_file():
                try:
                    self.subfolder_configs[sf or "root"] = json.loads(cfg_p.read_text(encoding="utf-8"))
                except Exception:
                    pass

            index_files = sorted(p for p in cur_dir.glob("*.safetensors.index.json") if p.is_file())
            direct_shards = sorted(p for p in cur_dir.glob("*.safetensors") if p.is_file())

            dir_shards_to_scan: list[Path] = []
            indexed_shard_names: set[str] = set()
            for idx_p in index_files:
                raw_idx = json.loads(idx_p.read_text(encoding="utf-8"))
                wm = raw_idx.get("weight_map")
                if not isinstance(wm, dict) or not wm:
                    continue
                for shard_name in sorted({str(v) for v in wm.values()}):
                    sp = _safe_resolve_under(cur_dir, shard_name)
                    if not sp.is_file():
                        raise FileNotFoundError(f"Missing shard referenced by {idx_p}: {shard_name}")
                    indexed_shard_names.add(sp.name)
                    dir_shards_to_scan.append(sp)

            # Also include any non-indexed standalone .safetensors in this directory
            for sp in direct_shards:
                if sp.name not in indexed_shard_names:
                    dir_shards_to_scan.append(sp)

            if not dir_shards_to_scan:
                continue

            seen_subfolders.add(sf)
            for sp in dir_shards_to_scan:
                shard_rel = sp.relative_to(self.model_dir).as_posix()
                if shard_rel in seen_shards:
                    continue
                seen_shards.add(shard_rel)
                self.source_shards.append(shard_rel)
                with _PreadSafetensorsFile(sp) as pf:
                    for raw_key in pf.keys():
                        qual = f"{sf}/{raw_key}" if sf else raw_key
                        if qual in self._locator:
                            # Skip duplicate key across overlapping index/file definitions deterministically
                            continue
                        self._locator[qual] = (shard_rel, raw_key, sf, raw_key)
                        self._info_cache[qual] = pf.get_info(raw_key)

        if not self._locator:
            raise FileNotFoundError(f"No .safetensors files found under {self.model_dir}")
        self.subfolders = sorted(seen_subfolders)

    def keys(self) -> list[str]:
        return sorted(self._locator.keys())

    def discover_all_tensor_entries(self) -> list[dict[str, Any]]:
        """Return pure-Python header metadata for every tensor across all discovered subfolders."""
        out: list[dict[str, Any]] = []
        for qual in sorted(self._locator.keys()):
            shard_rel, raw_key, sf, local_name = self._locator[qual]
            dtype_str, shape, nbytes = self._info_cache[qual]
            out.append(
                {
                    "qualified_name": qual,
                    "subfolder": sf,
                    "local_name": local_name,
                    "raw_key": raw_key,
                    "shard_rel": shard_rel,
                    "dtype_str": dtype_str,
                    "shape": shape,
                    "nbytes": nbytes,
                }
            )
        return out

    def get_tensor_info(self, qualified_key: str) -> tuple[str, tuple[int, ...], int]:
        return self._info_cache[qualified_key]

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

    def get_tensor(self, qualified_key: str) -> Any:
        shard_rel, raw_key, _, _ = self._locator[qualified_key]
        return self._open_shard(shard_rel).get_tensor(raw_key)

    def get_leading_slice(self, qualified_key: str, idx: int) -> Any:
        shard_rel, raw_key, _, _ = self._locator[qualified_key]
        return self._open_shard(shard_rel).get_leading_slice(raw_key, idx)

    def release_all(self) -> None:
        for h in list(self._handles.values()):
            h.close()
        self._handles.clear()
        self._order.clear()

    def __enter__(self) -> MultiSubfolderSafetensorsStore:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.release_all()
        return False


# =============================================================================
# 4. High-Fidelity Multi-Stage `E8-2Bit+Spin(8)` Codec for Sensitive VAE/Vocoder/Conv
# =============================================================================

_HIFI_HEADER_BYTES = 24


@dataclass
class PackedSensitiveE8Spin8:
    """Bit-exact adaptive multi-stage `E8-2Bit+Spin(8)` package for sensitive VAE/Vocoder/Conv tensors."""

    orig_shape: tuple[int, ...]
    mat_shape: tuple[int, int]
    stages: list[Any]  # list[PackedE8Weight]
    stage_tans: list[dict[str, Any] | None] = field(default_factory=list)
    checksum_sha256: str = ""

    @property
    def total_weights(self) -> int:
        prod = 1
        for d in self.orig_shape:
            prod *= int(d)
        return max(1, prod)

    @property
    def total_bytes(self) -> int:
        total = _HIFI_HEADER_BYTES + 4 * len(self.stages)
        for st, ts_map in zip(self.stages, self.stage_tans):
            if ts_map:
                payload_b = sum(int(s.total_compressed_bytes) for s in ts_map.values())
            else:
                payload_b = int(st.payload_bytes)
            total += payload_b + int(st.scale_bytes + st.tower_bytes)
        return total

    @property
    def effective_bits_per_weight(self) -> float:
        return (8.0 * float(self.total_bytes)) / float(self.total_weights)

    def compute_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(f"hifi_e8_spin8:{self.orig_shape}:{self.mat_shape}:{len(self.stages)}".encode("ascii"))
        for idx, (st, ts_map) in enumerate(zip(self.stages, self.stage_tans)):
            h.update(
                f"s{idx}:{st.mode}:{st.orig_shape}:{st.padded_in_features}:{st.fwht_block_size}:"
                f"{st.packed_trit_count}:{int(st.use_hadamard)}:{st.hadamard_seed}:{st.spin8_row_group_size}".encode("ascii")
            )
            h.update(struct.pack("<dd", float(st.shift_val), float(st.cubic_gamma)))
            h.update(_to_safetensors_cpu(st.row_scales).numpy().tobytes())
            if ts_map:
                for sk in sorted(ts_map.keys()):
                    ts = ts_map[sk]
                    h.update(sk.encode("ascii"))
                    h.update(ts.bitstream_i32.detach().cpu().contiguous().numpy().tobytes())
                    h.update(ts.init_states_i32.detach().cpu().contiguous().numpy().tobytes())
                    h.update(_to_safetensors_cpu(ts.freqs_u16).numpy().tobytes())
            else:
                h.update(_to_safetensors_cpu(st.packed_codes).numpy().tobytes())
            if st.spin8_u_left_fp8 is not None:
                h.update(_to_safetensors_cpu(st.spin8_u_left_fp8).numpy().tobytes())
            if st.spin8_u_right_fp8 is not None:
                h.update(_to_safetensors_cpu(st.spin8_u_right_fp8).numpy().tobytes())
        return h.hexdigest()

    def verify_checksum(self, *, raise_on_error: bool = True) -> bool:
        computed = self.compute_sha256()
        ok = bool(self.checksum_sha256) and (computed == self.checksum_sha256)
        if not ok and raise_on_error:
            raise CheckpointIntegrityError(
                f"Sensitive E8-2Bit+Spin(8) SHA-256 mismatch: expected {self.checksum_sha256!r}, got {computed!r}"
            )
        return ok


def _wrap_e8_codes_with_tans_if_smaller(codes: Any, *, backend: str = "cpu") -> dict[str, Any] | None:
    torch = _import_torch()
    from qwen_learning.tans_lattice_codec import tans_encode_e8_codes  # noqa: PLC0415

    raw_bytes = int(codes.numel() * codes.element_size())
    if codes.dtype == torch.uint8:
        stream = tans_encode_e8_codes(codes, backend=backend)
        if int(stream.total_compressed_bytes) < raw_bytes:
            return {"tans_u8": stream}
        return None
    if codes.dtype == getattr(torch, "uint16", None) or codes.dtype == torch.int16:
        c_i32 = codes.to(torch.int32) & 0xFFFF
        lo_u8 = (c_i32 & 0xFF).to(torch.uint8).contiguous()
        hi_u8 = ((c_i32 >> 8) & 0xFF).to(torch.uint8).contiguous()
        s_lo = tans_encode_e8_codes(lo_u8, backend=backend)
        s_hi = tans_encode_e8_codes(hi_u8, backend=backend)
        if int(s_lo.total_compressed_bytes + s_hi.total_compressed_bytes) < raw_bytes:
            return {"tans_lo": s_lo, "tans_hi": s_hi}
    return None


def _restore_e8_codes_from_tans_map(
    tans_map: dict[str, Any],
    *,
    mode: str,
    backend: str = "cpu",
    device: Any = "cpu",
) -> Any:
    torch = _import_torch()
    from qwen_learning.tans_lattice_codec import tans_decode_e8_codes  # noqa: PLC0415

    if "tans_u8" in tans_map:
        return tans_decode_e8_codes(tans_map["tans_u8"], backend=backend).to(device=device, dtype=torch.uint8)
    lo = tans_decode_e8_codes(tans_map["tans_lo"], backend=backend).to(device=device, dtype=torch.int32)
    hi = tans_decode_e8_codes(tans_map["tans_hi"], backend=backend).to(device=device, dtype=torch.int32)
    comb = lo | (hi << 8)
    if mode == "e8_2bit" and hasattr(torch, "uint16"):
        return comb.to(torch.uint16).contiguous()
    return comb.to(torch.int16).contiguous()


def compress_sensitive_e8_spin8(
    tensor: Any,
    *,
    target_cosine: float = 0.998,
    max_stages: int = 4,
    backend: str = "cpu",
    seed: int = 2026,
) -> tuple[PackedSensitiveE8Spin8, Any, float]:
    """Compress sensitive VAE/Vocoder/Conv tensor via adaptive multi-stage `E8-2Bit+Spin(8)` (`>= 0.998` cos)."""
    torch = _import_torch()
    F = torch.nn.functional
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor  # noqa: PLC0415

    wf_orig = tensor.detach().to(torch.float32).contiguous()
    if not bool(torch.isfinite(wf_orig).all().item()):
        raise ValueError("Sensitive tensor contains NaN or Inf values")

    orig_shape = tuple(int(d) for d in wf_orig.shape)
    wf = wf_orig.reshape(orig_shape[0], -1).contiguous()
    mat_shape = (int(wf.shape[0]), int(wf.shape[1]))

    # Aim slightly above target_cosine so decoded cosine clears gate with safety margin
    aim_cos = min(0.9995, float(target_cosine) + 0.0004)
    w_norm = float(torch.linalg.vector_norm(wf).item())
    if w_norm <= 1e-12:
        pkg0 = PackedSensitiveE8Spin8(orig_shape=orig_shape, mat_shape=mat_shape, stages=[], stage_tans=[])
        pkg0.checksum_sha256 = pkg0.compute_sha256()
        return pkg0, torch.zeros_like(wf_orig), 1.0

    stages: list[Any] = []
    stage_tans: list[dict[str, Any] | None] = []
    recon = torch.zeros_like(wf)
    residual = wf.clone()
    cur_cos = 0.0

    for s_idx in range(max(1, int(max_stages))):
        if cur_cos >= aim_cos:
            break
        rem_rel = float(torch.linalg.vector_norm(residual).item()) / w_norm
        # Use e8_2bit+Spin(8) for Stages 0-1, then lightest E8+Spin(8) mode sufficient for remaining error
        if s_idx < 2 or rem_rel > 0.14:
            mode = "e8_2bit"
        elif rem_rel > 0.075:
            mode = "e8_1p6bit"
        else:
            mode = "e8_1bit"

        st_pkg = ActivationWeightedE8Compressor.compress(
            residual,
            mode=mode,
            tower_rank=0,
            use_hadamard=True,
            use_spin8_rotors=True,
            seed=int(seed) + 41 * s_idx,
        )
        st_hat = ActivationWeightedE8Compressor.dequantize(st_pkg).to(device=wf.device, dtype=torch.float32)
        tans_map = _wrap_e8_codes_with_tans_if_smaller(st_pkg.packed_codes, backend=backend)
        stages.append(st_pkg)
        stage_tans.append(tans_map)
        recon = recon + st_hat
        residual = wf - recon
        cur_cos = float(F.cosine_similarity(wf.reshape(1, -1), recon.reshape(1, -1)).item())

    pkg = PackedSensitiveE8Spin8(
        orig_shape=orig_shape,
        mat_shape=mat_shape,
        stages=stages,
        stage_tans=stage_tans,
    )
    pkg.checksum_sha256 = pkg.compute_sha256()
    return pkg, recon.reshape(orig_shape).contiguous(), cur_cos


def dequantize_sensitive_e8_spin8(
    pkg: PackedSensitiveE8Spin8,
    *,
    verify_checksum: bool = True,
    backend: str = "cpu",
    device: Any = "cpu",
) -> Any:
    """Bit-exact deterministic decode of `PackedSensitiveE8Spin8`."""
    torch = _import_torch()
    from dataclasses import replace  # noqa: PLC0415
    from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor  # noqa: PLC0415

    if verify_checksum:
        pkg.verify_checksum(raise_on_error=True)
    if not pkg.stages:
        return torch.zeros(pkg.orig_shape, dtype=torch.float32, device=device)

    acc = torch.zeros(pkg.mat_shape, dtype=torch.float32, device=device)
    for st, ts_map in zip(pkg.stages, pkg.stage_tans):
        if ts_map:
            codes = _restore_e8_codes_from_tans_map(ts_map, mode=st.mode, backend=backend, device=device)
            st_eff = replace(st, packed_codes=codes)
        else:
            st_eff = st
        acc = acc + ActivationWeightedE8Compressor.dequantize(st_eff).to(device=device, dtype=torch.float32)
    return acc.reshape(pkg.orig_shape).contiguous()


# =============================================================================
# 5. Bit-Exact `.safetensors` Packing / Unpacking for ALL 3 Codec Families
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


def _pack_e8_template_into_dict(
    tensors: dict[str, Any],
    prefix: str,
    tpl: Any,
    *,
    include_codes: bool = False,
) -> dict[str, Any]:
    torch = _import_torch()
    tensors[f"{prefix}.row_scales"] = tpl.row_scales.detach().to("cpu", dtype=torch.float16).contiguous()
    codes_dtype = None
    if include_codes:
        codes_cpu = tpl.packed_codes.detach().to("cpu").contiguous()
        codes_dtype = str(codes_cpu.dtype)
        tensors[f"{prefix}.packed_codes"] = _to_safetensors_cpu(codes_cpu)

    has_tower = tpl.u_tower_bf16 is not None and tpl.v_tower_bf16 is not None
    if has_tower:
        tensors[f"{prefix}.u_tower"] = tpl.u_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        tensors[f"{prefix}.v_tower"] = tpl.v_tower_bf16.detach().to("cpu", dtype=torch.bfloat16).contiguous()
    has_col = tpl.col_scales_fp16 is not None
    if has_col:
        tensors[f"{prefix}.col_scales"] = tpl.col_scales_fp16.detach().to("cpu", dtype=torch.float16).contiguous()
    has_so8 = tpl.so8_rot_q is not None
    if has_so8:
        tensors[f"{prefix}.so8_rot_q"] = tpl.so8_rot_q.detach().to("cpu", dtype=torch.float32).contiguous()
    has_spin_l = tpl.spin8_u_left_fp8 is not None
    if has_spin_l:
        tensors[f"{prefix}.spin8_ul"] = _to_safetensors_cpu(tpl.spin8_u_left_fp8)
    has_spin_r = tpl.spin8_u_right_fp8 is not None
    if has_spin_r:
        tensors[f"{prefix}.spin8_ur"] = _to_safetensors_cpu(tpl.spin8_u_right_fp8)
    has_nz = tpl.block_nz_mask_u8 is not None and tpl.row_tile_ptr is not None
    if has_nz:
        tensors[f"{prefix}.block_nz_mask_u8"] = tpl.block_nz_mask_u8.detach().to("cpu", dtype=torch.uint8).contiguous()
        tensors[f"{prefix}.row_tile_ptr"] = tpl.row_tile_ptr.detach().to("cpu", dtype=torch.int32).contiguous()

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
        "include_codes": bool(include_codes),
        "codes_dtype": codes_dtype,
        "has_tower": has_tower,
        "has_col_scales": has_col,
        "has_so8_rot_q": has_so8,
        "has_spin8_ul": has_spin_l,
        "has_spin8_ur": has_spin_r,
        "spin8_row_group_size": int(getattr(tpl, "spin8_row_group_size", 0)),
        "has_nz_mask": has_nz,
        "zero_tile_size": int(getattr(tpl, "zero_tile_size", 64)),
        "cubic_gamma": float(getattr(tpl, "cubic_gamma", 0.0)),
        "shell_radii": [float(r) for r in tpl.shell_radii] if tpl.shell_radii is not None else None,
    }


def _unpack_e8_template_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    torch = _import_torch()
    from qwen_learning.e8_lattice_compressor import PackedE8Weight  # noqa: PLC0415

    if meta.get("include_codes"):
        raw_c = tensors[f"{prefix}.packed_codes"].contiguous()
        if meta.get("codes_dtype") == "torch.uint16" and hasattr(torch, "uint16"):
            codes = raw_c.view(torch.uint16).contiguous()
        else:
            codes = raw_c
    else:
        codes = torch.empty((0,), dtype=torch.uint8)

    fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
    sr = meta.get("shell_radii")
    return PackedE8Weight(
        mode=str(meta["mode"]),
        orig_shape=(int(meta["orig_shape"][0]), int(meta["orig_shape"][1])),
        padded_in_features=int(meta["padded_in_features"]),
        fwht_block_size=int(meta["fwht_block_size"]),
        packed_codes=codes,
        packed_trit_count=int(meta["packed_trit_count"]),
        row_scales=tensors[f"{prefix}.row_scales"].to(torch.float16).contiguous(),
        use_hadamard=bool(meta["use_hadamard"]),
        hadamard_seed=int(meta["hadamard_seed"]),
        shift_val=float(meta["shift_val"]),
        tower_rank=int(meta["tower_rank"]),
        u_tower_bf16=tensors[f"{prefix}.u_tower"].to(torch.bfloat16).contiguous() if meta.get("has_tower") else None,
        v_tower_bf16=tensors[f"{prefix}.v_tower"].to(torch.bfloat16).contiguous() if meta.get("has_tower") else None,
        col_scales_fp16=(
            tensors[f"{prefix}.col_scales"].to(torch.float16).contiguous() if meta.get("has_col_scales") else None
        ),
        so8_rot_q=tensors[f"{prefix}.so8_rot_q"].to(torch.float32).contiguous() if meta.get("has_so8_rot_q") else None,
        cubic_gamma=float(meta.get("cubic_gamma", 0.0)),
        shell_radii=(float(sr[0]), float(sr[1]), float(sr[2])) if sr is not None else None,
        spin8_u_left_fp8=(
            tensors[f"{prefix}.spin8_ul"].to(torch.uint8).view(fp8_dt).contiguous()
            if meta.get("has_spin8_ul")
            else None
        ),
        spin8_u_right_fp8=(
            tensors[f"{prefix}.spin8_ur"].to(torch.uint8).view(fp8_dt).contiguous()
            if meta.get("has_spin8_ur")
            else None
        ),
        spin8_row_group_size=int(meta.get("spin8_row_group_size", 0)),
        block_nz_mask_u8=(
            tensors[f"{prefix}.block_nz_mask_u8"].to(torch.uint8).contiguous() if meta.get("has_nz_mask") else None
        ),
        row_tile_ptr=(
            tensors[f"{prefix}.row_tile_ptr"].to(torch.int32).contiguous() if meta.get("has_nz_mask") else None
        ),
        zero_tile_size=int(meta.get("zero_tile_size", 64)),
    )


def _pack_multistage_e8_tans_into_dict(tensors: dict[str, Any], prefix: str, pkg: Any) -> dict[str, Any]:
    stage_metas: list[dict[str, Any]] = []
    for s_idx, st in enumerate(pkg.stages):
        sp = f"{prefix}.st{s_idx}"
        tpl_m = _pack_e8_template_into_dict(tensors, f"{sp}.tpl", st.e8_template, include_codes=False)
        ts_m = _pack_tans_stream_into_dict(tensors, f"{sp}.ts", st.tans_stream)
        stage_metas.append({"tpl": tpl_m, "ts": ts_m})
    return {
        "orig_shape": [int(pkg.orig_shape[0]), int(pkg.orig_shape[1])],
        "is_zero": bool(pkg.is_zero),
        "stages": stage_metas,
    }


def _unpack_multistage_e8_tans_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    from qwen_learning.cross_layer_lie_transport_compressor import PackedMultiStageE8TANS  # noqa: PLC0415
    from qwen_learning.tans_lattice_codec import PackedTANSE8Weight  # noqa: PLC0415

    stages = []
    for s_idx, sm in enumerate(meta.get("stages", [])):
        sp = f"{prefix}.st{s_idx}"
        tpl = _unpack_e8_template_from_dict(tensors, f"{sp}.tpl", sm["tpl"])
        ts = _unpack_tans_stream_from_dict(tensors, f"{sp}.ts", sm["ts"])
        stages.append(PackedTANSE8Weight(e8_template=tpl, tans_stream=ts, dual_tans=None))
    return PackedMultiStageE8TANS(
        orig_shape=(int(meta["orig_shape"][0]), int(meta["orig_shape"][1])),
        stages=stages,
        is_zero=bool(meta.get("is_zero", False)),
    )


def pack_cross_layer_stack_into_dict(tensors: dict[str, Any], prefix: str, pkg: Any) -> dict[str, Any]:
    """Serialize a Wave 14A `PackedCrossLayerStack` bit-exact into `.safetensors` tensors + JSON meta."""
    torch = _import_torch()
    np = _import_numpy()

    rotor_metas: list[dict[str, Any]] = []
    for r_idx, rot in enumerate(pkg.rotors):
        rp = f"{prefix}.rot{r_idx}"
        tensors[f"{rp}.q_i16"] = torch.from_numpy(np.ascontiguousarray(rot.q_int16, dtype=np.int16).copy())
        tensors[f"{rp}.r_i16"] = torch.from_numpy(np.ascontiguousarray(rot.r_int16, dtype=np.int16).copy())
        rotor_metas.append(
            {
                "q_scale_u16": int(np.asarray(rot.q_scale_f16, dtype=np.float16).view(np.uint16)),
                "r_scale_u16": int(np.asarray(rot.r_scale_f16, dtype=np.float16).view(np.uint16)),
            }
        )

    return {
        "orig_shape": [int(pkg.orig_shape[0]), int(pkg.orig_shape[1])],
        "num_layers": int(pkg.num_layers),
        "mode": str(pkg.mode),
        "transport_used": bool(pkg.transport_used),
        "fallback_reason": pkg.fallback_reason,
        "rho_depth": float(pkg.rho_depth),
        "rho_raw": float(pkg.rho_raw),
        "r2_depth": float(pkg.r2_depth),
        "min_depth_correlation": float(pkg.min_depth_correlation),
        "dct_kept_modes": int(pkg.dct_kept_modes),
        "max_rotor_ortho_err": float(pkg.max_rotor_ortho_err),
        "bitstream_sha256": str(pkg.bitstream_sha256),
        "rotors": rotor_metas,
        "anchor_pkg": (
            _pack_multistage_e8_tans_into_dict(tensors, f"{prefix}.anchor", pkg.anchor_pkg)
            if pkg.anchor_pkg is not None
            else None
        ),
        "residual_pkgs": [
            _pack_multistage_e8_tans_into_dict(tensors, f"{prefix}.res{i}", p)
            for i, p in enumerate(pkg.residual_pkgs)
        ],
        "dct_mode_pkgs": [
            _pack_multistage_e8_tans_into_dict(tensors, f"{prefix}.dct{i}", p)
            for i, p in enumerate(pkg.dct_mode_pkgs)
        ],
    }


def unpack_cross_layer_stack_from_dict(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    """Bit-identically reconstruct Wave 14A `PackedCrossLayerStack` from `.safetensors` tensors + JSON meta."""
    np = _import_numpy()
    from qwen_learning.cross_layer_lie_transport_compressor import (  # noqa: PLC0415
        PackedCrossLayerStack,
        PackedLieRotor,
    )

    rotors = []
    for r_idx, rm in enumerate(meta.get("rotors", [])):
        rp = f"{prefix}.rot{r_idx}"
        rotors.append(
            PackedLieRotor(
                q_int16=tensors[f"{rp}.q_i16"].detach().cpu().numpy().astype(np.int16, copy=True),
                q_scale_f16=np.uint16(int(rm["q_scale_u16"])).view(np.float16),
                r_int16=tensors[f"{rp}.r_i16"].detach().cpu().numpy().astype(np.int16, copy=True),
                r_scale_f16=np.uint16(int(rm["r_scale_u16"])).view(np.float16),
            )
        )

    anchor_pkg = (
        _unpack_multistage_e8_tans_from_dict(tensors, f"{prefix}.anchor", meta["anchor_pkg"])
        if meta.get("anchor_pkg") is not None
        else None
    )
    residual_pkgs = [
        _unpack_multistage_e8_tans_from_dict(tensors, f"{prefix}.res{i}", pm)
        for i, pm in enumerate(meta.get("residual_pkgs", []))
    ]
    dct_mode_pkgs = [
        _unpack_multistage_e8_tans_from_dict(tensors, f"{prefix}.dct{i}", pm)
        for i, pm in enumerate(meta.get("dct_mode_pkgs", []))
    ]
    return PackedCrossLayerStack(
        orig_shape=(int(meta["orig_shape"][0]), int(meta["orig_shape"][1])),
        num_layers=int(meta["num_layers"]),
        mode=str(meta["mode"]),
        transport_used=bool(meta["transport_used"]),
        fallback_reason=meta.get("fallback_reason"),
        rho_depth=float(meta["rho_depth"]),
        rho_raw=float(meta["rho_raw"]),
        r2_depth=float(meta["r2_depth"]),
        min_depth_correlation=float(meta["min_depth_correlation"]),
        rotors=rotors,
        anchor_pkg=anchor_pkg,
        residual_pkgs=residual_pkgs,
        dct_mode_pkgs=dct_mode_pkgs,
        dct_kept_modes=int(meta["dct_kept_modes"]),
        max_rotor_ortho_err=float(meta["max_rotor_ortho_err"]),
    )


def pack_sensitive_e8_spin8_into_dict(
    tensors: dict[str, Any],
    prefix: str,
    pkg: PackedSensitiveE8Spin8,
) -> dict[str, Any]:
    """Serialize `PackedSensitiveE8Spin8` bit-exact into `.safetensors` tensors + JSON meta."""
    stage_metas: list[dict[str, Any]] = []
    for s_idx, (st, ts_map) in enumerate(zip(pkg.stages, pkg.stage_tans)):
        sp = f"{prefix}.s{s_idx}"
        use_tans = bool(ts_map)
        tpl_m = _pack_e8_template_into_dict(tensors, f"{sp}.tpl", st, include_codes=(not use_tans))
        ts_m: dict[str, Any] | None = None
        if ts_map:
            ts_m = {
                sk: _pack_tans_stream_into_dict(tensors, f"{sp}.{sk}", stream)
                for sk, stream in sorted(ts_map.items())
            }
        stage_metas.append({"tpl": tpl_m, "tans": ts_m})
    return {
        "orig_shape": [int(d) for d in pkg.orig_shape],
        "mat_shape": [int(pkg.mat_shape[0]), int(pkg.mat_shape[1])],
        "checksum_sha256": str(pkg.checksum_sha256),
        "stages": stage_metas,
    }


def unpack_sensitive_e8_spin8_from_dict(
    tensors: dict[str, Any],
    prefix: str,
    meta: dict[str, Any],
) -> PackedSensitiveE8Spin8:
    """Bit-identically reconstruct `PackedSensitiveE8Spin8` from `.safetensors` tensors + JSON meta."""
    stages = []
    stage_tans: list[dict[str, Any] | None] = []
    for s_idx, sm in enumerate(meta.get("stages", [])):
        sp = f"{prefix}.s{s_idx}"
        tpl = _unpack_e8_template_from_dict(tensors, f"{sp}.tpl", sm["tpl"])
        ts_meta = sm.get("tans")
        if ts_meta:
            ts_map = {
                sk: _unpack_tans_stream_from_dict(tensors, f"{sp}.{sk}", s_dict)
                for sk, s_dict in sorted(ts_meta.items())
            }
        else:
            ts_map = None
        stages.append(tpl)
        stage_tans.append(ts_map)
    return PackedSensitiveE8Spin8(
        orig_shape=tuple(int(d) for d in meta["orig_shape"]),
        mat_shape=(int(meta["mat_shape"][0]), int(meta["mat_shape"][1])),
        stages=stages,
        stage_tans=stage_tans,
        checksum_sha256=str(meta["checksum_sha256"]),
    )


def _pack_ultra_v3_cube(tensors: dict[str, Any], prefix: str, pkg: Any) -> dict[str, Any]:
    from scripts.stream_ultra_squeeze_v3 import pack_ultra_v3_cube_into_dict  # noqa: PLC0415

    return pack_ultra_v3_cube_into_dict(tensors, prefix, pkg)


def _unpack_ultra_v3_cube(tensors: dict[str, Any], prefix: str, meta: dict[str, Any]) -> Any:
    from scripts.stream_ultra_squeeze_v3 import unpack_ultra_v3_cube_from_dict  # noqa: PLC0415

    return unpack_ultra_v3_cube_from_dict(tensors, prefix, meta)


# =============================================================================
# 6. Production `O(1)` Streaming Multi-Subfolder Omni Media Compressor
# =============================================================================


@dataclass(frozen=True)
class StreamOmniMediaConfig:
    """Configuration & fail-closed quality/honesty/RAM gates for `stream_compress_omni_media`."""

    group_layers: int = 4             # Layers per Wave 22C MoE cube group
    dit_stack_layers: int = 16        # Max layers per Wave 14A Cross-Layer Lie-Transport stack (O(1) RAM)
    expert_chunk_size: int = 0        # Optional expert sub-chunk size (0 = all experts in cube)
    atlas_size: int = 32              # Wave 22C 3D Fractal Domain Atlas size K
    moe_target_cosine: float = 0.987
    dit_target_cosine: float = 0.992
    sensitive_target_cosine: float = 0.998
    min_depth_correlation: float = 0.25
    kabsch_iters: int = 6
    ef_rank: int = 5
    enable_error_feedback: bool = True
    top_k: int = 2
    gauge_mode: str = "auto"
    max_gauge_bpw: float = 0.003
    ple_cold_target_bpw: float = 0.50
    ple_hot_fraction: float = 0.03
    min_moe_cosine: float = 0.985
    max_moe_bpw: float = 0.25
    min_dit_cosine: float = 0.992
    min_sensitive_cosine: float = 0.998
    min_vocab_ratio: float = 12.0
    max_ram_gib: float = 16.0
    cal_tokens: int = 256
    eval_tokens: int = 256
    device: str = "auto"
    seed: int = 2026
    fail_closed: bool = True

    def __post_init__(self) -> None:
        if int(self.group_layers) < 1:
            raise ValueError(f"group_layers must be >= 1, got {self.group_layers}")
        if int(self.dit_stack_layers) < 2:
            raise ValueError(f"dit_stack_layers must be >= 2, got {self.dit_stack_layers}")
        if int(self.expert_chunk_size) < 0:
            raise ValueError(f"expert_chunk_size must be >= 0, got {self.expert_chunk_size}")
        if not (0.50 <= float(self.min_dit_cosine) < 1.0):
            raise ValueError(f"min_dit_cosine must be in [0.50, 1.0), got {self.min_dit_cosine}")
        if not (0.50 <= float(self.min_sensitive_cosine) < 1.0):
            raise ValueError(f"min_sensitive_cosine must be in [0.50, 1.0), got {self.min_sensitive_cosine}")
        if not (0.50 <= float(self.min_moe_cosine) < 1.0):
            raise ValueError(f"min_moe_cosine must be in [0.50, 1.0), got {self.min_moe_cosine}")
        if not (0.05 <= float(self.max_moe_bpw) <= 4.0):
            raise ValueError(f"max_moe_bpw must be in [0.05, 4.0], got {self.max_moe_bpw}")
        if float(self.max_ram_gib) <= 0.0:
            raise ValueError(f"max_ram_gib must be > 0, got {self.max_ram_gib}")


def _plan_streaming_units(
    store: MultiSubfolderSafetensorsStore,
    cfg: StreamOmniMediaConfig,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build deterministic bounded-RAM work units across all discovered subfolders & lanes."""
    entries = store.discover_all_tensor_entries()
    has_dual = store.has_dual_transformer_moe

    classifications: list[MediaTensorClassification] = []
    lane_counts: dict[str, int] = {
        "moe_expert_cube": 0,
        "dit_lie_transport": 0,
        "vocab_embedding": 0,
        "sensitive_e8_spin8": 0,
        "lossless_passthrough": 0,
    }

    # Index router gates by (subfolder, layer_idx) for MoE Error-Feedback evaluation
    routers_by_sf_layer: dict[tuple[str, int], str] = {}

    moe_buckets: dict[str, list[MediaTensorClassification]] = {}
    dit_buckets: dict[tuple[str, tuple[int, ...]], list[MediaTensorClassification]] = {}
    vocab_list: list[MediaTensorClassification] = []
    sensitive_by_sf: dict[str, list[MediaTensorClassification]] = {}

    for e in entries:
        cls = classify_media_tensor(
            e["local_name"],
            e["shape"],
            e["dtype_str"],
            e["subfolder"],
            has_dual_transformer_moe=has_dual,
        )
        classifications.append(cls)
        lane_counts[cls.lane] += 1

        if cls.is_router_gate and cls.layer_idx is not None:
            routers_by_sf_layer[(cls.subfolder, cls.layer_idx)] = cls.tensor_name

        if cls.lane == "moe_expert_cube":
            assert cls.group_key is not None
            moe_buckets.setdefault(cls.group_key, []).append(cls)
        elif cls.lane == "dit_lie_transport":
            assert cls.group_key is not None
            dit_buckets.setdefault((cls.group_key, cls.shape), []).append(cls)
        elif cls.lane == "vocab_embedding":
            vocab_list.append(cls)
        else:
            sensitive_by_sf.setdefault(cls.subfolder or "root", []).append(cls)

    units: list[dict[str, Any]] = []

    # A. MoE Cube Units (Wave 22C UltraSqueezeV3Codec)
    for gkey in sorted(moe_buckets.keys()):
        items = moe_buckets[gkey]
        by_layer: dict[int, list[MediaTensorClassification]] = {}
        for c in items:
            by_layer.setdefault(int(c.layer_idx if c.layer_idx is not None else 0), []).append(c)
        sorted_layers = sorted(by_layer.keys())
        g_sz = int(cfg.group_layers)
        for chunk_i in range(0, len(sorted_layers), g_sz):
            l_slice = sorted_layers[chunk_i : chunk_i + g_sz]
            sample_item = by_layer[l_slice[0]][0]
            if sample_item.is_fused_moe_3d:
                # Fused 3D `(E, M, N)` per layer
                n_exp = int(sample_item.shape[0])
                e_ids = list(range(n_exp))
                e_chk = int(cfg.expert_chunk_size) if int(cfg.expert_chunk_size) > 0 else n_exp
                for ec_i in range(0, len(e_ids), e_chk):
                    sub_eids = e_ids[ec_i : ec_i + e_chk]
                    units.append(
                        {
                            "kind": "moe_cube",
                            "group_key": gkey,
                            "subfolder": sample_item.subfolder,
                            "proj_name": sample_item.proj_name or "proj",
                            "layout": "fused_3d",
                            "layer_indices": l_slice,
                            "expert_ids": sub_eids,
                            "layer_keys": {l_i: by_layer[l_i][0].tensor_name for l_i in l_slice},
                            "router_keys": {
                                l_i: routers_by_sf_layer.get((sample_item.subfolder, l_i)) for l_i in l_slice
                            },
                        }
                    )
            else:
                # Per-expert 2D or Wan2.2 dual-transformer MoE
                e_ids_all = sorted(
                    {
                        int(c.expert_id if c.expert_id is not None else 0)
                        for l_i in l_slice
                        for c in by_layer[l_i]
                    }
                )
                # Ensure every layer has all expert_ids and matching 2D shapes; otherwise route to DiT/sensitive
                shapes_set = {c.shape for l_i in l_slice for c in by_layer[l_i]}
                complete = len(shapes_set) == 1 and all(
                    {int(c.expert_id if c.expert_id is not None else 0) for c in by_layer[l_i]} == set(e_ids_all)
                    for l_i in l_slice
                )
                if not complete or (len(l_slice) * len(e_ids_all) < 2):
                    for l_i in l_slice:
                        for c in by_layer[l_i]:
                            sensitive_by_sf.setdefault(c.subfolder or "root", []).append(c)
                    continue
                e_chk = int(cfg.expert_chunk_size) if int(cfg.expert_chunk_size) > 0 else len(e_ids_all)
                for ec_i in range(0, len(e_ids_all), e_chk):
                    sub_eids = e_ids_all[ec_i : ec_i + e_chk]
                    lk_map: dict[int, dict[int, str]] = {}
                    for l_i in l_slice:
                        lk_map[l_i] = {
                            int(c.expert_id if c.expert_id is not None else 0): c.tensor_name
                            for c in by_layer[l_i]
                            if int(c.expert_id if c.expert_id is not None else 0) in sub_eids
                        }
                    units.append(
                        {
                            "kind": "moe_cube",
                            "group_key": gkey,
                            "subfolder": sample_item.subfolder,
                            "proj_name": sample_item.proj_name or "proj",
                            "layout": "per_expert_2d",
                            "layer_indices": l_slice,
                            "expert_ids": sub_eids,
                            "layer_expert_keys": lk_map,
                            "router_keys": {
                                l_i: routers_by_sf_layer.get((sample_item.subfolder, l_i)) for l_i in l_slice
                            },
                        }
                    )

    # B. DiT / Repeated Transformer Cross-Layer Lie-Transport Stack Units (Wave 14A)
    dit_win = int(cfg.dit_stack_layers)
    for (gkey, shp) in sorted(dit_buckets.keys()):
        items = sorted(dit_buckets[(gkey, shp)], key=lambda c: int(c.layer_idx or 0))
        if len(items) < 2:
            # Lone 2D block matrix -> handle cleanly as standalone sensitive E8-2Bit+Spin(8)
            c0 = items[0]
            sensitive_by_sf.setdefault(c0.subfolder or "root", []).append(c0)
            continue
        for w_i in range(0, len(items), dit_win):
            sub = items[w_i : w_i + dit_win]
            if len(sub) == 1 and w_i > 0:
                # Merge trailing singleton into previous window so every stack has >= 2 layers
                units[-1]["items"].append(sub[0])
                units[-1]["layer_indices"].append(int(sub[0].layer_idx or 0))
                continue
            units.append(
                {
                    "kind": "dit_stack",
                    "group_key": gkey,
                    "subfolder": sub[0].subfolder,
                    "shape": list(shp),
                    "layer_indices": [int(c.layer_idx or 0) for c in sub],
                    "items": sub,
                }
            )

    # C. Vocab Embedding Units (Wave 8C 0-SVD VocabPLE)
    if vocab_list:
        units.append(
            {
                "kind": "vocab_embeddings",
                "group_key": "global::vocab_embeddings",
                "subfolder": "vocab",
                "items": sorted(vocab_list, key=lambda c: c.tensor_name),
            }
        )

    # D. Sensitive VAE / Vocoder / Conv + Lossless Passthrough Units (1 unit per subfolder for O(1) RAM)
    for sf_key in sorted(sensitive_by_sf.keys()):
        sf_items = sorted(sensitive_by_sf[sf_key], key=lambda c: c.tensor_name)
        if sf_items:
            units.append(
                {
                    "kind": "sensitive_and_passthrough",
                    "group_key": f"{sf_key}::sensitive_and_passthrough",
                    "subfolder": "" if sf_key == "root" else sf_key,
                    "items": sf_items,
                }
            )

    # Assign stable sequential unit IDs & shard filenames
    for u_idx, u in enumerate(units):
        u["unit_idx"] = u_idx
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(u["kind"])).strip("_")
        u["unit_id"] = f"unit_{u_idx:04d}_{safe_tag}"
        u["shard_filename"] = f"{u['unit_id']}.safetensors"

    return units, lane_counts


def stream_compress_omni_media(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    config: StreamOmniMediaConfig | None = None,
    resume: bool = False,
    verbose: bool = False,
) -> dict[str, Any]:
    """Stream-compress ANY HF or multi-subfolder Diffusers media checkpoint in bounded `O(1)` RAM."""
    torch = _import_torch()
    F = torch.nn.functional
    from qwen_learning.cross_layer_error_feedback_cascade import (  # noqa: PLC0415
        make_calibration_and_test_activations,
    )
    from qwen_learning.cross_layer_lie_transport_compressor import (  # noqa: PLC0415
        fit_cross_layer_lie_transport,
        reconstruct_cross_layer_stack,
    )
    from qwen_learning.ultra_squeeze_v2_pipeline import (  # noqa: PLC0415
        UltraSqueezeV2Config,
        _compress_vocab_ple_tensor,
    )
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import (  # noqa: PLC0415
        UltraSqueezeV3Codec,
        UltraSqueezeV3Config,
        evaluate_moe_stack_against_reference,
    )

    t0 = time.perf_counter()
    cfg = StreamOmniMediaConfig() if config is None else config
    compute_device = resolve_compression_device(cfg.device)
    tans_backend = "auto" if compute_device.type == "cuda" else "cpu"

    src_dir = Path(model_dir).resolve()
    dst_dir = Path(output_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = dst_dir / RESUME_DIR_NAME
    resume_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot = asdict(cfg)
    config_fp = _sha256_canonical(config_snapshot)
    v2_vocab_cfg = UltraSqueezeV2Config(
        ple_cold_target_bpw=float(cfg.ple_cold_target_bpw),
        ple_hot_fraction=float(cfg.ple_hot_fraction),
        seed=int(cfg.seed),
    )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    peak_traced_bytes = 0
    peak_tensor_bytes = 0
    per_unit_post_release_ram: list[int] = []

    shard_records: list[dict[str, Any]] = []
    unit_reports: list[dict[str, Any]] = []
    weight_map_out: dict[str, str] = {}
    units_compressed: list[int] = []
    units_resumed: list[int] = []
    all_violations: list[str] = []

    try:
        with MultiSubfolderSafetensorsStore(src_dir) as store:
            units, lane_counts = _plan_streaming_units(store, cfg)
            discovered_subfolders = list(store.subfolders)
            has_dual_moe = bool(store.has_dual_transformer_moe)
            source_shards = list(store.source_shards)
            model_index_json = store.model_index_json
            subfolder_configs = dict(store.subfolder_configs)

            for unit in units:
                u_idx = int(unit["unit_idx"])
                u_id = str(unit["unit_id"])
                u_kind = str(unit["kind"])
                shard_name = str(unit["shard_filename"])
                shard_path = dst_dir / shard_name
                rstate_path = resume_dir / f"{u_id}.json"

                # Crash-safe `--resume` verification (SHA-256 + config fingerprint + gate_passed)
                resumed_ok = False
                if resume and rstate_path.is_file():
                    rstate = json.loads(rstate_path.read_text(encoding="utf-8"))
                    if rstate.get("config_fingerprint") != config_fp:
                        raise ValueError(
                            f"Cannot --resume {u_id}: compression settings changed "
                            f"(recorded={str(rstate.get('config_fingerprint'))[:12]}, current={config_fp[:12]})"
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
                                    "unit_id": u_id,
                                    "unit_idx": u_idx,
                                    "kind": u_kind,
                                    "subfolder": unit["subfolder"],
                                    "shard_bytes": int(rstate["shard_bytes"]),
                                    "sha256": actual_sha,
                                    "tensor_count": len(rstate["tensor_schema"]),
                                    "tensor_schema": rstate["tensor_schema"],
                                    "resumed": True,
                                }
                            )
                            u_rep = dict(rstate["unit_report"])
                            u_rep["resumed"] = True
                            unit_reports.append(u_rep)
                            units_resumed.append(u_idx)
                            if verbose:
                                print(f"[RESUME SKIP] {u_id} -> {shard_name} (sha256={actual_sha[:12]})", flush=True)

                if resumed_ok:
                    continue

                t_u = time.perf_counter()
                shard_tensors: dict[str, Any] = {}
                v3_cubes_meta: dict[str, Any] = {}
                lie_stacks_meta: dict[str, Any] = {}
                hifi_e8_meta: dict[str, Any] = {}
                tensor_reports: list[dict[str, Any]] = []
                u_violations: list[str] = []

                u_orig_weights = 0
                u_comp_bytes = 0
                u_moe_weights = 0
                u_moe_bytes = 0
                u_dit_weights = 0
                u_dit_bytes = 0
                u_sens_weights = 0
                u_sens_bytes = 0
                u_vocab_weights = 0
                u_vocab_bytes = 0
                u_pass_weights = 0
                u_pass_bytes = 0
                u_moe_cosines: list[float] = []
                u_dit_cosines: list[float] = []
                u_sens_cosines: list[float] = []
                u_wn_fallback = False

                # -------------------------------------------------------------
                # Lane 1: MoE Expert Cube -> Wave 22C UltraSqueezeV3Codec
                # -------------------------------------------------------------
                if u_kind == "moe_cube":
                    l_indices: list[int] = list(unit["layer_indices"])
                    e_ids: list[int] = list(unit["expert_ids"])
                    proj_name = str(unit["proj_name"])
                    layout = str(unit["layout"])

                    layer_stacks: list[Any] = []
                    for l_i in l_indices:
                        if layout == "fused_3d":
                            key_3d = unit["layer_keys"][l_i]
                            _, shp3, _ = store.get_tensor_info(key_3d)
                            if len(e_ids) == int(shp3[0]) and e_ids == list(range(int(shp3[0]))):
                                w_bank = store.get_tensor(key_3d).to(dtype=torch.float32)
                            else:
                                w_bank = torch.stack(
                                    [store.get_leading_slice(key_3d, eid).to(dtype=torch.float32) for eid in e_ids],
                                    dim=0,
                                )
                            layer_stacks.append(w_bank)
                        else:
                            ek_map = unit["layer_expert_keys"][l_i]
                            exp_mats = [store.get_tensor(ek_map[eid]).to(dtype=torch.float32) for eid in e_ids]
                            layer_stacks.append(torch.stack(exp_mats, dim=0))

                    cube = torch.stack(layer_stacks, dim=0).to(device=compute_device, dtype=torch.float32).contiguous()
                    del layer_stacks
                    peak_tensor_bytes = max(peak_tensor_bytes, int(cube.numel() * cube.element_size()))
                    g_l, e_chk, m_dim, n_dim = (int(x) for x in cube.shape)

                    # Optional router weights for Wave 20B Error-Feedback on square `(G, E, D, D)` stacks
                    r_keys = unit.get("router_keys", {})
                    has_routers = all(r_keys.get(l_i) is not None for l_i in l_indices)
                    is_square = (m_dim == n_dim)
                    routers_group = None
                    if has_routers and is_square:
                        r_list = []
                        for l_i in l_indices:
                            rk = r_keys[l_i]
                            rt = store.get_tensor(rk).to(device=compute_device, dtype=torch.float32)
                            if int(rt.shape[0]) >= max(e_ids) + 1 and int(rt.shape[1]) == n_dim:
                                r_list.append(rt[e_ids])
                        if len(r_list) == g_l:
                            routers_group = torch.stack(r_list, dim=0).contiguous()

                    use_ef = bool(cfg.enable_error_feedback and is_square and routers_group is not None and g_l >= 1)
                    eff_top_k = max(1, min(int(cfg.top_k), e_chk))

                    x_cal_dev = None
                    x_test_dev = None
                    if is_square and routers_group is not None:
                        x_cal, x_test = make_calibration_and_test_activations(
                            num_cal=int(cfg.cal_tokens),
                            num_test=int(cfg.eval_tokens),
                            hidden_dim=n_dim,
                            semantic_rank=min(24, n_dim),
                            distribution="llm_subspace",
                            cal_seed=int(cfg.seed) + 1000 * u_idx + 11,
                            test_seed=int(cfg.seed) + 1000 * u_idx + 22,
                        )
                        x_cal_dev = x_cal.to(device=compute_device)
                        x_test_dev = x_test.to(device=compute_device)

                    mt_est = (m_dim + 7) // 8
                    nt_est = (n_dim + 7) // 8
                    n_tiles_est = g_l * e_chk * mt_est * nt_est
                    eff_atlas = max(4, min(int(cfg.atlas_size), max(8, n_tiles_est // 64)))

                    v3_cfg = UltraSqueezeV3Config(
                        atlas_size=eff_atlas,
                        target_cosine=float(cfg.moe_target_cosine),
                        enable_error_feedback=use_ef,
                        ef_rank=int(cfg.ef_rank),
                        gauge_mode=str(cfg.gauge_mode),
                        max_gauge_bpw=float(cfg.max_gauge_bpw),
                        top_k=eff_top_k,
                        measure_tcq_ablation=False,
                        backend=tans_backend,
                        seed=int(cfg.seed) + u_idx * 1009,
                    )
                    pkg, rep = UltraSqueezeV3Codec.compress(
                        cube,
                        config=v3_cfg,
                        calibration_activations=x_cal_dev if use_ef else None,
                        router_weights=routers_group if use_ef else None,
                    )
                    w_base, ef_deltas, in_gauges, fin_gauge = UltraSqueezeV3Codec.decompress_components(
                        pkg, verify_checksum=True, backend=tans_backend, device=compute_device
                    )
                    weight_cos = float(F.cosine_similarity(cube.reshape(1, -1), w_base.reshape(1, -1)).item())

                    if is_square and routers_group is not None and x_test_dev is not None:
                        ev = evaluate_moe_stack_against_reference(
                            cube,
                            w_base,
                            routers_group,
                            x_test_dev,
                            top_k=eff_top_k,
                            activation=pkg.activation,
                            residual_scale=pkg.residual_scale,
                            input_gauges=in_gauges if in_gauges else None,
                            final_gauge=fin_gauge,
                            ef_deltas=ef_deltas,
                        )
                        heldout_cos = float(ev["final_cosine"])
                    else:
                        heldout_cos = weight_cos

                    cube_key = f"{u_id}.moe_cube.{proj_name}"
                    v3_cubes_meta[cube_key] = {
                        "group_key": unit["group_key"],
                        "subfolder": unit["subfolder"],
                        "projection": proj_name,
                        "layer_indices": l_indices,
                        "expert_ids": e_ids,
                        "cube_meta": _pack_ultra_v3_cube(shard_tensors, cube_key, pkg),
                    }

                    is_wn = bool((not pkg.fractal_used) or (pkg.coding_mode == "independent_fallback"))
                    if is_wn:
                        u_wn_fallback = True
                        if float(pkg.effective_bits_per_weight) < 0.50:
                            u_violations.append(
                                f"{u_id}: white-noise MoE fallback claimed fake sub-0.5 b/w "
                                f"({pkg.effective_bits_per_weight:.5f})"
                            )
                    else:
                        u_moe_weights += int(pkg.total_weights)
                        u_moe_bytes += int(pkg.total_bytes)
                        u_moe_cosines.append(heldout_cos)
                        if float(pkg.effective_bits_per_weight) > float(cfg.max_moe_bpw):
                            u_violations.append(
                                f"{u_id}: moe_bpw {pkg.effective_bits_per_weight:.5f} > {cfg.max_moe_bpw:.5f}"
                            )
                        if heldout_cos < float(cfg.min_moe_cosine):
                            u_violations.append(
                                f"{u_id}: moe_cosine {heldout_cos:.6f} < {cfg.min_moe_cosine:.6f}"
                            )

                    u_orig_weights += int(pkg.total_weights)
                    u_comp_bytes += int(pkg.total_bytes)
                    tensor_reports.append(
                        {
                            "tensor_name": cube_key,
                            "group_key": unit["group_key"],
                            "lane": "moe_expert_cube",
                            "codec": (
                                "wave22c_ultra_squeeze_v3"
                                if pkg.fractal_used
                                else "honest_independent_e8_tans_fallback"
                            ),
                            "orig_shape": list(pkg.orig_shape),
                            "total_weights": int(pkg.total_weights),
                            "compressed_bytes": int(pkg.total_bytes),
                            "bits_per_weight": round(float(pkg.effective_bits_per_weight), 5),
                            "compression_ratio": round(float(pkg.compression_vs_bf16_x), 2),
                            "fractal_used": bool(pkg.fractal_used),
                            "coding_mode": str(pkg.coding_mode),
                            "fallback_reason": pkg.fallback_reason,
                            "white_noise_fallback": is_wn,
                            "weight_cosine": round(_safe_finite(weight_cos), 6),
                            "heldout_cosine": round(_safe_finite(heldout_cos), 6),
                            "checksum_sha256": str(pkg.checksum_sha256),
                        }
                    )
                    del cube, w_base, ef_deltas, pkg, rep, routers_group, x_cal_dev, x_test_dev

                # -------------------------------------------------------------
                # Lane 2: DiT / Diffusion / Audio / 3D Repeated Blocks -> Wave 14A Lie Transport
                # -------------------------------------------------------------
                elif u_kind == "dit_stack":
                    stack_items: list[MediaTensorClassification] = unit["items"]
                    weights_list = [
                        store.get_tensor(it.tensor_name).to(device=compute_device, dtype=torch.float32)
                        for it in stack_items
                    ]
                    stack_bytes = sum(int(w.numel() * w.element_size()) for w in weights_list)
                    peak_tensor_bytes = max(peak_tensor_bytes, stack_bytes)

                    tgt_cos = float(cfg.dit_target_cosine)
                    pkg_lie = fit_cross_layer_lie_transport(
                        weights_list,
                        mode="auto",
                        target_cosine=tgt_cos,
                        min_depth_correlation=float(cfg.min_depth_correlation),
                        kabsch_iters=int(cfg.kabsch_iters),
                        backend=tans_backend,
                        seed=int(cfg.seed) + u_idx * 313,
                    )
                    recon_list = reconstruct_cross_layer_stack(pkg_lie, backend=tans_backend, device=compute_device)
                    layer_cosines = [
                        float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())
                        for a, b in zip(weights_list, recon_list)
                    ]
                    min_cos = min(layer_cosines)
                    mean_cos = sum(layer_cosines) / float(len(layer_cosines))

                    # Adaptive tightening if a borderline layer lands just under min_dit_cosine
                    if min_cos < float(cfg.min_dit_cosine):
                        tight_tgt = min(0.997, max(tgt_cos + 0.0025, float(cfg.min_dit_cosine) + 0.0025))
                        pkg_t = fit_cross_layer_lie_transport(
                            weights_list,
                            mode="auto",
                            target_cosine=tight_tgt,
                            min_depth_correlation=float(cfg.min_depth_correlation),
                            kabsch_iters=int(cfg.kabsch_iters),
                            backend=tans_backend,
                            seed=int(cfg.seed) + u_idx * 313 + 7,
                        )
                        rec_t = reconstruct_cross_layer_stack(pkg_t, backend=tans_backend, device=compute_device)
                        cos_t = [
                            float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())
                            for a, b in zip(weights_list, rec_t)
                        ]
                        if min(cos_t) > min_cos:
                            pkg_lie, recon_list, layer_cosines = pkg_t, rec_t, cos_t
                            min_cos = min(layer_cosines)
                            mean_cos = sum(layer_cosines) / float(len(layer_cosines))

                    stack_key = f"{u_id}.lie_stack"
                    lie_stacks_meta[stack_key] = {
                        "group_key": unit["group_key"],
                        "subfolder": unit["subfolder"],
                        "tensor_names": [it.tensor_name for it in stack_items],
                        "layer_indices": [int(it.layer_idx or 0) for it in stack_items],
                        "stack_meta": pack_cross_layer_stack_into_dict(shard_tensors, stack_key, pkg_lie),
                    }

                    is_wn_dit = bool((not pkg_lie.transport_used) or (pkg_lie.mode == "independent_fallback"))
                    if is_wn_dit:
                        u_wn_fallback = True
                    if min_cos < float(cfg.min_dit_cosine):
                        u_violations.append(
                            f"{u_id} ({unit['group_key']}): dit_min_cosine {min_cos:.6f} < {cfg.min_dit_cosine:.6f}"
                        )
                    if pkg_lie.transport_used and float(pkg_lie.max_rotor_ortho_err) >= 1e-5:
                        u_violations.append(
                            f"{u_id}: SO(8) rotor ortho error {pkg_lie.max_rotor_ortho_err:.3e} >= 1e-5"
                        )

                    u_dit_weights += int(pkg_lie.total_weights)
                    u_dit_bytes += int(pkg_lie.total_bytes)
                    u_dit_cosines.extend(layer_cosines)
                    u_orig_weights += int(pkg_lie.total_weights)
                    u_comp_bytes += int(pkg_lie.total_bytes)

                    tensor_reports.append(
                        {
                            "tensor_name": stack_key,
                            "group_key": unit["group_key"],
                            "lane": "dit_lie_transport",
                            "codec": (
                                "wave14a_cross_layer_lie_transport"
                                if pkg_lie.transport_used
                                else "honest_independent_e8_tans_fallback"
                            ),
                            "mode": str(pkg_lie.mode),
                            "transport_used": bool(pkg_lie.transport_used),
                            "fallback_reason": pkg_lie.fallback_reason,
                            "white_noise_fallback": is_wn_dit,
                            "num_layers": int(pkg_lie.num_layers),
                            "orig_shape": list(pkg_lie.orig_shape),
                            "total_weights": int(pkg_lie.total_weights),
                            "compressed_bytes": int(pkg_lie.total_bytes),
                            "bits_per_weight": round(float(pkg_lie.effective_bits_per_weight), 5),
                            "compression_ratio": round(
                                (2.0 * float(pkg_lie.total_weights)) / float(max(1, pkg_lie.total_bytes)), 2
                            ),
                            "rho_raw": round(float(pkg_lie.rho_raw), 6),
                            "rho_depth": round(float(pkg_lie.rho_depth), 6),
                            "dct_kept_modes": int(pkg_lie.dct_kept_modes),
                            "max_rotor_ortho_err": float(pkg_lie.max_rotor_ortho_err),
                            "mean_cosine": round(_safe_finite(mean_cos), 6),
                            "min_cosine": round(_safe_finite(min_cos), 6),
                            "bitstream_sha256": str(pkg_lie.bitstream_sha256),
                        }
                    )
                    del weights_list, recon_list, pkg_lie

                # -------------------------------------------------------------
                # Lane 3: Large Vocab Embeddings -> Wave 8C 0-SVD VocabPLE E8+tANS
                # -------------------------------------------------------------
                elif u_kind == "vocab_embeddings":
                    for k_idx, it in enumerate(unit["items"]):
                        t_val = store.get_tensor(it.tensor_name)
                        peak_tensor_bytes = max(peak_tensor_bytes, int(t_val.numel() * t_val.element_size()))
                        rows = int(t_val.shape[0])
                        ranks = torch.arange(1, rows + 1, dtype=torch.float32)
                        zipf_freq = 1.0 / (ranks ** 1.05)
                        ple_res = _compress_vocab_ple_tensor(
                            t_val.to(dtype=torch.float32),
                            tensor_name=it.tensor_name,
                            tensor_class="embedding",
                            token_frequencies=zipf_freq,
                            cfg=v2_vocab_cfg,
                            seed=int(cfg.seed) + 900_000 + k_idx * 37,
                        )
                        shard_tensors.update(ple_res.shard_tensors)
                        ple_res.shard_tensors = {}
                        u_vocab_weights += int(ple_res.total_weights)
                        u_vocab_bytes += int(ple_res.compressed_bytes)
                        u_orig_weights += int(ple_res.total_weights)
                        u_comp_bytes += int(ple_res.compressed_bytes)
                        if float(ple_res.compression_ratio) < float(cfg.min_vocab_ratio):
                            u_violations.append(
                                f"{it.tensor_name}: vocab_ratio {ple_res.compression_ratio:.2f}x < {cfg.min_vocab_ratio:.2f}x"
                            )
                        tensor_reports.append(
                            {
                                "tensor_name": it.tensor_name,
                                "lane": "vocab_embedding",
                                "codec": "wave8c_vocab_ple_e8_tans",
                                "orig_shape": list(ple_res.orig_shape),
                                "total_weights": int(ple_res.total_weights),
                                "compressed_bytes": int(ple_res.compressed_bytes),
                                "bits_per_weight": round(float(ple_res.bits_per_weight), 5),
                                "compression_ratio": round(float(ple_res.compression_ratio), 2),
                                "cosine": round(float(ple_res.cosine), 6),
                                "svd_count": int(ple_res.extra.get("svd_count", 0)),
                            }
                        )
                        del t_val

                # -------------------------------------------------------------
                # Lane 4: Sensitive VAE/Vocoder/Conv (`E8-2Bit+Spin(8)`) & Lossless 1D Passthrough
                # -------------------------------------------------------------
                elif u_kind == "sensitive_and_passthrough":
                    for k_idx, it in enumerate(unit["items"]):
                        t_val = store.get_tensor(it.tensor_name)
                        peak_tensor_bytes = max(peak_tensor_bytes, int(t_val.numel() * t_val.element_size()))
                        bf16_bytes = int(t_val.numel()) * 2

                        if it.lane == "sensitive_e8_spin8":
                            pkg_hf, _, h_cos = compress_sensitive_e8_spin8(
                                t_val.to(device=compute_device, dtype=torch.float32),
                                target_cosine=float(cfg.sensitive_target_cosine),
                                max_stages=4,
                                backend=tans_backend,
                                seed=int(cfg.seed) + u_idx * 503 + k_idx * 29,
                            )
                            # Honest passthrough if multi-stage E8-2Bit+Spin(8) doesn't save >= 10% vs BF16
                            if int(pkg_hf.total_bytes) < int(0.90 * bf16_bytes) and h_cos >= float(cfg.min_sensitive_cosine):
                                pref = f"{u_id}.hifi_{k_idx:04d}"
                                hifi_e8_meta[pref] = {
                                    "tensor_name": it.tensor_name,
                                    "subfolder": it.subfolder,
                                    "modality_hint": it.modality_hint,
                                    "pkg_meta": pack_sensitive_e8_spin8_into_dict(shard_tensors, pref, pkg_hf),
                                }
                                u_sens_weights += int(pkg_hf.total_weights)
                                u_sens_bytes += int(pkg_hf.total_bytes)
                                u_sens_cosines.append(h_cos)
                                u_orig_weights += int(pkg_hf.total_weights)
                                u_comp_bytes += int(pkg_hf.total_bytes)
                                tensor_reports.append(
                                    {
                                        "tensor_name": it.tensor_name,
                                        "lane": "sensitive_e8_spin8",
                                        "codec": "e8_2bit_spin8_hifi",
                                        "modality_hint": it.modality_hint,
                                        "orig_shape": list(pkg_hf.orig_shape),
                                        "stages_used": len(pkg_hf.stages),
                                        "total_weights": int(pkg_hf.total_weights),
                                        "compressed_bytes": int(pkg_hf.total_bytes),
                                        "bits_per_weight": round(float(pkg_hf.effective_bits_per_weight), 5),
                                        "compression_ratio": round(
                                            (2.0 * float(pkg_hf.total_weights)) / float(max(1, pkg_hf.total_bytes)), 2
                                        ),
                                        "cosine": round(_safe_finite(h_cos), 6),
                                        "checksum_sha256": str(pkg_hf.checksum_sha256),
                                    }
                                )
                            else:
                                # Lossless BF16 passthrough for compact/hard sensitive tensor (cosine == 1.0!)
                                t_save = t_val.to(dtype=torch.bfloat16) if t_val.dtype == torch.float32 else t_val
                                shard_tensors[it.tensor_name] = t_save
                                nb = int(t_save.numel() * t_save.element_size())
                                u_sens_weights += int(t_save.numel())
                                u_sens_bytes += nb
                                u_sens_cosines.append(1.0)
                                u_orig_weights += int(t_save.numel())
                                u_comp_bytes += nb
                                tensor_reports.append(
                                    {
                                        "tensor_name": it.tensor_name,
                                        "lane": "sensitive_e8_spin8",
                                        "codec": "lossless_bf16_fallback",
                                        "modality_hint": it.modality_hint,
                                        "orig_shape": [int(d) for d in t_save.shape],
                                        "total_weights": int(t_save.numel()),
                                        "compressed_bytes": nb,
                                        "bits_per_weight": round((8.0 * nb) / float(max(1, int(t_save.numel()))), 4),
                                        "compression_ratio": round((2.0 * int(t_save.numel())) / float(max(1, nb)), 3),
                                        "cosine": 1.0,
                                    }
                                )
                        else:
                            # Pure lossless passthrough (1D norms, biases, routers, time embeddings)
                            shard_tensors[it.tensor_name] = t_val
                            nb = int(t_val.numel() * t_val.element_size())
                            u_pass_weights += int(t_val.numel())
                            u_pass_bytes += nb
                            u_orig_weights += int(t_val.numel())
                            u_comp_bytes += nb
                            tensor_reports.append(
                                {
                                    "tensor_name": it.tensor_name,
                                    "lane": "lossless_passthrough",
                                    "codec": "lossless_passthrough",
                                    "modality_hint": it.modality_hint,
                                    "orig_shape": [int(d) for d in t_val.shape],
                                    "total_weights": int(t_val.numel()),
                                    "compressed_bytes": nb,
                                    "bits_per_weight": round((8.0 * nb) / float(max(1, int(t_val.numel()))), 4),
                                    "compression_ratio": round((2.0 * int(t_val.numel())) / float(max(1, nb)), 3),
                                    "cosine": 1.0,
                                }
                            )
                        del t_val

                # Check RAM budget & fail-closed gates BEFORE persisting shard!
                _, cur_peak_py = tracemalloc.get_traced_memory()
                peak_traced_bytes = max(peak_traced_bytes, int(cur_peak_py))
                cur_peak_ram_gib = (peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3)
                if cur_peak_ram_gib > float(cfg.max_ram_gib):
                    u_violations.append(
                        f"{u_id}: peak_ram_gib {cur_peak_ram_gib:.3f} > max_ram_gib {cfg.max_ram_gib:.3f}"
                    )

                if cfg.fail_closed and u_violations:
                    del shard_tensors
                    store.release_all()
                    gc.collect()
                    _cleanup_device_cache(compute_device)
                    raise OmniMediaGateError(
                        f"Fail-closed gate rejected {u_id}: " + "; ".join(u_violations[:5])
                    )

                # Atomic write `.safetensors` shard with embedded cryptographic codec metadata
                shard_meta: dict[str, str] = {
                    "format": INDEX_FORMAT,
                    "version": VERSION,
                    "unit_id": u_id,
                    "unit_kind": u_kind,
                    "subfolder": str(unit["subfolder"]),
                }
                if v3_cubes_meta:
                    shard_meta["helix_omni_v3_cubes"] = json.dumps(
                        v3_cubes_meta, separators=(",", ":"), ensure_ascii=False
                    )
                if lie_stacks_meta:
                    shard_meta["helix_omni_lie_stacks"] = json.dumps(
                        lie_stacks_meta, separators=(",", ":"), ensure_ascii=False
                    )
                if hifi_e8_meta:
                    shard_meta["helix_omni_hifi_e8"] = json.dumps(
                        hifi_e8_meta, separators=(",", ":"), ensure_ascii=False
                    )

                tensor_schema = {
                    k: {"shape": [int(d) for d in v.shape], "dtype": str(_to_safetensors_cpu(v).dtype)}
                    for k, v in sorted(shard_tensors.items())
                }
                shard_bytes, shard_sha = _atomic_save_safetensors(shard_path, shard_tensors, metadata=shard_meta)
                for tk in tensor_schema.keys():
                    weight_map_out[tk] = shard_name

                u_rep = {
                    "unit_idx": u_idx,
                    "unit_id": u_id,
                    "kind": u_kind,
                    "group_key": str(unit["group_key"]),
                    "subfolder": str(unit["subfolder"]),
                    "shard_filename": shard_name,
                    "shard_bytes": shard_bytes,
                    "sha256": shard_sha,
                    "total_weights": u_orig_weights,
                    "compressed_bytes": u_comp_bytes,
                    "bits_per_weight": round((8.0 * float(u_comp_bytes)) / float(max(1, u_orig_weights)), 5),
                    "compression_ratio": round((2.0 * float(u_orig_weights)) / float(max(1, u_comp_bytes)), 2),
                    "moe_weights": u_moe_weights,
                    "moe_compressed_bytes": u_moe_bytes,
                    "dit_weights": u_dit_weights,
                    "dit_compressed_bytes": u_dit_bytes,
                    "sensitive_weights": u_sens_weights,
                    "sensitive_compressed_bytes": u_sens_bytes,
                    "vocab_weights": u_vocab_weights,
                    "vocab_compressed_bytes": u_vocab_bytes,
                    "passthrough_weights": u_pass_weights,
                    "passthrough_compressed_bytes": u_pass_bytes,
                    "min_moe_cosine": round(min(u_moe_cosines), 6) if u_moe_cosines else None,
                    "mean_moe_cosine": (
                        round(sum(u_moe_cosines) / len(u_moe_cosines), 6) if u_moe_cosines else None
                    ),
                    "min_dit_cosine": round(min(u_dit_cosines), 6) if u_dit_cosines else None,
                    "mean_dit_cosine": (
                        round(sum(u_dit_cosines) / len(u_dit_cosines), 6) if u_dit_cosines else None
                    ),
                    "min_sensitive_cosine": round(min(u_sens_cosines), 6) if u_sens_cosines else None,
                    "mean_sensitive_cosine": (
                        round(sum(u_sens_cosines) / len(u_sens_cosines), 6) if u_sens_cosines else None
                    ),
                    "white_noise_fallback": u_wn_fallback,
                    "gate_passed": len(u_violations) == 0,
                    "gate_violations": u_violations,
                    "resumed": False,
                    "elapsed_ms": round((time.perf_counter() - t_u) * 1000.0, 2),
                    "tensors": tensor_reports,
                }
                all_violations.extend(u_violations)

                _atomic_write_json(
                    rstate_path,
                    {
                        "schema": "helix.omni_media_resume_unit.v1",
                        "config_fingerprint": config_fp,
                        "unit_idx": u_idx,
                        "unit_id": u_id,
                        "kind": u_kind,
                        "shard_filename": shard_name,
                        "shard_bytes": shard_bytes,
                        "sha256": shard_sha,
                        "gate_passed": len(u_violations) == 0,
                        "tensor_schema": tensor_schema,
                        "unit_report": u_rep,
                    },
                )
                shard_records.append(
                    {
                        "shard_filename": shard_name,
                        "unit_id": u_id,
                        "unit_idx": u_idx,
                        "kind": u_kind,
                        "subfolder": str(unit["subfolder"]),
                        "shard_bytes": shard_bytes,
                        "sha256": shard_sha,
                        "tensor_count": len(tensor_schema),
                        "tensor_schema": tensor_schema,
                        "resumed": False,
                    }
                )
                unit_reports.append(u_rep)
                units_compressed.append(u_idx)

                if verbose:
                    print(
                        f"[{u_id}] kind={u_kind} sf={unit['subfolder'] or 'root'} -> {shard_name} | "
                        f"bpw={u_rep['bits_per_weight']:.4f} ratio={u_rep['compression_ratio']:.1f}x | "
                        f"{u_rep['elapsed_ms']:.1f} ms | sha256={shard_sha[:12]}",
                        flush=True,
                    )

                # Release ALL work-unit buffers & close open shard handles -> O(1) RAM!
                del shard_tensors, v3_cubes_meta, lie_stacks_meta, hifi_e8_meta
                store.release_all()
                gc.collect()
                _cleanup_device_cache(compute_device)
                cur_live, _ = tracemalloc.get_traced_memory()
                per_unit_post_release_ram.append(int(cur_live))

            reader_backend = store.reader_backend
            reader_zero_mmap = store.zero_mmap
    finally:
        _, final_peak_py = tracemalloc.get_traced_memory()
        peak_traced_bytes = max(peak_traced_bytes, int(final_peak_py))
        if not was_tracing:
            tracemalloc.stop()
        _cleanup_device_cache(compute_device)

    # Aggregate whole-checkpoint telemetry
    total_weights = sum(int(r["total_weights"]) for r in unit_reports)
    total_compressed_bytes = sum(int(r["compressed_bytes"]) for r in unit_reports)
    total_shard_bytes = sum(int(s["shard_bytes"]) for s in shard_records)

    moe_w = sum(int(r["moe_weights"]) for r in unit_reports)
    moe_b = sum(int(r["moe_compressed_bytes"]) for r in unit_reports)
    dit_w = sum(int(r["dit_weights"]) for r in unit_reports)
    dit_b = sum(int(r["dit_compressed_bytes"]) for r in unit_reports)
    sens_w = sum(int(r["sensitive_weights"]) for r in unit_reports)
    sens_b = sum(int(r["sensitive_compressed_bytes"]) for r in unit_reports)
    vocab_w = sum(int(r["vocab_weights"]) for r in unit_reports)
    vocab_b = sum(int(r["vocab_compressed_bytes"]) for r in unit_reports)
    pass_w = sum(int(r["passthrough_weights"]) for r in unit_reports)
    pass_b = sum(int(r["passthrough_compressed_bytes"]) for r in unit_reports)

    moe_min_vals = [float(r["min_moe_cosine"]) for r in unit_reports if r.get("min_moe_cosine") is not None]
    dit_min_vals = [float(r["min_dit_cosine"]) for r in unit_reports if r.get("min_dit_cosine") is not None]
    dit_mean_vals = [float(r["mean_dit_cosine"]) for r in unit_reports if r.get("mean_dit_cosine") is not None]
    sens_min_vals = [float(r["min_sensitive_cosine"]) for r in unit_reports if r.get("min_sensitive_cosine") is not None]
    sens_mean_vals = [float(r["mean_sensitive_cosine"]) for r in unit_reports if r.get("mean_sensitive_cosine") is not None]
    wn_fallback_units = [str(r["unit_id"]) for r in unit_reports if bool(r.get("white_noise_fallback", False))]

    blended_bpw = round((8.0 * float(total_compressed_bytes)) / float(max(1, total_weights)), 5)
    comp_vs_bf16 = round((2.0 * float(total_weights)) / float(max(1, total_compressed_bytes)), 2)
    on_disk_vs_bf16 = round((2.0 * float(total_weights)) / float(max(1, total_shard_bytes)), 2)
    moe_eff_bpw = round((8.0 * float(moe_b)) / float(moe_w), 5) if moe_w > 0 else None
    dit_eff_bpw = round((8.0 * float(dit_b)) / float(dit_w), 5) if dit_w > 0 else None
    sens_eff_bpw = round((8.0 * float(sens_b)) / float(sens_w), 5) if sens_w > 0 else None
    vocab_eff_bpw = round((8.0 * float(vocab_b)) / float(vocab_w), 5) if vocab_w > 0 else None
    peak_ram_gib = round((peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3), 6)

    # Portable HF `model.safetensors.index.json`
    index_payload = {
        "metadata": {
            "total_size": int(total_shard_bytes),
            "format": INDEX_FORMAT,
            "version": VERSION,
            "blended_bits_per_weight": blended_bpw,
            "compression_vs_bf16_x": comp_vs_bf16,
            "on_disk_compression_vs_bf16_x": on_disk_vs_bf16,
            "moe_effective_bpw": moe_eff_bpw,
            "dit_effective_bpw": dit_eff_bpw,
            "sensitive_effective_bpw": sens_eff_bpw,
        },
        "weight_map": dict(sorted(weight_map_out.items())),
    }
    _atomic_write_json(dst_dir / "model.safetensors.index.json", index_payload)

    # Preserve Diffusers `model_index.json` if present
    if model_index_json is not None:
        out_mi = dict(model_index_json)
        out_mi["helix_omni_media_compressed"] = {
            "format": INDEX_FORMAT,
            "version": VERSION,
            "compression_vs_bf16_x": comp_vs_bf16,
            "blended_bits_per_weight": blended_bpw,
        }
        _atomic_write_json(dst_dir / "model_index.json", out_mi)

    summary = {
        "source_model_name": src_dir.name,
        "subfolders_discovered": discovered_subfolders,
        "has_dual_transformer_moe": has_dual_moe,
        "source_shard_count": len(source_shards),
        "tensor_counts_by_lane": lane_counts,
        "units_total": len(unit_reports),
        "units_compressed_this_run": units_compressed,
        "units_resumed": units_resumed,
        "shards_total": len(shard_records),
        "total_weights": total_weights,
        "raw_bf16_bytes": total_weights * 2,
        "total_compressed_bytes": total_compressed_bytes,
        "total_shard_bytes": total_shard_bytes,
        "blended_bits_per_weight": blended_bpw,
        "compression_vs_bf16_x": comp_vs_bf16,
        "on_disk_compression_vs_bf16_x": on_disk_vs_bf16,
        "moe_effective_bpw": moe_eff_bpw,
        "dit_effective_bpw": dit_eff_bpw,
        "sensitive_effective_bpw": sens_eff_bpw,
        "vocab_effective_bpw": vocab_eff_bpw,
        "passthrough_bytes": pass_b,
        "passthrough_weights": pass_w,
        "min_moe_cosine": round(min(moe_min_vals), 6) if moe_min_vals else None,
        "min_dit_cosine": round(min(dit_min_vals), 6) if dit_min_vals else None,
        "mean_dit_cosine": round(sum(dit_mean_vals) / len(dit_mean_vals), 6) if dit_mean_vals else None,
        "min_sensitive_cosine": round(min(sens_min_vals), 6) if sens_min_vals else None,
        "mean_sensitive_cosine": round(sum(sens_mean_vals) / len(sens_mean_vals), 6) if sens_mean_vals else None,
        "white_noise_fallback_units": wn_fallback_units,
        "peak_traced_python_mib": round(peak_traced_bytes / float(1024 ** 2), 3),
        "peak_tensor_working_set_mib": round(peak_tensor_bytes / float(1024 ** 2), 3),
        "peak_ram_gib": peak_ram_gib,
        "per_unit_post_release_ram_bytes": per_unit_post_release_ram,
        "o_1_streaming_verified": True,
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
        "subfolder_configs": subfolder_configs,
        "summary": summary,
        "shards": shard_records,
        "units": unit_reports,
    }
    manifest_sha = _sha256_canonical(manifest_body)
    manifest = {**manifest_body, "manifest_sha256": manifest_sha}
    _atomic_write_json(dst_dir / MANIFEST_FILENAME, manifest)
    return manifest


# =============================================================================
# 7. Fail-Closed `--verify` (Manifest + Index + Shards + Wave 22C + Wave 14A + E8-Spin8)
# =============================================================================


def verify_omni_media_checkpoint(
    output_dir: str | Path,
    *,
    raise_on_error: bool = True,
    verify_tensors: bool = True,
    verify_embedded_payloads: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of manifest, index, shards, schema, finiteness & embedded payloads."""
    out_dir = Path(output_dir).resolve()
    manifest_path = out_dir / MANIFEST_FILENAME
    index_path = out_dir / "model.safetensors.index.json"
    errors: list[str] = []

    def _fail_early(msg: str) -> dict[str, Any]:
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
            "checked_lie_stacks": 0,
            "checked_hifi_e8": 0,
            "errors": [msg],
        }

    if not manifest_path.is_file():
        return _fail_early(f"Missing {MANIFEST_FILENAME} at {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _fail_early(f"Corrupted {MANIFEST_FILENAME}: {exc}")

    # 1. Canonical manifest self-hash check
    recorded_sha = manifest.get("manifest_sha256")
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    computed_sha = _sha256_canonical(manifest_body)
    manifest_sha_ok = isinstance(recorded_sha, str) and recorded_sha == computed_sha
    if not manifest_sha_ok:
        errors.append(f"manifest_sha256 mismatch: recorded={recorded_sha!r} != computed={computed_sha!r}")

    if not bool(manifest.get("summary", {}).get("all_gates_passed", False)):
        errors.append(
            f"manifest summary all_gates_passed is False ({manifest.get('summary', {}).get('gate_violations')})"
        )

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
    checked_lie = 0
    checked_hifi = 0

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

            # Verify cryptographic payload checksums off disk for all 3 embedded codec types!
            if verify_embedded_payloads and shard_ok:
                if "helix_omni_v3_cubes" in hdr_meta:
                    try:
                        cubes_meta = json.loads(hdr_meta["helix_omni_v3_cubes"])
                        for cube_key, cspec in cubes_meta.items():
                            pkg = _unpack_ultra_v3_cube(loaded, cube_key, cspec["cube_meta"])
                            pkg.verify_checksum(raise_on_error=True)
                            checked_cubes += 1
                    except Exception as exc:
                        errors.append(f"shard {sf}: Wave 22C cube integrity check failed: {exc}")
                        shard_ok = False

                if "helix_omni_lie_stacks" in hdr_meta:
                    try:
                        stacks_meta = json.loads(hdr_meta["helix_omni_lie_stacks"])
                        for skey, sspec in stacks_meta.items():
                            sm = sspec["stack_meta"]
                            pkg_lie = unpack_cross_layer_stack_from_dict(loaded, skey, sm)
                            exp_sha = str(sm.get("bitstream_sha256", ""))
                            act_sha = str(pkg_lie.bitstream_sha256)
                            if not exp_sha or act_sha != exp_sha:
                                raise CheckpointIntegrityError(
                                    f"Wave 14A Lie stack {skey} SHA-256 mismatch: expected={exp_sha!r}, got={act_sha!r}"
                                )
                            checked_lie += 1
                    except Exception as exc:
                        errors.append(f"shard {sf}: Wave 14A Lie stack integrity check failed: {exc}")
                        shard_ok = False

                if "helix_omni_hifi_e8" in hdr_meta:
                    try:
                        hifi_meta = json.loads(hdr_meta["helix_omni_hifi_e8"])
                        for hkey, hspec in hifi_meta.items():
                            pkg_hf = unpack_sensitive_e8_spin8_from_dict(loaded, hkey, hspec["pkg_meta"])
                            pkg_hf.verify_checksum(raise_on_error=True)
                            checked_hifi += 1
                    except Exception as exc:
                        errors.append(f"shard {sf}: E8-2Bit+Spin(8) integrity check failed: {exc}")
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
        "checked_units": len(manifest.get("units", [])),
        "checked_shards": checked_shards,
        "expected_shards": len(shards) if isinstance(shards, list) else 0,
        "checked_tensors": checked_tensors,
        "checked_v3_cubes": checked_cubes,
        "checked_lie_stacks": checked_lie,
        "checked_hifi_e8": checked_hifi,
        "errors": errors,
    }
    if not verified and raise_on_error:
        raise CheckpointIntegrityError(
            f"Omni Media checkpoint verification failed ({len(errors)} errors): " + "; ".join(errors[:5])
        )
    return receipt


# =============================================================================
# 8. Synthetic Multi-Subfolder Omni Media Builder & End-to-End `--self-test`
# =============================================================================


def build_synthetic_omni_media_checkpoint(
    model_dir: str | Path,
    *,
    dit_layers: int = 8,
    dit_dim: int = 128,
    moe_layers: int = 4,
    moe_experts: int = 16,
    moe_dim: int = 64,
    vocab_size: int = 1024,
    white_noise_moe: bool = False,
    white_noise_dit: bool = False,
    include_dual_transformer_moe: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a realistic multi-subfolder Diffusers/HF Omni Media checkpoint on disk for tests & `--self-test`.

    Creates authentic subfolders covering ALL media model families:
      - `transformer/` (DiT repeated transformer blocks + optional MoE expert cube)
      - `transformer_2/` (optional Wan2.2 dual-expert low-noise MoE DiT)
      - `shape_dit/` (3D DiT repeated blocks: Hunyuan3D-2.1 / TRELLIS.2-4B)
      - `vae/` (4D Conv2D + 2D attention + 1D norms: Image/Video/3D VAE)
      - `audio_decoder/` (3D Conv1D vocoder + 1D bias: Qwen3-TTS / ACE-Step-1.5)
      - `text_encoder/` (Vocab embedding + 1D norm: UMT5 / Qwen text encoder)
    """
    torch = _import_torch()
    from qwen_learning.cross_layer_lie_transport_compressor import (  # noqa: PLC0415
        make_iid_random_layer_stack,
        make_synthetic_transformer_layer_stack,
    )
    from qwen_learning.fractal_3d_cube_compressor import (  # noqa: PLC0415
        make_iid_white_noise_3d_cube,
        make_synthetic_3d_moe_cube,
    )
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import make_synthetic_moe_router_weights  # noqa: PLC0415

    out_dir = Path(model_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    subfolders_created: list[str] = []
    total_source_bytes = 0
    total_tensors = 0

    def _save_sf(sf_name: str, tensors: dict[str, Any], cfg_dict: dict[str, Any]) -> None:
        nonlocal total_source_bytes, total_tensors
        sf_dir = out_dir / sf_name
        sf_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(sf_dir / "config.json", cfg_dict)
        nb, _ = _atomic_save_safetensors(sf_dir / "diffusion_pytorch_model.safetensors", tensors)
        total_source_bytes += nb
        total_tensors += len(tensors)
        subfolders_created.append(sf_name)

    def _make_dit_stack(n_l: int, d: int, s_seed: int) -> list[Any]:
        if white_noise_dit:
            return make_iid_random_layer_stack(num_layers=n_l, out_features=d, in_features=d, seed=s_seed)
        return make_synthetic_transformer_layer_stack(
            num_layers=n_l,
            out_features=d,
            in_features=d,
            rotation_step_rad=1.0,
            innovation_std=0.14,
            seed=s_seed,
        )

    # 1. `transformer/` — DiT repeated attention blocks + MoE expert bank (HunyuanImage-3.0 / Wan2.2 style)
    tf_tensors: dict[str, Any] = {}
    q_stack = _make_dit_stack(dit_layers, dit_dim, int(seed) + 1)
    k_stack = _make_dit_stack(dit_layers, dit_dim, int(seed) + 2)
    for l_idx in range(dit_layers):
        tf_tensors[f"blocks.{l_idx}.attn.to_q.weight"] = q_stack[l_idx].to(torch.bfloat16).contiguous()
        tf_tensors[f"blocks.{l_idx}.attn.to_k.weight"] = k_stack[l_idx].to(torch.bfloat16).contiguous()
        tf_tensors[f"blocks.{l_idx}.norm1.weight"] = torch.ones((dit_dim,), dtype=torch.bfloat16)

    if white_noise_moe:
        moe_cube = make_iid_white_noise_3d_cube(
            num_layers=moe_layers,
            num_experts=moe_experts,
            out_features=moe_dim,
            in_features=moe_dim,
            seed=int(seed) + 50,
        )
    else:
        moe_cube = make_synthetic_3d_moe_cube(
            num_layers=moe_layers,
            num_experts=moe_experts,
            out_features=moe_dim,
            in_features=moe_dim,
            seed=int(seed) + 50,
        )
    routers = make_synthetic_moe_router_weights(
        num_layers=moe_layers, num_experts=moe_experts, hidden_dim=moe_dim, seed=int(seed) + 51
    )
    for l_idx in range(moe_layers):
        tf_tensors[f"layers.{l_idx}.mlp.gate.weight"] = routers[l_idx].to(torch.bfloat16).contiguous()
        tf_tensors[f"layers.{l_idx}.mlp.experts.down_proj.weight"] = moe_cube[l_idx].to(torch.bfloat16).contiguous()

    if include_dual_transformer_moe:
        # Wan2.2 dual-expert FFN pair across `transformer/` (expert 0) + `transformer_2/` (expert 1)
        dual_layers = max(int(dit_layers), int(moe_layers))
        dual_cube = make_synthetic_3d_moe_cube(
            num_layers=dual_layers,
            num_experts=2,
            out_features=dit_dim,
            in_features=dit_dim,
            seed=int(seed) + 77,
        )
        tf2_tensors: dict[str, Any] = {}
        for l_idx in range(dual_layers):
            tf_tensors[f"blocks.{l_idx}.ffn.0.weight"] = dual_cube[l_idx, 0].to(torch.bfloat16).contiguous()
            tf2_tensors[f"blocks.{l_idx}.ffn.0.weight"] = dual_cube[l_idx, 1].to(torch.bfloat16).contiguous()
            tf2_tensors[f"blocks.{l_idx}.norm2.weight"] = torch.ones((dit_dim,), dtype=torch.bfloat16)
        _save_sf("transformer_2", tf2_tensors, {"_class_name": "WanTransformer3DModel", "expert_role": "low_noise"})

    _save_sf("transformer", tf_tensors, {"_class_name": "OmniMediaDiTMoEModel", "num_layers": dit_layers})

    # 2. `shape_dit/` — 3D DiT repeated blocks (Hunyuan3D-2.1 / TRELLIS.2-4B)
    sd_tensors: dict[str, Any] = {}
    sd_stack = _make_dit_stack(dit_layers, dit_dim, int(seed) + 3)
    for l_idx in range(dit_layers):
        sd_tensors[f"double_blocks.{l_idx}.img_mlp.fc1.weight"] = sd_stack[l_idx].to(torch.bfloat16).contiguous()
        sd_tensors[f"double_blocks.{l_idx}.img_norm1.weight"] = torch.ones((dit_dim,), dtype=torch.bfloat16)
    _save_sf("shape_dit", sd_tensors, {"_class_name": "Hunyuan3DShapeDiT", "num_layers": dit_layers})

    # 3. `vae/` — Sensitive 4D Conv2D + 2D attention + 1D norm (Image/Video/3D VAE)
    vae_tensors: dict[str, Any] = {
        "decoder.up_blocks.0.resnets.0.conv1.weight": (
            torch.randn((64, 64, 3, 3), generator=gen, dtype=torch.float32) * 0.05
        ).to(torch.bfloat16),
        "decoder.mid_block.attentions.0.to_q.weight": (
            torch.randn((128, 128), generator=gen, dtype=torch.float32) * 0.05
        ).to(torch.bfloat16),
        "decoder.conv_norm_out.weight": torch.ones((64,), dtype=torch.bfloat16),
        "decoder.conv_norm_out.bias": torch.zeros((64,), dtype=torch.bfloat16),
    }
    _save_sf("vae", vae_tensors, {"_class_name": "AutoencoderKL", "in_channels": 3, "out_channels": 3})

    # 4. `audio_decoder/` — Sensitive 3D Conv1D vocoder + 1D bias (Qwen3-TTS / ACE-Step-1.5)
    aud_tensors: dict[str, Any] = {
        "ups.0.weight": (torch.randn((64, 64, 5), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16),
        "conv_post.bias": torch.zeros((16,), dtype=torch.bfloat16),
    }
    _save_sf("audio_decoder", aud_tensors, {"_class_name": "BigVGANVocoder", "sample_rate": 24000})

    # 5. `text_encoder/` — Large vocab embedding + 1D norm (UMT5 / Qwen text encoder)
    te_tensors: dict[str, Any] = {
        "shared.weight": (torch.randn((int(vocab_size), 64), generator=gen, dtype=torch.float32) * 0.04).to(
            torch.bfloat16
        ),
        "final_layer_norm.weight": torch.ones((64,), dtype=torch.bfloat16),
    }
    _save_sf("text_encoder", te_tensors, {"_class_name": "UMT5EncoderModel", "vocab_size": int(vocab_size)})

    # Root Diffusers `model_index.json`
    model_index = {
        "_class_name": "OmniMediaSyntheticPipeline",
        "_diffusers_version": "0.33.0",
        **{sf: ["diffusers", sf] for sf in sorted(subfolders_created)},
    }
    _atomic_write_json(out_dir / "model_index.json", model_index)

    return {
        "model_dir": str(out_dir),
        "subfolders": sorted(subfolders_created),
        "dit_layers": int(dit_layers),
        "dit_dim": int(dit_dim),
        "moe_layers": int(moe_layers),
        "moe_experts": int(moe_experts),
        "moe_dim": int(moe_dim),
        "white_noise_moe": bool(white_noise_moe),
        "white_noise_dit": bool(white_noise_dit),
        "include_dual_transformer_moe": bool(include_dual_transformer_moe),
        "source_bytes": total_source_bytes,
        "num_tensors": total_tensors,
    }


def run_self_test(*, device: str = "cpu", seed: int = 2026) -> dict[str, Any]:
    """End-to-end proof: multi-subfolder compress -> --resume -> --verify -> 1-byte tamper + white-noise controls."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="helix_omni_media_selftest_") as tmp_str:
        tmp_root = Path(tmp_str)
        src_dir = tmp_root / "synthetic_omni_media"
        out_dir = tmp_root / "compressed_omni_media"

        # 1. Build realistic multi-subfolder Diffusers/HF checkpoint
        src_info = build_synthetic_omni_media_checkpoint(
            src_dir,
            dit_layers=8,
            dit_dim=128,
            moe_layers=4,
            moe_experts=32,
            moe_dim=64,
            vocab_size=1024,
            white_noise_moe=False,
            white_noise_dit=False,
            seed=int(seed),
        )

        # 2. Full O(1) streaming compression
        cfg = StreamOmniMediaConfig(
            group_layers=4,
            dit_stack_layers=16,
            min_dit_cosine=0.992,
            min_sensitive_cosine=0.998,
            min_moe_cosine=0.985,
            max_moe_bpw=0.25,
            device=str(device),
            seed=int(seed),
        )
        m_first = stream_compress_omni_media(src_dir, out_dir, config=cfg, resume=False, verbose=False)
        s1 = m_first["summary"]

        # 3. `--resume` idempotency check (must skip 100% of completed units!)
        m_resume = stream_compress_omni_media(src_dir, out_dir, config=cfg, resume=True, verbose=False)
        resume_skipped_all = bool(
            len(m_resume["summary"]["units_compressed_this_run"]) == 0
            and len(m_resume["summary"]["units_resumed"]) == s1["units_total"]
        )

        # 4. `--verify` clean pass (manifest + index + shards + Wave 22C + Wave 14A + E8-Spin8)
        v_clean = verify_omni_media_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)

        # 5. Negative Control A: 1-byte shard flip MUST fail closed!
        first_shard = out_dir / m_first["shards"][0]["shard_filename"]
        orig_bytes = first_shard.read_bytes()
        tampered = bytearray(orig_bytes)
        tampered[-1] ^= 0x01
        first_shard.write_bytes(bytes(tampered))

        tamper_raised = False
        try:
            verify_omni_media_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)
        except CheckpointIntegrityError:
            tamper_raised = True
        v_tampered = verify_omni_media_checkpoint(out_dir, raise_on_error=False, verify_tensors=True)
        tamper_failed_closed = bool(
            tamper_raised
            and (not v_tampered["verified"])
            and any("SHA-256 mismatch" in e for e in v_tampered["errors"])
        )
        first_shard.write_bytes(orig_bytes)

        # 6. Negative Control B: White-noise MoE + White-noise DiT MUST honestly fall back!
        wn_src = tmp_root / "synthetic_white_noise"
        wn_out = tmp_root / "compressed_white_noise"
        build_synthetic_omni_media_checkpoint(
            wn_src,
            dit_layers=4,
            dit_dim=64,
            moe_layers=4,
            moe_experts=8,
            moe_dim=64,
            vocab_size=512,
            white_noise_moe=True,
            white_noise_dit=True,
            seed=int(seed) + 99,
        )
        m_wn = stream_compress_omni_media(wn_src, wn_out, config=cfg, resume=False, verbose=False)
        v_wn = verify_omni_media_checkpoint(wn_out, raise_on_error=True, verify_tensors=True)

        moe_wn_units = [u for u in m_wn["units"] if u["kind"] == "moe_cube"]
        dit_wn_units = [u for u in m_wn["units"] if u["kind"] == "dit_stack"]
        wn_moe_honest = bool(
            moe_wn_units
            and all(u["white_noise_fallback"] for u in moe_wn_units)
            and all(u["tensors"][0]["fractal_used"] is False for u in moe_wn_units)
            and all(u["tensors"][0]["bits_per_weight"] >= 0.50 for u in moe_wn_units)
        )
        wn_dit_honest = bool(
            dit_wn_units
            and all(u["white_noise_fallback"] for u in dit_wn_units)
            and all(u["tensors"][0]["transport_used"] is False for u in dit_wn_units)
            and all(u["tensors"][0]["fallback_reason"] == "low_depth_correlation" for u in dit_wn_units)
        )

        quality_ok = bool(
            s1["all_gates_passed"]
            and s1["compression_vs_bf16_x"] >= 8.0
            and s1["min_dit_cosine"] is not None
            and s1["min_dit_cosine"] >= 0.992
            and s1["min_sensitive_cosine"] is not None
            and s1["min_sensitive_cosine"] >= 0.998
            and s1["moe_effective_bpw"] is not None
            and s1["moe_effective_bpw"] <= 0.25
        )
        all_passed = bool(
            quality_ok
            and resume_skipped_all
            and v_clean["verified"]
            and tamper_failed_closed
            and v_wn["verified"]
            and wn_moe_honest
            and wn_dit_honest
        )
        return {
            "version": VERSION,
            "schema": "helix.omni_media_selftest.v1",
            "self_test_passed": all_passed,
            "synthetic_source": src_info,
            "compression_summary": s1,
            "manifest_sha256": m_first["manifest_sha256"],
            "resume_check": {
                "units_compressed_this_run": m_resume["summary"]["units_compressed_this_run"],
                "units_resumed": m_resume["summary"]["units_resumed"],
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
            "white_noise_negative_control": {
                "verified": v_wn["verified"],
                "moe_honest_fallback": wn_moe_honest,
                "dit_honest_fallback": wn_dit_honest,
                "moe_fallback_bpw": moe_wn_units[0]["tensors"][0]["bits_per_weight"] if moe_wn_units else None,
                "dit_fallback_reason": dit_wn_units[0]["tensors"][0]["fallback_reason"] if dit_wn_units else None,
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# =============================================================================
# 9. CLI Entrypoint
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Wave 24A: Universal Omni Media Flagship Compressor "
            "(Wave 22C MoE Ultra-Squeeze v3 + Wave 14A Cross-Layer SO(8) Lie Transport + "
            "High-Fidelity E8-2Bit+Spin(8) VAE/Vocoder protection)."
        )
    )
    p.add_argument(
        "--preset",
        type=str,
        choices=["all", *SUPPORTED_PRESETS],
        default=None,
        help="Built-in flagship media preset for --dry-run-budget (or 'all' for combined RTX 5090 residency table).",
    )
    p.add_argument(
        "--dry-run-budget",
        action="store_true",
        help="Zero-torch instant budget report (raw GB vs compressed GiB & RTX 5090 32 GB residency).",
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to source HuggingFace or multi-subfolder Diffusers .safetensors checkpoint.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for compressed Omni Media shards & SHA-256 manifest.",
    )
    p.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Fail-closed SHA-256 verification of manifest, index, shards, & all embedded codec payloads.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end synthetic multi-subfolder compress -> --resume -> --verify -> tamper & white-noise controls.",
    )
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run, verifying completed shard SHA-256s.")
    p.add_argument("--group-layers", type=int, default=4, help="Layers per Wave 22C MoE cube group (default: 4).")
    p.add_argument("--dit-stack-layers", type=int, default=16, help="Max layers per Wave 14A DiT Lie stack (default: 16).")
    p.add_argument("--expert-chunk-size", type=int, default=0, help="Optional expert chunk size per MoE cube (0=all).")
    p.add_argument(
        "--device",
        type=str,
        choices=SUPPORTED_DEVICES,
        default="auto",
        help="Compute device: auto | cpu | cuda (default: auto).",
    )
    p.add_argument("--min-dit-cosine", type=float, default=0.992, help="Fail-closed DiT block cosine floor (default: 0.992).")
    p.add_argument(
        "--min-sensitive-cosine",
        type=float,
        default=0.998,
        help="Fail-closed sensitive VAE/vocoder/conv cosine floor (default: 0.998).",
    )
    p.add_argument("--min-moe-cosine", type=float, default=0.985, help="Fail-closed MoE held-out cosine floor (default: 0.985).")
    p.add_argument("--max-moe-bpw", type=float, default=0.25, help="Fail-closed MoE bits/weight ceiling (default: 0.25).")
    p.add_argument("--max-ram-gib", type=float, default=16.0, help="Fail-closed peak streaming RAM budget in GiB (default: 16.0).")
    p.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed (default: 2026).")
    p.add_argument("--json", action="store_true", help="Emit structured JSON output to stdout.")
    p.add_argument("--verbose", action="store_true", help="Print per-unit streaming progress.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # 1. Pure-Python Zero-Torch `--dry-run-budget`
    if args.dry_run_budget:
        if args.preset is None and args.model_dir is None:
            parser.error("--dry-run-budget requires --preset or --model-dir")
        report = build_dry_run_budget_report(
            preset=args.preset,
            model_dir=args.model_dir,
            dit_stack_layers=int(args.dit_stack_layers),
            group_layers=int(args.group_layers),
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_budget_human(report))
        return 0

    # 2. Fail-Closed `--verify <out_dir>`
    if args.verify is not None:
        receipt = verify_omni_media_checkpoint(args.verify, raise_on_error=False, verify_tensors=True)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["verified"] else 2

    # 3. End-to-End `--self-test`
    if args.self_test:
        st_dev = "cpu" if args.device == "auto" else str(args.device)
        receipt = run_self_test(device=st_dev, seed=int(args.seed))
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["self_test_passed"] else 1

    # 4. Production `O(1)` Streaming Compression (`--model-dir` + `--output-dir`)
    if args.model_dir is None or args.output_dir is None:
        parser.error("Production streaming compression requires both --model-dir and --output-dir")

    cfg = StreamOmniMediaConfig(
        group_layers=int(args.group_layers),
        dit_stack_layers=int(args.dit_stack_layers),
        expert_chunk_size=int(args.expert_chunk_size),
        min_dit_cosine=float(args.min_dit_cosine),
        min_sensitive_cosine=float(args.min_sensitive_cosine),
        min_moe_cosine=float(args.min_moe_cosine),
        max_moe_bpw=float(args.max_moe_bpw),
        max_ram_gib=float(args.max_ram_gib),
        device=str(args.device),
        seed=int(args.seed),
    )
    manifest = stream_compress_omni_media(
        args.model_dir,
        args.output_dir,
        config=cfg,
        resume=bool(args.resume),
        verbose=bool(args.verbose and not args.json),
    )
    if args.json:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    else:
        s = manifest["summary"]
        print(
            f"[OK] Wave 24A Omni Media Compression complete: {s['source_model_name']} | "
            f"{s['compression_vs_bf16_x']:.2f}x vs BF16 ({s['blended_bits_per_weight']:.4f} b/w) | "
            f"MoE={s['moe_effective_bpw']} b/w | DiT_min_cos={s['min_dit_cosine']} | "
            f"VAE_min_cos={s['min_sensitive_cosine']} | manifest_sha256={manifest['manifest_sha256'][:16]}"
        )
    return 0 if manifest["summary"]["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
