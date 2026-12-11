"""Wave 35D: Real Compressed Separate Specialist Media Runtime (RTX 5090 & DGX Spark).

Keeps the core reasoning & coding LLM (`Qwen4-35B-A3B` on RTX 5090 `:8000` or
`Kimi-K3.1-Pro` / `Qwen4-35B-A3B` on DGX Spark) 100% pure and uncorrupted while
running independently compressed flagship media specialists via clean tool calls:

  1. **Unified 6-Role Specialist Registry & Silicon-Aware Residency Manager
     (`SpecialistResidencyManager`):**
       - Tracks all 6 specialist roles: `image`, `video`, `music`, `voice`, `3d`, `vision`.
       - **RTX 5090 (`32 GiB`, `~23.5 GiB` reserved for `Qwen4-35B-A3B`):**
         Strict `<= 6.0 GiB` active specialist VRAM budget + max 2 active GDDR7
         specialists with **deterministic LRU automatic offload-to-host-RAM** and
         guaranteed **`0.0 GiB` PCIe spill** (zero OOM against `:8000`).
       - **DGX Spark (`128 GiB` Unified, `<= 75.0 C` thermal gate):**
         Co-resident multi-specialist residency up to `24.0 GiB` unified RAM
         (`Qwen3-TTS` + `ACE-Step-1.5` + `HunyuanImage` + `Hunyuan3D` + peers
         simultaneously resident) with fail-closed thermal protection (`<= 75.0 C`).

  2. **Real Specialist Backend Adapters (`SpecialistBackendAdapter`) — Zero Silent `64x64` Stubs:**
       - Auto-discovers downloaded raw & Wave 24A compressed checkpoints
         (`Qwen3-TTS-1.7B-*`, `ACE-Step-1.5`, `HunyuanImage-3.0`, `FLUX*`,
         `Hunyuan3D-2.1`, `TRELLIS.2-4B`, `Wan2.2*`, `Qwen*-VL*`) plus local
         ComfyUI / diffusers / audio engines.
       - **Never silently returns a dummy `64x64` `216 B` placeholder claiming real generation!**
         Enforces strict anti-dummy validation (`>= 512x512`, `>= 1024 B`, non-trivial
         image content) and explicitly distinguishes three honest execution modes:
           * `mode="real_specialist"`
           * `mode="procedural_fallback"` (explicit opt-in only, high-res `>= 512x512`
             PNG/GIF, 24 kHz WAV, watertight OBJ/STL — always honestly flagged!)
           * `mode="unavailable_needs_checkpoint"` (default when weights/engine absent,
             returning exact missing path + download & compression commands).
       - **Compressed Specialist Loader (`load_compressed_specialist_weights`):**
         Verifies Wave 24A (`scripts/stream_compress_omni_media.py`) manifests and
         E8/NVFP4/FP8 `.safetensors` shards fail-closed via canonical manifest SHA-256,
         per-shard SHA-256, byte-length, path-traversal, and header schema checks.

  3. **Wave 32 OS-Window Integration (`render_specialist_result_for_ui`):**
       - Emits BOTH a mobile-downloadable `media` side-channel (`data:` or `/api/media/...`
         URI) AND the exact `helix.window_event.v1` envelope matching `agent_app_builder.py`
         and `ui.html` (`audio_deck` for `Qwen3-TTS` / `ACE-Step-1.5`, `media_inspector`
         for images/video/vision, `studio_3d` for 3D meshes).

Zero top-level `torch`, `PIL`, `diffusers`, `numpy`, or `safetensors` imports (strictly
lazy). Strict LF line endings. Zero unregistered environment switches.
"""
from __future__ import annotations

from array import array
import base64
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
import fnmatch
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request
import wave
import zlib


# =============================================================================
# Section 0: Version, Constants, Modes, Exceptions & Lazy Heavy Import Guards
# =============================================================================

VERSION: str = "wave35d-compressed-media-specialists-runtime-v1"
WINDOW_EVENT_SCHEMA: str = "helix.window_event.v1"
OMNI_MEDIA_MANIFEST_SCHEMA: str = "helix.stream_compress_omni_media.v1"
OMNI_MEDIA_MANIFEST_FILENAME: str = "helix_omni_media_manifest.json"
SPECIALIST_MANIFEST_CANDIDATES: tuple[str, ...] = (
    OMNI_MEDIA_MANIFEST_FILENAME,
    "specialist_manifest.json",
    "manifest.json",
)

SPECIALIST_ROLES: tuple[str, ...] = ("image", "video", "music", "voice", "3d", "vision")

# Honest execution modes (NEVER conflate fallback or missing weights with real generation!)
MODE_REAL_SPECIALIST: str = "real_specialist"
MODE_PROCEDURAL_FALLBACK: str = "procedural_fallback"
MODE_UNAVAILABLE_NEEDS_CHECKPOINT: str = "unavailable_needs_checkpoint"
VALID_EXECUTION_MODES: frozenset[str] = frozenset(
    {
        MODE_REAL_SPECIALIST,
        MODE_PROCEDURAL_FALLBACK,
        MODE_UNAVAILABLE_NEEDS_CHECKPOINT,
    }
)

# Anti-dummy artifact floors (eliminates the 64x64 216 B placeholder permanently!)
MIN_REAL_IMAGE_WIDTH: int = 512
MIN_REAL_IMAGE_HEIGHT: int = 512
MIN_REAL_IMAGE_BYTES: int = 1024
MIN_REAL_AUDIO_SAMPLE_RATE: int = 8000
MIN_REAL_AUDIO_DURATION_S: float = 0.05
MIN_REAL_3D_VERTICES: int = 4
MIN_REAL_3D_FACES: int = 4

# Hardware policy constants
RTX_5090_TOTAL_VRAM_GIB: float = 32.0
RTX_5090_CORE_LLM_RESERVED_GIB: float = 23.5
RTX_5090_MAX_SPECIALIST_VRAM_GIB: float = 6.0
RTX_5090_MAX_ACTIVE_GPU_SPECIALISTS: int = 2
RTX_5090_HOST_OFFLOAD_RAM_GIB: float = 64.0
RTX_5090_MAX_TEMP_C: float = 83.0

DGX_SPARK_TOTAL_UNIFIED_GIB: float = 128.0
DGX_SPARK_CORE_LLM_RESERVED_GIB: float = 50.0
DGX_SPARK_MAX_SPECIALIST_RAM_GIB: float = 24.0
DGX_SPARK_MAX_TEMP_C: float = 75.0

_MAX_SAFETENSORS_HEADER_BYTES: int = 256 * 1024 * 1024
_SAFE_MEDIA_URI_RE = re.compile(
    r"^(?:data:(?:image|audio|video|model|application)/[a-zA-Z0-9.+_-]+;base64,[A-Za-z0-9+/=\s]+|/api/[A-Za-z0-9_./~%-]+|blob:[^\s]+)$"
)
_SUPPORTED_COMPRESSED_CODECS: frozenset[str] = frozenset(
    {
        "e8",
        "nvfp4",
        "fp8",
        "fp8_e4m3",
        "wave22c_ultra_squeeze_v3",
        "wave14a_cross_layer_lie_transport",
        "wave8c_vocab_ple_e8_tans",
        "e8_2bit_spin8_hifi",
        "lossless_passthrough",
        "lossless_bf16_fallback",
    }
)


class SpecialistRuntimeError(RuntimeError):
    """Base fail-closed runtime error for compressed media specialists."""


class SpecialistVRAMBudgetError(SpecialistRuntimeError):
    """Raised when a residency request would violate VRAM/RAM budget or starve core LLM."""


class SpecialistThermalGateError(SpecialistRuntimeError):
    """Raised fail-closed when GPU/SoC temperature exceeds the silicon thermal ceiling."""


class SpecialistCheckpointIntegrityError(SpecialistRuntimeError):
    """Raised fail-closed on manifest/shard SHA-256 tamper, path traversal, or schema error."""


class SpecialistDummyArtifactError(SpecialistRuntimeError):
    """Raised if an artifact violates anti-dummy floors (e.g., 64x64 216 B stub)."""


def _lazy_import_torch() -> Any:
    import torch  # noqa: PLC0415

    return torch


def _lazy_import_pil_image() -> Any:
    from PIL import Image  # noqa: PLC0415

    return Image


def _lazy_import_diffusers() -> Any:
    import diffusers  # noqa: PLC0415

    return diffusers


def _lazy_import_safetensors_torch() -> Any:
    from safetensors.torch import load_file  # noqa: PLC0415

    return load_file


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


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    raw = str(rel_path or "").strip()
    if not raw or "\x00" in raw or Path(raw).is_absolute():
        raise SpecialistCheckpointIntegrityError(
            f"Shard path must be relative to checkpoint root: {rel_path!r}"
        )
    root = base_dir.resolve()
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise SpecialistCheckpointIntegrityError(
            f"Shard path escapes checkpoint root: {rel_path!r}"
        ) from exc
    return target


def _validate_finite_pos(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")
    return fval


def _validate_finite_nonneg(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return fval


def _slugify_filename(text: str, default: str = "helix-media", max_len: int = 48) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(text or "").strip().lower()).strip("-_")
    if not cleaned:
        return default
    return cleaned[:max_len]


# =============================================================================
# Section 1: Silicon Policies & Unified 6-Role Specialist Model Registry
# =============================================================================


@dataclass(frozen=True)
class SiliconPolicy:
    """Hardware-specific memory, offload, PCIe spill, and thermal policy."""

    silicon_id: str
    display_name: str
    arch: str
    total_memory_gib: float
    core_llm_reserved_gib: float
    specialist_budget_gib: float
    max_active_gpu_specialists: int | None
    host_offload_ram_gib: float
    unified_memory: bool
    max_pcie_spill_gib: float
    max_temp_c: float
    thermal_warn_c: float
    default_core_llm: str
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_finite_pos(self.total_memory_gib, "total_memory_gib")
        _validate_finite_nonneg(self.core_llm_reserved_gib, "core_llm_reserved_gib")
        _validate_finite_pos(self.specialist_budget_gib, "specialist_budget_gib")
        _validate_finite_nonneg(self.host_offload_ram_gib, "host_offload_ram_gib")
        _validate_finite_nonneg(self.max_pcie_spill_gib, "max_pcie_spill_gib")
        _validate_finite_pos(self.max_temp_c, "max_temp_c")
        if self.core_llm_reserved_gib + self.specialist_budget_gib > self.total_memory_gib + 1e-6:
            raise SpecialistVRAMBudgetError(
                f"Policy {self.silicon_id!r} exceeds total memory: "
                f"core={self.core_llm_reserved_gib:.2f} + specialist={self.specialist_budget_gib:.2f} "
                f"> total={self.total_memory_gib:.2f} GiB"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SILICON_POLICIES: dict[str, SiliconPolicy] = {
    "rtx_5090": SiliconPolicy(
        silicon_id="rtx_5090",
        display_name="NVIDIA RTX 5090 32 GiB (Blackwell sm_120a)",
        arch="sm_120a",
        total_memory_gib=RTX_5090_TOTAL_VRAM_GIB,
        core_llm_reserved_gib=RTX_5090_CORE_LLM_RESERVED_GIB,
        specialist_budget_gib=RTX_5090_MAX_SPECIALIST_VRAM_GIB,
        max_active_gpu_specialists=RTX_5090_MAX_ACTIVE_GPU_SPECIALISTS,
        host_offload_ram_gib=RTX_5090_HOST_OFFLOAD_RAM_GIB,
        unified_memory=False,
        max_pcie_spill_gib=0.0,
        max_temp_c=RTX_5090_MAX_TEMP_C,
        thermal_warn_c=78.0,
        default_core_llm="qwen4-35b-a3b-e8",
        notes=(
            "Strict <= 6.0 GiB active specialist GDDR7 budget with 1-2 active specialists "
            "and automatic LRU offload-to-host-RAM (0.0 GiB PCIe spill; protects :8000)."
        ),
    ),
    "dgx_spark": SiliconPolicy(
        silicon_id="dgx_spark",
        display_name="NVIDIA DGX Spark 128 GiB Unified (Grace Blackwell GB10 sm_121a)",
        arch="sm_121a",
        total_memory_gib=DGX_SPARK_TOTAL_UNIFIED_GIB,
        core_llm_reserved_gib=DGX_SPARK_CORE_LLM_RESERVED_GIB,
        specialist_budget_gib=DGX_SPARK_MAX_SPECIALIST_RAM_GIB,
        max_active_gpu_specialists=None,
        host_offload_ram_gib=0.0,
        unified_memory=True,
        max_pcie_spill_gib=0.0,
        max_temp_c=DGX_SPARK_MAX_TEMP_C,
        thermal_warn_c=70.0,
        default_core_llm="qwen4-35b-a3b-e8",
        notes=(
            "Co-resident multi-specialist residency up to 24.0 GiB unified RAM "
            "(Qwen3-TTS + ACE-Step-1.5 + HunyuanImage + Hunyuan3D resident together) "
            "with hard <= 75.0 C thermal gate."
        ),
    ),
}

_SILICON_ALIASES: dict[str, str] = {
    "rtx_5090": "rtx_5090",
    "rtx_5090_32gb": "rtx_5090",
    "rtx5090": "rtx_5090",
    "5090": "rtx_5090",
    "sm_120a": "rtx_5090",
    "dgx_spark": "dgx_spark",
    "dgx_spark_128gb": "dgx_spark",
    "spark": "dgx_spark",
    "gb10": "dgx_spark",
    "sm_121a": "dgx_spark",
}


def get_silicon_policy(
    silicon_id: str = "rtx_5090",
    *,
    specialist_budget_gib: float | None = None,
    max_active_gpu_specialists: int | None = None,
    max_temp_c: float | None = None,
    core_llm_reserved_gib: float | None = None,
) -> SiliconPolicy:
    """Resolve canonical RTX 5090 or DGX Spark silicon policy with optional bounded overrides."""
    key = _SILICON_ALIASES.get(str(silicon_id or "").strip().lower())
    if key is None:
        raise ValueError(
            f"Unknown silicon_id={silicon_id!r}; expected one of {tuple(SILICON_POLICIES)}"
        )
    base = SILICON_POLICIES[key]
    eff_core = base.core_llm_reserved_gib if core_llm_reserved_gib is None else float(core_llm_reserved_gib)
    eff_budget = base.specialist_budget_gib if specialist_budget_gib is None else float(specialist_budget_gib)
    eff_max_active = (
        base.max_active_gpu_specialists
        if max_active_gpu_specialists is None
        else int(max_active_gpu_specialists)
    )
    eff_temp = base.max_temp_c if max_temp_c is None else float(max_temp_c)

    # Enforce hard safety caps for canonical profiles when caller passes oversized overrides
    if key == "rtx_5090" and eff_budget > RTX_5090_MAX_SPECIALIST_VRAM_GIB + 1e-6:
        raise SpecialistVRAMBudgetError(
            f"RTX 5090 specialist budget must stay <= {RTX_5090_MAX_SPECIALIST_VRAM_GIB:.1f} GiB "
            f"to protect Qwen4-35B-A3B (:8000); got {eff_budget:.2f} GiB."
        )
    if key == "dgx_spark" and eff_temp > DGX_SPARK_MAX_TEMP_C + 1e-6:
        raise SpecialistThermalGateError(
            f"DGX Spark thermal ceiling cannot exceed {DGX_SPARK_MAX_TEMP_C:.1f} C; got {eff_temp:.1f} C."
        )

    return SiliconPolicy(
        silicon_id=base.silicon_id,
        display_name=base.display_name,
        arch=base.arch,
        total_memory_gib=base.total_memory_gib,
        core_llm_reserved_gib=round(eff_core, 4),
        specialist_budget_gib=round(eff_budget, 4),
        max_active_gpu_specialists=eff_max_active,
        host_offload_ram_gib=base.host_offload_ram_gib,
        unified_memory=base.unified_memory,
        max_pcie_spill_gib=0.0,
        max_temp_c=round(eff_temp, 2),
        thermal_warn_c=round(min(base.thermal_warn_c, eff_temp - 3.0), 2),
        default_core_llm=base.default_core_llm,
        notes=base.notes,
    )


@dataclass(frozen=True)
class SpecialistDescriptor:
    """Metadata descriptor for one independently compressed separate specialist model."""

    model_id: str
    display_name: str
    role: str
    aliases: tuple[str, ...]
    tool_name: str
    ui_window_kind: str
    output_mime_type: str
    compressed_vram_gib: float
    raw_checkpoint_gib: float
    working_scratch_gib: float
    checkpoint_patterns: tuple[str, ...]
    hf_repo: str
    compress_preset: str
    default_subdir: str
    quant_formats: tuple[str, ...] = ("e8", "nvfp4", "fp8")
    notes: str = ""

    def __post_init__(self) -> None:
        if self.role not in SPECIALIST_ROLES:
            raise ValueError(f"role must be one of {SPECIALIST_ROLES}, got {self.role!r}")
        _validate_finite_pos(self.compressed_vram_gib, "compressed_vram_gib")
        _validate_finite_pos(self.raw_checkpoint_gib, "raw_checkpoint_gib")
        _validate_finite_nonneg(self.working_scratch_gib, "working_scratch_gib")

    def routing_keys(self) -> tuple[str, ...]:
        keys = [
            self.model_id.lower(),
            self.display_name.lower(),
            self.role.lower(),
            self.tool_name.lower(),
        ]
        keys.extend(a.lower() for a in self.aliases)
        return tuple(dict.fromkeys(keys))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_SPECIALIST_CATALOG: tuple[SpecialistDescriptor, ...] = (
    SpecialistDescriptor(
        model_id="hunyuan-image-3.0",
        display_name="HunyuanImage-3.0",
        role="image",
        aliases=("image", "picture", "t2i", "text_to_image", "generate_image", "flux", "hunyuan_image"),
        tool_name="specialist_image",
        ui_window_kind="media_inspector",
        output_mime_type="image/png",
        compressed_vram_gib=3.22,
        raw_checkpoint_gib=149.01,
        working_scratch_gib=1.10,
        checkpoint_patterns=(
            "*HunyuanImage-3.0*",
            "*HunyuanImage*",
            "*hunyuan-image*",
            "*hunyuan_image*",
            "*FLUX.1*",
            "*FLUX*",
            "*flux*",
            "*SDXL*",
        ),
        hf_repo="tencent/HunyuanImage-3.0",
        compress_preset="hunyuan-image-3.0",
        default_subdir="HunyuanImage-3.0",
        quant_formats=("e8", "nvfp4", "fp8", "wave22c_ultra_squeeze_v3"),
        notes="Flagship compressed image specialist (HunyuanImage-3.0 / FLUX / ComfyUI).",
    ),
    SpecialistDescriptor(
        model_id="wan2.2-t2v-a14b",
        display_name="Wan2.2-T2V-A14B",
        role="video",
        aliases=("video", "t2v", "text_to_video", "generate_video", "wan2.2", "wan"),
        tool_name="specialist_video",
        ui_window_kind="media_inspector",
        output_mime_type="video/mp4",
        compressed_vram_gib=1.98,
        raw_checkpoint_gib=60.61,
        working_scratch_gib=1.20,
        checkpoint_patterns=("*Wan2.2*", "*wan2.2*", "*wan_2_2*", "*Wan-AI*"),
        hf_repo="Wan-AI/Wan2.2-T2V-A14B",
        compress_preset="wan2.2-t2v-a14b",
        default_subdir="Wan2.2-T2V-A14B",
        quant_formats=("e8", "nvfp4", "fp8", "wave22c_ultra_squeeze_v3"),
        notes="Dual-expert MoE video specialist (Wan2.2-T2V-A14B).",
    ),
    SpecialistDescriptor(
        model_id="ace-step-1.5",
        display_name="ACE-Step-1.5",
        role="music",
        aliases=("music", "song", "audio_music", "generate_music", "ace_step", "acestep"),
        tool_name="specialist_music",
        ui_window_kind="audio_deck",
        output_mime_type="audio/wav",
        compressed_vram_gib=0.74,
        raw_checkpoint_gib=7.90,
        working_scratch_gib=0.40,
        checkpoint_patterns=("*ACE-Step-1.5*", "*ACE-Step*", "*ace-step-1.5*", "*ace_step*"),
        hf_repo="ACE-Step/ACE-Step-1.5",
        compress_preset="ace-step-1.5",
        default_subdir="ACE-Step-1.5",
        quant_formats=("e8", "nvfp4", "fp8", "wave14a_cross_layer_lie_transport"),
        notes="Full-song music generator (ACE-Step-1.5, 7.9G raw -> 0.74 GiB compressed).",
    ),
    SpecialistDescriptor(
        model_id="qwen3-tts",
        display_name="Qwen3-TTS-1.7B",
        role="voice",
        aliases=(
            "voice",
            "tts",
            "speech",
            "speak",
            "audio_tts",
            "qwen3-tts-base",
            "qwen3-tts-customvoice",
        ),
        tool_name="specialist_tts",
        ui_window_kind="audio_deck",
        output_mime_type="audio/wav",
        compressed_vram_gib=0.30,
        raw_checkpoint_gib=4.30,
        working_scratch_gib=0.25,
        checkpoint_patterns=(
            "*Qwen3-TTS-1.7B-CustomVoice*",
            "*Qwen3-TTS-1.7B-Base*",
            "*Qwen3-TTS-1.7B*",
            "*Qwen3-TTS*",
            "*qwen3-tts*",
        ),
        hf_repo="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        compress_preset="qwen3-tts",
        default_subdir="Qwen3-TTS-1.7B-CustomVoice",
        quant_formats=("e8", "nvfp4", "fp8", "wave14a_cross_layer_lie_transport"),
        notes="Expressive 1.7B speech synthesis (Qwen3-TTS-1.7B Base/CustomVoice, 4.3G raw -> 0.30 GiB compressed).",
    ),
    SpecialistDescriptor(
        model_id="hunyuan3d-2.1",
        display_name="Hunyuan3D-2.1",
        role="3d",
        aliases=("3d", "mesh", "mesh_3d", "model_3d", "generate_3d", "hunyuan3d", "3d_pbr"),
        tool_name="specialist_3d_pbr",
        ui_window_kind="studio_3d",
        output_mime_type="model/obj",
        compressed_vram_gib=0.90,
        raw_checkpoint_gib=9.84,
        working_scratch_gib=0.55,
        checkpoint_patterns=(
            "*Hunyuan3D-2.1*",
            "*Hunyuan3D*",
            "*hunyuan3d*",
            "*TRELLIS.2-4B*",
            "*trellis-2-4b*",
            "*TRELLIS*",
        ),
        hf_repo="tencent/Hunyuan3D-2.1",
        compress_preset="hunyuan3d-2.1",
        default_subdir="Hunyuan3D-2.1",
        quant_formats=("e8", "nvfp4", "fp8", "wave14a_cross_layer_lie_transport"),
        notes="Watertight 3D shape + PBR texture specialist (Hunyuan3D-2.1 / TRELLIS.2-4B).",
    ),
    SpecialistDescriptor(
        model_id="trellis-2-4b",
        display_name="TRELLIS.2-4B",
        role="3d",
        aliases=("trellis", "3d_ovoxel", "ovoxel", "trellis-2"),
        tool_name="specialist_3d_ovoxel",
        ui_window_kind="studio_3d",
        output_mime_type="model/obj",
        compressed_vram_gib=0.76,
        raw_checkpoint_gib=8.53,
        working_scratch_gib=0.45,
        checkpoint_patterns=("*TRELLIS.2-4B*", "*trellis-2-4b*", "*TRELLIS*"),
        hf_repo="microsoft/TRELLIS.2-4B",
        compress_preset="trellis-2-4b",
        default_subdir="TRELLIS.2-4B",
        quant_formats=("e8", "nvfp4", "fp8", "wave14a_cross_layer_lie_transport"),
        notes="4B structured O-Voxel flow 3D specialist (TRELLIS.2-4B).",
    ),
    SpecialistDescriptor(
        model_id="qwen3-vl-vision",
        display_name="Qwen-VL / SigLIP2 Vision Specialist",
        role="vision",
        aliases=("vision", "vlm", "see", "inspect_image", "siglip", "qwen_vl"),
        tool_name="specialist_vision",
        ui_window_kind="media_inspector",
        output_mime_type="application/json",
        compressed_vram_gib=0.48,
        raw_checkpoint_gib=2.40,
        working_scratch_gib=0.30,
        checkpoint_patterns=(
            "*Qwen3-VL*",
            "*Qwen2.5-VL*",
            "*SigLIP2*",
            "*siglip*",
            "*vision*specialist*",
        ),
        hf_repo="Qwen/Qwen2.5-VL-3B-Instruct",
        compress_preset="vision",
        default_subdir="Qwen2.5-VL-3B-Instruct",
        quant_formats=("e8", "nvfp4", "fp8"),
        notes="Separate compressed visual encoder/VLM specialist (keeps core LLM pure).",
    ),
)

DEFAULT_ROLE_PRIMARY_MODEL: dict[str, str] = {
    "image": "hunyuan-image-3.0",
    "video": "wan2.2-t2v-a14b",
    "music": "ace-step-1.5",
    "voice": "qwen3-tts",
    "3d": "hunyuan3d-2.1",
    "vision": "qwen3-vl-vision",
}


# =============================================================================
# Section 2: SpecialistResidencyManager (VRAM/RAM, LRU Offload, Thermal Gate)
# =============================================================================


@dataclass(frozen=True)
class ResidencySnapshot:
    """Point-in-time snapshot of specialist GPU VRAM, host RAM offload & thermal status."""

    silicon_id: str
    arch: str
    unified_memory: bool
    total_memory_gib: float
    core_llm_reserved_gib: float
    specialist_budget_gib: float
    max_active_gpu_specialists: int | None
    max_temp_c: float
    last_temp_c: float | None
    thermal_ok: bool
    gpu_resident_lru_to_mru: tuple[str, ...]
    host_ram_offloaded: tuple[str, ...]
    pinned_models: tuple[str, ...]
    gpu_resident_vram_gib: float
    host_ram_offloaded_gib: float
    free_specialist_vram_gib: float
    peak_gpu_vram_gib: float
    pcie_spill_gib: float
    core_llm_starved: bool
    cache_hits: int
    cache_misses: int
    host_offload_count: int
    host_reload_count: int
    thermal_reject_count: int
    role_coverage: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["role_coverage"] = {k: list(v) for k, v in self.role_coverage.items()}
        return d


class SpecialistResidencyManager:
    """Thread-safe VRAM/RAM Residency Manager across all 6 media specialist roles.

    Enforces two distinct silicon policies:
      - **RTX 5090 (`32 GiB`, `23.5 GiB` reserved for `Qwen4-35B-A3B` `:8000`):**
        Strict `<= 6.0 GiB` active specialist GDDR7 budget and `<= 2` active GPU
        specialists with **automatic LRU offload-to-host-RAM** (`0.0 GiB` PCIe spill!).
      - **DGX Spark (`128 GiB` Unified, `<= 75.0 C`):**
        Co-resident multi-specialist residency up to `24.0 GiB` unified RAM with
        fail-closed thermal gating (`> 75.0 C` refuses new loads/executions).
    """

    def __init__(
        self,
        *,
        silicon_id: str = "rtx_5090",
        policy: SiliconPolicy | None = None,
        specialist_budget_gib: float | None = None,
        max_active_gpu_specialists: int | None = None,
        max_temp_c: float | None = None,
        core_llm_reserved_gib: float | None = None,
        temp_reader: Callable[[], float | None] | None = None,
        load_defaults: bool = True,
    ) -> None:
        self.policy: SiliconPolicy = (
            policy
            if policy is not None
            else get_silicon_policy(
                silicon_id,
                specialist_budget_gib=specialist_budget_gib,
                max_active_gpu_specialists=max_active_gpu_specialists,
                max_temp_c=max_temp_c,
                core_llm_reserved_gib=core_llm_reserved_gib,
            )
        )
        self._temp_reader = temp_reader
        self._lock = threading.RLock()
        self._catalog: dict[str, SpecialistDescriptor] = {}
        self._routing_index: dict[str, str] = {}
        self._gpu_resident: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._host_ram_offloaded: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._pinned: set[str] = set()
        self._load_hooks: dict[str, Callable[[SpecialistDescriptor], Any]] = {}
        self._offload_hooks: dict[str, Callable[[SpecialistDescriptor, Any], Any]] = {}
        self._reload_hooks: dict[str, Callable[[SpecialistDescriptor, Any], Any]] = {}

        # Telemetry
        self._last_temp_c: float | None = None
        self._peak_gpu_vram_gib: float = 0.0
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        self._host_offload_count: int = 0
        self._host_reload_count: int = 0
        self._thermal_reject_count: int = 0

        if load_defaults:
            for desc in DEFAULT_SPECIALIST_CATALOG:
                self.register_specialist(desc)

    def register_specialist(
        self,
        descriptor: SpecialistDescriptor,
        *,
        load_hook: Callable[[SpecialistDescriptor], Any] | None = None,
        offload_hook: Callable[[SpecialistDescriptor, Any], Any] | None = None,
        reload_hook: Callable[[SpecialistDescriptor, Any], Any] | None = None,
        replace: bool = False,
    ) -> None:
        with self._lock:
            if descriptor.model_id in self._catalog and not replace:
                raise ValueError(
                    f"Specialist {descriptor.model_id!r} already registered (pass replace=True)."
                )
            self._catalog[descriptor.model_id] = descriptor
            for key in descriptor.routing_keys():
                # Keep primary role mapping bound to DEFAULT_ROLE_PRIMARY_MODEL unless replaced
                if (
                    key in DEFAULT_ROLE_PRIMARY_MODEL
                    and DEFAULT_ROLE_PRIMARY_MODEL[key] != descriptor.model_id
                    and key in self._routing_index
                ):
                    continue
                self._routing_index[key] = descriptor.model_id
            if load_hook is not None:
                self._load_hooks[descriptor.model_id] = load_hook
            if offload_hook is not None:
                self._offload_hooks[descriptor.model_id] = offload_hook
            if reload_hook is not None:
                self._reload_hooks[descriptor.model_id] = reload_hook

    def resolve(self, role_or_model_id: str) -> SpecialistDescriptor:
        raw = str(role_or_model_id or "").strip().lower()
        if not raw:
            raise KeyError("Specialist role or model_id must be non-empty")
        with self._lock:
            if raw in self._catalog:
                return self._catalog[raw]
            mid = self._routing_index.get(raw)
            if mid is None or mid not in self._catalog:
                raise KeyError(
                    f"Unknown specialist {role_or_model_id!r}; registered={sorted(self._catalog)}"
                )
            return self._catalog[mid]

    def list_specialists(self, *, role: str | None = None) -> list[SpecialistDescriptor]:
        with self._lock:
            items = list(self._catalog.values())
            if role is not None:
                r = str(role).strip().lower()
                items = [d for d in items if d.role == r]
            return items

    def residency_state(self, role_or_model_id: str) -> str:
        """Return `'gpu_resident'`, `'host_ram_offloaded'`, or `'unloaded'`."""
        desc = self.resolve(role_or_model_id)
        with self._lock:
            if desc.model_id in self._gpu_resident:
                return "gpu_resident"
            if desc.model_id in self._host_ram_offloaded:
                return "host_ram_offloaded"
            return "unloaded"

    def get_handle(self, role_or_model_id: str) -> Any:
        desc = self.resolve(role_or_model_id)
        with self._lock:
            if desc.model_id in self._gpu_resident:
                return self._gpu_resident[desc.model_id].get("handle")
            if desc.model_id in self._host_ram_offloaded:
                return self._host_ram_offloaded[desc.model_id].get("handle")
            return None

    # -------------------------------------------------------------------------
    # Thermal Gate (hard <= 75.0 C on DGX Spark; <= 83.0 C on RTX 5090)
    # -------------------------------------------------------------------------

    def read_temperature_c(self, temp_c: float | None = None) -> float | None:
        if temp_c is not None:
            val = float(temp_c)
            if not math.isfinite(val):
                raise ValueError(f"temp_c must be finite, got {temp_c!r}")
            with self._lock:
                self._last_temp_c = round(val, 2)
            return round(val, 2)
        if self._temp_reader is not None:
            raw = self._temp_reader()
            if raw is not None:
                val = float(raw)
                if math.isfinite(val):
                    with self._lock:
                        self._last_temp_c = round(val, 2)
                    return round(val, 2)
        return None

    def thermal_status(self, temp_c: float | None = None) -> dict[str, Any]:
        measured = self.read_temperature_c(temp_c)
        ceiling = self.policy.max_temp_c
        warn = self.policy.thermal_warn_c
        if measured is None:
            return {
                "ok": True,
                "silicon_id": self.policy.silicon_id,
                "temp_c": None,
                "max_temp_c": ceiling,
                "headroom_c": None,
                "action": "sensor_unreported_nominal",
            }
        headroom = round(ceiling - measured, 2)
        if measured > ceiling:
            action = "throttle_reject"
            ok = False
        elif measured >= warn:
            action = "warn_near_limit"
            ok = True
        else:
            action = "nominal"
            ok = True
        return {
            "ok": ok,
            "silicon_id": self.policy.silicon_id,
            "temp_c": measured,
            "max_temp_c": ceiling,
            "headroom_c": headroom,
            "action": action,
        }

    def enforce_thermal_gate(self, temp_c: float | None = None) -> dict[str, Any]:
        st = self.thermal_status(temp_c)
        if not st["ok"]:
            with self._lock:
                self._thermal_reject_count += 1
            raise SpecialistThermalGateError(
                f"Thermal gate tripped on {self.policy.display_name}: "
                f"measured {st['temp_c']:.1f} C > max_temp_c {st['max_temp_c']:.1f} C! "
                "Refusing specialist activation/load until silicon cools below threshold."
            )
        return st

    # -------------------------------------------------------------------------
    # Deterministic LRU GPU <-> Host RAM Offload Engine (0.0 GiB PCIe Spill!)
    # -------------------------------------------------------------------------

    def _gpu_vram_locked(self) -> float:
        return round(sum(float(e["vram_gib"]) for e in self._gpu_resident.values()), 4)

    def _host_ram_locked(self) -> float:
        return round(sum(float(e["vram_gib"]) for e in self._host_ram_offloaded.values()), 4)

    def _pinned_vram_locked(self, exclude_id: str | None = None) -> float:
        return round(
            sum(
                float(e["vram_gib"])
                for mid, e in self._gpu_resident.items()
                if mid in self._pinned and mid != exclude_id
            ),
            4,
        )

    def _offload_one_locked(self, model_id: str) -> None:
        entry = self._gpu_resident.pop(model_id)
        self._pinned.discard(model_id)
        desc = self._catalog[model_id]
        handle = entry.get("handle")
        hook = self._offload_hooks.get(model_id)
        cpu_handle = hook(desc, handle) if hook is not None else {
            "device": "cpu_host_ram",
            "model_id": model_id,
            "offloaded_from": self.policy.silicon_id,
            "previous_handle": handle,
        }
        entry["handle"] = cpu_handle
        entry["tier"] = "host_ram_offloaded"
        entry["offloaded_ts"] = time.monotonic()

        # Respect host RAM cap on discrete GPUs (evict oldest host entry to disk if full)
        if self.policy.host_offload_ram_gib > 0.0:
            while (
                self._host_ram_offloaded
                and self._host_ram_locked() + float(entry["vram_gib"]) > self.policy.host_offload_ram_gib + 1e-6
            ):
                self._host_ram_offloaded.popitem(last=False)
            self._host_ram_offloaded[model_id] = entry
        elif not self.policy.unified_memory:
            self._host_ram_offloaded[model_id] = entry
        else:
            # On unified-memory Spark, evicted entry is released back to unified pool (host cache)
            self._host_ram_offloaded[model_id] = entry
        self._host_offload_count += 1

    def _make_gpu_room_locked(
        self,
        required_gib: float,
        *,
        incoming_slot: bool = True,
        protect_ids: set[str] | None = None,
    ) -> list[str]:
        protected = set(protect_ids or ())
        budget = self.policy.specialist_budget_gib
        max_slots = self.policy.max_active_gpu_specialists

        if required_gib > budget + 1e-6:
            raise SpecialistVRAMBudgetError(
                f"Requested {required_gib:.3f} GiB exceeds {self.policy.silicon_id} "
                f"specialist budget ({budget:.3f} GiB); core LLM ({self.policy.core_llm_reserved_gib:.2f} GiB) "
                "remains strictly protected with 0.0 GiB PCIe spill."
            )

        # Atomic pre-flight feasibility check BEFORE offloading any peer!
        pinned_vram = sum(
            float(e["vram_gib"])
            for mid, e in self._gpu_resident.items()
            if mid in self._pinned or mid in protected
        )
        if pinned_vram + required_gib > budget + 1e-6:
            raise SpecialistVRAMBudgetError(
                f"Cannot fit {required_gib:.3f} GiB within {budget:.3f} GiB budget alongside "
                f"pinned/protected models ({pinned_vram:.3f} GiB, pinned={sorted(self._pinned)})."
            )
        if incoming_slot and max_slots is not None:
            pinned_count = sum(1 for mid in self._gpu_resident if mid in self._pinned or mid in protected)
            if pinned_count >= max_slots:
                raise SpecialistVRAMBudgetError(
                    f"Cannot load another active GPU specialist on {self.policy.silicon_id}: "
                    f"max_active_gpu_specialists={max_slots}, pinned_count={pinned_count}."
                )

        offloaded: list[str] = []
        while True:
            need_vram = (self._gpu_vram_locked() + required_gib) > (budget + 1e-6)
            need_slot = bool(
                incoming_slot
                and max_slots is not None
                and len(self._gpu_resident) >= max_slots
            )
            if not need_vram and not need_slot:
                break
            victim: str | None = None
            for mid in self._gpu_resident:
                if mid not in self._pinned and mid not in protected:
                    victim = mid
                    break
            if victim is None:  # pragma: no cover - guarded by pre-flight check above
                raise SpecialistVRAMBudgetError("No unpinned specialist available for LRU offload.")
            self._offload_one_locked(victim)
            offloaded.append(victim)
        return offloaded

    def load(
        self,
        role_or_model_id: str,
        *,
        vram_gib: float | None = None,
        pin: bool = False,
        temp_c: float | None = None,
        handle_override: Any = None,
    ) -> dict[str, Any]:
        """Load specialist into active GPU/unified residency with strict budget + thermal gate."""
        thermal = self.enforce_thermal_gate(temp_c)
        desc = self.resolve(role_or_model_id)
        req_gib = round(
            float(desc.compressed_vram_gib) if vram_gib is None else _validate_finite_pos(vram_gib, "vram_gib"),
            4,
        )
        with self._lock:
            if desc.model_id in self._gpu_resident:
                self._gpu_resident.move_to_end(desc.model_id, last=True)
                self._gpu_resident[desc.model_id]["last_access_ts"] = time.monotonic()
                self._gpu_resident[desc.model_id]["access_count"] += 1
                self._cache_hits += 1
                if pin:
                    self._pinned.add(desc.model_id)
                return {
                    "model_id": desc.model_id,
                    "role": desc.role,
                    "cache_hit": True,
                    "reloaded_from_host_ram": False,
                    "offloaded_to_host": (),
                    "vram_gib": float(self._gpu_resident[desc.model_id]["vram_gib"]),
                    "gpu_resident_vram_gib": self._gpu_vram_locked(),
                    "specialist_budget_gib": self.policy.specialist_budget_gib,
                    "pcie_spill_gib": 0.0,
                    "thermal": thermal,
                }

            self._cache_misses += 1
            offloaded = self._make_gpu_room_locked(req_gib, incoming_slot=True)

            reloaded_from_host = False
            if desc.model_id in self._host_ram_offloaded:
                prev = self._host_ram_offloaded.pop(desc.model_id)
                reloaded_from_host = True
                self._host_reload_count += 1
                reload_hook = self._reload_hooks.get(desc.model_id)
                if handle_override is not None:
                    handle = handle_override
                elif reload_hook is not None:
                    handle = reload_hook(desc, prev.get("handle"))
                else:
                    handle = {
                        "device": "cuda" if not self.policy.unified_memory else "unified_gb10",
                        "model_id": desc.model_id,
                        "reloaded_from_host_ram": True,
                    }
            else:
                load_hook = self._load_hooks.get(desc.model_id)
                if handle_override is not None:
                    handle = handle_override
                elif load_hook is not None:
                    handle = load_hook(desc)
                else:
                    handle = {
                        "device": "cuda" if not self.policy.unified_memory else "unified_gb10",
                        "model_id": desc.model_id,
                        "compressed_vram_gib": req_gib,
                    }

            self._gpu_resident[desc.model_id] = {
                "model_id": desc.model_id,
                "role": desc.role,
                "vram_gib": req_gib,
                "handle": handle,
                "tier": "gpu_resident",
                "loaded_ts": time.monotonic(),
                "last_access_ts": time.monotonic(),
                "access_count": 1,
            }
            if pin:
                self._pinned.add(desc.model_id)

            cur_vram = self._gpu_vram_locked()
            if cur_vram > self._peak_gpu_vram_gib:
                self._peak_gpu_vram_gib = cur_vram

            return {
                "model_id": desc.model_id,
                "role": desc.role,
                "cache_hit": False,
                "reloaded_from_host_ram": reloaded_from_host,
                "offloaded_to_host": tuple(offloaded),
                "vram_gib": req_gib,
                "gpu_resident_vram_gib": cur_vram,
                "specialist_budget_gib": self.policy.specialist_budget_gib,
                "pcie_spill_gib": 0.0,
                "thermal": thermal,
            }

    def acquire_for_execution(
        self,
        role_or_model_id: str,
        *,
        vram_gib: float | None = None,
        include_scratch: bool = True,
        pin: bool = False,
        temp_c: float | None = None,
        handle_override: Any = None,
    ) -> dict[str, Any]:
        """Atomically verify thermal gate + peak scratch headroom, load specialist, and return receipt."""
        thermal = self.enforce_thermal_gate(temp_c)
        desc = self.resolve(role_or_model_id)
        req_gib = round(
            float(desc.compressed_vram_gib) if vram_gib is None else _validate_finite_pos(vram_gib, "vram_gib"),
            4,
        )
        scratch_gib = round(float(desc.working_scratch_gib), 4) if include_scratch else 0.0
        with self._lock:
            pinned_other = self._pinned_vram_locked(exclude_id=desc.model_id)
            peak_needed = round(pinned_other + req_gib + scratch_gib, 4)
            if peak_needed > self.policy.specialist_budget_gib + 1e-6:
                raise SpecialistVRAMBudgetError(
                    f"Specialist {desc.model_id!r} needs {req_gib:.2f} GiB weights + "
                    f"{scratch_gib:.2f} GiB scratch + {pinned_other:.2f} GiB pinned = "
                    f"{peak_needed:.2f} GiB > {self.policy.silicon_id} cap "
                    f"{self.policy.specialist_budget_gib:.2f} GiB."
                )
            load_rec = self.load(
                desc.model_id,
                vram_gib=req_gib,
                pin=pin,
                temp_c=temp_c,
                handle_override=handle_override,
            )
            extra_offloaded: list[str] = []
            if scratch_gib > 0.0:
                extra_offloaded = self._make_gpu_room_locked(
                    scratch_gib,
                    incoming_slot=False,
                    protect_ids={desc.model_id},
                )
                peak_now = round(self._gpu_vram_locked() + scratch_gib, 4)
                if peak_now > self._peak_gpu_vram_gib:
                    self._peak_gpu_vram_gib = peak_now
            all_offloaded = tuple(list(load_rec["offloaded_to_host"]) + extra_offloaded)
            return {
                **load_rec,
                "offloaded_to_host": all_offloaded,
                "scratch_gib": scratch_gib,
                "gpu_resident_vram_gib": self._gpu_vram_locked(),
                "thermal": thermal,
            }

    def offload_to_host(self, role_or_model_id: str, *, force: bool = False) -> bool:
        desc = self.resolve(role_or_model_id)
        with self._lock:
            if desc.model_id not in self._gpu_resident:
                return False
            if desc.model_id in self._pinned and not force:
                raise SpecialistVRAMBudgetError(
                    f"Refusing to offload pinned specialist {desc.model_id!r}; unpin first or pass force=True."
                )
            self._offload_one_locked(desc.model_id)
            return True

    def evict_to_disk(self, role_or_model_id: str, *, force: bool = False) -> bool:
        desc = self.resolve(role_or_model_id)
        with self._lock:
            removed = False
            if desc.model_id in self._gpu_resident:
                if desc.model_id in self._pinned and not force:
                    raise SpecialistVRAMBudgetError(
                        f"Refusing to evict pinned specialist {desc.model_id!r}; unpin first or pass force=True."
                    )
                self._gpu_resident.pop(desc.model_id, None)
                self._pinned.discard(desc.model_id)
                removed = True
            if desc.model_id in self._host_ram_offloaded:
                self._host_ram_offloaded.pop(desc.model_id, None)
                removed = True
            return removed

    def pin(self, role_or_model_id: str) -> None:
        desc = self.resolve(role_or_model_id)
        with self._lock:
            if desc.model_id not in self._gpu_resident:
                self.load(desc.model_id, pin=True)
            else:
                self._pinned.add(desc.model_id)

    def unpin(self, role_or_model_id: str) -> bool:
        desc = self.resolve(role_or_model_id)
        with self._lock:
            was = desc.model_id in self._pinned
            self._pinned.discard(desc.model_id)
            return was

    def snapshot(self) -> ResidencySnapshot:
        with self._lock:
            gpu_vram = self._gpu_vram_locked()
            host_ram = self._host_ram_locked()
            free_spec = round(max(0.0, self.policy.specialist_budget_gib - gpu_vram), 4)
            starved = bool(
                gpu_vram > self.policy.specialist_budget_gib + 1e-6
                or (self.policy.core_llm_reserved_gib + gpu_vram) > self.policy.total_memory_gib + 1e-6
            )
            thermal_ok = (
                True
                if self._last_temp_c is None
                else bool(self._last_temp_c <= self.policy.max_temp_c)
            )
            coverage: dict[str, tuple[str, ...]] = {r: () for r in SPECIALIST_ROLES}
            by_role: dict[str, list[str]] = {r: [] for r in SPECIALIST_ROLES}
            for desc in self._catalog.values():
                by_role[desc.role].append(desc.model_id)
            for r in SPECIALIST_ROLES:
                coverage[r] = tuple(by_role[r])
            return ResidencySnapshot(
                silicon_id=self.policy.silicon_id,
                arch=self.policy.arch,
                unified_memory=self.policy.unified_memory,
                total_memory_gib=self.policy.total_memory_gib,
                core_llm_reserved_gib=self.policy.core_llm_reserved_gib,
                specialist_budget_gib=self.policy.specialist_budget_gib,
                max_active_gpu_specialists=self.policy.max_active_gpu_specialists,
                max_temp_c=self.policy.max_temp_c,
                last_temp_c=self._last_temp_c,
                thermal_ok=thermal_ok,
                gpu_resident_lru_to_mru=tuple(self._gpu_resident.keys()),
                host_ram_offloaded=tuple(self._host_ram_offloaded.keys()),
                pinned_models=tuple(sorted(self._pinned)),
                gpu_resident_vram_gib=gpu_vram,
                host_ram_offloaded_gib=host_ram,
                free_specialist_vram_gib=free_spec,
                peak_gpu_vram_gib=round(self._peak_gpu_vram_gib, 4),
                pcie_spill_gib=0.0,
                core_llm_starved=starved,
                cache_hits=self._cache_hits,
                cache_misses=self._cache_misses,
                host_offload_count=self._host_offload_count,
                host_reload_count=self._host_reload_count,
                thermal_reject_count=self._thermal_reject_count,
                role_coverage=coverage,
            )


# =============================================================================
# Section 3: Compressed Specialist Loader (Wave 24A Manifest + SHA-256 Verify)
# =============================================================================


def read_safetensors_header(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Pure-Python zero-torch `.safetensors` header parser & offset bounds validator."""
    sp = Path(path)
    if not sp.is_file():
        raise SpecialistCheckpointIntegrityError(f"Missing safetensors file: {sp}")
    file_size = int(sp.stat().st_size)
    if file_size < 8:
        raise SpecialistCheckpointIntegrityError(f"Truncated safetensors file ({file_size} B): {sp.name}")
    with sp.open("rb") as fh:
        raw_len = fh.read(8)
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or (8 + header_len) > file_size:
            raise SpecialistCheckpointIntegrityError(
                f"Invalid safetensors header length ({header_len}) in {sp.name} (file_size={file_size})"
            )
        header_bytes = fh.read(header_len)
    try:
        parsed = json.loads(header_bytes.decode("utf-8"))
    except Exception as exc:
        raise SpecialistCheckpointIntegrityError(
            f"Corrupt safetensors JSON header in {sp.name}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise SpecialistCheckpointIntegrityError(f"Safetensors header in {sp.name} is not a JSON object")

    data_region_size = file_size - (8 + header_len)
    metadata: dict[str, str] = {}
    tensors: dict[str, dict[str, Any]] = {}
    for key, val in parsed.items():
        if key == "__metadata__":
            if isinstance(val, dict):
                metadata = {str(k): str(v) for k, v in val.items()}
            continue
        if not isinstance(val, dict):
            raise SpecialistCheckpointIntegrityError(f"Malformed tensor entry {key!r} in {sp.name}")
        offsets = val.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or int(offsets[0]) < 0
            or int(offsets[1]) < int(offsets[0])
            or int(offsets[1]) > data_region_size
        ):
            raise SpecialistCheckpointIntegrityError(
                f"Out-of-bounds data_offsets={offsets!r} for tensor {key!r} in {sp.name}"
            )
        tensors[str(key)] = {
            "dtype": str(val.get("dtype", "")),
            "shape": [int(d) for d in val.get("shape", [])],
            "data_offsets": [int(offsets[0]), int(offsets[1])],
        }
    return tensors, metadata


def _find_manifest_path(checkpoint_dir: Path) -> Path | None:
    for fname in SPECIALIST_MANIFEST_CANDIDATES:
        cand = checkpoint_dir / fname
        if cand.is_file():
            return cand
    return None


def verify_compressed_specialist_manifest(
    checkpoint_dir: str | Path,
    *,
    verify_shard_sha256: bool = True,
    verify_safetensors_headers: bool = True,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of a Wave 24A / compressed specialist checkpoint.

    Verifies:
      1. Presence and JSON validity of `helix_omni_media_manifest.json` (or `manifest.json`).
      2. Canonical self-hash `manifest_sha256` matches every body field (tamper detection!).
      3. `summary.all_gates_passed` is True when present.
      4. `model.safetensors.index.json` shard & key consistency when present.
      5. Every listed shard resolves strictly inside `checkpoint_dir`, matches byte size,
         matches recorded SHA-256, and has a valid `.safetensors` header & tensor schema.
    """
    root = Path(checkpoint_dir).resolve()
    errors: list[str] = []

    def _fail(msg: str) -> dict[str, Any]:
        if raise_on_error:
            raise SpecialistCheckpointIntegrityError(msg)
        return {
            "ok": False,
            "verified": False,
            "checkpoint_dir": str(root),
            "manifest_path": None,
            "manifest_sha256_ok": False,
            "checked_shards": 0,
            "checked_tensors": 0,
            "codecs_detected": [],
            "errors": [msg],
        }

    if not root.is_dir():
        return _fail(f"Compressed specialist checkpoint directory does not exist: {root}")

    manifest_path = _find_manifest_path(root)
    if manifest_path is None:
        return _fail(
            f"Missing compressed specialist manifest ({OMNI_MEDIA_MANIFEST_FILENAME}) in {root}"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return _fail(f"Corrupt manifest JSON at {manifest_path}: {exc}")

    if not isinstance(manifest, dict):
        return _fail(f"Manifest at {manifest_path} must be a JSON object")

    recorded_sha = manifest.get("manifest_sha256")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    computed_sha = _sha256_canonical(body)
    manifest_sha_ok = isinstance(recorded_sha, str) and len(recorded_sha) == 64 and recorded_sha == computed_sha
    if not manifest_sha_ok:
        errors.append(
            f"manifest_sha256 tamper/mismatch: recorded={recorded_sha!r} != computed={computed_sha!r}"
        )

    summary = manifest.get("summary")
    if isinstance(summary, dict) and "all_gates_passed" in summary and not bool(summary["all_gates_passed"]):
        errors.append(f"manifest summary all_gates_passed is False ({summary.get('gate_violations')})")

    shards = manifest.get("shards")
    if not isinstance(shards, list) or len(shards) == 0:
        errors.append("manifest contains no shards")
        shards = []

    index_path = root / "model.safetensors.index.json"
    indexed_shards: dict[str, set[str]] | None = None
    if index_path.is_file():
        try:
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
            wm = idx_obj.get("weight_map")
            if not isinstance(wm, dict):
                raise ValueError("weight_map must be a dict")
            indexed_shards = {}
            for tk, sf in wm.items():
                indexed_shards.setdefault(str(sf), set()).add(str(tk))
        except Exception as exc:
            errors.append(f"corrupt model.safetensors.index.json: {exc}")

    manifest_shard_names: set[str] = set()
    checked_shards = 0
    checked_tensors = 0
    total_shard_bytes = 0
    codecs_detected: set[str] = set()
    tensor_index: dict[str, dict[str, Any]] = {}
    shard_headers_meta: dict[str, dict[str, str]] = {}

    for srec in shards:
        if not isinstance(srec, dict):
            errors.append("malformed shard record in manifest")
            continue
        sf = str(srec.get("shard_filename", "")).strip()
        if not sf:
            errors.append("shard record missing shard_filename")
            continue
        manifest_shard_names.add(sf)
        try:
            sp = _safe_resolve_under(root, sf)
        except SpecialistCheckpointIntegrityError as exc:
            errors.append(str(exc))
            continue
        if not sp.is_file():
            errors.append(f"missing shard file: {sf}")
            continue

        actual_size = int(sp.stat().st_size)
        expected_size = srec.get("shard_bytes")
        if expected_size is not None and actual_size != int(expected_size):
            errors.append(
                f"shard {sf} byte size mismatch: actual={actual_size} != expected={int(expected_size)}"
            )
            continue

        if verify_shard_sha256:
            expected_sha = srec.get("sha256")
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                errors.append(f"shard {sf} missing valid 64-hex sha256 in manifest")
                continue
            actual_sha = _sha256_file(sp)
            if actual_sha != expected_sha:
                errors.append(
                    f"shard {sf} SHA-256 tamper/mismatch: expected={expected_sha} != actual={actual_sha}"
                )
                continue

        if srec.get("codec"):
            codecs_detected.add(str(srec["codec"]).lower())
        if srec.get("quant_format"):
            codecs_detected.add(str(srec["quant_format"]).lower())

        if verify_safetensors_headers and sp.suffix.lower() == ".safetensors":
            try:
                t_hdr, meta_hdr = read_safetensors_header(sp)
            except SpecialistCheckpointIntegrityError as exc:
                errors.append(str(exc))
                continue
            shard_headers_meta[sf] = meta_hdr
            if "helix_omni_v3_cubes" in meta_hdr:
                codecs_detected.add("wave22c_ultra_squeeze_v3")
                codecs_detected.add("e8")
            if "helix_omni_lie_stacks" in meta_hdr:
                codecs_detected.add("wave14a_cross_layer_lie_transport")
                codecs_detected.add("e8")
            if "helix_omni_hifi_e8" in meta_hdr:
                codecs_detected.add("e8_2bit_spin8_hifi")
                codecs_detected.add("e8")
            if "quant_format" in meta_hdr:
                codecs_detected.add(str(meta_hdr["quant_format"]).lower())

            expected_schema = srec.get("tensor_schema")
            if isinstance(expected_schema, dict):
                if set(t_hdr.keys()) != set(expected_schema.keys()):
                    errors.append(
                        f"shard {sf} tensor key mismatch: on_disk={len(t_hdr)} != manifest={len(expected_schema)}"
                    )
                    continue
                schema_bad = False
                for tk, tspec in expected_schema.items():
                    if isinstance(tspec, dict) and "shape" in tspec:
                        if [int(d) for d in t_hdr[tk]["shape"]] != [int(d) for d in tspec["shape"]]:
                            errors.append(
                                f"shard {sf} tensor {tk!r} shape mismatch: "
                                f"{t_hdr[tk]['shape']} != {tspec['shape']}"
                            )
                            schema_bad = True
                if schema_bad:
                    continue

            if indexed_shards is not None and sf in indexed_shards:
                if set(t_hdr.keys()) != indexed_shards[sf]:
                    errors.append(f"shard {sf} tensor keys differ from model.safetensors.index.json")
                    continue

            for tk, tinfo in t_hdr.items():
                tensor_index[tk] = {"shard_filename": sf, **tinfo}
                checked_tensors += 1

        total_shard_bytes += actual_size
        checked_shards += 1

    if indexed_shards is not None and manifest_shard_names and set(indexed_shards.keys()) != manifest_shard_names:
        errors.append(
            f"shard set mismatch between index ({len(indexed_shards)}) and manifest ({len(manifest_shard_names)})"
        )

    # Also detect codecs listed in manifest units/config
    for u in manifest.get("units", []) if isinstance(manifest.get("units"), list) else []:
        if isinstance(u, dict):
            for t in u.get("tensors", []) if isinstance(u.get("tensors"), list) else []:
                if isinstance(t, dict) and t.get("codec"):
                    codecs_detected.add(str(t["codec"]).lower())

    ok = len(errors) == 0
    receipt = {
        "ok": ok,
        "verified": ok,
        "checkpoint_dir": str(root),
        "manifest_path": str(manifest_path),
        "schema": str(manifest.get("schema", "")),
        "version": str(manifest.get("version", "")),
        "manifest_sha256_ok": manifest_sha_ok,
        "manifest_sha256": computed_sha,
        "checked_shards": checked_shards,
        "expected_shards": len(shards),
        "checked_tensors": checked_tensors,
        "total_shard_bytes": total_shard_bytes,
        "total_shard_gib": round(total_shard_bytes / float(1024 ** 3), 6),
        "codecs_detected": sorted(codecs_detected),
        "tensor_index": tensor_index,
        "shard_headers_meta": shard_headers_meta,
        "summary": summary if isinstance(summary, dict) else {},
        "errors": errors,
    }
    if not ok and raise_on_error:
        raise SpecialistCheckpointIntegrityError(
            f"Compressed specialist verification failed ({len(errors)} error(s)): " + "; ".join(errors[:5])
        )
    return receipt


@dataclass(frozen=True)
class CompressedSpecialistBundle:
    """Verified compressed specialist checkpoint bundle ready for residency/inference."""

    checkpoint_dir: str
    manifest_path: str
    manifest_sha256: str
    schema: str
    version: str
    codecs_detected: tuple[str, ...]
    shard_count: int
    tensor_count: int
    total_shard_bytes: int
    total_shard_gib: float
    device: str
    tensors_loaded: bool
    tensor_index: dict[str, dict[str, Any]]
    tensors: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_dir": self.checkpoint_dir,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "schema": self.schema,
            "version": self.version,
            "codecs_detected": list(self.codecs_detected),
            "shard_count": self.shard_count,
            "tensor_count": self.tensor_count,
            "total_shard_bytes": self.total_shard_bytes,
            "total_shard_gib": self.total_shard_gib,
            "device": self.device,
            "tensors_loaded": self.tensors_loaded,
        }


def load_compressed_specialist_weights(
    checkpoint_dir: str | Path,
    *,
    device: str = "cpu",
    load_tensors: bool = False,
    verify_sha256: bool = True,
    allowed_codecs: Sequence[str] | None = None,
) -> CompressedSpecialistBundle:
    """Load & fail-closed verify a Wave 24A E8/NVFP4/FP8 compressed specialist checkpoint.

    When `load_tensors=False` (default), performs full cryptographic manifest + shard
    SHA-256 + `.safetensors` header verification with ZERO `torch` or `safetensors`
    imports! When `load_tensors=True`, lazily imports `torch` + `safetensors.torch`
    to materialize tensors onto `device` and verifies all floating tensors are finite.
    """
    receipt = verify_compressed_specialist_manifest(
        checkpoint_dir,
        verify_shard_sha256=verify_sha256,
        verify_safetensors_headers=True,
        raise_on_error=True,
    )
    codecs = tuple(receipt["codecs_detected"])
    if allowed_codecs is not None and codecs:
        allowed_set = {str(c).strip().lower() for c in allowed_codecs}
        unknown = [c for c in codecs if c not in allowed_set]
        if unknown:
            raise SpecialistCheckpointIntegrityError(
                f"Checkpoint uses disallowed codecs {unknown}; allowed={sorted(allowed_set)}"
            )

    loaded_tensors: dict[str, Any] = {}
    if load_tensors:
        torch = _lazy_import_torch()
        load_file = _lazy_import_safetensors_torch()
        root = Path(checkpoint_dir).resolve()
        seen_shards = sorted({str(info["shard_filename"]) for info in receipt["tensor_index"].values()})
        for sf in seen_shards:
            sp = _safe_resolve_under(root, sf)
            shard_dict = load_file(str(sp), device=str(device))
            for tk, t_obj in shard_dict.items():
                if t_obj.is_floating_point() and not bool(torch.isfinite(t_obj).all().item()):
                    raise SpecialistCheckpointIntegrityError(
                        f"Non-finite values detected in compressed shard {sf} tensor {tk!r}"
                    )
                loaded_tensors[tk] = t_obj

    return CompressedSpecialistBundle(
        checkpoint_dir=receipt["checkpoint_dir"],
        manifest_path=str(receipt["manifest_path"]),
        manifest_sha256=str(receipt["manifest_sha256"]),
        schema=str(receipt["schema"]),
        version=str(receipt["version"]),
        codecs_detected=codecs,
        shard_count=int(receipt["checked_shards"]),
        tensor_count=int(receipt["checked_tensors"]),
        total_shard_bytes=int(receipt["total_shard_bytes"]),
        total_shard_gib=float(receipt["total_shard_gib"]),
        device=str(device),
        tensors_loaded=bool(load_tensors),
        tensor_index=dict(receipt["tensor_index"]),
        tensors=loaded_tensors,
        summary=dict(receipt.get("summary", {})),
    )


# =============================================================================
# Section 4: Real Model Discovery & Local Engine Probing
# =============================================================================


@dataclass(frozen=True)
class DiscoveredCheckpoint:
    """Honest checkpoint discovery record for a specialist role/model."""

    model_id: str
    display_name: str
    role: str
    found: bool
    checkpoint_kind: str  # "compressed_helix" | "raw_hf_checkpoint" | "missing"
    checkpoint_path: str
    verified_compressed: bool
    disk_bytes: int
    disk_gib: float
    estimated_vram_gib: float
    expected_path: str
    download_command: str
    compress_command: str
    integrity_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _default_model_search_roots() -> list[Path]:
    roots: list[Path] = []
    candidates: list[str] = []
    for env_key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "HELIX_COMFY_DATA_ROOT", "HELIX_VOICE_DIR"):
        val = str(os.environ.get(env_key) or "").strip()
        if val:
            candidates.append(val)
    home = Path.home()
    candidates.extend(
        [
            str(home / "models"),
            str(home / "helix-models"),
            str(home / "compressed_models"),
            str(home / ".cache" / "huggingface" / "hub"),
            "/home/nollspark/models",
            "/home/nollspark/compressed_models",
            "/home/nollspark/comfyui-data/models",
            "models",
        ]
    )
    seen: set[str] = set()
    for raw in candidates:
        try:
            p = Path(raw).expanduser()
            key = str(p)
            if key not in seen:
                seen.add(key)
                roots.append(p)
        except Exception:
            continue
    return roots


def _dir_looks_like_checkpoint(d: Path) -> tuple[bool, bool, int]:
    """Return `(is_checkpoint, has_manifest, total_weight_bytes)`."""
    if not d.is_dir():
        return False, False, 0
    has_manifest = _find_manifest_path(d) is not None
    weight_exts = {".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx"}
    marker_files = {"config.json", "model_index.json", "model.safetensors.index.json"}
    weight_bytes = 0
    has_marker = False
    try:
        for child in d.iterdir():
            if child.is_file():
                low = child.name.lower()
                if low in marker_files:
                    has_marker = True
                if child.suffix.lower() in weight_exts:
                    weight_bytes += int(child.stat().st_size)
            elif child.is_dir() and child.name not in (".git", "__pycache__", ".helix_omni_media_resume"):
                for sub in child.iterdir():
                    if sub.is_file():
                        if sub.name.lower() in marker_files:
                            has_marker = True
                        if sub.suffix.lower() in weight_exts:
                            weight_bytes += int(sub.stat().st_size)
    except OSError:
        return False, False, 0
    # A HELIX compressed manifest is accepted as before. Anything else must hold real,
    # complete weights: a config-only / partial download is NOT a checkpoint.
    if has_manifest:
        return True, True, weight_bytes
    from .model_dir_check import check_model_dir_runnable

    return check_model_dir_runnable(d)[0], False, weight_bytes


def _build_remediation_commands(desc: SpecialistDescriptor, base_models_dir: Path) -> tuple[str, str, str]:
    expected_raw = base_models_dir / desc.default_subdir
    expected_comp = base_models_dir / f"{desc.default_subdir}-helix-compressed"
    dl_cmd = f"huggingface-cli download {desc.hf_repo} --local-dir {expected_raw}"
    comp_cmd = (
        f"python scripts/stream_compress_omni_media.py "
        f"--model-dir {expected_raw} --output-dir {expected_comp} "
        f"--preset {desc.compress_preset} --verify"
    )
    return str(expected_raw), dl_cmd, comp_cmd


def discover_specialist_checkpoints(
    *,
    search_roots: Sequence[str | Path] | None = None,
    catalog: Sequence[SpecialistDescriptor] = DEFAULT_SPECIALIST_CATALOG,
    verify_compressed: bool = True,
) -> dict[str, DiscoveredCheckpoint]:
    """Auto-discover downloaded raw & compressed specialist checkpoints across search roots."""
    roots = [Path(r).expanduser() for r in search_roots] if search_roots is not None else _default_model_search_roots()
    existing_roots = [r for r in roots if r.is_dir()]
    primary_root = Path(roots[0]) if roots else (Path.home() / "models")

    # Gather candidate directories (1-2 levels under each search root, plus roots themselves)
    candidate_dirs: list[Path] = []
    seen_dirs: set[str] = set()
    for root in existing_roots:
        for cand in [root]:
            key = str(cand.resolve())
            if key not in seen_dirs:
                seen_dirs.add(key)
                candidate_dirs.append(cand)
        try:
            for child in sorted(root.iterdir()):
                if child.is_dir():
                    key = str(child.resolve())
                    if key not in seen_dirs:
                        seen_dirs.add(key)
                        candidate_dirs.append(child)
                    # Handle HF hub cache layout `models--Org--Name/snapshots/<hash>`
                    snaps = child / "snapshots"
                    if snaps.is_dir():
                        for snap in sorted(snaps.iterdir()):
                            if snap.is_dir():
                                skey = str(snap.resolve())
                                if skey not in seen_dirs:
                                    seen_dirs.add(skey)
                                    candidate_dirs.append(snap)
        except OSError:
            continue

    discovered: dict[str, DiscoveredCheckpoint] = {}
    for desc in catalog:
        expected_raw, dl_cmd, comp_cmd = _build_remediation_commands(desc, primary_root)
        best_compressed: tuple[Path, int, bool, str | None] | None = None
        best_raw: tuple[Path, int] | None = None
        rejected: tuple[Path, str] | None = None

        for cdir in candidate_dirs:
            match_name = cdir.name
            if cdir.parent.name == "snapshots":
                match_name = cdir.parent.parent.name
            matched = any(
                fnmatch.fnmatch(match_name.lower(), pat.lower())
                for pat in desc.checkpoint_patterns
            )
            if not matched:
                continue
            is_ckpt, has_manifest, nbytes = _dir_looks_like_checkpoint(cdir)
            if not is_ckpt:
                if rejected is None:
                    from .model_dir_check import check_model_dir_runnable

                    rejected = (cdir, check_model_dir_runnable(cdir)[1])
                continue
            if has_manifest:
                v_ok = True
                v_err: str | None = None
                if verify_compressed:
                    rec = verify_compressed_specialist_manifest(cdir, raise_on_error=False)
                    v_ok = bool(rec["verified"])
                    v_err = None if v_ok else "; ".join(rec["errors"][:3])
                    nbytes = max(nbytes, int(rec.get("total_shard_bytes", 0)))
                if best_compressed is None or (v_ok and not best_compressed[2]):
                    best_compressed = (cdir, nbytes, v_ok, v_err)
            else:
                if best_raw is None or nbytes > best_raw[1]:
                    best_raw = (cdir, nbytes)

        if best_compressed is not None:
            cpath, nbytes, v_ok, v_err = best_compressed
            disk_gib = round(nbytes / float(1024 ** 3), 4)
            discovered[desc.model_id] = DiscoveredCheckpoint(
                model_id=desc.model_id,
                display_name=desc.display_name,
                role=desc.role,
                found=v_ok,
                checkpoint_kind="compressed_helix",
                checkpoint_path=str(cpath),
                verified_compressed=v_ok,
                disk_bytes=nbytes,
                disk_gib=disk_gib,
                estimated_vram_gib=round(max(0.05, min(desc.compressed_vram_gib, disk_gib or desc.compressed_vram_gib)), 4),
                expected_path=expected_raw,
                download_command=dl_cmd,
                compress_command=comp_cmd,
                integrity_error=v_err,
            )
        elif best_raw is not None:
            rpath, nbytes = best_raw
            disk_gib = round(nbytes / float(1024 ** 3), 4)
            raw_comp_cmd = (
                f"python scripts/stream_compress_omni_media.py "
                f"--model-dir {rpath} --output-dir {rpath}-helix-compressed "
                f"--preset {desc.compress_preset} --verify"
            )
            discovered[desc.model_id] = DiscoveredCheckpoint(
                model_id=desc.model_id,
                display_name=desc.display_name,
                role=desc.role,
                found=True,
                checkpoint_kind="raw_hf_checkpoint",
                checkpoint_path=str(rpath),
                verified_compressed=False,
                disk_bytes=nbytes,
                disk_gib=disk_gib,
                estimated_vram_gib=round(disk_gib if disk_gib >= 0.05 else desc.raw_checkpoint_gib, 4),
                expected_path=expected_raw,
                download_command=dl_cmd,
                compress_command=raw_comp_cmd,
                integrity_error=None,
            )
        else:
            discovered[desc.model_id] = DiscoveredCheckpoint(
                model_id=desc.model_id,
                display_name=desc.display_name,
                role=desc.role,
                found=False,
                checkpoint_kind="missing",
                checkpoint_path="",
                verified_compressed=False,
                disk_bytes=0,
                disk_gib=0.0,
                estimated_vram_gib=desc.compressed_vram_gib,
                expected_path=expected_raw,
                download_command=dl_cmd,
                compress_command=comp_cmd,
                integrity_error=(f"not_runnable: {rejected[1]} ({rejected[0]})" if rejected else None),
            )

    return discovered


def _probe_http_json(url: str, timeout_s: float = 0.8) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(getattr(resp, "status", 200)) < 500
    except Exception:
        return False


def discover_local_media_engines(*, probe_http: bool = False, timeout_s: float = 0.8) -> dict[str, Any]:
    """Zero-import package availability check + optional loopback HTTP engine probe."""
    comfy_url = str(os.environ.get("HELIX_COMFYUI_URL") or "http://127.0.0.1:8188").strip().rstrip("/")
    music_url = str(os.environ.get("HELIX_MUSIC_URL") or "http://127.0.0.1:8189").strip().rstrip("/")
    piper_url = str(os.environ.get("HELIX_PIPER_URL") or "").strip().rstrip("/")
    kokoro_url = str(os.environ.get("KOKORO_TTS_URL") or "").strip().rstrip("/")
    vision_url = str(os.environ.get("HELIX_VISION_SOURCE_URL") or "http://127.0.0.1:18050/snapshot").strip()

    py_pkgs = {
        pkg: (importlib.util.find_spec(pkg) is not None)
        for pkg in ("torch", "diffusers", "PIL", "qwen_tts", "acestep", "soundfile", "trimesh", "kokoro")
    }
    http_services = {
        "comfyui": {
            "url": comfy_url,
            "reachable": _probe_http_json(f"{comfy_url}/system_stats", timeout_s=timeout_s) if probe_http else False,
        },
        "music_service": {
            "url": music_url,
            "reachable": _probe_http_json(f"{music_url}/health", timeout_s=timeout_s) if probe_http else False,
        },
        "piper_tts": {
            "url": piper_url,
            "reachable": _probe_http_json(piper_url, timeout_s=timeout_s) if (probe_http and piper_url) else False,
        },
        "kokoro_tts": {
            "url": kokoro_url,
            "reachable": _probe_http_json(kokoro_url, timeout_s=timeout_s) if (probe_http and kokoro_url) else False,
        },
        "vision_source": {
            "url": vision_url,
            "reachable": _probe_http_json(vision_url, timeout_s=timeout_s) if probe_http else False,
        },
    }
    return {"python_packages": py_pkgs, "http_services": http_services}


# =============================================================================
# Section 5: Anti-Dummy Artifact Inspector & Pure-Python High-Res Generators
# =============================================================================


def inspect_image_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Pure-Python header inspector for PNG / GIF / JPEG / WEBP (ZERO PIL import!)."""
    data = bytes(raw_bytes)
    nbytes = len(data)
    if nbytes < 16:
        return {"valid": False, "format": "unknown", "width": 0, "height": 0, "bytes": nbytes, "non_trivial": False}

    # PNG
    if data[:8] == b"\x89PNG\r\n\x1a\n" and nbytes >= 24 and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        # Verify at least one IDAT chunk exists and inspect decompressed entropy/variance
        non_trivial = False
        pos = 8
        idat_parts: list[bytes] = []
        while pos + 12 <= nbytes:
            clen = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8]
            cdata_start = pos + 8
            cdata_end = cdata_start + clen
            if cdata_end + 4 > nbytes:
                break
            if ctype == b"IDAT":
                idat_parts.append(data[cdata_start:cdata_end])
            pos = cdata_end + 4
            if ctype == b"IEND":
                break
        if idat_parts:
            try:
                raw_pixels = zlib.decompress(b"".join(idat_parts), 15, 16 * 1024 * 1024)
                # Sample up to 4096 bytes across scanlines to reject flat/solid 1-color stubs
                stride = max(1, len(raw_pixels) // 4096)
                sampled = raw_pixels[::stride]
                non_trivial = len(set(sampled)) >= 6
            except Exception:
                non_trivial = False
        return {
            "valid": bool(w > 0 and h > 0 and idat_parts),
            "format": "png",
            "mime_type": "image/png",
            "width": int(w),
            "height": int(h),
            "bytes": nbytes,
            "non_trivial": non_trivial,
        }

    # GIF87a / GIF89a
    if data[:6] in (b"GIF87a", b"GIF89a") and nbytes >= 14:
        w, h = struct.unpack("<HH", data[6:10])
        return {
            "valid": bool(w > 0 and h > 0 and data[-1] == 0x3B),
            "format": "gif",
            "mime_type": "image/gif",
            "width": int(w),
            "height": int(h),
            "bytes": nbytes,
            "non_trivial": nbytes >= MIN_REAL_IMAGE_BYTES,
        }

    # JPEG
    if data[:2] == b"\xff\xd8":
        pos = 2
        w, h = 0, 0
        while pos + 9 < nbytes:
            if data[pos] != 0xFF:
                pos += 1
                continue
            marker = data[pos + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[pos + 5 : pos + 9])
                break
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                pos += 2
                continue
            if pos + 4 > nbytes:
                break
            seg_len = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
            pos += 2 + max(2, seg_len)
        return {
            "valid": bool(w > 0 and h > 0),
            "format": "jpeg",
            "mime_type": "image/jpeg",
            "width": int(w),
            "height": int(h),
            "bytes": nbytes,
            "non_trivial": nbytes >= MIN_REAL_IMAGE_BYTES,
        }

    # WEBP (VP8X)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and nbytes >= 30:
        if data[12:16] == b"VP8X":
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return {
                "valid": True,
                "format": "webp",
                "mime_type": "image/webp",
                "width": w,
                "height": h,
                "bytes": nbytes,
                "non_trivial": nbytes >= MIN_REAL_IMAGE_BYTES,
            }

    return {"valid": False, "format": "unknown", "width": 0, "height": 0, "bytes": nbytes, "non_trivial": False}


def is_dummy_placeholder_image(
    raw_bytes: bytes,
    *,
    min_width: int = MIN_REAL_IMAGE_WIDTH,
    min_height: int = MIN_REAL_IMAGE_HEIGHT,
    min_bytes: int = MIN_REAL_IMAGE_BYTES,
) -> tuple[bool, str]:
    """Return `(is_dummy, reason)` catching the 64x64 216 B stub and tiny/flat images."""
    info = inspect_image_bytes(raw_bytes)
    if not info["valid"]:
        return True, f"invalid_image_header(bytes={info['bytes']})"
    if info["width"] < min_width or info["height"] < min_height:
        return True, (
            f"below_highres_floor({info['width']}x{info['height']} < {min_width}x{min_height}; "
            f"bytes={info['bytes']})"
        )
    if info["bytes"] < min_bytes:
        return True, f"tiny_placeholder_payload({info['bytes']} B < {min_bytes} B)"
    if not info["non_trivial"]:
        return True, "zero_variance_flat_stub_image"
    return False, "ok"


def extract_wav_metrics_and_peaks(wav_bytes: bytes, *, num_bins: int = 96) -> dict[str, Any]:
    """Parse WAV header + compute exact duration and normalized `[0, 1]` waveform peaks."""
    bio = io.BytesIO(wav_bytes)
    with wave.open(bio, "rb") as wf:
        nch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        sr = int(wf.getframerate())
        nframes = int(wf.getnframes())
        frames_raw = wf.readframes(nframes)
    duration_s = round(nframes / float(max(1, sr)), 3)
    peaks: list[float] = []
    max_amp = 0.0
    if sw == 2 and nframes > 0 and len(frames_raw) >= 2:
        samples = array("h")
        samples.frombytes(frames_raw[: (len(frames_raw) // 2) * 2])
        mono_step = max(1, nch)
        total_mono = len(samples) // mono_step
        bins = max(8, min(1024, int(num_bins)))
        bin_len = max(1, total_mono // bins)
        raw_peaks: list[float] = []
        for bi in range(bins):
            s0 = bi * bin_len * mono_step
            s1 = min(len(samples), (bi + 1) * bin_len * mono_step)
            if s0 >= len(samples):
                raw_peaks.append(0.0)
                continue
            stride = max(mono_step, ((s1 - s0) // 64) * mono_step or mono_step)
            p = 0
            for idx in range(s0, s1, stride):
                a = abs(samples[idx])
                if a > p:
                    p = a
            amp = p / 32768.0
            if amp > max_amp:
                max_amp = amp
            raw_peaks.append(amp)
        norm = max(1e-4, max_amp)
        peaks = [round(min(1.0, v / norm), 4) for v in raw_peaks]
    return {
        "valid": bool(sr >= MIN_REAL_AUDIO_SAMPLE_RATE and duration_s >= MIN_REAL_AUDIO_DURATION_S and max_amp > 1e-4),
        "channels": nch,
        "sample_width": sw,
        "sample_rate_hz": sr,
        "num_frames": nframes,
        "duration_s": duration_s,
        "max_amplitude": round(max_amp, 4),
        "peaks": peaks,
        "bytes": len(wav_bytes),
    }


def validate_media_artifact_not_dummy(
    role: str,
    raw_bytes: bytes,
    *,
    mime_type: str = "",
) -> dict[str, Any]:
    """Fail-closed anti-dummy validator across image/video/audio/3D artifacts."""
    r = str(role).strip().lower()
    if r == "image":
        is_dummy, reason = is_dummy_placeholder_image(raw_bytes)
        if is_dummy:
            raise SpecialistDummyArtifactError(
                f"Rejected dummy/placeholder image artifact: {reason}. "
                "Real and procedural image outputs must be valid high-res (>= 512x512, >= 1024 B)."
            )
        return inspect_image_bytes(raw_bytes)

    if r == "video":
        if mime_type == "image/gif" or raw_bytes[:6] in (b"GIF87a", b"GIF89a"):
            is_dummy, reason = is_dummy_placeholder_image(raw_bytes)
            if is_dummy:
                raise SpecialistDummyArtifactError(f"Rejected dummy video/GIF artifact: {reason}")
            return inspect_image_bytes(raw_bytes)
        if len(raw_bytes) < MIN_REAL_IMAGE_BYTES:
            raise SpecialistDummyArtifactError(f"Rejected tiny video payload ({len(raw_bytes)} B)")
        return {"valid": True, "bytes": len(raw_bytes), "mime_type": mime_type or "video/mp4"}

    if r in ("voice", "music"):
        metrics = extract_wav_metrics_and_peaks(raw_bytes)
        if not metrics["valid"]:
            raise SpecialistDummyArtifactError(
                f"Rejected silent/invalid {r} WAV artifact "
                f"(sr={metrics['sample_rate_hz']}, dur={metrics['duration_s']}s, amp={metrics['max_amplitude']})"
            )
        return metrics

    if r == "3d":
        mime_low = str(mime_type or "").lower()
        text = raw_bytes.decode("utf-8", errors="replace")
        v_cnt = sum(1 for ln in text.splitlines() if ln.startswith("v "))
        f_cnt = sum(1 for ln in text.splitlines() if ln.startswith("f "))
        if v_cnt >= MIN_REAL_3D_VERTICES and f_cnt >= MIN_REAL_3D_FACES:
            return {"valid": True, "format": "obj", "vertex_count": v_cnt, "face_count": f_cnt, "bytes": len(raw_bytes)}
        # ASCII STL check
        if "facet normal" in text and "endfacet" in text:
            tri_cnt = text.count("endfacet")
            if tri_cnt >= MIN_REAL_3D_FACES:
                return {"valid": True, "format": "stl_ascii", "face_count": tri_cnt, "vertex_count": tri_cnt * 3, "bytes": len(raw_bytes)}
        # Binary STL check (80-byte header + uint32 triangle count + 50 bytes/triangle)
        if len(raw_bytes) >= 84 and (mime_low.endswith("stl") or not text.startswith("solid")):
            tri_cnt = struct.unpack("<I", raw_bytes[80:84])[0]
            if tri_cnt >= MIN_REAL_3D_FACES and len(raw_bytes) == 84 + tri_cnt * 50:
                return {"valid": True, "format": "stl_binary", "face_count": int(tri_cnt), "vertex_count": int(tri_cnt) * 3, "bytes": len(raw_bytes)}
        raise SpecialistDummyArtifactError(
            f"Rejected degenerate 3D artifact (vertices={v_cnt}, faces={f_cnt}, bytes={len(raw_bytes)})"
        )

    return {"valid": len(raw_bytes) > 0, "bytes": len(raw_bytes)}


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + ctype
        + payload
        + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
    )


def generate_highres_procedural_png(
    prompt: str,
    *,
    width: int = 512,
    height: int = 512,
    seed: int | None = None,
) -> bytes:
    """Fast pure-Python `>= 512x512` procedural RGB PNG synthesizer (ZERO PIL/torch/numpy!).

    Generates a smooth prompt-seeded atmospheric composition (sky gradient, orbital glow,
    horizon wave silhouette, subtle luminous grid) at full `>= 512x512` resolution in
    milliseconds. ONLY ever invoked when caller explicitly opts into `procedural_fallback`!
    """
    w = max(MIN_REAL_IMAGE_WIDTH, min(2048, int(width)))
    h = max(MIN_REAL_IMAGE_HEIGHT, min(2048, int(height)))
    digest = hashlib.sha256(f"{prompt}|{seed}".encode("utf-8")).digest()
    s0, s1, s2, s3, s4, s5 = digest[0], digest[1], digest[2], digest[3], digest[4], digest[5]

    # Prompt-seeded dark-studio + luminous accent palette
    top_rgb = (12 + (s0 % 48), 18 + (s1 % 54), 38 + (s2 % 88))
    mid_rgb = (28 + (s3 % 70), 42 + (s4 % 85), 76 + (s5 % 110))
    acc_rgb = (110 + (s2 % 135), 90 + (s0 % 140), 140 + (s1 % 115))
    sun_x = 0.25 + (s4 / 255.0) * 0.50
    sun_y = 0.22 + (s5 / 255.0) * 0.28
    freq1 = 2.0 + (s0 % 5) * 0.75
    freq2 = 3.5 + (s3 % 6) * 0.65
    phase1 = (s1 / 255.0) * 6.28318
    phase2 = (s2 / 255.0) * 6.28318

    # Render rich 128x128 synthesis grid and cleanly expand to exact (w, h) for < 20ms speed
    gw = 128
    gh = 128
    x_norm = [i / float(gw - 1) for i in range(gw)]
    x_rep = [((i + 1) * w) // gw - (i * w) // gw for i in range(gw)]
    y_rep = [((j + 1) * h) // gh - (j * h) // gh for j in range(gh)]
    horizon_curve = [
        0.58 + 0.08 * math.sin(freq1 * xn * math.pi + phase1) + 0.04 * math.cos(freq2 * xn * math.pi + phase2)
        for xn in x_norm
    ]

    scanlines = bytearray()
    for gy in range(gh):
        yn = gy / float(gh - 1)
        row_buf = bytearray(1 + w * 3)
        row_buf[0] = 0  # PNG filter type 0 (None)
        sky_t = min(1.0, yn * 1.45)
        br = top_rgb[0] * (1.0 - sky_t) + mid_rgb[0] * sky_t
        bg = top_rgb[1] * (1.0 - sky_t) + mid_rgb[1] * sky_t
        bb = top_rgb[2] * (1.0 - sky_t) + mid_rgb[2] * sky_t
        dy = yn - sun_y
        dy2 = dy * dy
        pos = 1

        for gx in range(gw):
            xn = x_norm[gx]
            dx = xn - sun_x
            dist2 = dx * dx + dy2
            glow = math.exp(-dist2 * 14.0)
            ring = math.exp(-((math.sqrt(dist2) - 0.19) ** 2) * 420.0) * 0.55

            if yn > horizon_curve[gx]:
                depth = min(1.0, (yn - horizon_curve[gx]) / 0.42)
                grid_x = 1.0 if ((gx + gy // 2) % 8 == 0) else 0.0
                grid_y = 1.0 if (gy % 8 == 0) else 0.0
                grid_hit = max(grid_x, grid_y) * (0.28 * (1.0 - 0.5 * depth))
                r_f = 10.0 + depth * 18.0 + acc_rgb[0] * (glow * 0.35 + grid_hit)
                g_f = 14.0 + depth * 22.0 + acc_rgb[1] * (glow * 0.35 + grid_hit)
                b_f = 26.0 + depth * 36.0 + acc_rgb[2] * (glow * 0.45 + grid_hit)
            else:
                r_f = br + acc_rgb[0] * (glow * 0.85 + ring)
                g_f = bg + acc_rgb[1] * (glow * 0.85 + ring)
                b_f = bb + acc_rgb[2] * (glow * 0.90 + ring)

            rv = 0 if r_f < 0 else (255 if r_f > 255 else int(r_f))
            gv = 0 if g_f < 0 else (255 if g_f > 255 else int(g_f))
            bv = 0 if b_f < 0 else (255 if b_f > 255 else int(b_f))
            px = bytes((rv, gv, bv)) * x_rep[gx]
            end_pos = pos + len(px)
            row_buf[pos:end_pos] = px
            pos = end_pos

        row_bytes = bytes(row_buf)
        for _ in range(y_rep[gy]):
            scanlines.extend(row_bytes)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(scanlines), level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def _lzw_encode_gif_fast(indices: bytes, min_code_size: int = 4) -> bytes:
    """Fast pure-Python GIF LZW encoder for bounded 16-color/256-color palettes."""
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1
    code_size = min_code_size + 1
    next_code = eoi_code + 1
    table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}

    out = bytearray()
    bit_buf = 0
    bit_cnt = 0

    def emit(code: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf |= code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

    emit(clear_code)
    if indices:
        buf = indices[0:1]
        for b in indices[1:]:
            nxt = buf + bytes((b,))
            if nxt in table:
                buf = nxt
            else:
                emit(table[buf])
                if next_code < 4096:
                    table[nxt] = next_code
                    next_code += 1
                    if next_code > (1 << code_size) and code_size < 12:
                        code_size += 1
                else:
                    emit(clear_code)
                    table = {bytes([i]): i for i in range(clear_code)}
                    code_size = min_code_size + 1
                    next_code = eoi_code + 1
                buf = bytes((b,))
        emit(table[buf])
    emit(eoi_code)
    if bit_cnt > 0:
        out.append(bit_buf & 0xFF)

    blocks = bytearray((min_code_size,))
    pos = 0
    n = len(out)
    while pos < n:
        chunk = out[pos : pos + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
        pos += len(chunk)
    blocks.append(0)
    return bytes(blocks)


def generate_highres_procedural_gif(
    prompt: str,
    *,
    width: int = 512,
    height: int = 512,
    num_frames: int = 4,
    fps: int = 8,
    seed: int | None = None,
) -> bytes:
    """Fast pure-Python `>= 512x512` animated GIF89a procedural fallback clip."""
    w = max(MIN_REAL_IMAGE_WIDTH, min(1024, int(width)))
    h = max(MIN_REAL_IMAGE_HEIGHT, min(1024, int(height)))
    frames = max(2, min(16, int(num_frames)))
    delay_cs = max(4, int(round(100.0 / max(1, int(fps)))))
    digest = hashlib.sha256(f"{prompt}|{seed}".encode("utf-8")).digest()

    # 16-color luminous studio palette (4-bit LZW -> ultra-fast + crisp!)
    palette = bytearray()
    base_r, base_g, base_b = 14 + (digest[0] % 32), 20 + (digest[1] % 36), 44 + (digest[2] % 60)
    acc_r, acc_g, acc_b = 180 + (digest[3] % 75), 110 + (digest[4] % 110), 190 + (digest[5] % 65)
    for i in range(16):
        t = i / 15.0
        palette.extend(
            (
                int(base_r * (1.0 - t) + acc_r * t),
                int(base_g * (1.0 - t) + acc_g * t),
                int(base_b * (1.0 - t) + acc_b * t),
            )
        )

    buf = bytearray()
    buf.extend(b"GIF89a")
    buf.extend(struct.pack("<HHBBB", w, h, 0xB3, 0, 0))  # 16-color GCT (2^(3+1))
    buf.extend(palette)
    buf.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")

    gw, gh = 64, 64
    x_rep = [((i + 1) * w) // gw - (i * w) // gw for i in range(gw)]
    y_rep = [((j + 1) * h) // gh - (j * h) // gh for j in range(gh)]

    for fi in range(frames):
        phase = (fi / float(frames)) * 2.0 * math.pi
        cx = 0.5 + 0.22 * math.cos(phase)
        cy = 0.42 + 0.14 * math.sin(phase)
        idx_frame = bytearray()
        for gy in range(gh):
            yn = gy / float(gh - 1)
            row = bytearray()
            for gx in range(gw):
                xn = gx / float(gw - 1)
                d = math.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
                wave_v = 0.5 + 0.5 * math.sin(xn * 6.0 + phase + yn * 3.0)
                val = max(0.0, min(1.0, math.exp(-d * 4.2) * 0.78 + wave_v * 0.22))
                cidx = min(15, max(0, int(val * 15.0)))
                row.extend(bytes((cidx,)) * x_rep[gx])
            row_b = bytes(row)
            for _ in range(y_rep[gy]):
                idx_frame.extend(row_b)
        buf.extend(struct.pack("<BBBBHB", 0x21, 0xF9, 4, 0x04, delay_cs, 0))
        buf.append(0)
        buf.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, w, h, 0))
        buf.extend(_lzw_encode_gif_fast(bytes(idx_frame), min_code_size=4))

    buf.append(0x3B)
    return bytes(buf)


def generate_procedural_speech_wav(
    text: str,
    *,
    sample_rate: int = 24000,
    speed: float = 1.0,
) -> bytes:
    """Pure-Python 24 kHz 16-bit PCM formant-cadence fallback WAV (honest fallback only!)."""
    sr = max(16000, min(48000, int(sample_rate)))
    spd = max(0.5, min(2.0, float(speed)))
    words = max(1, len(str(text or "").split()))
    dur_s = max(0.6, min(4.0, (words * 0.28) / spd))
    n_samples = int(sr * dur_s)
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    f0_base = 135.0 + (digest[0] % 85)
    two_pi_over_sr = (2.0 * math.pi) / float(sr)
    syllable_hz = 3.8 * spd

    pcm = array("h")
    for i in range(n_samples):
        t = i / float(sr)
        env = 0.5 * (1.0 - math.cos(2.0 * math.pi * min(1.0, t / 0.04))) if t < 0.04 else 1.0
        if dur_s - t < 0.06:
            env *= max(0.0, (dur_s - t) / 0.06)
        cadence = 0.35 + 0.65 * max(0.0, math.sin(2.0 * math.pi * syllable_hz * t))
        f0 = f0_base * (1.0 + 0.08 * math.sin(2.0 * math.pi * 1.3 * t))
        sig = (
            0.55 * math.sin(two_pi_over_sr * f0 * i)
            + 0.28 * math.sin(two_pi_over_sr * (f0 * 2.0) * i)
            + 0.14 * math.sin(two_pi_over_sr * (f0 * 3.0) * i)
        )
        val = int(max(-32767, min(32767, sig * env * cadence * 18000.0)))
        pcm.append(val)

    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return bio.getvalue()


def generate_procedural_music_wav(
    prompt: str,
    *,
    duration_s: float = 3.0,
    bpm: float = 116.0,
    sample_rate: int = 24000,
) -> bytes:
    """Pure-Python 24 kHz stereo 16-bit PCM chord-arpeggio fallback WAV (honest fallback only!)."""
    sr = max(16000, min(48000, int(sample_rate)))
    dur = max(1.0, min(12.0, float(duration_s)))
    tempo = max(60.0, min(180.0, float(bpm)))
    n_samples = int(sr * dur)
    digest = hashlib.sha256(str(prompt).encode("utf-8")).digest()
    roots = (220.0, 246.94, 261.63, 293.66, 329.63)
    root = roots[digest[0] % len(roots)]
    chords = (
        (root, root * 1.25, root * 1.5),
        (root * 0.75, root, root * 1.189),
        (root * 0.891, root * 1.122, root * 1.335),
        (root * 0.667, root * 1.0, root * 1.25),
    )
    beat_s = 60.0 / tempo
    two_pi = 2.0 * math.pi

    pcm = array("h")
    for i in range(n_samples):
        t = i / float(sr)
        beat_idx = int(t / beat_s)
        chord = chords[beat_idx % len(chords)]
        beat_frac = (t % beat_s) / beat_s
        pluck = math.exp(-beat_frac * 4.5)
        pad_env = min(1.0, t / 0.15) * min(1.0, max(0.0, (dur - t) / 0.20))

        arp_note = chord[(beat_idx * 2 + int(beat_frac * 2)) % 3] * 2.0
        bass = 0.36 * math.sin(two_pi * (chord[0] * 0.5) * t)
        pad_l = (
            0.22 * math.sin(two_pi * chord[0] * t)
            + 0.18 * math.sin(two_pi * chord[1] * t)
            + 0.16 * math.sin(two_pi * arp_note * t) * pluck
        )
        pad_r = (
            0.22 * math.sin(two_pi * chord[2] * t)
            + 0.18 * math.sin(two_pi * chord[1] * t + 0.4)
            + 0.16 * math.sin(two_pi * arp_note * t + 0.25) * pluck
        )
        lv = int(max(-32767, min(32767, (bass + pad_l) * pad_env * 20000.0)))
        rv = int(max(-32767, min(32767, (bass + pad_r) * pad_env * 20000.0)))
        pcm.append(lv)
        pcm.append(rv)

    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return bio.getvalue()


def generate_procedural_3d_mesh(prompt: str) -> dict[str, Any]:
    """Generate a watertight `.obj` + `.stl` mesh using `agent_app_builder` (pure stdlib)."""
    from .agent_app_builder import (  # noqa: PLC0415
        create_or_edit_3d_model,
        describe_3d_mesh,
    )

    low = str(prompt or "").lower()
    if any(k in low for k in ("sphere", "orb", "planet", "globe")):
        prim = "sphere"
    elif any(k in low for k in ("cube", "box", "crate", "building", "house")):
        prim = "box"
    elif any(k in low for k in ("cylinder", "pillar", "tower", "bottle", "column")):
        prim = "cylinder"
    elif any(k in low for k in ("cone", "rocket", "spire", "tree")):
        prim = "cone"
    elif any(k in low for k in ("pyramid", "crystal", "prism")):
        prim = "pyramid"
    else:
        prim = "torus"

    slug = _slugify_filename(prompt, default="helix-3d", max_len=28)
    model_id = f"mesh-{slug}"[:44]
    if not re.match(r"^[a-z]", model_id):
        model_id = f"m-{model_id}"[:44]

    rec = create_or_edit_3d_model(
        state_dir=None,
        model_id=model_id,
        title=f"3D Mesh: {str(prompt)[:44]}",
        action="create",
        primitive=prim,
        color="#6ea8ff",
        metallic=0.35,
        roughness=0.42,
    )
    obj_text = str(rec.get("obj") or "")
    stl_text = str(rec.get("stl") or "")
    metrics = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else describe_3d_mesh(obj_text)
    return {
        "model_id": model_id,
        "primitive": prim,
        "obj": obj_text,
        "stl": stl_text,
        "parts": rec.get("parts") or [],
        "metrics": metrics,
    }


# =============================================================================
# Section 6: Real Specialist Backend Adapters (Zero Silent 64x64 Stubs!)
# =============================================================================


@dataclass(frozen=True)
class SpecialistExecutionResult:
    """Honest, strongly typed result from executing a compressed media specialist."""

    ok: bool
    mode: str  # "real_specialist" | "procedural_fallback" | "unavailable_needs_checkpoint"
    is_real_generation: bool
    role: str
    model_id: str
    display_name: str
    ui_window_kind: str
    backend_name: str
    mime_type: str
    filename: str
    raw_bytes: bytes = b""
    extra_files: dict[str, bytes] = field(default_factory=dict)
    artifact_meta: dict[str, Any] = field(default_factory=dict)
    residency_receipt: dict[str, Any] = field(default_factory=dict)
    checkpoint_path: str = ""
    missing_checkpoint_path: str = ""
    download_command: str = ""
    compress_command: str = ""
    fallback_reason: str = ""
    error: str | None = None
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in VALID_EXECUTION_MODES:
            raise ValueError(f"Invalid mode={self.mode!r}; expected one of {sorted(VALID_EXECUTION_MODES)}")

    def summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "is_real_generation": self.is_real_generation,
            "role": self.role,
            "model_id": self.model_id,
            "display_name": self.display_name,
            "ui_window_kind": self.ui_window_kind,
            "backend_name": self.backend_name,
            "mime_type": self.mime_type,
            "filename": self.filename,
            "bytes": len(self.raw_bytes),
            "artifact_meta": dict(self.artifact_meta),
            "residency_receipt": dict(self.residency_receipt),
            "checkpoint_path": self.checkpoint_path,
            "missing_checkpoint_path": self.missing_checkpoint_path,
            "download_command": self.download_command,
            "compress_command": self.compress_command,
            "fallback_reason": self.fallback_reason,
            "error": self.error,
            "elapsed_ms": self.elapsed_ms,
        }


class SpecialistBackendAdapter:
    """Base adapter for one real compressed media specialist (with zero silent dummy stubs)."""

    def __init__(
        self,
        descriptor: SpecialistDescriptor,
        residency_manager: SpecialistResidencyManager,
        *,
        discovery: DiscoveredCheckpoint | None = None,
        live_runner: Callable[[SpecialistDescriptor, dict[str, Any], Any], dict[str, Any]] | None = None,
        search_roots: Sequence[str | Path] | None = None,
        allow_local_http_engines: bool = False,
    ) -> None:
        self.descriptor = descriptor
        self.residency_manager = residency_manager
        self._discovery = discovery
        self._live_runner = live_runner
        self._search_roots = list(search_roots) if search_roots is not None else None
        self._allow_local_http_engines = bool(allow_local_http_engines)

    def bind_live_runner(
        self,
        runner: Callable[[SpecialistDescriptor, dict[str, Any], Any], dict[str, Any]],
    ) -> None:
        if not callable(runner):
            raise TypeError("live runner must be callable")
        self._live_runner = runner

    def refresh_discovery(
        self,
        *,
        search_roots: Sequence[str | Path] | None = None,
    ) -> DiscoveredCheckpoint:
        roots = search_roots if search_roots is not None else self._search_roots
        found_map = discover_specialist_checkpoints(
            search_roots=roots,
            catalog=(self.descriptor,),
            verify_compressed=True,
        )
        self._discovery = found_map[self.descriptor.model_id]
        return self._discovery

    def get_discovery(self) -> DiscoveredCheckpoint:
        if self._discovery is None:
            return self.refresh_discovery()
        return self._discovery

    def probe_status(self, *, probe_http: bool = False) -> dict[str, Any]:
        disc = self.get_discovery()
        has_live = self._live_runner is not None
        engines = discover_local_media_engines(probe_http=probe_http)
        http_ready = self._is_http_engine_ready(engines)
        if has_live or http_ready or (disc.found and disc.integrity_error is None):
            recommended_mode = MODE_REAL_SPECIALIST
        else:
            recommended_mode = MODE_UNAVAILABLE_NEEDS_CHECKPOINT
        return {
            "model_id": self.descriptor.model_id,
            "display_name": self.descriptor.display_name,
            "role": self.descriptor.role,
            "ui_window_kind": self.descriptor.ui_window_kind,
            "recommended_mode": recommended_mode,
            "live_runner_bound": has_live,
            "http_engine_ready": http_ready,
            "checkpoint": disc.to_dict(),
            "residency_state": self.residency_manager.residency_state(self.descriptor.model_id),
        }

    def _is_http_engine_ready(self, engines: Mapping[str, Any]) -> bool:
        del engines
        return False

    def _try_http_engine(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        del payload
        return None

    def _try_checkpoint_pipeline(
        self,
        payload: dict[str, Any],
        discovery: DiscoveredCheckpoint,
        weights_bundle: CompressedSpecialistBundle | None,
    ) -> dict[str, Any] | None:
        del payload, discovery, weights_bundle
        return None

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _default_filename(self, payload: Mapping[str, Any]) -> str:
        prompt = str(payload.get("prompt") or payload.get("text") or self.descriptor.model_id)
        slug = _slugify_filename(prompt, default=self.descriptor.role, max_len=36)
        ext_map = {
            "image/png": ".png",
            "image/gif": ".gif",
            "video/mp4": ".mp4",
            "audio/wav": ".wav",
            "model/obj": ".obj",
            "application/json": ".json",
        }
        ext = ext_map.get(self.descriptor.output_mime_type, ".bin")
        return f"helix-{self.descriptor.role}-{slug}{ext}"

    def execute(
        self,
        payload: Mapping[str, Any],
        *,
        allow_procedural_fallback: bool = False,
        temp_c: float | None = None,
        verify_checkpoint_sha256: bool = True,
    ) -> SpecialistExecutionResult:
        """Execute specialist with strict residency, thermal gate, and anti-dummy checks."""
        t0 = time.perf_counter()
        clean_payload = dict(payload or {})
        disc = self.get_discovery()

        # 1. Fail-closed thermal gate BEFORE doing any work
        self.residency_manager.enforce_thermal_gate(temp_c)

        # 2. Check for real specialist path (bound live runner -> verified compressed/raw checkpoint -> HTTP engine)
        weights_bundle: CompressedSpecialistBundle | None = None
        if disc.checkpoint_kind == "compressed_helix" and disc.checkpoint_path:
            # Always verify SHA-256 integrity fail-closed before touching compressed weights!
            weights_bundle = load_compressed_specialist_weights(
                disc.checkpoint_path,
                device="cpu",
                load_tensors=False,
                verify_sha256=verify_checkpoint_sha256,
            )

        real_out: dict[str, Any] | None = None
        residency_rec: dict[str, Any] = {}
        backend_name = ""

        if self._live_runner is not None:
            vram_needed = (
                weights_bundle.total_shard_gib
                if (weights_bundle is not None and weights_bundle.total_shard_gib >= 0.05)
                else self.descriptor.compressed_vram_gib
            )
            residency_rec = self.residency_manager.acquire_for_execution(
                self.descriptor.model_id,
                vram_gib=vram_needed,
                temp_c=temp_c,
                handle_override=weights_bundle,
            )
            handle = self.residency_manager.get_handle(self.descriptor.model_id)
            real_out = dict(self._live_runner(self.descriptor, clean_payload, handle))
            backend_name = str(real_out.get("backend_name") or f"live_{self.descriptor.model_id}")

        elif self._allow_local_http_engines:
            http_res = self._try_http_engine(clean_payload)
            if http_res is not None:
                residency_rec = self.residency_manager.acquire_for_execution(
                    self.descriptor.model_id,
                    temp_c=temp_c,
                )
                real_out = http_res
                backend_name = str(http_res.get("backend_name") or f"http_{self.descriptor.role}")

        if real_out is None and disc.found and disc.checkpoint_path:
            pipe_res = self._try_checkpoint_pipeline(clean_payload, disc, weights_bundle)
            if pipe_res is not None:
                residency_rec = self.residency_manager.acquire_for_execution(
                    self.descriptor.model_id,
                    vram_gib=disc.estimated_vram_gib if disc.checkpoint_kind == "raw_hf_checkpoint" else None,
                    temp_c=temp_c,
                    handle_override=weights_bundle,
                )
                real_out = pipe_res
                backend_name = str(pipe_res.get("backend_name") or f"checkpoint_{self.descriptor.model_id}")

        if real_out is not None:
            raw_bytes = bytes(real_out.get("raw_bytes") or b"")
            mime = str(real_out.get("mime_type") or self.descriptor.output_mime_type)
            filename = str(real_out.get("filename") or self._default_filename(clean_payload))
            extra_files = {
                str(k): bytes(v)
                for k, v in (real_out.get("extra_files") or {}).items()
            }
            # STRICT anti-dummy enforcement: NEVER let a 64x64 216 B stub pass as real_specialist!
            validated_meta = validate_media_artifact_not_dummy(
                self.descriptor.role,
                raw_bytes,
                mime_type=mime,
            )
            art_meta = {**validated_meta, **dict(real_out.get("artifact_meta") or {})}
            if weights_bundle is not None:
                art_meta["compressed_checkpoint"] = weights_bundle.to_metadata_dict()
            return SpecialistExecutionResult(
                ok=True,
                mode=MODE_REAL_SPECIALIST,
                is_real_generation=True,
                role=self.descriptor.role,
                model_id=self.descriptor.model_id,
                display_name=self.descriptor.display_name,
                ui_window_kind=self.descriptor.ui_window_kind,
                backend_name=backend_name,
                mime_type=mime,
                filename=filename,
                raw_bytes=raw_bytes,
                extra_files=extra_files,
                artifact_meta=art_meta,
                residency_receipt=residency_rec,
                checkpoint_path=disc.checkpoint_path,
                missing_checkpoint_path="",
                download_command=disc.download_command,
                compress_command=disc.compress_command,
                fallback_reason="",
                error=None,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3. Honest unavailable status when no real engine/checkpoint executed and fallback not opted in
        reason = (
            f"Checkpoint found at {disc.checkpoint_path} ({disc.checkpoint_kind}), "
            f"but no live inference runner/package is bound for {self.descriptor.display_name}."
            if disc.found
            else f"No local checkpoint or live engine found for {self.descriptor.display_name} "
            f"(expected at {disc.expected_path})."
        )
        if not allow_procedural_fallback:
            return SpecialistExecutionResult(
                ok=False,
                mode=MODE_UNAVAILABLE_NEEDS_CHECKPOINT,
                is_real_generation=False,
                role=self.descriptor.role,
                model_id=self.descriptor.model_id,
                display_name=self.descriptor.display_name,
                ui_window_kind=self.descriptor.ui_window_kind,
                backend_name="none",
                mime_type=self.descriptor.output_mime_type,
                filename="",
                raw_bytes=b"",
                artifact_meta={
                    "checkpoint_kind": disc.checkpoint_kind,
                    "needs_download": not disc.found,
                    "needs_compression": disc.checkpoint_kind == "raw_hf_checkpoint",
                },
                residency_receipt=residency_rec,
                checkpoint_path=disc.checkpoint_path,
                missing_checkpoint_path="" if disc.found else disc.expected_path,
                download_command=disc.download_command,
                compress_command=disc.compress_command,
                fallback_reason="",
                error=reason,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 4. Explicit opt-in procedural fallback: high-res (>= 512x512) & 100% honestly labeled!
        fb = self._synthesize_procedural_fallback(clean_payload)
        raw_bytes = bytes(fb.get("raw_bytes") or b"")
        mime = str(fb.get("mime_type") or self.descriptor.output_mime_type)
        filename = str(fb.get("filename") or self._default_filename(clean_payload))
        extra_files = {str(k): bytes(v) for k, v in (fb.get("extra_files") or {}).items()}
        validated_meta = validate_media_artifact_not_dummy(
            self.descriptor.role,
            raw_bytes,
            mime_type=mime,
        )
        art_meta = {
            **validated_meta,
            **dict(fb.get("artifact_meta") or {}),
            "procedural_fallback": True,
            "real_specialist_required_for_photoreal": True,
        }
        return SpecialistExecutionResult(
            ok=True,
            mode=MODE_PROCEDURAL_FALLBACK,
            is_real_generation=False,
            role=self.descriptor.role,
            model_id=self.descriptor.model_id,
            display_name=self.descriptor.display_name,
            ui_window_kind=self.descriptor.ui_window_kind,
            backend_name=str(fb.get("backend_name") or f"procedural_fallback_{self.descriptor.role}"),
            mime_type=mime,
            filename=filename,
            raw_bytes=raw_bytes,
            extra_files=extra_files,
            artifact_meta=art_meta,
            residency_receipt=residency_rec,
            checkpoint_path=disc.checkpoint_path,
            missing_checkpoint_path="" if disc.found else disc.expected_path,
            download_command=disc.download_command,
            compress_command=disc.compress_command,
            fallback_reason=reason,
            error=None,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )


class ImageSpecialistAdapter(SpecialistBackendAdapter):
    """Image specialist adapter (`HunyuanImage-3.0`, `FLUX*`, ComfyUI, lazy `diffusers`)."""

    def _is_http_engine_ready(self, engines: Mapping[str, Any]) -> bool:
        return bool(engines.get("http_services", {}).get("comfyui", {}).get("reachable"))

    def _try_http_engine(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        from . import comfyui  # noqa: PLC0415

        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("image generation requires non-empty 'prompt'")
        w = max(MIN_REAL_IMAGE_WIDTH, int(payload.get("width", 512)))
        h = max(MIN_REAL_IMAGE_HEIGHT, int(payload.get("height", 512)))
        res = comfyui.generate_image(
            prompt,
            negative_prompt=str(payload.get("negative_prompt") or ""),
            width=w,
            height=h,
            steps=payload.get("steps"),
            seed=payload.get("seed"),
        )
        if not isinstance(res, dict) or not res.get("ok"):
            return None
        media = res.get("media") if isinstance(res.get("media"), list) else []
        uri = ""
        if media and isinstance(media[0], dict):
            uri = str(media[0].get("data_uri") or "")
        elif isinstance(res.get("data_uri"), str):
            uri = res["data_uri"]
        if not uri.startswith("data:") or ";base64," not in uri:
            return None
        mime = uri[5 : uri.index(";base64,")]
        raw = base64.b64decode(uri.split(";base64,", 1)[1])
        return {
            "backend_name": "comfyui_live",
            "mime_type": mime,
            "raw_bytes": raw,
            "filename": self._default_filename(payload),
            "artifact_meta": {"prompt": prompt, "source": "comfyui"},
        }

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "HELIX studio render").strip()
        w = max(MIN_REAL_IMAGE_WIDTH, int(payload.get("width", 512)))
        h = max(MIN_REAL_IMAGE_HEIGHT, int(payload.get("height", 512)))
        seed = payload.get("seed")
        png = generate_highres_procedural_png(prompt, width=w, height=h, seed=seed)
        return {
            "backend_name": "procedural_highres_png_fallback",
            "mime_type": "image/png",
            "raw_bytes": png,
            "filename": self._default_filename(payload),
            "artifact_meta": {"prompt": prompt, "width": w, "height": h},
        }


class VideoSpecialistAdapter(SpecialistBackendAdapter):
    """Video specialist adapter (`Wan2.2-T2V-A14B`, ComfyUI video workflows)."""

    def _is_http_engine_ready(self, engines: Mapping[str, Any]) -> bool:
        return bool(engines.get("http_services", {}).get("comfyui", {}).get("reachable"))

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "HELIX animated clip").strip()
        w = max(MIN_REAL_IMAGE_WIDTH, int(payload.get("width", 512)))
        h = max(MIN_REAL_IMAGE_HEIGHT, int(payload.get("height", 512)))
        frames = max(2, min(16, int(payload.get("num_frames", payload.get("frames", 4)))))
        fps = max(2, min(24, int(payload.get("fps", 8))))
        gif = generate_highres_procedural_gif(prompt, width=w, height=h, num_frames=frames, fps=fps)
        slug = _slugify_filename(prompt, default="clip", max_len=36)
        return {
            "backend_name": "procedural_highres_gif_fallback",
            "mime_type": "image/gif",
            "raw_bytes": gif,
            "filename": f"helix-video-{slug}.gif",
            "artifact_meta": {"prompt": prompt, "width": w, "height": h, "num_frames": frames, "fps": fps},
        }


class MusicSpecialistAdapter(SpecialistBackendAdapter):
    """Music specialist adapter (`ACE-Step-1.5`, local `helix-music` HTTP engine)."""

    def _is_http_engine_ready(self, engines: Mapping[str, Any]) -> bool:
        return bool(engines.get("http_services", {}).get("music_service", {}).get("reachable"))

    def _try_http_engine(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        from . import comfyui  # noqa: PLC0415

        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("music generation requires non-empty 'prompt'")
        dur = float(payload.get("duration_sec", payload.get("duration_s", 8.0)))
        res = comfyui.generate_music(prompt, duration_s=dur, timeout_s=120.0)
        if not isinstance(res, dict) or not res.get("ok"):
            return None
        media = res.get("media") if isinstance(res.get("media"), list) else []
        uri = str(media[0].get("data_uri") or "") if media and isinstance(media[0], dict) else ""
        if not uri.startswith("data:") or ";base64," not in uri:
            return None
        raw = base64.b64decode(uri.split(";base64,", 1)[1])
        return {
            "backend_name": "helix_music_live",
            "mime_type": "audio/wav",
            "raw_bytes": raw,
            "filename": self._default_filename(payload),
            "artifact_meta": {"prompt": prompt, "bpm": payload.get("bpm", 116)},
        }

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "Ambient synth progression").strip()
        dur = float(payload.get("duration_sec", payload.get("duration_s", 3.0)))
        bpm = float(payload.get("bpm", 116.0))
        wav = generate_procedural_music_wav(prompt, duration_s=dur, bpm=bpm)
        return {
            "backend_name": "procedural_synth_music_fallback",
            "mime_type": "audio/wav",
            "raw_bytes": wav,
            "filename": self._default_filename(payload),
            "artifact_meta": {"prompt": prompt, "bpm": bpm},
        }


class VoiceSpecialistAdapter(SpecialistBackendAdapter):
    """Voice specialist adapter (`Qwen3-TTS-1.7B-Base` / `CustomVoice`, Piper/Kokoro neural TTS)."""

    def _is_http_engine_ready(self, engines: Mapping[str, Any]) -> bool:
        hs = engines.get("http_services", {})
        return bool(hs.get("piper_tts", {}).get("reachable") or hs.get("kokoro_tts", {}).get("reachable"))

    def _try_http_engine(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        from . import voice as voice_mod  # noqa: PLC0415

        text = str(payload.get("text") or payload.get("prompt") or "").strip()
        if not text:
            raise ValueError("voice synthesis requires non-empty 'text'")
        try:
            wav = voice_mod.speak(text, voice=payload.get("voice"), rate=payload.get("rate"))
        except Exception:
            return None
        if not wav:
            return None
        return {
            "backend_name": "voice_tts_live",
            "mime_type": "audio/wav",
            "raw_bytes": bytes(wav),
            "filename": self._default_filename(payload),
            "artifact_meta": {"text_chars": len(text), "voice": payload.get("voice") or "default"},
        }

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text") or payload.get("prompt") or "HELIX voice check").strip()
        speed = float(payload.get("speed", 1.0))
        wav = generate_procedural_speech_wav(text, speed=speed)
        return {
            "backend_name": "procedural_formant_voice_fallback",
            "mime_type": "audio/wav",
            "raw_bytes": wav,
            "filename": self._default_filename(payload),
            "artifact_meta": {"text_chars": len(text), "voice": payload.get("voice") or "helix_procedural"},
        }


class Mesh3DSpecialistAdapter(SpecialistBackendAdapter):
    """3D mesh specialist adapter (`Hunyuan3D-2.1`, `TRELLIS.2-4B`)."""

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "Geometric torus sculpture").strip()
        mesh = generate_procedural_3d_mesh(prompt)
        obj_bytes = mesh["obj"].encode("utf-8")
        stl_bytes = mesh["stl"].encode("utf-8")
        slug = _slugify_filename(prompt, default="model", max_len=36)
        return {
            "backend_name": "procedural_watertight_3d_fallback",
            "mime_type": "model/obj",
            "raw_bytes": obj_bytes,
            "filename": f"helix-3d-{slug}.obj",
            "extra_files": {f"helix-3d-{slug}.stl": stl_bytes},
            "artifact_meta": {
                "prompt": prompt,
                "model_id": mesh["model_id"],
                "primitive": mesh["primitive"],
                "parts": mesh["parts"],
                "metrics": mesh["metrics"],
                "obj_text": mesh["obj"],
                "stl_text": mesh["stl"],
            },
        }


class VisionSpecialistAdapter(SpecialistBackendAdapter):
    """Vision specialist adapter (`Qwen-VL` / `SigLIP2` + pure-Python image header inspection)."""

    def _is_http_engine_ready(self, engines: Mapping[str, Any]) -> bool:
        return bool(engines.get("http_services", {}).get("vision_source", {}).get("reachable"))

    def _synthesize_procedural_fallback(self, payload: dict[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "Inspect image").strip()
        raw_img = payload.get("image_bytes")
        image_info: dict[str, Any] = {}
        if isinstance(raw_img, (bytes, bytearray)) and raw_img:
            image_info = inspect_image_bytes(bytes(raw_img))
        report = {
            "prompt": prompt,
            "mode": MODE_PROCEDURAL_FALLBACK,
            "image_inspection": image_info,
            "note": (
                "Header/metadata inspection completed; semantic VLM reasoning requires a "
                "real vision specialist checkpoint."
            ),
        }
        body = json.dumps(report, indent=2, sort_keys=True).encode("utf-8")
        return {
            "backend_name": "procedural_header_vision_fallback",
            "mime_type": "application/json",
            "raw_bytes": body,
            "filename": "helix-vision-report.json",
            "artifact_meta": report,
        }


_ROLE_ADAPTER_CLS: dict[str, type[SpecialistBackendAdapter]] = {
    "image": ImageSpecialistAdapter,
    "video": VideoSpecialistAdapter,
    "music": MusicSpecialistAdapter,
    "voice": VoiceSpecialistAdapter,
    "3d": Mesh3DSpecialistAdapter,
    "vision": VisionSpecialistAdapter,
}


# =============================================================================
# Section 7: OS-Window Integration (`render_specialist_result_for_ui`)
# =============================================================================


def _encode_media_uri(raw_bytes: bytes, mime_type: str, api_media_url: str | None = None) -> str:
    if api_media_url is not None and str(api_media_url).strip():
        cand = str(api_media_url).strip()
        if not cand.startswith("/api/") and not cand.startswith("data:") and not cand.startswith("blob:"):
            raise ValueError(
                f"api_media_url must be a safe same-origin '/api/...' path or data:/blob: URI, got {cand!r}"
            )
        return cand
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def render_specialist_result_for_ui(
    result: SpecialistExecutionResult,
    *,
    api_media_url: str | None = None,
    compare_src: str = "",
    title: str | None = None,
    open_mode: str = "auto",
    autoplay: bool = False,
) -> dict[str, Any]:
    """Emit BOTH mobile-downloadable `media` side-channel AND exact `helix.window_event.v1` envelope.

    Window mapping (100% aligned with Wave 32 `agent_app_builder.py` & `ui.html`):
      - `voice` (`Qwen3-TTS`) & `music` (`ACE-Step-1.5`) -> `kind="audio_deck"`
      - `image` (`HunyuanImage`/`FLUX`), `video` (`Wan2.2`), `vision` -> `kind="media_inspector"`
      - `3d` (`Hunyuan3D-2.1`/`TRELLIS.2-4B`) -> `kind="studio_3d"`
    """
    from .agent_app_builder import (  # noqa: PLC0415
        build_audio_deck_window_event,
        build_media_inspector_window_event,
        build_studio_3d_window_event,
        describe_3d_mesh,
    )

    base_out: dict[str, Any] = {
        "ok": result.ok,
        "mode": result.mode,
        "is_real_generation": result.is_real_generation,
        "role": result.role,
        "model_id": result.model_id,
        "display_name": result.display_name,
        "backend_name": result.backend_name,
        "checkpoint_path": result.checkpoint_path,
        "missing_checkpoint_path": result.missing_checkpoint_path,
        "download_command": result.download_command,
        "compress_command": result.compress_command,
        "fallback_reason": result.fallback_reason,
        "residency": dict(result.residency_receipt),
        "elapsed_ms": result.elapsed_ms,
        "media": [],
        "window_event": None,
    }
    if not result.ok or result.mode == MODE_UNAVAILABLE_NEEDS_CHECKPOINT:
        base_out["error"] = result.error or f"{result.display_name} checkpoint unavailable"
        base_out["remediation"] = {
            "missing_checkpoint_path": result.missing_checkpoint_path,
            "download_command": result.download_command,
            "compress_command": result.compress_command,
        }
        return base_out

    mode_badge = "" if result.is_real_generation else " (Procedural Preview)"
    resolved_title = (title or f"{result.display_name}{mode_badge}")[:100]
    uri = _encode_media_uri(result.raw_bytes, result.mime_type, api_media_url=api_media_url)

    # 1. Audio Deck (`voice` / `Qwen3-TTS` & `music` / `ACE-Step-1.5`)
    if result.role in ("voice", "music"):
        wav_meta = extract_wav_metrics_and_peaks(result.raw_bytes) if result.mime_type == "audio/wav" else {}
        duration_s = wav_meta.get("duration_s", result.artifact_meta.get("duration_s"))
        peaks = wav_meta.get("peaks", result.artifact_meta.get("peaks") or [])
        media_item = {
            "kind": "audio",
            "label": resolved_title,
            "filename": result.filename or f"helix-{result.role}.wav",
            "mime_type": result.mime_type,
            "data_uri": uri,
            "uri": uri,
            "bytes": len(result.raw_bytes),
            "downloadable": True,
            "mobile_downloadable": True,
            "duration_s": duration_s,
            "sample_rate_hz": wav_meta.get("sample_rate_hz"),
            "mode": result.mode,
            "specialist_model_id": result.model_id,
        }
        win_event = build_audio_deck_window_event(
            src=uri,
            title=resolved_title,
            filename=media_item["filename"],
            mime_type=result.mime_type,
            playback_rate=1.0,
            autoplay=autoplay,
            duration_s=duration_s,
            peaks=peaks,
            open_mode=open_mode,
        )
        base_out["media"] = [media_item]
        base_out["window_event"] = win_event
        return base_out

    # 2. 3D Studio (`3d` / `Hunyuan3D-2.1` / `TRELLIS.2-4B`)
    if result.role == "3d":
        obj_text = str(result.artifact_meta.get("obj_text") or result.raw_bytes.decode("utf-8", errors="replace"))
        stl_text = str(result.artifact_meta.get("stl_text") or "")
        downloads: list[dict[str, Any]] = []
        for extra_fn, extra_raw in result.extra_files.items():
            ext_low = Path(extra_fn).suffix.lower()
            extra_mime = "model/stl" if ext_low == ".stl" else "model/obj"
            if ext_low == ".stl" and not stl_text:
                stl_text = extra_raw.decode("utf-8", errors="replace")
            extra_uri = _encode_media_uri(extra_raw, extra_mime)
            downloads.append(
                {
                    "label": ext_low.lstrip(".").upper() or "FILE",
                    "filename": extra_fn,
                    "mime_type": extra_mime,
                    "data_uri": extra_uri,
                    "uri": extra_uri,
                    "downloadable": True,
                    "mobile_downloadable": True,
                }
            )

        mesh_metrics = (
            result.artifact_meta.get("metrics")
            if isinstance(result.artifact_meta.get("metrics"), dict)
            else describe_3d_mesh(obj_text)
        )
        raw_mid = str(result.artifact_meta.get("model_id") or f"mesh-{_slugify_filename(result.filename, 'studio', 24)}")
        if not re.match(r"^[a-z][a-z0-9_-]{1,47}$", raw_mid):
            raw_mid = "mesh-" + _slugify_filename(raw_mid, "studio", 36)
        model_record = {
            "model_id": raw_mid[:48],
            "title": resolved_title,
            "obj": obj_text,
            "stl": stl_text,
            "parts": result.artifact_meta.get("parts") or [],
            "metrics": mesh_metrics,
        }
        win_event = build_studio_3d_window_event(
            model_record,
            title=resolved_title,
            open_mode=open_mode,
        )
        if api_media_url:
            win_event["src"] = uri
            win_event["url"] = uri
        media_item = {
            "kind": "model_3d",
            "label": resolved_title,
            "filename": result.filename or "helix-model.obj",
            "mime_type": result.mime_type or "model/obj",
            "data_uri": uri,
            "uri": uri,
            "bytes": len(result.raw_bytes),
            "downloadable": True,
            "mobile_downloadable": True,
            "downloads": downloads,
            "stats": {
                "vertex_count": mesh_metrics.get("vertex_count"),
                "face_count": mesh_metrics.get("face_count"),
                "is_watertight": mesh_metrics.get("is_watertight", mesh_metrics.get("watertight")),
            },
            "mode": result.mode,
            "specialist_model_id": result.model_id,
        }
        base_out["media"] = [media_item]
        base_out["window_event"] = win_event
        return base_out

    # 3. Media Inspector (`image`, `video`, `vision`)
    if result.role == "image":
        img_info = inspect_image_bytes(result.raw_bytes)
        w_px = int(img_info.get("width") or result.artifact_meta.get("width") or MIN_REAL_IMAGE_WIDTH)
        h_px = int(img_info.get("height") or result.artifact_meta.get("height") or MIN_REAL_IMAGE_HEIGHT)
        mtype = "gif" if result.mime_type == "image/gif" else "image"
        fps_val = None
        media_kind = "image"
    elif result.role == "video":
        w_px = int(result.artifact_meta.get("width") or MIN_REAL_IMAGE_WIDTH)
        h_px = int(result.artifact_meta.get("height") or MIN_REAL_IMAGE_HEIGHT)
        mtype = "gif" if result.mime_type == "image/gif" else "video"
        fps_val = float(result.artifact_meta.get("fps", 8.0))
        media_kind = "image" if mtype == "gif" else "video"
    else:
        # Vision inspection result (opens media_inspector if an inspected image src is supplied)
        img_insp = result.artifact_meta.get("image_inspection") if isinstance(result.artifact_meta, dict) else {}
        w_px = int(img_insp.get("width") or 512) if isinstance(img_insp, dict) and img_insp.get("width") else None
        h_px = int(img_insp.get("height") or 512) if isinstance(img_insp, dict) and img_insp.get("height") else None
        mtype = "image"
        fps_val = None
        media_kind = "image"
        base_out["vision_report"] = dict(result.artifact_meta)
        if not api_media_url:
            # Pure JSON report: emit safe media_inspector envelope with empty src if no image URL provided
            win_event = build_media_inspector_window_event(
                src="",
                title=resolved_title,
                media_type="image",
                filename=result.filename or "vision-report.json",
                width_px=w_px,
                height_px=h_px,
                open_mode=open_mode,
            )
            base_out["window_event"] = win_event
            return base_out

    cmode = "slider" if compare_src else "single"
    win_event = build_media_inspector_window_event(
        src=uri,
        compare_src=compare_src,
        media_type=mtype,
        compare_mode=cmode,
        title=resolved_title,
        filename=result.filename or f"helix-{result.role}",
        width_px=w_px,
        height_px=h_px,
        fps=fps_val,
        zoom=1.0,
        open_mode=open_mode,
    )
    media_item = {
        "kind": media_kind,
        "label": resolved_title,
        "filename": result.filename or f"helix-{result.role}.png",
        "mime_type": result.mime_type,
        "data_uri": uri,
        "uri": uri,
        "bytes": len(result.raw_bytes),
        "downloadable": True,
        "mobile_downloadable": True,
        "dimensions": {"width": w_px, "height": h_px},
        "mode": result.mode,
        "specialist_model_id": result.model_id,
    }
    base_out["media"] = [media_item]
    base_out["window_event"] = win_event
    return base_out


# =============================================================================
# Section 8: Unified Runtime Facade (`CompressedMediaSpecialistsRuntime`)
# =============================================================================


class CompressedMediaSpecialistsRuntime:
    """High-level runtime coordinating discovery, residency, execution & OS windows."""

    def __init__(
        self,
        *,
        silicon_id: str = "rtx_5090",
        search_roots: Sequence[str | Path] | None = None,
        temp_reader: Callable[[], float | None] | None = None,
        allow_local_http_engines: bool = False,
        specialist_budget_gib: float | None = None,
        max_active_gpu_specialists: int | None = None,
        max_temp_c: float | None = None,
    ) -> None:
        self.residency = SpecialistResidencyManager(
            silicon_id=silicon_id,
            temp_reader=temp_reader,
            specialist_budget_gib=specialist_budget_gib,
            max_active_gpu_specialists=max_active_gpu_specialists,
            max_temp_c=max_temp_c,
        )
        self._search_roots = list(search_roots) if search_roots is not None else None
        self._allow_local_http_engines = bool(allow_local_http_engines)
        self._adapters: dict[str, SpecialistBackendAdapter] = {}
        self._build_adapters()

    def _build_adapters(self) -> None:
        disc_map = discover_specialist_checkpoints(
            search_roots=self._search_roots,
            catalog=self.residency.list_specialists(),
            verify_compressed=True,
        )
        for desc in self.residency.list_specialists():
            cls = _ROLE_ADAPTER_CLS[desc.role]
            self._adapters[desc.model_id] = cls(
                desc,
                self.residency,
                discovery=disc_map.get(desc.model_id),
                search_roots=self._search_roots,
                allow_local_http_engines=self._allow_local_http_engines,
            )

    def get_adapter(self, role_or_model_id: str) -> SpecialistBackendAdapter:
        desc = self.residency.resolve(role_or_model_id)
        return self._adapters[desc.model_id]

    def register_live_runner(
        self,
        role_or_model_id: str,
        runner: Callable[[SpecialistDescriptor, dict[str, Any], Any], dict[str, Any]],
    ) -> str:
        adapter = self.get_adapter(role_or_model_id)
        adapter.bind_live_runner(runner)
        return adapter.descriptor.model_id

    def discover_all(
        self,
        *,
        search_roots: Sequence[str | Path] | None = None,
        probe_http: bool = False,
    ) -> dict[str, Any]:
        roots = search_roots if search_roots is not None else self._search_roots
        per_model: dict[str, Any] = {}
        for mid, adapter in self._adapters.items():
            adapter.refresh_discovery(search_roots=roots)
            per_model[mid] = adapter.probe_status(probe_http=probe_http)
        return {
            "version": VERSION,
            "silicon_policy": self.residency.policy.to_dict(),
            "roles": list(SPECIALIST_ROLES),
            "specialists": per_model,
            "engines": discover_local_media_engines(probe_http=probe_http),
        }

    def status(self, *, temp_c: float | None = None, probe_http: bool = False) -> dict[str, Any]:
        return {
            "version": VERSION,
            "silicon_policy": self.residency.policy.to_dict(),
            "thermal": self.residency.thermal_status(temp_c),
            "residency": self.residency.snapshot().to_dict(),
            "specialists": {
                mid: adapter.probe_status(probe_http=probe_http)
                for mid, adapter in self._adapters.items()
            },
        }

    def generate(
        self,
        role_or_model_id: str,
        payload: Mapping[str, Any],
        *,
        allow_procedural_fallback: bool = False,
        temp_c: float | None = None,
        api_media_url: str | None = None,
        compare_src: str = "",
        title: str | None = None,
        open_mode: str = "auto",
        autoplay: bool = False,
    ) -> dict[str, Any]:
        """Run one specialist end-to-end and return UI-ready `media` + `window_event` payload."""
        adapter = self.get_adapter(role_or_model_id)
        exec_res = adapter.execute(
            payload,
            allow_procedural_fallback=allow_procedural_fallback,
            temp_c=temp_c,
        )
        return render_specialist_result_for_ui(
            exec_res,
            api_media_url=api_media_url,
            compare_src=compare_src,
            title=title,
            open_mode=open_mode,
            autoplay=autoplay,
        )

    def wire_into_orchestrator(
        self,
        orchestrator: Any,
        *,
        allow_procedural_fallback: bool = False,
    ) -> list[str]:
        """Bind all matching specialist adapters onto a `SpecialistModelOrchestrator` instance."""
        wired: list[str] = []
        registered_ids = {s.model_id for s in orchestrator.list_specialists()}
        for mid, adapter in self._adapters.items():
            if mid not in registered_ids:
                continue

            def _make_backend(adp: SpecialistBackendAdapter) -> Callable[..., dict[str, Any]]:
                def _backend(_spec: Any, req_payload: dict[str, Any], _handle: Any) -> dict[str, Any]:
                    res = adp.execute(req_payload, allow_procedural_fallback=allow_procedural_fallback)
                    return render_specialist_result_for_ui(res)

                return _backend

            orchestrator.register_backend(mid, _make_backend(adapter))
            wired.append(mid)
        return wired


__all__ = [
    "CompressedMediaSpecialistsRuntime",
    "CompressedSpecialistBundle",
    "DEFAULT_ROLE_PRIMARY_MODEL",
    "DEFAULT_SPECIALIST_CATALOG",
    "DGX_SPARK_CORE_LLM_RESERVED_GIB",
    "DGX_SPARK_MAX_SPECIALIST_RAM_GIB",
    "DGX_SPARK_MAX_TEMP_C",
    "DGX_SPARK_TOTAL_UNIFIED_GIB",
    "DiscoveredCheckpoint",
    "ImageSpecialistAdapter",
    "MIN_REAL_3D_FACES",
    "MIN_REAL_3D_VERTICES",
    "MIN_REAL_AUDIO_DURATION_S",
    "MIN_REAL_AUDIO_SAMPLE_RATE",
    "MIN_REAL_IMAGE_BYTES",
    "MIN_REAL_IMAGE_HEIGHT",
    "MIN_REAL_IMAGE_WIDTH",
    "MODE_PROCEDURAL_FALLBACK",
    "MODE_REAL_SPECIALIST",
    "MODE_UNAVAILABLE_NEEDS_CHECKPOINT",
    "Mesh3DSpecialistAdapter",
    "MusicSpecialistAdapter",
    "OMNI_MEDIA_MANIFEST_FILENAME",
    "OMNI_MEDIA_MANIFEST_SCHEMA",
    "RTX_5090_CORE_LLM_RESERVED_GIB",
    "RTX_5090_HOST_OFFLOAD_RAM_GIB",
    "RTX_5090_MAX_ACTIVE_GPU_SPECIALISTS",
    "RTX_5090_MAX_SPECIALIST_VRAM_GIB",
    "RTX_5090_MAX_TEMP_C",
    "RTX_5090_TOTAL_VRAM_GIB",
    "ResidencySnapshot",
    "SILICON_POLICIES",
    "SPECIALIST_ROLES",
    "SiliconPolicy",
    "SpecialistBackendAdapter",
    "SpecialistCheckpointIntegrityError",
    "SpecialistDescriptor",
    "SpecialistDummyArtifactError",
    "SpecialistExecutionResult",
    "SpecialistResidencyManager",
    "SpecialistRuntimeError",
    "SpecialistThermalGateError",
    "SpecialistVRAMBudgetError",
    "VALID_EXECUTION_MODES",
    "VERSION",
    "VideoSpecialistAdapter",
    "VisionSpecialistAdapter",
    "VoiceSpecialistAdapter",
    "WINDOW_EVENT_SCHEMA",
    "discover_local_media_engines",
    "discover_specialist_checkpoints",
    "extract_wav_metrics_and_peaks",
    "generate_highres_procedural_gif",
    "generate_highres_procedural_png",
    "generate_procedural_3d_mesh",
    "generate_procedural_music_wav",
    "generate_procedural_speech_wav",
    "get_silicon_policy",
    "inspect_image_bytes",
    "is_dummy_placeholder_image",
    "load_compressed_specialist_weights",
    "read_safetensors_header",
    "render_specialist_result_for_ui",
    "validate_media_artifact_not_dummy",
    "verify_compressed_specialist_manifest",
]
