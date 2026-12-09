"""Learnable Voice Identity & Upgraded Neural TTS Engine for HELIX Unified Omni Brain.

Gives the ONE linked HELIX Omni Brain a customizable, learnable signature voice AND
upgrades speech synthesis far beyond robotic/legacy TTS:
  1. **Zero-Torch Voice Identity & Acoustic Cloning Layer (Chat Hot-Path Safe):**
     - `VoiceProsodyControls` & `VoiceIdentityProfile`: validated speaker identity on the
       unit hypersphere S^{127}, physical vocal-tract descriptors (`base_f0_hz`,
       `formant_hz = (F1, F2, F3)`, `spectral_tilt`), expressive prosody knobs
       (`warmth`, `pitch_shift_st`, `speed`, `expressiveness`, `breathiness`,
       `formant_scale`, `cadence_pause_ms`), and learned `kokoro_voice_blend` weights.
     - `extract_voice_reference_fingerprint`: pure-NumPy acoustic speaker extraction
       (YIN-style normalized autocorrelation F0, order-12 Levinson-Durbin LPC formants
       F1/F2/F3, spectral tilt, HNR breathiness, and 128-D L2-normalized embedding)
       bridging directly with `qwen_learning.omni_media_ingest` for zero-shot reference
       voice cloning.
     - `evolve_voice_from_feedback` & `VoiceIdentityStore`: bounded preference learning
       (directional natural-language cues + Riemannian Bradley-Terry A/B updates) with
       atomic, privacy-safe JSON persistence (zero raw reference audio stored).
  2. **Trainable Neural `LearnableVoiceIdentityHead` (Lazy `torch` Import):**
     - Connects directly into `UnifiedOmniBrainModel`'s shared `d_model` hidden space
       with trainable `signature_embedding` + style basis bank + brain-conditioned prosody
       predictor + back-projected `brain_injection_token` so the brain hears & shapes its
       own voice end-to-end.
     - Differentiable DDSP harmonic glottal + 3-formant resonant + aspiration vocoder
       (100% GB10 `sm_121`-safe: zero complex `.abs()` calls!).
     - Live gradient adaptation (`adapt_to_reference`, `train_from_preferences`) and
       `.safetensors` persistence (`voice_identity.*` prefix for unified checkpoints).
  3. **Upgraded `NeuralVoiceEngine` Bridge (Zero Top-Level `torch`):**
     - Priority cascade: **Kokoro-82M** (24 kHz human-grade neural TTS in <300 MB VRAM
       with native voice-blend interpolation via HTTP `/v1/audio/speech` or in-process
       `kokoro.KPipeline`) -> **Piper High (22.05 kHz)** (HTTP `HELIX_PIPER_URL` with
       learned VITS `length_scale`/`noise_scale`/`noise_w` or CLI `HELIX_VOICE_TTS_CMD`)
       -> **Native `LearnableVoiceIdentityHead`** -> explicit honest abstention/fallback.
     - Optional zero-torch acoustic post-shaping (`apply_voice_identity_postprocess`)
       imprinting HELIX's learned warmth, spectral tilt, and pitch shift onto neural WAVs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shlex
import subprocess
import tempfile
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

if TYPE_CHECKING:
    import torch

VOICE_IDENTITY_SCHEMA = "helix.voice_identity.v1"
VOICE_EMBEDDING_DIM = 128
MAX_TTS_TEXT_CHARS = 3000
MAX_TTS_AUDIO_BYTES = 8 * 1024 * 1024  # 8 MiB WAV response cap
DEFAULT_KOKORO_SAMPLE_RATE = 24000
DEFAULT_PIPER_HIGH_SAMPLE_RATE = 22050
DEFAULT_NATIVE_SAMPLE_RATE = 22050

_SAFE_VOICE_ID_RE = re.compile(r"[^a-z0-9._-]+")

VOICE_PROSODY_BOUNDS: dict[str, tuple[float, float]] = {
    "warmth": (0.0, 1.0),
    "pitch_shift_st": (-12.0, 12.0),
    "speed": (0.5, 2.0),
    "expressiveness": (0.0, 1.0),
    "breathiness": (0.0, 1.0),
    "formant_scale": (0.75, 1.35),
    "cadence_pause_ms": (40.0, 600.0),
}

# Canonical Kokoro-82M acoustic anchors (F0 Hz, warmth, expressiveness, breathiness)
# Used to map HELIX's learned acoustic profile onto interpolated Kokoro voice blends!
KOKORO_VOICE_ANCHORS: dict[str, dict[str, float]] = {
    "af_heart": {"f0_hz": 205.0, "warmth": 0.74, "expressiveness": 0.72, "breathiness": 0.22},
    "af_bella": {"f0_hz": 218.0, "warmth": 0.62, "expressiveness": 0.78, "breathiness": 0.18},
    "af_sky": {"f0_hz": 232.0, "warmth": 0.45, "expressiveness": 0.66, "breathiness": 0.14},
    "am_michael": {"f0_hz": 116.0, "warmth": 0.78, "expressiveness": 0.56, "breathiness": 0.14},
    "am_adam": {"f0_hz": 106.0, "warmth": 0.82, "expressiveness": 0.48, "breathiness": 0.12},
    "am_fenrir": {"f0_hz": 124.0, "warmth": 0.68, "expressiveness": 0.74, "breathiness": 0.16},
    "bf_emma": {"f0_hz": 196.0, "warmth": 0.58, "expressiveness": 0.58, "breathiness": 0.15},
    "bm_george": {"f0_hz": 118.0, "warmth": 0.72, "expressiveness": 0.52, "breathiness": 0.13},
}

# High-quality 22.05 kHz Piper voice catalog ordered by acoustic warmth/clarity
PIPER_HIGH_VOICE_CATALOG: tuple[dict[str, Any], ...] = (
    {"id": "en_US-lessac-high", "sample_rate": 22050, "f0_hz": 185.0, "warmth": 0.64, "tier": "high"},
    {"id": "en_US-libritts_r-medium", "sample_rate": 22050, "f0_hz": 152.0, "warmth": 0.62, "tier": "medium_multi"},
    {"id": "en_US-ryan-high", "sample_rate": 22050, "f0_hz": 118.0, "warmth": 0.76, "tier": "high"},
    {"id": "en_GB-cori-high", "sample_rate": 22050, "f0_hz": 198.0, "warmth": 0.58, "tier": "high"},
    {"id": "en_US-amy-medium", "sample_rate": 22050, "f0_hz": 208.0, "warmth": 0.68, "tier": "medium"},
)


def _clamp_finite(value: Any, lo: float, hi: float, default: float) -> float:
    if isinstance(value, bool):
        return float(default)
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(fv):
        return float(default)
    return max(float(lo), min(float(hi), fv))


def sanitize_voice_id(raw: str | None, default: str = "helix-prime") -> str:
    """Normalize a voice profile ID into a safe single-segment slug (zero path traversal)."""
    cleaned = _SAFE_VOICE_ID_RE.sub("-", str(raw or "").strip().lower()).strip(".-")
    if not cleaned or ".." in cleaned:
        return default
    return cleaned[:64]


def _unit_normalize(vec: np.ndarray, dim: int = VOICE_EMBEDDING_DIM) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size < dim:
        arr = np.pad(arr, (0, dim - arr.size))
    elif arr.size > dim:
        arr = arr[:dim]
    arr = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-8:
        out = np.zeros(dim, dtype=np.float32)
        out[0] = 1.0
        return out
    return (arr / norm).astype(np.float32)


def _deterministic_voice_embedding(seed_text: str, dim: int = VOICE_EMBEDDING_DIM) -> list[float]:
    raw = bytearray()
    ctr = 0
    while len(raw) < dim * 4:
        raw.extend(hashlib.sha256(f"helix-voice-v1:{seed_text}:{ctr}".encode("utf-8")).digest())
        ctr += 1
    ints = np.frombuffer(bytes(raw[: dim * 4]), dtype="<u4").astype(np.float64)
    vals = (ints / float(0xFFFFFFFF)) * 2.0 - 1.0
    return [round(float(x), 6) for x in _unit_normalize(vals, dim=dim).tolist()]


def _slerp_unit(u: np.ndarray, v: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two unit vectors on S^{D-1}."""
    a = max(0.0, min(1.0, float(alpha)))
    u_n = _unit_normalize(u, dim=int(u.size))
    v_n = _unit_normalize(v, dim=int(u.size))
    dot = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    if dot > 0.9995 or dot < -0.9995:
        return _unit_normalize((1.0 - a) * u_n + a * v_n, dim=int(u.size))
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - a) * theta) / sin_t
    w1 = math.sin(a * theta) / sin_t
    return _unit_normalize(w0 * u_n + w1 * v_n, dim=int(u.size))


@dataclass
class VoiceProsodyControls:
    """Validated, fine-tunable prosody & vocal-tract controls for HELIX's voice."""

    warmth: float = 0.58
    pitch_shift_st: float = 0.0
    speed: float = 1.0
    expressiveness: float = 0.62
    breathiness: float = 0.15
    formant_scale: float = 1.0
    cadence_pause_ms: int = 160

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "VoiceProsodyControls":
        base = cls()
        if not isinstance(raw, dict):
            return base
        return cls(
            warmth=_clamp_finite(raw.get("warmth"), *VOICE_PROSODY_BOUNDS["warmth"], base.warmth),
            pitch_shift_st=_clamp_finite(
                raw.get("pitch_shift_st"), *VOICE_PROSODY_BOUNDS["pitch_shift_st"], base.pitch_shift_st
            ),
            speed=_clamp_finite(raw.get("speed"), *VOICE_PROSODY_BOUNDS["speed"], base.speed),
            expressiveness=_clamp_finite(
                raw.get("expressiveness"), *VOICE_PROSODY_BOUNDS["expressiveness"], base.expressiveness
            ),
            breathiness=_clamp_finite(
                raw.get("breathiness"), *VOICE_PROSODY_BOUNDS["breathiness"], base.breathiness
            ),
            formant_scale=_clamp_finite(
                raw.get("formant_scale"), *VOICE_PROSODY_BOUNDS["formant_scale"], base.formant_scale
            ),
            cadence_pause_ms=int(
                round(
                    _clamp_finite(
                        raw.get("cadence_pause_ms"),
                        *VOICE_PROSODY_BOUNDS["cadence_pause_ms"],
                        float(base.cadence_pause_ms),
                    )
                )
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmth": round(float(self.warmth), 4),
            "pitch_shift_st": round(float(self.pitch_shift_st), 3),
            "speed": round(float(self.speed), 4),
            "expressiveness": round(float(self.expressiveness), 4),
            "breathiness": round(float(self.breathiness), 4),
            "formant_scale": round(float(self.formant_scale), 4),
            "cadence_pause_ms": int(self.cadence_pause_ms),
        }

    def to_feature_vector(self) -> np.ndarray:
        """Normalized 7-D control vector in `[-1, 1]` for conditioning `LearnableVoiceIdentityHead`."""
        return np.array(
            [
                float(self.warmth) * 2.0 - 1.0,
                float(self.pitch_shift_st) / 12.0,
                (float(self.speed) - 1.0) / 1.0,
                float(self.expressiveness) * 2.0 - 1.0,
                float(self.breathiness) * 2.0 - 1.0,
                (float(self.formant_scale) - 1.0) / 0.35,
                (float(self.cadence_pause_ms) - 160.0) / 440.0,
            ],
            dtype=np.float32,
        )


def compute_kokoro_voice_blend(
    *,
    f0_hz: float,
    warmth: float,
    expressiveness: float,
    breathiness: float,
    top_k: int = 3,
    temperature: float = 0.28,
) -> dict[str, float]:
    """Map HELIX's continuous acoustic identity onto a sparse normalized Kokoro-82M voice blend."""
    eff_f0 = max(70.0, min(340.0, float(f0_hz)))
    scored: list[tuple[float, str]] = []
    for name, a in KOKORO_VOICE_ANCHORS.items():
        d_f0 = (math.log2(eff_f0 / a["f0_hz"])) / 0.55
        d_w = (float(warmth) - a["warmth"]) / 0.35
        d_e = (float(expressiveness) - a["expressiveness"]) / 0.35
        d_b = (float(breathiness) - a["breathiness"]) / 0.25
        dist2 = 1.6 * d_f0 * d_f0 + d_w * d_w + 0.8 * d_e * d_e + 0.4 * d_b * d_b
        scored.append((dist2, name))
    scored.sort(key=lambda pair: pair[0])
    chosen = scored[: max(1, min(int(top_k), len(scored)))]
    t = max(0.05, float(temperature))
    min_d = chosen[0][0]
    raw_w = [math.exp(-(d - min_d) / t) for d, _ in chosen]
    tot = sum(raw_w) or 1.0
    blend = {name: round(w / tot, 4) for (_, name), w in zip(chosen, raw_w)}
    # Re-normalize rounding residual onto primary voice
    primary = chosen[0][1]
    blend[primary] = round(blend[primary] + (1.0 - sum(blend.values())), 4)
    return blend


def format_kokoro_blend_spec(blend: dict[str, float] | None, fallback: str = "af_heart") -> str:
    """Render a Kokoro-FastAPI voice blend string like `'af_heart(0.55)+am_michael(0.45)'`."""
    if not isinstance(blend, dict) or not blend:
        return fallback
    items = [
        (str(k).strip(), float(v))
        for k, v in blend.items()
        if str(k).strip() and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.01
    ]
    if not items:
        return fallback
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    if len(items) == 1:
        return items[0][0]
    tot = sum(w for _, w in items) or 1.0
    return "+".join(f"{name}({w / tot:.3f})" for name, w in items)


def select_best_piper_high_voice(f0_hz: float, warmth: float) -> str:
    """Choose the closest 22.05 kHz Piper High voice matching HELIX's acoustic register."""
    best_id = PIPER_HIGH_VOICE_CATALOG[0]["id"]
    best_cost = float("inf")
    for entry in PIPER_HIGH_VOICE_CATALOG:
        c_f0 = abs(math.log2(max(70.0, f0_hz) / float(entry["f0_hz"]))) * 2.0
        c_w = abs(float(warmth) - float(entry["warmth"]))
        tier_bonus = 0.0 if entry["tier"] == "high" else 0.12
        cost = c_f0 + c_w + tier_bonus
        if cost < best_cost:
            best_cost = cost
            best_id = str(entry["id"])
    return best_id


@dataclass
class VoiceIdentityProfile:
    """HELIX's learnable, customizable voice identity (pure JSON + S^{127} embedding)."""

    voice_id: str = "helix-prime"
    display_name: str = "HELIX Signature"
    embedding_dim: int = VOICE_EMBEDDING_DIM
    speaker_embedding: list[float] = field(default_factory=lambda: _deterministic_voice_embedding("helix-prime"))
    base_f0_hz: float = 148.0
    formant_hz: tuple[float, float, float] = (520.0, 1480.0, 2550.0)
    spectral_tilt: float = -0.45
    prosody: VoiceProsodyControls = field(default_factory=VoiceProsodyControls)
    kokoro_voice_blend: dict[str, float] = field(default_factory=dict)
    piper_voice: str = "en_US-lessac-high"
    feedback_count: int = 0
    cloning_refs_absorbed: int = 0
    evolution_step: int = 0
    preference_ema: float = 0.0
    version: str = VOICE_IDENTITY_SCHEMA

    def __post_init__(self) -> None:
        self.voice_id = sanitize_voice_id(self.voice_id)
        self.display_name = str(self.display_name or self.voice_id).strip()[:80]
        self.embedding_dim = max(16, min(512, int(self.embedding_dim)))
        norm_emb = _unit_normalize(np.asarray(self.speaker_embedding, dtype=np.float32), dim=self.embedding_dim)
        self.speaker_embedding = [round(float(x), 6) for x in norm_emb.tolist()]
        self.base_f0_hz = round(_clamp_finite(self.base_f0_hz, 70.0, 340.0, 148.0), 2)
        f_raw = list(self.formant_hz) if isinstance(self.formant_hz, (list, tuple)) else [520.0, 1480.0, 2550.0]
        while len(f_raw) < 3:
            f_raw.append([520.0, 1480.0, 2550.0][len(f_raw)])
        f1 = round(_clamp_finite(f_raw[0], 240.0, 1050.0, 520.0), 1)
        f2 = round(_clamp_finite(f_raw[1], max(f1 + 250.0, 800.0), 2800.0, 1480.0), 1)
        f3 = round(_clamp_finite(f_raw[2], max(f2 + 300.0, 1700.0), 4200.0, 2550.0), 1)
        self.formant_hz = (f1, f2, f3)
        self.spectral_tilt = round(_clamp_finite(self.spectral_tilt, -1.5, 0.5, -0.45), 4)
        if not isinstance(self.prosody, VoiceProsodyControls):
            self.prosody = VoiceProsodyControls.from_dict(self.prosody if isinstance(self.prosody, dict) else None)
        if not self.kokoro_voice_blend:
            self.refresh_backend_mappings()
        if not self.piper_voice:
            self.piper_voice = select_best_piper_high_voice(self.effective_f0_hz(), self.prosody.warmth)

    def effective_f0_hz(self) -> float:
        """Base F0 shifted by `prosody.pitch_shift_st` semitones."""
        shifted = float(self.base_f0_hz) * (2.0 ** (float(self.prosody.pitch_shift_st) / 12.0))
        return round(max(65.0, min(360.0, shifted)), 2)

    def effective_formants_hz(self) -> tuple[float, float, float]:
        sc = float(self.prosody.formant_scale)
        return tuple(round(float(f) * sc, 1) for f in self.formant_hz)  # type: ignore[return-value]

    def refresh_backend_mappings(self) -> None:
        eff_f0 = self.effective_f0_hz()
        self.kokoro_voice_blend = compute_kokoro_voice_blend(
            f0_hz=eff_f0,
            warmth=self.prosody.warmth,
            expressiveness=self.prosody.expressiveness,
            breathiness=self.prosody.breathiness,
        )
        self.piper_voice = select_best_piper_high_voice(eff_f0, self.prosody.warmth)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "voice_id": self.voice_id,
            "display_name": self.display_name,
            "embedding_dim": int(self.embedding_dim),
            "speaker_embedding": [round(float(x), 6) for x in self.speaker_embedding],
            "base_f0_hz": round(float(self.base_f0_hz), 2),
            "effective_f0_hz": self.effective_f0_hz(),
            "formant_hz": [round(float(f), 1) for f in self.formant_hz],
            "spectral_tilt": round(float(self.spectral_tilt), 4),
            "prosody": self.prosody.to_dict(),
            "kokoro_voice_blend": dict(self.kokoro_voice_blend),
            "kokoro_voice_spec": format_kokoro_blend_spec(self.kokoro_voice_blend),
            "piper_voice": self.piper_voice,
            "feedback_count": int(self.feedback_count),
            "cloning_refs_absorbed": int(self.cloning_refs_absorbed),
            "evolution_step": int(self.evolution_step),
            "preference_ema": round(float(self.preference_ema), 4),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "VoiceIdentityProfile":
        if not isinstance(raw, dict):
            return cls()
        vid = sanitize_voice_id(raw.get("voice_id"), "helix-prime")
        dim = max(16, min(512, int(_clamp_finite(raw.get("embedding_dim"), 16, 512, VOICE_EMBEDDING_DIM))))
        raw_emb = raw.get("speaker_embedding")
        if isinstance(raw_emb, list) and raw_emb:
            emb = [float(x) if not isinstance(x, bool) else 0.0 for x in raw_emb[:dim]]
        else:
            emb = _deterministic_voice_embedding(vid, dim=dim)
        f_in = raw.get("formant_hz")
        f_tup = (
            tuple(float(x) for x in f_in[:3])
            if isinstance(f_in, (list, tuple)) and len(f_in) >= 3
            else (520.0, 1480.0, 2550.0)
        )
        blend_raw = raw.get("kokoro_voice_blend")
        blend = (
            {str(k): _clamp_finite(v, 0.0, 1.0, 0.0) for k, v in blend_raw.items()}
            if isinstance(blend_raw, dict)
            else {}
        )
        return cls(
            voice_id=vid,
            display_name=str(raw.get("display_name") or vid),
            embedding_dim=dim,
            speaker_embedding=emb,
            base_f0_hz=_clamp_finite(raw.get("base_f0_hz"), 70.0, 340.0, 148.0),
            formant_hz=f_tup,  # type: ignore[arg-type]
            spectral_tilt=_clamp_finite(raw.get("spectral_tilt"), -1.5, 0.5, -0.45),
            prosody=VoiceProsodyControls.from_dict(raw.get("prosody")),
            kokoro_voice_blend=blend,
            piper_voice=str(raw.get("piper_voice") or ""),
            feedback_count=max(0, int(_clamp_finite(raw.get("feedback_count"), 0, 10**9, 0))),
            cloning_refs_absorbed=max(0, int(_clamp_finite(raw.get("cloning_refs_absorbed"), 0, 10**9, 0))),
            evolution_step=max(0, int(_clamp_finite(raw.get("evolution_step"), 0, 10**9, 0))),
            preference_ema=_clamp_finite(raw.get("preference_ema"), -1.0, 1.0, 0.0),
            version=str(raw.get("version") or VOICE_IDENTITY_SCHEMA),
        )

    def clone_from_reference(
        self,
        fingerprint: dict[str, Any],
        *,
        blend_weight: float = 0.75,
    ) -> dict[str, Any]:
        """Absorb an extracted reference voice fingerprint onto S^{127} & vocal-tract parameters."""
        w = max(0.05, min(1.0, float(blend_weight)))
        cur_emb = np.asarray(self.speaker_embedding, dtype=np.float32)
        ref_emb = _unit_normalize(np.asarray(fingerprint["speaker_embedding"], dtype=np.float32), dim=self.embedding_dim)
        pre_cos = float(np.dot(_unit_normalize(cur_emb, self.embedding_dim), ref_emb))
        new_emb = _slerp_unit(cur_emb, ref_emb, w)
        post_cos = float(np.dot(new_emb, ref_emb))

        self.speaker_embedding = [round(float(x), 6) for x in new_emb.tolist()]
        ref_f0 = _clamp_finite(fingerprint.get("f0_hz"), 70.0, 340.0, self.base_f0_hz)
        self.base_f0_hz = round((1.0 - w) * self.base_f0_hz + w * ref_f0, 2)
        ref_formants = fingerprint.get("formant_hz")
        if isinstance(ref_formants, (list, tuple)) and len(ref_formants) >= 3:
            merged_f = tuple(
                round((1.0 - w) * float(a) + w * float(b), 1)
                for a, b in zip(self.formant_hz, ref_formants[:3])
            )
            f1 = max(240.0, min(1050.0, merged_f[0]))
            f2 = max(f1 + 250.0, min(2800.0, merged_f[1]))
            f3 = max(f2 + 300.0, min(4200.0, merged_f[2]))
            self.formant_hz = (f1, f2, f3)
        ref_tilt = _clamp_finite(fingerprint.get("spectral_tilt"), -1.5, 0.5, self.spectral_tilt)
        self.spectral_tilt = round((1.0 - w) * self.spectral_tilt + w * ref_tilt, 4)
        ref_warmth = _clamp_finite(fingerprint.get("warmth"), 0.0, 1.0, self.prosody.warmth)
        ref_breath = _clamp_finite(fingerprint.get("breathiness"), 0.0, 1.0, self.prosody.breathiness)
        ref_expr = _clamp_finite(fingerprint.get("expressiveness"), 0.0, 1.0, self.prosody.expressiveness)
        self.prosody.warmth = round((1.0 - w) * self.prosody.warmth + w * ref_warmth, 4)
        self.prosody.breathiness = round((1.0 - w) * self.prosody.breathiness + w * ref_breath, 4)
        self.prosody.expressiveness = round((1.0 - w) * self.prosody.expressiveness + w * ref_expr, 4)
        self.cloning_refs_absorbed += 1
        self.evolution_step += 1
        self.refresh_backend_mappings()
        return {
            "ok": True,
            "voice_id": self.voice_id,
            "blend_weight": w,
            "pre_clone_cosine": round(pre_cos, 6),
            "post_clone_cosine": round(post_cos, 6),
            "base_f0_hz": self.base_f0_hz,
            "formant_hz": list(self.formant_hz),
            "kokoro_voice_spec": format_kokoro_blend_spec(self.kokoro_voice_blend),
            "piper_voice": self.piper_voice,
        }


def make_preset_voice_profile(preset_name: str = "helix-prime") -> VoiceIdentityProfile:
    """Build one of HELIX's curated starting voice identities."""
    key = sanitize_voice_id(preset_name, "helix-prime")
    presets: dict[str, dict[str, Any]] = {
        "helix-prime": {
            "display_name": "HELIX Signature",
            "base_f0_hz": 148.0,
            "formant_hz": (510.0, 1460.0, 2520.0),
            "spectral_tilt": -0.45,
            "prosody": {"warmth": 0.64, "expressiveness": 0.66, "breathiness": 0.16, "speed": 1.0},
        },
        "helix-warm-studio": {
            "display_name": "HELIX Warm Studio",
            "base_f0_hz": 118.0,
            "formant_hz": (460.0, 1320.0, 2380.0),
            "spectral_tilt": -0.68,
            "prosody": {"warmth": 0.80, "expressiveness": 0.58, "breathiness": 0.14, "speed": 0.96},
        },
        "helix-crisp-analyst": {
            "display_name": "HELIX Crisp Analyst",
            "base_f0_hz": 192.0,
            "formant_hz": (560.0, 1620.0, 2680.0),
            "spectral_tilt": -0.24,
            "prosody": {"warmth": 0.48, "expressiveness": 0.60, "breathiness": 0.12, "speed": 1.06},
        },
        "helix-velvet-narrator": {
            "display_name": "HELIX Velvet Narrator",
            "base_f0_hz": 204.0,
            "formant_hz": (540.0, 1560.0, 2620.0),
            "spectral_tilt": -0.52,
            "prosody": {"warmth": 0.74, "expressiveness": 0.76, "breathiness": 0.22, "speed": 0.95},
        },
    }
    spec = presets.get(key, presets["helix-prime"])
    return VoiceIdentityProfile(
        voice_id=key,
        display_name=spec["display_name"],
        speaker_embedding=_deterministic_voice_embedding(key),
        base_f0_hz=spec["base_f0_hz"],
        formant_hz=spec["formant_hz"],
        spectral_tilt=spec["spectral_tilt"],
        prosody=VoiceProsodyControls.from_dict(spec["prosody"]),
    )


# ---------------------------------------------------------------------------
# Zero-Torch Acoustic Voice Fingerprinting (YIN F0 + LPC Formants + S^{127})
# ---------------------------------------------------------------------------


def _levinson_durbin_lpc(r: np.ndarray, order: int) -> np.ndarray:
    """Solve Yule-Walker equations for real speech LPC coefficients `[1, a_1, ..., a_order]`."""
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    if r[0] <= 1e-12:
        return a
    err = float(r[0])
    for k in range(1, order + 1):
        acc = float(r[k])
        for j in range(1, k):
            acc += a[j] * float(r[k - j])
        ref = -acc / max(err, 1e-12)
        ref = max(-0.995, min(0.995, ref))
        prev = a[1:k].copy()
        a[k] = ref
        if k > 1:
            a[1:k] = prev + ref * prev[::-1]
        err *= max(1e-6, 1.0 - ref * ref)
    return a


def _estimate_formants_lpc(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Extract physical vocal-tract formants (F1, F2, F3) via order-12 pre-emphasized LPC roots."""
    if len(mono) < 256 or sr < 4000:
        return (520.0, 1480.0, 2550.0)
    # Resample-decimate toward ~10 kHz analysis bandwidth so order-12 LPC cleanly separates F1..F3
    decim = max(1, int(round(sr / 10000.0)))
    sig = mono[::decim].astype(np.float64)
    eff_sr = float(sr) / float(decim)
    if len(sig) < 128:
        return (520.0, 1480.0, 2550.0)

    # Pre-emphasis (+6 dB/oct) flattens glottal slope to reveal vocal-tract resonances
    pre = np.empty_like(sig)
    pre[0] = sig[0]
    pre[1:] = sig[1:] - 0.95 * sig[:-1]

    win_len = min(len(pre), max(128, int(round(eff_sr * 0.032))))
    hop = max(64, win_len // 2)
    win = np.hanning(win_len)
    order = 12
    f1_list, f2_list, f3_list = [], [], []

    n_frames = min(40, max(1, 1 + (len(pre) - win_len) // hop))
    energies = [
        float(np.mean(pre[i * hop : i * hop + win_len] ** 2))
        for i in range(n_frames)
    ]
    e_thresh = max(1e-8, 0.15 * max(energies))

    for i in range(n_frames):
        if energies[i] < e_thresh:
            continue
        frame = pre[i * hop : i * hop + win_len] * win
        ac = np.correlate(frame, frame, mode="full")[win_len - 1 : win_len + order]
        lpc = _levinson_durbin_lpc(ac, order)
        try:
            roots = np.roots(lpc)
        except Exception:
            continue
        # Keep upper-half-plane resonant poles within valid speech formant band & bandwidth
        cand = []
        for z in roots:
            if z.imag <= 1e-4:
                continue
            rad = float(abs(z))
            if rad < 0.55 or rad >= 0.999:
                continue
            freq = math.atan2(float(z.imag), float(z.real)) * (eff_sr / (2.0 * math.pi))
            bw = -0.5 * (eff_sr / math.pi) * math.log(max(rad, 1e-6))
            if 220.0 <= freq <= min(4200.0, eff_sr * 0.46) and bw < 650.0:
                cand.append(freq)
        cand.sort()
        if len(cand) >= 3:
            f1_list.append(cand[0])
            f2_list.append(cand[1])
            f3_list.append(cand[2])

    if not f1_list:
        return (520.0, 1480.0, 2550.0)
    f1 = float(np.median(f1_list))
    f2 = max(f1 + 250.0, float(np.median(f2_list)))
    f3 = max(f2 + 300.0, float(np.median(f3_list)))
    return (
        round(max(240.0, min(1050.0, f1)), 1),
        round(max(800.0, min(2800.0, f2)), 1),
        round(max(1700.0, min(4200.0, f3)), 1),
    )


def _estimate_f0_and_hnr(mono: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Estimate median fundamental pitch (F0 Hz), pitch expressiveness, and HNR (dB) via autocorrelation."""
    if len(mono) < int(sr * 0.06):
        return 148.0, 0.5, 12.0
    win_len = max(256, int(round(sr * 0.040)))
    hop = max(128, win_len // 2)
    lag_min = max(2, int(round(sr / 380.0)))
    lag_max = min(win_len // 2 - 1, int(round(sr / 65.0)))
    if lag_max <= lag_min:
        return 148.0, 0.5, 12.0

    n_frames = min(80, max(1, 1 + (len(mono) - win_len) // hop))
    win = np.hanning(win_len).astype(np.float64)
    f0s: list[float] = []
    hnr_peaks: list[float] = []
    rms_all = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))

    for i in range(n_frames):
        seg = mono[i * hop : i * hop + win_len].astype(np.float64)
        if float(np.sqrt(np.mean(seg * seg))) < max(1e-4, 0.18 * rms_all):
            continue
        seg = (seg - seg.mean()) * win
        n_fft = 1 << int(math.ceil(math.log2(win_len * 2)))
        sp = np.fft.rfft(seg, n=n_fft)
        ac = np.fft.irfft(sp * np.conj(sp), n=n_fft)[: lag_max + 1]
        if ac[0] <= 1e-12:
            continue
        norm_ac = ac / ac[0]
        region = norm_ac[lag_min : lag_max + 1]
        best_rel = int(np.argmax(region))
        peak_val = float(region[best_rel])
        if peak_val < 0.28:
            continue
        lag = lag_min + best_rel
        # Parabolic refinement
        if 0 < best_rel < len(region) - 1:
            y0, y1, y2 = float(norm_ac[lag - 1]), float(norm_ac[lag]), float(norm_ac[lag + 1])
            den = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / den if abs(den) > 1e-9 else 0.0
            ref_lag = lag + max(-0.5, min(0.5, delta))
        else:
            ref_lag = float(lag)
        f0 = float(sr) / max(1.0, ref_lag)
        if 65.0 <= f0 <= 380.0:
            f0s.append(f0)
            hnr_peaks.append(min(0.995, max(0.05, peak_val)))

    if not f0s:
        return 148.0, 0.5, 12.0
    med_f0 = float(np.median(f0s))
    iqr = float(np.percentile(f0s, 75) - np.percentile(f0s, 25))
    rel_var = iqr / max(med_f0, 40.0)
    expressiveness = max(0.15, min(0.95, 0.25 + 2.2 * rel_var))
    mean_r = float(np.mean(hnr_peaks))
    hnr_db = 10.0 * math.log10(mean_r / max(1e-4, 1.0 - mean_r))
    return round(med_f0, 2), round(expressiveness, 4), round(hnr_db, 2)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _extract_speaker_embedding_128(
    mono: np.ndarray,
    sr: int,
    *,
    f0_hz: float,
    formant_hz: tuple[float, float, float],
    spectral_tilt: float,
    hnr_db: float,
    expressiveness: float,
    dim: int = VOICE_EMBEDDING_DIM,
) -> np.ndarray:
    """Compute a deterministic 128-D L2-normalized acoustic speaker embedding (pure NumPy)."""
    n_fft = 512
    hop = 256
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    n_frames = min(240, max(1, 1 + (len(mono) - n_fft) // hop))
    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = mono[idx] * win[None, :]
    spec_pow = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # (T, F)

    # 40-band log-mel filterbank [80 Hz .. min(7600, sr/2)]
    n_mels = 40
    f_hi = min(7600.0, float(sr) * 0.49)
    mel_pts = np.linspace(float(_hz_to_mel(np.array(80.0))), float(_hz_to_mel(np.array(f_hi))), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(np.int64)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(n_mels):
        l_b, c_b, r_b = int(bins[m]), int(bins[m + 1]), int(bins[m + 2])
        if c_b > l_b:
            fb[m, l_b:c_b] = np.linspace(0.0, 1.0, c_b - l_b, endpoint=False)
        if r_b > c_b:
            fb[m, c_b:r_b] = np.linspace(1.0, 0.0, r_b - c_b, endpoint=False)
        if c_b < n_bins and fb[m].sum() == 0.0:
            fb[m, min(c_b, n_bins - 1)] = 1.0

    mel_spec = np.log(np.maximum(spec_pow @ fb.T, 1e-8))  # (T, 40)
    mel_mean = mel_spec.mean(axis=0)
    mel_mean = (mel_mean - mel_mean.mean()) / (mel_mean.std() + 1e-6)
    mel_std = mel_spec.std(axis=0)
    mel_std = (mel_std - mel_std.mean()) / (mel_std.std() + 1e-6)

    if mel_spec.shape[0] >= 2:
        delta = np.diff(mel_spec, axis=0)
        delta_24 = np.abs(delta).mean(axis=0)[:24]
    else:
        delta_24 = np.zeros(24, dtype=np.float32)
    delta_24 = (delta_24 - delta_24.mean()) / (delta_24.std() + 1e-6)

    # 24 explicit physical-acoustic harmonic descriptors (F0, F1..F3, tilt, HNR, expressiveness)
    f1, f2, f3 = formant_hz
    phys = np.array(
        [
            math.log2(max(50.0, f0_hz) / 150.0),
            math.sin(2.0 * math.pi * math.log2(max(50.0, f0_hz) / 100.0)),
            math.cos(2.0 * math.pi * math.log2(max(50.0, f0_hz) / 100.0)),
            (f1 - 520.0) / 300.0,
            (f2 - 1480.0) / 600.0,
            (f3 - 2550.0) / 700.0,
            (f2 - f1) / 1000.0,
            (f3 - f2) / 1000.0,
            f2 / max(f1, 100.0) - 2.8,
            f3 / max(f2, 200.0) - 1.7,
            spectral_tilt,
            (hnr_db - 12.0) / 12.0,
            expressiveness * 2.0 - 1.0,
            math.log1p(f0_hz / 100.0),
            math.log1p(f1 / 400.0),
            math.log1p(f2 / 1200.0),
            math.log1p(f3 / 2200.0),
            float(np.mean(np.abs(np.diff(np.signbit(mono))))),  # zero-crossing rate
            float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12)),
            float(np.percentile(np.abs(mono), 95)),
            math.tanh(spectral_tilt * 1.5),
            math.tanh((f0_hz - 165.0) / 60.0),
            math.tanh((f1 - 500.0) / 200.0),
            math.tanh((f2 - 1500.0) / 500.0),
        ],
        dtype=np.float32,
    )
    concat = np.concatenate([mel_mean.astype(np.float32), mel_std.astype(np.float32), delta_24.astype(np.float32), phys])
    return _unit_normalize(concat, dim=dim)


def extract_voice_reference_fingerprint(
    audio: bytes | np.ndarray,
    *,
    filename: str = "reference.wav",
    sample_rate: int | None = None,
    embedding_dim: int = VOICE_EMBEDDING_DIM,
) -> dict[str, Any]:
    """Extract a speaker voice fingerprint from raw audio bytes (`.wav` via stdlib / `omni_media_ingest`) or PCM."""
    if isinstance(audio, (bytes, bytearray)):
        from .omni_media_ingest import decode_wav_bytes_to_pcm  # noqa: PLC0415

        raw = bytes(audio)
        if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            pcm_2d, sr = decode_wav_bytes_to_pcm(raw)
            mono = pcm_2d.mean(axis=0).astype(np.float32) if pcm_2d.size else np.zeros(0, dtype=np.float32)
        else:
            # Decode compressed containers via `omni_media_ingest.ingest_media_bytes` if ffmpeg is present
            raise ValueError("Reference voice audio bytes must be RIFF/WAVE (.wav) PCM")
    else:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2:
            mono = arr.mean(axis=0) if arr.shape[0] <= 8 else arr.mean(axis=1)
        else:
            mono = arr.reshape(-1)
        sr = int(sample_rate or DEFAULT_NATIVE_SAMPLE_RATE)

    if mono.size < max(128, int(sr * 0.05)):
        raise ValueError("Reference voice clip is too short (need >= 50 ms of audio)")
    # Cap analysis window at 30 seconds for fast deterministic extraction
    mono = np.clip(mono[: int(sr * 30.0)], -1.0, 1.0).astype(np.float32)
    f0_hz, expressiveness, hnr_db = _estimate_f0_and_hnr(mono, sr)
    formant_hz = _estimate_formants_lpc(mono, sr)

    # Spectral tilt (dB/octave slope across 150 Hz..4000 Hz) & warmth
    n_fft = min(4096, max(512, 1 << int(math.ceil(math.log2(min(len(mono), 4096))))))
    spec = np.abs(np.fft.rfft(mono[:n_fft] * np.hanning(min(len(mono), n_fft)), n=n_fft)) + 1e-8
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    band = (freqs >= 150.0) & (freqs <= min(4200.0, sr * 0.45))
    if np.count_nonzero(band) >= 4:
        x_oct = np.log2(freqs[band] / 150.0)
        y_db = 20.0 * np.log10(spec[band])
        slope = float(np.polyfit(x_oct, y_db, 1)[0])
        spectral_tilt = max(-1.5, min(0.5, slope / 12.0))
    else:
        spectral_tilt = -0.45

    warmth = max(0.05, min(0.95, 0.55 - 0.35 * spectral_tilt - 0.15 * ((f0_hz - 150.0) / 150.0)))
    breathiness = max(0.03, min(0.85, 0.55 - 0.03 * hnr_db))
    emb = _extract_speaker_embedding_128(
        mono,
        sr,
        f0_hz=f0_hz,
        formant_hz=formant_hz,
        spectral_tilt=spectral_tilt,
        hnr_db=hnr_db,
        expressiveness=expressiveness,
        dim=embedding_dim,
    )
    return {
        "ok": True,
        "filename": str(filename),
        "sample_rate": int(sr),
        "duration_s": round(float(mono.size) / float(sr), 3),
        "f0_hz": f0_hz,
        "formant_hz": list(formant_hz),
        "spectral_tilt": round(spectral_tilt, 4),
        "hnr_db": hnr_db,
        "warmth": round(warmth, 4),
        "breathiness": round(breathiness, 4),
        "expressiveness": expressiveness,
        "speaker_embedding": [round(float(x), 6) for x in emb.tolist()],
        "suggested_kokoro_blend": compute_kokoro_voice_blend(
            f0_hz=f0_hz, warmth=warmth, expressiveness=expressiveness, breathiness=breathiness
        ),
    }


# ---------------------------------------------------------------------------
# Online Preference Learning & Voice Evolution (Directional + A/B Riemannian)
# ---------------------------------------------------------------------------

_CUE_DELTAS: dict[str, dict[str, float]] = {
    "warmer": {"warmth": 0.12, "spectral_tilt": -0.10, "pitch_shift_st": -0.6},
    "warm": {"warmth": 0.10, "spectral_tilt": -0.08},
    "cooler": {"warmth": -0.12, "spectral_tilt": 0.10},
    "crisper": {"warmth": -0.10, "spectral_tilt": 0.12, "breathiness": -0.05},
    "brighter": {"warmth": -0.08, "spectral_tilt": 0.12, "formant_scale": 0.04},
    "deeper": {"pitch_shift_st": -1.5, "formant_scale": -0.05, "warmth": 0.08},
    "lower": {"pitch_shift_st": -1.2, "formant_scale": -0.04},
    "higher": {"pitch_shift_st": 1.2, "formant_scale": 0.04},
    "lighter": {"pitch_shift_st": 1.0, "warmth": -0.05, "breathiness": 0.04},
    "faster": {"speed": 0.10, "cadence_pause_ms": -25.0},
    "quicker": {"speed": 0.10, "cadence_pause_ms": -25.0},
    "slower": {"speed": -0.10, "cadence_pause_ms": 30.0},
    "expressive": {"expressiveness": 0.14},
    "lively": {"expressiveness": 0.14, "speed": 0.05},
    "calmer": {"expressiveness": -0.12, "speed": -0.05, "warmth": 0.06},
    "calm": {"expressiveness": -0.10, "speed": -0.04, "warmth": 0.05},
    "softer": {"breathiness": 0.08, "warmth": 0.06},
    "breathy": {"breathiness": 0.10},
    "clearer": {"breathiness": -0.08, "spectral_tilt": 0.08},
}


def evolve_voice_from_feedback(
    profile: VoiceIdentityProfile,
    *,
    rating: float = 0.0,
    cues: list[str] | tuple[str, ...] | str | None = None,
    preferred_embedding: list[float] | np.ndarray | None = None,
    rejected_embedding: list[float] | np.ndarray | None = None,
    step_scale: float = 1.0,
) -> dict[str, Any]:
    """Evolve HELIX's voice identity from user ratings, directional cues, or A/B preference pairs."""
    sc = max(0.1, min(2.0, float(step_scale)))
    r_clamped = _clamp_finite(rating, -1.0, 1.0, 0.0)
    applied_cues: list[str] = []

    if isinstance(cues, str):
        cue_tokens = [tok.strip().lower() for tok in re.split(r"[,;\s]+", cues) if tok.strip()]
    elif isinstance(cues, (list, tuple)):
        cue_tokens = [str(c).strip().lower() for c in cues if str(c).strip()]
    else:
        cue_tokens = []

    p = profile.prosody
    emb = _unit_normalize(np.asarray(profile.speaker_embedding, dtype=np.float32), dim=profile.embedding_dim)
    for tok in cue_tokens:
        deltas = _CUE_DELTAS.get(tok)
        if not deltas:
            continue
        applied_cues.append(tok)
        for attr, dv in deltas.items():
            if attr == "spectral_tilt":
                profile.spectral_tilt = round(
                    _clamp_finite(profile.spectral_tilt + dv * sc, -1.5, 0.5, profile.spectral_tilt), 4
                )
            elif attr == "cadence_pause_ms":
                lo, hi = VOICE_PROSODY_BOUNDS["cadence_pause_ms"]
                p.cadence_pause_ms = int(round(_clamp_finite(p.cadence_pause_ms + dv * sc, lo, hi, p.cadence_pause_ms)))
            elif hasattr(p, attr) and attr in VOICE_PROSODY_BOUNDS:
                lo, hi = VOICE_PROSODY_BOUNDS[attr]
                setattr(p, attr, round(_clamp_finite(getattr(p, attr) + dv * sc, lo, hi, getattr(p, attr)), 4))
        # Nudge S^{127} identity coherently along a deterministic cue basis vector
        cue_dir = _unit_normalize(
            np.asarray(_deterministic_voice_embedding(f"cue:{tok}", dim=profile.embedding_dim), dtype=np.float32),
            dim=profile.embedding_dim,
        )
        emb = _slerp_unit(emb, cue_dir, min(0.18, 0.08 * sc))

    # Riemannian Bradley-Terry preference step on S^{D-1}
    ab_delta_cos = 0.0
    if preferred_embedding is not None:
        pref = _unit_normalize(np.asarray(preferred_embedding, dtype=np.float32), dim=profile.embedding_dim)
        pre_c = float(np.dot(emb, pref))
        if rejected_embedding is not None:
            rej = _unit_normalize(np.asarray(rejected_embedding, dtype=np.float32), dim=profile.embedding_dim)
            grad = pref - rej
            # Project onto tangent space of S^{D-1} at `emb`
            tang = grad - float(np.dot(grad, emb)) * emb
            t_norm = float(np.linalg.norm(tang))
            if t_norm > 1e-7:
                step = min(0.35, 0.22 * sc)
                emb = _unit_normalize(emb + step * (tang / t_norm), dim=profile.embedding_dim)
        else:
            emb = _slerp_unit(emb, pref, min(0.35, 0.20 * sc))
        ab_delta_cos = round(float(np.dot(emb, pref)) - pre_c, 6)

    profile.speaker_embedding = [round(float(x), 6) for x in emb.tolist()]
    profile.feedback_count += 1
    profile.evolution_step += 1
    profile.preference_ema = round(0.8 * profile.preference_ema + 0.2 * r_clamped, 4)
    profile.refresh_backend_mappings()
    return {
        "ok": True,
        "voice_id": profile.voice_id,
        "evolution_step": profile.evolution_step,
        "applied_cues": applied_cues,
        "rating": r_clamped,
        "preference_ema": profile.preference_ema,
        "ab_preferred_cosine_gain": ab_delta_cos,
        "effective_f0_hz": profile.effective_f0_hz(),
        "kokoro_voice_spec": format_kokoro_blend_spec(profile.kokoro_voice_blend),
        "piper_voice": profile.piper_voice,
    }


class VoiceIdentityStore:
    """Crash-safe atomic persistence for HELIX's customizable voice profiles (zero raw audio stored)."""

    def __init__(self, state_dir: str | Path) -> None:
        self.root = Path(state_dir) / "voice-identity"
        self.profiles_dir = self.root / "profiles"
        self.active_path = self.root / "active_voice.json"
        self.history_path = self.root / "evolution_history.jsonl"

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".voice-", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def save_profile(self, profile: VoiceIdentityProfile, *, set_active: bool = True) -> Path:
        p_path = self.profiles_dir / f"{sanitize_voice_id(profile.voice_id)}.json"
        self._atomic_write_json(p_path, profile.to_dict())
        if set_active:
            self._atomic_write_json(
                self.active_path,
                {"active_voice_id": profile.voice_id, "updated_at": round(time.time(), 3)},
            )
        return p_path

    def load_profile(self, voice_id: str | None = None) -> VoiceIdentityProfile:
        vid = sanitize_voice_id(voice_id) if voice_id else self.get_active_voice_id()
        p_path = self.profiles_dir / f"{vid}.json"
        if p_path.is_file():
            try:
                return VoiceIdentityProfile.from_dict(json.loads(p_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return make_preset_voice_profile(vid)

    def get_active_voice_id(self) -> str:
        if self.active_path.is_file():
            try:
                obj = json.loads(self.active_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict) and obj.get("active_voice_id"):
                    return sanitize_voice_id(str(obj["active_voice_id"]))
            except Exception:
                pass
        return "helix-prime"

    def list_profiles(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        active_id = self.get_active_voice_id()
        if self.profiles_dir.is_dir():
            for fp in sorted(self.profiles_dir.glob("*.json")):
                try:
                    prof = VoiceIdentityProfile.from_dict(json.loads(fp.read_text(encoding="utf-8")))
                    out.append({
                        "voice_id": prof.voice_id,
                        "display_name": prof.display_name,
                        "active": prof.voice_id == active_id,
                        "evolution_step": prof.evolution_step,
                        "effective_f0_hz": prof.effective_f0_hz(),
                        "kokoro_voice_spec": format_kokoro_blend_spec(prof.kokoro_voice_blend),
                        "piper_voice": prof.piper_voice,
                    })
                except Exception:
                    continue
        return out

    def append_evolution_event(self, event: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        row = {"ts": round(time.time(), 3), **event}
        with self.history_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


# ---------------------------------------------------------------------------
# Zero-Torch Acoustic Post-Shaping & WAV Helpers
# ---------------------------------------------------------------------------


def encode_pcm_float_to_wav_bytes(pcm: np.ndarray, *, sample_rate: int = DEFAULT_NATIVE_SAMPLE_RATE) -> bytes:
    """Encode float32 PCM mono `(T,)` or stereo `(2, T)` in `[-1, 1]` to 16-bit WAV bytes (zero torch)."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim == 1:
        n_ch = 1
        interleaved = np.round(np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    elif arr.ndim == 2 and arr.shape[0] in (1, 2):
        n_ch = int(arr.shape[0])
        interleaved = np.round(np.clip(arr.T, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        raise ValueError(f"Expected 1D mono or (1|2, T) PCM array, got shape {arr.shape}")
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(interleaved.tobytes())
    return bio.getvalue()


def apply_voice_identity_postprocess(
    wav_bytes: bytes,
    profile: VoiceIdentityProfile,
    *,
    apply_pitch_shift: bool = True,
) -> bytes:
    """Apply HELIX's learned warmth/spectral-tilt & subtle pitch-shift onto any neural WAV (pure NumPy)."""
    from .omni_media_ingest import decode_wav_bytes_to_pcm  # noqa: PLC0415

    pcm_2d, sr = decode_wav_bytes_to_pcm(wav_bytes)
    if pcm_2d.size < 64:
        return wav_bytes
    mono = pcm_2d.mean(axis=0).astype(np.float64)
    p = profile.prosody

    # 1. Pitch shift via band-limited linear resampling + phase-preserving length trim/stretch
    #    (kept subtle and clean for +/- semitone voice character customization)
    if apply_pitch_shift and abs(float(p.pitch_shift_st)) >= 0.15:
        ratio = 2.0 ** (float(p.pitch_shift_st) / 12.0)
        n_orig = len(mono)
        n_resamp = max(64, int(round(n_orig / ratio)))
        x_old = np.linspace(0.0, 1.0, n_orig, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_resamp, dtype=np.float64)
        mono = np.interp(x_new, x_old, mono)

    # 2. Warmth & spectral-tilt frequency-domain shelf shaping (exact zero-phase rFFT filter)
    warm_delta = float(p.warmth) - 0.5
    tilt_delta = float(profile.spectral_tilt) + 0.45
    if abs(warm_delta) > 0.02 or abs(tilt_delta) > 0.02:
        n_fft = 1 << int(math.ceil(math.log2(max(64, len(mono)))))
        spec = np.fft.rfft(mono, n=n_fft)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        # Smooth low-shelf warmth around 320 Hz and high-shelf air/crispness above 2800 Hz
        low_w = 1.0 / (1.0 + (freqs / 320.0) ** 2)
        high_w = 1.0 - 1.0 / (1.0 + (freqs / 2800.0) ** 2)
        gain_db = (3.5 * warm_delta) * low_w + (3.0 * tilt_delta - 2.0 * warm_delta) * high_w
        gain_lin = 10.0 ** (np.clip(gain_db, -6.0, 6.0) / 20.0)
        mono = np.fft.irfft(spec * gain_lin, n=n_fft)[: len(mono)]

    # 3. Soft peak normalization & anti-click edge fade
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 1e-6:
        mono = mono * (0.90 / peak)
    fade = min(len(mono) // 10, max(16, int(sr * 0.008)))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
        mono[:fade] *= ramp
        mono[-fade:] *= ramp[::-1]
    return encode_pcm_float_to_wav_bytes(mono.astype(np.float32), sample_rate=sr)


# ---------------------------------------------------------------------------
# Trainable Neural `LearnableVoiceIdentityHead` (Lazy `torch` Import!)
# ---------------------------------------------------------------------------


def build_learnable_voice_identity_head(
    d_model: int = 2048,
    *,
    speaker_dim: int = VOICE_EMBEDDING_DIM,
    n_style_bases: int = 6,
    n_mels: int = 80,
    out_frames: int = 32,
    sample_rate: int = DEFAULT_NATIVE_SAMPLE_RATE,
    initial_profile: VoiceIdentityProfile | None = None,
) -> Any:
    """Construct HELIX's trainable `LearnableVoiceIdentityHead` (`nn.Module`, lazily importing `torch`).

    Connects directly into `UnifiedOmniBrainModel`'s shared `d_model` latent space:
      - Trains `signature_embedding` (HELIX's own voice DNA on S^{speaker_dim - 1}) + style basis bank
      - Maps `(h_brain, signature_embedding, prosody_controls)` -> differentiable F0 contour,
        3-formant trajectories `(F1, F2, F3)`, voicing probabilities, syllabic energy, log-mel
        conditioning residual, AND a back-projected `brain_injection_token` `(B, 1, d_model)`
      - Differentiable DDSP harmonic+formant+aspiration vocoder (100% GB10 `sm_121` safe:
        zero complex `.abs()` calls!)
      - Supports gradient-based reference voice cloning (`adapt_to_reference`), DPO/Bradley-Terry
        preference learning (`train_from_preferences`), and `.safetensors` unified export!
    """
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class _LearnableVoiceIdentityHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.speaker_dim = int(speaker_dim)
            self.n_style_bases = max(2, int(n_style_bases))
            self.n_mels = int(n_mels)
            self.out_frames = int(out_frames)
            self.sample_rate = int(sample_rate)

            # HELIX's own trainable signature speaker identity vector + contextual style bank
            self.signature_embedding = nn.Parameter(torch.randn(self.speaker_dim) * 0.1)
            self.voice_bank = nn.Parameter(torch.randn(self.n_style_bases, self.speaker_dim) * 0.12)
            self.register_buffer("base_f0_hz_buf", torch.tensor(148.0, dtype=torch.float32))
            self.register_buffer("base_formants_buf", torch.tensor([520.0, 1480.0, 2550.0], dtype=torch.float32))
            self.register_buffer("base_tilt_buf", torch.tensor(-0.45, dtype=torch.float32))

            # Context-aware voice delivery gate: modulates style mix from brain hidden state
            self.brain_to_style = nn.Sequential(
                nn.Linear(self.d_model, min(256, max(64, self.d_model // 4))),
                nn.SiLU(),
                nn.Linear(min(256, max(64, self.d_model // 4)), self.n_style_bases),
            )
            self.style_blend_logit = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))  # ~0.23 style modulation

            # Back-projection into shared `d_model` token stream so the ONE brain senses its own voice!
            self.voice_to_brain = nn.Sequential(
                nn.Linear(self.speaker_dim + 7, max(128, min(512, self.d_model))),
                nn.SiLU(),
                nn.Linear(max(128, min(512, self.d_model)), self.d_model),
            )

            # Joint (brain_hidden + learned_speaker + 7 prosody controls) -> frame-level speech trajectories
            cond_in = self.d_model + self.speaker_dim + 7
            hid = max(128, min(384, self.d_model // 2))
            self.prosody_trunk = nn.Sequential(
                nn.Linear(cond_in, hid),
                nn.SiLU(),
                nn.Linear(hid, hid),
                nn.SiLU(),
            )
            # Predicts per-frame: delta_f0_st (1), delta_formants (3), voicing_logit (1), energy_logit (1) = 6
            self.frame_acoustic_head = nn.Linear(hid, self.out_frames * 6)
            self.mel_residual_head = nn.Linear(hid, self.out_frames * self.n_mels)
            self.identity_reconstructor = nn.Linear(hid, self.speaker_dim)

            if initial_profile is not None:
                self.sync_from_profile(initial_profile)

        def normalized_signature(self) -> torch.Tensor:
            return F.normalize(self.signature_embedding.float(), dim=-1, eps=1e-6)

        @torch.no_grad()
        def sync_from_profile(self, profile: VoiceIdentityProfile) -> None:
            vec = _unit_normalize(np.asarray(profile.speaker_embedding, dtype=np.float32), dim=self.speaker_dim)
            self.signature_embedding.data.copy_(torch.from_numpy(vec).to(device=self.signature_embedding.device))
            self.base_f0_hz_buf.fill_(float(profile.base_f0_hz))
            self.base_formants_buf.copy_(
                torch.tensor(list(profile.formant_hz), dtype=torch.float32, device=self.base_formants_buf.device)
            )
            self.base_tilt_buf.fill_(float(profile.spectral_tilt))

        @torch.no_grad()
        def export_profile(self, base: VoiceIdentityProfile | None = None) -> VoiceIdentityProfile:
            prof = VoiceIdentityProfile.from_dict(base.to_dict()) if base is not None else VoiceIdentityProfile()
            emb = self.normalized_signature().detach().cpu().numpy()
            prof.speaker_embedding = [round(float(x), 6) for x in emb.tolist()]
            prof.base_f0_hz = round(float(self.base_f0_hz_buf.item()), 2)
            prof.formant_hz = tuple(round(float(x), 1) for x in self.base_formants_buf.detach().cpu().tolist())  # type: ignore[assignment]
            prof.spectral_tilt = round(float(self.base_tilt_buf.item()), 4)
            prof.refresh_backend_mappings()
            return prof

        def forward(
            self,
            h_brain: torch.Tensor,
            *,
            prosody: VoiceProsodyControls | dict[str, Any] | None = None,
            prosody_tensor: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            """Condition voice synthesis & brain voice-token injection on `(h_brain, learned_identity, prosody)`."""
            h = h_brain.mean(dim=1) if h_brain.ndim == 3 else h_brain  # (B, D)
            h_f = h.float()
            b_sz = int(h_f.shape[0])
            dev = h_f.device

            if prosody_tensor is not None:
                p_ctrl = prosody_tensor.to(device=dev, dtype=torch.float32)
                if p_ctrl.ndim == 1:
                    p_ctrl = p_ctrl.unsqueeze(0).expand(b_sz, -1)
                ctrl_obj = VoiceProsodyControls()
            else:
                ctrl_obj = (
                    prosody
                    if isinstance(prosody, VoiceProsodyControls)
                    else VoiceProsodyControls.from_dict(prosody)
                )
                p_ctrl = torch.from_numpy(ctrl_obj.to_feature_vector()).to(device=dev).unsqueeze(0).expand(b_sz, -1)

            # Mix core learned signature identity with context-driven style basis on S^{speaker_dim - 1}
            sig = self.normalized_signature().unsqueeze(0).expand(b_sz, -1)  # (B, S)
            style_w = torch.softmax(self.brain_to_style(h_f), dim=-1)  # (B, K)
            style_vec = F.normalize(style_w @ self.voice_bank.float(), dim=-1, eps=1e-6)  # (B, S)
            alpha = torch.sigmoid(self.style_blend_logit.float()) * 0.35
            eff_speaker = F.normalize((1.0 - alpha) * sig + alpha * style_vec, dim=-1, eps=1e-6)  # (B, S)

            # Token projected back into UnifiedOmniBrainModel's shared d_model space!
            brain_tok = self.voice_to_brain(torch.cat([eff_speaker, p_ctrl], dim=-1)).unsqueeze(1)  # (B, 1, D)

            # Frame-level acoustic trajectories
            z = self.prosody_trunk(torch.cat([h_f, eff_speaker, p_ctrl], dim=-1))  # (B, hid)
            raw_ac = self.frame_acoustic_head(z).view(b_sz, self.out_frames, 6)

            # Modulate F0 contour cleanly by pitch_shift_st and expressiveness
            expr = ((p_ctrl[:, 3:4] + 1.0) * 0.5).clamp(0.05, 1.0)  # [0.05, 1.0]
            pitch_st = p_ctrl[:, 1:2] * 12.0  # [-12, +12]
            warmth = ((p_ctrl[:, 0:1] + 1.0) * 0.5).clamp(0.0, 1.0)
            breath = ((p_ctrl[:, 4:5] + 1.0) * 0.5).clamp(0.0, 1.0)
            f_scale = (1.0 + p_ctrl[:, 5:6] * 0.35).clamp(0.75, 1.35)

            delta_st = torch.tanh(raw_ac[..., 0]) * (3.5 * expr) + pitch_st  # (B, T)
            f0_contour = (self.base_f0_hz_buf.float() * torch.pow(2.0, delta_st / 12.0)).clamp(65.0, 380.0)

            base_f = self.base_formants_buf.float().view(1, 1, 3)  # (1, 1, 3)
            warm_shift = (1.0 - 0.12 * (warmth - 0.5)).unsqueeze(-1)  # warmer -> slightly lower formants
            formant_tracks = (
                base_f * f_scale.unsqueeze(-1) * warm_shift * (1.0 + 0.18 * torch.tanh(raw_ac[..., 1:4]))
            ).clamp(220.0, 4400.0)  # (B, T, 3)

            voicing_prob = torch.sigmoid(raw_ac[..., 4] + 1.1 - 1.8 * breath)  # (B, T)
            energy_env = torch.sigmoid(raw_ac[..., 5] + 0.4)  # (B, T)
            mel_spec = self.mel_residual_head(z).view(b_sz, self.out_frames, self.n_mels)
            recon_speaker = F.normalize(self.identity_reconstructor(z), dim=-1, eps=1e-6)

            return {
                "speaker_embedding": eff_speaker,
                "signature_embedding": sig,
                "reconstructed_speaker": recon_speaker,
                "style_weights": style_w,
                "brain_injection_token": brain_tok,
                "f0_contour_hz": f0_contour,
                "formant_tracks_hz": formant_tracks,
                "voicing_prob": voicing_prob,
                "energy_env": energy_env,
                "log_mel": mel_spec,
                "warmth": warmth.squeeze(-1),
                "breathiness": breath.squeeze(-1),
                "speed": (1.0 + p_ctrl[:, 2]).clamp(0.5, 2.0),
            }

        def synthesize_pcm(
            self,
            h_brain: torch.Tensor,
            *,
            prosody: VoiceProsodyControls | dict[str, Any] | None = None,
            duration_s: float = 1.6,
            seed: int | None = None,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            """Differentiable DDSP Glottal-Harmonic + 3-Formant + Aspiration Vocoder (zero complex `.abs()`!)."""
            out = self.forward(h_brain, prosody=prosody)
            ctrl = (
                prosody
                if isinstance(prosody, VoiceProsodyControls)
                else VoiceProsodyControls.from_dict(prosody)
            )
            eff_dur = max(0.3, min(12.0, float(duration_s) / max(0.5, float(ctrl.speed))))
            n_samples = int(round(eff_dur * self.sample_rate))
            b_sz = int(out["f0_contour_hz"].shape[0])
            dev = out["f0_contour_hz"].device

            # Upsample frame-level trajectories smoothly to audio sample rate
            f0_t = F.interpolate(
                out["f0_contour_hz"].unsqueeze(1), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)  # (B, N)
            f1_t = F.interpolate(
                out["formant_tracks_hz"][..., 0:1].transpose(1, 2), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            f2_t = F.interpolate(
                out["formant_tracks_hz"][..., 1:2].transpose(1, 2), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            f3_t = F.interpolate(
                out["formant_tracks_hz"][..., 2:3].transpose(1, 2), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            voicing_t = F.interpolate(
                out["voicing_prob"].unsqueeze(1), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)
            energy_t = F.interpolate(
                out["energy_env"].unsqueeze(1), size=n_samples, mode="linear", align_corners=False
            ).squeeze(1)

            # Phase-continuous glottal harmonic source shaped by 3 time-varying vocal-tract formants!
            inst_phase = torch.cumsum(2.0 * math.pi * f0_t / float(self.sample_rate), dim=-1)  # (B, N)
            warmth_b = out["warmth"].view(b_sz, 1)  # (B, 1)
            tilt = float(self.base_tilt_buf.item()) - 0.35 * (warmth_b - 0.5)  # spectral rolloff exponent
            voiced_wav = torch.zeros((b_sz, n_samples), dtype=torch.float32, device=dev)

            bw1, bw2, bw3 = 110.0, 170.0, 240.0
            for k in range(1, 13):
                harm_freq = f0_t * float(k)  # (B, N)
                # 3-formant resonant spectral envelope evaluated analytically at each harmonic k * f0(t)
                r1 = 1.0 / (1.0 + ((harm_freq - f1_t) / bw1) ** 2)
                r2 = 0.72 / (1.0 + ((harm_freq - f2_t) / bw2) ** 2)
                r3 = 0.42 / (1.0 + ((harm_freq - f3_t) / bw3) ** 2)
                formant_gain = 0.12 + r1 + r2 + r3
                rolloff = torch.pow(torch.full_like(tilt, float(k)), tilt - 0.55)
                nyq_fade = torch.sigmoid((float(self.sample_rate) * 0.44 - harm_freq) / 250.0)
                voiced_wav = voiced_wav + (rolloff * formant_gain * nyq_fade) * torch.sin(inst_phase * float(k))

            # Band-shaped glottal aspiration noise for natural breath texture
            gen = torch.Generator(device="cpu")
            if seed is not None:
                gen.manual_seed(int(seed))
            else:
                gen.manual_seed(202605)
            raw_noise = torch.randn((b_sz, n_samples), generator=gen, dtype=torch.float32).to(device=dev)
            # Simple differentiable 3-tap low-pass smoothing on noise to soften harsh sibilance
            smooth_noise = 0.25 * F.pad(raw_noise[:, :-1], (1, 0)) + 0.5 * raw_noise + 0.25 * F.pad(raw_noise[:, 1:], (0, 1))
            breath_mix = (1.0 - voicing_t) * 0.30 + out["breathiness"].view(b_sz, 1) * 0.22

            # Syllabic phrasing envelope + anti-click fade-in/out
            t_norm = torch.linspace(0.0, 1.0, n_samples, device=dev).unsqueeze(0)
            syllables = 0.55 + 0.45 * torch.sin(2.0 * math.pi * (3.5 * eff_dur) * t_norm).pow(2)
            fade = min(n_samples // 8, max(32, int(self.sample_rate * 0.015)))
            env = energy_t * syllables
            if fade > 0:
                ramp = torch.linspace(0.0, 1.0, fade, device=dev)
                edge = torch.ones(n_samples, device=dev)
                edge[:fade] = ramp
                edge[-fade:] = ramp.flip(0)
                env = env * edge.unsqueeze(0)

            wav = (voicing_t * voiced_wav + breath_mix * smooth_noise) * env
            peak = wav.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
            wav = (wav / peak) * 0.88
            return wav, out

        def adapt_to_reference(
            self,
            h_brain: torch.Tensor,
            target_fingerprint: dict[str, Any],
            *,
            steps: int = 24,
            lr: float = 3.5e-2,
        ) -> dict[str, Any]:
            """Gradient-adapt HELIX's neural voice identity to match a reference speaker fingerprint."""
            dev = self.signature_embedding.device
            h_det = h_brain.detach().to(device=dev, dtype=torch.float32)
            ref_emb = torch.from_numpy(
                _unit_normalize(np.asarray(target_fingerprint["speaker_embedding"], dtype=np.float32), dim=self.speaker_dim)
            ).to(device=dev)
            ref_f0 = float(_clamp_finite(target_fingerprint.get("f0_hz"), 70.0, 340.0, 148.0))
            ref_formants = target_fingerprint.get("formant_hz") or [520.0, 1480.0, 2550.0]
            ref_f_t = torch.tensor([float(x) for x in ref_formants[:3]], dtype=torch.float32, device=dev)

            # Smoothly anchor base physical priors toward reference before fine-tuning neural weights
            with torch.no_grad():
                self.base_f0_hz_buf.mul_(0.35).add_(0.65 * ref_f0)
                self.base_formants_buf.mul_(0.35).add_(0.65 * ref_f_t)
                self.base_tilt_buf.mul_(0.35).add_(
                    0.65 * float(_clamp_finite(target_fingerprint.get("spectral_tilt"), -1.5, 0.5, -0.45))
                )

            opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=1e-4)
            self.train()
            loss_before: float | None = None
            loss_after: float = 0.0
            cos_before: float | None = None
            cos_after: float = 0.0

            for _ in range(max(1, int(steps))):
                opt.zero_grad(set_to_none=True)
                o = self.forward(h_det)
                tgt_b = ref_emb.unsqueeze(0).expand_as(o["speaker_embedding"])
                c_eff = F.cosine_similarity(o["speaker_embedding"], tgt_b, dim=-1).mean()
                c_sig = F.cosine_similarity(o["signature_embedding"], tgt_b, dim=-1).mean()
                c_rec = F.cosine_similarity(o["reconstructed_speaker"], tgt_b, dim=-1).mean()
                l_f0 = F.l1_loss(o["f0_contour_hz"].mean(dim=-1), torch.full_like(o["f0_contour_hz"].mean(dim=-1), ref_f0)) / 100.0
                l_fm = F.l1_loss(o["formant_tracks_hz"].mean(dim=1), ref_f_t.unsqueeze(0).expand_as(o["formant_tracks_hz"].mean(dim=1))) / 1000.0
                loss = (1.0 - c_eff) + (1.0 - c_sig) + 0.5 * (1.0 - c_rec) + 0.4 * l_f0 + 0.4 * l_fm
                if loss_before is None:
                    loss_before = float(loss.detach().item())
                    cos_before = float(c_eff.detach().item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                opt.step()
                loss_after = float(loss.detach().item())
                cos_after = float(c_eff.detach().item())

            self.eval()
            return {
                "ok": True,
                "steps": int(steps),
                "loss_before": round(float(loss_before or 0.0), 5),
                "loss_after": round(float(loss_after), 5),
                "cosine_before": round(float(cos_before or 0.0), 5),
                "cosine_after": round(float(cos_after), 5),
                "adapted_base_f0_hz": round(float(self.base_f0_hz_buf.item()), 2),
                "adapted_formants_hz": [round(float(x), 1) for x in self.base_formants_buf.detach().cpu().tolist()],
            }

        def train_from_preferences(
            self,
            h_brain: torch.Tensor,
            preferred_embeddings: list[list[float] | np.ndarray],
            rejected_embeddings: list[list[float] | np.ndarray],
            *,
            steps: int = 20,
            lr: float = 3.0e-2,
            beta: float = 4.0,
        ) -> dict[str, Any]:
            """Bradley-Terry / DPO preference training moving HELIX's neural voice toward liked traits."""
            if not preferred_embeddings or len(preferred_embeddings) != len(rejected_embeddings):
                raise ValueError("preferred_embeddings and rejected_embeddings must be equal-length non-empty lists")
            dev = self.signature_embedding.device
            h_det = h_brain.detach().to(device=dev, dtype=torch.float32)
            pref_t = torch.stack(
                [torch.from_numpy(_unit_normalize(np.asarray(e, dtype=np.float32), self.speaker_dim)) for e in preferred_embeddings],
                dim=0,
            ).to(device=dev)  # (P, S)
            rej_t = torch.stack(
                [torch.from_numpy(_unit_normalize(np.asarray(e, dtype=np.float32), self.speaker_dim)) for e in rejected_embeddings],
                dim=0,
            ).to(device=dev)  # (P, S)

            opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=1e-4)
            self.train()
            margin_before: float | None = None
            margin_after: float = 0.0

            for _ in range(max(1, int(steps))):
                opt.zero_grad(set_to_none=True)
                o = self.forward(h_det)
                s_vec = o["speaker_embedding"].mean(dim=0, keepdim=True)  # (1, S)
                s_pos = F.cosine_similarity(s_vec.expand_as(pref_t), pref_t, dim=-1)
                s_neg = F.cosine_similarity(s_vec.expand_as(rej_t), rej_t, dim=-1)
                margin = (s_pos - s_neg).mean()
                if margin_before is None:
                    margin_before = float(margin.detach().item())
                loss = F.softplus(-float(beta) * (s_pos - s_neg)).mean() + 0.25 * (
                    1.0 - F.cosine_similarity(o["signature_embedding"], o["reconstructed_speaker"], dim=-1).mean()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                opt.step()
                margin_after = float(margin.detach().item())

            self.eval()
            return {
                "ok": True,
                "steps": int(steps),
                "pairs": len(preferred_embeddings),
                "preference_margin_before": round(float(margin_before or 0.0), 5),
                "preference_margin_after": round(float(margin_after), 5),
                "margin_gain": round(float(margin_after - (margin_before or 0.0)), 5),
            }

        def to_unified_state_dict(self, prefix: str = "voice_identity.") -> dict[str, torch.Tensor]:
            """Export BF16/FP32 tensors prefixed for direct fusion into `UnifiedOmniBrainModel` `.safetensors`."""
            return {f"{prefix}{k}": v.detach().cpu().contiguous() for k, v in self.state_dict().items()}

        def save_safetensors(self, path: str | Path, *, profile: VoiceIdentityProfile | None = None) -> dict[str, Any]:
            from safetensors.torch import save_file  # noqa: PLC0415

            dst = Path(path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            sd = self.to_unified_state_dict(prefix="voice_identity.")
            prof = self.export_profile(profile)
            meta = {
                "schema": VOICE_IDENTITY_SCHEMA,
                "d_model": str(self.d_model),
                "speaker_dim": str(self.speaker_dim),
                "voice_id": prof.voice_id,
                "kokoro_voice_spec": format_kokoro_blend_spec(prof.kokoro_voice_blend),
            }
            save_file(sd, str(dst), metadata=meta)
            return {
                "ok": True,
                "path": str(dst),
                "tensor_count": len(sd),
                "bytes": int(dst.stat().st_size),
                "voice_id": prof.voice_id,
            }

        def load_safetensors(self, path: str | Path, *, prefix: str = "voice_identity.") -> dict[str, Any]:
            from safetensors.torch import load_file  # noqa: PLC0415

            raw = load_file(str(path), device="cpu")
            stripped = {
                (k[len(prefix) :] if k.startswith(prefix) else k): v
                for k, v in raw.items()
                if not prefix or k.startswith(prefix)
            }
            missing, unexpected = self.load_state_dict(stripped, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"Voice identity checkpoint mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
            return {"ok": True, "loaded_tensors": len(stripped)}

    return _LearnableVoiceIdentityHead()


# ---------------------------------------------------------------------------
# Upgraded Neural TTS Engine Bridge (Kokoro-82M -> Piper High -> Native Head)
# ---------------------------------------------------------------------------


class NeuralVoiceEngine:
    """Upgraded multi-backend neural TTS bridge with ZERO top-level `torch` import.

    Priority order:
      1. `kokoro_http`  : Kokoro-82M OpenAI-compatible local server (`/v1/audio/speech`, 24 kHz,
                          <300 MB VRAM, native custom voice-blend interpolation!)
      2. `kokoro_python`: In-process `kokoro.KPipeline` (24 kHz) if `kokoro` package is installed
      3. `piper_http`   : Piper High 22.05 kHz HTTP daemon (`HELIX_PIPER_URL`) w/ learned VITS params
      4. `piper_cmd`    : Local TTS command (`HELIX_VOICE_TTS_CMD`, e.g. `tts_piper.sh` / `piper`)
      5. `native_head`  : Built-in `LearnableVoiceIdentityHead` DDSP neural synthesis (lazy `torch`)
    """

    def __init__(
        self,
        *,
        kokoro_url: str | None = None,
        piper_url: str | None = None,
        tts_cmd: str | None = None,
        state_dir: str | Path | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        env_kokoro = str(os.environ.get("KOKORO_TTS_URL") or "").strip()
        env_piper = str(os.environ.get("HELIX_PIPER_URL") or "").strip()
        env_cmd = str(os.environ.get("HELIX_VOICE_TTS_CMD") or "").strip()

        raw_kokoro = str(kokoro_url if kokoro_url is not None else env_kokoro).strip()
        raw_piper = str(piper_url if piper_url is not None else env_piper).strip()
        # Auto-recognize OpenAI-compatible Kokoro endpoint if pointed via HELIX_PIPER_URL
        if not raw_kokoro and raw_piper.rstrip("/").endswith("/v1/audio/speech"):
            raw_kokoro = raw_piper
            raw_piper = ""

        self.kokoro_url = raw_kokoro
        self.piper_url = raw_piper
        self.tts_cmd = str(tts_cmd if tts_cmd is not None else env_cmd).strip()
        self.state_dir = Path(state_dir) if state_dir is not None else Path(os.environ.get("HELIX_STATE_DIR") or "state")
        self.timeout_s = max(2.0, min(120.0, float(timeout_s)))
        self.store = VoiceIdentityStore(self.state_dir)

    @staticmethod
    def _has_kokoro_python() -> bool:
        return importlib.util.find_spec("kokoro") is not None

    @staticmethod
    def _validate_wav(raw: bytes, backend: str) -> bytes:
        if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            raise RuntimeError(f"{backend} returned non-WAV payload ({len(raw)} bytes)")
        if len(raw) > MAX_TTS_AUDIO_BYTES:
            raise RuntimeError(f"{backend} WAV exceeded {MAX_TTS_AUDIO_BYTES} byte cap")
        return raw

    def _speak_kokoro_http(self, text: str, profile: VoiceIdentityProfile) -> dict[str, Any]:
        url = self.kokoro_url.rstrip("/")
        if not url.endswith("/v1/audio/speech"):
            url = f"{url}/v1/audio/speech"
        voice_spec = format_kokoro_blend_spec(profile.kokoro_voice_blend)
        payload = json.dumps({
            "model": "kokoro",
            "input": text[:MAX_TTS_TEXT_CHARS],
            "voice": voice_spec,
            "response_format": "wav",
            "speed": round(float(profile.prosody.speed), 3),
        }).encode("utf-8")
        req = Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "audio/wav", "Connection": "close"},
            method="POST",
        )
        opener = build_opener(ProxyHandler({}))
        t0 = time.perf_counter()
        with opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read(MAX_TTS_AUDIO_BYTES + 1)
        wav_bytes = self._validate_wav(raw, "kokoro_http")
        return {
            "ok": True,
            "backend": "kokoro_http",
            "quality_tier": "neural_expressive_24khz",
            "sample_rate": DEFAULT_KOKORO_SAMPLE_RATE,
            "voice_spec": voice_spec,
            "wav_bytes": wav_bytes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _speak_kokoro_python(self, text: str, profile: VoiceIdentityProfile) -> dict[str, Any]:
        from kokoro import KPipeline  # type: ignore[import-not-found]  # noqa: PLC0415

        t0 = time.perf_counter()
        primary_voice = next(iter(profile.kokoro_voice_blend.keys()), "af_heart")
        lang_code = primary_voice[0] if primary_voice and primary_voice[0] in ("a", "b") else "a"
        pipe = KPipeline(lang_code=lang_code)
        chunks = [np.asarray(audio, dtype=np.float32) for _gs, _ps, audio in pipe(text[:MAX_TTS_TEXT_CHARS], voice=primary_voice, speed=float(profile.prosody.speed))]
        if not chunks:
            raise RuntimeError("kokoro_python produced empty audio")
        pcm = np.concatenate(chunks, axis=0)
        wav_bytes = encode_pcm_float_to_wav_bytes(pcm, sample_rate=DEFAULT_KOKORO_SAMPLE_RATE)
        return {
            "ok": True,
            "backend": "kokoro_python",
            "quality_tier": "neural_expressive_24khz",
            "sample_rate": DEFAULT_KOKORO_SAMPLE_RATE,
            "voice_spec": primary_voice,
            "wav_bytes": wav_bytes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _speak_piper_http(self, text: str, profile: VoiceIdentityProfile) -> dict[str, Any]:
        # Map HELIX's learned prosody straight into Piper VITS synthesis hyperparameters!
        length_scale = round(1.0 / max(0.5, float(profile.prosody.speed)), 3)
        noise_scale = round(0.42 + 0.42 * float(profile.prosody.expressiveness), 3)
        noise_w = round(0.55 + 0.40 * float(profile.prosody.breathiness), 3)
        payload = json.dumps({
            "text": text[:MAX_TTS_TEXT_CHARS],
            "voice": profile.piper_voice,
            "length_scale": length_scale,
            "noise_scale": noise_scale,
            "noise_w": noise_w,
        }).encode("utf-8")
        req = Request(
            self.piper_url,
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "audio/wav", "Connection": "close"},
            method="POST",
        )
        opener = build_opener(ProxyHandler({}))
        t0 = time.perf_counter()
        with opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read(MAX_TTS_AUDIO_BYTES + 1)
        wav_bytes = self._validate_wav(raw, "piper_http")
        return {
            "ok": True,
            "backend": "piper_http",
            "quality_tier": "neural_piper_22khz",
            "sample_rate": DEFAULT_PIPER_HIGH_SAMPLE_RATE,
            "voice_spec": profile.piper_voice,
            "vits_params": {"length_scale": length_scale, "noise_scale": noise_scale, "noise_w": noise_w},
            "wav_bytes": wav_bytes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _speak_piper_cmd(self, text: str, profile: VoiceIdentityProfile) -> dict[str, Any]:
        cmd = [tok.strip('"') for tok in shlex.split(self.tts_cmd, posix=(os.name != "nt"))]
        if not cmd:
            raise RuntimeError("Empty TTS command")
        env = dict(os.environ)
        env["HELIX_TTS_VOICE"] = profile.piper_voice[:64]
        env["HELIX_TTS_RATE"] = str(int(round(175.0 * float(profile.prosody.speed))))
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            input=text[:MAX_TTS_TEXT_CHARS].encode("utf-8"),
            env=env,
            capture_output=True,
            timeout=self.timeout_s,
            shell=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace")[:200]
            raise RuntimeError(f"piper_cmd exited {proc.returncode}: {err}")
        wav_bytes = self._validate_wav(proc.stdout, "piper_cmd")
        is_espeak = "espeak" in Path(cmd[0]).name.lower()
        return {
            "ok": True,
            "backend": "espeak_cmd" if is_espeak else "piper_cmd",
            "quality_tier": "robotic_fallback" if is_espeak else "neural_piper_22khz",
            "sample_rate": DEFAULT_PIPER_HIGH_SAMPLE_RATE,
            "voice_spec": profile.piper_voice,
            "wav_bytes": wav_bytes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _speak_native_head(
        self,
        text: str,
        profile: VoiceIdentityProfile,
        *,
        voice_head: Any | None = None,
        brain_hidden: Any | None = None,
    ) -> dict[str, Any]:
        import torch  # noqa: PLC0415

        t0 = time.perf_counter()
        head = voice_head
        if head is None:
            head = build_learnable_voice_identity_head(d_model=128, initial_profile=profile)
        head.eval()
        dev = head.signature_embedding.device
        if brain_hidden is not None:
            h_in = brain_hidden.to(device=dev, dtype=torch.float32)
        else:
            # Deterministic text-derived latent cue when called standalone without full LLM hidden state
            h_vec = _deterministic_voice_embedding(f"text:{text[:240]}", dim=head.d_model)
            h_in = torch.tensor([h_vec], dtype=torch.float32, device=dev)
        est_dur = max(0.6, min(8.0, 0.45 + 0.055 * len(text.split()) * 4.5))
        with torch.no_grad():
            wav_t, _out = head.synthesize_pcm(h_in, prosody=profile.prosody, duration_s=est_dur)
        wav_bytes = encode_pcm_float_to_wav_bytes(wav_t[0].detach().cpu().numpy(), sample_rate=head.sample_rate)
        return {
            "ok": True,
            "backend": "native_omni_voice_head",
            "quality_tier": "native_ddsp_learnable",
            "sample_rate": int(head.sample_rate),
            "voice_spec": profile.voice_id,
            "wav_bytes": wav_bytes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def synthesize(
        self,
        text: str,
        *,
        profile: VoiceIdentityProfile | None = None,
        prefer_backend: str | None = None,
        apply_identity_shaping: bool = True,
        allow_native_fallback: bool = True,
        voice_head: Any | None = None,
        brain_hidden: Any | None = None,
    ) -> dict[str, Any]:
        """Synthesize speech using the highest-quality available neural voice backend + HELIX's voice identity."""
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("synthesize requires non-empty text")
        prof = profile if profile is not None else self.store.load_profile()

        order: list[str] = []
        if prefer_backend:
            order.append(str(prefer_backend).strip().lower())
        for cand in ("kokoro_http", "kokoro_python", "piper_http", "piper_cmd", "native_head"):
            if cand not in order:
                order.append(cand)

        errors: list[str] = []
        for backend in order:
            try:
                res: dict[str, Any] | None = None
                if backend == "kokoro_http":
                    if not self.kokoro_url:
                        continue
                    res = self._speak_kokoro_http(clean_text, prof)
                elif backend == "kokoro_python":
                    if not self._has_kokoro_python():
                        continue
                    res = self._speak_kokoro_python(clean_text, prof)
                elif backend == "piper_http":
                    if not self.piper_url:
                        continue
                    res = self._speak_piper_http(clean_text, prof)
                elif backend == "piper_cmd":
                    if not self.tts_cmd:
                        continue
                    res = self._speak_piper_cmd(clean_text, prof)
                elif backend == "native_head":
                    if not allow_native_fallback and prefer_backend != "native_head":
                        continue
                    res = self._speak_native_head(
                        clean_text, prof, voice_head=voice_head, brain_hidden=brain_hidden
                    )
                if res is not None:
                    wav_out = res["wav_bytes"]
                    shaped = False
                    if apply_identity_shaping and backend != "native_head":
                        wav_out = apply_voice_identity_postprocess(wav_out, prof)
                        shaped = True
                    res["wav_bytes"] = wav_out
                    res["bytes"] = len(wav_out)
                    res["voice_id"] = prof.voice_id
                    res["identity_shaped"] = shaped
                    res["fallback_errors"] = errors
                    return res
            except (URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                errors.append(f"{backend}: {str(exc)[:160]}")
                continue

        return {
            "ok": False,
            "available": False,
            "voice_id": prof.voice_id,
            "error": "; ".join(errors) if errors else "No TTS backend configured (set KOKORO_TTS_URL, HELIX_PIPER_URL, or HELIX_VOICE_TTS_CMD)",
            "recommended_upgrade": self.recommended_spark_upgrade(),
        }

    def status(self) -> dict[str, Any]:
        """Honest capability report across all voice backends & active learned voice identity (zero torch)."""
        active = self.store.load_profile()
        backends = {
            "kokoro_http": {
                "configured": bool(self.kokoro_url),
                "quality_tier": "neural_expressive_24khz",
                "supports_custom_voice_blend": True,
                "vram_mb_est": 280,
            },
            "kokoro_python": {
                "installed": self._has_kokoro_python(),
                "quality_tier": "neural_expressive_24khz",
                "supports_custom_voice_blend": True,
                "vram_mb_est": 280,
            },
            "piper_http": {
                "configured": bool(self.piper_url),
                "quality_tier": "neural_piper_22khz",
                "supports_vits_prosody": True,
                "vram_mb_est": 80,
            },
            "piper_cmd": {
                "configured": bool(self.tts_cmd),
                "quality_tier": "neural_piper_22khz",
                "supports_vits_prosody": False,
            },
            "native_omni_voice_head": {
                "available": True,
                "quality_tier": "native_ddsp_learnable",
                "trainable_inside_unified_brain": True,
            },
        }
        return {
            "schema": VOICE_IDENTITY_SCHEMA,
            "active_voice": {
                "voice_id": active.voice_id,
                "display_name": active.display_name,
                "effective_f0_hz": active.effective_f0_hz(),
                "formant_hz": list(active.formant_hz),
                "kokoro_voice_spec": format_kokoro_blend_spec(active.kokoro_voice_blend),
                "piper_voice": active.piper_voice,
                "evolution_step": active.evolution_step,
                "cloning_refs_absorbed": active.cloning_refs_absorbed,
                "prosody": active.prosody.to_dict(),
            },
            "saved_profiles": self.store.list_profiles(),
            "backends": backends,
            "recommended_upgrade": self.recommended_spark_upgrade(),
        }

    @staticmethod
    def recommended_spark_upgrade() -> dict[str, Any]:
        """Concrete DGX Spark GB10 neural voice upgrade guidance (Kokoro-82M + Piper High)."""
        return {
            "primary_recommendation": "Kokoro-82M (OpenAI-compatible /v1/audio/speech, 24 kHz, <300 MB VRAM)",
            "why": (
                "Human-grade natural prosody at 24 kHz in <300 MB VRAM with native style-vector "
                "interpolation (accepts HELIX's learned `kokoro_voice_spec` blends directly!)."
            ),
            "secondary_recommendation": "Piper High (en_US-lessac-high.onnx / en_US-ryan-high.onnx, 22.05 kHz, CPU/GPU <100 MB)",
            "kokoro_endpoint_env": "KOKORO_TTS_URL=http://127.0.0.1:8880",
            "piper_endpoint_env": "HELIX_PIPER_URL=http://127.0.0.1:5000",
        }


__all__ = [
    "DEFAULT_KOKORO_SAMPLE_RATE",
    "DEFAULT_NATIVE_SAMPLE_RATE",
    "DEFAULT_PIPER_HIGH_SAMPLE_RATE",
    "KOKORO_VOICE_ANCHORS",
    "PIPER_HIGH_VOICE_CATALOG",
    "VOICE_EMBEDDING_DIM",
    "VOICE_IDENTITY_SCHEMA",
    "VOICE_PROSODY_BOUNDS",
    "NeuralVoiceEngine",
    "VoiceIdentityProfile",
    "VoiceIdentityStore",
    "VoiceProsodyControls",
    "apply_voice_identity_postprocess",
    "build_learnable_voice_identity_head",
    "compute_kokoro_voice_blend",
    "encode_pcm_float_to_wav_bytes",
    "evolve_voice_from_feedback",
    "extract_voice_reference_fingerprint",
    "format_kokoro_blend_spec",
    "make_preset_voice_profile",
    "sanitize_voice_id",
    "select_best_piper_high_voice",
]
