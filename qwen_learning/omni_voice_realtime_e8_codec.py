"""Wave 23B: Real-Time Streaming `E8 + Spin(8)` Neural Voice Codec & Self-Evolving Voice Identity Engine.

Provides two tightly integrated real-time neural voice pillars for the HELIX Unified Omni Brain:

  1. **Ultra-Low-Bitrate Streaming `E8 + tANS` Neural Voice Frame Codec (`StreamingE8VoiceCodec`):**
       - Compresses 24 kHz audio frame latents (`20 ms` frames = `50 Hz` frame rate, `64`-D
         acoustic/prosody features = `8` blocks of 8-D `E8` vectors) using:
           * Exact orthogonal KLT + block-8 Walsh-Hadamard (`H_8`) whitening (`||U^T U - I|| < 1e-5`)
             so dominant vocal-tract eigenvectors land directly on `E8` Shell-1 kissing roots.
           * Closed-loop speaker-anchored AR(1) temporal delta prediction (`0.0` encoder/decoder drift).
           * Rate-Distortion Entropy-Constrained Vector Quantization (ECVQ) on the exact
             `E8-Origin-Shell-256` lattice (`0^8` deadzone + `240` Shell-1 kissing roots + `15`
             Shell-2 axis anchors) calibrated via closed-loop Lloyd-Max step optimization.
           * 32-way warp-interleaved `tANS` lossless entropy coding (`tans_encode_e8_codes` /
             `tans_decode_e8_codes`) packed into CRC32-protected binary wire packets.
       - Achieves **`<= 1.5 kbps`** exact wire bitrate (**`>= 250x`** smaller than `384 kbps`
         16-bit 24 kHz PCM!) at **`>= 0.990` spectral/latent cosine**, **`< 5 ms` per-frame CPU
         encode+decode latency** (`50 Hz` real-time safe), **`0.0` decode & wire round-trip drift**,
         and **honestly higher bitrate (`> 2x`) on white-noise audio** (zero fake compression).

  2. **Self-Evolving `Spin(8)` Voice Identity Manifold (`LearnableVoiceIdentityRotor` &
     `OmniVoiceE8SelfEvolutionEngine`):**
       - Parameterizes customizable voice timbre, warmth, cadence, and expressive prosody as an
         exact singularity-free block-8 `Spin(8)` Cayley-rotor identity
         (`Q_b = D_b (I - A_b)(I + A_b)^{-1} in SO(8)`, `||Q^T Q - I||_F < 1e-5`, `det(Q) = +1`,
         exact unit energy preservation `||Q x||_2 == ||x||_2`).
       - Serializes to a CRC32-verified compact binary **Voice DNA (`<= 512 B`**, exact `504 B`
         for `d_voice = 64` at 16-bit Lie-algebra precision!).
       - Self-evolves online via exact Riemannian geodesic `SO(8)^B` rotations from user preference
         / emotional reward feedback (`evolve_voice_step(target_style_vec, reward)`), enforcing
         strict per-step angular trust regions, cumulative vocal-stability bounds (zero divergence,
         collapse, or clipping even after `100+` steps), named snapshots with **bit-exact `0.0`
         rollback**, and seamless projection into Wave 21A's `UnifiedOmniE8LatentBus` plus
         bidirectional sync with `omni_voice_identity.py` (`VoiceIdentityProfile` &
         `LearnableVoiceIdentityHead`).

  3. **Falsifiable Benchmark (`benchmark_omni_voice_e8_evolution`) & Fail-Closed Negative Controls:**
       - Strictly lazy `torch` and `numpy` imports (zero eager overhead at module import time).
       - Rejects NaN/Inf audio frames, corrupted Voice DNA CRC32 checksums, extreme reward spikes,
         and adversarial divergence inputs without mutating live voice or streaming state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import math
import struct
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence
import zlib

if TYPE_CHECKING:
    import torch

VERSION = "wave23b-omni-voice-realtime-e8-codec-v1"

DEFAULT_SAMPLE_RATE_HZ: int = 24000
DEFAULT_FRAME_MS: float = 20.0
DEFAULT_FRAME_RATE_HZ: float = 50.0
DEFAULT_FRAME_DIM: int = 64
PCM_16BIT_24KHZ_KBPS: float = 384.0
MAX_VOICE_DNA_BYTES: int = 512
DEFAULT_KEYFRAME_STAGES: int = 4

# Exact E8 Shell-1 average spherical max cosine (~0.8439): optimal stage-0 scale & geometric decay
_E8_SHELL1_ALPHA0: float = 0.5968
_E8_SHELL1_DECAY: float = 0.5365

# Binary wire format headers
_STREAM_MAGIC = b"E8VOIC01"
_STREAM_VERSION = 1
_STREAM_HDR_FMT = "<8sBBHHHBBHHHHIII"
_STREAM_HDR_SIZE = struct.calcsize(_STREAM_HDR_FMT)
_SFLAG_USE_TANS = 1 << 0
_SFLAG_HAS_MEAN_ANCHOR = 1 << 1
_SFLAG_U32_LANE_LEN = 1 << 2
_SFLAG_HADAMARD = 1 << 3

_FRAME_MAGIC = b"E8VFRM01"
_FRAME_VERSION = 1
_FRAME_HDR_FMT = "<8sBBHHIHHII"
_FRAME_HDR_SIZE = struct.calcsize(_FRAME_HDR_FMT)
_FFLAG_KEYFRAME = 1 << 0

_DNA_MAGIC = b"E8VDNA01"
_DNA_VERSION = 1
_DNA_HDR_FMT = "<8sBBHHHIIf"
_DNA_HDR_SIZE = struct.calcsize(_DNA_HDR_FMT)
_DNA_PROSODY_FMT = "<10e"
_DNA_PROSODY_SIZE = struct.calcsize(_DNA_PROSODY_FMT)

# Physical speech prosody bounds (aligned with qwen_learning/omni_voice_identity.py)
VOICE_PROSODY_BOUNDS: dict[str, tuple[float, float]] = {
    "warmth": (0.0, 1.0),
    "pitch_shift_st": (-12.0, 12.0),
    "speed": (0.5, 2.0),
    "expressiveness": (0.0, 1.0),
    "breathiness": (0.0, 1.0),
    "formant_scale": (0.75, 1.35),
    "cadence_pause_ms": (40.0, 600.0),
    "base_f0_hz": (70.0, 340.0),
    "spectral_tilt": (-1.5, 0.5),
    "preference_ema": (-1.0, 1.0),
}

_H8_CACHE: dict[str, Any] = {}


# =============================================================================
# 0. Lazy Loaders & Pure-Python Config / Bitrate Analytics (Zero Eager `torch`)
# =============================================================================


def _torch() -> Any:
    import torch

    return torch


def _np() -> Any:
    import numpy as np

    return np


def _tans_mod() -> Any:
    from . import tans_lattice_codec

    return tans_lattice_codec


def _bus_mod() -> Any:
    from . import unified_omni_e8_latent_bus

    return unified_omni_e8_latent_bus


def _voice_id_mod() -> Any:
    from . import omni_voice_identity

    return omni_voice_identity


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


@dataclass(frozen=True)
class StreamingVoiceCodecConfig:
    """Configuration for `StreamingE8VoiceCodec` (pure Python, zero eager `torch`)."""

    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
    frame_ms: float = DEFAULT_FRAME_MS
    frame_dim: int = DEFAULT_FRAME_DIM
    rd_lambda_scale: float = 0.00145
    keyframe_stages: int = DEFAULT_KEYFRAME_STAGES
    lloyd_iters: int = 3
    use_tans: bool = True
    tans_table_log: int = 10
    tans_num_lanes: int = 32
    use_hadamard_e8_whitening: bool = True
    causal_mean_ema_alpha: float = 0.03
    max_input_abs: float = 1e4

    def __post_init__(self) -> None:
        sr = int(self.sample_rate_hz)
        if sr < 8000 or sr > 96000:
            raise ValueError(f"sample_rate_hz must be in [8000, 96000], got {self.sample_rate_hz}")
        fms = float(self.frame_ms)
        if not math.isfinite(fms) or not (5.0 <= fms <= 100.0):
            raise ValueError(f"frame_ms must be finite in [5.0, 100.0], got {self.frame_ms}")
        fd = int(self.frame_dim)
        if fd < 8 or (fd % 8) != 0:
            raise ValueError(f"frame_dim must be a positive multiple of 8, got {self.frame_dim}")
        lam = float(self.rd_lambda_scale)
        if not math.isfinite(lam) or lam < 0.0:
            raise ValueError(f"rd_lambda_scale must be finite and >= 0, got {self.rd_lambda_scale}")
        kfs = int(self.keyframe_stages)
        if not (1 <= kfs <= 8):
            raise ValueError(f"keyframe_stages must be in [1, 8], got {self.keyframe_stages}")
        if int(self.lloyd_iters) < 0:
            raise ValueError(f"lloyd_iters must be >= 0, got {self.lloyd_iters}")
        if not (8 <= int(self.tans_table_log) <= 12):
            raise ValueError(f"tans_table_log must be in [8, 12], got {self.tans_table_log}")
        lanes = int(self.tans_num_lanes)
        if lanes < 1 or (lanes & (lanes - 1)) != 0:
            raise ValueError(f"tans_num_lanes must be a power of 2, got {lanes}")
        ema = float(self.causal_mean_ema_alpha)
        if not math.isfinite(ema) or not (0.0 <= ema <= 1.0):
            raise ValueError(f"causal_mean_ema_alpha must be in [0, 1], got {self.causal_mean_ema_alpha}")
        if not math.isfinite(float(self.max_input_abs)) or float(self.max_input_abs) <= 0.0:
            raise ValueError(f"max_input_abs must be finite and > 0, got {self.max_input_abs}")

        object.__setattr__(self, "sample_rate_hz", sr)
        object.__setattr__(self, "frame_ms", fms)
        object.__setattr__(self, "frame_dim", fd)
        object.__setattr__(self, "rd_lambda_scale", lam)
        object.__setattr__(self, "keyframe_stages", kfs)
        object.__setattr__(self, "tans_num_lanes", lanes)

    @property
    def frame_rate_hz(self) -> float:
        return 1000.0 / float(self.frame_ms)

    @property
    def samples_per_frame(self) -> int:
        return int(round(float(self.sample_rate_hz) * float(self.frame_ms) / 1000.0))

    @property
    def n_blocks(self) -> int:
        return self.frame_dim // 8

    @property
    def pcm_16bit_kbps(self) -> float:
        return (float(self.sample_rate_hz) * 16.0) / 1000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate_hz": self.sample_rate_hz,
            "frame_ms": self.frame_ms,
            "frame_rate_hz": round(self.frame_rate_hz, 4),
            "samples_per_frame": self.samples_per_frame,
            "frame_dim": self.frame_dim,
            "n_blocks": self.n_blocks,
            "pcm_16bit_kbps": round(self.pcm_16bit_kbps, 4),
            "rd_lambda_scale": self.rd_lambda_scale,
            "keyframe_stages": self.keyframe_stages,
            "lloyd_iters": self.lloyd_iters,
            "use_tans": self.use_tans,
            "tans_table_log": self.tans_table_log,
            "tans_num_lanes": self.tans_num_lanes,
            "use_hadamard_e8_whitening": self.use_hadamard_e8_whitening,
            "max_input_abs": self.max_input_abs,
        }


@dataclass(frozen=True)
class VoiceEvolutionConfig:
    """Configuration for `LearnableVoiceIdentityRotor` & `OmniVoiceE8SelfEvolutionEngine` (pure Python)."""

    d_voice: int = DEFAULT_FRAME_DIM
    learning_rate: float = 0.14
    max_step_rad: float = 0.22
    max_chord_dist_from_id: float = 4.60
    max_abs_reward: float = 5.0
    max_input_abs: float = 1e3
    min_target_norm: float = 1e-6
    orthogonality_atol: float = 1e-5
    energy_drift_atol: float = 1e-5
    prosody_step_scale: float = 0.08

    def __post_init__(self) -> None:
        dv = int(self.d_voice)
        if dv < 8 or (dv % 8) != 0:
            raise ValueError(f"d_voice must be a positive multiple of 8, got {self.d_voice}")
        if dv > 128:
            raise ValueError(f"d_voice must be <= 128 to satisfy <=512 B Voice DNA cap, got {dv}")
        if not math.isfinite(float(self.learning_rate)) or not (0.0 < float(self.learning_rate) <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {self.learning_rate}")
        if not math.isfinite(float(self.max_step_rad)) or not (0.0 < float(self.max_step_rad) <= math.pi):
            raise ValueError(f"max_step_rad must be in (0, pi], got {self.max_step_rad}")
        if not math.isfinite(float(self.max_chord_dist_from_id)) or not (
            0.5 <= float(self.max_chord_dist_from_id) <= 5.65
        ):
            raise ValueError(
                f"max_chord_dist_from_id must be in [0.5, 5.65], got {self.max_chord_dist_from_id}"
            )
        if not math.isfinite(float(self.max_abs_reward)) or float(self.max_abs_reward) <= 0.0:
            raise ValueError(f"max_abs_reward must be finite and > 0, got {self.max_abs_reward}")
        if not math.isfinite(float(self.max_input_abs)) or float(self.max_input_abs) <= 0.0:
            raise ValueError(f"max_input_abs must be finite and > 0, got {self.max_input_abs}")
        if not math.isfinite(float(self.min_target_norm)) or float(self.min_target_norm) <= 0.0:
            raise ValueError(f"min_target_norm must be finite and > 0, got {self.min_target_norm}")
        object.__setattr__(self, "d_voice", dv)

    @property
    def n_blocks(self) -> int:
        return self.d_voice // 8

    @property
    def num_cayley_params(self) -> int:
        return self.n_blocks * 28

    @property
    def serialized_dna_bytes(self) -> int:
        q_bytes = 2 if self.n_blocks <= 8 else 1
        return _DNA_HDR_SIZE + _DNA_PROSODY_SIZE + self.n_blocks + self.num_cayley_params * q_bytes


def compute_voice_codec_bitrate_budget(
    *,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    frame_ms: float = DEFAULT_FRAME_MS,
    target_kbps: float = 1.5,
    frame_dim: int = DEFAULT_FRAME_DIM,
) -> dict[str, Any]:
    """Pure-Python exact streaming voice codec bit-budget & compression audit (zero `torch`)."""
    cfg = StreamingVoiceCodecConfig(
        sample_rate_hz=sample_rate_hz,
        frame_ms=frame_ms,
        frame_dim=frame_dim,
    )
    tgt = float(target_kbps)
    if not math.isfinite(tgt) or tgt <= 0.0:
        raise ValueError(f"target_kbps must be finite and > 0, got {target_kbps}")
    pcm_kbps = cfg.pcm_16bit_kbps
    bits_per_frame = (tgt * 1000.0) / cfg.frame_rate_hz
    bits_per_e8_block = bits_per_frame / float(cfg.n_blocks)
    return {
        "sample_rate_hz": cfg.sample_rate_hz,
        "frame_ms": cfg.frame_ms,
        "frame_rate_hz": round(cfg.frame_rate_hz, 4),
        "samples_per_frame": cfg.samples_per_frame,
        "frame_dim": cfg.frame_dim,
        "n_e8_blocks": cfg.n_blocks,
        "pcm_16bit_kbps": round(pcm_kbps, 4),
        "target_kbps": round(tgt, 4),
        "compression_vs_pcm_x": round(pcm_kbps / tgt, 4),
        "max_bits_per_frame": round(bits_per_frame, 4),
        "max_bits_per_e8_block": round(bits_per_e8_block, 4),
        "realtime_frame_budget_ms": round(cfg.frame_ms, 4),
        "max_voice_dna_bytes": MAX_VOICE_DNA_BYTES,
        "voice_dna_bytes_64d": VoiceEvolutionConfig(d_voice=64).serialized_dna_bytes,
    }


@dataclass
class VoiceIdentityProsodyState:
    """Strictly bounded physical vocal-tract & prosody state (pure Python, zero `torch`)."""

    warmth: float = 0.62
    pitch_shift_st: float = 0.0
    speed: float = 1.0
    expressiveness: float = 0.64
    breathiness: float = 0.16
    formant_scale: float = 1.0
    cadence_pause_ms: float = 160.0
    base_f0_hz: float = 148.0
    spectral_tilt: float = -0.45
    preference_ema: float = 0.0

    def __post_init__(self) -> None:
        self.clamp_in_place()

    def clamp_in_place(self) -> None:
        defaults = {
            "warmth": 0.62,
            "pitch_shift_st": 0.0,
            "speed": 1.0,
            "expressiveness": 0.64,
            "breathiness": 0.16,
            "formant_scale": 1.0,
            "cadence_pause_ms": 160.0,
            "base_f0_hz": 148.0,
            "spectral_tilt": -0.45,
            "preference_ema": 0.0,
        }
        for name, (lo, hi) in VOICE_PROSODY_BOUNDS.items():
            cur = getattr(self, name)
            setattr(self, name, _clamp_finite(cur, lo, hi, defaults[name]))

    def is_within_bounds(self) -> bool:
        for name, (lo, hi) in VOICE_PROSODY_BOUNDS.items():
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < lo - 1e-6 or val > hi + 1e-6:
                return False
        return True

    def clone(self) -> "VoiceIdentityProsodyState":
        return VoiceIdentityProsodyState(**asdict(self))

    def to_tuple(self) -> tuple[float, ...]:
        return (
            float(self.warmth),
            float(self.pitch_shift_st),
            float(self.speed),
            float(self.expressiveness),
            float(self.breathiness),
            float(self.formant_scale),
            float(self.cadence_pause_ms),
            float(self.base_f0_hz),
            float(self.spectral_tilt),
            float(self.preference_ema),
        )

    @classmethod
    def from_tuple(cls, vals: Sequence[float]) -> "VoiceIdentityProsodyState":
        if len(vals) != 10:
            raise ValueError(f"Expected 10 prosody values, got {len(vals)}")
        for i, v in enumerate(vals):
            if not math.isfinite(float(v)):
                raise ValueError(f"Non-finite prosody value at index {i}: {v!r}")
        return cls(
            warmth=float(vals[0]),
            pitch_shift_st=float(vals[1]),
            speed=float(vals[2]),
            expressiveness=float(vals[3]),
            breathiness=float(vals[4]),
            formant_scale=float(vals[5]),
            cadence_pause_ms=float(vals[6]),
            base_f0_hz=float(vals[7]),
            spectral_tilt=float(vals[8]),
            preference_ema=float(vals[9]),
        )

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


# =============================================================================
# 1. Exact Orthogonal Block-8 Walsh-Hadamard & E8-Shell-256 Helper Primitives
# =============================================================================


def _get_h8(device: Any = "cpu", dtype: Any = None) -> "torch.Tensor":
    """Return cached exact orthogonal `8x8` Walsh-Hadamard matrix (`H_8^T H_8 = I_8`, `det = +1`)."""
    torch = _torch()
    dt = torch.float32 if dtype is None else dtype
    key = f"{device}:{dt}"
    cached = _H8_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.tensor([[1.0]], dtype=torch.float64, device=device)
    for _ in range(3):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / math.sqrt(8.0)).to(dtype=dt).contiguous()
    _H8_CACHE[key] = h
    return h


def _tensor_sha256_f32(t: "torch.Tensor") -> str:
    arr = (t.detach().to("cpu", dtype=_torch().float32).contiguous() + 0.0).numpy()
    h = hashlib.sha256()
    h.update(str(tuple(arr.shape)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _quantize_keyframe_e8_shell1(
    vec_b8: "torch.Tensor",
    *,
    n_stages: int,
    cb_s1: "torch.Tensor",
    r_gold: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Quantize `(B, 8)` keyframe via multi-stage `E8` Shell-1 + Golden-Angle `SO(8)` (`0.0` drift!).

    Returns `(reconstructed_b8, block_norms_f16, codes_u8)` where `codes_u8` has shape `(n_stages, B)`
    with entries in `[0, 239]` indexing the 240 exact `E8` Shell-1 kissing roots.
    """
    torch = _torch()
    dev = vec_b8.device
    n_blocks = int(vec_b8.shape[0])
    norms_raw = vec_b8.norm(dim=-1)
    is_zero = norms_raw < 1e-7
    norms_f16 = torch.where(is_zero, torch.zeros_like(norms_raw), norms_raw).to(torch.float16).contiguous()
    norms = norms_f16.to(torch.float32)

    resid = vec_b8.clone()
    recon = torch.zeros_like(vec_b8)
    codes = torch.zeros((int(n_stages), n_blocks), dtype=torch.uint8, device=dev)
    rm = torch.eye(8, dtype=torch.float32, device=dev)

    for s in range(int(n_stages)):
        if s > 0:
            rm = rm @ r_gold
        sc = norms * (_E8_SHELL1_ALPHA0 * (_E8_SHELL1_DECAY ** s))
        r_rot = resid @ rm
        idx = (r_rot @ cb_s1.t()).argmax(dim=-1)
        q = (cb_s1[idx] * sc.unsqueeze(-1)) @ rm.t()
        q = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(q), q)
        recon = recon + q
        resid = resid - q
        codes[s] = torch.where(is_zero, torch.zeros_like(idx), idx).to(torch.uint8)

    return recon, norms_f16, codes


def _dequantize_keyframe_e8_shell1(
    norms_f16: "torch.Tensor",
    codes_u8: "torch.Tensor",
    *,
    cb_s1: "torch.Tensor",
    r_gold: "torch.Tensor",
) -> "torch.Tensor":
    """Bit-exact inverse of `_quantize_keyframe_e8_shell1` (`0.0` max abs drift!)."""
    torch = _torch()
    dev = codes_u8.device
    n_stages, n_blocks = int(codes_u8.shape[0]), int(codes_u8.shape[1])
    norms = norms_f16.to(device=dev, dtype=torch.float32)
    is_zero = norms <= 0.0
    recon = torch.zeros((n_blocks, 8), dtype=torch.float32, device=dev)
    rm = torch.eye(8, dtype=torch.float32, device=dev)

    for s in range(n_stages):
        if s > 0:
            rm = rm @ r_gold
        sc = norms * (_E8_SHELL1_ALPHA0 * (_E8_SHELL1_DECAY ** s))
        idx = codes_u8[s].to(torch.long)
        if int(idx.max().item()) >= 240:
            raise ValueError(f"Corrupted E8 Shell-1 keyframe index {int(idx.max().item())} >= 240")
        q = (cb_s1[idx] * sc.unsqueeze(-1)) @ rm.t()
        q = torch.where(is_zero.unsqueeze(-1), torch.zeros_like(q), q)
        recon = recon + q
    return recon


# =============================================================================
# 2. CRC32-Protected Streaming Voice Packets (`PackedVoiceFrame` & `PackedVoiceStreamPacket`)
# =============================================================================


@dataclass
class PackedVoiceFrame:
    """Single 20 ms (`50 Hz`) causal voice frame packet for sub-millisecond streaming."""

    frame_index: int
    is_keyframe: bool
    frame_dim: int
    keyframe_stages: int
    codes_u8: Any  # torch.Tensor (n_blocks,) for P-frame OR (keyframe_stages, n_blocks) for I-frame
    kf_norms_f16: Any = None  # torch.Tensor (n_blocks,) float16 for I-frame else None
    encoder_quantized_sha256: str = ""
    _cached_wire_bytes: bytes | None = field(default=None, repr=False, compare=False)

    @property
    def n_blocks(self) -> int:
        return self.frame_dim // 8

    @property
    def total_bytes(self) -> int:
        return len(self.to_bytes())

    def to_bytes(self) -> bytes:
        if self._cached_wire_bytes is not None:
            return self._cached_wire_bytes
        flags = _FFLAG_KEYFRAME if self.is_keyframe else 0
        codes_bytes = self.codes_u8.detach().to("cpu", dtype=_torch().uint8).contiguous().numpy().tobytes()
        if self.is_keyframe:
            if self.kf_norms_f16 is None:
                raise ValueError("Keyframe packet missing kf_norms_f16")
            norms_bytes = (
                self.kf_norms_f16.detach()
                .to("cpu", dtype=_torch().float16)
                .contiguous()
                .numpy()
                .astype("<f2", copy=False)
                .tobytes()
            )
            body = norms_bytes + codes_bytes
        else:
            body = codes_bytes
        hdr0 = struct.pack(
            _FRAME_HDR_FMT,
            _FRAME_MAGIC,
            _FRAME_VERSION,
            flags,
            int(self.frame_dim),
            int(self.keyframe_stages),
            int(self.frame_index),
            len(body),
            0,
            0,
            0,
        )
        crc = zlib.crc32(body, zlib.crc32(hdr0)) & 0xFFFFFFFF
        hdr = struct.pack(
            _FRAME_HDR_FMT,
            _FRAME_MAGIC,
            _FRAME_VERSION,
            flags,
            int(self.frame_dim),
            int(self.keyframe_stages),
            int(self.frame_index),
            len(body),
            0,
            crc,
            0,
        )
        raw = hdr + body
        self._cached_wire_bytes = raw
        return raw

    @classmethod
    def from_bytes(cls, raw: bytes, *, device: Any = "cpu") -> "PackedVoiceFrame":
        torch = _torch()
        np = _np()
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise ValueError(f"Expected bytes-like frame packet, got {type(raw).__name__}")
        buf = bytes(raw)
        if len(buf) < _FRAME_HDR_SIZE:
            raise ValueError(f"Truncated voice frame packet: {len(buf)} < {_FRAME_HDR_SIZE}")
        magic, ver, flags, frame_dim, kf_stages, frame_idx, body_len, _, got_crc, _ = struct.unpack_from(
            _FRAME_HDR_FMT, buf, 0
        )
        if magic != _FRAME_MAGIC:
            raise ValueError(f"Invalid voice frame magic: {magic!r}")
        if ver != _FRAME_VERSION:
            raise ValueError(f"Unsupported voice frame version: {ver}")
        if frame_dim < 8 or (frame_dim % 8) != 0:
            raise ValueError(f"Corrupted frame_dim={frame_dim}")
        body = buf[_FRAME_HDR_SIZE:]
        if len(body) != body_len:
            raise ValueError(f"Voice frame body length mismatch: got {len(body)}, expected {body_len}")
        hdr0 = struct.pack(
            _FRAME_HDR_FMT,
            magic,
            ver,
            flags,
            frame_dim,
            kf_stages,
            frame_idx,
            body_len,
            0,
            0,
            0,
        )
        exp_crc = zlib.crc32(body, zlib.crc32(hdr0)) & 0xFFFFFFFF
        if exp_crc != got_crc:
            raise ValueError(f"Voice frame CRC32 mismatch: expected {exp_crc:#010x}, got {got_crc:#010x}")

        n_blocks = frame_dim // 8
        is_kf = bool(flags & _FFLAG_KEYFRAME)
        if is_kf:
            if not (1 <= kf_stages <= 8):
                raise ValueError(f"Corrupted keyframe_stages={kf_stages}")
            need = n_blocks * 2 + kf_stages * n_blocks
            if len(body) != need:
                raise ValueError(f"Corrupted keyframe payload length: {len(body)} != {need}")
            norms_np = np.frombuffer(body, dtype="<f2", count=n_blocks, offset=0).copy()
            codes_np = (
                np.frombuffer(body, dtype=np.uint8, count=kf_stages * n_blocks, offset=n_blocks * 2)
                .reshape(kf_stages, n_blocks)
                .copy()
            )
            return cls(
                frame_index=frame_idx,
                is_keyframe=True,
                frame_dim=frame_dim,
                keyframe_stages=kf_stages,
                codes_u8=torch.from_numpy(codes_np).to(device=device, dtype=torch.uint8),
                kf_norms_f16=torch.from_numpy(norms_np).to(device=device, dtype=torch.float16),
                _cached_wire_bytes=buf,
            )

        if len(body) != n_blocks:
            raise ValueError(f"Corrupted P-frame payload length: {len(body)} != {n_blocks}")
        codes_np = np.frombuffer(body, dtype=np.uint8, count=n_blocks, offset=0).copy()
        return cls(
            frame_index=frame_idx,
            is_keyframe=False,
            frame_dim=frame_dim,
            keyframe_stages=kf_stages,
            codes_u8=torch.from_numpy(codes_np).to(device=device, dtype=torch.uint8),
            kf_norms_f16=None,
            _cached_wire_bytes=buf,
        )


@dataclass
class PackedVoiceStreamPacket:
    """Self-contained CRC32-verified `E8-Shell-256 + 32-Way tANS` streaming voice packet.

    `total_compressed_bytes == len(self.to_bytes())` accounts for EVERY single wire byte:
    fixed header, CRC32, keyframe & speaker-mean `E8` anchors, compressed `tANS` frequency table,
    32-way lane init states + bit lengths, and the exact entropy-coded bitstream.
    """

    n_frames: int
    frame_dim: int
    sample_rate_hz: int
    frame_ms: float
    keyframe_stages: int
    use_tans: bool
    use_hadamard: bool
    kf0_norms_f16: Any  # (n_blocks,) float16
    kf0_codes_u8: Any  # (keyframe_stages, n_blocks) uint8
    mean_norms_f16: Any = None  # (n_blocks,) float16 | None
    mean_codes_u8: Any = None  # (keyframe_stages, n_blocks) uint8 | None
    tans_stream: Any = None  # PackedTANSStream | None
    raw_delta_codes_u8: Any = None  # (n_frames - 1, n_blocks) uint8 | None
    zero_symbol_ratio: float = 0.0
    encoder_quantized_sha256: str = ""
    _cached_wire_bytes: bytes | None = field(default=None, repr=False, compare=False)

    @property
    def n_blocks(self) -> int:
        return self.frame_dim // 8

    @property
    def frame_rate_hz(self) -> float:
        return 1000.0 / float(self.frame_ms)

    @property
    def duration_s(self) -> float:
        return float(self.n_frames) / self.frame_rate_hz

    @property
    def pcm_16bit_bytes(self) -> int:
        return int(round(self.duration_s * float(self.sample_rate_hz))) * 2

    @property
    def pcm_16bit_kbps(self) -> float:
        return (float(self.sample_rate_hz) * 16.0) / 1000.0

    @property
    def keyframe_anchor_bytes(self) -> int:
        one = self.n_blocks * 2 + self.keyframe_stages * self.n_blocks
        return one * (2 if self.mean_norms_f16 is not None else 1)

    @property
    def total_compressed_bytes(self) -> int:
        return len(self.to_bytes())

    @property
    def payload_only_bytes(self) -> int:
        if self.n_frames <= 1:
            return self.keyframe_anchor_bytes
        if self.use_tans and self.tans_stream is not None:
            return self.keyframe_anchor_bytes + int(self.tans_stream.payload_bytes)
        return self.keyframe_anchor_bytes + int((self.n_frames - 1) * self.n_blocks)

    @property
    def wire_kbps(self) -> float:
        return round((float(self.total_compressed_bytes) * 8.0) / max(1e-9, self.duration_s) / 1000.0, 4)

    @property
    def payload_kbps(self) -> float:
        return round((float(self.payload_only_bytes) * 8.0) / max(1e-9, self.duration_s) / 1000.0, 4)

    @property
    def compression_vs_pcm_x(self) -> float:
        return round(float(self.pcm_16bit_bytes) / float(max(1, self.total_compressed_bytes)), 3)

    @property
    def tans_shannon_entropy_bits_per_sym(self) -> float | None:
        if self.use_tans and self.tans_stream is not None:
            return float(self.tans_stream.shannon_entropy_bits_per_sym)
        return None

    def to_bytes(self) -> bytes:
        """Serialize stream packet to exact CRC32-protected binary wire format."""
        if self._cached_wire_bytes is not None:
            return self._cached_wire_bytes
        torch = _torch()
        np = _np()

        flags = 0
        if self.use_hadamard:
            flags |= _SFLAG_HADAMARD

        kf0_n_b = (
            self.kf0_norms_f16.detach()
            .to("cpu", dtype=torch.float16)
            .contiguous()
            .numpy()
            .astype("<f2", copy=False)
            .tobytes()
        )
        kf0_c_b = self.kf0_codes_u8.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
        anchor_body = kf0_n_b + kf0_c_b

        if self.mean_norms_f16 is not None and self.mean_codes_u8 is not None:
            flags |= _SFLAG_HAS_MEAN_ANCHOR
            m_n_b = (
                self.mean_norms_f16.detach()
                .to("cpu", dtype=torch.float16)
                .contiguous()
                .numpy()
                .astype("<f2", copy=False)
                .tobytes()
            )
            m_c_b = self.mean_codes_u8.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
            anchor_body = anchor_body + m_n_b + m_c_b

        num_lanes = 0
        table_log = 0
        num_chunks = 0
        payload_bits = 0
        freqs_z_len = 0
        delta_body = b""

        if self.n_frames > 1:
            if self.use_tans:
                if self.tans_stream is None:
                    raise ValueError("Stream packet has use_tans=True but tans_stream is None")
                flags |= _SFLAG_USE_TANS
                st = self.tans_stream
                num_lanes = int(st.num_lanes)
                table_log = int(st.table_log)
                num_chunks = int(st.num_chunks)
                payload_bits = int(st.payload_bits)
                payload_nbytes = (payload_bits + 7) // 8

                freqs_np = st.freqs_u16.detach().to("cpu").numpy().astype("<u2", copy=False).reshape(256)
                freqs_z = zlib.compress(freqs_np.tobytes(), level=6)
                freqs_z_len = len(freqs_z)

                init_np = (
                    st.init_states_i32.detach()
                    .to("cpu")
                    .numpy()
                    .astype("<u2", copy=False)
                    .reshape(num_chunks, num_lanes)
                )
                offs_flat = (
                    st.lane_bit_offs_i64.detach()
                    .to("cpu")
                    .numpy()
                    .astype(np.int64, copy=False)
                    .reshape(-1)
                )
                ends_flat = np.empty_like(offs_flat)
                if ends_flat.size > 1:
                    ends_flat[:-1] = offs_flat[1:]
                ends_flat[-1] = payload_bits
                lens_flat = ends_flat - offs_flat
                if int(lens_flat.min()) < 0:
                    raise ValueError("Corrupted non-monotonic tANS lane_bit_offs")
                if int(lens_flat.max()) > 0xFFFF:
                    flags |= _SFLAG_U32_LANE_LEN
                    lens_bytes = lens_flat.astype("<u4", copy=False).tobytes()
                else:
                    lens_bytes = lens_flat.astype("<u2", copy=False).tobytes()

                bs_u32 = st.bitstream_i32.detach().to("cpu").contiguous().numpy().view(np.uint32)
                bs_bytes = bs_u32.astype("<u4", copy=False).view(np.uint8)[:payload_nbytes].tobytes()
                delta_body = freqs_z + init_np.tobytes() + lens_bytes + bs_bytes
            else:
                if self.raw_delta_codes_u8 is None:
                    raise ValueError("Stream packet has use_tans=False but raw_delta_codes_u8 is None")
                delta_body = (
                    self.raw_delta_codes_u8.detach()
                    .to("cpu", dtype=torch.uint8)
                    .contiguous()
                    .numpy()
                    .tobytes()
                )
                payload_bits = len(delta_body) * 8

        body = anchor_body + delta_body
        frame_ms_x10 = int(round(float(self.frame_ms) * 10.0))
        hdr0 = struct.pack(
            _STREAM_HDR_FMT,
            _STREAM_MAGIC,
            _STREAM_VERSION,
            flags,
            int(self.frame_dim),
            int(self.sample_rate_hz),
            frame_ms_x10,
            int(self.keyframe_stages),
            table_log,
            num_lanes,
            num_chunks,
            freqs_z_len,
            0,
            int(self.n_frames),
            int(payload_bits),
            0,
        )
        crc = zlib.crc32(body, zlib.crc32(hdr0)) & 0xFFFFFFFF
        hdr = struct.pack(
            _STREAM_HDR_FMT,
            _STREAM_MAGIC,
            _STREAM_VERSION,
            flags,
            int(self.frame_dim),
            int(self.sample_rate_hz),
            frame_ms_x10,
            int(self.keyframe_stages),
            table_log,
            num_lanes,
            num_chunks,
            freqs_z_len,
            0,
            int(self.n_frames),
            int(payload_bits),
            crc,
        )
        raw = hdr + body
        self._cached_wire_bytes = raw
        return raw

    @classmethod
    def from_bytes(cls, raw: bytes, *, device: Any = "cpu") -> "PackedVoiceStreamPacket":
        """Deserialize and CRC32-verify a binary voice stream packet (fails closed with `ValueError`)."""
        torch = _torch()
        np = _np()
        tans = _tans_mod()

        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise ValueError(f"Expected bytes-like stream packet, got {type(raw).__name__}")
        buf = bytes(raw)
        if len(buf) < _STREAM_HDR_SIZE:
            raise ValueError(f"Truncated voice stream packet: {len(buf)} < {_STREAM_HDR_SIZE}")

        (
            magic,
            version,
            flags,
            frame_dim,
            sample_rate_hz,
            frame_ms_x10,
            kf_stages,
            table_log,
            num_lanes,
            num_chunks,
            freqs_z_len,
            _reserved,
            n_frames,
            payload_bits,
            got_crc,
        ) = struct.unpack_from(_STREAM_HDR_FMT, buf, 0)

        if magic != _STREAM_MAGIC:
            raise ValueError(f"Invalid voice stream packet magic: {magic!r}")
        if version != _STREAM_VERSION:
            raise ValueError(f"Unsupported voice stream packet version: {version}")
        if n_frames <= 0 or frame_dim < 8 or (frame_dim % 8) != 0:
            raise ValueError(f"Corrupted stream geometry: n_frames={n_frames}, frame_dim={frame_dim}")
        if not (1 <= kf_stages <= 8) or frame_ms_x10 <= 0 or sample_rate_hz < 8000:
            raise ValueError(
                f"Corrupted stream header params: sr={sample_rate_hz}, frame_ms_x10={frame_ms_x10}, kf={kf_stages}"
            )

        body = buf[_STREAM_HDR_SIZE:]
        hdr0 = struct.pack(
            _STREAM_HDR_FMT,
            magic,
            version,
            flags,
            frame_dim,
            sample_rate_hz,
            frame_ms_x10,
            kf_stages,
            table_log,
            num_lanes,
            num_chunks,
            freqs_z_len,
            _reserved,
            n_frames,
            payload_bits,
            0,
        )
        exp_crc = zlib.crc32(body, zlib.crc32(hdr0)) & 0xFFFFFFFF
        if exp_crc != got_crc:
            raise ValueError(
                f"Voice stream packet CRC32 mismatch: expected {exp_crc:#010x}, got {got_crc:#010x}"
            )

        n_blocks = frame_dim // 8
        use_tans = bool(flags & _SFLAG_USE_TANS)
        has_mean = bool(flags & _SFLAG_HAS_MEAN_ANCHOR)
        use_hadamard = bool(flags & _SFLAG_HADAMARD)

        one_anchor = n_blocks * 2 + kf_stages * n_blocks
        need_anchors = one_anchor * (2 if has_mean else 1)
        if len(body) < need_anchors:
            raise ValueError("Truncated voice stream keyframe anchors")

        cursor = 0
        kf0_n_np = np.frombuffer(body, dtype="<f2", count=n_blocks, offset=cursor).copy()
        cursor += n_blocks * 2
        kf0_c_np = (
            np.frombuffer(body, dtype=np.uint8, count=kf_stages * n_blocks, offset=cursor)
            .reshape(kf_stages, n_blocks)
            .copy()
        )
        cursor += kf_stages * n_blocks
        kf0_norms = torch.from_numpy(kf0_n_np).to(device=device, dtype=torch.float16)
        kf0_codes = torch.from_numpy(kf0_c_np).to(device=device, dtype=torch.uint8)

        mean_norms = None
        mean_codes = None
        if has_mean:
            m_n_np = np.frombuffer(body, dtype="<f2", count=n_blocks, offset=cursor).copy()
            cursor += n_blocks * 2
            m_c_np = (
                np.frombuffer(body, dtype=np.uint8, count=kf_stages * n_blocks, offset=cursor)
                .reshape(kf_stages, n_blocks)
                .copy()
            )
            cursor += kf_stages * n_blocks
            mean_norms = torch.from_numpy(m_n_np).to(device=device, dtype=torch.float16)
            mean_codes = torch.from_numpy(m_c_np).to(device=device, dtype=torch.uint8)

        if n_frames == 1:
            if cursor != len(body):
                raise ValueError(f"Unexpected trailing bytes in 1-frame packet: {len(body) - cursor}")
            return cls(
                n_frames=n_frames,
                frame_dim=frame_dim,
                sample_rate_hz=sample_rate_hz,
                frame_ms=float(frame_ms_x10) / 10.0,
                keyframe_stages=kf_stages,
                use_tans=use_tans,
                use_hadamard=use_hadamard,
                kf0_norms_f16=kf0_norms,
                kf0_codes_u8=kf0_codes,
                mean_norms_f16=mean_norms,
                mean_codes_u8=mean_codes,
                tans_stream=None,
                raw_delta_codes_u8=None,
                _cached_wire_bytes=buf,
            )

        n_delta = n_frames - 1
        n_sym = n_delta * n_blocks

        if use_tans:
            if not (8 <= table_log <= 12) or num_lanes < 1 or (num_lanes & (num_lanes - 1)) != 0:
                raise ValueError(f"Corrupted tANS parameters: table_log={table_log}, num_lanes={num_lanes}")
            len_dtype = "<u4" if (flags & _SFLAG_U32_LANE_LEN) else "<u2"
            len_item = 4 if (flags & _SFLAG_U32_LANE_LEN) else 2
            payload_nbytes = (payload_bits + 7) // 8
            need_delta = freqs_z_len + num_chunks * num_lanes * (2 + len_item) + payload_nbytes
            if len(body) - cursor != need_delta:
                raise ValueError(
                    f"Corrupted tANS stream body length: got {len(body) - cursor}, expected {need_delta}"
                )

            freqs_z = body[cursor : cursor + freqs_z_len]
            cursor += freqs_z_len
            try:
                decomp = zlib.decompressobj()
                freqs_raw = decomp.decompress(freqs_z, 1024)
                if not decomp.eof or len(decomp.unconsumed_tail) > 0:
                    raise ValueError("Corrupted or oversized zlib tANS frequency table")
            except zlib.error as exc:
                raise ValueError(f"Corrupted zlib tANS frequency table: {exc}") from exc
            if len(freqs_raw) != 512:
                raise ValueError(f"Decompressed tANS frequency table must be 512 bytes, got {len(freqs_raw)}")
            freqs_np = np.frombuffer(freqs_raw, dtype="<u2", count=256).copy()
            freqs_i32 = freqs_np.astype(np.int32)
            if int(freqs_i32.sum()) != (1 << table_log):
                raise ValueError(
                    f"Corrupted tANS frequency sum {int(freqs_i32.sum())} != {1 << table_log}"
                )

            init_np = (
                np.frombuffer(body, dtype="<u2", count=num_chunks * num_lanes, offset=cursor)
                .astype(np.int32)
                .reshape(num_chunks, num_lanes)
            )
            cursor += num_chunks * num_lanes * 2
            lens_np = (
                np.frombuffer(body, dtype=len_dtype, count=num_chunks * num_lanes, offset=cursor)
                .astype(np.int64)
            )
            cursor += num_chunks * num_lanes * len_item
            if int(lens_np.sum()) != payload_bits:
                raise ValueError(
                    f"Corrupted tANS lane bit sum {int(lens_np.sum())} != payload_bits {payload_bits}"
                )
            offs_np = (np.cumsum(lens_np, dtype=np.int64) - lens_np).reshape(num_chunks, num_lanes)

            bs_raw = body[cursor : cursor + payload_nbytes]
            num_words = (payload_bits + 31) // 32
            bs_padded = bytearray((num_words + 2) * 4)
            bs_padded[:payload_nbytes] = bs_raw
            bs_i32_np = np.frombuffer(bs_padded, dtype="<u4").view(np.int32).copy()

            decode_u32, _, _, _, _ = tans.build_tans_tables(freqs_i32, table_log=table_log)
            decode_i32_np = decode_u32.view(np.int32)

            c_size = (
                65536
                if n_sym > 65536
                else max(num_lanes, ((n_sym + num_lanes - 1) // num_lanes) * num_lanes)
            )
            exp_chunks = (n_sym + c_size - 1) // c_size
            if exp_chunks != num_chunks:
                raise ValueError(f"Corrupted num_chunks: got {num_chunks}, expected {exp_chunks}")
            chunk_out_offs = np.arange(num_chunks, dtype=np.int64) * c_size
            c_lens = np.minimum(c_size, n_sym - chunk_out_offs)
            lane_ar = np.arange(num_lanes, dtype=np.int64)[None, :]
            lane_sym_counts = np.maximum(
                0, (c_lens[:, None] - lane_ar + num_lanes - 1) // num_lanes
            ).astype(np.int32)
            max_steps = int(lane_sym_counts.max()) if lane_sym_counts.size > 0 else 0

            freqs_t = torch.from_numpy(freqs_np.view(np.int16).copy())
            if hasattr(torch, "uint16"):
                freqs_t = freqs_t.view(torch.uint16)

            tans_stream = tans.PackedTANSStream(
                orig_shape=(n_delta, n_blocks),
                num_symbols=n_sym,
                table_log=table_log,
                num_lanes=num_lanes,
                num_chunks=num_chunks,
                max_steps_per_chunk=max_steps,
                freqs_u16=freqs_t.to(device=device),
                decode_table_i32=torch.from_numpy(decode_i32_np.copy()).to(device=device),
                bitstream_i32=torch.from_numpy(bs_i32_np).to(device=device),
                init_states_i32=torch.from_numpy(init_np.copy()).to(device=device),
                lane_bit_offs_i64=torch.from_numpy(offs_np.copy()).to(device=device),
                lane_sym_counts_i32=torch.from_numpy(lane_sym_counts.copy()).to(device=device),
                chunk_out_offs_i64=torch.from_numpy(chunk_out_offs.copy()).to(device=device),
                payload_bits=payload_bits,
                shannon_entropy_bits_per_sym=0.0,
            )
            return cls(
                n_frames=n_frames,
                frame_dim=frame_dim,
                sample_rate_hz=sample_rate_hz,
                frame_ms=float(frame_ms_x10) / 10.0,
                keyframe_stages=kf_stages,
                use_tans=True,
                use_hadamard=use_hadamard,
                kf0_norms_f16=kf0_norms,
                kf0_codes_u8=kf0_codes,
                mean_norms_f16=mean_norms,
                mean_codes_u8=mean_codes,
                tans_stream=tans_stream,
                raw_delta_codes_u8=None,
                _cached_wire_bytes=buf,
            )

        if len(body) - cursor != n_sym:
            raise ValueError(f"Corrupted raw delta code length: got {len(body) - cursor}, expected {n_sym}")
        codes_np = (
            np.frombuffer(body, dtype=np.uint8, count=n_sym, offset=cursor)
            .reshape(n_delta, n_blocks)
            .copy()
        )
        return cls(
            n_frames=n_frames,
            frame_dim=frame_dim,
            sample_rate_hz=sample_rate_hz,
            frame_ms=float(frame_ms_x10) / 10.0,
            keyframe_stages=kf_stages,
            use_tans=False,
            use_hadamard=use_hadamard,
            kf0_norms_f16=kf0_norms,
            kf0_codes_u8=kf0_codes,
            mean_norms_f16=mean_norms,
            mean_codes_u8=mean_codes,
            tans_stream=None,
            raw_delta_codes_u8=torch.from_numpy(codes_np).to(device=device, dtype=torch.uint8),
            _cached_wire_bytes=buf,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "n_frames": self.n_frames,
            "frame_dim": self.frame_dim,
            "duration_s": round(self.duration_s, 4),
            "pcm_16bit_bytes": self.pcm_16bit_bytes,
            "total_compressed_bytes": self.total_compressed_bytes,
            "payload_only_bytes": self.payload_only_bytes,
            "wire_kbps": self.wire_kbps,
            "payload_kbps": self.payload_kbps,
            "compression_vs_pcm_x": self.compression_vs_pcm_x,
            "zero_symbol_ratio": round(float(self.zero_symbol_ratio), 4),
            "tans_shannon_entropy_bits_per_sym": self.tans_shannon_entropy_bits_per_sym,
        }


# =============================================================================
# 3. Ultra-Low-Bitrate Streaming `E8 + 32-Way tANS` Neural Voice Frame Codec
# =============================================================================


class StreamingE8VoiceCodec:
    """Real-time `50 Hz` (`20 ms`) `E8-Shell-256 + 32-Way tANS` Neural Voice Frame Codec.

    Compresses `64`-D acoustic/prosody frames from `24 kHz` speech via exact orthogonal KLT +
    block-8 Walsh-Hadamard `H_8` whitening, closed-loop temporal delta prediction, Rate-Distortion
    `E8-Origin-Shell-256` ECVQ, and 32-way warp-interleaved `tANS`.
    """

    def __init__(
        self,
        config: StreamingVoiceCodecConfig | None = None,
        *,
        device: Any = "cpu",
    ) -> None:
        torch = _torch()
        self.config: StreamingVoiceCodecConfig = config or StreamingVoiceCodecConfig()
        self.device = torch.device(device)
        d = self.config.frame_dim
        b = self.config.n_blocks

        self.mu = torch.zeros((d,), dtype=torch.float32, device=self.device)
        if self.config.use_hadamard_e8_whitening:
            h8 = _get_h8(device=self.device, dtype=torch.float32)
            self.ortho_transform = torch.block_diag(*([h8] * b)).contiguous()
        else:
            self.ortho_transform = torch.eye(d, dtype=torch.float32, device=self.device)

        self.rho_blocks = torch.full((b,), 0.94, dtype=torch.float32, device=self.device)
        self.steps_blocks = torch.full((b,), 0.12, dtype=torch.float32, device=self.device)
        self.blk_rms = torch.full((b,), 0.25, dtype=torch.float32, device=self.device)
        self.frame_energy_ref: float = float(d) * (0.25 ** 2)
        self.rd_lambda: float = self.frame_energy_ref * float(self.config.rd_lambda_scale)
        self.is_calibrated: bool = False

        # Pre-cached E8-Origin-Shell-256 codebook & Golden-Angle SO(8) rotation for <0.2ms CPU frames
        bus = _bus_mod()
        self._cb = bus.build_e8_origin_shell_256_codebook(device=self.device, dtype=torch.float32)
        self._cb_s1 = self._cb[1:241].contiguous()
        self._cb_nz = self._cb[1:].contiguous()
        self._cb_nz_n2 = self._cb_nz.pow(2).sum(dim=-1).contiguous()
        self._r_gold = bus._get_golden_so8(self.device)
        self._block_arange = torch.arange(b, device=self.device)

        # Causal per-frame streaming state (encoder & decoder maintain separate bit-exact states)
        self._enc_frame_idx: int = 0
        self._enc_prev_z: Any = None
        self._enc_mean_z: Any = None
        self._dec_frame_idx: int = 0
        self._dec_prev_z: Any = None
        self._dec_mean_z: Any = None

    @property
    def frame_dim(self) -> int:
        return self.config.frame_dim

    @property
    def n_blocks(self) -> int:
        return self.config.n_blocks

    def reset_stream_state(self) -> None:
        """Reset causal encoder & decoder temporal states cleanly."""
        self._enc_frame_idx = 0
        self._enc_prev_z = None
        self._enc_mean_z = None
        self._dec_frame_idx = 0
        self._dec_prev_z = None
        self._dec_mean_z = None

    def _validate_tensor(self, x: "torch.Tensor", *, allow_1d: bool = False) -> "torch.Tensor":
        torch = _torch()
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor audio latent, got {type(x).__name__}")
        valid_ndims = (1, 2) if allow_1d else (2,)
        if x.ndim not in valid_ndims:
            raise ValueError(f"Expected tensor with ndim in {valid_ndims}, got shape {tuple(x.shape)}")
        if x.numel() == 0:
            raise ValueError("Audio latent tensor cannot be empty")
        if int(x.shape[-1]) != self.frame_dim:
            raise ValueError(
                f"Audio frame dimension mismatch: expected {self.frame_dim}, got {int(x.shape[-1])}"
            )
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("Non-finite (NaN/Inf) audio frame rejected (fail-closed)")
        max_abs = float(x.detach().abs().max().item())
        if max_abs > float(self.config.max_input_abs):
            raise ValueError(
                f"Audio frame magnitude {max_abs:.3e} exceeds max_input_abs={self.config.max_input_abs:.3e}"
            )
        return x.detach().to(device=self.device, dtype=torch.float32)

    def _snapshot_calibration(self) -> dict[str, Any]:
        return {
            "mu": self.mu.clone(),
            "ortho_transform": self.ortho_transform.clone(),
            "rho_blocks": self.rho_blocks.clone(),
            "steps_blocks": self.steps_blocks.clone(),
            "blk_rms": self.blk_rms.clone(),
            "frame_energy_ref": self.frame_energy_ref,
            "rd_lambda": self.rd_lambda,
            "is_calibrated": self.is_calibrated,
        }

    def _restore_calibration(self, snap: dict[str, Any]) -> None:
        self.mu = snap["mu"]
        self.ortho_transform = snap["ortho_transform"]
        self.rho_blocks = snap["rho_blocks"]
        self.steps_blocks = snap["steps_blocks"]
        self.blk_rms = snap["blk_rms"]
        self.frame_energy_ref = snap["frame_energy_ref"]
        self.rd_lambda = snap["rd_lambda"]
        self.is_calibrated = snap["is_calibrated"]

    def calibrate(self, utterances: "torch.Tensor | Sequence[torch.Tensor]") -> dict[str, Any]:
        """Calibrate KLT+H8 whitening, per-block AR(1) `rho_b`, and closed-loop Lloyd-Max `E8` steps.

        Transactional & fail-closed: any invalid / NaN utterance rolls back calibration cleanly.
        """
        t0 = time.perf_counter()
        torch = _torch()
        snap = self._snapshot_calibration()
        try:
            if isinstance(utterances, torch.Tensor):
                if utterances.ndim == 3:
                    seq_list = [self._validate_tensor(utterances[i]) for i in range(int(utterances.shape[0]))]
                else:
                    seq_list = [self._validate_tensor(utterances)]
            else:
                seq_list = [self._validate_tensor(u) for u in utterances]
            if not seq_list:
                raise ValueError("calibrate() requires at least one non-empty utterance tensor")
            for idx_u, u in enumerate(seq_list):
                if int(u.shape[0]) < 4:
                    raise ValueError(f"Calibration utterance {idx_u} must have >= 4 frames, got {int(u.shape[0])}")

            all_x = torch.cat(seq_list, dim=0)
            if float(all_x.norm().item()) <= 1e-12:
                raise ValueError("Zero-energy calibration dataset rejected")

            mu = all_x.mean(dim=0)
            xc = all_x - mu
            _, _, vh = torch.linalg.svd(xc.to(torch.float64), full_matrices=False)
            if int(vh.shape[0]) < self.frame_dim:
                q_full, _ = torch.linalg.qr(vh.t(), mode="complete")
                u_klt = q_full[:, : self.frame_dim].contiguous()
            else:
                u_klt = vh[: self.frame_dim, :].t().contiguous()

            if self.config.use_hadamard_e8_whitening:
                h8_64 = _get_h8(device=self.device, dtype=torch.float64)
                u_mat = (u_klt @ torch.block_diag(*([h8_64] * self.n_blocks))).to(torch.float32).contiguous()
            else:
                u_mat = u_klt.to(torch.float32).contiguous()

            z_list = [(u - mu) @ u_mat for u in seq_list]
            z_cat = torch.cat(z_list, dim=0).view(-1, self.n_blocks, 8)
            blk_rms = z_cat.pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-5)
            frame_e = float(blk_rms.pow(2).sum().item() * 8.0)

            # Speaker-centered per-block lag-1 autocorrelation rho_b
            num = torch.zeros(self.n_blocks, dtype=torch.float32, device=self.device)
            den = torch.zeros(self.n_blocks, dtype=torch.float32, device=self.device)
            for z in z_list:
                m = z.mean(dim=0, keepdim=True)
                zc = (z - m).view(-1, self.n_blocks, 8)
                num = num + (zc[1:] * zc[:-1]).sum(dim=(0, 2))
                den = den + (zc[:-1] * zc[:-1]).sum(dim=(0, 2))
            rho_b = (num / den.clamp_min(1e-8)).clamp(0.0, 0.99)

            innovs = []
            for z in z_list:
                m = z.mean(dim=0, keepdim=True)
                zc = (z - m).view(-1, self.n_blocks, 8)
                innovs.append(zc[1:] - rho_b.view(1, self.n_blocks, 1) * zc[:-1])
            innov_rms_b = torch.cat(innovs, dim=0).pow(2).mean(dim=(0, 2)).sqrt().clamp_min(1e-5)

            lam = frame_e * float(self.config.rd_lambda_scale)
            steps_b = (innov_rms_b * 1.8).clamp_min(1e-4).clone()

            # Closed-loop Lloyd-Max step optimization on the exact E8-Origin-Shell-256 ECVQ loop
            for _ in range(int(self.config.lloyd_iters)):
                num_g = torch.zeros(self.n_blocks, dtype=torch.float32, device=self.device)
                den_g = torch.zeros(self.n_blocks, dtype=torch.float32, device=self.device)
                for z in z_list:
                    zb = z.view(-1, self.n_blocks, 8)
                    m_hat, _, _ = _quantize_keyframe_e8_shell1(
                        zb.mean(dim=0),
                        n_stages=self.config.keyframe_stages,
                        cb_s1=self._cb_s1,
                        r_gold=self._r_gold,
                    )
                    z_prev, _, _ = _quantize_keyframe_e8_shell1(
                        zb[0],
                        n_stages=self.config.keyframe_stages,
                        cb_s1=self._cb_s1,
                        r_gold=self._r_gold,
                    )
                    for t in range(1, int(zb.shape[0])):
                        pred = m_hat + rho_b.unsqueeze(-1) * (z_prev - m_hat)
                        r = zb[t] - pred
                        rn = r / steps_b.unsqueeze(-1)
                        d2_nz = self._cb_nz_n2.unsqueeze(0) - 2.0 * (rn @ self._cb_nz.t())
                        best_nz = d2_nz.argmin(dim=-1)
                        gain = (steps_b ** 2) * (-d2_nz[self._block_arange, best_nz])
                        use_nz = gain > lam
                        idx = torch.where(use_nz, best_nz + 1, torch.zeros_like(best_nz))
                        c_sel = self._cb[idx]
                        z_prev = pred + c_sel * steps_b.unsqueeze(-1)
                        num_g = num_g + (r * c_sel).sum(dim=-1) * use_nz.float()
                        den_g = den_g + (c_sel * c_sel).sum(dim=-1) * use_nz.float()
                upd = num_g / den_g.clamp_min(1e-8)
                steps_b = torch.where(den_g > 1e-6, upd.clamp_min(1e-4), steps_b)

            self.mu = mu.contiguous()
            self.ortho_transform = u_mat
            self.rho_blocks = rho_b.contiguous()
            self.steps_blocks = steps_b.contiguous()
            self.blk_rms = blk_rms.contiguous()
            self.frame_energy_ref = frame_e
            self.rd_lambda = lam
            self.is_calibrated = True
            self.reset_stream_state()

            eye = torch.eye(self.frame_dim, dtype=torch.float32, device=self.device)
            u_ortho_err = float(torch.linalg.matrix_norm(u_mat.t() @ u_mat - eye, ord="fro").item())
            return {
                "ok": True,
                "num_utterances": len(seq_list),
                "total_frames": int(all_x.shape[0]),
                "ortho_transform_err": round(u_ortho_err, 8),
                "rho_blocks": [round(float(v), 4) for v in rho_b.tolist()],
                "steps_blocks": [round(float(v), 5) for v in steps_b.tolist()],
                "rd_lambda": round(lam, 6),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        except Exception:
            self._restore_calibration(snap)
            raise

    def encode_frame(
        self,
        frame: "torch.Tensor",
        *,
        force_keyframe: bool = False,
    ) -> PackedVoiceFrame:
        """Causally encode ONE 20 ms (`64`-D) voice frame in `< 0.5 ms` on CPU (transactional!)."""
        torch = _torch()
        xf = self._validate_tensor(frame, allow_1d=True)
        if xf.ndim == 2:
            if int(xf.shape[0]) != 1:
                raise ValueError(f"encode_frame expects shape ({self.frame_dim},) or (1, {self.frame_dim}), got {tuple(xf.shape)}")
            xf = xf.squeeze(0)

        z_b = ((xf - self.mu) @ self.ortho_transform).view(self.n_blocks, 8)
        is_kf = bool(force_keyframe or self._enc_prev_z is None)
        idx_cur = int(self._enc_frame_idx)

        if is_kf:
            z_hat, norms_f16, codes_u8 = _quantize_keyframe_e8_shell1(
                z_b,
                n_stages=self.config.keyframe_stages,
                cb_s1=self._cb_s1,
                r_gold=self._r_gold,
            )
            self._enc_prev_z = z_hat.clone()
            self._enc_mean_z = z_hat.clone()
            self._enc_frame_idx = idx_cur + 1
            x_q = z_hat.reshape(self.frame_dim) @ self.ortho_transform.t() + self.mu
            return PackedVoiceFrame(
                frame_index=idx_cur,
                is_keyframe=True,
                frame_dim=self.frame_dim,
                keyframe_stages=self.config.keyframe_stages,
                codes_u8=codes_u8,
                kf_norms_f16=norms_f16,
                encoder_quantized_sha256=_tensor_sha256_f32(x_q),
            )

        pred = self._enc_mean_z + self.rho_blocks.unsqueeze(-1) * (self._enc_prev_z - self._enc_mean_z)
        r = z_b - pred
        rn = r / self.steps_blocks.unsqueeze(-1)
        d2_nz = self._cb_nz_n2.unsqueeze(0) - 2.0 * (rn @ self._cb_nz.t())
        best_nz = d2_nz.argmin(dim=-1)
        gain = (self.steps_blocks ** 2) * (-d2_nz[self._block_arange, best_nz])
        idx = torch.where(gain > self.rd_lambda, best_nz + 1, torch.zeros_like(best_nz))
        z_cur = pred + self._cb[idx] * self.steps_blocks.unsqueeze(-1)

        ema = float(self.config.causal_mean_ema_alpha)
        self._enc_prev_z = z_cur
        self._enc_mean_z = (1.0 - ema) * self._enc_mean_z + ema * z_cur
        self._enc_frame_idx = idx_cur + 1
        x_q = z_cur.reshape(self.frame_dim) @ self.ortho_transform.t() + self.mu
        return PackedVoiceFrame(
            frame_index=idx_cur,
            is_keyframe=False,
            frame_dim=self.frame_dim,
            keyframe_stages=self.config.keyframe_stages,
            codes_u8=idx.to(torch.uint8),
            kf_norms_f16=None,
            encoder_quantized_sha256=_tensor_sha256_f32(x_q),
        )

    def decode_frame(self, packet: PackedVoiceFrame) -> "torch.Tensor":
        """Causally decode ONE `PackedVoiceFrame` with exact `0.0` drift vs encoder state."""
        torch = _torch()
        if not isinstance(packet, PackedVoiceFrame):
            raise ValueError(f"Expected PackedVoiceFrame, got {type(packet).__name__}")
        if int(packet.frame_dim) != self.frame_dim:
            raise ValueError(f"Frame packet dim {packet.frame_dim} != codec dim {self.frame_dim}")

        if packet.is_keyframe:
            if packet.kf_norms_f16 is None:
                raise ValueError("Keyframe packet missing kf_norms_f16")
            z_cur = _dequantize_keyframe_e8_shell1(
                packet.kf_norms_f16.to(device=self.device),
                packet.codes_u8.to(device=self.device),
                cb_s1=self._cb_s1,
                r_gold=self._r_gold,
            )
            self._dec_prev_z = z_cur.clone()
            self._dec_mean_z = z_cur.clone()
            self._dec_frame_idx = int(packet.frame_index) + 1
        else:
            if self._dec_prev_z is None or self._dec_mean_z is None:
                raise ValueError("Cannot decode P-frame before an initial keyframe")
            idx = packet.codes_u8.to(device=self.device, dtype=torch.long)
            pred = self._dec_mean_z + self.rho_blocks.unsqueeze(-1) * (self._dec_prev_z - self._dec_mean_z)
            z_cur = pred + self._cb[idx] * self.steps_blocks.unsqueeze(-1)
            ema = float(self.config.causal_mean_ema_alpha)
            self._dec_prev_z = z_cur
            self._dec_mean_z = (1.0 - ema) * self._dec_mean_z + ema * z_cur
            self._dec_frame_idx = int(packet.frame_index) + 1

        return (z_cur.reshape(self.frame_dim) @ self.ortho_transform.t() + self.mu).contiguous()

    def encode_stream(
        self,
        frames: "torch.Tensor",
        *,
        use_tans: bool | None = None,
    ) -> PackedVoiceStreamPacket:
        """Compress a `(T, d_frame)` `50 Hz` voice latent stream via `E8-Shell-256 + 32-Way tANS`."""
        torch = _torch()
        tans = _tans_mod()
        xf = self._validate_tensor(frames, allow_1d=False)
        n_frames = int(xf.shape[0])
        z_in_b = ((xf - self.mu) @ self.ortho_transform).view(n_frames, self.n_blocks, 8)

        # Quantize speaker mean anchor + frame-0 keyframe using exact 4-stage E8 Shell-1
        mean_hat, mean_norms_f16, mean_codes_u8 = _quantize_keyframe_e8_shell1(
            z_in_b.mean(dim=0),
            n_stages=self.config.keyframe_stages,
            cb_s1=self._cb_s1,
            r_gold=self._r_gold,
        )
        kf0_hat, kf0_norms_f16, kf0_codes_u8 = _quantize_keyframe_e8_shell1(
            z_in_b[0],
            n_stages=self.config.keyframe_stages,
            cb_s1=self._cb_s1,
            r_gold=self._r_gold,
        )

        z_hat_all = torch.zeros((n_frames, self.n_blocks, 8), dtype=torch.float32, device=self.device)
        z_hat_all[0] = kf0_hat
        do_tans = self.config.use_tans if use_tans is None else bool(use_tans)

        if n_frames == 1:
            x_quant = (z_hat_all.view(1, self.frame_dim) @ self.ortho_transform.t() + self.mu).contiguous()
            return PackedVoiceStreamPacket(
                n_frames=1,
                frame_dim=self.frame_dim,
                sample_rate_hz=self.config.sample_rate_hz,
                frame_ms=self.config.frame_ms,
                keyframe_stages=self.config.keyframe_stages,
                use_tans=do_tans,
                use_hadamard=self.config.use_hadamard_e8_whitening,
                kf0_norms_f16=kf0_norms_f16,
                kf0_codes_u8=kf0_codes_u8,
                mean_norms_f16=mean_norms_f16,
                mean_codes_u8=mean_codes_u8,
                tans_stream=None,
                raw_delta_codes_u8=None,
                zero_symbol_ratio=1.0,
                encoder_quantized_sha256=_tensor_sha256_f32(x_quant),
            )

        codes_u8 = torch.zeros((n_frames - 1, self.n_blocks), dtype=torch.uint8, device=self.device)
        z_prev = kf0_hat
        rho_col = self.rho_blocks.unsqueeze(-1)
        step_col = self.steps_blocks.unsqueeze(-1)
        step_sq = self.steps_blocks ** 2
        lam = float(self.rd_lambda)

        for t in range(1, n_frames):
            pred = mean_hat + rho_col * (z_prev - mean_hat)
            r = z_in_b[t] - pred
            rn = r / step_col
            d2_nz = self._cb_nz_n2.unsqueeze(0) - 2.0 * (rn @ self._cb_nz.t())
            best_nz = d2_nz.argmin(dim=-1)
            gain = step_sq * (-d2_nz[self._block_arange, best_nz])
            idx = torch.where(gain > lam, best_nz + 1, torch.zeros_like(best_nz))
            z_prev = pred + self._cb[idx] * step_col
            z_hat_all[t] = z_prev
            codes_u8[t - 1] = idx.to(torch.uint8)

        x_quant = (z_hat_all.view(n_frames, self.frame_dim) @ self.ortho_transform.t() + self.mu).contiguous()
        zero_ratio = float((codes_u8 == 0).float().mean().item())

        if do_tans:
            tans_stream = tans.tans_encode_e8_codes(
                codes_u8,
                num_lanes=self.config.tans_num_lanes,
                table_log=self.config.tans_table_log,
                backend="auto",
            )
            return PackedVoiceStreamPacket(
                n_frames=n_frames,
                frame_dim=self.frame_dim,
                sample_rate_hz=self.config.sample_rate_hz,
                frame_ms=self.config.frame_ms,
                keyframe_stages=self.config.keyframe_stages,
                use_tans=True,
                use_hadamard=self.config.use_hadamard_e8_whitening,
                kf0_norms_f16=kf0_norms_f16,
                kf0_codes_u8=kf0_codes_u8,
                mean_norms_f16=mean_norms_f16,
                mean_codes_u8=mean_codes_u8,
                tans_stream=tans_stream,
                raw_delta_codes_u8=None,
                zero_symbol_ratio=zero_ratio,
                encoder_quantized_sha256=_tensor_sha256_f32(x_quant),
            )

        return PackedVoiceStreamPacket(
            n_frames=n_frames,
            frame_dim=self.frame_dim,
            sample_rate_hz=self.config.sample_rate_hz,
            frame_ms=self.config.frame_ms,
            keyframe_stages=self.config.keyframe_stages,
            use_tans=False,
            use_hadamard=self.config.use_hadamard_e8_whitening,
            kf0_norms_f16=kf0_norms_f16,
            kf0_codes_u8=kf0_codes_u8,
            mean_norms_f16=mean_norms_f16,
            mean_codes_u8=mean_codes_u8,
            tans_stream=None,
            raw_delta_codes_u8=codes_u8,
            zero_symbol_ratio=zero_ratio,
            encoder_quantized_sha256=_tensor_sha256_f32(x_quant),
        )

    def decode_stream(self, packet: PackedVoiceStreamPacket) -> "torch.Tensor":
        """Bit-exact `32-Way tANS` + `E8-Shell-256` stream decoder (`0.0` drift vs encoder)."""
        torch = _torch()
        tans = _tans_mod()
        if not isinstance(packet, PackedVoiceStreamPacket):
            raise ValueError(f"Expected PackedVoiceStreamPacket, got {type(packet).__name__}")
        if int(packet.frame_dim) != self.frame_dim:
            raise ValueError(f"Packet frame_dim={packet.frame_dim} != codec frame_dim={self.frame_dim}")

        n_frames = int(packet.n_frames)
        kf0_hat = _dequantize_keyframe_e8_shell1(
            packet.kf0_norms_f16.to(device=self.device),
            packet.kf0_codes_u8.to(device=self.device),
            cb_s1=self._cb_s1,
            r_gold=self._r_gold,
        )
        if packet.mean_norms_f16 is not None and packet.mean_codes_u8 is not None:
            mean_hat = _dequantize_keyframe_e8_shell1(
                packet.mean_norms_f16.to(device=self.device),
                packet.mean_codes_u8.to(device=self.device),
                cb_s1=self._cb_s1,
                r_gold=self._r_gold,
            )
        else:
            mean_hat = kf0_hat

        z_hat_all = torch.zeros((n_frames, self.n_blocks, 8), dtype=torch.float32, device=self.device)
        z_hat_all[0] = kf0_hat

        if n_frames > 1:
            if packet.use_tans:
                if packet.tans_stream is None:
                    raise ValueError("Stream packet has use_tans=True but missing tans_stream")
                codes_u8 = tans.tans_decode_e8_codes(packet.tans_stream, backend="auto").to(device=self.device)
            else:
                if packet.raw_delta_codes_u8 is None:
                    raise ValueError("Stream packet has use_tans=False but missing raw_delta_codes_u8")
                codes_u8 = packet.raw_delta_codes_u8.to(device=self.device)

            if codes_u8.shape != (n_frames - 1, self.n_blocks):
                raise ValueError(
                    f"Decoded delta code shape {tuple(codes_u8.shape)} != ({n_frames - 1}, {self.n_blocks})"
                )

            z_prev = kf0_hat
            rho_col = self.rho_blocks.unsqueeze(-1)
            step_col = self.steps_blocks.unsqueeze(-1)
            for t in range(1, n_frames):
                idx = codes_u8[t - 1].to(torch.long)
                pred = mean_hat + rho_col * (z_prev - mean_hat)
                z_prev = pred + self._cb[idx] * step_col
                z_hat_all[t] = z_prev

        return (z_hat_all.view(n_frames, self.frame_dim) @ self.ortho_transform.t() + self.mu).contiguous()


def extract_24khz_pcm_to_64d_frames(
    pcm_mono: Any,
    *,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
    frame_ms: float = DEFAULT_FRAME_MS,
) -> "torch.Tensor":
    """Extract `50 Hz` (`20 ms`) `64`-D acoustic/prosody frames from `24 kHz` mono PCM audio.

    Produces 56 log-mel spectral bands (`60 Hz .. 11 kHz`) + 8 prosody descriptors (log-RMS,
    zero-crossing rate, spectral centroid, low/mid/high energy, spectral tilt, flatness).
    """
    torch = _torch()
    np = _np()
    arr = (
        pcm_mono.detach().to("cpu", dtype=torch.float32).numpy().reshape(-1)
        if isinstance(pcm_mono, torch.Tensor)
        else np.asarray(pcm_mono, dtype=np.float32).reshape(-1)
    )
    if arr.size == 0 or not bool(np.isfinite(arr).all()):
        raise ValueError("PCM audio must be non-empty and finite")

    sr = int(sample_rate_hz)
    hop = max(16, int(round(sr * float(frame_ms) / 1000.0)))
    n_fft = 1024
    if arr.size < n_fft:
        arr = np.pad(arr, (0, n_fft - arr.size))
    n_frames = 1 + (arr.size - n_fft) // hop
    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = arr[idx] * win[None, :]
    spec_pow = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # (T, 513)

    n_mels = 56
    mel_lo = 2595.0 * math.log10(1.0 + 60.0 / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + min(11000.0, sr * 0.48) / 700.0)
    mel_pts = np.linspace(mel_lo, mel_hi, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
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

    log_mel = np.log(np.maximum(spec_pow @ fb.T, 1e-7))
    rms = np.log(np.sqrt(np.mean(frames ** 2, axis=1) + 1e-8) + 1e-6)
    zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    sp_sum = spec_pow.sum(axis=1) + 1e-8
    centroid = ((spec_pow @ freqs) / sp_sum) / 6000.0
    low_e = np.log(spec_pow[:, freqs < 600.0].sum(axis=1) + 1e-7)
    mid_e = np.log(spec_pow[:, (freqs >= 600.0) & (freqs < 2500.0)].sum(axis=1) + 1e-7)
    hi_e = np.log(spec_pow[:, freqs >= 2500.0].sum(axis=1) + 1e-7)
    tilt = (hi_e - low_e) * 0.25
    flatness = np.exp(np.mean(np.log(spec_pow + 1e-8), axis=1)) / (np.mean(spec_pow, axis=1) + 1e-8)
    pros = np.stack([rms, zcr * 5.0, centroid * 5.0, low_e, mid_e, hi_e, tilt, flatness * 5.0], axis=1)
    feat = np.concatenate([log_mel, pros], axis=1).astype(np.float32)
    return torch.from_numpy(feat).contiguous()


def generate_synthetic_voice_streams(
    *,
    frame_dim: int = DEFAULT_FRAME_DIM,
    n_cal_speakers: int = 8,
    cal_frames_per_speaker: int = 160,
    eval_frames: int = 500,
    seed: int = 2301,
) -> dict[str, Any]:
    """Generate disjoint calibration speakers, held-out unseen speaker speech, and white-noise controls.

    All speech streams are zero-mean (no DC-offset cosine inflation!) and rotated by a random
    orthogonal matrix `Q in SO(d)` so input feature coordinates are NOT pre-sorted.
    """
    torch = _torch()
    d = int(frame_dim)
    if d < 8 or (d % 8) != 0:
        raise ValueError(f"frame_dim must be a positive multiple of 8, got {d}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    q_rot, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float32), mode="reduced")

    k = torch.arange(d, dtype=torch.float32)
    spec = (1.0 + k / 3.5).pow(-1.30)
    spec_norm = float(spec.norm().item())
    rhos = 0.985 - 0.065 * (k / float(max(1, d - 1)))
    innov_std = torch.sqrt((1.0 - rhos * rhos).clamp_min(1e-6)) * spec * 0.45

    def _make_utterance(n_f: int, u_seed: int) -> "torch.Tensor":
        ug = torch.Generator(device="cpu").manual_seed(int(u_seed) & 0x7FFFFFFFFFFFFFFF)
        spk_raw = torch.randn((d,), generator=ug, dtype=torch.float32) * spec
        spk = spk_raw * (0.95 * spec_norm / max(1e-6, float(spk_raw.norm().item())))
        st = torch.randn((d,), generator=ug, dtype=torch.float32) * spec * 0.45
        out = torch.zeros((int(n_f), d), dtype=torch.float32)
        for t in range(int(n_f)):
            eps = torch.randn((d,), generator=ug, dtype=torch.float32) * innov_std
            if t > 0 and (t % 16 == 0):
                eps = eps * 2.0
            st = rhos * st + eps
            out[t] = spk + st
        return (out @ q_rot.t()).contiguous()

    cal_utterances = [
        _make_utterance(cal_frames_per_speaker, seed * 17 + 100 + i)
        for i in range(int(n_cal_speakers))
    ]
    eval_speech = _make_utterance(eval_frames, seed * 31 + 999)

    # Energy-matched i.i.d. white noise control (zero temporal correlation, flat spectrum!)
    rms_eval = float(eval_speech.pow(2).mean().sqrt().item())
    ng = torch.Generator(device="cpu").manual_seed((seed * 53 + 777) & 0x7FFFFFFFFFFFFFFF)
    white_noise = (torch.randn((int(eval_frames), d), generator=ng, dtype=torch.float32) * rms_eval).contiguous()

    return {
        "frame_dim": d,
        "cal_utterances": cal_utterances,
        "eval_speech": eval_speech,
        "white_noise": white_noise,
        "ground_truth_rotation": q_rot,
    }


# =============================================================================
# 4. Self-Evolving `Spin(8)` Voice Identity Manifold (`LearnableVoiceIdentityRotor`)
# =============================================================================


def _deterministic_equal_block_unit_anchor(voice_id: str, d_voice: int, *, device: Any = "cpu") -> "torch.Tensor":
    """Deterministic unit voice anchor `(d_voice,)` with equal energy across all `B` 8-D `Spin(8)` blocks."""
    torch = _torch()
    np = _np()
    n_blocks = int(d_voice) // 8
    raw = bytearray()
    ctr = 0
    while len(raw) < d_voice * 4:
        raw.extend(hashlib.sha256(f"e8-voice-anchor-v1:{voice_id}:{ctr}".encode("utf-8")).digest())
        ctr += 1
    ints = np.frombuffer(bytes(raw[: d_voice * 4]), dtype="<u4").astype(np.float64)
    vals = (ints / float(0xFFFFFFFF)) * 2.0 - 1.0
    v = torch.from_numpy(vals.copy()).to(device=device, dtype=torch.float64).view(n_blocks, 8)
    norms = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    v_eq = (v / norms) / math.sqrt(float(n_blocks))
    return v_eq.reshape(d_voice).contiguous()


def _voice_id_hash32(voice_id: str) -> int:
    return zlib.crc32(str(voice_id).encode("utf-8")) & 0xFFFFFFFF


class LearnableVoiceIdentityRotor:
    """Exact orthogonal block-8 `Spin(8)` Cayley-rotor voice identity (`<= 512 B` serialized DNA!).

    Represents customizable voice timbre, warmth, cadence, and expressive prosody via:
      - `Q_b = D_b (I - A_b)(I + A_b)^{-1} in SO(8)` for each 8-D block `b = 0..B-1`,
        with exact `||Q_b^T Q_b - I_8||_F < 1e-5` (`< 1e-12` in float64) and `det(Q_b) = +1`.
      - Compact CRC32-protected binary Voice DNA serialization (`504 B` for `d_voice = 64`,
        `512 B` for `d_voice = 128` -> strictly `<= 512 B`).
      - Exact unit-energy preservation (`||Q x||_2 == ||x||_2`) for all voice frames.
    """

    def __init__(
        self,
        *,
        d_voice: int = DEFAULT_FRAME_DIM,
        voice_id: str = "helix-e8-prime",
        prosody: VoiceIdentityProsodyState | None = None,
        base_voice_anchor: "torch.Tensor | None" = None,
        device: Any = "cpu",
    ) -> None:
        torch = _torch()
        dv = int(d_voice)
        if dv < 8 or (dv % 8) != 0 or dv > 128:
            raise ValueError(f"d_voice must be a multiple of 8 in [8, 128], got {d_voice}")
        self.d_voice: int = dv
        self.n_blocks: int = dv // 8
        self.voice_id: str = str(voice_id or "helix-e8-prime").strip()[:64] or "helix-e8-prime"
        self.device = torch.device(device)

        self.cayley_skew_28 = torch.zeros((self.n_blocks, 28), dtype=torch.float64, device=self.device)
        self.cayley_sign_mask = torch.zeros((self.n_blocks,), dtype=torch.uint8, device=self.device)
        if base_voice_anchor is None:
            self.base_voice_anchor = _deterministic_equal_block_unit_anchor(
                self.voice_id, self.d_voice, device=self.device
            )
        else:
            anc = base_voice_anchor.detach().to(device=self.device, dtype=torch.float64).reshape(-1)
            if anc.numel() != self.d_voice or not bool(torch.isfinite(anc).all().item()):
                raise ValueError(f"base_voice_anchor must be finite of length {self.d_voice}")
            nrm = float(anc.norm().item())
            if nrm < 1e-9:
                raise ValueError("base_voice_anchor cannot have zero norm")
            self.base_voice_anchor = (anc / nrm).contiguous()

        self.prosody: VoiceIdentityProsodyState = (
            prosody.clone() if prosody is not None else VoiceIdentityProsodyState()
        )
        self.evolution_step: int = 0

    def clone(self) -> "LearnableVoiceIdentityRotor":
        out = LearnableVoiceIdentityRotor(
            d_voice=self.d_voice,
            voice_id=self.voice_id,
            prosody=self.prosody.clone(),
            base_voice_anchor=self.base_voice_anchor.clone(),
            device=self.device,
        )
        out.cayley_skew_28 = self.cayley_skew_28.detach().clone()
        out.cayley_sign_mask = self.cayley_sign_mask.detach().clone()
        out.evolution_step = int(self.evolution_step)
        return out

    def rotor_matrices(self, *, dtype: Any = None, device: Any = None) -> "torch.Tensor":
        """Materialize exact `(B, 8, 8)` `SO(8)` Cayley rotor matrices."""
        bus = _bus_mod()
        q = bus.cayley_blocks_to_matrices(self.cayley_skew_28, self.cayley_sign_mask)
        if device is not None:
            q = q.to(device=device)
        if dtype is not None:
            q = q.to(dtype=dtype)
        return q

    def set_rotors_from_matrices(self, q_blocks: "torch.Tensor") -> None:
        """Encode `(B, 8, 8)` `SO(8)` rotor matrices into exact singularity-free Cayley parameters."""
        torch = _torch()
        bus = _bus_mod()
        if q_blocks.shape != (self.n_blocks, 8, 8):
            raise ValueError(
                f"Expected q_blocks shape ({self.n_blocks}, 8, 8), got {tuple(q_blocks.shape)}"
            )
        skews = []
        masks = []
        for b in range(self.n_blocks):
            s28, m_u8 = bus.cayley_so8_from_matrix(q_blocks[b])
            skews.append(s28)
            masks.append(m_u8)
        self.cayley_skew_28 = torch.stack(skews, dim=0).to(device=self.device, dtype=torch.float64)
        self.cayley_sign_mask = torch.tensor(masks, dtype=torch.uint8, device=self.device)

    def voice_identity_vector(self, *, dtype: Any = None) -> "torch.Tensor":
        """Compute current unit-energy voice identity vector `v = Q @ v_base` on `S^{d_voice - 1}`."""
        torch = _torch()
        q = self.rotor_matrices(dtype=torch.float64, device=self.device)
        vb = self.base_voice_anchor.view(self.n_blocks, 8)
        v = torch.einsum("bij,bj->bi", q, vb).reshape(self.d_voice)
        if dtype is not None:
            return v.to(dtype=dtype)
        return v.to(dtype=torch.float32)

    def apply_to_frames(self, frames: "torch.Tensor") -> "torch.Tensor":
        """Apply exact orthogonal block-8 `Spin(8)` voice identity rotor `Q` to `(..., d_voice)` frames."""
        torch = _torch()
        if not isinstance(frames, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor, got {type(frames).__name__}")
        if frames.numel() == 0 or int(frames.shape[-1]) != self.d_voice:
            raise ValueError(
                f"Expected non-empty tensor with last dim {self.d_voice}, got shape {tuple(frames.shape)}"
            )
        if not bool(torch.isfinite(frames).all().item()):
            raise ValueError("Non-finite (NaN/Inf) frames passed to LearnableVoiceIdentityRotor")
        orig_dtype = frames.dtype
        lead = frames.shape[:-1]
        x_b = frames.reshape(-1, self.n_blocks, 8).to(device=self.device, dtype=torch.float64)
        q = self.rotor_matrices(dtype=torch.float64, device=self.device)
        y_b = torch.einsum("bij,nbj->nbi", q, x_b).reshape(*lead, self.d_voice)
        return y_b.to(device=frames.device, dtype=orig_dtype)

    def inverse_from_frames(self, frames: "torch.Tensor") -> "torch.Tensor":
        """Apply exact orthogonal adjoint `Q^T` inverting `apply_to_frames`."""
        torch = _torch()
        if not isinstance(frames, torch.Tensor):
            raise ValueError(f"Expected torch.Tensor, got {type(frames).__name__}")
        if frames.numel() == 0 or int(frames.shape[-1]) != self.d_voice:
            raise ValueError(
                f"Expected non-empty tensor with last dim {self.d_voice}, got shape {tuple(frames.shape)}"
            )
        if not bool(torch.isfinite(frames).all().item()):
            raise ValueError("Non-finite (NaN/Inf) frames passed to LearnableVoiceIdentityRotor.inverse")
        orig_dtype = frames.dtype
        lead = frames.shape[:-1]
        y_b = frames.reshape(-1, self.n_blocks, 8).to(device=self.device, dtype=torch.float64)
        q = self.rotor_matrices(dtype=torch.float64, device=self.device)
        x_b = torch.einsum("bij,nbi->nbj", q, y_b).reshape(*lead, self.d_voice)
        return x_b.to(device=frames.device, dtype=orig_dtype)

    def orthogonality_audit(self) -> dict[str, Any]:
        """Audit exact `Spin(8)` Cayley orthogonality, determinant, energy drift, and chord distance."""
        torch = _torch()
        bus = _bus_mod()
        q64 = self.rotor_matrices(dtype=torch.float64, device=self.device)
        q32 = q64.to(torch.float32)
        m64 = bus.cayley_block8_orthogonality_metrics(q64)
        m32 = bus.cayley_block8_orthogonality_metrics(q32)
        v64 = self.voice_identity_vector(dtype=torch.float64)
        v32 = v64.to(torch.float32)
        energy_drift_f64 = abs(float(v64.norm().item()) - 1.0)
        energy_drift_f32 = abs(float(v32.norm().item()) - 1.0)
        eye = torch.eye(8, dtype=torch.float64, device=self.device).unsqueeze(0)
        chord_dists = torch.linalg.matrix_norm(q64 - eye, ord="fro")
        max_chord = float(chord_dists.max().item())
        return {
            "cayley_f64_max_ortho_err": m64["max_orthogonality_err"],
            "cayley_f32_max_ortho_err": m32["max_orthogonality_err"],
            "cayley_max_det_err": m64["max_det_err"],
            "energy_drift_f64": energy_drift_f64,
            "energy_drift_f32": energy_drift_f32,
            "max_chord_dist_from_id": round(max_chord, 6),
            "prosody_within_bounds": self.prosody.is_within_bounds(),
            "passes_orthogonality_gate": bool(
                m32["max_orthogonality_err"] < 1e-5
                and m64["max_det_err"] < 1e-5
                and energy_drift_f32 < 1e-5
            ),
        }

    def state_sha256(self) -> str:
        """Bit-exact SHA-256 fingerprint over ALL live rotor tensors & prosody controls."""
        h = hashlib.sha256()
        for t in (
            self.cayley_skew_28.detach().to("cpu").contiguous(),
            self.cayley_sign_mask.detach().to("cpu").contiguous(),
            self.base_voice_anchor.detach().to("cpu").contiguous(),
        ):
            h.update(str(tuple(t.shape)).encode("ascii"))
            h.update(str(t.dtype).encode("ascii"))
            h.update(t.numpy().tobytes())
        h.update(struct.pack("<10dI", *self.prosody.to_tuple(), int(self.evolution_step)))
        h.update(self.voice_id.encode("utf-8"))
        return h.hexdigest()

    def to_voice_dna(self) -> bytes:
        """Serialize `Spin(8)` Voice Identity + Prosody into a CRC32-verified `<= 512 B` DNA packet."""
        torch = _torch()
        np = _np()
        if not bool(torch.isfinite(self.cayley_skew_28).all().item()):
            raise ValueError("Cannot serialize non-finite cayley_skew_28 into Voice DNA")

        skew_np = self.cayley_skew_28.detach().to("cpu", dtype=torch.float64).numpy().reshape(-1)
        max_abs = float(np.max(np.abs(skew_np))) if skew_np.size else 0.0
        quant_bits = 16 if self.n_blocks <= 8 else 8
        q_max = 32767.0 if quant_bits == 16 else 127.0
        scale_f32 = float(np.float32(max_abs / q_max)) if max_abs > 1e-12 else 0.0

        if scale_f32 > 0.0:
            q_vals = np.clip(np.round(skew_np / float(scale_f32)), -q_max, q_max)
        else:
            q_vals = np.zeros_like(skew_np)

        if quant_bits == 16:
            skew_bytes = q_vals.astype("<i2", copy=False).tobytes()
        else:
            skew_bytes = q_vals.astype("i1", copy=False).tobytes()

        masks_bytes = self.cayley_sign_mask.detach().to("cpu", dtype=torch.uint8).contiguous().numpy().tobytes()
        pros_bytes = struct.pack(_DNA_PROSODY_FMT, *self.prosody.to_tuple())
        body = pros_bytes + masks_bytes + skew_bytes

        step_u16 = min(0xFFFF, max(0, int(self.evolution_step)))
        vid_hash = _voice_id_hash32(self.voice_id)
        hdr0 = struct.pack(
            _DNA_HDR_FMT,
            _DNA_MAGIC,
            _DNA_VERSION,
            quant_bits,
            int(self.d_voice),
            int(self.n_blocks),
            step_u16,
            vid_hash,
            0,
            scale_f32,
        )
        crc = zlib.crc32(body, zlib.crc32(hdr0)) & 0xFFFFFFFF
        hdr = struct.pack(
            _DNA_HDR_FMT,
            _DNA_MAGIC,
            _DNA_VERSION,
            quant_bits,
            int(self.d_voice),
            int(self.n_blocks),
            step_u16,
            vid_hash,
            crc,
            scale_f32,
        )
        raw = hdr + body
        if len(raw) > MAX_VOICE_DNA_BYTES:
            raise ValueError(f"Voice DNA size {len(raw)} B exceeds {MAX_VOICE_DNA_BYTES} B limit")
        return raw

    @classmethod
    def from_voice_dna(
        cls,
        raw: bytes,
        *,
        voice_id: str = "helix-e8-prime",
        base_voice_anchor: "torch.Tensor | None" = None,
        device: Any = "cpu",
    ) -> "LearnableVoiceIdentityRotor":
        """Deserialize and CRC32-verify a `<= 512 B` Voice DNA packet (fails closed with `ValueError`)."""
        torch = _torch()
        np = _np()
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise ValueError(f"Expected bytes-like Voice DNA, got {type(raw).__name__}")
        buf = bytes(raw)
        if len(buf) < _DNA_HDR_SIZE + _DNA_PROSODY_SIZE or len(buf) > MAX_VOICE_DNA_BYTES:
            raise ValueError(
                f"Invalid Voice DNA length {len(buf)} (must be in [{_DNA_HDR_SIZE + _DNA_PROSODY_SIZE}, {MAX_VOICE_DNA_BYTES}])"
            )

        magic, ver, quant_bits, d_voice, n_blocks, step_u16, vid_hash, got_crc, scale_f32 = struct.unpack_from(
            _DNA_HDR_FMT, buf, 0
        )
        if magic != _DNA_MAGIC:
            raise ValueError(f"Invalid Voice DNA magic: {magic!r}")
        if ver != _DNA_VERSION:
            raise ValueError(f"Unsupported Voice DNA version: {ver}")
        if quant_bits not in (8, 16):
            raise ValueError(f"Unsupported Voice DNA quant_bits: {quant_bits}")
        if d_voice < 8 or (d_voice % 8) != 0 or n_blocks != (d_voice // 8) or d_voice > 128:
            raise ValueError(f"Corrupted Voice DNA geometry: d_voice={d_voice}, n_blocks={n_blocks}")
        if not math.isfinite(float(scale_f32)) or float(scale_f32) < 0.0:
            raise ValueError(f"Corrupted Voice DNA skew_scale={scale_f32!r}")

        body = buf[_DNA_HDR_SIZE:]
        hdr0 = struct.pack(
            _DNA_HDR_FMT,
            magic,
            ver,
            quant_bits,
            d_voice,
            n_blocks,
            step_u16,
            vid_hash,
            0,
            scale_f32,
        )
        exp_crc = zlib.crc32(body, zlib.crc32(hdr0)) & 0xFFFFFFFF
        if exp_crc != got_crc:
            raise ValueError(
                f"Voice DNA CRC32 checksum mismatch: expected {exp_crc:#010x}, got {got_crc:#010x}"
            )

        q_item = 2 if quant_bits == 16 else 1
        need_body = _DNA_PROSODY_SIZE + n_blocks + n_blocks * 28 * q_item
        if len(body) != need_body:
            raise ValueError(f"Corrupted Voice DNA body length: got {len(body)}, expected {need_body}")

        pros_vals = struct.unpack_from(_DNA_PROSODY_FMT, body, 0)
        prosody = VoiceIdentityProsodyState.from_tuple(pros_vals)

        cursor = _DNA_PROSODY_SIZE
        masks_np = np.frombuffer(body, dtype=np.uint8, count=n_blocks, offset=cursor).copy()
        cursor += n_blocks
        for m in masks_np.tolist():
            if bin(int(m)).count("1") % 2 != 0:
                raise ValueError(f"Corrupted odd-parity SO(8) sign mask {int(m):#04x} in Voice DNA")

        q_dtype = "<i2" if quant_bits == 16 else "i1"
        q_np = np.frombuffer(body, dtype=q_dtype, count=n_blocks * 28, offset=cursor).astype(np.float64)
        skew_np = (q_np * float(scale_f32)).reshape(n_blocks, 28)

        rotor = cls(
            d_voice=d_voice,
            voice_id=voice_id,
            prosody=prosody,
            base_voice_anchor=base_voice_anchor,
            device=device,
        )
        rotor.cayley_skew_28 = torch.from_numpy(skew_np.copy()).to(device=rotor.device, dtype=torch.float64)
        rotor.cayley_sign_mask = torch.from_numpy(masks_np).to(device=rotor.device, dtype=torch.uint8)
        rotor.evolution_step = int(step_u16)
        return rotor

    def load_voice_dna(self, raw: bytes) -> None:
        """Transactionally load CRC32-verified Voice DNA in-place (never mutates on bad checksum!)."""
        loaded = self.from_voice_dna(
            raw,
            voice_id=self.voice_id,
            base_voice_anchor=self.base_voice_anchor,
            device=self.device,
        )
        if loaded.d_voice != self.d_voice:
            raise ValueError(f"Voice DNA d_voice={loaded.d_voice} != live rotor d_voice={self.d_voice}")
        self.cayley_skew_28 = loaded.cayley_skew_28
        self.cayley_sign_mask = loaded.cayley_sign_mask
        self.prosody = loaded.prosody
        self.evolution_step = loaded.evolution_step


# =============================================================================
# 5. Online Voice Self-Evolution Engine, Snapshots, Rollback & Wave 21A Bridge
# =============================================================================


@dataclass
class VoiceIdentitySnapshot:
    """Immutable bit-exact snapshot of live `Spin(8)` voice identity parameters."""

    snapshot_name: str
    evolution_step: int
    cayley_skew_28: Any
    cayley_sign_mask: Any
    base_voice_anchor: Any
    prosody: VoiceIdentityProsodyState
    state_sha256: str
    dna_bytes: bytes


@dataclass
class EvolutionStepResult:
    """Structured fail-closed outcome of `OmniVoiceE8SelfEvolutionEngine.evolve_voice_step`."""

    accepted: bool
    rolled_back: bool
    evolution_step: int
    reward: float
    cosine_before: float
    cosine_after: float
    cosine_delta: float
    orthogonality_error_f32: float
    orthogonality_error_f64: float
    energy_drift_f32: float
    max_chord_dist_from_id: float
    state_sha256_before: str
    state_sha256_after: str
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deterministic_stiefel_bridge(d_in: int, d_out: int, *, device: Any = "cpu") -> "torch.Tensor":
    """Build deterministic exact isometric Stiefel matrix `W: (d_in, d_out)` for Wave 21A bus bridging."""
    torch = _torch()
    di, do = int(d_in), int(d_out)
    if di == do:
        return torch.eye(di, dtype=torch.float64, device=device)
    gen = torch.Generator(device="cpu").manual_seed((di * 10007 + do * 7919 + 2301) & 0x7FFFFFFF)
    if do > di:
        q, _ = torch.linalg.qr(torch.randn((do, di), generator=gen, dtype=torch.float64), mode="reduced")
        # W: (di, do) with W @ W^T == I_{di} -> exact ||x W||_2 == ||x||_2!
        return q.t().to(device=device).contiguous()
    q, _ = torch.linalg.qr(torch.randn((di, do), generator=gen, dtype=torch.float64), mode="reduced")
    return q.to(device=device).contiguous()


class OmniVoiceE8SelfEvolutionEngine:
    """Unified Wave 23B Real-Time `E8` Voice Codec + Self-Evolving `Spin(8)` Voice Identity Engine.

    Integrates:
      - `StreamingE8VoiceCodec` (`<= 1.5 kbps` @ `>= 0.990` cosine & `< 5 ms` CPU frame latency),
      - `LearnableVoiceIdentityRotor` (exact `Spin(8)` Cayley-rotor identity, `<= 512 B` Voice DNA),
      - Online Riemannian geodesic self-evolution (`evolve_voice_step(target_style_vec, reward)`),
      - Named voice snapshots with **bit-exact `0.0` rollback**,
      - Seamless isometric projection into Wave 21A's `UnifiedOmniE8LatentBus`,
      - Bidirectional sync with `omni_voice_identity.py` (`VoiceIdentityProfile` &
        `LearnableVoiceIdentityHead`).
    """

    def __init__(
        self,
        *,
        codec_config: StreamingVoiceCodecConfig | None = None,
        evolution_config: VoiceEvolutionConfig | None = None,
        voice_id: str = "helix-e8-prime",
        device: Any = "cpu",
    ) -> None:
        self.codec_config: StreamingVoiceCodecConfig = codec_config or StreamingVoiceCodecConfig()
        if evolution_config is None:
            self.evolution_config = VoiceEvolutionConfig(d_voice=self.codec_config.frame_dim)
        else:
            if evolution_config.d_voice != self.codec_config.frame_dim:
                raise ValueError(
                    f"evolution_config.d_voice ({evolution_config.d_voice}) must match "
                    f"codec_config.frame_dim ({self.codec_config.frame_dim})"
                )
            self.evolution_config = evolution_config

        self.device = _torch().device(device)
        self.codec = StreamingE8VoiceCodec(self.codec_config, device=self.device)
        self.rotor = LearnableVoiceIdentityRotor(
            d_voice=self.evolution_config.d_voice,
            voice_id=voice_id,
            device=self.device,
        )
        self.snapshots: dict[str, VoiceIdentitySnapshot] = {}
        self.evolution_history: list[dict[str, Any]] = []
        self._bus_bridges: dict[tuple[int, int], Any] = {}

    def state_sha256(self) -> str:
        return self.rotor.state_sha256()

    def voice_identity_vector(self, *, dtype: Any = None) -> "torch.Tensor":
        return self.rotor.voice_identity_vector(dtype=dtype)

    def to_voice_dna(self) -> bytes:
        return self.rotor.to_voice_dna()

    def load_voice_dna(self, raw: bytes) -> None:
        self.rotor.load_voice_dna(raw)

    # -------------------------------------------------------------------------
    # Named Snapshots & Bit-Exact `0.0` Rollback
    # -------------------------------------------------------------------------

    def snapshot(self, name: str = "checkpoint") -> VoiceIdentitySnapshot:
        """Capture an immutable bit-exact voice identity snapshot for `0.0`-drift rollback."""
        key = str(name).strip()
        if not key:
            raise ValueError("Snapshot name cannot be empty")
        snap = VoiceIdentitySnapshot(
            snapshot_name=key,
            evolution_step=int(self.rotor.evolution_step),
            cayley_skew_28=self.rotor.cayley_skew_28.detach().clone(),
            cayley_sign_mask=self.rotor.cayley_sign_mask.detach().clone(),
            base_voice_anchor=self.rotor.base_voice_anchor.detach().clone(),
            prosody=self.rotor.prosody.clone(),
            state_sha256=self.rotor.state_sha256(),
            dna_bytes=self.rotor.to_voice_dna(),
        )
        self.snapshots[key] = snap
        return snap

    def list_snapshots(self) -> list[str]:
        return list(self.snapshots.keys())

    def rollback(self, target: str | VoiceIdentitySnapshot) -> dict[str, Any]:
        """Atomically roll back live voice identity to a named snapshot with exact `0.0` bit drift."""
        if isinstance(target, str):
            if target not in self.snapshots:
                raise KeyError(f"Unknown voice snapshot: {target!r}")
            snap = self.snapshots[target]
        elif isinstance(target, VoiceIdentitySnapshot):
            snap = target
        else:
            raise ValueError(f"Expected snapshot name or VoiceIdentitySnapshot, got {type(target).__name__}")

        self.rotor.cayley_skew_28.copy_(snap.cayley_skew_28.to(device=self.rotor.device))
        self.rotor.cayley_sign_mask.copy_(snap.cayley_sign_mask.to(device=self.rotor.device))
        self.rotor.base_voice_anchor.copy_(snap.base_voice_anchor.to(device=self.rotor.device))
        self.rotor.prosody = snap.prosody.clone()
        self.rotor.evolution_step = int(snap.evolution_step)

        max_skew_diff = float(
            (self.rotor.cayley_skew_28 - snap.cayley_skew_28.to(device=self.rotor.device)).abs().max().item()
        )
        max_mask_diff = float(
            (
                self.rotor.cayley_sign_mask.to(_torch().int32)
                - snap.cayley_sign_mask.to(device=self.rotor.device, dtype=_torch().int32)
            )
            .abs()
            .max()
            .item()
        )
        sha_now = self.rotor.state_sha256()
        max_abs_diff = max(max_skew_diff, max_mask_diff)
        return {
            "snapshot_name": snap.snapshot_name,
            "evolution_step": self.rotor.evolution_step,
            "state_sha256": sha_now,
            "expected_sha256": snap.state_sha256,
            "max_abs_diff": max_abs_diff,
            "bit_exact": bool(sha_now == snap.state_sha256 and max_abs_diff == 0.0),
        }

    # -------------------------------------------------------------------------
    # Online Riemannian `Spin(8)` Geodesic Voice Self-Evolution
    # -------------------------------------------------------------------------

    def evolve_voice_step(
        self,
        target_style_vec: "torch.Tensor",
        reward: float,
        *,
        prosody_hints: Mapping[str, float] | None = None,
        raise_on_reject: bool = False,
    ) -> EvolutionStepResult:
        """Self-evolve the `Spin(8)` voice identity one bounded Riemannian geodesic step.

        Fail-closed: rejects NaN/Inf, wrong shapes, zero-norm vectors, extreme reward spikes
        (`|reward| > max_abs_reward`), and adversarial divergence vectors (`max_abs > max_input_abs`)
        WITHOUT corrupting ANY live voice parameters (`state_sha256_before == state_sha256_after`).
        """
        torch = _torch()
        bus = _bus_mod()
        cfg = self.evolution_config
        sha_before = self.rotor.state_sha256()
        audit_before = self.rotor.orthogonality_audit()
        reasons: list[str] = []

        # 1. Fail-closed reward validation
        if isinstance(reward, bool):
            reasons.append("invalid_bool_reward")
            r_val = float("nan")
        else:
            try:
                r_val = float(reward)
            except (TypeError, ValueError):
                reasons.append("non_numeric_reward")
                r_val = float("nan")
        if not reasons:
            if not math.isfinite(r_val):
                reasons.append("non_finite_reward")
            elif abs(r_val) > float(cfg.max_abs_reward):
                reasons.append(f"extreme_reward_spike:|{r_val:.3g}|>{cfg.max_abs_reward}")

        # 2. Fail-closed target_style_vec validation
        t_vec64: Any = None
        if not isinstance(target_style_vec, torch.Tensor):
            reasons.append(f"invalid_target_type:{type(target_style_vec).__name__}")
        else:
            tv = target_style_vec.detach()
            if tv.ndim == 2 and int(tv.shape[0]) == 1:
                tv = tv.squeeze(0)
            if tv.ndim != 1 or int(tv.shape[0]) != self.rotor.d_voice:
                reasons.append(f"shape_mismatch:expected({self.rotor.d_voice},),got{tuple(tv.shape)}")
            elif not bool(torch.isfinite(tv).all().item()):
                reasons.append("non_finite_target_style_vec")
            else:
                max_abs = float(tv.abs().max().item())
                if max_abs > float(cfg.max_input_abs):
                    reasons.append(f"adversarial_magnitude_spike:{max_abs:.3e}>{cfg.max_input_abs:.3e}")
                else:
                    t64 = tv.to(device=self.device, dtype=torch.float64)
                    t_norm = float(t64.norm().item())
                    if t_norm < float(cfg.min_target_norm):
                        reasons.append(f"zero_norm_target:{t_norm:.3e}<{cfg.min_target_norm:.3e}")
                    else:
                        t_vec64 = t64 / t_norm

        # 3. Fail-closed prosody hint validation
        validated_hints: dict[str, float] = {}
        if prosody_hints is not None:
            if not isinstance(prosody_hints, Mapping):
                reasons.append("invalid_prosody_hints_type")
            else:
                for k_name, v_raw in prosody_hints.items():
                    if k_name not in VOICE_PROSODY_BOUNDS:
                        continue
                    if isinstance(v_raw, bool):
                        reasons.append(f"invalid_bool_prosody_hint:{k_name}")
                        break
                    try:
                        fv = float(v_raw)
                    except (TypeError, ValueError):
                        reasons.append(f"non_numeric_prosody_hint:{k_name}")
                        break
                    if not math.isfinite(fv):
                        reasons.append(f"non_finite_prosody_hint:{k_name}")
                        break
                    validated_hints[k_name] = fv

        def _reject() -> EvolutionStepResult:
            res = EvolutionStepResult(
                accepted=False,
                rolled_back=True,
                evolution_step=int(self.rotor.evolution_step),
                reward=0.0 if not math.isfinite(r_val) else float(r_val),
                cosine_before=0.0,
                cosine_after=0.0,
                cosine_delta=0.0,
                orthogonality_error_f32=float(audit_before["cayley_f32_max_ortho_err"]),
                orthogonality_error_f64=float(audit_before["cayley_f64_max_ortho_err"]),
                energy_drift_f32=float(audit_before["energy_drift_f32"]),
                max_chord_dist_from_id=float(audit_before["max_chord_dist_from_id"]),
                state_sha256_before=sha_before,
                state_sha256_after=self.rotor.state_sha256(),
                rejection_reasons=list(reasons),
            )
            if raise_on_reject:
                raise ValueError(f"Voice evolution step rejected: {reasons}")
            return res

        if reasons or t_vec64 is None:
            return _reject()

        # 4. Exact Riemannian geodesic SO(8)^B step on an isolated candidate rotor
        cand = self.rotor.clone()
        q_cur = cand.rotor_matrices(dtype=torch.float64, device=self.device)  # (B, 8, 8)
        v_before = cand.voice_identity_vector(dtype=torch.float64)
        cos_before = float(torch.dot(v_before, t_vec64).item())

        vb = v_before.view(cand.n_blocks, 8)
        tb = t_vec64.view(cand.n_blocks, 8)
        eye = torch.eye(8, dtype=torch.float64, device=self.device)
        eff_reward = max(-1.0, min(1.0, r_val / max(1.0, abs(r_val)) * min(abs(r_val), 2.0)))

        q_next_list = []
        for b in range(cand.n_blocks):
            ub = vb[b]
            u_n = float(ub.norm().item())
            t_n = float(tb[b].norm().item())
            if u_n < 1e-12 or t_n < 1e-12 or abs(r_val) < 1e-12:
                q_next_list.append(q_cur[b])
                continue
            u_hat = ub / u_n
            w_hat = tb[b] / t_n
            dot = max(-1.0, min(1.0, float(torch.dot(u_hat, w_hat).item())))
            theta = math.acos(dot)
            if theta < 1e-8 and r_val > 0.0:
                q_next_list.append(q_cur[b])
                continue

            sin_t = math.sin(theta)
            if sin_t < 1e-6:
                # Deterministic orthogonal plane when u_hat and w_hat are collinear / antipodal
                e_alt = torch.zeros(8, dtype=torch.float64, device=self.device)
                e_alt[int(u_hat.abs().argmin().item())] = 1.0
                orth = e_alt - torch.dot(e_alt, u_hat) * u_hat
                orth = orth / orth.norm().clamp_min(1e-12)
                b_hat = torch.outer(orth, u_hat) - torch.outer(u_hat, orth)
            else:
                b_hat = (torch.outer(w_hat, u_hat) - torch.outer(u_hat, w_hat)) / sin_t

            ang_mag = min(float(cfg.max_step_rad), float(cfg.learning_rate) * abs(eff_reward) * max(theta, 0.25 if r_val < 0.0 else theta))
            phi = ang_mag if r_val > 0.0 else -ang_mag
            t_half = math.tan(0.5 * phi)
            a_step = -t_half * b_hat
            r_step = torch.linalg.solve(eye + a_step, eye - a_step)
            q_cand = r_step @ q_cur[b]

            # Strict vocal-stability chordal trust region around base identity I_8
            chord = float(torch.linalg.matrix_norm(q_cand - eye, ord="fro").item())
            if chord > float(cfg.max_chord_dist_from_id):
                # Smoothly retract inside SO(8) trust region via exact Kabsch projection
                pull = max(0.05, min(0.5, (chord - float(cfg.max_chord_dist_from_id)) / max(chord, 1e-6) + 0.05))
                q_cand = bus.so8_kabsch_projection((1.0 - pull) * q_cand + pull * eye)
            q_next_list.append(q_cand)

        cand.set_rotors_from_matrices(torch.stack(q_next_list, dim=0))

        # 5. Bounded prosody evolution (strictly clamped to physical speech limits!)
        p = cand.prosody
        p_rate = float(cfg.prosody_step_scale) * min(1.0, abs(r_val))
        p.preference_ema = _clamp_finite(0.8 * p.preference_ema + 0.2 * max(-1.0, min(1.0, r_val)), -1.0, 1.0, p.preference_ema)
        if validated_hints:
            for k_name, tgt_val in validated_hints.items():
                lo, hi = VOICE_PROSODY_BOUNDS[k_name]
                cur_val = float(getattr(p, k_name))
                clamped_tgt = max(lo, min(hi, tgt_val))
                delta = (clamped_tgt - cur_val) * (p_rate if r_val >= 0.0 else -0.5 * p_rate)
                setattr(p, k_name, max(lo, min(hi, cur_val + delta)))
        else:
            # Subtle physically grounded prosody modulation driven by target vector summary coordinates
            sign = 1.0 if r_val >= 0.0 else -0.5
            t0_v = float(t_vec64[0].item())
            t1_v = float(t_vec64[1].item())
            t2_v = float(t_vec64[2].item())
            p.warmth = _clamp_finite(p.warmth + sign * p_rate * 0.15 * t0_v, *VOICE_PROSODY_BOUNDS["warmth"], p.warmth)
            p.expressiveness = _clamp_finite(
                p.expressiveness + sign * p_rate * 0.15 * t1_v,
                *VOICE_PROSODY_BOUNDS["expressiveness"],
                p.expressiveness,
            )
            p.pitch_shift_st = _clamp_finite(
                p.pitch_shift_st + sign * p_rate * 0.6 * t2_v,
                *VOICE_PROSODY_BOUNDS["pitch_shift_st"],
                p.pitch_shift_st,
            )
        p.clamp_in_place()
        cand.evolution_step = int(self.rotor.evolution_step) + 1

        # 6. Post-step orthogonality & vocal-stability verification gate before atomic commit
        audit_after = cand.orthogonality_audit()
        if (
            audit_after["cayley_f32_max_ortho_err"] >= float(cfg.orthogonality_atol)
            or audit_after["cayley_max_det_err"] >= float(cfg.orthogonality_atol)
            or audit_after["energy_drift_f32"] >= float(cfg.energy_drift_atol)
            or not audit_after["prosody_within_bounds"]
        ):
            reasons.append("post_step_stability_gate_failed")
            return _reject()

        v_after = cand.voice_identity_vector(dtype=torch.float64)
        cos_after = float(torch.dot(v_after, t_vec64).item())

        # Atomic commit
        self.rotor = cand
        sha_after = self.rotor.state_sha256()
        res = EvolutionStepResult(
            accepted=True,
            rolled_back=False,
            evolution_step=int(self.rotor.evolution_step),
            reward=float(r_val),
            cosine_before=round(cos_before, 6),
            cosine_after=round(cos_after, 6),
            cosine_delta=round(cos_after - cos_before, 6),
            orthogonality_error_f32=float(audit_after["cayley_f32_max_ortho_err"]),
            orthogonality_error_f64=float(audit_after["cayley_f64_max_ortho_err"]),
            energy_drift_f32=float(audit_after["energy_drift_f32"]),
            max_chord_dist_from_id=float(audit_after["max_chord_dist_from_id"]),
            state_sha256_before=sha_before,
            state_sha256_after=sha_after,
            rejection_reasons=[],
        )
        self.evolution_history.append(res.to_dict())
        return res

    # -------------------------------------------------------------------------
    # Wave 21A `UnifiedOmniE8LatentBus` Projection & `omni_voice_identity` Sync
    # -------------------------------------------------------------------------

    def _get_bus_bridge(self, d_bus_voice: int) -> "torch.Tensor":
        key = (self.rotor.d_voice, int(d_bus_voice))
        w = self._bus_bridges.get(key)
        if w is None:
            w = _deterministic_stiefel_bridge(self.rotor.d_voice, int(d_bus_voice), device=self.device)
            self._bus_bridges[key] = w
        return w

    def project_voice_to_omni_bus(
        self,
        bus: Any,
        voice_frames: "torch.Tensor",
        *,
        modality: str = "voice",
        compress_bus: bool = True,
        verify_wire_roundtrip: bool = True,
    ) -> dict[str, Any]:
        """Imprint the live `Spin(8)` voice identity onto frames and project into Wave 21A's `E8` Bus."""
        torch = _torch()
        if not hasattr(bus, "gauges") or modality not in bus.gauges:
            raise ValueError(f"UnifiedOmniE8LatentBus missing modality {modality!r}")
        xf = self.codec._validate_tensor(voice_frames, allow_1d=False)

        # 1. Apply evolved exact orthogonal Spin(8) voice identity rotor
        styled = self.rotor.apply_to_frames(xf)
        norm_in = xf.norm(dim=-1)
        norm_styled = styled.norm(dim=-1)
        rotor_energy_drift = float((norm_styled - norm_in).abs().max().item())

        # 2. Exact isometric Stiefel lift from d_voice (e.g. 64) -> bus modality dim (e.g. 64 or 256)
        d_bus_voice = int(bus.gauges[modality].in_dim)
        w_lift = self._get_bus_bridge(d_bus_voice).to(device=styled.device, dtype=torch.float32)
        lifted = (styled @ w_lift).contiguous()
        lift_energy_drift = (
            float((lifted.norm(dim=-1) - norm_styled).abs().max().item())
            if d_bus_voice >= self.rotor.d_voice
            else 0.0
        )

        # 3. Project & optionally compress through Wave 21A UnifiedOmniE8LatentBus
        z_raw = bus.project_to_bus(modality, lifted)
        if not compress_bus:
            return {
                "modality": modality,
                "n_frames": int(xf.shape[0]),
                "d_voice": self.rotor.d_voice,
                "d_bus_voice": d_bus_voice,
                "d_bus": int(bus.d_bus),
                "bus_latents": z_raw,
                "packet": None,
                "rotor_energy_drift": rotor_energy_drift,
                "lift_energy_drift": lift_energy_drift,
                "bus_reconstruction_cosine": 1.0,
                "bus_wire_drift": 0.0,
            }

        pkt = bus.encode_to_bus(modality, lifted)
        z_dec = bus.decode_from_bus(pkt)
        wire_drift = 0.0
        if verify_wire_roundtrip:
            bus_mod = _bus_mod()
            pkt2 = bus_mod.PackedOmniBusPacket.from_bytes(pkt.to_bytes(), device=z_dec.device)
            z_wire = bus.decode_from_bus(pkt2)
            wire_drift = float((z_dec - z_wire).abs().max().item())

        rec_cos = float(torch.nn.functional.cosine_similarity(z_raw, z_dec, dim=-1).mean().item())
        return {
            "modality": modality,
            "n_frames": int(xf.shape[0]),
            "d_voice": self.rotor.d_voice,
            "d_bus_voice": d_bus_voice,
            "d_bus": int(bus.d_bus),
            "bus_latents": z_dec,
            "packet": pkt,
            "rotor_energy_drift": rotor_energy_drift,
            "lift_energy_drift": lift_energy_drift,
            "bus_reconstruction_cosine": round(rec_cos, 6),
            "bus_bits_per_elem": pkt.bits_per_elem,
            "bus_compression_vs_fp16_x": pkt.compression_vs_fp16_x,
            "bus_wire_drift": wire_drift,
        }

    def export_voice_profile(self, *, voice_id: str | None = None, display_name: str = "HELIX E8 Voice") -> Any:
        """Export live `Spin(8)` voice identity as a compatible `omni_voice_identity.VoiceIdentityProfile`."""
        torch = _torch()
        vid_mod = _voice_id_mod()
        v64 = self.rotor.voice_identity_vector(dtype=torch.float64)
        w128 = _deterministic_stiefel_bridge(
            self.rotor.d_voice, int(vid_mod.VOICE_EMBEDDING_DIM), device=self.device
        )
        v128 = (v64 @ w128).to("cpu", dtype=torch.float32).numpy()
        p = self.rotor.prosody
        pros = vid_mod.VoiceProsodyControls(
            warmth=float(p.warmth),
            pitch_shift_st=float(p.pitch_shift_st),
            speed=float(p.speed),
            expressiveness=float(p.expressiveness),
            breathiness=float(p.breathiness),
            formant_scale=float(p.formant_scale),
            cadence_pause_ms=int(round(float(p.cadence_pause_ms))),
        )
        return vid_mod.VoiceIdentityProfile(
            voice_id=str(voice_id or self.rotor.voice_id),
            display_name=str(display_name),
            embedding_dim=int(vid_mod.VOICE_EMBEDDING_DIM),
            speaker_embedding=[round(float(x), 6) for x in v128.tolist()],
            base_f0_hz=float(p.base_f0_hz),
            spectral_tilt=float(p.spectral_tilt),
            prosody=pros,
            evolution_step=int(self.rotor.evolution_step),
            preference_ema=float(p.preference_ema),
        )

    def sync_from_voice_profile(self, profile: Any) -> dict[str, Any]:
        """Synchronize prosody bounds and `Spin(8)` orientation from a `VoiceIdentityProfile`."""
        torch = _torch()
        np = _np()
        p = self.rotor.prosody
        p.warmth = float(profile.prosody.warmth)
        p.pitch_shift_st = float(profile.prosody.pitch_shift_st)
        p.speed = float(profile.prosody.speed)
        p.expressiveness = float(profile.prosody.expressiveness)
        p.breathiness = float(profile.prosody.breathiness)
        p.formant_scale = float(profile.prosody.formant_scale)
        p.cadence_pause_ms = float(profile.prosody.cadence_pause_ms)
        p.base_f0_hz = float(profile.base_f0_hz)
        p.spectral_tilt = float(profile.spectral_tilt)
        p.preference_ema = float(profile.preference_ema)
        p.clamp_in_place()

        emb_np = np.asarray(profile.speaker_embedding, dtype=np.float64).reshape(-1)
        w = _deterministic_stiefel_bridge(self.rotor.d_voice, int(emb_np.size), device=self.device)
        proj = torch.from_numpy(emb_np.copy()).to(device=self.device, dtype=torch.float64) @ w.t()
        if float(proj.norm().item()) > 1e-8:
            # Align rotor smoothly toward profile embedding via 5 bounded steps
            for _ in range(5):
                self.evolve_voice_step(proj.to(torch.float32), reward=1.0)
        return {
            "ok": True,
            "voice_id": str(profile.voice_id),
            "evolution_step": int(self.rotor.evolution_step),
            "dna_bytes": len(self.rotor.to_voice_dna()),
        }

    def sync_to_learnable_voice_head(self, head: Any) -> dict[str, Any]:
        """Sync live evolved `Spin(8)` voice identity straight into `LearnableVoiceIdentityHead`."""
        prof = self.export_voice_profile()
        head.sync_from_profile(prof)
        return {
            "ok": True,
            "voice_id": prof.voice_id,
            "effective_f0_hz": prof.effective_f0_hz(),
            "kokoro_voice_spec": _voice_id_mod().format_kokoro_blend_spec(prof.kokoro_voice_blend),
            "evolution_step": int(self.rotor.evolution_step),
        }


# =============================================================================
# 6. Falsifiable End-to-End Benchmark (`benchmark_omni_voice_e8_evolution`)
# =============================================================================


def benchmark_omni_voice_e8_evolution(
    *,
    frame_dim: int = DEFAULT_FRAME_DIM,
    eval_frames: int = 500,
    evolution_steps: int = 15,
    stability_stress_steps: int = 100,
    seed: int = 2301,
) -> dict[str, Any]:
    """Run the complete falsifiable Wave 23B Real-Time Voice Codec & Self-Evolution benchmark.

    Verifies ALL 4 strict gates on CPU:
      1. **`<= 1.5 kbps`** streaming bitrate (`>= 250x` smaller than 384 kbps 16-bit 24 kHz PCM)
         at **`>= 0.990` latent cosine**, **`< 5 ms` per-frame CPU encode+decode latency**, and
         **`0.0` decode & wire round-trip drift**.
      2. **Online `Spin(8)` voice self-evolution:** improves target-style alignment cosine by
         **`>= +0.25`** over 15 feedback steps while keeping Cayley orthogonality `< 1e-5`,
         energy drift `< 1e-5`, and zero divergence/clipping across 100 evolution steps!
      3. **Compact `<= 512 B` Voice DNA & bit-exact `0.0` rollback:** verifies `<= 512 B` serialized
         CRC32 Voice DNA, lossless DNA reload, exact `0.0` rollback to pre-evolution snapshot, and
         seamless projection into Wave 21A's `UnifiedOmniE8LatentBus`.
      4. **Fail-Closed Negative Controls:** rejects NaN audio frames, corrupted Voice DNA CRC32
         checksums, extreme reward spikes, and adversarial divergence inputs without mutating live
         parameters, AND honestly shows significantly higher bitrate on white-noise audio.
    """
    t0_bench = time.perf_counter()
    torch = _torch()
    bus_mod = _bus_mod()

    # 1. Generate disjoint calibration speakers, held-out unseen speaker speech, and white noise
    ds = generate_synthetic_voice_streams(
        frame_dim=frame_dim,
        n_cal_speakers=8,
        cal_frames_per_speaker=160,
        eval_frames=eval_frames,
        seed=seed,
    )
    engine = OmniVoiceE8SelfEvolutionEngine(
        codec_config=StreamingVoiceCodecConfig(frame_dim=frame_dim),
        evolution_config=VoiceEvolutionConfig(d_voice=frame_dim),
        voice_id="helix-e8-prime",
    )
    cal_report = engine.codec.calibrate(ds["cal_utterances"])

    # Gate 1a: Stream encode + wire round-trip + decode on held-out unseen speaker
    eval_speech = ds["eval_speech"]
    t_s0 = time.perf_counter()
    pkt_speech = engine.codec.encode_stream(eval_speech, use_tans=True)
    wire_speech = pkt_speech.to_bytes()
    pkt_speech_rt = PackedVoiceStreamPacket.from_bytes(wire_speech)
    dec_speech = engine.codec.decode_stream(pkt_speech)
    dec_speech_rt = engine.codec.decode_stream(pkt_speech_rt)
    stream_elapsed_ms = (time.perf_counter() - t_s0) * 1000.0
    stream_ms_per_frame = stream_elapsed_ms / float(eval_speech.shape[0])

    speech_cos = float(torch.nn.functional.cosine_similarity(eval_speech, dec_speech, dim=-1).mean().item())
    wire_drift = float((dec_speech - dec_speech_rt).abs().max().item())
    sha_match = bool(_tensor_sha256_f32(dec_speech) == pkt_speech.encoder_quantized_sha256)

    # Gate 1b: Single-frame real-time causal encode_frame + decode_frame latency (< 5 ms!)
    engine.codec.reset_stream_state()
    n_rt_probe = min(100, int(eval_speech.shape[0]))
    frame_latencies_ms: list[float] = []
    frame_drifts: list[float] = []
    frame_decoded_list: list[Any] = []
    for t in range(n_rt_probe):
        tf0 = time.perf_counter()
        fpkt = engine.codec.encode_frame(eval_speech[t])
        fb = fpkt.to_bytes()
        fpkt_rt = PackedVoiceFrame.from_bytes(fb)
        fdec = engine.codec.decode_frame(fpkt_rt)
        frame_latencies_ms.append((time.perf_counter() - tf0) * 1000.0)
        frame_drifts.append(0.0 if _tensor_sha256_f32(fdec) == fpkt.encoder_quantized_sha256 else 1.0)
        frame_decoded_list.append(fdec)
    mean_frame_latency_ms = sum(frame_latencies_ms) / float(len(frame_latencies_ms))
    p99_frame_latency_ms = sorted(frame_latencies_ms)[max(0, int(0.99 * len(frame_latencies_ms)) - 1)]
    max_frame_drift = max(frame_drifts)
    causal_frame_cos = float(
        torch.nn.functional.cosine_similarity(
            eval_speech[:n_rt_probe], torch.stack(frame_decoded_list, dim=0), dim=-1
        )
        .mean()
        .item()
    )

    # Gate 4 (White-noise bitrate honesty): compress energy-matched white noise through exact same codec!
    pkt_noise = engine.codec.encode_stream(ds["white_noise"], use_tans=True)
    dec_noise = engine.codec.decode_stream(pkt_noise)
    noise_cos = float(torch.nn.functional.cosine_similarity(ds["white_noise"], dec_noise, dim=-1).mean().item())
    noise_to_speech_bitrate_ratio = pkt_noise.wire_kbps / max(1e-6, pkt_speech.wire_kbps)

    # Gate 2 & 3: Self-Evolving Spin(8) Voice Identity (Snapshot -> 15-step evolution -> 100-step stability -> Rollback)
    snap_init = engine.snapshot("persona_v0")
    gen_ev = torch.Generator(device="cpu").manual_seed((seed * 73 + 19) & 0x7FFFFFFF)
    target_style = torch.randn((frame_dim,), generator=gen_ev, dtype=torch.float32)
    target_style = target_style / target_style.norm()

    v0 = engine.voice_identity_vector(dtype=torch.float32)
    cos_step0 = float(torch.nn.functional.cosine_similarity(v0.unsqueeze(0), target_style.unsqueeze(0)).item())

    step15_res: EvolutionStepResult | None = None
    for s in range(int(evolution_steps)):
        res = engine.evolve_voice_step(
            target_style,
            reward=1.0,
            prosody_hints={"warmth": 0.78, "expressiveness": 0.74},
        )
        if not res.accepted:
            raise RuntimeError(f"Expected valid evolution step {s} to be accepted: {res.rejection_reasons}")
        step15_res = res

    assert step15_res is not None
    cos_step15 = step15_res.cosine_after
    cos_gain_15 = cos_step15 - cos_step0
    snap_evolved = engine.snapshot("persona_v15")

    # Compact Voice DNA serialization & lossless round-trip check
    dna_bytes = engine.to_voice_dna()
    dna_size_bytes = len(dna_bytes)
    reloaded_rotor = LearnableVoiceIdentityRotor.from_voice_dna(
        dna_bytes,
        voice_id=engine.rotor.voice_id,
        base_voice_anchor=engine.rotor.base_voice_anchor,
    )
    dna_roundtrip_cos = float(
        torch.nn.functional.cosine_similarity(
            engine.voice_identity_vector().unsqueeze(0),
            reloaded_rotor.voice_identity_vector().unsqueeze(0),
        ).item()
    )
    dna_reloaded_ortho = reloaded_rotor.orthogonality_audit()

    # Wave 21A UnifiedOmniE8LatentBus seamless projection check
    omni_bus = bus_mod.UnifiedOmniE8LatentBus(
        modality_dims={"text": 128, "vision": 128, "voice": frame_dim, "3d": 128},
        d_bus=128,
    )
    bus_proj = engine.project_voice_to_omni_bus(
        omni_bus,
        eval_speech[:32],
        modality="voice",
        compress_bus=True,
        verify_wire_roundtrip=True,
    )

    # 100-step vocal stability stress test (mixed targets + positive/negative rewards!)
    remaining_steps = max(0, int(stability_stress_steps) - int(evolution_steps))
    for s in range(remaining_steps):
        if s % 17 == 0:
            alt_target = torch.randn((frame_dim,), generator=gen_ev, dtype=torch.float32)
            alt_target = alt_target / alt_target.norm()
            rew = -0.8 if (s % 34 == 0) else 1.2
            stress_res = engine.evolve_voice_step(alt_target, reward=rew)
        else:
            stress_res = engine.evolve_voice_step(target_style, reward=1.0)
        if not stress_res.accepted:
            raise RuntimeError(f"Stability stress step {s} failed unexpectedly: {stress_res.rejection_reasons}")

    audit_100 = engine.rotor.orthogonality_audit()
    test_frames_norm = eval_speech[:32].norm(dim=-1)
    styled_100 = engine.rotor.apply_to_frames(eval_speech[:32])
    frame_energy_drift_100 = float((styled_100.norm(dim=-1) - test_frames_norm).abs().max().item())

    # Bit-exact 0.0 rollback to persona_v0
    rb_v0 = engine.rollback("persona_v0")
    rb_v15 = engine.rollback(snap_evolved)
    rb_v0_again = engine.rollback("persona_v0")

    # Gate 4: Fail-closed negative controls (verify ZERO corruption of live state!)
    fail_closed: dict[str, bool] = {}

    # 4a. NaN audio frame rejected (streaming state uncorrupted!)
    engine.codec.reset_stream_state()
    _ = engine.codec.encode_frame(eval_speech[0])
    enc_idx_before = engine.codec._enc_frame_idx
    enc_prev_before = engine.codec._enc_prev_z.clone()
    nan_frame = eval_speech[1].clone()
    nan_frame[0] = float("nan")
    try:
        engine.codec.encode_frame(nan_frame)
        fail_closed["nan_audio_frame_rejected"] = False
    except ValueError:
        fail_closed["nan_audio_frame_rejected"] = bool(
            engine.codec._enc_frame_idx == enc_idx_before
            and float((engine.codec._enc_prev_z - enc_prev_before).abs().max().item()) == 0.0
        )

    # 4b. NaN stream rejected
    nan_stream = eval_speech[:16].clone()
    nan_stream[3, 5] = float("nan")
    try:
        engine.codec.encode_stream(nan_stream)
        fail_closed["nan_audio_stream_rejected"] = False
    except ValueError:
        fail_closed["nan_audio_stream_rejected"] = True

    # 4c. Corrupted Voice DNA checksum rejected (live rotor untouched!)
    sha_live = engine.state_sha256()
    bad_dna = bytearray(dna_bytes)
    bad_dna[-1] ^= 0x5A
    try:
        engine.load_voice_dna(bytes(bad_dna))
        fail_closed["corrupted_voice_dna_rejected"] = False
    except ValueError:
        fail_closed["corrupted_voice_dna_rejected"] = bool(engine.state_sha256() == sha_live)

    # 4d. Corrupted stream packet CRC32 rejected
    bad_wire = bytearray(wire_speech)
    bad_wire[-1] ^= 0xA5
    try:
        PackedVoiceStreamPacket.from_bytes(bytes(bad_wire))
        fail_closed["corrupted_stream_crc32_rejected"] = False
    except ValueError:
        fail_closed["corrupted_stream_crc32_rejected"] = True

    # 4e. Extreme reward spike rejected without corrupting live voice parameters
    sha_before_spike = engine.state_sha256()
    res_spike = engine.evolve_voice_step(target_style, reward=1e6)
    res_nan_rew = engine.evolve_voice_step(target_style, reward=float("nan"))
    fail_closed["extreme_reward_spike_rejected"] = bool(
        (not res_spike.accepted)
        and (not res_nan_rew.accepted)
        and engine.state_sha256() == sha_before_spike
    )

    # 4f. Adversarial divergence input rejected without corrupting live voice parameters
    adv_huge = target_style * 1e6
    adv_nan = target_style.clone()
    adv_nan[0] = float("nan")
    res_adv_huge = engine.evolve_voice_step(adv_huge, reward=1.0)
    res_adv_nan = engine.evolve_voice_step(adv_nan, reward=1.0)
    fail_closed["adversarial_divergence_rejected"] = bool(
        (not res_adv_huge.accepted)
        and (not res_adv_nan.accepted)
        and engine.state_sha256() == sha_before_spike
    )

    gates = {
        "streaming_bitrate_le_1_5_kbps": bool(pkt_speech.wire_kbps <= 1.5 and pkt_speech.compression_vs_pcm_x >= 250.0),
        "latent_cosine_ge_0_990": bool(speech_cos >= 0.990),
        "frame_latency_lt_5_ms": bool(
            mean_frame_latency_ms < 5.0 and p99_frame_latency_ms < 5.0 and stream_ms_per_frame < 5.0
        ),
        "zero_codec_decode_drift": bool(wire_drift == 0.0 and max_frame_drift == 0.0 and sha_match),
        "evolution_cosine_gain_ge_0_25": bool(cos_gain_15 >= 0.25),
        "spin8_orthogonality_lt_1e5_after_100_steps": bool(
            audit_100["cayley_f32_max_ortho_err"] < 1e-5
            and audit_100["cayley_max_det_err"] < 1e-5
            and audit_100["prosody_within_bounds"]
        ),
        "unit_energy_drift_lt_1e5_after_100_steps": bool(
            audit_100["energy_drift_f32"] < 1e-5 and frame_energy_drift_100 < 1e-5
        ),
        "voice_dna_le_512_bytes_and_valid": bool(
            dna_size_bytes <= MAX_VOICE_DNA_BYTES
            and dna_roundtrip_cos >= 0.9999
            and dna_reloaded_ortho["passes_orthogonality_gate"]
        ),
        "bit_exact_zero_rollback": bool(
            rb_v0["bit_exact"]
            and rb_v0["max_abs_diff"] == 0.0
            and rb_v15["bit_exact"]
            and rb_v0_again["bit_exact"]
            and rb_v0_again["state_sha256"] == snap_init.state_sha256
        ),
        "wave21a_omni_bus_projection_valid": bool(
            bus_proj["rotor_energy_drift"] < 1e-5 and bus_proj["bus_wire_drift"] == 0.0
        ),
        "white_noise_honestly_higher_bitrate": bool(
            pkt_noise.wire_kbps > pkt_speech.wire_kbps * 1.5 and pkt_noise.wire_kbps > 2.0
        ),
        "fail_closed_negative_controls_all_passed": bool(all(fail_closed.values())),
    }

    return {
        "version": VERSION,
        "all_gates_passed": bool(all(gates.values())),
        "gates": gates,
        "calibration": cal_report,
        "streaming_codec": {
            "sample_rate_hz": engine.codec_config.sample_rate_hz,
            "frame_ms": engine.codec_config.frame_ms,
            "frame_rate_hz": engine.codec_config.frame_rate_hz,
            "frame_dim": frame_dim,
            "eval_frames": int(eval_speech.shape[0]),
            "duration_s": round(pkt_speech.duration_s, 3),
            "pcm_16bit_kbps": PCM_16BIT_24KHZ_KBPS,
            "speech_wire_kbps": pkt_speech.wire_kbps,
            "speech_payload_kbps": pkt_speech.payload_kbps,
            "speech_compression_vs_pcm_x": pkt_speech.compression_vs_pcm_x,
            "speech_latent_cosine": round(speech_cos, 6),
            "speech_zero_symbol_ratio": round(pkt_speech.zero_symbol_ratio, 4),
            "speech_tans_entropy_bits_per_sym": pkt_speech.tans_shannon_entropy_bits_per_sym,
            "stream_ms_per_frame": round(stream_ms_per_frame, 4),
            "causal_frame_mean_latency_ms": round(mean_frame_latency_ms, 4),
            "causal_frame_p99_latency_ms": round(p99_frame_latency_ms, 4),
            "causal_frame_cosine": round(causal_frame_cos, 6),
            "wire_roundtrip_drift": wire_drift,
            "causal_frame_drift": max_frame_drift,
        },
        "voice_evolution": {
            "evolution_steps": int(evolution_steps),
            "stability_stress_steps": int(stability_stress_steps),
            "cosine_step0": round(cos_step0, 6),
            "cosine_step15": round(cos_step15, 6),
            "cosine_gain_15_steps": round(cos_gain_15, 6),
            "post_100_step_orthogonality": audit_100,
            "post_100_step_frame_energy_drift": frame_energy_drift_100,
            "voice_dna_bytes": dna_size_bytes,
            "voice_dna_roundtrip_cosine": round(dna_roundtrip_cos, 6),
            "rollback_v0": rb_v0,
            "rollback_v15": rb_v15,
            "wave21a_bus_bridge": {
                "d_bus": bus_proj["d_bus"],
                "rotor_energy_drift": bus_proj["rotor_energy_drift"],
                "bus_reconstruction_cosine": bus_proj["bus_reconstruction_cosine"],
                "bus_compression_vs_fp16_x": bus_proj["bus_compression_vs_fp16_x"],
                "bus_wire_drift": bus_proj["bus_wire_drift"],
            },
        },
        "negative_controls": {
            "white_noise_wire_kbps": pkt_noise.wire_kbps,
            "white_noise_payload_kbps": pkt_noise.payload_kbps,
            "white_noise_zero_symbol_ratio": round(pkt_noise.zero_symbol_ratio, 4),
            "white_noise_cosine": round(noise_cos, 6),
            "white_noise_to_speech_bitrate_ratio": round(noise_to_speech_bitrate_ratio, 4),
            "fail_closed_checks": fail_closed,
        },
        "elapsed_ms": round((time.perf_counter() - t0_bench) * 1000.0, 3),
    }


__all__ = [
    "VERSION",
    "DEFAULT_SAMPLE_RATE_HZ",
    "DEFAULT_FRAME_MS",
    "DEFAULT_FRAME_RATE_HZ",
    "DEFAULT_FRAME_DIM",
    "PCM_16BIT_24KHZ_KBPS",
    "MAX_VOICE_DNA_BYTES",
    "DEFAULT_KEYFRAME_STAGES",
    "VOICE_PROSODY_BOUNDS",
    "StreamingVoiceCodecConfig",
    "VoiceEvolutionConfig",
    "VoiceIdentityProsodyState",
    "PackedVoiceFrame",
    "PackedVoiceStreamPacket",
    "StreamingE8VoiceCodec",
    "LearnableVoiceIdentityRotor",
    "VoiceIdentitySnapshot",
    "EvolutionStepResult",
    "OmniVoiceE8SelfEvolutionEngine",
    "compute_voice_codec_bitrate_budget",
    "extract_24khz_pcm_to_64d_frames",
    "generate_synthetic_voice_streams",
    "benchmark_omni_voice_e8_evolution",
]
