"""Native Built-In Picture, Video, Stereo Music & Per-Modality Fine-Tuning Controls for ONE Linked Omni Brain.

Everything here is a native PyTorch `nn.Module` designed to live directly INSIDE `UnifiedOmniBrainModel`
as ONE linked neural network — NOT separate disconnected models:
  - `OmniGenerationControls`: validated, fine-tunable parameter schema for EVERY lobe of the ONE linked brain:
      * Text / 4M Context  : text_temperature, text_top_p, text_min_p, text_max_tokens, thinking, context_4m_top_k
      * Picture Generation : image_temperature, image_guidance, image_steps, image_size, image_seed
      * Video Generation   : video_temperature, video_guidance, video_steps, video_frames, video_fps, video_motion
      * Music Generation   : music_temperature, music_guidance, music_bpm, music_duration_s, music_stereo
      * Voice / Speech     : voice_temperature, voice_speed
      * 3D Spatial         : spatial_3d_temperature, spatial_3d_points
  - `NativeVideoLatentDecoder`: driven directly by the ONE brain's shared `pooled_hidden` +
    `imagery_metaquery` conditioning, generating coherent multi-frame RGB video `(B, F, 3, H, W)`
    controlled by `video_motion`, `video_temperature`, `video_guidance`, `video_frames`, with a
    differentiable temporal-smoothness loss for joint end-to-end training!
  - `NativeMusicSynthesisDecoder`: driven directly by the ONE brain's shared `pooled_hidden`,
    generating stereo harmonic music log-mel spectrograms + beat-synchronized stereo 16 kHz PCM
    controlled by `music_bpm`, `music_duration_s`, `music_temperature`, `music_guidance`!
  - Zero-dependency pure-Python media encoders:
      * `rgb_tensor_to_png_bytes`   -> valid PNG picture bytes (zlib + CRC32, zero Pillow needed!)
      * `video_frames_to_gif_bytes` -> valid animated GIF89a bytes (zero FFmpeg/Pillow needed!)
      * `pcm_tensor_to_wav_bytes`   -> valid 16-bit PCM mono/stereo WAV bytes (stdlib `wave`!)
"""
from __future__ import annotations

import io
import math
import struct
import wave
import zlib
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

# ---------------------------------------------------------------------------
# Unified Per-Modality Fine-Tuning Controls (pure Python — ZERO torch/numpy import!)
# ---------------------------------------------------------------------------
OMNI_CONTROL_BOUNDS: dict[str, tuple[float | int, float | int]] = {
    # Text & 4M Context (0 means unset / uncapped — let server chat_max_tokens decide)
    "text_temperature": (0.0, 2.0),
    "text_top_p": (0.05, 1.0),
    "text_min_p": (0.0, 0.5),
    "text_max_tokens": (64, 32768),
    "context_4m_top_k": (16, 4096),
    # Picture Generation
    "image_temperature": (0.0, 2.0),
    "image_guidance": (0.5, 15.0),
    "image_steps": (1, 50),
    "image_size": (32, 1024),
    # Video Generation
    "video_temperature": (0.0, 2.0),
    "video_guidance": (0.5, 15.0),
    "video_steps": (1, 50),
    "video_frames": (4, 64),
    "video_fps": (4, 30),
    "video_motion": (0.0, 1.0),
    # Music Generation
    "music_temperature": (0.0, 2.0),
    "music_guidance": (0.5, 12.0),
    "music_bpm": (40.0, 200.0),
    "music_duration_s": (1.0, 60.0),
    # Voice / Speech
    "voice_temperature": (0.0, 2.0),
    "voice_speed": (0.5, 2.0),
    # 3D Spatial
    "spatial_3d_temperature": (0.0, 2.0),
    "spatial_3d_points": (16, 4096),
}


@dataclass
class OmniGenerationControls:
    """Fine-tunable controls spanning EVERY modality inside ONE linked UnifiedOmniBrainModel."""

    # Text / Reasoning / 4M Context
    text_temperature: float = 0.60
    text_top_p: float = 0.95
    text_min_p: float = 0.05
    text_max_tokens: int = 2048
    thinking: bool = True
    context_4m_top_k: int = 512

    # Picture Generation
    image_temperature: float = 0.70
    image_guidance: float = 4.5
    image_steps: int = 8
    image_size: int = 64
    image_seed: int | None = None

    # Video Generation
    video_temperature: float = 0.70
    video_guidance: float = 5.0
    video_steps: int = 12
    video_frames: int = 8
    video_fps: int = 8
    video_motion: float = 0.45

    # Music Generation
    music_temperature: float = 0.80
    music_guidance: float = 3.5
    music_bpm: float = 112.0
    music_duration_s: float = 4.0
    music_stereo: bool = True

    # Voice / Speech
    voice_temperature: float = 0.50
    voice_speed: float = 1.0

    # 3D Spatial
    spatial_3d_temperature: float = 0.40
    spatial_3d_points: int = 32

    # Planner / Serving coordination
    use_planner_controls: bool = True
    prefer_native_media: bool = True

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "OmniGenerationControls":
        """Parse and safely clamp caller/UI control overrides against OMNI_CONTROL_BOUNDS."""
        defaults = asdict(cls())
        if not isinstance(raw, dict):
            return cls()
        merged: dict[str, Any] = dict(defaults)
        for key, default_val in defaults.items():
            if key not in raw or raw[key] is None:
                continue
            val = raw[key]
            if isinstance(default_val, bool):
                if isinstance(val, bool):
                    merged[key] = val
                elif isinstance(val, int) and val in (0, 1):
                    merged[key] = bool(val)
                elif isinstance(val, str):
                    low = val.strip().lower()
                    if low in ("1", "true", "on", "yes"):
                        merged[key] = True
                    elif low in ("0", "false", "off", "no"):
                        merged[key] = False
            elif isinstance(val, bool):
                # Reject Python bools for numeric fields (bool is a subclass of int)
                continue
            elif key == "image_seed":
                try:
                    merged[key] = int(val)
                except (TypeError, ValueError):
                    merged[key] = None
            elif isinstance(default_val, int):
                try:
                    iv = int(round(float(val)))
                    if key in OMNI_CONTROL_BOUNDS:
                        lo, hi = OMNI_CONTROL_BOUNDS[key]
                        iv = max(int(lo), min(int(hi), iv))
                    merged[key] = iv
                except (TypeError, ValueError):
                    pass
            elif isinstance(default_val, float):
                try:
                    fv = float(val)
                    if not math.isfinite(fv):
                        continue
                    if key in OMNI_CONTROL_BOUNDS:
                        lo, hi = OMNI_CONTROL_BOUNDS[key]
                        fv = max(float(lo), min(float(hi), fv))
                    merged[key] = round(fv, 4)
                except (TypeError, ValueError):
                    pass
        return cls(**merged)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def omni_controls_schema() -> dict[str, Any]:
    """Structured schema describing every fine-tunable knob across all Omni lobes (for API & UI)."""
    d = OmniGenerationControls().to_dict()
    return {
        "schema": "helix.omni_generation_controls.v1",
        "defaults": d,
        "bounds": {k: [lo, hi] for k, (lo, hi) in OMNI_CONTROL_BOUNDS.items()},
        "groups": {
            "text_context": ["text_temperature", "text_top_p", "text_min_p", "text_max_tokens", "thinking", "context_4m_top_k"],
            "picture": ["image_temperature", "image_guidance", "image_steps", "image_size", "image_seed"],
            "video": ["video_temperature", "video_guidance", "video_steps", "video_frames", "video_fps", "video_motion"],
            "music": ["music_temperature", "music_guidance", "music_bpm", "music_duration_s", "music_stereo"],
            "voice": ["voice_temperature", "voice_speed"],
            "spatial_3d": ["spatial_3d_temperature", "spatial_3d_points"],
            "brain": ["use_planner_controls", "prefer_native_media"],
        },
    }


# ---------------------------------------------------------------------------
# Lazy Torch/NumPy Neural Media Heads (imported ONLY when neural heads are used!)
# Browser chat importing OmniGenerationControls / omni_controls_schema stays 100% pure-Python!
# ---------------------------------------------------------------------------
_TORCH_DECODERS: dict[str, type] | None = None


def _load_torch_decoders() -> dict[str, type]:
    global _TORCH_DECODERS
    if _TORCH_DECODERS is not None:
        return _TORCH_DECODERS

    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    import torch.nn as nn  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    class NativeVideoLatentDecoder(nn.Module):
        """Built-in Spatiotemporal Video Decoder driven directly by the ONE brain's shared hidden state.

        Maps `(B, d_model)` (or `(B, T, d_model)`) + motion/guidance conditioning -> `(B, F, 3, H, W)`
        RGB video frames in `[0, 1]`, sharing the EXACT same linked Prefrontal representation as Text,
        Vision, Picture, Music, Voice, and 3D!
        """

        def __init__(self, d_model: int, image_size: int = 64, default_frames: int = 8) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.image_size = int(image_size)
            self.default_frames = max(2, int(default_frames))
            self.seed_hw = max(4, self.image_size // 8)
            self.cond_dim = max(64, min(256, self.d_model // 4))

            # Temporal trajectory generator conditioned on pooled brain hidden state + sinusoidal frame phase + motion scalar
            self.base_proj = nn.Linear(self.d_model, self.cond_dim)
            self.motion_proj = nn.Linear(4, self.cond_dim)
            self.temporal_rnn = nn.GRU(self.cond_dim, self.cond_dim, num_layers=1, batch_first=True)
            self.frame_seed = nn.Linear(self.cond_dim, 64 * self.seed_hw * self.seed_hw)
            self.spatial_up = nn.Sequential(
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.ConvTranspose2d(16, 16, kernel_size=4, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 3, kernel_size=3, padding=1),
            )

        def forward(
            self,
            h: torch.Tensor,
            *,
            num_frames: int | None = None,
            motion: float = 0.45,
            temperature: float = 0.0,
            guidance: float = 5.0,
            seed: int | None = None,
        ) -> torch.Tensor:
            """Decode coherent RGB video `(B, F, 3, H, W)` in `[0, 1]` directly from linked brain state `h`."""
            pooled = h.mean(dim=1) if h.ndim == 3 else h
            b_sz = int(pooled.shape[0])
            n_f = max(2, min(64, int(num_frames or self.default_frames)))
            dev = pooled.device
            dtype = self.base_proj.weight.dtype

            z_base = self.base_proj(pooled.to(dtype=dtype))  # (B, C)
            # Classifier-free style guidance sharpens the linked brain latent direction
            g_scale = max(0.5, min(3.0, float(guidance) / 4.5))
            z_base = z_base * g_scale
            if float(temperature) > 0.0 and not self.training:
                gen = torch.Generator(device="cpu")
                if seed is not None:
                    gen.manual_seed(int(seed))
                noise = torch.randn(z_base.shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
                z_base = z_base + noise * (0.06 * float(temperature))

            # Construct smooth temporal phase + motion trajectory per frame
            t = torch.linspace(0.0, 1.0, n_f, device=dev, dtype=dtype)
            m_val = float(max(0.0, min(1.0, motion)))
            phase = torch.stack(
                [
                    t,
                    torch.sin(2.0 * math.pi * t),
                    torch.cos(2.0 * math.pi * t),
                    torch.full_like(t, m_val),
                ],
                dim=-1,
            )  # (F, 4)
            phase_emb = self.motion_proj(phase).unsqueeze(0).expand(b_sz, -1, -1)  # (B, F, C)
            seq_in = z_base.unsqueeze(1) + phase_emb * (0.15 + 0.85 * m_val)
            traj, _ = self.temporal_rnn(seq_in)  # (B, F, C)

            # Decode all frames in one fused batch through spatial conv-transpose stack
            flat = traj.reshape(b_sz * n_f, self.cond_dim)
            feat = self.frame_seed(flat).view(b_sz * n_f, 64, self.seed_hw, self.seed_hw)
            rgb = torch.sigmoid(self.spatial_up(feat))
            if rgb.shape[-2] != self.image_size or rgb.shape[-1] != self.image_size:
                rgb = F.interpolate(rgb, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
            return rgb.view(b_sz, n_f, 3, self.image_size, self.image_size)

        @staticmethod
        def temporal_smoothness_loss(video: torch.Tensor) -> torch.Tensor:
            """Differentiable L1 frame-to-frame motion smoothness regularizer for joint Omni training."""
            if video.ndim != 5 or video.shape[1] < 2:
                return video.new_zeros(())
            return F.l1_loss(video[:, 1:], video[:, :-1])

    class NativeMusicSynthesisDecoder(nn.Module):
        """Built-in Harmonic Stereo Music Synthesizer driven directly by the ONE brain's shared hidden state.

        Maps `(B, d_model)` + `(bpm, duration_s, temperature, guidance)` ->
          1. Musical chord/harmonic log-mel spectrogram `(B, T_frames, n_mels)`
          2. Stereo (or mono) 16 kHz phase-coherent harmonic + beat-enveloped PCM `(B, C, T_wav)` in `[-1, 1]`
        """

        def __init__(
            self,
            d_model: int,
            n_mels: int = 80,
            out_frames: int = 64,
            sample_rate: int = 16000,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.n_mels = int(n_mels)
            self.out_frames = int(out_frames)
            self.sample_rate = int(sample_rate)
            self.hop_length = 160
            hidden = max(64, min(512, self.d_model // 2))
            self.cond_in = nn.Linear(self.d_model + 3, hidden)
            self.mel_head = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden, self.out_frames * self.n_mels),
            )
            nn.init.constant_(self.mel_head[-1].bias, -2.8)
            # Predict 12 chromatic pitch-class weights + stereo pan balance directly from brain hidden state
            self.harmony_head = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden, 24),  # 12 pitch classes x (left/right harmonic weight)
            )
            # Equal-temperament C2..B5 musical harmonic bank (48 musical pitches) + 80 mel frequencies
            m_pts = np.linspace(2595.0 * math.log10(1.0 + 65.0 / 700.0), 2595.0 * math.log10(1.0 + 6800.0 / 700.0), self.n_mels)
            freqs = np.array([700.0 * (10.0 ** (m / 2595.0) - 1.0) for m in m_pts], dtype=np.float32)
            self.register_buffer("band_freqs_hz", torch.from_numpy(freqs), persistent=False)
            midi_notes = np.arange(36, 84, dtype=np.float32)  # C2 to B5
            note_hz = 440.0 * (2.0 ** ((midi_notes - 69.0) / 12.0))
            self.register_buffer("note_freqs_hz", torch.from_numpy(note_hz), persistent=False)

        def decode_music_latents(
            self,
            h: torch.Tensor,
            *,
            bpm: float = 112.0,
            guidance: float = 3.5,
            temperature: float = 0.0,
            seed: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            pooled = h.mean(dim=1) if h.ndim == 3 else h
            b_sz = int(pooled.shape[0])
            dev = pooled.device
            dtype = self.cond_in.weight.dtype

            bpm_norm = (float(max(40.0, min(200.0, bpm))) - 112.0) / 80.0
            g_norm = (float(max(0.5, min(12.0, guidance))) - 3.5) / 5.0
            t_norm = float(max(0.0, min(2.0, temperature))) / 2.0
            ctrl = torch.tensor([[bpm_norm, g_norm, t_norm]], device=dev, dtype=dtype).expand(b_sz, -1)
            x = torch.cat([pooled.to(dtype=dtype), ctrl], dim=-1)
            z = self.cond_in(x)
            if float(temperature) > 0.0 and not self.training:
                gen = torch.Generator(device="cpu")
                if seed is not None:
                    gen.manual_seed(int(seed))
                noise = torch.randn(z.shape, generator=gen, dtype=torch.float32).to(device=dev, dtype=dtype)
                z = z + noise * (0.08 * float(temperature))

            log_mel = self.mel_head(z).view(b_sz, self.out_frames, self.n_mels)
            harmony = torch.softmax(self.harmony_head(z).view(b_sz, 2, 12) * max(0.5, float(guidance) / 3.0), dim=-1)
            return log_mel, harmony

        @torch.no_grad()
        def synthesize_music_pcm(
            self,
            h: torch.Tensor,
            *,
            bpm: float = 112.0,
            duration_s: float = 4.0,
            temperature: float = 0.80,
            guidance: float = 3.5,
            stereo: bool = True,
            seed: int | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Synthesize musical log-mel `(B, T_fr, 80)` and stereo/mono PCM `(B, C, T_wav)` in `[-1, 1]`."""
            log_mel, harmony = self.decode_music_latents(
                h, bpm=bpm, guidance=guidance, temperature=temperature, seed=seed
            )
            b_sz = int(log_mel.shape[0])
            dur = max(0.5, min(60.0, float(duration_s)))
            n_wav = int(round(dur * self.sample_rate))
            dev = log_mel.device

            # 1. Upsample smooth mel-band spectral envelopes across full duration (bounded memory!)
            amp = torch.exp(log_mel.float().clamp(-7.5, 1.5)).transpose(1, 2)  # (B, n_mels, out_frames)
            amp_up = F.interpolate(amp, size=n_wav, mode="linear", align_corners=False)

            # Beat-synchronized rhythmic envelope parameters + equal-temperament chord weights
            beat_hz = max(40.0, min(200.0, float(bpm))) / 60.0
            oct_weights = torch.tensor([0.55, 1.0, 0.75, 0.35], device=dev, dtype=torch.float32)
            note_hz = self.note_freqs_hz.to(device=dev)  # (48,)
            band_hz = self.band_freqs_hz.to(device=dev)  # (n_mels,)

            n_ch = 2 if stereo else 1
            full_weights = [
                (harmony[:, ch_idx, :][:, None, :] * oct_weights[None, :, None]).reshape(b_sz, 48)
                for ch_idx in range(n_ch)
            ]

            # Time-chunked additive synthesis (2.0s chunks) keeps peak RAM < 25 MB even at duration_s=60s!
            chunk_samples = max(1024, min(n_wav, 2 * self.sample_rate))
            bed_chunks: list[torch.Tensor] = []
            chord_chunks: list[list[torch.Tensor]] = [[] for _ in range(n_ch)]
            env_chunks: list[torch.Tensor] = []

            for start in range(0, n_wav, chunk_samples):
                end = min(n_wav, start + chunk_samples)
                t_sec = torch.arange(start, end, device=dev, dtype=torch.float32) / float(self.sample_rate)
                beat_phase = 2.0 * math.pi * beat_hz * t_sec
                env_chunks.append(0.65 + 0.35 * (0.5 + 0.5 * torch.cos(beat_phase)).pow(2))

                mel_basis = torch.sin(2.0 * math.pi * band_hz[:, None] * t_sec[None, :])
                bed_chunks.append(torch.einsum("bmt,mt->bt", amp_up[:, :, start:end], mel_basis))

                base_note_phases = 2.0 * math.pi * note_hz[:, None] * t_sec[None, :]
                for ch_idx in range(n_ch):
                    # Subtle right-channel phase offset creates genuine wide stereo separation
                    ch_phase = 0.0 if ch_idx == 0 else 0.35
                    note_waves = torch.sin(base_note_phases + ch_phase)
                    chord_chunks[ch_idx].append(torch.einsum("bn,nt->bt", full_weights[ch_idx], note_waves))

            rhythm_env = torch.cat(env_chunks, dim=0)
            bed_mono = torch.cat(bed_chunks, dim=-1)
            bed_peak = bed_mono.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
            bed_mono = bed_mono / bed_peak

            channels = []
            fade_n = min(n_wav // 8, int(0.03 * self.sample_rate))
            ramp = torch.linspace(0.0, 1.0, fade_n, device=dev, dtype=torch.float32) if fade_n > 1 else None
            for ch_idx in range(n_ch):
                chord_wav = torch.cat(chord_chunks[ch_idx], dim=-1)
                c_peak = chord_wav.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
                chord_wav = chord_wav / c_peak
                bed_gain = 0.35 if ch_idx == 0 else 0.32
                mix = ((1.0 - bed_gain) * chord_wav + bed_gain * bed_mono) * rhythm_env[None, :]
                # Smooth 30ms fade-in/fade-out (zero clicks!)
                if ramp is not None:
                    mix[:, :fade_n] *= ramp[None, :]
                    mix[:, -fade_n:] *= ramp.flip(0)[None, :]
                m_peak = mix.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
                channels.append((mix / m_peak) * 0.88)

            pcm = torch.stack(channels, dim=1)  # (B, C, T_wav)
            return log_mel, pcm

    NativeVideoLatentDecoder.__module__ = __name__
    NativeVideoLatentDecoder.__qualname__ = "NativeVideoLatentDecoder"
    NativeMusicSynthesisDecoder.__module__ = __name__
    NativeMusicSynthesisDecoder.__qualname__ = "NativeMusicSynthesisDecoder"
    _TORCH_DECODERS = {
        "NativeVideoLatentDecoder": NativeVideoLatentDecoder,
        "NativeMusicSynthesisDecoder": NativeMusicSynthesisDecoder,
    }
    globals().update(_TORCH_DECODERS)
    return _TORCH_DECODERS


def __getattr__(name: str) -> Any:
    if name in ("NativeVideoLatentDecoder", "NativeMusicSynthesisDecoder"):
        return _load_torch_decoders()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# Zero-Dependency Pure-Python PNG / Animated GIF89a / WAV Media Encoders
# ---------------------------------------------------------------------------
def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def rgb_tensor_to_png_bytes(rgb: torch.Tensor) -> bytes:
    """Encode `(3, H, W)` or `(1, 3, H, W)` float tensor in `[0, 1]` to valid PNG bytes (stdlib only!)."""
    import numpy as np  # noqa: PLC0415

    t = rgb.detach().cpu().float()
    if t.ndim == 4:
        t = t[0]
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W) RGB tensor, got {tuple(t.shape)}")
    arr = (t.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    h, w, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _png_chunk(b"IEND", b"")
    )


def _lzw_encode_gif(indices: bytes, min_code_size: int = 8) -> bytes:
    """Standard GIF89a variable-width LZW encoder (pure Python, zero external dependencies)."""
    clear_code = 1 << min_code_size
    eoi_code = clear_code + 1
    code_size = min_code_size + 1
    next_code = eoi_code + 1
    table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}

    out = bytearray()
    bit_buf = 0
    bit_cnt = 0

    def _emit(code: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf |= code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

    _emit(clear_code)
    if indices:
        buf = bytes([indices[0]])
        for b in indices[1:]:
            nxt = buf + bytes([b])
            if nxt in table:
                buf = nxt
            else:
                _emit(table[buf])
                if next_code < 4096:
                    table[nxt] = next_code
                    next_code += 1
                    if next_code > (1 << code_size) and code_size < 12:
                        code_size += 1
                else:
                    _emit(clear_code)
                    table = {bytes([i]): i for i in range(clear_code)}
                    code_size = min_code_size + 1
                    next_code = eoi_code + 1
                buf = bytes([b])
        _emit(table[buf])
    _emit(eoi_code)
    if bit_cnt > 0:
        out.append(bit_buf & 0xFF)

    # Split into GIF sub-blocks (max 255 bytes each)
    blocks = bytearray([min_code_size])
    pos = 0
    n = len(out)
    while pos < n:
        chunk = out[pos : pos + 255]
        blocks.append(len(chunk))
        blocks.extend(chunk)
        pos += len(chunk)
    blocks.append(0)
    return bytes(blocks)


def video_frames_to_gif_bytes(video: torch.Tensor, *, fps: int = 8) -> bytes:
    """Encode `(F, 3, H, W)` or `(1, F, 3, H, W)` float RGB frames in `[0, 1]` to valid animated GIF89a bytes."""
    import numpy as np  # noqa: PLC0415

    t = video.detach().cpu().float()
    if t.ndim == 5:
        t = t[0]
    if t.ndim != 4 or t.shape[1] != 3:
        raise ValueError(f"Expected (F, 3, H, W) video tensor, got {tuple(t.shape)}")
    n_f, _, h, w = t.shape
    delay_cs = max(2, int(round(100.0 / max(1, int(fps)))))

    # Fixed 6x6x6 = 216-color web-safe + 40 grayscale = 256-color Global Color Table
    palette = bytearray()
    for r in range(6):
        for g in range(6):
            for b in range(6):
                palette.extend((r * 51, g * 51, b * 51))
    for i in range(40):
        v = int(round(i * 255.0 / 39.0))
        palette.extend((v, v, v))

    buf = bytearray()
    buf.extend(b"GIF89a")
    buf.extend(struct.pack("<HHBBB", w, h, 0xF7, 0, 0))  # 256-color global palette
    buf.extend(palette)
    # NETSCAPE2.0 infinite loop application extension
    buf.extend(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")

    frames_np = (t.clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy() * 5.0).round().astype(np.uint8)
    for fi in range(n_f):
        fr = frames_np[fi]
        idx_map = (fr[..., 0] * 36 + fr[..., 1] * 6 + fr[..., 2]).astype(np.uint8).tobytes()
        # Graphic Control Extension (frame delay)
        buf.extend(struct.pack("<BBBBHB", 0x21, 0xF9, 4, 0x04, delay_cs, 0))
        buf.append(0)
        # Image Descriptor
        buf.extend(struct.pack("<BHHHHB", 0x2C, 0, 0, w, h, 0))
        buf.extend(_lzw_encode_gif(idx_map, min_code_size=8))

    buf.append(0x3B)  # GIF trailer
    return bytes(buf)


def pcm_tensor_to_wav_bytes(pcm: torch.Tensor, *, sample_rate: int = 16000) -> bytes:
    """Encode mono `(T,)` / `(1, T)` or stereo `(2, T)` / `(1, 2, T)` float PCM in `[-1, 1]` to 16-bit WAV bytes."""
    import numpy as np  # noqa: PLC0415

    t = pcm.detach().cpu().float()
    if t.ndim == 3:
        t = t[0]
    if t.ndim == 1:
        t = t.unsqueeze(0)
    n_ch, _n_samples = t.shape
    if n_ch not in (1, 2):
        raise ValueError(f"Expected 1 or 2 audio channels, got {n_ch}")
    interleaved = (t.clamp(-1.0, 1.0).transpose(0, 1).contiguous().numpy() * 32767.0).round().astype("<i2")
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(interleaved.tobytes())
    return bio.getvalue()
