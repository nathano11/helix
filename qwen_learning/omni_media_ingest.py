"""Zero-Torch Native Music, Audio & Video Ingestion ("Listen & Watch") for HELIX Omni.

Allows HELIX to genuinely LISTEN to music/audio and WATCH videos on BOTH Node A and DGX Spark
without ever importing `torch` on the browser chat hot path:
  - Audio / Music ingestion:
      * `.wav` decoded in pure Python (stdlib `wave`, zero external tools required)
      * `.mp3`, `.flac`, `.ogg`, `.m4a`, `.aac`, `.opus` decoded via `ffmpeg` when installed
      * Real DSP musical analysis: duration, sample rate, channels, RMS/peak dBFS, dynamic range,
        spectral-flux onset autocorrelation BPM estimation, spectral centroid & brightness,
        stereo width, 12-pitch-class chromatic profile + Krumhansl-Schmuckler 24-key detection,
        and optional Whisper STT transcript (honest fallback when offline).
  - Video ingestion:
      * Animated `.gif` decoded natively via Pillow (zero `ffmpeg` required)
      * `.mp4`, `.webm`, `.mov`, `.mkv`, `.avi` decoded via `ffmpeg` (no `ffprobe` required!)
      * Uniform bounded keyframe extraction (PNG <= 384px) so Qwen4-35B-A3B literally watches the
        video, frame-to-frame L1 scene-motion score, AND embedded soundtrack extraction + musical
        analysis + optional Whisper transcription.
  - Strict security hardening:
      * Bounded upload size (`MAX_INGEST_BYTES = 16 MiB`), bounded duration (`MAX_INGEST_DURATION_S = 600s`),
        sanitized filenames (zero path traversal), `subprocess.run(..., shell=False, timeout=...)`
        with `-nostdin`, isolated `TemporaryDirectory` cleanup, and zero `torch` import.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

MAX_INGEST_BYTES = 16 * 1024 * 1024  # 16 MiB raw media upload limit
MAX_INGEST_DURATION_S = 600.0        # 10 min hard duration limit
MAX_ANALYSIS_WINDOW_S = 120.0        # Analyze up to first 120s so DSP finishes in < 150 ms
MAX_KEYFRAMES = 8
MAX_KEYFRAME_DIM = 384
FFMPEG_TIMEOUT_S = 25.0
MAX_CHAT_MEDIA_ITEMS = 4
MAX_CHAT_MEDIA_IMAGES = 8
MAX_CHAT_MEDIA_IMAGE_BYTES = 4 * 1024 * 1024

AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"})
VIDEO_EXTENSIONS = frozenset({".gif", ".mp4", ".webm", ".mov", ".mkv", ".avi"})
MODEL_3D_EXTENSIONS = frozenset({".obj", ".stl", ".ply", ".glb"})
_MODEL_3D_MIME = {
    ".glb": "model/gltf-binary",
    ".obj": "model/obj",
    ".stl": "model/stl",
    ".ply": "application/x-ply",
}

_PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Standard Krumhansl-Schmuckler major & minor pitch-class key profiles
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO_STREAM_RE = re.compile(r"Video:.*?(\d{2,5})x(\d{2,5})(?:[^,\n]*).*?(\d+(?:\.\d+)?)\s*(?:fps|tbr)")


def sanitize_filename(name: str | None, default: str = "upload.bin") -> str:
    """Strip all directory traversal components and control chars from a caller-supplied filename."""
    raw = str(name or "").replace("\\", "/").strip()
    leaf = raw.rsplit("/", 1)[-1] if raw else ""
    cleaned = _SAFE_NAME_RE.sub("_", leaf).strip(" .")
    if not cleaned or cleaned in (".", "..") or ".." in cleaned:
        return default
    return cleaned[:128]


def decode_base64_payload(data_base64: str, *, max_bytes: int = MAX_INGEST_BYTES) -> tuple[bytes, str | None]:
    """Decode raw base64 or a `data:<mime>;base64,...` URI with strict pre-decode & post-decode size caps."""
    if not isinstance(data_base64, str) or not data_base64.strip():
        raise ValueError("data_base64 must be a non-empty base64 string")
    s = data_base64.strip()
    mime_hint: str | None = None
    if s.startswith("data:"):
        head, sep, rest = s.partition(",")
        if not sep or ";base64" not in head.lower():
            raise ValueError("data URI must be base64-encoded")
        mime_hint = head[5:].split(";", 1)[0].strip().lower() or None
        s = rest.strip()
    # Quick upper bound before allocating decoded bytes
    max_b64_chars = 4 * ((max_bytes + 2) // 3) + 1024
    if len(s) > max_b64_chars:
        raise ValueError(f"Media upload exceeds {max_bytes // (1024 * 1024)} MiB limit")
    try:
        raw = base64.b64decode(s, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 media payload: {exc}") from None
    if not raw:
        raise ValueError("Uploaded media payload is empty")
    if len(raw) > max_bytes:
        raise ValueError(f"Media upload exceeds {max_bytes // (1024 * 1024)} MiB limit")
    return raw, mime_hint


def _detect_media_format(raw: bytes, filename: str, mime_type: str | None, kind_hint: str | None) -> tuple[str, str, str]:
    """Detect `(kind, ext, mime_type)` honestly from magic bytes, MIME type, and sanitized filename."""
    ext = Path(filename).suffix.lower()
    mime = (mime_type or "").split(";", 1)[0].strip().lower()

    # Sniff authoritative container magic bytes first
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return "audio", ".wav", "audio/wav"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "video", ".gif", "image/gif"
    if raw[:4] == b"fLaC":
        return "audio", ".flac", "audio/flac"
    if raw[:4] == b"OggS":
        return "audio", ".ogg", "audio/ogg"
    if raw[:3] == b"ID3" or (len(raw) >= 2 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        return "audio", ".mp3", "audio/mpeg"
    if raw[:4] == b"\x1a\x45\xdf\xa3":
        return "video", ".webm" if "webm" in mime or ext == ".webm" else ".mkv", mime or "video/webm"
    if len(raw) >= 12 and raw[4:8] == b"ftyp":
        brand = raw[8:12]
        if brand in (b"M4A ", b"M4B ") or mime.startswith("audio/") or ext == ".m4a":
            return "audio", ".m4a", "audio/mp4"
        if brand == b"qt  " or ext == ".mov":
            return "video", ".mov", "video/quicktime"
        return "video", ".mp4", "video/mp4"
    if raw[:4] == b"RIFF" and raw[8:12] == b"AVI ":
        return "video", ".avi", "video/x-msvideo"
    # Zero-torch 3D container magic sniffing (.glb / .ply / ASCII .stl)
    if len(raw) >= 12 and raw[:4] == b"glTF":
        return "model_3d", ".glb", "model/gltf-binary"
    if raw[:4] == b"ply\n" or raw[:5] == b"ply\r\n":
        return "model_3d", ".ply", "application/x-ply"
    head_l = raw[:256].lstrip()
    if head_l[:5].lower() == b"solid" and b"facet" in raw[:4096].lower():
        return "model_3d", ".stl", "model/stl"

    # Fallback to MIME / extension hints
    if (
        ext in MODEL_3D_EXTENSIONS
        or mime.startswith("model/")
        or mime == "application/x-ply"
        or (kind_hint or "").lower() in ("model_3d", "3d", "mesh")
    ):
        chosen_ext = ext if ext in MODEL_3D_EXTENSIONS else (
            ".glb" if "gltf" in mime else ".stl" if "stl" in mime else ".ply" if "ply" in mime else ".obj"
        )
        return "model_3d", chosen_ext, _MODEL_3D_MIME.get(chosen_ext, mime or "model/obj")
    if mime.startswith("video/") or ext in VIDEO_EXTENSIONS or (kind_hint or "").lower() == "video":
        chosen_ext = ext if ext in VIDEO_EXTENSIONS else (".gif" if "gif" in mime else ".mp4")
        return "video", chosen_ext, mime or ("image/gif" if chosen_ext == ".gif" else "video/mp4")
    if mime.startswith("audio/") or ext in AUDIO_EXTENSIONS or (kind_hint or "").lower() == "audio":
        chosen_ext = ext if ext in AUDIO_EXTENSIONS else ".wav"
        return "audio", chosen_ext, mime or "audio/wav"

    raise ValueError(
        "Unsupported media format; upload audio (.wav, .mp3, .flac, .ogg, .m4a, .aac), "
        "video (.gif, .mp4, .webm, .mov, .mkv), or 3D (.glb, .obj, .stl, .ply)."
    )


def decode_wav_bytes_to_pcm(raw: bytes) -> tuple[np.ndarray, int]:
    """Pure-Python stdlib `wave` decoder -> `(pcm_float32[C, T] in [-1, 1], sample_rate)`."""
    try:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            n_ch = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            sr = int(wf.getframerate())
            n_frames = int(wf.getnframes())
            if n_ch < 1 or n_ch > 8 or sr <= 0:
                raise ValueError(f"Invalid WAV stream parameters (ch={n_ch}, sr={sr})")
            dur = n_frames / float(sr)
            if dur > MAX_INGEST_DURATION_S:
                raise ValueError(f"Audio duration {dur:.1f}s exceeds {int(MAX_INGEST_DURATION_S)}s limit")
            # Bound frames decoded into RAM to MAX_ANALYSIS_WINDOW_S if very long, while tracking full n_frames
            frames_bytes = wf.readframes(min(n_frames, int(sr * MAX_ANALYSIS_WINDOW_S)))
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Invalid WAV audio: {exc}") from None

    if not frames_bytes:
        return np.zeros((max(1, n_ch), 0), dtype=np.float32), sr

    if sampwidth == 1:
        samples = (np.frombuffer(frames_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(frames_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(frames_bytes, dtype=np.uint8).reshape(-1, 3)
        signed = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(frames_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    usable = (len(samples) // n_ch) * n_ch
    pcm = samples[:usable].reshape(-1, n_ch).T.copy()  # (C, T)
    return np.clip(pcm, -1.0, 1.0), sr


def _estimate_bpm(mono: np.ndarray, sr: int) -> tuple[float | None, float]:
    """Estimate musical tempo (BPM) + confidence via spectral-flux onset autocorrelation."""
    if len(mono) < sr * 0.75:
        return None, 0.0
    n_fft = 1024
    hop = 512
    n_frames = 1 + (len(mono) - n_fft) // hop
    if n_frames < 16:
        return None, 0.0

    # Stride-trick framed Hann STFT magnitude (vectorized NumPy, < 20 ms!)
    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = mono[idx] * win[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1))
    log_mag = np.log1p(10.0 * mag)

    # Half-wave rectified spectral flux + RMS energy envelope (catches both percussive & harmonic beats)
    flux = np.maximum(0.0, np.diff(log_mag, axis=0)).mean(axis=1)
    env = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)[1:]
    onset = 0.65 * (flux / (flux.std() + 1e-8)) + 0.35 * (env / (env.std() + 1e-8))
    onset = onset - onset.mean()
    if float(np.dot(onset, onset)) < 1e-8:
        return None, 0.0

    fps = float(sr) / float(hop)
    n_fft_ac = 1 << int(math.ceil(math.log2(max(2, len(onset) * 2))))
    spec_ac = np.fft.rfft(onset, n=n_fft_ac)
    ac = np.fft.irfft(spec_ac * np.conj(spec_ac), n=n_fft_ac)[: len(onset)]
    ac = ac / (ac[0] + 1e-9)

    lag_min = max(2, int(round(fps * 60.0 / 185.0)))
    lag_max = min(len(ac) - 1, int(round(fps * 60.0 / 55.0)))
    if lag_max <= lag_min:
        return None, 0.0

    lags = np.arange(lag_min, lag_max + 1)
    bpms = 60.0 * fps / lags
    # Mild perceptual prior centered near 112 BPM to break octave ambiguity cleanly
    prior = np.exp(-0.5 * ((np.log2(bpms / 112.0)) / 0.65) ** 2)
    scores = ac[lags] * (0.75 + 0.25 * prior)
    best_i = int(np.argmax(scores))
    best_lag = int(lags[best_i])
    raw_corr = float(ac[best_lag])
    if raw_corr <= 0.05:
        return None, 0.0

    # Parabolic sub-frame peak refinement for accurate BPM
    if 0 < best_i < len(lags) - 1:
        y0, y1, y2 = float(ac[best_lag - 1]), float(ac[best_lag]), float(ac[best_lag + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
        refined_lag = best_lag + max(-0.5, min(0.5, delta))
    else:
        refined_lag = float(best_lag)

    est_bpm = round(60.0 * fps / max(1.0, refined_lag), 1)
    conf = round(max(0.0, min(1.0, raw_corr)), 3)
    return est_bpm, conf


def _estimate_key_and_chroma(mag_mean: np.ndarray, freqs: np.ndarray) -> tuple[str | None, list[str]]:
    """Compute 12-bin chromatic profile + Krumhansl-Schmuckler 24-key detection."""
    mask = (freqs >= 65.0) & (freqs <= 2100.0)
    if not np.any(mask):
        return None, []
    f_sel = freqs[mask]
    p_sel = (mag_mean[mask].astype(np.float64)) ** 2
    if float(p_sel.sum()) < 1e-12:
        return None, []

    midi = np.round(69.0 + 12.0 * np.log2(f_sel / 440.0)).astype(np.int64)
    pcs = midi % 12
    chroma = np.zeros(12, dtype=np.float64)
    for pc, energy in zip(pcs, p_sel):
        chroma[int(pc)] += float(energy)
    c_norm = chroma.sum()
    if c_norm < 1e-12:
        return None, []
    chroma /= c_norm

    top_idx = np.argsort(-chroma)[:3]
    top3 = [_PITCH_NAMES[int(i)] for i in top_idx if chroma[int(i)] > 0.01]

    c_zero = chroma - chroma.mean()
    c_std = float(np.linalg.norm(c_zero))
    if c_std < 1e-9:
        return None, top3

    best_key = None
    best_r = -2.0
    for shift in range(12):
        for mode_name, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            rolled = np.roll(prof, shift)
            p_zero = rolled - rolled.mean()
            r = float(np.dot(c_zero, p_zero) / (c_std * float(np.linalg.norm(p_zero)) + 1e-12))
            if r > best_r:
                best_r = r
                best_key = f"{_PITCH_NAMES[shift]} {mode_name}"
    return best_key, top3


def analyze_audio_pcm(pcm: np.ndarray, sample_rate: int, *, total_duration_s: float | None = None) -> dict[str, Any]:
    """Run zero-torch acoustic & musical DSP analysis on `(C, T)` or `(T,)` float32 PCM in `[-1, 1]`."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_ch, n_samp = int(arr.shape[0]), int(arr.shape[1])
    dur = float(total_duration_s) if total_duration_s is not None else (n_samp / float(max(1, sample_rate)))
    if n_samp == 0:
        return {
            "available": True,
            "sample_rate": int(sample_rate),
            "channels": n_ch,
            "duration_s": round(dur, 3),
            "rms_db": -96.0,
            "peak_db": -96.0,
            "dynamic_range_db": 0.0,
            "estimated_bpm": None,
            "tempo_confidence": 0.0,
            "spectral_centroid_hz": 0.0,
            "brightness": "silent",
            "stereo_width": 0.0,
            "estimated_key": None,
            "chroma_top3": [],
        }

    mono = arr.mean(axis=0)
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
    peak = float(np.max(np.abs(arr)) + 1e-12)
    rms_db = round(max(-96.0, 20.0 * math.log10(rms)), 2)
    peak_db = round(max(-96.0, 20.0 * math.log10(peak)), 2)
    dyn_db = round(max(0.0, peak_db - rms_db), 2)

    stereo_width = 0.0
    if n_ch >= 2:
        mid = 0.5 * (arr[0] + arr[1])
        side = 0.5 * (arr[0] - arr[1])
        mid_rms = float(np.sqrt(np.mean(mid * mid) + 1e-12))
        side_rms = float(np.sqrt(np.mean(side * side) + 1e-12))
        stereo_width = round(max(0.0, min(1.0, side_rms / (mid_rms + side_rms + 1e-9) * 2.0)), 3)

    # Spectral centroid, brightness, pitch-class chroma & musical key
    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(max(256, len(mono)))))))
    hop = max(128, n_fft // 2)
    if len(mono) >= n_fft:
        n_fr = min(400, 1 + (len(mono) - n_fft) // hop)
        step = max(1, (1 + (len(mono) - n_fft) // hop) // max(1, n_fr))
        starts = np.arange(0, len(mono) - n_fft + 1, hop * step)[:n_fr]
        win = np.hanning(n_fft).astype(np.float32)
        frames = np.stack([mono[s : s + n_fft] * win for s in starts], axis=0)
        mag_mean = np.abs(np.fft.rfft(frames, axis=1)).mean(axis=0)
    else:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[: len(mono)] = mono * np.hanning(len(mono)).astype(np.float32)
        mag_mean = np.abs(np.fft.rfft(padded))

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    mag_sum = float(mag_mean.sum())
    centroid_hz = round(float(np.dot(freqs, mag_mean) / mag_sum), 1) if mag_sum > 1e-9 else 0.0
    if rms_db < -60.0:
        brightness = "silent"
    elif centroid_hz < 900.0:
        brightness = "dark"
    elif centroid_hz < 2000.0:
        brightness = "warm"
    elif centroid_hz < 3800.0:
        brightness = "bright"
    else:
        brightness = "crisp"

    est_bpm, bpm_conf = _estimate_bpm(mono, sample_rate)
    est_key, chroma_top3 = _estimate_key_and_chroma(mag_mean, freqs)

    return {
        "available": True,
        "sample_rate": int(sample_rate),
        "channels": n_ch,
        "duration_s": round(dur, 3),
        "rms_db": rms_db,
        "peak_db": peak_db,
        "dynamic_range_db": dyn_db,
        "estimated_bpm": est_bpm,
        "tempo_confidence": bpm_conf,
        "spectral_centroid_hz": centroid_hz,
        "brightness": brightness,
        "stereo_width": stereo_width,
        "estimated_key": est_key,
        "chroma_top3": chroma_top3,
    }


def pcm_to_whisper_s16le(pcm: np.ndarray, sample_rate: int, *, max_seconds: float = 60.0) -> bytes:
    """Convert `(C, T)` or `(T,)` float32 PCM -> raw 16 kHz mono signed 16-bit LE PCM (`s16le`) for Spark Whisper :18030."""
    arr = np.asarray(pcm, dtype=np.float32)
    mono = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
    if mono.size == 0 or sample_rate <= 0:
        return b""
    max_in = int(round(float(max_seconds) * float(sample_rate)))
    if mono.size > max_in:
        mono = mono[:max_in]
    if int(sample_rate) != 16000:
        n_out = max(1, int(round(mono.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, mono.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        mono = np.interp(x_new, x_old, mono.astype(np.float64)).astype(np.float32)
    s16 = (np.clip(mono, -1.0, 1.0) * 32767.0).round().astype("<i2")
    return s16.tobytes()


def _try_whisper_transcribe(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    stt_url: str | None = None,
    timeout: float = 6.0,
) -> tuple[str | None, str]:
    """Optional Whisper STT transcription sending exact 16 kHz mono s16le PCM to Spark `:18030/transcribe`."""
    url = (stt_url or os.environ.get("HELIX_VOICE_STT_URL") or os.environ.get("HELIX_WHISPER_URL") or "").strip()
    if not url:
        return None, "unavailable"
    s16le = pcm_to_whisper_s16le(pcm, sample_rate, max_seconds=60.0)
    if not s16le:
        return None, "unavailable"
    endpoint = url if url.rstrip("/").endswith("/transcribe") else (url.rstrip("/") + "/transcribe")
    try:
        req = Request(
            endpoint,
            data=s16le,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        opener = build_opener(ProxyHandler({}))
        with opener.open(req, timeout=float(timeout)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
            text = str(data.get("text") or data.get("transcript") or "").strip() if isinstance(data, dict) else raw.strip()
        except ValueError:
            text = raw.strip()
        return (text or None), "whisper"
    except (URLError, OSError, ValueError):
        return None, "unavailable"


def _find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _probe_ffmpeg_metadata(ffmpeg_bin: str, in_path: Path) -> dict[str, Any]:
    """Inspect duration, resolution, fps, and audio presence via `ffmpeg -nostdin -i` (no ffprobe needed!)."""
    proc = subprocess.run(
        [ffmpeg_bin, "-nostdin", "-hide_banner", "-i", str(in_path)],
        shell=False,
        capture_output=True,
        text=True,
        timeout=min(10.0, FFMPEG_TIMEOUT_S),
        check=False,
    )
    stderr = proc.stderr or ""
    dur = None
    m_dur = _DURATION_RE.search(stderr)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    width = height = None
    fps = None
    m_vid = _VIDEO_STREAM_RE.search(stderr)
    if m_vid:
        width = int(m_vid.group(1))
        height = int(m_vid.group(2))
        fps = round(float(m_vid.group(3)), 2)
    has_audio = "Audio:" in stderr
    return {"duration_s": dur, "width": width, "height": height, "fps": fps, "has_audio": has_audio}


def _pil_image_to_png_record(img: Any, *, index: int, timestamp_s: float) -> tuple[dict[str, Any], np.ndarray]:
    rgb = img.convert("RGB")
    if rgb.width > MAX_KEYFRAME_DIM or rgb.height > MAX_KEYFRAME_DIM:
        rgb.thumbnail((MAX_KEYFRAME_DIM, MAX_KEYFRAME_DIM))
    bio = io.BytesIO()
    rgb.save(bio, format="PNG", optimize=True)
    png_bytes = bio.getvalue()
    b64 = base64.b64encode(png_bytes).decode("ascii")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    rec = {
        "index": int(index),
        "timestamp_s": round(float(timestamp_s), 2),
        "width": int(rgb.width),
        "height": int(rgb.height),
        "mime_type": "image/png",
        "bytes": len(png_bytes),
        "base64": b64,
        "data_uri": "data:image/png;base64," + b64,
    }
    return rec, arr


def _compute_motion_score(frame_arrays: list[np.ndarray]) -> float:
    if len(frame_arrays) < 2:
        return 0.0
    diffs = []
    for prev_a, curr_a in zip(frame_arrays[:-1], frame_arrays[1:]):
        if prev_a.shape == curr_a.shape:
            diffs.append(float(np.mean(np.abs(curr_a - prev_a))))
    if not diffs:
        return 0.0
    return round(max(0.0, min(1.0, float(np.mean(diffs)) * 3.0)), 3)


def _ingest_gif_video(raw: bytes, *, max_frames: int) -> dict[str, Any]:
    """Pure-Python / Pillow animated GIF video ingestion (works with zero ffmpeg!)."""
    from PIL import Image  # noqa: PLC0415

    try:
        with Image.open(io.BytesIO(raw)) as im:
            n_total = max(1, min(600, int(getattr(im, "n_frames", 1))))
            width, height = int(im.width), int(im.height)
            if width * height > 16_000_000:
                raise ValueError("GIF frame resolution exceeds 16 million pixels")

            durations_ms: list[float] = []
            for idx in range(n_total):
                im.seek(idx)
                d_ms = float(im.info.get("duration", 100) or 100)
                durations_ms.append(max(20.0, min(5000.0, d_ms)))

            total_dur_s = sum(durations_ms) / 1000.0
            if total_dur_s > MAX_INGEST_DURATION_S:
                raise ValueError(f"Video duration {total_dur_s:.1f}s exceeds {int(MAX_INGEST_DURATION_S)}s limit")
            fps = round(n_total / max(0.05, total_dur_s), 2)

            n_pick = min(max(1, int(max_frames)), n_total)
            if n_pick == 1:
                pick_indices = [0]
            else:
                pick_indices = sorted({int(round(i * (n_total - 1) / float(n_pick - 1))) for i in range(n_pick)})

            cum_s = np.cumsum([0.0] + [d / 1000.0 for d in durations_ms[:-1]])
            keyframes: list[dict[str, Any]] = []
            arrays: list[np.ndarray] = []
            for out_i, fi in enumerate(pick_indices):
                im.seek(fi)
                rec, arr = _pil_image_to_png_record(im.copy(), index=out_i, timestamp_s=float(cum_s[fi]))
                keyframes.append(rec)
                arrays.append(arr)
    except (OSError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid or corrupt GIF: {exc}") from None

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": round(total_dur_s, 3),
        "frame_count": len(keyframes),
        "total_frames": n_total,
        "motion_score": _compute_motion_score(arrays),
        "keyframes": keyframes,
    }


def _ingest_ffmpeg_video(raw: bytes, ext: str, *, max_frames: int, transcribe: bool, stt_url: str | None) -> tuple[dict[str, Any], dict[str, Any] | None, list[str]]:
    ffmpeg_bin = _find_ffmpeg()
    if not ffmpeg_bin:
        raise ValueError(
            f"ffmpeg is not installed on this host; upload .gif for zero-dependency video or install ffmpeg for {ext}."
        )
    warnings: list[str] = []
    with tempfile.TemporaryDirectory(prefix="helix_ingest_") as td:
        td_p = Path(td)
        in_path = td_p / f"input{ext}"
        in_path.write_bytes(raw)

        meta = _probe_ffmpeg_metadata(ffmpeg_bin, in_path)
        dur_s = float(meta["duration_s"]) if meta["duration_s"] is not None else 0.0
        if dur_s > MAX_INGEST_DURATION_S:
            raise ValueError(f"Video duration {dur_s:.1f}s exceeds {int(MAX_INGEST_DURATION_S)}s limit")

        n_pick = max(1, min(MAX_KEYFRAMES, int(max_frames)))
        sample_fps = max(0.05, n_pick / max(1.0, min(dur_s or 4.0, MAX_ANALYSIS_WINDOW_S)))
        vf = f"fps={sample_fps:.4f},scale=w={MAX_KEYFRAME_DIM}:h={MAX_KEYFRAME_DIM}:force_original_aspect_ratio=decrease"
        out_pat = td_p / "frame_%03d.png"
        proc_v = subprocess.run(
            [
                ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-t", str(int(MAX_ANALYSIS_WINDOW_S)),
                "-i", str(in_path),
                "-vf", vf,
                "-frames:v", str(n_pick),
                str(out_pat),
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_S,
            check=False,
        )
        png_files = sorted(td_p.glob("frame_*.png"))[:n_pick]
        if not png_files:
            # Fallback: extract at least the very first keyframe for short/VFR clips
            first_p = td_p / "frame_001.png"
            subprocess.run(
                [
                    ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", str(in_path),
                    "-vf", f"scale=w={MAX_KEYFRAME_DIM}:h={MAX_KEYFRAME_DIM}:force_original_aspect_ratio=decrease",
                    "-frames:v", "1",
                    str(first_p),
                ],
                shell=False,
                capture_output=True,
                text=True,
                timeout=FFMPEG_TIMEOUT_S,
                check=False,
            )
            png_files = sorted(td_p.glob("frame_*.png"))[:n_pick]
        if not png_files:
            err_tail = (proc_v.stderr or "").strip()[:200]
            raise ValueError(f"Could not decode video frames from {ext}: {err_tail or 'no video stream'}")

        from PIL import Image  # noqa: PLC0415

        keyframes: list[dict[str, Any]] = []
        arrays: list[np.ndarray] = []
        for idx, fp in enumerate(png_files):
            ts = (idx / float(max(1, len(png_files) - 1))) * dur_s if (dur_s > 0 and len(png_files) > 1) else 0.0
            with Image.open(fp) as im:
                rec, arr = _pil_image_to_png_record(im, index=idx, timestamp_s=ts)
                keyframes.append(rec)
                arrays.append(arr)

        audio_info: dict[str, Any] | None = None
        if meta.get("has_audio"):
            wav_path = td_p / "audio.wav"
            proc_a = subprocess.run(
                [
                    ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-t", str(int(MAX_ANALYSIS_WINDOW_S)),
                    "-i", str(in_path),
                    "-vn", "-ac", "2", "-ar", "16000", "-f", "wav",
                    str(wav_path),
                ],
                shell=False,
                capture_output=True,
                text=True,
                timeout=FFMPEG_TIMEOUT_S,
                check=False,
            )
            if proc_a.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 44:
                wav_bytes = wav_path.read_bytes()
                pcm, sr = decode_wav_bytes_to_pcm(wav_bytes)
                audio_info = analyze_audio_pcm(pcm, sr, total_duration_s=dur_s or None)
                if transcribe:
                    tr_text, tr_src = _try_whisper_transcribe(pcm, sr, stt_url=stt_url)
                else:
                    tr_text, tr_src = None, "disabled"
                audio_info["transcript"] = tr_text
                audio_info["transcript_source"] = tr_src
            else:
                warnings.append("video audio track could not be extracted")

        video_info = {
            "width": meta["width"] or keyframes[0]["width"],
            "height": meta["height"] or keyframes[0]["height"],
            "fps": meta["fps"] or round(len(keyframes) / max(0.1, dur_s or 1.0), 2),
            "duration_s": round(dur_s, 3),
            "frame_count": len(keyframes),
            "motion_score": _compute_motion_score(arrays),
            "keyframes": keyframes,
        }
        return video_info, audio_info, warnings


def _render_3d_preview_record(points_normals: np.ndarray, *, size: int = 256) -> dict[str, Any] | None:
    """Render a fast zero-torch isometric preview PNG from normalized `(N, 6)` `[x,y,z,nx,ny,nz]`."""
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        return None
    pts = np.asarray(points_normals, dtype=np.float32).reshape(-1, 6)
    if pts.shape[0] == 0:
        return None
    xyz = pts[:, :3]
    nrm = pts[:, 3:6]

    # Isometric orbit view (yaw 35 deg, pitch 22 deg)
    cy, sy = math.cos(math.radians(35.0)), math.sin(math.radians(35.0))
    cp, sp = math.cos(math.radians(22.0)), math.sin(math.radians(22.0))
    rx = xyz[:, 0] * cy + xyz[:, 2] * sy
    rz0 = -xyz[:, 0] * sy + xyz[:, 2] * cy
    ry = xyz[:, 1] * cp - rz0 * sp
    rz = xyz[:, 1] * sp + rz0 * cp

    nx1 = nrm[:, 0] * cy + nrm[:, 2] * sy
    nz0 = -nrm[:, 0] * sy + nrm[:, 2] * cy
    ny1 = nrm[:, 1] * cp - nz0 * sp
    nz1 = nrm[:, 1] * sp + nz0 * cp

    # Back-to-front painter sort
    order = np.argsort(rz)
    rx, ry = rx[order], ry[order]
    nx1, ny1, nz1 = nx1[order], ny1[order], nz1[order]

    # Key directional light + subtle rim shading
    lx, ly, lz = 0.45, 0.72, 0.53
    ndotl = np.clip(nx1 * lx + ny1 * ly + nz1 * lz, 0.0, 1.0)
    shade = np.clip(0.24 + 0.76 * ndotl, 0.0, 1.0)
    # Crisp cyan-cobalt shading with gentle depth tint
    r_col = np.clip((72.0 + 148.0 * shade), 0, 255).astype(np.uint8)
    g_col = np.clip((118.0 + 126.0 * shade), 0, 255).astype(np.uint8)
    b_col = np.clip((180.0 + 75.0 * shade), 0, 255).astype(np.uint8)

    w = max(64, min(MAX_KEYFRAME_DIM, int(size)))
    canvas = np.full((w, w, 3), np.array([11, 15, 24], dtype=np.uint8), dtype=np.uint8)
    scale = (w * 0.41)
    px = np.clip(np.round(rx * scale + (w * 0.5)).astype(np.int32), 1, w - 2)
    py = np.clip(np.round(-ry * scale + (w * 0.5)).astype(np.int32), 1, w - 2)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            canvas[py + dy, px + dx, 0] = r_col
            canvas[py + dy, px + dx, 1] = g_col
            canvas[py + dy, px + dx, 2] = b_col

    rec, _arr = _pil_image_to_png_record(Image.fromarray(canvas, mode="RGB"), index=0, timestamp_s=0.0)
    return rec


def build_media_summary(result: dict[str, Any]) -> str:
    """Build concise structured `[HELIX-MEDIA-INGEST ...]` text suitable for LLM understanding."""
    kind = str(result.get("kind") or "media")
    fname = str(result.get("filename") or "upload")
    dur = result.get("duration_s")
    lines = [f"[HELIX-MEDIA-INGEST kind={kind} filename={fname} duration_s={dur}]"]
    m3d = result.get("model_3d")
    if isinstance(m3d, dict):
        st = m3d.get("stats") if isinstance(m3d.get("stats"), dict) else m3d
        extents = st.get("extents") or []
        ext_str = "x".join(f"{float(x):.3f}" for x in extents[:3]) if len(extents) >= 3 else "n/a"
        lines.append(
            f"3D Asset ({st.get('source_format', m3d.get('format', '3d'))}): "
            f"vertices={st.get('vertex_count')}, faces={st.get('face_count')}, "
            f"points={st.get('point_count')}, extents={ext_str}, radius={st.get('bounding_radius')}, "
            f"area={st.get('surface_area')}, volume={st.get('abs_volume')}, "
            f"watertight={st.get('is_watertight')}, manifold={st.get('is_manifold_edges')}, "
            f"euler={st.get('euler_characteristic')}, gaussian_splats={st.get('has_gaussian_splats')}."
        )
    vid = result.get("video")
    if isinstance(vid, dict):
        ts_list = [f"{kf.get('timestamp_s', 0)}s" for kf in (vid.get("keyframes") or [])]
        lines.append(
            f"Video: {vid.get('width')}x{vid.get('height')} @ {vid.get('fps')} fps, "
            f"motion_score={vid.get('motion_score')}, extracted_keyframes={vid.get('frame_count')} ({', '.join(ts_list)})."
        )
    aud = result.get("audio")
    if isinstance(aud, dict) and aud.get("available"):
        bpm_str = f"{aud['estimated_bpm']} BPM (conf={aud.get('tempo_confidence')})" if aud.get("estimated_bpm") else "unpulsed/ambient"
        key_str = aud.get("estimated_key") or "unknown"
        chroma_str = ",".join(aud.get("chroma_top3") or [])
        lines.append(
            f"Audio/Music: {aud.get('sample_rate')}Hz {aud.get('channels')}ch, "
            f"tempo={bpm_str}, key={key_str} (top_notes={chroma_str or 'n/a'}), "
            f"loudness={aud.get('rms_db')} dBFS (peak={aud.get('peak_db')} dBFS, dyn={aud.get('dynamic_range_db')} dB), "
            f"timbre={aud.get('brightness')} (centroid={aud.get('spectral_centroid_hz')} Hz), stereo_width={aud.get('stereo_width')}."
        )
        if aud.get("transcript"):
            lines.append(f"Transcript ({aud.get('transcript_source')}): {str(aud['transcript'])[:2000]}")
    return "\n".join(lines)


def ingest_media_bytes(
    raw: bytes,
    *,
    filename: str | None = None,
    mime_type: str | None = None,
    kind: str | None = None,
    max_frames: int = 6,
    transcribe: bool = True,
    stt_url: str | None = None,
) -> dict[str, Any]:
    """Ingest raw audio/music, video, or 3D (.obj/.stl/.ply/.glb) bytes with ZERO `torch` import."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ValueError("Uploaded media bytes are empty")
    raw_b = bytes(raw)
    if len(raw_b) > MAX_INGEST_BYTES:
        raise ValueError(f"Media upload exceeds {MAX_INGEST_BYTES // (1024 * 1024)} MiB limit")

    safe_name = sanitize_filename(filename, default="upload.bin")
    det_kind, ext, det_mime = _detect_media_format(raw_b, safe_name, mime_type, kind)
    n_frames = max(1, min(MAX_KEYFRAMES, int(max_frames)))
    warnings: list[str] = []
    ffmpeg_used = False
    audio_info: dict[str, Any] | None = None
    video_info: dict[str, Any] | None = None
    model_3d_info: dict[str, Any] | None = None
    duration_s = 0.0
    extra_keyframes: list[dict[str, Any]] = []

    if det_kind == "model_3d":
        from .omni_3d_cortex import parse_3d_bytes  # noqa: PLC0415 (strictly zero-torch!)

        asset = parse_3d_bytes(
            raw_b,
            filename=safe_name,
            format_hint=ext.lstrip("."),
            num_sample_points=1024,
        )
        stats_d = asset.stats.to_dict()
        preview_rec = _render_3d_preview_record(asset.points_normals, size=256)
        if preview_rec is not None:
            extra_keyframes.append(preview_rec)
        model_3d_info = {
            "format": asset.stats.source_format,
            "stats": stats_d,
            "normalization": dict(asset.normalization),
            "sample_points_count": int(asset.points_normals.shape[0]),
            "has_mesh": asset.mesh is not None,
            "has_splats": asset.splats is not None,
            "preview_data_uri": preview_rec["data_uri"] if preview_rec else None,
        }
    elif det_kind == "audio":
        wav_bytes = raw_b
        total_dur_hint: float | None = None
        if ext != ".wav":
            ffmpeg_bin = _find_ffmpeg()
            if not ffmpeg_bin:
                raise ValueError(
                    f"ffmpeg is not installed on this host; upload .wav for zero-dependency audio or install ffmpeg for {ext}."
                )
            ffmpeg_used = True
            with tempfile.TemporaryDirectory(prefix="helix_ingest_") as td:
                td_p = Path(td)
                in_p = td_p / f"input{ext}"
                out_wav = td_p / "audio.wav"
                in_p.write_bytes(raw_b)
                meta = _probe_ffmpeg_metadata(ffmpeg_bin, in_p)
                if meta["duration_s"] is not None:
                    total_dur_hint = float(meta["duration_s"])
                    if total_dur_hint > MAX_INGEST_DURATION_S:
                        raise ValueError(f"Audio duration {total_dur_hint:.1f}s exceeds {int(MAX_INGEST_DURATION_S)}s limit")
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-t", str(int(MAX_ANALYSIS_WINDOW_S)),
                        "-i", str(in_p),
                        "-vn", "-ac", "2", "-ar", "16000", "-f", "wav",
                        str(out_wav),
                    ],
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=FFMPEG_TIMEOUT_S,
                    check=False,
                )
                if proc.returncode != 0 or not out_wav.is_file():
                    raise ValueError(f"Could not decode audio stream from {ext}: {(proc.stderr or '').strip()[:200]}")
                wav_bytes = out_wav.read_bytes()

        pcm, sr = decode_wav_bytes_to_pcm(wav_bytes)
        audio_info = analyze_audio_pcm(pcm, sr, total_duration_s=total_dur_hint)
        if transcribe:
            tr_text, tr_src = _try_whisper_transcribe(pcm, sr, stt_url=stt_url)
        else:
            tr_text, tr_src = None, "disabled"
        audio_info["transcript"] = tr_text
        audio_info["transcript_source"] = tr_src
        duration_s = float(audio_info["duration_s"])
    else:
        if ext == ".gif":
            video_info = _ingest_gif_video(raw_b, max_frames=n_frames)
            audio_info = None
            duration_s = float(video_info["duration_s"])
        else:
            ffmpeg_used = True
            video_info, audio_info, warnings = _ingest_ffmpeg_video(
                raw_b, ext, max_frames=n_frames, transcribe=transcribe, stt_url=stt_url
            )
            duration_s = float(video_info["duration_s"])

    keyframes_list = list((video_info or {}).get("keyframes") or []) + extra_keyframes
    chat_images = [kf["data_uri"] for kf in keyframes_list]
    keyframes_b64 = [kf["base64"] for kf in keyframes_list]

    result: dict[str, Any] = {
        "ok": True,
        "kind": det_kind,
        "filename": safe_name,
        "mime_type": det_mime,
        "bytes": len(raw_b),
        "duration_s": round(duration_s, 3),
        "audio": audio_info,
        "video": video_info,
        "model_3d": model_3d_info,
        "chat_images": chat_images,
        "keyframes_base64": keyframes_b64,
        "ffmpeg_used": ffmpeg_used,
        "warnings": warnings,
    }
    summary = build_media_summary(result)
    result["summary"] = summary
    result["prompt_context"] = summary
    return result


def ingest_media_base64(
    data_base64: str,
    *,
    filename: str | None = None,
    mime_type: str | None = None,
    kind: str | None = None,
    max_frames: int = 6,
    transcribe: bool = True,
    stt_url: str | None = None,
) -> dict[str, Any]:
    """Decode base64/data-URI payload and run full zero-torch music/audio/video ingestion."""
    raw, mime_hint = decode_base64_payload(data_base64, max_bytes=MAX_INGEST_BYTES)
    return ingest_media_bytes(
        raw,
        filename=filename,
        mime_type=mime_type or mime_hint,
        kind=kind,
        max_frames=max_frames,
        transcribe=transcribe,
        stt_url=stt_url,
    )


def validate_chat_media_items(media_items: Any) -> tuple[str, list[dict[str, Any]]]:
    """Validate `payload["media"]` on `/api/chat-stream` & `/api/chat` cleanly with ZERO `torch` import.

    Returns `(suffix_context_text, openai_image_url_parts)` bounded to at most 4 items, 8 total keyframes,
    and 4 MiB total decoded keyframe bytes.
    """
    from .vision import image_payload  # noqa: PLC0415

    if not isinstance(media_items, list) or not 1 <= len(media_items) <= MAX_CHAT_MEDIA_ITEMS:
        raise ValueError(f"media must be a list of 1..{MAX_CHAT_MEDIA_ITEMS} ingested media items")

    summaries: list[str] = []
    image_parts: list[dict[str, Any]] = []
    remaining_bytes = MAX_CHAT_MEDIA_IMAGE_BYTES

    for item in media_items:
        if not isinstance(item, dict):
            raise ValueError("Each media item must be a JSON object")
        summary = str(item.get("summary") or item.get("prompt_context") or "").strip()
        if not summary:
            summary = build_media_summary(item)
        summaries.append(summary[:4000])

        # Collect keyframes from `keyframes_base64`, `chat_images`, or `video.keyframes`
        raw_frames: list[str] = []
        if isinstance(item.get("keyframes_base64"), list):
            raw_frames = [str(x) for x in item["keyframes_base64"] if isinstance(x, str)]
        elif isinstance(item.get("chat_images"), list):
            raw_frames = [str(x) for x in item["chat_images"] if isinstance(x, str)]
        elif isinstance(item.get("video"), dict) and isinstance(item["video"].get("keyframes"), list):
            for kf in item["video"]["keyframes"]:
                if isinstance(kf, dict) and isinstance(kf.get("data_uri") or kf.get("base64"), str):
                    raw_frames.append(str(kf.get("data_uri") or kf.get("base64")))

        for enc in raw_frames:
            if len(image_parts) >= MAX_CHAT_MEDIA_IMAGES:
                break
            b64_part = enc.split(",", 1)[1] if enc.startswith("data:") and "," in enc else enc
            if len(b64_part) > 4 * ((remaining_bytes + 2) // 3) + 64:
                raise ValueError("Video keyframe attachments exceed 4 MiB total")
            try:
                img_bytes = base64.b64decode(b64_part.strip(), validate=True)
                if len(img_bytes) > remaining_bytes:
                    raise ValueError("Video keyframe attachments exceed 4 MiB total")
                image_parts.append(image_payload(img_bytes, "")[0])
            except Exception as exc:
                raise ValueError(f"Invalid video keyframe attachment: {exc}") from None
            remaining_bytes -= len(img_bytes)

    return "\n\n".join(summaries), image_parts
