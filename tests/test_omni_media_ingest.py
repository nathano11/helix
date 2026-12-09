"""Comprehensive E2E & Unit Suite for HELIX Native Music & Video Ingestion ("Listen & Watch").

Verifies:
  1. Zero-dependency pure-Python stereo WAV musical DSP (BPM, Krumhansl-Schmuckler key,
     chroma top-3, RMS/peak/dynamic range dBFS, centroid/brightness, stereo width).
  2. Zero-dependency Pillow animated GIF video ingestion (bounded PNG keyframes, motion score).
  3. Real `ffmpeg` MP4 (with embedded stereo soundtrack!) & MP3 round-trip when `ffmpeg` is present.
  4. Exact Spark Whisper `:18030` wire contract (raw 16 kHz mono `s16le` PCM, NO RIFF header!)
     plus honest offline fallback (`transcript_source="unavailable"`).
  5. Strict security caps: 16 MiB raw limit, filename path-traversal sanitization, invalid
     base64/magic rejection, `/api/job` > 8 MiB still 413 while `/api/omni/ingest` allows > 8 MiB.
  6. Fresh-subprocess ZERO-`torch` guarantee on `/api/chat-features`, `/api/omni/ingest`, and
     `/api/chat-stream` with `payload["media"]`.
  7. ONE-Linked-Brain connected trainable perception weights inside `UnifiedOmniBrainModel`
     (`NativeVideoTemporalEncoder` + `NativeMusicPerceptionEncoder`): linked gradients across
     `vision_encoder`, `video_encoder`, `audio_encoder`, `music_encoder`, shared `backbone`,
     `cortex`, `contrastive_proj`, closed-loop self-watching cycle gradients, 4M context storage,
     and strict + legacy-compat BF16/NVFP4 checkpoint save/reload!
  8. Full `ServiceApp` (`/api/omni/ingest`, `/api/chat`, `/api/chat-stream`, `/api/omni/chat`)
     with 100% KV-cache system-prefix invariance AND `OmniGatewayHandler` HTTP E2E!
"""
from __future__ import annotations

import base64
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file, save_file

from qwen_learning.omni_harness import (
    OmniHarnessOrchestrator,
    _CorticalServingBackbone,
    create_omni_http_handler,
)
from qwen_learning.omni_media_ingest import (
    MAX_INGEST_BYTES,
    ingest_media_base64,
    ingest_media_bytes,
    pcm_to_whisper_s16le,
    sanitize_filename,
    validate_chat_media_items,
)
from qwen_learning.service import MAX_BODY_BYTES, ServiceApp
from qwen_learning.unified_omni_model import (
    MUSIC_KEY_NAMES_24,
    UnifiedOmniBrainModel,
    UnifiedOmniConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synth_stereo_music_wav(
    *,
    duration_s: float = 4.0,
    sr: int = 16000,
    bpm: float = 120.0,
    freqs_l: tuple[float, ...] = (220.0, 261.6256, 329.6276),  # A3-C4-E4 (A minor)
    freqs_r: tuple[float, ...] = (220.0, 329.6276, 440.0),     # A3-E4-A4 (stereo width!)
) -> bytes:
    """Synthesize a clean stereo beat-pulsed musical WAV track with known BPM & A-minor key."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_hz = bpm / 60.0
    beat_phase = (t * beat_hz) % 1.0
    # Crisp percussive beat attack + exponential decay so spectral flux locks tightly on BPM
    env = 0.15 + 0.85 * np.exp(-beat_phase * 7.5)
    left = sum(np.sin(2.0 * math.pi * f * t) for f in freqs_l) / max(1, len(freqs_l))
    right = sum(np.sin(2.0 * math.pi * f * t + 0.4) for f in freqs_r) / max(1, len(freqs_r))
    # Add short broadband transient click on each beat onset
    click = np.where(beat_phase < 0.03, np.sin(2.0 * math.pi * 1200.0 * t) * 0.35, 0.0)
    l_sig = np.clip((left * env + click) * 0.65, -0.98, 0.98)
    r_sig = np.clip((right * env - 0.5 * click) * 0.65, -0.98, 0.98)
    interleaved = np.empty(n * 2, dtype=np.int16)
    interleaved[0::2] = np.round(l_sig * 32767.0).astype(np.int16)
    interleaved[1::2] = np.round(r_sig * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return buf.getvalue()


def _synth_animated_gif(*, width: int = 96, height: int = 64, n_frames: int = 8, duration_ms: int = 120) -> bytes:
    """Synthesize a real animated GIF89a with a bright moving square across frames."""
    frames: list[Image.Image] = []
    for i in range(n_frames):
        im = Image.new("RGB", (width, height), (18 + i * 8, 24, 48 + i * 10))
        dr = ImageDraw.Draw(im)
        x0 = 6 + i * 8
        y0 = 12 + (i % 3) * 10
        dr.rectangle([x0, y0, x0 + 22, y0 + 22], fill=(245, 190 - i * 15, 40 + i * 20))
        frames.append(im)
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return buf.getvalue()


class _CaptureClient:
    """Fake inference client that records the exact `messages` list for KV-prefix invariance checks."""

    model = "test-model"
    base_url = "http://127.0.0.1:8091"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def chat(self, messages, **kwargs):
        self.calls.append({"mode": "chat", "messages": messages, "kwargs": kwargs})
        return {"choices": [{"message": {"role": "assistant", "content": "heard and watched"}}], "usage": {}}

    def chat_stream(self, messages, **kwargs):
        self.calls.append({"mode": "stream", "messages": messages, "kwargs": kwargs})
        yield {"delta": "heard and watched", "finish_reason": "stop", "usage": None, "stream_used": True}


class _TinyTrainableBackbone(torch.nn.Module):
    """Minimal trainable backbone proving real linked gradients flow across ALL perception lobes + backbone."""

    def __init__(self, d_model: int = 128, vocab_size: int = 256) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": int(d_model), "vocab_size": int(vocab_size)})()
        self.embed_tokens = torch.nn.Embedding(int(vocab_size), int(d_model))
        self.proj = torch.nn.Linear(int(d_model), int(d_model))

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.embed_tokens

    def forward(self, *, inputs_embeds: torch.Tensor, attention_mask=None, labels=None):
        h = torch.nn.functional.silu(self.proj(inputs_embeds)) + inputs_embeds
        return {"hidden_states": h, "logits": None, "loss": None}


def _make_service_app(tmp_path: Path, client: _CaptureClient) -> ServiceApp:
    tmp_path.mkdir(parents=True, exist_ok=True)
    wf = type("Workflow", (), {})()
    wf.client = client
    wf.state_dir = str(tmp_path)
    wf.learner = type("Learner", (), {"snapshot": lambda self: {"version": 0, "weights": {}}})()
    wf.run_job = lambda job, **kw: {"receipt": {"status": "verified"}}
    return ServiceApp(wf, token="test-secret-token")


def _call_json(app: ServiceApp, method: str, path: str, body: dict | bytes | None = None, headers: dict | None = None):
    raw = body if isinstance(body, (bytes, bytearray)) else (json.dumps(body).encode("utf-8") if body is not None else b"")
    hdrs = headers if headers is not None else {
        "Host": "127.0.0.1:8092",
        "Content-Type": "application/json",
        "X-Qwen-Token": "test-secret-token",
    }
    status, _ctype, resp = app.handle(method, path, hdrs, raw)
    if isinstance(resp, (bytes, bytearray)):
        return status, json.loads(resp.decode("utf-8"))
    return status, resp


def test_wav_music_ingestion_dsp_bpm_key_stereo_and_summary() -> None:
    wav_bytes = _synth_stereo_music_wav(duration_s=4.0, sr=16000, bpm=120.0)
    data_uri = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")

    res = ingest_media_base64(data_uri, filename="demo_groove.wav", transcribe=False)
    assert res["ok"] is True
    assert res["kind"] == "audio"
    assert res["filename"] == "demo_groove.wav"
    assert res["mime_type"] == "audio/wav"
    assert res["ffmpeg_used"] is False
    assert res["bytes"] == len(wav_bytes)
    assert 3.9 <= res["duration_s"] <= 4.1
    assert res["video"] is None
    assert res["chat_images"] == []
    assert res["keyframes_base64"] == []

    aud = res["audio"]
    assert aud["available"] is True
    assert aud["sample_rate"] == 16000
    assert aud["channels"] == 2
    assert aud["stereo_width"] > 0.05
    assert aud["rms_db"] > -30.0 and aud["peak_db"] <= 0.1
    assert aud["spectral_centroid_hz"] > 100.0
    assert aud["brightness"] in {"dark", "warm", "balanced", "bright"}
    assert aud["estimated_bpm"] is not None
    assert abs(float(aud["estimated_bpm"]) - 120.0) <= 6.0, f"Unexpected BPM: {aud['estimated_bpm']}"
    assert aud["estimated_key"] in {"A minor", "C major", "E minor"}, f"Unexpected key: {aud['estimated_key']}"
    assert "A" in aud["chroma_top3"]
    assert aud["transcript"] is None and aud["transcript_source"] == "disabled"
    assert "[HELIX-MEDIA-INGEST kind=audio filename=demo_groove.wav" in res["summary"]
    assert res["summary"] == res["prompt_context"]


def test_gif_video_ingestion_keyframes_motion_and_zero_ffmpeg() -> None:
    gif_bytes = _synth_animated_gif(width=96, height=64, n_frames=8, duration_ms=120)
    b64 = base64.b64encode(gif_bytes).decode("ascii")

    res = ingest_media_base64(b64, filename="moving_box.gif", max_frames=4, transcribe=False)
    assert res["ok"] is True
    assert res["kind"] == "video"
    assert res["mime_type"] == "image/gif"
    assert res["ffmpeg_used"] is False
    assert res["audio"] is None

    vid = res["video"]
    assert vid["width"] == 96 and vid["height"] == 64
    assert vid["frame_count"] == 4
    assert vid["motion_score"] > 0.02
    assert len(res["chat_images"]) == 4
    assert len(res["keyframes_base64"]) == 4
    for kf in vid["keyframes"]:
        assert kf["mime_type"] == "image/png"
        assert kf["width"] <= 384 and kf["height"] <= 384
        raw_png = base64.b64decode(kf["base64"])
        assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")
    assert "[HELIX-MEDIA-INGEST kind=video filename=moving_box.gif" in res["summary"]


def test_ffmpeg_mp4_with_soundtrack_and_mp3_round_trip(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed on this host")

    mp4_path = tmp_path / "clip.mp4"
    proc_mp4 = subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=2.0",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2.0",
            "-c:v", "mpeg4", "-c:a", "aac", "-shortest",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc_mp4.returncode == 0 and mp4_path.is_file(), proc_mp4.stderr

    res_v = ingest_media_bytes(mp4_path.read_bytes(), filename="clip.mp4", max_frames=3, transcribe=False)
    assert res_v["ok"] is True
    assert res_v["kind"] == "video"
    assert res_v["ffmpeg_used"] is True
    assert res_v["video"]["frame_count"] >= 2
    assert res_v["video"]["motion_score"] > 0.0
    assert res_v["audio"] is not None and res_v["audio"]["available"] is True
    assert res_v["audio"]["duration_s"] >= 1.5
    assert "Audio/Music:" in res_v["summary"] and "Video:" in res_v["summary"]

    mp3_path = tmp_path / "song.mp3"
    wav_tmp = tmp_path / "src.wav"
    wav_tmp.write_bytes(_synth_stereo_music_wav(duration_s=2.0, sr=16000, bpm=120.0))
    proc_mp3 = subprocess.run(
        [
            ffmpeg_bin, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(wav_tmp), "-c:a", "libmp3lame", "-b:a", "96k",
            str(mp3_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if proc_mp3.returncode == 0 and mp3_path.is_file():
        res_a = ingest_media_bytes(mp3_path.read_bytes(), filename="song.mp3", transcribe=False)
        assert res_a["ok"] is True
        assert res_a["kind"] == "audio"
        assert res_a["ffmpeg_used"] is True
        assert res_a["audio"]["available"] is True
        assert res_a["audio"]["duration_s"] >= 1.8


def test_whisper_raw_s16le_16khz_mono_wire_contract_and_offline_fallback() -> None:
    """Verify exact Spark ~/wyze/whisper_server.py contract: raw 16 kHz mono s16le PCM (NO WAV header!)."""
    received: dict = {}

    class _MockWhisper(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            received["path"] = self.path
            received["content_type"] = self.headers.get("Content-Type")
            received["body"] = self.rfile.read(length)
            resp = json.dumps({"ok": True, "text": "hello helix music test", "elapsed_ms": 12}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockWhisper)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Feed a 44.1 kHz stereo 1.5s WAV -> must be resampled to 16 kHz mono raw s16le (no RIFF!)
        wav_44k = _synth_stereo_music_wav(duration_s=1.5, sr=44100, bpm=120.0)
        res = ingest_media_bytes(
            wav_44k,
            filename="hi_res.wav",
            transcribe=True,
            stt_url=f"http://127.0.0.1:{port}",
        )
        assert received["path"] == "/transcribe"
        assert received["content_type"] == "application/octet-stream"
        body = received["body"]
        assert not body.startswith(b"RIFF"), "Whisper :18030 expects raw s16le PCM, NOT a WAV RIFF container!"
        assert len(body) % 2 == 0
        expected_bytes = int(round(1.5 * 16000)) * 2
        assert abs(len(body) - expected_bytes) <= 64
        assert res["audio"]["transcript"] == "hello helix music test"
        assert res["audio"]["transcript_source"] == "whisper"
        assert "hello helix music test" in res["summary"]
    finally:
        srv.shutdown()
        srv.server_close()

    # Offline/unreachable Whisper endpoint must abstain honestly without raising
    res_off = ingest_media_bytes(
        _synth_stereo_music_wav(duration_s=0.8, sr=16000),
        filename="offline.wav",
        transcribe=True,
        stt_url="http://127.0.0.1:1",
    )
    assert res_off["ok"] is True
    assert res_off["audio"]["transcript"] is None
    assert res_off["audio"]["transcript_source"] == "unavailable"

    # Direct helper cap check (60s max -> 16000 * 60 * 2 = 1,920,000 bytes)
    long_pcm = np.zeros((2, 16000 * 65), dtype=np.float32)
    s16 = pcm_to_whisper_s16le(long_pcm, 16000, max_seconds=60.0)
    assert len(s16) == 16000 * 60 * 2


def test_media_ingest_security_size_caps_sanitization_and_rejection() -> None:
    assert ".." not in sanitize_filename("../../../etc/passwd.wav")
    assert "/" not in sanitize_filename("foo/bar\\baz.mp3")
    assert "\\" not in sanitize_filename("C:\\Windows\\system32\\cmd.wav")
    assert sanitize_filename("..") == "upload.bin"

    with pytest.raises(ValueError, match="non-empty"):
        ingest_media_base64("")
    with pytest.raises(ValueError, match="Invalid base64"):
        ingest_media_base64("!!!not-base64!!!")
    with pytest.raises(ValueError, match="Unsupported media format"):
        ingest_media_bytes(b"definitely not audio or video", filename="mystery.txt")
    with pytest.raises(ValueError, match="16 MiB"):
        ingest_media_bytes(b"0" * (MAX_INGEST_BYTES + 1), filename="huge.wav")

    # Chat media validation bounds
    with pytest.raises(ValueError, match="1..4"):
        validate_chat_media_items([])
    with pytest.raises(ValueError, match="1..4"):
        validate_chat_media_items([{"kind": "audio"}] * 5)
    with pytest.raises(ValueError, match="Invalid video keyframe"):
        validate_chat_media_items([{"kind": "video", "keyframes_base64": ["not-valid-base64!!!"]}])


def test_media_ingest_and_chat_stream_are_strictly_zero_torch(tmp_path: Path) -> None:
    """Fresh-subprocess proof: /api/chat-features, /api/omni/ingest, and /api/chat-stream+media NEVER import torch!"""
    wav_b64 = base64.b64encode(_synth_stereo_music_wav(duration_s=1.0, sr=16000)).decode("ascii")
    gif_b64 = base64.b64encode(_synth_animated_gif(width=64, height=48, n_frames=4)).decode("ascii")
    payload_file = tmp_path / "payloads.json"
    payload_file.write_text(json.dumps({"wav_b64": wav_b64, "gif_b64": gif_b64}), encoding="utf-8")

    probe = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from qwen_learning.service import ServiceApp

class _FakeClient:
    model = "test-model"
    base_url = "http://127.0.0.1:8091"
    def chat(self, messages, **kwargs):
        return {{"choices": [{{"message": {{"role": "assistant", "content": "ok"}}}}], "usage": {{}}}}
    def chat_stream(self, messages, **kwargs):
        yield {{"delta": "ok", "finish_reason": "stop", "usage": None, "stream_used": True}}

state_d = Path({str(tmp_path / "state")!r})
state_d.mkdir(parents=True, exist_ok=True)
data = json.loads(Path({str(payload_file)!r}).read_text(encoding="utf-8"))
wf = type("Workflow", (), {{}})()
wf.client = _FakeClient()
wf.state_dir = str(state_d)
wf.learner = type("Learner", (), {{"snapshot": lambda self: {{"version": 0, "weights": {{}}}}}})()
app = ServiceApp(wf, token="tok")
hdrs = {{"Host": "127.0.0.1:8092", "Content-Type": "application/json", "X-Qwen-Token": "tok"}}

feat = app._chat_features()
assert feat["media_ingest"] is True and feat["media_ingest_max_bytes"] == 16 * 1024 * 1024

c1, _ct, raw1 = app.handle("POST", "/api/omni/ingest", hdrs, json.dumps({{"filename": "t.wav", "data_base64": data["wav_b64"], "transcribe": False}}).encode())
r_wav = json.loads(raw1.decode("utf-8"))
assert c1 == 200 and r_wav["ok"] is True and r_wav["kind"] == "audio"

c2, _ct, raw2 = app.handle("POST", "/api/omni/ingest", hdrs, json.dumps({{"filename": "v.gif", "data_base64": data["gif_b64"], "max_frames": 3, "transcribe": False}}).encode())
r_gif = json.loads(raw2.decode("utf-8"))
assert c2 == 200 and r_gif["ok"] is True and r_gif["kind"] == "video" and len(r_gif["keyframes_base64"]) == 3

c3, _ct, stream = app.handle("POST", "/api/chat-stream", hdrs, json.dumps({{"messages": [{{"role": "user", "content": "Analyze these"}}], "media": [r_wav, r_gif]}}).encode())
assert c3 == 200
chunks = [c.decode("utf-8", errors="ignore") if isinstance(c, (bytes, bytearray)) else str(c) for c in stream]
assert any("ok" in ch for ch in chunks)
assert "torch" not in sys.modules, "torch was imported on browser chat/ingest hot path!"
print("ZERO_TORCH_MEDIA_INGEST_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_TORCH_MEDIA_INGEST_OK" in proc.stdout


def test_unified_omni_connected_video_and_music_perception_weights_and_cycle_loss(tmp_path: Path) -> None:
    """Prove watching video & listening to stereo music are REAL connected trainable weights inside ONE brain!"""
    torch.manual_seed(20261209)
    bb = _TinyTrainableBackbone(d_model=128, vocab_size=256)
    cfg = UnifiedOmniConfig(
        backbone_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        backbone_model_name="Qwen/Qwen2.5-1.5B-Instruct",
        backbone_revision="test-wave2b",
        d_model=128,
        image_size=32,
        patch_size=16,
        video_default_frames=6,
        audio_out_frames=16,
        music_out_frames=24,
        spatial_num_points=16,
        max_context_tokens=4_194_304,
    )
    model = UnifiedOmniBrainModel(bb, cfg)
    model.init_4m_cache()

    vf = torch.rand(1, 5, 3, 32, 32)
    stereo_pcm = torch.randn(1, 2, 4800) * 0.25
    ids = torch.tensor([[5, 11, 29, 43]], dtype=torch.long)

    perc = model.perceive_media(
        video_frames=vf,
        audio_pcm=stereo_pcm,
        input_ids=ids,
        remember_in_4m=True,
        start_pos=4096,
    )
    assert perc["ok"] is True and perc["single_linked_brain"] is True
    assert perc["video_frames_encoded"] == 5
    assert perc["audio_samples_encoded"] == 4800
    assert {"video", "audio", "music", "text"}.issubset(set(perc["modality_spans"].keys()))
    assert perc["context_4m_stored"]["start_pos"] == 4096
    assert perc["context_4m_stored"]["appended_tokens"] > 0

    vd = perc["video_neural_dynamics"]
    assert vd is not None
    assert all(0.0 <= float(vd[k]) <= 1.0 for k in ("motion_intensity", "scene_change_rate", "temporal_smoothness", "brightness_flux"))

    mp = perc["music_neural_perception"]
    assert mp is not None
    assert 40.0 <= float(mp["predicted_bpm"]) <= 220.0
    assert mp["predicted_key"] in MUSIC_KEY_NAMES_24
    assert len(mp["predicted_chroma_top3"]) == 3

    # Prove ONE linked gradient graph backprops through EVERY sensory & backbone module simultaneously!
    mus_t = perc["music_perception_tensors"]
    loss = (
        perc["pooled_hidden"].pow(2).mean()
        + perc["joint_embed"].pow(2).mean()
        + perc["route"]["lobe_logits"].pow(2).mean()
        + perc["video_dynamics_tensor"].pow(2).mean()
        + mus_t["bpm"].pow(2).mean() * 1e-4
        + mus_t["key_logits"].pow(2).mean()
        + mus_t["chroma_logits"].pow(2).mean()
        + mus_t["dynamics"].pow(2).mean()
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    for name, mod in (
        ("vision_encoder", model.vision_encoder),
        ("video_encoder", model.video_encoder),
        ("audio_encoder", model.audio_encoder),
        ("music_encoder", model.music_encoder),
        ("backbone.embed_tokens", model.backbone.embed_tokens),
        ("backbone.proj", model.backbone.proj),
        ("cortex.thalamus", model.cortex.thalamus),
        ("contrastive_proj", model.contrastive_proj),
    ):
        g_sum = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert g_sum > 0.0, f"Connected lobe {name} received zero gradient!"

    # Closed-loop cycle test: brain generates a video with video_decoder and WATCHES its own video!
    model.zero_grad(set_to_none=True)
    h_seed = torch.randn(1, 128, requires_grad=True)
    dream_vid = model.video_decoder(h_seed, num_frames=4, motion=0.5)
    watched = model.perceive_media(video_frames=dream_vid)
    cycle_loss = watched["joint_embed"].pow(2).mean() + watched["video_dynamics_tensor"].pow(2).mean()
    cycle_loss.backward()
    assert h_seed.grad is not None and float(h_seed.grad.abs().sum().item()) > 0.0
    assert sum(float(p.grad.abs().sum().item()) for p in model.video_decoder.parameters() if p.grad is not None) > 0.0
    assert sum(float(p.grad.abs().sum().item()) for p in model.video_encoder.parameters() if p.grad is not None) > 0.0

    # Checkpoint save & strict reload (BF16 + Blackwell NVFP4) + backward-compat legacy load!
    ckpt_dir = tmp_path / "unified_ckpt"
    model.save_unified_checkpoint(ckpt_dir, include_full_backbone=True, export_nvfp4_cortical=True)
    reloaded = UnifiedOmniBrainModel.load_unified_checkpoint(
        ckpt_dir, _TinyTrainableBackbone(d_model=128, vocab_size=256), load_full_weights=True
    )
    assert torch.allclose(
        model.video_encoder.motion_proj.weight.detach().float(),
        reloaded.video_encoder.motion_proj.weight.detach().float(),
        atol=2e-2,
    )
    assert torch.allclose(
        model.music_encoder.bpm_head.weight.detach().float(),
        reloaded.music_encoder.bpm_head.weight.detach().float(),
        atol=2e-2,
    )

    # Strip video_encoder.* and music_encoder.* to prove legacy checkpoints still load cleanly!
    legacy_dir = tmp_path / "legacy_ckpt"
    legacy_dir.mkdir()
    (legacy_dir / "unified_omni_config.json").write_text((ckpt_dir / "unified_omni_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    sd_cort = load_file(str(ckpt_dir / "omni_cortical_modules_bf16.safetensors"))
    sd_legacy = {k: v for k, v in sd_cort.items() if not k.startswith(("video_encoder.", "music_encoder."))}
    save_file(sd_legacy, str(legacy_dir / "omni_cortical_modules_bf16.safetensors"))
    reloaded_legacy = UnifiedOmniBrainModel.load_unified_checkpoint(
        legacy_dir, _CorticalServingBackbone(d_model=128, vocab_size=256), load_full_weights=False
    )
    assert reloaded_legacy.cfg.d_model == 128


def test_service_and_omni_gateway_media_ingest_e2e_and_kv_prefix_invariance(tmp_path: Path) -> None:
    client = _CaptureClient()
    app = _make_service_app(tmp_path / "svc", client)
    hdrs = {
        "Host": "127.0.0.1:8092",
        "Content-Type": "application/json",
        "X-Qwen-Token": "test-secret-token",
    }

    # 1. Auth enforcement on /api/omni/ingest
    wav_b64 = base64.b64encode(_synth_stereo_music_wav(duration_s=1.2, sr=16000)).decode("ascii")
    gif_b64 = base64.b64encode(_synth_animated_gif(width=64, height=48, n_frames=5)).decode("ascii")
    code_unauth, _ = _call_json(
        app,
        "POST",
        "/api/omni/ingest",
        {"data_base64": wav_b64},
        headers={"Host": "127.0.0.1:8092", "Content-Type": "application/json"},
    )
    assert code_unauth in (401, 403)

    # 2. /api/job still enforces 8 MiB MAX_BODY_BYTES, while /api/omni/ingest allows > 8 MiB (up to 24 MiB)
    code_413, _ = _call_json(app, "POST", "/api/job", b"x" * (MAX_BODY_BYTES + 64), headers=hdrs)
    assert code_413 == 413
    # An 8.5 MiB JSON body to /api/omni/ingest passes body-size gate (hits media validation cleanly, NOT 413!)
    big_json = b'{"data_base64":"' + b"A" * (MAX_BODY_BYTES + 1024) + b'"}'
    code_ing_big, _ = _call_json(app, "POST", "/api/omni/ingest", big_json, headers=hdrs)
    assert code_ing_big != 413

    # 2b. Truncated/corrupt GIF upload must return HTTP 400 (never HTTP 500!)
    trunc_gif_b64 = base64.b64encode(b"GIF89a\x10\x00\x10\x00\x80\x00\x00\xff").decode("ascii")
    code_bad_gif, bad_gif_body = _call_json(
        app,
        "POST",
        "/api/omni/ingest",
        {"filename": "broken.gif", "data_base64": trunc_gif_b64, "transcribe": False},
        headers=hdrs,
    )
    assert code_bad_gif == 400 and "error" in bad_gif_body

    # 3. Real WAV + GIF ingest via ServiceApp
    c_w, r_w = _call_json(
        app,
        "POST",
        "/api/omni/ingest",
        {"filename": "beat.wav", "data_base64": wav_b64, "transcribe": False},
        headers=hdrs,
    )
    assert c_w == 200 and r_w["ok"] is True and r_w["kind"] == "audio" and r_w["user"]
    c_g, r_g = _call_json(
        app,
        "POST",
        "/api/omni/ingest",
        {"filename": "anim.gif", "data_base64": gif_b64, "max_frames": 3, "transcribe": False},
        headers=hdrs,
    )
    assert c_g == 200 and r_g["ok"] is True and r_g["kind"] == "video" and len(r_g["keyframes_base64"]) == 3

    # 4. KV-cache system-prefix invariance across plain chat-stream, audio-attached, and video-attached!
    c_plain, s_plain = _call_json(
        app,
        "POST",
        "/api/chat-stream",
        {"messages": [{"role": "user", "content": "Hello"}]},
        headers=hdrs,
    )
    assert c_plain == 200
    list(s_plain)
    c_aud, s_aud = _call_json(
        app,
        "POST",
        "/api/chat-stream",
        {"messages": [{"role": "user", "content": "What key is this track?"}], "media": [r_w]},
        headers=hdrs,
    )
    assert c_aud == 200
    list(s_aud)
    c_vid, s_vid = _call_json(
        app,
        "POST",
        "/api/chat-stream",
        {"messages": [{"role": "user", "content": "Describe this clip"}], "media": [r_g]},
        headers=hdrs,
    )
    assert c_vid == 200
    list(s_vid)

    assert len(client.calls) == 3
    m_plain, m_aud, m_vid = [c["messages"] for c in client.calls]
    # System prompt prefix must be 100% BYTE-IDENTICAL across all 3 turns!
    assert m_plain[0]["role"] == "system"
    assert m_plain[0] == m_aud[0] == m_vid[0]
    assert "[HELIX-MEDIA-INGEST kind=audio" in m_aud[-1]["content"]
    assert isinstance(m_vid[-1]["content"], list)
    assert m_vid[-1]["content"][0]["type"] == "text"
    assert "[HELIX-MEDIA-INGEST kind=video" in m_vid[-1]["content"][0]["text"]
    img_parts = [p for p in m_vid[-1]["content"] if p.get("type") == "image_url"]
    assert len(img_parts) == 3

    # 4b. Non-streaming /api/chat with audio attachment also injects suffix summary
    c_chat, _ = _call_json(
        app,
        "POST",
        "/api/chat",
        {"messages": [{"role": "user", "content": "Listen"}], "media": [r_w]},
        headers=hdrs,
    )
    assert c_chat == 200
    assert "[HELIX-MEDIA-INGEST kind=audio" in client.calls[-1]["messages"][-1]["content"]

    # 5. /api/omni/chat with `media` also injects suffix summary + video keyframes cleanly
    c_oc, r_oc = _call_json(
        app,
        "POST",
        "/api/omni/chat",
        {"messages": [{"role": "user", "content": "Watch this"}], "media": [r_g]},
        headers=hdrs,
    )
    assert c_oc == 200 and r_oc["ok"] is True
    m_omni = client.calls[-1]["messages"]
    assert isinstance(m_omni[-1]["content"], list)
    assert any(p.get("type") == "image_url" for p in m_omni[-1]["content"])

    # 6. Standalone OmniGatewayHandler + ONE-linked-brain perception (`perceive_with_brain=True`)!
    ckpt_dir = tmp_path / "gw_state" / "unified-omni-brain"
    bb = _CorticalServingBackbone(d_model=128, vocab_size=256)
    UnifiedOmniBrainModel(bb, UnifiedOmniConfig(d_model=128, image_size=32, patch_size=16)).save_unified_checkpoint(
        ckpt_dir, include_full_backbone=False, export_nvfp4_cortical=False
    )
    orch = OmniHarnessOrchestrator(tmp_path / "gw_state", checkpoint_dir=ckpt_dir)
    brain_res = orch.ingest_media(wav_b64, filename="beat.wav", transcribe=False, perceive_with_brain=True)
    assert brain_res["ok"] is True
    assert brain_res["omni_brain_perception"]["single_linked_brain"] is True
    assert brain_res["omni_brain_perception"]["music_neural_perception"]["predicted_key"] in MUSIC_KEY_NAMES_24
    assert brain_res["omni_brain_perception"]["context_4m_stored"]["appended_tokens"] > 0

    handler = create_omni_http_handler(tmp_path / "gw_state", token="gw-tok", checkpoint_dir=ckpt_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/omni/ingest",
            data=json.dumps({
                "filename": "anim.gif",
                "data_base64": gif_b64,
                "max_frames": 3,
                "transcribe": False,
                "perceive_with_brain": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Qwen-Token": "gw-tok"},
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            gw_data = json.loads(resp.read().decode("utf-8"))
        assert gw_data["ok"] is True
        assert gw_data["kind"] == "video"
        assert gw_data["omni_brain_perception"]["single_linked_brain"] is True
        assert gw_data["omni_brain_perception"]["video_frames_encoded"] == 3
        assert gw_data["omni_brain_perception"]["video_neural_dynamics"] is not None
    finally:
        srv.shutdown()
        srv.server_close()
