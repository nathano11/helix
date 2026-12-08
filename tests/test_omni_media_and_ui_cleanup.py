"""Tests for Native Picture/Video/Stereo-Music Heads, OmniGenerationControls, and De-Duplicated UI."""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import torch

from qwen_learning.omni_media_heads import (
    OMNI_CONTROL_BOUNDS,
    NativeMusicSynthesisDecoder,
    NativeVideoLatentDecoder,
    OmniGenerationControls,
    omni_controls_schema,
    pcm_tensor_to_wav_bytes,
    rgb_tensor_to_png_bytes,
    video_frames_to_gif_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_omni_generation_controls_clamping_and_schema() -> None:
    schema = omni_controls_schema()
    assert schema["schema"] == "helix.omni_generation_controls.v1"
    assert set(schema["groups"].keys()) == {
        "text_context", "picture", "video", "music", "voice", "spatial_3d", "brain"
    }

    # Out-of-range, string-bool, and non-finite inputs must clamp cleanly to OMNI_CONTROL_BOUNDS
    ctrl = OmniGenerationControls.from_dict({
        "text_temperature": 9.5,
        "text_top_p": 0.001,
        "text_min_p": -1.0,
        "text_max_tokens": 999999,
        "thinking": "false",
        "context_4m_top_k": 4,
        "image_temperature": float("nan"),
        "image_guidance": 99.0,
        "image_steps": 0,
        "image_size": 4096,
        "image_seed": "1337",
        "video_frames": 200,
        "video_fps": 1,
        "video_motion": 3.0,
        "music_bpm": 500.0,
        "music_duration_s": 120.0,
        "music_stereo": "off",
        "voice_speed": 10.0,
        "spatial_3d_points": 99999,
    })
    assert ctrl.text_temperature == OMNI_CONTROL_BOUNDS["text_temperature"][1]
    assert ctrl.text_top_p == OMNI_CONTROL_BOUNDS["text_top_p"][0]
    assert ctrl.text_min_p == OMNI_CONTROL_BOUNDS["text_min_p"][0]
    assert ctrl.text_max_tokens == OMNI_CONTROL_BOUNDS["text_max_tokens"][1]
    assert ctrl.thinking is False
    assert ctrl.context_4m_top_k == OMNI_CONTROL_BOUNDS["context_4m_top_k"][0]
    assert ctrl.image_temperature == 0.70  # NaN falls back to default
    assert ctrl.image_guidance == OMNI_CONTROL_BOUNDS["image_guidance"][1]
    assert ctrl.image_steps == OMNI_CONTROL_BOUNDS["image_steps"][0]
    assert ctrl.image_size == OMNI_CONTROL_BOUNDS["image_size"][1]
    assert ctrl.image_seed == 1337
    assert ctrl.video_frames == OMNI_CONTROL_BOUNDS["video_frames"][1]
    assert ctrl.video_fps == OMNI_CONTROL_BOUNDS["video_fps"][0]
    assert ctrl.video_motion == OMNI_CONTROL_BOUNDS["video_motion"][1]
    assert ctrl.music_bpm == OMNI_CONTROL_BOUNDS["music_bpm"][1]
    assert ctrl.music_duration_s == OMNI_CONTROL_BOUNDS["music_duration_s"][1]
    assert ctrl.music_stereo is False
    assert ctrl.voice_speed == OMNI_CONTROL_BOUNDS["voice_speed"][1]
    assert ctrl.spatial_3d_points == OMNI_CONTROL_BOUNDS["spatial_3d_points"][1]

    # Strict bool vs numeric coercion: 0/1 accepted for bools, Python bools ignored for numeric fields
    strict_c = OmniGenerationControls.from_dict({
        "thinking": 0,
        "music_stereo": 1,
        "text_temperature": True,
        "image_steps": False,
        "image_seed": True,
    })
    assert strict_c.thinking is False
    assert strict_c.music_stereo is True
    assert strict_c.text_temperature == 0.60
    assert strict_c.image_steps == 8
    assert strict_c.image_seed is None


def test_native_video_and_music_heads_linked_gradients_and_codecs() -> None:
    torch.manual_seed(2026)
    h = torch.randn(2, 64, requires_grad=True)

    # 1. Native Video Decoder linked directly to brain hidden state h
    vdec = NativeVideoLatentDecoder(d_model=64, image_size=32, default_frames=6)
    vid = vdec(h, num_frames=6, motion=0.55, guidance=5.0)
    assert vid.shape == (2, 6, 3, 32, 32)
    assert float(vid.min().item()) >= 0.0 and float(vid.max().item()) <= 1.0
    t_loss = NativeVideoLatentDecoder.temporal_smoothness_loss(vid)
    assert torch.isfinite(t_loss)

    # 2. Native Music Decoder linked directly to the SAME brain hidden state h
    mdec = NativeMusicSynthesisDecoder(d_model=64, n_mels=80, out_frames=32, sample_rate=16000)
    log_mel, harmony = mdec.decode_music_latents(h, bpm=124.0, guidance=4.0)
    assert log_mel.shape == (2, 32, 80) and harmony.shape == (2, 2, 12)
    assert torch.allclose(harmony.sum(dim=-1), torch.ones(2, 2), atol=1e-5)

    # Prove ONE linked gradient flows simultaneously from BOTH video and music back into shared `h`!
    total_loss = vid.mean() + t_loss + log_mel.mean() + harmony.pow(2).mean()
    total_loss.backward()
    assert h.grad is not None and float(h.grad.abs().sum().item()) > 0.0

    # 3. Pure-Python PNG, GIF89a, and stereo/mono WAV encoders
    vdec.eval()
    mdec.eval()
    with torch.no_grad():
        vid_eval = vdec(h.detach()[:1], num_frames=6, motion=0.6, temperature=0.5, seed=7)
        png = rgb_tensor_to_png_bytes(vid_eval[0, 0])
        gif = video_frames_to_gif_bytes(vid_eval, fps=8)
        _, pcm_stereo = mdec.synthesize_music_pcm(h.detach()[:1], bpm=120.0, duration_s=1.0, stereo=True, seed=7)
        _, pcm_mono = mdec.synthesize_music_pcm(h.detach()[:1], bpm=90.0, duration_s=0.5, stereo=False, seed=7)
        wav_stereo = pcm_tensor_to_wav_bytes(pcm_stereo, sample_rate=16000)
        wav_mono = pcm_tensor_to_wav_bytes(pcm_mono, sample_rate=16000)

    assert png.startswith(b"\x89PNG\r\n\x1a\n") and b"IHDR" in png[:32] and png.endswith(b"IEND\xaeB`\x82")
    assert gif.startswith(b"GIF89a") and gif.endswith(b"\x3b") and len(gif) > 800
    assert float(pcm_stereo.abs().max().item()) <= 1.0
    # Verify genuine stereo channel separation (L != R) and multi-chunk synthesis (> 2.0s)
    assert float((pcm_stereo[:, 0] - pcm_stereo[:, 1]).abs().mean().item()) > 0.01
    with torch.no_grad():
        _, pcm_chunked = mdec.synthesize_music_pcm(h.detach()[:1], bpm=118.0, duration_s=3.2, stereo=True, seed=7)
    assert pcm_chunked.shape == (1, 2, int(round(3.2 * 16000)))
    assert float(pcm_chunked.abs().max().item()) <= 1.0
    with wave.open(io.BytesIO(wav_stereo), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 16000 and wf.getnframes() == 16000
    with wave.open(io.BytesIO(wav_mono), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == 16000 and wf.getnframes() == 8000


def test_ui_menu_cleanup_and_omni_tuning_controls_contract() -> None:
    txt = (REPO_ROOT / "qwen_learning" / "ui.html").read_text(encoding="utf-8")
    # Strict security & CSP invariants
    assert "innerHTML" not in txt
    assert "<script src" not in txt and "<link " not in txt
    assert txt.rstrip().endswith("</html>")

    # De-duplication invariants: duplicate workspace nav, sidebar sign-out, Account settings tab, prefToolsRow removed
    assert 'id="workNav"' not in txt
    assert 'id="sideAction"' not in txt
    assert 'data-tab="account"' not in txt
    assert 'id="prefToolsRow"' not in txt
    assert 'id="exportChatBtn"' in txt
    assert "MENU_GROUPS" in txt and "data-sidebar-only" in txt
    assert "openPanel('Account')" in txt

    # Disambiguated System tab labels + feature-flag Omni routing
    assert "Server default temperature" in txt
    assert "omni_chat:" in txt and "omni_gateway_url:" in txt
    assert "Boolean(chatConfig.omni_chat)" in txt and "useOmni ? '/api/omni/chat' : '/api/chat-stream'" in txt

    # Every Omni per-modality tuning control exists in Settings -> Model & Omni
    for dom_id in (
        "temperature", "omniTextTopP", "omniTextMinP", "omniTextMaxTokens", "omniContext4mTopK",
        "omniImageTemp", "omniImageGuidance", "omniImageSteps", "omniImageSize", "omniImageSeed",
        "omniVideoTemp", "omniVideoGuidance", "omniVideoSteps", "omniVideoFrames", "omniVideoFps", "omniVideoMotion",
        "omniMusicTemp", "omniMusicGuidance", "omniMusicBpm", "omniMusicDuration", "omniMusicStereo",
        "omniVoiceTemp", "omniVoiceSpeed", "omniSpatial3dTemp", "omniSpatial3dPoints",
        "omniSparkProfile", "omniPlannerControls", "omniPreferNative", "omniResetBtn",
        "omniStudio", "omniStudioPrompt", "omniStudioRun", "omniStudioOut",
    ):
        assert f'id="{dom_id}"' in txt, f"Missing UI Omni control #{dom_id}"
    # Empty numeric field guard restores OMNI_DEFAULTS instead of writing 0
    assert "OMNI_DEFAULTS[key]" in txt and "Number.isFinite(n)" in txt

    # Verify JS parses cleanly with node --check when node is installed
    node = shutil.which("node")
    if node:
        m = re.search(r"<script>(.*)</script>", txt, re.S)
        assert m is not None
        js = m.group(1).replace("__TOKEN__", '"tok"').replace("__CHAT_LIMITS__", "{}")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
            fh.write(js)
            tmp_js = Path(fh.name)
        try:
            res = subprocess.run([node, "--check", str(tmp_js)], capture_output=True, text=True, timeout=15)
            assert res.returncode == 0, res.stderr
        finally:
            tmp_js.unlink(missing_ok=True)


def test_unified_omni_single_brain_picture_video_music_and_checkpoint_compat() -> None:
    import base64
    from safetensors.torch import load_file, save_file
    from qwen_learning.omni_harness import _CorticalServingBackbone
    from qwen_learning.unified_omni_model import UnifiedOmniBrainModel, UnifiedOmniConfig

    torch.manual_seed(42)
    bb = _CorticalServingBackbone(d_model=128, vocab_size=256)
    bb.embed_tokens.weight.requires_grad_(True)
    cfg = UnifiedOmniConfig(
        backbone_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",
        d_model=128,
        image_size=32,
        patch_size=16,
        video_default_frames=6,
        audio_out_frames=16,
        music_out_frames=24,
        spatial_num_points=16,
    )
    model = UnifiedOmniBrainModel(bb, cfg)
    ids = torch.tensor([[3, 7, 11, 19]], dtype=torch.long)

    # ONE linked forward pass produces picture, video, stereo music, speech, 3D, and 30-arm logits simultaneously!
    out = model.forward_omni(input_ids=ids, decode_modalities=True)
    assert out["native_rgb_64x64"].shape == (1, 3, 32, 32)
    assert out["native_video_frames"].shape == (1, 6, 3, 32, 32)
    assert out["native_music_mel"].shape == (1, 24, 80)
    assert out["native_music_harmony"].shape == (1, 2, 12)
    loss = (
        out["native_rgb_64x64"].mean()
        + out["native_video_frames"].mean()
        + out["native_music_mel"].mean()
        + out["native_spatial_3d"].mean()
    )
    loss.backward()
    assert bb.embed_tokens.weight.grad is not None and float(bb.embed_tokens.weight.grad.abs().sum().item()) > 0.0

    # End-to-end native PNG + GIF89a + Stereo WAV + Voice WAV + 3D from ONE brain
    media = model.generate_media(
        input_ids=ids,
        modalities=("picture", "video", "music", "voice", "spatial_3d"),
        controls={"video_frames": 5, "video_fps": 10, "music_bpm": 128, "music_duration_s": 1.0, "music_stereo": True, "image_seed": 9},
    )
    assert media["ok"] and media["single_linked_brain"] is True
    arts = media["artifacts"]
    png_raw = base64.b64decode(arts["picture"]["data_uri"].split(",", 1)[1])
    gif_raw = base64.b64decode(arts["video"]["data_uri"].split(",", 1)[1])
    mus_raw = base64.b64decode(arts["music"]["data_uri"].split(",", 1)[1])
    voc_raw = base64.b64decode(arts["voice"]["data_uri"].split(",", 1)[1])
    assert png_raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert gif_raw.startswith(b"GIF89a") and arts["video"]["frames"] == 5 and arts["video"]["fps"] == 10
    with wave.open(io.BytesIO(mus_raw), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 16000
    with wave.open(io.BytesIO(voc_raw), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == 16000
    assert arts["spatial_3d"]["num_points"] == 16

    # Checkpoint save + reload (full + cortical) + backward-compat load when video/music keys are stripped
    with tempfile.TemporaryDirectory() as td:
        rep = model.save_unified_checkpoint(td, include_full_backbone=True, export_nvfp4_cortical=True)
        assert rep["parameter_summary"]["native_video_codec_params"] > 0
        assert rep["parameter_summary"]["native_music_codec_params"] > 0

        reloaded_full = UnifiedOmniBrainModel.load_unified_checkpoint(td, _CorticalServingBackbone(128, 256), load_full_weights=True)
        assert reloaded_full.parameter_summary()["total_single_model_params"] == model.parameter_summary()["total_single_model_params"]

        # Simulate older checkpoint exported before video_decoder & music_decoder existed
        import shutil as _sh
        legacy_dir = Path(td) / "legacy_ckpt"
        legacy_dir.mkdir()
        _sh.copy2(Path(td) / "unified_omni_config.json", legacy_dir / "unified_omni_config.json")
        cort_p = Path(td) / "omni_cortical_modules_bf16.safetensors"
        old_sd = {k: v.clone() for k, v in load_file(str(cort_p)).items() if not k.startswith(("video_decoder.", "music_decoder."))}
        save_file(old_sd, str(legacy_dir / "omni_cortical_modules_bf16.safetensors"))
        reloaded_legacy = UnifiedOmniBrainModel.load_unified_checkpoint(legacy_dir, _CorticalServingBackbone(128, 256), load_full_weights=False)
        assert hasattr(reloaded_legacy, "video_decoder") and hasattr(reloaded_legacy, "music_decoder")


def test_omni_gateway_and_service_endpoints_media_and_controls() -> None:
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.request import Request, urlopen
    from qwen_learning.omni_harness import OmniHarnessOrchestrator, create_omni_http_handler
    from qwen_learning.service import ServiceApp

    class _RecordingClient:
        model = "test-omni-llm"
        base_url = "http://127.0.0.1:8091"

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def chat(self, messages, **kwargs):
            self.calls.append({"kind": "chat", "messages": messages, "kwargs": kwargs})
            return {"choices": [{"message": {"role": "assistant", "content": "omni ok"}}], "usage": {"completion_tokens": 4}}

        def chat_stream(self, messages, **kwargs):
            self.calls.append({"kind": "stream", "messages": messages, "kwargs": kwargs})
            yield {"delta": "stream ok", "finish_reason": "stop", "usage": {"completion_tokens": 2}, "stream_used": True}

    class _FakeWorkflow:
        def __init__(self, state_dir: Path, client: _RecordingClient) -> None:
            self.state_dir = state_dir
            self.client = client

    with tempfile.TemporaryDirectory() as td:
        # 1. Native media tool dispatch + standalone Omni Gateway HTTP endpoints
        orch = OmniHarnessOrchestrator(td)
        nat_pic = orch.dispatch_tool("omni_image_generate", {"prompt": "neon prism", "native": True})
        assert nat_pic["ok"] and nat_pic["single_linked_brain"] is True and "picture" in nat_pic["artifacts"]
        nat_mus = orch.dispatch_tool("omni_audio_music", {"prompt": "ambient pad", "bpm": 96, "duration_s": 1.0, "native": True})
        assert nat_mus["ok"] and nat_mus["artifacts"]["music"]["channels"] == 2

        srv = ThreadingHTTPServer(("127.0.0.1", 0), create_omni_http_handler(td))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/omni/controls", timeout=5) as r:
                schema = json.loads(r.read().decode("utf-8"))
                assert schema["schema"] == "helix.omni_generation_controls.v1"
            req = Request(
                f"http://127.0.0.1:{port}/api/omni/generate",
                data=json.dumps({
                    "prompt": "aurora wave",
                    "modalities": ["picture", "video", "music"],
                    "omni_controls": {"video_frames": 4, "music_duration_s": 1.0, "music_bpm": 124},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=15) as r:
                gen = json.loads(r.read().decode("utf-8"))
                assert gen["ok"] and set(gen["artifacts"].keys()) == {"picture", "video", "music"}
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. ServiceApp: /api/omni/controls, /api/omni/generate, AND omni_controls accepted + applied on /api/chat-stream, /api/chat, /api/omni/chat!
        client = _RecordingClient()
        app = ServiceApp(_FakeWorkflow(Path(td), client), token="tok-omni-test")
        hdrs = {
            "x-qwen-token": "tok-omni-test",
            "host": "127.0.0.1:8092",
            "content-type": "application/json",
        }
        feats = app._chat_features()
        assert feats["omni_controls"] is True and feats["omni_generate"] is True

        code, _ct, raw = app.handle("GET", "/api/omni/controls", hdrs)
        assert code == 200 and json.loads(raw)["schema"] == "helix.omni_generation_controls.v1"

        gen_body = json.dumps({
            "prompt": "crystal helix",
            "modalities": ["picture", "music"],
            "omni_controls": {"music_duration_s": 1.0, "music_bpm": 130},
        }).encode("utf-8")
        code, _ct, raw = app.handle("POST", "/api/omni/generate", hdrs, gen_body)
        assert code == 200
        g_out = json.loads(raw)
        assert g_out["ok"] and g_out["artifacts"]["picture"]["data_uri"].startswith("data:image/png;base64,")
        assert g_out["artifacts"]["music"]["data_uri"].startswith("data:audio/wav;base64,")

        # Verify P0 fix: UI's exact payload (omni_controls + spark_profile) succeeds on /api/chat-stream, /api/chat, AND /api/omni/chat!
        ui_controls = {
            "text_temperature": 0.35,
            "text_top_p": 0.88,
            "text_min_p": 0.08,
            "text_max_tokens": 512,
            "thinking": False,
            "use_planner_controls": False,
        }
        stream_body = json.dumps({
            "messages": [{"role": "user", "content": "Hello Omni"}],
            "omni_controls": ui_controls,
            "spark_profile": "spark_balanced_1m",
        }).encode("utf-8")
        code, _ct, gen_iter = app.handle("POST", "/api/chat-stream", hdrs, stream_body)
        assert code == 200
        sse_text = "".join(gen_iter)
        assert "stream ok" in sse_text
        assert client.calls[-1]["kwargs"]["temperature"] == 0.35
        assert client.calls[-1]["kwargs"]["extra"]["top_p"] == 0.88
        assert client.calls[-1]["kwargs"]["extra"]["min_p"] == 0.08

        chat_body = json.dumps({
            "messages": [{"role": "user", "content": "Hello chat"}],
            "omni_controls": ui_controls,
            "spark_profile": "spark_balanced_1m",
        }).encode("utf-8")
        code, _ct, raw = app.handle("POST", "/api/chat", hdrs, chat_body)
        assert code == 200
        c_out = json.loads(raw)
        assert c_out["controls_applied"]["top_p"] == 0.88

        omni_chat_body = json.dumps({
            "messages": [{"role": "user", "content": "Hello omni chat"}],
            "omni_controls": ui_controls,
            "spark_profile": "spark_4m_hadamard_int2_omni",
        }).encode("utf-8")
        code, _ct, raw = app.handle("POST", "/api/omni/chat", hdrs, omni_chat_body)
        assert code == 200
        oc_out = json.loads(raw)
        assert oc_out["ok"] and oc_out["controls_applied"]["temperature"] == 0.35
        assert oc_out["controls_applied"]["top_p"] == 0.88
        assert oc_out["controls_applied"]["min_p"] == 0.08
        assert oc_out["controls_applied"]["use_planner_controls"] is False
        assert oc_out["controls_applied"]["serving_profile"] == "spark_4m_hadamard_int2_omni"
