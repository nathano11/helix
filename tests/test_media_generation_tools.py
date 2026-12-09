"""End-to-end tests for chat media generation tools, ComfyUI/Music polling, and the inline `tool_result.media` SSE side-channel."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

from qwen_learning import chat_tools, comfyui, harness_tools, prompts
from qwen_learning.service import ServiceApp

REPO_ROOT = Path(__file__).resolve().parents[1]

# Minimal valid PNG & WAV byte fixtures (> 12 KB PNG payload for truncation tests)
_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"IHDR" + (b"\x42" * 100)
_LARGE_PNG = b"\x89PNG\r\n\x1a\n" + (b"\xab" * 12_000)
_TINY_GIF = b"GIF89a" + (b"\x11" * 40)
_TINY_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x00" * 32)


def _start_stub_media_server(png_bytes: bytes, wav_bytes: bytes):
    state = {"bare_history_hits": 0, "img_polls": 0, "mus_polls": 0, "submitted": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parts = urlsplit(self.path)
            if parts.path == "/history":
                state["bare_history_hits"] += 1
                self.send_response(404)
                self.end_headers()
                return
            if parts.path == "/object_info/CheckpointLoaderSimple":
                self._send_json(200, {
                    "CheckpointLoaderSimple": {
                        "input": {"required": {"ckpt_name": [["v1-5-pruned-emaonly-fp16.safetensors", "other.safetensors"]]}}
                    }
                })
                return
            if parts.path == "/object_info/LoraLoader":
                self._send_json(200, {
                    "LoraLoader": {
                        "input": {"required": {"lora_name": [["lcm-lora-sdv1-5.safetensors"]]}}
                    }
                })
                return
            if parts.path == "/object_info/UNETLoader":
                self._send_json(200, {"UNETLoader": {"input": {"required": {"unet_name": [[]]}}}})
                return
            if parts.path == "/history/pid-img-1":
                state["img_polls"] += 1
                if state["img_polls"] < 2:
                    self._send_json(200, {})
                else:
                    self._send_json(200, {
                        "pid-img-1": {
                            "status": {"completed": True, "status_str": "success"},
                            "outputs": {
                                "7": {"images": [{"filename": "helix_chat_00001_.png", "subfolder": "", "type": "output"}]}
                            },
                        }
                    })
                return
            if parts.path == "/history/pid-mus-1":
                state["mus_polls"] += 1
                if state["mus_polls"] < 2:
                    self._send_json(200, {})
                else:
                    self._send_json(200, {
                        "pid-mus-1": {
                            "status": {"completed": True, "status_str": "success"},
                            "outputs": {
                                "1": {"audio": [{"filename": "helix_music_0001.wav", "subfolder": "", "type": "output"}]}
                            },
                        }
                    })
                return
            if parts.path == "/history/pid-err-1":
                self._send_json(200, {
                    "pid-err-1": {"status": {"completed": True, "status_str": "error"}, "outputs": {}}
                })
                return
            if parts.path == "/view":
                qs = parse_qs(parts.query)
                fname = (qs.get("filename") or [""])[0]
                if fname.endswith(".png"):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png_bytes)))
                    self.end_headers()
                    self.wfile.write(png_bytes)
                    return
                if fname.endswith(".wav"):
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav_bytes)))
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                    return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state["submitted"].append(body)
            prompt_obj = body.get("prompt") or {}
            pid = "pid-mus-1" if comfyui.MUSIC_KEY in prompt_obj else "pid-img-1"
            self._send_json(200, {"prompt_id": pid})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", state


def test_comfyui_discovery_lcm_workflow_polling_and_view_fetch() -> None:
    srv, base, state = _start_stub_media_server(_TINY_PNG, _TINY_WAV)
    try:
        assert comfyui.discover_checkpoints(base_url=base) == ["v1-5-pruned-emaonly-fp16.safetensors", "other.safetensors"]
        assert comfyui.discover_loras(base_url=base) == ["lcm-lora-sdv1-5.safetensors"]
        assert comfyui.discover_video_models(base_url=base) == []

        # LCM LoRA graph auto-configures 8 steps, cfg=1.8, lcm/sgm_uniform
        wf_lcm = comfyui.build_txt2img_workflow(
            "a glowing neon prism",
            checkpoint="v1-5-pruned-emaonly-fp16.safetensors",
            lora="lcm-lora-sdv1-5.safetensors",
            width=515,
            height=515,
            seed=42,
        )
        assert comfyui.validate_workflow(wf_lcm)
        assert wf_lcm["8"]["class_type"] == "LoraLoader"
        assert wf_lcm["5"]["inputs"]["steps"] == 8
        assert wf_lcm["5"]["inputs"]["cfg"] == 1.8
        assert wf_lcm["5"]["inputs"]["sampler_name"] == "lcm"
        assert wf_lcm["5"]["inputs"]["scheduler"] == "sgm_uniform"
        assert wf_lcm["4"]["inputs"]["width"] == 512 and wf_lcm["4"]["inputs"]["height"] == 512

        # Standard graph without LoRA uses 20 steps, cfg=7.0, euler/normal
        wf_std = comfyui.build_txt2img_workflow("a quiet cabin", checkpoint="v1-5-pruned-emaonly-fp16.safetensors")
        assert "8" not in wf_std
        assert wf_std["5"]["inputs"]["steps"] == 20 and wf_std["5"]["inputs"]["cfg"] == 7.0

        # End-to-end ComfyUI image generation
        img_res = comfyui.generate_image("a glowing neon prism", base_url=base, timeout_s=10.0)
        assert img_res["ok"] is True
        assert img_res["checkpoint"] == "v1-5-pruned-emaonly-fp16.safetensors"
        assert img_res["lora"] == "lcm-lora-sdv1-5.safetensors"
        assert len(img_res["media"]) == 1
        item = img_res["media"][0]
        assert item["kind"] == "image" and item["mime_type"] == "image/png"
        assert item["filename"] == "helix_chat_00001_.png"
        assert base64.b64decode(item["data_uri"].split(",", 1)[1]) == _TINY_PNG

        # End-to-end helix-music generation (polls /history/{prompt_id}, NEVER bare /history)
        mus_res = comfyui.generate_music("chill lofi synth", duration_s=5.0, base_url=base, timeout_s=10.0)
        assert mus_res["ok"] is True
        assert mus_res["backend"] == "helix-music"
        assert len(mus_res["media"]) == 1
        m_item = mus_res["media"][0]
        assert m_item["kind"] == "audio" and m_item["mime_type"] == "audio/wav"
        assert base64.b64decode(m_item["data_uri"].split(",", 1)[1]) == _TINY_WAV
        assert state["bare_history_hits"] == 0

        # Error status & traversal guards
        err_wait = comfyui.wait_for_result("pid-err-1", base_url=base, timeout_s=2.0, poll_interval_s=0.05)
        assert err_wait["ok"] is False and err_wait["completed"] is True
        for bad_fn in ("../secret.png", "a/b.png", r"a\b.png", "", "ok\x00.png"):
            with pytest.raises(ValueError):
                comfyui.fetch_view_bytes(bad_fn, base_url=base)
        with pytest.raises(ValueError):
            comfyui.fetch_view_bytes("ok.png", subfolder="../escape", base_url=base)
        with pytest.raises(ValueError):
            comfyui.fetch_view_bytes("ok.png", folder_type="etc", base_url=base)
    finally:
        srv.shutdown()
        srv.server_close()


def test_media_sse_side_channel_strips_giant_base64_and_rejects_unsafe_uris(tmp_path: Path) -> None:
    large_uri = "data:image/png;base64," + base64.b64encode(_LARGE_PNG).decode("ascii")
    assert len(large_uri) > 15_000  # well above MAX_PREVIEW_CHARS (2400) and MAX_RESULT_CHARS (8000)!

    # 1. `media` list shape
    raw_media = {
        "ok": True,
        "backend": "comfyui",
        "media": [{"kind": "image", "label": "Big image", "filename": "big.png", "mime_type": "image/png", "data_uri": large_uri}],
    }
    call_spec = {"id": "c-img", "type": "function", "function": {"name": "harness_generate_image", "arguments": '{"prompt":"neon"}'}}
    with patch.object(harness_tools, "execute_harness_tool", return_value=raw_media):
        outcome = chat_tools.run_tool_call(call_spec, role="member", state_dir=tmp_path)
    assert outcome["ok"] is True
    assert len(outcome["media"]) == 1
    assert outcome["media"][0] == {
        "kind": "image",
        "label": "Big image",
        "filename": "big.png",
        "mime_type": "image/png",
        "data_uri": large_uri,
    }
    # Model content & preview stay tiny, valid JSON (never truncated by giant base64!)
    assert len(outcome["content"]) < 1000
    assert len(outcome["preview"]) < 1000
    parsed_content = json.loads(outcome["content"])
    assert parsed_content["rendered_inline"] is True and parsed_content["media_count"] == 1
    assert "truncated" not in parsed_content

    # 2. `artifacts` dict shape (UnifiedOmniBrainModel.generate_media)
    gif_uri = "data:image/gif;base64," + base64.b64encode(_TINY_GIF).decode("ascii")
    wav_uri = "data:audio/wav;base64," + base64.b64encode(_TINY_WAV).decode("ascii")
    clean_art, items_art = chat_tools.extract_and_strip_media({
        "ok": True,
        "artifacts": {
            "video": {"data_uri": gif_uri, "frames": 8, "fps": 8, "mime_type": "image/gif"},
            "music": {"data_uri": wav_uri, "channels": 2, "mime_type": "audio/wav"},
        },
    })
    assert len(items_art) == 2
    assert {it["data_uri"] for it in items_art} == {gif_uri, wav_uri}
    assert "data_uri" not in clean_art["artifacts"]["video"]
    assert clean_art["artifacts"]["video"]["rendered_inline"] is True

    # 3. Top-level `audio_base64` & `data_uri` shapes
    raw_b64 = base64.b64encode(_TINY_WAV).decode("ascii")
    clean_b64, items_b64 = chat_tools.extract_and_strip_media({"ok": True, "audio_base64": raw_b64, "bytes": len(_TINY_WAV)})
    assert len(items_b64) == 1 and items_b64[0]["kind"] == "audio" and items_b64[0]["data_uri"] == wav_uri
    assert clean_b64["rendered_inline"] is True and raw_b64 not in clean_b64["audio_base64"]

    # 4. Security: reject SVG/XSS/external/traversal URIs, allow safe same-origin `/api/...`
    _clean_bad, bad_items = chat_tools.extract_and_strip_media({
        "ok": True,
        "media": [
            {"kind": "image", "data_uri": "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4="},
            {"kind": "image", "data_uri": "javascript:alert(1)"},
            {"kind": "image", "data_uri": "https://evil.example/a.png"},
            {"kind": "image", "data_uri": "/api/../etc/passwd"},
            {"kind": "image", "data_uri": "//evil.example/x.png"},
            {"kind": "image", "filename": "ok.png", "data_uri": "/api/media/ok.png"},
        ],
    })
    assert len(bad_items) == 1
    assert bad_items[0]["data_uri"] == "/api/media/ok.png"


def test_harness_media_tools_registration_and_fallbacks(tmp_path: Path) -> None:
    expected_new = {"generate_image", "generate_video", "generate_music", "speak", "omni_generate"}
    assert expected_new.issubset(set(harness_tools.SAFE_KINDS))
    assert expected_new.issubset(chat_tools.MEMBER_KINDS)
    for role in ("operator", "member"):
        offered = {s["function"]["name"] for s in chat_tools.tool_schemas(role, tmp_path)}
        for short in expected_new:
            assert f"harness_{short}" in offered
    assert "harness_generate_image" in prompts.CHAT_TOOL_RULES
    assert "harness_generate_music" in prompts.CHAT_TOOL_RULES
    assert "harness_speak" in prompts.CHAT_TOOL_RULES

    gif_uri = "data:image/gif;base64," + base64.b64encode(_TINY_GIF).decode("ascii")
    png_uri = "data:image/png;base64," + base64.b64encode(_TINY_PNG).decode("ascii")
    wav_uri = "data:audio/wav;base64," + base64.b64encode(_TINY_WAV).decode("ascii")

    class _StubOmni:
        def __init__(self):
            self.calls = []

        def generate_media(self, prompt, *, modalities=("picture",), omni_controls=None):
            self.calls.append((prompt, tuple(modalities), omni_controls))
            arts = {}
            for m in modalities:
                if m == "picture":
                    arts["picture"] = {"kind": "image", "mime_type": "image/png", "filename": "omni.png", "data_uri": png_uri}
                elif m == "video":
                    arts["video"] = {"kind": "video", "mime_type": "image/gif", "filename": "omni.gif", "data_uri": gif_uri}
                elif m in ("music", "voice"):
                    arts[m] = {"kind": "audio", "mime_type": "audio/wav", "filename": f"omni-{m}.wav", "data_uri": wav_uri}
            return {"ok": True, "single_linked_brain": True, "artifacts": arts}

    stub_omni = _StubOmni()

    # 1. Image fallback when ComfyUI offline
    with patch.object(comfyui, "generate_image", return_value={"ok": False, "available": False, "error": "offline"}):
        res_img = harness_tools.execute_harness_tool(
            "harness_generate_image", {"prompt": "crystal tower"},
            state_dir=tmp_path, memory=None, omni_factory=lambda: stub_omni,
        )
    assert res_img["ok"] is True and res_img["fallback_used"] is True
    assert res_img["artifacts"]["picture"]["data_uri"] == png_uri

    # 2. Video fallback when ComfyUI has no video diffusion weights staged
    with patch.object(comfyui, "discover_video_models", return_value=[]):
        res_vid = harness_tools.execute_harness_tool(
            "harness_generate_video", {"prompt": "ocean waves", "frames": 6, "fps": 8},
            state_dir=tmp_path, memory=None, omni_factory=lambda: stub_omni,
        )
    assert res_vid["ok"] is True and res_vid["artifacts"]["video"]["data_uri"] == gif_uri

    # 3. Music fallback when helix-music offline
    with patch.object(comfyui, "generate_music", return_value={"ok": False, "available": False, "error": "offline"}):
        res_mus = harness_tools.execute_harness_tool(
            "harness_generate_music", {"prompt": "ambient pad", "duration_s": 4.0, "bpm": 96},
            state_dir=tmp_path, memory=None, omni_factory=lambda: stub_omni,
        )
    assert res_mus["ok"] is True and res_mus["fallback_used"] is True
    assert res_mus["artifacts"]["music"]["data_uri"] == wav_uri

    # 4. Speak via live voice.speak + privacy-safe receipt (zero raw text leaked!)
    secret_line = "top-secret spoken phrase 771122"
    with patch("qwen_learning.voice.speak", return_value=_TINY_WAV):
        res_spk = harness_tools.execute_harness_tool(
            "harness_speak", {"text": secret_line, "voice": "amy", "rate": 170},
            state_dir=tmp_path, memory=None, omni_factory=lambda: stub_omni,
        )
    assert res_spk["ok"] is True and res_spk["backend"] == "voice_tts"
    assert res_spk["media"][0]["data_uri"] == wav_uri
    voice_files = list((tmp_path / "receipts").glob("*voice*.json"))
    assert len(voice_files) == 1
    assert secret_line not in voice_files[0].read_text(encoding="utf-8")

    # 5. Omni multi-modal direct tool
    res_omni = harness_tools.execute_harness_tool(
        "harness_omni_generate", {"prompt": "aurora", "modalities": ["picture", "music"]},
        state_dir=tmp_path, memory=None, omni_factory=lambda: stub_omni,
    )
    assert res_omni["ok"] is True and set(res_omni["artifacts"]) == {"picture", "music"}


def test_service_chat_stream_emits_untruncated_tool_result_media_sse(tmp_path: Path) -> None:
    large_uri = "data:image/png;base64," + base64.b64encode(_LARGE_PNG).decode("ascii")
    omni_called = {"count": 0}

    class _ToolCallingClient:
        model = "stub-qwen"
        base_url = "http://127.0.0.1:8091"

        def __init__(self):
            self.round = 0

        def chat_stream(self, messages, **kwargs):
            self.round += 1
            if self.round == 1:
                yield {
                    "delta": "",
                    "finish_reason": "tool_calls",
                    "tool_calls": [{
                        "id": "call-img-1",
                        "type": "function",
                        "function": {"name": "harness_generate_image", "arguments": json.dumps({"prompt": "neon cube"})},
                    }],
                    "stream_used": True,
                }
            else:
                # Confirm the tool message fed back to the LLM stayed compact (no 16 KB base64 blowup!)
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                assert len(tool_msgs) == 1 and len(tool_msgs[0]["content"]) < 1000
                yield {"delta": "Here is your neon cube!", "finish_reason": "stop", "stream_used": True}

    app = ServiceApp(SimpleNamespace(state_dir=tmp_path, client=_ToolCallingClient()), token="m-tok")
    app._get_omni_orchestrator = lambda: (omni_called.__setitem__("count", omni_called["count"] + 1) or None)
    hdrs = {"x-qwen-token": "m-tok", "host": "127.0.0.1:8092", "content-type": "application/json"}

    comfy_reply = {
        "ok": True,
        "backend": "comfyui",
        "checkpoint": "v1-5-pruned-emaonly-fp16.safetensors",
        "lora": "lcm-lora-sdv1-5.safetensors",
        "media": [{
            "kind": "image",
            "label": "Generated image",
            "filename": "neon_cube.png",
            "mime_type": "image/png",
            "data_uri": large_uri,
        }],
    }
    with patch.object(comfyui, "generate_image", return_value=comfy_reply):
        code, _ct, stream = app.handle(
            "POST", "/api/chat-stream", hdrs,
            json.dumps({"messages": [{"role": "user", "content": "Draw a neon cube"}], "tools": True}).encode("utf-8"),
            remote="media-sse-test",
        )
        assert code == 200
        raw_sse = "".join(stream)

    # Parse SSE frames and verify untruncated `tool_result.media`
    tool_results = []
    for block in raw_sse.split("\n\n"):
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                ev_data = line[6:]
        if ev_name == "tool_result":
            tool_results.append(json.loads(ev_data))
    assert len(tool_results) == 1
    tr = tool_results[0]
    assert tr["ok"] is True and tr["name"] == "harness_generate_image"
    assert len(tr["text"]) < 1000
    assert len(tr["media"]) == 1
    assert tr["media"][0]["data_uri"] == large_uri
    assert tr["media"][0]["filename"] == "neon_cube.png"
    assert omni_called["count"] == 0  # ComfyUI handled it -> zero Omni/torch load!


def test_chat_media_tools_stay_zero_torch_until_omni_called() -> None:
    probe = r"""
import json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qwen_learning import chat_tools
from qwen_learning.service import ServiceApp

with tempfile.TemporaryDirectory() as td:
    st = Path(td)
    schemas_op = chat_tools.tool_schemas("operator", st)
    schemas_mem = chat_tools.tool_schemas("member", st)
    with patch("qwen_learning.voice.speak", return_value=b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16):
        out = chat_tools.run_tool_call(
            {"id": "c1", "type": "function", "function": {"name": "harness_speak", "arguments": '{"text":"hello"}'}},
            role="member",
            state_dir=st,
        )
    print(json.dumps({
        "ok": out["ok"],
        "media_count": len(out.get("media") or []),
        "op_tools": len(schemas_op),
        "mem_tools": len(schemas_mem),
        "torch_loaded": "torch" in sys.modules,
    }))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-B", "-c", probe], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["ok"] is True and out["media_count"] == 1 and out["torch_loaded"] is False
