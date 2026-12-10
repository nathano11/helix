"""Tests for ComfyUI Spark URL resolution, graceful offline fallback, and `helix.png_receipt.v1` contract."""
from __future__ import annotations

import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlsplit
import zlib

import pytest

from qwen_learning import comfyui, harness_tools, settings
from qwen_learning.compressed_media_specialists_runtime import (
    CompressedMediaSpecialistsRuntime,
    generate_highres_procedural_png,
)
from qwen_learning.specialist_model_orchestrator import MediaArtifactVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_SWITCH_TOKEN_RE = re.compile("HELIX_" + r"[A-Z0-9_]+")
OWNED_FILES = (
    "qwen_learning/comfyui.py",
    "docs/MULTIMODAL_COMPRESSION_PLAN.md",
    "tests/test_media_image_gen_wiring.py",
)


def _make_solid_or_small_png(width: int, height: int, rgb: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=1))
        + _chunk(b"IEND", b"")
    )


def _find_closed_local_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def _start_mock_comfyui_server(
    png_bytes: bytes,
    *,
    checkpoints: list[str] | None = None,
    loras: list[str] | None = None,
):
    ckpt_list = ["v1-5-pruned-emaonly-fp16.safetensors"] if checkpoints is None else list(checkpoints)
    lora_list = ["lcm-lora-sdv1-5.safetensors"] if loras is None else list(loras)
    state: dict = {"requests": [], "submitted": []}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            state["requests"].append(("GET", self.path))
            parts = urlsplit(self.path)
            if parts.path == "/system_stats":
                self._send_json(200, {"system": {"comfyui_version": "0.47.0"}, "devices": [{"name": "NVIDIA GB10"}]})
                return
            if parts.path == "/object_info/CheckpointLoaderSimple":
                self._send_json(200, {
                    "CheckpointLoaderSimple": {
                        "input": {"required": {"ckpt_name": [ckpt_list]}},
                    }
                })
                return
            if parts.path == "/object_info/LoraLoader":
                self._send_json(200, {
                    "LoraLoader": {
                        "input": {"required": {"lora_name": [lora_list]}},
                    }
                })
                return
            if parts.path == "/history/pid-spark-1":
                self._send_json(200, {
                    "pid-spark-1": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "7": {"images": [{"filename": "spark_sd15_00001_.png", "subfolder": "", "type": "output"}]},
                        },
                    }
                })
                return
            if parts.path == "/view":
                qs = parse_qs(parts.query)
                if (qs.get("filename") or [""])[0].endswith(".png"):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png_bytes)))
                    self.end_headers()
                    self.wfile.write(png_bytes)
                    return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            state["requests"].append(("POST", self.path))
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state["submitted"].append(body)
            self._send_json(200, {"prompt_id": "pid-spark-1"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", state


def test_comfyui_url_resolution_priority_spark_discovery_and_ssh_include(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for key in ("HELIX_COMFYUI_URL", "HELIX_COMFY_PORT", "HELIX_SPARK_LEARNER_URL", "HELIX_UPSTREAM_URL"):
        monkeypatch.delenv(key, raising=False)

    # 1. Default split PC->Spark candidate ordering: local loopback tunnel first, Spark LAN second.
    empty_ssh = tmp_path / "empty_ssh_config"
    cands_default = comfyui.resolve_comfyui_candidates(ssh_config_path=empty_ssh)
    assert cands_default[0] == "http://127.0.0.1:8188"
    assert "http://192.168.68.63:8188" in cands_default

    # 2. Custom HELIX_COMFY_PORT + HELIX_SPARK_LEARNER_URL + SSH Include IPv4 discovery.
    inc_cfg = tmp_path / "nvsync_ssh_config"
    inc_cfg.write_text("Host nathanPC\n  Hostname 192.168.68.71\n  User nollspark\n", encoding="utf-8")
    root_ssh = tmp_path / "ssh_config"
    root_ssh.write_text(f'Include "{inc_cfg}"\n', encoding="utf-8")

    monkeypatch.setenv("HELIX_COMFY_PORT", "18188")
    monkeypatch.setenv("HELIX_SPARK_LEARNER_URL", "http://192.168.68.99:8095")
    cands_hinted = comfyui.resolve_comfyui_candidates(ssh_config_path=root_ssh)
    assert cands_hinted == [
        "http://127.0.0.1:18188",
        "http://192.168.68.99:18188",
        "http://192.168.68.71:18188",
        "http://192.168.68.63:18188",
    ]

    # 3. Explicit remote HELIX_COMFYUI_URL leads, while local loopback SSH-tunnel stays available as #2.
    monkeypatch.setenv("HELIX_COMFYUI_URL", "http://192.168.68.63:18188/")
    cands_remote_first = comfyui.resolve_comfyui_candidates(ssh_config_path=empty_ssh)
    assert cands_remote_first[0] == "http://192.168.68.63:18188"
    assert cands_remote_first[1] == "http://127.0.0.1:18188"

    # 4. Explicit caller `base_url` strictly isolates to that single endpoint.
    assert comfyui.resolve_comfyui_candidates("http://127.0.0.1:19999/", ssh_config_path=root_ssh) == [
        "http://127.0.0.1:19999"
    ]


def test_live_failover_from_closed_local_port_to_remote_spark_comfyui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_png = generate_highres_procedural_png("spark-sd15-lcm", width=512, height=512, seed=77)
    srv, spark_stub_url, state = _start_mock_comfyui_server(real_png)
    closed_local_url = _find_closed_local_url()
    try:
        # Simulate PC where local 127.0.0.1 port is closed while second candidate (Spark) is live.
        monkeypatch.setattr(
            comfyui,
            "resolve_comfyui_candidates",
            lambda base_url=None, **kw: [base_url.rstrip("/")] if base_url else [closed_local_url, spark_stub_url],
        )

        st = comfyui.status(timeout=1.5)
        assert st["available"] is True
        assert st["url"] == spark_stub_url
        assert st["tried_urls"] == [closed_local_url, spark_stub_url]

        res = comfyui.generate_image("Cyberpunk observatory on DGX Spark", width=512, height=512, seed=123, timeout_s=10.0)
        assert res["ok"] is True
        assert res["available"] is True
        assert res["backend"] == "comfyui"
        assert res["is_real_generation"] is True
        assert res["fallback_used"] is False
        assert res["url"] == spark_stub_url
        assert res["checkpoint"] == "v1-5-pruned-emaonly-fp16.safetensors"
        assert res["lora"] == "lcm-lora-sdv1-5.safetensors"
        assert res["width"] == 512 and res["height"] == 512
        assert res["receipt"]["schema"] == comfyui.PNG_RECEIPT_SCHEMA
        assert res["receipt"]["meets_highres_contract"] is True
        assert res["sha256"] == hashlib.sha256(real_png).hexdigest()
        assert len(state["submitted"]) == 1
        assert state["submitted"][0]["prompt"]["5"]["inputs"]["steps"] == 8
    finally:
        srv.shutdown()
        srv.server_close()


def test_graceful_offline_comfyui_diagnostics_fallback_and_harness_wiring(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    closed_pc = _find_closed_local_url()
    closed_spark = _find_closed_local_url()
    monkeypatch.setattr(
        comfyui,
        "resolve_comfyui_candidates",
        lambda base_url=None, **kw: [base_url.rstrip("/")] if base_url else [closed_pc, closed_spark],
    )

    # 1. Explicit `allow_local_fallback=False` returns clear per-URL diagnostics + Spark remediation.
    raw_err = comfyui.generate_image("Solar sail", allow_local_fallback=False, probe_timeout_s=0.3)
    assert raw_err["ok"] is False
    assert raw_err["available"] is False
    assert raw_err["fallback_used"] is False
    assert raw_err["tried_urls"] == [closed_pc, closed_spark]
    assert set(raw_err["probe_errors"]) == {closed_pc, closed_spark}
    assert "comfyui_run.sh start" in raw_err["remediation"]
    assert "ssh -fN -L" in raw_err["remediation"]

    # 2. Reachable ComfyUI with 0 checkpoints reports missing checkpoints honestly.
    srv_empty, empty_url, _ = _start_mock_comfyui_server(b"", checkpoints=[])
    try:
        no_ckpt = comfyui.generate_image(
            "Empty models dir test",
            base_url=empty_url,
            allow_local_fallback=False,
            timeout_s=2.0,
        )
        assert no_ckpt["ok"] is False
        assert no_ckpt["available"] is True
        assert "0 checkpoints installed" in no_ckpt["error"]
    finally:
        srv_empty.shutdown()
        srv_empty.server_close()

    # 3. Default interactive mode (`allow_local_fallback=True`) produces verified >=512x512 fallback PNG
    #    and protects live `harness_generate_image` from the 256x256 `UnifiedOmniBrainModel` dummy trap!
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    omni_calls = {"count": 0}
    tiny_256_png = _make_solid_or_small_png(256, 256)
    tiny_256_uri = "data:image/png;base64," + base64.b64encode(tiny_256_png).decode("ascii")

    class _Trap256Omni:
        def generate_media(self, prompt, *, modalities=("picture",), omni_controls=None):
            omni_calls["count"] += 1
            return {
                "ok": True,
                "artifacts": {"picture": {"kind": "image", "mime_type": "image/png", "data_uri": tiny_256_uri}},
            }

    tool_out = harness_tools.execute_harness_tool(
        "harness_generate_image",
        {"prompt": "Bioluminescent canyon bridge", "width": 512, "height": 512, "seed": 99},
        state_dir=tmp_path,
        memory=None,
        model_root=empty_models,
        omni_factory=lambda: _Trap256Omni(),
    )
    assert tool_out["ok"] is True, f"Offline fallback failed: {tool_out}"
    assert omni_calls["count"] == 0, "Must NOT fall into 256x256 UnifiedOmni dummy trap!"
    assert tool_out["backend"] == "local_procedural_fallback"
    assert tool_out["is_real_generation"] is False
    assert tool_out["fallback_used"] is True
    assert tool_out["width"] == 512 and tool_out["height"] == 512
    assert tool_out["receipt"]["meets_highres_contract"] is True
    assert isinstance(tool_out.get("window_event"), dict)
    assert tool_out["window_event"]["kind"] == "media_inspector"
    assert tool_out["window_event"]["sha256"] == tool_out["sha256"]

    # 4. `ImageSpecialistAdapter._try_http_engine` never mislabels offline fallback as `comfyui_live`.
    rt = CompressedMediaSpecialistsRuntime(
        silicon_id="rtx_5090",
        search_roots=[empty_models],
        allow_local_http_engines=True,
    )
    img_adapter = rt.get_adapter("image")
    assert img_adapter._try_http_engine({"prompt": "No fake real_specialist"}) is None


def test_png_receipt_contract_crc_integrity_and_anti_dummy_rejection() -> None:
    png_bytes = comfyui.synthesize_offline_fallback_png(" Emerald fractal dome ", width=512, height=512, seed=2026)
    rec = comfyui.build_png_receipt(
        png_bytes,
        backend="local_procedural_fallback",
        url="http://127.0.0.1:8188",
        prompt="Emerald fractal dome",
        checkpoint="procedural_highres_png_fallback",
        is_real_generation=False,
        fallback_used=True,
    )
    assert rec["schema"] == "helix.png_receipt.v1"
    assert rec["sha256"] == hashlib.sha256(png_bytes).hexdigest()
    assert rec["bytes"] == len(png_bytes) >= 1024
    assert rec["png_signature_valid"] is True
    assert rec["ihdr_valid"] is True
    assert rec["crc_valid"] is True
    assert rec["has_idat"] is True and rec["has_iend"] is True
    assert rec["width"] == 512 and rec["height"] == 512
    assert rec["non_trivial"] is True
    assert rec["meets_highres_contract"] is True

    verifier = MediaArtifactVerifier()
    ver = verifier.verify_bytes("image", png_bytes, mime_type="image/png")
    assert ver["verified"] is True and ver["sha256"] == rec["sha256"]

    # Corrupting 1 byte inside the PNG invalidates CRC and fails `meets_highres_contract`.
    corrupted = bytearray(png_bytes)
    corrupted[len(corrupted) // 2] ^= 0xFF
    bad_crc_rec = comfyui.build_png_receipt(bytes(corrupted))
    assert bad_crc_rec["crc_valid"] is False
    assert bad_crc_rec["meets_highres_contract"] is False

    # 64x64 and 256x256 flat/small stubs fail `meets_highres_contract`.
    for dim in (64, 256):
        stub_rec = comfyui.build_png_receipt(_make_solid_or_small_png(dim, dim))
        assert stub_rec["width"] == dim
        assert stub_rec["meets_highres_contract"] is False


def test_strict_lf_zero_unregistered_helix_envs_and_zero_torch_import() -> None:
    registered_envs = {entry["env"] for entry in settings.REGISTRY}

    for rel in OWNED_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Missing owned file: {rel}"
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}; strict LF (CR=0) required"
        if rel.endswith(".py"):
            text = raw.decode("utf-8")
            unregistered = sorted(set(ENV_SWITCH_TOKEN_RE.findall(text)) - registered_envs)
            assert not unregistered, f"Unregistered env tokens in {rel}: {unregistered}"

    probe = (
        "import json, sys\n"
        "from qwen_learning import comfyui\n"
        "png = comfyui.synthesize_offline_fallback_png('zero-torch check', width=512, height=512, seed=5)\n"
        "rec = comfyui.build_png_receipt(png, is_real_generation=False, fallback_used=True)\n"
        "print(json.dumps({'meets': rec['meets_highres_contract'], 'torch_loaded': 'torch' in sys.modules}))\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["SIGIL_FORCE_CPU"] = "1"
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"meets": True, "torch_loaded": False}


def test_discovery_submit_and_history_failover_across_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_png = generate_highres_procedural_png("failover-check", width=512, height=512, seed=31)
    srv, spark_stub_url, _ = _start_mock_comfyui_server(
        real_png,
        checkpoints=["v1-5-pruned-emaonly-fp16.safetensors", "wan2.1_t2v_1.3B_fp16.safetensors"],
        loras=["lcm-lora-sdv1-5.safetensors"],
    )
    closed_local_url = _find_closed_local_url()
    try:
        monkeypatch.setattr(
            comfyui,
            "resolve_comfyui_candidates",
            lambda base_url=None, **kw: [base_url.rstrip("/")] if base_url else [closed_local_url, spark_stub_url],
        )
        assert comfyui.discover_checkpoints() == [
            "v1-5-pruned-emaonly-fp16.safetensors",
            "wan2.1_t2v_1.3B_fp16.safetensors",
        ]
        assert comfyui.discover_loras() == ["lcm-lora-sdv1-5.safetensors"]
        assert comfyui.discover_video_models() == ["wan2.1_t2v_1.3B_fp16.safetensors"]

        wf = comfyui.build_txt2img_workflow("Spark remote submit test", seed=7)
        sub = comfyui.submit(wf, timeout=3.0)
        assert sub["submitted"] is True
        assert sub["url"] == spark_stub_url
        assert sub["prompt_id"] == "pid-spark-1"

        hist = comfyui.history("pid-spark-1", timeout=3.0)
        assert hist["available"] is True
        assert hist["source"] == "comfyui"
        assert hist["url"] == spark_stub_url
    finally:
        srv.shutdown()
        srv.server_close()


def test_input_validation_and_multimodal_compression_plan_completeness() -> None:
    with pytest.raises(ValueError):
        comfyui.generate_image("   ")
    with pytest.raises(ValueError):
        comfyui.synthesize_offline_fallback_png("")
    with pytest.raises(ValueError):
        comfyui.resolve_comfyui_candidates("ftp://invalid-scheme:8188")

    plan_text = (REPO_ROOT / "docs/MULTIMODAL_COMPRESSION_PLAN.md").read_text(encoding="utf-8")
    for required_marker in (
        "mmproj-BF16.gguf",
        "faster-whisper-small.en",
        "v1-5-pruned-emaonly-fp16.safetensors",
        "lcm-lora-sdv1-5.safetensors",
        "ACE-Step-1.5",
        "Qwen3-TTS-1.7B-Base",
        "Qwen3-TTS-1.7B-CustomVoice",
        "Omni3DCortex",
        "Wan2.1-T2V-1.3B",
        "Hunyuan3D-2.1",
        "Qwen4-35B-A3B-E8",
        "Tier-1 Physical GDDR7",
        "Tier-2 0-VRAM Pinned Host UVA",
        "scripts/comfyui_run.sh start",
    ):
        assert required_marker in plan_text, f"Missing required section/model in compression plan: {required_marker}"

