"""Wave 4 voice config visibility, /api/omni/status parity, and privacy-safe voice receipts."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qwen_learning import learned, self_improve, sieve_surgeon_bridge
from qwen_learning.omni_harness import OmniHarnessOrchestrator
from qwen_learning.service import ServiceApp

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_autonomy_unit_loads_inference_env_and_stt_url_strict_lf() -> None:
    unit_path = REPO_ROOT / "deploy" / "helix-autonomy.service"
    raw = unit_path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n"), "helix-autonomy.service must use strict LF line endings"
    text = raw.decode("utf-8")
    stt_line = "Environment=HELIX_VOICE_STT_URL=http://127.0.0.1:18030/transcribe"
    env_file_line = "EnvironmentFile=-/home/nollspark/.config/helix/inference.env"
    assert stt_line in text
    assert env_file_line in text
    # EnvironmentFile must follow Environment= so inference.env overrides win when present.
    assert text.index(stt_line) < text.index(env_file_line)


def test_omni_status_recognizes_both_legacy_and_voice_env_vars(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HELIX_REIMANN_ROOT", str(tmp_path / "_no_provider"))
    old_cache = dict(sieve_surgeon_bridge._SURGEON_CACHE)
    sieve_surgeon_bridge._SURGEON_CACHE.update(loaded=False, module=None, gnfs=None, surgeon=None, error=None)
    try:
        for var in ("HELIX_PIPER_URL", "HELIX_WHISPER_URL", "HELIX_VOICE_TTS_CMD", "HELIX_VOICE_STT_URL"):
            monkeypatch.delenv(var, raising=False)

        orch = OmniHarnessOrchestrator(tmp_path)

        # 1. None configured (or whitespace only) -> False
        monkeypatch.setenv("HELIX_VOICE_TTS_CMD", "   ")
        monkeypatch.setenv("HELIX_VOICE_STT_URL", "")
        st_none = orch.status()
        assert st_none["piper_daemon"] is False
        assert st_none["whisper_stt"] is False

        # 2. Live Spark config (HELIX_VOICE_TTS_CMD + HELIX_VOICE_STT_URL) -> True
        monkeypatch.setenv("HELIX_VOICE_TTS_CMD", "/home/nollspark/helix/scripts/tts_piper.sh")
        monkeypatch.setenv("HELIX_VOICE_STT_URL", "http://127.0.0.1:18030/transcribe")
        st_voice = orch.status()
        assert st_voice["piper_daemon"] is True
        assert st_voice["whisper_stt"] is True

        # 3. Legacy daemon URLs (HELIX_PIPER_URL + HELIX_WHISPER_URL) -> True
        monkeypatch.delenv("HELIX_VOICE_TTS_CMD", raising=False)
        monkeypatch.delenv("HELIX_VOICE_STT_URL", raising=False)
        monkeypatch.setenv("HELIX_PIPER_URL", "http://127.0.0.1:18040")
        monkeypatch.setenv("HELIX_WHISPER_URL", "http://127.0.0.1:18030")
        st_legacy = orch.status()
        assert st_legacy["piper_daemon"] is True
        assert st_legacy["whisper_stt"] is True

        # 4. Partial config (TTS only) -> independent booleans
        monkeypatch.delenv("HELIX_PIPER_URL", raising=False)
        monkeypatch.delenv("HELIX_WHISPER_URL", raising=False)
        monkeypatch.setenv("HELIX_VOICE_TTS_CMD", "/home/nollspark/helix/scripts/tts_piper.sh")
        st_tts_only = orch.status()
        assert st_tts_only["piper_daemon"] is True
        assert st_tts_only["whisper_stt"] is False
    finally:
        sieve_surgeon_bridge._SURGEON_CACHE.clear()
        sieve_surgeon_bridge._SURGEON_CACHE.update(old_cache)


def test_service_voice_endpoints_emit_privacy_safe_receipts_and_feed_self_improve(tmp_path: Path, monkeypatch) -> None:
    app = ServiceApp(SimpleNamespace(state_dir=tmp_path, client=SimpleNamespace(model="stub", base_url="http://127.0.0.1:8091")), token="v-tok")
    hdrs = {"x-qwen-token": "v-tok", "host": "127.0.0.1:8092", "content-type": "application/json"}

    secret_transcript = "top-secret transcript phrase 99123"
    secret_spoken = "private spoken phrase 88456"
    fake_audio_in = b"RIFF_SECRET_IN_AUDIO_BYTES"
    fake_audio_out = b"RIFF_SECRET_OUT_WAV_BYTES"
    in_b64 = base64.b64encode(fake_audio_in).decode("ascii")
    out_b64 = base64.b64encode(fake_audio_out).decode("ascii")

    # 1. Successful STT
    with patch("qwen_learning.voice.transcribe", return_value={"ok": True, "text": secret_transcript, "elapsed_ms": 42.5}):
        code, _ct, raw = app.handle("POST", "/api/voice/transcribe", hdrs, json.dumps({"audio_base64": in_b64}).encode())
        assert code == 200
        body = json.loads(raw)
        assert body == {"ok": True, "text": secret_transcript, "elapsed_ms": 42.5}

    # 2. Failed STT (offline whisper)
    with patch("qwen_learning.voice.transcribe", return_value={"ok": False, "error": "connection refused"}):
        code, _ct, raw = app.handle("POST", "/api/voice/transcribe", hdrs, json.dumps({"audio_base64": in_b64}).encode())
        assert code == 200
        assert json.loads(raw)["ok"] is False

    # 3. Successful TTS
    with patch("qwen_learning.voice.speak", return_value=fake_audio_out):
        code, _ct, raw = app.handle(
            "POST", "/api/voice/speak", hdrs,
            json.dumps({"text": secret_spoken, "voice": "amy", "rate": 175}).encode(),
        )
        assert code == 200
        body = json.loads(raw)
        assert body["format"] == "wav" and body["bytes"] == len(fake_audio_out)
        assert body["audio_base64"] == out_b64

    # 4. Failed TTS (RuntimeError -> HTTP 400 + failed receipt)
    with patch("qwen_learning.voice.speak", side_effect=RuntimeError("piper missing")):
        code, _ct, raw = app.handle(
            "POST", "/api/voice/speak", hdrs,
            json.dumps({"text": secret_spoken, "voice": "lessac"}).encode(),
        )
        assert code == 400
        assert "TTS unavailable" in json.loads(raw)["error"]

    receipts_dir = tmp_path / "receipts"
    assert receipts_dir.is_dir()
    # Zero leftover temp files
    assert list(receipts_dir.glob("*.tmp")) == []
    files = sorted(receipts_dir.glob("*voice*.json"))
    assert len(files) == 4

    records = []
    for path in files:
        raw_text = path.read_text(encoding="utf-8")
        # Strict privacy guarantee: never persist raw transcript, spoken text, or base64 audio
        assert secret_transcript not in raw_text
        assert secret_spoken not in raw_text
        assert in_b64 not in raw_text
        assert out_b64 not in raw_text
        rec = json.loads(raw_text)
        assert rec["schema"] == "helix.voice_receipt.v1"
        assert isinstance(rec["cost"]["elapsed_ms"], (int, float))
        assert isinstance(rec["created_at"], int)
        records.append(rec)

    stt_ok = [r for r in records if r["kind"] == "voice_transcribe" and r["ok"]]
    stt_fail = [r for r in records if r["kind"] == "voice_transcribe" and not r["ok"]]
    tts_ok = [r for r in records if r["kind"] == "voice_speak" and r["ok"]]
    tts_fail = [r for r in records if r["kind"] == "voice_speak" and not r["ok"]]
    assert len(stt_ok) == 1 and stt_ok[0]["status"] == "verified"
    assert stt_ok[0]["input_bytes"] == len(fake_audio_in)
    assert stt_ok[0]["transcript_chars"] == len(secret_transcript)
    assert stt_ok[0]["backend_elapsed_ms"] == 42.5
    assert len(stt_fail) == 1 and stt_fail[0]["status"] == "failed" and "connection refused" in stt_fail[0]["error"]
    assert len(tts_ok) == 1 and tts_ok[0]["status"] == "verified"
    assert tts_ok[0]["text_chars"] == len(secret_spoken) and tts_ok[0]["audio_bytes"] == len(fake_audio_out)
    assert tts_ok[0]["voice"] == "amy" and tts_ok[0]["rate"] == 175
    assert len(tts_fail) == 1 and tts_fail[0]["status"] == "failed" and tts_fail[0]["audio_bytes"] == 0
    assert "piper missing" in tts_fail[0]["error"]

    # Verify self_improve and learned both see the voice evidence cleanly!
    monkeypatch.setenv("HELIX_VOICE_STT_URL", "http://127.0.0.1:18030/transcribe")
    monkeypatch.setenv("HELIX_VOICE_TTS_CMD", "/home/nollspark/helix/scripts/tts_piper.sh")
    ev = self_improve._domain_evidence(tmp_path)["voice"]
    assert ev == {"stt_configured": True, "tts_configured": True, "voice_receipts": 4}

    rel, lfiles, _complete = learned._receipts_state(tmp_path)
    assert rel == "receipts" and len(lfiles) == 4


def test_voice_receipt_write_failure_never_breaks_voice_endpoint(tmp_path: Path) -> None:
    app = ServiceApp(SimpleNamespace(state_dir=tmp_path, client=SimpleNamespace(model="stub", base_url="http://127.0.0.1:8091")), token="v-tok")
    hdrs = {"x-qwen-token": "v-tok", "host": "127.0.0.1:8092", "content-type": "application/json"}
    audio_b64 = base64.b64encode(b"RIFF1234").decode("ascii")

    with patch("qwen_learning.voice.speak", return_value=b"RIFFwav"), patch("qwen_learning.service.os.replace", side_effect=OSError("disk full")):
        code, _ct, raw = app.handle("POST", "/api/voice/speak", hdrs, json.dumps({"text": "hello"}).encode())
        assert code == 200
        assert json.loads(raw)["bytes"] == 7

    with patch("qwen_learning.voice.transcribe", return_value={"ok": True, "text": "ok"}), patch("qwen_learning.service.os.replace", side_effect=OSError("disk full")):
        code, _ct, raw = app.handle("POST", "/api/voice/transcribe", hdrs, json.dumps({"audio_base64": audio_b64}).encode())
        assert code == 200
        assert json.loads(raw)["text"] == "ok"

    receipts_dir = tmp_path / "receipts"
    if receipts_dir.is_dir():
        assert list(receipts_dir.glob("*.tmp")) == []


def test_voice_endpoints_and_receipts_stay_zero_torch_in_subprocess() -> None:
    probe = r"""
import base64, json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qwen_learning.service import ServiceApp

with tempfile.TemporaryDirectory() as td:
    st = Path(td)
    app = ServiceApp(SimpleNamespace(state_dir=st, client=SimpleNamespace(model="stub", base_url="http://127.0.0.1:8091")), token="zt-v")
    hdrs = {"x-qwen-token": "zt-v", "host": "127.0.0.1:8092", "content-type": "application/json"}
    with patch("qwen_learning.voice.transcribe", return_value={"ok": True, "text": "hello"}), patch("qwen_learning.voice.speak", return_value=b"RIFFwav"):
        c1, _, _ = app.handle("POST", "/api/voice/transcribe", hdrs, json.dumps({"audio_base64": base64.b64encode(b"RIFF").decode()}).encode())
        c2, _, _ = app.handle("POST", "/api/voice/speak", hdrs, json.dumps({"text": "hello"}).encode())
    receipts = sorted((st / "receipts").glob("*voice*.json"))
    print(json.dumps({"c1": c1, "c2": c2, "receipt_count": len(receipts), "torch_loaded": "torch" in sys.modules}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run([sys.executable, "-B", "-c", probe], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"c1": 200, "c2": 200, "receipt_count": 2, "torch_loaded": False}
