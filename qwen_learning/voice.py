"""Voice: speech-to-text through the Spark's whisper server and
text-to-speech through an env-configurable command.

Verified on the Spark (2026-12): uvicorn whisper_server:app serves
POST /transcribe on 0.0.0.0:18030 taking raw audio bytes
(Content-Type: audio/wav) and replying {"ok": true, "text": "...",
"elapsed_ms": N} - probed live with garbage bytes returning ok/true and
an empty text. No TTS daemon runs on the Spark (no piper/espeak-ng), so
speak() shells out to HELIX_VOICE_TTS_CMD (default espeak-ng producing a
wav); install espeak-ng there or point the env at any TTS command that
reads text from stdin and writes wav bytes to stdout.
"""
from __future__ import annotations

import os
import subprocess

DEFAULT_STT_URL = "http://192.168.68.68:18030/transcribe"
DEFAULT_TTS_CMD = ["espeak-ng", "--stdin", "--stdout", "-w", "-"]
MAX_AUDIO_BYTES = 1 << 22  # 4 MiB audio per request


def transcribe(audio_bytes: bytes, stt_url: str | None = None,
               timeout: int = 120) -> dict:
    """Send raw audio to the whisper endpoint; returns its reply."""
    if not isinstance(audio_bytes, (bytes, bytearray)):
        raise TypeError("transcribe expects audio bytes")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("audio too large (4 MiB cap)")
    url = stt_url or os.environ.get("HELIX_VOICE_STT_URL") or DEFAULT_STT_URL
    import json
    import urllib.error
    import urllib.request
    request = urllib.request.Request(url, data=bytes(audio_bytes), method="POST")
    request.add_header("Content-Type", "audio/wav")
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 300)) as response:
            payload = json.loads(response.read(1 << 20))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)[:200]}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "non-JSON transcription reply"}
    return {"ok": bool(payload.get("ok", "text" in payload)),
            "text": str(payload.get("text", ""))[:4000],
            "elapsed_ms": payload.get("elapsed_ms")}


def speak(text: str, tts_cmd: str | None = None, *,
          voice: str | None = None, rate: int | None = None) -> bytes:
    """Text-to-speech via the configured command (stdin text, stdout wav).

    `voice` and `rate` are passed to the command through HELIX_TTS_VOICE and
    HELIX_TTS_RATE so a small local model (e.g. Piper) can select its voice
    file and speaking rate without hard-coding a specific engine here.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("speak needs non-empty text")
    import shlex
    command = shlex.split(tts_cmd or os.environ.get("HELIX_VOICE_TTS_CMD")
                          or " ".join(DEFAULT_TTS_CMD))
    env = dict(os.environ)
    if voice:
        env["HELIX_TTS_VOICE"] = voice[:64]
    if rate:
        env["HELIX_TTS_RATE"] = str(int(rate))
    try:
        result = subprocess.run(command, input=text[:2000].encode(), env=env,
                                capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("TTS command failed: " + str(exc)[:200]) from exc
    if result.returncode != 0:
        raise RuntimeError("TTS command exited " + str(result.returncode)
                           + ": " + result.stderr.decode("utf-8", "replace")[:200])
    return result.stdout
