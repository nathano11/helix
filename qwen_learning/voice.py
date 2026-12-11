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


def _try_neural_tts_cascade(
    text: str,
    *,
    voice: str | None = None,
    rate: int | None = None,
) -> bytes | None:
    """Try upgraded zero-torch neural TTS backends (Kokoro-82M / Piper High HTTP) before CLI fallback."""
    kokoro_url = str(os.environ.get("KOKORO_TTS_URL") or "").strip()
    piper_url = str(os.environ.get("HELIX_PIPER_URL") or "").strip()
    import importlib.util  # noqa: PLC0415

    has_kokoro_py = importlib.util.find_spec("kokoro") is not None
    if not (kokoro_url or piper_url or has_kokoro_py):
        return None
    from .omni_voice_identity import (  # noqa: PLC0415
        NeuralVoiceEngine,
        VoiceIdentityProfile,
        sanitize_voice_id,
    )

    state_dir = os.environ.get("HELIX_STATE_DIR") or "state"
    eng = NeuralVoiceEngine(kokoro_url=kokoro_url, piper_url=piper_url, tts_cmd="", state_dir=state_dir)
    prof = eng.store.load_profile()
    if voice:
        slug = sanitize_voice_id(voice, "")
        saved_path = eng.store.profiles_dir / f"{slug}.json" if slug else None
        if saved_path is not None and saved_path.is_file():
            prof = eng.store.load_profile(slug)
        else:
            prof = VoiceIdentityProfile.from_dict(prof.to_dict())
            prof.piper_voice = voice[:64]
            if any(voice.startswith(p) for p in ("af_", "am_", "bf_", "bm_")) or "+" in voice:
                prof.kokoro_voice_blend = {voice[:64]: 1.0}
    if rate is not None:
        prof = VoiceIdentityProfile.from_dict(prof.to_dict())
        prof.prosody.speed = max(0.5, min(2.0, float(rate) / 175.0))
    res = eng.synthesize(text, profile=prof, allow_native_fallback=False)
    if res.get("ok") and isinstance(res.get("wav_bytes"), (bytes, bytearray)):
        return bytes(res["wav_bytes"])
    return None


def _windows_sapi_speak(
    text: str,
    *,
    voice: str | None = None,
    rate: int | None = None,
) -> bytes | None:
    """Clean native Windows SAPI5 WAV synthesis via System.Speech (zero dependencies)."""
    import sys
    import tempfile
    from pathlib import Path
    if sys.platform != "win32":
        return None
    # Map WPM rate (50..300, default 175) to SAPI Rate (-10..10, 0 = normal)
    sapi_rate = 0
    if rate is not None:
        sapi_rate = max(-6, min(6, int(round((float(rate) - 175.0) / 25.0))))
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="helix_sapi_", suffix=".wav", delete=False) as tf:
            tmp_path = Path(tf.name)
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = [int]$env:HELIX_SAPI_RATE; "
            "if ($env:HELIX_SAPI_VOICE) { "
            "  $match = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Name -like ('*' + $env:HELIX_SAPI_VOICE + '*') } | Select-Object -First 1; "
            "  if ($match) { $s.SelectVoice($match.VoiceInfo.Name) } "
            "}; "
            "$s.SetOutputToWaveFile($env:HELIX_SAPI_OUT); "
            "$txt = [Console]::In.ReadToEnd(); "
            "$s.Speak($txt); "
            "$s.Dispose()"
        )
        env = dict(os.environ)
        env["HELIX_SAPI_RATE"] = str(sapi_rate)
        env["HELIX_SAPI_VOICE"] = (voice or "")[:64]
        env["HELIX_SAPI_OUT"] = str(tmp_path)
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            input=text[:2000].encode("utf-8"),
            env=env,
            capture_output=True,
            timeout=45,
        )
        if res.returncode == 0 and tmp_path.is_file():
            wav_bytes = tmp_path.read_bytes()
            if len(wav_bytes) >= 44 and wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE":
                return wav_bytes
    except Exception:
        return None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return None


def speak(text: str, tts_cmd: str | None = None, *,
          voice: str | None = None, rate: int | None = None) -> bytes:
    """Text-to-speech via upgraded neural TTS (Kokoro-82M / Piper High), native
    Windows SAPI5 speech, or configured command (HELIX_VOICE_TTS_CMD / espeak-ng).

    Never synthesizes creepy synthetic formant buzz as a fake voice.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("speak needs non-empty text")
    if tts_cmd is None:
        neural_wav = _try_neural_tts_cascade(text, voice=voice, rate=rate)
        if neural_wav is not None:
            return neural_wav
    configured_cmd = tts_cmd or os.environ.get("HELIX_VOICE_TTS_CMD")
    if not configured_cmd:
        sapi_wav = _windows_sapi_speak(text, voice=voice, rate=rate)
        if sapi_wav is not None:
            return sapi_wav
    import shlex
    command = shlex.split(configured_cmd or " ".join(DEFAULT_TTS_CMD))
    env = dict(os.environ)
    eff_voice = voice
    eff_rate = rate
    if eff_voice:
        env["HELIX_TTS_VOICE"] = eff_voice[:64]
    if eff_rate:
        env["HELIX_TTS_RATE"] = str(int(eff_rate))
    try:
        result = subprocess.run(command, input=text[:2000].encode(), env=env,
                                capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("TTS command failed: " + str(exc)[:200]) from exc
    if result.returncode != 0:
        raise RuntimeError("TTS command exited " + str(result.returncode)
                           + ": " + result.stderr.decode("utf-8", "replace")[:200])
    return result.stdout
