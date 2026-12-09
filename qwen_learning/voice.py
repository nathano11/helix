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


def speak(text: str, tts_cmd: str | None = None, *,
          voice: str | None = None, rate: int | None = None) -> bytes:
    """Text-to-speech via upgraded neural TTS (Kokoro-82M / Piper High) or configured command.

    When `tts_cmd` is omitted and a zero-torch neural TTS backend is configured
    (`KOKORO_TTS_URL`, `HELIX_PIPER_URL`, or installed `kokoro` package), cascades
    through `NeuralVoiceEngine` using HELIX's active `VoiceIdentityProfile` before
    falling back to `HELIX_VOICE_TTS_CMD` / `espeak-ng`. Passing `tts_cmd` explicitly
    runs that exact command directly with `HELIX_TTS_VOICE` and `HELIX_TTS_RATE`.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("speak needs non-empty text")
    if tts_cmd is None:
        neural_wav = _try_neural_tts_cascade(text, voice=voice, rate=rate)
        if neural_wav is not None:
            return neural_wav
    import shlex
    command = shlex.split(tts_cmd or os.environ.get("HELIX_VOICE_TTS_CMD")
                          or " ".join(DEFAULT_TTS_CMD))
    env = dict(os.environ)
    eff_voice = voice
    eff_rate = rate
    active_prof = None
    if tts_cmd is None and (os.environ.get("HELIX_STATE_DIR") or "").strip():
        try:
            from .omni_voice_identity import VoiceIdentityStore  # noqa: PLC0415

            store = VoiceIdentityStore(os.environ["HELIX_STATE_DIR"])
            if store.active_path.is_file():
                active_prof = store.load_profile()
                if eff_voice is None:
                    eff_voice = active_prof.piper_voice
                if eff_rate is None and abs(float(active_prof.prosody.speed) - 1.0) > 0.02:
                    eff_rate = max(50, min(300, int(round(175.0 * float(active_prof.prosody.speed)))))
        except Exception:
            active_prof = None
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
    wav_out = result.stdout
    if (
        tts_cmd is None
        and active_prof is not None
        and len(wav_out) >= 44
        and wav_out[:4] == b"RIFF"
        and wav_out[8:12] == b"WAVE"
    ):
        try:
            from .omni_voice_identity import apply_voice_identity_postprocess  # noqa: PLC0415

            wav_out = apply_voice_identity_postprocess(wav_out, active_prof)
        except Exception:
            pass
    return wav_out
