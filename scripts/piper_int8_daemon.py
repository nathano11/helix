#!/usr/bin/env python3
"""Persistent Piper TTS daemon with optional ONNX dynamic-INT8 quantization.

Eliminates the ~300--600 ms per-utterance cold start in scripts/tts_piper.sh
(which spawns python3 + reloads the 61 MB ONNX voice model on every reply).
Preloads voice sessions in memory and serves loopback HTTP:
  GET  /health
  POST /speak   {"text": "...", "voice": "amy", "rate": 170} -> audio/wav

Optional ``--quantize-int8`` compresses Piper ONNX voice models (~61 MB -> ~16 MB,
~3.8x smaller RAM and faster CPU/ARMv9 inference) into a cache dir without
modifying the original ONNX files.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_TEXT = 4000
MAX_BODY = 65536


def quantize_onnx_int8(src_onnx: Path, dst_onnx: Path) -> Path:
    """Dynamically quantize a Piper ONNX voice model to INT8 (read-only source)."""
    if dst_onnx.is_file():
        return dst_onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415

    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_onnx.with_suffix(".onnx.tmp")
    quantize_dynamic(str(src_onnx), str(tmp), weight_type=QuantType.QInt8)
    tmp.replace(dst_onnx)
    # Copy sidecar .onnx.json config required by Piper
    src_cfg = Path(str(src_onnx) + ".json")
    dst_cfg = Path(str(dst_onnx) + ".json")
    if src_cfg.is_file() and not dst_cfg.is_file():
        dst_cfg.write_bytes(src_cfg.read_bytes())
    return dst_onnx


class PersistentPiperPool:
    """Thread-safe warm cache of loaded PiperVoice instances."""

    def __init__(self, voice_dir: Path, *, use_int8: bool = False, cache_dir: Path | None = None):
        self.voice_dir = voice_dir.resolve()
        self.use_int8 = use_int8
        self.cache_dir = (cache_dir or (self.voice_dir / "int8-cache")).resolve()
        self._voices: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _resolve_model(self, voice: str) -> Path:
        clean = (voice or "amy").strip()
        for cand in (
            self.voice_dir / f"en_US-{clean}-low.onnx",
            self.voice_dir / f"{clean}.onnx",
            self.voice_dir / "en_US-amy-low.onnx",
        ):
            if cand.is_file():
                if self.use_int8:
                    try:
                        return quantize_onnx_int8(cand, self.cache_dir / f"{cand.stem}.int8.onnx")
                    except Exception:
                        return cand
                return cand
        raise FileNotFoundError(f"No Piper ONNX voice found for {voice!r} under {self.voice_dir}")

    def _get_voice(self, voice: str):
        key = (voice or "amy").strip()
        with self._lock:
            if key in self._voices:
                return self._voices[key]
            from piper.voice import PiperVoice  # noqa: PLC0415

            model_path = self._resolve_model(key)
            loaded = PiperVoice.load(str(model_path))
            self._voices[key] = loaded
            return loaded

    def speak_wav(self, text: str, *, voice: str = "amy", rate: float = 170.0) -> tuple[bytes, dict[str, Any]]:
        t0 = time.perf_counter()
        pv = self._get_voice(voice)
        clamped_rate = max(50.0, min(300.0, float(rate)))
        length_scale = round(max(0.55, min(3.4, 170.0 / clamped_rate)), 4)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_f:
            try:
                from piper.config import SynthesisConfig  # noqa: PLC0415
                cfg = SynthesisConfig(length_scale=length_scale)
                pv.synthesize_wav(text[:MAX_TEXT], wav_f, syn_config=cfg)
            except Exception:
                pv.synthesize(text[:MAX_TEXT], wav_f, length_scale=length_scale)
        wav_bytes = buf.getvalue()
        return wav_bytes, {
            "voice": voice,
            "length_scale": length_scale,
            "int8": self.use_int8,
            "bytes": len(wav_bytes),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


POOL: PersistentPiperPool | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "helix-piper-daemon/1.0"

    def log_message(self, fmt, *args):
        print("[helix-piper] " + (fmt % args), flush=True)

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {
                "ok": True,
                "loaded_voices": sorted(POOL._voices.keys()) if POOL else [],
                "int8": bool(POOL.use_int8) if POOL else False,
            })
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/speak":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_BODY:
                raise ValueError("invalid body length")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            text = str(body.get("text") or "").strip()
            if not text:
                raise ValueError("text must be non-empty")
            voice = str(body.get("voice") or "amy")
            rate = float(body.get("rate") or 170.0)
            assert POOL is not None
            wav_bytes, info = POOL.speak_wav(text, voice=voice, rate=rate)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("X-Helix-TTS-Ms", str(info["elapsed_ms"]))
            self.end_headers()
            self.wfile.write(wav_bytes)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": type(exc).__name__ + ": " + str(exc)[:200]})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18031)
    parser.add_argument("--voice-dir", default="/home/nollspark/voices")
    parser.add_argument("--quantize-int8", action="store_true")
    parser.add_argument("--preload", nargs="*", default=["amy"])
    args = parser.parse_args(argv)

    global POOL
    POOL = PersistentPiperPool(Path(args.voice_dir), use_int8=args.quantize_int8)
    for v in args.preload:
        try:
            POOL._get_voice(v)
            print(f"[helix-piper] preloaded voice={v} int8={args.quantize_int8}", flush=True)
        except Exception as exc:
            print(f"[helix-piper] preload skipped for {v}: {exc}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[helix-piper] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
