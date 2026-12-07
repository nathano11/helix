#!/usr/bin/env python3
"""HELIX isolated music-generation service (loopback, default 127.0.0.1:8189).

Why a separate service instead of ComfyUI audio nodes:
  * the validated base image has no torchaudio (the upstream arm64 torchaudio
    wheel is ABI-incompatible with the NGC torch 2.9 build), and the ComfyUI
    ACE-Step nodes need a 10 GiB model - far beyond the ~5.7 GiB of GPU memory
    that is free while llama-server is resident;
  * MusicGen-small (300M, ~2.4 GiB fp32) does fit, supports true audio
    continuation through transformers' audio-prompt path, and can also fall
    back to CPU when the GPU is too full.

HTTP surface is intentionally ComfyUI-shaped so the same HELIX bridge and
operator scripts can talk to it:
  GET  /system_stats          service + device + model state
  GET  /health
  GET  /queue
  POST /prompt                {"prompt": <helix_music preset>}
  GET  /history/<prompt_id>   ComfyUI-style status/outputs
  GET  /view?filename=&subfolder=&type=output
  POST /free                  unload the model from GPU/CPU

Preset format (stored as HELIX-owned workflow JSON, see docs/COMFYUI.md):
  {
    "helix_music": {
      "model": "facebook/musicgen-small",
      "mode": "text2music" | "continue",
      "prompt": "calm ambient pads, warm analog synths, 72 bpm",
      "duration_s": 8.0,
      "input_audio": {"filename": "music/base.wav"}   # only for continue
      "seed": 7, "guidance_scale": 3.0, "temperature": 1.0, "top_k": 250
    },
    "output": {"filename_prefix": "helix-music/test"}
  }

Every generated WAV gets a sidecar <name>.json receipt (model, prompt, seed,
duration, device, elapsed, license note) so runs are reproducible and the
HELIX style/metadata library can point at real artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

MODEL_ID = "facebook/musicgen-small"
MODEL_LICENSE = "CC-BY-NC-4.0 (Meta MusicGen small; non-commercial use only)"
SAMPLE_RATE_HINT = 32000
TOKENS_PER_SECOND = 50.0
MAX_TEXT = 4000
MAX_SECONDS = 60.0
MAX_BODY = 2 << 20
GPU_FREE_REQUIRED_BYTES = int(3.2 * 2 ** 30)
ALLOWED_MODES = {"text2music", "continue"}
ALLOWED_KEYS = {"model", "mode", "prompt", "duration_s", "input_audio", "seed",
                "guidance_scale", "temperature", "top_k", "notes", "tags"}


def _log(message: str) -> None:
    print("[helix-music] " + message, flush=True)


def _clamp(value, low, high, default):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    return min(high, max(low, value))


class MusicGenerator:
    """Lazily loads MusicGen-small, serialises generation, unloads when idle."""

    def __init__(self, data_root: Path, requested_device: str = "auto", idle_unload_s: float = 600.0):
        self.data_root = data_root.resolve()
        self.model_dir = self.data_root / "music" / "models" / "musicgen-small"
        self.output_root = self.data_root / "output"
        self.requested_device = requested_device
        self.idle_unload_s = idle_unload_s
        self._torch = None
        self._model = None
        self._processor = None
        self._device = None
        self._lock = threading.Lock()
        self._job_lock = threading.Lock()
        self._last_used = 0.0
        self._jobs: dict = {}
        self._stopping = False
        threading.Thread(target=self._idle_watchdog, name="idle-watchdog", daemon=True).start()

    # -- runtime ---------------------------------------------------------
    def _torch_module(self):
        if self._torch is None:
            import torch  # noqa: PLC0415 - deliberate lazy import
            self._torch = torch
        return self._torch

    def _choose_device(self) -> str:
        if self.requested_device != "auto":
            return self.requested_device
        torch = self._torch_module()
        if not torch.cuda.is_available():
            return "cpu"
        try:
            free, _total = torch.cuda.mem_get_info()
        except Exception:
            return "cpu"
        return "cuda" if free >= GPU_FREE_REQUIRED_BYTES else "cpu"

    def _load(self):
        if self._model is not None:
            self._last_used = time.time()
            return
        torch = self._torch_module()
        from transformers import AutoProcessor, MusicgenForConditionalGeneration  # noqa: PLC0415
        if not self.model_dir.is_dir():
            raise RuntimeError("music weights missing: " + str(self.model_dir))
        device = self._choose_device()
        _log("loading " + str(self.model_dir) + " on " + device)
        started = time.time()
        model = MusicgenForConditionalGeneration.from_pretrained(
            str(self.model_dir), torch_dtype=torch.float32)
        model.eval().to(device)
        processor = AutoProcessor.from_pretrained(str(self.model_dir))
        self._model, self._processor, self._device = model, processor, device
        self._last_used = time.time()
        _log("model loaded on " + device + " in %.1fs" % (time.time() - started))

    def unload(self, reason: str = "request") -> bool:
        if self._model is None:
            return False
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            self._processor = None
            if self._torch is not None and self._torch.cuda.is_available():
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass
            _log("model unloaded (" + reason + ")")
            return True

    def _idle_watchdog(self):
        while not self._stopping:
            time.sleep(30.0)
            if (self._model is not None and self.idle_unload_s > 0
                    and time.time() - self._last_used > self.idle_unload_s):
                self.unload("idle timeout")

    # -- jobs ------------------------------------------------------------
    def submit(self, preset: dict) -> dict:
        spec = self.validate(preset)
        prompt_id = uuid.uuid4().hex
        self._jobs[prompt_id] = {"prompt_id": prompt_id, "status": "pending",
                                 "created": time.time(), "preset": spec,
                                 "outputs": {}, "error": None}
        threading.Thread(target=self._run_job, args=(prompt_id, spec),
                         name="music-job", daemon=True).start()
        return {"prompt_id": prompt_id, "number": len(self._jobs), "node_errors": {}}

    def validate(self, payload) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("preset must be an object")
        if "helix_music" in payload:
            spec = dict(payload.get("helix_music") or {})
            output = payload.get("output") or {}
        else:
            spec, output = dict(payload), {}
        unknown = set(spec) - ALLOWED_KEYS
        if unknown:
            raise ValueError("unknown helix_music keys: " + ", ".join(sorted(unknown)))
        model = str(spec.get("model", MODEL_ID))
        if model not in (MODEL_ID, "musicgen-small", "facebook/musicgen-small"):
            raise ValueError("only " + MODEL_ID + " is installed")
        mode = str(spec.get("mode", "text2music"))
        if mode not in ALLOWED_MODES:
            raise ValueError("mode must be one of " + ", ".join(sorted(ALLOWED_MODES)))
        prompt = spec.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > MAX_TEXT:
            raise ValueError("prompt exceeds " + str(MAX_TEXT) + " characters")
        duration = _clamp(spec.get("duration_s", 8.0), 0.5, MAX_SECONDS, 8.0)
        input_audio = spec.get("input_audio")
        if mode == "continue":
            if not isinstance(input_audio, dict) or not input_audio.get("filename"):
                raise ValueError("continue mode needs input_audio.filename")
        elif input_audio is not None:
            raise ValueError("input_audio is only valid with mode=continue")
        prefix = str((output or {}).get("filename_prefix", "helix-music/music"))
        if not prefix or len(prefix) > 200 or ".." in prefix.split("/"):
            raise ValueError("output.filename_prefix is not a safe relative path")
        return {"model": MODEL_ID, "mode": mode, "prompt": prompt.strip(),
                "duration_s": duration, "input_audio": input_audio,
                "seed": int(_clamp(spec.get("seed", 0), 0, 2 ** 63 - 1, 0)),
                "guidance_scale": _clamp(spec.get("guidance_scale", 3.0), 0.0, 20.0, 3.0),
                "temperature": _clamp(spec.get("temperature", 1.0), 0.01, 2.0, 1.0),
                "top_k": int(_clamp(spec.get("top_k", 250), 0, 2048, 250)),
                "tags": list(spec.get("tags") or [])[:16],
                "notes": str(spec.get("notes") or "")[:1000],
                "filename_prefix": prefix}

    def _resolve_input(self, rel: dict) -> Path:
        subfolder = str(rel.get("subfolder") or "")
        filename = str(rel.get("filename") or "")
        if rel.get("type") not in (None, "output"):
            raise ValueError("input_audio.type must be output")
        candidate = (self.output_root / subfolder / filename).resolve()
        if self.output_root.resolve() not in candidate.parents:
            raise ValueError("input_audio escapes the output directory")
        if not candidate.is_file():
            raise ValueError("input_audio not found: " + str(candidate))
        return candidate

    @staticmethod
    def _read_wav(path: Path) -> np.ndarray:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
        if width != 2:
            raise ValueError("input_audio must be 16-bit PCM wav (got " + str(width * 8) + "-bit)")
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return data, rate

    @staticmethod
    def _resample(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
        if src == dst:
            return samples
        from math import gcd
        divisor = gcd(src, dst)
        up, down = dst // divisor, src // divisor
        import scipy.signal  # noqa: PLC0415 - installed with ComfyUI scipy requirement
        return scipy.signal.resample_poly(samples, up, down).astype(np.float32)

    @staticmethod
    def _write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
        pcm = np.clip(samples, -1.0, 1.0)
        pcm = (pcm * 32767.0).round().astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(pcm.tobytes())

    def _run_job(self, prompt_id: str, spec: dict) -> None:
        job = self._jobs[prompt_id]
        job["status"] = "running"
        job["started"] = time.time()
        try:
            with self._job_lock:
                self._generate(prompt_id, spec)
            job["status"] = "success"
        except Exception as exc:  # keep the service alive, report honestly
            job["status"] = "error"
            job["error"] = str(exc)[:2000]
            job["traceback"] = traceback.format_exc()[-4000:]
            _log("job " + prompt_id + " failed: " + str(exc))
            _log(job["traceback"][-1200:])
        finally:
            job["completed_at"] = time.time()
            self._last_used = time.time()

    def _generate(self, prompt_id: str, spec: dict) -> None:
        torch = self._torch_module()
        self._load()
        model, processor, device = self._model, self._processor, self._device
        started = time.time()
        encoding = processor(text=[spec["prompt"]], padding=True, return_tensors="pt")
        encoding = {key: value.to(device) for key, value in encoding.items()}
        generate_kwargs = {"do_sample": True,
                           "guidance_scale": spec["guidance_scale"],
                           "temperature": spec["temperature"],
                           "top_k": spec["top_k"],
                           "max_new_tokens": int(round(spec["duration_s"] * TOKENS_PER_SECOND))}
        if spec["seed"]:
            torch.manual_seed(spec["seed"])
        sample_rate = SAMPLE_RATE_HINT
        prompt_seconds = 0.0
        if spec["mode"] == "continue":
            path = self._resolve_input(spec["input_audio"])
            samples, rate = self._read_wav(path)
            prompt_seconds = len(samples) / float(rate)
            samples = self._resample(samples, rate, sample_rate)
            # EnCodec expects (batch, channels, samples); mono MusicGen-small.
            generate_kwargs["input_values"] = (
                torch.from_numpy(samples).reshape(1, 1, -1).to(device))
        with torch.no_grad():
            audio = model.generate(**encoding, **generate_kwargs)
        waveform = audio[0].detach().float().cpu().numpy()
        if waveform.ndim == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(axis=0)
        waveform = np.asarray(waveform).reshape(-1)
        elapsed = time.time() - started
        stamp = time.strftime("%Y%m%d-%H%M%S")
        prefix = spec["filename_prefix"].strip("/")
        target_dir = (self.output_root / prefix).resolve()
        if self.output_root.resolve() not in target_dir.parents:
            raise ValueError("output prefix escapes the output directory")
        target_dir.mkdir(parents=True, exist_ok=True)
        name = "%s_%s_%s" % (stamp, prompt_id[:8], spec["mode"])
        wav_path = target_dir / (name + ".wav")
        self._write_wav(wav_path, waveform, sample_rate)
        digest = hashlib.sha256(wav_path.read_bytes()).hexdigest()
        receipt = {
            "model": MODEL_ID, "license": MODEL_LICENSE, "prompt_id": prompt_id,
            "mode": spec["mode"], "prompt": spec["prompt"], "duration_s": spec["duration_s"],
            "prompt_audio_s": round(prompt_seconds, 3),
            "generated_audio_s": round(len(waveform) / float(sample_rate), 3),
            "sample_rate": sample_rate, "seed": spec["seed"],
            "guidance_scale": spec["guidance_scale"], "temperature": spec["temperature"],
            "top_k": spec["top_k"], "device": device, "elapsed_s": round(elapsed, 2),
            "filename": wav_path.name, "subfolder": str(wav_path.parent.relative_to(self.output_root)),
            "sha256": digest, "bytes": wav_path.stat().st_size,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "tags": spec["tags"], "notes": spec["notes"],
        }
        receipt_path = wav_path.with_suffix(".json")
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        job = self._jobs[prompt_id]
        job["outputs"] = {"audio": [{"filename": wav_path.name,
                                     "subfolder": receipt["subfolder"],
                                     "type": "output"}]}
        job["receipt"] = receipt
        job["elapsed_s"] = receipt["elapsed_s"]

    # -- introspection ---------------------------------------------------
    def stats(self) -> dict:
        torch = None
        try:
            torch = self._torch_module()
        except Exception:
            pass
        devices = []
        if torch is not None and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                devices.append({"name": torch.cuda.get_device_name(0),
                                "type": "cuda", "vram_free": free, "vram_total": total})
            except Exception:
                devices.append({"name": "cuda", "type": "cuda"})
        else:
            devices.append({"name": "cpu", "type": "cpu"})
        return {"system": {"os": os.name, "python_version": sys.version.split()[0],
                           "helix_music": True},
                "devices": devices,
                "helix_music": {"available": True, "model": MODEL_ID,
                                "model_license": MODEL_LICENSE,
                                "weights_dir": str(self.model_dir),
                                "loaded": self._model is not None,
                                "device": self._device,
                                "requested_device": self.requested_device,
                                "idle_unload_s": self.idle_unload_s,
                                "max_seconds": MAX_SECONDS,
                                "output_root": str(self.output_root)}}

    def history(self, prompt_id: str) -> dict:
        job = self._jobs.get(prompt_id)
        if job is None:
            return {}
        status = job["status"]
        if status in ("pending", "running"):
            body = {"status_str": "running" if status == "running" else "queued",
                    "completed": False,
                    "messages": [["execution_start", {"prompt_id": prompt_id}]]}
        elif status == "error":
            body = {"status_str": "error", "completed": False,
                    "messages": [["execution_error", {"prompt_id": prompt_id,
                                                      "exception_message": job.get("error")}]]}
        else:
            body = {"status_str": "success", "completed": True,
                    "messages": [["execution_start", {"prompt_id": prompt_id}],
                                 ["execution_success", {"prompt_id": prompt_id}]]}
        return {prompt_id: {"prompt_id": prompt_id, "status": body,
                            "outputs": job.get("outputs") or {},
                            "receipt": job.get("receipt"),
                            "elapsed_s": job.get("elapsed_s"),
                            "error": job.get("error")}}

    def resolve_view(self, filename: str, subfolder: str) -> Path:
        candidate = (self.output_root / subfolder / filename).resolve()
        if self.output_root.resolve() not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(filename)
        return candidate


GENERATOR: MusicGenerator | None = None


class Handler(BaseHTTPRequestHandler):
    server_version = "helix-music/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet, bounded logs
        _log("%s %s" % (self.command, self.path))

    def _send(self, code: int, payload: dict, content_type: str = "application/json") -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav" if path.suffix == ".wav" else "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", 'inline; filename="%s"' % path.name)
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            raise ValueError("request body missing or too large")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/system_stats":
                self._send(200, GENERATOR.stats())
            elif parsed.path == "/health":
                self._send(200, {"ok": True, "loaded": GENERATOR._model is not None})
            elif parsed.path == "/queue":
                self._send(200, {"queue_running": [], "queue_pending": []})
            elif parsed.path.startswith("/history/"):
                prompt_id = parsed.path[len("/history/"):]
                self._send(200, GENERATOR.history(prompt_id))
            elif parsed.path == "/view":
                query = urllib.parse.parse_qs(parsed.query)
                filename = (query.get("filename") or [""])[0]
                subfolder = (query.get("subfolder") or [""])[0]
                self._send_file(GENERATOR.resolve_view(filename, subfolder))
            else:
                self._send(404, {"error": "not found"})
        except FileNotFoundError as exc:
            self._send(404, {"error": "file not found", "detail": str(exc)[:200]})
        except Exception as exc:
            self._send(500, {"error": type(exc).__name__, "detail": str(exc)[:500]})

    def do_POST(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        try:
            if parsed.path == "/prompt":
                body = self._body()
                preset = body.get("prompt", body)
                self._send(200, GENERATOR.submit(preset))
            elif parsed.path == "/free":
                self._body()
                unloaded = GENERATOR.unload("api request")
                self._send(200, {"unloaded": unloaded})
            else:
                self._send(404, {"error": "not found"})
        except ValueError as exc:
            self._send(400, {"error": "invalid preset", "detail": str(exc)[:500]})
        except Exception as exc:
            self._send(500, {"error": type(exc).__name__, "detail": str(exc)[:500]})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="HELIX isolated music service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--data", default="/data", help="data root (models/, output/)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--idle-unload", type=float, default=600.0,
                        help="seconds of idleness before unloading the model (0 = never)")
    args = parser.parse_args(argv)
    global GENERATOR
    GENERATOR = MusicGenerator(Path(args.data), requested_device=args.device,
                               idle_unload_s=args.idle_unload)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    _log("listening on http://%s:%d data=%s device=%s" % (args.host, args.port, args.data, args.device))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
