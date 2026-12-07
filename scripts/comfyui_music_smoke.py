#!/usr/bin/env python3
"""Generate and extend music through the HELIX music service and record evidence.

Two bounded jobs:
  1. text2music: a short prompt -> WAV
  2. continue: the WAV from job 1 is used as an audio prompt for a second
     generation (transformers MusicGen audio-prompt path), then the script
     reports both WAVs (path, bytes, sha256, duration, sample rate, device).

Examples (on the Spark):
    python3 scripts/comfyui_music_smoke.py
    python3 scripts/comfyui_music_smoke.py --duration 8 --continuation 6 --fetch-dir /tmp/music
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8189"
DEFAULT_OUTPUT = "/home/nollspark/comfyui-data/output"


def request_json(url: str, payload=None, timeout: float = 30.0) -> dict:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read(16 << 20))


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
        return {"duration_s": round(frames / float(rate), 3),
                "sample_rate": rate, "channels": handle.getnchannels()}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_job(base: str, preset: dict, wait: float, poll: float = 1.0) -> dict:
    submitted = request_json(base + "/prompt", {"prompt": preset})
    prompt_id = submitted.get("prompt_id")
    if not prompt_id:
        raise RuntimeError("no prompt_id: " + json.dumps(submitted))
    deadline = time.time() + wait
    entry = {}
    while time.time() < deadline:
        history = request_json(base + "/history/" + urllib.parse.quote(prompt_id))
        entry = history.get(prompt_id) or {}
        status = (entry.get("status") or {}).get("status_str")
        if status in ("success", "error"):
            return {"prompt_id": prompt_id, "status": status, "entry": entry,
                    "submitted": submitted}
        time.sleep(poll)
    return {"prompt_id": prompt_id, "status": "timeout", "entry": entry,
            "submitted": submitted}


def collect(base: str, job: dict, output_dir: str | None, fetch_dir: str | None) -> dict:
    entry = job["entry"]
    rows = ((entry.get("outputs") or {}).get("audio") or [])
    receipt = entry.get("receipt") or {}
    evidence = []
    for row in rows:
        record = {"filename": row.get("filename"), "subfolder": row.get("subfolder") or "",
                  "kind": "audio", "params": row.get("params") or {}}
        host_path = None
        if output_dir:
            host_path = Path(output_dir) / record["subfolder"] / record["filename"]
        if host_path is not None and host_path.is_file():
            record.update({"path": str(host_path), "bytes": host_path.stat().st_size,
                           "sha256": sha256_of(host_path), "wav": wav_info(host_path)})
        if fetch_dir:
            query = urllib.parse.urlencode({"filename": record["filename"],
                                            "subfolder": record["subfolder"],
                                            "type": "output"})
            dest = Path(fetch_dir) / record["filename"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urllib.request.urlopen(base + "/view?" + query, timeout=120) as response:
                    dest.write_bytes(response.read())
                dest = dest.resolve()
                record.update({"fetched": str(dest), "bytes": dest.stat().st_size,
                               "sha256": sha256_of(dest), "wav": wav_info(dest)})
            except (urllib.error.URLError, OSError) as exc:
                record["fetch_error"] = str(exc)[:300]
        evidence.append(record)
    result = {"prompt_id": job["prompt_id"], "status": job["status"],
              "elapsed_s": entry.get("elapsed_s"), "outputs": evidence,
              "error": entry.get("error")}
    if receipt:
        result["receipt"] = {key: receipt.get(key) for key in
                             ("model", "license", "mode", "prompt", "duration_s",
                              "prompt_audio_s", "generated_audio_s", "sample_rate",
                              "seed", "guidance_scale", "temperature", "top_k",
                              "device", "elapsed_s", "sha256")}
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("HELIX_MUSIC_URL", DEFAULT_URL))
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT,
                        help="host path of the music output directory")
    parser.add_argument("--fetch-dir", default=None)
    parser.add_argument("--prompt", default="calm ambient pads, warm analog synth, soft arpeggio, 72 bpm, instrumental")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--continuation", type=float, default=8.0,
                        help="seconds to extend the generated clip (0 disables stage 2)")
    parser.add_argument("--wait", type=float, default=900.0)
    parser.add_argument("--receipt", default=None)
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")

    report = {"url": base, "stages": []}
    try:
        report["system"] = request_json(base + "/system_stats")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(json.dumps({"error": "music service is not answering", "url": base,
                          "detail": str(exc)[:300]}))
        return 1

    preset = {"helix_music": {"model": "facebook/musicgen-small", "mode": "text2music",
                              "prompt": args.prompt, "duration_s": args.duration,
                              "seed": 7, "guidance_scale": 3.0, "temperature": 1.0,
                              "top_k": 250,
                              "tags": ["smoke-test", "text2music"]},
              "output": {"filename_prefix": "helix-music/smoke"}}
    first = run_job(base, preset, args.wait)
    report["stages"].append({"stage": "text2music", **collect(base, first, args.output_dir, args.fetch_dir)})
    if first["status"] != "success":
        print(json.dumps(report, indent=2))
        return 2

    if args.continuation > 0:
        rows = ((first["entry"].get("outputs") or {}).get("audio") or [])
        if not rows:
            report["stages"].append({"stage": "continue", "status": "skipped", "detail": "no base wav"})
        else:
            base_row = rows[0]
            cont_preset = {"helix_music": {
                "model": "facebook/musicgen-small", "mode": "continue",
                "prompt": args.prompt + ", continuing seamlessly in the same key and tempo",
                "duration_s": args.continuation,
                "input_audio": {"filename": base_row["filename"],
                                "subfolder": base_row.get("subfolder") or "",
                                "type": "output"},
                "seed": 11, "guidance_scale": 3.0, "temperature": 1.0, "top_k": 250,
                "tags": ["smoke-test", "continuation"]},
                "output": {"filename_prefix": "helix-music/smoke"}}
            second = run_job(base, cont_preset, args.wait)
            report["stages"].append({"stage": "continue", **collect(base, second, args.output_dir, args.fetch_dir)})
            if second["status"] != "success":
                print(json.dumps(report, indent=2))
                return 2

    report["ok"] = all(stage.get("status") == "success" for stage in report["stages"])
    text = json.dumps(report, indent=2)
    if args.receipt:
        Path(args.receipt).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
