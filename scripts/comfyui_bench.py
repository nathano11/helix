#!/usr/bin/env python3
"""Measure HELIX ComfyUI / music workflows end to end (wall seconds per run).

This is the reproducible benchmark used to compare the Spark media stack before
and after a configuration/model change. It submits each workflow through the
same HTTP APIs the agent uses, waits for /history completion, and reports the
wall time plus the saved output files (bytes/sha256). Music presets are routed
to the isolated music service exactly like the HELIX bridge does.

    python3 scripts/comfyui_bench.py --reps 2 --label baseline \
        --workflows deploy/comfyui/workflows/image-sd15-txt2img.json \
                    deploy/comfyui/workflows/video-frame-refine-sd15.json \
                    deploy/comfyui/workflows/music-txt2music-ambient.json \
        --output-dir /home/nollspark/comfyui-data/output \
        --json /home/nollspark/comfyui-data/perf-baseline.json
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
from pathlib import Path

COMFY = "http://127.0.0.1:8188"
MUSIC = "http://127.0.0.1:8189"


def request_json(url: str, payload=None, timeout: float = 60.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read(16 << 20))


def is_music(workflow: dict) -> bool:
    return isinstance(workflow, dict) and "helix_music" in workflow


def run_one(workflow: dict, wait: float) -> dict:
    music = is_music(workflow)
    base = MUSIC if music else COMFY
    started = time.time()
    if music:
        queued = request_json(base + "/prompt", {"prompt": workflow})
    else:
        queued = request_json(base + "/prompt", {"prompt": workflow})
    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        return {"status": "submit_failed", "elapsed_s": round(time.time() - started, 3),
                "response": queued}
    entry = {}
    while time.time() - started < wait:
        payload = request_json(base + "/history/" + urllib.parse.quote(prompt_id))
        entry = payload.get(prompt_id) or {}
        status = (entry.get("status") or {}).get("status_str")
        if status in ("success", "error"):
            break
        time.sleep(0.25)
    wall = time.time() - started
    status = (entry.get("status") or {}).get("status_str") or "timeout"
    outputs = []
    for node_id, node_out in (entry.get("outputs") or {}).items():
        for kind, items in (node_out or {}).items():
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("filename"):
                        outputs.append({"node": node_id, "kind": kind,
                                        "filename": item.get("filename"),
                                        "subfolder": item.get("subfolder") or ""})
    return {"status": status, "elapsed_s": round(wall, 3), "prompt_id": prompt_id,
            "source": "helix-music" if music else "comfyui", "outputs": outputs}


def file_metrics(output_dir: str, row: dict) -> dict:
    if not output_dir:
        return {}
    path = Path(output_dir) / row.get("subfolder", "") / row["filename"]
    if not path.is_file():
        return {}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--label", default="run")
    parser.add_argument("--workflows", nargs="+", required=True)
    parser.add_argument("--wait", type=float, default=900.0)
    parser.add_argument("--output-dir", default="/home/nollspark/comfyui-data/output")
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    parser.add_argument("--music-url", default="http://127.0.0.1:8189")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    global COMFY, MUSIC
    COMFY, MUSIC = args.comfy_url.rstrip("/"), args.music_url.rstrip("/")

    report = {"label": args.label, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "reps": args.reps, "comfy_url": COMFY, "music_url": MUSIC, "workflows": []}
    for workflow_path in args.workflows:
        path = Path(workflow_path)
        workflow = json.loads(path.read_text(encoding="utf-8"))
        rows = []
        for index in range(args.reps):
            row = run_one(workflow, args.wait)
            for output in row.get("outputs", []):
                output.update(file_metrics(args.output_dir, output))
            rows.append(row)
        times = [row["elapsed_s"] for row in rows if row.get("status") == "success"]
        entry = {"workflow": path.stem, "kind": "music" if is_music(workflow) else "graph",
                 "runs": rows,
                 "successes": len(times),
                 "mean_s": round(sum(times) / len(times), 3) if times else None,
                 "min_s": min(times) if times else None,
                 "max_s": max(times) if times else None}
        report["workflows"].append(entry)
        print(json.dumps(entry, indent=2)[:2500], flush=True)
    text = json.dumps(report, indent=2)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    print(json.dumps({"label": args.label, "summary": [
        {"workflow": w["workflow"], "mean_s": w["mean_s"], "successes": w["successes"]}
        for w in report["workflows"]]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
