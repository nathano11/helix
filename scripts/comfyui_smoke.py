#!/usr/bin/env python3
"""Run a HELIX-owned ComfyUI workflow through the HTTP API and record evidence.

The script only talks to ComfyUI's public HTTP API (/system_stats, /prompt,
/history, /view); it never imports ComfyUI code. It is intended to be run on the
Spark host so the saved output files can be measured directly, but it also works
remotely with --fetch-dir (downloads the outputs with /view).

Examples (on the Spark):
    python3 scripts/comfyui_smoke.py --workflow deploy/comfyui/workflows/image-sd15-txt2img.json
    python3 scripts/comfyui_smoke.py --workflow ... --fetch-dir /tmp/comfy-out

Exit codes: 0 = workflow completed and at least one media output was saved,
1 = submission failed, 2 = execution failed / timed out, 3 = bad arguments.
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

MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm",
                  ".wav", ".flac", ".mp3", ".glb", ".obj", ".gltf"}


def _request_json(url: str, payload=None, timeout: float = 30.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data is not None else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read(16 << 20)
    return json.loads(body)


def system_stats(base: str) -> dict:
    try:
        return _request_json(base + "/system_stats", timeout=5.0)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"error": str(exc)[:300]}


def submit(base: str, workflow: dict) -> dict:
    return _request_json(base + "/prompt", {"prompt": workflow}, timeout=30.0)


def history(base: str, prompt_id: str) -> dict:
    return _request_json(base + "/history/" + urllib.parse.quote(prompt_id), timeout=30.0)


def _status_of(entry: dict) -> str:
    status = entry.get("status") or {}
    if status.get("status_str") == "error":
        return "error"
    if status.get("completed"):
        return "success"
    messages = status.get("messages") or []
    for kind, _payload in messages:
        if kind == "execution_error":
            return "error"
    return "running"


def outputs_of(entry: dict) -> list:
    rows = []
    for node_id, node_out in (entry.get("outputs") or {}).items():
        if not isinstance(node_out, dict):
            continue
        for kind, items in node_out.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                rows.append({"node": str(node_id), "kind": kind,
                             "filename": item.get("filename"),
                             "subfolder": item.get("subfolder") or "",
                             "type": item.get("type") or "output"})
    return rows


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_output(base: str, row: dict, dest_dir: Path) -> Path:
    query = urllib.parse.urlencode({"filename": row["filename"],
                                    "subfolder": row["subfolder"],
                                    "type": row["type"]})
    url = base + "/view?" + query
    dest = dest_dir / (row["subfolder"].replace("/", "_") + "_" if row["subfolder"] else "") + row["filename"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120.0) as response:
        data = response.read()
    dest.write_bytes(data)
    return dest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("HELIX_COMFYUI_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--workflow", required=True,
                        help="workflow JSON file (API format) or '-' for stdin")
    parser.add_argument("--wait", type=float, default=900.0,
                        help="seconds to wait for completion (default 900)")
    parser.add_argument("--poll", type=float, default=1.0)
    parser.add_argument("--output-dir", default=None,
                        help="host path of ComfyUI's output directory (enables size/sha256)")
    parser.add_argument("--fetch-dir", default=None,
                        help="download outputs with /view into this directory")
    parser.add_argument("--receipt", default=None, help="optional path for the JSON receipt")
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")

    if args.workflow == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(args.workflow).read_text(encoding="utf-8")
    try:
        workflow = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(json.dumps({"error": "workflow is not valid JSON", "detail": str(exc)}))
        return 3

    started = time.time()
    stats_before = system_stats(base)
    if "error" in stats_before:
        print(json.dumps({"error": "ComfyUI is not answering", "url": base,
                          "detail": stats_before["error"]}))
        return 1
    try:
        queued = submit(base, workflow)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:4000]
        print(json.dumps({"error": "submit rejected", "status": exc.code, "detail": detail}))
        return 1
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(json.dumps({"error": "submit failed", "detail": str(exc)[:500]}))
        return 1
    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        print(json.dumps({"error": "no prompt_id in response", "response": queued}))
        return 1
    submitted_at = time.time()

    entry = {}
    status = "running"
    last_error = None
    while time.time() - submitted_at < args.wait:
        try:
            all_history = history(base, prompt_id)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last_error = str(exc)[:300]
            time.sleep(args.poll)
            continue
        entry = (all_history or {}).get(prompt_id) or {}
        status = _status_of(entry) if entry else "running"
        if status in ("success", "error"):
            break
        time.sleep(args.poll)
    elapsed = round(time.time() - submitted_at, 2)

    rows = outputs_of(entry) if entry else []
    media = [row for row in rows if Path(row["filename"]).suffix.lower() in MEDIA_SUFFIXES]
    evidence = []
    for row in media:
        record = dict(row)
        if args.output_dir:
            path = Path(args.output_dir) / row["subfolder"] / row["filename"]
            if path.is_file():
                record.update({"path": str(path), "bytes": path.stat().st_size,
                               "sha256": sha256_of(path)})
        if args.fetch_dir:
            try:
                path = fetch_output(base, row, Path(args.fetch_dir))
                record.update({"fetched": str(path), "bytes": path.stat().st_size,
                               "sha256": sha256_of(path)})
            except (urllib.error.URLError, OSError) as exc:
                record["fetch_error"] = str(exc)[:300]
        evidence.append(record)

    receipt = {
        "url": base,
        "prompt_id": prompt_id,
        "status": status,
        "elapsed_s": elapsed,
        "submitted": True,
        "queue_response": queued,
        "outputs": evidence,
        "output_count": len(evidence),
        "system_before": {"devices": stats_before.get("devices"),
                          "system": stats_before.get("system")},
        "system_after": system_stats(base).get("devices"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if entry and status == "error":
        receipt["status_messages"] = (entry.get("status") or {}).get("messages")
    if last_error:
        receipt["last_poll_error"] = last_error
    text = json.dumps(receipt, indent=2)
    if args.receipt:
        Path(args.receipt).write_text(text + "\n", encoding="utf-8")
    print(text)
    if status != "success":
        return 2
    if not evidence:
        print(json.dumps({"warning": "workflow completed but produced no media output"}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
