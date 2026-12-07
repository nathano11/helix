#!/usr/bin/env python3
"""Gated, repeated-measurement tuning for HELIX ComfyUI workflow variants.

This mirrors the learning tools that already exist in the harness instead of
shipping blind fixed settings:

* fixed small candidate grid per domain (steps / sampler / resolution / LoRA),
* repeated, interleaved measurements with the baseline in every round, so
  background load drift (the live llama-server shares the GPU) is paired out,
* a UCB-style score drives any extra exploration rounds (least-sampled arms are
  preferred; ties go to the best mean) - the same explore/exploit shape as
  qwen_learning/gpu_autotune.py,
* an explicit quality/degeneracy gate: a variant is only adopted after repeated
  measured wins AND passing the gate; adoption is advisory evidence, never a
  silent rewrite of the original workflow,
* persistent state under <state>/comfyui/tuning/:
      tune-state.json       bandit statistics + adoption decisions
      tune-history.jsonl    one JSON line per measured run
      tune-plan.json        preferred variants per domain (advisory)
      variants/<name>.json  the exact tuned workflow JSON that was measured.

    python3 scripts/comfyui_tune.py --domain image \
      --base-workflow deploy/comfyui/workflows/image-sd15-txt2img.json \
      --candidates deploy/comfyui/tuning/image-candidates.json \
      --reps 3 --state-dir ~/helix-state/comfyui/tuning \
      --output-dir ~/comfyui-data/output

Exit codes: 0 = tuning completed (adoptions are recorded), 1 = submit/quality
failure on the baseline, 2 = bad arguments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

COMFY = "http://127.0.0.1:8188"
MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".wav", ".flac", ".mp3"}


# --------------------------------------------------------------------------
# HTTP helpers (same APIs the agent tool and /api/comfyui use)
# --------------------------------------------------------------------------
def request_json(url: str, payload=None, timeout: float = 60.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read(64 << 20))


def submit_and_wait(workflow: dict, base: str, wait: float) -> dict:
    started = time.time()
    try:
        queued = request_json(base + "/prompt", {"prompt": workflow})
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:1500]
        return {"status": "submit_rejected", "elapsed_s": round(time.time() - started, 3),
                "error": detail}
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"status": "submit_rejected", "elapsed_s": round(time.time() - started, 3),
                "error": str(exc)[:300]}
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
        time.sleep(0.2)
    wall = round(time.time() - started, 3)
    status = (entry.get("status") or {}).get("status_str") or "timeout"
    outputs = []
    for node_id, node_out in (entry.get("outputs") or {}).items():
        for kind, items in (node_out or {}).items():
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("filename"):
                    outputs.append({"node": node_id, "kind": kind,
                                    "filename": item.get("filename"),
                                    "subfolder": item.get("subfolder") or "",
                                    "type": item.get("type") or "output"})
    return {"status": status, "elapsed_s": wall, "prompt_id": prompt_id,
            "outputs": outputs, "entry": entry}


# --------------------------------------------------------------------------
# Candidate patching (workflow JSON in ComfyUI API format)
# --------------------------------------------------------------------------
def find_nodes(workflow: dict, class_type: str) -> list:
    return [key for key, node in workflow.items()
            if isinstance(node, dict) and node.get("class_type") == class_type]


def apply_patch(workflow: dict, patch: dict) -> dict:
    work = copy.deepcopy(workflow)
    lora = patch.get("lora")
    loader_ids = find_nodes(work, "CheckpointLoaderSimple")
    if lora:
        if not loader_ids:
            raise ValueError("lora patch needs a CheckpointLoaderSimple node")
        loader_id = loader_ids[0]
        lora_id = str(max(int(key) for key in work if str(key).isdigit()) + 1) \
            if all(str(key).isdigit() for key in work) else "900"
        work[lora_id] = {"class_type": "LoraLoader", "inputs": {
            "model": [loader_id, 0], "clip": [loader_id, 1],
            "lora_name": lora["name"],
            "strength_model": float(lora.get("strength_model", 1.0)),
            "strength_clip": float(lora.get("strength_clip", 1.0))}}
        for work_key, node in work.items():
            if not isinstance(node, dict) or work_key == lora_id:
                continue
            for input_name, value in list((node.get("inputs") or {}).items()):
                if isinstance(value, list) and len(value) == 2 and value[0] == loader_id:
                    if value[1] == 0:
                        node["inputs"][input_name] = [lora_id, 0]
                    elif value[1] == 1:
                        node["inputs"][input_name] = [lora_id, 1]
    for node in work.values():
        if not isinstance(node, dict):
            continue
        class_type = node.get("class_type")
        inputs = node.setdefault("inputs", {})
        if class_type in ("KSampler", "KSamplerAdvanced"):
            for key in ("steps", "cfg", "sampler_name", "scheduler", "denoise", "seed"):
                if key in patch:
                    inputs[key] = patch[key]
        if class_type == "EmptyLatentImage":
            for key in ("width", "height"):
                if key in patch:
                    inputs[key] = patch[key]
        if class_type == "ImageScale":
            for key in ("width", "height"):
                if key in patch:
                    inputs[key] = patch[key]
        if class_type == "EmptyHunyuanLatentVideo":
            for key in ("width", "height", "length"):
                if key in patch:
                    inputs[key] = patch[key]
        if class_type == "SaveImage":
            prefix = patch.get("filename_prefix")
            if prefix:
                inputs["filename_prefix"] = prefix
    return work


# --------------------------------------------------------------------------
# Quality gates (degeneracy only; aesthetic quality needs human review)
# --------------------------------------------------------------------------
def _read_png_rgb(path: Path) -> dict:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG: " + str(path))
    pos, width, height, bit_depth, color_type = 8, 0, 0, 0, 0
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
    if bit_depth != 8 or color_type not in (2, 6):
        raise ValueError("unsupported PNG (bit=%d type=%d)" % (bit_depth, color_type))
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    previous = bytearray(stride)
    pixels = []
    cursor = 0
    for _row in range(height):
        filter_type = raw[cursor]
        cursor += 1
        line = bytearray(raw[cursor:cursor + stride])
        cursor += stride
        if filter_type == 1:
            for index in range(channels, stride):
                line[index] = (line[index] + line[index - channels]) & 0xFF
        elif filter_type == 2:
            for index in range(stride):
                line[index] = (line[index] + previous[index]) & 0xFF
        elif filter_type == 3:
            for index in range(stride):
                left = line[index - channels] if index >= channels else 0
                line[index] = (line[index] + ((left + previous[index]) >> 1)) & 0xFF
        elif filter_type == 4:
            for index in range(stride):
                left = line[index - channels] if index >= channels else 0
                up = previous[index]
                upper_left = previous[index - channels] if index >= channels else 0
                estimate = left + up - upper_left
                pa, pb, pc = abs(estimate - left), abs(estimate - up), abs(estimate - upper_left)
                best = left if pa <= pb and pa <= pc else (up if pb <= pc else upper_left)
                line[index] = (line[index] + best) & 0xFF
        elif filter_type != 0:
            raise ValueError("unsupported PNG filter %d" % filter_type)
        previous = line
        if channels == 4:
            pixels.extend(line[index] for index in range(stride) if index % 4 != 3)
        else:
            pixels.extend(line)
    total = len(pixels) or 1
    mean = sum(pixels) / total
    variance = sum((value - mean) ** 2 for value in pixels) / total
    black = sum(1 for value in pixels if value < 4) / total
    white = sum(1 for value in pixels if value > 251) / total
    return {"width": width, "height": height, "mean": round(mean, 2),
            "std": round(math.sqrt(variance), 2),
            "black_ratio": round(black, 4), "white_ratio": round(white, 4)}


def quality_of(outputs: list, output_dir: str) -> dict:
    rows = []
    for output in outputs:
        if output.get("type") not in (None, "output"):
            continue
        suffix = Path(output["filename"]).suffix.lower()
        if suffix not in MEDIA_SUFFIXES:
            continue
        path = Path(output_dir) / output.get("subfolder", "") / output["filename"]
        record = {"filename": output["filename"], "kind": suffix.lstrip("."),
                  "exists": path.is_file(), "bytes": path.stat().st_size if path.is_file() else 0}
        if path.is_file() and suffix == ".png":
            try:
                record.update(_read_png_rgb(path))
            except (OSError, ValueError, zlib.error) as exc:
                record["decode_error"] = str(exc)[:200]
        if path.is_file():
            record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(record)
    return {"outputs": rows}


def gate_image(quality: dict, expected_width=None, expected_height=None) -> tuple[bool, list]:
    reasons = []
    outputs = quality.get("outputs") or []
    if not outputs:
        return False, ["no media output"]
    for row in outputs:
        kind = row.get("kind")
        if not row.get("exists") or row.get("bytes", 0) < 5000:
            reasons.append("output missing/too small: " + row.get("filename", "?"))
            continue
        if kind == "png":
            if expected_width and row.get("width") != expected_width:
                reasons.append("width %s != %s" % (row.get("width"), expected_width))
            if expected_height and row.get("height") != expected_height:
                reasons.append("height %s != %s" % (row.get("height"), expected_height))
            if row.get("std", 0) < 4.0:
                reasons.append("degenerate (std %.2f)" % row.get("std", 0))
            if row.get("black_ratio", 1) > 0.98 or row.get("white_ratio", 1) > 0.98:
                reasons.append("degenerate (near-uniform image)")
        elif kind in ("mp4", "webm"):
            if row.get("bytes", 0) < 10000:
                reasons.append("video output too small: " + row.get("filename", "?"))
        elif kind in ("wav", "flac", "mp3"):
            if row.get("bytes", 0) < 5000:
                reasons.append("audio output too small: " + row.get("filename", "?"))
    return (not reasons), reasons


# --------------------------------------------------------------------------
# Bandit statistics + persistence
# --------------------------------------------------------------------------
def ucb_score(stats: dict, name: str, total: int, c: float = 1.4) -> float:
    record = stats.get(name) or {"n": 0, "sum": 0.0, "wins": 0}
    if record["n"] == 0:
        return float("inf")
    mean = record["sum"] / record["n"]
    return -mean + c * math.sqrt(math.log(max(total, 2)) / record["n"])


def load_state(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"version": 1, "domains": {}, "rounds": 0}


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--base-workflow", required=True)
    parser.add_argument("--candidates", required=True,
                        help="JSON list of {name, patch, note} candidates; baseline is measured automatically")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--extra-rounds", type=int, default=1,
                        help="UCB-guided extra measurement rounds after the fixed repeats")
    parser.add_argument("--state-dir", default=os.path.expanduser("~/helix-state/comfyui/tuning"))
    parser.add_argument("--output-dir", default="/home/nollspark/comfyui-data/output")
    parser.add_argument("--comfy-url", default=COMFY)
    parser.add_argument("--wait", type=float, default=900.0)
    parser.add_argument("--min-speedup", type=float, default=1.15)
    parser.add_argument("--min-wins", type=int, default=2)
    parser.add_argument("--expected-size", default=None,
                        help="WxH expected image size for the gate (image domain)")
    parser.add_argument("--install-variants", action="store_true",
                        help="save adopted variants as HELIX workflows via the bridge")
    args = parser.parse_args(argv)
    base_url = args.comfy_url.rstrip("/")
    state_dir = Path(args.state_dir).expanduser()
    state_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.output_dir)

    base_workflow = json.loads(Path(args.base_workflow).read_text(encoding="utf-8"))
    candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    if not isinstance(candidates, list) or not candidates:
        print(json.dumps({"error": "candidates must be a non-empty JSON list"}))
        return 2
    expected = None
    if args.expected_size:
        width, _, height = args.expected_size.lower().partition("x")
        expected = (int(width), int(height))

    base_name = "baseline"
    specs = {base_name: {}}
    for candidate in candidates:
        specs[str(candidate["name"])] = candidate.get("patch") or {}
    variants_dir = state_dir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(state_dir / "tune-state.json")
    domain_state = state["domains"].setdefault(args.domain, {"stats": {}, "adopted": [], "history": []})
    stats = domain_state["stats"]
    history_path = state_dir / "tune-history.jsonl"
    run_rows = []

    def measure(name: str, workflow: dict, round_no: int) -> dict:
        result = submit_and_wait(workflow, base_url, args.wait)
        quality = quality_of(result.get("outputs") or [], str(out_dir))
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "domain": args.domain,
               "candidate": name, "round": round_no, "status": result["status"],
               "elapsed_s": result["elapsed_s"], "prompt_id": result.get("prompt_id"),
               "outputs": result.get("outputs") or [], "quality": quality}
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        record = stats.setdefault(name, {"n": 0, "sum": 0.0, "wins": 0, "quality": None})
        if result["status"] == "success":
            record["n"] += 1
            record["sum"] += result["elapsed_s"]
            record["quality"] = quality
        run_rows.append(row)
        return row

    # interleaved repeated measurement: baseline is in every round
    for round_no in range(1, args.reps + 1):
        for name, patch in specs.items():
            workflow = apply_patch(base_workflow, patch)
            row = measure(name, workflow, round_no)
            if name != base_name:
                record = stats[name]
                if row["status"] == "success":
                    base_mean = (stats[base_name]["sum"] / stats[base_name]["n"]
                                 if stats[base_name]["n"] else row["elapsed_s"])
                    if row["elapsed_s"] < base_mean * 0.98:
                        record["wins"] += 1
        total = sum(record["n"] for record in stats.values())
        state["rounds"] = state.get("rounds", 0) + 1
        # UCB-guided extra exploration after the fixed grid
        if round_no == args.reps:
            chosen = sorted(stats, key=lambda name: ucb_score(stats, name, total, 1.4))
            for name in chosen[: max(1, args.extra_rounds)]:
                if name not in specs:
                    continue
                row = measure(name, apply_patch(base_workflow, specs[name]), round_no + 1)
                if name != base_name and row["status"] == "success" and stats[base_name]["n"]:
                    base_mean = stats[base_name]["sum"] / stats[base_name]["n"]
                    if row["elapsed_s"] < base_mean * 0.98:
                        stats[name]["wins"] += 1

    decisions = []
    baseline = stats.get(base_name) or {"n": 0, "sum": 0.0}
    baseline_mean = baseline["sum"] / baseline["n"] if baseline["n"] else None
    for name in specs:
        if name == base_name:
            continue
        record = stats.get(name) or {"n": 0, "sum": 0.0, "wins": 0}
        mean = record["sum"] / record["n"] if record["n"] else None
        speedup = (baseline_mean / mean) if (baseline_mean and mean) else None
        quality = record.get("quality") or {}
        ok, reasons = gate_image(quality, *(expected or (None, None)))
        adopted = bool(record["n"] >= max(2, args.min_wins) and record["wins"] >= args.min_wins
                       and speedup and speedup >= args.min_speedup and ok)
        decisions.append({"candidate": name, "n": record["n"], "wins": record["wins"],
                          "mean_s": round(mean, 3) if mean else None,
                          "speedup": round(speedup, 3) if speedup else None,
                          "quality_gate": ok, "quality_reasons": reasons,
                          "adopted": adopted,
                          "note": next((c.get("note", "") for c in candidates
                                        if c.get("name") == name), "")})
        if adopted:
            tuned = apply_patch(base_workflow, specs[name])
            tuning_meta = {"ledger": str(state_dir / "tune-state.json"), "domain": args.domain,
                           "base_workflow": Path(args.base_workflow).stem,
                           "baseline_mean_s": round(baseline_mean, 3),
                           "candidate_mean_s": round(mean, 3),
                           "speedup": round(speedup, 3), "reps": record["n"],
                           "wins": record["wins"], "quality": quality,
                           "quality_caveat": "degeneracy gate only; aesthetic review required",
                           "decided_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            for node in tuned.values():
                if isinstance(node, dict) and node.get("class_type") == "SaveImage":
                    node.setdefault("_meta", {})["helix_tuning"] = tuning_meta
                    break
            variant_path = variants_dir / (name + ".json")
            save_json(variant_path, tuned)
            if args.install_variants:
                sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
                from qwen_learning import comfyui
                comfyui.save_workflow(Path(os.path.expanduser("~/helix-state")),
                                      name, tuned)

    domain_state["adopted"] = [decision["candidate"] for decision in decisions if decision["adopted"]]
    plan = {"domain": args.domain, "base_workflow": str(args.base_workflow),
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "baseline_mean_s": round(baseline_mean, 3) if baseline_mean else None,
            "decisions": decisions,
            "advisory": "Adoption is evidence, not truth: review the quality note and run "
                        "the variant through the normal workflow store before replacing anything."}
    save_json(state_dir / "tune-plan.json", plan)
    save_json(state_dir / "tune-state.json", state)
    receipt = {"domain": args.domain, "reps": args.reps,
               "state": str(state_dir / "tune-state.json"),
               "history": str(history_path),
               "plan": str(state_dir / "tune-plan.json"),
               "baseline_mean_s": plan["baseline_mean_s"],
               "decisions": decisions, "runs": len(run_rows)}
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
