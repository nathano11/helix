"""ComfyUI bridge and HELIX-native workflow store.

The agent can write, store, inspect and run ComfyUI workflow JSON directly.
HELIX owns the workflow files under <state>/comfyui/workflows/ so a workflow can
be edited/versioned here and submitted to ComfyUI's HTTP API when a server is
configured (HELIX_COMFYUI_URL, default http://127.0.0.1:8188).

Two workflow kinds live in the same store:

* ComfyUI graphs - API-format node dictionaries (class_type/inputs) that are
  POSTed to ComfyUI /prompt. Style presets are ordinary graphs whose nodes may
  carry a bounded _meta.helix_style block (name/target/tags/prompt hints);
  list_workflows surfaces that block so the agent can browse the style library
  with the same tool surface while the graph stays directly runnable.
* Music presets - documents shaped {"helix_music": {...}, "output": {...}} for
  the optional HELIX music service on 127.0.0.1:8189 (MusicGen-small). They are
  validated, stored, listed and submitted through the same functions; submit
  routes them to the music service instead of ComfyUI.

Nothing here fabricates a result: if a server is absent the calls return an
honest unavailable/error payload.
"""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_WORKFLOW_BYTES = 512 * 1024
MAX_VIEW_BYTES = 16 * 1024 * 1024
MUSIC_KEY = "helix_music"
MUSIC_BASE_URL = "http://127.0.0.1:8189"
MUSIC_MODE = {"text2music", "continue"}
STYLE_FIELDS = ("name", "description", "tags", "target", "base_model", "loras",
                "prompt_prefix", "negative_prompt", "params", "notes", "created")
_PREFERRED_CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"
_PREFERRED_LCM_LORA = "lcm-lora-sdv1-5.safetensors"
_VIDEO_MODEL_MARKERS = ("wan", "svd", "animatediff", "ltx", "hunyuan", "cogvideo", "mochi", "video")
_EXT_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}


def _base_url(url: str | None = None) -> str:
    value = (url or os.environ.get("HELIX_COMFYUI_URL") or "http://127.0.0.1:8188").strip()
    return value.rstrip("/")


def _music_base_url(url: str | None = None) -> str:
    value = (url or os.environ.get("HELIX_MUSIC_URL") or MUSIC_BASE_URL).strip()
    return value.rstrip("/")


def _is_music(workflow) -> bool:
    return isinstance(workflow, dict) and MUSIC_KEY in workflow


def _validate_music(preset: dict) -> dict:
    raw = json.dumps(preset, ensure_ascii=False).encode()
    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ValueError("music preset exceeds the 512 KiB budget")
    allowed = {MUSIC_KEY, "output"}
    unknown = set(preset) - allowed
    if unknown:
        raise ValueError("music preset has unsupported top-level keys: " + ", ".join(sorted(unknown)))
    spec = preset.get(MUSIC_KEY)
    if not isinstance(spec, dict):
        raise ValueError("helix_music must be an object")
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("helix_music.prompt must be a non-empty string")
    if len(prompt) > 4000:
        raise ValueError("helix_music.prompt is too long (max 4000 characters)")
    mode = spec.get("mode", "text2music")
    if mode not in MUSIC_MODE:
        raise ValueError("helix_music.mode must be text2music or continue")
    if mode == "continue":
        audio = spec.get("input_audio")
        if not isinstance(audio, dict) or not isinstance(audio.get("filename"), str):
            raise ValueError("continue mode needs input_audio.filename")
    duration = spec.get("duration_s", 8.0)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("helix_music.duration_s must be a number")
    if not 0.5 <= float(duration) <= 60.0:
        raise ValueError("helix_music.duration_s must be between 0.5 and 60")
    output = preset.get("output", {})
    if output is not None and not isinstance(output, dict):
        raise ValueError("music preset output must be an object")
    return copy.deepcopy(preset)


def _style_of(workflow: dict) -> dict | None:
    """Return the bounded style metadata embedded in a workflow's nodes."""
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        meta = node.get("_meta")
        if not isinstance(meta, dict):
            continue
        style = meta.get("helix_style")
        if isinstance(style, dict):
            clean = {}
            for key in STYLE_FIELDS:
                value = style.get(key)
                if isinstance(value, (str, int, float, bool)):
                    clean[key] = str(value)[:400] if isinstance(value, str) else value
                elif isinstance(value, list) and len(value) <= 32:
                    clean[key] = [str(item)[:120] for item in value]
                elif isinstance(value, dict):
                    clean[key] = {str(k)[:60]: str(v)[:200] for k, v in list(value.items())[:24]}
            return clean
    return None


def _music_summary(workflow: dict) -> dict:
    spec = workflow.get(MUSIC_KEY) or {}
    summary = {key: spec.get(key) for key in ("model", "mode", "duration_s", "tags")
               if key in spec}
    summary["prompt"] = str(spec.get("prompt", ""))[:200]
    return summary


def status(base_url: str | None = None, timeout: float = 3.0) -> dict:
    base = _base_url(base_url)
    try:
        with urllib.request.urlopen(base + "/system_stats", timeout=min(timeout, 10.0)) as response:
            payload = json.loads(response.read(1 << 20))
        result = {"available": True, "url": base, "stats": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        result = {"available": False, "url": base, "error": str(exc)[:200]}
    result["music"] = _music_status(timeout=min(timeout, 10.0))
    return result


def _music_status(base_url: str | None = None, timeout: float = 3.0) -> dict:
    base = _music_base_url(base_url)
    try:
        with urllib.request.urlopen(base + "/system_stats", timeout=min(timeout, 10.0)) as response:
            payload = json.loads(response.read(1 << 20))
        return {"available": True, "url": base, "stats": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"available": False, "url": base, "error": str(exc)[:200]}


def validate_workflow(workflow) -> dict:
    if not isinstance(workflow, dict) or not workflow:
        raise ValueError("workflow must be a non-empty JSON object")
    if _is_music(workflow):
        return _validate_music(workflow)
    raw = json.dumps(workflow, ensure_ascii=False).encode()
    if len(raw) > MAX_WORKFLOW_BYTES:
        raise ValueError("workflow exceeds the 512 KiB budget")
    for key, node in workflow.items():
        if not isinstance(key, str) or not isinstance(node, dict):
            raise ValueError("workflow nodes must be objects keyed by node id")
        if "class_type" not in node:
            raise ValueError("workflow node " + key[:40] + " lacks class_type")
    return copy.deepcopy(workflow)


def _dir(state_dir: str | Path) -> Path:
    return Path(state_dir) / "comfyui" / "workflows"


def save_workflow(state_dir: str | Path, name: str, workflow) -> dict:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError("workflow name must match [a-z0-9][a-z0-9_-]{0,63}")
    payload = validate_workflow(workflow)
    path = _dir(state_dir) / (name + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    result = {"saved": True, "name": name, "path": str(path), "bytes": path.stat().st_size}
    if _is_music(payload):
        result["kind"] = "music"
    else:
        result["kind"] = "workflow"
        style = _style_of(payload)
        if style:
            result["style"] = style
    return result


def list_workflows(state_dir: str | Path) -> dict:
    root = _dir(state_dir)
    rows = []
    styles = []
    for path in sorted(root.glob("*.json")):
        row = {"name": path.stem, "bytes": path.stat().st_size,
               "modified": path.stat().st_mtime}
        try:
            if path.stat().st_size <= MAX_WORKFLOW_BYTES * 2:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    if _is_music(payload):
                        row["kind"] = "music"
                        row["music"] = _music_summary(payload)
                    else:
                        row["kind"] = "workflow"
                        style = _style_of(payload)
                        if style:
                            row["style"] = style
                            styles.append({"name": path.stem, "style": style})
        except (OSError, ValueError):
            row["kind"] = "workflow"
        rows.append(row)
    return {"workflows": rows, "styles": styles}


def load_workflow(state_dir: str | Path, name: str) -> dict:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ValueError("invalid workflow name")
    path = _dir(state_dir) / (name + ".json")
    if not path.is_file():
        raise ValueError("workflow not found: " + name)
    return {"name": name, "workflow": json.loads(path.read_text(encoding="utf-8"))}


def submit(workflow, state_dir: str | Path | None = None, base_url: str | None = None,
           timeout: float = 10.0) -> dict:
    payload = validate_workflow(workflow)
    if _is_music(payload):
        return _submit_music(payload, base_url=base_url, timeout=timeout)
    base = _base_url(base_url)
    body = json.dumps({"prompt": payload}).encode()
    request = urllib.request.Request(base + "/prompt", data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 30.0)) as response:
            result = json.loads(response.read(1 << 20))
        return {"submitted": True, "url": base, "result": result,
                "prompt_id": result.get("prompt_id") if isinstance(result, dict) else None}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"submitted": False, "url": base, "error": str(exc)[:200]}


def _submit_music(preset: dict, base_url: str | None = None, timeout: float = 10.0) -> dict:
    base = _music_base_url(base_url)
    body = json.dumps({"prompt": preset}).encode()
    request = urllib.request.Request(base + "/prompt", data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=min(timeout, 30.0)) as response:
            result = json.loads(response.read(1 << 20))
        return {"submitted": True, "url": base, "service": "helix-music", "result": result,
                "prompt_id": result.get("prompt_id") if isinstance(result, dict) else None}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"submitted": False, "url": base, "service": "helix-music",
                "error": str(exc)[:200]}


def _query_history(base: str, prompt_id: str, timeout: float) -> dict:
    with urllib.request.urlopen(base + "/history/" + urllib.parse.quote(prompt_id),
                                timeout=min(timeout, 15.0)) as response:
        return json.loads(response.read(4 << 20))


def history(prompt_id: str, base_url: str | None = None, timeout: float = 5.0) -> dict:
    if not isinstance(prompt_id, str) or not prompt_id or len(prompt_id) > 128:
        raise ValueError("prompt_id must be a short string")
    base = _base_url(base_url)
    first_error = ""
    try:
        payload = _query_history(base, prompt_id, timeout)
        if payload:
            return {"available": True, "source": "comfyui", "prompt_id": prompt_id,
                    "history": payload}
        first_error = "prompt_id not in ComfyUI history"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        first_error = str(exc)[:200]
    music = _music_base_url(base_url)
    try:
        payload = _query_history(music, prompt_id, timeout)
        if payload:
            return {"available": True, "source": "helix-music", "prompt_id": prompt_id,
                    "history": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    return {"available": False, "prompt_id": prompt_id, "error": first_error}


# ---- discovery, workflow builder, polling & media fetch -------------------

def _extract_object_info_choices(payload: dict, node_class: str, field: str) -> list[str]:
    if not isinstance(payload, dict):
        return []
    node = payload.get(node_class)
    if not isinstance(node, dict):
        return []
    req = (node.get("input") or {}).get("required") if isinstance(node.get("input"), dict) else None
    spec = req.get(field) if isinstance(req, dict) else None
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return [str(x).strip() for x in spec[0] if isinstance(x, str) and x.strip()]
    return []


def _get_object_info(node_class: str, base_url: str | None = None, timeout: float = 5.0) -> dict:
    base = _base_url(base_url)
    url = base + "/object_info/" + urllib.parse.quote(node_class, safe="")
    try:
        with urllib.request.urlopen(url, timeout=min(timeout, 15.0)) as response:
            payload = json.loads(response.read(2 << 20))
        return payload if isinstance(payload, dict) else {}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return {}


def discover_checkpoints(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return installed ComfyUI checkpoint filenames via `/object_info/CheckpointLoaderSimple`."""
    payload = _get_object_info("CheckpointLoaderSimple", base_url=base_url, timeout=timeout)
    return _extract_object_info_choices(payload, "CheckpointLoaderSimple", "ckpt_name")


def discover_loras(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return installed ComfyUI LoRA filenames via `/object_info/LoraLoader`."""
    payload = _get_object_info("LoraLoader", base_url=base_url, timeout=timeout)
    return _extract_object_info_choices(payload, "LoraLoader", "lora_name")


def discover_video_models(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return installed ComfyUI video diffusion models (UNETLoader or video checkpoints)."""
    found: list[str] = []
    unet_payload = _get_object_info("UNETLoader", base_url=base_url, timeout=timeout)
    for name in _extract_object_info_choices(unet_payload, "UNETLoader", "unet_name"):
        if any(marker in name.lower() for marker in _VIDEO_MODEL_MARKERS):
            found.append(name)
    for ckpt in discover_checkpoints(base_url=base_url, timeout=timeout):
        if any(marker in ckpt.lower() for marker in _VIDEO_MODEL_MARKERS) and ckpt not in found:
            found.append(ckpt)
    return found


def build_txt2img_workflow(
    prompt: str,
    *,
    negative_prompt: str = "",
    checkpoint: str | None = None,
    lora: str | None = None,
    width: int = 512,
    height: int = 512,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    sampler_name: str | None = None,
    scheduler: str | None = None,
) -> dict:
    """Build a runnable ComfyUI API txt2img graph (auto-tunes 8-step LCM when an LCM LoRA is supplied)."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    clean_prompt = prompt.strip()[:2000]
    clean_neg = (
        negative_prompt.strip()[:1000]
        if isinstance(negative_prompt, str) and negative_prompt.strip()
        else "blurry, low quality, distorted, watermark, text artifacts"
    )
    w = max(256, min(1024, (int(width) // 8) * 8))
    h = max(256, min(1024, (int(height) // 8) * 8))
    ckpt = (checkpoint or _PREFERRED_CHECKPOINT).strip()
    lora_name = lora.strip() if isinstance(lora, str) and lora.strip() else None
    is_lcm = bool(lora_name and "lcm" in lora_name.lower())
    eff_steps = max(1, min(50, int(steps))) if steps is not None else (8 if is_lcm else 20)
    eff_cfg = max(1.0, min(20.0, float(cfg))) if cfg is not None else (1.8 if is_lcm else 7.0)
    eff_sampler = (sampler_name or ("lcm" if is_lcm else "euler")).strip()
    eff_scheduler = (scheduler or ("sgm_uniform" if is_lcm else "normal")).strip()
    eff_seed = int(seed) & 0xFFFFFFFF if seed is not None else secrets.randbelow(2**31 - 1)

    model_src = "1"
    graph: dict = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt},
        },
    }
    if lora_name:
        graph["8"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["1", 1],
                "lora_name": lora_name,
                "strength_model": 1.0,
                "strength_clip": 1.0,
            },
        }
        model_src = "8"
    graph.update({
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": clean_prompt, "clip": [model_src, 1]},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": clean_neg, "clip": [model_src, 1]},
        },
        "4": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": w, "height": h, "batch_size": 1},
        },
        "5": {
            "class_type": "KSampler",
            "inputs": {
                "model": [model_src, 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["4", 0],
                "seed": eff_seed,
                "steps": eff_steps,
                "cfg": eff_cfg,
                "sampler_name": eff_sampler,
                "scheduler": eff_scheduler,
                "denoise": 1.0,
            },
        },
        "6": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["5", 0], "vae": ["1", 2]},
        },
        "7": {
            "class_type": "SaveImage",
            "inputs": {"images": ["6", 0], "filename_prefix": "helix_chat"},
        },
    })
    return graph


def _extract_history_outputs(entry: dict) -> list[dict]:
    outputs = entry.get("outputs") if isinstance(entry, dict) else None
    if not isinstance(outputs, dict):
        return []
    found: list[dict] = []
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("images", "gifs", "audio", "videos"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                fname = item.get("filename")
                if not isinstance(fname, str) or not fname.strip():
                    continue
                found.append({
                    "filename": fname.strip(),
                    "subfolder": str(item.get("subfolder") or "").strip(),
                    "type": str(item.get("type") or "output").strip() or "output",
                    "output_key": key,
                })
    return found


def wait_for_result(
    prompt_id: str,
    *,
    base_url: str | None = None,
    service: str = "comfyui",
    timeout_s: float = 120.0,
    poll_interval_s: float = 0.75,
) -> dict:
    """Poll `GET /history/{prompt_id}` until completion, error, or timeout (never bare `/history`)."""
    if not isinstance(prompt_id, str) or not prompt_id.strip() or len(prompt_id) > 128:
        raise ValueError("prompt_id must be a short non-empty string")
    pid = prompt_id.strip()
    is_music = service in ("music", "helix-music")
    base = _music_base_url(base_url) if is_music else _base_url(base_url)
    started = time.monotonic()
    deadline = started + max(0.5, float(timeout_s))
    step = max(0.05, min(2.0, float(poll_interval_s)))
    last_error = ""

    while True:
        try:
            payload = _query_history(base, pid, min(15.0, max(2.0, deadline - time.monotonic())))
            entry = payload.get(pid) if isinstance(payload, dict) else None
            if isinstance(entry, dict):
                st = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                status_str = str(st.get("status_str") or "").lower()
                outputs = _extract_history_outputs(entry)
                if status_str == "error":
                    return {
                        "ok": False,
                        "completed": True,
                        "prompt_id": pid,
                        "service": service,
                        "url": base,
                        "elapsed_s": round(time.monotonic() - started, 2),
                        "error": f"{service} reported generation error",
                    }
                if outputs or st.get("completed") is True or status_str == "success":
                    return {
                        "ok": bool(outputs),
                        "completed": True,
                        "prompt_id": pid,
                        "service": service,
                        "url": base,
                        "outputs": outputs,
                        "elapsed_s": round(time.monotonic() - started, 2),
                        **({} if outputs else {"error": f"{service} completed with no media outputs"}),
                    }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = str(exc)[:200]
        if time.monotonic() >= deadline:
            return {
                "ok": False,
                "completed": False,
                "timeout": True,
                "prompt_id": pid,
                "service": service,
                "url": base,
                "elapsed_s": round(time.monotonic() - started, 2),
                "error": f"timed out after {timeout_s:.1f}s waiting for {service}" + (f" ({last_error})" if last_error else ""),
            }
        time.sleep(min(step, max(0.01, deadline - time.monotonic())))


def _validate_view_filename(filename: str) -> str:
    if not isinstance(filename, str) or not filename.strip() or len(filename) > 256:
        raise ValueError("invalid view filename")
    clean = filename.strip()
    if "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean or any(ord(c) < 32 for c in clean):
        raise ValueError("unsafe view filename")
    return clean


def _validate_view_subfolder(subfolder: str) -> str:
    if not isinstance(subfolder, str):
        raise ValueError("invalid view subfolder")
    clean = subfolder.strip()
    if not clean:
        return ""
    if len(clean) > 256 or "\\" in clean or ".." in clean or clean.startswith("/") or "\x00" in clean or any(ord(c) < 32 for c in clean):
        raise ValueError("unsafe view subfolder")
    return clean


def _guess_mime(filename: str, content_type: str = "") -> str:
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct and ct != "application/octet-stream" and (ct.startswith("image/") or ct.startswith("audio/") or ct.startswith("video/")):
        return ct
    ext = Path(filename).suffix.lower()
    return _EXT_MIME.get(ext, "application/octet-stream")


def fetch_view_bytes(
    filename: str,
    *,
    subfolder: str = "",
    folder_type: str = "output",
    base_url: str | None = None,
    service: str = "comfyui",
    timeout: float = 30.0,
    max_bytes: int = MAX_VIEW_BYTES,
) -> tuple[bytes, str]:
    """Fetch generated output bytes from ComfyUI or helix-music `/view`."""
    fname = _validate_view_filename(filename)
    sub = _validate_view_subfolder(subfolder)
    ftype = str(folder_type or "output").strip().lower()
    if ftype not in ("output", "input", "temp"):
        raise ValueError("invalid view folder type")
    is_music = service in ("music", "helix-music")
    base = _music_base_url(base_url) if is_music else _base_url(base_url)
    query = urllib.parse.urlencode({"filename": fname, "subfolder": sub, "type": ftype})
    url = f"{base}/view?{query}"
    with urllib.request.urlopen(url, timeout=min(timeout, 60.0)) as response:
        cap = max(1024, int(max_bytes))
        raw = response.read(cap + 1)
        if len(raw) > cap:
            raise ValueError(f"generated media exceeds {cap} byte limit")
        mime = _guess_mime(fname, response.headers.get("Content-Type", ""))
    return raw, mime


def _select_checkpoint_and_lora(checkpoints: list[str], loras: list[str]) -> tuple[str | None, str | None]:
    if not checkpoints:
        return None, None
    ckpt = _PREFERRED_CHECKPOINT if _PREFERRED_CHECKPOINT in checkpoints else checkpoints[0]
    lora = None
    if _PREFERRED_LCM_LORA in loras:
        lora = _PREFERRED_LCM_LORA
    else:
        for cand in loras:
            if "lcm" in cand.lower():
                lora = cand
                break
    return ckpt, lora


def generate_image(
    prompt: str,
    *,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    base_url: str | None = None,
    timeout_s: float = 120.0,
) -> dict:
    """End-to-end ComfyUI image generation: discover checkpoint+LCM LoRA, submit, poll, and return inline data URI."""
    checkpoints = discover_checkpoints(base_url=base_url, timeout=5.0)
    if not checkpoints:
        return {"ok": False, "available": False, "backend": "comfyui",
                "error": "ComfyUI unavailable or no checkpoints installed"}
    loras = discover_loras(base_url=base_url, timeout=5.0)
    ckpt, lora = _select_checkpoint_and_lora(checkpoints, loras)
    workflow = build_txt2img_workflow(
        prompt,
        negative_prompt=negative_prompt,
        checkpoint=ckpt,
        lora=lora,
        width=width,
        height=height,
        steps=steps,
        cfg=cfg,
        seed=seed,
    )
    sub = submit(workflow, base_url=base_url, timeout=15.0)
    if not sub.get("submitted") or not sub.get("prompt_id"):
        return {"ok": False, "available": False, "backend": "comfyui",
                "error": str(sub.get("error") or "ComfyUI prompt submission failed")}
    pid = str(sub["prompt_id"])
    waited = wait_for_result(pid, base_url=base_url, service="comfyui", timeout_s=timeout_s)
    if not waited.get("ok"):
        return {"ok": False, "available": True, "backend": "comfyui", "prompt_id": pid,
                "error": str(waited.get("error") or "ComfyUI image generation did not produce output")}
    media_items: list[dict] = []
    for out in (waited.get("outputs") or [])[:4]:
        raw, mime = fetch_view_bytes(
            out["filename"],
            subfolder=out.get("subfolder", ""),
            folder_type=out.get("type", "output"),
            base_url=base_url,
            service="comfyui",
        )
        if not mime.startswith("image/"):
            mime = "image/png"
        data_uri = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        media_items.append({
            "kind": "image",
            "label": f"Generated image ({ckpt})",
            "filename": out["filename"],
            "mime_type": mime,
            "data_uri": data_uri,
        })
    if not media_items:
        return {"ok": False, "available": True, "backend": "comfyui", "prompt_id": pid,
                "error": "ComfyUI finished without downloadable image bytes"}
    return {
        "ok": True,
        "backend": "comfyui",
        "checkpoint": ckpt,
        "lora": lora,
        "prompt_id": pid,
        "elapsed_s": waited.get("elapsed_s"),
        "media": media_items,
    }


def generate_music(
    prompt: str,
    *,
    duration_s: float = 5.0,
    base_url: str | None = None,
    timeout_s: float = 180.0,
) -> dict:
    """End-to-end helix-music generation: submit text2music, poll `/history/{prompt_id}`, fetch WAV data URI."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    dur = max(1.0, min(30.0, float(duration_s)))
    preset = {
        MUSIC_KEY: {"prompt": prompt.strip()[:4000], "mode": "text2music", "duration_s": dur},
        "output": {},
    }
    sub = submit(preset, base_url=base_url, timeout=15.0)
    if not sub.get("submitted") or not sub.get("prompt_id"):
        return {"ok": False, "available": False, "backend": "helix-music",
                "error": str(sub.get("error") or "helix-music service unavailable")}
    pid = str(sub["prompt_id"])
    waited = wait_for_result(pid, base_url=base_url, service="helix-music", timeout_s=timeout_s)
    if not waited.get("ok"):
        return {"ok": False, "available": True, "backend": "helix-music", "prompt_id": pid,
                "error": str(waited.get("error") or "helix-music did not produce audio output")}
    media_items: list[dict] = []
    for out in (waited.get("outputs") or [])[:2]:
        raw, mime = fetch_view_bytes(
            out["filename"],
            subfolder=out.get("subfolder", ""),
            folder_type=out.get("type", "output"),
            base_url=base_url,
            service="helix-music",
        )
        if not mime.startswith("audio/"):
            mime = "audio/wav"
        data_uri = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        media_items.append({
            "kind": "audio",
            "label": f"Generated music ({dur:g}s)",
            "filename": out["filename"],
            "mime_type": mime,
            "data_uri": data_uri,
        })
    if not media_items:
        return {"ok": False, "available": True, "backend": "helix-music", "prompt_id": pid,
                "error": "helix-music finished without downloadable audio bytes"}
    return {
        "ok": True,
        "backend": "helix-music",
        "duration_s": dur,
        "prompt_id": pid,
        "elapsed_s": waited.get("elapsed_s"),
        "media": media_items,
    }
