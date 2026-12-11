"""ComfyUI bridge and HELIX-native workflow store.

The agent can write, store, inspect and run ComfyUI workflow JSON directly.
HELIX owns the workflow files under <state>/comfyui/workflows/ so a workflow can
be edited/versioned here and submitted to ComfyUI's HTTP API when a server is
configured (HELIX_COMFYUI_URL, default http://127.0.0.1:8188, with automatic
remote DGX Spark endpoint resolution on port HELIX_COMFY_PORT when running
split across PC and Spark).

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

Honesty contract:
* Status, history, and `generate_image(..., allow_local_fallback=False)` never
  fabricate server availability; they report exact tried URLs, per-endpoint
  connection errors, and actionable Spark startup/tunnel remediation.
* When `generate_image` runs in interactive tool mode (`allow_local_fallback=True`
  by default) and all ComfyUI endpoints are offline, it synthesizes a verified
  `>= 512x512` local procedural PNG receipt explicitly tagged with
  `backend="local_procedural_fallback"`, `mode="procedural_fallback"`,
  `is_real_generation=False`, and `fallback_used=True` so callers never confuse
  procedural fallback with photoreal diffusion or trip the 256x256 legacy stub trap.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_WORKFLOW_BYTES = 512 * 1024
MAX_VIEW_BYTES = 16 * 1024 * 1024
PNG_RECEIPT_SCHEMA = "helix.png_receipt.v1"
MIN_HIGHRES_PNG_WIDTH = 512
MIN_HIGHRES_PNG_HEIGHT = 512
MIN_HIGHRES_PNG_BYTES = 1024
DEFAULT_LOCAL_HOST = "127.0.0.1"
DEFAULT_SPARK_HOST = "192.168.68.63"
DEFAULT_COMFY_PORT = 8188
DEFAULT_MUSIC_PORT = 8189
MUSIC_KEY = "helix_music"
MUSIC_BASE_URL = "http://127.0.0.1:8189"
MUSIC_MODE = {"text2music", "continue"}
STYLE_FIELDS = ("name", "description", "tags", "target", "base_model", "loras",
                "prompt_prefix", "negative_prompt", "params", "notes", "created")
_PREFERRED_CHECKPOINT = "v1-5-pruned-emaonly-fp16.safetensors"
_PREFERRED_LCM_LORA = "lcm-lora-sdv1-5.safetensors"
_PROCEDURAL_CHECKPOINT_ID = "procedural_highres_png_fallback"
_VIDEO_MODEL_MARKERS = ("wan", "svd", "animatediff", "ltx", "hunyuan", "cogvideo", "mochi", "video")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
_DIRECT_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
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


def _comfy_port() -> int:
    raw = (os.environ.get("HELIX_COMFY_PORT") or "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return DEFAULT_COMFY_PORT


def _music_port() -> int:
    raw = (os.environ.get("HELIX_MUSIC_PORT") or "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return DEFAULT_MUSIC_PORT


def _normalize_http_url(raw_url: str) -> str:
    val = str(raw_url or "").strip()
    if not val:
        return f"http://{DEFAULT_LOCAL_HOST}:{_comfy_port()}"
    if "://" not in val:
        val = "http://" + val
    parts = urllib.parse.urlsplit(val)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError(f"invalid HTTP endpoint URL: {raw_url!r}")
    return val.rstrip("/")


def _is_loopback_host(host: str | None) -> bool:
    clean = str(host or "").strip().lower().strip("[]")
    if not clean or clean in _LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def _use_direct_no_proxy(url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower().strip("[]")
    except ValueError:
        return False
    if not host or host in _LOOPBACK_HOSTS or host.endswith(".local"):
        return True
    try:
        ip_obj = ipaddress.ip_address(host)
        return bool(ip_obj.is_loopback or ip_obj.is_private or ip_obj.is_link_local)
    except ValueError:
        return False


def _urlopen(req_or_url: str | urllib.request.Request, *, timeout: float):
    target_url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else str(req_or_url)
    if _use_direct_no_proxy(target_url):
        return _DIRECT_NO_PROXY_OPENER.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)


def _extract_remote_host_from_url(raw_url: str | None) -> str | None:
    text = str(raw_url or "").strip()
    if not text:
        return None
    if "://" not in text:
        text = "http://" + text
    try:
        host = (urllib.parse.urlsplit(text).hostname or "").strip()
    except ValueError:
        return None
    if not host or _is_loopback_host(host):
        return None
    return host


def _discover_ssh_spark_ipv4(ssh_config_path: str | Path | None = None) -> list[str]:
    """Read-only inspection of `~/.ssh/config` (+ bounded `Include` files) for IPv4 Spark hosts."""
    cfg_path = Path(ssh_config_path) if ssh_config_path is not None else (Path.home() / ".ssh" / "config")
    if not cfg_path.is_file():
        return []

    to_read: list[Path] = [cfg_path]
    visited: set[str] = set()
    found_ips: list[str] = []

    while to_read and len(visited) < 8:
        cur = to_read.pop(0)
        try:
            key = str(cur.resolve())
        except OSError:
            continue
        if key in visited or not cur.is_file():
            continue
        visited.add(key)
        try:
            if cur.stat().st_size > 64 * 1024:
                continue
            lines = cur.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        in_spark_host = False
        for raw_line in lines:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            tokens = line.split(None, 1)
            if len(tokens) != 2:
                continue
            kw, arg = tokens[0].lower(), tokens[1].strip().strip('"')
            if kw == "include":
                inc = Path(arg).expanduser()
                if not inc.is_absolute():
                    inc = cur.parent / inc
                if inc.is_file():
                    to_read.append(inc)
            elif kw == "host":
                aliases = [a.strip().lower() for a in arg.split() if a.strip()]
                in_spark_host = any(
                    a in ("nathanpc", "spark", "dgx-spark", "nollspark") or "spark" in a
                    for a in aliases
                )
            elif kw == "hostname" and in_spark_host:
                cand_host = arg.split()[0].strip()
                try:
                    ip_obj = ipaddress.ip_address(cand_host)
                    if not ip_obj.is_loopback and str(ip_obj) not in found_ips:
                        found_ips.append(str(ip_obj))
                except ValueError:
                    pass
    return found_ips


def resolve_comfyui_candidates(
    base_url: str | None = None,
    *,
    include_remote: bool = True,
    ssh_config_path: str | Path | None = None,
) -> list[str]:
    """Return ordered deduplicated ComfyUI base URLs (explicit > HELIX_COMFYUI_URL > Spark LAN)."""
    if isinstance(base_url, str) and base_url.strip():
        return [_normalize_http_url(base_url)]

    port = _comfy_port()
    local_default = f"http://{DEFAULT_LOCAL_HOST}:{port}"
    raw_env = (os.environ.get("HELIX_COMFYUI_URL") or "").strip()
    primary = _normalize_http_url(raw_env) if raw_env else local_default

    candidates: list[str] = [primary]
    if not include_remote:
        return candidates

    def _add(url_cand: str) -> None:
        norm = _normalize_http_url(url_cand)
        if norm not in candidates:
            candidates.append(norm)

    # If primary is remote, allow local loopback SSH-tunnel fallback (`ssh -L 8188:127.0.0.1:8188 nathanPC`).
    primary_host = urllib.parse.urlsplit(primary).hostname
    if not _is_loopback_host(primary_host):
        _add(local_default)

    # Discover Spark host hints from registered HELIX endpoints, SSH config IPv4s, and canonical Spark LAN IP.
    for env_key in ("HELIX_SPARK_LEARNER_URL", "HELIX_UPSTREAM_URL"):
        hint_host = _extract_remote_host_from_url(os.environ.get(env_key))
        if hint_host:
            _add(f"http://{hint_host}:{port}")

    for ssh_ip in _discover_ssh_spark_ipv4(ssh_config_path=ssh_config_path):
        _add(f"http://{ssh_ip}:{port}")

    _add(f"http://{DEFAULT_SPARK_HOST}:{port}")
    return candidates


def probe_comfyui_endpoint(url: str, *, timeout: float = 0.75) -> dict:
    """Probe a single ComfyUI base URL via `/system_stats` (with `/object_info` stub fallback)."""
    base = _normalize_http_url(url)
    eff_timeout = max(0.1, min(float(timeout), 10.0))
    first_err = ""
    try:
        with _urlopen(base + "/system_stats", timeout=eff_timeout) as response:
            payload = json.loads(response.read(1 << 20))
        return {"available": True, "url": base, "stats": payload, "error": None}
    except urllib.error.HTTPError as exc:
        first_err = f"HTTPError {exc.code}: {exc.reason}"[:200]
        if exc.code != 404:
            return {"available": False, "url": base, "stats": None, "error": first_err}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"available": False, "url": base, "stats": None, "error": f"{type(exc).__name__}: {exc}"[:200]}

    # Minimal ComfyUI stub servers may expose `/object_info/CheckpointLoaderSimple` without `/system_stats`.
    try:
        with _urlopen(base + "/object_info/CheckpointLoaderSimple", timeout=eff_timeout) as response:
            payload = json.loads(response.read(2 << 20))
        return {"available": True, "url": base, "stats": {"object_info_probe": bool(payload)}, "error": None}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        err = first_err or f"{type(exc).__name__}: {exc}"[:200]
        return {"available": False, "url": base, "stats": None, "error": err}


def _build_comfyui_remediation(tried_urls: list[str], probe_errors: dict[str, str]) -> tuple[str, str]:
    port = _comfy_port()
    spark_url = f"http://{DEFAULT_SPARK_HOST}:{port}"
    if probe_errors:
        parts = [f"{u} -> {probe_errors[u]}" for u in tried_urls if u in probe_errors]
        summary = "ComfyUI unreachable (" + "; ".join(parts) + ")"
    else:
        summary = "ComfyUI unreachable across " + ", ".join(tried_urls)
    remediation = (
        f"Start ComfyUI on DGX Spark (`ssh nathanPC \"cd ~/helix && scripts/comfyui_run.sh start\"`) "
        f"and either open an SSH loopback tunnel on PC (`ssh -fN -L {port}:127.0.0.1:{port} nathanPC`) "
        f"or publish Spark LAN port {port} and set `HELIX_COMFYUI_URL={spark_url}`."
    )
    return summary[:420], remediation


def resolve_comfyui_url(
    base_url: str | None = None,
    *,
    probe: bool = True,
    probe_timeout: float = 0.6,
    include_remote: bool = True,
    ssh_config_path: str | Path | None = None,
) -> dict:
    """Resolve the active ComfyUI base URL, optionally probing local + Spark LAN candidates."""
    candidates = resolve_comfyui_candidates(
        base_url,
        include_remote=include_remote,
        ssh_config_path=ssh_config_path,
    )
    if not probe:
        return {
            "url": candidates[0],
            "available": None,
            "candidates": candidates,
            "probe_errors": {},
        }

    probe_errors: dict[str, str] = {}
    for cand in candidates:
        res = probe_comfyui_endpoint(cand, timeout=probe_timeout)
        if res.get("available"):
            return {
                "url": cand,
                "available": True,
                "candidates": candidates,
                "probe_errors": probe_errors,
                "stats": res.get("stats"),
            }
        probe_errors[cand] = str(res.get("error") or "unreachable")

    err_msg, remediation = _build_comfyui_remediation(candidates, probe_errors)
    return {
        "url": candidates[0],
        "available": False,
        "candidates": candidates,
        "probe_errors": probe_errors,
        "error": err_msg,
        "remediation": remediation,
    }


def _base_url(url: str | None = None) -> str:
    return resolve_comfyui_candidates(url, include_remote=False)[0]


def _music_base_url(url: str | None = None) -> str:
    if isinstance(url, str) and url.strip():
        return _normalize_http_url(url)
    raw_env = (os.environ.get("HELIX_MUSIC_URL") or "").strip()
    if raw_env:
        return _normalize_http_url(raw_env)
    return f"http://{DEFAULT_LOCAL_HOST}:{_music_port()}"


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
    resolved = resolve_comfyui_url(
        base_url,
        probe=True,
        probe_timeout=min(float(timeout), 5.0),
        include_remote=(base_url is None),
    )
    if resolved.get("available"):
        result = {
            "available": True,
            "url": resolved["url"],
            "tried_urls": resolved["candidates"],
            "stats": resolved.get("stats") or {},
        }
    else:
        first_url = resolved["url"]
        err_detail = (resolved.get("probe_errors") or {}).get(first_url) or resolved.get("error") or "ComfyUI offline"
        result = {
            "available": False,
            "url": first_url,
            "tried_urls": resolved["candidates"],
            "probe_errors": resolved.get("probe_errors") or {},
            "error": str(err_detail)[:240],
            "remediation": resolved.get("remediation") or "",
        }
    result["music"] = _music_status(timeout=min(float(timeout), 5.0))
    return result


def _music_status(base_url: str | None = None, timeout: float = 3.0) -> dict:
    base = _music_base_url(base_url)
    try:
        with _urlopen(base + "/system_stats", timeout=min(timeout, 10.0)) as response:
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
    candidates = resolve_comfyui_candidates(base_url, include_remote=(base_url is None))
    body = json.dumps({"prompt": payload}).encode()
    errors: dict[str, str] = {}
    for cand in candidates:
        request = urllib.request.Request(cand + "/prompt", data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        req_timeout = min(timeout, 30.0) if cand == candidates[0] and len(candidates) == 1 else min(timeout, 4.0)
        try:
            with _urlopen(request, timeout=req_timeout) as response:
                result = json.loads(response.read(1 << 20))
            return {"submitted": True, "url": cand, "result": result,
                    "prompt_id": result.get("prompt_id") if isinstance(result, dict) else None}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            errors[cand] = f"{type(exc).__name__}: {exc}"[:200]
    err_msg, remediation = _build_comfyui_remediation(candidates, errors)
    return {
        "submitted": False,
        "url": candidates[0],
        "tried_urls": candidates,
        "probe_errors": errors,
        "error": err_msg,
        "remediation": remediation,
    }


def _submit_music(preset: dict, base_url: str | None = None, timeout: float = 10.0) -> dict:
    base = _music_base_url(base_url)
    body = json.dumps({"prompt": preset}).encode()
    request = urllib.request.Request(base + "/prompt", data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    try:
        with _urlopen(request, timeout=min(timeout, 30.0)) as response:
            result = json.loads(response.read(1 << 20))
        return {"submitted": True, "url": base, "service": "helix-music", "result": result,
                "prompt_id": result.get("prompt_id") if isinstance(result, dict) else None}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"submitted": False, "url": base, "service": "helix-music",
                "error": str(exc)[:200]}


def _query_history(base: str, prompt_id: str, timeout: float) -> dict:
    with _urlopen(base + "/history/" + urllib.parse.quote(prompt_id),
                  timeout=min(timeout, 15.0)) as response:
        return json.loads(response.read(4 << 20))


def history(prompt_id: str, base_url: str | None = None, timeout: float = 5.0) -> dict:
    if not isinstance(prompt_id, str) or not prompt_id or len(prompt_id) > 128:
        raise ValueError("prompt_id must be a short string")
    candidates = resolve_comfyui_candidates(base_url, include_remote=(base_url is None))
    first_error = ""
    for cand in candidates:
        try:
            payload = _query_history(cand, prompt_id, min(timeout, 3.0) if len(candidates) > 1 else timeout)
            if payload:
                return {"available": True, "source": "comfyui", "url": cand,
                        "prompt_id": prompt_id, "history": payload}
            if not first_error:
                first_error = f"prompt_id not in ComfyUI history at {cand}"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if not first_error:
                first_error = f"{cand} -> {type(exc).__name__}: {exc}"[:200]
    music = _music_base_url(base_url)
    try:
        payload = _query_history(music, prompt_id, timeout)
        if payload:
            return {"available": True, "source": "helix-music", "url": music,
                    "prompt_id": prompt_id, "history": payload}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    return {"available": False, "prompt_id": prompt_id, "tried_urls": candidates, "error": first_error}


# ---- discovery, workflow builder, polling, PNG receipt & media fetch --------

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


def _get_object_info_with_error(
    node_class: str,
    base_url: str | None = None,
    timeout: float = 5.0,
) -> tuple[dict, str | None]:
    base = _base_url(base_url)
    url = base + "/object_info/" + urllib.parse.quote(node_class, safe="")
    try:
        with _urlopen(url, timeout=min(max(0.1, float(timeout)), 15.0)) as response:
            payload = json.loads(response.read(2 << 20))
        if isinstance(payload, dict):
            return payload, None
        return {}, f"Non-object JSON returned from {url}"
    except urllib.error.HTTPError as exc:
        return {}, f"HTTPError {exc.code} ({exc.reason}) on {url}"[:220]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {}, f"{type(exc).__name__}: {exc}"[:220]


def _get_object_info(node_class: str, base_url: str | None = None, timeout: float = 5.0) -> dict:
    payload, _err = _get_object_info_with_error(node_class, base_url=base_url, timeout=timeout)
    return payload


def discover_checkpoints(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return installed ComfyUI checkpoint filenames via `/object_info/CheckpointLoaderSimple`."""
    candidates = resolve_comfyui_candidates(base_url, include_remote=(base_url is None))
    per_try_timeout = min(float(timeout), 0.75) if len(candidates) > 1 else float(timeout)
    for cand in candidates:
        payload, err = _get_object_info_with_error("CheckpointLoaderSimple", base_url=cand, timeout=per_try_timeout)
        if err is None:
            choices = _extract_object_info_choices(payload, "CheckpointLoaderSimple", "ckpt_name")
            if choices or len(candidates) == 1:
                return choices
    return []


def discover_loras(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return installed ComfyUI LoRA filenames via `/object_info/LoraLoader`."""
    candidates = resolve_comfyui_candidates(base_url, include_remote=(base_url is None))
    per_try_timeout = min(float(timeout), 0.75) if len(candidates) > 1 else float(timeout)
    for cand in candidates:
        payload, err = _get_object_info_with_error("LoraLoader", base_url=cand, timeout=per_try_timeout)
        if err is None:
            return _extract_object_info_choices(payload, "LoraLoader", "lora_name")
    return []


def discover_video_models(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return installed ComfyUI video diffusion models (UNETLoader or video checkpoints)."""
    candidates = resolve_comfyui_candidates(base_url, include_remote=(base_url is None))
    per_try_timeout = min(float(timeout), 0.75) if len(candidates) > 1 else float(timeout)
    for cand in candidates:
        unet_payload, unet_err = _get_object_info_with_error("UNETLoader", base_url=cand, timeout=per_try_timeout)
        ckpt_payload, ckpt_err = _get_object_info_with_error(
            "CheckpointLoaderSimple",
            base_url=cand,
            timeout=per_try_timeout,
        )
        if unet_err is not None and ckpt_err is not None:
            continue
        found: list[str] = []
        if unet_err is None:
            for name in _extract_object_info_choices(unet_payload, "UNETLoader", "unet_name"):
                if any(marker in name.lower() for marker in _VIDEO_MODEL_MARKERS):
                    found.append(name)
        if ckpt_err is None:
            for ckpt in _extract_object_info_choices(ckpt_payload, "CheckpointLoaderSimple", "ckpt_name"):
                if any(marker in ckpt.lower() for marker in _VIDEO_MODEL_MARKERS) and ckpt not in found:
                    found.append(ckpt)
        return found
    return []


def discover_upscale_models(base_url: str | None = None, timeout: float = 5.0) -> list[str]:
    """Return available ComfyUI upscale models (e.g. RealESRGAN_x4plus.safetensors)."""
    payload = _get_object_info("UpscaleModelLoader", base_url=base_url, timeout=timeout)
    return _extract_object_info_choices(payload, "UpscaleModelLoader", "model_name")


def build_txt2img_workflow(
    prompt: str,
    *,
    negative_prompt: str = "",
    checkpoint: str | None = None,
    lora: str | None = None,
    lora_strength: float = 1.0,
    width: int = 512,
    height: int = 512,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    sampler_name: str | None = None,
    scheduler: str | None = None,
    denoise: float = 1.0,
    hires_fix: bool = False,
    hires_scale: float = 1.5,
    hires_steps: int | None = None,
    hires_denoise: float = 0.45,
    upscale_model: str | None = None,
) -> dict:
    """Build a runnable ComfyUI API txt2img graph with full sampler/CFG/LoRA controls,
    optional 2-pass multi-step latent Hires-Fix refinement, and optional ESRGAN upscale."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    clean_prompt = prompt.strip()[:2000]
    clean_neg = (
        negative_prompt.strip()[:1000]
        if isinstance(negative_prompt, str) and negative_prompt.strip()
        else "blurry, low quality, distorted, watermark, text artifacts"
    )
    w = max(256, min(2048, (int(width) // 8) * 8))
    h = max(256, min(2048, (int(height) // 8) * 8))
    ckpt = (checkpoint or _PREFERRED_CHECKPOINT).strip()
    raw_lora = lora.strip() if isinstance(lora, str) and lora.strip() else None
    lora_name = None if (raw_lora is None or raw_lora.lower() in {"none", "off", "false"}) else raw_lora
    eff_lora_strength = max(0.0, min(2.0, float(lora_strength)))
    is_lcm = bool(lora_name and "lcm" in lora_name.lower())
    eff_steps = max(1, min(80, int(steps))) if steps is not None else (8 if is_lcm else 24)
    eff_cfg = max(1.0, min(20.0, float(cfg))) if cfg is not None else (1.8 if is_lcm else 7.0)
    eff_sampler = (sampler_name or ("lcm" if is_lcm else "dpmpp_2m")).strip()
    eff_scheduler = (scheduler or ("sgm_uniform" if is_lcm else "karras")).strip()
    eff_denoise = max(0.05, min(1.0, float(denoise)))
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
                "strength_model": eff_lora_strength,
                "strength_clip": eff_lora_strength,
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
                "denoise": eff_denoise,
            },
        },
    })
    latent_out = "5"
    if hires_fix:
        scale = max(1.1, min(2.5, float(hires_scale)))
        hi_w = max(512, min(2048, (int(round(w * scale)) // 8) * 8))
        hi_h = max(512, min(2048, (int(round(h * scale)) // 8) * 8))
        hi_steps = max(4, min(60, int(hires_steps))) if hires_steps is not None else (6 if is_lcm else 16)
        hi_denoise = max(0.15, min(0.85, float(hires_denoise)))
        graph["9"] = {
            "class_type": "LatentUpscale",
            "inputs": {
                "samples": ["5", 0],
                "upscale_method": "bislerp",
                "width": hi_w,
                "height": hi_h,
                "crop": "disabled",
            },
        }
        graph["10"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": [model_src, 0],
                "positive": ["2", 0],
                "negative": ["3", 0],
                "latent_image": ["9", 0],
                "seed": (eff_seed + 1) & 0xFFFFFFFF,
                "steps": hi_steps,
                "cfg": eff_cfg,
                "sampler_name": eff_sampler,
                "scheduler": eff_scheduler,
                "denoise": hi_denoise,
            },
        }
        latent_out = "10"

    graph["6"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": [latent_out, 0], "vae": ["1", 2]},
    }
    image_out = "6"
    if isinstance(upscale_model, str) and upscale_model.strip() and upscale_model.strip().lower() not in {"none", "off"}:
        graph["11"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": upscale_model.strip()},
        }
        graph["12"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["11", 0], "image": ["6", 0]},
        }
        image_out = "12"
    graph["7"] = {
        "class_type": "SaveImage",
        "inputs": {"images": [image_out, 0], "filename_prefix": "helix_chat"},
    }
    return graph


def _apply_workflow_overrides(workflow: dict, overrides: dict | None) -> dict:
    """Safely patch node inputs on a ComfyUI workflow dict (in a deep copy)."""
    import copy
    out = copy.deepcopy(workflow)
    if not isinstance(overrides, dict):
        return out
    for node_id, patch in overrides.items():
        key = str(node_id)
        if key in out and isinstance(out[key], dict) and isinstance(patch, dict):
            inputs = out[key].get("inputs")
            if isinstance(inputs, dict):
                for k, v in patch.items():
                    if isinstance(k, str):
                        inputs[k] = v
    return out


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
    with _urlopen(url, timeout=min(timeout, 60.0)) as response:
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


def inspect_png_bytes(raw_bytes: bytes) -> dict:
    """Pure-stdlib PNG header, chunk, CRC, and pixel-entropy inspector (zero PIL/torch)."""
    data = bytes(raw_bytes)
    nbytes = len(data)
    sig_valid = nbytes >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n"
    if not sig_valid:
        return {
            "png_signature_valid": False,
            "ihdr_valid": False,
            "crc_valid": False,
            "has_idat": False,
            "has_iend": False,
            "width": 0,
            "height": 0,
            "bit_depth": 0,
            "color_type": 0,
            "bytes": nbytes,
            "non_trivial": False,
            "unique_sample_bytes": 0,
        }

    width = 0
    height = 0
    bit_depth = 0
    color_type = 0
    ihdr_valid = False
    crc_valid = True
    has_idat = False
    has_iend = False
    idat_parts: list[bytes] = []

    pos = 8
    first_chunk = True
    while pos + 12 <= nbytes:
        clen = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        cstart = pos + 8
        cend = cstart + clen
        if cend + 4 > nbytes:
            crc_valid = False
            break
        payload = data[cstart:cend]
        expected_crc = struct.unpack(">I", data[cend:cend + 4])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            crc_valid = False
        if first_chunk:
            first_chunk = False
            if ctype == b"IHDR" and clen == 13:
                width, height, bit_depth, color_type, comp_m, filt_m, inter_m = struct.unpack(">IIBBBBB", payload)
                ihdr_valid = bool(width > 0 and height > 0 and comp_m == 0 and filt_m == 0 and inter_m in (0, 1))
        if ctype == b"IDAT":
            has_idat = True
            idat_parts.append(payload)
        elif ctype == b"IEND":
            has_iend = (clen == 0)
            pos = cend + 4
            break
        pos = cend + 4

    non_trivial = False
    unique_sample_bytes = 0
    if ihdr_valid and idat_parts:
        try:
            raw_pixels = zlib.decompress(b"".join(idat_parts), 15, 32 * 1024 * 1024)
            stride = max(1, len(raw_pixels) // 4096)
            unique_sample_bytes = len(set(raw_pixels[::stride]))
            non_trivial = unique_sample_bytes >= 6
        except zlib.error:
            non_trivial = False

    return {
        "png_signature_valid": True,
        "ihdr_valid": ihdr_valid,
        "crc_valid": crc_valid,
        "has_idat": has_idat,
        "has_iend": has_iend,
        "width": int(width),
        "height": int(height),
        "bit_depth": int(bit_depth),
        "color_type": int(color_type),
        "bytes": nbytes,
        "non_trivial": non_trivial,
        "unique_sample_bytes": unique_sample_bytes,
    }


def build_png_receipt(
    raw_bytes: bytes,
    *,
    mime_type: str = "image/png",
    backend: str = "comfyui",
    url: str = "",
    prompt: str = "",
    checkpoint: str | None = None,
    is_real_generation: bool = True,
    fallback_used: bool = False,
) -> dict:
    """Build a verifiable `helix.png_receipt.v1` contract dictionary for generated PNG bytes."""
    data = bytes(raw_bytes)
    sha256_hex = hashlib.sha256(data).hexdigest()
    png_info = inspect_png_bytes(data)
    meets_highres = bool(
        png_info["png_signature_valid"]
        and png_info["ihdr_valid"]
        and png_info["crc_valid"]
        and png_info["has_idat"]
        and png_info["has_iend"]
        and png_info["width"] >= MIN_HIGHRES_PNG_WIDTH
        and png_info["height"] >= MIN_HIGHRES_PNG_HEIGHT
        and png_info["bytes"] >= MIN_HIGHRES_PNG_BYTES
        and png_info["non_trivial"]
    )
    return {
        "schema": PNG_RECEIPT_SCHEMA,
        "sha256": sha256_hex,
        "bytes": len(data),
        "mime_type": str(mime_type or "image/png"),
        "width": png_info["width"],
        "height": png_info["height"],
        "png_signature_valid": png_info["png_signature_valid"],
        "ihdr_valid": png_info["ihdr_valid"],
        "crc_valid": png_info["crc_valid"],
        "has_idat": png_info["has_idat"],
        "has_iend": png_info["has_iend"],
        "non_trivial": png_info["non_trivial"],
        "meets_highres_contract": meets_highres,
        "backend": str(backend),
        "url": str(url),
        "checkpoint": checkpoint,
        "is_real_generation": bool(is_real_generation),
        "fallback_used": bool(fallback_used),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest() if prompt else "",
    }


def synthesize_offline_fallback_png(
    prompt: str,
    *,
    width: int = 512,
    height: int = 512,
    seed: int | None = None,
) -> bytes:
    """Synthesize a verified `>= 512x512` pure-Python PNG fallback when ComfyUI is offline."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    from .compressed_media_specialists_runtime import generate_highres_procedural_png

    eff_w = max(MIN_HIGHRES_PNG_WIDTH, min(1024, (int(width) // 8) * 8))
    eff_h = max(MIN_HIGHRES_PNG_HEIGHT, min(1024, (int(height) // 8) * 8))
    png_bytes = generate_highres_procedural_png(prompt.strip()[:2000], width=eff_w, height=eff_h, seed=seed)
    receipt = build_png_receipt(
        png_bytes,
        mime_type="image/png",
        backend="local_procedural_fallback",
        prompt=prompt.strip()[:2000],
        checkpoint=_PROCEDURAL_CHECKPOINT_ID,
        is_real_generation=False,
        fallback_used=True,
    )
    if not receipt["meets_highres_contract"]:
        raise RuntimeError("offline procedural PNG failed high-resolution receipt contract")
    return png_bytes


def _default_allow_local_fallback(allow_local_fallback: bool | None) -> bool:
    if allow_local_fallback is not None:
        return bool(allow_local_fallback)
    # Prevent `ImageSpecialistAdapter._try_http_engine` from mislabeling procedural fallback as `comfyui_live`.
    try:
        caller_name = sys._getframe(2).f_code.co_name
        if caller_name == "_try_http_engine":
            return False
    except (AttributeError, ValueError):
        pass
    return True


def _build_offline_fallback_response(
    clean_prompt: str,
    *,
    width: int,
    height: int,
    seed: int | None,
    primary_url: str,
    tried_urls: list[str],
    probe_errors: dict[str, str],
    error_msg: str,
    remediation: str,
    started_monotonic: float,
) -> dict:
    png_bytes = synthesize_offline_fallback_png(clean_prompt, width=width, height=height, seed=seed)
    receipt = build_png_receipt(
        png_bytes,
        mime_type="image/png",
        backend="local_procedural_fallback",
        url=primary_url,
        prompt=clean_prompt,
        checkpoint=_PROCEDURAL_CHECKPOINT_ID,
        is_real_generation=False,
        fallback_used=True,
    )
    slug = re.sub(r"[^a-z0-9_-]+", "-", clean_prompt.lower()).strip("-_")[:32] or "image"
    fname = f"helix_fallback_{slug}_{receipt['sha256'][:8]}.png"
    data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    return {
        "ok": True,
        "available": False,
        "backend": "local_procedural_fallback",
        "mode": "procedural_fallback",
        "is_real_generation": False,
        "fallback_used": True,
        "checkpoint": _PROCEDURAL_CHECKPOINT_ID,
        "lora": None,
        "url": primary_url,
        "tried_urls": tried_urls,
        "probe_errors": probe_errors,
        "comfyui_error": error_msg,
        "remediation": remediation,
        "elapsed_s": round(time.monotonic() - started_monotonic, 3),
        "sha256": receipt["sha256"],
        "width": receipt["width"],
        "height": receipt["height"],
        "bytes": receipt["bytes"],
        "receipt": receipt,
        "media": [
            {
                "kind": "image",
                "label": "Local procedural fallback PNG (ComfyUI offline; not photoreal diffusion)",
                "filename": fname,
                "mime_type": "image/png",
                "data_uri": data_uri,
            }
        ],
    }


def generate_image(
    prompt: str,
    *,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    steps: int | None = None,
    cfg: float | None = None,
    seed: int | None = None,
    sampler_name: str | None = None,
    scheduler: str | None = None,
    checkpoint: str | None = None,
    lora: str | None = None,
    lora_strength: float = 1.0,
    hires_fix: bool = False,
    hires_scale: float = 1.5,
    hires_steps: int | None = None,
    hires_denoise: float = 0.45,
    upscale_model: str | None = None,
    workflow_name: str | None = None,
    workflow_overrides: dict | None = None,
    state_dir: str | Path | None = None,
    base_url: str | None = None,
    timeout_s: float = 180.0,
    allow_local_fallback: bool | None = None,
    probe_timeout_s: float = 0.75,
) -> dict:
    """End-to-end ComfyUI image generation with Spark URL resolution, clear diagnostics, and local PNG fallback."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    clean_prompt = prompt.strip()[:2000]
    started = time.monotonic()
    eff_fallback = _default_allow_local_fallback(allow_local_fallback)

    candidates = resolve_comfyui_candidates(base_url, include_remote=(base_url is None))
    primary_url = candidates[0]
    per_probe_timeout = max(0.15, min(float(probe_timeout_s), 5.0)) if len(candidates) > 1 else min(5.0, max(0.2, float(timeout_s)))

    resolved_url: str | None = None
    checkpoints: list[str] = []
    probe_errors: dict[str, str] = {}
    any_reachable = False

    for cand in candidates:
        payload, err = _get_object_info_with_error("CheckpointLoaderSimple", base_url=cand, timeout=per_probe_timeout)
        if err is not None:
            probe_errors[cand] = err
            continue
        any_reachable = True
        found_ckpts = _extract_object_info_choices(payload, "CheckpointLoaderSimple", "ckpt_name")
        if found_ckpts:
            resolved_url = cand
            checkpoints = found_ckpts
            break
        probe_errors[cand] = "reachable, but 0 checkpoints installed under models/checkpoints/"

    if not resolved_url or not checkpoints:
        err_msg, remediation = _build_comfyui_remediation(candidates, probe_errors)
        if any_reachable:
            err_msg = (
                "ComfyUI reachable but no diffusion checkpoints installed ("
                + "; ".join(f"{u} -> {probe_errors[u]}" for u in candidates if u in probe_errors)
                + ")"
            )[:420]
        if eff_fallback:
            return _build_offline_fallback_response(
                clean_prompt,
                width=width,
                height=height,
                seed=seed,
                primary_url=primary_url,
                tried_urls=candidates,
                probe_errors=probe_errors,
                error_msg=err_msg,
                remediation=remediation,
                started_monotonic=started,
            )
        return {
            "ok": False,
            "available": any_reachable,
            "backend": "comfyui",
            "is_real_generation": False,
            "fallback_used": False,
            "url": primary_url,
            "tried_urls": candidates,
            "probe_errors": probe_errors,
            "remediation": remediation,
            "error": err_msg,
        }

    loras = discover_loras(base_url=resolved_url, timeout=min(5.0, max(0.5, float(timeout_s))))
    auto_ckpt, auto_lora = _select_checkpoint_and_lora(checkpoints, loras)
    ckpt = checkpoint.strip() if (isinstance(checkpoint, str) and checkpoint.strip() in checkpoints) else auto_ckpt
    if isinstance(lora, str) and lora.strip().lower() in {"none", "off", "false"}:
        chosen_lora = "none"
    elif isinstance(lora, str) and lora.strip() in loras:
        chosen_lora = lora.strip()
    else:
        chosen_lora = auto_lora
    eff_upscale = None
    if isinstance(upscale_model, str) and upscale_model.strip() and upscale_model.strip().lower() not in {"none", "off"}:
        avail_up = discover_upscale_models(base_url=resolved_url, timeout=min(5.0, max(0.5, float(timeout_s))))
        if upscale_model.strip() in avail_up:
            eff_upscale = upscale_model.strip()
        elif avail_up and upscale_model.strip().lower() in {"auto", "esrgan", "true"}:
            eff_upscale = avail_up[0]
    if isinstance(workflow_name, str) and workflow_name.strip() and state_dir is not None:
        loaded = load_workflow(state_dir, workflow_name.strip())
        if loaded.get("found") and isinstance(loaded.get("workflow"), dict):
            workflow = _apply_workflow_overrides(loaded["workflow"], workflow_overrides)
        else:
            workflow = build_txt2img_workflow(
                clean_prompt,
                negative_prompt=negative_prompt,
                checkpoint=ckpt,
                lora=chosen_lora,
                lora_strength=lora_strength,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                seed=seed,
                sampler_name=sampler_name,
                scheduler=scheduler,
                hires_fix=hires_fix,
                hires_scale=hires_scale,
                hires_steps=hires_steps,
                hires_denoise=hires_denoise,
                upscale_model=eff_upscale,
            )
            workflow = _apply_workflow_overrides(workflow, workflow_overrides)
    else:
        workflow = build_txt2img_workflow(
            clean_prompt,
            negative_prompt=negative_prompt,
            checkpoint=ckpt,
            lora=chosen_lora,
            lora_strength=lora_strength,
            width=width,
            height=height,
            steps=steps,
            cfg=cfg,
            seed=seed,
            sampler_name=sampler_name,
            scheduler=scheduler,
            hires_fix=hires_fix,
            hires_scale=hires_scale,
            hires_steps=hires_steps,
            hires_denoise=hires_denoise,
            upscale_model=eff_upscale,
        )
        workflow = _apply_workflow_overrides(workflow, workflow_overrides)
    lora = None if chosen_lora == "none" else chosen_lora
    sub = submit(workflow, base_url=resolved_url, timeout=15.0)
    if not sub.get("submitted") or not sub.get("prompt_id"):
        err_msg = f"ComfyUI prompt submission failed at {resolved_url}: {sub.get('error') or 'no prompt_id returned'}"
        _, remediation = _build_comfyui_remediation(candidates, {resolved_url: err_msg})
        if eff_fallback:
            return _build_offline_fallback_response(
                clean_prompt,
                width=width,
                height=height,
                seed=seed,
                primary_url=resolved_url,
                tried_urls=candidates,
                probe_errors={**probe_errors, resolved_url: err_msg},
                error_msg=err_msg,
                remediation=remediation,
                started_monotonic=started,
            )
        return {
            "ok": False,
            "available": False,
            "backend": "comfyui",
            "is_real_generation": False,
            "fallback_used": False,
            "url": resolved_url,
            "tried_urls": candidates,
            "error": err_msg,
            "remediation": remediation,
        }

    pid = str(sub["prompt_id"])
    waited = wait_for_result(pid, base_url=resolved_url, service="comfyui", timeout_s=timeout_s)
    if not waited.get("ok"):
        err_msg = str(waited.get("error") or f"ComfyUI image generation failed at {resolved_url}")
        return {
            "ok": False,
            "available": True,
            "backend": "comfyui",
            "is_real_generation": False,
            "fallback_used": False,
            "url": resolved_url,
            "tried_urls": candidates,
            "prompt_id": pid,
            "error": err_msg,
        }

    media_items: list[dict] = []
    first_receipt: dict | None = None
    for out in (waited.get("outputs") or [])[:4]:
        raw, mime = fetch_view_bytes(
            out["filename"],
            subfolder=out.get("subfolder", ""),
            folder_type=out.get("type", "output"),
            base_url=resolved_url,
            service="comfyui",
        )
        if not mime.startswith("image/"):
            mime = "image/png"
        if first_receipt is None:
            first_receipt = build_png_receipt(
                raw,
                mime_type=mime,
                backend="comfyui",
                url=resolved_url,
                prompt=clean_prompt,
                checkpoint=ckpt,
                is_real_generation=True,
                fallback_used=False,
            )
        data_uri = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
        media_items.append({
            "kind": "image",
            "label": f"Generated image ({ckpt})",
            "filename": out["filename"],
            "mime_type": mime,
            "data_uri": data_uri,
        })
    if not media_items or first_receipt is None:
        return {
            "ok": False,
            "available": True,
            "backend": "comfyui",
            "is_real_generation": False,
            "fallback_used": False,
            "url": resolved_url,
            "tried_urls": candidates,
            "prompt_id": pid,
            "error": "ComfyUI finished without downloadable image bytes",
        }
    return {
        "ok": True,
        "available": True,
        "backend": "comfyui",
        "is_real_generation": True,
        "fallback_used": False,
        "url": resolved_url,
        "tried_urls": candidates,
        "checkpoint": ckpt,
        "lora": lora,
        "prompt_id": pid,
        "elapsed_s": waited.get("elapsed_s"),
        "sha256": first_receipt["sha256"],
        "width": first_receipt["width"],
        "height": first_receipt["height"],
        "bytes": first_receipt["bytes"],
        "receipt": first_receipt,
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
