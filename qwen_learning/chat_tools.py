"""Tools for web chat: who may call what, and how one call is run.

The harness control tools (harness_tools.py), the agent-declared ext_ tools
and the seven verified math kinds already exist; this module is the policy
between them and a signed-in chat user. It builds the tool list a role is
offered, refuses anything outside that list at call time (a model can emit
any name), runs the call through the existing gated handlers and bounds the
result. It adds no capability of its own.

Roles
  operator  the whole suite: every harness tool, every ext_ tool, and math
            jobs that also teach the learner (the effect of POST /api/job).
  member    read-only and research tools only. Nothing that runs commands,
            makes arbitrary network requests, changes settings, starts
            workers or writes shared state; math jobs run statelessly with a
            short budget.
"""
from __future__ import annotations

import copy
import json
import re
import time

MAX_ROUNDS = 24
MAX_CALLS_PER_ROUND = 6
MAX_CALLS_PER_TURN = 64
MAX_RESULT_CHARS = 8000
MAX_PREVIEW_CHARS = 2400
MAX_ARGUMENT_CHARS = 32000
MAX_MEDIA_ITEMS = 6
MAX_MEDIA_URI_CHARS = 12_000_000
LOOP_SECONDS = None  # Unlimited tool/thinking loop duration; user can stop anytime via Stop button
MEMBER_MATH_TIMEOUT_MS = 30_000
OPERATOR_MATH_TIMEOUT_MS = 120_000

_SAFE_MEDIA_DATA_URI_RE = re.compile(
    r"^data:(?:"
    r"image/(?:png|jpeg|webp|gif)"
    r"|audio/(?:wav|mpeg|mp3|ogg|flac|mp4|webm)"
    r"|video/(?:mp4|webm)"
    r"|model/(?:gltf-binary|obj|stl)"
    r"|application/x-ply"
    r");base64,[A-Za-z0-9+/=\s]+$",
    re.IGNORECASE,
)
_SAFE_SAME_ORIGIN_API_RE = re.compile(r"^/api/[A-Za-z0-9_./?&=%-]+$")
_BASE64_MEDIA_FIELDS = (
    ("image_base64", "image/png", "image", "Generated image", "helix-image.png"),
    ("gif_base64", "image/gif", "video", "Generated video", "helix-video.gif"),
    ("audio_base64", "audio/wav", "audio", "Generated audio", "helix-audio.wav"),
    ("video_base64", "video/mp4", "video", "Generated video", "helix-video.mp4"),
    ("glb_base64", "model/gltf-binary", "model_3d", "Generated 3D model", "helix-model.glb"),
    ("obj_base64", "model/obj", "model_3d", "Generated 3D mesh (OBJ)", "helix-model.obj"),
)

# Harness kinds a member may call with any arguments: each mirrors a read the
# page (or a chat command) already gives every signed-in user.
MEMBER_KINDS = frozenset({
    "search", "memory_search", "quantum", "goals_list", "doc", "learned",
    "adapters", "setting_list", "instance_list", "company_status",
    "team_status", "team_read",
    "tool_policy_summary", "tool_list", "skill_list", "skill_get",
    "ui_panel_list", "tune_current", "tune_propose", "learner_artifacts",
    "generate_image", "generate_video", "generate_music", "generate_3d", "speak",
    "omni_generate", "self_inspect", "list_window_apps", "3d_model",
    "open_script_window", "open_terminal_window", "open_workspace_window",
    "screenshot_env",
    "library_list", "library_create_section", "library_write_book", "library_recall",
    "schedule_create", "schedule_list", "schedule_cancel", "schedule_history",
    "agent_spawn", "agent_tree", "agent_delegate", "agent_message", "agent_control",
    "board_post", "board_read"})

# Harness kinds a member may call only with these sub-operations.
MEMBER_SUBS = {
    "frontier": ("status",),
    "comfyui": ("status", "list", "load"),
    "coding_bench": ("status",),
    "self_improve": ("status",),
}

OPERATOR_ONLY = "this tool needs an operator account"

_math_cache = None


def _math_schemas():
    global _math_cache
    if _math_cache is None:
        from .arms import tools_schema
        _math_cache = tools_schema()
    return _math_cache


def _narrowed(schema, subs):
    """A copy of a harness schema whose `sub` argument only offers `subs`."""
    narrowed = copy.deepcopy(schema)
    parameters = narrowed["function"].get("parameters")
    properties = parameters.get("properties") if isinstance(parameters, dict) else None
    if isinstance(properties, dict) and isinstance(properties.get("sub"), dict):
        properties["sub"]["enum"] = list(subs)
    narrowed["function"]["description"] = (
        str(narrowed["function"].get("description", "")).rstrip() +
        " (This account may use: " + ", ".join(subs) + ".)")
    return narrowed


def tool_schemas(role, state_dir):
    """The OpenAI-style tool list offered to one chat role.

    Deterministic for a role (and, for operators, for the current set of
    declared ext_ tools) so the model server can reuse its cached prefix.
    """
    from .harness_tools import harness_tools_schema
    if role == "operator":
        return harness_tools_schema(state_dir=state_dir) + list(_math_schemas())
    offered = []
    for schema in harness_tools_schema():
        short = schema["function"]["name"][len("harness_"):]
        if short in MEMBER_KINDS:
            offered.append(schema)
        elif short in MEMBER_SUBS:
            offered.append(_narrowed(schema, MEMBER_SUBS[short]))
    return offered + list(_math_schemas())


def admit(name, arguments, role):
    """None when `role` may run this call, else the refusal text.

    Enforced at call time whatever was offered: the offered list is advice
    to the model, this is the gate.
    """
    if not isinstance(name, str) or not name:
        return "the tool call had no name"
    if name.startswith("solve_"):
        known = {schema["function"]["name"] for schema in _math_schemas()}
        return None if name in known else f"unknown tool {name!r}"
    if role == "operator":
        if name.startswith("ext_"):
            return None
        from .harness_tools import SAFE_KINDS
        if name.startswith("harness_") and name[len("harness_"):] in SAFE_KINDS:
            return None
        return f"unknown tool {name!r}"
    if name.startswith("ext_"):
        return OPERATOR_ONLY
    if not name.startswith("harness_"):
        return f"unknown tool {name!r}"
    short = name[len("harness_"):]
    if short in MEMBER_KINDS:
        return None
    if short in MEMBER_SUBS:
        sub = arguments.get("sub", "status") if isinstance(arguments, dict) else "status"
        if sub in MEMBER_SUBS[short]:
            return None
        return f"{OPERATOR_ONLY} for {sub!r}; this account may use: " + ", ".join(MEMBER_SUBS[short])
    from .harness_tools import SAFE_KINDS
    return OPERATOR_ONLY if short in SAFE_KINDS else f"unknown tool {name!r}"


_INLINE_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_INLINE_FUNCTION_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*(?:</function>|$)", re.S)
_INLINE_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)
_LEAKED_TAG_RE = re.compile(
    r"</?(?:tool_call|think|thinking|function|parameter)(?:=[^>\s]*)?\s*>?",
    re.I,
)


def parse_inline_tool_calls(text):
    """OpenAI-style tool calls recovered from Qwen4 `<tool_call>` (or bare `<function=..>`)
    markup that leaked into the reply text (XML `<function=..><parameter=..>` or JSON body).

    Returns [] when the text holds no parseable call. Used as a fallback when an
    upstream server streamed the markup as prose instead of structured calls,
    so a turn never stalls on a call it printed but never ran."""
    if not isinstance(text, str) or ("<tool_call>" not in text and "<function=" not in text):
        return []
    calls = []

    def _parse_fn_body(fn_name: str, body: str) -> None:
        args = {}
        for param in _INLINE_PARAM_RE.finditer(body):
            raw = param.group(2).strip()
            try:
                args[param.group(1).strip()] = json.loads(raw)
            except ValueError:
                args[param.group(1).strip()] = raw
        calls.append({
            "id": f"call_xml_{len(calls)}_{int(time.time() * 1000) % 100000}",
            "type": "function",
            "function": {
                "name": fn_name.strip(),
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })

    if "<tool_call>" in text:
        for block in _INLINE_TOOL_CALL_RE.finditer(text):
            inner = block.group(1).strip()
            fns = list(_INLINE_FUNCTION_RE.finditer(inner))
            if fns:
                for fn in fns:
                    _parse_fn_body(fn.group(1), fn.group(2))
            elif inner.startswith("{"):
                try:
                    obj = json.loads(inner)
                except ValueError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    raw_args = obj.get("arguments", {})
                    calls.append({
                        "id": f"call_json_{len(calls)}_{int(time.time() * 1000) % 100000}",
                        "type": "function",
                        "function": {
                            "name": obj["name"],
                            "arguments": raw_args if isinstance(raw_args, str)
                            else json.dumps(raw_args, ensure_ascii=False),
                        },
                    })
    else:
        for fn in _INLINE_FUNCTION_RE.finditer(text):
            _parse_fn_body(fn.group(1), fn.group(2))
    return calls


class StreamTagFilter:
    """Streaming holdback filter for `_chat_stream` that prevents raw `<tool_call>`,
    `<function=...>`, `<think>`, and `<thinking>` markup from leaking into chat prose.

    - `<think>...</think>` and `<thinking>...</thinking>` inside `delta` are rerouted
      cleanly into the `reasoning` channel instead of polluting the main reply.
    - `<tool_call>...</tool_call>` (or bare `<function=...>`) blocks are held back
      silently and accumulated in `raw_captured` so `parse_inline_tool_calls()` can
      execute them cleanly at the end of the round.
    - Stray closing tags (`</tool_call>`, `</think>`, `</thinking>`, `</function>`)
      are stripped and flagged via `had_stray_tag` so the checker rewind-and-retry
      guard can clean up or continue cleanly without stalling.
    """

    _OPEN_TAGS = ("<tool_call>", "<function=", "<thinking>", "<think>")
    _CLOSE_STRAY = ("</tool_call>", "</thinking>", "</think>", "</function>", "</parameter>")
    _ALL_PREFIXES = _OPEN_TAGS + _CLOSE_STRAY

    def __init__(self) -> None:
        self._buf = ""
        self._mode = "text"  # "text" | "think" | "tool"
        self._think_close = "</think>"
        self.clean_text_parts: list[str] = []
        self.tool_captured: list[str] = []
        self.had_tool_markup = False
        self.had_stray_tag = False
        self.clean_before_leak: str | None = None

    def _mark_leak_checkpoint(self) -> None:
        if self.clean_before_leak is None:
            self.clean_before_leak = "".join(self.clean_text_parts).rstrip()

    def _pending_prefix_len(self, s: str) -> int:
        """How many trailing chars of `s` could be the start of a watched tag."""
        lt = s.rfind("<")
        if lt < 0:
            return 0
        tail = s[lt:]
        if len(tail) >= 16:
            return 0
        low = tail.lower()
        for tag in self._ALL_PREFIXES:
            if tag.startswith(low):
                return len(tail)
        return 0

    def feed(self, chunk: str) -> tuple[str, str]:
        """Consume a delta chunk; return `(visible_text, rerouted_reasoning)`."""
        if not chunk:
            return "", ""
        self._buf += chunk
        vis: list[str] = []
        reas: list[str] = []
        while self._buf:
            if self._mode == "tool":
                self.tool_captured.append(self._buf)
                self._buf = ""
                break
            if self._mode == "think":
                low = self._buf.lower()
                idx = low.find(self._think_close)
                if idx >= 0:
                    if idx > 0:
                        reas.append(self._buf[:idx])
                    self._buf = self._buf[idx + len(self._think_close):]
                    self._mode = "text"
                    continue
                hold = self._pending_prefix_len(self._buf)
                emit = self._buf[:-hold] if hold else self._buf
                if emit:
                    reas.append(emit)
                self._buf = self._buf[-hold:] if hold else ""
                break
            # mode == "text"
            low = self._buf.lower()
            best_idx = -1
            best_tag = ""
            for tag in self._ALL_PREFIXES:
                pos = low.find(tag)
                if pos >= 0 and (best_idx < 0 or pos < best_idx):
                    best_idx = pos
                    best_tag = tag
            if best_idx >= 0:
                if best_idx > 0:
                    pre = self._buf[:best_idx]
                    vis.append(pre)
                    self.clean_text_parts.append(pre)
                if best_tag in ("<tool_call>", "<function="):
                    self._mark_leak_checkpoint()
                    self.had_tool_markup = True
                    self._mode = "tool"
                    self.tool_captured.append(self._buf[best_idx:])
                    self._buf = ""
                    break
                if best_tag in ("<think>", "<thinking>"):
                    self._think_close = "</thinking>" if best_tag == "<thinking>" else "</think>"
                    self._buf = self._buf[best_idx + len(best_tag):]
                    self._mode = "think"
                    continue
                # Stray closing tag (e.g. `</tool_call>`, `</thinking>`, `</think>`)
                self._mark_leak_checkpoint()
                self.had_stray_tag = True
                self._buf = self._buf[best_idx + len(best_tag):]
                continue
            hold = self._pending_prefix_len(self._buf)
            emit = self._buf[:-hold] if hold else self._buf
            if emit:
                vis.append(emit)
                self.clean_text_parts.append(emit)
            self._buf = self._buf[-hold:] if hold else ""
            break
        return "".join(vis), "".join(reas)

    def flush(self) -> tuple[str, str]:
        """Flush buffered tail at end of round."""
        if not self._buf:
            return "", ""
        tail = self._buf
        self._buf = ""
        if self._mode == "tool":
            self.tool_captured.append(tail)
            return "", ""
        if self._mode == "think":
            self._mark_leak_checkpoint()
            self.had_stray_tag = True
            return "", tail
        # If tail is an incomplete tag like `<tool_call` or `<think`, strip & mark leak
        low = tail.lower()
        if any(tag.startswith(low) for tag in self._ALL_PREFIXES):
            self._mark_leak_checkpoint()
            self.had_stray_tag = True
            return "", ""
        self.clean_text_parts.append(tail)
        return tail, ""

    @property
    def captured_tool_text(self) -> str:
        return "".join(self.tool_captured)

    @property
    def visible_text(self) -> str:
        return "".join(self.clean_text_parts)


def strip_leaked_tags(text: str) -> str:
    """Remove any residual `<tool_call>` / `<think>` / `<function=...>` tags from text."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", text, flags=re.S | re.I)
    cleaned = re.sub(r"<function=[^>]+>.*?(?:</function>|$)", "", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"<thinking?>.*?(?:</thinking?>|$)", "", cleaned, flags=re.S | re.I)
    cleaned = _LEAKED_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def bounded_json(value, limit=MAX_RESULT_CHARS):
    """`value` as JSON text of at most about `limit` characters that is always
    valid JSON: an oversized result is wrapped, never cut mid-string."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        encoded = json.dumps({"error": "the tool returned a value that is not JSON"})
    if len(encoded) <= limit:
        return encoded
    return json.dumps({"truncated": True, "chars": len(encoded), "text": encoded[:max(0, limit - 200)]},
                      ensure_ascii=False)


def _preview(value):
    """Readable text of a tool result for the person watching the chat."""
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        text = str(value)
    if len(text) > MAX_PREVIEW_CHARS:
        text = text[:MAX_PREVIEW_CHARS] + "\n… (" + format(len(text) - MAX_PREVIEW_CHARS, ",") + " more characters)"
    return text


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field in tool arguments")
        result[key] = value
    return result


def _finite(value):
    raise ValueError("tool arguments cannot contain non-finite numbers")


def parse_arguments(raw):
    """Strictly parsed tool arguments. A model's malformed JSON is an error,
    never an empty call: running a state-changing tool with no arguments is
    not a safe fallback."""
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, str):
        raise ValueError("tool arguments were not text")
    if len(raw) > MAX_ARGUMENT_CHARS:
        raise ValueError("tool arguments were too long")
    try:
        parsed = json.loads(raw, object_pairs_hook=_unique_keys, parse_constant=_finite)
    except RecursionError:
        raise ValueError("tool arguments were nested too deeply") from None
    except ValueError as exc:
        if "duplicate" in str(exc) or "non-finite" in str(exc):
            raise
        raise ValueError("tool arguments were not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed


def _run_math(name, job, *, role, workflow, prompt):
    if name != "solve_" + str(job.get("kind")):
        return {"error": "tool name and job kind do not match"}
    if job.get("kind") == "numeric_pattern_fit":
        # Hold-out data the model invented can make its own pattern look
        # verified; only data the user actually supplied counts.
        from .workflow import _bind_pattern_data
        binding = _bind_pattern_data(prompt, job)
        if not binding["matched"]:
            return {"status": "needs_data", "reason": binding["reason"],
                    "answer": "Ask the user for the JSON problem (training, validation, predict_x, "
                              "max_degree). The job must match what they supplied exactly."}
    cap = OPERATOR_MATH_TIMEOUT_MS if role == "operator" else MEMBER_MATH_TIMEOUT_MS
    budget = job.get("budget")
    if isinstance(budget, dict):
        timeout = budget.get("timeout_ms")
        if type(timeout) in (int, float) and timeout > cap:
            budget["timeout_ms"] = cap
    if role == "operator" and workflow is not None:
        return workflow.run_job(job, learn=True)
    from .arms import dispatch
    return dispatch(job, compare_baseline=False)


def _safe_media_uri(uri):
    if not isinstance(uri, str):
        return ""
    trimmed = uri.strip()
    if not trimmed or len(trimmed) > MAX_MEDIA_URI_CHARS:
        return ""
    if _SAFE_MEDIA_DATA_URI_RE.match(trimmed):
        return trimmed
    if _SAFE_SAME_ORIGIN_API_RE.match(trimmed) and ".." not in trimmed and not trimmed.startswith("//"):
        return trimmed
    return ""


def _infer_media_mime_and_kind(kind, mime_type, uri, filename):
    mime = str(mime_type or "").strip().lower()
    if not mime and uri.lower().startswith("data:"):
        semi = uri.find(";")
        if semi > 5:
            mime = uri[5:semi].strip().lower()
    k = str(kind or "").strip().lower()
    fn = str(filename or "").strip().lower()
    if (
        k in ("model_3d", "3d", "mesh")
        or mime.startswith("model/")
        or mime == "application/x-ply"
        or fn.endswith((".glb", ".obj", ".stl", ".ply"))
    ):
        out_kind = "model_3d"
        if not mime:
            mime = (
                "model/obj" if fn.endswith(".obj")
                else "model/stl" if fn.endswith(".stl")
                else "application/x-ply" if fn.endswith(".ply")
                else "model/gltf-binary"
            )
        return out_kind, mime
    if k in ("image", "picture") or mime.startswith("image/") or fn.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif")):
        out_kind = "video" if (k == "video" and mime == "image/gif") else ("image" if not k or k == "picture" else k)
        if out_kind not in ("image", "audio", "video"):
            out_kind = "image"
    elif k in ("audio", "music", "voice") or mime.startswith("audio/") or fn.endswith((".wav", ".mp3", ".ogg", ".flac", ".m4a")):
        out_kind = "audio"
    elif k == "video" or mime.startswith("video/") or fn.endswith((".mp4", ".webm", ".mov")):
        out_kind = "video"
    else:
        out_kind = "image"
    if not mime:
        mime = "image/png" if out_kind == "image" else ("audio/wav" if out_kind == "audio" else "video/mp4")
    return out_kind, mime


def _approx_uri_bytes(uri):
    if not isinstance(uri, str):
        return 0
    if ";base64," in uri:
        b64 = uri.split(";base64,", 1)[1].strip()
        return (len(b64) * 3) // 4
    return len(uri.encode("utf-8", errors="ignore"))


def _default_filename(kind, mime, fallback="helix-media"):
    if kind == "model_3d":
        ext = (
            ".obj" if mime == "model/obj"
            else ".stl" if mime == "model/stl"
            else ".ply" if mime == "application/x-ply"
            else ".glb"
        )
    else:
        ext = ".gif" if mime == "image/gif" else (
            ".png" if kind == "image" else (".wav" if kind == "audio" else ".mp4")
        )
    stem = str(fallback or "helix-media").strip()
    return stem if "." in stem else stem + ext


def _compact_3d_stats(stats):
    if not isinstance(stats, dict):
        return None
    keep = {}
    for k in (
        "source_format", "vertex_count", "face_count", "point_count",
        "is_watertight", "is_manifold_edges", "euler_characteristic",
        "surface_area", "abs_volume", "has_gaussian_splats",
    ):
        if k in stats and stats[k] is not None:
            keep[k] = stats[k]
    return keep or None


def _sanitize_alt_downloads(raw_downloads):
    if not isinstance(raw_downloads, list):
        return []
    out = []
    seen_u = set()
    for dl in raw_downloads[:4]:
        if not isinstance(dl, dict):
            continue
        safe_u = _safe_media_uri(dl.get("data_uri") or dl.get("url") or "")
        if not safe_u or safe_u in seen_u:
            continue
        seen_u.add(safe_u)
        _, mime = _infer_media_mime_and_kind(dl.get("kind", "model_3d"), dl.get("mime_type", ""), safe_u, dl.get("filename", ""))
        out.append({
            "label": str(dl.get("label") or "Download").strip()[:32],
            "filename": str(dl.get("filename") or _default_filename("model_3d", mime)).strip()[:120],
            "mime_type": mime[:64],
            "data_uri": safe_u,
        })
    return out


def extract_and_strip_media(result):
    """Extract inline media items into a side-channel list and strip bulky base64 from `result`.

    Returns `(clean_result, media_items)` where each item in `media_items` has the canonical
    `ui.html` schema `{kind, label, filename, mime_type, data_uri}` (plus optional `downloads`
    and `stats` for interactive 3D models) and `clean_result` keeps only compact metadata so
    `bounded_json` and `_preview` never truncate media URIs.
    """
    if not isinstance(result, dict):
        return result, []
    has_media_fields = (
        "media" in result
        or "artifacts" in result
        or "data_uri" in result
        or any(k in result for k, *_ in _BASE64_MEDIA_FIELDS)
    )
    if not has_media_fields:
        return result, []

    clean = copy.deepcopy(result)
    items = []
    seen = set()

    def _add(uri_raw, *, kind="", label="", filename="", mime_type="", downloads=None, stats=None):
        if len(items) >= MAX_MEDIA_ITEMS:
            return None
        safe_uri = _safe_media_uri(uri_raw)
        if not safe_uri:
            return None
        out_kind, out_mime = _infer_media_mime_and_kind(kind, mime_type, safe_uri, filename)
        out_fn = str(filename or "").strip()[:120] or _default_filename(out_kind, out_mime)
        out_label = str(label or out_kind.title() or "Generated media").strip()[:120]
        entry = {
            "kind": out_kind,
            "label": out_label,
            "filename": out_fn,
            "mime_type": out_mime[:64],
            "data_uri": safe_uri,
        }
        safe_dls = _sanitize_alt_downloads(downloads)
        if safe_dls:
            entry["downloads"] = safe_dls
        clean_stats = _compact_3d_stats(stats)
        if clean_stats:
            entry["stats"] = clean_stats
        if safe_uri not in seen:
            seen.add(safe_uri)
            items.append(entry)
        return {
            "rendered_inline": True,
            "kind": out_kind,
            "label": out_label,
            "filename": out_fn,
            "mime_type": out_mime[:64],
            "bytes": _approx_uri_bytes(safe_uri),
        }

    # 1. Explicit `media` list
    if isinstance(clean.get("media"), list):
        compact_media = []
        for entry in clean["media"]:
            if isinstance(entry, dict):
                uri_val = entry.get("data_uri") or entry.get("url") or ""
                summary = _add(
                    uri_val,
                    kind=entry.get("kind", ""),
                    label=entry.get("label") or entry.get("filename") or "Generated media",
                    filename=entry.get("filename", ""),
                    mime_type=entry.get("mime_type", ""),
                    downloads=entry.get("downloads"),
                    stats=entry.get("stats"),
                )
                if summary is not None:
                    compact_media.append(summary)
                else:
                    compact_media.append({k: v for k, v in entry.items() if k not in ("data_uri", "url", "downloads")})
        clean["media"] = compact_media

    # 2. `artifacts` dict (e.g. UnifiedOmniBrainModel.generate_media)
    if isinstance(clean.get("artifacts"), dict):
        for art_key, art_val in list(clean["artifacts"].items()):
            if not isinstance(art_val, dict):
                continue
            alt_dls = []
            obj_uri = art_val.pop("obj_data_uri", None)
            if isinstance(obj_uri, str) and obj_uri.strip():
                alt_dls.append({"label": "OBJ", "filename": "helix-model.obj", "mime_type": "model/obj", "data_uri": obj_uri})
            ply_uri = art_val.pop("ply_data_uri", None)
            if isinstance(ply_uri, str) and ply_uri.strip():
                alt_dls.append({"label": "PLY", "filename": "helix-splats.ply", "mime_type": "application/x-ply", "data_uri": ply_uri})
            uri_val = art_val.get("data_uri") or art_val.get("url") or ""
            if isinstance(uri_val, str) and uri_val.strip():
                summary = _add(
                    uri_val,
                    kind=art_val.get("kind") or art_key,
                    label=art_val.get("label") or str(art_key).replace("_", " ").title(),
                    filename=art_val.get("filename") or f"helix-{art_key}",
                    mime_type=art_val.get("mime_type", ""),
                    downloads=alt_dls or art_val.get("downloads"),
                    stats=art_val.get("stats"),
                )
                art_val.pop("data_uri", None)
                art_val.pop("url", None)
                art_val.pop("downloads", None)
                if summary is not None:
                    art_val["rendered_inline"] = True
                    art_val["bytes"] = summary["bytes"]

    # 3. Top-level `data_uri`
    if isinstance(clean.get("data_uri"), str) and clean["data_uri"].strip():
        summary = _add(
            clean["data_uri"],
            kind=clean.get("kind", ""),
            label=clean.get("label") or clean.get("filename") or "Generated media",
            filename=clean.get("filename", ""),
            mime_type=clean.get("mime_type", ""),
        )
        if summary is not None:
            clean.pop("data_uri", None)
            clean["rendered_inline"] = True
            clean["media_bytes"] = summary["bytes"]

    # 4. Top-level `*_base64` fields
    for field_name, default_mime, default_kind, default_label, default_fn in _BASE64_MEDIA_FIELDS:
        raw_b64 = clean.get(field_name)
        if isinstance(raw_b64, str) and raw_b64.strip():
            trimmed = raw_b64.strip()
            candidate = trimmed if trimmed.startswith("data:") else f"data:{default_mime};base64,{trimmed}"
            summary = _add(
                candidate,
                kind=default_kind,
                label=clean.get("label") or default_label,
                filename=clean.get("filename") or default_fn,
                mime_type=default_mime,
            )
            if summary is not None:
                clean[field_name] = f"<rendered_inline:{summary['mime_type']}:{summary['bytes']}B>"
                clean["rendered_inline"] = True

    if items:
        clean["rendered_inline"] = True
        clean["media_count"] = len(items)
    return clean, items


def run_tool_call(call, *, role, state_dir, memory=None, memory_factory=None, workflow=None,
                  prompt="", user=None, chat_id=None, omni_factory=None):
    """Run one model tool call for a chat turn. Never raises.

    Returns {"id", "name", "arguments", "ok", "content", "preview",
    "elapsed_ms"} (plus "media": [...] when inline media was produced):
    `content` is the bounded JSON the model reads back, `preview` the
    readable text shown to the person, and `media` the untruncated
    side-channel list rendered inline by the UI.
    """
    started = time.perf_counter()
    function = call.get("function") if isinstance(call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    call_id = call.get("id") if isinstance(call, dict) and isinstance(call.get("id"), str) else ""
    arguments = {}
    refused = False
    try:
        if not isinstance(call, dict) or call.get("type", "function") != "function" or not isinstance(name, str):
            raise ValueError("only function tool calls are supported")
        arguments = parse_arguments(function.get("arguments"))
        refusal = admit(name, arguments, role)
        if refusal is not None:
            refused = True
            result = {"error": refusal}
        elif name.startswith("solve_"):
            result = _run_math(name, arguments, role=role, workflow=workflow, prompt=prompt)
        else:
            from .harness_tools import execute_harness_tool
            if memory is None and memory_factory is not None:
                try:
                    memory = memory_factory()
                except Exception:  # noqa: BLE001 - memory tools then answer "memory unavailable"
                    memory = None
            extra_kw = {"omni_factory": omni_factory} if omni_factory is not None else {}
            if user is not None:
                extra_kw["user"] = user
            result = execute_harness_tool(name, arguments, state_dir=state_dir, memory=memory,
                                          workflow=workflow, **extra_kw)
    except Exception as exc:  # noqa: BLE001 - a tool can never break the chat turn
        result = {"error": (str(exc) or type(exc).__name__)[:300]}
    if not isinstance(result, dict):
        result = {"result": result}
    ok = "error" not in result
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    name_text = name if isinstance(name, str) else "tool"
    verified = False
    if ok and name_text.startswith("solve_"):
        receipt = result.get("receipt") if isinstance(result.get("receipt"), dict) else result
        verification = receipt.get("verification") if isinstance(receipt, dict) else None
        verified = (isinstance(receipt, dict) and receipt.get("status") == "verified"
                    and isinstance(verification, dict) and verification.get("passed") is True
                    and verification.get("independent") is True)
    clean_result, media_items = extract_and_strip_media(result) if ok else (result, [])
    window_event = None
    window_events = None
    if ok and isinstance(result, dict):
        we = result.get("window_event") or result.get("ui_event")
        if isinstance(we, dict) and str(we.get("schema") or "").startswith("helix."):
            window_event = we
        wes = result.get("window_events")
        if isinstance(wes, list):
            valid_wes = [
                item for item in wes
                if isinstance(item, dict) and str(item.get("schema") or "").startswith("helix.")
            ]
            if valid_wes:
                window_events = valid_wes
                if window_event is None:
                    window_event = valid_wes[0]
    _record(state_dir, prompt, name_text, refused=refused, ok=ok, verified=verified,
            elapsed_ms=elapsed_ms, role=role, user=user, chat_id=chat_id)
    result_limit = 36_000 if name_text == "harness_library_recall" else MAX_RESULT_CHARS
    outcome = {"id": call_id, "name": name_text, "arguments": arguments, "ok": ok,
               "content": bounded_json(clean_result, limit=result_limit), "preview": _preview(clean_result),
               "elapsed_ms": elapsed_ms}
    if media_items:
        outcome["media"] = media_items
    if window_event is not None:
        outcome["window_event"] = window_event
    if window_events is not None:
        outcome["window_events"] = window_events
    return outcome


def _record(state_dir, prompt, name, *, refused, ok, elapsed_ms, role, user, chat_id, verified=False):
    """Best-effort bookkeeping: the learned tool preference and the audit trail."""
    if state_dir is None:
        return
    try:
        from .tool_policy import observe
        outcome = "refused" if refused else ("verified" if verified else ("useful" if ok else "error"))
        observe(state_dir, prompt, name, outcome)
    except Exception:  # noqa: BLE001
        pass
    try:
        from .audit import append_audit
        append_audit(state_dir, "chat_tool_call", {
            "user": user, "role": role, "chat_id": chat_id, "tool": name,
            "ok": ok, "verified": verified, "refused": refused, "elapsed_ms": elapsed_ms})
    except Exception:  # noqa: BLE001
        pass


def catalog(role, state_dir):
    """What the Tools panel shows: every tool, and whether this role's chat may use it."""
    from .harness_tools import harness_tools_schema
    rows = []
    for schema in harness_tools_schema():
        function = schema["function"]
        short = function["name"][len("harness_"):]
        if role == "operator" or short in MEMBER_KINDS:
            access = "yes"
        elif short in MEMBER_SUBS:
            access = "only " + ", ".join(MEMBER_SUBS[short])
        else:
            access = "operator only"
        rows.append({"tool": short.replace("_", " "), "what_it_does": function.get("description", ""),
                     "available_to_you": access})
    extensions = []
    if state_dir is not None:
        try:
            from .extensions import tools as declared_tools
            for declared in declared_tools(state_dir):
                extensions.append({"tool": declared["name"], "what_it_does": declared.get("description", ""),
                                   "available_to_you": "yes" if role == "operator" else "operator only"})
        except Exception:  # noqa: BLE001 - declared tools are optional
            pass
    return rows, extensions


def system_prompt(role, tools_attached, *, base_url=None, state_dir=None, repo_root=None,
                  include_live_context=True):
    """The chat system message. Constant per role and day, so the model
    server's cached prefix survives from one turn to the next."""
    from .prompts import CHAT_IDENTITY, CHAT_NO_TOOLS, CHAT_ROLE_LINES, CHAT_TOOL_RULES
    parts = [CHAT_IDENTITY, CHAT_ROLE_LINES.get(role, CHAT_ROLE_LINES["member"])]
    parts.append(CHAT_TOOL_RULES if tools_attached else CHAT_NO_TOOLS)
    parts.append("Today is " + time.strftime("%A %d %B %Y") + " on the HELIX server.")
    base = " ".join(parts)
    if include_live_context:
        try:
            from .self_awareness import build_live_self_awareness_context
            manifest = build_live_self_awareness_context(
                base_url=base_url,
                state_dir=state_dir,
                repo_root=repo_root,
            )
            if isinstance(manifest, str) and manifest.strip():
                return base + "\n\n" + manifest
        except Exception:  # noqa: BLE001 - self-awareness enrichment must never break chat
            pass
    return base


def with_system_prompt(messages, prompt):
    """`messages` led by one system message: the server prompt, followed by
    any system text the client sent (never two system messages)."""
    if messages and messages[0].get("role") == "system" and isinstance(messages[0].get("content"), str):
        return [{"role": "system", "content": prompt + "\n\n" + messages[0]["content"]}, *messages[1:]]
    return [{"role": "system", "content": prompt}, *messages]
