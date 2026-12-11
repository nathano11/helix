"""One inference-backend contract for HELIX (stdlib only).

Every engine that answers chat requests (llama.cpp ``llama-server``, the PyTorch
``serve_compressed_5090.py``, the HELIX Anthropic router, and the future native
TAURUS/SIGIL engine) is wrapped as an :class:`InferenceBackend`. Callers build ONE
canonical :class:`ChatRequest`, get ONE canonical :class:`ChatResponse`, and record ONE
:class:`Receipt`. Engines become swappable, and ``scripts/backend_parity.py`` can prove
a candidate matches a reference through the very same contract.

Canonical shape = Anthropic Messages (content blocks: text / thinking / tool_use /
tool_result). Why: it is the richest lossless superset of what we carry (thinking and
tool blocks are first-class, system is separate), ``qwen_learning.anthropic_bridge``
already translates it to/from OpenAI chat completions, and the router, Claude Code and
local_agent already speak it. Wire translation is NOT duplicated here: adapters call
``anthropic_to_openai_request`` / ``openai_to_anthropic_response``.

Repo conventions kept: ``max_tokens=0`` means unbounded (field omitted from the wire
request); ``<think>...</think>`` in content is split into ``thinking``; failures are
recorded as ``{"url", "error"}`` attempts; local backends never use env HTTP proxies.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

from .anthropic_bridge import anthropic_to_openai_request, openai_to_anthropic_response

DEFAULT_MODEL = "qwen4-35b-a3b"
ROUTER_MODEL = "helix-local"
DEFAULT_TIMEOUT = 900.0
ENV_API_KEY = "HELIX_INFERENCE_API_KEY"

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
# Local backends must never go through an HTTP(S)_PROXY from the environment.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# --------------------------------------------------------------------------- errors


class BackendError(RuntimeError):
    """A single backend attempt failed (transport, HTTP status, or malformed body)."""


class AllBackendsFailed(BackendError):
    """Every backend in a pool failed. ``attempts`` lists ``{url, error}`` dicts."""

    def __init__(self, message: str, attempts: list[dict[str, str]]) -> None:
        super().__init__(message)
        self.attempts = attempts


# --------------------------------------------------------------------------- helpers


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_csv_urls(value: str | None) -> list[str]:
    return [p.strip().rstrip("/") for p in (value or "").split(",") if p.strip()]


def split_think(content: str) -> tuple[str, str]:
    """Return ``(answer, thinking)`` after removing ``<think>`` blocks from content."""
    thoughts = [m.strip() for m in _THINK_RE.findall(content)]
    answer = _THINK_RE.sub("", content)
    # Qwen templates often pre-open <think> in the prompt, so only "</think>" appears.
    if "</think>" in answer.lower():
        idx = answer.lower().index("</think>")
        thoughts.append(answer[:idx].strip())
        answer = answer[idx + len("</think>"):]
    elif "<think>" in answer.lower():
        # Unclosed block (truncated generation): everything after it is thinking.
        idx = answer.lower().index("<think>")
        thoughts.append(answer[idx + len("<think>"):].strip())
        answer = answer[:idx]
    return answer.strip(), "\n\n".join(t for t in thoughts if t)


def describe_exception(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    msg = str(exc) or type(exc).__name__
    if reason is not None:
        msg = f"{type(exc).__name__}: {reason}"
    return msg


def is_loopback(url: str) -> bool:
    host = url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]
    return host in ("127.0.0.1", "localhost", "[::1]")


def _open(req: urllib.request.Request, timeout: float):
    try:
        return _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace").strip()[:200]
        except Exception:  # pragma: no cover - best effort only
            pass
        raise BackendError(f"HTTP {exc.code}" + (f": {detail}" if detail else "")) from None


def post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json", **headers})
    with _open(req, timeout) as resp:
        raw = resp.read()
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        raise BackendError(f"malformed JSON response: {exc}") from None
    if not isinstance(obj, dict):
        raise BackendError("malformed response: JSON body is not an object")
    return obj


def get_json(url: str, headers: dict[str, str], timeout: float) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET", headers=headers)
    with _open(req, timeout) as resp:
        raw = resp.read()
        status = int(getattr(resp, "status", 200))
    try:
        return status, json.loads(raw) if raw.strip() else {}
    except ValueError:
        return status, {"_raw": raw.decode("utf-8", "replace")[:200]}


# --------------------------------------------------------------------------- canonical shapes


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(b.get("text") or "") if isinstance(b, dict) and b.get("type") == "text" else (b if isinstance(b, str) else "")
            for b in content
        )
    return ""


@dataclass
class ChatRequest:
    """Canonical chat request (Anthropic Messages shaped, plus decoding controls).

    ``max_tokens=0`` = unbounded (omitted on the wire). ``logprobs`` = number of top
    alternatives per generated token to return (0 = off). ``extra`` is merged into
    OpenAI-compatible bodies verbatim (e.g. ``{"id_slot": 0, "cache_prompt": False}``).
    """

    messages: list[dict[str, Any]]
    system: str | list[Any] | None = None
    model: str = ""  # label echoed in ChatResponse.message["model"]; "" -> backend model
    max_tokens: int = 0
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    stop: list[str] | None = None
    tools: list[dict[str, Any]] | None = None  # Anthropic tool defs (input_schema)
    tool_choice: dict[str, Any] | None = None
    thinking: bool | None = None  # None = backend default
    logprobs: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.messages, list) or not self.messages:
            raise ValueError("messages must be a non-empty list")
        if not isinstance(self.max_tokens, int) or self.max_tokens < 0:
            raise ValueError("max_tokens must be an int >= 0 (0 = unbounded)")
        if self.logprobs < 0:
            raise ValueError("logprobs must be >= 0")

    @classmethod
    def from_prompt(cls, prompt: str, *, system: str | None = None, **kw: Any) -> "ChatRequest":
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        return cls(messages=[{"role": "user", "content": prompt}], system=system or None, **kw)

    @classmethod
    def from_anthropic(cls, obj: dict[str, Any]) -> "ChatRequest":
        if not isinstance(obj, dict):
            raise ValueError("Request body must be a JSON object")
        mt = obj.get("max_tokens")
        thinking = obj.get("thinking")
        stop = obj.get("stop_sequences")
        return cls(
            messages=obj.get("messages") if isinstance(obj.get("messages"), list) else [],
            system=obj.get("system"),
            model=str(obj.get("model") or ""),
            max_tokens=mt if isinstance(mt, int) and mt > 0 else 0,
            temperature=float(obj["temperature"]) if isinstance(obj.get("temperature"), (int, float)) else None,
            top_p=float(obj["top_p"]) if isinstance(obj.get("top_p"), (int, float)) else None,
            stop=[str(s) for s in stop] if isinstance(stop, list) and stop else None,
            tools=obj.get("tools") if isinstance(obj.get("tools"), list) else None,
            tool_choice=obj.get("tool_choice") if isinstance(obj.get("tool_choice"), dict) else None,
            thinking=(str(thinking.get("type") or "").lower() != "disabled") if isinstance(thinking, dict) else None,
        )

    def to_anthropic(self, *, model: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {"model": self.model or model, "messages": self.messages, "stream": False}
        if self.system:
            out["system"] = self.system
        if self.max_tokens > 0:
            out["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            out["temperature"] = self.temperature
        if self.top_p is not None:
            out["top_p"] = self.top_p
        if self.stop:
            out["stop_sequences"] = list(self.stop)
        if self.tools:
            out["tools"] = self.tools
            if self.tool_choice:
                out["tool_choice"] = self.tool_choice
        if self.thinking is not None:
            out["thinking"] = {"type": "enabled" if self.thinking else "disabled"}
        return out

    def to_openai(self, local_model: str) -> dict[str, Any]:
        """OpenAI chat-completions body, via the bridge (never duplicated here)."""
        oa = anthropic_to_openai_request(self.to_anthropic(model=local_model), local_model=local_model)
        if self.seed is not None:
            oa["seed"] = int(self.seed)
        if self.logprobs > 0:
            oa["logprobs"] = True
            oa["top_logprobs"] = int(self.logprobs)
        oa.update(self.extra)
        return oa

    def prompt_text(self) -> str:
        """Concatenated message text (system excluded). Equals the prompt for one user turn."""
        return "\n\n".join(t for t in (_content_text(m.get("content")) for m in self.messages if isinstance(m, dict)) if t)

    def request_sha256(self) -> str:
        blob = json.dumps(
            {"a": self.to_anthropic(), "seed": self.seed, "logprobs": self.logprobs, "extra": self.extra},
            sort_keys=True, ensure_ascii=False, default=str,
        )
        return sha256_text(blob)


@dataclass
class ChatResponse:
    """Canonical response. ``message`` is the lossless Anthropic-shaped message."""

    text: str
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # [{id, name, input}]
    stop_reason: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    message: dict[str, Any] = field(default_factory=dict)
    logprobs: list[dict[str, Any]] | None = None  # [{token, logprob, top:[{token, logprob}]}]
    timings: dict[str, float] = field(default_factory=dict)  # prefill_tps, decode_tps, *_tokens, *_ms
    model: str = ""


def normalize_timings(oa_resp: dict[str, Any]) -> dict[str, float]:
    """llama-server ``timings`` -> ``{prefill_tps, decode_tps, prefill_tokens, decode_tokens, ...}``."""
    t = oa_resp.get("timings")
    if not isinstance(t, dict):
        return {}
    mapping = {
        "prompt_per_second": "prefill_tps",
        "predicted_per_second": "decode_tps",
        "prompt_n": "prefill_tokens",
        "predicted_n": "decode_tokens",
        "prompt_ms": "prefill_ms",
        "predicted_ms": "decode_ms",
    }
    out: dict[str, float] = {}
    for src, dst in mapping.items():
        v = t.get(src)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[dst] = float(v)
    return out


def extract_openai_logprobs(oa_resp: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Normalise ``choices[0].logprobs`` (OpenAI chat or legacy completions form)."""
    choices = oa_resp.get("choices") if isinstance(oa_resp, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return None
    out: list[dict[str, Any]] = []
    content = lp.get("content")
    if isinstance(content, list):
        for e in content:
            if not isinstance(e, dict) or not isinstance(e.get("logprob"), (int, float)):
                continue
            top = [
                {"token": str(a.get("token", "")), "logprob": float(a["logprob"])}
                for a in (e.get("top_logprobs") or [])
                if isinstance(a, dict) and isinstance(a.get("logprob"), (int, float))
            ]
            out.append({"token": str(e.get("token", "")), "logprob": float(e["logprob"]), "top": top})
    elif isinstance(lp.get("tokens"), list) and isinstance(lp.get("token_logprobs"), list):
        tops = lp.get("top_logprobs") if isinstance(lp.get("top_logprobs"), list) else []
        for i, (tok, val) in enumerate(zip(lp["tokens"], lp["token_logprobs"])):
            if not isinstance(val, (int, float)):
                continue
            alt = tops[i] if i < len(tops) and isinstance(tops[i], dict) else {}
            out.append({
                "token": str(tok), "logprob": float(val),
                "top": [{"token": str(k), "logprob": float(v)} for k, v in alt.items() if isinstance(v, (int, float))],
            })
    return out or None


def response_from_anthropic_message(
    msg: dict[str, Any],
    *,
    logprobs: list[dict[str, Any]] | None = None,
    timings: dict[str, float] | None = None,
) -> ChatResponse:
    blocks = msg.get("content")
    if not isinstance(blocks, list):
        raise BackendError("malformed response: missing content list")
    texts = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
    thoughts = [str(b.get("thinking") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "thinking"]
    answer, inline = split_think("".join(texts))
    thoughts.append(inline)
    tool_calls = [
        {"id": str(b.get("id") or ""), "name": str(b.get("name") or ""), "input": b.get("input") if isinstance(b.get("input"), dict) else {}}
        for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"
    ]
    usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
    return ChatResponse(
        text=answer,
        thinking="\n\n".join(t.strip() for t in thoughts if t.strip()),
        tool_calls=tool_calls,
        stop_reason=str(msg.get("stop_reason") or ""),
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        message=msg,
        logprobs=logprobs,
        timings=timings or {},
        model=str(msg.get("model") or ""),
    )


@dataclass
class StreamEvent:
    """``kind`` is ``text`` / ``thinking`` (delta in ``text``) or ``done`` (``response`` set)."""

    kind: str
    text: str = ""
    response: ChatResponse | None = None


@dataclass
class HealthReport:
    ok: bool
    backend: str
    latency_s: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "backend": self.backend, "latency_s": round(self.latency_s, 4),
                "detail": self.detail, "error": self.error}


@dataclass
class Receipt:
    """Generalised ``local_agent`` receipt. Credentials are never stored here."""

    text: str
    backend: str
    mode: str  # "direct" | "router"
    model: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    prompt_sha256: str
    response_sha256: str
    attempts: list[dict[str, str]]
    stop_reason: str
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prefill_tps: float | None = None
    decode_tps: float | None = None
    request_sha256: str = ""

    def to_dict(self, *, include_thinking: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": self.text, "backend": self.backend, "mode": self.mode,
            "latency_s": self.latency_s, "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens, "prompt_sha256": self.prompt_sha256,
            "response_sha256": self.response_sha256, "attempts": self.attempts,
            "model": self.model, "stop_reason": self.stop_reason,
        }
        if self.request_sha256:
            out["request_sha256"] = self.request_sha256
        if self.tool_calls:
            out["tool_calls"] = self.tool_calls
        if self.prefill_tps is not None:
            out["prefill_tps"] = round(self.prefill_tps, 2)
        if self.decode_tps is not None:
            out["decode_tps"] = round(self.decode_tps, 2)
        if include_thinking:
            out["thinking"] = self.thinking
        return out


def make_receipt(
    request: ChatRequest,
    response: ChatResponse,
    *,
    backend: str,
    mode: str,
    model: str,
    latency_s: float,
    attempts: list[dict[str, str]],
) -> Receipt:
    return Receipt(
        text=response.text, backend=backend, mode=mode, model=model,
        latency_s=round(latency_s, 3),
        input_tokens=response.input_tokens, output_tokens=response.output_tokens,
        prompt_sha256=sha256_text(request.prompt_text()),
        response_sha256=sha256_text(response.text),
        attempts=attempts, stop_reason=response.stop_reason,
        thinking=response.thinking, tool_calls=response.tool_calls,
        prefill_tps=response.timings.get("prefill_tps"),
        decode_tps=response.timings.get("decode_tps"),
        request_sha256=request.request_sha256(),
    )


# --------------------------------------------------------------------------- contract


@runtime_checkable
class InferenceBackend(Protocol):
    """What every engine must provide. ``stream_chat`` is optional (see capabilities)."""

    url: str  # stable identity used in attempts/receipts
    model: str  # served model name
    mode: str  # "direct" (engine) or "router" (Anthropic-protocol front door)

    def chat(self, request: ChatRequest) -> ChatResponse: ...

    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]: ...

    def health(self) -> HealthReport: ...

    def capabilities(self) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- adapters


class OpenAICompatHTTPBackend:
    """``POST {url}/v1/chat/completions``. Covers llama-server and serve_compressed_5090."""

    mode = "direct"

    def __init__(
        self,
        url: str,
        *,
        model: str = DEFAULT_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        headers: dict[str, str] | None = None,
        probe_slots: bool = False,
        caps: dict[str, Any] | None = None,
    ) -> None:
        self.url = url.strip().rstrip("/")
        self.model = model
        self.timeout = timeout
        self.headers = dict(headers or {})
        self.probe_slots = probe_slots
        self._caps = {
            "protocol": "openai-chat-completions", "implemented": True,
            "stream": True, "tools": True, "thinking": True,
            "logprobs": True,  # requested via top_logprobs; llama-server supports it, others may return None
            "seed": True, "slot_pinning": True,  # id_slot passed through ChatRequest.extra
            "timings": True, "max_tokens_unbounded": True,
        }
        self._caps.update(caps or {})

    def capabilities(self) -> dict[str, Any]:
        return dict(self._caps)

    def chat(self, request: ChatRequest) -> ChatResponse:
        oa_resp = post_json(self.url + "/v1/chat/completions", request.to_openai(self.model), self.headers, self.timeout)
        if not isinstance(oa_resp.get("choices"), list) or not oa_resp["choices"]:
            raise BackendError("malformed response: missing choices")
        msg = openai_to_anthropic_response(oa_resp, requested_model=request.model or self.model)
        return response_from_anthropic_message(
            msg, logprobs=extract_openai_logprobs(oa_resp), timings=normalize_timings(oa_resp)
        )

    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]:
        body = request.to_openai(self.model)
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.url + "/v1/chat/completions", data=data, method="POST",
            headers={"Content-Type": "application/json", **self.headers},
        )
        content: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        finish = "stop"
        usage: dict[str, Any] = {}
        timings_src: dict[str, Any] = {}
        with _open(req, self.timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    raise BackendError("malformed SSE chunk") from None
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("error"), (dict, str)):
                    raise BackendError(f"stream error: {str(chunk['error'])[:200]}")
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if isinstance(chunk.get("timings"), dict):
                    timings_src = chunk["timings"]
                for ch in chunk.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                    r = delta.get("reasoning_content") or delta.get("reasoning")
                    if r:
                        reasoning.append(str(r))
                        yield StreamEvent("thinking", str(r))
                    c = delta.get("content")
                    if c:
                        content.append(str(c))
                        yield StreamEvent("text", str(c))
                    for frag in delta.get("tool_calls") or []:
                        if not isinstance(frag, dict):
                            continue
                        slot = calls.setdefault(int(frag.get("index") or 0), {"id": "", "name": "", "args": ""})
                        slot["id"] = str(frag.get("id") or slot["id"])
                        fn = frag.get("function") if isinstance(frag.get("function"), dict) else {}
                        slot["name"] += str(fn.get("name") or "")
                        slot["args"] += str(fn.get("arguments") or "")
                    if ch.get("finish_reason"):
                        finish = str(ch["finish_reason"])
        oa_resp = {
            "choices": [{
                "finish_reason": finish,
                "message": {
                    "content": "".join(content),
                    "reasoning_content": "".join(reasoning),
                    "tool_calls": [
                        {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                        for _, c in sorted(calls.items())
                    ],
                },
            }],
            "usage": usage,
            "timings": timings_src,
        }
        msg = openai_to_anthropic_response(oa_resp, requested_model=request.model or self.model)
        yield StreamEvent("done", response=response_from_anthropic_message(msg, timings=normalize_timings(oa_resp)))

    def health(self) -> HealthReport:
        t0 = time.monotonic()
        try:
            try:
                status, body = get_json(self.url + "/health", self.headers, min(self.timeout, 10.0))
            except BackendError as exc:
                if "HTTP 404" not in str(exc):
                    raise
                status, body = get_json(self.url + "/v1/models", self.headers, min(self.timeout, 10.0))
            detail: dict[str, Any] = {"status_code": status}
            if isinstance(body, dict):
                if isinstance(body.get("status"), str):
                    detail["status"] = body["status"]
            ok = 200 <= status < 300 and detail.get("status", "ok") == "ok"
            if self.probe_slots:
                try:
                    _, slots = get_json(self.url + "/slots", self.headers, min(self.timeout, 10.0))
                    if isinstance(slots, list):
                        detail["slots_total"] = len(slots)
                        detail["slots_busy"] = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
                except Exception:
                    pass
            return HealthReport(ok, self.url, time.monotonic() - t0, detail)
        except Exception as exc:
            return HealthReport(False, self.url, time.monotonic() - t0, {}, describe_exception(exc))


class AnthropicMessagesHTTPBackend:
    """``POST {url}/v1/messages`` (the HELIX router / service). Streaming is not offered."""

    mode = "router"

    def __init__(self, url: str, *, model: str = ROUTER_MODEL, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.url = url.strip().rstrip("/")
        self.model = model
        self.timeout = timeout

    def capabilities(self) -> dict[str, Any]:
        return {
            "protocol": "anthropic-messages", "implemented": True, "stream": False, "tools": True,
            "thinking": True, "logprobs": False, "seed": False, "slot_pinning": False,
            "timings": False, "max_tokens_unbounded": True,
        }

    def _headers(self) -> dict[str, str]:
        headers = {"anthropic-version": "2023-06-01"}
        key = os.environ.get(ENV_API_KEY)
        if key and is_loopback(self.url):  # never send the key off-box
            headers["x-api-key"] = key
        return headers

    def chat(self, request: ChatRequest) -> ChatResponse:
        msg = post_json(self.url + "/v1/messages", request.to_anthropic(model=self.model), self._headers(), self.timeout)
        return response_from_anthropic_message(msg)

    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]:
        raise NotImplementedError("AnthropicMessagesHTTPBackend does not stream; check capabilities()['stream']")

    def health(self) -> HealthReport:
        t0 = time.monotonic()
        try:
            status, _ = get_json(self.url + "/health", {}, min(self.timeout, 10.0))
            return HealthReport(200 <= status < 300, self.url, time.monotonic() - t0, {"status_code": status})
        except Exception as exc:
            return HealthReport(False, self.url, time.monotonic() - t0, {}, describe_exception(exc))


class TaurusNativeBackend:
    """PLACEHOLDER for the native HELIX/TAURUS/SIGIL engine. Nothing is implemented.

    To replace llama-server / serve_compressed_5090 this class must (see
    docs/INFERENCE_BACKEND_CONTRACT.md for the measured gates):

    * ``chat``: honour every ChatRequest field - messages/system, ``max_tokens`` (0 =
      unbounded), temperature 0 greedy decoding, ``seed``, ``stop``, tools/tool_choice
      (return Qwen4 ``<tool_call>`` blocks or native tool_use), ``thinking`` on/off
      through the chat template, ``extra`` (``id_slot`` / ``cache_prompt``).
    * Return a ChatResponse whose greedy output is byte-identical to the reference on
      the parity prompt set, with ``input_tokens`` / ``output_tokens`` and ``timings``
      (``prefill_tps`` / ``decode_tps``) filled so speed can be compared.
    * ``logprobs``: per-token ``{token, logprob, top:[...]}`` with ``ChatRequest.logprobs``
      alternatives, so KL / top-1 agreement vs the reference can be computed.
    * ``stream_chat``: yield ``text``/``thinking`` deltas then one ``done`` event.
    * ``health``: cheap, non-blocking (model loaded, KV slots free); never run inference.
    * ``capabilities``: report truthfully; the parity harness skips gates a backend
      cannot support only if the gate is not marked required.
    """

    mode = "direct"

    def __init__(self, url: str = "native://taurus", *, model: str = DEFAULT_MODEL, **_: Any) -> None:
        self.url = url
        self.model = model

    def chat(self, request: ChatRequest) -> ChatResponse:
        raise NotImplementedError("TaurusNativeBackend.chat: native engine not implemented yet")

    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]:
        raise NotImplementedError("TaurusNativeBackend.stream_chat: native engine not implemented yet")

    def health(self) -> HealthReport:
        raise NotImplementedError("TaurusNativeBackend.health: native engine not implemented yet")

    def capabilities(self) -> dict[str, Any]:
        return {"protocol": "native", "implemented": False, "stream": False, "tools": False,
                "thinking": False, "logprobs": False, "seed": False, "slot_pinning": False,
                "timings": False, "max_tokens_unbounded": False}


# --------------------------------------------------------------------------- pool


class BackendPool:
    """Ordered failover over backends; optional round-robin start (``rotate=True``)."""

    def __init__(self, backends: Sequence[InferenceBackend], *, rotate: bool = False) -> None:
        self.backends = list(backends)
        self.rotate = rotate
        self._lock = threading.Lock()
        self._rr = 0

    def ordered(self) -> list[InferenceBackend]:
        with self._lock:
            n = len(self.backends)
            if not self.rotate or n <= 1:
                return list(self.backends)
            idx = self._rr % n
            self._rr += 1
            return self.backends[idx:] + self.backends[:idx]

    def _require(self) -> list[InferenceBackend]:
        order = self.ordered()
        if not order:
            raise ValueError("no backends configured")
        return order

    def chat(self, request: ChatRequest) -> Receipt:
        return self.chat_full(request)[1]

    def chat_full(self, request: ChatRequest) -> tuple[ChatResponse, Receipt]:
        """Like ``chat`` but also returns the canonical response (message, logprobs, timings)."""
        attempts: list[dict[str, str]] = []
        for backend in self._require():
            t0 = time.monotonic()
            try:
                response = backend.chat(request)
            except Exception as exc:  # connection error, timeout, HTTP error, bad JSON
                attempts.append({"url": backend.url, "error": describe_exception(exc)})
                continue
            return response, make_receipt(
                request, response, backend=backend.url, mode=backend.mode, model=backend.model,
                latency_s=time.monotonic() - t0, attempts=attempts,
            )
        detail = "; ".join(f"{a['url']}: {a['error']}" for a in attempts)
        raise AllBackendsFailed(f"all {len(attempts)} backend(s) failed: {detail}", attempts)

    def stream_chat(self, request: ChatRequest) -> Iterator[StreamEvent]:
        """Fail over only before the first event; mid-stream errors propagate."""
        attempts: list[dict[str, str]] = []
        for backend in self._require():
            started = False
            try:
                for ev in backend.stream_chat(request):
                    started = True
                    yield ev
                return
            except Exception as exc:
                if started:
                    raise
                attempts.append({"url": backend.url, "error": describe_exception(exc)})
        detail = "; ".join(f"{a['url']}: {a['error']}" for a in attempts)
        raise AllBackendsFailed(f"all {len(attempts)} backend(s) failed: {detail}", attempts)

    def health(self) -> list[HealthReport]:
        out: list[HealthReport] = []
        for b in self.backends:
            try:
                out.append(b.health())
            except Exception as exc:
                out.append(HealthReport(False, b.url, 0.0, {}, describe_exception(exc)))
        return out

    def capabilities(self) -> dict[str, Any]:
        return {b.url: b.capabilities() for b in self.backends}


def make_backend(url: str, kind: str = "openai", **kw: Any) -> InferenceBackend:
    """``kind``: ``openai`` (llama-server style), ``anthropic`` (router), ``native`` (stub)."""
    if kind == "openai":
        return OpenAICompatHTTPBackend(url, **kw)
    if kind == "anthropic":
        return AnthropicMessagesHTTPBackend(url, **kw)
    if kind == "native":
        return TaurusNativeBackend(url, **kw)
    raise ValueError(f"unknown backend kind: {kind!r}")


__all__ = [
    "AllBackendsFailed", "AnthropicMessagesHTTPBackend", "BackendError", "BackendPool",
    "ChatRequest", "ChatResponse", "HealthReport", "InferenceBackend", "OpenAICompatHTTPBackend",
    "Receipt", "StreamEvent", "TaurusNativeBackend", "extract_openai_logprobs", "make_backend",
    "make_receipt", "normalize_timings", "split_think",
]
