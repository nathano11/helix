"""Small loopback-only llama.cpp client; no prompt logging, no global adapters.

Per-request native LoRA scales are bounded to [-1.0, 1.0] and INCLUDE 0.0 (the
baseline that disables the adapter for one request), so a paired evaluation can
alternate baseline and candidate without touching server state. Global adapter
changes stay disabled: request() refuses any payload on POST /lora-adapters, and
no method here loads, unloads or rescales the server's adapter registry.
"""

import json
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


MAX_PROMPT_CHARS = 600_000
MAX_OUTPUT_TOKENS = 32768
CONTEXT_HEADROOM = 32
MIN_ADAPTER_SCALE = -1.0
MAX_ADAPTER_SCALE = 1.0


def _checked_adapter(adapter):
    """Validate one per-request native adapter selection.

    The scale may be any finite number in [-1.0, 1.0]; 0.0 is the baseline.
    Global adapter settings (POST /lora-adapters) are never modified here.
    """
    if (not isinstance(adapter, dict) or set(adapter) != {"id", "scale"}
            or type(adapter["id"]) is not int or adapter["id"] < 0
            or type(adapter["scale"]) not in (int, float)
            or not MIN_ADAPTER_SCALE <= adapter["scale"] <= MAX_ADAPTER_SCALE):
        raise ValueError("Adapter needs a preloaded integer ID and a per-request scale in [-1.0, 1.0]")
    return adapter


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Model endpoint redirects are disabled")


class LocalClient:
    def __init__(self, base_url="http://127.0.0.1:8091", model="qwen4-35b-a3b", timeout=120):
        url = urlsplit(base_url)
        if url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("Use a local HTTP model endpoint")
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("Endpoint credentials/query/fragment are not supported")
        if url.path.rstrip("/") not in {"", "/v1"}:
            raise ValueError("Endpoint must end at / or /v1")
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def open_chat_completion(self, payload):
        """Open the local chat endpoint; the caller owns and closes the response."""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        req = Request(self.base_url + "/v1/chat/completions", body,
                      {"Content-Type": "application/json"})
        timeout = self.timeout
        if type(payload.get("max_tokens")) is int:
            timeout = max(timeout, min(900, 45 + payload["max_tokens"] / 60))
        return self.opener.open(req, timeout=timeout)

    def request(self, path, payload=None):
        if path not in {"/health", "/v1/models", "/v1/chat/completions", "/lora-adapters", "/props", "/apply-template", "/tokenize"}:
            raise ValueError("Unsupported model endpoint")
        if path == "/lora-adapters" and payload is not None:
            raise ValueError("Global adapter changes are disabled")
        if path == "/v1/chat/completions" and payload is not None:
            upstream = self.open_chat_completion(payload)
        else:
            body = None if payload is None else json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
            req = Request(self.base_url + path, body, {"Content-Type": "application/json"})
            upstream = self.opener.open(req, timeout=self.timeout)
        with upstream as response:
            size_cap = 16_000_000 if path in {"/apply-template", "/tokenize"} else 4_000_000
            raw = response.read(size_cap + 1)
        if len(raw) > size_cap:
            raise ValueError("Model response exceeded size limit")
        result = json.loads(raw)
        if not isinstance(result, dict) and path != "/lora-adapters":
            raise ValueError("Expected object model response")
        return result

    def context_budget(self, payload):
        try:
            settings = self.request("/props").get("default_generation_settings", {})
            limit = settings.get("n_ctx")
            if type(limit) is not int or not 128 <= limit <= 2**21:
                raise ValueError("The local model did not advertise its usable context")
            template = self.request("/apply-template", {
                key: payload[key] for key in ("messages", "tools", "tool_choice") if key in payload
            }).get("prompt")
            if not isinstance(template, str):
                raise ValueError("The local model did not return a rendered prompt")
            tokens = self.request("/tokenize", {"content": template, "add_special": True, "parse_special": True}).get("tokens")
            if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
                raise ValueError("The local tokenizer did not return token IDs")
        except HTTPError as ex:
            if ex.code not in (404, 405, 501):
                raise
            return {"mode": "fallback", "max_output_tokens": 4096}
        room = limit - len(tokens) - CONTEXT_HEADROOM
        if room < 64:
            raise ValueError(f"Prompt uses about {len(tokens):,} of the model's {limit:,} context tokens "
                             f"after the chat template and tools. Shorten it to leave room for a reply.")
        return {"mode": "measured", "slot_tokens": limit, "prompt_tokens": len(tokens),
                "max_output_tokens": min(room, MAX_OUTPUT_TOKENS), "headroom_tokens": CONTEXT_HEADROOM}

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512, adapter=None, cache_prompt=False, extra=None, temperature=0):
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stream": False, "cache_prompt": cache_prompt is True}
        if isinstance(extra, dict):
            payload.update(extra)
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if adapter is not None:
            payload["lora"] = [_checked_adapter(adapter)]
        budget = None
        if max_tokens is None:
            budget = self.context_budget(payload)
            payload["max_tokens"] = budget["max_output_tokens"]
        response = self.request("/v1/chat/completions", payload)
        if budget is not None:
            response["context_budget"] = budget
        return response

    def chat_stream(self, messages, *, tools=None, tool_choice=None, max_tokens=512,
                    adapter=None, cache_prompt=False, temperature=0):
        """Stream a chat completion from the upstream OpenAI-compatible
        server and yield one dict per content delta:
        {"delta": str, "finish_reason": str|None, "usage": dict|None}.
        This is real token-level streaming: the upstream must answer the
        request with SSE (llama.cpp and vLLM both do). If the upstream
        ignores stream mode and answers with one plain JSON object, the
        whole reply is yielded as a single delta and the generator flags
        {"stream_used": False} on the final event so callers stay honest.
        """
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                   "cache_prompt": cache_prompt is True}
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if adapter is not None:
            payload["lora"] = [_checked_adapter(adapter)]
        budget = None
        if max_tokens is None:
            budget = self.context_budget(payload)
            payload["max_tokens"] = budget["max_output_tokens"]
        usage = None
        with self.open_chat_completion(payload) as response:
            first = response.readline(16_000_000 + 1)
            if len(first) > 16_000_000:
                raise ValueError("Model stream line exceeded size limit")
            if not first.startswith(b"data:") and response.headers.get_content_type() != "text/event-stream":
                # The upstream ignored stream mode: one plain JSON body.
                try:
                    raw = first + response.read(16_000_001 - len(first))
                    if len(raw) > 16_000_000:
                        raise ValueError("Oversized model response")
                    whole = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    raise ValueError("Model stream returned an unparseable response")
                if not isinstance(whole, dict):
                    raise ValueError("Expected object model response")
                content = self._chat_content(whole)
                yield {"delta": content, "finish_reason": self._chat_finish(whole),
                       "usage": self._chat_usage(whole), "stream_used": False}
                if budget is not None:
                    yield {"delta": "", "finish_reason": None, "usage": None,
                           "stream_used": False, "context_budget": budget}
                return
            for line in _iter_sse_lines(response, first):
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except (ValueError, UnicodeDecodeError):
                    continue  # ignore malformed frames, keep streaming
                if not isinstance(chunk, dict):
                    continue
                choices = chunk.get("choices")
                delta = ""
                finish = None
                if (isinstance(choices, list) and choices
                        and isinstance(choices[0], dict)):
                    item = choices[0].get("delta") or {}
                    delta = item.get("content") or "" if isinstance(item, dict) else ""
                    finish = choices[0].get("finish_reason")
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if delta or finish or isinstance(chunk.get("usage"), dict):
                    yield {"delta": delta, "finish_reason": finish,
                           "usage": usage, "stream_used": True}
        if budget is not None:
            yield {"delta": "", "finish_reason": None, "usage": usage,
                   "stream_used": True, "context_budget": budget}

    @staticmethod
    def _chat_content(chunk):
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            return message.get("content") or "" if isinstance(message, dict) else ""
        return ""

    @staticmethod
    def _chat_finish(chunk):
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            return choices[0].get("finish_reason")
        return None

    @staticmethod
    def _chat_usage(chunk):
        usage = chunk.get("usage")
        return usage if isinstance(usage, dict) else None


def _iter_sse_lines(response, first_line):
    """Yield SSE payload lines from an open upstream response; the caller
    passed the first line already read. Non-data lines (heartbeats) are
    skipped, oversized lines raise."""
    if first_line.startswith(b"data:"):
        yield first_line
    while True:
        line = response.readline(16_000_000 + 1)
        if not line:
            return
        if len(line) > 16_000_000:
            raise ValueError("Model stream line exceeded size limit")
        if line.startswith(b"data:"):
            yield line
