"""Small loopback-only llama.cpp client; no prompt logging or global adapters."""

import json
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


MAX_PROMPT_CHARS = 600_000
MAX_OUTPUT_TOKENS = 32768
CONTEXT_HEADROOM = 32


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

    def request(self, path, payload=None):
        if path not in {"/health", "/v1/models", "/v1/chat/completions", "/lora-adapters", "/props", "/apply-template", "/tokenize"}:
            raise ValueError("Unsupported model endpoint")
        if path == "/lora-adapters" and payload is not None:
            raise ValueError("Global adapter changes are disabled")
        body = None if payload is None else json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
        req = Request(self.base_url + path, body, {"Content-Type": "application/json"})
        timeout = self.timeout
        if path == "/v1/chat/completions" and payload and type(payload.get("max_tokens")) is int:
            timeout = max(timeout, min(900, 45 + payload["max_tokens"] / 60))
        with self.opener.open(req, timeout=timeout) as response:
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

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512, adapter=None, cache_prompt=False):
        payload = {"model": self.model, "messages": messages, "temperature": 0,
                   "max_tokens": max_tokens, "stream": False, "cache_prompt": cache_prompt is True}
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if adapter is not None:
            if (set(adapter) != {"id", "scale"} or type(adapter["id"]) is not int
                    or adapter["id"] < 0 or type(adapter["scale"]) not in (int, float)
                    or not -0.1 <= adapter["scale"] <= 0.1):
                raise ValueError("Adapter needs a preloaded integer ID and bounded scale")
            payload["lora"] = [adapter]
        budget = None
        if max_tokens is None:
            budget = self.context_budget(payload)
            payload["max_tokens"] = budget["max_output_tokens"]
        response = self.request("/v1/chat/completions", payload)
        if budget is not None:
            response["context_budget"] = budget
        return response
