"""Small loopback-only llama.cpp client; no prompt logging, no global adapters.

Per-request native LoRA scales are bounded to [-1.0, 1.0] and INCLUDE 0.0 (the
baseline that disables the adapter for one request), so a paired evaluation can
alternate baseline and candidate without touching server state. Global adapter
changes stay disabled: request() refuses any payload on POST /lora-adapters, and
no method here loads, unloads or rescales the server's adapter registry.
"""

import http.client
import json
import socket
import threading
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


MAX_PROMPT_CHARS = 600_000
MAX_OUTPUT_TOKENS = 1 << 30  # 1,073,741,824 (1B+ unbounded generation ceiling)
CONTEXT_HEADROOM = 32
MIN_ADAPTER_SCALE = -1.0
MAX_ADAPTER_SCALE = 1.0
MAX_STREAM_TOOL_CALLS = 16
MAX_STREAM_TOOL_ARGUMENT_CHARS = 32_000
SLOTS_PROBE_SECONDS = 2  # the "is the model busy" question must never hold a chat turn up
_STREAM_FIELDS = (b"data:", b"error:")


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


class StreamCancel:
    """Lets another thread abort the model requests of one turn.

    cancel() shuts the upstream socket down. That unblocks a reader that is
    still waiting for the first byte (the model may be queued or reading the
    prompt) and makes llama-server stop generating and free its slot.

    One object serves every request of a turn in order. Each request binds
    its socket while it is open and unbinds it before closing it, and the
    shutdown happens under the same lock, so a late cancel() can never reach
    a descriptor the system has already handed to someone else. A request
    opened after cancel() is shut down as soon as it binds.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._socket = None
        self.cancelled = False

    def bind(self, sock):
        with self._lock:
            self._socket = sock
            cancelled = self.cancelled
        if cancelled:
            self._shutdown()

    def unbind(self, sock):
        """Forget `sock` (it is about to be closed)."""
        with self._lock:
            if self._socket is sock:
                self._socket = None

    def cancel(self):
        with self._lock:
            self.cancelled = True
        self._shutdown()

    def _shutdown(self):
        with self._lock:
            sock = self._socket
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # already closed


class _OwnedResponse(http.client.HTTPResponse):
    """An upstream response that owns the connection it arrived on.

    llama-server answers with keep-alive, so closing a plain response leaves
    the socket open until the garbage collector finds it. Closing this one
    closes the socket too.
    """

    _owned = _cancel = _bound = None

    def own(self, connection, cancel, sock):
        self._owned, self._cancel, self._bound = connection, cancel, sock

    def close(self):
        connection, cancel, sock = self._owned, self._cancel, self._bound
        self._owned = self._cancel = self._bound = None
        if cancel is not None:
            cancel.unbind(sock)
        try:
            super().close()
        finally:
            if connection is not None:
                connection.close()


def _stream_error(line):
    """The reason carried by an `error:` server-sent line."""
    text = line[len(b"error:"):].strip()
    try:
        detail = json.loads(text)
    except (ValueError, UnicodeDecodeError):
        detail = text.decode("utf-8", "replace")
    if isinstance(detail, dict) and isinstance(detail.get("error"), (dict, str)):
        detail = detail["error"]
    if isinstance(detail, dict) and isinstance(detail.get("message"), str):
        detail = detail["message"]
    return str(detail)[:240] or "no reason was given"


def _merge_tool_call_fragments(calls, fragments):
    """Fold one delta's tool_calls fragments into the calls assembled so far."""
    if not isinstance(fragments, list):
        return
    for position, fragment in enumerate(fragments):
        if not isinstance(fragment, dict):
            continue
        index = fragment.get("index")
        if type(index) is not int:
            index = position
        if index not in calls:
            if len(calls) >= MAX_STREAM_TOOL_CALLS:
                continue
            calls[index] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
        call = calls[index]
        if isinstance(fragment.get("id"), str) and fragment["id"] and not call["id"]:
            call["id"] = fragment["id"]
        function = fragment.get("function")
        if not isinstance(function, dict):
            continue
        if isinstance(function.get("name"), str) and function["name"] and not call["function"]["name"]:
            call["function"]["name"] = function["name"]
        arguments = function.get("arguments")
        if isinstance(arguments, dict):  # some servers send the parsed object in one piece
            arguments = json.dumps(arguments, ensure_ascii=False)
        if isinstance(arguments, str):
            room = MAX_STREAM_TOOL_ARGUMENT_CHARS + 1 - len(call["function"]["arguments"])
            if room > 0:
                call["function"]["arguments"] += arguments[:room]


def _assembled_tool_calls(calls):
    ready = []
    for index in sorted(calls):
        call = calls[index]
        if call["function"]["name"]:
            if not call["id"]:
                call["id"] = f"call_{index}"
            ready.append(call)
    return ready


def _text(value):
    return value if isinstance(value, str) else ""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Model endpoint redirects are disabled")


class LocalClient:
    supports_cancel = True  # chat(cancel=...) can be cut off from another thread

    def __init__(self, base_url="http://127.0.0.1:8091", model="qwen4-35b-a3b", timeout=None):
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

    def _completion_timeout(self, payload):
        if self.timeout is None:
            return None
        timeout = self.timeout
        max_tok = payload.get("max_tokens")
        if type(max_tok) is int and max_tok > 0:
            timeout = max(timeout, 45 + min(max_tok, 4_194_304) / 60)
        return timeout

    def open_chat_completion(self, payload):
        """Open the local chat endpoint; the caller owns and closes the response."""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        req = Request(self.base_url + "/v1/chat/completions", body,
                      {"Content-Type": "application/json"})
        return self.opener.open(req, timeout=self._completion_timeout(payload))

    def _open_cancellable(self, payload, cancel, path="/v1/chat/completions", timeout=None):
        """Open one request over a plain connection whose socket another
        thread can shut down while the request is still waiting for a reply.
        The caller owns the response; closing it closes the connection."""
        url = urlsplit(self.base_url)
        body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        if timeout is None:
            timeout = self._completion_timeout(payload) if path == "/v1/chat/completions" else self.timeout
        connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=timeout)
        connection.response_class = _OwnedResponse
        sock = None
        try:
            connection.connect()
            sock = connection.sock
            cancel.bind(sock)
            connection.request("GET" if body is None else "POST", path, body,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
        except BaseException:
            cancel.unbind(sock)
            connection.close()
            raise
        response.own(connection, cancel, sock)
        if 300 <= response.status < 400:
            response.close()
            raise ValueError("Model endpoint redirects are disabled")
        if response.status >= 400:
            raise HTTPError(self.base_url + path, response.status,
                            response.reason, response.headers, response)
        return response

    def slots_busy(self):
        """True when all advertised llama-server slots are processing; False if any is free; None when unavailable."""
        try:
            slots = self.request("/slots", timeout=SLOTS_PROBE_SECONDS)
        except Exception as exc:  # noqa: BLE001 - the endpoint is optional and may be disabled
            if isinstance(exc, HTTPError):
                try:
                    exc.close()
                except Exception:
                    pass
            return None
        if not isinstance(slots, list):
            return None
        valid = [slot for slot in slots if isinstance(slot, dict)]
        if not valid:
            return None
        return all(slot.get("is_processing") is True for slot in valid)

    def request(self, path, payload=None, *, cancel=None, timeout=None):
        """One JSON request. `cancel` (a StreamCancel) lets another thread cut
        it off; `timeout` replaces the client's default for this call."""
        if path not in {"/health", "/v1/models", "/v1/chat/completions", "/lora-adapters", "/props", "/apply-template", "/tokenize", "/slots"}:
            raise ValueError("Unsupported model endpoint")
        if path == "/lora-adapters" and payload is not None:
            raise ValueError("Global adapter changes are disabled")
        if cancel is not None:
            upstream = self._open_cancellable(payload, cancel, path, timeout)
        elif path == "/v1/chat/completions" and payload is not None:
            upstream = self.open_chat_completion(payload)
        else:
            body = None if payload is None else json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()
            req = Request(self.base_url + path, body, {"Content-Type": "application/json"})
            upstream = self.opener.open(req, timeout=self.timeout if timeout is None else timeout)
        with upstream as response:
            size_cap = 16_000_000 if path in {"/apply-template", "/tokenize"} else 4_000_000
            raw = response.read(size_cap + 1)
        if len(raw) > size_cap:
            raise ValueError("Model response exceeded size limit")
        result = json.loads(raw)
        if not isinstance(result, dict) and path not in ("/lora-adapters", "/slots"):
            raise ValueError("Expected object model response")
        return result

    def context_budget(self, payload, cancel=None):
        """Measure the prompt against the model's context. `cancel` lets
        another thread cut the measuring requests off, like the completion."""
        if cancel is None:
            ask = self.request
        else:
            def ask(path, body=None):
                return self.request(path, body, cancel=cancel)
        try:
            settings = ask("/props").get("default_generation_settings", {})
            limit = settings.get("n_ctx")
            if type(limit) is not int or not 128 <= limit <= (1 << 34):
                raise ValueError("The local model did not advertise its usable context")
            template = ask("/apply-template", {
                key: payload[key] for key in ("messages", "tools", "tool_choice") if key in payload
            }).get("prompt")
            if not isinstance(template, str):
                raise ValueError("The local model did not return a rendered prompt")
            tokens = ask("/tokenize", {"content": template, "add_special": True, "parse_special": True}).get("tokens")
            if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
                raise ValueError("The local tokenizer did not return token IDs")
        except HTTPError as ex:
            if ex.code not in (404, 405, 501):
                raise
            ex.close()
            return {"mode": "fallback", "max_output_tokens": MAX_OUTPUT_TOKENS, "unbounded": True}
        room = limit - len(tokens) - CONTEXT_HEADROOM
        if room < 64:
            raise ValueError(f"Prompt uses about {len(tokens):,} of the model's {limit:,} context tokens "
                             f"after the chat template and tools. Shorten it to leave room for a reply.")
        return {"mode": "measured", "slot_tokens": limit, "prompt_tokens": len(tokens),
                "max_output_tokens": min(room, MAX_OUTPUT_TOKENS), "headroom_tokens": CONTEXT_HEADROOM}

    def _cancellable_completion(self, payload, cancel):
        """One completion whose connection `cancel` can close from another
        thread. llama-server stops generating and frees its slot when the
        caller hangs up, so this is how a background call gives way."""
        with self._open_cancellable(payload, cancel) as upstream:
            raw = upstream.read(4_000_000 + 1)
        if len(raw) > 4_000_000:
            raise ValueError("Model response exceeded size limit")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Expected object model response")
        return result

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=512, adapter=None, cache_prompt=False, extra=None, temperature=0, cancel=None):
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
            budget = self.context_budget(payload) if cancel is None else self.context_budget(payload, cancel)
            payload.pop("max_tokens", None)
            payload["n_predict"] = -1
        elif type(max_tokens) is int and max_tokens <= 0:
            payload.pop("max_tokens", None)
            payload["n_predict"] = -1
        if cancel is None:
            response = self.request("/v1/chat/completions", payload)
        else:
            response = self._cancellable_completion(payload, cancel)
        if budget is not None:
            response["context_budget"] = budget
        return response

    def chat_stream(self, messages, *, tools=None, tool_choice=None, max_tokens=512,
                    adapter=None, cache_prompt=False, temperature=0, extra=None,
                    cancel=None, max_output=None):
        """Stream a chat completion from the upstream OpenAI-compatible
        server and yield one dict per upstream delta:
        {"delta": str, "finish_reason": str|None, "usage": dict|None,
         "stream_used": bool}, plus "reasoning" (thinking text), "timings"
        (llama.cpp's own numbers) and "context_budget" when present.
        Tool-call fragments are assembled by index and arrive once, after the
        stream, on a final event carrying "tool_calls"; while they are being
        written each fragment yields an event flagged "tool_call_delta", so a
        caller can see that the model is generating.
        This is real token-level streaming: the upstream must answer the
        request with SSE (llama.cpp and vLLM both do). If the upstream
        ignores stream mode and answers with one plain JSON object, the
        whole reply is yielded as a single delta and the generator flags
        {"stream_used": False} on the final event so callers stay honest.
        With max_tokens=None the measured context budget is yielded first,
        before the completion opens; max_output caps that measured budget.
        cancel (a StreamCancel) lets another thread abort the request, even
        while the model is still queued or reading the prompt.
        A stream that ends without a finish reason or [DONE] raises
        ValueError rather than passing a cut-off reply as complete, and so
        does an error the model server reports inside the stream (a data
        frame holding {"error": ...}, or the `error:` line older llama-server
        builds send before [DONE]).
        """
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                   "cache_prompt": cache_prompt is True}
        if temperature is None:
            del payload["temperature"]  # let the model server use its own sampling defaults
        if isinstance(extra, dict):
            payload.update(extra)
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if adapter is not None:
            payload["lora"] = [_checked_adapter(adapter)]
        if max_tokens is None:
            budget = self.context_budget(payload) if cancel is None else self.context_budget(payload, cancel)
            if type(max_output) is int and max_output > 0:
                payload["max_tokens"] = min(budget["max_output_tokens"], max_output)
                budget_event = dict(budget, max_tokens=payload["max_tokens"])
            else:
                payload.pop("max_tokens", None)
                payload["n_predict"] = -1
                budget_event = dict(budget, max_tokens=budget["max_output_tokens"], unbounded=True)
            yield {"delta": "", "finish_reason": None, "usage": None,
                   "stream_used": None, "context_budget": budget_event}
        elif type(max_tokens) is int and max_tokens <= 0:
            payload.pop("max_tokens", None)
            payload["n_predict"] = -1
        usage = None
        finish_seen = None
        completed = False
        calls = {}
        opened = self._open_cancellable(payload, cancel) if cancel is not None else self.open_chat_completion(payload)
        with opened as response:
            first = response.readline(16_000_000 + 1)
            if len(first) > 16_000_000:
                raise ValueError("Model stream line exceeded size limit")
            if not first.startswith(_STREAM_FIELDS) and response.headers.get_content_type() != "text/event-stream":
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
                event = {"delta": self._chat_content(whole), "finish_reason": self._chat_finish(whole),
                         "usage": self._chat_usage(whole), "stream_used": False}
                message = self._chat_message(whole)
                reasoning = _text(message.get("reasoning_content")) or _text(message.get("reasoning"))
                if reasoning:
                    event["reasoning"] = reasoning
                _merge_tool_call_fragments(calls, message.get("tool_calls"))
                if calls:
                    event["tool_calls"] = _assembled_tool_calls(calls)
                if isinstance(whole.get("timings"), dict):
                    event["timings"] = whole["timings"]
                yield event
                return
            for line in _iter_sse_lines(response, first):
                if line.startswith(b"error:"):
                    # Older llama-server builds report a failed task this way
                    # and then send [DONE]: the reply is not complete.
                    raise ValueError("The model server reported an error: " + _stream_error(line))
                data = line[5:].strip()
                if data == b"[DONE]":
                    completed = True
                    break
                try:
                    chunk = json.loads(data)
                except (ValueError, UnicodeDecodeError):
                    continue  # ignore malformed frames, keep streaming
                if not isinstance(chunk, dict):
                    continue
                choices = chunk.get("choices")
                error = chunk.get("error")
                if error and not choices:
                    detail = error.get("message") if isinstance(error, dict) else error
                    raise ValueError("The model server reported an error: " + str(detail)[:240])
                delta = reasoning = ""
                finish = None
                calling = False
                if (isinstance(choices, list) and choices
                        and isinstance(choices[0], dict)):
                    item = choices[0].get("delta") or {}
                    if isinstance(item, dict):
                        delta = _text(item.get("content"))
                        reasoning = _text(item.get("reasoning_content")) or _text(item.get("reasoning"))
                        calling = isinstance(item.get("tool_calls"), list) and bool(item["tool_calls"])
                        _merge_tool_call_fragments(calls, item.get("tool_calls"))
                    finish = choices[0].get("finish_reason")
                    if finish:
                        finish_seen = finish
                timings = chunk.get("timings") if isinstance(chunk.get("timings"), dict) else None
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if delta or reasoning or finish or timings or calling or isinstance(chunk.get("usage"), dict):
                    event = {"delta": delta, "finish_reason": finish,
                             "usage": usage, "stream_used": True}
                    if reasoning:
                        event["reasoning"] = reasoning
                    if timings:
                        event["timings"] = timings
                    if calling:
                        event["tool_call_delta"] = True
                    yield event
        if cancel is not None and cancel.cancelled:
            return
        if not completed and finish_seen is None:
            raise ValueError("The model stream ended before the reply finished.")
        if calls:
            yield {"delta": "", "finish_reason": finish_seen, "usage": usage,
                   "stream_used": True, "tool_calls": _assembled_tool_calls(calls)}

    @staticmethod
    def _chat_message(chunk):
        choices = chunk.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict):
                return message
        return {}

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
    """Yield the `data:` and `error:` lines of an open upstream response; the
    caller passed the first line already read. Other lines (heartbeats, event
    names) are skipped, oversized lines raise."""
    if first_line.startswith(_STREAM_FIELDS):
        yield first_line
    while True:
        line = response.readline(16_000_000 + 1)
        if not line:
            return
        if len(line) > 16_000_000:
            raise ValueError("Model stream line exceeded size limit")
        if line.startswith(_STREAM_FIELDS):
            yield line
