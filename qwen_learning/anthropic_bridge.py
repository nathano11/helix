"""Anthropic Messages API (`/v1/messages`) compatibility bridge for HELIX.

Allows Claude Code, the Anthropic Python/TS SDK, or a Claude-API company-style
agent team to delegate `claude-haiku-*` (or any model) straight to your own
local RTX 5090 / DGX Spark HELIX model at $0/token — supporting system blocks,
thinking, structured tool_use / tool_result, Qwen4 inline `<tool_call>` recovery,
and both JSON and Anthropic SSE (`stream: true`) responses.

Zero heavy dependencies; stdlib only.
"""
from __future__ import annotations

import json
import secrets
from typing import Any, Iterator


def _flatten_anthropic_content(content: Any) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract `(text, tool_calls_for_openai, tool_results_for_openai)` from Anthropic content."""
    if isinstance(content, str):
        return content, [], []
    if not isinstance(content, list):
        return str(content or ""), [], []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "tool_use":
            tid = str(block.get("id") or f"toolu_{secrets.token_hex(6)}")
            tname = str(block.get("name") or "")
            tinput = block.get("input") if isinstance(block.get("input"), dict) else {}
            tool_calls.append({
                "id": tid,
                "type": "function",
                "function": {"name": tname, "arguments": json.dumps(tinput, ensure_ascii=False)},
            })
        elif btype == "tool_result":
            tid = str(block.get("tool_use_id") or "")
            raw_c = block.get("content", "")
            if isinstance(raw_c, list):
                c_txt = "\n".join(
                    str(x.get("text") or "") if isinstance(x, dict) else str(x)
                    for x in raw_c
                )
            elif isinstance(raw_c, str):
                c_txt = raw_c
            else:
                c_txt = json.dumps(raw_c, ensure_ascii=False)
            tool_results.append({"role": "tool", "tool_call_id": tid, "content": c_txt})
    return "\n".join(p for p in text_parts if p), tool_calls, tool_results


def anthropic_to_openai_request(
    req: dict[str, Any],
    *,
    local_model: str = "qwen4-35b-a3b",
) -> dict[str, Any]:
    """Translate an Anthropic `/v1/messages` request dict into OpenAI `/v1/chat/completions`."""
    if not isinstance(req, dict):
        raise ValueError("Request body must be a JSON object")
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("messages must be a non-empty list")

    oa_messages: list[dict[str, Any]] = []
    sys_val = req.get("system")
    if isinstance(sys_val, str) and sys_val.strip():
        oa_messages.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "\n".join(
            str(b.get("text") or "") if isinstance(b, dict) else str(b)
            for b in sys_val
        ).strip()
        if sys_txt:
            oa_messages.append({"role": "system", "content": sys_txt})

    for msg in raw_msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role not in ("user", "assistant"):
            role = "user"
        txt, tcalls, tresults = _flatten_anthropic_content(msg.get("content"))
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": txt}
            if tcalls:
                entry["tool_calls"] = tcalls
            oa_messages.append(entry)
        else:
            for tr in tresults:
                oa_messages.append(tr)
            if txt or not tresults:
                oa_messages.append({"role": "user", "content": txt})

    oa_req: dict[str, Any] = {
        "model": local_model,
        "messages": oa_messages,
        "stream": False,
    }
    max_toks = req.get("max_tokens")
    if isinstance(max_toks, int) and max_toks > 0:
        oa_req["max_tokens"] = max_toks
    if isinstance(req.get("temperature"), (int, float)):
        oa_req["temperature"] = float(req["temperature"])
    if isinstance(req.get("top_p"), (int, float)):
        oa_req["top_p"] = float(req["top_p"])
    if isinstance(req.get("stop_sequences"), list) and req["stop_sequences"]:
        oa_req["stop"] = [str(s) for s in req["stop_sequences"][:8]]

    # Translate Anthropic tools (`input_schema`) -> OpenAI function tools (`parameters`)
    raw_tools = req.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        oa_tools = []
        for t in raw_tools:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                continue
            oa_tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": str(t.get("description") or ""),
                    "parameters": t.get("input_schema") if isinstance(t.get("input_schema"), dict)
                    else {"type": "object", "properties": {}},
                },
            })
        if oa_tools:
            oa_req["tools"] = oa_tools
            tc = req.get("tool_choice")
            if isinstance(tc, dict):
                tct = str(tc.get("type") or "auto")
                if tct == "any":
                    oa_req["tool_choice"] = "required"
                elif tct == "none":
                    oa_req["tool_choice"] = "none"
                elif tct == "tool" and isinstance(tc.get("name"), str):
                    oa_req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
                else:
                    oa_req["tool_choice"] = "auto"

    # Optional Anthropic thinking config -> Qwen4 chat_template_kwargs
    thinking = req.get("thinking")
    if isinstance(thinking, dict):
        ttype = str(thinking.get("type") or "").lower()
        oa_req["chat_template_kwargs"] = {
            "enable_thinking": ttype != "disabled",
        }
    return oa_req


def openai_to_anthropic_response(
    oa_resp: dict[str, Any],
    *,
    requested_model: str,
) -> dict[str, Any]:
    """Translate an OpenAI `/v1/chat/completions` reply into Anthropic `/v1/messages` JSON."""
    from .chat_tools import parse_inline_tool_calls, strip_leaked_tags

    choices = oa_resp.get("choices") if isinstance(oa_resp, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}

    raw_text = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []

    if not tool_calls and ("<tool_call>" in raw_text or "<function=" in raw_text):
        recovered = parse_inline_tool_calls(raw_text)
        if recovered:
            tool_calls = recovered
            raw_text = strip_leaked_tags(raw_text)

    blocks: list[dict[str, Any]] = []
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    if raw_text:
        blocks.append({"type": "text", "text": raw_text})
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        tname = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    parsed_args = {"value": parsed_args}
            except ValueError:
                parsed_args = {"raw": raw_args}
        else:
            parsed_args = {}
        blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"toolu_{secrets.token_hex(6)}"),
            "name": tname,
            "input": parsed_args,
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    finish = str(choice.get("finish_reason") or "stop")
    if any(b["type"] == "tool_use" for b in blocks):
        stop_reason = "tool_use"
    elif finish == "length":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"

    usage = oa_resp.get("usage") if isinstance(oa_resp.get("usage"), dict) else {}
    return {
        "id": f"msg_helix_{secrets.token_hex(8)}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def anthropic_response_to_sse(msg_obj: dict[str, Any]) -> Iterator[bytes]:
    """Emit spec-compliant Anthropic Messages SSE frames for `stream: true` clients."""
    def _ev(name: str, data: dict[str, Any]) -> bytes:
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")

    usage = msg_obj.get("usage") or {"input_tokens": 0, "output_tokens": 0}
    start_msg = {
        "id": msg_obj["id"],
        "type": "message",
        "role": "assistant",
        "model": msg_obj["model"],
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": int(usage.get("input_tokens") or 0), "output_tokens": 0},
    }
    yield _ev("message_start", {"type": "message_start", "message": start_msg})

    for idx, block in enumerate(msg_obj.get("content") or []):
        btype = block.get("type", "text")
        if btype == "thinking":
            yield _ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}})
            yield _ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")}})
            yield _ev("content_block_stop", {"type": "content_block_stop", "index": idx})
        elif btype == "tool_use":
            yield _ev("content_block_start", {
                "type": "content_block_start",
                "index": idx,
                "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
            })
            yield _ev("content_block_delta", {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(block.get("input") or {}, ensure_ascii=False)},
            })
            yield _ev("content_block_stop", {"type": "content_block_stop", "index": idx})
        else:
            yield _ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
            yield _ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": block.get("text", "")}})
            yield _ev("content_block_stop", {"type": "content_block_stop", "index": idx})

    yield _ev("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": msg_obj.get("stop_reason", "end_turn"), "stop_sequence": None},
        "usage": {"output_tokens": int(usage.get("output_tokens") or 0)},
    })
    yield _ev("message_stop", {"type": "message_stop"})
