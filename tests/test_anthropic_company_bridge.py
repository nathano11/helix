"""Tests for HELIX Anthropic `/v1/messages` bridge, Claude-Company Haiku router, and MTP head discovery."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from qwen_learning import anthropic_bridge as ab
from qwen_learning import qwen4_mtp_drafter as mtp
from qwen_learning import service


def test_anthropic_request_response_and_tool_use_roundtrip() -> None:
    anth_req = {
        "model": "claude-haiku-4-5-20251001",
        "system": [{"type": "text", "text": "You are a SIGIL worker."}],
        "max_tokens": 0,
        "messages": [
            {"role": "user", "content": "Run status check."},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "toolu_1", "name": "harness_coding_bench", "input": {"sub": "status"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"ok\": true}"}],
            },
        ],
        "tools": [
            {
                "name": "harness_coding_bench",
                "description": "Coding bench",
                "input_schema": {"type": "object", "properties": {"sub": {"type": "string"}}},
            }
        ],
    }
    oa = ab.anthropic_to_openai_request(anth_req, local_model="qwen4-35b-a3b")
    assert oa["model"] == "qwen4-35b-a3b"
    assert "max_tokens" not in oa  # 0 = unbounded!
    assert oa["messages"][0]["role"] == "system"
    assert oa["messages"][2]["tool_calls"][0]["function"]["name"] == "harness_coding_bench"
    assert oa["messages"][3]["role"] == "tool"
    assert oa["tools"][0]["function"]["name"] == "harness_coding_bench"

    # Simulate Qwen4 returning inline <tool_call> + reasoning
    oa_resp = {
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "reasoning_content": "Need bench status.",
                "content": "Calling it.<tool_call><function=harness_coding_bench><parameter=sub>status</parameter></function></tool_call>",
            },
        }],
        "usage": {"prompt_tokens": 120, "completion_tokens": 25},
    }
    anth_resp = ab.openai_to_anthropic_response(oa_resp, requested_model="claude-haiku-4-5-20251001")
    assert anth_resp["type"] == "message"
    assert anth_resp["stop_reason"] == "tool_use"
    types = [b["type"] for b in anth_resp["content"]]
    assert types == ["thinking", "text", "tool_use"]
    assert anth_resp["content"][1]["text"] == "Calling it."
    assert anth_resp["content"][2]["input"] == {"sub": "status"}

    sse_text = b"".join(ab.anthropic_response_to_sse(anth_resp)).decode("utf-8")
    assert "event: message_start" in sse_text
    assert "event: content_block_delta" in sse_text
    assert "event: message_stop" in sse_text


def test_service_v1_messages_endpoint_with_x_api_key(monkeypatch, tmp_path) -> None:
    from qwen_learning.workflow import Workflow

    class _FakeClient:
        model = "qwen4-35b-a3b"
        base_url = "http://127.0.0.1:8000"

        def chat(self, messages, **kwargs):
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": "Local Haiku reporting for duty!"}}],
                "usage": {"prompt_tokens": 14, "completion_tokens": 7},
            }

    monkeypatch.setenv("HELIX_INFERENCE_API_KEY", "sk-helix-local")
    app = service.ServiceApp(Workflow(tmp_path, client=_FakeClient()), port=8094, token="tok", remote_ok=True)
    body = json.dumps({
        "model": "claude-haiku-4-5",
        "messages": [{"role": "user", "content": "ping"}],
    }).encode("utf-8")
    status, ctype, raw = app.handle(
        "POST",
        "/v1/messages",
        {"Host": "127.0.0.1:8094", "Content-Type": "application/json", "x-api-key": "sk-helix-local"},
        body=body,
        remote="127.0.0.1",
    )
    assert status == 200
    assert "application/json" in ctype
    data = json.loads(raw)
    assert data["content"][0]["text"] == "Local Haiku reporting for duty!"
    assert data["stop_reason"] == "end_turn"


def test_claude_company_router_model_routing_and_mtp_head_located() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import claude_company_router as ccr  # type: ignore[import-not-found]

    assert ccr.should_route_local("claude-haiku-4-5-20251001") is True
    assert ccr.should_route_local("claude-3-5-haiku-latest") is True
    assert ccr.should_route_local("helix-local") is True
    assert ccr.should_route_local("claude-opus-4-6") is False
    assert ccr.should_route_local("claude-sonnet-4-6") is False
    assert ccr.should_route_local("claude-opus-4-6", route_all_local=True) is True

    # Verify extracted MTP head on disk if present in local RTX 5090 model dir
    comp_dir = Path("state/compressed/Qwen4-35B-A3B-E8-IQHQ")
    if comp_dir.is_dir():
        found = mtp.locate_mtp_head(comp_dir)
        assert found is not None and found.name == "mtp_head.safetensors"
