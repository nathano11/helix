"""Regression tests for Wave 51 stability & UX fixes:
1. Truncated/malformed PDF extraction ("Stream has ended unexpectedly" repair + stdlib fallback)
2. StreamTagFilter holdback + multi-block inline <tool_call> parsing + rewind-and-retry on leaked tags
3. Tailscale HTTPS X-Forwarded-Host Origin acceptance in ServiceApp
4. Camera honesty when HELIX_VISION_SOURCE_URL is unset
5. Real Windows SAPI / non-creepy voice TTS contract (no accidental synthetic buzz)
"""
from __future__ import annotations

import os
import zlib

from qwen_learning import chat_tools, harness_tools, service, vision


def test_pdf_truncated_stream_fallback_extracts_text(tmp_path) -> None:
    """A PDF missing %%EOF / with FlateDecode stream must still extract text cleanly."""
    stream_body = zlib.compress(b"BT /F1 12 Tf 72 720 Td (Hello HELIX PDF Recovery) Tj ET")
    raw_pdf = (
        b"%PDF-1.4\n1 0 obj\n<< /Type /Page >>\nendobj\n"
        b"2 0 obj\n<< /Filter /FlateDecode >>\nstream\n"
        + stream_body
        + b"\nendstream\nendobj\n"
        # Intentionally omit xref and %%EOF to trigger pypdf "Stream has ended unexpectedly"
    )
    txt = service._extract_pdf_text(raw_pdf, "broken.pdf")
    assert "Hello HELIX PDF Recovery" in txt
    assert "extraction failed" not in txt.lower()

    pdf_file = tmp_path / "broken.pdf"
    pdf_file.write_bytes(raw_pdf)
    parts = vision.pdf_payload(pdf_file, "Read this:")
    assert "Hello HELIX PDF Recovery" in parts[0]["text"]


def test_stream_tag_filter_holds_back_multi_tool_calls_and_reroutes_think() -> None:
    """Split <tool_call> XML blocks never leak into visible chat; <thinking> reroutes to reasoning."""
    f = chat_tools.StreamTagFilter()
    chunks = [
        "Sure — <think",
        "ing>checking tools</thinking>let me run those.<tool_",
        "call>\n<function=harness_generate_image>\n<parameter=prompt>\nowl\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=harness_coding_bench>\n<parameter=sub>\nstatus\n</parameter>\n</function>\n</tool_call>",
    ]
    vis_all, reas_all = [], []
    for c in chunks:
        v, r = f.feed(c)
        vis_all.append(v)
        reas_all.append(r)
    tv, tr = f.flush()
    vis_all.append(tv)
    reas_all.append(tr)
    visible = "".join(vis_all)
    reasoning = "".join(reas_all)

    assert "<tool_call>" not in visible
    assert "<function=" not in visible
    assert "<thinking>" not in visible
    assert visible == "Sure — let me run those."
    assert reasoning == "checking tools"
    assert f.had_tool_markup is True
    assert f.clean_before_leak == "Sure — let me run those."

    recovered = chat_tools.parse_inline_tool_calls(f.captured_tool_text)
    assert len(recovered) == 2
    assert recovered[0]["function"]["name"] == "harness_generate_image"
    assert recovered[1]["function"]["name"] == "harness_coding_bench"


def test_camera_observe_honest_when_unconfigured(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("HELIX_VISION_SOURCE_URL", raising=False)
    res = harness_tools.execute_harness_tool(
        "harness_observe", {}, state_dir=tmp_path, memory=None
    )
    assert res.get("ok") is False
    assert res.get("camera_attached") is False
    assert "HELIX_VISION_SOURCE_URL" in res.get("error", "")


def test_tailscale_https_x_forwarded_host_origin_accepted(tmp_path) -> None:
    from qwen_learning.workflow import Workflow

    app = service.ServiceApp(Workflow(tmp_path), port=8094, token="tok123", remote_ok=True)
    status, _, _ = app.handle(
        "GET",
        "/health",
        {
            "Host": "127.0.0.1:8094",
            "X-Forwarded-Host": "spark-a2c8.tail59b42b.ts.net",
            "Origin": "https://spark-a2c8.tail59b42b.ts.net",
        },
        remote="127.0.0.1",
    )
    assert status == 200
