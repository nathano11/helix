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


def test_comfyui_multistep_hires_fix_and_esrgan_workflow() -> None:
    from qwen_learning import comfyui

    wf = comfyui.build_txt2img_workflow(
        "cyberpunk owl cathedral",
        width=768,
        height=768,
        steps=28,
        cfg=7.5,
        sampler_name="dpmpp_2m_sde",
        scheduler="karras",
        lora="none",
        hires_fix=True,
        hires_scale=1.5,
        hires_steps=14,
        hires_denoise=0.42,
        upscale_model="RealESRGAN_x4plus.safetensors",
        seed=42,
    )
    assert "8" not in wf  # lora='none' disables LCM LoRA
    assert wf["5"]["inputs"]["sampler_name"] == "dpmpp_2m_sde"
    assert wf["5"]["inputs"]["scheduler"] == "karras"
    assert wf["5"]["inputs"]["steps"] == 28
    assert wf["9"]["class_type"] == "LatentUpscale"
    assert wf["9"]["inputs"]["width"] == 1152
    assert wf["10"]["class_type"] == "KSampler"
    assert wf["10"]["inputs"]["denoise"] == 0.42
    assert wf["11"]["class_type"] == "UpscaleModelLoader"
    assert wf["12"]["class_type"] == "ImageUpscaleWithModel"
    assert wf["7"]["inputs"]["images"] == ["12", 0]

    patched = comfyui._apply_workflow_overrides(wf, {"5": {"steps": 36}})
    assert patched["5"]["inputs"]["steps"] == 36
    assert wf["5"]["inputs"]["steps"] == 28


def test_overnight_companion_toggle_prune_and_checkin(tmp_path) -> None:
    import json
    from qwen_learning import overnight_companion as oc

    (tmp_path / "goals.json").write_text(
        json.dumps({
            "goals": [
                {"id": "g1", "status": "active", "objective": "Night optimization cycle 8: Factor a new semiprime"},
                {"id": "g2", "status": "active", "objective": "Night optimization cycle 16: Factor a new semiprime"},
                {"id": "g3", "status": "active", "objective": "Optimize SIGIL KV compaction kernel"},
            ]
        }),
        encoding="utf-8",
    )
    off_cfg = oc.toggle_companion(tmp_path, enabled=False)
    assert off_cfg["enabled"] is False
    skipped = oc.run_companion_checkin(tmp_path, summary="test")
    assert skipped["skipped"] is True

    on_cfg = oc.toggle_companion(tmp_path, enabled=True, checkin_every_cycles=2)
    assert on_cfg["enabled"] is True
    assert on_cfg["companion_id"]
    chk = oc.run_companion_checkin(tmp_path, summary="Cycle 1 done", current_focus="SIGIL kernels")
    assert chk["ok"] is True and chk["skipped"] is False
    assert chk["prune_info"]["pruned"] == 1
    assert chk["prune_info"]["after"] == 2


def test_sigil_workflow_ir_compile_decompile_and_kernel_manifest() -> None:
    from qwen_learning import sigil_workflow_ir as sw

    expr = "C0>L->D768x768>K28:7.5:dpmpp_2m:karras>U1.5>K14:0.45>V>R0>S"
    wf = sw.compile_sigil_comfy(expr, prompt="golden ratio owl", seed=7)
    assert "8" not in wf
    assert wf["4"]["inputs"]["width"] == 768
    assert wf["5"]["inputs"]["steps"] == 28
    assert wf["9"]["class_type"] == "LatentUpscale"
    assert wf["10"]["inputs"]["denoise"] == 0.45
    assert wf["11"]["class_type"] == "UpscaleModelLoader"
    decomp = sw.decompile_comfy_to_sigil(wf)
    assert "D768x768" in decomp and "U1.5:bislerp" in decomp and "RealESRGAN_x4plus" in decomp
    assert len(expr) * 15 < len(str(wf))  # >15x compact vs raw JSON graph

    manifest = sw.seal_sigil_kernel_manifest()
    assert set(manifest["kernels"]) == {"mtp_draft_step", "bnb_lmhead_sampler", "taurus_kv_dma_pager"}
    for info in manifest["kernels"].values():
        assert len(info["sha256"]) == 64


