"""CPU-only verification suite for Wave 11A / Wave 12C / Wave 20D `scripts/serve_compressed_5090.py`."""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from qwen_learning import settings
from qwen_learning.helix_10b_wavelet_pyramid_bridge import HelixTenBillionMemoryEngine
from scripts import serve_compressed_5090 as s5


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers.items()), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return exc.code, dict(exc.headers.items()), json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}


def test_1_end_to_end_openai_http_chat_and_sse_streaming_with_blackwell_kernels(tmp_path: Path) -> None:
    """Real compressed checkpoint (`e8_1bit` + `e8_2bit` + `nvfp4` + PLE) served over OpenAI HTTP & SSE."""
    ckpt_dir = s5.build_synthetic_compressed_checkpoint(
        tmp_path / "ckpt_1bit",
        num_layers=2,
        num_experts=8,
        d_model=64,
        h_inter=64,
        vocab_size=264,
        cold_e8_mode="e8_1bit",
        include_ple=True,
        device="cpu",
        seed=2026,
    )
    rt = s5.CompressedModelRuntime(
        ckpt_dir,
        device="cpu",
        kv_mode="fractal100m",
        nvme_dir=tmp_path / "nvme_t1",
        model_id="qwen4-35b-a3b-e8-test",
        verify_checkpoint=True,
    )
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /health & GET /v1/models (default kv_tier == "10b" -> HelixTenBillionMemoryEngine)
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["status"] == "ok"
        assert health["model_id"] == "qwen4-35b-a3b-e8-test"
        assert health["kv_mode"] == "fractal100m"
        assert health["kv_tier"] == "10b"
        assert health["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert health["max_context_tokens"] == 10_737_418_240
        assert health["consolidated_blocks"] == 0
        assert health["evicted_bytes"] == 0
        assert health["kv_pyramid"]["levels"] == 4
        assert health["kv_pyramid"]["ram_bytes"] == 0
        assert health["kv_pyramid"]["total_tokens_indexed"] == 0
        assert health["kv_pyramid"]["consolidated_blocks"] == 0
        assert health["kv_pyramid"]["evicted_bytes"] == 0
        assert health["num_layers"] == 2
        assert health["ple_shards_loaded"] == 1
        assert health["omni_attached"] is False
        assert health["resident_weights_mb"] > 0.0

        banner = s5.format_startup_banner("127.0.0.1", port, health)
        assert "kv_tier=10b" in banner
        assert "kv_engine=HelixTenBillionMemoryEngine" in banner
        assert "max_ctx=10,737,418,240" in banner
        assert "consolidated_blocks=0" in banner
        assert "evicted_bytes=0" in banner

        st_m, _, models = _http_json(f"{base}/v1/models")
        assert st_m == 200
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "qwen4-35b-a3b-e8-test"
        assert models["data"][0]["max_context_tokens"] == 10_737_418_240
        assert models["data"][0]["kv_tier"] == "10b"
        assert models["data"][0]["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert models["data"][0]["consolidated_blocks"] == 0
        assert models["data"][0]["evicted_bytes"] == 0
        assert models["data"][0]["helix"]["kv_tier"] == "10b"
        assert models["data"][0]["helix"]["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert models["data"][0]["helix"]["max_context_tokens"] == 10_737_418_240
        assert models["data"][0]["helix"]["consolidated_blocks"] == 0
        assert models["data"][0]["helix"]["evicted_bytes"] == 0
        assert models["data"][0]["helix"]["kv_pyramid"]["levels"] == 4
        assert models["data"][0]["helix"]["kv_pyramid"]["consolidated_blocks"] == 0
        assert models["data"][0]["helix"]["kv_pyramid"]["evicted_bytes"] == 0

        # 2. Non-streaming POST /v1/chat/completions (including bench_qwen4_modelcard chat_template_kwargs + list content)
        chat_payload = {
            "model": "qwen4-35b-a3b-e8-test",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [{"type": "text", "text": "Compute 2+2 on RTX 5090."}]},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "top_p": 0.95,
            "top_k": 5,
            "seed": 2026,
            "chat_template_kwargs": {"reasoning_effort": "low", "preserve_thinking": True},
        }
        st_c, _, resp1 = _http_json(f"{base}/v1/chat/completions", method="POST", payload=chat_payload)
        assert st_c == 200
        assert resp1["object"] == "chat.completion"
        assert resp1["choices"][0]["message"]["role"] == "assistant"
        text1 = resp1["choices"][0]["message"]["content"]
        reasoning1 = resp1["choices"][0]["message"]["reasoning_content"]
        # reasoning_effort="low" opens `<think>\n` in the prompt; 8 synthetic tokens without `</think>` route to reasoning_content!
        assert isinstance(text1, str) and text1 == ""
        assert isinstance(reasoning1, str) and len(reasoning1) > 0
        assert resp1["choices"][0]["finish_reason"] in ("stop", "length")
        assert resp1["usage"]["prompt_tokens"] > 0
        assert resp1["usage"]["completion_tokens"] > 0
        assert resp1["usage"]["total_tokens"] == resp1["usage"]["prompt_tokens"] + resp1["usage"]["completion_tokens"]

        # Verify ALL Blackwell runtime dispatch paths fired cleanly!
        tel = resp1["helix_telemetry"]
        kd = tel["kernel_dispatch"]
        assert kd["nvfp4_lorc"] > 0
        assert kd["triton_fwht_e8_gemv"] > 0
        assert kd["triton_fused_tans_e8_gemv"] > 0
        assert kd["xnor_shortlist_lm_head"] == resp1["usage"]["completion_tokens"]
        assert kd["ple_e8_tans_lookup"] == resp1["usage"]["completion_tokens"]
        assert kd["kv_ten_billion_10b"] == 2 * resp1["usage"]["completion_tokens"]
        assert kd["kv_billion_1b"] == 0
        assert kd["kv_fractal100m"] == 0
        assert kd["kv_e8_flash_decode"] == 0
        assert tel["kv_tier"] == "10b"
        assert tel["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert tel["max_context_tokens"] == 10_737_418_240
        assert tel["consolidated_blocks"] >= 0
        assert tel["evicted_bytes"] >= 0
        assert tel["kv_pyramid"]["levels"] == 4
        assert tel["kv_pyramid"]["ram_bytes"] > 0
        assert tel["kv_pyramid"]["total_tokens_indexed"] >= resp1["usage"]["prompt_tokens"]
        assert tel["kv_pyramid"]["consolidated_blocks"] == tel["consolidated_blocks"]
        assert tel["kv_pyramid"]["evicted_bytes"] == tel["evicted_bytes"]
        assert tel["tok_per_s"] > 0.0
        assert 0.0 <= tel["xnor_skip_fraction"] <= 1.0

        # Live KV pyramid telemetry updated in /health and /v1/models after generation!
        st_h2, _, health2 = _http_json(f"{base}/health")
        assert st_h2 == 200
        assert health2["kv_pyramid"]["ram_bytes"] > 0
        assert health2["kv_pyramid"]["total_tokens_indexed"] >= resp1["usage"]["prompt_tokens"]
        assert health2["kv_pyramid"]["levels"] == 4
        assert health2["consolidated_blocks"] == health2["kv_pyramid"]["consolidated_blocks"]
        assert health2["evicted_bytes"] == health2["kv_pyramid"]["evicted_bytes"]
        # Verify XNORShortlistLMHead achieves >= 90% vocab skip on high-margin aligned hidden states
        assert rt.lm_head_raw is not None
        h_aligned = rt.lm_head_raw[3:4].detach().to(device=rt.device, dtype=torch.float32)
        _, top1_id, align_tel = rt.lm_head.forward_shortlist(h_aligned, top_k=1)
        assert int(top1_id[0, 0].item()) == 3
        assert float(align_tel["rows_skipped_pct"]) >= 90.0

        # 3. Streaming SSE POST /v1/chat/completions matches deterministic greedy output bit-identically!
        sse_payload = dict(chat_payload, stream=True, stream_options={"include_usage": True})
        sse_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(sse_payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        streamed_parts: list[str] = []
        streamed_reasoning: list[str] = []
        finish_reason_sse: str | None = None
        sse_usage: dict[str, Any] | None = None
        sse_tel: dict[str, Any] | None = None
        saw_done = False
        with urllib.request.urlopen(sse_req, timeout=30) as resp_sse:
            assert "text/event-stream" in str(resp_sse.headers.get("Content-Type", ""))
            for raw_line in resp_sse:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(data_str)
                assert chunk["object"] == "chat.completion.chunk"
                choice = chunk["choices"][0]
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    streamed_reasoning.append(str(delta["reasoning_content"]))
                if delta.get("content"):
                    streamed_parts.append(str(delta["content"]))
                if choice.get("finish_reason") is not None:
                    finish_reason_sse = str(choice["finish_reason"])
                if "usage" in chunk:
                    sse_usage = chunk["usage"]
                if "helix_telemetry" in chunk:
                    sse_tel = chunk["helix_telemetry"]
        assert saw_done is True
        assert "".join(streamed_reasoning) == reasoning1
        assert "".join(streamed_parts) == text1
        assert finish_reason_sse == resp1["choices"][0]["finish_reason"]
        assert sse_usage is not None and sse_usage["completion_tokens"] == resp1["usage"]["completion_tokens"]
        assert sse_tel is not None
        assert sse_tel["kv_tier"] == "10b"
        assert sse_tel["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert sse_tel["max_context_tokens"] == 10_737_418_240
        assert sse_tel["consolidated_blocks"] >= 0
        assert sse_tel["evicted_bytes"] >= 0
        assert sse_tel["kv_pyramid"]["levels"] == 4

        # 4. Legacy POST /v1/completions + stop sequence truncation
        st_l, _, lresp = _http_json(
            f"{base}/v1/completions",
            method="POST",
            payload={"model": "qwen4-35b-a3b-e8-test", "prompt": "Hello", "max_tokens": 6, "temperature": 0.0},
        )
        assert st_l == 200
        assert lresp["object"] == "text_completion"
        full_comp = lresp["choices"][0]["text"]
        assert len(full_comp) >= 2
        stop_char = full_comp[1]
        st_s, _, sresp = _http_json(
            f"{base}/v1/completions",
            method="POST",
            payload={
                "model": "qwen4-35b-a3b-e8-test",
                "prompt": "Hello",
                "max_tokens": 6,
                "temperature": 0.0,
                "stop": [stop_char],
            },
        )
        assert st_s == 200
        assert sresp["choices"][0]["finish_reason"] == "stop"
        assert stop_char not in sresp["choices"][0]["text"]
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_2_e8_1p6bit_spark_checkpoint_format_and_e8kv_mode_plus_omni_attachment(tmp_path: Path) -> None:
    """Spark Option A (`e8_1p6bit`) checkpoint + `e8kv` cache + optional 201 MB Unified Omni Cortex."""
    ckpt_dir = s5.build_synthetic_compressed_checkpoint(
        tmp_path / "ckpt_1p6bit",
        num_layers=2,
        num_experts=8,
        d_model=64,
        h_inter=64,
        vocab_size=264,
        cold_e8_mode="e8_1p6bit",
        include_ple=True,
        device="cpu",
        seed=2027,
    )
    # Build realistic Unified Omni Cortex checkpoint directory
    omni_dir = tmp_path / "omni_201mb_mock"
    omni_dir.mkdir(parents=True, exist_ok=True)
    (omni_dir / "unified_omni_config.json").write_text(
        json.dumps({"backbone_model_name": "Qwen/Qwen4-35B-A3B", "backbone_revision": "main"}, indent=2) + "\n",
        encoding="utf-8",
    )
    save_file(
        {
            "vision_proj.weight": torch.randn((32, 64), dtype=torch.bfloat16),
            "wild_cortex_gate": torch.tensor([0.125], dtype=torch.float32),
        },
        str(omni_dir / "unified_omni_nvfp4.safetensors"),
    )

    rt = s5.CompressedModelRuntime(
        ckpt_dir,
        device="cpu",
        kv_mode="e8kv",
        omni_checkpoint=omni_dir,
        verify_checkpoint=True,
        use_adaptive_router=True,
    )
    health = rt.health_payload()
    assert health["kv_mode"] == "e8kv"
    assert health["omni_attached"] is True
    assert health["omni_summary"]["nvfp4_ready"] is True
    assert health["omni_summary"]["cortical_tensor_count"] == 2
    assert health["omni_summary"]["cortical_bytes"] > 0
    assert health["omni_summary"]["wild_cortex_gate"] == pytest.approx(0.125, abs=1e-5)

    res = rt.generate("Test Option A e8_1p6bit + e8kv + Omni attachment", max_tokens=5, temperature=0.0, seed=2027)
    assert res.completion_tokens > 0
    assert res.kv_mode == "e8kv"
    assert res.kv_engine == "Blackwell4MHadamardCache"
    assert res.max_context_tokens == 4_000_000
    assert res.consolidated_blocks == 0
    assert res.evicted_bytes == 0
    assert res.kernel_dispatch["kv_e8_flash_decode"] == 2 * res.completion_tokens
    assert res.kernel_dispatch["kv_ten_billion_10b"] == 0
    assert res.kernel_dispatch["kv_billion_1b"] == 0
    assert res.kernel_dispatch["kv_fractal100m"] == 0
    assert res.kernel_dispatch["tans_decode_to_e8_gemv"] > 0
    assert res.kernel_dispatch["triton_fwht_e8_gemv"] > 0
    assert res.kernel_dispatch["xnor_shortlist_lm_head"] == res.completion_tokens
    assert res.kernel_dispatch["ple_e8_tans_lookup"] == res.completion_tokens


def test_3_security_guards_auth_body_limits_path_traversal_and_error_json(tmp_path: Path) -> None:
    """Hardening audit: Bearer auth, 413 body limit, 400 malformed JSON, loopback CORS, traversal guard."""
    ckpt_dir = s5.build_synthetic_compressed_checkpoint(
        tmp_path / "ckpt_sec",
        num_layers=1,
        num_experts=6,
        d_model=64,
        h_inter=64,
        vocab_size=128,
        cold_e8_mode="e8_1bit",
        include_ple=False,
        device="cpu",
        seed=99,
    )
    rt = s5.CompressedModelRuntime(ckpt_dir, device="cpu", kv_mode="e8kv", verify_checkpoint=True)
    secret_key = "test-secret-key-5090"
    srv = s5.CompressedModelHTTPServer(
        ("127.0.0.1", 0), rt, api_key=secret_key, max_request_bytes=1024,
    )
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Health endpoint open; /v1/models requires valid Bearer token
        st_h, hdr_h, _ = _http_json(f"{base}/health", headers={"Origin": "http://127.0.0.1:8094"})
        assert st_h == 200
        assert hdr_h.get("Access-Control-Allow-Origin") == "http://127.0.0.1:8094"

        st_evil, hdr_evil, _ = _http_json(f"{base}/health", headers={"Origin": "https://evil.example"})
        assert st_evil == 200
        assert "Access-Control-Allow-Origin" not in hdr_evil

        st_noauth, _, _ = _http_json(f"{base}/v1/models")
        assert st_noauth == 401
        st_badauth, _, _ = _http_json(f"{base}/v1/models", headers={"Authorization": "Bearer wrong-key"})
        assert st_badauth == 401
        st_okauth, _, _ = _http_json(f"{base}/v1/models", headers={"Authorization": f"Bearer {secret_key}"})
        assert st_okauth == 200

        auth_hdr = {"Authorization": f"Bearer {secret_key}"}
        # Oversized body -> 413
        st_big, _, _ = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "x" * 2048}]},
            headers=auth_hdr,
        )
        assert st_big == 413

        # Malformed JSON -> 400
        bad_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=b"{not-valid-json",
            method="POST",
            headers={"Content-Type": "application/json", **auth_hdr},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=10)
        assert exc_info.value.code == 400

        # Invalid messages & invalid temperature -> 400
        st_m0, _, _ = _http_json(
            f"{base}/v1/chat/completions", method="POST", payload={"messages": []}, headers=auth_hdr,
        )
        assert st_m0 == 400
        st_tbad, _, _ = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hi"}], "temperature": -1.0},
            headers=auth_hdr,
        )
        assert st_tbad == 400

        # Unknown route -> 404
        st_404, _, _ = _http_json(f"{base}/v1/nonexistent", headers=auth_hdr)
        assert st_404 == 404
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)

    # Path traversal & device guards
    with pytest.raises(ValueError, match="traversal"):
        s5._safe_child_path(tmp_path, "../escape.safetensors")
    with pytest.raises(ValueError, match="absolute"):
        s5._safe_child_path(tmp_path, str(tmp_path / "abs.safetensors"))
    with pytest.raises(ValueError, match="Unsupported device"):
        s5.resolve_server_device("tpu:0")
    assert s5.resolve_server_device("cpu") == torch.device("cpu")


def test_4_cli_self_test_and_bench_synthetic_json_contract(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `--self-test` (10b default, 1b, 100m, e8kv) and `--bench-synthetic` emit strict finite JSON receipts."""
    # Default (--kv-tier omitted -> 10b HelixTenBillionMemoryEngine)
    rc_def = s5.main(["--self-test", "--device", "cpu", "--json"])
    assert rc_def == 0
    rep_def = json.loads(capsys.readouterr().out)
    assert rep_def["ok"] is True
    assert rep_def["kv_mode"] == "fractal100m"
    assert rep_def["kv_tier"] == "10b"
    assert rep_def["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert rep_def["max_context_tokens"] == 10_737_418_240
    assert rep_def["consolidated_blocks"] >= 0
    assert rep_def["evicted_bytes"] >= 0
    assert rep_def["kv_pyramid"]["levels"] == 4
    assert rep_def["kv_pyramid"]["ram_bytes"] > 0
    assert rep_def["kv_pyramid"]["total_tokens_indexed"] > 0
    assert rep_def["kv_pyramid"]["consolidated_blocks"] == rep_def["consolidated_blocks"]
    assert rep_def["kv_pyramid"]["evicted_bytes"] == rep_def["evicted_bytes"]
    assert rep_def["kernel_dispatch"]["kv_ten_billion_10b"] > 0
    assert rep_def["kernel_dispatch"]["kv_billion_1b"] == 0
    assert rep_def["kernel_dispatch"]["kv_fractal100m"] == 0
    json.dumps(rep_def, allow_nan=False)

    # Explicit --kv-tier 1b (BillionTokenKVPyramid), --kv-tier 100m (FractalKV100M), and --kv-mode e8kv
    for cli_args, exp_mode, exp_tier, exp_engine, exp_ctx, exp_levels, exp_dispatch_key in (
        (["--kv-mode", "fractal100m", "--kv-tier", "1b"], "fractal100m", "1b", "BillionTokenKVPyramid", 1_000_000_000, 4, "kv_billion_1b"),
        (["--kv-mode", "fractal100m", "--kv-tier", "100m"], "fractal100m", "100m", "FractalKV100M", 100_000_000, 3, "kv_fractal100m"),
        (["--kv-mode", "e8kv"], "e8kv", "10b", "Blackwell4MHadamardCache", 4_000_000, 1, "kv_e8_flash_decode"),
    ):
        rc = s5.main(["--self-test", "--device", "cpu", *cli_args, "--json"])
        assert rc == 0
        rep = json.loads(capsys.readouterr().out)
        assert rep["ok"] is True
        assert rep["kv_mode"] == exp_mode
        assert rep["kv_tier"] == exp_tier
        assert rep["kv_engine"] == exp_engine
        assert rep["max_context_tokens"] == exp_ctx
        assert rep["consolidated_blocks"] == 0
        assert rep["evicted_bytes"] == 0
        assert rep["kv_pyramid"]["levels"] == exp_levels
        assert rep["kv_pyramid"]["ram_bytes"] > 0
        assert rep["kv_pyramid"]["total_tokens_indexed"] > 0
        assert rep["kernel_dispatch"][exp_dispatch_key] > 0
        assert rep["non_stream_tokens"] > 0
        assert rep["sse_chunks"] >= 2
        assert 0.0 <= rep["xnor_skip_fraction"] <= 1.0
        json.dumps(rep, allow_nan=False)

    # CLI rejects invalid --kv-tier cleanly
    with pytest.raises(SystemExit) as exc_bad_tier:
        s5.main(["--self-test", "--device", "cpu", "--kv-tier", "100b"])
    assert exc_bad_tier.value.code != 0
    capsys.readouterr()

    rc_b = s5.main(["--bench-synthetic", "--device", "cpu", "--kv-mode", "fractal100m", "--bench-tokens", "6", "--json"])
    assert rc_b == 0
    brep = json.loads(capsys.readouterr().out)
    assert brep["ok"] is True
    assert brep["kv_tier"] == "10b"
    assert brep["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert brep["max_context_tokens"] == 10_737_418_240
    assert brep["consolidated_blocks"] >= 0
    assert brep["evicted_bytes"] >= 0
    assert brep["kv_pyramid"]["levels"] == 4
    assert brep["kv_pyramid"]["consolidated_blocks"] == brep["consolidated_blocks"]
    assert brep["kv_pyramid"]["evicted_bytes"] == brep["evicted_bytes"]
    assert brep["direct_tok_per_s"] > 0.0
    assert brep["http_tok_per_s"] > 0.0
    assert 0.0 <= brep["xnor_skip_fraction"] <= 1.0
    assert brep["kv_resident_bytes"] > 0
    assert brep["kernel_dispatch"]["kv_ten_billion_10b"] > 0
    assert brep["kernel_dispatch"]["kv_billion_1b"] == 0
    assert brep["kernel_dispatch"]["triton_fused_tans_e8_gemv"] > 0
    assert brep["kernel_dispatch"]["xnor_shortlist_lm_head"] > 0
    json.dumps(brep, allow_nan=False)


def test_5_kv_tier_10b_default_vs_1b_and_100m_explicit_endpoints_and_engine_selection(tmp_path: Path) -> None:
    """Verify all three tiers (`10b` default, `1b`, `100m`) plus invalid tier rejection end-to-end."""
    ckpt_dir = s5.build_synthetic_compressed_checkpoint(
        tmp_path / "ckpt_tiers",
        num_layers=2,
        num_experts=8,
        d_model=64,
        h_inter=64,
        vocab_size=264,
        cold_e8_mode="e8_1bit",
        include_ple=False,
        device="cpu",
        seed=2029,
    )

    # 10b tier (default -> HelixTenBillionMemoryEngine)
    rt_10b = s5.CompressedModelRuntime(ckpt_dir, device="cpu", nvme_dir=tmp_path / "nvme_10b", verify_checkpoint=True)
    assert rt_10b.kv_tier == "10b"
    assert rt_10b.kv_engine == "HelixTenBillionMemoryEngine"
    assert rt_10b.max_context_tokens == 10_737_418_240
    h10b = rt_10b.health_payload()
    m10b = rt_10b.models_payload()["data"][0]
    assert h10b["kv_tier"] == "10b"
    assert h10b["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert h10b["max_context_tokens"] == 10_737_418_240
    assert h10b["consolidated_blocks"] == 0
    assert h10b["evicted_bytes"] == 0
    assert h10b["kv_pyramid"]["levels"] == 4
    assert m10b["kv_tier"] == "10b"
    assert m10b["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert m10b["max_context_tokens"] == 10_737_418_240
    assert m10b["consolidated_blocks"] == 0
    assert m10b["evicted_bytes"] == 0
    assert m10b["helix"]["kv_pyramid"]["levels"] == 4

    res_10b = rt_10b.generate("Ten-billion-token memory engine check.", max_tokens=4, temperature=0.0, seed=7)
    assert res_10b.kv_tier == "10b"
    assert res_10b.kv_engine == "HelixTenBillionMemoryEngine"
    assert res_10b.max_context_tokens == 10_737_418_240
    assert res_10b.consolidated_blocks >= 0
    assert res_10b.evicted_bytes >= 0
    assert res_10b.kv_pyramid["levels"] == 4
    assert res_10b.kv_pyramid["ram_bytes"] > 0
    assert res_10b.kv_pyramid["total_tokens_indexed"] >= res_10b.prompt_tokens
    assert res_10b.kernel_dispatch["kv_ten_billion_10b"] == 2 * res_10b.completion_tokens
    assert res_10b.kernel_dispatch["kv_billion_1b"] == 0
    assert res_10b.kernel_dispatch["kv_fractal100m"] == 0

    # 1b tier (explicit -> BillionTokenKVPyramid)
    rt_1b = s5.CompressedModelRuntime(
        ckpt_dir, device="cpu", kv_mode="fractal100m", kv_tier="1b", nvme_dir=tmp_path / "nvme_1b", verify_checkpoint=True,
    )
    assert rt_1b.kv_tier == "1b"
    assert rt_1b.kv_engine == "BillionTokenKVPyramid"
    assert rt_1b.max_context_tokens == 1_000_000_000
    res_1b = rt_1b.generate("Billion-token pyramid check.", max_tokens=4, temperature=0.0, seed=7)
    assert res_1b.kv_tier == "1b"
    assert res_1b.kv_engine == "BillionTokenKVPyramid"
    assert res_1b.max_context_tokens == 1_000_000_000
    assert res_1b.consolidated_blocks == 0
    assert res_1b.evicted_bytes == 0
    assert res_1b.kv_pyramid["levels"] == 4
    assert res_1b.kv_pyramid["ram_bytes"] > 0
    assert res_1b.kv_pyramid["total_tokens_indexed"] >= res_1b.prompt_tokens
    assert res_1b.kernel_dispatch["kv_billion_1b"] == 2 * res_1b.completion_tokens
    assert res_1b.kernel_dispatch["kv_ten_billion_10b"] == 0
    assert res_1b.kernel_dispatch["kv_fractal100m"] == 0

    # 100m tier (explicit -> FractalKV100M)
    rt_100m = s5.CompressedModelRuntime(
        ckpt_dir, device="cpu", kv_mode="fractal100m", kv_tier="100m", nvme_dir=tmp_path / "nvme_100m", verify_checkpoint=True,
    )
    h100 = rt_100m.health_payload()
    m100 = rt_100m.models_payload()["data"][0]
    assert h100["kv_tier"] == "100m"
    assert h100["kv_engine"] == "FractalKV100M"
    assert h100["max_context_tokens"] == 100_000_000
    assert h100["consolidated_blocks"] == 0
    assert h100["evicted_bytes"] == 0
    assert h100["kv_pyramid"]["levels"] == 3
    assert m100["kv_tier"] == "100m"
    assert m100["kv_engine"] == "FractalKV100M"
    assert m100["max_context_tokens"] == 100_000_000
    assert m100["helix"]["kv_pyramid"]["levels"] == 3

    res_100m = rt_100m.generate("100M fractal pyramid check.", max_tokens=4, temperature=0.0, seed=7)
    assert res_100m.kv_tier == "100m"
    assert res_100m.kv_engine == "FractalKV100M"
    assert res_100m.max_context_tokens == 100_000_000
    assert res_100m.consolidated_blocks == 0
    assert res_100m.evicted_bytes == 0
    assert res_100m.kv_pyramid["levels"] == 3
    assert res_100m.kv_pyramid["ram_bytes"] > 0
    assert res_100m.kv_pyramid["total_tokens_indexed"] >= res_100m.prompt_tokens
    assert res_100m.kernel_dispatch["kv_fractal100m"] == 2 * res_100m.completion_tokens
    assert res_100m.kernel_dispatch["kv_ten_billion_10b"] == 0
    assert res_100m.kernel_dispatch["kv_billion_1b"] == 0

    h100_after = rt_100m.health_payload()
    assert h100_after["kv_pyramid"]["ram_bytes"] > 0
    assert h100_after["kv_pyramid"]["total_tokens_indexed"] >= res_100m.prompt_tokens

    # Reject invalid kv_tier cleanly
    for bad_tier in ("100b", "invalid", "4m"):
        with pytest.raises(ValueError, match="Unsupported kv_tier"):
            s5.CompressedModelRuntime(ckpt_dir, device="cpu", kv_tier=bad_tier, verify_checkpoint=True)


def test_6_ten_billion_session_live_cold_wavelet_and_spin8_consolidation_telemetry(tmp_path: Path) -> None:
    """Verify `LayerKVCacheSession` (`10b`) runs live `HelixTenBillionMemoryEngine` cold pages + `Spin(8)` consolidation."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    with s5.LayerKVCacheSession(
        num_layers=2,
        kv_mode="fractal100m",
        kv_tier="10b",
        num_q_heads=4,
        num_kv_heads=2,
        head_dim=32,
        device=torch.device("cpu"),
        nvme_dir=tmp_path / "nvme_10b_live",
    ) as sess:
        assert sess.kv_engine == "HelixTenBillionMemoryEngine"
        assert sess.max_context_tokens == 10_737_418_240
        assert sess.levels == 4
        assert len(sess.caches) == 2
        assert all(isinstance(c, HelixTenBillionMemoryEngine) for c in sess.caches)

        # Ingest 256 tokens per layer -> compresses 4 cold 64-token wavelet pages to checksummed NVMe
        k_seq = torch.randn((2, 256, 32), generator=g, dtype=torch.float32) * 0.25
        v_seq = torch.randn((2, 256, 32), generator=g, dtype=torch.float32) * 0.25
        q_vec = torch.randn((4, 32), generator=g, dtype=torch.float32) * 0.25
        for li in range(2):
            out, tel = sess.append_and_attend(li, q_vec, k_seq, v_seq, force_torch=True)
            assert tuple(out.shape) == (4, 32)
            assert tel["kv_tier"] == "10b"
            assert tel["kv_engine"] == "HelixTenBillionMemoryEngine"
            assert tel["max_context_tokens"] == 10_737_418_240
            assert sess.caches[li].num_l2_blocks == 4

        # Trigger live Spin(8) sleep consolidation on cold page 0 of layer 0 and verify session telemetry reflects it
        eng0: HelixTenBillionMemoryEngine = sess.caches[0]
        eng0.record_cold_page_access(
            0,
            torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32),
            keys=k_seq[:, :1, :],
            values=v_seq[:, :1, :],
            session_id="wave20d",
        )
        rep = eng0.sleep_consolidate([0], session_id="wave20d", evict_on_commit=True)
        assert rep.accepted is True
        assert sess.consolidated_blocks() == 1
        assert sess.evicted_bytes() > 0
        summary = sess.telemetry_summary()
        assert summary["levels"] == 4
        assert summary["ram_bytes"] > 0
        assert summary["total_tokens_indexed"] == 256
        assert summary["consolidated_blocks"] == 1
        assert summary["evicted_bytes"] == sess.evicted_bytes()

    # Strict LF and zero unregistered HELIX_* tokens on Wave 20D server & test files
    repo_root = Path(__file__).resolve().parents[1]
    registered = {entry["env"] for entry in settings.REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")
    for rel in ("scripts/serve_compressed_5090.py", "tests/test_serve_compressed_5090.py"):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"
        unreg = sorted({tok for tok in pat.findall(raw.decode("utf-8")) if tok not in registered})
        assert unreg == [], f"Unregistered HELIX_* tokens in {rel}: {unreg}"


def test_7_native_qwen4_checkpoint_auto_detection_discrimination() -> None:
    """Verify `_is_native_qwen4_checkpoint` matches real Qwen4 hybrid configs and preserves synthetic fallback."""
    assert s5._is_native_qwen4_checkpoint({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_value_heads": 32,
            "hc_count": 4,
        },
    }) is True
    assert s5._is_native_qwen4_checkpoint({
        "model_type": "qwen4_moe_text",
        "layer_types": ["linear_attention", "indexed_attention"],
        "linear_num_value_heads": 4,
    }) is True
    # Synthetic minimal GQA checkpoint from `build_synthetic_compressed_checkpoint` must stay on generic path
    assert s5._is_native_qwen4_checkpoint({
        "model_type": "qwen4_moe",
        "num_hidden_layers": 2,
        "hidden_size": 64,
    }) is False
    assert s5._is_native_qwen4_checkpoint({"model_type": "llama", "layer_types": ["full_attention"]}) is False
    assert s5._is_native_qwen4_checkpoint({}) is False


def _http_sse_chat(url: str, payload: dict[str, Any]) -> tuple[str, str, str | None, dict[str, Any] | None, dict[str, Any] | None, bool]:
    """Send streaming SSE POST /v1/chat/completions and return `(reasoning, content, finish_reason, usage, tel, saw_done)`."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    tel: dict[str, Any] | None = None
    saw_done = False
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert "text/event-stream" in str(resp.headers.get("Content-Type", ""))
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            assert chunk["object"] == "chat.completion.chunk"
            choice = chunk["choices"][0]
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            if "usage" in chunk:
                usage = chunk["usage"]
            if "helix_telemetry" in chunk:
                tel = chunk["helix_telemetry"]
    return "".join(reasoning_parts), "".join(content_parts), finish_reason, usage, tel, saw_done


class _MockNativeTokenizer:
    vocab_size = 248320
    backend = "mock_tiktoken"
    eos_token_id = 2
    bos_token_id = 1

    def format_chat(
        self,
        messages: Any,
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        body = "".join(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            body += "<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return body

    def encode(self, text: str) -> list[int]:
        return [3 + (b % 200) for b in text.encode("utf-8")] or [1]

    def decode(self, token_ids: Any, *, skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in token_ids)


class _MockNativeResult:
    def __init__(self, raw_text: str, token_ids: list[int], prompt_tokens: int = 16, finish_reason: str = "stop") -> None:
        self.raw_text = raw_text
        self.token_ids = list(token_ids)
        self.prompt_tokens = int(prompt_tokens)
        self.completion_tokens = len(token_ids)
        self.finish_reason = finish_reason
        self.elapsed_ms = 12.5
        self.tok_per_s = 80.0
        self.decode_tok_per_s = 85.0
        self.prefill_ms = 2.5
        self.decode_ms = 10.0
        self.expert_dispatch = {"hero_nvfp4_svd": 4, "warm_e8": 4, "cold_tans_e8_fused": 4}
        self.ple_telemetry = {"lookup_calls": len(token_ids)}
        self.deltanet_fused_steps = len(token_ids)


def _make_stub_runtime(mock_native: Any, model_id: str = "qwen4-35b-a3b-e8-mock") -> s5.CompressedModelRuntime:
    """Construct a lightweight CPU-only `CompressedModelRuntime` wired to a mock native backend."""
    rt = object.__new__(s5.CompressedModelRuntime)
    rt.model_dir = Path(".").resolve()
    rt.device = torch.device("cpu")
    rt.force_torch = True
    rt.kv_mode = "fractal100m"
    rt.kv_tier = "10b"
    rt.kv_engine = "HelixTenBillionMemoryEngine"
    rt.max_context_tokens = 10_000_000_000
    rt.kv_levels = 4
    rt._active_kv_session = None
    rt.kv_last_ram_bytes = 0
    rt.kv_total_tokens_indexed = 0
    rt.kv_consolidated_blocks = 0
    rt.kv_evicted_bytes = 0
    rt.nvme_dir = None
    rt.shortlist_fraction = 0.04
    rt.use_adaptive_router = False
    rt._lock = threading.Lock()
    rt.created_ts = 1_700_000_000
    rt.requests_served = 0
    rt.tokens_generated = 0
    rt.kernel_dispatch_totals = {
        "nvfp4_lorc": 0,
        "triton_fwht_e8_gemv": 0,
        "triton_fused_tans_e8_gemv": 0,
        "tans_decode_to_e8_gemv": 0,
        "bitnet158_lut243": 0,
        "leech24_tans": 0,
        "cross_expert_motif": 0,
        "xnor_shortlist_lm_head": 0,
        "ple_e8_tans_lookup": 0,
        "deltanet_triton_fused": 0,
        "kv_ten_billion_10b": 0,
        "kv_billion_1b": 0,
        "kv_fractal100m": 0,
        "kv_e8_flash_decode": 0,
    }
    rt.model_id = model_id
    rt._native_qwen4 = mock_native
    rt.runtime_backend = "native_qwen4_e8"
    rt._native_num_layers = 40
    rt._native_ple_shards = 128
    rt.d_model = 2048
    rt.vocab_size = 248320
    rt.top_k = 8
    rt.kv_head_dim = 256
    rt.kv_num_q_heads = 16
    rt.kv_num_kv_heads = 2
    rt.omni = None
    rt.tokenizer = s5._NativeQwen4TokenizerBridge(mock_native.tokenizer)  # type: ignore[assignment]
    rt.resident_weights_bytes = 1024 * 1024
    rt.layers = []
    rt.ple_tables = {}
    return rt


def test_8_think_stream_splitter_prompt_opened_inline_split_chunks_and_passthrough() -> None:
    """Verify `ThinkStreamSplitter` across Case A (prompt-opened), Case B (inline), split chunks & passthrough."""
    # Case A: prompt already ended with `<think>\n` (`in_think=True`)
    sp_a = s5.ThinkStreamSplitter(in_think=True)
    r_acc: list[str] = []
    c_acc: list[str] = []
    for ch in ("Step 1: 2 + 2 = 4.\n", "Done thinking.</th", "ink>\n", "\nThe answer is 4."):
        r_d, c_d = sp_a.feed(ch)
        r_acc.append(r_d)
        c_acc.append(c_d)
    r_f, c_f = sp_a.flush()
    r_acc.append(r_f)
    c_acc.append(c_f)
    assert "".join(r_acc) == "Step 1: 2 + 2 = 4.\nDone thinking."
    assert "".join(c_acc) == "The answer is 4."
    assert sp_a.in_think is False
    assert sp_a.think_closed is True
    assert "<think>" not in "".join(c_acc) and "</think>" not in "".join(c_acc)
    assert "<think>" not in "".join(r_acc) and "</think>" not in "".join(r_acc)

    # Case A edge: redundant leading `<think>\n` right after prompt-opened `<think>\n`
    r_red, c_red = s5.ThinkStreamSplitter.split_text("<think>\nChecking math.</think>\n\n42", in_think=True)
    assert r_red == "Checking math."
    assert c_red == "42"

    # Case A edge: immediate `</think>` (empty reasoning) split 1 char at a time
    sp_empty = s5.ThinkStreamSplitter(in_think=True)
    re_parts, ce_parts = [], []
    for ch in "</think>\n\nDirect answer.":
        rd, cd = sp_empty.feed(ch)
        re_parts.append(rd)
        ce_parts.append(cd)
    rf, cf = sp_empty.flush()
    re_parts.append(rf)
    ce_parts.append(cf)
    assert "".join(re_parts) == ""
    assert "".join(ce_parts) == "Direct answer."

    # Case B: inline `<think>...</think>` with split-chunk tags (`"<th"` + `"ink>"`, `"</t"` + `"hink>"`)
    sp_b = s5.ThinkStreamSplitter(in_think=False)
    rb, cb = [], []
    chunks_b = ["<th", "ink>\nLet me ", "verify ", "1+1=2.", "</t", "hink>\n\n", "Result: 2"]
    for ch in chunks_b:
        rd, cd = sp_b.feed(ch)
        rb.append(rd)
        cb.append(cd)
    rf, cf = sp_b.flush()
    rb.append(rf)
    cb.append(cf)
    assert "".join(rb) == "Let me verify 1+1=2."
    assert "".join(cb) == "Result: 2"

    # Case B: 1-character-at-a-time streaming parity across multiple `<think>` blocks + math `<` symbols
    tricky = "Intro < 5 <think>a < b</think> mid <THINK>c > d</THINK> end <"
    sp_char = s5.ThinkStreamSplitter(in_think=False)
    rc, cc = [], []
    for ch in tricky:
        rd, cd = sp_char.feed(ch)
        rc.append(rd)
        cc.append(cd)
    rf, cf = sp_char.flush()
    rc.append(rf)
    cc.append(cf)
    r_whole, c_whole = s5.ThinkStreamSplitter.split_text(tricky, in_think=False)
    assert "".join(rc) == r_whole == "a < bc > d"
    assert "".join(cc) == c_whole == "Intro < 5  mid  end <"

    # No-think passthrough with false-alarm `<thi` prefix (`<this>`) & math operators
    plain = "Check x < y, <this> tag, and <div>block</div>."
    sp_plain = s5.ThinkStreamSplitter(in_think=False)
    rp, cp = [], []
    for i in range(0, len(plain), 3):
        rd, cd = sp_plain.feed(plain[i : i + 3])
        rp.append(rd)
        cp.append(cd)
    rf, cf = sp_plain.flush()
    rp.append(rf)
    cp.append(cf)
    assert "".join(rp) == ""
    assert "".join(cp) == plain


def test_9_http_chat_completions_think_separation_sse_non_sse_and_repetition_penalty() -> None:
    """Verify SSE + non-SSE `reasoning_content`/`content` separation and `inspect.signature` `repetition_penalty` forwarding."""
    recorded_calls: list[dict[str, Any]] = []

    class _MockQwen4WithRepPen:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}
            self.chunks_for_think: list[str] = ["Analyze 2+2=4.\n", "Verify cleanly.</th", "ink>\n\n", "Final answer: 4."]
            self.chunks_for_no_think: list[str] = ["<thi", "nk>\nHidden plan", "</t", "hink>\n\n", "Visible answer: 42."]

        def stream_generate_chat(
            self,
            messages: Any,
            *,
            max_new_tokens: int = 128,
            temperature: float = 0.0,
            top_p: float = 0.95,
            top_k: int = 20,
            enable_thinking: bool = False,
            stop: Any = None,
            seed: int = 2026,
            repetition_penalty: float = 1.0,
        ) -> Any:
            recorded_calls.append({
                "enable_thinking": enable_thinking,
                "temperature": temperature,
                "repetition_penalty": repetition_penalty,
            })
            chunks = self.chunks_for_think if enable_thinking else self.chunks_for_no_think
            tok_ids = list(range(10, 10 + len(chunks)))
            for tid, ch in zip(tok_ids, chunks):
                yield {"type": "delta", "text": ch, "token_id": tid}
            yield {"type": "done", "result": _MockNativeResult("".join(chunks), tok_ids)}

    mock_native = _MockQwen4WithRepPen()
    rt = _make_stub_runtime(mock_native)
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Case A (prompt-opened `<think>\n` via reasoning_effort="high", temperature=0.7 -> rep_pen=1.08)
        payload_a = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 64,
            "temperature": 0.7,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        }
        st_a, _, resp_a = _http_json(f"{base}/v1/chat/completions", method="POST", payload=payload_a)
        assert st_a == 200
        msg_a = resp_a["choices"][0]["message"]
        assert msg_a["reasoning_content"] == "Analyze 2+2=4.\nVerify cleanly."
        assert msg_a["content"] == "Final answer: 4."
        assert recorded_calls[-1]["enable_thinking"] is True
        assert recorded_calls[-1]["repetition_penalty"] == pytest.approx(1.08)

        # Case A SSE parity
        sse_r_a, sse_c_a, fin_a, _, _, done_a = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(payload_a, stream=True, stream_options={"include_usage": True}),
        )
        assert done_a is True and fin_a == "stop"
        assert sse_r_a == msg_a["reasoning_content"]
        assert sse_c_a == msg_a["content"]

        # 2. Case B (inline `<think>...</think>` split across chunks with enable_thinking=False, greedy -> rep_pen=1.05)
        payload_b = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Answer?"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        st_b, _, resp_b = _http_json(f"{base}/v1/chat/completions", method="POST", payload=payload_b)
        assert st_b == 200
        msg_b = resp_b["choices"][0]["message"]
        assert msg_b["reasoning_content"] == "Hidden plan"
        assert msg_b["content"] == "Visible answer: 42."
        assert recorded_calls[-1]["enable_thinking"] is False
        assert recorded_calls[-1]["repetition_penalty"] == pytest.approx(1.05)

        sse_r_b, sse_c_b, fin_b, _, _, done_b = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(payload_b, stream=True),
        )
        assert done_b is True and fin_b == "stop"
        assert sse_r_b == "Hidden plan"
        assert sse_c_b == "Visible answer: 42."

        # 3. No-think passthrough + explicit repetition_penalty override
        mock_native.chunks_for_no_think = ["Plain ", "response ", "with 2 < 3."]
        payload_c = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 32,
            "temperature": 0.5,
            "repetition_penalty": 1.15,
        }
        st_c, _, resp_c = _http_json(f"{base}/v1/chat/completions", method="POST", payload=payload_c)
        assert st_c == 200
        assert resp_c["choices"][0]["message"]["reasoning_content"] is None
        assert resp_c["choices"][0]["message"]["content"] == "Plain response with 2 < 3."
        assert recorded_calls[-1]["repetition_penalty"] == pytest.approx(1.15)

        sse_r_c, sse_c_c, fin_c, _, _, done_c = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(payload_c, stream=True),
        )
        assert done_c is True and fin_c == "stop"
        assert sse_r_c == ""
        assert sse_c_c == "Plain response with 2 < 3."

        # Invalid repetition_penalty -> 400
        st_bad_rp, _, _ = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "Hi"}], "repetition_penalty": 0.0},
        )
        assert st_bad_rp == 400

        # 4. Legacy native runtime WITHOUT `repetition_penalty` kwarg works cleanly via `inspect.signature`!
        class _MockLegacyQwen4NoRepPen:
            def __init__(self) -> None:
                self.tokenizer = _MockNativeTokenizer()
                self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

            def stream_generate_chat(
                self,
                messages: Any,
                *,
                max_new_tokens: int = 128,
                temperature: float = 0.0,
                top_p: float = 0.95,
                top_k: int = 20,
                enable_thinking: bool = False,
                stop: Any = None,
                seed: int = 2026,
            ) -> Any:
                chunks = ["Legacy ", "OK!"]
                for idx, ch in enumerate(chunks):
                    yield {"type": "delta", "text": ch, "token_id": 20 + idx}
                yield {"type": "done", "result": _MockNativeResult("Legacy OK!", [20, 21])}

        rt._native_qwen4 = _MockLegacyQwen4NoRepPen()
        st_leg, _, resp_leg = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "Legacy check"}], "temperature": 0.6},
        )
        assert st_leg == 200
        assert resp_leg["choices"][0]["message"]["content"] == "Legacy OK!"
        assert resp_leg["choices"][0]["message"]["reasoning_content"] is None
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_10_repetition_loop_guard_thinking_loop_repro_and_legitimate_long_text() -> None:
    """Verify `RepetitionLoopGuard` catches exact 30x thinking-loop repro while passing legitimate long text."""
    # 1. Exact user repro: `"Let me be honest and clear..."` looping 30x inside thinking (streamed token-by-token!)
    loop_unit = "Let me be honest and clear about what I can actually verify right now.\n"
    full_30x = "Thinking about the user's question.\n" + (loop_unit * 30)
    guard_tok = s5.RepetitionLoopGuard()
    consumed = 0
    for i in range(0, len(full_30x), 4):
        piece = full_30x[i : i + 4]
        consumed += len(piece)
        if guard_tok.feed(piece):
            break
    assert guard_tok.triggered is True
    assert guard_tok.repeat_count >= 3
    # Caught right on repeat #3 (~250 chars), NOT after 30x (~2,160 chars)!
    assert consumed < len("Thinking about the user's question.\n") + (len(loop_unit) * 4)

    # 2. Non-adjacent repeated thinking block separated by short filler transitions
    guard_nonadj = s5.RepetitionLoopGuard()
    nonadj_chunks = [
        "Wait, let me be honest and clear about what I can actually verify here. ",
        "Hmm, let me double check. ",
        "Actually, let me be honest and clear about what I can actually verify here. ",
        "Hold on, one more check. ",
        "Really, let me be honest and clear about what I can actually verify here. ",
    ]
    hit_nonadj = any(guard_nonadj.feed(c) for c in nonadj_chunks)
    assert hit_nonadj is True
    assert guard_nonadj.triggered is True

    # 3. Short-word 10-word n-gram loop (< 48 chars per block, >= 10 words repeating 3x)
    short_10w = "i do not know if it is a bad idea "  # 34 chars (< 48), 10 words!
    assert len(short_10w) < 48
    guard_words = s5.RepetitionLoopGuard()
    hit_words = False
    for rep_i in range(5):
        for tok in short_10w.split(" "):
            if tok and guard_words.feed(tok + " "):
                hit_words = True
                break
        if hit_words:
            break
    assert hit_words is True
    assert guard_words.reason == "word_ngram_repeat"

    # 4. Runaway pure-symbol & whitespace loops caught cleanly
    guard_sym = s5.RepetitionLoopGuard()
    assert guard_sym.feed("!!!" * 80) is True
    assert guard_sym.reason == "symbol_runaway"

    guard_ws = s5.RepetitionLoopGuard()
    assert guard_ws.feed("\n" * 140) is True
    assert guard_ws.reason == "whitespace_runaway"

    # 5. Legitimate long non-looping text (diverse prose, repeated short phrases, 2x quote, 3 markdown dividers) passes untouched!
    guard_clean = s5.RepetitionLoopGuard()
    repeated_short_term = "RTX 5090 Blackwell GPU"  # < 48 chars & < 10 words
    quoted_twice = "Lattice quantization packs eight coordinates into a single Voronoi cell."  # > 48 chars, appears ONLY 2x!
    topics = [
        ("Memory bandwidth", "coalesced register tiling cuts HBM traffic dramatically during single-token decode"),
        ("Fast Walsh-Hadamard transform", "random sign flips equalize outlier magnitudes across hidden channels"),
        ("Gosset E8 lattice", "nearest-point Babai rounding finds optimal eight-dimensional codewords in nanoseconds"),
        ("Tabled asymmetric numeral systems", "warp-parallel 32-lane decoding streams compressed weights straight into registers"),
        ("Gated DeltaNet recurrence", "fused Triton causal convolutions update recurrent state without Python syncs"),
        ("Sparse mixture of experts", "top-k routing activates hero, warm, and cold tiers proportionally to token entropy"),
        ("Per-layer n-gram embeddings", "random-access chunk lookups pull only active rows from host memory"),
        ("Wavelet KV pyramids", "hierarchical db4 compression archives distant context pages onto NVMe storage"),
        ("Spin-8 consolidation", "periodic sleep passes merge frequently queried pages into compact representations"),
        ("XNOR shortlist scoring", "one-bit popcount filtering eliminates ninety-six percent of vocabulary rows early"),
        ("OpenAI streaming transport", "server-sent events separate internal reasoning deltas from visible assistant text"),
        ("Sampling calibration", "moderate repetition penalties prevent greedy trajectories from stalling in cycles"),
    ]
    paragraphs = []
    for idx, (title, detail) in enumerate(topics, start=1):
        paragraphs.append(
            f"{idx}. {title} ({repeated_short_term}): {detail.capitalize()}. "
            f"Benchmark run #{idx * 11} confirmed stable latency at {42.5 + idx * 1.7:.1f} tok/s "
            f"with zero numerical drift across {idx * 512} evaluated context positions."
        )
        if idx in (3, 10):
            paragraphs.append(quoted_twice)
        if idx in (4, 8, 12):
            paragraphs.append("-" * 64)
    long_clean_text = "\n\n".join(paragraphs)
    assert len(long_clean_text) > 2500
    for i in range(0, len(long_clean_text), 5):
        assert guard_clean.feed(long_clean_text[i : i + 5]) is False
    assert guard_clean.triggered is False


def test_11_http_chat_repetition_loop_recovery_and_content_loop_stop() -> None:
    """Verify live HTTP SSE & non-SSE thinking-loop recovery (`enable_thinking=False`) and content-loop clean stop."""
    loop_sentence = "Let me be honest and clear about what I can actually verify right now.\n"
    state: dict[str, Any] = {"think_chunks_yielded": 0, "content_chunks_yielded": 0, "recovery_calls": 0}

    class _MockLoopingQwen4:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}
            self.mode = "think_loop"

        def stream_generate_chat(
            self,
            messages: Any,
            *,
            max_new_tokens: int = 128,
            temperature: float = 0.0,
            top_p: float = 0.95,
            top_k: int = 20,
            enable_thinking: bool = False,
            stop: Any = None,
            seed: int = 2026,
            repetition_penalty: float = 1.0,
        ) -> Any:
            if self.mode == "think_loop":
                if enable_thinking:
                    # Stuck inside prompt-opened `<think>\n`, looping 30x without ever emitting `</think>`!
                    for rep_idx in range(30):
                        for off in range(0, len(loop_sentence), 8):
                            state["think_chunks_yielded"] += 1
                            yield {"type": "delta", "text": loop_sentence[off : off + 8], "token_id": 100 + rep_idx}
                    yield {"type": "done", "result": _MockNativeResult(loop_sentence * 30, [100] * 30, finish_reason="length")}
                else:
                    # Clean non-thinking recovery pass!
                    state["recovery_calls"] += 1
                    ans = "Here is the crisp direct answer: 4."
                    toks = [201, 202, 203]
                    for tid, part in zip(toks, ["Here is the crisp ", "direct answer: ", "4."]):
                        yield {"type": "delta", "text": part, "token_id": tid}
                    yield {"type": "done", "result": _MockNativeResult(ans, toks, finish_reason="stop")}
            elif self.mode == "content_loop":
                for rep_idx in range(30):
                    for off in range(0, len(loop_sentence), 8):
                        state["content_chunks_yielded"] += 1
                        yield {"type": "delta", "text": loop_sentence[off : off + 8], "token_id": 300 + rep_idx}
                yield {"type": "done", "result": _MockNativeResult(loop_sentence * 30, [300] * 30, finish_reason="length")}
            else:
                yield {"type": "delta", "text": "Healthy follow-up reply.", "token_id": 401}
                yield {"type": "done", "result": _MockNativeResult("Healthy follow-up reply.", [401], finish_reason="stop")}

    mock_loop = _MockLoopingQwen4()
    rt = _make_stub_runtime(mock_loop)
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Thinking-loop recovery (non-SSE)
        think_req = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 512,
            "temperature": 0.6,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        st_1, _, resp_1 = _http_json(f"{base}/v1/chat/completions", method="POST", payload=think_req)
        assert st_1 == 200
        assert resp_1["choices"][0]["finish_reason"] == "stop"
        assert resp_1["choices"][0]["message"]["content"] == "Here is the crisp direct answer: 4."
        assert resp_1["choices"][0]["message"]["reasoning_content"]
        assert resp_1["choices"][0]["message"]["reasoning_content"].count("Let me be honest and clear") <= 3
        assert resp_1["helix_telemetry"]["repetition_loop_detected"] is True
        assert resp_1["helix_telemetry"]["repetition_loop_recovered"] is True
        assert state["recovery_calls"] == 1
        assert state["think_chunks_yielded"] < 40  # stopped around repeat #3, nowhere near 30x (~270 chunks)!

        # 2. Thinking-loop recovery (SSE streaming!)
        state["think_chunks_yielded"] = 0
        sse_r, sse_c, sse_fin, sse_usage, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(think_req, stream=True, stream_options={"include_usage": True}),
        )
        assert saw_done is True
        assert sse_fin == "stop"
        assert sse_c == "Here is the crisp direct answer: 4."
        assert sse_r and sse_r.count("Let me be honest and clear") <= 3
        assert sse_tel is not None
        assert sse_tel["repetition_loop_detected"] is True
        assert sse_tel["repetition_loop_recovered"] is True
        assert sse_usage is not None and sse_usage["completion_tokens"] > 0
        assert state["recovery_calls"] == 2
        assert state["think_chunks_yielded"] < 40

        # 3. Content-loop stop (non-SSE + SSE, no duplicate repeats emitted!)
        mock_loop.mode = "content_loop"
        content_req = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Write something."}],
            "max_tokens": 512,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        st_2, _, resp_2 = _http_json(f"{base}/v1/chat/completions", method="POST", payload=content_req)
        assert st_2 == 200
        assert resp_2["choices"][0]["finish_reason"] == "stop"
        assert resp_2["choices"][0]["message"]["reasoning_content"] is None
        assert resp_2["choices"][0]["message"]["content"].count("Let me be honest and clear") <= 3
        assert resp_2["helix_telemetry"]["repetition_loop_detected"] is True
        assert resp_2["helix_telemetry"]["repetition_loop_recovered"] is False
        assert state["content_chunks_yielded"] < 40

        state["content_chunks_yielded"] = 0
        sse_r2, sse_c2, sse_fin2, _, sse_tel2, saw_done2 = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(content_req, stream=True),
        )
        assert saw_done2 is True
        assert sse_fin2 == "stop"
        assert sse_r2 == ""
        assert sse_c2.count("Let me be honest and clear") <= 3
        assert sse_tel2 is not None and sse_tel2["repetition_loop_detected"] is True
        assert sse_tel2["repetition_loop_recovered"] is False
        assert state["content_chunks_yielded"] < 40

        # 4. Follow-up request proves `self._lock` was cleanly released after early stop & recovery!
        mock_loop.mode = "healthy"
        st_3, _, resp_3 = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"model": rt.model_id, "messages": [{"role": "user", "content": "Still alive?"}]},
        )
        assert st_3 == 200
        assert resp_3["choices"][0]["message"]["content"] == "Healthy follow-up reply."
        assert resp_3["helix_telemetry"]["repetition_loop_detected"] is False
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_12_structural_special_token_decode_reasoning_effort_prefix_cache_and_critic_telemetry(tmp_path: Path) -> None:
    """Verify Fix #1 structural token preservation in `LocalTokenizerAdapter`, `reasoning_effort` forwarding, & prefix-cache/critic telemetry."""
    import base64

    # 1. Verify `LocalTokenizerAdapter` keeps structural tokens (<think>, </think>, <tool_call>, </tool_call>) & FIM (`special=False`)!
    tok_dir = tmp_path / "tok_q4"
    tok_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"{base64.b64encode(bytes([b])).decode('ascii')} {b}" for b in range(256)]
    (tok_dir / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "added_tokens_decoder": {
                "256": {"content": "<|endoftext|>", "special": True},
                "257": {"content": "<|im_start|>", "special": True},
                "258": {"content": "<|im_end|>", "special": True},
                "259": {"content": "<think>", "special": True},
                "260": {"content": "</think>", "special": True},
                "261": {"content": "<tool_call>", "special": True},
                "262": {"content": "</tool_call>", "special": True},
                "263": {"content": "<|fim_middle|>", "special": False},
            },
        }),
        encoding="utf-8",
    )
    tok = s5.LocalTokenizerAdapter(tok_dir, vocab_size=268)
    if tok.backend == "tiktoken_qwen4":
        dec = tok.decode([257, 259, 65, 260, 261, 66, 262, 263, 258, 256])
        assert dec == "<think>A</think><tool_call>B</tool_call><|fim_middle|>"

    # 2. Verify `/health` + `/v1/chat/completions` (non-SSE & SSE) forward `reasoning_effort` & expose prefix-cache + critic telemetry!
    seen_calls: list[dict[str, Any]] = []

    class _MockPrefixNative:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}
            self.calls = 0

        def prefix_cache_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "hits": max(0, self.calls - 1),
                "misses": 1 if self.calls >= 1 else 0,
                "total_prefill_tokens_saved": 120 * max(0, self.calls - 1),
                "last_prefix_cache_hit_tokens": 120 if self.calls >= 2 else 0,
                "last_prefix_delta_tokens": 16 if self.calls >= 2 else 136,
                "last_prefill_ms": 1.2 if self.calls >= 2 else 18.5,
                "last_decode_tok_per_s": 92.4,
            }

        def self_critic_telemetry(self) -> dict[str, Any]:
            return {"enabled": True, "attached": True, "d_model": 2048, "attach_layer": 36, "steps": self.calls * 2}

        def stream_generate_chat(
            self,
            messages: Any,
            *,
            max_new_tokens: int = 128,
            temperature: float = 0.0,
            top_p: float = 0.95,
            top_k: int = 20,
            enable_thinking: bool = False,
            reasoning_effort: str | None = None,
            repetition_penalty: float = 1.0,
            stop: Any = None,
            seed: int = 2026,
        ) -> Any:
            self.calls += 1
            seen_calls.append({
                "enable_thinking": enable_thinking,
                "reasoning_effort": reasoning_effort,
                "repetition_penalty": repetition_penalty,
            })
            yield {"type": "delta", "text": "Fast ", "token_id": 11}
            yield {"type": "delta", "text": "reply.", "token_id": 12}
            res = _MockNativeResult("Fast reply.", [11, 12], prompt_tokens=136)
            res.prefix_cache_hit = self.calls >= 2
            res.prefix_cache_hit_tokens = 120 if self.calls >= 2 else 0
            res.prefix_delta_tokens = 16 if self.calls >= 2 else 136
            res.prefix_cache_tier = "hot" if self.calls >= 2 else "none"
            res.prefix_cache_lookup_ms = 0.08
            res.prefix_cache_restore_ms = 0.35 if self.calls >= 2 else 0.0
            res.prefill_ms = 1.2 if self.calls >= 2 else 18.5
            res.decode_tok_per_s = 92.4
            res.self_critic_telemetry = {"enabled": True, "steps": 2, "steered_steps": 0, "rewind_events": 0}
            yield {"type": "done", "result": res}

    mock_native = _MockPrefixNative()
    rt = _make_stub_runtime(mock_native)
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Turn 1 (miss) + Turn 2 (prefix hit!)
        body = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"reasoning_effort": "xhigh", "enable_thinking": False},
        }
        st1, _, r1 = _http_json(f"{base}/v1/chat/completions", method="POST", payload=body)
        assert st1 == 200
        assert seen_calls[-1]["reasoning_effort"] == "xhigh"
        assert r1["helix_telemetry"]["prefix_cache_hit"] is False
        assert r1["helix_telemetry"]["prefix_cache_hit_tokens"] == 0
        assert r1["helix_telemetry"]["prefix_delta_tokens"] == 136
        assert r1["helix_telemetry"]["self_critic"]["enabled"] is True

        st2, _, r2 = _http_json(f"{base}/v1/chat/completions", method="POST", payload=body)
        assert st2 == 200
        tel2 = r2["helix_telemetry"]
        assert tel2["prefix_cache_hit"] is True
        assert tel2["prefix_cache_hit_tokens"] == 120
        assert tel2["prefix_delta_tokens"] == 16
        assert tel2["prefill_ms"] == pytest.approx(1.2)
        assert tel2["decode_tok_per_s"] == pytest.approx(92.4)
        assert tel2["prefix_cache_tier"] == "hot"

        # SSE also exposes prefix_cache_hit_tokens / prefix_delta_tokens / prefill_ms / decode_tok_per_s!
        _, sse_c, _, _, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(body, stream=True),
        )
        assert saw_done is True and sse_c == "Fast reply."
        assert sse_tel is not None
        assert sse_tel["prefix_cache_hit"] is True
        assert sse_tel["prefix_cache_hit_tokens"] == 120
        assert sse_tel["prefix_delta_tokens"] == 16
        assert sse_tel["prefill_ms"] == pytest.approx(1.2)
        assert sse_tel["decode_tok_per_s"] == pytest.approx(92.4)

        # `/health` exposes full `prefix_cache` & `self_critic` telemetry!
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["prefix_cache"]["enabled"] is True
        assert health["prefix_cache"]["hits"] >= 2
        assert health["prefix_cache_hit_tokens"] == 120
        assert health["prefix_delta_tokens"] == 16
        assert health["prefill_ms"] == pytest.approx(1.2)
        assert health["decode_tok_per_s"] == pytest.approx(92.4)
        assert health["self_critic"]["enabled"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_13_wave30b_lookahead_spec_conformal_topk_and_hlx_kernel_telemetry() -> None:
    """Verify Wave 30B CLI flags (`--lookahead-spec`, `--lookahead-gamma`, `--conformal-topk-alpha`), `/health`, & `helix_telemetry`."""
    # 1. CLI flag defaults & overrides
    parser = s5.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.lookahead_spec is False
    assert defaults.lookahead_gamma == 4
    assert defaults.conformal_topk_alpha is None

    parsed = parser.parse_args([
        "--model-dir", "C:/dummy",
        "--lookahead-spec",
        "--lookahead-gamma", "6",
        "--conformal-topk-alpha", "0.005",
    ])
    assert parsed.lookahead_spec is True
    assert parsed.lookahead_gamma == 6
    assert parsed.conformal_topk_alpha == pytest.approx(0.005)

    # 2. `/health` & `/v1/chat/completions` (non-SSE + SSE) expose lookahead_speculation, conformal_routing, & hlx_native_kernels!
    class _MockWave30BNative:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def prefix_cache_telemetry(self) -> dict[str, Any]:
            return {"enabled": True, "hits": 1, "misses": 0, "total_prefill_tokens_saved": 64}

        def self_critic_telemetry(self) -> dict[str, Any]:
            return {"enabled": False, "attached": False}

        def lookahead_speculation_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "gamma": 4,
                "steps": 12,
                "draft_tokens": 48,
                "accepted_tokens": 22,
                "mean_accepted_per_step": 2.8333,
                "target_calls_saved": 22,
                "head_memory_bytes": 491520,
                "online_updates": 64,
            }

        def conformal_routing_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "alpha": 0.005,
                "layers_enabled": 40,
                "tokens_routed": 400,
                "mean_active_k": 4.2,
                "expert_calls_saved_pct": 47.5,
                "experts_pruned": 1520,
                "aci_steps": 400,
                "aci_alpha_live": 0.0051,
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "deltanet_decode_triton": True,
                "deltanet_prefill_triton": True,
                "deltanet_spec_verify_triton": True,
                "conv1d_prefill_k4_triton": True,
                "fused_gate_up_silu_triton": True,
                "batched_gpu_tans_triton": True,
                "triton_e8_dequant": True,
                "ple_gpu_triton": True,
                "registered_kernels": ["batched_tans_decode_to_pool", "fused_deltanet_prefill"],
            }

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            yield {"type": "delta", "text": "Spec ", "token_id": 21}
            yield {"type": "delta", "text": "fast!", "token_id": 22}
            res = _MockNativeResult("Spec fast!", [21, 22], prompt_tokens=32)
            res.lookahead_speculation = {
                "enabled": True,
                "gamma": 4,
                "steps": 1,
                "draft_tokens": 4,
                "accepted_tokens": 2,
                "mean_accepted_per_step": 3.0,
                "target_calls_saved": 2,
                "head_memory_bytes": 491520,
                "online_updates": 6,
            }
            yield {"type": "done", "result": res}

    rt = _make_stub_runtime(_MockWave30BNative())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["lookahead_speculation"]["enabled"] is True
        assert health["lookahead_speculation"]["mean_accepted_per_step"] == pytest.approx(2.8333)
        assert health["lookahead_speculation"]["head_memory_bytes"] < 1_048_576
        assert health["conformal_routing"]["enabled"] is True
        assert health["conformal_routing"]["alpha"] == pytest.approx(0.005)
        assert health["conformal_routing"]["mean_active_k"] == pytest.approx(4.2)
        assert health["conformal_routing"]["expert_calls_saved_pct"] == pytest.approx(47.5)
        assert health["hlx_native_kernels"]["hlx_native_kernels_active"] is True
        assert health["hlx_native_kernels"]["deltanet_spec_verify_triton"] is True

        req = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Go fast"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_c, _, resp = _http_json(f"{base}/v1/chat/completions", method="POST", payload=req)
        assert st_c == 200
        assert resp["helix_telemetry"]["lookahead_speculation"]["enabled"] is True
        assert resp["helix_telemetry"]["lookahead_speculation"]["accepted_tokens"] == 2
        assert resp["helix_telemetry"]["lookahead_speculation"]["target_calls_saved"] == 2

        _, sse_c, _, _, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(req, stream=True),
        )
        assert saw_done is True and sse_c == "Spec fast!"
        assert sse_tel is not None
        assert sse_tel["lookahead_speculation"]["enabled"] is True
        assert sse_tel["lookahead_speculation"]["mean_accepted_per_step"] == pytest.approx(3.0)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_15_wave31_allocator_conf_fp8_cli_and_timings_telemetry() -> None:
    """Verify WDDM `PYTORCH_CUDA_ALLOC_CONF` before `import torch`, `--fp8-backbone`, `/health` & `timings`."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "serve_compressed_5090.py"
    src = script_path.read_text(encoding="utf-8")
    alloc_pos = src.find('PYTORCH_CUDA_ALLOC_CONF')
    torch_pos = src.find("\nimport torch\n")
    assert alloc_pos != -1 and torch_pos != -1 and alloc_pos < torch_pos, (
        "PYTORCH_CUDA_ALLOC_CONF must be set BEFORE `import torch` to prevent Windows WDDM VRAM fragmentation"
    )
    assert "max_split_size_mb:128,garbage_collection_threshold:0.8" in src

    # CLI `--fp8-backbone` defaults to `auto` and accepts `on` / `off`
    parser = s5.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.fp8_backbone == "auto"
    assert parser.parse_args(["--fp8-backbone", "on"]).fp8_backbone == "on"
    assert parser.parse_args(["--fp8-backbone", "off"]).fp8_backbone == "off"

    class _MockWave31Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {
                "deltanet_fused_layers_patched": 30,
                "ple_gpu_triton_enabled": True,
                "fp8_backbone": {
                    "enabled": True,
                    "mode": "auto",
                    "layers_converted": 241,
                    "lm_head_fp8": True,
                    "gb_saved": 2.31,
                },
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "fp8_e4m3_gemv_triton": True,
                "batched_hero_nvfp4_triton": True,
                "gated_residual_fused_triton": True,
                "mixed_tier_zero_sync_layers": 40,
                "cold_predecoded_static_layers": 40,
                "fp8_backbone": dict(self.load_report["fp8_backbone"]),
                "registered_kernels": ["fp8_e4m3_gemv", "batched_hero_nvfp4_gemv"],
            }

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            yield {"type": "delta", "text": "Fast ", "token_id": 31}
            yield {"type": "delta", "text": "5090!", "token_id": 32}
            res = _MockNativeResult("Fast 5090!", [31, 32], prompt_tokens=100)
            res.prefill_ms = 250.0
            res.decode_ms = 50.0
            res.decode_tok_per_s = 40.0
            yield {"type": "done", "result": res}

    rt = _make_stub_runtime(_MockWave31Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["fp8_backbone"]["enabled"] is True
        assert health["fp8_backbone"]["layers_converted"] == 241
        assert health["fp8_backbone"]["lm_head_fp8"] is True
        assert health["hlx_native_kernels"]["mixed_tier_zero_sync_layers"] == 40
        assert health["hlx_native_kernels"]["cold_predecoded_static_layers"] == 40

        req = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Measure timings"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_c, _, resp = _http_json(f"{base}/v1/chat/completions", method="POST", payload=req)
        assert st_c == 200
        t_block = resp.get("timings")
        assert isinstance(t_block, dict)
        assert t_block["predicted_per_second"] == pytest.approx(40.0)
        assert t_block["predicted_n"] == 2
        assert t_block["predicted_ms"] == pytest.approx(50.0)
        assert t_block["prompt_n"] == 100
        assert t_block["prompt_ms"] == pytest.approx(250.0)
        assert t_block["prompt_per_second"] == pytest.approx(400.0)

        # Verify final SSE chunk ALSO carries exact matching `timings`!
        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(dict(req, stream=True)).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        sse_timings: dict[str, Any] | None = None
        with urllib.request.urlopen(req_sse, timeout=15) as r_sse:
            for raw_line in r_sse:
                line = raw_line.decode("utf-8").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    obj = json.loads(line[6:])
                    if isinstance(obj.get("timings"), dict):
                        sse_timings = obj["timings"]
        assert sse_timings is not None
        assert sse_timings["predicted_per_second"] == pytest.approx(40.0)
        assert sse_timings["predicted_n"] == 2
        assert sse_timings["prompt_per_second"] == pytest.approx(400.0)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_16_wave33_hardware_profile_and_cuda_graph_cli_and_health() -> None:
    """Verify Wave 33 `--hardware-profile` (5090 + Spark) & `--cuda-graph` CLI flags and `/health` telemetry."""
    parser = s5.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.hardware_profile == "auto"
    assert a_def.cuda_graph == "auto"

    a_5090 = parser.parse_args(["--hardware-profile", "rtx5090-max-speed", "--cuda-graph", "on"])
    assert a_5090.hardware_profile == "rtx5090-max-speed"
    assert a_5090.cuda_graph == "on"

    a_spark = parser.parse_args(["--hardware-profile", "spark-gb10-max-speed", "--cuda-graph", "off"])
    assert a_spark.hardware_profile == "spark-gb10-max-speed"
    assert a_spark.cuda_graph == "off"

    class _MockWave33Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {
                "deltanet_fused_layers_patched": 30,
                "ple_gpu_triton_enabled": True,
                "hardware_profile": {"name": "rtx5090-max-speed", "arch": "sm_120a"},
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "hardware_profile": {"name": "rtx5090-max-speed", "arch": "sm_120a", "promote_vram_budget_gib": 26.0},
                "cuda_graph": {"enabled": True, "mode": "auto", "captured": True, "replays": 128, "max_kv_len": 2048},
                "warm_fp8_promoted_layers": 40,
                "moe_multi_stream_enabled": True,
                "mixed_tier_zero_sync_layers": 40,
            }

    rt = _make_stub_runtime(_MockWave33Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st_h, _, health = _http_json(f"http://127.0.0.1:{port}/health")
        assert st_h == 200
        assert health["hardware_profile"]["name"] == "rtx5090-max-speed"
        assert health["hardware_profile"]["arch"] == "sm_120a"
        assert health["cuda_graph"]["enabled"] is True
        assert health["cuda_graph"]["captured"] is True
        assert health["cuda_graph"]["replays"] == 128
        assert health["hlx_native_kernels"]["warm_fp8_promoted_layers"] == 40
        assert health["hlx_native_kernels"]["moe_multi_stream_enabled"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_17_wave34a_health_telemetry_promotion_buckets_ple_and_cubin() -> None:
    """Verify Wave 34A `/health` exposes Dual-Silicon promotion, bucketed `CUDAGraph`, GPU PLE cache, & `.cubin` flags."""

    class _MockWave34ANative:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {
                "deltanet_fused_layers_patched": 30,
                "ple_gpu_triton_enabled": True,
                "hero_fp8_promoted_layers": 40,
                "cold_nvfp4_promoted_layers": 40,
                "unified_fp8_layers": 0,
                "cuda_graph_buckets": [512, 2048],
                "ple_gpu_hot_cache": {
                    "enabled": True,
                    "slots": 65536,
                    "gpu_mb": 16.5,
                    "gpu_hits": 420,
                    "gpu_misses": 30,
                    "hit_rate": 0.9333,
                },
                "cubin_kernels_active": {
                    "any_active": True,
                    "arch": "sm_120a",
                    "deltanet_step": True,
                    "conv1d_update": True,
                    "deltanet_prefill": True,
                    "gated_residual": True,
                },
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "hardware_profile": {
                    "name": "rtx5090-max-speed",
                    "arch": "sm_120a",
                    "cold_promote_mode": "nvfp4",
                },
                "hero_fp8_promoted_layers": 40,
                "warm_fp8_promoted_layers": 40,
                "cold_nvfp4_promoted_layers": 40,
                "unified_fp8_layers": 0,
                "cuda_graph_buckets": [512, 2048],
                "cuda_graph": {
                    "enabled": True,
                    "mode": "auto",
                    "captured": True,
                    "replays": 160,
                    "max_kv_len": 2048,
                    "buckets": [512, 2048],
                    "captured_buckets": [512],
                    "replays_by_bucket": {"512": 160},
                },
                "ple_gpu_hot_cache": dict(self.load_report["ple_gpu_hot_cache"]),
                "cubin_kernels_active": dict(self.load_report["cubin_kernels_active"]),
            }

    rt = _make_stub_runtime(_MockWave34ANative())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st_h, _, health = _http_json(f"http://127.0.0.1:{port}/health")
        assert st_h == 200
        assert health["hero_fp8_promoted_layers"] == 40
        assert health["cold_nvfp4_promoted_layers"] == 40
        assert health["unified_fp8_layers"] == 0
        assert health["cuda_graph_buckets"] == [512, 2048]
        assert health["cuda_graph"]["captured_buckets"] == [512]
        assert health["ple_gpu_hot_cache"]["enabled"] is True
        assert health["ple_gpu_hot_cache"]["slots"] == 65536
        assert health["ple_gpu_hot_cache"]["hit_rate"] == pytest.approx(0.9333)
        assert health["cubin_kernels_active"]["any_active"] is True
        assert health["cubin_kernels_active"]["arch"] == "sm_120a"
        assert health["cubin_kernels_active"]["deltanet_step"] is True
        assert health["cubin_kernels_active"]["conv1d_update"] is True
        assert health["cubin_kernels_active"]["deltanet_prefill"] is True
        assert health["cubin_kernels_active"]["gated_residual"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_18_wave34b_tree_spec_cli_and_health_telemetry() -> None:
    """Verify Wave 34B `--tree-spec`, `--tree-budget` CLI flags, `/health` & `helix_telemetry` exposure."""
    parser = s5.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.tree_spec == "auto"
    assert a_def.tree_budget is None

    a_on = parser.parse_args(["--tree-spec", "on", "--tree-budget", "16"])
    assert a_on.tree_spec == "on"
    assert a_on.tree_budget == 16

    a_off = parser.parse_args(["--tree-spec", "off", "--tree-budget", "8"])
    assert a_off.tree_spec == "off"
    assert a_off.tree_budget == 8

    class _MockWave34BNative:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {
                "deltanet_fused_layers_patched": 30,
                "ple_gpu_triton_enabled": True,
                "tree_spec_mode": "auto",
                "tree_budget": 8,
            }

        def tree_spec_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "auto",
                "tree_budget": 8,
                "graph_captured": True,
                "graph_captures": 1,
                "graph_replays": 24,
                "steps": 24,
                "draft_nodes_evaluated": 168,
                "accepted_tokens": 72,
                "bonus_tokens": 24,
                "total_emitted": 96,
                "mean_accepted_per_step": 4.0,
                "exact_rollbacks": 18,
                "b1_fallbacks": 2,
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "tree_spec": self.tree_spec_telemetry(),
            }

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            yield {"type": "delta", "text": "Tree ", "token_id": 41}
            yield {"type": "delta", "text": "200+ tok/s!", "token_id": 42}
            res = _MockNativeResult("Tree 200+ tok/s!", [41, 42], prompt_tokens=64)
            res.tree_spec = {
                "enabled": True,
                "mode": "auto",
                "tree_budget": 8,
                "steps": 1,
                "draft_nodes_evaluated": 7,
                "accepted_tokens": 3,
                "bonus_tokens": 1,
                "total_emitted": 4,
                "mean_accepted_per_step": 4.0,
                "exact_rollbacks": 1,
                "b1_fallbacks": 0,
                "graph_captured": True,
            }
            yield {"type": "done", "result": res}

    rt = _make_stub_runtime(_MockWave34BNative())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["tree_spec"]["enabled"] is True
        assert health["tree_spec"]["tree_budget"] == 8
        assert health["tree_spec"]["graph_captured"] is True
        assert health["tree_spec"]["mean_accepted_per_step"] == pytest.approx(4.0)
        assert health["tree_spec"]["exact_rollbacks"] == 18

        req = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Go 200+ tok/s"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_c, _, resp = _http_json(f"{base}/v1/chat/completions", method="POST", payload=req)
        assert st_c == 200
        assert resp["helix_telemetry"]["tree_spec"]["enabled"] is True
        assert resp["helix_telemetry"]["tree_spec"]["accepted_tokens"] == 3
        assert resp["helix_telemetry"]["tree_spec"]["mean_accepted_per_step"] == pytest.approx(4.0)

        _, sse_c, _, _, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(req, stream=True),
        )
        assert saw_done is True and sse_c == "Tree 200+ tok/s!"
        assert sse_tel is not None
        assert sse_tel["tree_spec"]["enabled"] is True
        assert sse_tel["tree_spec"]["mean_accepted_per_step"] == pytest.approx(4.0)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_19_wave35_fused_cubins_and_eagle_draft_cli_health_telemetry() -> None:
    """Verify Wave 35A `fused_transformer_cubins` & Wave 35B `--eagle-draft` / `--eagle-state-dir`, `/health`, & SSE telemetry."""
    parser = s5.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.eagle_draft == "auto"
    assert a_def.eagle_state_dir is None

    a_on = parser.parse_args(["--eagle-draft", "on", "--eagle-state-dir", "C:/helix_state"])
    assert a_on.eagle_draft == "on"
    assert a_on.eagle_state_dir == "C:/helix_state"

    a_off = parser.parse_args(["--eagle-draft", "off"])
    assert a_off.eagle_draft == "off"

    class _MockWave35Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {
                "deltanet_fused_layers_patched": 30,
                "ple_gpu_triton_enabled": True,
                "eagle_draft_mode": "auto",
            }

        def eagle_draft_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "auto",
                "initialized": True,
                "fp8_mb": 23.61,
                "distill_rounds": 3,
                "promoted_updates": 2,
                "rollbacks": 1,
                "heldout_top1": 0.625,
                "heldout_top4": 0.875,
                "eagle_branches_accepted": 44,
                "trees_built": 18,
                "transitions_recorded": 112,
                "train_buffer_len": 90,
                "val_buffer_len": 22,
                "state_dir": "C:/helix_state",
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            ft = {
                "any_active": True,
                "arch": "sm_120a",
                "hc_4stream_rmsnorm": True,
                "qk_rope_kv_scatter": True,
                "moe_router_topk": True,
                "fp8_splitk_gemv": True,
            }
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "cubin_kernels_active": {
                    "any_active": True,
                    "arch": "sm_120a",
                    "deltanet_step": True,
                    "conv1d_update": True,
                    "deltanet_prefill": True,
                    "gated_residual": True,
                    "fused_transformer_cubins": ft,
                },
                "fused_transformer_cubins": ft,
                "eagle_draft": self.eagle_draft_telemetry(),
            }

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            yield {"type": "delta", "text": "EAGLE ", "token_id": 51}
            yield {"type": "delta", "text": "5090!", "token_id": 52}
            res = _MockNativeResult("EAGLE 5090!", [51, 52], prompt_tokens=64)
            res.eagle_draft = dict(self.eagle_draft_telemetry(), active=True, run_trees_built=2, run_eagle_branches_accepted=5)
            yield {"type": "done", "result": res}

    rt = _make_stub_runtime(_MockWave35Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        ft_h = health["fused_transformer_cubins"]
        assert ft_h["any_active"] is True
        assert ft_h["arch"] == "sm_120a"
        assert ft_h["hc_4stream_rmsnorm"] is True
        assert ft_h["qk_rope_kv_scatter"] is True
        assert ft_h["moe_router_topk"] is True
        assert ft_h["fp8_splitk_gemv"] is True
        assert health["cubin_kernels_active"]["fused_transformer_cubins"] == ft_h

        ed_h = health["eagle_draft"]
        assert ed_h["enabled"] is True
        assert ed_h["fp8_mb"] == pytest.approx(23.61)
        assert ed_h["distill_rounds"] == 3
        assert ed_h["promoted_updates"] == 2
        assert ed_h["rollbacks"] == 1
        assert ed_h["heldout_top1"] == pytest.approx(0.625)
        assert ed_h["heldout_top4"] == pytest.approx(0.875)
        assert ed_h["eagle_branches_accepted"] == 44
        assert ed_h["trees_built"] == 18
        assert ed_h["train_buffer_len"] == 90
        assert ed_h["val_buffer_len"] == 22

        req = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Fly EAGLE"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_c, _, resp = _http_json(f"{base}/v1/chat/completions", method="POST", payload=req)
        assert st_c == 200
        assert resp["helix_telemetry"]["eagle_draft"]["enabled"] is True
        assert resp["helix_telemetry"]["eagle_draft"]["active"] is True
        assert resp["helix_telemetry"]["eagle_draft"]["run_eagle_branches_accepted"] == 5

        _, sse_c, _, _, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(req, stream=True),
        )
        assert saw_done is True and sse_c == "EAGLE 5090!"
        assert sse_tel is not None
        assert sse_tel["eagle_draft"]["enabled"] is True
        assert sse_tel["eagle_draft"]["fp8_mb"] == pytest.approx(23.61)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_20_wave37_cli_flags_foreground_lease_kv_pager_and_health_telemetry(tmp_path: Path) -> None:
    """Verify Wave 37 CLI flags, `LayerKVCacheSession` KV pager, foreground leases, `/health`, & SSE telemetry."""
    import contextlib

    # 1. All 7 Wave 37 CLI flags defaults & explicit overrides
    parser = s5.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.state_dir is None
    assert a_def.cascade_bandit == "auto"
    assert a_def.expert_prefetch == "auto"
    assert a_def.kv_pager == "auto"
    assert a_def.idle_scheduler == "auto"
    assert a_def.ptx_superopt_dir is None
    assert a_def.cold_lut2 == "auto"

    a_on = parser.parse_args([
        "--state-dir", str(tmp_path / "state"),
        "--cascade-bandit", "on",
        "--expert-prefetch", "on",
        "--kv-pager", "on",
        "--idle-scheduler", "on",
        "--ptx-superopt-dir", str(tmp_path / "ptx"),
        "--cold-lut2", "on",
    ])
    assert a_on.state_dir == str(tmp_path / "state")
    assert a_on.cascade_bandit == "on"
    assert a_on.expert_prefetch == "on"
    assert a_on.kv_pager == "on"
    assert a_on.idle_scheduler == "on"
    assert a_on.ptx_superopt_dir == str(tmp_path / "ptx")
    assert a_on.cold_lut2 == "on"

    a_off = parser.parse_args([
        "--cascade-bandit", "off",
        "--expert-prefetch", "off",
        "--kv-pager", "off",
        "--idle-scheduler", "off",
        "--cold-lut2", "off",
    ])
    assert a_off.cascade_bandit == "off"
    assert a_off.expert_prefetch == "off"
    assert a_off.kv_pager == "off"
    assert a_off.idle_scheduler == "off"
    assert a_off.cold_lut2 == "off"

    # 2. Wave 37D `LayerKVCacheSession` + `LearnedFractalKVPager` integration on CPU (pointer invariant!)
    with s5.LayerKVCacheSession(
        num_layers=1,
        kv_mode="fractal100m",
        kv_tier="100m",
        num_q_heads=2,
        num_kv_heads=2,
        head_dim=32,
        device=torch.device("cpu"),
        nvme_dir=tmp_path / "nvme_w37",
        enable_kv_pager=True,
        hardware_profile="rtx5090-max-speed",
    ) as sess:
        q = torch.randn((2, 32), dtype=torch.float32)
        k = torch.randn((2, 4, 32), dtype=torch.float32)
        v = torch.randn((2, 4, 32), dtype=torch.float32)
        out, _ = sess.append_and_attend(0, q, k, v, force_torch=True)
        assert out.shape == (2, 32)
        ptel = sess.kv_pager_telemetry()
        assert ptel["enabled"] is True
        assert ptel["pointer_invariant"] is True
        tsum = sess.telemetry_summary()
        assert "kv_pager" in tsum and tsum["kv_pager"]["enabled"] is True
    assert sess._kv_pager is None

    # 3. Live HTTP `/health` + `/v1/chat/completions` (non-SSE & SSE) + `/v1/completions` foreground leasing!
    lease_state = {"enters": 0, "exits": 0, "active": 0, "max_active": 0}

    class _MockWave37Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        @contextlib.contextmanager
        def acquire_foreground_lease(self, source: str = "chat") -> Any:
            lease_state["enters"] += 1
            lease_state["active"] += 1
            lease_state["max_active"] = max(lease_state["max_active"], lease_state["active"])
            try:
                yield
            finally:
                lease_state["active"] -= 1
                lease_state["exits"] += 1

        def idle_scheduler_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "running": True,
                "foreground_active": lease_state["active"],
                "foreground_overlap_violations": 0,
                "jobs_registered": ["eagle_shadow_distill", "cascade_bandit_replay", "expert_prefetch_adapt"],
            }

        def cascade_bandit_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "total_steps": 14,
                "active_arm": "sam_only_m8",
                "eagle_ready": False,
            }

        def expert_prefetcher_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "hooks_installed": 80,
                "routing_log_len": 32,
                "memory_bytes": 1_850_000,
            }

        def kv_pager_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "pointer_invariant": True,
                "pages_total": 12,
            }

        def ptx_superopt_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "silicon_profile": "rtx5090_sm120a",
                "receipts_loaded": 2,
                "receipts_rejected": 0,
                "kernels_loaded": ["fp8_splitk_gemv", "hc_4stream_rmsnorm"],
            }

        def cold_lut2_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "cubin_ready": True,
                "arch": "sm_120a",
                "bpw": 2.0625,
                "kernels": ["lut2_gemv"],
                "verified_max_abs_err": 1.2e-5,
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "idle_scheduler": self.idle_scheduler_telemetry(),
                "cascade_bandit": self.cascade_bandit_telemetry(),
                "expert_prefetcher": self.expert_prefetcher_telemetry(),
                "kv_pager": self.kv_pager_telemetry(),
                "ptx_superopt": self.ptx_superopt_telemetry(),
                "cold_lut2": self.cold_lut2_telemetry(),
            }

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            assert lease_state["active"] >= 1, "Foreground lease MUST be held during active chat inference!"
            yield {"type": "delta", "text": "Wave ", "token_id": 71}
            yield {"type": "delta", "text": "37!", "token_id": 72}
            res = _MockNativeResult("Wave 37!", [71, 72], prompt_tokens=48)
            res.cascade_bandit = self.cascade_bandit_telemetry()
            yield {"type": "done", "result": res}

        def stream_generate_ids(self, prompt_ids: Any, **kwargs: Any) -> Any:
            assert lease_state["active"] >= 1, "Foreground lease MUST be held during active completion inference!"
            yield {"type": "delta", "text": "Done.", "token_id": 73}
            res = _MockNativeResult("Done.", [73], prompt_tokens=12)
            res.cascade_bandit = self.cascade_bandit_telemetry()
            yield {"type": "done", "result": res}

    rt = _make_stub_runtime(_MockWave37Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["idle_scheduler"]["enabled"] is True
        assert health["idle_scheduler"]["foreground_overlap_violations"] == 0
        assert health["cascade_bandit"]["enabled"] is True
        assert health["cascade_bandit"]["total_steps"] == 14
        assert health["expert_prefetcher"]["enabled"] is True
        assert health["expert_prefetcher"]["memory_bytes"] <= 2 * 1024 * 1024
        assert health["kv_pager"]["enabled"] is True
        assert health["kv_pager"]["pointer_invariant"] is True
        assert health["ptx_superopt"]["enabled"] is True
        assert health["ptx_superopt"]["receipts_loaded"] == 2
        assert health["cold_lut2"]["enabled"] is True
        assert health["cold_lut2"]["bpw"] == pytest.approx(2.0625)

        req_chat = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Test Wave 37"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_c, _, resp = _http_json(f"{base}/v1/chat/completions", method="POST", payload=req_chat)
        assert st_c == 200
        assert resp["helix_telemetry"]["cascade_bandit"]["enabled"] is True
        assert resp["helix_telemetry"]["cascade_bandit"]["active_arm"] == "sam_only_m8"
        assert lease_state["active"] == 0

        _, sse_c, _, _, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(req_chat, stream=True),
        )
        assert saw_done is True and sse_c == "Wave 37!"
        assert sse_tel is not None
        assert sse_tel["cascade_bandit"]["enabled"] is True
        assert lease_state["active"] == 0

        st_cmp, _, resp_cmp = _http_json(
            f"{base}/v1/completions",
            method="POST",
            payload={"model": rt.model_id, "prompt": "Hello", "max_tokens": 8, "temperature": 0.0},
        )
        assert st_cmp == 200
        assert resp_cmp["helix_telemetry"]["cascade_bandit"]["enabled"] is True
        assert lease_state["active"] == 0
        assert lease_state["enters"] >= 3 and lease_state["enters"] == lease_state["exits"]
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_21_wave38_cli_flags_health_and_sse_telemetry() -> None:
    """Verify Wave 38A-G CLI flags (`--gpu-sampler`, `--eagle-v2`, `--koopman-prefill`, `--iq-evolver`, `--fabric-peer`, `--persistent-layer-cubin`), `/health`, & SSE telemetry."""
    parser = s5.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.gpu_sampler == "auto"
    assert a_def.eagle_v2 == "auto"
    assert a_def.koopman_prefill == "auto"
    assert a_def.iq_evolver == "auto"
    assert a_def.fabric_peer is None
    assert a_def.fabric_token is None
    assert a_def.persistent_layer_cubin == "auto"

    a_on = parser.parse_args([
        "--gpu-sampler", "on",
        "--eagle-v2", "on",
        "--koopman-prefill", "on",
        "--iq-evolver", "on",
        "--fabric-peer", "192.168.68.82:9380",
        "--fabric-token", "test-secret",
        "--persistent-layer-cubin", "on",
    ])
    assert a_on.gpu_sampler == "on"
    assert a_on.eagle_v2 == "on"
    assert a_on.koopman_prefill == "on"
    assert a_on.iq_evolver == "on"
    assert a_on.fabric_peer == "192.168.68.82:9380"
    assert a_on.fabric_token == "test-secret"
    assert a_on.persistent_layer_cubin == "on"

    a_off = parser.parse_args([
        "--gpu-sampler", "off",
        "--eagle-v2", "off",
        "--koopman-prefill", "off",
        "--iq-evolver", "off",
        "--persistent-layer-cubin", "off",
    ])
    assert a_off.gpu_sampler == "off"
    assert a_off.eagle_v2 == "off"
    assert a_off.koopman_prefill == "off"
    assert a_off.iq_evolver == "off"
    assert a_off.persistent_layer_cubin == "off"

    class _MockWave38Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def gpu_sampler_cubin_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "burst_tokens": 64,
                "host_syncs": 8,
                "sync_reduction_x": 8.0,
            }

        def eagle_v2_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "ready_for_draft": True,
                "mean_horizon_top1": 0.72,
                "fp8_mb": 16.13,
                "trees_built": 10,
                "transitions_recorded": 88,
            }

        def koopman_prefill_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "deltanet_layers": 30,
                "profile": "rtx5090-sm120a-koopman-prefill",
            }

        def iq_evolver_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "max_total_kl": 0.001,
            }

        def disagg_fabric_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "peer": "192.168.68.82:9380",
                "initialized": True,
                "circuit_open": False,
            }

        def persistent_layer_cubin_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "any_active": True,
                "arch": "sm_120a",
                "pdl_supported": True,
                "hc_norm_router_topk": True,
                "swiglu_down_residual": True,
                "hbm_transfers_saved_per_tok": 480,
                "launches_saved_per_tok": 240,
            }

        def cold_lut2_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "cubin_ready": True,
                "arch": "sm_120a",
                "bpw": 2.0625,
                "min_oos_cos": 0.992,
                "cached_hlx_lut2_layers": 40,
                "hotconverted_layers": 40,
                "hotconverter_ready": True,
            }

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "hlx_native_kernels_active": True,
                "gpu_sampler_cubin": self.gpu_sampler_cubin_telemetry(),
                "eagle_v2": self.eagle_v2_telemetry(),
                "koopman_prefill": self.koopman_prefill_telemetry(),
                "iq_evolver": self.iq_evolver_telemetry(),
                "disagg_fabric": self.disagg_fabric_telemetry(),
                "persistent_layer_cubin": self.persistent_layer_cubin_telemetry(),
                "cold_lut2": self.cold_lut2_telemetry(),
            }

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            yield {"type": "delta", "text": "Wave ", "token_id": 81}
            yield {"type": "delta", "text": "38!", "token_id": 82}
            res = _MockNativeResult("Wave 38!", [81, 82], prompt_tokens=32)
            res.eagle_v2 = self.eagle_v2_telemetry()
            res.gpu_sampler = self.gpu_sampler_cubin_telemetry()
            yield {"type": "done", "result": res}

    rt = _make_stub_runtime(_MockWave38Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["gpu_sampler_cubin"]["enabled"] is True
        assert health["gpu_sampler_cubin"]["sync_reduction_x"] == pytest.approx(8.0)
        assert health["eagle_v2"]["enabled"] is True
        assert health["eagle_v2"]["fp8_mb"] == pytest.approx(16.13)
        assert health["koopman_prefill"]["enabled"] is True
        assert health["koopman_prefill"]["deltanet_layers"] == 30
        assert health["iq_evolver"]["enabled"] is True
        assert health["disagg_fabric"]["enabled"] is True
        assert health["disagg_fabric"]["peer"] == "192.168.68.82:9380"
        assert health["persistent_layer_cubin"]["enabled"] is True
        assert health["persistent_layer_cubin"]["hbm_transfers_saved_per_tok"] == 480
        assert health["cold_lut2"]["cached_hlx_lut2_layers"] == 40
        assert health["cold_lut2"]["min_oos_cos"] == pytest.approx(0.992)

        req_chat = {
            "model": rt.model_id,
            "messages": [{"role": "user", "content": "Overdrive Wave 38"}],
            "max_tokens": 16,
            "temperature": 0.0,
        }
        st_c, _, resp = _http_json(f"{base}/v1/chat/completions", method="POST", payload=req_chat)
        assert st_c == 200
        assert resp["helix_telemetry"]["eagle_v2"]["enabled"] is True
        assert resp["helix_telemetry"]["eagle_v2"]["mean_horizon_top1"] == pytest.approx(0.72)
        assert resp["helix_telemetry"]["gpu_sampler"]["sync_reduction_x"] == pytest.approx(8.0)

        _, sse_c, _, _, sse_tel, saw_done = _http_sse_chat(
            f"{base}/v1/chat/completions", dict(req_chat, stream=True),
        )
        assert saw_done is True and sse_c == "Wave 38!"
        assert sse_tel is not None
        assert sse_tel["eagle_v2"]["enabled"] is True
        assert sse_tel["gpu_sampler"]["enabled"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_22_wave39_cli_flags_format_help_and_health_telemetry() -> None:
    """Verify Wave 39 CLI flags, clean `--help` formatting, and `/health` telemetry for ALL 7 Wave 39 engines."""
    parser = s5.build_arg_parser()
    # Regression guard: ensure zero unescaped `%` format errors in `--help`!
    help_txt = parser.format_help()
    assert "--gpu-ple-gather" in help_txt
    assert "--hotloop-cubin" in help_txt
    assert "--prefill-graph" in help_txt
    assert "--quant-kv-cubin" in help_txt
    assert "--tree-verify-cubin" in help_txt
    assert "--spark-overdrive" in help_txt

    args = parser.parse_args([
        "--gpu-ple-gather", "on",
        "--hotloop-cubin", "on",
        "--prefill-graph", "on",
        "--quant-kv-cubin", "on",
        "--tree-verify-cubin", "on",
        "--spark-overdrive", "on",
        "--cold-lut2", "on",
    ])
    assert args.gpu_ple_gather == "on"
    assert args.hotloop_cubin == "on"
    assert args.prefill_graph == "on"
    assert args.quant_kv_cubin == "on"
    assert args.tree_verify_cubin == "on"
    assert args.spark_overdrive == "on"
    assert args.cold_lut2 == "on"

    class _MockWave39Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "gpu_ple_gather": {
                    "enabled": True,
                    "mode": "on",
                    "initialized": True,
                    "graph_active": True,
                    "burst8_ple_unlocked": True,
                    "layers_bound": 40,
                    "hot_table_mib": 40.75,
                    "unified_direct": False,
                    "cold_uva_pinned": True,
                    "gather_calls": 64,
                    "reason": "ready_burst8",
                },
                "adaptive_eagle_opt": {
                    "enabled": True,
                    "max_round_budget_ms": 500.0,
                    "eagle_v2_wrapped": True,
                    "eagle_v1_wrapped": True,
                    "eagle_v2": {"promotions_count": 5, "rollbacks_count": 0},
                },
                "cold_lut2": {
                    "enabled": True,
                    "cubin_ready": True,
                    "min_oos_cos": 0.992,
                    "cached_hlx_lut2_layers": 40,
                    "auto_loaded_cache_layers": 40,
                    "attached_expert_layers": 40,
                    "cold_lut2_dispatch_calls": 1280,
                },
                "hotloop_cubin": {"enabled": True, "mode": "on", "initialized": True, "attached": True},
                "prefill_graph": {"enabled": True, "mode": "on", "initialized": True, "buckets": [16, 64, 256]},
                "quant_kv_cubin": {"enabled": True, "mode": "on", "initialized": True, "arch": "sm_120a"},
                "tree_verify_cubin": {
                    "enabled": True, "mode": "on", "initialized": True, "deltanet_tree_cubin_steps": 30
                },
                "spark_overdrive": {
                    "enabled": True,
                    "mode": "on",
                    "initialized": True,
                    "active_gb_per_tok": 0.793,
                    "active_bytes_reduction_ratio": 4.11,
                    "kl_feasible": True,
                    "oom_safe": True,
                    "thermal_cap_c": 75.0,
                },
            }

        def prefix_cache_telemetry(self) -> dict[str, Any]:
            return {"enabled": True}

        def self_critic_telemetry(self) -> dict[str, Any]:
            return {"enabled": False}

        def lookahead_telemetry(self) -> dict[str, Any]:
            return {"enabled": False}

        def conformal_routing_telemetry(self) -> dict[str, Any]:
            return {"enabled": False}

        def tree_spec_telemetry(self) -> dict[str, Any]:
            return {"enabled": True}

        def eagle_telemetry(self) -> dict[str, Any]:
            return {"enabled": True}

        def eagle_v2_telemetry(self) -> dict[str, Any]:
            return {"enabled": True, "optimizer": {"promotions_count": 5, "rollbacks_count": 0}}

        def gpu_sampler_cubin_telemetry(self) -> dict[str, Any]:
            return {"enabled": True, "burst_tokens": 64, "host_syncs": 8, "sync_reduction_x": 8.0}

    rt = _make_stub_runtime(_MockWave39Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["gpu_ple_gather"]["burst8_ple_unlocked"] is True
        assert health["gpu_ple_gather"]["layers_bound"] == 40
        assert health["gpu_sampler_cubin"]["burst_tokens"] == 64
        assert health["adaptive_eagle_opt"]["eagle_v2_wrapped"] is True
        assert health["adaptive_eagle_opt"]["max_round_budget_ms"] == pytest.approx(500.0)
        assert health["eagle_v2"]["optimizer"]["promotions_count"] == 5
        assert health["cold_lut2"]["attached_expert_layers"] == 40
        assert health["cold_lut2"]["cold_lut2_dispatch_calls"] == 1280
        assert health["hotloop_cubin"]["attached"] is True
        assert health["prefill_graph"]["buckets"] == [16, 64, 256]
        assert health["quant_kv_cubin"]["initialized"] is True
        assert health["tree_verify_cubin"]["deltanet_tree_cubin_steps"] == 30
        assert health["spark_overdrive"]["kl_feasible"] is True
        assert health["spark_overdrive"]["active_gb_per_tok"] == pytest.approx(0.793)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_23_wave40_cli_flags_health_and_profile_decode_endpoint() -> None:
    """Verify Wave 40B/40C CLI flags, `/health` telemetry, and live loopback `POST /v1/profile_decode` endpoint."""
    parser = s5.build_arg_parser()
    help_txt = parser.format_help()
    assert "--eagle-horizon-booster" in help_txt
    assert "--cubin-layer-compile" in help_txt

    args_def = parser.parse_args([])
    assert args_def.eagle_horizon_booster == "auto"
    assert args_def.cubin_layer_compile == "auto"

    args_on = parser.parse_args(["--eagle-horizon-booster", "on", "--cubin-layer-compile", "on"])
    assert args_on.eagle_horizon_booster == "on"
    assert args_on.cubin_layer_compile == "on"

    args_off = parser.parse_args(["--eagle-horizon-booster", "off", "--cubin-layer-compile", "off"])
    assert args_off.eagle_horizon_booster == "off"
    assert args_off.cubin_layer_compile == "off"

    class _MockWave40Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}
            self.profile_calls: list[dict[str, Any]] = []

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "eagle_v2": self.eagle_v2_telemetry(),
                "cubin_layer_compiler": self.cubin_layer_compiler_telemetry(),
                "cascade_bandit": {
                    "enabled": True,
                    "initialized": True,
                    "live_eagle_heldout_top1": 0.9531,
                    "eagle_v2_ready_for_draft": True,
                    "eagle_v2_active_draft_depth": 1,
                    "b1_direct_overrides": 14,
                    "eagle_v2_routed_steps": 14,
                    "sam_override_steps": 3,
                },
                "gpu_sampler_cubin": {
                    "enabled": True,
                    "initialized": True,
                    "burst_tokens": 32,
                    "host_syncs": 32,
                    "sync_reduction_x": 1.0,
                },
            }

        def eagle_v2_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "ready_for_draft": True,
                "active_draft_depth": 1,
                "horizon_top1": [0.9531, 0.0, 0.0, 0.0],
                "mean_horizon_top1": 0.2383,
                "expected_tree_alpha": 1.9531,
                "horizon_booster_enabled": True,
                "horizon_booster": {
                    "ready_for_draft": True,
                    "active_draft_depth": 1,
                    "rounds_run": 3,
                    "promotions": 3,
                },
            }

        def cubin_layer_compiler_telemetry(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "mode": "on",
                "initialized": True,
                "compiled_layers": 40,
                "compiled_deltanet_layers": 30,
                "compiled_full_attn_layers": 10,
                "cubin_active_layers": 40,
                "fallback_layers": 0,
            }

        def profile_decode_ops(
            self,
            prompt_ids: Sequence[int] | None = None,
            *,
            max_new_tokens: int = 16,
            warmup_tokens: int = 2,
        ) -> dict[str, Any]:
            self.profile_calls.append({
                "prompt_ids": list(prompt_ids or []),
                "max_new_tokens": int(max_new_tokens),
                "warmup_tokens": int(warmup_tokens),
            })
            return {
                "ok": True,
                "tokens_generated": int(max_new_tokens),
                "measured_tokens": int(max(0, max_new_tokens - warmup_tokens)),
                "warmup_tokens": int(warmup_tokens),
                "wall_us_per_tok": 7420.5,
                "baseline_tok_per_s": 134.76,
                "decode_tok_per_s": 134.76,
                "prefill_ms": 11.2,
                "decode_ms": 118.7,
                "elapsed_ms": 129.9,
                "ops": {
                    "deltanet_step": {"mean_excl_us": 1820.0, "pct_of_wall": 24.5},
                    "moe_cold": {"mean_excl_us": 2610.0, "pct_of_wall": 35.2},
                    "sampler": {"mean_excl_us": 45.0, "pct_of_wall": 0.6},
                },
                "amdahl_swaps": [
                    {"swap_name": "fused_deltanet_supergraph", "predicted_speedup_x": 1.28},
                ],
                "cubin_layer_compiler": self.cubin_layer_compiler_telemetry(),
            }

    native = _MockWave40Native()
    rt = _make_stub_runtime(native)
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["eagle_v2"]["ready_for_draft"] is True
        assert health["eagle_v2"]["active_draft_depth"] == 1
        assert health["eagle_v2"]["horizon_top1"] == [0.9531, 0.0, 0.0, 0.0]
        assert health["eagle_v2"]["horizon_booster"]["promotions"] == 3
        assert health["cubin_layer_compiler"]["compiled_layers"] == 40
        assert health["cubin_layer_compiler"]["compiled_deltanet_layers"] == 30
        assert health["cascade_bandit"]["live_eagle_heldout_top1"] == pytest.approx(0.9531)
        assert health["cascade_bandit"]["b1_direct_overrides"] == 14
        assert health["gpu_sampler_cubin"]["initialized"] is True
        assert health["gpu_sampler_cubin"]["burst_tokens"] == 32

        # POST /v1/profile_decode happy path
        st_p, _, prof = _http_json(
            f"{base}/v1/profile_decode",
            method="POST",
            payload={"prompt_ids": [1, 7, 13, 21], "max_new_tokens": 16, "warmup_tokens": 2},
        )
        assert st_p == 200
        assert prof["ok"] is True
        assert prof["tokens_generated"] == 16
        assert prof["measured_tokens"] == 14
        assert prof["wall_us_per_tok"] == pytest.approx(7420.5)
        assert prof["ops"]["deltanet_step"]["mean_excl_us"] == pytest.approx(1820.0)
        assert prof["cubin_layer_compiler"]["compiled_layers"] == 40
        assert len(native.profile_calls) == 1
        assert native.profile_calls[0]["max_new_tokens"] == 16

        # POST /v1/profile_decode invalid bounds -> HTTP 400
        st_bad, _, err_body = _http_json(
            f"{base}/v1/profile_decode",
            method="POST",
            payload={"max_new_tokens": 999},
        )
        assert st_bad == 400
        assert "error" in err_body
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_24_wave41_cli_flags_format_help_and_health_telemetry() -> None:
    """Verify ALL 7 Wave 41A-G CLI flags, clean `--help` formatting, and `/health` telemetry."""
    parser = s5.build_arg_parser()
    help_txt = parser.format_help()
    for fl in (
        "--whole-model-graph",
        "--hierarchical-lmhead",
        "--moe-coalescer",
        "--deltanet-chunk-wy",
        "--ttt-speculator",
        "--dynamic-sensitivity-ctrl",
        "--async-tma-overlap",
    ):
        assert fl in help_txt, f"Missing CLI flag {fl} in --help"

    a_def = parser.parse_args([])
    assert a_def.whole_model_graph == "auto"
    assert a_def.hierarchical_lmhead == "auto"
    assert a_def.moe_coalescer == "auto"
    assert a_def.deltanet_chunk_wy == "auto"
    assert a_def.ttt_speculator == "auto"
    assert a_def.dynamic_sensitivity_ctrl == "auto"
    assert a_def.async_tma_overlap == "auto"

    a_on = parser.parse_args([
        "--whole-model-graph", "on",
        "--hierarchical-lmhead", "on",
        "--moe-coalescer", "on",
        "--deltanet-chunk-wy", "on",
        "--ttt-speculator", "on",
        "--dynamic-sensitivity-ctrl", "on",
        "--async-tma-overlap", "on",
    ])
    assert a_on.whole_model_graph == "on"
    assert a_on.hierarchical_lmhead == "on"
    assert a_on.moe_coalescer == "on"
    assert a_on.deltanet_chunk_wy == "on"
    assert a_on.ttt_speculator == "on"
    assert a_on.dynamic_sensitivity_ctrl == "on"
    assert a_on.async_tma_overlap == "on"

    class _MockWave41Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "whole_model_cuda_graph": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "address_invariant": True, "captures_total": 1, "recaptures": 0,
                },
                "hierarchical_lmhead": {
                    "enabled": True, "mode": "on", "initialized": True, "status": "ready",
                    "mean_prune_ratio": 0.94, "bandwidth_reduction_x": 14.2, "exact_argmax_verified": True,
                },
                "batched_moe_coalescer": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "mean_dedup_factor": 4.92, "dram_bytes_saved_pct": 79.69, "cubin_launches": 128,
                },
                "deltanet_chunk_wy": {
                    "enabled": True, "mode": "on", "initialized": True, "chunk_wy_prefill_steps": 30,
                },
                "ttt_speculator": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "updates_applied": 64, "session_resets": 2, "gate_alpha": 0.85,
                },
                "dynamic_sensitivity_kv_moe": {
                    "enabled": True, "mode": "on", "initialized": True, "details": {"decisions_count": 48},
                },
                "async_tma_layer_overlap": {
                    "enabled": True, "mode": "on", "initialized": True, "pipelined_2stage_calls": 40,
                },
            }

    rt = _make_stub_runtime(_MockWave41Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["whole_model_cuda_graph"]["initialized"] is True
        assert health["whole_model_cuda_graph"]["recaptures"] == 0
        assert health["hierarchical_lmhead"]["exact_argmax_verified"] is True
        assert health["hierarchical_lmhead"]["bandwidth_reduction_x"] == pytest.approx(14.2)
        assert health["batched_moe_coalescer"]["dram_bytes_saved_pct"] == pytest.approx(79.69)
        assert health["deltanet_chunk_wy"]["chunk_wy_prefill_steps"] == 30
        assert health["ttt_speculator"]["updates_applied"] == 64
        assert health["dynamic_sensitivity_kv_moe"]["initialized"] is True
        assert health["async_tma_layer_overlap"]["pipelined_2stage_calls"] == 40
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_25_wave42_cli_flags_format_help_and_health_telemetry() -> None:
    """Verify ALL 7 Wave 42A-G CLI flags, clean `--help` formatting, and `/health` telemetry."""
    parser = s5.build_arg_parser()
    help_txt = parser.format_help()
    for fl in (
        "--fused-moe-megakernel",
        "--fused-hc-cubin",
        "--fullattn-mega-cubin",
        "--speed-codesign",
        "--compressed-lmhead",
        "--fused-ple-cubin",
        "--cubin-autotuner",
    ):
        assert fl in help_txt, f"Missing CLI flag {fl} in --help"

    a_def = parser.parse_args([])
    assert a_def.fused_moe_megakernel == "auto"
    assert a_def.fused_hc_cubin == "auto"
    assert a_def.fullattn_mega_cubin == "auto"
    assert a_def.speed_codesign == "auto"
    assert a_def.compressed_lmhead == "auto"
    assert a_def.fused_ple_cubin == "auto"
    assert a_def.cubin_autotuner == "auto"

    a_on = parser.parse_args([
        "--fused-moe-megakernel", "on",
        "--fused-hc-cubin", "on",
        "--fullattn-mega-cubin", "on",
        "--speed-codesign", "on",
        "--compressed-lmhead", "on",
        "--fused-ple-cubin", "on",
        "--cubin-autotuner", "on",
    ])
    assert a_on.fused_moe_megakernel == "on"
    assert a_on.fused_hc_cubin == "on"
    assert a_on.fullattn_mega_cubin == "on"
    assert a_on.speed_codesign == "on"
    assert a_on.compressed_lmhead == "on"
    assert a_on.fused_ple_cubin == "on"
    assert a_on.cubin_autotuner == "on"

    class _MockWave42Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "triton_backend": "native",
                "fused_moe_megakernel": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "router_cubin_calls": 40, "megakernel_launches": 40, "zero_spill_verified": True,
                },
                "fused_hc_residual_norm": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "post_residual_layers_patched": 40, "post_residual_calls": 80,
                    "total_cubin_launches": 80, "zero_spill_verified": True,
                },
                "fullattn_mega": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "b1_mega_calls": 10, "tree_mega_calls": 10,
                    "total_cubin_launches": 20, "zero_spill_verified": True,
                },
                "speed_codesign": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "status": "no_manifest", "layers_attached": 0,
                },
                "compressed_lmhead": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "status": "ready", "zero_startup_clustering": True,
                },
                "fused_ple_embed": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "burst8_ple_unlocked": True, "b1_gather_calls": 16,
                    "tree_gather_calls": 4, "vram_mib": 63.87, "hit_rate": 0.996,
                },
                "cubin_autotuner": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "rounds_run": 1, "kernels_promoted": 7,
                    "cumulative_speedup_x": 2.6573, "idle_job_registered": True,
                },
            }

    rt = _make_stub_runtime(_MockWave42Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["fused_moe_megakernel"]["zero_spill_verified"] is True
        assert health["fused_moe_megakernel"]["router_cubin_calls"] == 40
        assert health["fused_hc_residual_norm"]["post_residual_layers_patched"] == 40
        assert health["fullattn_mega"]["b1_mega_calls"] == 10
        assert health["speed_codesign"]["status"] == "no_manifest"
        assert health["compressed_lmhead"]["zero_startup_clustering"] is True
        assert health["fused_ple_embed"]["burst8_ple_unlocked"] is True
        assert health["fused_ple_embed"]["vram_mib"] == pytest.approx(63.87)
        assert health["cubin_autotuner"]["kernels_promoted"] == 7
        assert health["cubin_autotuner"]["idle_job_registered"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_wave43_cli_flags_and_health_telemetry() -> None:
    """Wave 43-WIRE (#244): All 7 Wave 43 CLI flags (`auto|on|off`) and `/health` telemetry blocks."""
    parser = s5.build_arg_parser()
    args_def = parser.parse_args([])
    for attr in (
        "deltanet_mega_cubin",
        "eagle_spectral_warmstart",
        "ple_burst8_engine",
        "moe_3tier_dispatcher",
        "iqhq_speedpack",
        "flash_prefill_gqa256",
        "markov_l2_pin",
    ):
        assert getattr(args_def, attr) == "auto"

    args_set = parser.parse_args(
        [
            "--deltanet-mega-cubin", "on",
            "--eagle-spectral-warmstart", "off",
            "--ple-burst8-engine", "on",
            "--moe-3tier-dispatcher", "off",
            "--iqhq-speedpack", "on",
            "--flash-prefill-gqa256", "on",
            "--markov-l2-pin", "off",
        ]
    )
    assert args_set.deltanet_mega_cubin == "on"
    assert args_set.eagle_spectral_warmstart == "off"
    assert args_set.ple_burst8_engine == "on"
    assert args_set.moe_3tier_dispatcher == "off"
    assert args_set.iqhq_speedpack == "on"
    assert args_set.flash_prefill_gqa256 == "on"
    assert args_set.markov_l2_pin == "off"

    class _MockWave43Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "cuda_graph_buckets": [512, 2048, 4096],
                "deltanet_mega_cubin": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "b1_mega_calls": 30, "tree_mega_calls": 10,
                    "b1_parity_ok": True, "tree_parity_ok": True,
                },
                "eagle_spectral_warmstart": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "completed_once": True, "solves_count": 1, "promotions_count": 1, "rollbacks_count": 0,
                },
                "ple_burst8_engine": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "status": "ready", "burst8_ple_unlocked": True, "hit_rate": 0.9939, "vram_mib": 16.0,
                },
                "moe_3tier_dispatcher": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "status": "ready", "ready_3tier_layers": 40, "dispatch_calls": 40, "parity_ok": True,
                },
                "iqhq_speedpack": {
                    "enabled": True, "mode": "on", "initialized": True, "status": "no_manifest",
                },
                "flash_prefill_gqa256": {
                    "enabled": True, "mode": "on", "initialized": True, "prefill_calls": 10, "parity_ok": True,
                },
                "markov_l2_pin": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "hooks_attached": 40, "prefetch_calls": 39, "l2_persist_cap_mb": 48.0, "iq_loss_pct": 0.0,
                },
            }

    rt = _make_stub_runtime(_MockWave43Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["cuda_graph_buckets"] == [512, 2048, 4096]
        assert health["deltanet_mega_cubin"]["b1_mega_calls"] == 30
        assert health["eagle_spectral_warmstart"]["promotions_count"] == 1
        assert health["ple_burst8_engine"]["burst8_ple_unlocked"] is True
        assert health["moe_3tier_dispatcher"]["ready_3tier_layers"] == 40
        assert health["iqhq_speedpack"]["status"] == "no_manifest"
        assert health["flash_prefill_gqa256"]["prefill_calls"] == 10
        assert health["markov_l2_pin"]["l2_persist_cap_mb"] == pytest.approx(48.0)
        assert health["markov_l2_pin"]["iq_loss_pct"] == 0.0
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_wave44_cli_flags_and_health_telemetry() -> None:
    """Wave 44-WIRE (#265): All 4 Wave 44 CLI flags (`auto|on|off`), `--help` formatting, and `/health` blocks."""
    parser = s5.build_arg_parser()
    help_txt = parser.format_help()
    for fl in (
        "--precond-lmhead-bnb",
        "--fused-fp8-multi-proj",
        "--tree-verify-commit-cubin",
        "--hlx-ir-supercompiler",
    ):
        assert fl in help_txt, f"Missing CLI flag {fl} in --help"

    args_def = parser.parse_args([])
    for attr in ("precond_lmhead_bnb", "fused_fp8_multi_proj", "tree_verify_commit_cubin", "hlx_ir_supercompiler"):
        assert getattr(args_def, attr) == "auto"

    args_set = parser.parse_args(
        [
            "--precond-lmhead-bnb", "on",
            "--fused-fp8-multi-proj", "off",
            "--tree-verify-commit-cubin", "on",
            "--hlx-ir-supercompiler", "off",
        ]
    )
    assert args_set.precond_lmhead_bnb == "on"
    assert args_set.fused_fp8_multi_proj == "off"
    assert args_set.tree_verify_commit_cubin == "on"
    assert args_set.hlx_ir_supercompiler == "off"

    class _MockWave44Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "precond_lmhead_bnb": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "rms_samples_observed": 128, "index_built": False, "zero_host_sync": True, "iq_loss_pct": 0.0,
                },
                "fused_fp8_multi_proj": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "status": "ready", "banks_packed": 40, "parity_ok": True, "iq_loss_pct": 0.0,
                },
                "tree_verify_commit_cubin": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "parity_ok": True, "verify_calls": 16, "kv_commit_calls": 16, "iq_loss_pct": 0.0,
                },
                "hlx_ir_supercompiler": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "egraph_rules": 40, "compiled_kernels": 5, "iq_loss_pct": 0.0,
                },
            }

    rt = _make_stub_runtime(_MockWave44Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["precond_lmhead_bnb"]["rms_samples_observed"] == 128
        assert health["precond_lmhead_bnb"]["zero_host_sync"] is True
        assert health["fused_fp8_multi_proj"]["banks_packed"] == 40
        assert health["fused_fp8_multi_proj"]["parity_ok"] is True
        assert health["tree_verify_commit_cubin"]["parity_ok"] is True
        assert health["tree_verify_commit_cubin"]["verify_calls"] == 16
        assert health["hlx_ir_supercompiler"]["egraph_rules"] == 40
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_wave45_cli_flags_and_health_telemetry() -> None:
    """Wave 45+46A/B WIRE (#301/#305): All 8 Wave 45+46 CLI flags (`auto|on|off`), `--help` formatting, and `/health` blocks."""
    parser = s5.build_arg_parser()
    help_txt = parser.format_help()
    for fl in (
        "--ple-uva-direct",
        "--ingest-prefill-turbo",
        "--fp8-tc-mma-gemm",
        "--pdl-layer-pipeline",
        "--burst8-spec-controller",
        "--elastic-vram-uva",
        "--spark-nvme-vram",
        "--hlx-v5-compiler",
    ):
        assert fl in help_txt, f"Missing CLI flag {fl} in --help"

    args_def = parser.parse_args([])
    for attr in (
        "ple_uva_direct",
        "ingest_prefill_turbo",
        "fp8_tc_mma_gemm",
        "pdl_layer_pipeline",
        "burst8_spec_controller",
        "elastic_vram_uva",
        "spark_nvme_vram",
        "hlx_v5_compiler",
    ):
        assert getattr(args_def, attr) == "auto"

    args_set = parser.parse_args(
        [
            "--ple-uva-direct", "on",
            "--ingest-prefill-turbo", "off",
            "--fp8-tc-mma-gemm", "on",
            "--pdl-layer-pipeline", "off",
            "--burst8-spec-controller", "on",
            "--elastic-vram-uva", "off",
            "--spark-nvme-vram", "on",
            "--hlx-v5-compiler", "off",
        ]
    )
    assert args_set.ple_uva_direct == "on"
    assert args_set.ingest_prefill_turbo == "off"
    assert args_set.fp8_tc_mma_gemm == "on"
    assert args_set.pdl_layer_pipeline == "off"
    assert args_set.burst8_spec_controller == "on"
    assert args_set.elastic_vram_uva == "off"
    assert args_set.spark_nvme_vram == "on"
    assert args_set.hlx_v5_compiler == "off"

    class _MockWave45Native:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()
            self.load_report = {"deltanet_fused_layers_patched": 30, "ple_gpu_triton_enabled": True}

        def kernel_telemetry(self) -> dict[str, Any]:
            return {
                "cuda_graph_buckets": [512, 2048, 4096],
                "ple_uva_direct": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "attached_layers": 1, "parity_ok": True, "burst8_ple_unlocked": True, "vram_mib": 18.96, "iq_loss_pct": 0.0,
                },
                "ingest_prefill_turbo": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "ple_layers_patched": 1, "moe_layers_patched": 40, "flash_prefill_gate_fixed": True, "iq_loss_pct": 0.0,
                },
                "fp8_tc_mma_gemm": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "precision": "fp8_accurate", "min_m": 4, "fp8_linears_patched": 120, "iq_loss_pct": 0.0,
                },
                "pdl_layer_pipeline": {
                    "enabled": True, "mode": "on", "initialized": True, "pdl_enabled": True, "iq_loss_pct": 0.0,
                },
                "burst8_spec_controller": {
                    "enabled": True, "mode": "on", "initialized": True, "burst_k": 8, "iq_loss_pct": 0.0,
                },
                "elastic_vram_uva": {
                    "enabled": True, "mode": "on", "initialized": True, "max_vram_gb": 24.0, "iq_loss_pct": 0.0,
                },
                "spark_nvme_vram": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "arch": "sm_121a", "weight_cache_policy": "cs_evict_first", "live_nvme_to_ring_expansion_x": 16.09, "iq_loss_pct": 0.0,
                },
                "hlx_v5_compiler": {
                    "enabled": True, "mode": "on", "initialized": True,
                    "arch": "sm_120a", "ptx_version": "8.7", "egraph_rules_total": 86, "iq_loss_pct": 0.0,
                },
            }

    rt = _make_stub_runtime(_MockWave45Native())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["cuda_graph_buckets"] == [512, 2048, 4096]
        assert health["ple_uva_direct"]["burst8_ple_unlocked"] is True
        assert health["ingest_prefill_turbo"]["flash_prefill_gate_fixed"] is True
        assert health["fp8_tc_mma_gemm"]["fp8_linears_patched"] == 120
        assert health["pdl_layer_pipeline"]["pdl_enabled"] is True
        assert health["burst8_spec_controller"]["burst_k"] == 8
        assert health["elastic_vram_uva"]["max_vram_gb"] == pytest.approx(24.0)
        assert health["spark_nvme_vram"]["weight_cache_policy"] == "cs_evict_first"
        assert health["hlx_v5_compiler"]["egraph_rules_total"] == 86
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)



# =============================================================================
# Qwen4 Native OpenAI Tool-Calling (#312): `<tools>` rendering + `<tool_call>` parsing (JSON & SSE)
# =============================================================================

_QWEN4_TEST_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "harness_search",
            "description": "Search the HELIX harness knowledge base.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]

_QWEN4_PARALLEL_XML = (
    "Let me check both.\n"
    "<tool_call>\n<function=harness_search>\n<parameter=query>\nqwen4 release notes\n</parameter>\n"
    "<parameter=top_k>\n5\n</parameter>\n</function>\n</tool_call>"
    "<tool_call>\n<function=read_file>\n<parameter=path>\ndocs/CHAT_PERFORMANCE.md\n</parameter>\n</function>\n</tool_call>"
)


def test_qwen4_tool_call_parser_xml_json_parallel_and_stream_filter_zero_leak() -> None:
    """Qwen4 native XML + JSON `<tool_call>` -> OpenAI `tool_calls`; streaming filter never leaks raw XML."""
    # 1. Parallel native XML (with JSON-decoded integer parameter) + leading prose kept as content
    content, calls = s5.parse_tool_calls_from_text(_QWEN4_PARALLEL_XML)
    assert content == "Let me check both."
    assert [c["id"] for c in calls] == ["call_0", "call_1"]
    assert all(c["type"] == "function" for c in calls)
    assert calls[0]["function"]["name"] == "harness_search"
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "qwen4 release notes", "top_k": 5}
    assert calls[1]["function"]["name"] == "read_file"
    assert json.loads(calls[1]["function"]["arguments"]) == {"path": "docs/CHAT_PERFORMANCE.md"}

    # 2. Pure single tool call -> `content=None`
    c_single, k_single = s5.parse_tool_calls_from_text(
        "<tool_call>\n<function=harness_search>\n<parameter=query>\nblackwell sm_120a\n</parameter>\n</function>\n</tool_call>"
    )
    assert c_single is None and len(k_single) == 1
    assert json.loads(k_single[0]["function"]["arguments"]) == {"query": "blackwell sm_120a"}

    # 3. JSON `<tool_call>{"name", "arguments"}</tool_call>` (dict and string arguments)
    c_json, k_json = s5.parse_tool_calls_from_text(
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>\n'
        '<tool_call>{"name": "harness_search", "arguments": "{\\"query\\": \\"ünïcode\\"}"}</tool_call>'
    )
    assert c_json is None
    assert [k["function"]["name"] for k in k_json] == ["read_file", "harness_search"]
    assert json.loads(k_json[0]["function"]["arguments"]) == {"path": "a.py"}
    assert "ünïcode" in k_json[1]["function"]["arguments"]  # ensure_ascii=False

    # 4. Non-tool text is untouched; unparseable block is preserved verbatim (zero silent data loss)
    assert s5.parse_tool_calls_from_text("The answer is 4.") == ("The answer is 4.", [])
    bad = "<tool_call>\nnot a call\n</tool_call>"
    assert s5.parse_tool_calls_from_text(bad) == (bad, [])

    # 5. Streaming filter: 1-char chunks (split `<tool_` + `call>` boundaries) -> zero XML leak into content
    for chunking in (1, 3, 7, len(_QWEN4_PARALLEL_XML)):
        flt = s5.ToolCallStreamFilter()
        vis_parts = [
            flt.feed(_QWEN4_PARALLEL_XML[i : i + chunking]) for i in range(0, len(_QWEN4_PARALLEL_XML), chunking)
        ]
        tail, s_calls = flt.finish()
        streamed = "".join(vis_parts) + tail
        assert "<tool_call>" not in streamed and "<function=" not in streamed and "<tool_" not in streamed
        assert streamed.strip() == "Let me check both."
        assert [c["function"]["name"] for c in s_calls] == ["harness_search", "read_file"]

    # 6. Text that merely looks like a tag prefix (`<tool` / `a < b`) is flushed back as plain content
    flt_plain = s5.ToolCallStreamFilter()
    out_plain = "".join(flt_plain.feed(ch) for ch in "if a < b use <tool")
    tail_plain, calls_plain = flt_plain.finish()
    assert out_plain + tail_plain == "if a < b use <tool" and calls_plain == []
    assert s5._tool_calling_active(_QWEN4_TEST_TOOLS, "auto") is True
    assert s5._tool_calling_active(_QWEN4_TEST_TOOLS, "none") is False
    assert s5._tool_calling_active([], "auto") is False


def test_qwen4_tools_prompt_rendering_tool_role_history_and_tool_choice() -> None:
    """Official Qwen4 `<tools>` block, historical `tool_calls` XML, `role="tool"` `<tool_response>`, `tool_choice`."""
    from qwen_learning.qwen4_e8_native_runtime import Qwen4TiktokenTokenizer

    history = [
        {"role": "system", "content": "You are HELIX."},
        {"role": "user", "content": "Find the release notes."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "harness_search", "arguments": '{"query": "release notes", "top_k": 3}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "Qwen4 shipped native tool calling."},
    ]
    native_tok = Qwen4TiktokenTokenizer(None, vocab_size=512)
    generic_tok = s5.LocalTokenizerAdapter(None, 512)
    for prompt in (native_tok.format_chat(history, tools=_QWEN4_TEST_TOOLS), generic_tok.format_chat_prompt(history, tools=_QWEN4_TEST_TOOLS)):
        assert prompt.startswith("<|im_start|>system\nYou are HELIX.")
        assert (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        ) in prompt
        assert json.dumps(_QWEN4_TEST_TOOLS[0], ensure_ascii=False) + "\n" in prompt
        assert json.dumps(_QWEN4_TEST_TOOLS[1], ensure_ascii=False) + "\n</tools>" in prompt
        assert (
            "If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
            "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ) in prompt
        assert prompt.count("</tools>\n\nIf you choose to call a function") == 1
        assert (
            "<|im_start|>assistant\n<tool_call>\n<function=harness_search>\n<parameter=query>\nrelease notes\n"
            "</parameter>\n<parameter=top_k>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ) in prompt
        assert "<|im_start|>user\n<tool_response>\nQwen4 shipped native tool calling.\n</tool_response><|im_end|>\n" in prompt

    # Native encode_chat keeps tool schemas as data (anti-injection) yet produces boundaries cleanly
    ids, bounds = native_tok.encode_chat(history, tools=_QWEN4_TEST_TOOLS, return_boundaries=True)
    assert len(ids) > 0 and len(bounds) >= 1

    # No leading system message -> a system turn is synthesized carrying the `<tools>` block
    p_nosys = native_tok.format_chat(history[1:2], tools=_QWEN4_TEST_TOOLS)
    assert p_nosys.startswith("<|im_start|>system\nReasoning effort is set to") and "<tools>" in p_nosys
    g_nosys = generic_tok.format_chat_prompt(history[1:2], tools=_QWEN4_TEST_TOOLS)
    assert g_nosys.startswith("<|im_start|>system\n# Tools") and "<tools>" in g_nosys

    # tool_choice: none hides tools; required forces a call; specific narrows + forces that function
    assert "<tools>" not in native_tok.format_chat(history[1:2], tools=_QWEN4_TEST_TOOLS, tool_choice="none")
    assert "You must call at least one of the functions above." in native_tok.format_chat(
        history[1:2], tools=_QWEN4_TEST_TOOLS, tool_choice="required"
    )
    p_pick = native_tok.format_chat(
        history[1:2], tools=_QWEN4_TEST_TOOLS, tool_choice={"type": "function", "function": {"name": "read_file"}}
    )
    assert '"name": "read_file"' in p_pick and '"name": "harness_search"' not in p_pick
    assert "You must call the function `read_file`." in p_pick

    # Without tools the prompt is byte-identical to the legacy rendering (prefix-cache stable!)
    plain = [{"role": "user", "content": "hi"}]
    assert native_tok.format_chat(plain) == native_tok.format_chat(plain, tools=None)
    assert "# Tools" not in native_tok.format_chat(plain)
    assert generic_tok.format_chat_prompt(plain) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def _http_sse_raw_chunks(url: str, payload: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    chunks: list[dict[str, Any]] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            if line[6:] == "[DONE]":
                saw_done = True
                break
            chunks.append(json.loads(line[6:]))
    return chunks, saw_done


def test_qwen4_native_tool_calling_openai_http_json_and_sse_streaming() -> None:
    """End-to-end `/v1/chat/completions` with `tools`: OpenAI `tool_calls`, `finish_reason="tool_calls"`, zero XML leak."""
    recorded: list[dict[str, Any]] = []
    split_chunks = [
        "Let me check both.\n<tool_",
        "call>\n<function=harness_search>\n<parameter=query>\nqwen4 release notes\n</parameter>\n",
        "<parameter=top_k>\n5\n</parameter>\n</function>\n</tool_call><tool",
        "_call>\n<function=read_file>\n<parameter=path>\ndocs/CHAT_PERFORMANCE.md\n</parameter>\n</function>\n</tool_call>",
    ]
    assert "".join(split_chunks) == _QWEN4_PARALLEL_XML

    class _MockQwen4ToolNative:
        def __init__(self) -> None:
            self.tokenizer = _MockNativeTokenizer()

        def stream_generate_chat(self, messages: Any, **kwargs: Any) -> Any:
            recorded.append({"messages": messages, **kwargs})
            tok_ids = list(range(40, 40 + len(split_chunks)))
            for tid, ch in zip(tok_ids, split_chunks):
                yield {"type": "delta", "text": ch, "token_id": tid}
            yield {"type": "done", "result": _MockNativeResult("".join(split_chunks), tok_ids)}

    rt = _make_stub_runtime(_MockQwen4ToolNative())
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)
    port = int(srv.server_address[1])
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    msgs = [{"role": "user", "content": "Find the release notes and read the perf doc."}]
    try:
        # 1. Non-streaming JSON
        st, _, resp = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": msgs, "tools": _QWEN4_TEST_TOOLS, "tool_choice": "auto", "max_tokens": 64},
        )
        assert st == 200
        choice = resp["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] == "Let me check both."
        tcs = choice["message"]["tool_calls"]
        assert [t["id"] for t in tcs] == ["call_0", "call_1"]
        assert [t["function"]["name"] for t in tcs] == ["harness_search", "read_file"]
        assert json.loads(tcs[0]["function"]["arguments"]) == {"query": "qwen4 release notes", "top_k": 5}
        assert recorded[-1]["tools"] == _QWEN4_TEST_TOOLS and recorded[-1]["tool_choice"] == "auto"

        # 2. Streaming SSE: zero `<tool_call>` leak into `delta.content`, proper `delta.tool_calls` + finish
        chunks, saw_done = _http_sse_raw_chunks(
            f"{base}/v1/chat/completions",
            {"messages": msgs, "tools": _QWEN4_TEST_TOOLS, "stream": True, "max_tokens": 64},
        )
        assert saw_done is True
        streamed_content = "".join(
            str((c["choices"][0].get("delta") or {}).get("content") or "") for c in chunks
        )
        assert "<tool_call>" not in streamed_content and "<function=" not in streamed_content
        assert "<tool" not in streamed_content and "</tool_call>" not in streamed_content
        assert streamed_content.strip() == "Let me check both."
        delta_calls = [
            tc for c in chunks for tc in ((c["choices"][0].get("delta") or {}).get("tool_calls") or [])
        ]
        assert [d["index"] for d in delta_calls] == [0, 1]
        assert [d["id"] for d in delta_calls] == ["call_0", "call_1"]
        assert all(d["type"] == "function" for d in delta_calls)
        assert [d["function"]["name"] for d in delta_calls] == ["harness_search", "read_file"]
        assert json.loads(delta_calls[1]["function"]["arguments"]) == {"path": "docs/CHAT_PERFORMANCE.md"}
        finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"][0].get("finish_reason")]
        assert finishes == ["tool_calls"]

        # 3. Without `tools` the legacy text path is untouched (raw text, finish_reason=stop, no tool_calls)
        st_p, _, resp_p = _http_json(
            f"{base}/v1/chat/completions", method="POST", payload={"messages": msgs, "max_tokens": 64}
        )
        assert st_p == 200
        assert resp_p["choices"][0]["finish_reason"] == "stop"
        assert "tool_calls" not in resp_p["choices"][0]["message"]
        assert "tools" not in recorded[-1]

        # 4. `tool_choice="none"` -> tools forwarded (hidden in prompt) but no parsing
        st_n, _, resp_n = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            payload={"messages": msgs, "tools": _QWEN4_TEST_TOOLS, "tool_choice": "none", "max_tokens": 64},
        )
        assert st_n == 200 and "tool_calls" not in resp_n["choices"][0]["message"]

        # 5. Malformed `tools` -> clean 400
        st_bad, _, resp_bad = _http_json(
            f"{base}/v1/chat/completions", method="POST", payload={"messages": msgs, "tools": "harness_search"}
        )
        assert st_bad == 400 and "tools" in json.dumps(resp_bad)
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_rtx5090_8192_cuda_graph_bucket_and_64_aligned_10b_context() -> None:
    """RTX 5090 defaults to `(512, 2048, 4096, 8192)` CUDAGraph buckets; `10b` tier = exact `10 * 2^30` (64-aligned)."""
    from qwen_learning.qwen4_e8_native_runtime import HARDWARE_PROFILES, KV_TIER_INFO, MAX_CONTEXT_TOKENS_10B_PAGED

    p5090 = HARDWARE_PROFILES["rtx5090-max-speed"]
    assert tuple(p5090["cuda_graph_buckets"]) == (512, 2048, 4096, 8192)
    assert int(p5090["cuda_graph_max_kv_len"]) == 8192
    assert tuple(HARDWARE_PROFILES["spark-gb10-max-speed"]["cuda_graph_buckets"]) == (512, 2048, 4096, 8192)
    # The user's real 2,211-token tool prompt now fits a CUDAGraph bucket on RTX 5090
    assert min(b for b in p5090["cuda_graph_buckets"] if b >= 2211 + 1024) == 4096
    assert min(b for b in p5090["cuda_graph_buckets"] if b >= 2211 + 4096) == 8192

    assert MAX_CONTEXT_TOKENS_10B_PAGED == s5.MAX_CONTEXT_TOKENS_10B_PAGED == 10_737_418_240 == 10 * 1024 ** 3
    assert s5.MAX_CONTEXT_TOKENS_10B_PAGED % s5.KV_PAGE_TOKENS == 0
    assert KV_TIER_INFO["10b"][1] == 10_737_418_240
    assert s5.KV_TIER_MAX_CONTEXT_TOKENS["10b"] == 10_737_418_240
    assert s5._resolve_kv_spec("fractal100m", "10b")[1] == 10_737_418_240
    assert s5.MAX_CONTEXT_TOKENS_10B == 10_000_000_000  # legacy decimal constant still importable/supported
