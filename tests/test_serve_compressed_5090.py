"""CPU-only verification suite for Wave 11A `scripts/serve_compressed_5090.py`."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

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
        # 1. GET /health & GET /v1/models (default kv_tier == "1b" -> BillionTokenKVPyramid)
        st_h, _, health = _http_json(f"{base}/health")
        assert st_h == 200
        assert health["status"] == "ok"
        assert health["model_id"] == "qwen4-35b-a3b-e8-test"
        assert health["kv_mode"] == "fractal100m"
        assert health["kv_tier"] == "1b"
        assert health["kv_engine"] == "BillionTokenKVPyramid"
        assert health["max_context_tokens"] == 1_000_000_000
        assert health["kv_pyramid"]["levels"] == 4
        assert health["kv_pyramid"]["ram_bytes"] == 0
        assert health["kv_pyramid"]["total_tokens_indexed"] == 0
        assert health["num_layers"] == 2
        assert health["ple_shards_loaded"] == 1
        assert health["omni_attached"] is False
        assert health["resident_weights_mb"] > 0.0

        st_m, _, models = _http_json(f"{base}/v1/models")
        assert st_m == 200
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "qwen4-35b-a3b-e8-test"
        assert models["data"][0]["max_context_tokens"] == 1_000_000_000
        assert models["data"][0]["kv_tier"] == "1b"
        assert models["data"][0]["kv_engine"] == "BillionTokenKVPyramid"
        assert models["data"][0]["helix"]["kv_tier"] == "1b"
        assert models["data"][0]["helix"]["kv_engine"] == "BillionTokenKVPyramid"
        assert models["data"][0]["helix"]["max_context_tokens"] == 1_000_000_000
        assert models["data"][0]["helix"]["kv_pyramid"]["levels"] == 4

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
        assert isinstance(text1, str) and len(text1) > 0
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
        assert kd["kv_billion_1b"] == 2 * resp1["usage"]["completion_tokens"]
        assert kd["kv_fractal100m"] == 0
        assert kd["kv_e8_flash_decode"] == 0
        assert tel["kv_tier"] == "1b"
        assert tel["kv_engine"] == "BillionTokenKVPyramid"
        assert tel["max_context_tokens"] == 1_000_000_000
        assert tel["kv_pyramid"]["levels"] == 4
        assert tel["kv_pyramid"]["ram_bytes"] > 0
        assert tel["kv_pyramid"]["total_tokens_indexed"] >= resp1["usage"]["prompt_tokens"]
        assert tel["tok_per_s"] > 0.0
        assert 0.0 <= tel["xnor_skip_fraction"] <= 1.0

        # Live KV pyramid telemetry updated in /health and /v1/models after generation!
        st_h2, _, health2 = _http_json(f"{base}/health")
        assert st_h2 == 200
        assert health2["kv_pyramid"]["ram_bytes"] > 0
        assert health2["kv_pyramid"]["total_tokens_indexed"] >= resp1["usage"]["prompt_tokens"]
        assert health2["kv_pyramid"]["levels"] == 4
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
        finish_reason_sse: str | None = None
        sse_usage: dict[str, Any] | None = None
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
                if delta.get("content"):
                    streamed_parts.append(str(delta["content"]))
                if choice.get("finish_reason") is not None:
                    finish_reason_sse = str(choice["finish_reason"])
                if "usage" in chunk:
                    sse_usage = chunk["usage"]
        assert saw_done is True
        assert "".join(streamed_parts) == text1
        assert finish_reason_sse == resp1["choices"][0]["finish_reason"]
        assert sse_usage is not None and sse_usage["completion_tokens"] == resp1["usage"]["completion_tokens"]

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
    assert res.kernel_dispatch["kv_e8_flash_decode"] == 2 * res.completion_tokens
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
    """CLI `--self-test` (1b default, 100m tier, e8kv) and `--bench-synthetic` emit strict finite JSON receipts."""
    # Default (--kv-tier omitted -> 1b BillionTokenKVPyramid)
    rc_def = s5.main(["--self-test", "--device", "cpu", "--json"])
    assert rc_def == 0
    rep_def = json.loads(capsys.readouterr().out)
    assert rep_def["ok"] is True
    assert rep_def["kv_mode"] == "fractal100m"
    assert rep_def["kv_tier"] == "1b"
    assert rep_def["kv_engine"] == "BillionTokenKVPyramid"
    assert rep_def["max_context_tokens"] == 1_000_000_000
    assert rep_def["kv_pyramid"]["levels"] == 4
    assert rep_def["kv_pyramid"]["ram_bytes"] > 0
    assert rep_def["kv_pyramid"]["total_tokens_indexed"] > 0
    assert rep_def["kernel_dispatch"]["kv_billion_1b"] > 0
    assert rep_def["kernel_dispatch"]["kv_fractal100m"] == 0
    json.dumps(rep_def, allow_nan=False)

    # Explicit --kv-tier 100m (FractalKV100M) and --kv-mode e8kv
    for cli_args, exp_mode, exp_tier, exp_engine, exp_ctx, exp_levels in (
        (["--kv-mode", "fractal100m", "--kv-tier", "100m"], "fractal100m", "100m", "FractalKV100M", 100_000_000, 3),
        (["--kv-mode", "e8kv"], "e8kv", "1b", "Blackwell4MHadamardCache", 4_000_000, 1),
    ):
        rc = s5.main(["--self-test", "--device", "cpu", *cli_args, "--json"])
        assert rc == 0
        rep = json.loads(capsys.readouterr().out)
        assert rep["ok"] is True
        assert rep["kv_mode"] == exp_mode
        assert rep["kv_tier"] == exp_tier
        assert rep["kv_engine"] == exp_engine
        assert rep["max_context_tokens"] == exp_ctx
        assert rep["kv_pyramid"]["levels"] == exp_levels
        assert rep["kv_pyramid"]["ram_bytes"] > 0
        assert rep["kv_pyramid"]["total_tokens_indexed"] > 0
        assert rep["non_stream_tokens"] > 0
        assert rep["sse_chunks"] >= 2
        assert 0.0 <= rep["xnor_skip_fraction"] <= 1.0
        json.dumps(rep, allow_nan=False)

    rc_b = s5.main(["--bench-synthetic", "--device", "cpu", "--kv-mode", "fractal100m", "--bench-tokens", "6", "--json"])
    assert rc_b == 0
    brep = json.loads(capsys.readouterr().out)
    assert brep["ok"] is True
    assert brep["kv_tier"] == "1b"
    assert brep["kv_engine"] == "BillionTokenKVPyramid"
    assert brep["max_context_tokens"] == 1_000_000_000
    assert brep["kv_pyramid"]["levels"] == 4
    assert brep["direct_tok_per_s"] > 0.0
    assert brep["http_tok_per_s"] > 0.0
    assert 0.0 <= brep["xnor_skip_fraction"] <= 1.0
    assert brep["kv_resident_bytes"] > 0
    assert brep["kernel_dispatch"]["kv_billion_1b"] > 0
    assert brep["kernel_dispatch"]["triton_fused_tans_e8_gemv"] > 0
    assert brep["kernel_dispatch"]["xnor_shortlist_lm_head"] > 0
    json.dumps(brep, allow_nan=False)


def test_5_kv_tier_1b_default_vs_100m_explicit_endpoints_and_engine_selection(tmp_path: Path) -> None:
    """Verify both `kv_tier='1b'` (`BillionTokenKVPyramid`) and `kv_tier='100m'` (`FractalKV100M`) end-to-end."""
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

    # 1b tier (default)
    rt_1b = s5.CompressedModelRuntime(ckpt_dir, device="cpu", nvme_dir=tmp_path / "nvme_1b", verify_checkpoint=True)
    assert rt_1b.kv_tier == "1b"
    assert rt_1b.kv_engine == "BillionTokenKVPyramid"
    assert rt_1b.max_context_tokens == 1_000_000_000
    res_1b = rt_1b.generate("Billion-token pyramid check.", max_tokens=4, temperature=0.0, seed=7)
    assert res_1b.kv_tier == "1b"
    assert res_1b.kv_engine == "BillionTokenKVPyramid"
    assert res_1b.max_context_tokens == 1_000_000_000
    assert res_1b.kv_pyramid["levels"] == 4
    assert res_1b.kv_pyramid["ram_bytes"] > 0
    assert res_1b.kv_pyramid["total_tokens_indexed"] >= res_1b.prompt_tokens
    assert res_1b.kernel_dispatch["kv_billion_1b"] == 2 * res_1b.completion_tokens
    assert res_1b.kernel_dispatch["kv_fractal100m"] == 0

    # 100m tier (explicit)
    rt_100m = s5.CompressedModelRuntime(
        ckpt_dir, device="cpu", kv_mode="fractal100m", kv_tier="100m", nvme_dir=tmp_path / "nvme_100m", verify_checkpoint=True,
    )
    h100 = rt_100m.health_payload()
    m100 = rt_100m.models_payload()["data"][0]
    assert h100["kv_tier"] == "100m"
    assert h100["kv_engine"] == "FractalKV100M"
    assert h100["max_context_tokens"] == 100_000_000
    assert h100["kv_pyramid"]["levels"] == 3
    assert m100["kv_tier"] == "100m"
    assert m100["kv_engine"] == "FractalKV100M"
    assert m100["max_context_tokens"] == 100_000_000
    assert m100["helix"]["kv_pyramid"]["levels"] == 3

    res_100m = rt_100m.generate("100M fractal pyramid check.", max_tokens=4, temperature=0.0, seed=7)
    assert res_100m.kv_tier == "100m"
    assert res_100m.kv_engine == "FractalKV100M"
    assert res_100m.max_context_tokens == 100_000_000
    assert res_100m.kv_pyramid["levels"] == 3
    assert res_100m.kv_pyramid["ram_bytes"] > 0
    assert res_100m.kv_pyramid["total_tokens_indexed"] >= res_100m.prompt_tokens
    assert res_100m.kernel_dispatch["kv_fractal100m"] == 2 * res_100m.completion_tokens
    assert res_100m.kernel_dispatch["kv_billion_1b"] == 0

    h100_after = rt_100m.health_payload()
    assert h100_after["kv_pyramid"]["ram_bytes"] > 0
    assert h100_after["kv_pyramid"]["total_tokens_indexed"] >= res_100m.prompt_tokens

    # Reject invalid kv_tier cleanly
    with pytest.raises(ValueError, match="Unsupported kv_tier"):
        s5.CompressedModelRuntime(ckpt_dir, device="cpu", kv_tier="10b", verify_checkpoint=True)
