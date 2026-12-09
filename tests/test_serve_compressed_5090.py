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
        assert health["max_context_tokens"] == 10_000_000_000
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
        assert "max_ctx=10,000,000,000" in banner
        assert "consolidated_blocks=0" in banner
        assert "evicted_bytes=0" in banner

        st_m, _, models = _http_json(f"{base}/v1/models")
        assert st_m == 200
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "qwen4-35b-a3b-e8-test"
        assert models["data"][0]["max_context_tokens"] == 10_000_000_000
        assert models["data"][0]["kv_tier"] == "10b"
        assert models["data"][0]["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert models["data"][0]["consolidated_blocks"] == 0
        assert models["data"][0]["evicted_bytes"] == 0
        assert models["data"][0]["helix"]["kv_tier"] == "10b"
        assert models["data"][0]["helix"]["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert models["data"][0]["helix"]["max_context_tokens"] == 10_000_000_000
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
        assert kd["kv_ten_billion_10b"] == 2 * resp1["usage"]["completion_tokens"]
        assert kd["kv_billion_1b"] == 0
        assert kd["kv_fractal100m"] == 0
        assert kd["kv_e8_flash_decode"] == 0
        assert tel["kv_tier"] == "10b"
        assert tel["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert tel["max_context_tokens"] == 10_000_000_000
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
                if delta.get("content"):
                    streamed_parts.append(str(delta["content"]))
                if choice.get("finish_reason") is not None:
                    finish_reason_sse = str(choice["finish_reason"])
                if "usage" in chunk:
                    sse_usage = chunk["usage"]
                if "helix_telemetry" in chunk:
                    sse_tel = chunk["helix_telemetry"]
        assert saw_done is True
        assert "".join(streamed_parts) == text1
        assert finish_reason_sse == resp1["choices"][0]["finish_reason"]
        assert sse_usage is not None and sse_usage["completion_tokens"] == resp1["usage"]["completion_tokens"]
        assert sse_tel is not None
        assert sse_tel["kv_tier"] == "10b"
        assert sse_tel["kv_engine"] == "HelixTenBillionMemoryEngine"
        assert sse_tel["max_context_tokens"] == 10_000_000_000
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
    assert rep_def["max_context_tokens"] == 10_000_000_000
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
    assert brep["max_context_tokens"] == 10_000_000_000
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
    assert rt_10b.max_context_tokens == 10_000_000_000
    h10b = rt_10b.health_payload()
    m10b = rt_10b.models_payload()["data"][0]
    assert h10b["kv_tier"] == "10b"
    assert h10b["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert h10b["max_context_tokens"] == 10_000_000_000
    assert h10b["consolidated_blocks"] == 0
    assert h10b["evicted_bytes"] == 0
    assert h10b["kv_pyramid"]["levels"] == 4
    assert m10b["kv_tier"] == "10b"
    assert m10b["kv_engine"] == "HelixTenBillionMemoryEngine"
    assert m10b["max_context_tokens"] == 10_000_000_000
    assert m10b["consolidated_blocks"] == 0
    assert m10b["evicted_bytes"] == 0
    assert m10b["helix"]["kv_pyramid"]["levels"] == 4

    res_10b = rt_10b.generate("Ten-billion-token memory engine check.", max_tokens=4, temperature=0.0, seed=7)
    assert res_10b.kv_tier == "10b"
    assert res_10b.kv_engine == "HelixTenBillionMemoryEngine"
    assert res_10b.max_context_tokens == 10_000_000_000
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
        assert sess.max_context_tokens == 10_000_000_000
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
            assert tel["max_context_tokens"] == 10_000_000_000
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
