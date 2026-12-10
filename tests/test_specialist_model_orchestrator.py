"""Comprehensive CPU test suite for `qwen_learning/specialist_model_orchestrator.py`."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import threading

import pytest

from qwen_learning.specialist_model_orchestrator import (
    CORE_LLM_PROFILES,
    CompressionGateError,
    CoreLLMProfile,
    CorePurityViolationError,
    HARDWARE_PROFILES,
    MIN_VERIFIED_COSINE_FIDELITY,
    SIMULTANEOUS_FLEET_VRAM_CEILING_GIB,
    SpecialistDispatchError,
    SpecialistModelOrchestrator,
    SpecialistModelSpec,
    SpecialistToolRequest,
    VRAMBudgetError,
    VRAMBudgetedLRUManager,
    WAVE24A_SPECIALIST_SPECS,
    benchmark_specialist_orchestrator,
    build_default_core_llm,
    build_wave24a_specialist_specs,
    format_qwen4_tool_call,
    format_qwen4_tool_response,
    parse_qwen4_tool_calls,
    verify_checkpoint_compression_gate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "qwen_learning" / "specialist_model_orchestrator.py"
HELIX_TOKEN_RE = re.compile(r"HELIX_[A-Z0-9_]+")


# =============================================================================
# 1. Hygiene, Lazy Imports & Wave 24A Footprint Verification
# =============================================================================


def test_zero_top_level_heavy_imports_and_clean_hygiene() -> None:
    import ast

    raw_bytes = MODULE_PATH.read_bytes()
    assert b"\r" not in raw_bytes, "Module must use strict LF line endings"
    text = raw_bytes.decode("utf-8")
    assert HELIX_TOKEN_RE.findall(text) == [], "Must contain zero unregistered HELIX_* tokens"

    # AST check: module itself has ZERO top-level torch/triton/numpy/scipy/transformers imports
    tree = ast.parse(text)
    forbidden = {"torch", "triton", "numpy", "scipy", "transformers"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    # Subprocess clean-import test: importing module must NOT import torch or triton
    code = (
        "import sys, json\n"
        "import qwen_learning.specialist_model_orchestrator as m\n"
        "loaded = {k: (k in sys.modules) for k in ('torch', 'triton')}\n"
        "print(json.dumps({'version': m.VERSION, 'loaded': loaded}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["loaded"] == {"torch": False, "triton": False}


def test_wave24a_verified_footprints_exact_match() -> None:
    specs = {s.model_id: s for s in build_wave24a_specialist_specs()}
    assert len(specs) == 6
    expected_rounded_2dp = {
        "qwen3-tts": 0.30,
        "ace-step-1.5": 0.74,
        "hunyuan3d-2.1": 0.90,
        "trellis-2-4b": 0.76,
        "wan2.2-t2v-a14b": 1.98,
        "hunyuan-image-3.0": 3.22,
    }
    for mid, exp_2dp in expected_rounded_2dp.items():
        assert mid in specs
        assert round(specs[mid].compressed_gib, 2) == exp_2dp
        assert specs[mid].verified_cosine_fidelity >= MIN_VERIFIED_COSINE_FIDELITY
        assert specs[mid].compression_vs_bf16_x > 10.0

    total_gib = sum(s.compressed_gib for s in specs.values())
    assert round(total_gib, 3) == 7.894
    assert round(total_gib, 2) == 7.89

    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
    summary = orch.fleet_footprint_summary()
    assert summary["num_specialists"] == 6
    assert summary["total_compressed_gib"] == 7.894
    assert summary["simultaneous_residency_plus_peak_scratch_gib"] < SIMULTANEOUS_FLEET_VRAM_CEILING_GIB
    assert summary["fits_under_11_gib_vram"] is True
    assert summary["fits_specialist_budget_simultaneously"] is True
    assert summary["combined_compression_vs_bf16_x"] > 30.0
    assert summary["all_pass_quality_gate"] is True


# =============================================================================
# 2. Pure Core Reasoning LLM Isolation & Fail-Closed Guards
# =============================================================================


def test_core_llm_purity_guards_reject_contamination() -> None:
    qwen = build_default_core_llm("qwen4-35b-a3b-e8")
    kimi = build_default_core_llm("kimi-k3.1-pro-e8")
    assert qwen.omni_adapter_attached is False
    assert qwen.stolen_expert_slots == 0
    assert qwen.backbone_logit_drift == 0.0
    assert kimi.compressed_vram_gib == 49.85

    with pytest.raises(CorePurityViolationError):
        CoreLLMProfile(
            model_id="bad-core",
            display_name="BadCore",
            architecture="test",
            total_params_b=35.0,
            active_params_b=3.0,
            raw_bf16_gib=70.0,
            compressed_vram_gib=16.05,
            kv_reserve_gib=3.5,
            compression_scheme="e8",
            omni_adapter_attached=True,
        )

    with pytest.raises(CorePurityViolationError):
        CoreLLMProfile(
            model_id="bad-core-2",
            display_name="BadCore2",
            architecture="test",
            total_params_b=35.0,
            active_params_b=3.0,
            raw_bf16_gib=70.0,
            compressed_vram_gib=16.05,
            kv_reserve_gib=3.5,
            compression_scheme="e8",
            stolen_expert_slots=64,
        )

    with pytest.raises(CorePurityViolationError):
        CoreLLMProfile(
            model_id="bad-core-3",
            display_name="BadCore3",
            architecture="test",
            total_params_b=35.0,
            active_params_b=3.0,
            raw_bf16_gib=70.0,
            compressed_vram_gib=16.05,
            kv_reserve_gib=3.5,
            compression_scheme="e8",
            backbone_logit_drift=1e-3,
        )

    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
    with pytest.raises(CorePurityViolationError):
        orch.attach_omni_adapter_to_core("cortical_bridge")


def test_compression_quality_gate_rejects_uncompressed_or_degraded_specialists() -> None:
    base = dict(WAVE24A_SPECIALIST_SPECS[0])
    # Uncompressed specialist must fail closed
    with pytest.raises(CompressionGateError):
        bad = dict(base, compressed_gib=base["raw_bf16_gib"])
        SpecialistModelSpec(**bad)

    # Low fidelity specialist must fail closed
    with pytest.raises(CompressionGateError):
        bad = dict(base, verified_cosine_fidelity=0.92)
        SpecialistModelSpec(**bad)

    # Missing compression codec or improvement stage must fail closed
    with pytest.raises(CompressionGateError):
        bad = dict(base, primary_codecs=())
        SpecialistModelSpec(**bad)
    with pytest.raises(CompressionGateError):
        bad = dict(base, improvement_stages=())
        SpecialistModelSpec(**bad)


# =============================================================================
# 3. VRAM-Budgeted LRU Residency Manager (RTX 5090, DGX Spark & Tight Eviction)
# =============================================================================


def test_rtx_5090_and_dgx_spark_simultaneous_residency_without_starving_core() -> None:
    # RTX 5090 32 GB + Qwen4-35B-A3B-E8 (16.05 GiB + 3.50 GiB KV = 19.55 GiB protected; 10.95 GiB specialist pool)
    orch_5090 = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
    preload_5090 = orch_5090.preload_fleet()
    assert preload_5090["all_simultaneously_resident"] is True
    assert preload_5090["resident_count"] == 6
    assert preload_5090["resident_vram_gib"] == 7.894
    assert preload_5090["evictions"] == ()
    assert preload_5090["primary_llm_starved"] is False
    snap_5090 = orch_5090.residency_snapshot()
    assert snap_5090.primary_protected_gib == 19.55
    assert snap_5090.total_allocated_gib == pytest.approx(27.444, abs=1e-4)
    assert snap_5090.total_allocated_gib <= snap_5090.effective_vram_gib

    # DGX Spark 128 GB + Kimi-K3.1-Pro-E8 (49.85 GiB + 16.0 GiB KV = 65.85 GiB protected)
    orch_spark = SpecialistModelOrchestrator(hardware_id="dgx_spark_128gb", core_llm="kimi-k3.1-pro-e8")
    preload_spark = orch_spark.preload_fleet(pin_all=True)
    assert preload_spark["all_simultaneously_resident"] is True
    assert preload_spark["resident_vram_gib"] == 7.894
    assert preload_spark["primary_llm_starved"] is False
    snap_spark = orch_spark.residency_snapshot()
    assert snap_spark.remaining_system_headroom_gib > 40.0

    # Refusing Kimi-K3.1-Pro-E8 on RTX 5090 32 GB (cannot fit core LLM!)
    with pytest.raises(VRAMBudgetError):
        SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="kimi-k3.1-pro-e8")

    # Refusing specialist budget that would encroach on primary LLM reserve
    with pytest.raises(VRAMBudgetError):
        SpecialistModelOrchestrator(
            hardware_id="rtx_5090_32gb",
            core_llm="qwen4-35b-a3b-e8",
            specialist_budget_gib=12.0,  # 19.55 + 12.0 = 31.55 > 30.5 GiB!
        )


def test_lru_eviction_pinning_mru_promotion_and_hooks() -> None:
    load_events: list[str] = []
    unload_events: list[str] = []

    orch = SpecialistModelOrchestrator(
        hardware_id="rtx_5090_32gb",
        core_llm="qwen4-35b-a3b-e8",
        specialist_budget_gib=5.0,
        load_defaults=False,
    )
    for spec in build_wave24a_specialist_specs():
        orch.register_specialist(
            spec,
            load_hook=lambda s: (load_events.append(s.model_id), {"loaded": s.model_id})[1],
            unload_hook=lambda s, _h: unload_events.append(s.model_id),
        )

    # Pin qwen3-tts (0.296 GiB) so LRU must NEVER evict it
    orch.pin_specialist("qwen3-tts")
    # Load ace-step-1.5 (0.742 GiB) then hunyuan3d-2.1 (0.900 GiB) -> total 1.938 GiB
    orch.vram_manager.load("ace-step-1.5")
    orch.vram_manager.load("hunyuan3d-2.1")
    # Promote ace-step-1.5 to MRU via cache hit -> LRU unpinned order becomes [hunyuan3d-2.1, ace-step-1.5]
    hit_info = orch.vram_manager.load("ace-step-1.5")
    assert hit_info["cache_hit"] is True
    assert orch.residency_snapshot().resident_models_lru_to_mru == (
        "qwen3-tts",
        "hunyuan3d-2.1",
        "ace-step-1.5",
    )

    # Loading hunyuan-image-3.0 (3.216 GiB) needs 1.938 + 3.216 = 5.154 > 5.0 -> must evict hunyuan3d-2.1 ONLY!
    res = orch.vram_manager.load("hunyuan-image-3.0")
    assert res["cache_hit"] is False
    assert res["evicted"] == ("hunyuan3d-2.1",)
    assert unload_events == ["hunyuan3d-2.1"]
    assert orch.vram_manager.is_resident("qwen3-tts") is True
    assert orch.vram_manager.is_resident("ace-step-1.5") is True
    assert orch.vram_manager.is_resident("hunyuan-image-3.0") is True

    # Explicit evict refuses pinned qwen3-tts unless force=True
    with pytest.raises(VRAMBudgetError):
        orch.evict_specialist("qwen3-tts")
    assert orch.unpin_specialist("qwen3-tts") is True
    assert orch.evict_specialist("qwen3-tts") is True
    assert "qwen3-tts" in unload_events


def test_atomic_fail_closed_when_specialist_plus_scratch_exceeds_budget() -> None:
    # Budget 3.0 GiB: fits trellis-2-4b (0.756 + 0.45 scratch) and wan2.2 (1.984 + 1.20 = 3.184 > 3.0!)
    orch = SpecialistModelOrchestrator(
        hardware_id="rtx_5090_32gb",
        core_llm="qwen4-35b-a3b-e8",
        specialist_budget_gib=3.0,
    )
    r_3d = orch.dispatch_specialist("trellis", {"prompt": "Minimalist glass lantern"})
    assert r_3d.ok is True
    before_resident = orch.residency_snapshot().resident_models_lru_to_mru

    # Dispatching hunyuan-image-3.0 (3.216 GiB) or wan2.2 (1.984 + 1.20 = 3.184 GiB) must fail CLOSED
    # WITHOUT evicting trellis-2-4b!
    with pytest.raises(VRAMBudgetError):
        orch.dispatch_specialist("video", {"prompt": "Storm clouds timelapse"})
    assert orch.residency_snapshot().resident_models_lru_to_mru == before_resident

    with pytest.raises(VRAMBudgetError):
        orch.dispatch_specialist("image", {"prompt": "Architectural blueprint"})
    assert orch.residency_snapshot().resident_models_lru_to_mru == before_resident


# =============================================================================
# 4. Typed Tool-Call Dispatch, Schemas, Live Backends & Hot Upgrade
# =============================================================================


def test_typed_tool_dispatch_all_modalities_and_live_backend_hook() -> None:
    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
    initial_fp = orch.assert_core_purity()["purity_fingerprint"]

    # Bind a custom live backend for TTS
    called_live = []

    def live_tts_runner(spec: SpecialistModelSpec, payload: dict, handle: object) -> dict:
        called_live.append((spec.model_id, payload["text"], handle is not None))
        return {"wav_bytes_len": len(payload["text"]) * 128, "voice": payload.get("voice", "aria")}

    orch.register_backend("tts", live_tts_runner)

    r_tts = orch.dispatch_specialist("tts", {"text": "Pure core reasoning preserved.", "voice": "aria"})
    assert r_tts.ok is True
    assert r_tts.execution_mode == "live_backend"
    assert r_tts.model_id == "qwen3-tts"
    assert r_tts.core_llm_untouched is True
    assert r_tts.core_purity_fingerprint == initial_fp
    assert r_tts.artifact["wav_bytes_len"] == len("Pure core reasoning preserved.") * 128
    assert len(called_live) == 1

    # Dispatch via typed SpecialistToolRequest and OpenAI tool-call envelope
    r_img = orch.dispatch_request(
        SpecialistToolRequest(modality="image", payload={"prompt": "Cyberpunk greenhouse", "width": 1024, "height": 1024})
    )
    assert r_img.ok is True
    assert r_img.model_id == "hunyuan-image-3.0"
    assert r_img.execution_mode == "simulated_compressed_backend"

    r_vid = orch.dispatch_tool_call("specialist_video", {"prompt": "Sunrise over mountain lake", "fps": 24})
    assert r_vid.ok is True
    assert r_vid.model_id == "wan2.2-t2v-a14b"

    r_gen = orch.dispatch_tool_call(
        "dispatch_specialist",
        {"modality": "music", "payload": {"prompt": "Lo-fi piano rain loop", "bpm": 88}},
    )
    assert r_gen.ok is True
    assert r_gen.model_id == "ace-step-1.5"

    # OpenAI-compatible schemas cover all 6 specialists cleanly
    schemas = orch.get_tool_schemas()
    assert len(schemas) == 6
    tool_names = {s["function"]["name"] for s in schemas}
    assert tool_names == {
        "specialist_tts",
        "specialist_music",
        "specialist_3d_pbr",
        "specialist_3d_ovoxel",
        "specialist_video",
        "specialist_image",
    }

    # Payload validation fails closed
    with pytest.raises(SpecialistDispatchError):
        orch.dispatch_specialist("unknown_modality", {"prompt": "x"})
    with pytest.raises(SpecialistDispatchError):
        orch.dispatch_specialist("tts", {"text": "   "})
    with pytest.raises(SpecialistDispatchError):
        orch.dispatch_specialist("image", {"prompt": "ok", "evil_extra_field": 1})
    with pytest.raises(SpecialistDispatchError):
        orch.dispatch_specialist("image", {"prompt": "ok", "width": -64})
    with pytest.raises(SpecialistDispatchError):
        orch.dispatch_specialist("video", {"prompt": "ok", "fps": True})


def test_independent_specialist_hot_upgrade_preserves_core_and_siblings() -> None:
    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
    orch.preload_fleet()
    orch.pin_specialist("hunyuan-image-3.0")
    old_spec = orch.get_specialist("hunyuan-image-3.0")

    upgraded_spec = SpecialistModelSpec(
        model_id=old_spec.model_id,
        display_name="HunyuanImage-3.1-80B-MoE",
        modality=old_spec.modality,
        modality_aliases=old_spec.modality_aliases,
        tool_name=old_spec.tool_name,
        architecture=old_spec.architecture,
        total_params_b=old_spec.total_params_b,
        raw_bf16_gb=old_spec.raw_bf16_gb,
        raw_bf16_gib=old_spec.raw_bf16_gib,
        compressed_gib=2.850,
        working_scratch_gib=1.00,
        effective_bpw=0.306,
        compression_vs_bf16_x=52.28,
        primary_codecs=old_spec.primary_codecs,
        improvement_stages=old_spec.improvement_stages + ("wave29_learned_speed_policy",),
        verified_cosine_fidelity=0.993,
        version="3.1-80b-wave29-v1",
        estimated_load_ms=115.0,
        required_payload_fields=old_spec.required_payload_fields,
        optional_payload_fields=old_spec.optional_payload_fields,
        output_mime_type=old_spec.output_mime_type,
        notes="Upgraded independently with zero core LLM retraining.",
    )
    upgrade = orch.upgrade_specialist("hunyuan-image-3.0", upgraded_spec)
    assert upgrade["core_llm_retrained"] is False
    assert upgrade["core_llm_untouched"] is True
    assert upgrade["sibling_specialists_untouched"] == 5
    assert upgrade["reloaded_immediately"] is True
    assert upgrade["preserved_pin"] is True
    assert orch.vram_manager.is_pinned("hunyuan-image-3.0") is True
    assert orch.get_specialist("hunyuan-image-3.0").version == "3.1-80b-wave29-v1"
    assert orch.residency_snapshot().resident_vram_gib == pytest.approx(7.894 - 3.216 + 2.850, abs=1e-4)


# =============================================================================
# 5. Comparative Report, Concurrency & End-to-End Benchmark
# =============================================================================


def test_comparative_report_and_markdown_and_benchmark() -> None:
    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
    orch.preload_fleet()
    rep = orch.compare_vs_monolithic_omni()

    sep = rep["separate_compressed_specialists"]
    mono = rep["monolithic_omni_brain"]
    assert sep["core_backbone_degradation_pct"] == 0.0
    assert sep["core_backbone_logit_drift"] == 0.0
    assert sep["omni_adapter_attached_to_core"] is False
    assert sep["independent_upgradeability"] is True
    assert sep["simultaneous_residency_under_11_gib"] is True
    assert sep["fits_single_rtx_5090_with_qwen4"] is True
    assert sep["fits_single_dgx_spark_with_kimi"] is True
    assert mono["omni_adapter_attached_to_core"] is True
    assert mono["independent_upgradeability"] is False
    assert mono["fits_single_rtx_5090_with_qwen4"] is False
    assert rep["advantages_summary"]["zero_core_llm_starvation"] is True

    md = orch.format_comparison_markdown()
    assert "Separate Compressed Specialists" in md
    assert "Monolithic Omni Brain" in md
    assert "Qwen3-TTS-1.7B" in md
    assert "HunyuanImage-3.0-80B-MoE" in md
    assert "7.894" in md

    bench = benchmark_specialist_orchestrator()
    assert bench["rtx_5090_simultaneous"]["all_dispatches_ok"] is True
    assert bench["rtx_5090_simultaneous"]["all_cache_hits_after_preload"] is True
    assert bench["tight_lru_eviction"]["image_evicted_on_video_load"] is True
    assert bench["tight_lru_eviction"]["pinned_tts_preserved"] is True
    assert bench["tight_lru_eviction"]["primary_llm_starved"] is False
    assert bench["dgx_spark_kimi_simultaneous"]["all_simultaneously_resident"] is True


def test_thread_safe_concurrent_dispatches_under_lru_pressure() -> None:
    orch = SpecialistModelOrchestrator(
        hardware_id="rtx_5090_32gb",
        core_llm="qwen4-35b-a3b-e8",
        specialist_budget_gib=5.5,
    )
    modalities = [
        ("tts", {"text": "Concurrent test"}),
        ("music", {"prompt": "Upbeat electronic motif"}),
        ("3d", {"prompt": "Brass telescope"}),
        ("3d_ovoxel", {"prompt": "Voxel lighthouse"}),
        ("video", {"prompt": "Snow falling at dusk"}),
        ("image", {"prompt": "Studio ceramic vase"}),
    ]
    errors: list[Exception] = []
    results: list[bool] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        try:
            mod, payload = modalities[idx % len(modalities)]
            res = orch.dispatch_specialist(mod, payload)
            with lock:
                results.append(res.ok and res.core_llm_untouched)
        except Exception as exc:  # pragma: no cover
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(24)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(results) == 24
    assert all(results)
    snap = orch.residency_snapshot()
    assert snap.primary_llm_starved is False
    assert snap.resident_vram_gib <= snap.specialist_budget_gib + 1e-6


# =============================================================================
# 6. Native Qwen4 XML Tool Calls, Hardened OOS IQ Gate & IQ-HQ RTX 5090 Sizing
# =============================================================================


def test_qwen4_native_xml_tool_call_wire_format_and_dispatch() -> None:
    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8-iq-hq")
    xml = format_qwen4_tool_call(
        "specialist_image",
        {"prompt": "Editorial studio photo of glass prism", "width": 1024, "height": 1024, "steps": 24},
    )
    assert "<tool_call>" in xml
    assert "<function=specialist_image>" in xml
    assert "<parameter=width>\n1024\n</parameter>" in xml

    parsed = parse_qwen4_tool_calls(f"Let me render that.\n{xml}")
    assert len(parsed) == 1
    assert parsed[0]["name"] == "specialist_image"
    assert parsed[0]["arguments"]["width"] == 1024
    assert parsed[0]["arguments"]["steps"] == 24

    results = orch.dispatch_qwen4_tool_calls(xml)
    assert len(results) == 1
    assert results[0].ok is True
    assert results[0].model_id == "hunyuan-image-3.0"
    assert results[0].core_llm_untouched is True

    resp_xml = format_qwen4_tool_response(results[0])
    assert resp_xml.startswith("<tool_response>\n")
    assert resp_xml.endswith("\n</tool_response>")
    assert '"core_llm_untouched": true' in resp_xml

    with pytest.raises(SpecialistDispatchError):
        orch.dispatch_qwen4_tool_calls("No tool call tags here")


def test_hardened_compression_iq_gate_blocks_cal16_ldlq_overfitting_and_iq_hq_fits_5090() -> None:
    orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8-iq-hq")

    # 1. Exact reproduction of v1 cal_tokens=16 Gaussian LDLQ overfitting MUST fail closed!
    with pytest.raises(CompressionGateError) as exc_info:
        orch.verify_checkpoint_compression_gate(
            {
                "cal_tokens": 16,
                "uses_ldlq": True,
                "calibration_source": "synthetic_gaussian",
                "heldout_oos_cosine": 0.6828,
                "weight_space_cosine": 0.8618,
                "col_scales_max_min_ratio": 18.0,
                "num_layers": 40,
                "error_feedback_cascade": False,
            }
        )
    msg = str(exc_info.value)
    assert "ldlq_overfit_risk" in msg
    assert "heldout_oos_cosine" in msg
    assert "weight_space_cosine" in msg
    assert "col_scales_blowup" in msg
    assert "missing_wave20b_error_feedback_cascade" in msg

    # 2. Properly calibrated IQ-HQ checkpoint with held-out OOS cosine + Wave 20B cascade passes!
    ok_res = verify_checkpoint_compression_gate(
        {
            "cal_tokens": 1024,
            "uses_ldlq": True,
            "calibration_source": "real_text_corpus",
            "heldout_oos_cosine": 0.9020,
            "weight_space_cosine": 0.9410,
            "col_scales_max_min_ratio": 1.65,
            "num_layers": 40,
            "error_feedback_cascade": True,
        }
    )
    assert ok_res["passed"] is True

    # 3. RTX 5090 with Qwen4-35B-A3B-E8-IQ-HQ (18.50 GiB + 3.50 GiB KV = 22.00 GiB protected, 8.50 GiB specialist pool)
    # still fits ALL 6 Wave 24A compressed specialists (7.894 GiB) simultaneously with zero core starvation!
    preload = orch.preload_fleet()
    assert preload["all_simultaneously_resident"] is True
    assert preload["resident_vram_gib"] == 7.894
    assert preload["primary_protected_gib"] == 22.0
    assert preload["specialist_budget_gib"] == 8.5
    assert preload["primary_llm_starved"] is False
    # Dispatching a heavy video specialist smoothly evicts an unpinned peer for peak 1.20 GiB scratch!
    r_vid = orch.dispatch_specialist("video", {"prompt": "Golden hour clouds over ocean cliffs"})
    assert r_vid.ok is True
    assert r_vid.core_llm_untouched is True
    assert orch.residency_snapshot().primary_llm_starved is False

