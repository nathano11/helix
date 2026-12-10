"""Comprehensive CPU test suite for `qwen_learning/specialist_model_orchestrator.py`."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import threading
from unittest.mock import patch
import wave
import zlib

import pytest

from qwen_learning import comfyui, harness_tools
from qwen_learning.compressed_media_specialists_runtime import (
    CompressedMediaSpecialistsRuntime,
    MODE_REAL_SPECIALIST,
    MODE_UNAVAILABLE_NEEDS_CHECKPOINT,
    OMNI_MEDIA_MANIFEST_FILENAME,
    OMNI_MEDIA_MANIFEST_SCHEMA,
    SpecialistDummyArtifactError,
    SpecialistThermalGateError,
    WINDOW_EVENT_SCHEMA,
    generate_highres_procedural_gif,
    generate_highres_procedural_png,
    generate_procedural_3d_mesh,
    generate_procedural_music_wav,
    generate_procedural_speech_wav,
)
from qwen_learning.specialist_model_orchestrator import (
    CORE_LLM_PROFILES,
    CompressionGateError,
    CoreLLMProfile,
    CorePurityViolationError,
    HARDWARE_PROFILES,
    MIN_VERIFIED_COSINE_FIDELITY,
    MediaArtifactVerifier,
    MediaSpecialistRegistry,
    SIMULTANEOUS_FLEET_VRAM_CEILING_GIB,
    SpecialistDispatchError,
    SpecialistModelOrchestrator,
    SpecialistModelSpec,
    SpecialistToolRequest,
    VRAMBudgetError,
    VRAMBudgetedLRUManager,
    VRAMSpecialistLRU,
    WAVE24A_SPECIALIST_SPECS,
    benchmark_specialist_orchestrator,
    build_default_core_llm,
    build_media_search_roots,
    build_wave24a_specialist_specs,
    emit_media_window_event,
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


# =============================================================================
# 7. Wave 35D-WIRE: Real Compressed Media Specialists, Anti-64x64 Gate & Harness Wiring
# =============================================================================


def _make_dummy_64x64_png_bytes() -> bytes:
    """Exact 64x64 ~216 B dummy placeholder PNG that MUST be rejected fail-closed."""
    w, h = 64, 64
    raw = b"".join(b"\x00" + (b"\x20\x20\x20" * w) for _ in range(h))

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + ctype
            + payload
            + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=9))
        + _chunk(b"IEND", b"")
    )


def _make_silent_wav_bytes(duration_s: float = 0.5, sr: int = 24000) -> bytes:
    """Valid PCM WAV containing pure zero-amplitude silence that MUST be rejected."""
    nframes = int(duration_s * sr)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * nframes)
    return bio.getvalue()


def _create_signed_compressed_specialist_dir(base_dir: Path, subdir_name: str, preset: str) -> Path:
    """Create a valid SHA-256-verified Wave 24A compressed specialist checkpoint on disk."""
    ckpt_dir = base_dir / subdir_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    header_json = json.dumps(
        {
            "__metadata__": {"format": "helix_e8", "preset": preset},
            "layer0.weight": {"dtype": "U8", "shape": [8, 8], "data_offsets": [0, 64]},
        }
    ).encode("utf-8")
    shard_bytes = struct.pack("<Q", len(header_json)) + header_json + bytes(range(64))
    shard_name = "model-00001-of-00001.safetensors"
    shard_path = ckpt_dir / shard_name
    shard_path.write_bytes(shard_bytes)
    shard_sha = hashlib.sha256(shard_bytes).hexdigest()

    manifest = {
        "schema": OMNI_MEDIA_MANIFEST_SCHEMA,
        "preset": preset,
        "quant_format": "e8",
        "summary": {"all_gates_passed": True},
        "shards": [
            {
                "shard_filename": shard_name,
                "sha256": shard_sha,
                "shard_bytes": len(shard_bytes),
                "num_tensors": 1,
            }
        ],
    }
    canon = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(canon).hexdigest()
    (ckpt_dir / OMNI_MEDIA_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ckpt_dir


def test_wave35d_wire_orchestrator_discovery_lru_5090_vs_spark_and_window_events(tmp_path: Path) -> None:
    specialists_dir = tmp_path / "specialists"
    _create_signed_compressed_specialist_dir(specialists_dir, "HunyuanImage-3.0", "hunyuan-image-3.0")
    _create_signed_compressed_specialist_dir(specialists_dir, "Qwen3-TTS-1.7B", "qwen3-tts")
    _create_signed_compressed_specialist_dir(specialists_dir, "ACE-Step-1.5", "ace-step-1.5")
    _create_signed_compressed_specialist_dir(specialists_dir, "Hunyuan3D-2.1", "hunyuan3d-2.1")

    # MediaSpecialistRegistry discovers checkpoints under <state_dir>/specialists cleanly
    reg = MediaSpecialistRegistry(state_dir=tmp_path, include_host_defaults=False)
    disc = reg.discover(verify_compressed=True)
    assert disc["hunyuan-image-3.0"]["found"] is True
    assert disc["hunyuan-image-3.0"]["checkpoint_kind"] == "compressed_helix"
    assert disc["qwen3-tts"]["found"] is True
    assert disc["ace-step-1.5"]["found"] is True
    assert disc["hunyuan3d-2.1"]["found"] is True

    # 1. RTX 5090 strict <= 6.0 GiB LRU offload-to-host-RAM (never starves core LLM!)
    orch_5090 = SpecialistModelOrchestrator(
        hardware_id="rtx_5090_32gb",
        core_llm="qwen4-35b-a3b-e8",
        state_dir=tmp_path,
        include_host_search_roots=False,
    )
    rt_5090 = orch_5090.get_media_runtime()
    assert rt_5090.residency.policy.specialist_budget_gib == 6.0

    # Bind real-mode runners emitting verified high-res PNG, 24kHz WAV, and watertight OBJ/STL
    rt_5090.register_live_runner(
        "image",
        lambda desc, p, _h: {
            "raw_bytes": generate_highres_procedural_png(p["prompt"], width=512, height=512),
            "mime_type": "image/png",
            "filename": "real_img.png",
            "backend_name": "hunyuan_image_3_compressed",
        },
    )
    rt_5090.register_live_runner(
        "voice",
        lambda desc, p, _h: {
            "raw_bytes": generate_procedural_speech_wav(p["text"]),
            "mime_type": "audio/wav",
            "filename": "real_voice.wav",
            "backend_name": "qwen3_tts_compressed",
        },
    )
    rt_5090.register_live_runner(
        "music",
        lambda desc, p, _h: {
            "raw_bytes": generate_procedural_music_wav(p["prompt"], duration_s=2.0),
            "mime_type": "audio/wav",
            "filename": "real_music.wav",
            "backend_name": "ace_step_1p5_compressed",
        },
    )
    rt_5090.register_live_runner(
        "3d",
        lambda desc, p, _h: (
            lambda mesh: {
                "raw_bytes": mesh["obj"].encode("utf-8"),
                "mime_type": "model/obj",
                "filename": "real_mesh.obj",
                "extra_files": {"real_mesh.stl": mesh["stl"].encode("utf-8")},
                "artifact_meta": {"obj_text": mesh["obj"], "stl_text": mesh["stl"], "metrics": mesh["metrics"]},
                "backend_name": "hunyuan3d_2p1_compressed",
            }
        )(generate_procedural_3d_mesh(p["prompt"])),
    )

    r_img = orch_5090.dispatch_media_specialist("image", {"prompt": "Obsidian prism in sunlit studio"})
    r_vox = orch_5090.dispatch_media_specialist("voice", {"text": "Separate compressed specialists are live."})
    r_mus = orch_5090.dispatch_media_specialist("music", {"prompt": "Warm analog synth arpeggio"})
    r_3d = orch_5090.dispatch_media_specialist("3d", {"prompt": "Faceted crystal dodecahedron"})

    # Verify rich OS window events (`media_inspector`, `audio_deck`, `studio_3d`) + telemetry fields
    for res, expected_win in (
        (r_img, "media_inspector"),
        (r_vox, "audio_deck"),
        (r_mus, "audio_deck"),
        (r_3d, "studio_3d"),
    ):
        assert res["ok"] is True
        assert res["mode"] == MODE_REAL_SPECIALIST
        assert res["core_llm_untouched"] is True
        assert len(res["sha256"]) == 64
        assert res["artifact_url"].startswith("data:")
        assert res["model_used"]
        we = res["window_event"]
        assert we["schema"] == WINDOW_EVENT_SCHEMA
        assert we["kind"] == expected_win
        assert we["sha256"] == res["sha256"]
        assert we["model_used"] == res["model_used"]
        assert we["artifact_url"] == res["artifact_url"]

    assert r_img["width"] == 512 and r_img["height"] == 512
    assert r_img["window_event"]["width"] == 512 and r_img["window_event"]["height"] == 512
    assert r_vox["duration_s"] > 0.1 and r_vox["window_event"]["duration_s"] == r_vox["duration_s"]
    assert r_mus["duration_s"] >= 1.5 and r_mus["window_event"]["duration_s"] == r_mus["duration_s"]

    # Strict RTX 5090 <= 6.0 GiB + <= 2 GPU active specialists with LRU offload-to-host-RAM!
    snap_5090 = rt_5090.residency.snapshot()
    assert snap_5090.gpu_resident_vram_gib <= 6.0
    assert len(snap_5090.gpu_resident_lru_to_mru) <= 2
    assert snap_5090.host_offload_count >= 2
    assert snap_5090.pcie_spill_gib == 0.0
    assert snap_5090.core_llm_starved is False

    # 2. DGX Spark 24.0 GiB co-residency + hard 75 C thermal gate
    lru_spark = VRAMSpecialistLRU(silicon_id="dgx_spark")
    assert lru_spark.policy.specialist_budget_gib == 24.0
    for mid in ("qwen3-tts", "ace-step-1.5", "hunyuan-image-3.0", "hunyuan3d-2.1"):
        lru_spark.acquire_for_execution(mid, temp_c=68.0)
    snap_spark = lru_spark.snapshot()
    assert len(snap_spark.gpu_resident_lru_to_mru) == 4
    assert snap_spark.host_offload_count == 0
    with pytest.raises(SpecialistThermalGateError):
        lru_spark.acquire_for_execution("wan2.2-t2v-a14b", temp_c=78.5)


def test_wave35d_wire_harness_tools_real_routing_anti_dummy_and_honest_unavailable(tmp_path: Path) -> None:
    # 1. Honest `unavailable` / `checkpoint_pending` across ALL media tools when no checkpoints exist!
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    with (
        patch.object(comfyui, "generate_image", return_value={"ok": False, "error": "ComfyUI offline"}),
        patch.object(comfyui, "generate_music", return_value={"ok": False, "error": "helix-music offline"}),
        patch("qwen_learning.voice.speak", side_effect=RuntimeError("piper offline")),
    ):
        for tool_name, args in (
            ("harness_generate_image", {"prompt": "Alpine lake at dawn"}),
            ("harness_generate_video", {"prompt": "Rain falling on glass"}),
            ("harness_generate_music", {"prompt": "Jazz piano trio"}),
            ("harness_generate_3d", {"prompt": "Ceramic teapot"}),
            ("harness_speak", {"text": "Checkpoint pending test."}),
            ("harness_generate_voice", {"text": "Alias voice test."}),
            ("harness_omni_generate", {"prompt": "Neon lighthouse", "modalities": ["picture", "music"]}),
        ):
            res = harness_tools.execute_harness_tool(
                tool_name,
                args,
                state_dir=tmp_path,
                memory=None,
                model_root=empty_models,
            )
            assert res["ok"] is False, f"{tool_name} must NOT fake success without checkpoints"
            assert res["status"] == "unavailable"
            assert res["checkpoint_pending"] is True
            assert res.get("media", []) == []
            assert res.get("window_event") is None
            if tool_name != "harness_omni_generate":
                assert res["mode"] == MODE_UNAVAILABLE_NEEDS_CHECKPOINT
                assert res["download_command"]
                assert res["compress_command"]

    # 2. Anti-64x64-Dummy Gate rejects 64x64 216 B PNG & silent WAV fail-closed (BOTH specialist & legacy!)
    dummy_png = _make_dummy_64x64_png_bytes()
    silent_wav = _make_silent_wav_bytes()

    rt_bad = CompressedMediaSpecialistsRuntime(silicon_id="rtx_5090", search_roots=[empty_models])
    rt_bad.register_live_runner(
        "image",
        lambda desc, p, _h: {"raw_bytes": dummy_png, "mime_type": "image/png", "filename": "dummy.png"},
    )
    rt_bad.register_live_runner(
        "voice",
        lambda desc, p, _h: {"raw_bytes": silent_wav, "mime_type": "audio/wav", "filename": "silent.wav"},
    )
    bad_img_res = harness_tools.execute_harness_tool(
        "harness_generate_image",
        {"prompt": "should fail dummy check"},
        state_dir=tmp_path,
        memory=None,
        specialist_runtime=rt_bad,
    )
    assert bad_img_res["ok"] is False
    assert bad_img_res["status"] == "rejected_dummy_artifact"
    assert bad_img_res["window_event"] is None

    bad_vox_res = harness_tools.execute_harness_tool(
        "harness_generate_voice",
        {"text": "should fail silent check"},
        state_dir=tmp_path,
        memory=None,
        specialist_runtime=rt_bad,
    )
    assert bad_vox_res["ok"] is False
    assert bad_vox_res["status"] == "rejected_dummy_artifact"
    assert bad_vox_res["window_event"] is None

    # Legacy ComfyUI returning a 64x64 dummy PNG is ALSO rejected fail-closed!
    dummy_uri = "data:image/png;base64," + base64.b64encode(dummy_png).decode("ascii")
    with patch.object(
        comfyui,
        "generate_image",
        return_value={"ok": True, "backend": "comfyui", "media": [{"kind": "image", "mime_type": "image/png", "data_uri": dummy_uri}]},
    ):
        legacy_bad = harness_tools.execute_harness_tool(
            "harness_generate_image",
            {"prompt": "comfy dummy check"},
            state_dir=tmp_path,
            memory=None,
            model_root=empty_models,
        )
    assert legacy_bad["ok"] is False
    assert legacy_bad["status"] == "rejected_dummy_artifact"

    # Legacy voice.speak returning a silent PCM WAV is ALSO rejected fail-closed!
    with patch("qwen_learning.voice.speak", return_value=silent_wav):
        legacy_silent = harness_tools.execute_harness_tool(
            "harness_speak",
            {"text": "silent check"},
            state_dir=tmp_path,
            memory=None,
            model_root=empty_models,
        )
    assert legacy_silent["ok"] is False
    assert legacy_silent["status"] == "rejected_dummy_artifact"

    # 3. End-to-end real specialist dispatch through harness_tools emits verified OS window events!
    rt_good = CompressedMediaSpecialistsRuntime(silicon_id="dgx_spark", search_roots=[empty_models])
    rt_good.register_live_runner(
        "image",
        lambda desc, p, _h: {
            "raw_bytes": generate_highres_procedural_png(p["prompt"], width=512, height=512),
            "mime_type": "image/png",
            "filename": "studio.png",
        },
    )
    rt_good.register_live_runner(
        "video",
        lambda desc, p, _h: {
            "raw_bytes": generate_highres_procedural_gif(p["prompt"], width=512, height=512, num_frames=4),
            "mime_type": "image/gif",
            "filename": "clip.gif",
            "artifact_meta": {"width": 512, "height": 512, "fps": 8},
        },
    )
    rt_good.register_live_runner(
        "music",
        lambda desc, p, _h: {
            "raw_bytes": generate_procedural_music_wav(p["prompt"], duration_s=2.0),
            "mime_type": "audio/wav",
            "filename": "song.wav",
        },
    )
    rt_good.register_live_runner(
        "voice",
        lambda desc, p, _h: {
            "raw_bytes": generate_procedural_speech_wav(p["text"]),
            "mime_type": "audio/wav",
            "filename": "speech.wav",
        },
    )
    rt_good.register_live_runner(
        "3d",
        lambda desc, p, _h: (
            lambda m: {
                "raw_bytes": m["obj"].encode("utf-8"),
                "mime_type": "model/obj",
                "filename": "statue.obj",
                "extra_files": {"statue.stl": m["stl"].encode("utf-8")},
                "artifact_meta": {"obj_text": m["obj"], "stl_text": m["stl"], "metrics": m["metrics"]},
            }
        )(generate_procedural_3d_mesh(p["prompt"])),
    )

    good_cases = [
        ("harness_generate_image", {"prompt": "Glass conservatory"}, "media_inspector", "hunyuan-image-3.0"),
        ("harness_generate_video", {"prompt": "Aurora ribbons"}, "media_inspector", "wan2.2-t2v-a14b"),
        ("harness_generate_music", {"prompt": "Ambient cello"}, "audio_deck", "ace-step-1.5"),
        ("harness_speak", {"text": "Hello from Qwen3-TTS."}, "audio_deck", "qwen3-tts"),
        ("harness_generate_voice", {"text": "Hello via generate_voice alias."}, "audio_deck", "qwen3-tts"),
        ("harness_generate_3d", {"prompt": "Brass astrolabe"}, "studio_3d", "hunyuan3d-2.1"),
    ]
    for tname, targs, expected_win, expected_mid in good_cases:
        out = harness_tools.execute_harness_tool(
            tname,
            targs,
            state_dir=tmp_path,
            memory=None,
            specialist_runtime=rt_good,
        )
        assert out["ok"] is True, f"{tname} failed: {out}"
        assert out["mode"] == MODE_REAL_SPECIALIST
        assert out["model_used"] == expected_mid
        assert len(out["sha256"]) == 64
        assert out["window_event"]["schema"] == WINDOW_EVENT_SCHEMA
        assert out["window_event"]["kind"] == expected_win
        assert out["window_event"]["model_used"] == expected_mid
        assert out["window_event"]["sha256"] == out["sha256"]
        assert out["window_event"]["artifact_url"].startswith("data:")

    # Multi-modal harness_omni_generate fans out across separate compressed specialists cleanly
    omni_out = harness_tools.execute_harness_tool(
        "harness_omni_generate",
        {"prompt": "Solar observatory", "modalities": ["picture", "music", "3d"]},
        state_dir=tmp_path,
        memory=None,
        specialist_runtime=rt_good,
    )
    assert omni_out["ok"] is True
    assert omni_out["core_llm_untouched"] is True
    assert len(omni_out["media"]) == 3
    assert {e["kind"] for e in omni_out["window_events"]} == {"media_inspector", "audio_deck", "studio_3d"}

    # Verify emit_media_window_event + MediaArtifactVerifier direct unit contract
    verifier = MediaArtifactVerifier()
    with pytest.raises(SpecialistDummyArtifactError):
        verifier.verify_bytes("image", dummy_png, mime_type="image/png")
    with pytest.raises(SpecialistDummyArtifactError):
        verifier.verify_bytes("voice", silent_wav, mime_type="audio/wav")

    good_png = generate_highres_procedural_png("prism", width=512, height=512)
    ver_ok = verifier.verify_bytes("image", good_png, mime_type="image/png")
    assert ver_ok["verified"] is True and ver_ok["width"] == 512 and ver_ok["height"] == 512
    evt = emit_media_window_event(
        "image",
        artifact_url="/api/media/prism.png",
        filename="prism.png",
        mime_type="image/png",
        model_used="hunyuan-image-3.0",
        sha256=ver_ok["sha256"],
        width=512,
        height=512,
    )
    assert evt["schema"] == WINDOW_EVENT_SCHEMA
    assert evt["kind"] == "media_inspector"
    assert evt["artifact_url"] == "/api/media/prism.png"
    assert evt["width"] == 512 and evt["height"] == 512
    assert evt["model_used"] == "hunyuan-image-3.0"


