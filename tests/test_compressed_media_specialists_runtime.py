"""CPU test suite for Wave 35D Real Compressed Separate Specialist Media Runtime.

Covers:
  1. Unified 6-role registry (`image`, `video`, `music`, `voice`, `3d`, `vision`)
     and RTX 5090 strict `<= 6.0 GiB` + max-2 GPU residency with automatic LRU
     offload-to-host-RAM (`0.0 GiB` PCIe spill, zero OOM against `:8000`).
  2. DGX Spark `24.0 GiB` unified multi-specialist co-residency (`Qwen3-TTS` +
     `ACE-Step-1.5` + `HunyuanImage` + `Hunyuan3D` + peers simultaneously) and
     hard `<= 75.0 C` fail-closed thermal gate.
  3. Honest `real_specialist` vs `procedural_fallback` vs `unavailable_needs_checkpoint`
     status reporting and fail-closed rejection of dummy `64x64` `216 B` stubs.
  4. Real checkpoint auto-discovery (raw Spark checkpoints + Wave 24A compressed
     checkpoints) and fail-closed manifest/shard SHA-256 tamper & path-traversal rejection.
  5. Exact Wave 32 `helix.window_event.v1` emission (`audio_deck`, `media_inspector`,
     `studio_3d`) + mobile-downloadable `media` side-channel + orchestrator wiring.
  6. Fresh-subprocess strictly lazy import verification (`torch`, `PIL`, `diffusers`,
     `numpy`, `safetensors` all absent on module import) and strict LF (`CR=0`).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import pytest

from qwen_learning.compressed_media_specialists_runtime import (
    CompressedMediaSpecialistsRuntime,
    DGX_SPARK_MAX_SPECIALIST_RAM_GIB,
    DGX_SPARK_MAX_TEMP_C,
    MIN_REAL_IMAGE_BYTES,
    MIN_REAL_IMAGE_HEIGHT,
    MIN_REAL_IMAGE_WIDTH,
    MODE_PROCEDURAL_FALLBACK,
    MODE_REAL_SPECIALIST,
    MODE_UNAVAILABLE_NEEDS_CHECKPOINT,
    OMNI_MEDIA_MANIFEST_FILENAME,
    OMNI_MEDIA_MANIFEST_SCHEMA,
    RTX_5090_CORE_LLM_RESERVED_GIB,
    RTX_5090_MAX_SPECIALIST_VRAM_GIB,
    SPECIALIST_ROLES,
    SpecialistCheckpointIntegrityError,
    SpecialistDummyArtifactError,
    SpecialistResidencyManager,
    SpecialistThermalGateError,
    SpecialistVRAMBudgetError,
    WINDOW_EVENT_SCHEMA,
    discover_specialist_checkpoints,
    extract_wav_metrics_and_peaks,
    generate_highres_procedural_png,
    generate_procedural_3d_mesh,
    generate_procedural_music_wav,
    generate_procedural_speech_wav,
    get_silicon_policy,
    inspect_image_bytes,
    is_dummy_placeholder_image,
    load_compressed_specialist_weights,
    read_safetensors_header,
    render_specialist_result_for_ui,
    validate_media_artifact_not_dummy,
    verify_compressed_specialist_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pure-Python test fixtures (ZERO torch / PIL / diffusers / numpy needed!)
# ---------------------------------------------------------------------------


def _make_dummy_64x64_png() -> bytes:
    """Build the exact ~216 B 64x64 solid/flat dummy placeholder PNG we must reject."""
    w, h = 64, 64
    raw = b"".join(b"\x00" + (b"\x20\x20\x20" * w) for _ in range(h))

    def chunk(ctype: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + ctype
            + payload
            + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=9))
        + chunk(b"IEND", b"")
    )


def _make_flat_512x512_png() -> bytes:
    """Build a 512x512 solid-color zero-variance PNG that should also fail anti-dummy check."""
    w, h = 512, 512
    row = b"\x00" + (b"\x40\x40\x40" * w)
    raw = row * h

    def chunk(ctype: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + ctype
            + payload
            + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=9))
        + chunk(b"IEND", b"")
    )


def _write_pure_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> tuple[int, str]:
    """Write a genuine `.safetensors` file in pure Python without importing torch/safetensors."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blob = bytearray()
    for name, (dtype, shape, raw) in sorted(tensors.items()):
        start = len(blob)
        blob.extend(raw)
        end = len(blob)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    return len(payload), digest


def _build_compressed_checkpoint_fixture(
    ckpt_dir: Path,
    *,
    quant_format: str = "e8",
    all_gates_passed: bool = True,
) -> Path:
    """Create a valid Wave 24A compressed specialist checkpoint with manifest + index + shard."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "specialist_unit_0000.safetensors"
    shard_path = ckpt_dir / shard_name

    # Two deterministic quantized tensors (uint8 packed E8/NVFP4 codes + float32 scales)
    codes_raw = bytes(range(256)) * 4  # 1024 bytes -> shape [32, 32] U8
    scales_raw = struct.pack("<32f", *[0.125 + 0.01 * i for i in range(32)])
    nbytes, shard_sha = _write_pure_safetensors(
        shard_path,
        {
            "transformer.blocks.0.qkv.e8_codes": ("U8", [32, 32], codes_raw),
            "transformer.blocks.0.qkv.scales": ("F32", [32], scales_raw),
        },
        metadata={
            "format": "helix.omni_media_compressed.v1",
            "version": "wave24a-stream-compress-omni-media-v1",
            "quant_format": quant_format,
            "unit_id": "unit_0000",
        },
    )

    tensor_schema = {
        "transformer.blocks.0.qkv.e8_codes": {"shape": [32, 32], "dtype": "torch.uint8"},
        "transformer.blocks.0.qkv.scales": {"shape": [32], "dtype": "torch.float32"},
    }
    index_payload = {
        "metadata": {"total_size": nbytes, "format": "helix.omni_media_compressed.v1"},
        "weight_map": {k: shard_name for k in sorted(tensor_schema)},
    }
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest_body = {
        "schema": OMNI_MEDIA_MANIFEST_SCHEMA,
        "version": "wave24a-stream-compress-omni-media-v1",
        "summary": {
            "source_model_name": ckpt_dir.name,
            "total_weights": 1056,
            "total_shard_bytes": nbytes,
            "blended_bits_per_weight": 1.35,
            "compression_vs_bf16_x": 11.85,
            "all_gates_passed": all_gates_passed,
            "gate_violations": [] if all_gates_passed else ["synthetic_gate_failure"],
        },
        "shards": [
            {
                "shard_filename": shard_name,
                "unit_id": "unit_0000",
                "unit_idx": 0,
                "kind": "dit_lie_transport",
                "codec": quant_format,
                "shard_bytes": nbytes,
                "sha256": shard_sha,
                "tensor_count": 2,
                "tensor_schema": tensor_schema,
            }
        ],
        "units": [
            {
                "unit_id": "unit_0000",
                "tensors": [{"tensor_name": "transformer.blocks.0.qkv", "codec": quant_format}],
            }
        ],
    }
    canonical = json.dumps(manifest_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    manifest = {**manifest_body, "manifest_sha256": hashlib.sha256(canonical).hexdigest()}
    (ckpt_dir / OMNI_MEDIA_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ckpt_dir


# ---------------------------------------------------------------------------
# 1. RTX 5090 Strict <= 6.0 GiB Budget & LRU Automatic Offload-to-Host-RAM
# ---------------------------------------------------------------------------


class TestRTX5090ResidencyAndLRUOffload:
    def test_all_six_roles_registered_and_rtx5090_policy_enforced(self):
        mgr = SpecialistResidencyManager(silicon_id="rtx_5090")
        snap = mgr.snapshot()
        assert snap.silicon_id == "rtx_5090"
        assert snap.total_memory_gib == 32.0
        assert snap.core_llm_reserved_gib == RTX_5090_CORE_LLM_RESERVED_GIB
        assert snap.specialist_budget_gib == RTX_5090_MAX_SPECIALIST_VRAM_GIB
        assert snap.pcie_spill_gib == 0.0
        assert snap.core_llm_starved is False
        assert set(snap.role_coverage.keys()) == set(SPECIALIST_ROLES)
        for role in SPECIALIST_ROLES:
            assert len(snap.role_coverage[role]) >= 1
            assert mgr.resolve(role).role == role

        # Reject any attempt to breach the 6.0 GiB RTX 5090 ceiling
        with pytest.raises(SpecialistVRAMBudgetError):
            get_silicon_policy("rtx_5090", specialist_budget_gib=8.5)

    def test_loading_third_specialist_evicts_lru_cleanly_to_host_ram_under_6gib(self):
        offloaded_events: list[str] = []
        mgr = SpecialistResidencyManager(silicon_id="rtx_5090")
        for desc in mgr.list_specialists():
            mgr.register_specialist(
                desc,
                offload_hook=lambda d, _h: offloaded_events.append(d.model_id) or {"cpu": d.model_id},
                replace=True,
            )

        # 1st specialist: HunyuanImage-3.0 (3.22 GiB)
        r1 = mgr.load("image")
        assert r1["model_id"] == "hunyuan-image-3.0"
        assert r1["offloaded_to_host"] == ()
        assert r1["gpu_resident_vram_gib"] == pytest.approx(3.22, abs=1e-4)
        assert r1["pcie_spill_gib"] == 0.0

        # 2nd specialist: Wan2.2-T2V-A14B (1.98 GiB) -> total 5.20 GiB <= 6.0 GiB
        r2 = mgr.load("video")
        assert r2["model_id"] == "wan2.2-t2v-a14b"
        assert r2["offloaded_to_host"] == ()
        assert r2["gpu_resident_vram_gib"] == pytest.approx(5.20, abs=1e-4)
        assert r2["gpu_resident_vram_gib"] <= RTX_5090_MAX_SPECIALIST_VRAM_GIB

        # 3rd specialist: Hunyuan3D-2.1 (0.90 GiB) -> would be 6.10 GiB > 6.0 GiB & 3 > 2 active!
        # Must evict LRU ("hunyuan-image-3.0") cleanly back to host RAM without exceeding 6.0 GiB!
        r3 = mgr.load("3d")
        assert r3["model_id"] == "hunyuan3d-2.1"
        assert r3["offloaded_to_host"] == ("hunyuan-image-3.0",)
        assert r3["gpu_resident_vram_gib"] <= RTX_5090_MAX_SPECIALIST_VRAM_GIB
        assert r3["gpu_resident_vram_gib"] == pytest.approx(1.98 + 0.90, abs=1e-4)
        assert r3["pcie_spill_gib"] == 0.0

        snap = mgr.snapshot()
        assert snap.gpu_resident_lru_to_mru == ("wan2.2-t2v-a14b", "hunyuan3d-2.1")
        assert snap.host_ram_offloaded == ("hunyuan-image-3.0",)
        assert mgr.residency_state("hunyuan-image-3.0") == "host_ram_offloaded"
        assert mgr.residency_state("hunyuan3d-2.1") == "gpu_resident"
        assert snap.gpu_resident_vram_gib <= 6.0
        assert snap.peak_gpu_vram_gib <= 6.0
        assert snap.pcie_spill_gib == 0.0
        assert snap.core_llm_starved is False
        assert snap.host_offload_count == 1
        assert offloaded_events == ["hunyuan-image-3.0"]

        # Reloading offloaded specialist promotes from host RAM & offloads next LRU ("wan2.2-t2v-a14b")
        r4 = mgr.load("image")
        assert r4["reloaded_from_host_ram"] is True
        assert r4["offloaded_to_host"] == ("wan2.2-t2v-a14b",)
        assert r4["gpu_resident_vram_gib"] == pytest.approx(0.90 + 3.22, abs=1e-4)
        snap2 = mgr.snapshot()
        assert snap2.host_reload_count == 1
        assert snap2.gpu_resident_vram_gib <= 6.0
        assert snap2.pcie_spill_gib == 0.0

    def test_rtx5090_lru_refresh_on_cache_hit_and_small_model_slot_cap(self):
        mgr = SpecialistResidencyManager(silicon_id="rtx_5090")
        mgr.load("voice")   # qwen3-tts (0.30 GiB)
        mgr.load("music")   # ace-step-1.5 (0.74 GiB)
        # Touch voice so it becomes MRU; music is now LRU!
        hit = mgr.load("voice")
        assert hit["cache_hit"] is True
        # Loading 3rd specialist ("3d") must offload LRU ("ace-step-1.5") to host RAM!
        r3 = mgr.load("3d")
        assert r3["offloaded_to_host"] == ("ace-step-1.5",)
        snap = mgr.snapshot()
        assert snap.gpu_resident_lru_to_mru == ("qwen3-tts", "hunyuan3d-2.1")
        assert snap.host_ram_offloaded == ("ace-step-1.5",)
        assert len(snap.gpu_resident_lru_to_mru) <= 2

    def test_pinned_specialists_fail_closed_without_starving_core_llm(self):
        mgr = SpecialistResidencyManager(silicon_id="rtx_5090")
        mgr.load("image", pin=True)
        mgr.load("video", pin=True)
        # Both active GPU slots pinned -> loading a 3rd fails closed atomically!
        with pytest.raises(SpecialistVRAMBudgetError):
            mgr.load("3d")
        snap = mgr.snapshot()
        assert snap.gpu_resident_lru_to_mru == ("hunyuan-image-3.0", "wan2.2-t2v-a14b")
        assert snap.host_offload_count == 0
        assert snap.core_llm_starved is False


# ---------------------------------------------------------------------------
# 2. DGX Spark 24 GiB Co-Residency & 75.0 C Thermal Gate
# ---------------------------------------------------------------------------


class TestDGXSparkCoResidencyAndThermalGate:
    def test_spark_24gib_co_residency_holds_all_core_specialists_simultaneously(self):
        temp_state = {"c": 61.5}
        mgr = SpecialistResidencyManager(
            silicon_id="dgx_spark",
            temp_reader=lambda: temp_state["c"],
        )
        assert mgr.policy.specialist_budget_gib == DGX_SPARK_MAX_SPECIALIST_RAM_GIB
        assert mgr.policy.max_temp_c == DGX_SPARK_MAX_TEMP_C
        assert mgr.policy.unified_memory is True

        # Load Qwen3-TTS (4.3G raw) + ACE-Step-1.5 (7.9G raw) + HunyuanImage (3.22G comp)
        # + Hunyuan3D (0.90G comp) + Wan2.2 (1.98G comp) + Vision (0.48G comp) = 18.78 GiB <= 24 GiB!
        loads = [
            mgr.load("qwen3-tts", vram_gib=4.30),
            mgr.load("ace-step-1.5", vram_gib=7.90),
            mgr.load("hunyuan-image-3.0", vram_gib=3.22),
            mgr.load("hunyuan3d-2.1", vram_gib=0.90),
            mgr.load("wan2.2-t2v-a14b", vram_gib=1.98),
            mgr.load("qwen3-vl-vision", vram_gib=0.48),
        ]
        for rec in loads:
            assert rec["offloaded_to_host"] == ()
            assert rec["pcie_spill_gib"] == 0.0

        snap = mgr.snapshot()
        assert len(snap.gpu_resident_lru_to_mru) == 6
        assert snap.host_ram_offloaded == ()
        assert snap.host_offload_count == 0
        assert snap.gpu_resident_vram_gib == pytest.approx(18.78, abs=1e-4)
        assert snap.gpu_resident_vram_gib <= DGX_SPARK_MAX_SPECIALIST_RAM_GIB
        assert snap.thermal_ok is True
        assert snap.last_temp_c == 61.5

    def test_spark_thermal_gate_trips_above_75c_and_recovers_on_cool_down(self):
        temp_state = {"c": 75.0}
        mgr = SpecialistResidencyManager(
            silicon_id="dgx_spark",
            temp_reader=lambda: temp_state["c"],
        )
        # Exact 75.0 C boundary is allowed
        st_at_limit = mgr.thermal_status()
        assert st_at_limit["ok"] is True
        assert st_at_limit["action"] == "warn_near_limit"
        mgr.load("voice")

        # 75.1 C trips the fail-closed thermal gate BEFORE mutating residency!
        temp_state["c"] = 75.1
        with pytest.raises(SpecialistThermalGateError):
            mgr.load("music")
        snap = mgr.snapshot()
        assert snap.thermal_reject_count == 1
        assert snap.thermal_ok is False
        assert snap.gpu_resident_lru_to_mru == ("qwen3-tts",)

        # Policy rejects raising Spark thermal ceiling above 75.0 C
        with pytest.raises(SpecialistThermalGateError):
            get_silicon_policy("dgx_spark", max_temp_c=82.0)

        # Cooling down to 68.0 C allows normal execution again
        temp_state["c"] = 68.0
        rec = mgr.load("music")
        assert rec["model_id"] == "ace-step-1.5"
        assert mgr.snapshot().thermal_ok is True


# ---------------------------------------------------------------------------
# 3. Honest Real-vs-Unavailable Status & Zero Dummy 64x64 Placeholder
# ---------------------------------------------------------------------------


class TestHonestStatusAndNoDummyPlaceholder:
    def test_rejects_64x64_216b_and_flat_512x512_dummy_pngs(self):
        dummy_64 = _make_dummy_64x64_png()
        info_64 = inspect_image_bytes(dummy_64)
        assert info_64["valid"] is True
        assert info_64["width"] == 64
        assert info_64["height"] == 64
        assert len(dummy_64) < MIN_REAL_IMAGE_BYTES

        is_dummy, reason = is_dummy_placeholder_image(dummy_64)
        assert is_dummy is True
        assert "64x64" in reason
        with pytest.raises(SpecialistDummyArtifactError):
            validate_media_artifact_not_dummy("image", dummy_64, mime_type="image/png")

        flat_512 = _make_flat_512x512_png()
        is_flat_dummy, flat_reason = is_dummy_placeholder_image(flat_512)
        assert is_flat_dummy is True
        assert "flat" in flat_reason or "tiny" in flat_reason

        # High-res procedural PNG passes all anti-dummy floors cleanly
        hi_png = generate_highres_procedural_png("Isometric cyberpunk observatory", width=512, height=512, seed=42)
        hi_info = inspect_image_bytes(hi_png)
        assert hi_info["valid"] is True
        assert hi_info["width"] >= MIN_REAL_IMAGE_WIDTH
        assert hi_info["height"] >= MIN_REAL_IMAGE_HEIGHT
        assert hi_info["bytes"] >= MIN_REAL_IMAGE_BYTES
        assert hi_info["non_trivial"] is True
        assert is_dummy_placeholder_image(hi_png)[0] is False

    def test_missing_checkpoint_reports_honest_unavailable_never_silent_dummy(self, tmp_path: Path):
        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="rtx_5090",
            search_roots=[tmp_path],
            allow_local_http_engines=False,
        )
        out = rt.generate("image", {"prompt": "Golden hour volcanic coastline"})
        assert out["ok"] is False
        assert out["mode"] == MODE_UNAVAILABLE_NEEDS_CHECKPOINT
        assert out["is_real_generation"] is False
        assert out["media"] == []
        assert out["window_event"] is None
        assert "HunyuanImage-3.0" in out["missing_checkpoint_path"]
        assert "huggingface-cli download" in out["download_command"]
        assert "stream_compress_omni_media.py" in out["compress_command"]
        assert out["remediation"]["missing_checkpoint_path"] == out["missing_checkpoint_path"]

    def test_live_runner_attempting_to_smuggle_64x64_dummy_is_blocked_fail_closed(self, tmp_path: Path):
        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="rtx_5090",
            search_roots=[tmp_path],
            allow_local_http_engines=False,
        )
        dummy_64 = _make_dummy_64x64_png()
        rt.register_live_runner(
            "image",
            lambda _desc, _payload, _h: {
                "backend_name": "broken_stub_runner",
                "mime_type": "image/png",
                "raw_bytes": dummy_64,
            },
        )
        with pytest.raises(SpecialistDummyArtifactError):
            rt.generate("image", {"prompt": "Test anti-dummy guard"})

    def test_explicit_procedural_fallback_is_honestly_flagged_and_high_res(self, tmp_path: Path):
        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="rtx_5090",
            search_roots=[tmp_path],
            allow_local_http_engines=False,
        )
        out = rt.generate(
            "image",
            {"prompt": "Bioluminescent coral reef at twilight", "width": 512, "height": 512, "seed": 7},
            allow_procedural_fallback=True,
        )
        assert out["ok"] is True
        assert out["mode"] == MODE_PROCEDURAL_FALLBACK
        assert out["is_real_generation"] is False
        assert out["fallback_reason"] != ""
        assert "stream_compress_omni_media.py" in out["compress_command"]
        assert len(out["media"]) == 1
        assert out["media"][0]["dimensions"] == {"width": 512, "height": 512}
        assert out["media"][0]["bytes"] >= MIN_REAL_IMAGE_BYTES
        assert out["window_event"]["kind"] == "media_inspector"
        assert out["window_event"]["dimensions"] == {"width": 512, "height": 512}


# ---------------------------------------------------------------------------
# 4. Checkpoint Discovery & Compressed Manifest SHA-256 Tamper Rejection
# ---------------------------------------------------------------------------


class TestDiscoveryAndCompressedCheckpointIntegrity:
    def test_discovers_raw_spark_checkpoints_and_verified_compressed_checkpoint(self, tmp_path: Path):
        # Simulate DGX Spark already-downloaded models + a compressed Hunyuan3D checkpoint
        tts_dir = tmp_path / "Qwen3-TTS-1.7B-CustomVoice"
        tts_dir.mkdir()
        (tts_dir / "config.json").write_text('{"model_type": "qwen3_tts"}\n', encoding="utf-8")
        _write_pure_safetensors(tts_dir / "model.safetensors", {"w": ("U8", [4096], b"0" * 4096)})

        music_dir = tmp_path / "ACE-Step-1.5"
        music_dir.mkdir()
        (music_dir / "model_index.json").write_text('{"_class_name": "ACEStepPipeline"}\n', encoding="utf-8")
        _write_pure_safetensors(music_dir / "transformer.safetensors", {"w": ("U8", [8192], b"1" * 8192)})

        comp_3d = _build_compressed_checkpoint_fixture(
            tmp_path / "Hunyuan3D-2.1-helix-compressed",
            quant_format="nvfp4",
        )

        found = discover_specialist_checkpoints(search_roots=[tmp_path])
        assert found["qwen3-tts"].found is True
        assert found["qwen3-tts"].checkpoint_kind == "raw_hf_checkpoint"
        assert "stream_compress_omni_media.py" in found["qwen3-tts"].compress_command

        assert found["ace-step-1.5"].found is True
        assert found["ace-step-1.5"].checkpoint_kind == "raw_hf_checkpoint"

        assert found["hunyuan3d-2.1"].found is True
        assert found["hunyuan3d-2.1"].checkpoint_kind == "compressed_helix"
        assert found["hunyuan3d-2.1"].verified_compressed is True
        assert Path(found["hunyuan3d-2.1"].checkpoint_path).resolve() == comp_3d.resolve()

        # Missing image model reports exact path & download/compress commands
        assert found["hunyuan-image-3.0"].found is False
        assert found["hunyuan-image-3.0"].checkpoint_kind == "missing"
        assert "HunyuanImage-3.0" in found["hunyuan-image-3.0"].expected_path

    def test_compressed_loader_verifies_valid_and_rejects_tampered_manifest_and_shard(self, tmp_path: Path):
        ckpt = _build_compressed_checkpoint_fixture(tmp_path / "ACE-Step-1.5-compressed", quant_format="e8")

        # Valid checkpoint verifies & loads metadata with ZERO torch import
        bundle = load_compressed_specialist_weights(ckpt, device="cpu", load_tensors=False)
        assert bundle.shard_count == 1
        assert bundle.tensor_count == 2
        assert "e8" in bundle.codecs_detected
        assert "transformer.blocks.0.qkv.e8_codes" in bundle.tensor_index

        hdr_tensors, hdr_meta = read_safetensors_header(ckpt / "specialist_unit_0000.safetensors")
        assert hdr_meta["quant_format"] == "e8"
        assert hdr_tensors["transformer.blocks.0.qkv.e8_codes"]["shape"] == [32, 32]

        # 1) Tamper manifest JSON field (leaving manifest_sha256 stale) -> fail-closed!
        manifest_path = ckpt / OMNI_MEDIA_MANIFEST_FILENAME
        orig_manifest_text = manifest_path.read_text(encoding="utf-8")
        tampered_obj = json.loads(orig_manifest_text)
        tampered_obj["summary"]["blended_bits_per_weight"] = 0.01
        manifest_path.write_text(json.dumps(tampered_obj, indent=2), encoding="utf-8")

        with pytest.raises(SpecialistCheckpointIntegrityError, match="manifest_sha256"):
            load_compressed_specialist_weights(ckpt)

        # Restore manifest, then 2) tamper 1 byte inside the safetensors shard -> fail-closed!
        manifest_path.write_text(orig_manifest_text, encoding="utf-8")
        shard_path = ckpt / "specialist_unit_0000.safetensors"
        raw_shard = bytearray(shard_path.read_bytes())
        raw_shard[-1] ^= 0xFF
        shard_path.write_bytes(bytes(raw_shard))

        with pytest.raises(SpecialistCheckpointIntegrityError, match="SHA-256"):
            load_compressed_specialist_weights(ckpt)

        rec_non_raising = verify_compressed_specialist_manifest(ckpt, raise_on_error=False)
        assert rec_non_raising["ok"] is False
        assert rec_non_raising["verified"] is False
        assert len(rec_non_raising["errors"]) >= 1

    def test_rejects_path_traversal_and_failed_gate_manifest(self, tmp_path: Path):
        # Failed gate manifest
        bad_gate = _build_compressed_checkpoint_fixture(
            tmp_path / "bad_gate_ckpt",
            quant_format="fp8",
            all_gates_passed=False,
        )
        with pytest.raises(SpecialistCheckpointIntegrityError, match="all_gates_passed"):
            verify_compressed_specialist_manifest(bad_gate, raise_on_error=True)

        # Path traversal shard filename (even with freshly recomputed manifest_sha256!)
        trav_dir = tmp_path / "trav_ckpt"
        trav_dir.mkdir()
        body = {
            "schema": OMNI_MEDIA_MANIFEST_SCHEMA,
            "version": "test",
            "summary": {"all_gates_passed": True},
            "shards": [{"shard_filename": "../escape.safetensors", "sha256": "0" * 64}],
        }
        sha = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        (trav_dir / OMNI_MEDIA_MANIFEST_FILENAME).write_text(
            json.dumps({**body, "manifest_sha256": sha}),
            encoding="utf-8",
        )
        with pytest.raises(SpecialistCheckpointIntegrityError, match="escapes"):
            verify_compressed_specialist_manifest(trav_dir, raise_on_error=True)

    def test_tampered_compressed_checkpoint_blocks_adapter_execution_fail_closed(self, tmp_path: Path):
        ckpt = _build_compressed_checkpoint_fixture(tmp_path / "ACE-Step-1.5-helix-compressed", quant_format="e8")
        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="dgx_spark",
            search_roots=[tmp_path],
            allow_local_http_engines=False,
        )
        # Tamper shard on disk after discovery -> execute() must re-verify SHA-256 and reject!
        shard_path = ckpt / "specialist_unit_0000.safetensors"
        raw = bytearray(shard_path.read_bytes())
        raw[-1] ^= 0xAA
        shard_path.write_bytes(bytes(raw))
        with pytest.raises(SpecialistCheckpointIntegrityError, match="SHA-256"):
            rt.generate("music", {"prompt": "Should refuse tampered shard"}, allow_procedural_fallback=True)


# ---------------------------------------------------------------------------
# 5. Exact Wave 32 `helix.window_event.v1` Emission & UI Integration
# ---------------------------------------------------------------------------


class TestWave32WindowEventEmission:
    def test_audio_deck_media_inspector_and_studio_3d_envelopes(self, tmp_path: Path):
        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="dgx_spark",
            search_roots=[tmp_path],
            temp_reader=lambda: 62.0,
            allow_local_http_engines=False,
        )

        # Bind live real runners for Qwen3-TTS, ACE-Step-1.5, HunyuanImage-3.0, Hunyuan3D-2.1
        real_voice_wav = generate_procedural_speech_wav("Hello from Qwen3-TTS on DGX Spark.")
        real_music_wav = generate_procedural_music_wav("Ambient electronic symphony", duration_s=2.0, bpm=120.0)
        real_img_png = generate_highres_procedural_png("Brutalist glass mountain observatory", width=640, height=512, seed=9)
        real_mesh = generate_procedural_3d_mesh("Watertight geometric torus sculpture")

        rt.register_live_runner(
            "qwen3-tts",
            lambda _d, _p, _h: {"backend_name": "qwen3_tts_live", "mime_type": "audio/wav", "raw_bytes": real_voice_wav},
        )
        rt.register_live_runner(
            "ace-step-1.5",
            lambda _d, _p, _h: {"backend_name": "ace_step_1_5_live", "mime_type": "audio/wav", "raw_bytes": real_music_wav},
        )
        rt.register_live_runner(
            "hunyuan-image-3.0",
            lambda _d, _p, _h: {"backend_name": "hunyuan_image_3_live", "mime_type": "image/png", "raw_bytes": real_img_png},
        )
        rt.register_live_runner(
            "hunyuan3d-2.1",
            lambda _d, _p, _h: {
                "backend_name": "hunyuan3d_2_1_live",
                "mime_type": "model/obj",
                "raw_bytes": real_mesh["obj"].encode("utf-8"),
                "extra_files": {"sculpture.stl": real_mesh["stl"].encode("utf-8")},
                "artifact_meta": {
                    "model_id": real_mesh["model_id"],
                    "parts": real_mesh["parts"],
                    "metrics": real_mesh["metrics"],
                    "obj_text": real_mesh["obj"],
                    "stl_text": real_mesh["stl"],
                },
            },
        )

        # 1) Voice (Qwen3-TTS) -> audio_deck with data: URI
        v_ui = rt.generate("voice", {"text": "Hello from Qwen3-TTS on DGX Spark."})
        assert v_ui["ok"] is True
        assert v_ui["mode"] == MODE_REAL_SPECIALIST
        assert v_ui["is_real_generation"] is True
        ve = v_ui["window_event"]
        assert ve["schema"] == WINDOW_EVENT_SCHEMA
        assert ve["type"] == "helix.audio_deck.open"
        assert ve["kind"] == "audio_deck"
        assert ve["action"] == "open_audio_deck"
        assert ve["src"].startswith("data:audio/wav;base64,")
        assert ve["mime_type"] == "audio/wav"
        assert ve["duration_s"] > 0.5
        assert len(ve["peaks"]) == 96
        assert all(0.0 <= p <= 1.0 for p in ve["peaks"])
        assert ve["window_opts"]["kind"] == "audio_deck"
        assert "mobile_modal" in ve
        assert v_ui["media"][0]["mobile_downloadable"] is True
        assert v_ui["media"][0]["data_uri"] == ve["src"]

        # 2) Music (ACE-Step-1.5) -> audio_deck with same-origin /api/media/... URI
        m_ui = rt.generate(
            "music",
            {"prompt": "Ambient electronic symphony"},
            api_media_url="/api/media/ace-step-track.wav",
        )
        assert m_ui["ok"] is True
        assert m_ui["mode"] == MODE_REAL_SPECIALIST
        me = m_ui["window_event"]
        assert me["schema"] == WINDOW_EVENT_SCHEMA
        assert me["kind"] == "audio_deck"
        assert me["src"] == "/api/media/ace-step-track.wav"
        assert m_ui["media"][0]["data_uri"] == "/api/media/ace-step-track.wav"
        assert m_ui["media"][0]["mobile_downloadable"] is True

        # 3) Image (HunyuanImage-3.0) -> media_inspector with exact dimensions
        i_ui = rt.generate("image", {"prompt": "Brutalist glass mountain observatory"})
        assert i_ui["ok"] is True
        assert i_ui["mode"] == MODE_REAL_SPECIALIST
        ie = i_ui["window_event"]
        assert ie["schema"] == WINDOW_EVENT_SCHEMA
        assert ie["type"] == "helix.media_inspector.open"
        assert ie["kind"] == "media_inspector"
        assert ie["action"] == "open_media_inspector"
        assert ie["media_type"] == "image"
        assert ie["src"].startswith("data:image/png;base64,")
        assert ie["dimensions"] == {"width": 640, "height": 512}
        assert ie["window_opts"]["kind"] == "media_inspector"
        assert "mobile_modal" in ie
        assert i_ui["media"][0]["mobile_downloadable"] is True

        # 4) 3D Mesh (Hunyuan3D-2.1) -> studio_3d with watertight OBJ + STL
        d3_ui = rt.generate("3d", {"prompt": "Watertight geometric torus sculpture"})
        assert d3_ui["ok"] is True
        assert d3_ui["mode"] == MODE_REAL_SPECIALIST
        d3e = d3_ui["window_event"]
        assert d3e["schema"] == WINDOW_EVENT_SCHEMA
        assert d3e["type"] == "helix.studio_3d.open"
        assert d3e["kind"] == "studio_3d"
        assert d3e["action"] == "open_studio_3d"
        assert "v " in d3e["obj"] and "f " in d3e["obj"]
        assert "solid" in d3e["stl"]
        assert d3e["metrics"]["is_watertight"] is True
        assert d3_ui["media"][0]["stats"]["is_watertight"] is True
        assert d3e["window_opts"]["kind"] == "studio_3d"
        assert "mobile_modal" in d3e
        assert d3_ui["media"][0]["kind"] == "model_3d"
        assert any(dl["label"] == "STL" for dl in d3_ui["media"][0]["downloads"])

        # 5) Video procedural fallback -> media_inspector with high-res GIF >= 512x512
        vid_ui = rt.generate(
            "video",
            {"prompt": "Orbital twilight pulse", "width": 512, "height": 512, "num_frames": 3, "fps": 6},
            allow_procedural_fallback=True,
        )
        assert vid_ui["ok"] is True
        assert vid_ui["mode"] == MODE_PROCEDURAL_FALLBACK
        assert vid_ui["window_event"]["kind"] == "media_inspector"
        assert vid_ui["window_event"]["media_type"] == "gif"
        assert vid_ui["window_event"]["dimensions"] == {"width": 512, "height": 512}
        assert vid_ui["window_event"]["fps"] == 6.0

        # 6) All 4 real specialists co-resident simultaneously on DGX Spark!
        snap = rt.residency.snapshot()
        for mid in ("qwen3-tts", "ace-step-1.5", "hunyuan-image-3.0", "hunyuan3d-2.1"):
            assert mid in snap.gpu_resident_lru_to_mru
        assert snap.host_offload_count == 0

    def test_wires_cleanly_into_specialist_model_orchestrator_and_chat_media_extractor(self, tmp_path: Path):
        from qwen_learning.chat_tools import extract_and_strip_media
        from qwen_learning.specialist_model_orchestrator import SpecialistModelOrchestrator

        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="dgx_spark",
            search_roots=[tmp_path],
            allow_local_http_engines=False,
        )
        orch = SpecialistModelOrchestrator(hardware_id="rtx_5090_32gb", core_llm="qwen4-35b-a3b-e8")
        wired = rt.wire_into_orchestrator(orch, allow_procedural_fallback=True)
        assert "qwen3-tts" in wired
        assert "hunyuan-image-3.0" in wired
        assert "hunyuan3d-2.1" in wired

        res = orch.dispatch_specialist("tts", {"text": "Pure Qwen4 orchestrating compressed Qwen3-TTS."})
        assert res.ok is True
        assert res.core_llm_untouched is True
        assert res.artifact["window_event"]["kind"] == "audio_deck"

        clean, extracted = extract_and_strip_media(res.artifact)
        assert clean["rendered_inline"] is True
        assert len(extracted) == 1
        assert extracted[0]["kind"] == "audio"
        assert extracted[0]["data_uri"].startswith("data:audio/wav;base64,")

    def test_vision_role_and_unsafe_api_media_url_rejection(self, tmp_path: Path):
        rt = CompressedMediaSpecialistsRuntime(
            silicon_id="rtx_5090",
            search_roots=[tmp_path],
            allow_local_http_engines=False,
        )
        sample_png = generate_highres_procedural_png("Optical test target", width=512, height=512, seed=3)
        vis_ui = rt.generate(
            "vision",
            {"prompt": "Check resolution", "image_bytes": sample_png},
            allow_procedural_fallback=True,
        )
        assert vis_ui["ok"] is True
        assert vis_ui["mode"] == MODE_PROCEDURAL_FALLBACK
        assert vis_ui["vision_report"]["image_inspection"]["width"] == 512
        assert vis_ui["window_event"]["kind"] == "media_inspector"

        # Unsafe external/script URLs must be rejected fail-closed!
        for bad_url in ("javascript:alert(1)", "https://evil.example/a.wav"):
            with pytest.raises(ValueError):
                rt.generate(
                    "voice",
                    {"text": "Safe URI test"},
                    allow_procedural_fallback=True,
                    api_media_url=bad_url,
                )


# ---------------------------------------------------------------------------
# 6. Subprocess Lazy-Import Hygiene & Strict LF Encoding (`CR=0`)
# ---------------------------------------------------------------------------


class TestHygieneLazyImportsAndLF:
    def test_strictly_lazy_heavy_imports_in_fresh_subprocess(self):
        # 1) Direct module load proves ZERO heavy deps (not even numpy) in our file
        code_direct = (
            "import importlib.util, json, sys; "
            "spec = importlib.util.spec_from_file_location('cmr', 'qwen_learning/compressed_media_specialists_runtime.py'); "
            "mod = importlib.util.module_from_spec(spec); sys.modules['cmr'] = mod; spec.loader.exec_module(mod); "
            "mgr = mod.SpecialistResidencyManager(silicon_id='rtx_5090'); mgr.load('image'); "
            "blocked = ['torch', 'PIL', 'diffusers', 'numpy', 'safetensors', 'triton']; "
            "print(json.dumps({'loaded': [b for b in blocked if b in sys.modules]}))"
        )
        # 2) Full package import proves strictly lazy torch/PIL/diffusers/safetensors/triton
        code_pkg = (
            "import json, sys; "
            "import qwen_learning.compressed_media_specialists_runtime as m; "
            "mgr = m.SpecialistResidencyManager(silicon_id='rtx_5090'); "
            "mgr.load('image'); "
            "blocked = ['torch', 'PIL', 'diffusers', 'safetensors', 'triton']; "
            "loaded = [b for b in blocked if b in sys.modules]; "
            "print(json.dumps({'loaded': loaded, 'version': m.VERSION}))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        for code in (code_direct, code_pkg):
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            assert payload["loaded"] == [], f"Unexpected top-level heavy imports: {payload['loaded']}"

    def test_strict_lf_line_endings_on_owned_files(self):
        for rel in (
            "qwen_learning/compressed_media_specialists_runtime.py",
            "tests/test_compressed_media_specialists_runtime.py",
        ):
            raw = (REPO_ROOT / rel).read_bytes()
            assert b"\r" not in raw, f"CR byte found in {rel}; strict LF (CR=0) required"
