"""Wave 23C pytest suite: Production Streaming CLI for Ultra-Squeeze v3."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from scripts.stream_ultra_squeeze_v3 import (
    CheckpointIntegrityError,
    MANIFEST_FILENAME,
    RESUME_DIR_NAME,
    StreamUltraSqueezeV3Config,
    UltraSqueezeV3GateError,
    VERSION,
    build_dry_run_budget_report,
    build_synthetic_hf_moe_checkpoint,
    format_budget_human,
    main,
    run_self_test,
    stream_compress_hf_model_ultra_v3,
    unpack_ultra_v3_cube_from_dict,
    verify_ultra_squeeze_v3_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "stream_ultra_squeeze_v3.py"
TEST_PATH = Path(__file__).resolve()


# =============================================================================
# 1. Hygiene: Zero-Torch `--dry-run-budget`, Strict LF, Zero Unregistered Tokens
# =============================================================================


def test_dry_run_budget_zero_torch_import_and_flagship_targets() -> None:
    """`--dry-run-budget --preset all --json` MUST NOT import torch or scipy and must hit flagship size targets."""
    code = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "import scripts.stream_ultra_squeeze_v3 as cli\n"
        "buf = io.StringIO()\n"
        "with redirect_stdout(buf):\n"
        "    rc = cli.main(['--preset', 'all', '--dry-run-budget', '--json'])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
        "assert 'scipy' not in sys.modules, 'scipy was eagerly imported!'\n"
        "data = json.loads(buf.getvalue())\n"
        "models = data['models']\n"
        "qwen = models['qwen4-35b-a3b']\n"
        "qwen_ple = models['qwen4-35b-a3b-with-ple']\n"
        "ds = models['deepseek-v3-671b']\n"
        "kimi = models['kimi-k3-1-pro']\n"
        "assert qwen['total_serialized_gib'] < 3.0, qwen['total_serialized_gib']\n"
        "assert qwen_ple['total_serialized_gib'] < 3.0, qwen_ple['total_serialized_gib']\n"
        "assert qwen['hardware_headroom']['fits_single_rtx_5090_with_10b_kv'] is True\n"
        "assert qwen_ple['hardware_headroom']['fits_single_rtx_5090_with_10b_kv'] is True\n"
        "assert ds['hardware_headroom']['fits_single_rtx_5090_with_10b_kv'] is True\n"
        "assert ds['hardware_headroom']['fits_single_spark_128gb_with_10b_kv'] is True\n"
        "assert kimi['total_serialized_gib'] < 55.0, kimi['total_serialized_gib']\n"
        "assert kimi['compression_vs_bf16_x'] >= 100.0, kimi['compression_vs_bf16_x']\n"
        "assert kimi['hardware_headroom']['fits_single_spark_128gb_with_10b_kv'] is True\n"
        "assert kimi['hardware_headroom']['spark_128gb_headroom_with_10b_kv_gib'] >= 50.0\n"
        "assert kimi['streaming_compression_ram']['fits_spark_128gb_streaming'] is True\n"
        "for m in models.values():\n"
        "    assert m['context_10b']['target_tokens'] == 10_000_000_000\n"
        "    assert m['context_10b']['resident_ram_gib'] < 4.0\n"
        "    assert m['context_10b']['passes_4gib_ram_gate'] is True\n"
        "print(cli.VERSION)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert VERSION in proc.stdout


def test_dry_run_budget_single_presets_and_human_format() -> None:
    """Each individual preset produces valid JSON and readable human summary tables."""
    for preset in ("qwen4-35b-a3b", "deepseek-v3-671b", "kimi-k3-1-pro"):
        rep = build_dry_run_budget_report(preset=preset, group_layers=4)
        assert rep["preset"] == preset
        assert rep["meets_size_target"] is True
        assert rep["context_10b"]["passes_4gib_ram_gate"] is True
        table = format_budget_human(rep)
        assert rep["model_name"] in table
        assert "10B-Token Context RAM" in table

    all_rep = build_dry_run_budget_report(preset="all", group_layers=8)
    assert all_rep["group_layers"] == 8
    all_table = format_budget_human(all_rep)
    assert "Qwen4-35B-A3B" in all_table
    assert "Kimi-K3.1-Pro-2.94T" in all_table


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """Both CLI script and test file must use strict LF (zero CR) and zero unregistered env tokens."""
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    for path in (SCRIPT_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unexpected env tokens in {path}: {env_pat.findall(text)}"


# =============================================================================
# 2. End-to-End Streaming Compression -> --resume -> --verify -> 1-Byte Tamper
# =============================================================================


def test_end_to_end_streaming_compress_resume_verify_and_tamper_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Full lifecycle: synthetic 8-layer HF model -> compress -> --resume -> crash recovery -> --verify -> tamper."""
    src_dir = tmp_path / "hf_model_8layer"
    out_dir = tmp_path / "ultra_v3_out"
    build_synthetic_hf_moe_checkpoint(
        src_dir,
        num_layers=8,
        num_experts=32,
        hidden_dim=64,
        vocab_size=1024,
        ple_rows=1024,
        layout="fused_3d",
        white_noise_moe=False,
        seed=2026,
    )

    # 1. Initial O(G) streaming compression via CLI (`G=4` -> 2 layer groups + 1 global shard)
    rc1 = main(
        [
            "--model-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--group-layers",
            "4",
            "--device",
            "cpu",
            "--min-heldout-cosine",
            "0.985",
            "--max-moe-bpw",
            "0.25",
            "--json",
        ]
    )
    assert rc1 == 0
    manifest1 = json.loads(capsys.readouterr().out)
    s1 = manifest1["summary"]

    assert (out_dir / MANIFEST_FILENAME).is_file()
    assert (out_dir / "model.safetensors.index.json").is_file()
    assert (out_dir / "config.json").is_file()
    assert manifest1["reader_zero_mmap"] is True
    assert s1["all_gates_passed"] is True
    assert s1["groups_total"] == 2
    assert s1["groups_compressed_this_run"] == [0, 1]
    assert s1["groups_resumed"] == []
    assert s1["moe_effective_bpw"] <= 0.25
    assert s1["moe_effective_bpw"] <= 0.16
    assert s1["min_heldout_cosine"] >= 0.985
    assert s1["mean_attention_cosine"] >= 0.995
    assert s1["ple_compression_ratio"] >= 20.0
    assert s1["ple_svd_count"] == 0
    assert s1["white_noise_fallback_groups"] == []

    # 2. `--resume` idempotency check (MUST skip 100% of completed groups + global shards!)
    rc2 = main(
        [
            "--model-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--group-layers",
            "4",
            "--device",
            "cpu",
            "--min-heldout-cosine",
            "0.985",
            "--max-moe-bpw",
            "0.25",
            "--resume",
            "--json",
        ]
    )
    assert rc2 == 0
    manifest2 = json.loads(capsys.readouterr().out)
    s2 = manifest2["summary"]
    assert s2["groups_compressed_this_run"] == []
    assert s2["groups_resumed"] == [0, 1]
    assert s2["global_chunks_compressed_this_run"] == []
    assert s2["global_chunks_resumed"] == [0]

    # 3. Partial crash-recovery `--resume`: remove group 1 shard -> group 0 skipped, group 1 recompressed!
    grp1_shard = out_dir / manifest1["groups"][1]["shard_filename"]
    grp1_shard.unlink()
    rc3 = main(
        [
            "--model-dir",
            str(src_dir),
            "--output-dir",
            str(out_dir),
            "--group-layers",
            "4",
            "--device",
            "cpu",
            "--min-heldout-cosine",
            "0.985",
            "--max-moe-bpw",
            "0.25",
            "--resume",
            "--json",
        ]
    )
    assert rc3 == 0
    manifest3 = json.loads(capsys.readouterr().out)
    assert manifest3["summary"]["groups_resumed"] == [0]
    assert manifest3["summary"]["groups_compressed_this_run"] == [1]

    # 4. `--verify` pass via CLI (manifest + index + shards + tensor schema/finiteness + Wave 22C cube SHA-256!)
    rc_v = main(["--verify", str(out_dir)])
    assert rc_v == 0
    v_receipt = json.loads(capsys.readouterr().out)
    assert v_receipt["verified"] is True
    assert v_receipt["manifest_sha256_ok"] is True
    assert v_receipt["index_ok"] is True
    assert v_receipt["checked_shards"] == 3
    assert v_receipt["checked_v3_cubes"] == 2
    assert v_receipt["checked_tensors"] > 0
    assert v_receipt["errors"] == []

    # 5. Bit-exact off-disk cube decode determinism check (`0.0` drift, zero-mmap read!)
    from scripts.stream_ultra_squeeze_v3 import _PreadSafetensorsFile
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import UltraSqueezeV3Codec

    shard0_path = out_dir / manifest3["shards"][0]["shard_filename"]
    with _PreadSafetensorsFile(shard0_path) as pf:
        cubes_meta = json.loads(pf.metadata()["helix_ultra_v3_cubes"])
        loaded0 = {tk: pf.get_tensor(tk) for tk in pf.keys()}
    ckey, cspec = next(iter(cubes_meta.items()))
    pkg_disk = unpack_ultra_v3_cube_from_dict(loaded0, ckey, cspec["cube_meta"])
    assert pkg_disk.verify_checksum(raise_on_error=True) is True
    d1 = UltraSqueezeV3Codec.decompress(pkg_disk, verify_checksum=True, backend="cpu")
    d2 = UltraSqueezeV3Codec.decompress(pkg_disk, verify_checksum=True, backend="cpu")
    assert float((d1 - d2).abs().max().item()) == 0.0
    del loaded0, pkg_disk, d1, d2

    # 6. Negative Control A: 1-byte shard flip MUST fail closed!
    orig_bytes = shard0_path.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0x01
    shard0_path.write_bytes(bytes(tampered))

    rc_bad = main(["--verify", str(out_dir)])
    assert rc_bad == 2
    bad_receipt = json.loads(capsys.readouterr().out)
    assert bad_receipt["verified"] is False
    assert any("SHA-256 mismatch" in e for e in bad_receipt["errors"])
    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True)

    # 7. Negative Control B: restore shard, tamper `helix_ultra_v3_manifest.json` -> MUST fail closed!
    shard0_path.write_bytes(orig_bytes)
    assert verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True)["verified"] is True

    m_path = out_dir / MANIFEST_FILENAME
    m_obj = json.loads(m_path.read_text(encoding="utf-8"))
    m_obj["activated"] = True
    m_path.write_text(json.dumps(m_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(CheckpointIntegrityError, match="manifest_sha256 mismatch"):
        verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True)


# =============================================================================
# 3. Negative Control: White-Noise MoE Cube Honest Fallback (No Fake Sub-0.2 b/w)
# =============================================================================


def test_white_noise_moe_cube_honest_fallback_without_fake_sub_0p2_claim(tmp_path: Path) -> None:
    """i.i.d. white-noise MoE cubes MUST honestly fall back to independent E8+tANS (> 0.50 b/w) and still verify."""
    src_dir = tmp_path / "hf_white_noise_4layer"
    out_dir = tmp_path / "ultra_v3_white_noise_out"
    build_synthetic_hf_moe_checkpoint(
        src_dir,
        num_layers=4,
        num_experts=16,
        hidden_dim=64,
        vocab_size=1024,
        ple_rows=1024,
        layout="fused_3d",
        white_noise_moe=True,
        seed=777,
    )

    cfg = StreamUltraSqueezeV3Config(
        group_layers=4,
        device="cpu",
        min_heldout_cosine=0.985,
        max_moe_bpw=0.25,
        seed=777,
    )
    manifest = stream_compress_hf_model_ultra_v3(src_dir, out_dir, config=cfg, resume=False, verbose=False)
    summary = manifest["summary"]
    grp0 = manifest["groups"][0]
    cube_reps = [t for t in grp0["tensors"] if t["tensor_class"] == "moe_cube_v3"]
    assert len(cube_reps) == 1
    c0 = cube_reps[0]

    assert summary["white_noise_fallback_groups"] == [0]
    assert grp0["white_noise_fallback"] is True
    assert c0["fractal_used"] is False
    assert c0["coding_mode"] == "independent_fallback"
    assert c0["fallback_reason"] == "low_atlas_match_cosine"
    assert c0["white_noise_fallback"] is True
    assert c0["bits_per_weight"] > 0.50  # Honest entropy rate — NEVER fake sub-0.2 b/w!

    # Honest fallback checkpoint must STILL pass full SHA-256 + Wave 22C cube integrity verification!
    receipt = verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)
    assert receipt["verified"] is True
    assert receipt["checked_v3_cubes"] == 1


# =============================================================================
# 4. HF Layout Coverage (per_expert_2d, Rectangular SwiGLU, Hero + Chunking) & Fail-Closed Gates
# =============================================================================


def test_per_expert_2d_with_hero_experts_and_expert_chunking(tmp_path: Path) -> None:
    """Verify per-expert 2D HF keys + top-M hero high-fi lane + bounded expert chunking."""
    src_dir = tmp_path / "hf_per_expert_2d"
    out_dir = tmp_path / "ultra_v3_per_expert_out"
    build_synthetic_hf_moe_checkpoint(
        src_dir,
        num_layers=4,
        num_experts=18,
        hidden_dim=64,
        vocab_size=1024,
        ple_rows=1024,
        layout="per_expert_2d",
        white_noise_moe=False,
        seed=1337,
    )

    cfg = StreamUltraSqueezeV3Config(
        group_layers=4,
        expert_chunk_size=8,  # 16 cold experts -> 2 chunks of 8 experts each
        top_m_hero=2,
        device="cpu",
        min_heldout_cosine=0.985,
        max_moe_bpw=0.35,  # small 8-expert chunk amortizes atlas over fewer slices
        seed=1337,
    )
    manifest = stream_compress_hf_model_ultra_v3(src_dir, out_dir, config=cfg, resume=False)
    grp0 = manifest["groups"][0]
    hero_reps = [t for t in grp0["tensors"] if t["tensor_class"] == "hero_expert"]
    cube_reps = [t for t in grp0["tensors"] if t["tensor_class"] == "moe_cube_v3"]

    assert len(hero_reps) == 4 * 2  # 4 layers x 2 hero experts
    assert all(r["cosine"] >= 0.990 for r in hero_reps)
    assert len(cube_reps) == 2
    assert all(c["fractal_used"] is True for c in cube_reps)
    assert manifest["summary"]["min_heldout_cosine"] >= 0.985

    receipt = verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)
    assert receipt["verified"] is True
    assert receipt["checked_v3_cubes"] == 2


def test_rectangular_swiglu_fused_3d_streaming_and_verify(tmp_path: Path) -> None:
    """Verify rectangular SwiGLU (`gate_proj`, `up_proj`, `down_proj` with `H != D`) streams and verifies."""
    src_dir = tmp_path / "hf_swiglu_rect"
    out_dir = tmp_path / "ultra_v3_swiglu_out"
    build_synthetic_hf_moe_checkpoint(
        src_dir,
        num_layers=4,
        num_experts=16,
        hidden_dim=64,
        moe_intermediate_size=48,
        vocab_size=1024,
        ple_rows=1024,
        layout="swiglu_fused_3d",
        white_noise_moe=False,
        seed=2029,
    )

    cfg = StreamUltraSqueezeV3Config(
        group_layers=4,
        device="cpu",
        min_heldout_cosine=0.980,
        max_moe_bpw=0.30,
        seed=2029,
    )
    manifest = stream_compress_hf_model_ultra_v3(src_dir, out_dir, config=cfg, resume=False)
    grp0 = manifest["groups"][0]
    cube_reps = [t for t in grp0["tensors"] if t["tensor_class"] == "moe_cube_v3"]
    assert len(cube_reps) == 3  # gate_proj, up_proj, down_proj
    assert all(c["fractal_used"] is True for c in cube_reps)
    assert manifest["summary"]["moe_effective_bpw"] <= 0.30

    receipt = verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True, verify_tensors=True)
    assert receipt["verified"] is True
    assert receipt["checked_v3_cubes"] == 3


def test_fail_closed_gate_breach_and_resume_config_mismatch(tmp_path: Path) -> None:
    """Impossible rate gates raise `UltraSqueezeV3GateError`, and mismatched `--resume` config raises `ValueError`."""
    src_dir = tmp_path / "hf_gate_test"
    out_bad = tmp_path / "out_bad_gate"
    out_ok = tmp_path / "out_resume_mismatch"
    build_synthetic_hf_moe_checkpoint(
        src_dir,
        num_layers=4,
        num_experts=16,
        hidden_dim=64,
        vocab_size=1024,
        ple_rows=1024,
        layout="fused_3d",
        seed=404,
    )

    # 1. Impossible max_moe_bpw=0.05 MUST fail closed BEFORE writing the shard!
    bad_cfg = StreamUltraSqueezeV3Config(
        group_layers=4,
        device="cpu",
        max_moe_bpw=0.05,
        seed=404,
    )
    with pytest.raises(UltraSqueezeV3GateError, match="moe_bpw"):
        stream_compress_hf_model_ultra_v3(src_dir, out_bad, config=bad_cfg)
    assert not (out_bad / MANIFEST_FILENAME).exists()

    # 2. Changing seed with `--resume` MUST fail closed!
    ok_cfg = StreamUltraSqueezeV3Config(group_layers=4, device="cpu", max_moe_bpw=0.25, seed=404)
    stream_compress_hf_model_ultra_v3(src_dir, out_ok, config=ok_cfg, resume=False)
    assert (out_ok / RESUME_DIR_NAME / "group_0000.json").is_file()

    changed_cfg = StreamUltraSqueezeV3Config(group_layers=4, device="cpu", max_moe_bpw=0.25, seed=999)
    with pytest.raises(ValueError, match="compression settings changed"):
        stream_compress_hf_model_ultra_v3(src_dir, out_ok, config=changed_cfg, resume=True)


# =============================================================================
# 5. Built-In `--self-test` Receipt Verification
# =============================================================================


def test_builtin_self_test_passes_end_to_end() -> None:
    """`run_self_test` completes synthetic 8-layer compress -> resume -> verify -> tamper fail-closed cleanly."""
    receipt = run_self_test(group_layers=4, device="cpu", seed=2026)
    assert receipt["self_test_passed"] is True
    assert receipt["compression_summary"]["all_gates_passed"] is True
    assert receipt["compression_summary"]["moe_effective_bpw"] <= 0.25
    assert receipt["compression_summary"]["min_heldout_cosine"] >= 0.985
    assert receipt["resume_check"]["idempotent_skip_all"] is True
    assert receipt["verification_clean"]["verified"] is True
    assert receipt["verification_clean"]["checked_v3_cubes"] == 2
    assert receipt["tamper_negative_control"]["failed_closed"] is True
