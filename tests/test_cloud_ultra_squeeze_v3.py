"""Wave 25A pytest suite: Multi-GPU CUDA-Batched Ultra-Squeeze v3 Ops & Cloud Stream-Download-and-Evict Runner."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.cross_layer_error_feedback_cascade import make_calibration_and_test_activations
from qwen_learning.fractal_3d_cube_compressor import (
    _match_tiles_against_atlas,
    _reconstruct_fractal_tiles,
    make_synthetic_3d_moe_cube,
)
from qwen_learning.gpu_batched_ultra_v3_ops import (
    MANIFEST_FILENAME,
    ShardedManifestError,
    VERSION as OPS_VERSION,
    batched_d4_fractal_match_torch,
    batched_d4_reconstruct_tiles_torch,
    batched_rank_e8_ball36_torch,
    batched_viterbi_dp_torch,
    batched_viterbi_e8_tcq_torch,
    benchmark_batched_d4_matching,
    benchmark_batched_viterbi_tcq,
    canonical_sha256,
    compress_ultra_v3_cube_batched,
    file_sha256,
    merge_sharded_manifests,
    partition_layer_groups,
    verify_disjoint_partition,
)
from qwen_learning.non_uniform_trellis_e8_vq import (
    E8TrellisQuantizer,
    decode_e8_trellis,
    rank_e8_ball36,
    viterbi_encode_e8_trellis,
    viterbi_encode_e8_trellis_hessian,
)
from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import (
    UltraSqueezeV3Codec,
    UltraSqueezeV3Config,
    make_synthetic_moe_router_weights,
)
from scripts.cloud_ultra_squeeze_v3_runner import (
    PLAN_SCHEMA,
    VERSION as RUNNER_VERSION,
    build_cloud_execution_plan,
    build_multi_shard_mock_hf_repo,
    format_cloud_plan_human,
    main,
    push_verified_checkpoint_to_hub,
    run_cloud_self_test,
    run_rank_stream_download_and_evict,
)
from scripts.stream_ultra_squeeze_v3 import (
    CheckpointIntegrityError,
    StreamUltraSqueezeV3Config,
    verify_ultra_squeeze_v3_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OPS_PATH = REPO_ROOT / "qwen_learning" / "gpu_batched_ultra_v3_ops.py"
RUNNER_PATH = REPO_ROOT / "scripts" / "cloud_ultra_squeeze_v3_runner.py"
TEST_PATH = Path(__file__).resolve()


# =============================================================================
# 1. Hygiene: Zero-Torch `--plan --json`, Strict LF, Zero Unregistered Tokens
# =============================================================================


def test_cloud_plan_zero_torch_import_and_flagship_targets() -> None:
    """`--plan --json` MUST NOT import torch or scipy and must prove Kimi 2.94T < 150 GB disk in 30-60 min."""
    code = (
        "import io, json, sys\n"
        "from contextlib import redirect_stdout\n"
        "import qwen_learning.gpu_batched_ultra_v3_ops as ops\n"
        "import scripts.cloud_ultra_squeeze_v3_runner as cli\n"
        "assert 'torch' not in sys.modules, 'torch eagerly imported on module load!'\n"
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported on module load!'\n"
        "for preset, gpus, gpu in [\n"
        "    ('kimi-k3-1-pro', 8, 'h200'),\n"
        "    ('kimi-k3-1-pro', 8, 'b200'),\n"
        "    ('deepseek-v3-671b', 8, 'h200'),\n"
        "    ('qwen4-35b-a3b', 8, 'h200'),\n"
        "    ('qwen4-35b-a3b', 1, 'spark'),\n"
        "]:\n"
        "    buf = io.StringIO()\n"
        "    with redirect_stdout(buf):\n"
        "        rc = cli.main(['--preset', preset, '--gpus', str(gpus), '--cloud-gpu', gpu, '--plan', '--json'])\n"
        "    assert rc == 0, f'rc={rc} for {preset}/{gpu}'\n"
        "    assert 'torch' not in sys.modules, f'torch imported during --plan {preset}/{gpu}!'\n"
        "    assert 'scipy' not in sys.modules, f'scipy imported during --plan {preset}/{gpu}!'\n"
        "    plan = json.loads(buf.getvalue())\n"
        "    assert plan['schema'] == cli.PLAN_SCHEMA\n"
        "    assert plan['disk_budget']['peak_disk_gb'] < 150.0, plan['disk_budget']\n"
        "    assert plan['disk_budget']['under_150_gb_gate'] is True\n"
        "    assert plan['timing']['network_bandwidth_gbps'] == 25.0\n"
        "    assert plan['timing']['exact_download_time_min'] > 0.0\n"
        "    assert plan['timing']['pipelined_total_wall_min'] > 0.0\n"
        "    assert plan['target_hf_repo'].startswith('nathano11/')\n"
        "    assert plan['target_hf_repo'].endswith('-E8-v3')\n"
        "    assert 'huggingface-cli upload nathano11/' in plan['commands']['hf_push_command']\n"
        "    assert plan['partition']['disjoint_verified'] is True\n"
        "    if preset == 'kimi-k3-1-pro' and gpu == 'h200':\n"
        "        assert 25.0 <= plan['timing']['pipelined_total_wall_min'] <= 60.0, plan['timing']\n"
        "        assert plan['target_hf_repo'] == 'nathano11/Kimi-K3.1-Pro-E8-v3'\n"
        "        assert plan['cost_estimate']['estimated_cloud_cost_usd'] > 0.0\n"
        "    if gpu == 'spark':\n"
        "        assert plan['cost_estimate']['estimated_cloud_cost_usd'] == 0.0\n"
        "print(ops.VERSION + '|' + cli.VERSION)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"{OPS_VERSION}|{RUNNER_VERSION}" in proc.stdout


def test_cloud_plan_human_rendering_and_validation() -> None:
    """Human-readable plan formatter renders key metrics and invalid options fail closed."""
    plan = build_cloud_execution_plan(preset="kimi-k3-1-pro", gpus=8, cloud_gpu="b200", group_layers=4)
    assert plan["schema"] == PLAN_SCHEMA
    assert plan["disk_budget"]["peak_disk_gb"] < 150.0
    assert plan["disk_budget"]["peak_disk_reduction_pct"] >= 90.0
    assert plan["timing"]["pipelined_total_wall_min"] <= 60.0
    txt = format_cloud_plan_human(plan)
    assert "Kimi-K3.1-Pro-2.94T" in txt
    assert "nathano11/Kimi-K3.1-Pro-E8-v3" in txt
    assert "PASS" in txt

    with pytest.raises(ValueError, match="Unsupported preset"):
        build_cloud_execution_plan(preset="unknown-model")
    with pytest.raises(ValueError, match="Unsupported cloud_gpu"):
        build_cloud_execution_plan(preset="kimi-k3-1-pro", cloud_gpu="tpu")
    with pytest.raises(ValueError, match="gpus"):
        build_cloud_execution_plan(preset="kimi-k3-1-pro", gpus=0)


def test_strict_lf_and_zero_unregistered_env_tokens() -> None:
    """All Wave 25A files must use strict LF (zero CR) and zero unregistered env tokens."""
    env_pat = re.compile(r"HELIX" + r"_[A-Z0-9_]+")
    for path in (OPS_PATH, RUNNER_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unexpected env tokens in {path}: {env_pat.findall(text)}"


# =============================================================================
# 2. Batched D_4 Dihedral Matching & Batched Viterbi E8 TCQ Parity + Speedup
# =============================================================================


def test_batched_d4_fractal_match_exact_parity_and_cpu_speedup() -> None:
    """`batched_d4_fractal_match_torch` matches Wave 19A `< 1e-5` (bit-exact) with >= 5x CPU speedup."""
    bench = benchmark_batched_d4_matching(
        num_layers=4,
        num_experts=32,
        n_tiles_per_slice=64,
        atlas_size=32,
        contraction_max=0.98,
        repeats=5,
        device="cpu",
        seed=2026,
    )
    assert bench["parity_lt_1e5"] is True
    assert bench["idx_exact_match_vs_wave19a"] == 1.0
    assert bench["d4_exact_match_vs_wave19a"] == 1.0
    assert bench["max_scale_err_vs_wave19a"] < 1e-5
    assert bench["mean_cosine_err_vs_wave19a"] < 1e-5
    assert bench["idx_exact_match_vs_loop"] == 1.0
    assert bench["d4_exact_match_vs_loop"] == 1.0
    assert bench["max_scale_err_vs_loop"] < 1e-5
    assert bench["speedup_vs_loop_x"] >= 5.0
    assert bench["speedup_ge_5x"] is True

    # Also verify (..., 8, 8) shape handling, tile reconstruction parity, and fail-closed checks
    gen = torch.Generator(device="cpu").manual_seed(77)
    tiles_8x8 = torch.randn((2, 8, 16, 8, 8), generator=gen, dtype=torch.float32)
    atlas = torch.randn((16, 64), generator=gen, dtype=torch.float32)
    b_idx, b_d4, b_sc, b_cos = batched_d4_fractal_match_torch(tiles_8x8, atlas, contraction_max=0.95)
    assert tuple(b_idx.shape) == (2, 8, 16)
    assert tuple(b_d4.shape) == (2, 8, 16)
    assert tuple(b_sc.shape) == (2, 8, 16)
    assert float(b_sc.abs().max().item()) <= 0.95 + 1e-7

    w_idx, w_d4, w_sc, w_cos = _match_tiles_against_atlas(
        tiles_8x8.reshape(-1, 64), atlas, contraction_max=0.95
    )
    assert torch.equal(b_idx.reshape(-1), w_idx)
    assert torch.equal(b_d4.reshape(-1), w_d4)
    assert float((b_sc.reshape(-1) - w_sc).abs().max().item()) < 1e-5
    assert abs(b_cos - w_cos) < 1e-5

    rec_bat = batched_d4_reconstruct_tiles_torch(atlas, b_idx, b_d4, b_sc)
    rec_ref = _reconstruct_fractal_tiles(atlas, w_idx, w_d4, w_sc).reshape(2, 8, 16, 64)
    assert float((rec_bat - rec_ref).abs().max().item()) == 0.0

    # Fail-closed invalid inputs
    bad_tiles = tiles_8x8.clone()
    bad_tiles[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        batched_d4_fractal_match_torch(bad_tiles, atlas, contraction_max=0.98)
    with pytest.raises(ValueError, match="contraction_max"):
        batched_d4_fractal_match_torch(tiles_8x8, atlas, contraction_max=1.05)


@pytest.mark.parametrize(
    ("num_states", "trellis_mode"),
    [
        (16, "e8_re8_ball24"),
        (8, "e8_re8_ball24"),
        (16, "ungerboeck_4coset_lut"),
        (8, "ungerboeck_4coset_lut"),
    ],
)
def test_batched_viterbi_e8_tcq_exact_parity_across_states_and_modes(
    num_states: int,
    trellis_mode: str,
) -> None:
    """`batched_viterbi_e8_tcq_torch` matches Wave 16B `E8TrellisQuantizer` `< 1e-5` (bit-exact)."""
    bench = benchmark_batched_viterbi_tcq(
        rows=64,
        cols=256,
        num_states=num_states,
        trellis_mode=trellis_mode,
        device="cpu",
        seed=2026 + num_states,
    )
    assert bench["parity_lt_1e5"] is True
    assert bench["max_recon_err"] < 1e-5
    assert bench["max_scale_err"] < 1e-5
    assert bench["exact_code_match_rate"] == 1.0
    assert bench["speedup_x"] > 1.2


def test_batched_viterbi_dp_thousands_of_rows_and_hessian_parity() -> None:
    """Verify batched Viterbi DP across 2048 rows simultaneously + Hessian-weighted TCQ + ball-36 ranking parity."""
    gen = torch.Generator(device="cpu").manual_seed(999)
    q = E8TrellisQuantizer(num_states=16, trellis_mode="e8_re8_ball24", device="cpu")

    # 1. Batched Viterbi DP across 2048 rows x 32 steps simultaneously (zero row loops!)
    costs = torch.rand((2048, 32, 16), generator=gen, dtype=torch.float32)
    pb_ref, cs_ref = q._run_viterbi_dp(costs, init_state=3)
    pb_bat, cs_bat = batched_viterbi_dp_torch(
        costs,
        q.pred_state_lut,
        q.pred_branch_lut,
        q.pred_coset_lut,
        q.branch_coset_lut,
        init_state=3,
    )
    assert torch.equal(pb_ref, pb_bat)
    assert torch.equal(cs_ref, cs_bat)

    # 2. Hessian-weighted TCQ parity
    w = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    h_diag = torch.ones((128,), dtype=torch.float32)
    h_diag[0::8] = 25.0
    pkg_ref = viterbi_encode_e8_trellis_hessian(w, h_diag, quantizer=q, use_hadamard=False, seed=42)
    pkg_bat = batched_viterbi_e8_tcq_torch(w, quantizer=q, use_hadamard=False, seed=42, hessian=h_diag)
    w_ref = decode_e8_trellis(pkg_ref, quantizer=q)
    w_bat = decode_e8_trellis(pkg_bat, quantizer=q)
    assert float((w_ref - w_bat).abs().max().item()) < 1e-5
    assert torch.equal(pkg_ref.packed_codes, pkg_bat.packed_codes)

    # 3. Vectorized ball-36 ranking parity on valid E8 points (both integer D8 & half-integer D8+1/2)
    from qwen_learning.e8_lattice_compressor import quantize_e8

    e8_pts = quantize_e8(torch.randn((512, 8), generator=gen) * 1.2, backend="pytorch")
    r_ref = rank_e8_ball36(e8_pts)
    r_bat = batched_rank_e8_ball36_torch(e8_pts)
    assert torch.equal(r_ref, r_bat)


def test_compress_ultra_v3_cube_batched_sha256_bit_exact_with_wave22c() -> None:
    """`compress_ultra_v3_cube_batched` matches Wave 22C `UltraSqueezeV3Codec.compress` bit-for-bit."""
    cube = make_synthetic_3d_moe_cube(num_layers=4, num_experts=32, out_features=64, in_features=64, seed=2026)
    routers = make_synthetic_moe_router_weights(num_layers=4, num_experts=32, hidden_dim=64, seed=2026)
    x_cal, _ = make_calibration_and_test_activations(
        num_cal=128, num_test=128, hidden_dim=64, semantic_rank=24, cal_seed=101, test_seed=202
    )
    cfg = UltraSqueezeV3Config(
        atlas_size=32, enable_error_feedback=True, ef_rank=5, top_k=2, measure_tcq_ablation=False, seed=2026
    )

    pkg_ref, _ = UltraSqueezeV3Codec.compress(cube, config=cfg, calibration_activations=x_cal, router_weights=routers)
    pkg_bat, rep_bat = compress_ultra_v3_cube_batched(
        cube, config=cfg, calibration_activations=x_cal, router_weights=routers
    )
    assert rep_bat["batched_ops"] is True
    assert pkg_bat.checksum_sha256 == pkg_ref.checksum_sha256
    w_ref = UltraSqueezeV3Codec.decompress(pkg_ref, verify_checksum=True)
    w_bat = UltraSqueezeV3Codec.decompress(pkg_bat, verify_checksum=True)
    assert float((w_ref - w_bat).abs().max().item()) == 0.0


# =============================================================================
# 3. Multi-GPU Disjoint Layer Partitioner (2-Rank, 4-Rank, 8-Rank) & Manifest Merge
# =============================================================================


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
@pytest.mark.parametrize("policy", ["contiguous", "round_robin"])
def test_partition_layer_groups_disjoint_across_ranks(world_size: int, policy: str) -> None:
    """Verify exact disjoint layer & group coverage for 1, 2, 4, and 8 GPUs across odd & even layer counts."""
    for num_layers, group_layers in ((8, 2), (12, 2), (40, 4), (61, 4), (76, 4), (4, 4)):
        res = verify_disjoint_partition(num_layers, group_layers, world_size, policy=policy)
        assert res["disjoint_verified"] is True
        assert res["max_imbalance_groups"] <= 1
        assert res["global_owner_rank"] == 0

        # Confirm each individual rank plan matches expected contract
        all_layers: list[int] = []
        for rk in range(world_size):
            plan = partition_layer_groups(num_layers, group_layers, rk, world_size, policy=policy)
            assert plan.owns_global_shards is (rk == 0)
            all_layers.extend(plan.assigned_layer_indices)
        assert sorted(all_layers) == list(range(num_layers))

    with pytest.raises(ValueError, match="rank"):
        partition_layer_groups(16, 4, 4, 4)
    with pytest.raises(ValueError, match="policy"):
        partition_layer_groups(16, 4, 0, 2, policy="random")


def test_four_rank_disjoint_stream_compress_merge_and_negative_controls(tmp_path: Path) -> None:
    """End-to-end 4-rank disjoint compression + merge + Wave 23C verify + fail-closed merge negative controls."""
    mock_repo = tmp_path / "mock_hf_8layer_4rank"
    out_dir = tmp_path / "out_4rank"
    build_multi_shard_mock_hf_repo(
        mock_repo,
        num_layers=8,
        layers_per_raw_shard=2,
        num_experts=24,
        hidden_dim=64,
        vocab_size=512,
        ple_rows=512,
        seed=1234,
    )
    cfg = StreamUltraSqueezeV3Config(
        group_layers=2,
        device="cpu",
        min_heldout_cosine=0.985,
        max_moe_bpw=0.25,
        min_attention_cosine=0.990,
        min_ple_ratio=16.0,
        seed=1234,
    )

    rank_manifests: list[dict] = []
    rank_paths: list[Path] = []
    for rk in range(4):
        rm = run_rank_stream_download_and_evict(
            source_repo=mock_repo,
            staging_dir=tmp_path / f"stage_r{rk}",
            output_dir=out_dir,
            rank=rk,
            world_size=4,
            config=cfg,
            evict_after_verify=True,
        )
        rank_manifests.append(rm)
        rank_paths.append(out_dir / f"rank_{rk:04d}_of_0004.manifest.json")
        assert [g["group_idx"] for g in rm["groups"]] == [rk]
        assert len(rm["global_shards"]) == (1 if rk == 0 else 0)
        assert rm["eviction_summary"]["remaining_staged_raw_shards"] == []
        assert rm["eviction_summary"]["all_evictions_verified_first"] is True

    # Merge all 4 ranks and verify 100% with Wave 23C verifier
    merged = merge_sharded_manifests(rank_paths, out_dir, verify_files=True, write_outputs=True)
    assert merged["world_size"] == 4
    assert merged["summary"]["groups_total"] == 4
    assert merged["summary"]["merged_from_ranks"] == [0, 1, 2, 3]
    v_rec = verify_ultra_squeeze_v3_checkpoint(out_dir, raise_on_error=True, verify_tensors=True, verify_v3_cubes=True)
    assert v_rec["verified"] is True
    assert v_rec["checked_shards"] == 5
    assert v_rec["checked_v3_cubes"] == 4

    # Negative Control 1: Missing rank MUST fail closed
    with pytest.raises(ShardedManifestError, match="missing ranks"):
        merge_sharded_manifests(rank_paths[:3], out_dir, verify_files=True, write_outputs=False)

    # Negative Control 2: Duplicate rank MUST fail closed
    with pytest.raises(ShardedManifestError, match="Duplicate rank"):
        merge_sharded_manifests([rank_paths[0], rank_paths[0], rank_paths[2], rank_paths[3]], out_dir, write_outputs=False)

    # Negative Control 3: Tampered rank manifest SHA-256 MUST fail closed
    bad_rm = copy.deepcopy(rank_manifests[1])
    bad_rm["summary"]["elapsed_ms"] = 999999.0
    with pytest.raises(ShardedManifestError, match="SHA-256 mismatch"):
        merge_sharded_manifests([rank_manifests[0], bad_rm, rank_manifests[2], rank_manifests[3]], out_dir, write_outputs=False)

    # Negative Control 4: Mismatched config_fingerprint MUST fail closed
    mismatch_rm = copy.deepcopy(rank_manifests[2])
    mismatch_rm["config_fingerprint"] = "f" * 64
    mismatch_body = {k: v for k, v in mismatch_rm.items() if k != "manifest_sha256"}
    mismatch_rm["manifest_sha256"] = canonical_sha256(mismatch_body)
    with pytest.raises(ShardedManifestError, match="config_fingerprint"):
        merge_sharded_manifests([rank_manifests[0], rank_manifests[1], mismatch_rm, rank_manifests[3]], out_dir, write_outputs=False)

    # Negative Control 5: Tampered on-disk compressed shard MUST fail closed during merge AND refuse push-to-hub!
    shard0 = out_dir / merged["shards"][0]["shard_filename"]
    orig_bytes = shard0.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0x01
    shard0.write_bytes(bytes(tampered))
    try:
        with pytest.raises(ShardedManifestError, match="SHA-256 mismatch"):
            merge_sharded_manifests(rank_paths, out_dir, verify_files=True, write_outputs=False)
        with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
            push_verified_checkpoint_to_hub(out_dir, "nathano11/test-tampered-E8-v3", dry_run=True)
    finally:
        shard0.write_bytes(orig_bytes)


# =============================================================================
# 4. End-to-End 2-Rank `--stream-download-and-evict` CLI & Built-In `--self-test`
# =============================================================================


def test_cli_two_rank_stream_download_and_evict_merge_resume_and_tamper_preserve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise full CLI lifecycle: 2 ranks `--stream-download-and-evict` -> `--merge-ranks` -> `--resume` -> tamper."""
    mock_repo = tmp_path / "mock_cli_repo"
    out_dir = tmp_path / "cli_out"
    stage_r0 = tmp_path / "cli_stage_0"
    stage_r1 = tmp_path / "cli_stage_1"

    repo_info = build_multi_shard_mock_hf_repo(
        mock_repo,
        num_layers=12,
        layers_per_raw_shard=2,
        num_experts=24,
        hidden_dim=64,
        vocab_size=1024,
        ple_rows=1024,
        seed=2026,
    )

    for rk, st_dir in ((0, stage_r0), (1, stage_r1)):
        rc = main(
            [
                "--source-repo",
                str(mock_repo),
                "--staging-dir",
                str(st_dir),
                "--output-dir",
                str(out_dir),
                "--group-layers",
                "2",
                "--rank",
                str(rk),
                "--world-size",
                "2",
                "--device",
                "cpu",
                "--stream-download-and-evict",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        es = payload["rank_manifest"]["eviction_summary"]
        assert es["all_evictions_verified_first"] is True
        assert es["remaining_staged_raw_shards"] == []

    # Merge via CLI + dry-run push to nathano11/...
    rc_m = main(
        [
            "--output-dir",
            str(out_dir),
            "--world-size",
            "2",
            "--merge-ranks",
            "--push-to-hub",
            "nathano11/mock-cli-E8-v3",
            "--dry-run-push",
        ]
    )
    assert rc_m == 0
    m_out = json.loads(capsys.readouterr().out)
    assert m_out["verification"]["verified"] is True
    assert m_out["verification"]["checked_shards"] == 7
    assert m_out["verification"]["checked_v3_cubes"] == 6
    assert m_out["hub_push"]["verified_before_push"] is True
    assert m_out["hub_push"]["repo_id"] == "nathano11/mock-cli-E8-v3"
    assert (out_dir / MANIFEST_FILENAME).is_file()

    # `--resume` on Rank 0 MUST skip 100% of downloads (`downloaded_bytes == 0`)!
    rc_res = main(
        [
            "--source-repo",
            str(mock_repo),
            "--staging-dir",
            str(tmp_path / "cli_stage_resume_0"),
            "--output-dir",
            str(out_dir),
            "--group-layers",
            "2",
            "--rank",
            "0",
            "--world-size",
            "2",
            "--device",
            "cpu",
            "--stream-download-and-evict",
            "--resume",
            "--json",
        ]
    )
    assert rc_res == 0
    res_out = json.loads(capsys.readouterr().out)["rank_manifest"]
    assert res_out["summary"]["groups_compressed_this_run"] == []
    assert res_out["summary"]["groups_resumed"] == [0, 1, 2]
    assert res_out["summary"]["global_chunks_resumed"] == [0]
    assert res_out["eviction_summary"]["downloaded_bytes"] == 0

    # Fail-closed raw-shard preservation when compressed shard is tampered before verification
    tamper_stage = tmp_path / "tamper_preserve_stage"
    tamper_out = tmp_path / "tamper_preserve_out"

    def _corrupt_group0(shard_p: Path, tag: str) -> None:
        if tag == "group_0000":
            b = bytearray(shard_p.read_bytes())
            b[-1] ^= 0x5A
            shard_p.write_bytes(bytes(b))

    with pytest.raises(CheckpointIntegrityError, match="SHA-256 mismatch"):
        run_rank_stream_download_and_evict(
            source_repo=mock_repo,
            staging_dir=tamper_stage,
            output_dir=tamper_out,
            rank=0,
            world_size=2,
            config=StreamUltraSqueezeV3Config(group_layers=2, device="cpu", seed=2026),
            evict_after_verify=True,
            post_write_hook=_corrupt_group0,
        )
    preserved = tamper_stage / "model-00001-of-00007.safetensors"
    assert preserved.is_file(), "Raw source shard was deleted despite verification failure!"
    assert file_sha256(preserved) == repo_info["shard_sha256s"]["model-00001-of-00007.safetensors"]


def test_builtin_cloud_self_test_passes_end_to_end(tmp_path: Path) -> None:
    """Built-in 2-rank `--self-test` proves disjoint compression, >=50% disk cut, 100% verify, and tamper safety."""
    receipt = run_cloud_self_test(tmp_root=tmp_path / "selftest_root", device="cpu", seed=2026)
    assert receipt["self_test_passed"] is True
    assert receipt["disjoint_ranks"]["disjoint_verified"] is True
    assert receipt["disk_eviction"]["all_evictions_verified_first"] is True
    assert receipt["disk_eviction"]["upstream_repo_intact"] is True
    assert receipt["disk_eviction"]["concurrent_peak_disk_reduction_pct"] >= 50.0
    assert receipt["disk_eviction"]["sequential_peak_disk_reduction_pct"] >= 50.0
    assert receipt["verification"]["verified"] is True
    assert receipt["verification"]["checked_shards"] == 7
    assert receipt["verification"]["checked_v3_cubes"] == 6
    assert receipt["fail_closed_tamper_control"]["raised_integrity_error"] is True
    assert receipt["fail_closed_tamper_control"]["raw_shard_preserved_intact"] is True
