"""Wave 9A tests: Unified HELIX Hyper-Lattice Super-Engine (`HelixSuperEngine`) & Compound Benchmark."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from qwen_learning.helix_super_engine import (
    FRONTIER_MODEL_PROFILES,
    SUPER_ENGINE_HARDWARE,
    VERSION,
    HelixSuperEngine,
    HelixSuperEngineConfig,
    format_super_benchmark_report,
    project_blackwell_super_engine_roofline,
    run_compound_super_benchmark,
)


def test_1_zero_top_level_torch_import_and_lifecycle_cleanup() -> None:
    """Importing `helix_super_engine` must NOT import `torch`; context manager cleans NVMe temp dir cleanly."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    cmd = [
        sys.executable,
        "-B",
        "-c",
        (
            "import sys, qwen_learning.helix_super_engine as hse; "
            "assert 'torch' not in sys.modules, 'torch leaked on import!'; "
            "print(hse.VERSION)"
        ),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    assert VERSION in proc.stdout

    # Context-manager lifecycle & post-close guard
    cfg = HelixSuperEngineConfig(seed=901)
    with HelixSuperEngine(cfg, device="cpu") as eng:
        temp_root = eng._nvme_root
        assert temp_root.exists()
        assert eng._nvme_path.exists()
        assert eng.build_telemetry["version"] == VERSION
        assert eng.build_telemetry["mxfp4_qkv_bits_per_weight"] == 4.25
    assert not temp_root.exists(), "Temporary NVMe directory must be cleaned up on close()"
    with pytest.raises(RuntimeError, match="closed"):
        eng.forward_pipeline()


def test_2_end_to_end_9_stage_super_engine_pipeline_invariants() -> None:
    """End-to-end 9-stage `HelixSuperEngine.forward_pipeline` verifies all Wave 5-8 invariants live on CPU."""
    cfg = HelixSuperEngineConfig(seed=2026)
    with HelixSuperEngine(cfg, device="cpu") as eng:
        report = eng.forward_pipeline(
            top_k_tokens=5,
            run_causal_leak_check=True,
            run_early_exit=True,
            run_prefetch=True,
            run_parallel_verify=True,
        )

    assert report.version == VERSION
    assert len(report.top_token_ids) == 2
    assert len(report.top_token_ids[0]) == 5
    assert report.final_hidden_shape == [2, cfg.d_model]
    assert report.total_elapsed_ms > 0.0
    st = report.stage_telemetry

    # 1. VocabPLE hot/cold embedding
    assert st["vocab_ple_embed"]["effective_bpw"] < 1.2
    assert st["vocab_ple_embed"]["compression_vs_bf16_x"] > 10.0

    # 2. Entropy Super-Token Patcher + zero causal leak
    assert st["supertoken_patcher"]["zero_causal_leak_passed"] is True
    assert st["supertoken_patcher"]["causal_leak_max_abs_diff"] < 1e-6
    assert st["supertoken_patcher"]["token_pass_reduction_x"] >= 1.5

    # 3. Native Blackwell MXFP4 (E2M1 + UE8M0 = 4.25 b/w) W4A4 prefill QKV
    assert st["mxfp4_prefill"]["mode"] == "W4A4_MXFP4"
    assert st["mxfp4_prefill"]["mxfp4_bits_per_weight"] == 4.25
    assert st["mxfp4_prefill"]["w4a4_max_abs_diff"] < 1e-4

    # 4. 100M-Token Fractal Lambda_24-KV Pyramid (<= 2.6 GiB gate) + Ultrametric p-adic exact tree
    assert st["fractal_kv_100m"]["budget_100m_ram_gib"] <= 2.6
    assert st["fractal_kv_100m"]["budget_passes_2p6_gib_gate"] is True
    assert st["fractal_kv_100m"]["compression_vs_fp16_x"] > 500.0
    assert st["fractal_kv_100m"]["live_resident_bytes"] > 0

    assert st["ultrametric_tree_attention"]["exact_topk_recall"] == 1.0
    assert st["ultrametric_tree_attention"]["leaves_skipped_pct"] >= 80.0

    # 5. Hyperbolic Poincare MoE (multi-tier dynamic k) + Zero-HBM Fused tANS+E8 GEMV
    moe = st["hyperbolic_moe_and_fused_tans"]
    active_tiers = [k for k, cnt in moe["router_tier_counts"].items() if cnt > 0]
    assert len(active_tiers) >= 2, f"Expected multi-tier dynamic routing, got {moe['router_tier_counts']}"
    assert moe["router_expert_skip_x"] >= 1.5
    assert moe["tans_effective_bpw"] < 0.40
    assert moe["decoded_code_hbm_bytes_written"] == 0
    assert moe["tans_hbm_reduction_vs_e8_1bit_x"] >= 2.5
    assert moe["tans_hbm_reduction_vs_bf16_x"] >= 40.0
    assert moe["fused_gemv_max_abs_diff"] < 1e-4

    # 6. ParallelE8MoEVerifierLayer single-read multi-token verify
    ver = st["parallel_moe_verifier"]
    assert ver["verify_batch_tokens"] == cfg.verify_batch_tokens
    assert ver["hbm_weight_read_reduction_x"] > 1.5
    assert ver["verify_max_abs_diff"] < 1e-4

    # 7. Conformal Speculative Layer Early-Exit (100% lossless) + Double-Buffered tANS Prefetch (bit-exact)
    ee = st["speculative_early_exit"]
    assert ee["lossless_token_match"] is True
    assert ee["effective_layer_compute_speedup_x"] > 1.2

    pf = st["double_buffered_prefetch"]
    assert pf["bit_exact_match"] is True
    assert 1 <= pf["peak_resident_slots"] <= 2
    assert pf["overlap_ratio"] > 0.3

    # 8. XNORShortlistLMHead (~96% vocab skip + 100% exact top-1)
    lm = st["xnor_shortlist_lm_head"]
    assert lm["rows_skipped_pct"] >= 90.0
    assert lm["exact_top1_match_rate"] == 1.0


def test_3_compound_benchmark_blackwell_roofline_and_cli() -> None:
    """Compound benchmark, Blackwell sm_120a/sm_121a rooflines, and CLI `--bench --json` run cleanly."""
    report = run_compound_super_benchmark(seed=2026)
    serialized = json.dumps(report)
    assert len(serialized) > 1000

    cs = report["compound_summary"]
    assert cs["compound_effective_bpw"] < 1.0
    assert cs["compound_compression_vs_bf16_x"] >= 16.0
    assert cs["kv_100m_ram_gib"] <= 2.6
    assert cs["lm_head_vocab_skip_pct"] >= 90.0
    assert cs["zero_decoded_tans_hbm_bytes"] == 0
    assert cs["ultrametric_exact_recall"] == 1.0
    assert cs["early_exit_lossless_match"] is True
    assert cs["prefetch_bit_exact_match"] is True
    assert cs["conservative_amdahl_decode_multiplier_x"] <= cs["analytical_upper_bound_multiplier_x"]

    # Blackwell roofline physics & model placement invariants
    roof = report["hardware_roofline_projections"]
    assert set(roof["models"].keys()) == set(FRONTIER_MODEL_PROFILES.keys())
    for m_key, m_data in roof["models"].items():
        assert m_data["helix_weights_gib"] < m_data["bf16_weights_gib"] / 12.0, m_key
        for hw_key in SUPER_ENGINE_HARDWARE:
            hw = m_data["hardware_targets"][hw_key]
            assert hw["helix_single_stream_decode_tok_s"] <= hw["helix_single_stream_roofline_tok_s"]
            assert hw["helix_spec_verified_decode_tok_s"] <= hw["helix_spec_verified_roofline_tok_s"]
            assert hw["helix_spec_verified_decode_tok_s"] > hw["baseline_bf16_decode_tok_s_ceiling"]
            assert hw["helix_mxfp4_supertoken_prefill_tok_s"] > 0.0

    # Qwen3.5-35B & Qwen4-120B fit 100% resident on RTX 5090 32 GiB; Kimi-K2-1T fits 100% on Spark GB10 128 GiB
    assert roof["models"]["qwen35_35b_a3b"]["hardware_targets"]["sm_120a_rtx5090"]["fits_resident_with_100m_kv"] is True
    assert roof["models"]["qwen4_120b_a10b"]["hardware_targets"]["sm_120a_rtx5090"]["fits_resident_with_100m_kv"] is True
    assert roof["models"]["kimi_k2_1t_a32b"]["hardware_targets"]["sm_121a_spark_gb10"]["fits_resident_with_100m_kv"] is True
    assert (
        roof["models"]["kimi_k2_1t_a32b"]["hardware_targets"]["sm_120a_rtx5090"]["placement_mode"]
        == "double_buffered_pcie5_tans_streaming"
    )

    # Human-readable formatter & standalone roofline function
    table = format_super_benchmark_report(report)
    assert "HELIX Hyper-Lattice Super-Engine Benchmark" in table
    assert "RTX5090=" in table and "Spark=" in table
    direct_roof = project_blackwell_super_engine_roofline(tans_moe_bpw=0.35)
    assert "qwen4_120b_a10b" in direct_roof["models"]

    # End-to-end CLI check: `python -m qwen_learning.helix_super_engine --bench --json`
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "2"
    cli = subprocess.run(
        [sys.executable, "-B", "-m", "qwen_learning.helix_super_engine", "--bench", "--json", "--seed", "2026"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_data = json.loads(cli.stdout)
    assert cli_data["version"] == VERSION
    assert cli_data["compound_summary"]["zero_decoded_tans_hbm_bytes"] == 0


def test_4_hygiene_zero_helix_env_tokens_and_strict_lf() -> None:
    """Verify valid AST, zero unregistered `HELIX_*` env tokens, and strict LF on Wave 9A files."""
    repo = Path(__file__).resolve().parents[1]
    mod_path = repo / "qwen_learning" / "helix_super_engine.py"
    test_path = Path(__file__).resolve()

    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Confirm zero top-level torch imports in AST
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "torch", "Top-level `import torch` forbidden in helix_super_engine.py"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "torch", "Top-level `from torch` forbidden"

    assert re.findall(r"HELIX_[A-Z0-9_]+", src) == []

    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} contains CR bytes (must be strict LF)"
        assert raw.endswith(b"\n"), f"{p.name} must end with trailing LF"
