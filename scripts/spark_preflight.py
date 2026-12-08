#!/usr/bin/env python3
"""DGX Spark 128 GB + RTX 5090 Split-Brain Launch Preflight & Readiness Verifier.

Audits EVERY staged artifact, Round 29 bridge, Blackwell hardware capability, Docker config,
and Spark LAN reachability (strictly respecting HTTP 401 auth!), then emits the exact copy-paste
commands to run Track 1 Baseline -> Qwen4-35B-A3B-HELIX-Ultimate Training -> Track 1/2 Scoreboard.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning import frontier_engines
from qwen_learning.accel import detect_accel_hardware
from qwen_learning.qwen_benchmarks import inventory_local_benchmarks
from qwen_learning.sieve_surgeon_bridge import surgeon_status
from qwen_learning.spark_omni_brain import SPARK_OMNI_PROFILES, compute_spark_1m_budget
from qwen_learning.unified_omni_model import estimate_spark_unified_omni_footprint


def _probe_rustc() -> dict[str, Any]:
    path = shutil.which("rustc")
    ver = None
    if path:
        try:
            ver = subprocess.check_output([path, "--version"], text=True, timeout=5).strip()
        except Exception:
            ver = None
    dockerfile = Path("docker/Dockerfile.helix-ultimate")
    docker_has_rustc = bool(dockerfile.is_file() and "rustc" in dockerfile.read_text(encoding="utf-8"))
    return {
        "local_rustc_in_path": bool(path),
        "local_rustc_version": ver,
        "docker_aarch64_rustc_bundled": docker_has_rustc,
    }


def _probe_spark_http(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url.rstrip("/") + "/models", method="GET")
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            return {"reachable": True, "http_status": resp.status, "authenticated": True}
    except urllib.error.HTTPError as e:
        return {"reachable": True, "http_status": int(e.code), "authenticated": False, "note": "Set OPENAI_API_KEY to authenticate"}
    except Exception as exc:
        return {"reachable": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def main() -> int:
    state_dir = Path("state")
    spark_url = os.environ.get("SPARK_API_URL", "http://192.168.68.63:8094/v1")

    artifacts = {
        "spark_5k_corpus_manifest": (state_dir / "ultimate-corpus" / "manifest.json").is_file(),
        "cortical_omni_v1_bf16": (state_dir / "omni-brain" / "cortical_omni_shell_bf16.safetensors").is_file(),
        "cortical_omni_v2_qwen4_2048d_bf16": (state_dir / "omni-brain" / "cortical_omni_shell_v2_qwen4_bf16.safetensors").is_file(),
        "cortical_omni_v2_qwen4_nvfp4": (state_dir / "omni-brain" / "cortical_omni_shell_v2_qwen4_nvfp4.safetensors").is_file(),
        "cortical_omni_v2_qwen4_lorc_int2": (state_dir / "omni-brain" / "cortical_omni_shell_v2_qwen4_lorc_int2.safetensors").is_file(),
        "cortical_omni_v3_qwen4_2048d_bf16": (state_dir / "omni-brain" / "cortical_omni_shell_v3_qwen4_bf16.safetensors").is_file(),
        "cortical_omni_v3_qwen4_nvfp4": (state_dir / "omni-brain" / "cortical_omni_shell_v3_qwen4_nvfp4.safetensors").is_file(),
        "cortical_omni_v3_qwen4_lorc_int2": (state_dir / "omni-brain" / "cortical_omni_shell_v3_qwen4_lorc_int2.safetensors").is_file(),
        "prompt_router_40x256_5domain": (state_dir / "qwen4-router-surgeon" / "domain_steering_biases.npz").is_file(),
        "round29_integration_receipt": (state_dir / "omni-brain" / "round29_integration_receipt.json").is_file(),
        "round30_integration_receipt": (state_dir / "omni-brain" / "round30_integration_receipt.json").is_file(),
        "spark_omni_manifest": (state_dir / "spark-omni" / "spark_omni_manifest.json").is_file(),
        "sleep_ledger": (state_dir / "spark-omni" / "sleep_cycles" / "ledger.json").is_file(),
    }

    corpus_tasks = 0
    if artifacts["spark_5k_corpus_manifest"]:
        cm = json.loads((state_dir / "ultimate-corpus" / "manifest.json").read_text(encoding="utf-8"))
        corpus_tasks = sum(sum(v.values()) for v in cm.get("domains", {}).values())

    bench_inv = inventory_local_benchmarks(".")
    budgets = {k: compute_spark_1m_budget(k) for k in SPARK_OMNI_PROFILES}
    docker_files_ok = all(
        Path(p).is_file()
        for p in (
            "docker/Dockerfile.helix-ultimate",
            "docker/docker-compose.helix-ultimate.yml",
            "docker/entrypoint.sh",
            "scripts/spark_qwen4_ultimate.sh",
        )
    )

    f_st = frontier_engines.frontier_status()
    f_eng = f_st.get("engines") or {}
    r_syms = f_eng.get("rust_kernel_symbols") or []

    report = {
        "schema": "helix.spark_preflight.v1",
        "ready_to_launch_on_spark": bool(
            all(artifacts.values()) and docker_files_ok and all(b["fits_spark_128gb"] for b in budgets.values())
        ),
        "local_hardware": detect_accel_hardware(),
        "rustc_spark_aarch64_readiness": _probe_rustc(),
        "spark_lan_probe": _probe_spark_http(spark_url),
        "staged_artifacts": artifacts,
        "corpus_spark_5k_tasks": corpus_tasks,
        "downloaded_public_benchmarks": bench_inv["downloaded_count"],
        "round29_surgeon_capabilities_ready": sum(1 for v in surgeon_status().get("capabilities", {}).values() if v),
        "round30_frontier_readiness": {
            "available": bool(f_st.get("available")),
            "rust_kernel_symbols_count": len(r_syms),
            "ecm_rust_cios_1024bit": bool(f_eng.get("ecm_rust_cios_1024bit")),
            "fecpp_rust_cios_4096bit": bool(f_eng.get("fecpp_rust_cios_4096bit")),
            "gnfs_kleinjung_nonmonic_deg3_deg5": bool(f_eng.get("gnfs_kleinjung_nonmonic_deg3_deg5")),
            "mersenne_gpu_ibdwt_verified_bits": int(f_eng.get("mersenne_gpu_ibdwt_verified_bits") or 0),
            "mersenne_hard_cap": int(frontier_engines.MERSENNE_HARD_CAP),
            "fecpp_budget_max_s": int(frontier_engines.FECPP_BUDGET_MAX_S),
        },
        "spark_128gb_profiles": {
            k: {
                "total_gb": v["total_resident_gb"],
                "free_gb": v["free_headroom_gb"],
                "fits_128gb": v["fits_spark_128gb"],
            }
            for k, v in budgets.items()
        },
        "spark_single_model_unified_omni": estimate_spark_unified_omni_footprint(),
        "docker_files_ok": docker_files_ok,
        "spark_launch_commands": {
            "1_build_blackwell_image": "docker compose -f docker/docker-compose.helix-ultimate.yml build",
            "2_track1_baseline_zero_tool": (
                "OPENAI_API_KEY=<key> python3 scripts/qwen_benchmarks.py --action run --backend openai "
                "--base-url http://127.0.0.1:8094/v1 --model helix --suites humaneval gsm8k math500 mmlu_pro aime24 ifeval "
                "--limit 50 --max-tokens 1024 --out state/benchmarks/results/base"
            ),
            "3_train_5domain_muon_nullspace_grpo_merge": (
                "HF_TOKEN=<hf> OPENAI_API_KEY=<key> OPTIMIZER=muon bash scripts/spark_qwen4_ultimate.sh"
            ),
            "4_serve_4m_yarn_omni_stack": (
                "QWEN4_CTX=4194304 KV_TYPE_K=q4_0 KV_TYPE_V=q4_0 HELIX_OMNI_TOKEN=<tok> "
                "docker compose -f docker/docker-compose.helix-ultimate.yml up -d"
            ),
            "5_dual_track_scoreboard": (
                "python3 scripts/qwen_benchmarks.py --action dual-scoreboard "
                "--base-json state/benchmarks/results/base/latest_scores.json "
                "--ultimate-json state/benchmarks/results/ultimate/latest_scores.json"
            ),
        },
    }
    out_p = state_dir / "spark-omni" / "spark_preflight_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
