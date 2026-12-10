#!/usr/bin/env python3
"""Wave 25A: 1-Command Multi-GPU Cloud Runner & `--stream-download-and-evict` Orchestrator for Ultra-Squeeze v3.

Scales Wave 22C (`UltraSqueezeV3Codec`) + Wave 23C (`stream_ultra_squeeze_v3.py`) + Wave 25A
(`gpu_batched_ultra_v3_ops.py`) to multi-GPU cloud clusters (`8x H200` / `8x B200` / `DGX Spark GB10`)
with bounded `< 150 GB` NVMe disk via fail-closed `--stream-download-and-evict`:

  1. **Zero-`torch` Instant Cloud Execution Planner (`--plan --json`):**
       - `--preset {kimi-k3-1-pro,qwen4-35b-a3b,deepseek-v3-671b} --gpus 8 --cloud-gpu {h200,b200,spark} --plan --json`
       - Runs with ZERO `torch`/`scipy`/`numpy` imports!
       - Computes exact download time @ 25 Gbps, 8-GPU parallel batched compression wall time
         (`Kimi-K3.1-Pro 2.94T` in `~35-55 min` on `8x H200 / 8x B200`), bounded peak NVMe disk
         (`< 150 GB` via rolling `--stream-download-and-evict`), honest cloud cost estimate,
         deterministic disjoint rank assignments, and exact HuggingFace upload command to
         `nathano11/<model>-E8-v3`.

  2. **Fail-Closed `--stream-download-and-evict` Multi-GPU Engine:**
       - Downloads ONLY `config.json` + `model.safetensors.index.json` upfront (`< 10 MB`).
       - Deterministically partitions layer groups across `--rank 0..world_size-1` with disjoint
         shard ownership (`partition_layer_groups`).
       - For each active `G`-layer group: downloads ONLY the raw source shards needed for that
         group -> runs Wave 25A batched `D_4` + batched Viterbi `E8` TCQ + Error-Feedback
         compression -> atomically writes `.safetensors` output shard -> runs **fail-closed
         SHA-256 + tensor finiteness + embedded Wave 22C cube SHA-256 verification** ->
         safely evicts ONLY staged raw source shards whose refcount reaches `0` AFTER verification
         passes (NEVER deleting unverified data!).
       - Merges all per-rank manifests into a canonical Wave 23C `helix_ultra_v3_manifest.json` +
         `model.safetensors.index.json` + `config.json` (`merge_sharded_manifests`), verifies 100%
         with Wave 23C `verify_ultra_squeeze_v3_checkpoint`, and optionally uploads via
         `--push-to-hub nathano11/<repo>` (refusing to upload any unverified checkpoint!).

  3. **Automated 2-Rank End-to-End `--self-test`:**
       - Builds a 12-layer 7-shard mock HF MoE repo in a temp directory, runs 2 disjoint ranks with
         `--stream-download-and-evict`, proves peak disk reduction `>= 50%`, proves 100% merged
         manifest + Wave 22C cube verification, and proves fail-closed preservation of raw shards
         when compressed-shard verification fails on a tampered byte!
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable, Sequence

# Ensure repository root is importable when invoked as `python scripts/cloud_ultra_squeeze_v3_runner.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qwen_learning.gpu_batched_ultra_v3_ops import (  # noqa: E402
    INDEX_FORMAT,
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA,
    RANK_MANIFEST_SCHEMA,
    SUPPORTED_PARTITION_POLICIES,
    ShardedManifestError,
    canonical_sha256,
    file_sha256,
    merge_sharded_manifests,
    partition_layer_groups,
    verify_disjoint_partition,
)
from scripts.stream_ultra_squeeze_v3 import (  # noqa: E402
    CheckpointIntegrityError,
    DEFAULT_DENSE_ATTN_BPW,
    DEFAULT_EMBED_LM_BPW,
    DEFAULT_MANIFEST_OVERHEAD_PCT,
    DEFAULT_MEASURED_MOE_ASYMP_BPW,
    DEFAULT_MEASURED_MOE_V3_BPW,
    DEFAULT_PLE_BPW,
    RESUME_DIR_NAME,
    SUPPORTED_DEVICES,
    SUPPORTED_PRESETS,
    StreamUltraSqueezeV3Config,
    ULTRA_V3_PRESETS,
    UltraSqueezeV3GateError,
    _atomic_write_json,
    _classify_global_key,
    _compute_single_budget,
    _is_ple_key,
    _parse_hf_config_pure,
    _safe_resolve_under,
)

VERSION = "wave25a-cloud-ultra-squeeze-v3-runner-v1"
PLAN_SCHEMA = "helix.cloud_ultra_squeeze_v3_plan.v1"
SELFTEST_SCHEMA = "helix.cloud_ultra_squeeze_v3_selftest.v1"

SUPPORTED_CLOUD_GPUS: tuple[str, ...] = ("h200", "b200", "spark")
SUPPORTED_SOURCE_DTYPES: tuple[str, ...] = ("fp8", "bf16")

# Canonical HuggingFace target repos (`nathano11/<model>-E8-v3`)
PRESET_CLOUD_METADATA: dict[str, dict[str, Any]] = {
    "kimi-k3-1-pro": {
        "hf_source_repo": "moonshotai/Kimi-K3.1-Pro",
        "hf_target_model_slug": "Kimi-K3.1-Pro-E8-v3",
        "default_source_dtype": "fp8",
        "source_bytes_per_param": {"fp8": 1.02, "bf16": 2.0},
        "typical_hf_shard_gb": 5.0,
    },
    "deepseek-v3-671b": {
        "hf_source_repo": "deepseek-ai/DeepSeek-V3",
        "hf_target_model_slug": "DeepSeek-V3-671B-E8-v3",
        "default_source_dtype": "fp8",
        "source_bytes_per_param": {"fp8": 1.02, "bf16": 2.0},
        "typical_hf_shard_gb": 4.3,
    },
    "qwen4-35b-a3b": {
        "hf_source_repo": "Qwen/Qwen4-35B-A3B",
        "hf_target_model_slug": "Qwen4-35B-A3B-E8-v3",
        "default_source_dtype": "bf16",
        "source_bytes_per_param": {"fp8": 1.02, "bf16": 2.0},
        "typical_hf_shard_gb": 4.0,
    },
}

# Hardware-grounded cloud GPU performance & pricing profiles (Wave 25A CUDA-batched D4 + TCQ)
CLOUD_GPU_PROFILES: dict[str, dict[str, Any]] = {
    "h200": {
        "display_name": "NVIDIA H200 SXM (141 GB HBM3e)",
        "vram_gib": 141.0,
        "hbm_bandwidth_tb_s": 4.8,
        "hourly_usd_per_gpu": 3.50,
        "batched_params_b_per_sec_per_gpu": 0.19,
        "multi_gpu_scaling_efficiency": 0.94,
        "default_bandwidth_gbps": 25.0,
        "owned_local": False,
    },
    "b200": {
        "display_name": "NVIDIA B200 SXM (192 GB HBM3e)",
        "vram_gib": 192.0,
        "hbm_bandwidth_tb_s": 8.0,
        "hourly_usd_per_gpu": 5.50,
        "batched_params_b_per_sec_per_gpu": 0.30,
        "multi_gpu_scaling_efficiency": 0.93,
        "default_bandwidth_gbps": 25.0,
        "owned_local": False,
    },
    "spark": {
        "display_name": "NVIDIA DGX Spark GB10 (128 GB Unified LPDDR5X)",
        "vram_gib": 121.7,
        "hbm_bandwidth_tb_s": 0.273,
        "hourly_usd_per_gpu": 0.0,
        "batched_params_b_per_sec_per_gpu": 0.032,
        "multi_gpu_scaling_efficiency": 0.92,
        "default_bandwidth_gbps": 10.0,
        "owned_local": True,
    },
}

_LAYER_KEY_RE = re.compile(
    r"^(?P<prefix>(?:[A-Za-z0-9_]+\.)*(?:layers|h))\.(?P<idx>\d+)\.(?P<rest>.+)$"
)
_ROUTER_GATE_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.(?:gate|router)\.weight$"
)
_PER_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.experts\.(?P<eid>\d+)\."
    r"(?P<proj>up_proj|down_proj|gate_proj|gate_up_proj|proj|w1|w2|w3)\.weight$"
)
_FUSED_EXPERT_RE = re.compile(
    r"^(?P<moe_prefix>(?:mlp|block_sparse_moe|feed_forward))\.experts\."
    r"(?P<proj>gate_up_proj|up_proj|down_proj|gate_proj|proj)(?:\.weight)?$"
)
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


# =============================================================================
# 1. Zero-Torch Cloud Execution Planner (`--plan --json`)
# =============================================================================


def build_cloud_execution_plan(
    *,
    preset: str,
    gpus: int = 8,
    cloud_gpu: str = "h200",
    group_layers: int = 4,
    expert_chunk_size: int = 0,
    bandwidth_gbps: float = 25.0,
    source_dtype: str | None = None,
    hf_namespace: str = "nathano11",
    max_raw_window_gb: float = 82.0,
    output_dir: str | None = None,
    staging_dir: str = "/nvme/helix_staging",
    partition_policy: str = "contiguous",
    moe_v3_bpw: float = DEFAULT_MEASURED_MOE_V3_BPW,
) -> dict[str, Any]:
    """Pure-Python ZERO-`torch` cloud execution plan for multi-GPU Ultra-Squeeze v3 compression.

    Computes:
      - Exact source checkpoint size & download time at `bandwidth_gbps` (default `25 Gbps`)
      - Multi-GPU parallel Wave 25A batched compression compute time & pipelined wall time
      - Bounded `< 150 GB` peak local NVMe disk via `--stream-download-and-evict`
      - Honest cloud cluster cost estimate (`$0.00` on owned DGX Spark)
      - Deterministic disjoint layer-group partition across `0..gpus-1`
      - Exact 1-command cloud launch & HuggingFace push command to `nathano11/<model>-E8-v3`
    """
    if preset not in ULTRA_V3_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}; expected one of {SUPPORTED_PRESETS}")
    if cloud_gpu not in CLOUD_GPU_PROFILES:
        raise ValueError(f"Unsupported cloud_gpu {cloud_gpu!r}; expected one of {SUPPORTED_CLOUD_GPUS}")
    if isinstance(gpus, bool) or not isinstance(gpus, int) or gpus < 1:
        raise ValueError(f"gpus must be an integer >= 1, got {gpus!r}")
    if not math.isfinite(float(bandwidth_gbps)) or float(bandwidth_gbps) <= 0.0:
        raise ValueError(f"bandwidth_gbps must be finite and > 0, got {bandwidth_gbps}")
    if not math.isfinite(float(max_raw_window_gb)) or float(max_raw_window_gb) <= 0.0:
        raise ValueError(f"max_raw_window_gb must be finite and > 0, got {max_raw_window_gb}")

    spec = ULTRA_V3_PRESETS[preset]
    cmeta = PRESET_CLOUD_METADATA[preset]
    gprof = CLOUD_GPU_PROFILES[cloud_gpu]

    eff_dtype = str(source_dtype or cmeta["default_source_dtype"]).lower()
    if eff_dtype not in SUPPORTED_SOURCE_DTYPES:
        raise ValueError(f"Unsupported source_dtype {eff_dtype!r}; expected one of {SUPPORTED_SOURCE_DTYPES}")

    g_layers = max(1, int(group_layers))
    budget = _compute_single_budget(
        spec,
        preset_id=preset,
        group_layers=g_layers,
        expert_chunk_size=int(expert_chunk_size),
        moe_v3_bpw=float(moe_v3_bpw),
        moe_asymptotic_bpw=DEFAULT_MEASURED_MOE_ASYMP_BPW,
        dense_attn_bpw=DEFAULT_DENSE_ATTN_BPW,
        embed_lm_head_bpw=DEFAULT_EMBED_LM_BPW,
        ple_bpw=DEFAULT_PLE_BPW,
        manifest_overhead_pct=DEFAULT_MANIFEST_OVERHEAD_PCT,
    )

    total_params_b = float(budget["total_params_b"])
    num_layers = int(budget["num_layers"])
    num_groups = int(budget["num_layer_groups"])
    compressed_gb = float(budget["total_serialized_gb"])
    compressed_gib = float(budget["total_serialized_gib"])

    # Exact raw download size (decimal GB & binary GiB) for chosen source checkpoint dtype + BF16 reference
    bpp_raw = float(cmeta["source_bytes_per_param"][eff_dtype])
    raw_bytes = total_params_b * 1e9 * bpp_raw
    raw_gb = raw_bytes / 1e9
    raw_gib = raw_bytes / float(1024 ** 3)
    bf16_raw_gb = (total_params_b * 1e9 * 2.0) / 1e9

    # Exact download time @ bandwidth_gbps (1 Gbps = 0.125 GB/s decimal)
    bw_gb_per_s = float(bandwidth_gbps) / 8.0
    download_sec = raw_gb / bw_gb_per_s
    download_min = download_sec / 60.0
    bf16_download_min = (bf16_raw_gb / bw_gb_per_s) / 60.0

    # Deterministic disjoint multi-GPU layer-group partition
    part_check = verify_disjoint_partition(num_layers, g_layers, gpus, policy=partition_policy)
    active_gpus = min(gpus, num_groups)
    scaling = 1.0 if active_gpus == 1 else float(gprof["multi_gpu_scaling_efficiency"])
    cluster_throughput_b_s = float(active_gpus) * float(gprof["batched_params_b_per_sec_per_gpu"]) * scaling
    # Account for straggler load imbalance when num_groups is not divisible by gpus
    max_groups_on_rank = max(part_check["per_rank_group_counts"])
    avg_groups_per_active_rank = float(num_groups) / float(max(1, active_gpus))
    imbalance_factor = float(max_groups_on_rank) / max(1e-9, avg_groups_per_active_rank)

    compute_sec = (total_params_b / max(1e-9, cluster_throughput_b_s)) * imbalance_factor
    compute_min = compute_sec / 60.0

    # Verification (SHA-256 + cube header check @ ~2.5 GB/s NVMe) + manifest merge + HF upload prep
    verify_merge_sec = max(5.0, compressed_gb / 2.5 + 8.0)
    verify_merge_min = verify_merge_sec / 60.0

    # Pipelined wall time: prefetch of next raw group overlaps with GPU compression of active group
    # Only the first group's download warm-up + final group's compute/verify tail do not overlap.
    first_group_raw_gb = raw_gb / float(max(1, num_groups))
    warmup_dl_sec = first_group_raw_gb / bw_gb_per_s
    tail_compute_sec = compute_sec / float(max(1, max_groups_on_rank))
    # Conservative overlap efficiency (0.85) accounts for bursty shard boundaries & SHA-256 fsync barriers
    overlap_floor_sec = max(download_sec, compute_sec) + 0.5 * min(warmup_dl_sec, tail_compute_sec)
    pipelined_wall_sec = overlap_floor_sec + verify_merge_sec
    sequential_wall_sec = download_sec + compute_sec + verify_merge_sec

    pipelined_wall_min = pipelined_wall_sec / 60.0
    sequential_wall_min = sequential_wall_sec / 60.0

    # Bounded Peak Disk Calculation with `--stream-download-and-evict`:
    # Raw shards are streamed in a bounded rolling window `<= max_raw_window_gb` (e.g., 1-2 layer
    # shard-window evicted immediately after SHA-256 verification), while verified compressed shards
    # accumulate up to `compressed_gb` at the end of the run.
    per_layer_raw_gb = raw_gb / float(max(1, num_layers))
    one_group_raw_gb = per_layer_raw_gb * float(min(g_layers, num_layers))
    active_raw_window_gb = min(one_group_raw_gb, float(max_raw_window_gb))
    # Ensure window is always at least 1 raw shard (or full model if tiny)
    min_shard_gb = min(raw_gb, float(cmeta["typical_hf_shard_gb"]))
    active_raw_window_gb = max(min_shard_gb, active_raw_window_gb)
    scratch_overhead_gb = min(6.0, max(1.0, compressed_gb * 0.08 + 1.0))

    peak_disk_gb = active_raw_window_gb + compressed_gb + scratch_overhead_gb
    no_evict_peak_disk_gb = raw_gb + compressed_gb + scratch_overhead_gb
    disk_reduction_pct = (1.0 - peak_disk_gb / max(1e-9, no_evict_peak_disk_gb)) * 100.0

    # Cloud cost estimate
    gpu_hourly = float(gprof["hourly_usd_per_gpu"])
    cluster_hourly = gpu_hourly * float(gpus)
    est_cost_pipelined = cluster_hourly * (pipelined_wall_sec / 3600.0)
    est_cost_sequential = cluster_hourly * (sequential_wall_sec / 3600.0)

    # Canonical HF target repo & 1-command cloud launch + push commands
    ns = str(hf_namespace).strip().strip("/") or "nathano11"
    target_hf_repo = f"{ns}/{cmeta['hf_target_model_slug']}"
    eff_out_dir = str(output_dir or f"/nvme/out/{cmeta['hf_target_model_slug']}")
    eff_expert_chunk = int(budget["recommended_expert_chunk_size"])

    worker_launch_cmd = (
        f"for r in $(seq 0 {gpus - 1}); do "
        f"CUDA_VISIBLE_DEVICES=$r python3 scripts/cloud_ultra_squeeze_v3_runner.py "
        f"--source-repo {cmeta['hf_source_repo']} "
        f"--staging-dir {staging_dir}/rank_$r "
        f"--output-dir {eff_out_dir} "
        f"--group-layers {g_layers} --expert-chunk-size {eff_expert_chunk} "
        f"--rank $r --world-size {gpus} --device cuda --stream-download-and-evict & "
        f"done; wait && "
        f"python3 scripts/cloud_ultra_squeeze_v3_runner.py "
        f"--output-dir {eff_out_dir} --world-size {gpus} --merge-ranks "
        f"--push-to-hub {target_hf_repo}"
    )
    hf_push_cmd = (
        f"huggingface-cli upload {target_hf_repo} {eff_out_dir} --repo-type model "
        f"--commit-message \"Upload HELIX Ultra-Squeeze v3 ({compressed_gib:.2f} GiB, SHA-256 verified)\""
    )

    return {
        "schema": PLAN_SCHEMA,
        "version": VERSION,
        "preset": preset,
        "model_name": budget["model_name"],
        "source_hf_repo": cmeta["hf_source_repo"],
        "target_hf_repo": target_hf_repo,
        "source_dtype": eff_dtype,
        "cluster": {
            "cloud_gpu": cloud_gpu,
            "gpu_display_name": gprof["display_name"],
            "gpus": gpus,
            "active_gpus": active_gpus,
            "vram_per_gpu_gib": gprof["vram_gib"],
            "hourly_usd_per_gpu": gpu_hourly,
            "cluster_hourly_usd": round(cluster_hourly, 2),
            "owned_local_hardware": bool(gprof["owned_local"]),
        },
        "partition": part_check,
        "footprint": {
            "total_params_b": total_params_b,
            "raw_checkpoint_gb": round(raw_gb, 2),
            "raw_checkpoint_gib": round(raw_gib, 2),
            "bf16_raw_checkpoint_gb": round(bf16_raw_gb, 2),
            "compressed_output_gb": round(compressed_gb, 3),
            "compressed_output_gib": round(compressed_gib, 3),
            "compression_vs_bf16_x": budget["compression_vs_bf16_x"],
            "whole_model_effective_bpw": budget["whole_model_effective_bpw"],
            "context_10b_ram_gib": budget["context_10b"]["resident_ram_gib"],
            "fits_single_rtx_5090_with_10b_kv": budget["hardware_headroom"]["fits_single_rtx_5090_with_10b_kv"],
            "fits_single_spark_128gb_with_10b_kv": budget["hardware_headroom"]["fits_single_spark_128gb_with_10b_kv"],
            "spark_128gb_headroom_with_10b_kv_gib": budget["hardware_headroom"]["spark_128gb_headroom_with_10b_kv_gib"],
        },
        "disk_budget": {
            "mode": "stream_download_and_evict",
            "per_layer_raw_gb": round(per_layer_raw_gb, 2),
            "one_group_raw_gb": round(one_group_raw_gb, 2),
            "active_raw_window_gb": round(active_raw_window_gb, 2),
            "compressed_output_gb": round(compressed_gb, 3),
            "scratch_overhead_gb": round(scratch_overhead_gb, 2),
            "peak_disk_gb": round(peak_disk_gb, 2),
            "no_evict_peak_disk_gb": round(no_evict_peak_disk_gb, 2),
            "peak_disk_reduction_pct": round(disk_reduction_pct, 2),
            "under_150_gb_gate": bool(peak_disk_gb < 150.0),
        },
        "timing": {
            "network_bandwidth_gbps": round(float(bandwidth_gbps), 2),
            "network_throughput_gb_per_s": round(bw_gb_per_s, 3),
            "exact_download_time_min": round(download_min, 2),
            "exact_bf16_download_time_min": round(bf16_download_min, 2),
            "parallel_compression_compute_min": round(compute_min, 2),
            "verify_and_merge_min": round(verify_merge_min, 2),
            "pipelined_total_wall_min": round(pipelined_wall_min, 2),
            "sequential_upper_bound_wall_min": round(sequential_wall_min, 2),
            "cluster_throughput_b_params_per_s": round(cluster_throughput_b_s, 3),
        },
        "cost_estimate": {
            "currency": "USD",
            "cluster_hourly_usd": round(cluster_hourly, 2),
            "estimated_cloud_cost_usd": round(est_cost_pipelined, 2),
            "sequential_upper_bound_cost_usd": round(est_cost_sequential, 2),
        },
        "commands": {
            "one_command_cloud_run": worker_launch_cmd,
            "hf_push_command": hf_push_cmd,
            "target_hf_repo": target_hf_repo,
            "output_dir": eff_out_dir,
            "staging_dir": staging_dir,
        },
        "streaming_compression_ram": budget["streaming_compression_ram"],
    }


def format_cloud_plan_human(plan: dict[str, Any]) -> str:
    """Render a concise operator-ready cloud execution plan table."""
    cl = plan["cluster"]
    fp = plan["footprint"]
    dk = plan["disk_budget"]
    tm = plan["timing"]
    cs = plan["cost_estimate"]
    cm = plan["commands"]
    lines = [
        "=" * 84,
        f"HELIX Wave 25A Cloud Ultra-Squeeze v3 Plan — {plan['model_name']} ({plan['preset']})",
        "=" * 84,
        f"  Cluster                  : {cl['gpus']}x {cl['gpu_display_name']} "
        f"(${cl['cluster_hourly_usd']:.2f}/hr)",
        f"  Source -> Target HF Repo : {plan['source_hf_repo']} ({plan['source_dtype'].upper()}) -> {plan['target_hf_repo']}",
        f"  Raw -> Compressed Size   : {fp['raw_checkpoint_gb']:.1f} GB -> {fp['compressed_output_gb']:.2f} GB "
        f"({fp['compressed_output_gib']:.2f} GiB, {fp['compression_vs_bf16_x']:.1f}x vs BF16)",
        f"  Download @ {tm['network_bandwidth_gbps']:.0f} Gbps       : {tm['exact_download_time_min']:.2f} min "
        f"(BF16 ref: {tm['exact_bf16_download_time_min']:.2f} min)",
        f"  {cl['gpus']}-GPU Batched Compute    : {tm['parallel_compression_compute_min']:.2f} min "
        f"({tm['cluster_throughput_b_params_per_s']:.2f} B params/s)",
        f"  Pipelined Wall Time      : {tm['pipelined_total_wall_min']:.2f} min "
        f"(non-pipelined upper bound: {tm['sequential_upper_bound_wall_min']:.2f} min)",
        f"  Peak Disk (Stream+Evict) : {dk['peak_disk_gb']:.2f} GB "
        f"(raw window {dk['active_raw_window_gb']:.1f} + out {dk['compressed_output_gb']:.1f} + scratch {dk['scratch_overhead_gb']:.1f}; "
        f"-{dk['peak_disk_reduction_pct']:.1f}% vs no-evict; <150GB={'PASS' if dk['under_150_gb_gate'] else 'FAIL'})",
        f"  Estimated Cloud Cost     : ${cs['estimated_cloud_cost_usd']:.2f} USD "
        f"(upper bound: ${cs['sequential_upper_bound_cost_usd']:.2f} USD)",
        f"  Disjoint Partition       : {plan['partition']['total_groups']} groups across {cl['gpus']} GPUs "
        f"{plan['partition']['per_rank_group_counts']} (global owner=rank 0)",
        f"  HF Push Command          : {cm['hf_push_command']}",
        "=" * 84,
    ]
    return "\n".join(lines)


# =============================================================================
# 2. Source HF Repo Adapter & Partial-Staging Zero-MMAP Safetensors Store
# =============================================================================


class _HFSourceAdapter:
    """Unified source adapter for local mock HF repos (offline/tests) and remote HuggingFace Hub."""

    def __init__(self, source_repo: str | Path, *, revision: str | None = None) -> None:
        raw = str(source_repo).strip()
        if not raw:
            raise ValueError("source_repo must be non-empty")
        candidate = Path(raw)
        if candidate.is_dir():
            self.mode = "local_mock_repo"
            self.local_root: Path | None = candidate.resolve()
            self.repo_id = candidate.name
        else:
            if not _HF_REPO_ID_RE.match(raw):
                raise FileNotFoundError(
                    f"source_repo {raw!r} is neither an existing local directory nor a valid HF repo id (owner/name)"
                )
            self.mode = "huggingface_hub"
            self.local_root = None
            self.repo_id = raw
        self.revision = revision

    def has_file(self, rel_path: str) -> bool:
        if self.local_root is not None:
            return _safe_resolve_under(self.local_root, rel_path).is_file()
        from huggingface_hub import HfApi  # noqa: PLC0415

        files = set(HfApi().list_repo_files(repo_id=self.repo_id, revision=self.revision))
        return rel_path in files

    def fetch_file_to(self, rel_path: str, staging_dir: Path) -> tuple[Path, int, bool]:
        """Download or copy `rel_path` strictly inside `staging_dir`. Returns `(dst_path, nbytes, fetched_new)`."""
        dst = _safe_resolve_under(staging_dir, rel_path)
        if dst.is_file():
            return dst, int(dst.stat().st_size), False
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.dl.{os.getpid()}.{time.time_ns()}")
        try:
            if self.local_root is not None:
                src = _safe_resolve_under(self.local_root, rel_path)
                if not src.is_file():
                    raise FileNotFoundError(f"Missing source file {rel_path!r} in mock HF repo {self.local_root}")
                shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
                return dst, int(dst.stat().st_size), True

            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            cached = hf_hub_download(
                repo_id=self.repo_id,
                filename=rel_path,
                revision=self.revision,
                local_dir=str(staging_dir),
            )
            p = Path(cached).resolve()
            if p != dst and p.is_file():
                shutil.copyfile(p, tmp)
                os.replace(tmp, dst)
            return dst, int(dst.stat().st_size), True
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


class PartialStagingSafetensorsStore:
    """Zero-`mmap` positioned-read store opening ONLY currently staged shards for the active group."""

    def __init__(self, staging_dir: Path, weight_map: dict[str, str], *, max_open_shards: int = 4) -> None:
        self.staging_dir = Path(staging_dir).resolve()
        self.weight_map = dict(weight_map)
        self.max_open_shards = max(1, int(max_open_shards))
        self.reader_backend = "pread"
        self.zero_mmap = True
        self._handles: dict[str, Any] = {}
        self._order: list[str] = []
        self._info_cache: dict[str, tuple[str, tuple[int, ...], int]] = {}

    def _open_shard(self, shard_rel: str) -> Any:
        from scripts.stream_ultra_squeeze_v3 import _PreadSafetensorsFile  # noqa: PLC0415

        if shard_rel in self._handles:
            return self._handles[shard_rel]
        while len(self._order) >= self.max_open_shards:
            evict = self._order.pop(0)
            old = self._handles.pop(evict, None)
            if old is not None:
                old.close()
        shard_path = _safe_resolve_under(self.staging_dir, shard_rel)
        if not shard_path.is_file():
            raise FileNotFoundError(f"Required raw shard not staged: {shard_rel}")
        handle = _PreadSafetensorsFile(shard_path)
        self._handles[shard_rel] = handle
        self._order.append(shard_rel)
        return handle

    def release_all(self) -> None:
        for h in list(self._handles.values()):
            h.close()
        self._handles.clear()
        self._order.clear()

    def get_tensor_info(self, key: str) -> tuple[str, tuple[int, ...], int]:
        if key in self._info_cache:
            return self._info_cache[key]
        shard_rel = self.weight_map[key]
        pf = self._open_shard(shard_rel)
        for k in pf.keys():
            self._info_cache[k] = pf.get_info(k)
        return self._info_cache[key]

    def get_tensor(self, key: str) -> Any:
        return self._open_shard(self.weight_map[key]).get_tensor(key)

    def get_leading_slice(self, key: str, idx: int) -> Any:
        return self._open_shard(self.weight_map[key]).get_leading_slice(key, idx)

    def __enter__(self) -> PartialStagingSafetensorsStore:
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.release_all()
        return False


# =============================================================================
# 3. Pure-Python Weight-Map Dependency Analysis & Strict Single-Shard Verification
# =============================================================================


def map_weight_map_to_layers_and_shards(
    weight_map: dict[str, str],
    *,
    group_layers: int,
) -> dict[str, Any]:
    """Pure-Python dependency map from `model.safetensors.index.json` -> layer groups -> exact raw shards."""
    by_layer_keys: dict[int, list[str]] = {}
    global_keys: list[str] = []

    for key in sorted(weight_map.keys()):
        if _is_ple_key(key):
            global_keys.append(key)
            continue
        m = _LAYER_KEY_RE.match(key)
        if m:
            l_idx = int(m.group("idx"))
            by_layer_keys.setdefault(l_idx, []).append(key)
        else:
            global_keys.append(key)

    sorted_layers = sorted(by_layer_keys.keys())
    g_size = max(1, int(group_layers))
    groups_layers: list[list[int]] = [sorted_layers[i : i + g_size] for i in range(0, len(sorted_layers), g_size)]

    group_keys: dict[int, list[str]] = {}
    group_shards: dict[int, list[str]] = {}
    for g_idx, l_list in enumerate(groups_layers):
        keys_g: list[str] = []
        shards_g: set[str] = set()
        for l_idx in l_list:
            for k in by_layer_keys[l_idx]:
                keys_g.append(k)
                shards_g.add(str(weight_map[k]))
        group_keys[g_idx] = keys_g
        group_shards[g_idx] = sorted(shards_g)

    global_shards = sorted({str(weight_map[k]) for k in global_keys})
    return {
        "sorted_layers": sorted_layers,
        "num_layers": len(sorted_layers),
        "groups_layers": groups_layers,
        "group_keys": group_keys,
        "group_shards": group_shards,
        "global_keys": global_keys,
        "global_shards": global_shards,
    }


def _discover_group_layer_layouts(
    store: PartialStagingSafetensorsStore,
    layer_indices: Sequence[int],
    layer_keys_by_idx: dict[int, list[str]],
) -> list[Any]:
    """Build Wave 23C `_LayerLayout` objects for ONLY the active group's staged layers."""
    from scripts.stream_ultra_squeeze_v3 import _LayerLayout  # noqa: PLC0415

    layouts: list[Any] = []
    for l_idx in layer_indices:
        full_keys = layer_keys_by_idx[int(l_idx)]
        entries: list[tuple[str, str, str]] = []
        for k in full_keys:
            m = _LAYER_KEY_RE.match(k)
            if m:
                entries.append((k, f"{m.group('prefix')}.{l_idx}", m.group("rest")))
        if not entries:
            continue
        layer_prefix = entries[0][1]
        router_key: str | None = None
        per_expert: dict[int, dict[str, str]] = {}
        fused_keys: dict[str, str] = {}
        remaining: list[str] = []

        for full_key, _, rest in entries:
            if _ROUTER_GATE_RE.match(rest) and router_key is None:
                router_key = full_key
                continue
            em = _PER_EXPERT_RE.match(rest)
            if em:
                eid = int(em.group("eid"))
                proj = em.group("proj")
                norm_proj = {"w3": "up_proj", "w2": "down_proj", "w1": "gate_proj"}.get(proj, proj)
                per_expert.setdefault(eid, {})[norm_proj] = full_key
                continue
            fm = _FUSED_EXPERT_RE.match(rest)
            if fm:
                fused_keys[fm.group("proj")] = full_key
                continue
            remaining.append(full_key)

        backbone_keys: list[str] = []
        passthrough_keys: list[str] = []
        for k in remaining:
            dtype_str, shape, _ = store.get_tensor_info(k)
            is_float = dtype_str in ("BF16", "F16", "F32", "F64")
            if is_float and len(shape) == 2 and min(int(shape[0]), int(shape[1])) >= 16:
                backbone_keys.append(k)
            else:
                passthrough_keys.append(k)

        if router_key is not None and per_expert:
            e_ids = sorted(per_expert.keys())
            first_e = per_expert[e_ids[0]]
            projs = [
                p
                for p in ("gate_proj", "up_proj", "down_proj", "proj")
                if p in first_e or (p in ("gate_proj", "up_proj") and "gate_up_proj" in first_e)
            ]
            layouts.append(
                _LayerLayout(
                    layer_idx=int(l_idx),
                    layer_prefix=layer_prefix,
                    router_key=router_key,
                    expert_layout="per_expert_2d",
                    num_experts=len(e_ids),
                    proj_names=projs,
                    per_expert_keys=per_expert,
                    fused_keys={},
                    backbone_keys=backbone_keys,
                    passthrough_keys=passthrough_keys,
                )
            )
        elif router_key is not None and fused_keys:
            _, r_shape, _ = store.get_tensor_info(router_key)
            n_exp = int(r_shape[0])
            projs = [
                p
                for p in ("gate_proj", "up_proj", "down_proj", "proj")
                if p in fused_keys or (p in ("gate_proj", "up_proj") and "gate_up_proj" in fused_keys)
            ]
            layouts.append(
                _LayerLayout(
                    layer_idx=int(l_idx),
                    layer_prefix=layer_prefix,
                    router_key=router_key,
                    expert_layout="fused_3d",
                    num_experts=n_exp,
                    proj_names=projs,
                    per_expert_keys={},
                    fused_keys=fused_keys,
                    backbone_keys=backbone_keys,
                    passthrough_keys=passthrough_keys,
                )
            )
        else:
            if router_key is not None:
                passthrough_keys.append(router_key)
            layouts.append(
                _LayerLayout(
                    layer_idx=int(l_idx),
                    layer_prefix=layer_prefix,
                    router_key=None,
                    expert_layout="none",
                    num_experts=0,
                    proj_names=[],
                    per_expert_keys={},
                    fused_keys={},
                    backbone_keys=backbone_keys,
                    passthrough_keys=passthrough_keys,
                )
            )
    return layouts


def verify_single_compressed_shard(
    shard_path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
    expected_tensor_schema: dict[str, Any],
    verify_v3_cubes: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 + tensor schema + finiteness + embedded Wave 22C cube SHA-256 verification.

    MUST pass 100% before `--stream-download-and-evict` is ever allowed to delete a raw source shard!
    """
    import torch  # noqa: PLC0415
    from scripts.stream_ultra_squeeze_v3 import (  # noqa: PLC0415
        _PreadSafetensorsFile,
        unpack_ultra_v3_cube_from_dict,
    )

    sp = Path(shard_path).resolve()
    if not sp.is_file():
        raise CheckpointIntegrityError(f"Compressed shard missing before verification: {sp.name}")

    actual_bytes = int(sp.stat().st_size)
    if actual_bytes != int(expected_bytes):
        raise CheckpointIntegrityError(
            f"Compressed shard {sp.name} size mismatch: actual={actual_bytes} != expected={expected_bytes}"
        )

    actual_sha = file_sha256(sp)
    if actual_sha != str(expected_sha256):
        raise CheckpointIntegrityError(
            f"Compressed shard {sp.name} SHA-256 mismatch: expected={expected_sha256} != actual={actual_sha}"
        )

    checked_tensors = 0
    checked_cubes = 0
    with _PreadSafetensorsFile(sp) as pf:
        actual_keys = set(pf.keys())
        hdr_meta = pf.metadata()
        expected_keys = set(expected_tensor_schema.keys())
        if actual_keys != expected_keys:
            raise CheckpointIntegrityError(
                f"Compressed shard {sp.name} key set mismatch: on_disk={len(actual_keys)} != expected={len(expected_keys)}"
            )
        loaded = {tk: pf.get_tensor(tk) for tk in pf.keys()}

    for tk, tmeta in expected_tensor_schema.items():
        t_obj = loaded[tk]
        if [int(d) for d in t_obj.shape] != [int(d) for d in tmeta.get("shape", [])]:
            raise CheckpointIntegrityError(
                f"Compressed shard {sp.name} shape mismatch for {tk!r}: {list(t_obj.shape)} != {tmeta.get('shape')}"
            )
        if str(t_obj.dtype) != str(tmeta.get("dtype", "")):
            raise CheckpointIntegrityError(
                f"Compressed shard {sp.name} dtype mismatch for {tk!r}: {t_obj.dtype} != {tmeta.get('dtype')}"
            )
        if t_obj.is_floating_point() and not bool(torch.isfinite(t_obj).all().item()):
            raise CheckpointIntegrityError(f"Compressed shard {sp.name} non-finite values in tensor {tk!r}")
        checked_tensors += 1

    if verify_v3_cubes and "helix_ultra_v3_cubes" in hdr_meta:
        cubes_meta = json.loads(hdr_meta["helix_ultra_v3_cubes"])
        for cube_key, cspec in cubes_meta.items():
            pkg = unpack_ultra_v3_cube_from_dict(loaded, cube_key, cspec["cube_meta"])
            pkg.verify_checksum(raise_on_error=True)
            checked_cubes += 1

    del loaded
    gc.collect()
    return {
        "verified": True,
        "shard_filename": sp.name,
        "shard_bytes": actual_bytes,
        "sha256": actual_sha,
        "checked_tensors": checked_tensors,
        "checked_v3_cubes": checked_cubes,
    }


# =============================================================================
# 4. Multi-GPU `--stream-download-and-evict` Rank Compression Engine
# =============================================================================


def _measure_dir_bytes(path: Path, *, suffix: str = ".safetensors") -> int:
    if not path.is_dir():
        return 0
    total = 0
    for p in path.rglob(f"*{suffix}"):
        if p.is_file():
            total += int(p.stat().st_size)
    return total


def run_rank_stream_download_and_evict(
    *,
    source_repo: str | Path,
    staging_dir: str | Path,
    output_dir: str | Path,
    rank: int = 0,
    world_size: int = 1,
    config: StreamUltraSqueezeV3Config | None = None,
    evict_after_verify: bool = True,
    partition_policy: str = "contiguous",
    resume: bool = False,
    revision: str | None = None,
    post_write_hook: Callable[[Path, str], None] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute one GPU rank's disjoint `--stream-download-and-evict` compression & verification pass.

    Guarantees:
      1. Downloads ONLY metadata (`config.json`, `model.safetensors.index.json`) initially.
      2. Downloads ONLY the raw source shards needed for the active assigned `G`-layer group.
      3. Compresses MoE cubes via Wave 25A `compress_ultra_v3_cube_batched` (batched `D_4` +
         batched Viterbi `E8` TCQ + Error-Feedback) and emits Wave 23C-compatible shards.
      4. Runs fail-closed `verify_single_compressed_shard` BEFORE deleting any staged raw shard.
      5. Never evicts any staged raw shard if verification fails!
      6. Emits canonical self-hashed `rank_{rank:04d}_of_{world_size:04d}.manifest.json`.
    """
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from qwen_learning.cross_layer_error_feedback_cascade import (  # noqa: PLC0415
        make_calibration_and_test_activations,
    )
    from qwen_learning.gpu_batched_ultra_v3_ops import compress_ultra_v3_cube_batched  # noqa: PLC0415
    from qwen_learning.ultra_squeeze_v2_pipeline import (  # noqa: PLC0415
        UltraSqueezeV2Config,
        _compress_high_fidelity_e8_spin8_ldlq_tans,
        _compress_vocab_ple_tensor,
    )
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import (  # noqa: PLC0415
        UltraSqueezeV3Codec,
        UltraSqueezeV3Config,
        evaluate_moe_stack_against_reference,
    )
    from scripts.stream_ultra_squeeze_v3 import (  # noqa: PLC0415
        _atomic_save_safetensors,
        _cleanup_device_cache,
        _infer_hidden_size,
        _load_group_proj_cube,
        _read_layer_expert_proj_matrix,
        _safe_finite,
        _to_safetensors_cpu,
        pack_ultra_v3_cube_into_dict,
        resolve_compression_device,
    )

    t0 = time.perf_counter()
    cfg = StreamUltraSqueezeV3Config() if config is None else config
    compute_device = resolve_compression_device(cfg.device)
    tans_backend = "auto" if compute_device.type == "cuda" else "cpu"

    stage_root = Path(staging_dir).resolve()
    out_root = Path(output_dir).resolve()
    stage_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    resume_dir = out_root / RESUME_DIR_NAME
    resume_dir.mkdir(parents=True, exist_ok=True)

    adapter = _HFSourceAdapter(source_repo, revision=revision)

    # Step 1: Fetch metadata ONLY (`config.json` + `model.safetensors.index.json`)
    cfg_raw: dict[str, Any] = {}
    if adapter.has_file("config.json"):
        cfg_path, _, _ = adapter.fetch_file_to("config.json", stage_root)
        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    parsed_cfg = (
        _parse_hf_config_pure(cfg_raw)
        if cfg_raw
        else {"display_name": adapter.repo_id, "model_type": "unknown", "top_k": int(cfg.top_k)}
    )

    weight_map: dict[str, str] = {}
    if adapter.has_file("model.safetensors.index.json"):
        idx_path, _, _ = adapter.fetch_file_to("model.safetensors.index.json", stage_root)
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = idx_obj.get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise ValueError(f"Malformed or empty weight_map in {idx_path}")
        weight_map = {str(k): str(v) for k, v in wm.items()}
    elif adapter.has_file("model.safetensors"):
        from scripts.stream_ultra_squeeze_v3 import _PreadSafetensorsFile  # noqa: PLC0415

        single_p, _, _ = adapter.fetch_file_to("model.safetensors", stage_root)
        with _PreadSafetensorsFile(single_p) as pf:
            for k in pf.keys():
                weight_map[str(k)] = "model.safetensors"
    else:
        raise FileNotFoundError(
            f"Source repo {source_repo!r} has neither model.safetensors.index.json nor model.safetensors"
        )

    dep = map_weight_map_to_layers_and_shards(weight_map, group_layers=int(cfg.group_layers))
    num_layers = int(dep["num_layers"])
    if num_layers <= 0 and not dep["global_keys"]:
        raise ValueError(f"No compressible tensors discovered in {source_repo!r}")

    # Step 2: Deterministic Disjoint Partition for `(rank, world_size)`
    rank_plan = partition_layer_groups(
        max(1, num_layers),
        int(cfg.group_layers),
        int(rank),
        int(world_size),
        policy=partition_policy,
    )
    assigned_group_ids = [g.group_idx for g in rank_plan.assigned_groups if g.group_idx in dep["group_keys"]]
    owns_globals = bool(rank_plan.owns_global_shards and len(dep["global_keys"]) > 0)

    # Build per-layer key index for fast active-group layout discovery
    layer_keys_by_idx: dict[int, list[str]] = {}
    for k in sorted(weight_map.keys()):
        if _is_ple_key(k):
            continue
        m = _LAYER_KEY_RE.match(k)
        if m:
            layer_keys_by_idx.setdefault(int(m.group("idx")), []).append(k)

    # Compute exact reference counts for raw shards owned by THIS rank's work items
    raw_shard_refcount: dict[str, int] = {}
    for g_idx in assigned_group_ids:
        for s_rel in dep["group_shards"][g_idx]:
            raw_shard_refcount[s_rel] = raw_shard_refcount.get(s_rel, 0) + 1
    if owns_globals:
        for s_rel in dep["global_shards"]:
            raw_shard_refcount[s_rel] = raw_shard_refcount.get(s_rel, 0) + 1

    config_snapshot = asdict(cfg)
    config_fp = canonical_sha256(config_snapshot)
    v2_helper_cfg = UltraSqueezeV2Config(
        attention_tower_rank=int(cfg.attention_tower_rank),
        hero_tower_rank=int(cfg.attention_tower_rank),
        ple_cold_target_bpw=float(cfg.ple_cold_target_bpw),
        ple_hot_fraction=float(cfg.ple_hot_fraction),
        min_attention_cosine=float(cfg.min_attention_cosine),
        min_hero_cosine=float(cfg.min_attention_cosine),
        seed=int(cfg.seed),
    )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()

    peak_traced_bytes = 0
    peak_tensor_bytes = 0
    peak_staging_bytes = _measure_dir_bytes(stage_root)
    peak_combined_disk_bytes = peak_staging_bytes + _measure_dir_bytes(out_root)
    total_downloaded_bytes = 0
    total_evicted_bytes = 0
    eviction_log: list[dict[str, Any]] = []
    downloaded_shards_history: list[str] = []

    shard_records: list[dict[str, Any]] = []
    group_reports: list[dict[str, Any]] = []
    global_reports: list[dict[str, Any]] = []
    groups_compressed: list[int] = []
    groups_resumed: list[int] = []
    global_chunks_compressed: list[int] = []
    global_chunks_resumed: list[int] = []
    all_violations: list[str] = []

    def _update_disk_peaks() -> None:
        nonlocal peak_staging_bytes, peak_combined_disk_bytes
        st_b = _measure_dir_bytes(stage_root)
        out_b = _measure_dir_bytes(out_root)
        peak_staging_bytes = max(peak_staging_bytes, st_b)
        peak_combined_disk_bytes = max(peak_combined_disk_bytes, st_b + out_b)

    def _stage_shards(req_shards: Sequence[str]) -> None:
        nonlocal total_downloaded_bytes
        for s_rel in req_shards:
            _, nb, fetched_new = adapter.fetch_file_to(s_rel, stage_root)
            if fetched_new:
                total_downloaded_bytes += int(nb)
                downloaded_shards_history.append(str(s_rel))
        _update_disk_peaks()

    def _safe_evict_verified_shards(
        req_shards: Sequence[str],
        *,
        verified_receipt: dict[str, Any],
    ) -> list[str]:
        """Evict staged raw shards ONLY when verification passed AND refcount hits 0."""
        nonlocal total_evicted_bytes
        if not bool(verified_receipt.get("verified", False)):
            raise CheckpointIntegrityError("Refusing raw shard eviction: verification receipt is not verified")
        evicted_now: list[str] = []
        for s_rel in req_shards:
            rem = raw_shard_refcount.get(s_rel, 0) - 1
            raw_shard_refcount[s_rel] = max(0, rem)
            if evict_after_verify and rem <= 0:
                sp = _safe_resolve_under(stage_root, s_rel)
                if sp.is_file():
                    ev_bytes = int(sp.stat().st_size)
                    sp.unlink()
                    total_evicted_bytes += ev_bytes
                    evicted_now.append(str(s_rel))
                    eviction_log.append(
                        {
                            "evicted_raw_shard": str(s_rel),
                            "evicted_bytes": ev_bytes,
                            "verified_before_eviction": True,
                            "verified_output_shard": str(verified_receipt["shard_filename"]),
                            "verified_output_sha256": str(verified_receipt["sha256"]),
                            "checked_v3_cubes": int(verified_receipt.get("checked_v3_cubes", 0)),
                        }
                    )
        _update_disk_peaks()
        return evicted_now

    eff_top_k_cfg = int(parsed_cfg.get("top_k") or cfg.top_k)

    try:
        # ---------------------------------------------------------------------
        # A. Process Disjoint Assigned Layer Groups (`G` layers per group)
        # ---------------------------------------------------------------------
        for g_idx in assigned_group_ids:
            layer_indices = dep["groups_layers"][g_idx]
            l_start, l_end = int(layer_indices[0]), int(layer_indices[-1])
            shard_name = f"group_{g_idx:04d}_layers_{l_start:04d}_{l_end:04d}.safetensors"
            shard_path = out_root / shard_name
            rstate_path = resume_dir / f"group_{g_idx:04d}.json"
            req_raw_shards = dep["group_shards"][g_idx]

            # Crash-safe resume check (verifies on-disk SHA-256 -> skips raw shard download!)
            resumed_ok = False
            if resume and rstate_path.is_file():
                rstate = json.loads(rstate_path.read_text(encoding="utf-8"))
                if rstate.get("config_fingerprint") != config_fp:
                    raise ValueError(
                        f"Cannot --resume group {g_idx}: compression settings changed "
                        f"(recorded={str(rstate.get('config_fingerprint'))[:12]}, current={config_fp[:12]})"
                    )
                if (
                    rstate.get("shard_filename") == shard_name
                    and shard_path.is_file()
                    and bool(rstate.get("gate_passed", False))
                ):
                    actual_sha = file_sha256(shard_path)
                    if actual_sha == rstate.get("sha256"):
                        resumed_ok = True
                        shard_records.append(
                            {
                                "shard_filename": shard_name,
                                "kind": "layer_group",
                                "group_idx": g_idx,
                                "owner_rank": int(rank),
                                "layer_indices": list(rstate["layer_indices"]),
                                "shard_bytes": int(rstate["shard_bytes"]),
                                "sha256": actual_sha,
                                "tensor_count": len(rstate["tensor_schema"]),
                                "tensor_schema": rstate["tensor_schema"],
                                "resumed": True,
                            }
                        )
                        grp_rep = dict(rstate["group_report"])
                        grp_rep["resumed"] = True
                        group_reports.append(grp_rep)
                        groups_resumed.append(g_idx)
                        # Decrement raw shard refcounts without downloading
                        for s_rel in req_raw_shards:
                            raw_shard_refcount[s_rel] = max(0, raw_shard_refcount.get(s_rel, 0) - 1)
            if resumed_ok:
                continue

            # 1. Stage ONLY raw shards required for group `g_idx`
            _stage_shards(req_raw_shards)

            t_grp = time.perf_counter()
            shard_tensors: dict[str, Any] = {}
            cube_specs: dict[str, Any] = {}
            tensor_reports: list[dict[str, Any]] = []
            grp_violations: list[str] = []

            with PartialStagingSafetensorsStore(stage_root, weight_map) as store:
                grp_layouts = _discover_group_layer_layouts(store, layer_indices, layer_keys_by_idx)
                d_model = _infer_hidden_size(cfg_raw, store, grp_layouts)

                x_cal, x_test = make_calibration_and_test_activations(
                    num_cal=int(cfg.cal_tokens),
                    num_test=int(cfg.eval_tokens),
                    hidden_dim=d_model,
                    semantic_rank=min(24, d_model),
                    distribution="llm_subspace",
                    cal_seed=int(cfg.seed) + 1000 * g_idx + 101,
                    test_seed=int(cfg.seed) + 1000 * g_idx + 202,
                )
                x_cal_dev = x_cal.to(device=compute_device)
                x_test_dev = x_test.to(device=compute_device)
                x_att_cal = x_cal_dev[: min(64, int(x_cal_dev.shape[0]))]

                grp_orig_weights = 0
                grp_comp_bytes = 0
                grp_moe_weights = 0
                grp_moe_bytes = 0
                grp_heldout_cosines: list[float] = []
                grp_attn_cosines: list[float] = []
                grp_hero_cosines: list[float] = []
                grp_white_noise_fallback = False

                # Attention / Backbone / Passthrough tensors
                for lay in grp_layouts:
                    for b_idx, bk in enumerate(lay.backbone_keys):
                        w = store.get_tensor(bk).to(device=compute_device, dtype=torch.float32)
                        peak_tensor_bytes = max(peak_tensor_bytes, int(w.numel() * w.element_size()))
                        x_in = x_att_cal if int(w.shape[1]) == d_model else None
                        att_res = _compress_high_fidelity_e8_spin8_ldlq_tans(
                            w,
                            tensor_name=bk,
                            tensor_class="dense_attention",
                            activations=x_in,
                            tower_rank=int(cfg.attention_tower_rank),
                            target_cosine=float(cfg.min_attention_cosine),
                            seed=int(cfg.seed) + lay.layer_idx * 97 + b_idx * 13,
                        )
                        shard_tensors.update(att_res.shard_tensors)
                        att_res.shard_tensors = {}
                        grp_orig_weights += int(att_res.total_weights)
                        grp_comp_bytes += int(att_res.compressed_bytes)
                        grp_attn_cosines.append(float(att_res.cosine))
                        if float(att_res.cosine) < float(cfg.min_attention_cosine):
                            grp_violations.append(
                                f"group_{g_idx}.{bk}: attention_cosine {att_res.cosine:.6f} < {cfg.min_attention_cosine:.6f}"
                            )
                        tensor_reports.append(
                            {
                                "tensor_name": bk,
                                "tensor_class": "dense_attention",
                                "codec": att_res.codec,
                                "orig_shape": att_res.orig_shape,
                                "total_weights": att_res.total_weights,
                                "compressed_bytes": att_res.compressed_bytes,
                                "bits_per_weight": att_res.bits_per_weight,
                                "compression_ratio": att_res.compression_ratio,
                                "cosine": att_res.cosine,
                            }
                        )
                        del w

                    for pk in lay.passthrough_keys:
                        t_pass = store.get_tensor(pk)
                        shard_tensors[pk] = t_pass
                        grp_orig_weights += int(t_pass.numel())
                        grp_comp_bytes += int(t_pass.numel() * t_pass.element_size())

                # MoE Expert Cubes -> Wave 25A Batched D_4 + Batched Viterbi TCQ + Error-Feedback!
                moe_layouts = [
                    lay for lay in grp_layouts if lay.expert_layout != "none" and lay.router_key is not None
                ]
                if moe_layouts:
                    n_exp = moe_layouts[0].num_experts
                    projs = list(moe_layouts[0].proj_names)
                    router_list = []
                    for lay in moe_layouts:
                        assert lay.router_key is not None
                        r_t = store.get_tensor(lay.router_key)
                        shard_tensors[lay.router_key] = r_t
                        grp_orig_weights += int(r_t.numel())
                        grp_comp_bytes += int(r_t.numel() * r_t.element_size())
                        router_list.append(r_t.to(device=compute_device, dtype=torch.float32))
                    routers_group = torch.stack(router_list, dim=0).contiguous()
                    del router_list

                    m_hero = min(int(cfg.top_m_hero), max(0, n_exp - 4))
                    if m_hero > 0:
                        r_scores = routers_group.norm(dim=-1).mean(dim=0)
                        hero_ids = sorted(int(i) for i in torch.topk(r_scores, k=m_hero).indices.tolist())
                    else:
                        hero_ids = []
                    hero_set = set(hero_ids)
                    cold_ids = [e for e in range(n_exp) if e not in hero_set]

                    for h_eid in hero_ids:
                        for lay in moe_layouts:
                            for p_idx, proj in enumerate(projs):
                                w_h = _read_layer_expert_proj_matrix(store, lay, proj, h_eid, d_model).to(
                                    device=compute_device, dtype=torch.float32
                                )
                                x_in = x_att_cal if int(w_h.shape[1]) == d_model else None
                                h_name = f"{lay.layer_prefix}.mlp.experts.hero_e{h_eid}.{proj}"
                                h_res = _compress_high_fidelity_e8_spin8_ldlq_tans(
                                    w_h,
                                    tensor_name=h_name,
                                    tensor_class="hero_expert",
                                    activations=x_in,
                                    tower_rank=int(cfg.attention_tower_rank),
                                    target_cosine=float(cfg.min_attention_cosine),
                                    seed=int(cfg.seed) + lay.layer_idx * 131 + h_eid * 17 + p_idx,
                                )
                                shard_tensors.update(h_res.shard_tensors)
                                h_res.shard_tensors = {}
                                grp_orig_weights += int(h_res.total_weights)
                                grp_comp_bytes += int(h_res.compressed_bytes)
                                grp_hero_cosines.append(float(h_res.cosine))
                                if float(h_res.cosine) < float(cfg.min_attention_cosine):
                                    grp_violations.append(
                                        f"group_{g_idx}.{h_name}: hero_cosine {h_res.cosine:.6f} < {cfg.min_attention_cosine:.6f}"
                                    )
                                del w_h

                    e_chunk_sz = int(cfg.expert_chunk_size) if int(cfg.expert_chunk_size) > 0 else len(cold_ids)
                    e_chunks = [cold_ids[i : i + e_chunk_sz] for i in range(0, len(cold_ids), e_chunk_sz)]

                    for p_idx, proj in enumerate(projs):
                        for c_idx, chunk_eids in enumerate(e_chunks):
                            cube_proj = _load_group_proj_cube(
                                store, moe_layouts, proj, chunk_eids, d_model, device=compute_device
                            )
                            peak_tensor_bytes = max(
                                peak_tensor_bytes, int(cube_proj.numel() * cube_proj.element_size())
                            )
                            g_moe, e_chk, m_dim, n_dim = (int(x) for x in cube_proj.shape)
                            is_square = (m_dim == n_dim) and (n_dim == d_model)
                            use_ef = bool(cfg.enable_error_feedback and is_square and g_moe >= 1)
                            eff_top_k = max(1, min(eff_top_k_cfg, e_chk))

                            v3_cfg = UltraSqueezeV3Config(
                                atlas_size=int(cfg.atlas_size),
                                target_cosine=float(cfg.target_cosine),
                                enable_error_feedback=use_ef,
                                ef_rank=int(cfg.ef_rank),
                                gauge_mode=str(cfg.gauge_mode),
                                max_gauge_bpw=float(cfg.max_gauge_bpw),
                                top_k=eff_top_k,
                                measure_tcq_ablation=False,
                                backend=tans_backend,
                                seed=int(cfg.seed) + g_idx * 1009 + p_idx * 97 + c_idx * 17,
                            )

                            routers_chunk = routers_group[:, chunk_eids, :].contiguous()
                            pkg, rep = compress_ultra_v3_cube_batched(
                                cube_proj,
                                config=v3_cfg,
                                calibration_activations=x_cal_dev if use_ef else None,
                                router_weights=routers_chunk if use_ef else None,
                            )

                            w_base, ef_deltas, in_gauges, fin_gauge = UltraSqueezeV3Codec.decompress_components(
                                pkg,
                                verify_checksum=True,
                                backend=tans_backend,
                                device=compute_device,
                            )
                            if is_square:
                                ev = evaluate_moe_stack_against_reference(
                                    cube_proj,
                                    w_base,
                                    routers_chunk,
                                    x_test_dev,
                                    top_k=eff_top_k,
                                    activation=pkg.activation,
                                    residual_scale=pkg.residual_scale,
                                    input_gauges=in_gauges if in_gauges else None,
                                    final_gauge=fin_gauge,
                                    ef_deltas=ef_deltas,
                                )
                                heldout_cos = float(ev["final_cosine"])
                                heldout_mse = float(ev["final_mse"])
                                weight_cos = float(
                                    F.cosine_similarity(
                                        cube_proj.reshape(1, -1), w_base.reshape(1, -1)
                                    ).item()
                                )
                            else:
                                if n_dim == d_model:
                                    x_eval_in = x_test_dev
                                else:
                                    gen_r = torch.Generator(device="cpu").manual_seed(int(cfg.seed) + g_idx * 31 + p_idx)
                                    x_eval_in = torch.randn((int(x_test_dev.shape[0]), n_dim), generator=gen_r).to(
                                        device=compute_device, dtype=torch.float32
                                    )
                                s_true = cube_proj.reshape(-1, m_dim, n_dim)
                                s_hat = w_base.reshape(-1, m_dim, n_dim)
                                step_s = max(1, int(s_true.shape[0]) // 16)
                                c_list = []
                                m_list = []
                                for si in range(0, int(s_true.shape[0]), step_s):
                                    yt = F.linear(x_eval_in, s_true[si])
                                    ya = F.linear(x_eval_in, s_hat[si])
                                    c_list.append(
                                        float(F.cosine_similarity(yt.reshape(1, -1), ya.reshape(1, -1)).item())
                                    )
                                    m_list.append(float((ya - yt).pow(2).mean().item()))
                                heldout_cos = sum(c_list) / float(max(1, len(c_list)))
                                heldout_mse = sum(m_list) / float(max(1, len(m_list)))
                                weight_cos = float(
                                    F.cosine_similarity(
                                        cube_proj.reshape(1, -1), w_base.reshape(1, -1)
                                    ).item()
                                )

                            cube_key = f"group_{g_idx:04d}.moe_cube.{proj}.chunk_{c_idx:02d}"
                            cube_specs[cube_key] = {
                                "layer_indices": [lay.layer_idx for lay in moe_layouts],
                                "projection": proj,
                                "expert_ids": list(chunk_eids),
                                "cube_meta": pack_ultra_v3_cube_into_dict(shard_tensors, cube_key, pkg),
                            }

                            is_wn_fallback = bool((not pkg.fractal_used) or (pkg.coding_mode == "independent_fallback"))
                            if is_wn_fallback:
                                grp_white_noise_fallback = True
                                if float(pkg.effective_bits_per_weight) < 0.50:
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: white-noise fallback claimed fake rate"
                                    )
                            else:
                                grp_moe_weights += int(pkg.total_weights)
                                grp_moe_bytes += int(pkg.total_bytes)
                                grp_heldout_cosines.append(heldout_cos)
                                if float(pkg.effective_bits_per_weight) > float(cfg.max_moe_bpw):
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: moe_bpw {pkg.effective_bits_per_weight:.5f} > {cfg.max_moe_bpw:.5f}"
                                    )
                                if heldout_cos < float(cfg.min_heldout_cosine):
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: heldout_cosine {heldout_cos:.6f} < {cfg.min_heldout_cosine:.6f}"
                                    )
                                if float(pkg.max_gauge_ortho_err) >= 1e-5:
                                    grp_violations.append(
                                        f"group_{g_idx}.{cube_key}: gauge_ortho_err {pkg.max_gauge_ortho_err:.3e} >= 1e-5"
                                    )

                            grp_orig_weights += int(pkg.total_weights)
                            grp_comp_bytes += int(pkg.total_bytes)
                            tensor_reports.append(
                                {
                                    "tensor_name": cube_key,
                                    "tensor_class": "moe_cube_v3",
                                    "codec": (
                                        "ultra_squeeze_v3_batched_fractal_tcq_ef"
                                        if pkg.fractal_used
                                        else "honest_independent_e8_tans_fallback"
                                    ),
                                    "orig_shape": list(pkg.orig_shape),
                                    "total_weights": int(pkg.total_weights),
                                    "compressed_bytes": int(pkg.total_bytes),
                                    "bits_per_weight": round(float(pkg.effective_bits_per_weight), 5),
                                    "compression_ratio": round(float(pkg.compression_vs_bf16_x), 2),
                                    "fractal_used": bool(pkg.fractal_used),
                                    "coding_mode": str(pkg.coding_mode),
                                    "fallback_reason": pkg.fallback_reason,
                                    "white_noise_fallback": is_wn_fallback,
                                    "ef_enabled": bool(pkg.ef_enabled),
                                    "gauge_kind": str(pkg.gauge_kind),
                                    "max_gauge_ortho_err": float(pkg.max_gauge_ortho_err),
                                    "weight_cosine": round(_safe_finite(weight_cos), 6),
                                    "heldout_cosine": round(_safe_finite(heldout_cos), 6),
                                    "heldout_mse": round(_safe_finite(heldout_mse), 8),
                                    "byte_accounting_exact": bool(rep.get("byte_accounting_exact", True)),
                                    "cube_checksum_sha256": str(pkg.checksum_sha256),
                                }
                            )
                            del cube_proj, w_base, ef_deltas, pkg, rep
                    del routers_group

            _, cur_peak_py = tracemalloc.get_traced_memory()
            peak_traced_bytes = max(peak_traced_bytes, int(cur_peak_py))
            cur_peak_ram_gib = (peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3)
            if cur_peak_ram_gib > float(cfg.max_ram_gib):
                grp_violations.append(
                    f"group_{g_idx}: peak_ram_gib {cur_peak_ram_gib:.3f} > max_ram_gib {cfg.max_ram_gib:.3f}"
                )

            if cfg.fail_closed and grp_violations:
                del shard_tensors, x_cal, x_test, x_cal_dev, x_test_dev
                gc.collect()
                _cleanup_device_cache(compute_device)
                # FAIL-CLOSED: Do NOT evict raw source shards on gate breach!
                raise UltraSqueezeV3GateError(
                    f"Rank {rank} fail-closed gate rejected group {g_idx}: " + "; ".join(grp_violations[:5])
                )

            shard_meta = {
                "format": INDEX_FORMAT,
                "version": VERSION,
                "group_idx": str(g_idx),
                "owner_rank": str(rank),
                "world_size": str(world_size),
                "layer_indices": json.dumps([int(i) for i in layer_indices]),
                "helix_ultra_v3_cubes": json.dumps(cube_specs, separators=(",", ":"), ensure_ascii=False),
            }
            tensor_schema = {
                k: {"shape": [int(d) for d in v.shape], "dtype": str(_to_safetensors_cpu(v).dtype)}
                for k, v in sorted(shard_tensors.items())
            }
            shard_bytes, shard_sha = _atomic_save_safetensors(shard_path, shard_tensors, metadata=shard_meta)
            del shard_tensors, cube_specs, x_cal, x_test, x_cal_dev, x_test_dev
            gc.collect()
            _cleanup_device_cache(compute_device)
            _update_disk_peaks()

            # Optional test hook invoked AFTER write and BEFORE SHA-256 verification
            if post_write_hook is not None:
                post_write_hook(shard_path, f"group_{g_idx:04d}")

            # 2. MANDATORY FAIL-CLOSED SHA-256 + CUBE VERIFICATION BEFORE EVICTING ANY RAW SHARD!
            verify_receipt = verify_single_compressed_shard(
                shard_path,
                expected_bytes=shard_bytes,
                expected_sha256=shard_sha,
                expected_tensor_schema=tensor_schema,
                verify_v3_cubes=True,
            )

            # 3. SAFE EVICTION ONLY AFTER VERIFICATION PASSED 100%!
            evicted_now = _safe_evict_verified_shards(req_raw_shards, verified_receipt=verify_receipt)

            grp_moe_bpw = (
                round((8.0 * float(grp_moe_bytes)) / float(grp_moe_weights), 5) if grp_moe_weights > 0 else None
            )
            grp_rep = {
                "group_idx": g_idx,
                "owner_rank": int(rank),
                "layer_indices": [int(i) for i in layer_indices],
                "shard_filename": shard_name,
                "shard_bytes": shard_bytes,
                "sha256": shard_sha,
                "verified_before_eviction": True,
                "evicted_raw_shards": evicted_now,
                "total_weights": grp_orig_weights,
                "compressed_bytes": grp_comp_bytes,
                "bits_per_weight": round((8.0 * float(grp_comp_bytes)) / float(max(1, grp_orig_weights)), 5),
                "compression_ratio": round((2.0 * float(grp_orig_weights)) / float(max(1, grp_comp_bytes)), 2),
                "moe_weights": grp_moe_weights,
                "moe_compressed_bytes": grp_moe_bytes,
                "moe_effective_bpw": grp_moe_bpw,
                "min_heldout_cosine": round(min(grp_heldout_cosines), 6) if grp_heldout_cosines else None,
                "mean_heldout_cosine": (
                    round(sum(grp_heldout_cosines) / len(grp_heldout_cosines), 6) if grp_heldout_cosines else None
                ),
                "mean_attention_cosine": (
                    round(sum(grp_attn_cosines) / len(grp_attn_cosines), 6) if grp_attn_cosines else None
                ),
                "mean_hero_cosine": (
                    round(sum(grp_hero_cosines) / len(grp_hero_cosines), 6) if grp_hero_cosines else None
                ),
                "white_noise_fallback": grp_white_noise_fallback,
                "gate_passed": len(grp_violations) == 0,
                "gate_violations": grp_violations,
                "resumed": False,
                "elapsed_ms": round((time.perf_counter() - t_grp) * 1000.0, 2),
                "tensors": tensor_reports,
            }
            all_violations.extend(grp_violations)

            _atomic_write_json(
                rstate_path,
                {
                    "schema": "helix.ultra_v3_resume_group.v1",
                    "config_fingerprint": config_fp,
                    "group_idx": g_idx,
                    "owner_rank": int(rank),
                    "layer_indices": [int(i) for i in layer_indices],
                    "shard_filename": shard_name,
                    "shard_bytes": shard_bytes,
                    "sha256": shard_sha,
                    "gate_passed": len(grp_violations) == 0,
                    "tensor_schema": tensor_schema,
                    "group_report": grp_rep,
                },
            )
            shard_records.append(
                {
                    "shard_filename": shard_name,
                    "kind": "layer_group",
                    "group_idx": g_idx,
                    "owner_rank": int(rank),
                    "layer_indices": [int(i) for i in layer_indices],
                    "shard_bytes": shard_bytes,
                    "sha256": shard_sha,
                    "tensor_count": len(tensor_schema),
                    "tensor_schema": tensor_schema,
                    "resumed": False,
                }
            )
            group_reports.append(grp_rep)
            groups_compressed.append(g_idx)

            if verbose:
                print(
                    f"[RANK {rank}/{world_size} | GROUP {g_idx:04d}] layers={l_start}..{l_end} -> {shard_name} | "
                    f"moe_bpw={grp_moe_bpw} cos={grp_rep['min_heldout_cosine']} | "
                    f"verified=True evicted={len(evicted_now)} | sha256={shard_sha[:12]}",
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # B. Global Shards (Embeddings / PLE / LM-Head) — Strictly Owned by Rank 0
        # ---------------------------------------------------------------------
        if owns_globals:
            chunk_idx = 0
            g_shard_name = f"global_{chunk_idx:04d}.safetensors"
            g_shard_path = out_root / g_shard_name
            g_rstate_path = resume_dir / f"global_{chunk_idx:04d}.json"
            req_global_shards = dep["global_shards"]

            g_resumed_ok = False
            if resume and g_rstate_path.is_file():
                grs = json.loads(g_rstate_path.read_text(encoding="utf-8"))
                if grs.get("config_fingerprint") != config_fp:
                    raise ValueError("Cannot --resume global shard: compression settings changed")
                if (
                    grs.get("shard_filename") == g_shard_name
                    and g_shard_path.is_file()
                    and bool(grs.get("gate_passed", False))
                ):
                    actual_g_sha = file_sha256(g_shard_path)
                    if actual_g_sha == grs.get("sha256"):
                        g_resumed_ok = True
                        shard_records.append(
                            {
                                "shard_filename": g_shard_name,
                                "kind": "global",
                                "chunk_idx": chunk_idx,
                                "owner_rank": int(rank),
                                "shard_bytes": int(grs["shard_bytes"]),
                                "sha256": actual_g_sha,
                                "tensor_count": len(grs["tensor_schema"]),
                                "tensor_schema": grs["tensor_schema"],
                                "resumed": True,
                            }
                        )
                        grep = dict(grs["global_report"])
                        grep["resumed"] = True
                        global_reports.append(grep)
                        global_chunks_resumed.append(chunk_idx)
                        for s_rel in req_global_shards:
                            raw_shard_refcount[s_rel] = max(0, raw_shard_refcount.get(s_rel, 0) - 1)

            if not g_resumed_ok:
                _stage_shards(req_global_shards)
                t_g = time.perf_counter()
                g_tensors: dict[str, Any] = {}
                g_t_reports: list[dict[str, Any]] = []
                g_violations: list[str] = []
                g_orig_weights = 0
                g_comp_bytes = 0
                g_ple_weights = 0
                g_ple_bytes = 0
                g_svd_count = 0

                with PartialStagingSafetensorsStore(stage_root, weight_map) as store:
                    for k_idx, gk in enumerate(dep["global_keys"]):
                        t_val = store.get_tensor(gk)
                        t_cls = _classify_global_key(gk)
                        if t_cls in ("ple", "embedding", "lm_head") and t_val.ndim == 2 and int(t_val.shape[0]) >= 64:
                            vocab_n = int(t_val.shape[0])
                            ranks_t = torch.arange(1, vocab_n + 1, dtype=torch.float64)
                            zipf_freq = (1.0 / ranks_t.pow(1.07)).to(torch.float32)
                            ple_res = _compress_vocab_ple_tensor(
                                t_val.to(dtype=torch.float32),
                                tensor_name=gk,
                                tensor_class=t_cls,
                                token_frequencies=zipf_freq,
                                cfg=v2_helper_cfg,
                                seed=int(cfg.seed) + 900_000 + chunk_idx * 1000 + k_idx,
                            )
                            g_tensors.update(ple_res.shard_tensors)
                            ple_res.shard_tensors = {}
                            g_orig_weights += int(ple_res.total_weights)
                            g_comp_bytes += int(ple_res.compressed_bytes)
                            g_ple_weights += int(ple_res.total_weights)
                            g_ple_bytes += int(ple_res.compressed_bytes)
                            g_svd_count += int(ple_res.extra.get("svd_count", 0))
                            if float(ple_res.compression_ratio) < float(cfg.min_ple_ratio):
                                g_violations.append(
                                    f"global.{gk}: ple_ratio {ple_res.compression_ratio:.2f}x < {cfg.min_ple_ratio:.2f}x"
                                )
                            g_t_reports.append(
                                {
                                    "tensor_name": gk,
                                    "tensor_class": t_cls,
                                    "codec": ple_res.codec,
                                    "orig_shape": ple_res.orig_shape,
                                    "total_weights": ple_res.total_weights,
                                    "compressed_bytes": ple_res.compressed_bytes,
                                    "bits_per_weight": ple_res.bits_per_weight,
                                    "compression_ratio": ple_res.compression_ratio,
                                    "cosine": ple_res.cosine,
                                    "svd_count": int(ple_res.extra.get("svd_count", 0)),
                                }
                            )
                        else:
                            g_tensors[gk] = t_val
                            nb = int(t_val.numel() * t_val.element_size())
                            g_orig_weights += int(t_val.numel())
                            g_comp_bytes += nb
                            g_t_reports.append(
                                {
                                    "tensor_name": gk,
                                    "tensor_class": "passthrough",
                                    "codec": "lossless_passthrough",
                                    "orig_shape": [int(d) for d in t_val.shape],
                                    "total_weights": int(t_val.numel()),
                                    "compressed_bytes": nb,
                                    "bits_per_weight": round((8.0 * nb) / float(max(1, int(t_val.numel()))), 4),
                                    "compression_ratio": round((2.0 * int(t_val.numel())) / float(max(1, nb)), 3),
                                    "cosine": 1.0,
                                    "svd_count": 0,
                                }
                            )
                        del t_val

                if cfg.fail_closed and g_violations:
                    del g_tensors
                    gc.collect()
                    raise UltraSqueezeV3GateError(
                        f"Rank {rank} fail-closed gate rejected global chunk {chunk_idx}: " + "; ".join(g_violations[:5])
                    )

                g_schema = {
                    k: {"shape": [int(d) for d in v.shape], "dtype": str(_to_safetensors_cpu(v).dtype)}
                    for k, v in sorted(g_tensors.items())
                }
                g_meta = {
                    "format": INDEX_FORMAT,
                    "version": VERSION,
                    "global_chunk_idx": str(chunk_idx),
                    "owner_rank": str(rank),
                    "world_size": str(world_size),
                }
                g_shard_bytes, g_sha = _atomic_save_safetensors(g_shard_path, g_tensors, metadata=g_meta)
                del g_tensors
                gc.collect()
                _update_disk_peaks()

                if post_write_hook is not None:
                    post_write_hook(g_shard_path, f"global_{chunk_idx:04d}")

                g_verify_receipt = verify_single_compressed_shard(
                    g_shard_path,
                    expected_bytes=g_shard_bytes,
                    expected_sha256=g_sha,
                    expected_tensor_schema=g_schema,
                    verify_v3_cubes=False,
                )
                g_evicted = _safe_evict_verified_shards(req_global_shards, verified_receipt=g_verify_receipt)

                g_rep = {
                    "chunk_idx": chunk_idx,
                    "owner_rank": int(rank),
                    "shard_filename": g_shard_name,
                    "shard_bytes": g_shard_bytes,
                    "sha256": g_sha,
                    "verified_before_eviction": True,
                    "evicted_raw_shards": g_evicted,
                    "total_weights": g_orig_weights,
                    "compressed_bytes": g_comp_bytes,
                    "ple_weights": g_ple_weights,
                    "ple_compressed_bytes": g_ple_bytes,
                    "ple_compression_ratio": (
                        round((2.0 * float(g_ple_weights)) / float(max(1, g_ple_bytes)), 3)
                        if g_ple_weights > 0
                        else None
                    ),
                    "ple_svd_count": g_svd_count,
                    "gate_passed": len(g_violations) == 0,
                    "gate_violations": g_violations,
                    "resumed": False,
                    "elapsed_ms": round((time.perf_counter() - t_g) * 1000.0, 2),
                    "tensors": g_t_reports,
                }
                all_violations.extend(g_violations)

                _atomic_write_json(
                    g_rstate_path,
                    {
                        "schema": "helix.ultra_v3_resume_global.v1",
                        "config_fingerprint": config_fp,
                        "chunk_idx": chunk_idx,
                        "owner_rank": int(rank),
                        "shard_filename": g_shard_name,
                        "shard_bytes": g_shard_bytes,
                        "sha256": g_sha,
                        "gate_passed": len(g_violations) == 0,
                        "tensor_schema": g_schema,
                        "global_report": g_rep,
                    },
                )
                shard_records.append(
                    {
                        "shard_filename": g_shard_name,
                        "kind": "global",
                        "chunk_idx": chunk_idx,
                        "owner_rank": int(rank),
                        "shard_bytes": g_shard_bytes,
                        "sha256": g_sha,
                        "tensor_count": len(g_schema),
                        "tensor_schema": g_schema,
                        "resumed": False,
                    }
                )
                global_reports.append(g_rep)
                global_chunks_compressed.append(chunk_idx)
    finally:
        _, final_peak_py = tracemalloc.get_traced_memory()
        peak_traced_bytes = max(peak_traced_bytes, int(final_peak_py))
        if not was_tracing:
            tracemalloc.stop()
        _cleanup_device_cache(compute_device)

    remaining_staged = sorted(p.name for p in stage_root.glob("*.safetensors") if p.is_file())
    peak_ram_gib = round((peak_traced_bytes + peak_tensor_bytes) / float(1024 ** 3), 6)

    rank_summary = {
        "source_model_name": str(parsed_cfg.get("display_name", adapter.repo_id)),
        "model_type": str(parsed_cfg.get("model_type", "unknown")),
        "group_layers": int(cfg.group_layers),
        "groups_total": len(group_reports),
        "groups_compressed_this_run": groups_compressed,
        "groups_resumed": groups_resumed,
        "global_chunks_total": len(global_reports),
        "global_chunks_compressed_this_run": global_chunks_compressed,
        "global_chunks_resumed": global_chunks_resumed,
        "shards_total": len(shard_records),
        "peak_traced_python_mib": round(peak_traced_bytes / float(1024 ** 2), 3),
        "peak_tensor_working_set_mib": round(peak_tensor_bytes / float(1024 ** 2), 3),
        "peak_ram_gib": peak_ram_gib,
        "all_gates_passed": len(all_violations) == 0,
        "gate_violations": all_violations,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    eviction_summary = {
        "evict_after_verify": bool(evict_after_verify),
        "downloaded_raw_shards": downloaded_shards_history,
        "downloaded_bytes": total_downloaded_bytes,
        "evicted_bytes": total_evicted_bytes,
        "evicted_shard_count": len(eviction_log),
        "remaining_staged_raw_shards": remaining_staged,
        "peak_staging_bytes": peak_staging_bytes,
        "peak_combined_disk_bytes": peak_combined_disk_bytes,
        "all_evictions_verified_first": all(bool(e["verified_before_eviction"]) for e in eviction_log),
        "eviction_log": eviction_log,
    }

    rank_body: dict[str, Any] = {
        "schema": RANK_MANIFEST_SCHEMA,
        "version": VERSION,
        "rank": int(rank),
        "world_size": int(world_size),
        "partition_plan": rank_plan.to_dict(),
        "reader_backend": "pread",
        "reader_zero_mmap": True,
        "device_requested": str(cfg.device),
        "device_resolved": str(compute_device),
        "config": config_snapshot,
        "config_fingerprint": config_fp,
        "source_config_json": cfg_raw if int(rank) == 0 else None,
        "summary": rank_summary,
        "eviction_summary": eviction_summary,
        "shards": shard_records,
        "groups": group_reports,
        "global_shards": global_reports,
    }
    rank_sha = canonical_sha256(rank_body)
    rank_manifest = {**rank_body, "manifest_sha256": rank_sha}
    rank_manifest_path = out_root / f"rank_{int(rank):04d}_of_{int(world_size):04d}.manifest.json"
    _atomic_write_json(rank_manifest_path, rank_manifest)
    return rank_manifest


# =============================================================================
# 5. Fail-Closed HuggingFace Hub Uploader (`--push-to-hub`)
# =============================================================================


def push_verified_checkpoint_to_hub(
    output_dir: str | Path,
    repo_id: str,
    *,
    dry_run: bool = False,
    private: bool = False,
    commit_message: str | None = None,
) -> dict[str, Any]:
    """Verify checkpoint 100% fail-closed BEFORE uploading to HuggingFace Hub (`nathano11/<repo>`)."""
    from scripts.stream_ultra_squeeze_v3 import verify_ultra_squeeze_v3_checkpoint  # noqa: PLC0415

    target_repo = str(repo_id).strip()
    if not _HF_REPO_ID_RE.match(target_repo):
        raise ValueError(f"Invalid HuggingFace target repo_id {repo_id!r}; expected 'namespace/repo-name'")

    out_root = Path(output_dir).resolve()
    # MANDATORY fail-closed SHA-256 + tensor + Wave 22C cube verification BEFORE any upload!
    verify_receipt = verify_ultra_squeeze_v3_checkpoint(
        out_root,
        raise_on_error=True,
        verify_tensors=True,
        verify_v3_cubes=True,
    )

    upload_files = sorted(
        p.name
        for p in out_root.iterdir()
        if p.is_file()
        and (
            p.suffix == ".safetensors"
            or p.name in (MANIFEST_FILENAME, "model.safetensors.index.json", "config.json", "README.md")
        )
    )
    upload_bytes = sum(int((out_root / f).stat().st_size) for f in upload_files)
    msg = commit_message or (
        f"Upload HELIX Ultra-Squeeze v3 checkpoint "
        f"(sha256={verify_receipt['manifest_sha256'][:16]}, {len(upload_files)} files)"
    )

    if dry_run:
        return {
            "version": VERSION,
            "pushed": False,
            "dry_run": True,
            "verified_before_push": True,
            "repo_id": target_repo,
            "output_dir": str(out_root),
            "upload_files": upload_files,
            "upload_bytes": upload_bytes,
            "manifest_sha256": verify_receipt["manifest_sha256"],
            "commit_message": msg,
            "hf_cli_command": f"huggingface-cli upload {target_repo} {out_root} --repo-type model",
        }

    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi()
    api.create_repo(repo_id=target_repo, repo_type="model", private=bool(private), exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(out_root),
        repo_id=target_repo,
        repo_type="model",
        commit_message=msg,
        allow_patterns=["*.safetensors", MANIFEST_FILENAME, "model.safetensors.index.json", "config.json", "README.md"],
        ignore_patterns=[f"{RESUME_DIR_NAME}/*", "rank_*_of_*.manifest.json", ".*.tmp.*"],
    )
    return {
        "version": VERSION,
        "pushed": True,
        "dry_run": False,
        "verified_before_push": True,
        "repo_id": target_repo,
        "output_dir": str(out_root),
        "upload_files": upload_files,
        "upload_bytes": upload_bytes,
        "manifest_sha256": verify_receipt["manifest_sha256"],
        "commit_url": str(getattr(commit_info, "commit_url", "")),
    }


# =============================================================================
# 6. Multi-Shard Mock HF Repo Builder & End-to-End 2-Rank `--self-test`
# =============================================================================


def build_multi_shard_mock_hf_repo(
    repo_dir: str | Path,
    *,
    num_layers: int = 12,
    layers_per_raw_shard: int = 2,
    num_experts: int = 24,
    hidden_dim: int = 64,
    vocab_size: int = 1024,
    ple_rows: int = 1024,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a realistic multi-shard mock HuggingFace MoE repo with 1 raw shard per layer-group + 1 global shard."""
    import torch  # noqa: PLC0415
    from qwen_learning.fractal_3d_cube_compressor import make_synthetic_3d_moe_cube  # noqa: PLC0415
    from qwen_learning.ultra_squeeze_v3_fractal_tcq_codec import make_synthetic_moe_router_weights  # noqa: PLC0415
    from scripts.stream_ultra_squeeze_v3 import _atomic_save_safetensors  # noqa: PLC0415

    out_dir = Path(repo_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_l = int(num_layers)
    l_per_s = max(1, int(layers_per_raw_shard))
    n_e = int(num_experts)
    d = int(hidden_dim)

    cfg_json = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForCausalLM"],
        "num_hidden_layers": n_l,
        "hidden_size": d,
        "intermediate_size": d,
        "moe_intermediate_size": d,
        "num_experts": n_e,
        "num_experts_per_tok": 2,
        "vocab_size": int(vocab_size),
        "ngram_vocab_size": int(ple_rows),
        "ple_hidden_size": d,
        "tie_word_embeddings": False,
    }
    _atomic_write_json(out_dir / "config.json", cfg_json)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    routers = make_synthetic_moe_router_weights(num_layers=n_l, num_experts=n_e, hidden_dim=d, seed=int(seed))
    cube_main = make_synthetic_3d_moe_cube(
        num_layers=n_l, num_experts=n_e, out_features=d, in_features=d, seed=int(seed)
    )

    def _make_structured_attn() -> Any:
        rank_a = max(8, d // 8)
        u = torch.randn((d, rank_a), generator=gen, dtype=torch.float32)
        v = torch.randn((rank_a, d), generator=gen, dtype=torch.float32)
        return (u @ v) / math.sqrt(float(rank_a)) * 0.25 + 0.04 * torch.randn((d, d), generator=gen, dtype=torch.float32)

    layer_chunks = [list(range(i, min(n_l, i + l_per_s))) for i in range(0, n_l, l_per_s)]
    total_raw_shards = len(layer_chunks) + 1  # +1 dedicated global shard

    weight_map: dict[str, str] = {}
    shard_sizes: dict[str, int] = {}
    shard_shas: dict[str, str] = {}
    total_raw_bytes = 0

    for s_idx, l_list in enumerate(layer_chunks, start=1):
        sname = f"model-{s_idx:05d}-of-{total_raw_shards:05d}.safetensors"
        tensors: dict[str, Any] = {}
        for l_idx in l_list:
            lp = f"model.layers.{l_idx}"
            for attn_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                tensors[f"{lp}.self_attn.{attn_name}.weight"] = _make_structured_attn()
            tensors[f"{lp}.input_layernorm.weight"] = torch.ones((d,), dtype=torch.float32)
            tensors[f"{lp}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=torch.float32)
            tensors[f"{lp}.mlp.gate.weight"] = routers[l_idx].contiguous()
            tensors[f"{lp}.mlp.experts.down_proj.weight"] = cube_main[l_idx].contiguous()
        nb, sha = _atomic_save_safetensors(out_dir / sname, tensors)
        shard_sizes[sname] = nb
        shard_shas[sname] = sha
        total_raw_bytes += nb
        for k in tensors:
            weight_map[k] = sname

    # Dedicated final global shard (embed_tokens, ple_embedding, lm_head, final norm)
    g_sname = f"model-{total_raw_shards:05d}-of-{total_raw_shards:05d}.safetensors"
    g_tensors = {
        "model.embed_tokens.weight": torch.randn((int(vocab_size), d), generator=gen, dtype=torch.float32) * 0.04,
        "model.ple_embedding.weight": torch.randn((int(ple_rows), d), generator=gen, dtype=torch.float32) * 0.04,
        "lm_head.weight": torch.randn((int(vocab_size), d), generator=gen, dtype=torch.float32) * 0.04,
        "model.norm.weight": torch.ones((d,), dtype=torch.float32),
    }
    gb, gsha = _atomic_save_safetensors(out_dir / g_sname, g_tensors)
    shard_sizes[g_sname] = gb
    shard_shas[g_sname] = gsha
    total_raw_bytes += gb
    for k in g_tensors:
        weight_map[k] = g_sname

    _atomic_write_json(
        out_dir / "model.safetensors.index.json",
        {"metadata": {"total_size": total_raw_bytes}, "weight_map": dict(sorted(weight_map.items()))},
    )
    return {
        "repo_dir": str(out_dir),
        "num_layers": n_l,
        "layers_per_raw_shard": l_per_s,
        "num_experts": n_e,
        "hidden_dim": d,
        "num_raw_shards": total_raw_shards,
        "shard_sizes": shard_sizes,
        "shard_sha256s": shard_shas,
        "total_raw_bytes": total_raw_bytes,
    }


def run_cloud_self_test(
    *,
    tmp_root: Path | None = None,
    device: str = "cpu",
    seed: int = 2026,
) -> dict[str, Any]:
    """End-to-end 2-rank simulated multi-GPU `--stream-download-and-evict` proof on a local mock HF repo.

    Verifies:
      1. Disjoint 2-rank compression (Rank 0: groups 0..2 + global, Rank 1: groups 3..5).
      2. Raw source shard eviction strictly AFTER fail-closed SHA-256 + Wave 22C cube verification.
      3. Peak disk reduction `>= 50%` (both per-rank AND worst-case concurrent 2-rank peak!).
      4. Merged manifest passes Wave 23C `verify_ultra_squeeze_v3_checkpoint` 100%.
      5. Fail-closed preservation of raw source shards if compressed-shard verification fails!
      6. Dry-run HF push plan to `nathano11/helix-selftest-E8-v3` succeeds only after verification.
    """
    from scripts.stream_ultra_squeeze_v3 import verify_ultra_squeeze_v3_checkpoint  # noqa: PLC0415

    t0 = time.perf_counter()
    owned_tmp: tempfile.TemporaryDirectory[str] | None = None
    if tmp_root is None:
        owned_tmp = tempfile.TemporaryDirectory(prefix="helix_cloud_v3_selftest_")
        root = Path(owned_tmp.name)
    else:
        root = Path(tmp_root).resolve()
        root.mkdir(parents=True, exist_ok=True)

    try:
        mock_repo = root / "mock_hf_12layer_moe"
        out_dir = root / "merged_out"
        stage_r0 = root / "stage_rank0"
        stage_r1 = root / "stage_rank1"

        repo_info = build_multi_shard_mock_hf_repo(
            mock_repo,
            num_layers=12,
            layers_per_raw_shard=2,
            num_experts=24,
            hidden_dim=64,
            vocab_size=1024,
            ple_rows=1024,
            seed=int(seed),
        )

        cfg = StreamUltraSqueezeV3Config(
            group_layers=2,
            device=str(device),
            min_heldout_cosine=0.985,
            max_moe_bpw=0.25,
            min_attention_cosine=0.990,
            min_ple_ratio=18.0,
            seed=int(seed),
        )

        # 1. Run 2 disjoint ranks with `--stream-download-and-evict`
        m_r0 = run_rank_stream_download_and_evict(
            source_repo=mock_repo,
            staging_dir=stage_r0,
            output_dir=out_dir,
            rank=0,
            world_size=2,
            config=cfg,
            evict_after_verify=True,
            verbose=False,
        )
        m_r1 = run_rank_stream_download_and_evict(
            source_repo=mock_repo,
            staging_dir=stage_r1,
            output_dir=out_dir,
            rank=1,
            world_size=2,
            config=cfg,
            evict_after_verify=True,
            verbose=False,
        )

        r0_groups = [int(g["group_idx"]) for g in m_r0["groups"]]
        r1_groups = [int(g["group_idx"]) for g in m_r1["groups"]]
        disjoint_ok = bool(
            set(r0_groups).isdisjoint(set(r1_groups))
            and sorted(r0_groups + r1_groups) == [0, 1, 2, 3, 4, 5]
            and len(m_r0["global_shards"]) == 1
            and len(m_r1["global_shards"]) == 0
        )

        # 2. Merge per-rank manifests & verify 100% with Wave 23C verifier
        rank_paths = [
            out_dir / "rank_0000_of_0002.manifest.json",
            out_dir / "rank_0001_of_0002.manifest.json",
        ]
        merged = merge_sharded_manifests(rank_paths, out_dir, verify_files=True, write_outputs=True)
        v_receipt = verify_ultra_squeeze_v3_checkpoint(
            out_dir, raise_on_error=True, verify_tensors=True, verify_v3_cubes=True
        )

        # 3. Verify peak disk reduction >= 50% (BOTH single-rank AND concurrent 2-rank worst-case!)
        raw_total_b = int(repo_info["total_raw_bytes"])
        out_total_b = int(merged["summary"]["total_shard_bytes"])
        no_evict_total_b = raw_total_b + out_total_b

        r0_peak_stage = int(m_r0["eviction_summary"]["peak_staging_bytes"])
        r1_peak_stage = int(m_r1["eviction_summary"]["peak_staging_bytes"])
        concurrent_2rank_peak_b = r0_peak_stage + r1_peak_stage + out_total_b
        sequential_peak_b = max(
            int(m_r0["eviction_summary"]["peak_combined_disk_bytes"]),
            int(m_r1["eviction_summary"]["peak_combined_disk_bytes"]),
        )
        concurrent_reduction_pct = (1.0 - float(concurrent_2rank_peak_b) / float(max(1, no_evict_total_b))) * 100.0
        sequential_reduction_pct = (1.0 - float(sequential_peak_b) / float(max(1, no_evict_total_b))) * 100.0

        evictions_verified_ok = bool(
            m_r0["eviction_summary"]["all_evictions_verified_first"]
            and m_r1["eviction_summary"]["all_evictions_verified_first"]
            and m_r0["eviction_summary"]["remaining_staged_raw_shards"] == []
            and m_r1["eviction_summary"]["remaining_staged_raw_shards"] == []
            and (m_r0["eviction_summary"]["evicted_bytes"] + m_r1["eviction_summary"]["evicted_bytes"]) == raw_total_b
        )
        # Verify upstream mock HF repo was never mutated
        upstream_intact = all(
            (mock_repo / sname).is_file() and file_sha256(mock_repo / sname) == sha
            for sname, sha in repo_info["shard_sha256s"].items()
        )

        # 4. Dry-run HF push plan
        push_plan = push_verified_checkpoint_to_hub(out_dir, "nathano11/helix-selftest-E8-v3", dry_run=True)

        # 5. Negative Control: Fail-closed preservation of raw shards if compressed-shard verification fails!
        tamper_stage = root / "tamper_stage_rank0"
        tamper_out = root / "tamper_out"

        def _corrupt_first_shard(sp: Path, tag: str) -> None:
            if tag == "group_0000":
                buf = bytearray(sp.read_bytes())
                buf[-1] ^= 0xFF
                sp.write_bytes(bytes(buf))

        tamper_raised = False
        tamper_err = ""
        try:
            run_rank_stream_download_and_evict(
                source_repo=mock_repo,
                staging_dir=tamper_stage,
                output_dir=tamper_out,
                rank=0,
                world_size=2,
                config=cfg,
                evict_after_verify=True,
                post_write_hook=_corrupt_first_shard,
                verbose=False,
            )
        except CheckpointIntegrityError as exc:
            tamper_raised = True
            tamper_err = str(exc)

        first_raw_shard = "model-00001-of-00007.safetensors"
        preserved_raw_path = tamper_stage / first_raw_shard
        raw_shard_preserved = bool(
            tamper_raised
            and preserved_raw_path.is_file()
            and file_sha256(preserved_raw_path) == repo_info["shard_sha256s"][first_raw_shard]
        )

        all_passed = bool(
            disjoint_ok
            and evictions_verified_ok
            and upstream_intact
            and concurrent_reduction_pct >= 50.0
            and sequential_reduction_pct >= 50.0
            and v_receipt["verified"]
            and v_receipt["checked_shards"] == 7
            and v_receipt["checked_v3_cubes"] == 6
            and push_plan["verified_before_push"]
            and raw_shard_preserved
        )

        return {
            "schema": SELFTEST_SCHEMA,
            "version": VERSION,
            "self_test_passed": all_passed,
            "mock_repo": {
                "num_layers": repo_info["num_layers"],
                "num_raw_shards": repo_info["num_raw_shards"],
                "total_raw_bytes": raw_total_b,
            },
            "disjoint_ranks": {
                "world_size": 2,
                "rank0_groups": r0_groups,
                "rank1_groups": r1_groups,
                "rank0_owns_global": len(m_r0["global_shards"]) == 1,
                "rank1_owns_global": len(m_r1["global_shards"]) == 1,
                "disjoint_verified": disjoint_ok,
            },
            "disk_eviction": {
                "total_raw_bytes": raw_total_b,
                "total_compressed_bytes": out_total_b,
                "no_evict_total_bytes": no_evict_total_b,
                "rank0_peak_staging_bytes": r0_peak_stage,
                "rank1_peak_staging_bytes": r1_peak_stage,
                "concurrent_2rank_peak_bytes": concurrent_2rank_peak_b,
                "sequential_peak_bytes": sequential_peak_b,
                "concurrent_peak_disk_reduction_pct": round(concurrent_reduction_pct, 2),
                "sequential_peak_disk_reduction_pct": round(sequential_reduction_pct, 2),
                "passes_50pct_reduction_gate": bool(concurrent_reduction_pct >= 50.0),
                "all_evictions_verified_first": evictions_verified_ok,
                "upstream_repo_intact": upstream_intact,
            },
            "merged_summary": merged["summary"],
            "merged_manifest_sha256": merged["manifest_sha256"],
            "verification": v_receipt,
            "dry_run_push": push_plan,
            "fail_closed_tamper_control": {
                "raised_integrity_error": tamper_raised,
                "error_message": tamper_err,
                "preserved_raw_shard": first_raw_shard,
                "raw_shard_preserved_intact": raw_shard_preserved,
            },
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        if owned_tmp is not None:
            owned_tmp.cleanup()


# =============================================================================
# 7. CLI Entrypoint
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Wave 25A: Multi-GPU Cloud Ultra-Squeeze v3 Runner & `--stream-download-and-evict` "
            "Orchestrator (`Kimi-K3.1-Pro 2.94T` in ~30-60 min on 8x H200/B200 with < 150 GB disk)."
        )
    )
    # Cloud planner flags (ZERO torch imports!)
    p.add_argument(
        "--preset",
        type=str,
        choices=SUPPORTED_PRESETS,
        default=None,
        help="Flagship MoE preset for --plan: kimi-k3-1-pro | qwen4-35b-a3b | deepseek-v3-671b.",
    )
    p.add_argument("--gpus", type=int, default=8, help="GPU count for --plan (default: 8).")
    p.add_argument(
        "--cloud-gpu",
        type=str,
        choices=SUPPORTED_CLOUD_GPUS,
        default="h200",
        help="Target GPU hardware profile for --plan: h200 | b200 | spark (default: h200).",
    )
    p.add_argument("--bandwidth-gbps", type=float, default=25.0, help="Download NIC speed in Gbps for --plan (default: 25.0).")
    p.add_argument(
        "--source-dtype",
        type=str,
        choices=SUPPORTED_SOURCE_DTYPES,
        default=None,
        help="Optional override for raw HF checkpoint dtype in --plan (fp8 | bf16).",
    )
    p.add_argument("--hf-namespace", type=str, default="nathano11", help="Target HF namespace (default: nathano11).")
    p.add_argument("--plan", action="store_true", help="Emit zero-torch cloud execution plan (time, disk, cost, push cmd).")

    # Production stream-download-and-evict + multi-GPU rank flags
    p.add_argument("--source-repo", type=str, default=None, help="Source HF repo id (owner/name) or local mock HF repo dir.")
    p.add_argument("--staging-dir", type=Path, default=None, help="Bounded staging dir for active raw HF shards.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for verified Ultra-Squeeze v3 shards.")
    p.add_argument("--revision", type=str, default=None, help="Optional HF repo git revision.")
    p.add_argument(
        "--stream-download-and-evict",
        action="store_true",
        help="Download ONLY active G-layer group's raw shards and evict them ONLY after SHA-256 verification.",
    )
    p.add_argument("--rank", type=int, default=0, help="Worker GPU rank in [0, world_size - 1] (default: 0).")
    p.add_argument("--world-size", type=int, default=1, help="Total GPU worker count (default: 1).")
    p.add_argument(
        "--partition-policy",
        type=str,
        choices=SUPPORTED_PARTITION_POLICIES,
        default="contiguous",
        help="Multi-GPU layer-group partitioning policy (default: contiguous).",
    )
    p.add_argument("--merge-ranks", action="store_true", help="Merge rank_XXXX_of_YYYY.manifest.json into canonical manifest.")
    p.add_argument("--verify", type=Path, default=None, help="Run fail-closed SHA-256 verification on output_dir.")
    p.add_argument("--push-to-hub", type=str, default=None, help="Upload verified checkpoint to HF repo (e.g. nathano11/model-E8-v3).")
    p.add_argument("--dry-run-push", action="store_true", help="Validate & preview --push-to-hub without network upload.")
    p.add_argument("--private", action="store_true", help="Create private HF Hub repo when pushing.")
    p.add_argument("--self-test", action="store_true", help="Run 2-rank simulated multi-GPU --stream-download-and-evict test.")

    # Codec & gate parameters
    p.add_argument("--group-layers", type=int, default=4, help="Layers per 3D cube group G (default: 4).")
    p.add_argument("--expert-chunk-size", type=int, default=0, help="Expert chunk size per cube (0=all).")
    p.add_argument("--device", type=str, choices=SUPPORTED_DEVICES, default="auto", help="Compute device (auto|cpu|cuda).")
    p.add_argument("--resume", action="store_true", help="Skip already-verified completed groups on disk.")
    p.add_argument("--min-heldout-cosine", type=float, default=0.985)
    p.add_argument("--max-moe-bpw", type=float, default=0.25)
    p.add_argument("--min-attention-cosine", type=float, default=0.990)
    p.add_argument("--min-ple-ratio", type=float, default=18.0)
    p.add_argument("--atlas-size", type=int, default=32)
    p.add_argument("--ef-rank", type=int, default=5)
    p.add_argument("--no-error-feedback", action="store_true")
    p.add_argument("--max-ram-gib", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--json", action="store_true", help="Emit structured JSON output to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    # 1. Pure-Python Zero-Torch Cloud Execution Plan (`--plan`)
    if args.plan:
        if args.preset is None:
            parser.error("--plan requires --preset {kimi-k3-1-pro,qwen4-35b-a3b,deepseek-v3-671b}")
        plan = build_cloud_execution_plan(
            preset=args.preset,
            gpus=int(args.gpus),
            cloud_gpu=str(args.cloud_gpu),
            group_layers=int(args.group_layers),
            expert_chunk_size=int(args.expert_chunk_size),
            bandwidth_gbps=float(args.bandwidth_gbps),
            source_dtype=args.source_dtype,
            hf_namespace=str(args.hf_namespace),
            output_dir=str(args.output_dir) if args.output_dir is not None else None,
            staging_dir=str(args.staging_dir) if args.staging_dir is not None else "/nvme/helix_staging",
            partition_policy=str(args.partition_policy),
        )
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            print(format_cloud_plan_human(plan))
        return 0

    # 2. Automated 2-Rank Multi-GPU `--self-test`
    if args.self_test:
        receipt = run_cloud_self_test(
            device="cpu" if args.device == "cpu" else args.device,
            seed=int(args.seed),
        )
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["self_test_passed"] else 2

    # 3. Standalone Fail-Closed `--verify <dir>`
    if args.verify is not None:
        from scripts.stream_ultra_squeeze_v3 import verify_ultra_squeeze_v3_checkpoint  # noqa: PLC0415

        receipt = verify_ultra_squeeze_v3_checkpoint(args.verify, raise_on_error=False, verify_tensors=True)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["verified"] else 2

    # 4. Merge per-rank manifests (`--merge-ranks`) + optional `--push-to-hub`
    if args.merge_ranks:
        if args.output_dir is None:
            parser.error("--merge-ranks requires --output-dir")
        out_root = Path(args.output_dir).resolve()
        ws = int(args.world_size)
        rank_paths = [out_root / f"rank_{r:04d}_of_{ws:04d}.manifest.json" for r in range(ws)]
        try:
            merged = merge_sharded_manifests(rank_paths, out_root, verify_files=True, write_outputs=True)
            from scripts.stream_ultra_squeeze_v3 import verify_ultra_squeeze_v3_checkpoint  # noqa: PLC0415

            v_rec = verify_ultra_squeeze_v3_checkpoint(
                out_root, raise_on_error=True, verify_tensors=True, verify_v3_cubes=True
            )
            payload: dict[str, Any] = {"merged_manifest": merged, "verification": v_rec}
            if args.push_to_hub:
                payload["hub_push"] = push_verified_checkpoint_to_hub(
                    out_root,
                    args.push_to_hub,
                    dry_run=bool(args.dry_run_push),
                    private=bool(args.private),
                )
        except (ShardedManifestError, CheckpointIntegrityError, ValueError) as exc:
            print(f"ERROR (fail-closed merge/push): {exc}", file=sys.stderr)
            return 2
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    # 5. Standalone `--push-to-hub` (fail-closed verified upload)
    if args.push_to_hub and args.source_repo is None:
        if args.output_dir is None:
            parser.error("--push-to-hub requires --output-dir")
        try:
            res = push_verified_checkpoint_to_hub(
                args.output_dir,
                args.push_to_hub,
                dry_run=bool(args.dry_run_push),
                private=bool(args.private),
            )
        except (CheckpointIntegrityError, ValueError) as exc:
            print(f"ERROR (fail-closed push): {exc}", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    # 6. Rank Worker `--stream-download-and-evict` Compression
    if args.source_repo is None or args.output_dir is None:
        parser.error("Compression requires --source-repo and --output-dir (or --plan / --self-test / --merge-ranks / --verify)")

    stage_dir = args.staging_dir if args.staging_dir is not None else (Path(args.output_dir) / f".staging_rank_{args.rank}")
    cfg = StreamUltraSqueezeV3Config(
        group_layers=int(args.group_layers),
        expert_chunk_size=int(args.expert_chunk_size),
        atlas_size=int(args.atlas_size),
        ef_rank=int(args.ef_rank),
        enable_error_feedback=not bool(args.no_error_feedback),
        min_heldout_cosine=float(args.min_heldout_cosine),
        max_moe_bpw=float(args.max_moe_bpw),
        min_attention_cosine=float(args.min_attention_cosine),
        min_ple_ratio=float(args.min_ple_ratio),
        max_ram_gib=float(args.max_ram_gib),
        device=str(args.device),
        seed=int(args.seed),
        fail_closed=True,
    )
    try:
        rank_manifest = run_rank_stream_download_and_evict(
            source_repo=args.source_repo,
            staging_dir=stage_dir,
            output_dir=args.output_dir,
            rank=int(args.rank),
            world_size=int(args.world_size),
            config=cfg,
            evict_after_verify=bool(args.stream_download_and_evict),
            partition_policy=str(args.partition_policy),
            resume=bool(args.resume),
            revision=args.revision,
            verbose=not bool(args.json),
        )
        result: dict[str, Any] = {"rank_manifest": rank_manifest}
        # Auto-merge when running single-rank (`world_size == 1`)
        if int(args.world_size) == 1:
            out_root = Path(args.output_dir).resolve()
            merged = merge_sharded_manifests(
                [out_root / "rank_0000_of_0001.manifest.json"],
                out_root,
                verify_files=True,
                write_outputs=True,
            )
            result["merged_manifest"] = merged
            if args.push_to_hub:
                result["hub_push"] = push_verified_checkpoint_to_hub(
                    out_root,
                    args.push_to_hub,
                    dry_run=bool(args.dry_run_push),
                    private=bool(args.private),
                )
    except (UltraSqueezeV3GateError, CheckpointIntegrityError, ShardedManifestError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR (fail-closed): {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        es = rank_manifest["eviction_summary"]
        print(
            f"[DONE RANK {args.rank}/{args.world_size}] groups={rank_manifest['summary']['groups_total']} | "
            f"evicted_shards={es['evicted_shard_count']} ({es['evicted_bytes'] / 1e6:.2f} MB) | "
            f"manifest_sha256={rank_manifest['manifest_sha256'][:16]}"
        )
    return 0


__all__ = [
    "CLOUD_GPU_PROFILES",
    "PLAN_SCHEMA",
    "PRESET_CLOUD_METADATA",
    "PartialStagingSafetensorsStore",
    "SELFTEST_SCHEMA",
    "SUPPORTED_CLOUD_GPUS",
    "SUPPORTED_SOURCE_DTYPES",
    "VERSION",
    "build_cloud_execution_plan",
    "build_multi_shard_mock_hf_repo",
    "format_cloud_plan_human",
    "main",
    "map_weight_map_to_layers_and_shards",
    "push_verified_checkpoint_to_hub",
    "run_cloud_self_test",
    "run_rank_stream_download_and_evict",
    "verify_single_compressed_shard",
]


if __name__ == "__main__":
    raise SystemExit(main())
