#!/usr/bin/env python3
"""Prime the DGX Spark 128 GB 1M-Context Single-Model Omni-Brain & Omni-Ready HELIX Harness (0% GPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.omni_harness import (
    OmniAttachment,
    OmniHarnessOrchestrator,
    OmniTurnRequest,
    omni_harness_tools_schema,
)
from qwen_learning.spark_omni_brain import compile_spark_omni_manifest


def main() -> int:
    state_dir = Path("state")
    manifest_rep = compile_spark_omni_manifest(state_dir, default_profile="spark_balanced_1m")

    # Export standalone OpenAI-compatible Omni Tool Registry for immediate harness mounting
    tools_path = state_dir / "spark-omni" / "omni_tools.json"
    tools_path.write_text(json.dumps(omni_harness_tools_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    orch = OmniHarnessOrchestrator(state_dir)
    status = orch.status()

    # Exercise all 6 modalities through OmniHarnessOrchestrator.plan_turn() (< 1 ms each, 0% GPU!)
    probes = [
        OmniTurnRequest(
            prompt="Analyze this 1M-token codebase and fix the bug in our Python interval merger.",
            context_tokens_used=950_000,
            spark_profile="spark_balanced_1m",
        ),
        OmniTurnRequest(
            prompt="Inspect this image, generate a 1024px photorealistic edit, and reconstruct a textured 3D GLB mesh.",
            attachments=[OmniAttachment(kind="image", uri="https://example.invalid/sample.png")],
            context_tokens_used=32_768,
            spark_profile="spark_full_omni_video_1m",
        ),
        OmniTurnRequest(
            prompt="Narrate this summary with voice TTS and compose an ambient 96 BPM music soundtrack.",
            attachments=[OmniAttachment(kind="audio", uri="clip.wav", metadata={"duration_s": 8.0})],
            context_tokens_used=16_384,
            spark_profile="spark_balanced_1m",
        ),
        OmniTurnRequest(
            prompt="Factor this 195-bit semiprime using Kleinjung non-monic GNFS and certify factors with 2048-bit Fast-ECPP.",
            attachments=[OmniAttachment(kind="math_exact", uri="50216813883093446110686315385661331328818843555712276103167")],
            context_tokens_used=8_192,
            spark_profile="spark_max_precision_q6k_1m",
        ),
    ]

    plan_summaries = []
    for req in probes:
        plan = orch.plan_turn(req)
        plan_summaries.append({
            "prompt": req.prompt[:64],
            "active_modalities": plan["active_modalities"],
            "moe_primary_domain": plan["moe_routing"]["primary_domain"],
            "moe_steering_shape": plan["moe_routing"].get("steering_shape"),
            "surgeons_fired": sorted(plan["surgeon_controls"].keys()),
            "spark_profile": plan["spark_1m_budget"]["profile"],
            "total_gb": plan["spark_1m_budget"]["total_resident_gb"],
            "ctx_1m_gb": plan["spark_1m_budget"]["context_memory_gb"],
            "plan_latency_us": plan["plan_latency_us"],
        })

    out = {
        "manifest": manifest_rep,
        "tools_path": str(tools_path),
        "omni_harness_status": status,
        "six_modality_dry_run": plan_summaries,
    }
    receipt_p = state_dir / "spark-omni" / "prime_receipt.json"
    receipt_p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
