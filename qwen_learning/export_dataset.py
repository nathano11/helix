"""Export the verified learning records as a fine-tuning-ready JSONL
dataset: every record is a harness-proven fact (a measured study win, a
champion chain, a learned discriminant order), never a guess.

The model that consumes this learns to make the choices the harness has
already verified - the same informed-guess-to-proof loop, applied to the
LLM itself.
"""
from __future__ import annotations

import json
from pathlib import Path

VERSION = "verified-dataset-v1"


def export_dataset(state_path: Path) -> dict:
    """Read the verified reports and write dataset.jsonl."""
    records = []
    contribution_path = state_path / "contribution.json"
    if contribution_path.is_file():
        report = json.loads(contribution_path.read_text(encoding="utf-8"))
        for row in report.get("rows", []):
            if row.get("winner"):
                records.append({
                    "task": "choose_strategy",
                    "input": {"n": row.get("n"), "bucket": row.get("bucket"),
                              "features": row.get("features")},
                    "target": {"strategy": row["winner"],
                               "evaluations": row.get("winner_evaluations")},
                    "verification": "independent_receipt",
                })
    chains_path = state_path / "chains.json"
    if chains_path.is_file():
        report = json.loads(chains_path.read_text(encoding="utf-8"))
        for bucket, entry in report.get("buckets", {}).items():
            if isinstance(entry, dict) and entry.get("chain"):
                records.append({
                    "task": "choose_chain",
                    "input": {"bucket": bucket},
                    "target": {"chain": entry["chain"],
                               "evaluations": entry.get("evaluations")},
                    "verification": "independent_receipt",
                })
    ecpp_path = state_path / "ecpp-discriminant-order.json"
    if ecpp_path.is_file():
        report = json.loads(ecpp_path.read_text(encoding="utf-8"))
        if report.get("order"):
            records.append({
                "task": "choose_discriminant_order",
                "input": {"size_class": "measured"},
                "target": {"order": report["order"], "counts": report.get("counts")},
                "verification": "first_hit_measurement",
            })
    target = state_path / "dataset.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    return {"version": VERSION, "records": len(records), "path": str(target)}
