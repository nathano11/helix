"""Node A -> Node B certified episode transport.

A bundle is a gzipped tar containing:
  episodes.jsonl
  manifest.json   (dataset sha256, counts, schema)
  BUNDLE.json     (bundle schema and file hashes)

Verification is mandatory on Node B: manifest hash, dataset hash, every
certificate, deterministic split membership, duplicate/leak checks. A bundle
that fails verification is never installed.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from . import frontier_episodes

BUNDLE_SCHEMA = "helix-split-brain-bundle-v1"
FILES = ("episodes.jsonl", "manifest.json", "BUNDLE.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_bundle(dataset_path: str | Path, bundle_path: str | Path) -> dict[str, Any]:
    dataset = Path(dataset_path)
    bundle = Path(bundle_path)
    report = frontier_episodes.validate_jsonl(dataset)
    if not report.get("verified"):
        raise ValueError("refusing to bundle an unverified dataset: " + repr(report.get("invalid", [])[:3]))
    manifest = frontier_episodes.dataset_manifest(dataset)
    payload = {"schema": BUNDLE_SCHEMA, "created_at": manifest["created_at"],
               "dataset_sha256": manifest["sha256"], "count": manifest["count"],
               "splits": manifest["splits"], "engines": manifest["engines"],
               "files": {"episodes.jsonl": manifest["sha256"],
                         "manifest.json": hashlib.sha256(
                             (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()).hexdigest()}}
    bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp = bundle.with_suffix(bundle.suffix + ".tmp")
    with tempfile.TemporaryDirectory() as stage:
        stage_path = Path(stage)
        (stage_path / "episodes.jsonl").write_bytes(dataset.read_bytes())
        (stage_path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (stage_path / "BUNDLE.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        with tarfile.open(tmp, "w:gz") as handle:
            for name in FILES:
                handle.add(stage_path / name, arcname=name)
    tmp.replace(bundle)
    return {"path": str(bundle), "bytes": bundle.stat().st_size,
            "sha256": _sha256(bundle), "manifest": manifest, "bundle": payload}


def verify_bundle(bundle_path: str | Path) -> dict[str, Any]:
    bundle = Path(bundle_path)
    if not bundle.is_file():
        raise ValueError("bundle does not exist")
    try:
        with tempfile.TemporaryDirectory() as stage:
            stage_path = Path(stage)
            with tarfile.open(bundle, "r:gz") as handle:
                names = handle.getnames()
                if set(names) != set(FILES):
                    raise ValueError("bundle must contain exactly " + ", ".join(FILES))
                for member in handle.getmembers():
                    if member.name not in FILES or not member.isfile():
                        raise ValueError("unsafe bundle member")
                handle.extractall(stage_path, filter="data")
            payload = json.loads((stage_path / "BUNDLE.json").read_text())
            manifest = json.loads((stage_path / "manifest.json").read_text())
            dataset = stage_path / "episodes.jsonl"
            if payload.get("schema") != BUNDLE_SCHEMA:
                raise ValueError("wrong bundle schema")
            if manifest.get("sha256") != _sha256(dataset):
                raise ValueError("dataset hash does not match manifest")
            if payload.get("dataset_sha256") != manifest.get("sha256"):
                raise ValueError("bundle manifest hash mismatch")
            report = frontier_episodes.validate_jsonl(dataset)
            if not report.get("verified"):
                raise ValueError("dataset failed certificate/split verification")
            if report.get("sha256") != manifest.get("sha256"):
                raise ValueError("validated dataset hash mismatch")
            return {"verified": True, "bundle_sha256": _sha256(bundle),
                    "bundle_bytes": bundle.stat().st_size, "dataset": report,
                    "manifest": manifest}
    except (tarfile.TarError, json.JSONDecodeError) as exc:
        raise ValueError("invalid bundle: " + str(exc)[:160]) from exc


def accept_bundle(bundle_path: str | Path, dataset_dir: str | Path) -> dict[str, Any]:
    """Verify a bundle and atomically install episodes.jsonl + manifest.json."""
    report = verify_bundle(bundle_path)
    target = Path(dataset_dir)
    target.mkdir(parents=True, exist_ok=True)
    episodes = target / "episodes.jsonl"
    manifest_path = target / "manifest.json"
    with tarfile.open(bundle_path, "r:gz") as handle:
        data = handle.extractfile("episodes.jsonl")
        meta = handle.extractfile("manifest.json")
        if data is None or meta is None:
            raise ValueError("bundle missing required files")
        episodes_tmp = episodes.with_suffix(".jsonl.tmp")
        episodes_tmp.write_bytes(data.read())
        episodes_tmp.replace(episodes)
        meta_tmp = manifest_path.with_suffix(".json.tmp")
        meta_tmp.write_bytes(meta.read())
        meta_tmp.replace(manifest_path)
    return {"installed": {"episodes": str(episodes), "manifest": str(manifest_path)},
            "verified": True, "dataset": report["dataset"], "bundle_sha256": report["bundle_sha256"]}
