"""Package the independently checked geometry release without replacing 0.2."""
from pathlib import Path
import hashlib
import json
import zipfile

from qwen_learning.evaluation import source_identity

root = Path(__file__).resolve().parent
evidence = root / "runs" / "geometry-evaluation-v1"
tests = json.loads((evidence / "unit-checks.json").read_text(encoding="utf-8"))
study = json.loads((evidence / "report.json").read_text(encoding="utf-8"))
freeze = json.loads((evidence / "freeze.json").read_text(encoding="utf-8"))
protocol = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))
started = json.loads((evidence / "started.json").read_text(encoding="utf-8"))
def verified_hash(value, field):
    payload = dict(value)
    digest = payload.pop(field)
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if actual != digest:
        raise SystemExit(f"Evidence identity mismatch: {field}")
    return digest
protocol_hash = verified_hash(protocol, "manifest_sha256")
freeze_hash = verified_hash(freeze, "freeze_sha256")
current = source_identity()
if not (tests["status"] == "passed" and tests["source_sha256"] == current
        and tests["tests_passed"] > 0
        and study["status"] == "passed" and study["source_unchanged"]
        and freeze["source_sha256"] == current and study["source_sha256"] == current
        and freeze["manifest_sha256"] == protocol_hash
        and study["manifest_sha256"] == protocol_hash
        and study["freeze_sha256"] == freeze_hash
        and started == {"manifest_sha256": protocol_hash, "freeze_sha256": freeze_hash, "holdout_consumed": True}):
    raise SystemExit("Release requires passing tests and unchanged evaluated sources")
if hashlib.sha256((evidence / "tests.log").read_bytes()).hexdigest() != tests["log_sha256"]:
    raise SystemExit("Test log identity mismatch")
files = [root / name for name in (
    "README.md", "DOT_HANDOFF.md", "GEOMETRY_RELEASE_REPORT.md", "GEOMETRY_SOURCE_AUDIT.md", "pyproject.toml",
    "Start-Learning.ps1", "start-learning.sh", "verify_geometry_release.py", "package_geometry_release.py")]
for folder in (root / "qwen_learning", root / "tests", root / "examples", evidence):
    files.extend(sorted(path for path in folder.rglob("*")
                        if path.is_file() and path.suffix in {".py", ".json", ".html", ".md", ".log"}))
files.append(root / "runs" / "factor-stress.json")
manifest = {"version": "0.3.0", "tests_passed": tests["tests_passed"], "tests_skipped": tests["skipped"],
            "geometry_study_status": study["status"],
            "learned_residue_gain_demonstrated": study["gain_demonstrated"],
            "native_qwen_weights_changed": False, "gpu_measured": False,
            "files": {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in files}}
target = root / "HELIX-Geometry-Learning-v0.3.zip"
prefix = "HELIX-Geometry-Learning/"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path, prefix + path.relative_to(root).as_posix())
    archive.writestr(prefix + "RELEASE.json", json.dumps(manifest, indent=2))
with zipfile.ZipFile(target) as archive:
    assert archive.testzip() is None
    for name, digest in manifest["files"].items():
        assert hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
print(json.dumps({"path": str(target), "bytes": target.stat().st_size, "files": len(files)+1,
                  "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}))
