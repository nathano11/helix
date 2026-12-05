"""Record final correctness checks and their exact source identities."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import time

from qwen_learning.evaluation import source_identity

ROOT = Path(__file__).resolve().parent
directory = ROOT / "runs" / "geometry-evaluation-v1"
before = source_identity()
started = time.perf_counter()
result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                        cwd=ROOT, capture_output=True, text=True)
log = result.stdout + result.stderr
directory.mkdir(parents=True, exist_ok=True)
(directory / "tests.log").write_text(log, encoding="utf-8")
match = re.search(r"Ran (\d+) tests", log)
count = int(match.group(1)) if match else 0
skip = re.search(r"OK \(skipped=(\d+)\)", log)
skipped = int(skip.group(1)) if skip else 0
report = {"status": "passed" if result.returncode == 0 and count > 0 and before == source_identity() else "failed",
          "test_count": count, "skipped": skipped, "tests_passed": count-skipped,
          "source_sha256": before, "source_unchanged": before == source_identity(),
          "elapsed_ms": (time.perf_counter()-started)*1000, "python": sys.version,
          "log_sha256": hashlib.sha256((directory / "tests.log").read_bytes()).hexdigest()}
(directory / "unit-checks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({key: value for key, value in report.items() if key != "source_sha256"}, indent=2))
if report["status"] != "passed":
    print(log[-6000:])
    raise SystemExit(1)
