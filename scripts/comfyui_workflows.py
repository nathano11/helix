#!/usr/bin/env python3
"""Install HELIX-owned ComfyUI workflow/style/music presets into the state store.

Workflow JSON lives in the repo under deploy/comfyui/workflows/ (versioned) and
is installed through the HELIX bridge (qwen_learning.comfyui.save_workflow) so
validation, atomic writes and the [a-z0-9_-] naming contract are the same ones
the agent tool and /api/comfyui use.

    python3 scripts/comfyui_workflows.py --state ~/helix-state
    python3 scripts/comfyui_workflows.py --state ~/helix-state --list
    python3 scripts/comfyui_workflows.py --state ~/helix-state --source deploy/comfyui/workflows

Exit codes: 0 = installed/listed, 1 = at least one preset failed validation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def bridge(state_dir: Path):
    sys.path.insert(0, str(REPO_ROOT))
    from qwen_learning import comfyui  # noqa: PLC0415 - lazy so --help works anywhere
    return comfyui


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default=os.environ.get("HELIX_STATE", str(Path.home() / "helix-state")))
    parser.add_argument("--source", default=str(REPO_ROOT / "deploy" / "comfyui" / "workflows"))
    parser.add_argument("--list", action="store_true", help="list what is installed instead of installing")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    state = Path(args.state).expanduser()
    comfyui = bridge(state)

    if args.list:
        print(json.dumps(comfyui.list_workflows(state), indent=2))
        return 0

    source = Path(args.source).expanduser()
    if not source.is_dir():
        print(json.dumps({"error": "workflow source directory missing", "source": str(source)}))
        return 1
    installed, failed = [], []
    for path in sorted(source.glob("*.json")):
        name = path.stem
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            result = comfyui.save_workflow(state, name, payload)
            installed.append(result)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            failed.append({"name": name, "error": str(exc)[:400]})
    receipt = {"state": str(state), "source": str(source),
               "installed": installed, "failed": failed,
               "count": len(installed)}
    print(json.dumps(receipt, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
