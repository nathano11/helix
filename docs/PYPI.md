# Publishing HELIX to PyPI

Status: the package BUILDS AND PASSES ALL PRE-PUBLISH CHECKS. The only
remaining step is the owner's PyPI token - marked OWNER ACTION below.

## Verified 2026-12-05 (fresh builds, evidence recorded)

- `python -m build` produced both artifacts cleanly:
  - helix_qwen_harness-2.1.0-py3-none-any.whl (341,030 bytes)
  - helix_qwen_harness-2.1.0.tar.gz (441,311 bytes)
- Wheel contents: 87 files = 80 Python modules + ui.html +
  geometry_ui.html + entry_points + METADATA (Name helix-qwen-harness,
  Version 2.1.0 == qwen_learning.arms.VERSION).
- sdist contains the full source tree: pyproject, README, qwen_learning
  (incl. vendor/), tests/, docs/, examples/.
- `twine check dist/*` -> both artifacts PASSED.
- Throwaway-venv smoke: installed the wheel with --no-deps and
  `helix --help` printed the full argparse help;
  `import qwen_learning, qwen_learning.arms` works with ZERO
  dependencies installed (all heavy imports are guarded),
  arms.VERSION == 2.1.0.

## Runbook

```powershell
cd C:\code\HELIX-v0.3
python -m pip install build twine      # once
python -m build                        # -> dist/*.whl + dist/*.tar.gz
python -m twine check dist/*
python -m twine upload dist/*          # OWNER ACTION: needs the PyPI token
```

On Linux/macOS the same commands work unchanged (the build is
platform-independent: py3-none-any).

## OWNER ACTION - the one thing the harness cannot do for you

`twine upload` needs PyPI credentials. Create a token at
https://pypi.org/manage/account/token/ (scope: upload to project
helix-qwen-harness), then either:

1. `python -m twine upload -u __token__ -p pypi-... dist/*`, or
2. store it in ~/.pypirc once:

```
[pypi]
username = __token__
password = pypi-...
```

The token is NEVER committed; nothing in this repo ever reads it.

## CI publishing (sketch, UNTESTED)

GitHub trusted publishing is the zero-token path for later: publish
from a tag with PyPI as the trusted publisher -
https://docs.pypi.org/trusted-publishers/using-a-publisher/. Sketch:

```yaml
on:
  push:
    tags: ['v*']
permissions:
  id-token: write
steps:
  - uses: actions/checkout@v4
  - uses: actions/setup-python@v5
    with: { python-version: '3.12' }
  - run: python -m pip install build
  - run: python -m build
  - uses: pypa/gh-action-pypi-publish@release/v1
```

Marked UNTESTED: it has not been run against PyPI. The local build+
check steps above ARE the tested path.

## Version bumps

Before each publish: update version in BOTH pyproject.toml and
qwen_learning/arms.py (they must match - the wheel metadata is built
from pyproject). NOTE: qwen_learning/__init__.py.__version__ still
reads 0.2.0 - stale; make it mirror arms.VERSION or delete it to
avoid confusion.

## Hygiene

The build leaves helix_qwen_harness.egg-info/ and build/ in the repo
root; both are gitignored. Delete them after building (done).
