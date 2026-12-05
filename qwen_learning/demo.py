"""Fixed offline experiment; no Qwen calls and no native weight changes."""

import json
from pathlib import Path

from .workflow import Workflow


def make_job(targets):
    return {"kind": "bounded_integer_minimization",
            "problem": {"objective": "sum_squared_distance", "targets": targets},
            "domain": {"x_min": 0, "x_max": 20},
            "budget": {"max_evaluations": 21, "timeout_ms": 1000},
            "verify": "independent_integer_enumeration"}


def run_demo(directory):
    directory = Path(directory)
    if (directory / "learner").exists():
        raise ValueError("Demo needs a fresh state directory to preserve prior learned state")
    work = Workflow(directory)
    before = work.learner.snapshot()
    examples = [[2, 7, 8], [1, 5, 9], [3, 6, 10], [0, 2, 13]]
    rows = []
    for targets in examples:
        rows.append(work.run_job(make_job(targets)))
    heldout = work.run_job(make_job([4, 8, 12]), learn=False)
    summary = {"experiment": "offline fixed exact-math strategy-learning demo",
               "native_weights_changed": False, "model_called": False,
               "before": before, "training": rows, "after": work.learner.snapshot(),
               "heldout": heldout,
               "limitations": ["Evaluation counts are work units, not GPU token speed.",
                               "This demonstrates task-strategy learning, not language-model training.",
                               "No WSL model access was needed for this experiment."]}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "demo.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary
