"""Tests for the recursive self-improvement controller (meta + branching)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from qwen_learning.self_improve import DOMAINS, HARD_BOUNDS, run_cycle, status


class TestSelfImprove(unittest.TestCase):
    def test_cycle_keeps_explore_and_hold_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            result = run_cycle(Path(td))
            self.assertTrue(result["ok"])
            cycle = result["cycle"]
            self.assertEqual(set(cycle["domain_modes"]), set(DOMAINS))
            self.assertEqual(cycle["domain_modes"]["security"], "hold")
            self.assertTrue(any(mode == "explore" for mode in cycle["domain_modes"].values()))
            self.assertGreater(len(cycle["branches"]), 0)
            for key, (lo, hi) in HARD_BOUNDS.items():
                self.assertGreaterEqual(result["spec"]["meta"][key], lo)
                self.assertLessEqual(result["spec"]["meta"][key], hi)
            branch_dir = Path(td) / "self-improve" / "branches"
            self.assertTrue(branch_dir.is_dir())
            self.assertTrue(any(branch_dir.rglob("*.json")))

    def test_cycles_append_ledger_and_engine_version(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run_cycle(Path(td))
            second = run_cycle(Path(td))
            self.assertEqual(second["spec"]["cycles"], 2)
            ledger = Path(td) / "self-improve" / "ledger.jsonl"
            lines = [line for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertIn(second["cycle"]["engine"]["fingerprint"],
                          second["spec"]["engine_versions"])
            st = status(Path(td))
            self.assertEqual(st["engine"], "helix-self-improve-v1")


if __name__ == "__main__":
    unittest.main()
