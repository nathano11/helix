"""Constants study: measured winners, locked defaults, honest phi verdict."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning import arms
from qwen_learning.constants_study import SWEEPS, VERSION, _bench_cases


class ConstantsStudyTests(unittest.TestCase):
    def test_adopted_defaults_match_measured_winners(self):
        # Locked by the study report (state-live/constants.json): a value
        # only changes here when the study measures a real margin.
        self.assertEqual(arms._RHO_BATCH, 64)
        self.assertEqual(arms._PMINUS1_B1_DIVISOR, 8)
        self.assertEqual(arms._FERMAT_PROBES, 64)   # phi candidates lost
        self.assertEqual(arms._PMINUS1_BATCH, 256)  # measured-insensitive
        self.assertEqual(arms._ECM_MAX_CURVES, 8)   # no margin

    def test_sweep_registry_covers_the_tuning_constants(self):
        names = {sweep["name"] for sweep in SWEEPS}
        self.assertEqual(names, {"fermat_probes", "rho_batch", "pminus1_batch",
                                 "pminus1_b1_divisor", "ecm_max_curves",
                                 "ecm_sigma_start", "siqs_threshold",
                                 "smoothness_scheduled", "ecm_b1_divisor",
                                 "siqs_top_b"})
        for sweep in SWEEPS:
            self.assertTrue(hasattr(arms, sweep["constant"]))
            self.assertIn(getattr(arms, sweep["constant"]), sweep["candidates"])

    def test_bench_corpus_is_deterministic(self):
        first = _bench_cases()
        second = _bench_cases()
        self.assertEqual(first, second)
        self.assertGreater(len(first["fermat_probes"]), 0)
        self.assertGreater(len(first["rho_batch"]), 0)
        for n in first["fermat_probes"] + first["rho_batch"]:
            self.assertGreater(n, 4)

    def test_report_shape_round_trip(self):
        report = {"version": VERSION, "arm_version": arms.VERSION,
                  "constants": {"rho_batch": {"default": 64,
                          "candidates": {64: {"wins": 8, "exhausted": 0,
                                               "total_evaluations": 1,
                                               "winning_evaluations": [1]}},
                          "measured_best": 64}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "constants.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["version"], VERSION)
            self.assertEqual(loaded["constants"]["rho_batch"]["measured_best"], 64)


if __name__ == "__main__":
    unittest.main()