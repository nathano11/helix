"""Curriculum study tests: bucketing, windowed ordering, and an honest
simulation-only winner with deterministic assertions."""
import tempfile
import unittest
from pathlib import Path

from qwen_learning.curriculum import band, order_curriculum, study


def _factor_job(n):
    return {"kind": "integer_factorization", "problem": {"n": n}}


class CurriculumTests(unittest.TestCase):
    def test_band_buckets_by_difficulty(self):
        self.assertEqual(band(_factor_job(100)), "bits:<=32")
        self.assertEqual(band(_factor_job(2**40)), "bits:33-64")
        self.assertEqual(band(_factor_job(2**70)), "bits:65-96")
        self.assertEqual(band(_factor_job(2**100)), "bits:97-128")
        self.assertEqual(band(_factor_job(2**200)), "bits:>128")
        self.assertEqual(
            band({"kind": "bounded_integer_minimization",
                  "domain": {"x_min": 0, "x_max": 20}}), "size:small")
        self.assertEqual(
            band({"kind": "numeric_pattern_fit",
                  "problem": {"training": [1] * 40}}), "samples:large")
        self.assertEqual(band({"kind": "sat"}), "kind:sat")
        self.assertEqual(band("not a job"), "kind:invalid")

    def test_order_curriculum_is_a_stable_windowed_sort(self):
        jobs = [_factor_job(2**bits) for bits in (100, 40, 70, 40, 20, 200, 80, 50)]
        ordered = order_curriculum(jobs, window=3)
        self.assertEqual(len(ordered), len(jobs))
        self.assertEqual(sorted(ordered, key=id), sorted(jobs, key=id))
        bands = [band(j) for j in ordered]
        for start in range(0, len(bands), 3):
            window_bands = bands[start:start + 3]
            if len(window_bands) > 1:
                # The window's hardest job leads; the rest stay sorted.
                self.assertEqual(window_bands[0], max(window_bands))
                self.assertEqual(window_bands[1:], sorted(window_bands[1:]))

    def test_order_curriculum_validates(self):
        with self.assertRaises(ValueError):
            order_curriculum("not a list")
        with self.assertRaises(ValueError):
            order_curriculum([], window=0)

    def test_study_reports_consistent_winner_and_persists(self):
        # The curriculum window leads with its hardest job (the interleave
        # spike), so with learn = (easy AND 1 <= order < 4) the curriculum
        # half wins exactly its easy jobs at orders 1-3 while the random
        # half can only match or lose - the winner is curriculum or tie,
        # NEVER random, for every seed.
        jobs = []
        for _ in range(6):
            jobs.append(_factor_job(2**10))   # easy
            jobs.append(_factor_job(2**200))  # hard
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for seed in range(20):
                report = study(tmp, jobs, learn=lambda job, order: (
                    band(job) == "bits:<=32" and 1 <= order < 4), seed=seed)
                self.assertIn(report["winner"], {"curriculum", "tie"})
                if report["winner"] == "curriculum":
                    self.assertGreater(report["curriculum_wins"], report["random_wins"])
                else:
                    self.assertEqual(report["curriculum_wins"], report["random_wins"])
                self.assertLessEqual(report["curriculum_wins"], 3)
                self.assertEqual(len(report["curriculum_curve"]), 6)
                results.append(report)
            self.assertTrue(any(r["winner"] == "curriculum" for r in results))
            self.assertTrue((Path(tmp) / "curriculum-study.json").is_file())
            self.assertEqual(json_load((Path(tmp) / "curriculum-study.json")), results[-1])

    def test_study_insufficient_data_is_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = study(tmp, [_factor_job(10)], learn=lambda job, order: True)
            self.assertEqual(report["winner"], "insufficient")

    def test_study_never_mutates_jobs(self):
        jobs = [_factor_job(2**10), _factor_job(2**200), _factor_job(2**50)]
        snapshot = [dict(j) for j in jobs]
        with tempfile.TemporaryDirectory() as tmp:
            study(tmp, jobs, learn=lambda job, order: True)
        self.assertEqual(jobs, snapshot)


def json_load(path):
    import json
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)



class AdversarialCurriculumTests(unittest.TestCase):
    def test_band_edge_cases_are_honest(self):
        self.assertEqual(band({"kind": "integer_factorization", "problem": {"n": -5}}),
                         "bits:<=32")
        self.assertEqual(band({"kind": "integer_factorization", "problem": {"n": "x"}}),
                         "bits:<=32")
        self.assertEqual(band("not a job"), "kind:invalid")
        self.assertEqual(band({"kind": "mystery"}), "kind:mystery")

    def test_window_validation(self):
        for window in (0, 65, True, "8"):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    order_curriculum([{"kind": "integer_factorization", "problem": {"n": 4}}], window=window)

    def test_study_tie_and_insufficient_are_honest(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [{"kind": "integer_factorization", "problem": {"n": 2**k + 1}} for k in range(4, 14)]
            tie = study(tmp, jobs, learn=lambda job, order: False, seed=0)
            self.assertEqual(tie["winner"], "tie")
            self.assertIn("simulation-only", tie["model"])
            single = study(tmp, [jobs[0]], learn=lambda job, order: True, seed=0)
            self.assertEqual(single["winner"], "insufficient")

    def test_study_overwrites_a_corrupt_persisted_file(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "curriculum-study.json").write_text("{broken")
            jobs = [{"kind": "integer_factorization", "problem": {"n": 2**k + 1}} for k in range(4, 9)]
            study(tmp, jobs, learn=lambda job, order: True, seed=1)
            saved = json.loads((Path(tmp) / "curriculum-study.json").read_text())
            self.assertIn("winner", saved)
            self.assertEqual(saved["winner"], "curriculum")

if __name__ == "__main__":
    unittest.main()
