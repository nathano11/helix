"""Contribution study: honest measurement, exact verification, priors."""
import json
import tempfile
import unittest
from pathlib import Path

from qwen_learning.contribution import (STUDY_STRATEGIES, bucket_key,
                                        detect_features, load_priors, run_study,
                                        study_cases)


class ContributionTests(unittest.TestCase):
    def test_detect_features_flags_powers_and_fermat_close(self):
        features = detect_features(6 ** 10)
        self.assertTrue(features["power"])
        self.assertEqual(features["bit8"], 32)  # 6^10 ~ 2^25.85 -> bucket 32
        self.assertEqual(bucket_key(features), "32|p1|f0")
        close = 16777259 ** 2 - 1021 ** 2  # b ~ 2^10, delta tiny vs n >> 24
        features = detect_features(close)
        self.assertTrue(features["fermat"])
        generic = 104729 * 1299709
        features = detect_features(generic)
        self.assertFalse(features["power"])
        self.assertFalse(features["fermat"])
        self.assertEqual(features["bit8"], 40)

    def test_study_cases_deterministic_and_varied(self):
        first = study_cases(28, seed=7)
        second = study_cases(28, seed=7)
        self.assertEqual(first, second)
        labels = {label for _, label in first}
        self.assertIn("semiprime", labels)
        self.assertIn("fermat_close", labels)
        self.assertIn("small_factors", labels)
        self.assertIn("pminus1_large_prime", labels)
        self.assertIn("pplus1_smooth", labels)
        for n, _label in first:
            self.assertGreater(n, 2)

    def test_run_study_attributes_verified_winners_only(self):
        report = run_study(cases=4, seed=3, max_evaluations=50_000, timeout_ms=10_000)
        self.assertEqual(report["study"]["version"], "contribution-v1")
        self.assertEqual(len(report["rows"]), 4)
        winners = 0
        for row in report["rows"]:
            winner = row["winner"]
            if winner:
                winners += 1
                self.assertIn(winner, STUDY_STRATEGIES)
                # Winners only ever come from receipts the dispatch checker
                # verified; the study itself never reinterprets a run.
                attempts = {a["strategy"]: a for a in row["attempts"]}
                self.assertEqual(attempts[winner]["status"], "verified")
                self.assertGreater(row["winner_evaluations"], 0)
        self.assertGreaterEqual(winners, 1)
        total_runs = sum(c["runs"] for c in report["contribution"].values())
        self.assertEqual(total_runs, 4 * len(STUDY_STRATEGIES))

    def test_parallel_study_matches_serial_exactly(self):
        # Logical outcomes (status and winner per case) are deterministic;
        # per-arm evaluation counts are process-local because the
        # compact/residue arms charge their module-level cache construction
        # to the first in-process user, and elapsed_ms is wall clock.
        def logical(rows):
            return [{"n": row["n"], "bucket": row["bucket"],
                     "winner": row["winner"],
                     "attempts": [(attempt["strategy"], attempt["status"])
                                    for attempt in row["attempts"]]}
                    for row in rows]
        serial = run_study(cases=4, seed=3, max_evaluations=50_000,
                           timeout_ms=10_000, workers=1)
        parallel = run_study(cases=4, seed=3, max_evaluations=50_000,
                             timeout_ms=10_000, workers=2)
        self.assertEqual(logical(serial["rows"]), logical(parallel["rows"]))

    def test_report_round_trip_and_priors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            report = run_study(cases=4, seed=5, max_evaluations=50_000,
                               timeout_ms=10_000, output=str(path))
            self.assertTrue(path.exists())
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["study"]["cases"], 4)
            priors = load_priors(str(path))
            self.assertTrue(all(type(k) is str and type(v) is str
                                for k, v in priors.items()))
            self.assertIn("buckets", data)
            self.assertIn("contribution", data)
            self.assertIsNotNone(report["written_to"])

    def test_organism_priors_prefer_bucket_winner(self):
        from qwen_learning.organism import OrganismRunner
        n = 10007 * 10009
        key = bucket_key(detect_features(n))
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 200_000, "timeout_ms": 5_000},
               "verify": "independent_prime_product"}
        with tempfile.TemporaryDirectory() as tmp:
            runner = OrganismRunner(Path(tmp))
            report = runner.run(job, generations=2, branching=1, max_nodes=4, seed=0,
                                timeout_ms=60_000, workers=1, priors={key: "rho_wheel"})
            newcomers = [node for node in report["nodes"]
                         if node.get("origin") == "newcomer"]
            self.assertTrue(newcomers)
            self.assertEqual(newcomers[0]["strategy"], "rho_wheel")

    def test_episode_priors_accumulate_and_bound(self):
        from qwen_learning.organism import _load_episode_priors, _save_episode_priors
        with tempfile.TemporaryDirectory() as tmp:
            _save_episode_priors(Path(tmp), {"k1": {"a": 5, "b": 1}, "k2": {"c": 2}})
            self.assertEqual(_load_episode_priors(Path(tmp)),
                             {"k1": {"a": 5, "b": 1}, "k2": {"c": 2}})
            (Path(tmp) / "episode-priors.json").write_text("not json", encoding="utf-8")
            self.assertEqual(_load_episode_priors(Path(tmp)), {})  # tampered -> ignored
            big = {"k%d" % i: {"s%d" % j: 1 for j in range(100)} for i in range(50)}
            _save_episode_priors(Path(tmp), big)
            kept = _load_episode_priors(Path(tmp))
            self.assertLessEqual(sum(len(c) for c in kept.values()), 4096)
            self.assertGreater(sum(len(c) for c in kept.values()), 0)

    def test_organism_episode_priors_prefer_seeded_winner(self):
        from qwen_learning.organism import (OrganismRunner, _save_episode_priors)
        n = 10007 * 10009
        key = bucket_key(detect_features(n))
        job = {"kind": "integer_factorization", "problem": {"n": n},
               "budget": {"max_evaluations": 200_000, "timeout_ms": 5_000},
               "verify": "independent_prime_product"}
        with tempfile.TemporaryDirectory() as tmp:
            _save_episode_priors(Path(tmp), {key: {"rho_wheel": 7, "squfof": 2}})
            runner = OrganismRunner(Path(tmp))
            report = runner.run(job, generations=2, branching=1, max_nodes=4, seed=0,
                                timeout_ms=60_000, workers=1, record_episode_priors=True)
            newcomers = [node for node in report["nodes"]
                         if node.get("origin") == "newcomer"]
            self.assertTrue(newcomers)
            self.assertEqual(newcomers[0]["strategy"], "rho_wheel")

    def test_organism_rejects_unknown_prior_strategies(self):
        from qwen_learning.organism import OrganismRunner
        job = {"kind": "integer_factorization", "problem": {"n": 10007 * 10009},
               "budget": {"max_evaluations": 200_000, "timeout_ms": 10_000},
               "verify": "independent_prime_product"}
        with tempfile.TemporaryDirectory() as tmp:
            runner = OrganismRunner(Path(tmp))
            with self.assertRaises(ValueError):
                runner.run(job, generations=2, max_nodes=4, timeout_ms=10_000,
                           priors={"8|p0|f0": "not_an_arm"})


if __name__ == "__main__":
    unittest.main()