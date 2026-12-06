"""The omni learner harness: one brain from every layer."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import omni

JOB = {"kind": "integer_factorization", "problem": {"n": 10007 * 10009},
       "budget": {"max_evaluations": 200000, "timeout_ms": 5000},
       "verify": "independent_prime_product"}


class OmniTests(unittest.TestCase):
    def test_run_omni_produces_one_brain(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(omni, "run_constants_study", return_value={
                    "version": "constants-study-v1", "arm_version": "2.1.0",
                    "constants": {"rho_batch": {"measured_best": 64}}}), \
                mock.patch.object(omni, "run_study", return_value={
                    "rows": [], "contribution": {},
                    "study": {"cases": 0, "elapsed_ms": 1.0}}):
            report = omni.run_omni(Path(tmp), JOB, cases=4, workers=1,
                                   episodes=1, generations=1, max_nodes=4,
                                   timeout_ms=5000, max_evaluations=50000)
            self.assertEqual(report["brain"]["version"], omni.VERSION)
            self.assertIn("combo", report["brain"])
            self.assertIn("chain_champions", report["brain"])
            self.assertIn("cross_validation", report["brain"])
            self.assertIn("adopted", report["brain"]["cross_validation"])
            self.assertEqual(report["brain"]["model_hook"]["weight_writes"],
                             "disabled")
            self.assertEqual(report["brain"]["model_hook"]["gate"],
                             "proposals pass through the verified weight gate only")
            self.assertTrue((Path(tmp) / "brain.json").is_file())
            self.assertTrue((Path(tmp) / "combo-policy.json").is_file())
            self.assertTrue(report["quantization"]["written"])

    def test_run_omni_model_write_flag_reaches_the_hook(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(omni, "run_constants_study", return_value={
                    "version": "constants-study-v1", "arm_version": "2.1.0",
                    "constants": {"rho_batch": {"measured_best": 64}}}), \
                mock.patch.object(omni, "run_study", return_value={
                    "rows": [], "contribution": {},
                    "study": {"cases": 0, "elapsed_ms": 1.0}}):
            report = omni.run_omni(Path(tmp), JOB, cases=4, workers=1,
                                   episodes=1, generations=1, max_nodes=4,
                                   timeout_ms=5000, max_evaluations=50000,
                                   allow_model_weight_writes=True)
        self.assertEqual(report["brain"]["model_hook"]["weight_writes"],
                         "enabled")


if __name__ == "__main__":
    unittest.main()
