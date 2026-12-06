"""Failure-adaptive SIQS parameters: env-gated, clamped, persisted, and
the arms hook abstains cleanly outside the band."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning.adaptive_params import (CAP, DEFAULT_MAX_A, STEP,
                                           current_max_a, record_attempt,
                                           state_dir)


class AdaptiveParamsTests(unittest.TestCase):
    def test_default_and_clamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(current_max_a(tmp), DEFAULT_MAX_A)
            cell = record_attempt(tmp, "siqs_133_144", success=False)
            self.assertEqual(cell["max_a"], DEFAULT_MAX_A + STEP)
            for _ in range(10):
                record_attempt(tmp, "siqs_133_144", success=False)
            self.assertEqual(current_max_a(tmp), CAP)
            record_attempt(tmp, "siqs_133_144", success=True)
            self.assertEqual(current_max_a(tmp), CAP - STEP)

    def test_env_gating(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(state_dir())
        with mock.patch.dict(os.environ, {"HELIX_ADAPTIVE_PARAMS": "on",
                                          "HELIX_ADAPTIVE_STATE": "C:/tmp/any"}):
            self.assertEqual(state_dir(), "C:/tmp/any")

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            record_attempt(tmp, "siqs_133_144", success=False)
            self.assertEqual(current_max_a(tmp), DEFAULT_MAX_A + STEP)
            cell = record_attempt(tmp, "siqs_133_144", success=True)
            self.assertEqual(cell["tries"], 2)
            self.assertEqual(current_max_a(tmp), DEFAULT_MAX_A)

    def test_arms_hook_abstains_cleanly_outside_band(self):
        from qwen_learning import arms
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HELIX_ADAPTIVE_PARAMS": "on",
                                              "HELIX_ADAPTIVE_STATE": tmp}):
                # Below 80 bits the SIQS arm abstains before touching the
                # adaptive machinery; this must neither crash nor write state.
                divisor = arms._siqs_split(100160063, arms._Budget(10_000, 30_000))
                self.assertTrue(divisor is None or 1 < divisor < 100160063)
            # A failed in-band attempt would have written state; an
            # out-of-band call must not.
            self.assertFalse((Path(tmp) / "adaptive-params.json").exists())


    def test_corrupt_state_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "adaptive-params.json").write_text("{not json")
            self.assertEqual(current_max_a(tmp), DEFAULT_MAX_A)
            (Path(tmp) / "adaptive-params.json").write_text('{"siqs_133_144": 42}')
            self.assertEqual(current_max_a(tmp), DEFAULT_MAX_A)
            (Path(tmp) / "adaptive-params.json").write_text(
                '{"siqs_133_144": {"tries": 3, "max_a": 999999}}')
            self.assertEqual(current_max_a(tmp), CAP)

    def test_concurrent_attempts_are_serialized(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            errors = []

            def worker():
                try:
                    for _ in range(20):
                        record_attempt(tmp, "siqs_133_144", success=False)
                except Exception as exc:  # noqa: BLE001 - the test must fail loudly
                    errors.append(exc)

            threads = [threading.Thread(target=worker) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            cell = record_attempt(tmp, "siqs_133_144", success=True)
            self.assertEqual(cell["tries"], 41)
            self.assertEqual(cell["max_a"], CAP - STEP)

if __name__ == "__main__":
    unittest.main()
