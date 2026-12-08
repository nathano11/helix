"""Tests for Round 28 64 KB int2 Sieve Surgeon bridge and CerebellarSurgeonBank."""
from __future__ import annotations

import tempfile
import unittest

import numpy as np

from qwen_learning.sieve_surgeon_bridge import (
    CerebellarSurgeonBank,
    surgeon_status,
)


class TestSieveSurgeonBridge(unittest.TestCase):
    def test_surgeon_status_is_honest_and_structured(self) -> None:
        st = surgeon_status()
        self.assertIn("available", st)
        self.assertEqual(st["feature_dim"], 262_144)
        self.assertEqual(st["packed_int2_kb"], 64.0)
        self.assertIn("capabilities", st)

    def test_cerebellar_surgeon_bank_trains_64kb_int2_media_and_kv_surgeons(self) -> None:
        rng = np.random.default_rng(77)
        diff_records, diff_y = [], []
        for _ in range(48):
            res = float(rng.choice([512, 768, 1024]))
            model = str(rng.choice(["zimage_turbo", "sd15", "wan21"]))
            motion = float(rng.uniform(0.0, 1.0))
            diff_records.append({"features": {"res": res, "model": model, "motion": motion}})
            steps = 8.0 if model == "zimage_turbo" else (12.0 if model == "sd15" else 6.0)
            teacache = 0.25 if motion < 0.4 else 0.12
            cfg = 1.5 if model == "zimage_turbo" else 5.5
            diff_y.append([steps, teacache, cfg])

        y_arr = np.asarray(diff_y, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            bank = CerebellarSurgeonBank(td)
            rep = bank.train_surgeon(
                "diffusion_step_surgeon",
                diff_records[:36],
                y_arr[:36],
                diff_records[36:],
                y_arr[36:],
                device="cpu",
            )
            self.assertEqual(rep["packed_kb_per_output"], 64.0)
            self.assertGreater(rep["train_r2_int2"], 0.80)
            pred = bank.predict("diffusion_step_surgeon", diff_records[40])
            self.assertIn("optimal_steps", pred["prediction"])
            self.assertIn("teacache_thresh", pred["prediction"])
            st = bank.status()
            self.assertTrue(st["surgeons"]["diffusion_step_surgeon"]["ready"])
            self.assertLess(st["surgeons"]["diffusion_step_surgeon"]["size_kb"], 250.0)

    def test_rlvr_ingestion_enforces_exact_verification_and_split_firewall(self) -> None:
        from unittest.mock import patch
        import qwen_learning.sieve_surgeon_bridge as ssb
        from qwen_learning.omni_brain import HippocampalReplayBuffer

        class _FakeProvider:
            @staticmethod
            def train_default_sieve_surgeon(**_kw):
                return type("S", (), {"model_bytes": 65560})()

            @staticmethod
            def generate_helix_rlvr_episodes(**_kw):
                return {
                    "ecpp_certified_count": 1,
                    "surgeon_model_bytes": 65560,
                    "episodes": [
                        {
                            "n": str(101 * 103),
                            "bits": 14,
                            "p": "101",
                            "q": "103",
                            "ecpp_certified": True,
                            "action": {"engine": "gnfs_wave_2lp_neural", "skew": 16},
                            "policy_s": 0.4,
                            "baseline_s": 0.8,
                            "verifiable_reward": 1.5,
                            "sparse_262k_indices": [0, 4, 1024],
                            "sparse_262k_values": [1.0, -0.5, 0.25],
                        },
                        {
                            "n": str(101 * 103),
                            "bits": 14,
                            "p": "97",
                            "q": "103",
                            "ecpp_certified": True,
                            "action": {"engine": "hallucinated"},
                            "verifiable_reward": 4.0,
                        },
                    ],
                }

        with tempfile.TemporaryDirectory() as td:
            with patch.object(ssb, "_load_surgeon_provider", return_value=(_FakeProvider(), object(), None)):
                with patch.dict(ssb._SURGEON_CACHE, {"surgeon": None}):
                    res = ssb.ingest_surgeon_rlvr_episodes(td, count=2)
            self.assertTrue(res["ok"])
            self.assertEqual(res["received"], 2)
            self.assertEqual(res["ingested"], 1)
            self.assertEqual(res["rejected"], 1)
            hip = HippocampalReplayBuffer(td)
            self.assertLessEqual(len(hip.sample_balanced(k=10)), 1)


if __name__ == "__main__":
    unittest.main()
