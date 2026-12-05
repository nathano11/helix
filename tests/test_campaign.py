"""Campaign state machines: sealed, resumable, honestly metered."""
import math
import tempfile
import time
import unittest
from pathlib import Path

from qwen_learning.campaign import (advance, load_campaign, save_campaign,
                                    start_campaign, validate_state)


def _next_prime(value: int) -> int:
    candidate = value + 1 if value % 2 == 0 else value
    if candidate % 2 == 0:
        candidate += 1
    while True:
        if candidate < 4:
            candidate = 5
        prime = True
        d = 3
        while d * d <= candidate:
            if candidate % d == 0:
                prime = False
                break
            d += 2
        if prime:
            return candidate
        candidate += 2


class CampaignTests(unittest.TestCase):
    def test_start_validate_and_tamper_detection(self):
        state = start_campaign(10007 * 10009, "pminus1")
        self.assertTrue(validate_state(state))
        state["accumulator"] += 1
        self.assertFalse(validate_state(state))  # seal chain breaks
        state = start_campaign(10007 * 10009, "rho")
        self.assertTrue(validate_state(state))
        state["steps_done"] += 1
        self.assertFalse(validate_state(state))

    def test_pminus1_campaign_splits_in_chunks(self):
        small = 2 * 3 * 5 * 7 * 11 * 13
        q0 = _next_prime(1 << 17)
        p = small * q0 + 1
        while not self._trial_prime(p):
            q0 = _next_prime(q0 + 2)
            p = small * q0 + 1
        r = _next_prime(1 << 17)
        n = p * r
        state = start_campaign(n, "pminus1", b1_target=1 << 16, b2_target=1 << 18)
        divisor = None
        chunks = 0
        deadline = time.perf_counter() + 120
        while divisor is None and chunks < 40 and state["phase"] != "done":
            result = advance(state, 5000, deadline)
            state = result["state"]
            divisor = result["divisor"]
            chunks += 1
            self.assertTrue(validate_state(state))
        self.assertIsNotNone(divisor)
        self.assertIn(divisor, (p, r))
        self.assertEqual(state["phase"], "done")
        self.assertGreater(state["evaluations_total"], 0)
        self.assertTrue(state["operations"])
        self.assertGreater(chunks, 1)  # genuinely chunked, not one-shot

    def test_rho_campaign_splits_semiprime(self):
        n = 10007 * 10009
        state = start_campaign(n, "rho")
        divisor = None
        deadline = time.perf_counter() + 60
        for _ in range(200):
            result = advance(state, 20000, deadline)
            state = result["state"]
            if result["divisor"]:
                divisor = result["divisor"]
                break
            self.assertTrue(validate_state(state))
        self.assertIsNotNone(divisor)
        self.assertIn(divisor, (10007, 10009))
        self.assertGreater(state["operations"].get("modmul", 0), 0)

    def test_save_load_and_foreign_tamper(self):
        state = start_campaign(10007 * 10009, "pminus1", b1_target=1 << 14,
                               b2_target=1 << 15)
        result = advance(state, 2000, time.perf_counter() + 30)
        state = result["state"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            save_campaign(str(path), state)
            loaded = load_campaign(str(path))
            self.assertEqual(loaded, state)
            loaded["accumulator"] += 1
            with self.assertRaises(ValueError):
                save_campaign(str(path), loaded)  # refuses: seal mismatch
    def test_advance_respects_budget_and_rejects_bad_state(self):
        state = start_campaign(10007 * 10009, "rho")
        with self.assertRaises(ValueError):
            advance(state, 0, time.perf_counter() + 10)
        state["x"] = -1
        with self.assertRaises(ValueError):
            advance(state, 1000, time.perf_counter() + 10)

    @staticmethod
    def _trial_prime(value: int) -> bool:
        if value < 2:
            return False
        if value % 2 == 0:
            return value == 2
        d = 3
        while d * d <= value:
            if value % d == 0:
                return False
            d += 2
        return True


if __name__ == "__main__":
    unittest.main()