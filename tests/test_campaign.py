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
        while not _trial_prime(p):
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

    def test_pminus1_multi_base_rotates_after_miss(self):
        # p-1 = 2*q with q ~ 2^20 above b2: both bases 2 and 3 miss and the
        # campaign must rotate to base 3 and finish exhausted, sealed.
        q1 = _next_prime(1 << 20)
        p = 2 * q1 + 1
        while not _trial_prime(p):
            q1 = _next_prime(q1 + 2)
            p = 2 * q1 + 1
        q2 = _next_prime(q1 + 2)
        r = 2 * q2 + 1
        while not _trial_prime(r):
            q2 = _next_prime(q2 + 2)
            r = 2 * q2 + 1
        state = start_campaign(p * r, "pminus1", bases=(2, 3),
                               b1_target=1 << 14, b2_target=1 << 16)
        deadline = time.perf_counter() + 240
        divisor = None
        for _ in range(200):
            result = advance(state, 200000, deadline)
            state = result["state"]
            self.assertTrue(validate_state(state))
            if result["divisor"]:
                divisor = result["divisor"]
                break
            if state["phase"] == "done":
                break
        self.assertIsNone(divisor)
        self.assertEqual(state["phase"], "done")
        self.assertTrue(state.get("exhausted_final"))
        self.assertEqual(state["base_index"], 1)  # both bases exhausted

    def test_ecm_campaign_splits_known_pair(self):
        # sigma 6 Suyama curve, b1 = 2^12: splits 1009 * 65537 on curve 1.
        n = 1009 * 65537
        state = start_campaign(n, "ecm", b1_target=1 << 12, curves=8)
        deadline = time.perf_counter() + 60
        divisor = None
        for _ in range(40):
            result = advance(state, 20000, deadline)
            state = result["state"]
            self.assertTrue(validate_state(state))
            if result["divisor"]:
                divisor = result["divisor"]
                break
            if state["phase"] == "done":
                break
        self.assertIsNotNone(divisor)
        self.assertIn(divisor, (1009, 65537))
        self.assertGreater(state["operations"].get("ladder", 0), 0)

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


if __name__ == "__main__":
    unittest.main()