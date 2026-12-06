"""Rate limiter tests."""
import unittest

from qwen_learning.ratelimit import RateLimiter


class RateLimitTests(unittest.TestCase):
    def test_burst_exhaustion_then_refill(self):
        limiter = RateLimiter(rate_per_min=60, burst=3)
        key = "token-a"
        self.assertTrue(all(limiter.allow(key, now=0.0) for _ in range(3)))
        self.assertFalse(limiter.allow(key, now=0.0))
        # one second at 1 token/s refills exactly one token
        self.assertTrue(limiter.allow(key, now=1.0))
        self.assertFalse(limiter.allow(key, now=1.0))

    def test_refill_caps_at_burst(self):
        limiter = RateLimiter(rate_per_min=60, burst=2)
        self.assertTrue(limiter.allow("k", now=0.0))
        self.assertTrue(limiter.allow("k", now=0.0))
        self.assertFalse(limiter.allow("k", now=0.0))  # empty now
        # a long wait refills at most the burst, never beyond
        self.assertTrue(limiter.allow("k", now=100.0))
        self.assertTrue(limiter.allow("k", now=100.0))
        self.assertFalse(limiter.allow("k", now=100.0))  # capped and exhausted

    def test_buckets_are_independent(self):
        limiter = RateLimiter(rate_per_min=60, burst=1)
        self.assertTrue(limiter.allow("a", now=0.0))
        self.assertTrue(limiter.allow("b", now=0.0))
        self.assertFalse(limiter.allow("a", now=0.0))

    def test_reset_clears(self):
        limiter = RateLimiter(rate_per_min=60, burst=1)
        limiter.allow("k", now=0.0)
        limiter.reset("k")
        self.assertTrue(limiter.allow("k", now=0.0))


if __name__ == "__main__":
    unittest.main()
