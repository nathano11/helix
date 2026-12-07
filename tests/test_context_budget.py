"""The context budget and the voice module."""
import os
import unittest
from unittest import mock

from qwen_learning.context_budget import (ContextBudget, estimate_tokens)
from qwen_learning import voice


class ContextBudgetTests(unittest.TestCase):
    def test_estimate_tokens_is_the_honest_estimate(self):
        self.assertEqual(estimate_tokens(""), 1)  # never zero
        self.assertEqual(estimate_tokens("1234"), 1)
        self.assertEqual(estimate_tokens("12345"), 2)

    def test_budget_fill_limit_and_margins(self):
        budget = ContextBudget(max_context_tokens=1000)
        self.assertEqual(budget.usable(), 900)   # 10% output margin
        self.assertEqual(budget.fill_limit(), 810)  # 90% of usable

    def test_fits_and_trim_drop_oldest(self):
        budget = ContextBudget(max_context_tokens=1000)
        texts = ["x" * 1200, "y" * 1200, "z" * 1200]  # 300 tokens each
        self.assertFalse(budget.fits(texts))  # 900 > 810 fill limit
        trimmed = budget.trim(texts)
        self.assertEqual(trimmed, texts[-2:])  # oldest dropped first
        self.assertTrue(budget.fits(trimmed))

    def test_env_max_context_respected(self):
        with mock.patch.dict(os.environ, {"HELIX_MODEL_MAX_CONTEXT_TOKENS": "1048576"}):
            budget = ContextBudget()
        self.assertEqual(budget.max_context_tokens, 1048576)
        with mock.patch.dict(os.environ, {"HELIX_MODEL_MAX_CONTEXT_TOKENS": "garbage"}):
            budget = ContextBudget()
        self.assertEqual(budget.max_context_tokens, 131072)

    def test_trim_handles_empty_and_oversized_newest_item(self):
        budget = ContextBudget(max_context_tokens=1000)  # fill_limit = 810
        self.assertEqual(budget.trim([]), [])
        self.assertEqual(budget.trim(["a" * 5000]), [])
        self.assertEqual(budget.trim(["a" * 100, "b" * 5000]), [])
