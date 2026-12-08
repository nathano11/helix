"""Tests for official Qwen4 benchmark registry, standalone graders, and scoreboard renderer."""
from __future__ import annotations

import unittest

from qwen_learning.qwen_benchmarks import (
    OFFICIAL_QWEN_BASELINES,
    extract_boxed,
    grade_gsm8k,
    grade_humaneval,
    grade_math_boxed,
    grade_mmlu_pro,
    render_comparison_markdown,
)


class TestQwenBenchmarks(unittest.TestCase):
    def test_official_qwen4_registry_has_model_card_benchmarks(self) -> None:
        for key in ("deepswe_v1.1", "swe_bench_verified", "terminal_bench_4.1", "nl2repo", "gpqa_diamond", "mmlu_pro"):
            self.assertIn(key, OFFICIAL_QWEN_BASELINES)
            self.assertIsNotNone(OFFICIAL_QWEN_BASELINES[key]["qwen4_35b_a3b"])

    def test_math_and_mmlu_graders(self) -> None:
        self.assertEqual(extract_boxed("Work... \\boxed{\\frac{3}{4}} done."), "\\frac{3}{4}")
        self.assertTrue(grade_gsm8k("Therefore the total is \\boxed{1,240}.", "Steps... #### 1240"))
        self.assertFalse(grade_gsm8k("Answer: \\boxed{1239}", "#### 1240"))
        self.assertTrue(grade_math_boxed("So we get \\boxed{42}.", "42"))
        self.assertTrue(grade_mmlu_pro("Reasoning... Final answer: (G).", "G"))
        self.assertTrue(grade_mmlu_pro("Thus \\boxed{C}", "C"))
        self.assertFalse(grade_mmlu_pro("Thus \\boxed{A}", "C"))

    def test_humaneval_subprocess_grader_passes_and_rejects(self) -> None:
        prompt = "def add_two(x: int) -> int:\n    \"\"\"Add 2 to x.\"\"\"\n"
        test_code = "def check(candidate):\n    assert candidate(3) == 5\n    assert candidate(-2) == 0\n"
        ok, reason = grade_humaneval(prompt, "```python\ndef add_two(x: int) -> int:\n    return x + 2\n```", test_code, "add_two")
        self.assertTrue(ok, reason)
        ok_bad, _ = grade_humaneval(prompt, "```python\ndef add_two(x: int) -> int:\n    return x + 3\n```", test_code, "add_two")
        self.assertFalse(ok_bad)

    def test_scoreboard_markdown_renders_deltas(self) -> None:
        md = render_comparison_markdown("Qwen4-HELIX-Test", {"mmlu_pro": {"score_pct": 88.5, "passed": 177, "total": 200}})
        self.assertIn("Qwen4-HELIX-Test", md)
        self.assertIn("DeepSWE v1.1", md)
        self.assertIn("+1.5 pp", md)


if __name__ == "__main__":
    unittest.main()
