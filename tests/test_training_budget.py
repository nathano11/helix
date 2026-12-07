import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import training_budget as tb


class TrainingBudgetTests(unittest.TestCase):
    def test_qlora_is_smaller_than_full_finetune(self):
        full = tb.estimate_training_memory(7.0, weight_dtype="bf16", optimizer="adamw8bit")
        qlora = tb.estimate_training_memory(7.0, weight_dtype="nf4", optimizer="adamw8bit",
                                            trainable_fraction=0.005)
        self.assertLess(qlora["total_gib"], full["total_gib"])
        self.assertLess(qlora["trainable_params_b"], full["trainable_params_b"])

    def test_23gib_rejects_full_7b_and_accepts_qlora(self):
        rows = {row["plan"]: row for row in tb.compare_plans(23.0)}
        self.assertFalse(rows["7B full bf16 + AdamW8bit"]["fits"])
        self.assertTrue(rows["7B 4-bit QLoRA r16"]["fits"])

    def test_more_parameters_never_shrink(self):
        small = tb.estimate_training_memory(7.0)
        large = tb.estimate_training_memory(14.0)
        self.assertLess(small["total_gib"], large["total_gib"])

    def test_estimate_is_labelled_and_reserved(self):
        out = tb.estimate_training_memory(7.0)
        self.assertIn("assumptions", out)
        self.assertGreater(out["reserve_gib"], 0)
        self.assertGreater(out["total_gib"], out["weights_gib"])


if __name__ == "__main__":
    unittest.main()
