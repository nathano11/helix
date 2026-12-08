import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_learning import spark_omni_brain as s
from qwen_learning.omni_brain import CORTICAL_LOBES


class OmniOrganLobeTests(unittest.TestCase):
    def test_every_organ_maps_to_a_trained_cortical_lobe(self):
        for name, organ in s.OMNI_ORGANS.items():
            canonical = s.ORGAN_TO_CORTICAL_LOBE.get(organ["lobe"], "prefrontal_text")
            self.assertIn(canonical, CORTICAL_LOBES, name)

    def test_budget_exposes_canonical_lobe(self):
        budget = s.compute_spark_1m_budget("spark_balanced_1m")
        for name, organ in budget["organs"].items():
            self.assertIn(organ["cortical_lobe"], CORTICAL_LOBES, name)


if __name__ == "__main__":
    unittest.main()
