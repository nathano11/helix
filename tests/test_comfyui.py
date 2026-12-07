"""Tests for the HELIX-native ComfyUI workflow bridge."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from qwen_learning import comfyui


WORKFLOW = {"3": {"class_type": "KSampler", "inputs": {"seed": 1}},
            "4": {"class_type": "SaveImage", "inputs": {"filename_prefix": "helix"}}}


class TestComfyUI(unittest.TestCase):
    def test_workflow_store_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            saved = comfyui.save_workflow(Path(td), "demo-flow", WORKFLOW)
            self.assertTrue(saved["saved"])
            self.assertEqual([row["name"] for row in comfyui.list_workflows(Path(td))["workflows"]],
                             ["demo-flow"])
            loaded = comfyui.load_workflow(Path(td), "demo-flow")
            self.assertEqual(loaded["workflow"], WORKFLOW)

    def test_workflow_validation(self) -> None:
        with self.assertRaises(ValueError):
            comfyui.validate_workflow({})
        with self.assertRaises(ValueError):
            comfyui.validate_workflow({"1": {"inputs": {}}})
        with self.assertRaises(ValueError):
            comfyui.save_workflow("/tmp", "Bad Name", WORKFLOW)

    def test_status_abstains_when_server_absent(self) -> None:
        result = comfyui.status("http://127.0.0.1:1", timeout=0.2)
        self.assertIn("available", result)


if __name__ == "__main__":
    unittest.main()
