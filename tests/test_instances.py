"""Multi-instance projects: fresh blank states, folder-scope policy,
traversal defense, and honest non-deletion."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from qwen_learning import instances


class InstanceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.patcher = mock.patch.dict(os.environ,
                                       {"HELIX_INSTANCES_ROOT": str(self.root)})
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self._tmp.cleanup()

    def test_create_list_get_delete_round_trip(self):
        entry = instances.create_instance("mason", folder_scopes=["~/docs"],
                                          access_mode="full")
        self.assertEqual(entry["name"], "mason")
        self.assertEqual(entry["state_dir"], str(self.root / "mason-state"))
        names = [item["name"] for item in instances.list_instances()]
        self.assertIn("mason", names)
        again = instances.get_instance("mason")
        self.assertEqual(again["access_mode"], "full")
        report = instances.delete_instance("mason")
        self.assertTrue(report["state_files_untouched"])
        with self.assertRaises(ValueError):
            instances.get_instance("mason")

    def test_fresh_instances_are_blank_and_isolated(self):
        first = instances.create_instance("alpha")
        second = instances.create_instance("beta")
        self.assertNotEqual(first["state_dir"], second["state_dir"])
        self.assertFalse(Path(first["state_dir"]).exists())
        # Writing into one instance state never touches the other.
        Path(first["state_dir"]).mkdir(parents=True)
        (Path(first["state_dir"]) / "marker.txt").write_text("alpha")
        self.assertFalse(Path(second["state_dir"]).exists())

    def test_builtin_helix_is_lazy_and_maps_to_boot_state(self):
        entry = instances.get_instance("helix", default_state_dir="/boot/state")
        self.assertTrue(entry.get("builtin"))
        self.assertEqual(entry["state_dir"], "/boot/state")
        with self.assertRaises(ValueError):
            instances.delete_instance("helix")

    def test_path_policy_blocks_traversal_and_foreign_paths(self):
        docs = self.root / "docs"
        docs.mkdir()
        (docs / "note.txt").write_text("hi")
        instance = {"name": "mason", "folder_scopes": [str(docs)],
                    "access_mode": "full"}
        self.assertEqual(instances.verdict(instance, docs / "note.txt"), "allowed")
        self.assertEqual(instances.verdict(instance, docs / "sub" / ".." / "note.txt"), "allowed")
        self.assertEqual(instances.verdict(instance, self.root / "elsewhere.txt"), "blocked")
        self.assertEqual(instances.verdict(instance, docs / ".." / "secrets.txt"), "blocked")
        ask = dict(instance, access_mode="ask")
        self.assertEqual(instances.verdict(ask, docs / "note.txt"), "ask")
        self.assertTrue(instances.needs_approval(ask, docs / "note.txt"))
        self.assertEqual(instances.verdict({"folder_scopes": [], "access_mode": "full"},
                                           docs / "note.txt"), "blocked")

    def test_name_validation_and_duplicates(self):
        with self.assertRaises(ValueError):
            instances.create_instance("UPPER")
        with self.assertRaises(ValueError):
            instances.create_instance("helix")
        instances.create_instance("ok-name")
        with self.assertRaises(ValueError):
            instances.create_instance("ok-name")
        with self.assertRaises(ValueError):
            instances.create_instance("mason2", access_mode="sometimes")


if __name__ == "__main__":
    unittest.main()
