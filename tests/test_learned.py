"""The read-only learned-artifact ledger: inventory, tolerance, no writes."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

from qwen_learning.learned import ARTIFACT_NAMES, MAX_BYTES, ledger


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _strategy_receipt(index=0):
    """A verified receipt accepted by StrategyLearner's observe() boundary."""
    return {"schema_version": 1, "kind": "bounded_integer_minimization",
            "status": "verified",
            "job_id": hashlib.sha256(str(index).encode()).hexdigest(),
            "arm": {"strategy": "convex_mean"},
            "verification": {"passed": True, "independent": True},
            "cost": {"verified_evaluations": 4, "verified_elapsed_ms": 1.0,
                     "work_unit": "integer_objective_evaluation",
                     "verified_work_unit": "integer_objective_evaluation"},
            "baseline": {"status": "verified", "cost": {
                "verified_evaluations": 20, "verified_elapsed_ms": 2.0,
                "work_unit": "integer_objective_evaluation",
                "verified_work_unit": "integer_objective_evaluation"}}}


def _snapshot(root):
    """Relative tree snapshot: every file size+mtime and every dir mtime."""
    root = Path(root)
    state = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in dirnames:
            path = Path(dirpath) / name
            state[path.relative_to(root).as_posix() + "/"] = path.stat().st_mtime_ns
        for name in sorted(filenames):
            path = Path(dirpath) / name
            st = path.stat()
            state[path.relative_to(root).as_posix()] = (st.st_size, st.st_mtime_ns)
    return state


def _by_name(result):
    return {artifact["name"]: artifact for artifact in result["artifacts"]}


def _build_required_artifacts(root):
    """The four artifacts called out by the test plan, via real writers."""
    from qwen_learning.learning import StrategyLearner
    from qwen_learning import combo as combo_module
    from qwen_learning.quantize import write_quantized_combo
    from qwen_learning.export_dataset import export_dataset

    root = Path(root)
    learner = StrategyLearner(root / "learner", verifier=lambda _: True)
    report = learner.observe("math", _strategy_receipt(0))
    assert report["updated"], report
    policy = combo_module.fresh_combo()
    policy["weights"] = {"study": 0.1, "episode": 0.2, "gene": 0.3, "chain": 0.4}
    combo_module.save_combo(str(root / "combo-policy.json"), policy)
    written = write_quantized_combo(str(root / "combo-policy.json"), policy)
    assert written["written"], written
    _write_json(root / "contribution.json", {"rows": [
        {"n": 100001, "bucket": "16|p0|f0", "features": {"bit8": 16},
         "winner": "fermat_wheel", "winner_evaluations": 11}]})
    exported = export_dataset(root)
    assert exported["records"] == 1, exported
    for index in range(2):
        _write_json(root / "receipts" / (format(index, "032x") + ".json"),
                    {"receipt": {"schema_version": 1, "status": "verified"},
                     "selection": {"strategy": "fermat_wheel"}})
    return policy


def _populate(root):
    """Every one of the fifteen artifacts, using real writers where cheap."""
    from qwen_learning.chains import save_chains
    from qwen_learning.adaptive_params import BAND, record_attempt
    from qwen_learning.self_tune import SelfTune
    from qwen_learning.prompt_gate import propose_prompt

    root = Path(root)
    policy = _build_required_artifacts(root)

    _write_json(root / "memory-policy.json", {"overlap": 0.25, "recency": -0.5})

    geometry = root / "geometry" / "v1.1.0-span128-work100000-ms1000-off"
    _write_json(geometry / "residue-policy.json",
                {"schema_version": 1, "revision": 2, "previous_good": 1,
                 "views": {"plain": {}}})
    _write_json(geometry / "residue-policy-versions" / "00000000.json",
                {"schema_version": 1, "revision": 1})
    _write_json(geometry / "residue-policy-versions" / "00000001.json",
                {"schema_version": 1, "revision": 2})

    _write_json(root / "combo-organism" / "episode-priors.json",
                {"version": "episode-priors-v1",
                 "buckets": {"16|p0|f0": {"fermat_wheel": 2, "lehman": 1}}})

    save_chains(str(root / "chains.json"),
                {"16|p0|f0": {"chain": [["fermat_wheel", 1.0]],
                              "evaluations": 12, "generations": 2}})

    record_attempt(str(root), BAND, success=False)

    tune = SelfTune(root)
    tune.observe("finetune", "any", {"status": "verified",
                                    "cost": {"verified_evaluations": 10},
                                    "elapsed_ms": 5.0})
    tune.record_feedback("record-1", 1)

    propose_prompt(str(root), "Answer with exactly one integer.")

    _write_json(root / "tool-policy.json", {
        "version": 1,
        "buckets": {"search_web": {
            "harness_search": {"observations": 5, "score": 7.5, "last_at": 1},
            "harness_browse": {"observations": 2, "score": 1.0, "last_at": 1}}},
        "totals": {"observations": 7}})

    _write_json(root / "finetune-out" / "summary.json",
                {"base_model": "Qwen/Qwen2.5-0.5B-Instruct",
                 "train_records": 3, "val_records": 1,
                 "eval_loss": 0.42, "output_dir": "finetune-out"})
    _write_json(root / "adapters" / "run-1" / "report.json",
                {"schema_version": 1, "status": "rejected",
                 "adapter_id": 3, "selected_scale": 0.01})
    _write_json(root / "brain.json", {
        "version": "brain-v1",
        "combo": {"weights": dict(policy["weights"])},
        "chain_champions": {},
        "constants": {"siqs.max_a": {"measured_best": 4000}},
        "cross_validation": {"adopted": True, "holdout_size": 2},
        "model_hook": {"weight_writes": "disabled"}})
    return root


def _walk_values(value):
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_values(item)


class LearnedLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_empty_state_dir_reports_every_artifact_absent(self):
        result = ledger(self.root)
        self.assertEqual(result["version"], 1)
        self.assertEqual(result["state_dir"], str(Path(self.root)))
        self.assertEqual([a["name"] for a in result["artifacts"]],
                         list(ARTIFACT_NAMES))
        self.assertEqual(len(result["artifacts"]), len(ARTIFACT_NAMES))
        self.assertEqual(result["present"], 0)
        self.assertEqual(result["absent"], len(ARTIFACT_NAMES))
        self.assertEqual(result["counts"],
                         {"present": 0, "absent": len(ARTIFACT_NAMES),
                          "unreadable": 0, "total": len(ARTIFACT_NAMES)})
        for artifact in result["artifacts"]:
            self.assertEqual(artifact["status"], "absent")
            self.assertEqual(artifact["summary"], {})
            self.assertIsNone(artifact["updated_at"])
            self.assertIsInstance(artifact["path"], str)
            self.assertTrue(artifact["path"])
            self.assertIn(artifact["kind"],
                          {"policy", "evidence", "dataset", "adapter", "report"})
            self.assertIsInstance(artifact["mutable"], bool)
            self.assertIsInstance(artifact["gate"], str)
            self.assertTrue(artifact["gate"])
        json.dumps(result, allow_nan=False)
        # A nonexistent directory is also reported, never raised.
        missing = ledger(self.root / "does-not-exist")
        self.assertEqual(missing["present"], 0)
        self.assertEqual(missing["absent"], len(ARTIFACT_NAMES))

    def test_required_artifacts_present_with_correct_counts(self):
        policy = _build_required_artifacts(self.root)
        result = ledger(self.root)
        artifacts = _by_name(result)
        self.assertEqual(result["present"], 5)
        self.assertEqual(result["absent"], len(ARTIFACT_NAMES) - 5)
        self.assertEqual(result["counts"]["unreadable"], 0)

        strategy = artifacts["strategy_dispatch_policy"]
        self.assertEqual(strategy["status"], "present")
        self.assertEqual(strategy["path"], "learner/strategy-state.json")
        self.assertEqual(strategy["summary"]["revision"], 1)
        self.assertEqual(strategy["summary"]["previous_good"], 0)
        self.assertEqual(strategy["summary"]["versions"], 1)
        self.assertEqual(strategy["summary"]["weights"], 1)
        self.assertEqual(strategy["summary"]["contexts"], 1)
        self.assertEqual(strategy["summary"]["receipts"], 2)
        self.assertIsInstance(strategy["updated_at"], float)

        combo = artifacts["combo_policy"]
        self.assertEqual(combo["status"], "present")
        self.assertEqual(combo["path"], "combo-policy.json")
        self.assertEqual(combo["summary"]["version"], "combo-v2")
        self.assertEqual(combo["summary"]["weights"], policy["weights"])
        self.assertEqual(combo["summary"]["hits"],
                         {"study": 0, "episode": 0, "gene": 0, "chain": 0})
        self.assertEqual(combo["summary"]["layer_buckets"],
                         {"study": 0, "episode": 0, "gene": 0, "chain": 0})
        self.assertIsNone(combo["summary"]["weight_history"])

        int8 = artifacts["combo_policy_int8"]
        self.assertEqual(int8["status"], "present")
        self.assertEqual(int8["path"], "combo-policy.json.int8.json")
        self.assertEqual(int8["summary"]["version"], "int8-artifact-v1")
        self.assertEqual(int8["summary"]["kind"], "combo-policy")
        self.assertEqual(int8["summary"]["weights"], 4)
        self.assertIsInstance(int8["summary"]["scale"], float)

        dataset = artifacts["verified_dataset"]
        self.assertEqual(dataset["status"], "present")
        raw = (self.root / "dataset.jsonl").read_bytes()
        self.assertEqual(dataset["summary"]["records"], 1)
        self.assertEqual(dataset["summary"]["invalid_lines"], 0)
        self.assertEqual(dataset["summary"]["sha256"],
                         hashlib.sha256(raw).hexdigest())
        self.assertEqual(dataset["summary"]["bytes"], len(raw))
        self.assertEqual(dataset["summary"]["tasks"], {"choose_strategy": 1})

        receipts = artifacts["learner_receipts"]
        self.assertEqual(receipts["status"], "present")
        self.assertEqual(receipts["path"], "receipts")
        self.assertEqual(receipts["summary"]["files"], 2)
        self.assertGreater(receipts["summary"]["bytes"], 0)
        json.dumps(result, allow_nan=False)

    def test_corrupt_json_is_isolated_to_its_artifact(self):
        _write_json(self.root / "memory-policy.json",
                    {"overlap": 0.0, "recency": 0.0})
        _write_json(self.root / "chains.json",
                    {"version": "chains-v1", "buckets": {}})
        for index in range(2):
            _write_json(self.root / "receipts" / (format(index, "032x") + ".json"),
                        {"receipt": {"status": "verified"}})
        corrupt = ("combo-policy.json", "learner/strategy-state.json",
                   "dataset.jsonl", "self-tune.json", "brain.json")
        for rel in corrupt:
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{ this is not json", encoding="utf-8")
        result = ledger(self.root)
        artifacts = _by_name(result)
        for name in ("strategy_dispatch_policy", "combo_policy",
                     "verified_dataset", "self_tune_store", "brain_report"):
            self.assertEqual(artifacts[name]["status"], "unreadable", name)
            self.assertEqual(artifacts[name]["summary"]["error"], "invalid_json")
            self.assertIsInstance(artifacts[name]["updated_at"], float)
        for name in ("memory_policy", "champion_chains", "learner_receipts"):
            self.assertEqual(artifacts[name]["status"], "present", name)
        self.assertEqual(result["present"], 3)
        self.assertEqual(result["absent"], len(ARTIFACT_NAMES) - 3 - 5)
        self.assertEqual(result["counts"]["unreadable"], 5)
        self.assertEqual(result["present"] + result["absent"]
                         + result["counts"]["unreadable"], len(ARTIFACT_NAMES))
        json.dumps(result, allow_nan=False)

    def test_oversized_artifact_is_unreadable_not_read(self):
        oversized = (self.root / "dataset.jsonl")
        oversized.write_bytes(b"{" + b"0" * (MAX_BYTES + 64) + b"}\n")
        expected_bytes = oversized.stat().st_size
        self.assertGreater(expected_bytes, MAX_BYTES)
        result = ledger(self.root)
        dataset = _by_name(result)["verified_dataset"]
        self.assertEqual(dataset["status"], "unreadable")
        self.assertEqual(dataset["summary"]["error"], "oversized")
        self.assertEqual(dataset["summary"]["bytes"], expected_bytes)
        json.dumps(result, allow_nan=False)

    def test_ledger_never_writes(self):
        self.assertEqual(_snapshot(self.root), {})
        before = _snapshot(self.root)
        ledger(self.root)
        ledger(self.root)
        self.assertEqual(_snapshot(self.root), before)

        _populate(self.root)
        before = _snapshot(self.root)
        result = ledger(self.root)
        ledger(self.root)
        after = _snapshot(self.root)
        self.assertEqual(after, before)
        self.assertEqual(result["present"], len(ARTIFACT_NAMES))

    def test_all_summaries_are_bounded_and_json_safe(self):
        _populate(self.root)
        result = ledger(self.root)
        self.assertEqual(result["present"], len(ARTIFACT_NAMES))
        self.assertEqual(result["absent"], 0)
        self.assertEqual(result["counts"]["unreadable"], 0)
        by = _by_name(result)
        self.assertEqual(by["memory_policy"]["summary"],
                         {"overlap": 0.25, "recency": -0.5})
        geometry = by["geometry_residue_policy"]["summary"]
        self.assertEqual(geometry["revision"], 2)
        self.assertEqual(geometry["versions"], 2)
        self.assertEqual(geometry["views"], 1)
        self.assertEqual(by["episode_priors"]["summary"]["entries"], 2)
        self.assertEqual(by["champion_chains"]["summary"]["chains"], 1)
        self.assertEqual(by["adaptive_siqs_params"]["summary"]["max_a"],
                         {"siqs_133_144": 5000})
        self.assertEqual(by["self_tune_store"]["summary"]["feedback"], 1)
        self.assertEqual(by["self_tune_store"]["summary"]["records"], 1)
        self.assertEqual(by["prompt_gate_candidates"]["summary"]["candidates"], 1)
        self.assertEqual(by["finetune_output"]["summary"]["eval_loss"], 0.42)
        self.assertEqual(by["finetune_output"]["summary"]["train_records"], 3)
        self.assertEqual(by["adapter_reports"]["summary"]["reports"], 1)
        self.assertEqual(by["adapter_reports"]["summary"]["items"][0]["status"],
                         "rejected")
        self.assertEqual(by["brain_report"]["summary"]["constants"], 1)
        self.assertEqual(by["brain_report"]["summary"]["model_hook"],
                         {"weight_writes": "disabled"})
        json.dumps(result, allow_nan=False)
        for artifact in result["artifacts"]:
            summary = artifact["summary"]
            self.assertIsInstance(summary, dict)
            self.assertLessEqual(len(summary), 12, artifact["name"])
            encoded = json.dumps(summary, allow_nan=False)
            self.assertLessEqual(len(encoded), 4096, artifact["name"])
            for value in _walk_values(summary):
                if isinstance(value, str):
                    self.assertLessEqual(len(value), 300, artifact["name"])
                elif isinstance(value, float):
                    self.assertTrue(math.isfinite(value), artifact["name"])
                elif type(value) is int:
                    self.assertLessEqual(abs(value), 2 ** 53, artifact["name"])
        # Deterministic order, values, and statuses across calls.
        self.assertEqual(ledger(self.root), result)
        self.assertEqual([a["name"] for a in result["artifacts"]],
                         list(ARTIFACT_NAMES))

    def test_optional_layouts_absent_when_directories_missing(self):
        by = _by_name(ledger(self.root))
        self.assertEqual(by["adapter_reports"]["status"], "absent")
        self.assertEqual(by["adapter_reports"]["path"], "adapters")
        self.assertEqual(by["finetune_output"]["status"], "absent")
        self.assertEqual(by["geometry_residue_policy"]["status"], "absent")
        self.assertEqual(by["episode_priors"]["status"], "absent")
        self.assertEqual(by["prompt_gate_candidates"]["status"], "absent")
        self.assertEqual(by["self_tune_store"]["status"], "absent")

    def test_adapter_registry_report_envelopes_are_inventoried(self):
        envelope = {"schema_version": 1, "artifact_id": "lora-0123456789abcdef",
                    "kind": "evaluation", "recorded_at": 123,
                    "artifact_sha256": "a" * 64,
                    "report": {"status": "candidate_for_staged_retest",
                               "selected_scale": 1.0, "deployed": False}}
        _write_json(self.root / "adapters" / "reports" /
                    "lora-0123456789abcdef" / "report-abc.json", envelope)
        by = _by_name(ledger(self.root))
        item = by["adapter_reports"]
        self.assertEqual(item["status"], "present")
        summary = item["summary"]
        self.assertEqual(summary["reports"], 1)
        self.assertEqual(summary["items"][0]["status"],
                         "candidate_for_staged_retest")
        self.assertEqual(summary["items"][0]["artifact_id"],
                         "lora-0123456789abcdef")
        self.assertEqual(summary["items"][0]["selected_scale"], 1.0)
        # A malformed envelope is skipped, not fatal.
        _write_json(self.root / "adapters" / "reports" /
                    "lora-0123456789abcdef" / "broken.json", {"report": []})
        by = _by_name(ledger(self.root))
        self.assertEqual(by["adapter_reports"]["summary"]["reports"], 1)
        self.assertEqual(by["adapter_reports"]["summary"]["invalid"], 1)

    def test_tool_policy_decayed_float_observations_are_tolerated(self):
        _write_json(self.root / "tool-policy.json", {
            "version": 1,
            "buckets": {"search_web": {
                "harness_search": {"observations": 2.6028, "score": 2.6028, "last_at": 1},
                "harness_browse": {"observations": 1.5, "score": -0.8494, "last_at": 1}}},
            "totals": {"observations": 4.1028}})
        item = _by_name(ledger(self.root))["tool_selection_policy"]
        self.assertEqual(item["status"], "present")
        self.assertEqual(item["summary"]["observations"], 4)
        self.assertEqual(item["summary"]["buckets"], 1)
        # "top" is the best tool per bucket, not every tool cell.
        self.assertEqual(len(item["summary"]["top"]), 1)
        self.assertEqual(item["summary"]["top"][0]["tool"], "harness_search")

    def test_finetune_candidates_include_variant_runs(self):
        from qwen_learning import learned as learned_module
        _write_json(self.root / "finetune-responses" / "summary.json",
                    {"base_model": "b", "train_records": 1, "val_records": 0,
                     "eval_loss": 0.5, "output_dir": "finetune-responses"})
        found = learned_module._finetune_candidates(self.root)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0][1].name, "summary.json")
        self.assertEqual(found[0][1].parent.name, "finetune-responses")

    def test_newest_finetune_variant_is_reported_when_primary_absent(self):
        _write_json(self.root / "finetune-responses" / "summary.json",
                    {"base_model": "Qwen4-35B-A3B-HF", "train_records": 64,
                     "val_records": 16, "eval_loss": 1.25,
                     "output_dir": "finetune-responses",
                     "activation": "not_activated"})
        item = _by_name(ledger(self.root))["finetune_output"]
        self.assertEqual(item["status"], "present")
        self.assertEqual(item["path"], "finetune-responses/summary.json")
        self.assertEqual(item["summary"]["train_records"], 64)
        self.assertEqual(item["summary"]["eval_loss"], 1.25)


if __name__ == "__main__":
    unittest.main()
