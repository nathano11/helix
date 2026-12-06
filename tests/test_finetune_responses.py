"""Verified response dataset + fine-tune rendering contracts.

The generator's answers are recomputed here independently (exactly the honesty
rule the dataset claims), the frozen benchmark suite is checked to be held out,
and the pipeline's chat-template rendering falls back cleanly.
"""
import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATOR = _load("helix_export_responses", "export_verified_responses.py")


def _recompute(item):
    """Independent re-derivation of one generated record's answer."""
    task = item["task"]
    if task == "arithmetic_answer":
        expression = item["prompt"].rsplit("of ", 1)[1].rstrip(".").replace(" ", "")
        # move the leading a out of the expression for an exact eval
        return str(eval(item["prompt"].rsplit("of ", 1)[1].rstrip("."), {"__builtins__": {}}))
    if task == "integer_minimum_answer":
        # prompt form: For integer x from 0 to HI inclusive, minimize TERMS.
        head = item["prompt"].split("minimize ", 1)[1].split(". Return", 1)[0]
        head = head.replace("^2", "**2")
        hi = int(item["prompt"].split("0 to ", 1)[1].split(" inclusive", 1)[0])
        best = None
        for x in range(hi + 1):
            objective = eval(head, {"__builtins__": {}}, {"x": x})
            if best is None or objective < best[1]:
                best = (x, objective)
        return json.dumps({"x": best[0], "objective": best[1]}, sort_keys=True)
    if task == "squares_array_answer":
        start, end = [int(part) for part in item["prompt"].split("integers ", 1)[1].split(" in ascending", 1)[0].split(" through ")]
        return json.dumps([i * i for i in range(start, end + 1)])
    raise AssertionError("unknown task " + task)


def test_generated_answers_are_recomputed_exactly():
    items = GENERATOR.generate(12)
    assert len(items) == 12
    for item in items:
        assert item["answer"] == _recompute(item)


def test_frozen_benchmark_suite_is_held_out():
    from qwen_learning.benchmark import CASES
    prompts = {case["prompt"] for case in CASES}
    items = GENERATOR.generate(80)
    generated = {item["prompt"] for item in items}
    assert not (generated & prompts)
    # the frozen arithmetic expression must not appear anywhere in training text
    assert not any("137 * 29 - 18" in prompt for prompt in generated)


def test_write_dataset_is_bounded_and_hashed(tmp_path):
    path = tmp_path / "dataset-responses.jsonl"
    summary = GENERATOR.write_dataset(path, 16)
    assert summary["records"] == 16
    assert summary["bytes"] == path.stat().st_size
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 16
    for row in rows:
        assert row["verification"]["kind"] == "exact_python"
        assert row["verification"]["frozen_suite_held_out"] is True
        assert row["messages"][0]["role"] == "user"
        assert row["messages"][1]["content"] == row["target"]["answer"]
    import hashlib
    assert summary["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_generate_rejects_out_of_bounds():
    for bad in (0, 3, 401):
        with pytest.raises(ValueError):
            GENERATOR.generate(bad)


def test_pipeline_training_text_prefers_chat_messages():
    pipeline = _load("helix_finetune_pipeline", "finetune_pipeline.py")
    record = {"task": "x", "input": {"a": 1}, "target": {"answer": "2"},
              "messages": [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": "2"}]}

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            assert tokenize is False and add_generation_prompt is False
            return "CHAT:" + messages[1]["content"]

    assert pipeline._training_text(record, Tokenizer()) == "CHAT:2"
    # no tokenizer / tokenizer failure falls back to the documented text
    assert pipeline._training_text(record).startswith("Task: x")
    class Broken:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("no template")
    assert pipeline._training_text(record, Broken()).startswith("Task: x")
    plain = {"task": "t", "input": {"b": 2}, "target": {"answer": "3"}}
    assert "Verified target" in pipeline._training_text(plain)


def test_pipeline_load_records_filters_and_bounds(tmp_path, monkeypatch):
    pipeline = _load("helix_finetune_pipeline2", "finetune_pipeline.py")
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join([
        json.dumps({"task": "a", "target": {"answer": "1"}}),
        "not json",
        json.dumps({"task": "b"}),
        json.dumps({"task": "c", "target": {"answer": "3"}}),
    ]) + "\n", encoding="utf-8")
    monkeypatch.setattr(pipeline, "DATASET", path)
    records = pipeline._load_records()
    assert [row["task"] for row in records] == ["a", "c"]


def test_pipeline_step_count_respects_env(tmp_path, monkeypatch):
    monkeypatch.setenv("FINETUNE_MAX_STEPS", "80")
    monkeypatch.setenv("FINETUNE_SELF_TUNE", "off")
    pipeline = _load("helix_finetune_pipeline4", "finetune_pipeline.py")
    steps, learning_rate = pipeline._self_tuned()
    assert steps == 80
    assert learning_rate > 0


def test_pipeline_out_dir_is_env_overridable(tmp_path, monkeypatch):
    pytest.importorskip("pytest")
    # The module reads FINETUNE_OUT_DIR at import time; load a fresh copy.
    monkeypatch.setenv("FINETUNE_OUT_DIR", str(tmp_path / "ft-out"))
    pipeline = _load("helix_finetune_pipeline3", "finetune_pipeline.py")
    assert pipeline.OUT_DIR == tmp_path / "ft-out"
