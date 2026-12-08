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


def _chat_record(prompt="12 + 30", answer="42"):
    return {"task": "arithmetic_answer",
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": answer}],
            "target": {"answer": answer}}


class _FakeChatTokenizer:
    """Character-id tokenizer with plain-string chat templates.

    apply_chat_template(messages, add_generation_prompt=True) returns the
    configured prompt prefix (with a generation prompt), the plain call returns
    the full rendering; encode() is ord() per character so a string prefix is
    also a token prefix unless a test overrides prefix_ids.
    """

    def __init__(self, prefix, full, prefix_ids=None):
        self.prefix = prefix
        self.full = full
        self.prefix_ids = prefix_ids
        self.template_calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        self.template_calls.append((messages, tokenize, add_generation_prompt))
        return self.prefix if add_generation_prompt else self.full

    def encode(self, text, add_special_tokens=True):
        if self.prefix_ids is not None and text == self.prefix:
            return list(self.prefix_ids)
        return [ord(ch) for ch in text]


def test_prompt_masking_sets_prompt_tokens_to_ignore():
    pipeline = _load("helix_finetune_mask1", "finetune_pipeline.py")
    prefix = "<user>12 + 30</user><assistant>"
    full = prefix + "42"
    tokenizer = _FakeChatTokenizer(prefix, full)
    record = _chat_record()
    example = pipeline._supervised_example(record, tokenizer, True)
    assert example == (full, prefix)
    batch = pipeline._tokenize(tokenizer, [example])
    ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    prefix_ids = [ord(ch) for ch in prefix]
    assert ids[:len(prefix_ids)] == prefix_ids
    assert labels[:len(prefix_ids)] == [-100] * len(prefix_ids)
    assert labels[len(prefix_ids):] == ids[len(prefix_ids):]
    assert all(label != -100 for label in labels[len(prefix_ids):])
    assert set(batch["attention_mask"][0]) == {1}
    prefix_calls = [call for call in tokenizer.template_calls
                    if call[2] is True]
    assert len(prefix_calls) == 1
    assert prefix_calls[0][0] == [record["messages"][0]]
    assert prefix_calls[0][1] is False


def test_prompt_masking_pads_only_answer_labels_and_masks_short_rows():
    pipeline = _load("helix_finetune_mask2", "finetune_pipeline.py")
    tokenizer = _FakeChatTokenizer("P|", "P|A")
    record = _chat_record()
    masked = pipeline._supervised_example(record, tokenizer, True)
    plain = "zz"
    batch = pipeline._tokenize(tokenizer, [masked, plain])
    width = len(batch["input_ids"][0])
    assert width == len("P|A")
    assert batch["labels"][0] == [-100, -100, ord("A")]
    assert batch["input_ids"][1] == [ord("z"), ord("z"), 0]
    assert batch["attention_mask"][1] == [1, 1, 0]
    assert batch["labels"][1] == [ord("z"), ord("z"), -100]
    assert len(batch["labels"][0]) == width


def test_prompt_masking_falls_back_to_current_behaviour():
    pipeline = _load("helix_finetune_mask3", "finetune_pipeline.py")
    record = _chat_record()
    tokenizer = _FakeChatTokenizer("P|", "P|A")
    # toggle off / no tokenizer -> plain full text, unmasked tokenization
    assert pipeline._supervised_example(record, tokenizer, False) == "P|A"
    assert pipeline._supervised_example(record, None, True).startswith(
        "Task: arithmetic_answer")
    unmasked = pipeline._tokenize(tokenizer, ["P|A"])
    assert unmasked["labels"][0] == unmasked["input_ids"][0]
    # template string is not a prefix of the full rendering -> fallback
    mismatched = _FakeChatTokenizer("Q|", "P|A")
    assert pipeline._supervised_example(record, mismatched, True) == "P|A"
    # a broken template can only make the sample unmasked
    class Broken:
        def apply_chat_template(self, *args, **kwargs):
            raise ValueError("no chat template")
        def encode(self, text, add_special_tokens=True):
            return [1]
    fallback = pipeline._supervised_example(record, Broken(), True)
    assert fallback.startswith("Task: arithmetic_answer")
    # fewer than two messages: nothing to mask
    single = {"task": "t",
              "messages": [{"role": "user", "content": "q"}],
              "target": {"answer": "a"}}
    assert pipeline._supervised_example(single, tokenizer, True) == "P|A"
    # a prefix that tokenizes differently from the full text is not masked
    bad_ids = _FakeChatTokenizer("P|", "P|A", prefix_ids=[999, 1000])
    example = pipeline._supervised_example(record, bad_ids, True)
    batch = pipeline._tokenize(bad_ids, [example])
    assert batch["labels"][0] == batch["input_ids"][0]
    # prefix equal to the whole text would leave no answer tokens: unmasked
    all_prompt = _FakeChatTokenizer("P|A", "P|A")
    example = pipeline._supervised_example(record, all_prompt, True)
    batch = pipeline._tokenize(all_prompt, [example])
    assert batch["labels"][0] == batch["input_ids"][0]


def test_prompt_masking_uses_the_shared_token_prefix():
    pipeline = _load("helix_finetune_mask4", "finetune_pipeline.py")
    record = _chat_record()
    tokenizer = _FakeChatTokenizer("P|", "P|A")
    # The separately encoded prefix shares only its first token with the full
    # text (a BPE boundary merge): the honest behaviour is to mask exactly the
    # shared prompt tokens and keep the rest trained.
    tokenizer.encode = lambda text, add_special_tokens=True: (
        [ord("P"), 999] if text == "P|" else [ord("P"), ord("|"), ord("A")])
    example = pipeline._supervised_example(record, tokenizer, True)
    batch = pipeline._tokenize(tokenizer, [example])
    assert batch["input_ids"][0] == [ord("P"), ord("|"), ord("A")]
    assert batch["labels"][0] == [-100, ord("|"), ord("A")]


def test_adapter_setting_bounds_and_defaults(monkeypatch):
    pipeline = _load("helix_finetune_bounds", "finetune_pipeline.py")
    for name in ("FINETUNE_LEARNING_RATE", "FINETUNE_LORA_RANK",
                 "FINETUNE_MASK_PROMPTS", "FINETUNE_SELF_TUNE"):
        monkeypatch.delenv(name, raising=False)
    assert pipeline._learning_rate() == pytest.approx(pipeline.TINY_CONFIG["learning_rate"])
    assert pipeline._lora_rank() == pipeline.LORA_CONFIG["r"]
    assert pipeline._mask_prompts_enabled() is True
    for value in (1e-6, 5e-5, 1e-2):
        monkeypatch.setenv("FINETUNE_LEARNING_RATE", str(value))
        assert pipeline._learning_rate() == pytest.approx(value)
    for bad in ("1e-7", "0.0101", "0", "-1", "nan", "inf", "abc"):
        monkeypatch.setenv("FINETUNE_LEARNING_RATE", bad)
        with pytest.raises(ValueError):
            pipeline._learning_rate()
    monkeypatch.delenv("FINETUNE_LEARNING_RATE")
    for value in (1, 8, 64):
        monkeypatch.setenv("FINETUNE_LORA_RANK", str(value))
        assert pipeline._lora_rank() == value
    for bad in ("0", "65", "-1", "8.5", "abc"):
        monkeypatch.setenv("FINETUNE_LORA_RANK", bad)
        with pytest.raises(ValueError):
            pipeline._lora_rank()
    for raw, expected in (("1", True), ("on", True), ("0", False),
                          ("off", False), ("no", False), ("disabled", False),
                          (" false ", False)):
        monkeypatch.setenv("FINETUNE_MASK_PROMPTS", raw)
        assert pipeline._mask_prompts_enabled() is expected
    monkeypatch.setenv("FINETUNE_LORA_RANK", "97")
    with pytest.raises(ValueError):
        pipeline._adapter_settings()


def test_learning_rate_env_overrides_the_default(monkeypatch):
    monkeypatch.setenv("FINETUNE_SELF_TUNE", "off")
    monkeypatch.setenv("FINETUNE_LEARNING_RATE", "1e-5")
    monkeypatch.setenv("FINETUNE_MAX_STEPS", "7")
    pipeline = _load("helix_finetune_lr", "finetune_pipeline.py")
    steps, learning_rate = pipeline._self_tuned()
    assert steps == 7
    assert learning_rate == pytest.approx(1e-5)
    monkeypatch.setenv("FINETUNE_LEARNING_RATE", "1e-1")
    with pytest.raises(ValueError):
        pipeline._self_tuned()


def test_summary_fields_record_mask_lr_and_rank(monkeypatch):
    pipeline = _load("helix_finetune_summary", "finetune_pipeline.py")
    monkeypatch.setenv("FINETUNE_SELF_TUNE", "off")
    monkeypatch.setenv("FINETUNE_MASK_PROMPTS", "0")
    monkeypatch.setenv("FINETUNE_LEARNING_RATE", "5e-5")
    monkeypatch.setenv("FINETUNE_LORA_RANK", "32")
    settings = pipeline._adapter_settings()
    assert settings["mask_prompts"] is False
    assert settings["learning_rate_used"] == pytest.approx(5e-5)
    assert settings["lora_rank"] == 32
    fields = pipeline._summary_metric_fields(settings)
    assert fields == {"mask_prompts": False,
                      "learning_rate_used": pytest.approx(5e-5),
                      "lora_rank": 32}
    summary = {"base_model": "base", "phase": "full", **fields}
    assert json.dumps(summary)  # the summary the pipeline writes stays JSON-safe
    assert {"mask_prompts", "learning_rate_used", "lora_rank"} <= set(summary)


def test_pipeline_out_dir_is_env_overridable(tmp_path, monkeypatch):
    pytest.importorskip("pytest")
    # The module reads FINETUNE_OUT_DIR at import time; load a fresh copy.
    monkeypatch.setenv("FINETUNE_OUT_DIR", str(tmp_path / "ft-out"))
    pipeline = _load("helix_finetune_pipeline3", "finetune_pipeline.py")
    assert pipeline.OUT_DIR == tmp_path / "ft-out"
