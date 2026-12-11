"""Runnability check for local model directories + every call site wired to it.

A config-only / partially downloaded dir (e.g. a parked DeepSeek-V3-0324 download) must never be
treated as a runnable model.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from qwen_learning.model_dir_check import check_model_dir_runnable

ROOT = Path(__file__).resolve().parents[1]


def _meta(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"model_type": "deepseek_v3"}\n', encoding="utf-8")
    (d / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (d / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")


def _index(d: Path, shards: list[str], name: str = "model.safetensors.index.json") -> None:
    wm = {f"layer.{i}.weight": s for i, s in enumerate(shards)}
    (d / name).write_text(json.dumps({"metadata": {}, "weight_map": wm}), encoding="utf-8")


def _safetensors_bytes(n_data: int = 64) -> bytes:
    """Minimal valid safetensors file: u64-LE header length + JSON header + raw data."""
    header = json.dumps({"w": {"dtype": "F32", "shape": [n_data // 4], "data_offsets": [0, n_data]}}).encode()
    return len(header).to_bytes(8, "little") + header + b"\x00" * n_data


def _blob(p: Path, n: int = 64) -> None:
    """A tiny file that passes the header check for its format (content is otherwise fake)."""
    suf = p.suffix.lower()
    if suf == ".safetensors":
        p.write_bytes(_safetensors_bytes(n))
    elif suf == ".gguf":
        p.write_bytes(b"GGUF" + b"\x03\x00\x00\x00" + b"\x00" * n)
    elif suf in (".bin", ".pt", ".pth"):
        p.write_bytes(b"PK\x03\x04" + b"\x01" * n)
    else:
        p.write_bytes(b"\x01" * n)


# ----------------------------------------------------------------------------------------------
# the helper itself
# ----------------------------------------------------------------------------------------------
def test_config_only_dir_is_not_runnable(tmp_path: Path):
    _meta(tmp_path / "m")
    assert check_model_dir_runnable(tmp_path / "m") == (False, "config_only")


def test_not_a_directory_and_empty_dir(tmp_path: Path):
    assert check_model_dir_runnable(tmp_path / "nope") == (False, "not_a_directory")
    (tmp_path / "f.bin").write_bytes(b"x")
    assert check_model_dir_runnable(tmp_path / "f.bin") == (False, "not_a_directory")
    (tmp_path / "empty").mkdir()
    assert check_model_dir_runnable(tmp_path / "empty") == (False, "no_weights")


def test_single_file_safetensors_is_runnable(tmp_path: Path):
    _meta(tmp_path)
    _blob(tmp_path / "model.safetensors")
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


def test_complete_sharded_is_runnable(tmp_path: Path):
    _meta(tmp_path)
    shards = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    _index(tmp_path, shards)
    for s in shards:
        _blob(tmp_path / s)
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


def test_pytorch_bin_index_complete_and_missing(tmp_path: Path):
    _meta(tmp_path)
    shards = ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"]
    _index(tmp_path, shards, "pytorch_model.bin.index.json")
    _blob(tmp_path / shards[0])
    # loose, split .bin shards must NOT be counted as standalone weights when the index is incomplete
    assert check_model_dir_runnable(tmp_path) == (False, "missing_shards: 1")
    _blob(tmp_path / shards[1])
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


def test_index_with_missing_shard_is_not_runnable(tmp_path: Path):
    _meta(tmp_path)
    shards = [f"model-0000{i}-of-00004.safetensors" for i in (1, 2, 3, 4)]
    _index(tmp_path, shards)
    _blob(tmp_path / shards[0])
    _blob(tmp_path / shards[1])
    assert check_model_dir_runnable(tmp_path) == (False, "missing_shards: 2")


def test_zero_byte_shard_is_not_runnable(tmp_path: Path):
    _meta(tmp_path)
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    _index(tmp_path, shards)
    _blob(tmp_path / shards[0])
    (tmp_path / shards[1]).write_bytes(b"")
    assert check_model_dir_runnable(tmp_path) == (False, "empty_weight_files: 1")


def test_zero_byte_single_file_is_not_runnable(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert check_model_dir_runnable(tmp_path) == (False, "empty_weight_files: 1")


def test_gguf_is_runnable_and_empty_gguf_is_not(tmp_path: Path):
    (tmp_path / "a").mkdir()
    _blob(tmp_path / "a" / "model-Q8_0.gguf")
    assert check_model_dir_runnable(tmp_path / "a") == (True, "ok")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "model-Q8_0.gguf").write_bytes(b"")
    assert check_model_dir_runnable(tmp_path / "b") == (False, "empty_weight_files: 1")


def test_split_gguf_requires_every_part(tmp_path: Path):
    d = tmp_path / "split"
    d.mkdir()
    _blob(d / "Qwen-00001-of-00003.gguf")
    _blob(d / "Qwen-00003-of-00003.gguf")
    assert check_model_dir_runnable(d) == (False, "missing_shards: 1")
    _blob(d / "Qwen-00002-of-00003.gguf")
    assert check_model_dir_runnable(d) == (True, "ok")
    # uppercase "-OF-" is the same split; a degenerate "-of-00000" never counts as complete
    u = tmp_path / "upper"
    u.mkdir()
    _blob(u / "Q-00001-OF-00002.GGUF")
    assert check_model_dir_runnable(u) == (False, "missing_shards: 1")
    z = tmp_path / "zero"
    z.mkdir()
    _blob(z / "Q-00001-of-00000.gguf")
    assert check_model_dir_runnable(z)[0] is False


def test_lfs_pointer_stub_is_not_a_weight(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 123456789\n"
    )
    assert check_model_dir_runnable(tmp_path) == (False, "empty_weight_files: 1")


def test_adapter_only_and_trainer_state_dirs_are_not_base_models(tmp_path: Path):
    a = tmp_path / "lora"
    a.mkdir()
    _blob(a / "adapter_model.safetensors")
    _blob(a / "adapter_model.bin")
    assert check_model_dir_runnable(a)[0] is False
    s = tmp_path / "state"
    s.mkdir()
    _blob(s / "rng_state_0.pth")
    _blob(s / "rng_state_1.pth")
    assert check_model_dir_runnable(s)[0] is False


def test_broken_index_is_not_rescued_by_a_stray_loose_weight(tmp_path: Path):
    _meta(tmp_path)
    _index(tmp_path, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    _blob(tmp_path / "model.safetensors")
    assert check_model_dir_runnable(tmp_path) == (False, "missing_shards: 2")


def test_index_shard_names_cannot_escape_the_directory(tmp_path: Path):
    outside = tmp_path / "outside.safetensors"
    _blob(outside)
    d = tmp_path / "m"
    _meta(d)
    _index(d, ["../outside.safetensors", "..\\outside.safetensors", str(outside)])
    assert check_model_dir_runnable(d) == (False, "missing_shards: 3")


def test_mmproj_alone_is_not_a_model(tmp_path: Path):
    _blob(tmp_path / "mmproj-BF16.gguf")
    assert check_model_dir_runnable(tmp_path)[0] is False


def test_other_non_index_weight_formats_are_runnable(tmp_path: Path):
    for i, name in enumerate(("w.bin", "w.pt", "w.pth", "w.onnx")):
        d = tmp_path / f"d{i}"
        d.mkdir()
        _blob(d / name)
        assert check_model_dir_runnable(d) == (True, "ok"), name
    d = tmp_path / "train"
    d.mkdir()
    _blob(d / "training_args.bin")
    _blob(d / "optimizer.pt")
    assert check_model_dir_runnable(d)[0] is False


def test_incomplete_partial_download_is_not_runnable(tmp_path: Path):
    _meta(tmp_path)
    dl = tmp_path / ".cache" / "huggingface" / "download"
    dl.mkdir(parents=True)
    _blob(dl / "model-00001-of-00003.safetensors.incomplete", 4096)
    (dl / "model-00001-of-00003.safetensors.lock").write_bytes(b"")
    assert check_model_dir_runnable(tmp_path) == (False, "incomplete_download")


def test_partial_and_cache_files_never_count_as_weights(tmp_path: Path):
    _meta(tmp_path)
    _blob(tmp_path / "model.safetensors.incomplete", 4096)
    _blob(tmp_path / "model.safetensors.lock", 4096)
    (tmp_path / ".cache").mkdir()
    _blob(tmp_path / ".cache" / "model.safetensors")
    ok, reason = check_model_dir_runnable(tmp_path)
    assert ok is False and reason == "incomplete_download"


def test_parked_deepseek_download_layout_is_not_runnable(tmp_path: Path):
    """Mirror of a parked `huggingface-cli download --local-dir` of DeepSeek-V3-0324."""
    d = tmp_path / "DeepSeek-V3-0324"
    _meta(d)
    for extra in ("configuration_deepseek.py", "modeling_deepseek.py", "README.md", "LICENSE"):
        (d / extra).write_text("x\n", encoding="utf-8")
    shards = [f"model-{i:05d}-of-000163.safetensors" for i in range(1, 164)]
    _index(d, shards)
    _blob(d / shards[0])  # one shard finished
    dl = d / ".cache" / "huggingface" / "download"
    dl.mkdir(parents=True)
    _blob(dl / (shards[1] + ".incomplete"), 8192)
    (dl / "config.json.metadata").write_text("meta\n", encoding="utf-8")
    ok, reason = check_model_dir_runnable(d)
    assert ok is False and reason == "missing_shards: 162"


def test_in_progress_deepseek_v41_flash_download_layout(tmp_path: Path):
    """Mirror of the real Spark dir /home/nollspark/models/DeepSeek-V4.1-Flash-1017 observed
    mid-`snapshot_download`: metadata + code/doc subfolders, NO index yet, 48 shard locks and
    several `.incomplete` blobs under `.cache/huggingface/download`."""
    d = tmp_path / "DeepSeek-V4.1-Flash-1017"
    _meta(d)
    for name in ("chat_template.jinja", "README.md", "LICENSE", ".gitattributes"):
        (d / name).write_text("x\n", encoding="utf-8")
    for sub in ("encoding", "inference"):
        (d / sub).mkdir()
        (d / sub / "convert.py").write_text("x\n", encoding="utf-8")
    dl = d / ".cache" / "huggingface" / "download"
    dl.mkdir(parents=True)
    _blob(dl / "8a5ne5xh=.e8e901b3.469e5e52.incomplete", 8192)
    (dl / "aF_wE5oO=.7bf5f7af.077cfac1.incomplete").write_bytes(b"")
    for i in range(1, 49):
        (dl / f"model-{i:05d}-of-00048.safetensors.lock").write_bytes(b"")
    (dl / "config.json.metadata").write_text("meta\n", encoding="utf-8")
    assert check_model_dir_runnable(d) == (False, "incomplete_download")
    # once the download finishes and the index + shards land, the same dir is runnable
    shutil_rm = __import__("shutil").rmtree
    shutil_rm(d / ".cache")
    shards = [f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)]
    _index(d, shards)
    for s in shards:
        _blob(d / s)
    assert check_model_dir_runnable(d) == (True, "ok")


def test_diffusers_layout(tmp_path: Path):
    d = tmp_path / "pipe"
    (d / "unet").mkdir(parents=True)
    (d / "text_encoder").mkdir()
    (d / "scheduler").mkdir()
    (d / "model_index.json").write_text("{}\n", encoding="utf-8")
    (d / "scheduler" / "scheduler_config.json").write_text("{}\n", encoding="utf-8")
    for comp in ("unet", "text_encoder"):
        (d / comp / "config.json").write_text("{}\n", encoding="utf-8")
        _blob(d / comp / "diffusion_pytorch_model.safetensors")
    assert check_model_dir_runnable(d) == (True, "ok")
    # one component loses its weights -> not runnable, even though another component is fine
    (d / "text_encoder" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
    assert check_model_dir_runnable(d) == (False, "empty_weight_files: 1")
    (d / "text_encoder" / "diffusion_pytorch_model.safetensors").unlink()
    assert check_model_dir_runnable(d) == (False, "config_only")


def test_model_index_with_top_level_weights_and_no_components(tmp_path: Path):
    (tmp_path / "model_index.json").write_text("{}\n", encoding="utf-8")
    _blob(tmp_path / "transformer.safetensors")
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


# ---- one-level subfolder fallback --------------------------------------------------------------
def test_weights_one_subfolder_deep_are_accepted(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / "UD-Q8_K_XL").mkdir()
    _blob(tmp_path / "UD-Q8_K_XL" / "Qwen4-UD-Q8_K_XL-00001-of-00002.gguf")
    _blob(tmp_path / "UD-Q8_K_XL" / "Qwen4-UD-Q8_K_XL-00002-of-00002.gguf")
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


def test_subfolder_fallback_is_one_level_only(tmp_path: Path):
    _meta(tmp_path)
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    _blob(deep / "model.safetensors")
    assert check_model_dir_runnable(tmp_path) == (False, "config_only")


def test_config_only_root_with_code_and_doc_subfolders_stays_config_only(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / "figures").mkdir()
    _blob(tmp_path / "figures" / "benchmark.png")
    (tmp_path / "inference").mkdir()
    (tmp_path / "inference" / "convert.py").write_text("x\n", encoding="utf-8")
    assert check_model_dir_runnable(tmp_path) == (False, "config_only")


def test_subfolder_does_not_rescue_a_partial_sharded_root(tmp_path: Path):
    _meta(tmp_path)
    _index(tmp_path, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    (tmp_path / "other").mkdir()
    _blob(tmp_path / "other" / "model.safetensors")
    assert check_model_dir_runnable(tmp_path) == (False, "missing_shards: 2")


def test_hidden_cache_subfolder_is_never_a_fallback(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / ".cache" / "x").mkdir(parents=True)
    _blob(tmp_path / ".cache" / "x" / "model.safetensors")
    assert check_model_dir_runnable(tmp_path)[0] is False


# ----------------------------------------------------------------------------------------------
# regression: one test per wired call site -- a config-only dir is rejected
# ----------------------------------------------------------------------------------------------
def test_callsite_media_runtime_rejects_config_only_dir(tmp_path: Path):
    from qwen_learning.compressed_media_specialists_runtime import (
        _dir_looks_like_checkpoint,
        discover_specialist_checkpoints,
    )

    d = tmp_path / "ACE-Step-1.5"
    _meta(d)
    assert _dir_looks_like_checkpoint(d)[0] is False
    found = discover_specialist_checkpoints(search_roots=[tmp_path])
    ace = found["ace-step-1.5"]
    assert ace.found is False and ace.checkpoint_kind == "missing"
    assert "config_only" in (ace.integrity_error or "")
    # ...and the same dir with real weights is found
    _blob(d / "model.safetensors")
    assert discover_specialist_checkpoints(search_roots=[tmp_path])["ace-step-1.5"].found is True


def test_callsite_portable_backbone_skips_config_only_dir(tmp_path: Path):
    from qwen_learning.unified_omni_model import resolve_portable_backbone_source

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "unified_omni_config.json").write_text(
        json.dumps({"backbone_model_name": "Fake-Org/Fake-Model-7B", "backbone_revision": "main"}),
        encoding="utf-8",
    )
    models = tmp_path / "models"
    _meta(models / "Fake-Model-7B")
    res = resolve_portable_backbone_source(ckpt, models_root=models, hf_cache_dir=tmp_path / "hub")
    assert res["resolved_kind"] == "huggingface_hub" and res["local_path"] is None
    assert res["skipped_candidates"] == [{"path": str(models / "Fake-Model-7B"), "reason": "config_only"}]
    # falls through to the next candidate when it is runnable
    (models / "Fake-Model-7B-HF").mkdir()
    _blob(models / "Fake-Model-7B-HF" / "model.safetensors")
    res2 = resolve_portable_backbone_source(ckpt, models_root=models, hf_cache_dir=tmp_path / "hub")
    assert res2["resolved_kind"] == "local_models_dir"
    assert res2["local_path"] == str(models / "Fake-Model-7B-HF")
    # an explicit override that is config-only is not returned either
    res3 = resolve_portable_backbone_source(
        ckpt, local_override=models / "Fake-Model-7B", models_root=tmp_path / "none", hf_cache_dir=tmp_path / "hub"
    )
    assert res3["resolved_kind"] == "huggingface_hub"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_t_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_callsite_run_sleep_cycle_fails_fast_on_config_only_base_model(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script("run_sleep_cycle")
    bad = tmp_path / "DeepSeek-V3-0324"
    _meta(bad)
    monkeypatch.delenv("FINETUNE_BASE_MODEL", raising=False)
    with pytest.raises(mod.BaseModelNotRunnable) as ei:
        mod._discover_base_model(str(bad))
    assert ei.value.reason == "config_only" and str(bad) in str(ei.value)
    # same for the env var
    monkeypatch.setenv("FINETUNE_BASE_MODEL", str(bad))
    with pytest.raises(mod.BaseModelNotRunnable):
        mod._discover_base_model(None)
    # CLI: one clear JSON error, exit code 2, nothing started
    monkeypatch.setattr(sys, "argv", ["run_sleep_cycle.py", "--state-dir", str(tmp_path / "st"), "--base-model", str(bad)])
    assert mod.main() == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "base_model_not_runnable" and out["reason"] == "config_only" and out["base_model"] == str(bad)
    # a runnable dir is still selected
    good = tmp_path / "good"
    _meta(good)
    _blob(good / "model.safetensors")
    assert mod._discover_base_model(str(good)) == good


def test_callsite_omni_gateway_sleep_rejects_config_only_base_model(tmp_path: Path):
    import threading
    from http.server import ThreadingHTTPServer
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from qwen_learning.omni_harness import create_omni_http_handler

    bad = tmp_path / "DeepSeek-V3-0324"
    _meta(bad)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), create_omni_http_handler(tmp_path / "st", token="tok"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        req = Request(
            f"http://127.0.0.1:{srv.server_address[1]}/api/omni/sleep",
            data=json.dumps({"base_model_dir": str(bad)}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Qwen-Token": "tok"},
            method="POST",
        )
        with pytest.raises(HTTPError) as ei:
            urlopen(req, timeout=10)
        assert ei.value.code == 422
        body = json.loads(ei.value.read().decode("utf-8"))
        ei.value.close()
        assert body["status"] == "base_model_not_runnable" and body["reason"] == "config_only"
        assert body["base_model"] == str(bad)
    finally:
        srv.shutdown()
        srv.server_close()


def test_callsite_finetune_pipeline_fails_fast_on_config_only_base_model(tmp_path: Path, monkeypatch, capsys):
    bad = tmp_path / "DeepSeek-V3-0324"
    _meta(bad)
    monkeypatch.setenv("FINETUNE_BASE_MODEL", str(bad))
    mod = _load_script("finetune_pipeline")
    assert mod.BASE_MODEL == str(bad)
    assert mod.main() == 5
    out = capsys.readouterr().out
    assert "not runnable (config_only)" in out and str(bad) in out
    # an HF repo id is not a local path, so it is not blocked by this check
    monkeypatch.setattr(mod, "BASE_MODEL", "Fake-Org/not-a-local-dir")
    monkeypatch.setattr(mod, "REQUIRED", ["definitely_not_installed_pkg_xyz"])
    assert mod.main() == 0


def test_callsite_node_b_fails_fast_on_config_only_base_model(tmp_path: Path, monkeypatch, capsys):
    mod = _load_script("node_b_scheduled_train")
    bad = tmp_path / "DeepSeek-V3-0324"
    _meta(bad)
    src = tmp_path / "episodes.jsonl"
    src.write_text("{}\n", encoding="utf-8")
    called: list[object] = []
    monkeypatch.setattr(mod, "run_node_b_qlora_nvfp4_cycle", lambda *a, **k: called.append(1) or {"ok": True})
    for argv_base in (["--base-model", str(bad)],):
        monkeypatch.setattr(
            sys, "argv",
            ["node_b_scheduled_train.py", "--state-dir", str(tmp_path / "st"), "--source", str(src), *argv_base],
        )
        assert mod.main() == 2
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "base_model_not_runnable" and out["reason"] == "config_only"
        assert str(bad) in out["error"]
    assert called == []
    # FINETUNE_BASE_MODEL feeds --base-model's default, so it is covered too
    monkeypatch.setenv("FINETUNE_BASE_MODEL", str(bad))
    monkeypatch.setattr(sys, "argv", ["x", "--state-dir", str(tmp_path / "st"), "--source", str(src)])
    assert mod.main() == 2 and called == []
    capsys.readouterr()
    # runnable base model proceeds to the trainer
    good = tmp_path / "good"
    _meta(good)
    _blob(good / "model.safetensors")
    monkeypatch.setattr(sys, "argv", ["x", "--state-dir", str(tmp_path / "st"), "--source", str(src), "--base-model", str(good)])
    assert mod.main() == 0 and called == [1]

# ----------------------------------------------------------------------------------------------
# stub / fake weight files (HF "Entry not found" bodies, HTML error pages, bad headers)
# ----------------------------------------------------------------------------------------------
_HF_STUB = b"Entry not found"


@pytest.mark.parametrize("name", ["model.safetensors", "model-Q8_0.gguf", "pytorch_model.bin", "w.pt", "w.pth"])
@pytest.mark.parametrize("body", [_HF_STUB, b"<!DOCTYPE html><html>404</html>", b"  <html><body>x</body></html>"])
def test_text_stub_weight_files_are_not_runnable(tmp_path: Path, name: str, body: bytes):
    _meta(tmp_path)
    (tmp_path / name).write_bytes(body)
    assert check_model_dir_runnable(tmp_path) == (False, "stub_weight_files: 1")


def test_onnx_text_stub_is_not_runnable_but_binary_onnx_is(tmp_path: Path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "model.onnx").write_bytes(_HF_STUB)
    assert check_model_dir_runnable(a) == (False, "stub_weight_files: 1")
    b = tmp_path / "b"
    b.mkdir()
    (b / "model.onnx").write_bytes(b"\x08\x07\x12\x07pytorch")  # protobuf-ish: no magic to check
    assert check_model_dir_runnable(b) == (True, "ok")


def test_valid_minimal_safetensors_is_runnable(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(_safetensors_bytes(16))
    assert check_model_dir_runnable(tmp_path) == (True, "ok")
    # zero tensors: smallest legal header "{}" (N=2) with no data
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


def test_gguf_magic_file_is_runnable(tmp_path: Path):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


@pytest.mark.parametrize("magic", [b"PK\x03\x04", b"\x80\x02}q\x00"])
def test_zip_or_pickle_bin_files_are_runnable(tmp_path: Path, magic: bytes):
    for name in ("pytorch_model.bin", "w.pt", "w.pth"):
        d = tmp_path / name
        d.mkdir()
        (d / name).write_bytes(magic + b"\x00" * 32)
        assert check_model_dir_runnable(d) == (True, "ok"), name


@pytest.mark.parametrize("name", ["model.bin", "w.pt", "w.pth"])
def test_safetensors_format_data_under_a_bin_name_is_runnable(tmp_path: Path, name: str):
    d = tmp_path / name
    d.mkdir()
    (d / name).write_bytes(_safetensors_bytes(32))
    assert check_model_dir_runnable(d) == (True, "ok")
    # ...but only with a *valid* header: same name, junk bytes, is still a stub
    (d / name).write_bytes((10**9).to_bytes(8, "little") + b"{" + b"\x00" * 32)
    assert check_model_dir_runnable(d) == (False, "stub_weight_files: 1")


@pytest.mark.parametrize(
    "name, body",
    [
        ("model.bin", b"\x01" * 64),                      # neither zip nor pickle
        ("model.pt", b"hello world, not a checkpoint"),
        ("model.gguf", b"GGML" + b"\x00" * 60),           # wrong magic
        ("model.gguf", b"GGU"),                           # truncated magic
    ],
)
def test_wrong_magic_is_a_stub(tmp_path: Path, name: str, body: bytes):
    (tmp_path / name).write_bytes(body)
    assert check_model_dir_runnable(tmp_path) == (False, "stub_weight_files: 1")


@pytest.mark.parametrize(
    "blob",
    [
        b"\x01" * 64,                                                        # no valid header at all
        b"\x01\x02\x03",                                                     # shorter than the length prefix
        (1).to_bytes(8, "little") + b"{" + b"\x00" * 64,                     # N < 2
        (10**9).to_bytes(8, "little") + b"{" + b"\x00" * 64,                 # N > file size
        (100 * 1024 * 1024 + 1).to_bytes(8, "little") + b"{" + b"\x00" * 64,  # N > 100 MB cap
        (8).to_bytes(8, "little") + b"[1,2,3,4" + b"\x00" * 8,               # header does not start with '{'
        (50).to_bytes(8, "little") + b"{" + b" " * 10,                       # N + 8 > file size (truncated)
    ],
)
def test_bad_safetensors_headers_are_stubs(tmp_path: Path, blob: bytes):
    _meta(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(blob)
    assert check_model_dir_runnable(tmp_path) == (False, "stub_weight_files: 1")


def test_stub_shards_named_by_an_index_are_counted(tmp_path: Path):
    _meta(tmp_path)
    shards = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]
    _index(tmp_path, shards)
    _blob(tmp_path / shards[0])
    (tmp_path / shards[1]).write_bytes(_HF_STUB)
    (tmp_path / shards[2]).write_bytes(b"<html></html>")
    assert check_model_dir_runnable(tmp_path) == (False, "stub_weight_files: 2")
    # missing / empty outrank stubs (they are the more fundamental failure)
    (tmp_path / shards[2]).unlink()
    assert check_model_dir_runnable(tmp_path) == (False, "missing_shards: 1")


def test_split_gguf_with_a_stub_part_is_not_runnable(tmp_path: Path):
    d = tmp_path / "split"
    d.mkdir()
    _blob(d / "Qwen-00001-of-00002.gguf")
    (d / "Qwen-00002-of-00002.gguf").write_bytes(_HF_STUB)
    assert check_model_dir_runnable(d) == (False, "stub_weight_files: 1")
    _blob(d / "Qwen-00002-of-00002.gguf")
    assert check_model_dir_runnable(d) == (True, "ok")


def test_a_real_weight_file_beats_a_stub_next_to_it(tmp_path: Path):
    _meta(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(_HF_STUB)
    _blob(tmp_path / "model-Q8_0.gguf")
    assert check_model_dir_runnable(tmp_path) == (True, "ok")


def test_stubbed_weights_do_not_hide_behind_the_subfolder_fallback(tmp_path: Path):
    _meta(tmp_path)
    sub = tmp_path / "UD-Q8_K_XL"
    sub.mkdir()
    (sub / "model.gguf").write_bytes(_HF_STUB)
    assert check_model_dir_runnable(tmp_path)[0] is False
    assert check_model_dir_runnable(sub) == (False, "stub_weight_files: 1")


def test_only_the_head_of_a_weight_file_is_read(tmp_path: Path):
    """A multi-MB file with a valid header passes without being slurped (read capped at 64 KB)."""
    from qwen_learning import model_dir_check as mdc

    big = tmp_path / "model.safetensors"
    hdr = b'{"w":{"dtype":"U8","shape":[3000000],"data_offsets":[0,3000000]}}'
    with big.open("wb") as fh:
        fh.write(len(hdr).to_bytes(8, "little") + hdr)
        fh.write(b"\x00" * 3_000_000)
    reads: list[int] = []
    real_open = Path.open

    def spy_open(self, mode="r", *a, **k):
        fh = real_open(self, mode, *a, **k)
        if self == big and "b" in mode:
            orig = fh.read

            def read(n=-1):
                reads.append(n)
                return orig(n)

            fh.read = read  # type: ignore[method-assign]
        return fh

    Path.open = spy_open  # type: ignore[method-assign]
    try:
        assert check_model_dir_runnable(tmp_path) == (True, "ok")
    finally:
        Path.open = real_open  # type: ignore[method-assign]
    assert reads and all(0 < n <= mdc._HEAD_BYTES for n in reads), reads
