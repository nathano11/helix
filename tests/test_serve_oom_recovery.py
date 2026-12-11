"""CPU-only tests for the :8000 server's CUDA-OOM recovery (evict prefix cache, gc, empty_cache, retry once, else 503).

Set `S5_MODULE_FILE=<path>` to run the same tests against another copy of `serve_compressed_5090.py`
(used to prove the tests fail on the pre-fix server).
"""
from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest
import torch

if os.environ.get("S5_MODULE_FILE"):
    _spec = importlib.util.spec_from_file_location("s5_alt", os.environ["S5_MODULE_FILE"])
    s5 = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
    sys.modules["s5_alt"] = s5
    _spec.loader.exec_module(s5)  # type: ignore[union-attr]
else:
    from scripts import serve_compressed_5090 as s5


def _oom() -> BaseException:
    return torch.cuda.OutOfMemoryError(
        "CUDA out of memory. Tried to allocate 2.00 MiB. GPU 0 has a total capacity of 31.82 GiB of which 0 bytes is free."
    )


class _FakeNative:
    def __init__(self) -> None:
        self.clear_prefix_calls = 0

    def clear_prefix_cache(self) -> None:
        self.clear_prefix_calls += 1


def _result() -> Any:
    return s5.GenerationResult(
        text="42",
        token_ids=[1, 2],
        prompt_tokens=3,
        completion_tokens=2,
        finish_reason="stop",
        elapsed_ms=1.0,
        tok_per_s=2.0,
        kernel_dispatch={},
        xnor_skip_fraction=0.0,
        kv_mode="fractal100m",
        kv_resident_bytes=0,
        vram_telemetry={},
    )


class _FakeRuntime:
    """Raises `plan[i]` (an exception) or returns a result on the i-th call (last entry repeats)."""

    model_id = "fake-model"

    def __init__(self, plan: list[Any]) -> None:
        self.plan = plan
        self.calls = 0
        self._native_qwen4 = _FakeNative()

    @contextlib.contextmanager
    def acquire_foreground_lease(self, source: str = "chat"):
        yield

    def _next(self) -> Any:
        item = self.plan[min(self.calls, len(self.plan) - 1)]
        self.calls += 1
        return item

    def generate_chat(self, messages, **kw):
        item = self._next()
        if isinstance(item, BaseException):
            raise item
        return _result()

    def stream_generate_chat(self, messages, **kw):
        item = self._next()
        if isinstance(item, BaseException):
            raise item
        yield {"type": "delta", "text": "hi"}
        yield {"type": "done", "result": _result()}


@pytest.fixture()
def spy(monkeypatch):
    counts = {"gc": 0, "empty_cache": 0}
    real_gc = gc.collect

    def _gc(*a: Any, **k: Any) -> int:
        counts["gc"] += 1
        return real_gc(*a, **k)

    monkeypatch.setattr(gc, "collect", _gc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: counts.__setitem__("empty_cache", counts["empty_cache"] + 1))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 28.9 * 1024**3)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 29.2 * 1024**3)
    return counts


@contextlib.contextmanager
def _serve(rt: _FakeRuntime):
    srv = s5.CompressedModelHTTPServer(("127.0.0.1", 0), rt)  # type: ignore[arg-type]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def _post(base: str, stream: bool = False) -> tuple[int, dict[str, str], str]:
    body = {"model": "fake-model", "messages": [{"role": "user", "content": "hi"}], "stream": stream}
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read().decode("utf-8", errors="replace")


def test_oom_once_then_success_evicts_cache_and_retries_once(spy) -> None:
    rt = _FakeRuntime([_oom(), "ok"])
    with _serve(rt) as base:
        status, _, raw = _post(base)
    assert status == 200, raw
    assert json.loads(raw)["choices"][0]["message"]["content"] == "42"
    assert rt.calls == 2
    assert rt._native_qwen4.clear_prefix_calls >= 1
    assert spy["gc"] >= 1
    assert spy["empty_cache"] >= 1


def test_oom_text_runtimeerror_is_also_retried(spy) -> None:
    rt = _FakeRuntime([RuntimeError("CUDA error: out of memory"), "ok"])
    with _serve(rt) as base:
        status, _, raw = _post(base)
    assert status == 200, raw
    assert rt.calls == 2
    assert rt._native_qwen4.clear_prefix_calls >= 1


def test_persistent_oom_returns_503_with_retry_after_not_500(spy, capfd) -> None:
    rt = _FakeRuntime([_oom()])
    with _serve(rt) as base:
        status, headers, raw = _post(base)
    assert status == 503, raw
    assert {k.lower(): v for k, v in headers.items()}.get("retry-after") == "30"
    err = json.loads(raw)["error"]
    assert err["code"] == 503 and "out of memory" in err["message"].lower()
    assert rt.calls == 2  # original + exactly ONE retry
    assert rt._native_qwen4.clear_prefix_calls >= 2
    assert spy["empty_cache"] >= 2
    log = capfd.readouterr().err
    assert "[HELIX-5090][oom-503]" in log and "allocated=" in log and "reserved=" in log


def test_non_oom_error_is_500_not_retried_and_still_releases_memory(spy) -> None:
    rt = _FakeRuntime([ValueError("boom")])
    with _serve(rt) as base:
        status, _, raw = _post(base)
    assert status == 500, raw
    assert "boom" in raw
    assert rt.calls == 1
    assert rt._native_qwen4.clear_prefix_calls == 0  # prefix cache only evicted on OOM
    assert spy["gc"] >= 1 and spy["empty_cache"] >= 1  # request scratch released on ANY exception


def test_stream_oom_cannot_retry_but_frees_memory_and_evicts_prefix_cache(spy) -> None:
    rt = _FakeRuntime([_oom()])
    with _serve(rt) as base:
        status, _, raw = _post(base, stream=True)
    assert status == 200  # SSE headers already sent
    assert "HELIX runtime error" in raw and "OutOfMemoryError" in raw
    assert rt.calls == 1
    assert rt._native_qwen4.clear_prefix_calls >= 1
    assert spy["empty_cache"] >= 1


def test_is_cuda_oom_helper() -> None:
    assert s5._is_cuda_oom(_oom())
    assert s5._is_cuda_oom(RuntimeError("CUDA out of memory"))
    assert not s5._is_cuda_oom(RuntimeError("something else"))
    assert not s5._is_cuda_oom(None)
    try:
        try:
            raise _oom()
        except BaseException as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        assert s5._is_cuda_oom(wrapped)
