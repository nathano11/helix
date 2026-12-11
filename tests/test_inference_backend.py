"""Tests for qwen_learning/inference_backend.py, the migrated call sites, and the intern lock.

All servers are in-process loopback fakes (tests/_fake_llm_server.py)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from _fake_llm_server import FakeLLM, dead_url, lp_entry, oa_reply
from qwen_learning import inference_backend as ib

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


la = _load("local_agent_ib", "scripts/local_agent.py")
ccr = _load("claude_company_router_ib", "scripts/claude_company_router.py")


@pytest.fixture
def fake():
    made: list[FakeLLM] = []

    def _make(*a, **kw) -> FakeLLM:
        f = FakeLLM(*a, **kw)
        made.append(f)
        return f

    yield _make
    for f in made:
        f.close()


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in (ib.ENV_API_KEY, la.ENV_BACKENDS, la.ENV_ROUTER, la.ENV_INTERN_BACKENDS):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(la.ENV_INTERN_LOCK, str(tmp_path / "intern.lock"))


def req(prompt: str = "hi", **kw) -> ib.ChatRequest:
    return ib.ChatRequest.from_prompt(prompt, **kw)


# ----------------------------------------------------------------- request shape


def test_max_tokens_zero_is_omitted_and_positive_sent(fake) -> None:
    f = fake()
    b = ib.OpenAICompatHTTPBackend(f.url)
    b.chat(req(max_tokens=0))
    b.chat(req(max_tokens=64))
    assert "max_tokens" not in f.posts()[0][2]
    assert f.posts()[1][2]["max_tokens"] == 64
    assert f.posts()[0][0] == "/v1/chat/completions"


def test_request_validation() -> None:
    with pytest.raises(ValueError):
        ib.ChatRequest(messages=[])
    with pytest.raises(ValueError):
        req(max_tokens=-1)
    with pytest.raises(ValueError):
        ib.ChatRequest.from_prompt("   ")


def test_decoding_controls_reach_the_wire(fake) -> None:
    f = fake()
    r = req(temperature=0.0, seed=7, logprobs=3, thinking=False, extra={"id_slot": 0, "cache_prompt": False}, system="sys")
    ib.OpenAICompatHTTPBackend(f.url, model="m").chat(r)
    body = f.posts()[0][2]
    assert body["model"] == "m"
    assert body["temperature"] == 0.0 and body["seed"] == 7
    assert body["logprobs"] is True and body["top_logprobs"] == 3
    assert body["id_slot"] == 0 and body["cache_prompt"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": "sys"}


def test_from_anthropic_roundtrip_keeps_tools_and_zero_max_tokens() -> None:
    r = ib.ChatRequest.from_anthropic({
        "model": "claude-haiku-4-5", "max_tokens": 0, "messages": [{"role": "user", "content": "x"}],
        "tools": [{"name": "t", "input_schema": {"type": "object"}}], "stop_sequences": ["END"],
    })
    assert r.max_tokens == 0 and r.model == "claude-haiku-4-5" and r.stop == ["END"]
    oa = r.to_openai("m")
    assert "max_tokens" not in oa and oa["tools"][0]["function"]["name"] == "t" and oa["stop"] == ["END"]


# ----------------------------------------------------------------- response shape


def test_think_splitting_inline_and_reasoning_content(fake) -> None:
    f = fake(oa_reply("<think>plan</think>\n\nanswer"))
    resp = ib.OpenAICompatHTTPBackend(f.url).chat(req())
    assert resp.text == "answer" and resp.thinking == "plan"

    f2 = fake(oa_reply("answer", reasoning="hidden"))
    resp2 = ib.OpenAICompatHTTPBackend(f2.url).chat(req())
    assert resp2.text == "answer" and resp2.thinking == "hidden"
    # pre-opened <think> (only the closing tag appears) and truncated blocks
    assert ib.split_think("plan</think>ans") == ("ans", "plan")
    assert ib.split_think("ans<think>cut off") == ("ans", "cut off")


def test_tool_call_recovery_and_stop_reason(fake) -> None:
    f = fake(oa_reply('Sure.<tool_call><function=get_weather><parameter=city>Paris</parameter></function></tool_call>'))
    resp = ib.OpenAICompatHTTPBackend(f.url).chat(req())
    assert resp.stop_reason == "tool_use"
    assert resp.tool_calls[0]["name"] == "get_weather" and resp.tool_calls[0]["input"] == {"city": "Paris"}
    assert resp.text == "Sure."


def test_timings_and_logprobs_are_normalised(fake) -> None:
    lps = [lp_entry("a", -0.1, {"a": -0.1, "b": -2.5}), lp_entry("b", -0.7)]
    f = fake(oa_reply("ab", logprobs=lps, timings={"prompt_per_second": 900.5, "predicted_per_second": 55.25,
                                                    "prompt_n": 5, "predicted_n": 2}))
    resp = ib.OpenAICompatHTTPBackend(f.url).chat(req())
    assert resp.timings["decode_tps"] == 55.25 and resp.timings["prefill_tps"] == 900.5
    assert resp.timings["prefill_tokens"] == 5
    assert [e["token"] for e in resp.logprobs] == ["a", "b"]
    assert resp.logprobs[0]["top"][1] == {"token": "b", "logprob": -2.5}
    # servers without logprobs/timings degrade to None / {}
    f2 = fake(oa_reply("x"))
    r2 = ib.OpenAICompatHTTPBackend(f2.url).chat(req())
    assert r2.logprobs is None and r2.timings == {}


def test_malformed_bodies_raise_backend_error(fake) -> None:
    for payload in ("not an object", {"choices": []}, {"nothing": 1}):
        f = fake(payload)
        with pytest.raises(ib.BackendError):
            ib.OpenAICompatHTTPBackend(f.url).chat(req())


# ----------------------------------------------------------------- streaming + health


def _sse(body: dict) -> list[str]:
    def ev(obj: dict) -> str:
        return "data: " + json.dumps(obj) + "\n\n"
    return [
        ev({"choices": [{"delta": {"reasoning_content": "th"}}]}),
        ev({"choices": [{"delta": {"content": "hel"}}]}),
        ev({"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]}),
        ev({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            "timings": {"predicted_per_second": 40.0}}),
        "data: [DONE]\n\n",
    ]


def test_stream_chat_yields_deltas_then_done(fake) -> None:
    f = fake(sse=_sse)
    events = list(ib.OpenAICompatHTTPBackend(f.url).stream_chat(req()))
    assert [(e.kind, e.text) for e in events[:3]] == [("thinking", "th"), ("text", "hel"), ("text", "lo")]
    done = events[-1]
    assert done.kind == "done" and done.response.text == "hello" and done.response.thinking == "th"
    assert done.response.output_tokens == 3 and done.response.timings["decode_tps"] == 40.0
    assert f.posts()[0][2]["stream"] is True


def test_health_ok_fallback_and_down(fake) -> None:
    f = fake(get_routes={"/health": (200, {"status": "ok"}), "/slots": (200, [{"is_processing": True}, {"is_processing": False}])})
    h = ib.OpenAICompatHTTPBackend(f.url, probe_slots=True).health()
    assert h.ok and h.detail["slots_total"] == 2 and h.detail["slots_busy"] == 1

    f2 = fake(get_routes={"/v1/models": (200, {"data": []})})  # /health 404 -> /v1/models
    assert ib.OpenAICompatHTTPBackend(f2.url).health().ok

    f3 = fake(get_routes={"/health": (200, {"status": "loading model"})})
    assert not ib.OpenAICompatHTTPBackend(f3.url).health().ok

    down = ib.OpenAICompatHTTPBackend(dead_url(), timeout=3).health()
    assert not down.ok and down.error


# ----------------------------------------------------------------- pool, receipts


def test_pool_failover_records_attempts_and_receipt(fake) -> None:
    bad = fake((500, {"error": "boom"}))
    good = fake(oa_reply("ok", timings={"predicted_per_second": 12.0, "prompt_per_second": 300.0}))
    dead = dead_url()
    pool = ib.BackendPool([
        ib.OpenAICompatHTTPBackend(bad.url), ib.OpenAICompatHTTPBackend(dead, timeout=3), ib.OpenAICompatHTTPBackend(good.url),
    ])
    r = pool.chat(req("say hi"))
    assert r.backend == good.url and r.text == "ok" and r.mode == "direct"
    assert [a["url"] for a in r.attempts] == [bad.url, dead]
    assert "500" in r.attempts[0]["error"]
    assert r.prompt_sha256 == hashlib.sha256(b"say hi").hexdigest()
    assert r.response_sha256 == hashlib.sha256(b"ok").hexdigest()
    assert r.input_tokens == 5 and r.output_tokens == 2
    assert r.decode_tps == 12.0 and r.prefill_tps == 300.0 and isinstance(r.latency_s, float)
    d = r.to_dict()
    assert "thinking" not in d and "x-api-key" not in json.dumps(d)
    assert r.to_dict(include_thinking=True)["thinking"] == ""


def test_pool_all_fail_raises_with_attempts(fake) -> None:
    bad = fake((500, {"error": "boom"}))
    dead = dead_url()
    pool = ib.BackendPool([ib.OpenAICompatHTTPBackend(bad.url), ib.OpenAICompatHTTPBackend(dead, timeout=3)])
    with pytest.raises(ib.AllBackendsFailed) as exc:
        pool.chat(req())
    assert [a["url"] for a in exc.value.attempts] == [bad.url, dead]
    with pytest.raises(ValueError):
        ib.BackendPool([]).chat(req())


def test_pool_rotation_and_stream_failover(fake) -> None:
    a, b = fake(oa_reply("A")), fake(oa_reply("B"))
    pool = ib.BackendPool([ib.OpenAICompatHTTPBackend(a.url), ib.OpenAICompatHTTPBackend(b.url)], rotate=True)
    assert [pool.chat(req()).text for _ in range(3)] == ["A", "B", "A"]

    dead = dead_url()
    good = fake(sse=_sse)
    spool = ib.BackendPool([ib.OpenAICompatHTTPBackend(dead, timeout=3), ib.OpenAICompatHTTPBackend(good.url)])
    assert list(spool.stream_chat(req()))[-1].response.text == "hello"


def test_anthropic_backend_key_header_and_no_stream(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    f = fake({"content": [{"type": "text", "text": "final"}], "usage": {"input_tokens": 7, "output_tokens": 3},
              "stop_reason": "end_turn"})
    b = ib.AnthropicMessagesHTTPBackend(f.url)
    assert b.chat(req(max_tokens=0)).text == "final"
    assert "x-api-key" not in f.posts()[0][1] and "max_tokens" not in f.posts()[0][2]
    monkeypatch.setenv(ib.ENV_API_KEY, "secret-123")
    r = ib.BackendPool([b]).chat(req())
    assert f.posts()[1][1]["x-api-key"] == "secret-123" and "secret-123" not in json.dumps(r.to_dict())
    assert f.posts()[1][0] == "/v1/messages" and r.mode == "router" and r.model == "helix-local"
    with pytest.raises(NotImplementedError):
        list(b.stream_chat(req()))


def test_taurus_stub_and_protocol() -> None:
    t = ib.TaurusNativeBackend()
    for call in (lambda: t.chat(req()), lambda: list(t.stream_chat(req())), t.health):
        with pytest.raises(NotImplementedError):
            call()
    assert t.capabilities()["implemented"] is False
    assert isinstance(t, ib.InferenceBackend) and isinstance(ib.OpenAICompatHTTPBackend("http://x"), ib.InferenceBackend)
    assert isinstance(ib.make_backend("http://x", "native"), ib.TaurusNativeBackend)
    with pytest.raises(ValueError):
        ib.make_backend("http://x", "bogus")


# ----------------------------------------------------------------- migrated call sites


def test_router_state_call_local_failover_and_stats(fake) -> None:
    bad = fake((500, {"error": "x"}))
    good = fake(oa_reply("routed", prompt_tokens=11, completion_tokens=4))
    st = ccr.RouterState(local_backends=[bad.url, good.url], local_model="qwen4-35b-a3b",
                         anthropic_upstream="http://unused", route_all_local=False)
    out = st.call_local({"model": "claude-haiku-4-5", "max_tokens": 0, "messages": [{"role": "user", "content": "q"}]})
    assert out["content"][0]["text"] == "routed" and out["model"] == "claude-haiku-4-5"
    assert out["usage"] == {"input_tokens": 11, "output_tokens": 4}
    assert st.stats["local_requests"] == 1 and st.stats["local_input_tokens"] == 11
    assert all("max_tokens" not in p[2] for p in good.posts())


def test_router_state_call_local_all_fail_counts_error() -> None:
    st = ccr.RouterState(local_backends=[dead_url()], local_model="m", anthropic_upstream="http://u", route_all_local=False)
    with pytest.raises(RuntimeError, match="All local HELIX backends failed"):
        st.call_local({"model": "x", "messages": [{"role": "user", "content": "q"}]})
    assert st.stats["local_errors"] == 1 and st.stats["local_requests"] == 0


def test_local_agent_receipt_is_contract_receipt(fake) -> None:
    f = fake(oa_reply("hello", timings={"predicted_per_second": 9.5}))
    r = la.ask_local("say hi", router=None, backends=[f.url])
    assert r["text"] == "hello" and r["mode"] == "direct" and r["decode_tps"] == 9.5
    assert r["prompt_sha256"] == hashlib.sha256(b"say hi").hexdigest() and r["attempts"] == []


# ----------------------------------------------------------------- --intern preset + lock


def test_intern_preset_defaults_and_env(fake, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    f = fake()
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f.url)
    assert la.main(["--intern", "draft this"]) == 0
    assert capsys.readouterr().out.strip() == "hello"
    path, _, body = f.posts()[0]
    assert path == "/v1/chat/completions" and body["max_tokens"] == 2048
    # explicit flags still win, --max-tokens 0 stays unbounded
    assert la.main(["--intern", "again", "--max-tokens", "0"]) == 0
    assert "max_tokens" not in f.posts()[1][2]
    assert la.DEFAULT_INTERN_BACKENDS == "http://127.0.0.1:18091" and la.INTERN_TIMEOUT == 300.0
    assert la.main(["--intern", "x", "--router", "http://127.0.0.1:1"]) == 2


def test_intern_defaults_to_thinking_off_and_flag_overrides(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    f = fake()
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f.url)
    assert la.main(["--intern", "q"]) == 0
    assert f.posts()[0][2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert la.main(["--intern", "q", "--intern-thinking", "on"]) == 0
    assert f.posts()[1][2]["chat_template_kwargs"] == {"enable_thinking": True}
    assert la.main(["--intern", "q", "--intern-thinking", "off"]) == 0
    assert f.posts()[2][2]["chat_template_kwargs"] == {"enable_thinking": False}
    # non-intern calls leave the server default alone; the flag needs --intern
    assert la.main(["q", "--no-router", "--backends", f.url]) == 0
    assert "chat_template_kwargs" not in f.posts()[3][2]
    assert la.main(["q", "--no-router", "--backends", f.url, "--intern-thinking", "on"]) == 2


def _length_then(answer_after: str, calls: list[int]):
    """Empty + truncated until max_tokens >= 4096, then ``answer_after``."""
    def fn(path, body):
        mt = body.get("max_tokens", 0)
        calls.append(mt)
        if mt and mt < 4096:
            return 200, oa_reply("", finish="length", reasoning="still thinking", completion_tokens=mt)
        return 200, oa_reply(answer_after)
    return fn


def test_intern_retries_once_with_doubled_max_tokens_on_empty_length(fake, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    calls: list[int] = []
    f = fake(_length_then("2, 3, 5", calls))
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f.url)
    assert la.main(["--intern", "primes", "--max-tokens", "2048", "--json"]) == 0
    cap = capsys.readouterr()
    assert calls == [2048, 4096]
    assert "retrying once with max_tokens=4096" in cap.err
    receipt = json.loads(cap.out)
    assert receipt["text"] == "2, 3, 5" and receipt["max_tokens_retry"] == {"from": 2048, "to": 4096}


def test_intern_retry_is_single_and_capped_at_8192(fake, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    calls: list[int] = []
    f = fake(lambda p, b: (calls.append(b.get("max_tokens", 0)) or 200, oa_reply("", finish="length")))
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f.url)
    # still empty after the one retry -> no third call; empty-answer warning, exit 0
    assert la.main(["--intern", "q", "--max-tokens", "6000"]) == 0
    assert calls == [6000, 8192]
    assert "empty answer" in capsys.readouterr().err
    # already at the cap -> no retry at all
    calls.clear()
    assert la.main(["--intern", "q", "--max-tokens", "8192"]) == 0
    assert calls == [8192]


def test_no_retry_when_answer_present_unbounded_or_not_length(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    f = fake(lambda p, b: (calls.append(b.get("max_tokens", 0)) or 200, oa_reply("ok", finish="length")))
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f.url)
    assert la.main(["--intern", "q"]) == 0  # truncated but non-empty
    assert calls == [2048]
    calls.clear()
    f2 = fake(lambda p, b: (calls.append(b.get("max_tokens", 0)) or 200, oa_reply("", finish="stop")))
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f2.url)
    assert la.main(["--intern", "q"]) == 0  # empty but not a length stop
    assert la.main(["--intern", "q", "--max-tokens", "0"]) == 0  # unbounded: nothing to double
    assert calls == [2048, 0]
    # plain (non-intern) calls never retry
    calls.clear()
    f3 = fake(lambda p, b: (calls.append(1) or 200, oa_reply("", finish="length")))
    la.ask_local("q", router=None, backends=[f3.url], max_tokens=64)
    assert calls == [1]

def test_intern_lock_excludes_second_holder_until_release(tmp_path: Path) -> None:
    lock = tmp_path / "l.lock"
    with la.intern_lock(1, lock):
        t0 = time.monotonic()
        with pytest.raises(la.InternLockTimeout):
            with la.intern_lock(0.4, lock, poll=0.05):
                pass
        assert time.monotonic() - t0 >= 0.35
    with la.intern_lock(1, lock):  # released
        pass


def test_intern_cli_exit_3_when_lock_busy(fake, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    f = fake()
    monkeypatch.setenv(la.ENV_INTERN_BACKENDS, f.url)
    with la.intern_lock(1):
        assert la.main(["--intern", "q", "--timeout", "0.5"]) == 3
    assert "holds" in capsys.readouterr().err and f.posts() == []


def test_two_concurrent_intern_processes_serialize(fake) -> None:
    f = fake(oa_reply("done"), delay=1.0)
    env = dict(os.environ, **{la.ENV_INTERN_BACKENDS: f.url, "PYTHONIOENCODING": "utf-8"})
    cmd = [sys.executable, str(ROOT / "scripts" / "local_agent.py"), "--intern", "ping", "--timeout", "60"]
    procs = [subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
    results = [p.communicate(timeout=90) + (p.returncode,) for p in procs]
    assert [r[2] for r in results] == [0, 0], results
    assert all(r[0].strip() == "done" for r in results)
    assert len(f.posts()) == 2
    assert f.max_in_flight == 1  # the lock serialised them; without it both overlap


def test_two_threads_without_intern_do_overlap(fake) -> None:
    """Control for the test above: the fake really can observe overlap."""
    f = fake(oa_reply("done"), delay=0.6)
    ts = [threading.Thread(target=lambda: la.ask_local("p", router=None, backends=[f.url])) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert f.max_in_flight == 2
