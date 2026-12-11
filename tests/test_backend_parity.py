"""Tests for scripts/backend_parity.py using in-process loopback fake servers."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from _fake_llm_server import FakeLLM, dead_url, lp_entry, oa_reply
from qwen_learning import inference_backend as ib

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("backend_parity", ROOT / "scripts" / "backend_parity.py")
assert _spec and _spec.loader
bp = importlib.util.module_from_spec(_spec)
sys.modules["backend_parity"] = bp
_spec.loader.exec_module(bp)

PROMPTS = [
    {"id": "p1", "category": "chat", "prompt": "alpha", "max_tokens": 16},
    {"id": "p2", "category": "math", "prompt": "beta", "max_tokens": 16},
]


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


def prompts_file(tmp_path: Path, entries=PROMPTS) -> Path:
    p = tmp_path / "prompts.json"
    p.write_text(json.dumps({"prompts": entries}), encoding="utf-8")
    return p


def run_cli(tmp_path: Path, ref: str, cand: str, *extra: str) -> int:
    return bp.main(["--reference", ref, "--candidate", cand, "--prompts", str(prompts_file(tmp_path)),
                    "--out-dir", str(tmp_path / "out"), "--name", "r", "--timeout", "5", *extra])


def echo(prefix: str = "ans:", **kw):
    """Reply function: answer is derived from the prompt so both sides can agree."""
    def fn(path, body):
        last = body["messages"][-1]["content"]
        return 200, oa_reply(prefix + last, **kw)
    return fn


# ----------------------------------------------------------------- math


def test_kl_identical_is_zero_and_known_value() -> None:
    top = [{"token": "a", "logprob": math.log(0.5)}, {"token": "b", "logprob": math.log(0.5)}]
    assert bp.kl_top_k(top, top) == pytest.approx(0.0, abs=1e-12)
    cand = [{"token": "a", "logprob": math.log(0.25)}, {"token": "b", "logprob": math.log(0.75)}]
    expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    assert bp.kl_top_k(top, cand) == pytest.approx(expected, rel=1e-9)
    assert expected == pytest.approx(0.14384, abs=1e-4)
    # reverse direction differs (KL is asymmetric)
    assert bp.kl_top_k(cand, top) != pytest.approx(expected)


def test_kl_disjoint_top_k_is_positive_and_empty_is_none() -> None:
    p = [{"token": "a", "logprob": math.log(0.9)}, {"token": "b", "logprob": math.log(0.1)}]
    q = [{"token": "c", "logprob": math.log(0.9)}, {"token": "d", "logprob": math.log(0.1)}]
    assert bp.kl_top_k(p, q) > 1.0
    assert bp.kl_top_k([], q) is None


def test_compare_logprobs_divergence_and_top1() -> None:
    def seq(tokens):
        return [
            {"token": t, "logprob": math.log(0.9),
             "top": [{"token": t, "logprob": math.log(0.9)}, {"token": "z", "logprob": math.log(0.1)}]}
            for t in tokens
        ]

    same = bp.compare_logprobs(seq("abc"), seq("abc"))
    assert same["first_divergence_token"] is None and same["top1_agree"] == 3
    assert max(same["kl_values"]) == pytest.approx(0.0, abs=1e-12)
    div = bp.compare_logprobs(seq("abcd"), seq("abxd"))
    assert div["first_divergence_token"] == 2
    assert div["positions_compared"] == 3 and div["top1_agree"] == 2  # compared through the divergent position only
    short = bp.compare_logprobs(seq("ab"), seq("abc"))
    assert short["first_divergence_token"] == 2


def test_percentile_and_char_divergence() -> None:
    assert bp.percentile([], 50) is None
    assert bp.percentile([5.0], 95) == 5.0
    assert bp.percentile([1, 2, 3, 4], 50) == 2.5
    assert bp.percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert bp.first_char_divergence("abc", "abc") is None
    assert bp.first_char_divergence("abcd", "abxd") == 2
    assert bp.first_char_divergence("ab", "abcd") == 2


# ----------------------------------------------------------------- default prompt set


def test_default_prompt_set_covers_required_mix() -> None:
    prompts = bp.load_prompts(bp.DEFAULT_PROMPTS)
    cats = {p["category"] for p in prompts}
    assert {"chat", "code", "math", "tool_call", "long_context"} <= cats
    long = next(p for p in prompts if p["category"] == "long_context")
    text = bp.expand_prompt(long)
    assert "ZEBRA-4821" in text and 25_000 < len(text) < 60_000  # ~8k tokens
    assert "{context}" not in text
    tool = next(p for p in prompts if p["category"] == "tool_call")
    assert tool["tools"][0]["input_schema"]["type"] == "object"


# ----------------------------------------------------------------- gating via the CLI


def test_parity_met_exit_0_and_reports_written(fake, tmp_path: Path) -> None:
    ref = fake(echo(timings={"predicted_per_second": 50.0, "prompt_per_second": 400.0}))
    cand = fake(echo(timings={"predicted_per_second": 60.0, "prompt_per_second": 800.0}))
    code = run_cli(tmp_path, ref.url, cand.url, "--min-decode-speed-ratio", "1.0", "--min-prefill-speed-ratio", "1.5")
    assert code == 0
    body = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    assert body["verdict"]["met"] is True
    s = body["summary"]
    assert s["match_rate"] == 1.0 and s["earliest_divergence"] is None
    assert s["decode_speed_ratio"] == pytest.approx(1.2) and s["prefill_speed_ratio"] == pytest.approx(2.0)
    assert s["reference_stats"]["decode_tps_sources"] == ["server"]
    md = (tmp_path / "out" / "r.md").read_text(encoding="utf-8")
    assert "PARITY MET" in md and "| p1 |" in md
    # deterministic settings reached both servers
    for f in (ref, cand):
        b = f.posts()[0][2]
        assert b["temperature"] == 0.0 and b["seed"] == 1234 and b["max_tokens"] == 16


def test_parity_not_met_exit_1_with_first_divergence(fake, tmp_path: Path) -> None:
    ref = fake(echo("ans:"))
    cand = fake(lambda p, b: (200, oa_reply(("ans:" if b["messages"][-1]["content"] == "alpha" else "ANS:") + b["messages"][-1]["content"])))
    assert run_cli(tmp_path, ref.url, cand.url) == 1
    body = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    assert body["verdict"]["met"] is False
    assert body["summary"]["match_rate"] == 0.5
    rows = {r["id"]: r for r in body["prompts"]}
    assert rows["p1"]["match"] is True and rows["p1"]["first_divergence"] is None
    assert rows["p2"]["first_divergence"] == {"unit": "char", "position": 0}
    assert "PARITY NOT MET" in (tmp_path / "out" / "r.md").read_text(encoding="utf-8")
    # the same run passes when the gate is relaxed (thresholds are configurable)
    assert run_cli(tmp_path, ref.url, cand.url, "--min-match-rate", "0.5") == 0


def test_candidate_errors_fail_error_rate_gate(fake, tmp_path: Path) -> None:
    ref = fake(echo())
    assert run_cli(tmp_path, ref.url, dead_url()) == 1
    s = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))["summary"]
    assert s["candidate_stats"]["error_rate"] == 1.0 and s["reference_stats"]["error_rate"] == 0.0
    assert s["match_rate"] == 0.0
    assert run_cli(tmp_path, ref.url, dead_url(), "--min-match-rate", "0", "--max-error-rate", "1.0") == 0


def test_wall_clock_speed_used_without_timings(fake, tmp_path: Path) -> None:
    f = fake(echo(completion_tokens=10), delay=0.05)
    assert run_cli(tmp_path, f.url, f.url) == 0
    s = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))["summary"]
    assert s["reference_stats"]["decode_tps_sources"] == ["wall"]
    assert s["reference_stats"]["decode_tps_median"] > 0 and s["reference_stats"]["prefill_tps_median"] is None
    assert s["reference_stats"]["latency_p95_s"] >= s["reference_stats"]["latency_p50_s"] >= 0.05


def test_speed_gate_can_fail(fake, tmp_path: Path) -> None:
    ref = fake(echo(timings={"predicted_per_second": 100.0}))
    cand = fake(echo(timings={"predicted_per_second": 40.0}))
    assert run_cli(tmp_path, ref.url, cand.url) == 0  # speed not gated by default
    assert run_cli(tmp_path, ref.url, cand.url, "--min-decode-speed-ratio", "0.9") == 1


# ----------------------------------------------------------------- logprob metrics


def _lp_reply(dist_a: float, text: str = "ab"):
    def fn(path, body):
        assert body.get("logprobs") is True and body["top_logprobs"] == 5
        lps = [
            lp_entry("a", math.log(dist_a), {"a": math.log(dist_a), "b": math.log(1 - dist_a)}),
            lp_entry("b", math.log(0.9), {"b": math.log(0.9), "c": math.log(0.1)}),
        ]
        return 200, oa_reply(text, logprobs=lps)
    return fn


def test_logprob_kl_and_top1_reported_and_gated(fake, tmp_path: Path) -> None:
    ref, same, off = fake(_lp_reply(0.5)), fake(_lp_reply(0.5)), fake(_lp_reply(0.2))
    assert run_cli(tmp_path, ref.url, same.url) == 0
    lp = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))["summary"]["logprobs"]
    assert lp["top1_agreement"] == 1.0 and lp["mean_kl"] == pytest.approx(0.0, abs=1e-12) and lp["positions_compared"] == 4

    # same text, different distribution: exact match passes, KL gate fails, top-1 flips on 'a'
    assert run_cli(tmp_path, ref.url, off.url) == 1
    body = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    lp = body["summary"]["logprobs"]
    assert body["summary"]["match_rate"] == 1.0 and lp["mean_kl"] > 0.01
    assert lp["top1_agreement"] == pytest.approx(0.5)  # 'a' top-1 flips (0.5 tie broken vs 0.2), 'b' agrees
    failed = {g["gate"] for g in body["verdict"]["gates"] if g["status"] == "fail"}
    assert "mean_kl" in failed
    assert run_cli(tmp_path, ref.url, off.url, "--max-kl", "5", "--min-top1", "0.4") == 0


def test_logprob_divergence_reports_token_position(fake, tmp_path: Path) -> None:
    ref = fake(_lp_reply(0.9, "ab"))

    def other(path, body):
        lps = [lp_entry("a", math.log(0.9), {"a": math.log(0.9), "b": math.log(0.1)}),
               lp_entry("x", math.log(0.6), {"x": math.log(0.6), "b": math.log(0.4)})]
        return 200, oa_reply("ax", logprobs=lps)

    cand = fake(other)
    assert run_cli(tmp_path, ref.url, cand.url) == 1
    body = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    assert body["prompts"][0]["first_divergence"] == {"unit": "token", "position": 1}
    assert body["summary"]["earliest_divergence"] == 1


def test_logprobs_unsupported_is_skipped_unless_required(fake, tmp_path: Path) -> None:
    def no_logprobs(path, body):
        if "logprobs" in body:
            return 400, {"error": "unknown field logprobs"}
        return 200, oa_reply("same")

    ref, cand = fake(no_logprobs), fake(no_logprobs)
    assert run_cli(tmp_path, ref.url, cand.url) == 0
    body = json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    status = {g["gate"]: g for g in body["verdict"]["gates"]}
    assert status["mean_kl"]["status"] == "skipped" and status["top1_agreement"]["status"] == "skipped"
    assert body["reference"]["logprobs_returned"] is False
    assert run_cli(tmp_path, ref.url, cand.url, "--require-logprobs") == 1
    assert run_cli(tmp_path, ref.url, cand.url, "--logprobs", "0", "--require-logprobs") == 1  # explicit off + required


def test_tool_call_outputs_are_compared(fake, tmp_path: Path) -> None:
    tc = lambda city: [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}]
    ref = fake(lambda p, b: (200, oa_reply("", tool_calls=tc("Paris"))))
    same = fake(lambda p, b: (200, oa_reply("", tool_calls=tc("Paris"))))
    diff = fake(lambda p, b: (200, oa_reply("", tool_calls=tc("Rome"))))
    assert run_cli(tmp_path, ref.url, same.url) == 0
    assert run_cli(tmp_path, ref.url, diff.url) == 1


def test_usage_errors_exit_2(tmp_path: Path) -> None:
    assert bp.main(["--reference", "http://127.0.0.1:1", "--candidate", "http://127.0.0.1:1",
                    "--prompts", str(tmp_path / "missing.json")]) == 2
    assert bp.main(["--reference", "http://127.0.0.1:1"]) == 2
    assert bp.main(["--reference", "u", "--candidate", "u", "--prompts", str(prompts_file(tmp_path)),
                    "--extra-json", "[1]"]) == 2
