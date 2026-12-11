#!/usr/bin/env python3
"""Parity harness: prove a CANDIDATE inference backend matches a REFERENCE.

Both backends are driven through the one contract in ``qwen_learning/inference_backend.py``
with deterministic settings (temperature 0, fixed seed). Per prompt set it reports:

* exact-output match rate (visible text + tool calls; thinking is reported separately),
* first-divergence position (token index when both return logprobs, else character index),
* top-1 agreement and KL(reference || candidate) from logprobs when BOTH return them,
* prefill / decode tok/s (server ``timings`` when present, else wall clock),
* latency p50 / p95 and error rate per side,
* a JSON + Markdown report and configurable gates (exit 0 = parity met, 1 = not met,
  2 = usage error).

Example (llama-server vs the native engine)::

    python scripts/backend_parity.py --reference http://127.0.0.1:18091 \
        --candidate http://127.0.0.1:19000 --max-tokens 64 --limit 5

KL method. A response carries the top-k alternatives per generated position, not the
full vocabulary. For each aligned position we take the union U of both top-k token sets,
give a token missing from one side that side's smallest listed probability (a bound on
its unseen tail), renormalise both over U and compute KL(P_ref || Q_cand) in nats. Only
positions up to and including the first divergence are compared (afterwards the two
sequences have different contexts). It is an estimate, exact when the top-k covers the
mass; use it as a gate, not as a precise divergence.

Never point this at a service that is busy with an official benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qwen_learning.inference_backend import (  # noqa: E402
    BackendError,
    ChatRequest,
    ChatResponse,
    describe_exception,
    make_backend,
    sha256_text,
)

DEFAULT_PROMPTS = Path(__file__).resolve().with_name("backend_parity_prompts.json")
EXIT_MET = 0
EXIT_NOT_MET = 1
EXIT_USAGE = 2

# --------------------------------------------------------------------------- prompts


def expand_prompt(entry: dict[str, Any]) -> str:
    """Return the prompt text; expands an optional generated ``context`` block."""
    prompt = str(entry["prompt"])
    ctx = entry.get("context")
    if not ctx:
        return prompt
    lines = [str(ctx["line_template"]).format(i=i) for i in range(1, int(ctx["count"]) + 1)]
    needle = ctx.get("needle")
    if needle:
        pos = min(len(lines), max(0, int(len(lines) * float(ctx.get("needle_at", 0.5)))))
        lines.insert(pos, str(needle))
    return prompt.replace("{context}", "\n".join(lines))


def load_prompts(path: Path, *, limit: int | None = None, categories: set[str] | None = None) -> list[dict[str, Any]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    entries = obj["prompts"] if isinstance(obj, dict) else obj
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty list of prompts")
    out: list[dict[str, Any]] = []
    for e in entries:
        if not isinstance(e, dict) or "id" not in e or "prompt" not in e:
            raise ValueError(f"{path}: every prompt needs 'id' and 'prompt'")
        if categories and e.get("category") not in categories:
            continue
        out.append(e)
    return out[:limit] if limit else out


# --------------------------------------------------------------------------- math


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile (pct in 0..100); None for no data."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _top_probs(top: list[dict[str, Any]]) -> dict[str, float]:
    probs: dict[str, float] = {}
    for a in top:
        tok = str(a["token"])
        p = math.exp(float(a["logprob"]))
        probs[tok] = max(probs.get(tok, 0.0), p)
    return probs


def kl_top_k(ref_top: list[dict[str, Any]], cand_top: list[dict[str, Any]]) -> float | None:
    """KL(ref || cand) in nats over the union of two top-k lists (see module docstring)."""
    p, q = _top_probs(ref_top), _top_probs(cand_top)
    if not p or not q:
        return None
    union = set(p) | set(q)
    p_floor, q_floor = min(p.values()), min(q.values())
    pv = {t: p.get(t, p_floor) for t in union}
    qv = {t: q.get(t, q_floor) for t in union}
    zp, zq = sum(pv.values()), sum(qv.values())
    kl = 0.0
    for t in union:
        a, b = pv[t] / zp, qv[t] / zq
        kl += a * math.log(a / b)
    return max(0.0, kl)  # guard tiny negative float noise


def _top1(entry: dict[str, Any]) -> str:
    top = entry.get("top") or []
    if top:
        return str(max(top, key=lambda a: a["logprob"])["token"])
    return str(entry.get("token", ""))


def compare_logprobs(ref: list[dict[str, Any]], cand: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare per-position logprobs up to and including the first token divergence."""
    n = min(len(ref), len(cand))
    first_div: int | None = None
    for i in range(n):
        if ref[i]["token"] != cand[i]["token"]:
            first_div = i
            break
    if first_div is None and len(ref) != len(cand):
        first_div = n
    last = n if first_div is None else min(first_div + 1, n)
    kls: list[float] = []
    agree = 0
    compared = 0
    for i in range(last):
        compared += 1
        if _top1(ref[i]) == _top1(cand[i]):
            agree += 1
        if ref[i].get("top") and cand[i].get("top"):
            kl = kl_top_k(ref[i]["top"], cand[i]["top"])
            if kl is not None:
                kls.append(kl)
    return {
        "first_divergence_token": first_div,
        "positions_compared": compared,
        "top1_agree": agree,
        "kl_values": kls,
    }


def first_char_divergence(a: str, b: str) -> int | None:
    if a == b:
        return None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


# --------------------------------------------------------------------------- running


def _signature(resp: ChatResponse) -> str:
    calls = json.dumps(resp.tool_calls, sort_keys=True, ensure_ascii=False) if resp.tool_calls else ""
    return resp.text + ("\n<<tool_calls>>" + calls if calls else "")


def _speed(resp: ChatResponse, wall_s: float) -> dict[str, Any]:
    t = resp.timings or {}
    decode = t.get("decode_tps")
    source = "server"
    if decode is None:
        decode = (resp.output_tokens / wall_s) if wall_s > 0 and resp.output_tokens else None
        source = "wall"
    return {"prefill_tps": t.get("prefill_tps"), "decode_tps": decode, "decode_source": source if decode is not None else None}


class _Side:
    """One backend plus the sticky 'logprobs unsupported' flag."""

    def __init__(self, name: str, backend: Any) -> None:
        self.name = name
        self.backend = backend
        self.logprobs_ok = True

    def run(self, request: ChatRequest) -> dict[str, Any]:
        t0 = time.monotonic()
        req = request
        if not self.logprobs_ok and req.logprobs:
            req = _with(request, logprobs=0)
        try:
            try:
                resp = self.backend.chat(req)
            except BackendError as exc:
                if not req.logprobs or not str(exc).startswith("HTTP 4"):
                    raise
                self.logprobs_ok = False  # server rejected the logprobs parameters
                req = _with(request, logprobs=0)
                resp = self.backend.chat(req)
        except Exception as exc:
            return {"ok": False, "error": describe_exception(exc), "wall_s": time.monotonic() - t0}
        wall = time.monotonic() - t0
        return {"ok": True, "resp": resp, "wall_s": wall, **_speed(resp, wall)}


def _with(request: ChatRequest, **changes: Any) -> ChatRequest:
    data = dict(request.__dict__)
    data.update(changes)
    return ChatRequest(**data)


def build_request(entry: dict[str, Any], settings: dict[str, Any]) -> ChatRequest:
    max_tokens = settings.get("max_tokens")
    if max_tokens is None:
        max_tokens = int(entry.get("max_tokens", 0))
    return ChatRequest(
        messages=[{"role": "user", "content": expand_prompt(entry)}],
        system=entry.get("system"),
        max_tokens=int(max_tokens),
        temperature=0.0,
        seed=settings.get("seed"),
        tools=entry.get("tools"),
        tool_choice=entry.get("tool_choice"),
        thinking=settings.get("thinking"),
        logprobs=int(settings.get("logprobs", 0)),
        extra=dict(settings.get("extra") or {}),
    )


def _side_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    oks = [r[key] for r in rows if r[key]["ok"]]
    lat = [r["wall_s"] for r in oks]
    dec = [r["decode_tps"] for r in oks if r.get("decode_tps")]
    pre = [r["prefill_tps"] for r in oks if r.get("prefill_tps")]
    return {
        "requests": len(rows),
        "errors": len(rows) - len(oks),
        "error_rate": (len(rows) - len(oks)) / len(rows) if rows else 0.0,
        "latency_p50_s": percentile(lat, 50),
        "latency_p95_s": percentile(lat, 95),
        "decode_tps_median": statistics.median(dec) if dec else None,
        "prefill_tps_median": statistics.median(pre) if pre else None,
        "decode_tps_sources": sorted({r["decode_source"] for r in oks if r.get("decode_source")}),
    }


def _ratio(num: float | None, den: float | None) -> float | None:
    return (num / den) if num is not None and den else None


def run_parity(
    reference: Any,
    candidate: Any,
    prompts: list[dict[str, Any]],
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run every prompt on both backends (interleaved) and return the report dict (no gates)."""
    settings = dict(settings or {})
    ref_side, cand_side = _Side("reference", reference), _Side("candidate", candidate)
    rows: list[dict[str, Any]] = []
    kls: list[float] = []
    agree = compared = 0
    started = time.time()

    for entry in prompts:
        request = build_request(entry, settings)
        r, c = ref_side.run(request), cand_side.run(request)
        row: dict[str, Any] = {
            "id": entry["id"], "category": entry.get("category", ""),
            "reference": r, "candidate": c, "request_sha256": request.request_sha256(),
        }
        if r["ok"] and c["ok"]:
            rr, cr = r["resp"], c["resp"]
            ref_sig, cand_sig = _signature(rr), _signature(cr)
            row["match"] = ref_sig == cand_sig
            row["thinking_match"] = rr.thinking == cr.thinking
            div: dict[str, Any] | None = None
            if not row["match"]:
                if rr.logprobs and cr.logprobs:
                    pos = compare_logprobs(rr.logprobs, cr.logprobs)["first_divergence_token"]
                    div = {"unit": "token", "position": pos}
                if div is None or div["position"] is None:
                    div = {"unit": "char", "position": first_char_divergence(ref_sig, cand_sig)}
            row["first_divergence"] = div
            if rr.logprobs and cr.logprobs:
                cmp = compare_logprobs(rr.logprobs, cr.logprobs)
                row["logprobs"] = {
                    "positions_compared": cmp["positions_compared"],
                    "top1_agree": cmp["top1_agree"],
                    "mean_kl": statistics.fmean(cmp["kl_values"]) if cmp["kl_values"] else None,
                }
                kls.extend(cmp["kl_values"])
                agree += cmp["top1_agree"]
                compared += cmp["positions_compared"]
            else:
                row["logprobs"] = None
            row["reference_sha256"], row["candidate_sha256"] = sha256_text(ref_sig), sha256_text(cand_sig)
            row["reference_preview"], row["candidate_preview"] = ref_sig[:160], cand_sig[:160]
        else:
            row["match"] = False
            row["first_divergence"] = None
            row["logprobs"] = None
        rows.append(row)

    total = len(rows)
    matches = sum(1 for r in rows if r["match"])
    divs = [r["first_divergence"]["position"] for r in rows if r.get("first_divergence") and r["first_divergence"]["position"] is not None]
    ref_sum, cand_sum = _side_summary(rows, "reference"), _side_summary(rows, "candidate")
    return {
        "started_at": int(started),
        "duration_s": round(time.time() - started, 2),
        "settings": {k: v for k, v in settings.items() if k != "extra"} | {"extra": settings.get("extra") or {}},
        "reference": {"url": getattr(reference, "url", "?"), "model": getattr(reference, "model", "?"),
                      "capabilities": _safe_caps(reference), "logprobs_returned": _any_logprobs(rows, "reference")},
        "candidate": {"url": getattr(candidate, "url", "?"), "model": getattr(candidate, "model", "?"),
                      "capabilities": _safe_caps(candidate), "logprobs_returned": _any_logprobs(rows, "candidate")},
        "summary": {
            "prompts": total,
            "matches": matches,
            "match_rate": matches / total if total else 0.0,
            "thinking_match_rate": (sum(1 for r in rows if r.get("thinking_match")) / total) if total else 0.0,
            "earliest_divergence": min(divs) if divs else None,
            "logprobs": {
                "positions_compared": compared,
                "top1_agreement": (agree / compared) if compared else None,
                "mean_kl": statistics.fmean(kls) if kls else None,
                "max_kl": max(kls) if kls else None,
            },
            "reference_stats": ref_sum,
            "candidate_stats": cand_sum,
            "decode_speed_ratio": _ratio(cand_sum["decode_tps_median"], ref_sum["decode_tps_median"]),
            "prefill_speed_ratio": _ratio(cand_sum["prefill_tps_median"], ref_sum["prefill_tps_median"]),
            "latency_p95_ratio": _ratio(cand_sum["latency_p95_s"], ref_sum["latency_p95_s"]),
        },
        "prompts": rows,
    }


def _any_logprobs(rows: list[dict[str, Any]], side: str) -> bool:
    return any(r[side]["ok"] and r[side]["resp"].logprobs for r in rows)


def _safe_caps(backend: Any) -> dict[str, Any]:
    try:
        return backend.capabilities()
    except Exception:
        return {}


# --------------------------------------------------------------------------- gates


def default_gates() -> dict[str, Any]:
    return {
        "min_match_rate": 1.0, "max_error_rate": 0.0, "min_top1": 0.99, "max_kl": 0.01,
        "min_decode_speed_ratio": None, "min_prefill_speed_ratio": None, "max_latency_p95_ratio": None,
        "require_logprobs": False,
    }


def evaluate_gates(report: dict[str, Any], gates: dict[str, Any] | None = None) -> dict[str, Any]:
    g = default_gates() | (gates or {})
    s = report["summary"]
    lp = s["logprobs"]
    results: list[dict[str, Any]] = []

    def add(name: str, value: Any, op: str, threshold: Any, *, skip: str = "") -> None:
        if threshold is None:
            status, note = "skipped", "not configured"
        elif skip:
            status, note = ("fail" if g["require_logprobs"] else "skipped"), skip
        elif value is None:
            status, note = "fail", "no data"
        else:
            ok = value >= threshold if op == ">=" else value <= threshold
            status, note = ("pass" if ok else "fail"), ""
        results.append({"gate": name, "value": value, "op": op, "threshold": threshold, "status": status, "note": note})

    no_lp = "" if lp["positions_compared"] else "logprobs not returned by both backends"
    add("match_rate", s["match_rate"], ">=", g["min_match_rate"])
    add("error_rate", max(s["reference_stats"]["error_rate"], s["candidate_stats"]["error_rate"]), "<=", g["max_error_rate"])
    add("top1_agreement", lp["top1_agreement"], ">=", g["min_top1"], skip=no_lp)
    add("mean_kl", lp["mean_kl"], "<=", g["max_kl"], skip=no_lp)
    add("decode_speed_ratio", s["decode_speed_ratio"], ">=", g["min_decode_speed_ratio"])
    add("prefill_speed_ratio", s["prefill_speed_ratio"], ">=", g["min_prefill_speed_ratio"])
    add("latency_p95_ratio", s["latency_p95_ratio"], "<=", g["max_latency_p95_ratio"])
    met = all(r["status"] != "fail" for r in results)
    return {"met": met, "gates": results}


# --------------------------------------------------------------------------- reports


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def render_markdown(report: dict[str, Any], verdict: dict[str, Any]) -> str:
    s = report["summary"]
    lp = s["logprobs"]
    rs, cs = s["reference_stats"], s["candidate_stats"]
    out = [
        f"# Backend parity report: {'PARITY MET' if verdict['met'] else 'PARITY NOT MET'}",
        "",
        f"- reference: `{report['reference']['url']}` ({report['reference']['model']})",
        f"- candidate: `{report['candidate']['url']}` ({report['candidate']['model']})",
        f"- settings: `{json.dumps(report['settings'], sort_keys=True)}`",
        f"- prompts: {s['prompts']}, duration {report['duration_s']} s",
        "",
        "## Gates",
        "",
        "| gate | value | op | threshold | status | note |",
        "|---|---|---|---|---|---|",
    ]
    for g in verdict["gates"]:
        out.append(f"| {g['gate']} | {_fmt(g['value'], 4)} | {g['op']} | {_fmt(g['threshold'], 4)} | {g['status'].upper()} | {g['note']} |")
    out += [
        "",
        "## Summary",
        "",
        f"- exact match: {s['matches']}/{s['prompts']} ({s['match_rate']:.1%}); thinking match {s['thinking_match_rate']:.1%}",
        f"- earliest divergence position: {_fmt(s['earliest_divergence'])}",
        f"- logprobs: positions {lp['positions_compared']}, top-1 agreement {_fmt(lp['top1_agreement'], 4)}, "
        f"mean KL {_fmt(lp['mean_kl'], 6)}, max KL {_fmt(lp['max_kl'], 6)}",
        "",
        "| side | errors | err rate | p50 s | p95 s | decode tok/s (median) | prefill tok/s (median) | decode source |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, st in (("reference", rs), ("candidate", cs)):
        out.append(
            f"| {name} | {st['errors']}/{st['requests']} | {st['error_rate']:.1%} | {_fmt(st['latency_p50_s'])} | "
            f"{_fmt(st['latency_p95_s'])} | {_fmt(st['decode_tps_median'], 2)} | {_fmt(st['prefill_tps_median'], 2)} | "
            f"{','.join(st['decode_tps_sources']) or 'n/a'} |"
        )
    out += [
        "",
        f"- speed ratios (candidate/reference): decode {_fmt(s['decode_speed_ratio'])}, "
        f"prefill {_fmt(s['prefill_speed_ratio'])}, latency p95 {_fmt(s['latency_p95_ratio'])}",
        "",
        "## Per prompt",
        "",
        "| id | category | match | first divergence | top-1 | mean KL | ref s | cand s | error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["prompts"]:
        div = r.get("first_divergence")
        lpr = r.get("logprobs") or {}
        err = "; ".join(f"{side}: {r[side]['error']}" for side in ("reference", "candidate") if not r[side]["ok"])
        top1 = f"{lpr['top1_agree']}/{lpr['positions_compared']}" if lpr else "n/a"
        out.append(
            f"| {r['id']} | {r['category']} | {'yes' if r['match'] else 'NO'} | "
            f"{(div['unit'] + ' ' + str(div['position'])) if div else '-'} | {top1} | {_fmt(lpr.get('mean_kl'), 6) if lpr else 'n/a'} | "
            f"{_fmt(r['reference']['wall_s'], 2)} | {_fmt(r['candidate']['wall_s'], 2)} | {err.replace('|', '/')} |"
        )
    return "\n".join(out) + "\n"


def write_reports(report: dict[str, Any], verdict: dict[str, Any], out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    slim = json.loads(json.dumps(report, default=lambda o: None))
    for r in slim["prompts"]:
        for side in ("reference", "candidate"):
            r[side].pop("resp", None)
    body = {"verdict": verdict, **slim}
    jp, mp = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    jp.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(render_markdown(report, verdict), encoding="utf-8")
    return jp, mp


# --------------------------------------------------------------------------- CLI


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="backend_parity.py", description="Reference-vs-candidate backend parity gate.")
    ap.add_argument("--reference", required=True, metavar="URL")
    ap.add_argument("--candidate", required=True, metavar="URL")
    ap.add_argument("--reference-kind", default="openai", choices=["openai", "anthropic"])
    ap.add_argument("--candidate-kind", default="openai", choices=["openai", "anthropic"])
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model name sent to both backends.")
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--category", action="append", default=[], help="Only these categories (repeatable).")
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N prompts.")
    ap.add_argument("--max-tokens", type=int, default=None, help="Override every prompt's max_tokens (0 = unbounded).")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--logprobs", type=int, default=5, help="Top-k logprobs to request (0 = off).")
    ap.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    ap.add_argument("--extra-json", default=None, help='Extra JSON merged into OpenAI bodies, e.g. \'{"cache_prompt": false}\'.')
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "helix_backend_parity")
    ap.add_argument("--name", default=None, help="Report file stem (default parity_<unix time>).")
    g = default_gates()
    ap.add_argument("--min-match-rate", type=float, default=g["min_match_rate"])
    ap.add_argument("--max-error-rate", type=float, default=g["max_error_rate"])
    ap.add_argument("--min-top1", type=float, default=g["min_top1"])
    ap.add_argument("--max-kl", type=float, default=g["max_kl"])
    ap.add_argument("--min-decode-speed-ratio", type=float, default=None, help="Gate: candidate/reference decode tok/s.")
    ap.add_argument("--min-prefill-speed-ratio", type=float, default=None)
    ap.add_argument("--max-latency-p95-ratio", type=float, default=None)
    ap.add_argument("--require-logprobs", action="store_true", help="Fail (not skip) the logprob gates if unavailable.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    def usage(msg: str) -> int:
        print(f"backend_parity: error: {msg}", file=sys.stderr)
        return EXIT_USAGE

    try:
        prompts = load_prompts(args.prompts, limit=args.limit, categories=set(args.category) or None)
    except (OSError, ValueError, KeyError) as exc:
        return usage(f"cannot load prompts: {exc}")
    if not prompts:
        return usage("no prompts selected")
    extra: dict[str, Any] = {}
    if args.extra_json:
        try:
            extra = json.loads(args.extra_json)
        except ValueError as exc:
            return usage(f"--extra-json: {exc}")
        if not isinstance(extra, dict):
            return usage("--extra-json must be a JSON object")
    if args.max_tokens is not None and args.max_tokens < 0:
        return usage("--max-tokens must be >= 0")

    ref = make_backend(args.reference, args.reference_kind, model=args.model, timeout=args.timeout)
    cand = make_backend(args.candidate, args.candidate_kind, model=args.model, timeout=args.timeout)
    settings = {
        "seed": args.seed, "max_tokens": args.max_tokens, "logprobs": args.logprobs, "extra": extra,
        "thinking": {"default": None, "on": True, "off": False}[args.thinking],
    }
    report = run_parity(ref, cand, prompts, settings)
    verdict = evaluate_gates(report, {
        "min_match_rate": args.min_match_rate, "max_error_rate": args.max_error_rate,
        "min_top1": args.min_top1, "max_kl": args.max_kl,
        "min_decode_speed_ratio": args.min_decode_speed_ratio,
        "min_prefill_speed_ratio": args.min_prefill_speed_ratio,
        "max_latency_p95_ratio": args.max_latency_p95_ratio,
        "require_logprobs": args.require_logprobs,
    })
    jp, mp = write_reports(report, verdict, args.out_dir, args.name or f"parity_{int(time.time())}")
    print(render_markdown(report, verdict))
    print(f"reports: {jp} | {mp}")
    return EXIT_MET if verdict["met"] else EXIT_NOT_MET


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass
    raise SystemExit(main())
