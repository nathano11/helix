#!/usr/bin/env python3
"""Official Qwen4-35B-A3B Benchmark Inventory, Standalone Zero-Tool Runner & Comparator.

Examples:
  # Inspect downloaded benchmarks vs official Qwen4-35B-A3B baselines
  python scripts/qwen_benchmarks.py --action status

  # Run standalone zero-tool eval against live Spark Qwen4-35B-A3B (/v1 endpoint)
  python scripts/qwen_benchmarks.py --action run \
      --backend openai --base-url http://192.168.68.63:8094/v1 --model helix \
      --suites humaneval gsm8k math500 mmlu_pro --limit 20

  # Run standalone zero-tool eval on a local HF checkpoint on RTX 5090
  python scripts/qwen_benchmarks.py --action run \
      --backend local-hf --hf-model Qwen2.5-1.5B-Instruct \
      --suites humaneval gsm8k mmlu_pro --limit 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.qwen_benchmarks import (
    call_openai_chat,
    grade_gsm8k,
    grade_humaneval,
    grade_ifeval,
    grade_math_boxed,
    grade_mmlu_pro,
    inventory_local_benchmarks,
    render_comparison_markdown,
    render_dual_track_comparison_markdown,
)


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _make_local_hf_caller(model_path: str, *, adapter_path: str | None = None,
                          max_new_tokens: int = 384) -> Callable[[str, str | None], tuple[str, float]]:
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = Path(model_path)
    if not p.is_dir():
        snap_root = Path(r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots")
        snaps = [x for x in snap_root.iterdir() if x.is_dir()] if snap_root.is_dir() else []
        if not snaps:
            raise FileNotFoundError(f"Model directory not found: {model_path}")
        p = snaps[0]

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(str(p), local_files_only=True, dtype=dtype).to(dev)

    if adapter_path and Path(adapter_path).is_file():
        lora_dict = {}
        with safe_open(adapter_path, framework="pt", device=dev) as sf:
            for k in sf.keys():
                lora_dict[k] = sf.get_tensor(k)
        with torch.no_grad():
            for idx, layer in enumerate(model.model.layers):
                for proj_name in ("q_proj", "v_proj"):
                    a_k = f"layers.{idx}.self_attn.{proj_name}.lora_A"
                    b_k = f"layers.{idx}.self_attn.{proj_name}.lora_B"
                    if a_k in lora_dict and b_k in lora_dict:
                        proj = getattr(layer.self_attn, proj_name)
                        delta = (lora_dict[b_k].float() @ lora_dict[a_k].float()) * 2.0
                        proj.weight.add_(delta.to(proj.weight.dtype))
    model.eval()

    @torch.no_grad()
    def _call(prompt: str, system: str | None = None) -> tuple[str, float]:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        if hasattr(tok, "apply_chat_template"):
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            rendered = (system + "\n\n" if system else "") + prompt
        enc = tok(rendered, return_tensors="pt").to(dev)
        t0 = time.perf_counter()
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        elapsed = time.perf_counter() - t0
        new_toks = gen[0, enc["input_ids"].shape[1] :]
        return tok.decode(new_toks, skip_special_tokens=True), elapsed

    return _call


def run_suite(
    suite: str,
    caller: Callable[[str, str | None], tuple[str, float]],
    *,
    limit: int = 10,
    root: Path = Path("."),
) -> dict[str, Any]:
    hf_dir = root / "state" / "benchmarks" / "hf"
    path = hf_dir / f"{suite}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file missing: {path}")
    rows = _load_jsonl(path, limit=limit)
    passed = 0
    total_s = 0.0
    details = []

    for idx, row in enumerate(rows):
        if suite == "humaneval":
            prompt = (
                "Complete the following Python function. Return ONLY valid Python code inside a ```python``` block.\n\n"
                + row["prompt"]
            )
            out, dt = caller(prompt, "You are a precise Python programmer. Output only working Python code.")
            ok, reason = grade_humaneval(row["prompt"], out, row["test"], row["entry_point"])
            item_id = row.get("task_id", str(idx))
        elif suite == "gsm8k":
            prompt = (
                "Solve the math word problem step by step. Put the final numeric answer inside \\boxed{...}.\n\n"
                + row["question"]
            )
            out, dt = caller(prompt, "Solve accurately and place the final numeric answer in \\boxed{}.")
            ok = grade_gsm8k(out, row["answer"])
            reason = "exact" if ok else "mismatch"
            item_id = f"gsm8k-{idx}"
        elif suite in ("math500", "aime24"):
            q = row.get("problem") or row.get("question") or ""
            ref = str(row.get("answer") or "")
            prompt = "Solve the mathematics problem and put the final answer in \\boxed{...}.\n\n" + q
            out, dt = caller(prompt, "Solve rigorously and put the final answer in \\boxed{}.")
            ok = grade_math_boxed(out, ref)
            reason = "exact" if ok else "mismatch"
            item_id = str(row.get("unique_id") or row.get("id") or f"{suite}-{idx}")
        elif suite == "mmlu_pro":
            letters = "ABCDEFGHIJ"
            opts = row.get("options") or []
            opts_txt = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(opts) if i < len(letters))
            prompt = (
                f"{row['question']}\n\n{opts_txt}\n\n"
                "Choose the single best option letter (A-J) and put it in \\boxed{X}."
            )
            out, dt = caller(prompt, "Answer with concise reasoning and final option letter inside \\boxed{X}.")
            ok = grade_mmlu_pro(out, str(row.get("answer") or ""))
            reason = "exact" if ok else "mismatch"
            item_id = str(row.get("question_id", idx))
        elif suite == "ifeval":
            prompt = str(row.get("prompt") or "")
            out, dt = caller(prompt, None)
            ok, checks = grade_ifeval(
                out,
                list(row.get("instruction_id_list") or []),
                list(row.get("kwargs") or []),
            )
            failed_ids = [c["instruction_id"] for c in checks if not c["passed"]]
            reason = "exact" if ok else f"failed:{','.join(failed_ids[:3])}"
            item_id = str(row.get("key", idx))
        else:
            raise ValueError(f"Unsupported standalone suite: {suite}")

        total_s += dt
        if ok:
            passed += 1
        details.append({"id": item_id, "passed": ok, "reason": reason, "elapsed_s": round(dt, 2)})

    score_pct = round(100.0 * passed / max(1, len(rows)), 2)
    print(f"[bench] {suite:12s} passed={passed:3d}/{len(rows):3d} ({score_pct:5.1f}%) in {total_s:.1f}s", flush=True)
    return {
        "suite": suite,
        "track": "standalone_zero_tool",
        "passed": passed,
        "total": len(rows),
        "score_pct": score_pct,
        "elapsed_s": round(total_s, 2),
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=["status", "run", "scoreboard", "dual-scoreboard"], default="status")
    parser.add_argument("--backend", choices=["openai", "local-hf"], default="local-hf")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://192.168.68.63:8094/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--model", default="helix")
    parser.add_argument("--hf-model", default="Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--suites", nargs="+", default=["humaneval", "gsm8k", "mmlu_pro", "ifeval"])
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--out", default="state/benchmarks/results")
    parser.add_argument("--base-json", default=None)
    parser.add_argument("--ultimate-json", default=None)
    parser.add_argument("--harness-json", default=None)
    args = parser.parse_args(argv)

    if args.action == "status":
        inv = inventory_local_benchmarks(".")
        print(json.dumps(inv, indent=2))
        return 0

    if args.action == "dual-scoreboard":
        def _rd(p: str | None) -> dict[str, Any]:
            if not p or not Path(p).is_file():
                return {}
            return json.loads(Path(p).read_text(encoding="utf-8")).get("suites", {})
        md = render_dual_track_comparison_markdown(
            _rd(args.base_json),
            _rd(args.ultimate_json),
            _rd(args.harness_json),
            model_label=args.label or "Qwen4-35B-A3B-HELIX-Ultimate",
        )
        print(md)
        return 0

    if args.action == "scoreboard":
        res_file = Path(args.out) / "latest_scores.json"
        scores = json.loads(res_file.read_text(encoding="utf-8")) if res_file.is_file() else {}
        label = args.label or scores.get("model_label", "Qwen-HELIX")
        print(render_comparison_markdown(label, scores.get("suites", {})))
        return 0

    if args.backend == "openai":
        label = args.label or f"{args.model}@{args.base_url}"
        caller = lambda p, s=None: call_openai_chat(
            args.base_url, args.model, p, api_key=args.api_key, system=s, max_tokens=args.max_tokens
        )
    else:
        label = args.label or (f"{args.hf_model}+lora" if args.adapter else args.hf_model)
        caller = _make_local_hf_caller(args.hf_model, adapter_path=args.adapter, max_new_tokens=args.max_tokens)

    suites_out: dict[str, Any] = {}
    for s in args.suites:
        suites_out[s] = run_suite(s, caller, limit=args.limit)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_label": label,
        "backend": args.backend,
        "track": "standalone_zero_tool",
        "created_at": int(time.time()),
        "suites": suites_out,
    }
    (out_dir / "latest_scores.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = render_comparison_markdown(label, suites_out)
    (out_dir / "SCOREBOARD.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
