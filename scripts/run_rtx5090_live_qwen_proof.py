#!/usr/bin/env python3
"""Live RTX 5090 End-to-End Proof of HELIX-Ultimate Training (Muon + O(1) Frequent-Directions
Orthogonal Nullspace + DoRA+rsLoRA + TIES-Merge) & Honest Track 1 (0-Tool) Public Benchmarking
on Real Local `Qwen2.5-1.5B-Instruct` Weights!

Proves EVERY line of our training, nullspace, TIES-merge, and IFEval/GSM8K/HumanEval benchmark
stack live on real Blackwell GPU weights before firing the multi-hour Qwen4-35B-A3B Spark run!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.accel import OrthogonalNullspaceProjector
from qwen_learning.qwen_benchmarks import (
    grade_gsm8k,
    grade_humaneval,
    grade_ifeval,
    render_dual_track_comparison_markdown,
)
from qwen_learning.ultimate_adapters import (
    EXPERT_SPECS,
    inject_ultimate_dora,
    save_dora_adapter,
    strip_dora_wrappers,
    ties_merge_dora_adapters,
    train_dora_sft,
)
from qwen_learning.ultimate_corpus import generate_ultimate_corpus


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
        if limit is not None and len(rows) >= limit:
            break
    return rows


@torch.no_grad()
def _eval_track1(model: nn.Module, tok: Any, dev: str, *, limit: int = 8, max_new_tokens: int = 256) -> dict[str, Any]:
    """Pure standalone 0-tool Track 1 benchmark across GSM8K, HumanEval, and IFEval!"""
    model.eval()
    hf_dir = Path("state/benchmarks/hf")

    def _gen(prompt: str, system: str | None = None) -> tuple[str, float]:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(rendered, return_tensors="pt").to(dev)
        t0 = time.perf_counter()
        out_ids = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
        )
        dt = time.perf_counter() - t0
        return tok.decode(out_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=True), dt

    results: dict[str, Any] = {}
    for suite in ("gsm8k", "humaneval", "ifeval"):
        rows = _load_jsonl(hf_dir / f"{suite}.jsonl", limit=limit)
        passed = 0
        tot_s = 0.0
        for row in rows:
            if suite == "gsm8k":
                out, dt = _gen(
                    "Solve the math word problem step by step. Put the final numeric answer inside \\boxed{...}.\n\n"
                    + row["question"],
                    "Solve accurately and place the final numeric answer in \\boxed{}.",
                )
                ok = grade_gsm8k(out, row["answer"])
            elif suite == "humaneval":
                out, dt = _gen(
                    "Complete the following Python function. Return ONLY valid Python code inside a ```python``` block.\n\n"
                    + row["prompt"],
                    "You are a precise Python programmer. Output only working Python code.",
                )
                ok, _ = grade_humaneval(row["prompt"], out, row["test"], row["entry_point"])
            else:
                out, dt = _gen(row["prompt"], None)
                ok, _ = grade_ifeval(out, list(row["instruction_id_list"]), list(row["kwargs"]))
            tot_s += dt
            if ok:
                passed += 1
        pct = round(100.0 * passed / max(1, len(rows)), 2)
        results[suite] = {"passed": passed, "total": len(rows), "score_pct": pct, "elapsed_s": round(tot_s, 2)}
        print(f"  [Track-1] {suite:10s}: {passed:2d}/{len(rows):2d} ({pct:5.1f}%) in {tot_s:.1f}s", flush=True)
    return results


def main() -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    t0 = time.perf_counter()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    state_dir = Path("state")
    corpus_dir = state_dir / "ultimate-corpus"
    # Refresh spark_5k corpus with updated long_context_yarn header (0% leakage!)
    c_rep = generate_ultimate_corpus(state_dir, per_domain_train=1000, per_domain_val=128, per_domain_grpo=128, haystack_blocks=48)
    assert c_rep["contaminated_dropped"] == 0

    snap_root = Path(r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots")
    model_dir = [p for p in snap_root.iterdir() if p.is_dir()][0]
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.bfloat16).to(dev)

    print("=== [1/4] Track 1 BASELINE (0-tool) on Qwen2.5-1.5B-Instruct (RTX 5090) ===", flush=True)
    base_scores = _eval_track1(model, tok, dev, limit=8, max_new_tokens=256)

    print("=== [2/4] Live Multi-Domain Muon + O(1) Frequent-Directions Nullspace DoRA SFT ===", flush=True)
    ad_root = state_dir / "ultimate-adapters" / "rtx5090-qwen25-1.5b-proof"
    ad_root.mkdir(parents=True, exist_ok=True)
    proj = OrthogonalNullspaceProjector(max_basis_rank=32, energy_threshold=0.98)
    domains = ["math_frontier", "code_swe", "long_context_yarn"]
    train_summary: dict[str, Any] = {}
    max_nullspace_leak = 0.0

    for dom in domains:
        spec = EXPERT_SPECS[dom]
        tr_rows = _load_jsonl(corpus_dir / f"{dom}_train.jsonl", limit=24)
        va_rows = _load_jsonl(corpus_dir / f"{dom}_val.jsonl", limit=8)

        strip_dora_wrappers(model, merge=False)
        wrapped = inject_ultimate_dora(model, preset=spec["preset"], rank=8, alpha=16.0, dropout=0.02)
        eff_len = max(384, int(spec.get("min_max_length", 0)))
        sft_rep = train_dora_sft(
            model, tok, wrapped, tr_rows, va_rows,
            epochs=1, lr=3e-4, grad_accum=4, max_length=eff_len,
            optimizer="muon", nullspace_projector=proj,
        )
        # Measure exact Riemannian post-Muon nullspace orthogonality across ALL protected layers!
        if proj.bases:
            leaks = [
                float(torch.linalg.vector_norm(mod.lora_A.detach().float().cpu() @ proj.bases[lname].float()).item())
                for lname, mod in wrapped.items()
                if lname in proj.bases
            ]
            if leaks:
                max_nullspace_leak = max(max_nullspace_leak, max(leaks))

        save_dora_adapter(
            wrapped, ad_root / dom, expert_name=dom, base_model="Qwen2.5-1.5B-Instruct",
            preset=spec["preset"], rank=8, alpha=16.0, metadata={"sft": sft_rep}, also_export_int2=False,
        )
        train_summary[dom] = {
            "val_loss_before": sft_rep["val_loss_before"],
            "val_loss_after": sft_rep["val_loss_after"],
            "opt_steps": sft_rep["opt_steps"],
            "elapsed_s": sft_rep["elapsed_s"],
        }
        print(
            f"  [Muon-DoRA] {dom:18s}: val_loss {sft_rep['val_loss_before']} -> {sft_rep['val_loss_after']} "
            f"(protected_layers={len(proj.bases)}, max_leak={max_nullspace_leak:.2e})",
            flush=True,
        )

        # Stream val activations into O(1)-RAM Frequent-Directions Nullspace Projector!
        streamed: set[str] = set()
        hooks = []
        for lname, lmod in wrapped.items():
            def _mk(k: str):
                def _hk(_m, inp):
                    if inp and isinstance(inp[0], torch.Tensor):
                        proj.stream_update(k, inp[0].detach().float().reshape(-1, inp[0].shape[-1])[:48])
                        streamed.add(k)
                return _hk
            hooks.append(lmod.register_forward_pre_hook(_mk(lname)))
        model.eval()
        with torch.no_grad():
            for vr in va_rows[:6]:
                ids = tok(vr["prompt"][:400], return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(dev)
                model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()
        for lname in streamed:
            proj.finalize_stream(lname)

    print("=== [3/4] Sign-Resolved TIES-Merge -> Clean Standalone Weights ===", flush=True)
    strip_dora_wrappers(model, merge=False)
    specs = [{"dir": ad_root / d, "weight": EXPERT_SPECS[d]["ties_weight"]} for d in domains]
    merge_rep = ties_merge_dora_adapters(model, specs, density=0.45, global_scale=0.6)

    print("=== [4/4] Track 1 AFTER (0-tool) on Merged Qwen2.5-1.5B-HELIX-Proof ===", flush=True)
    after_scores = _eval_track1(model, tok, dev, limit=8, max_new_tokens=256)

    res_dir = state_dir / "benchmarks" / "results" / "rtx5090_proof"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "base_scores.json").write_text(json.dumps({"suites": base_scores}, indent=2) + "\n", encoding="utf-8")
    (res_dir / "ultimate_scores.json").write_text(json.dumps({"suites": after_scores}, indent=2) + "\n", encoding="utf-8")
    md = render_dual_track_comparison_markdown(
        base_scores, after_scores, model_label="Qwen2.5-1.5B-HELIX-Muon-Nullspace-Proof"
    )
    (res_dir / "DUAL_SCOREBOARD.md").write_text(md, encoding="utf-8")

    receipt = {
        "schema": "helix.rtx5090_live_qwen_proof.v1",
        "device": torch.cuda.get_device_name(0) if dev == "cuda" else "CPU",
        "backbone": "Qwen2.5-1.5B-Instruct",
        "optimizer": "MuonNewtonSchulzOptimizer",
        "nullspace_max_leak_across_all_layers": max_nullspace_leak,
        "protected_layers": len(proj.bases),
        "domains_trained": train_summary,
        "ties_merge": merge_rep,
        "track1_base_0tool": base_scores,
        "track1_after_0tool": after_scores,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (res_dir / "proof_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
