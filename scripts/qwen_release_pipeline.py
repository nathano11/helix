#!/usr/bin/env python3
"""Standalone Qwen Merge, AWQ/imatrix Calibration, Zero-Tool Eval & GPU Pipeline Benchmark.

Runs live on Node A (RTX 5090 CUDA) and outputs a publishable, audit-proof
release directory (``state/release/qwen25-1.5b-helix/``) plus the exact
reproducible recipe for releasing ``Qwen4-35B-A3B-HELIX`` on DGX Spark Node B.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.model_release import (
    apply_quantized_weights_inplace,
    build_release_model_card,
    check_decontamination,
    collect_activation_imatrix,
)
from qwen_learning.neural_compress import benchmark_pingpong_stack
from qwen_learning.sparse_krylov_learner import solve_sparse_cg


def run_pcg_ablation() -> dict[str, Any]:
    """Compare unpreconditioned CG vs O(nnz) Jacobi-Preconditioned CG on heavy-column Zipf CSR."""
    from scipy import sparse as sp

    rng = np.random.default_rng(2026)
    n_samples, dim, nnz_per_row, n_out = 4096, 262_144, 48, 6
    total_nnz = n_samples * nnz_per_row
    row_ptr = np.arange(0, total_nnz + 1, nnz_per_row, dtype=np.int64)
    # Realistic heavy-tailed Zipf primes (top 16 columns appear in almost every row -> high kappa!)
    cols = np.empty((n_samples, nnz_per_row), dtype=np.int64)
    cols[:, :8] = np.arange(8)[None, :]  # dense wheel/small-prime features in every row
    cols[:, 8:] = rng.integers(8, dim, size=(n_samples, nnz_per_row - 8))
    cols.sort(axis=1)
    vals = rng.standard_normal((n_samples, nnz_per_row)).astype(np.float32)
    vals[:, :8] *= 4.0  # heavy-column scale mismatch (16x larger diag(X^T X)!)
    x_csr = sp.csr_matrix((vals.ravel(), cols.ravel(), row_ptr), shape=(n_samples, dim), dtype=np.float32)
    x_csr.sum_duplicates()
    w_true = np.zeros((dim, n_out), dtype=np.float32)
    w_true[:8] = rng.standard_normal((8, n_out)).astype(np.float32)
    tail = rng.choice(np.arange(8, dim), size=2048, replace=False)
    w_true[tail] = rng.standard_normal((2048, n_out)).astype(np.float32) * 0.2
    y = np.asarray(x_csr @ w_true, dtype=np.float32) + 0.05 * rng.standard_normal((n_samples, n_out)).astype(np.float32)

    # Warm CUDA once
    solve_sparse_cg(x_csr.indptr, x_csr.indices, x_csr.data, y, n_features=dim, ridge=0.5, max_iters=5, precond=True)
    plain = solve_sparse_cg(x_csr.indptr, x_csr.indices, x_csr.data, y, n_features=dim, ridge=0.5, max_iters=150, tol=1e-5, precond=False)
    pcg = solve_sparse_cg(x_csr.indptr, x_csr.indices, x_csr.data, y, n_features=dim, ridge=0.5, max_iters=150, tol=1e-5, precond=True)
    return {
        "dim": dim,
        "n_samples": n_samples,
        "nnz": int(x_csr.nnz),
        "device": pcg["device"],
        "plain_cg": {"iters": plain["iters"], "elapsed_s": plain["elapsed_s"], "rel_res": round(plain["rel_residual"], 7)},
        "jacobi_pcg": {"iters": pcg["iters"], "elapsed_s": pcg["elapsed_s"], "rel_res": round(pcg["rel_residual"], 7)},
        "iter_reduction_x": round(plain["iters"] / max(1, pcg["iters"]), 2),
        "wall_speedup_x": round(plain["elapsed_s"] / max(1e-6, pcg["elapsed_s"]), 2),
    }


def run_standalone_release_eval(state_dir: Path) -> dict[str, Any]:
    """Merge trained LoRA into Qwen2.5-1.5B-Instruct, calibrate imatrix, and run ZERO-TOOL standalone eval."""
    import torch
    from safetensors import safe_open
    from safetensors.numpy import save_file as save_np_safetensors
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5090 required for standalone GPU release evaluation")

    snap_root = Path(r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots")
    snaps = [p for p in snap_root.iterdir() if p.is_dir()] if snap_root.is_dir() else []
    if not snaps:
        raise FileNotFoundError("Cached Qwen2.5-1.5B-Instruct snapshot missing")
    model_dir = snaps[0]

    ep_dir = state_dir / "split-brain" / "episodes"
    lora_path = state_dir / "split-brain" / "lora-qwen25-1.5b" / "adapter_bf16.safetensors"
    train_receipt_path = state_dir / "split-brain" / "lora-qwen25-1.5b" / "train_receipt.json"
    if not lora_path.is_file():
        raise FileNotFoundError(f"Trained LoRA adapter not found: {lora_path}")

    train_eps = [json.loads(l) for l in (ep_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_eps = [json.loads(l) for l in (ep_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    frozen_eps = [json.loads(l) for l in (ep_dir / "frozen_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_receipt = json.loads(train_receipt_path.read_text(encoding="utf-8")) if train_receipt_path.is_file() else {}

    # 1. Fail-closed decontamination check on exact problem moduli
    decontam = check_decontamination(
        [str(e["n"]) for e in train_eps],
        [str(e["n"]) for e in (val_eps + frozen_eps)],
        ngram_size=1,
    )
    if not decontam["clean"]:
        raise RuntimeError(f"Decontamination check failed: {decontam}")

    def _format_pair(ep: dict[str, Any]) -> tuple[str, str]:
        p = ep["optimal_params"]
        prompt = (
            f"Select verified factorization routing for {ep['bits']}-bit integer n={ep['n']}. "
            "Respond with compact JSON containing engine, fb_size, M, skew, sq_bits, and factors.\n"
        )
        answer = json.dumps(
            {
                "engine": ep.get("engine", "siqs"),
                "fb_size": int(round(p["fb_size_k"] * 1000)),
                "M": 1 << int(round(p["sieve_m_exp"])),
                "skew": round(2.0 ** p["log2_skew"], 2),
                "sq_bits": round(p["sq_bits"], 2),
                "factors": ep["factors"],
            },
            separators=(",", ":"),
        )
        return prompt, answer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    def _encode_all(eps: list[dict[str, Any]]):
        out = []
        for ep in eps:
            prompt, answer = _format_pair(ep)
            p_ids = tokenizer(prompt, add_special_tokens=True).input_ids
            a_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False).input_ids
            ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device="cuda")
            labels = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device="cuda")
            prompt_t = torch.tensor([p_ids], dtype=torch.long, device="cuda")
            out.append((ids, labels, prompt_t))
        return out

    train_enc = _encode_all(train_eps[:32])
    val_enc = _encode_all(val_eps)
    frozen_enc = _encode_all(frozen_eps)

    @torch.no_grad()
    def _eval_standalone(model, label: str, vram_mb: float, ratio_vs_fp32: float,
                         gen_samples: int = 8) -> dict[str, Any]:
        model.eval()
        val_losses = [float(model(input_ids=ids, labels=labels).loss.item()) for ids, labels, _ in val_enc]
        frz_losses = [float(model(input_ids=ids, labels=labels).loss.item()) for ids, labels, _ in frozen_enc]
        val_loss = sum(val_losses) / max(1, len(val_losses))
        frz_loss = sum(frz_losses) / max(1, len(frz_losses))

        # Standalone greedy generation (ZERO tools!) on frozen_eval prompts: measure valid JSON schema + tok/s
        valid_json = 0
        total_gen_toks = 0
        t_gen0 = time.perf_counter()
        for _, _, prompt_t in frozen_enc[:gen_samples]:
            gen = model.generate(
                input_ids=prompt_t,
                max_new_tokens=96,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_toks = gen[0, prompt_t.shape[1] :]
            total_gen_toks += int(new_toks.numel())
            text = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
            try:
                obj = json.loads(text)
                if isinstance(obj, dict) and {"engine", "fb_size", "M", "skew", "sq_bits"}.issubset(obj.keys()):
                    valid_json += 1
            except Exception:
                pass
        gen_s = max(time.perf_counter() - t_gen0, 1e-4)
        row = {
            "variant": label,
            "vram_mb": round(vram_mb, 2),
            "ratio_vs_fp32": round(ratio_vs_fp32, 3),
            "val_loss": round(val_loss, 5),
            "val_ppl": round(math.exp(min(20.0, val_loss)), 3),
            "frozen_loss": round(frz_loss, 5),
            "frozen_ppl": round(math.exp(min(20.0, frz_loss)), 3),
            "json_valid_rate": round(valid_json / max(1, gen_samples), 4),
            "standalone_tok_s": round(total_gen_toks / gen_s, 1),
        }
        print(
            f"[standalone] {label:32s} vram={vram_mb:6.1f}MB ({ratio_vs_fp32:4.2f}x) "
            f"val_ppl={row['val_ppl']:6.2f} frozen_ppl={row['frozen_ppl']:6.2f} "
            f"json={row['json_valid_rate']*100:5.1f}% speed={row['standalone_tok_s']:5.1f} t/s",
            flush=True,
        )
        return row

    def _merge_lora_inplace(model) -> dict[str, Any]:
        rank = int(train_receipt.get("lora_rank", 8))
        scaling = float(rank * 2) / float(rank)
        lora_dict = {}
        with safe_open(str(lora_path), framework="pt", device="cuda") as sf:
            for k in sf.keys():
                lora_dict[k] = sf.get_tensor(k)
        merged_count = 0
        with torch.no_grad():
            for layer_idx, layer in enumerate(model.model.layers):
                for proj_name in ("q_proj", "v_proj"):
                    pref = f"layers.{layer_idx}.self_attn.{proj_name}"
                    a_k, b_k = f"{pref}.lora_A", f"{pref}.lora_B"
                    if a_k in lora_dict and b_k in lora_dict:
                        proj = getattr(layer.self_attn, proj_name)
                        delta = (lora_dict[b_k].float() @ lora_dict[a_k].float()) * scaling
                        proj.weight.add_(delta.to(proj.weight.dtype))
                        merged_count += 1
        return {"merged_layers": merged_count, "scaling": scaling, "rank": rank}

    def _linear_vram_mb(model) -> float:
        import torch.nn as nn
        return sum(m.weight.nbytes for m in model.modules() if isinstance(m, nn.Linear)) / 1e6

    results: list[dict[str, Any]] = []

    # Variant 1: Stock Base Qwen2.5-1.5B-Instruct (bf16)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.bfloat16).to("cuda")
    base_vram_mb = _linear_vram_mb(model)
    results.append(_eval_standalone(model, "1_stock_base_bf16", base_vram_mb, 2.0))

    # Variant 2: Trained + Merged Standalone Qwen2.5-1.5B-HELIX (bf16, ZERO harness!)
    merge_info = _merge_lora_inplace(model)
    results.append(_eval_standalone(model, "2_merged_helix_bf16", base_vram_mb, 2.0))

    # Calibrate activation imatrix strictly on train_enc (ZERO frozen_eval calibration!)
    t_im0 = time.perf_counter()
    imatrix = collect_activation_imatrix(model, [ids for ids, _, _ in train_enc])
    imatrix_s = time.perf_counter() - t_im0
    print(f"[imatrix] calibrated {len(imatrix)} linear layers on {len(train_enc)} train examples in {imatrix_s:.2f}s", flush=True)

    # Save CPU copy of merged bf16 linear weights so we can compare plain int4 vs AWQ/imatrix int4 cleanly
    merged_backup = {
        name: mod.weight.detach().cpu().clone()
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
    }

    # Variant 3: Merged + Plain int4_group (no imatrix)
    q_plain = apply_quantized_weights_inplace(model, profile="int4_group", group_size=64, imatrix=None)
    row_plain = _eval_standalone(
        model,
        "3_merged_int4_plain",
        q_plain["compressed_linear_bytes"] / 1e6,
        q_plain["vram_reduction_vs_fp32"],
    )
    row_plain["quant_info"] = q_plain
    results.append(row_plain)

    # Restore exact merged bf16 weights
    with torch.no_grad():
        for name, mod in model.named_modules():
            if name in merged_backup:
                mod.weight.copy_(merged_backup[name].to(mod.weight.device))

    # Variant 4: Merged + AWQ / imatrix-weighted int4_group
    q_awq = apply_quantized_weights_inplace(model, profile="int4_group", group_size=64, imatrix=imatrix, awq_alpha=0.5)
    row_awq = _eval_standalone(
        model,
        "4_merged_int4_imatrix_awq",
        q_awq["compressed_linear_bytes"] / 1e6,
        q_awq["vram_reduction_vs_fp32"],
    )
    row_awq["quant_info"] = q_awq
    results.append(row_awq)

    # Save release directory with MODEL_CARD.md, imatrix, and Qwen4 Spark recipe
    rel_dir = state_dir / "release" / "qwen25-1.5b-helix"
    rel_dir.mkdir(parents=True, exist_ok=True)
    save_np_safetensors(imatrix, str(rel_dir / "imatrix_scales.safetensors"))

    qwen4_spark_recipe = {
        "target_base": "Qwen4-35B-A3B-HF (~/models/Qwen4-35B-A3B-HF on DGX Spark Node B)",
        "step_1_train": "Train QLoRA/NVFP4 or BF16 LoRA on decontaminated RLVR + short-trace SFT corpus (train split only; val selects best checkpoint; frozen_eval strictly held out).",
        "step_2_merge": "Merge LoRA into BF16 HF shards (W_merged = W_base + scaling * B @ A) -> standalone weights with zero runtime harness dependency.",
        "step_3_compress_standard_release": [
            "GGUF + imatrix (llama.cpp): compute importance matrix on diverse general + HELIX calibration text, quantize to UD-Q4_K_XL (~20 GB, ~1.8x faster on Spark) and IQ3_XXS / IQ2_XXS.",
            "Blackwell NVFP4 / FP8 (vLLM / TensorRT-LLM / ModelOpt): ~4x VRAM drop vs fp32 with native 1 PFLOP Tensor Core throughput.",
            "HELIX int4_svd + AWQ/imatrix (neural_compress.py): ~7.1x vs fp32 (~3.6x vs bf16) with >0.995 cosine.",
        ],
        "step_4_honest_benchmarks": {
            "standalone_zero_tool": "Run lm-evaluation-harness / EvalPlus / LiveCodeBench on merged quantized weights with ZERO external tools vs stock Qwen4-35B-A3B.",
            "tool_augmented_agentic": "Separately report HELIX agent harness scores on SWE-bench / Terminal-Bench / WorkArena / TIR-MATH with exact scaffold disclosure.",
        },
    }

    card_md = build_release_model_card(
        model_name="Qwen2.5-1.5B-HELIX (Node A Standalone Release Prototype)",
        base_model="Qwen/Qwen2.5-1.5B-Instruct",
        license_id="Apache-2.0",
        training_summary={**{k: v for k, v in train_receipt.items() if k != "step_losses"}, "merge": merge_info},
        standalone_benchmarks=results,
        decontamination=decontam,
        qwen4_spark_recipe=qwen4_spark_recipe,
    )
    (rel_dir / "MODEL_CARD.md").write_text(card_md, encoding="utf-8")

    manifest = {
        "decontamination": decontam,
        "merge": merge_info,
        "imatrix_layers": len(imatrix),
        "imatrix_elapsed_s": round(imatrix_s, 3),
        "standalone_benchmarks": results,
        "qwen4_spark_recipe": qwen4_spark_recipe,
        "model_card": str(rel_dir / "MODEL_CARD.md"),
    }
    (rel_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="state")
    parser.add_argument("--task", choices=["pingpong", "pcg", "standalone-release", "all"], default="all")
    args = parser.parse_args(argv)
    state_dir = Path(args.state)
    out: dict[str, Any] = {}

    if args.task in ("pingpong", "all"):
        out["pingpong_24layer_4096"] = benchmark_pingpong_stack(n_layers=24, m=4096, n=4096, batch=64, repeats=10)
        print("=== PING-PONG 24-LAYER RTX 5090 BENCH ===")
        print(json.dumps(out["pingpong_24layer_4096"], indent=2, sort_keys=True), flush=True)
    if args.task in ("pcg", "all"):
        out["jacobi_pcg_262k"] = run_pcg_ablation()
        print("=== JACOBI PCG vs PLAIN CG (262k ZIPF) ===")
        print(json.dumps(out["jacobi_pcg_262k"], indent=2, sort_keys=True), flush=True)
    if args.task in ("standalone-release", "all"):
        out["standalone_release"] = run_standalone_release_eval(state_dir)
        print("=== STANDALONE RELEASE EVAL ===")
        print(json.dumps(out["standalone_release"], indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
