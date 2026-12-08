#!/usr/bin/env python3
"""Node A (RTX 5090) Live Training, RLVR, and Universal Media/Model Compression Runner.

Tasks:
  gpu-bench         Benchmark fp32 vs bf16 vs fp8 vs 130x svd_int2 matmul on RTX 5090 CUDA.
  convert-media     Convert real local image/vision/LLM .safetensors checkpoints across
                    compression tiers (int4_group, int4_svd, int2_group, svd_int2 @ 130x)
                    into state/compressed-models/ (source checkpoints strictly read-only).
  train-split-brain Generate multi-band certified train/val/frozen_eval episodes + bundle,
                    train Stage 1 250k-feature sparse/int2 controller, and run Stage 3 RLVR.
  train-lora-gpu    Run real RTX 5090 bf16 LoRA fine-tuning of local Qwen2.5-1.5B-Instruct
                    on certified train episodes (strictly excluding frozen_eval), measure
                    real val loss drop, save adapter, and compress to 130x svd_int2 delta.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.neural_compress import (
    benchmark_gpu_kernels,
    convert_safetensors,
)


def _find_local_models() -> dict[str, Path]:
    candidates = {
        "dino_v3_fp32": Path(r"C:\ComfyUI-art\models\clip_vision\dino_v3_L_naf_fp32.safetensors"),
        "birefnet_fp16": Path(r"C:\ComfyUI-art\models\background_removal\birefnet.safetensors"),
        "z_image_turbo_bf16": Path(r"C:\Users\natha\ComfyUI\models\diffusion_models\z_image_turbo_bf16.safetensors"),
        "qwen_image_vae_bf16": Path(r"C:\ComfyUI-art\models\vae\qwen_image_vae.safetensors"),
        "flux_ae_fp32": Path(r"C:\Users\natha\ComfyUI\models\vae\ae.safetensors"),
    }
    hf_qwen = Path(r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots")
    if hf_qwen.is_dir():
        snaps = list(hf_qwen.rglob("model.safetensors"))
        if snaps:
            candidates["qwen25_1.5b_bf16"] = snaps[0]
    return {k: v for k, v in candidates.items() if v.is_file()}


def run_gpu_bench() -> dict[str, Any]:
    shapes = [
        ("dit_llm_4096x4096", 4096, 4096, 64),
        ("mlp_4096x11008", 11008, 4096, 64),
        ("vision_audio_1024x4096", 4096, 1024, 128),
    ]
    out = {}
    for label, m, n, b in shapes:
        out[label] = benchmark_gpu_kernels(m=m, n=n, batch=b, repeats=25)
    return out


def run_convert_media(state_dir: Path, models: list[str] | None = None,
                      profiles: list[str] | None = None,
                      target_ratio: float = 130.0) -> dict[str, Any]:
    available = _find_local_models()
    chosen = models or [k for k in ("dino_v3_fp32", "birefnet_fp16", "qwen25_1.5b_bf16", "z_image_turbo_bf16") if k in available]
    profs = profiles or ["int4_group", "svd_int2"]
    out_root = state_dir / "compressed-models"
    out_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for name in chosen:
        if name not in available:
            results[name] = {"skipped": True, "reason": "not found on disk"}
            continue
        src = available[name]
        results[name] = {}
        for prof in profs:
            suffix = f"{prof}_{int(target_ratio)}x" if prof == "svd_int2" else prof
            dst = out_root / f"{name}.{suffix}.safetensors"
            rep = convert_safetensors(
                src,
                dst,
                profile=prof,
                group_size=64,
                target_ratio_fp32=target_ratio,
                min_numel=16_384,
                device="auto",
            )
            results[name][suffix] = rep
            print(
                f"[convert] {name:20s} {suffix:16s} "
                f"src={rep['source_tensor_bytes']/1e6:7.1f}MB -> {rep['compressed_tensor_bytes']/1e6:6.2f}MB "
                f"({rep['vram_reduction_vs_source']:6.2f}x vs src, {rep['vram_reduction_vs_fp32']:6.2f}x vs fp32) "
                f"cos={rep['mean_cosine']:.4f} psnr={rep['mean_psnr_db']:.1f}dB "
                f"in {rep['elapsed_s']:.1f}s ({rep['device']})",
                flush=True,
            )
    summary_path = out_root / "conversion-summary.json"
    summary_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


def run_train_split_brain(state_dir: Path, *, bands: list[int] | None = None,
                          per_band_train: int = 16, group_size: int = 8) -> dict[str, Any]:
    from qwen_learning import frontier_episodes, split_brain as bundle_mod
    from qwen_learning.split_brain_trainer import (
        SparkLearnerBridge,
        SparseSieveController,
        assert_split_disjoint,
        collect_grpo_rollout_group,
        default_solver_params,
        generate_split_corpus,
        grpo_policy_step,
        run_oracle_episode,
    )

    bit_bands = bands or [64, 80, 96, 112]
    all_train: list[dict[str, Any]] = []
    all_val: list[dict[str, Any]] = []
    all_frozen: list[dict[str, Any]] = []
    bundle_records: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for bits in bit_bands:
        tr = generate_split_corpus("train", bits=bits, count=per_band_train, seed=100 + bits)
        va = generate_split_corpus("val", bits=bits, count=max(4, per_band_train // 4), seed=200 + bits)
        fr = generate_split_corpus("frozen_eval", bits=bits, count=max(4, per_band_train // 4), seed=300 + bits)
        assert_split_disjoint([x["n"] for x in tr], [x["n"] for x in va], [x["n"] for x in fr])

        for split_name, bucket, items in (("train", all_train, tr), ("val", all_val, va), ("frozen_eval", all_frozen, fr)):
            for it in items:
                ep = run_oracle_episode(it["n"], engine="siqs", budget_s=20.0)
                if ep["certified_exact"]:
                    bucket.append(ep)
                    # Also emit root-schema certified record for Node B bundle transport
                    prob = {"kind": "semiprime", "n": str(it["n"]), "bits": int(it["bits"])}
                    bundle_split = frontier_episodes.split_for(prob)
                    if bundle_split != split_name:
                        raise ValueError(
                            f"Split mismatch for n={it['n']}: trainer={split_name} != bundle={bundle_split}"
                        )
                    rec = {
                        "schema": frontier_episodes.SCHEMA,
                        "created_at": int(time.time()),
                        "split": bundle_split,
                        "problem": prob,
                        "engine": "helix:siqs",
                        "action": ep["optimal_params"],
                        "telemetry": {"elapsed_s": ep["elapsed_s"]},
                        "certificate": {"factors": ep["factors"], "verified": True, "method": "exact_product"},
                        "reward": 1.0,
                        "verification_reason": "exact product",
                    }
                    ok, _ = frontier_episodes.validate_episode(rec)
                    if ok:
                        bundle_records.append(rec)
        print(
            f"[episodes] band={bits}b certified: train={len([e for e in all_train if abs(e['bits']-bits)<=1])} "
            f"val={len([e for e in all_val if abs(e['bits']-bits)<=1])} "
            f"frozen={len([e for e in all_frozen if abs(e['bits']-bits)<=1])}",
            flush=True,
        )

    # Write split JSONL files + root-compatible verified bundle
    ep_dir = state_dir / "split-brain" / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    for name, items in (("train", all_train), ("val", all_val), ("frozen_eval", all_frozen)):
        with (ep_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in items:
                fh.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")

    # Deduplicate canonical problems for strict root bundle verifier
    seen_p = set()
    unique_bundle = []
    for rec in bundle_records:
        k = frontier_episodes.canonical_problem(rec["problem"])
        if k not in seen_p:
            seen_p.add(k)
            unique_bundle.append(rec)
    bundle_jsonl = ep_dir / "frontier_episodes_multiband.jsonl"
    frontier_episodes.write_jsonl(bundle_jsonl, unique_bundle)
    bundle_tgz = state_dir / "split-brain" / "bundles" / "node_a_multiband.tar.gz"
    bundle_report = bundle_mod.build_bundle(bundle_jsonl, bundle_tgz)
    bundle_verify = bundle_mod.verify_bundle(bundle_tgz)

    # Stage 1: Fit 250k-feature Sparse / int2 Controller strictly on train, tuned on val
    ctrl = SparseSieveController(state_dir)
    ctrl_report = ctrl.fit(all_train, all_val, polish_passes=3)
    # Also report read-only frozen_eval MSE (NEVER used for tuning/selection!)
    import numpy as np
    from qwen_learning.split_brain_trainer import _params_to_vec, predict_tanh_mlp
    xf = np.vstack([ctrl._featurize(int(e["n"])) for e in all_frozen])
    yf = np.vstack([_params_to_vec(e["optimal_params"]) for e in all_frozen])
    xf_n = (xf - ctrl.x_mean) / ctrl.x_std
    yf_n = (yf - ctrl.y_mean) / ctrl.y_std
    frozen_mse = float(np.mean((predict_tanh_mlp(ctrl.weights, xf_n) - yf_n) ** 2))
    ctrl_report["frozen_eval_mse_readonly"] = round(frozen_mse, 6)
    # Dense 250k x 24 fp32 vs packed int2 ratio
    dense_250k_fp32_bytes = 250_000 * 24 * 4
    ctrl_report["vram_reduction_vs_dense_250k_fp32"] = round(
        dense_250k_fp32_bytes / max(1, ctrl_report["weight_bytes_int2"]), 1
    )
    print(
        f"[stage1-controller] train={len(all_train)} val={len(all_val)} frozen={len(all_frozen)} "
        f"bytes_int2={ctrl_report['weight_bytes_int2']}B "
        f"ratio_vs_f64={ctrl_report['compression_vs_f64']}x "
        f"ratio_vs_dense250k_fp32={ctrl_report['vram_reduction_vs_dense_250k_fp32']}x "
        f"r2={ctrl_report['calibration_r2']:.4f} val_mse={ctrl_report['val_mse_int2']:.5f} "
        f"frozen_mse={frozen_mse:.5f}",
        flush=True,
    )

    # Stage 3: Live RLVR / GRPO multi-step policy training on train split
    rng = random.Random(2026)
    logits = {"siqs": 0.0, "spsc": 0.0, "gnfs": 0.0}
    bridge = SparkLearnerBridge(state_dir)
    rlvr_history = []
    rlvr_ns = [int(ep["n"]) for ep in all_train if ep["bits"] <= 82][:8]
    for step_idx in range(1, 4):
        batch_ns = rlvr_ns[(step_idx - 1) * 2 : step_idx * 2] or rlvr_ns[:2]
        groups = []
        for num in batch_ns:
            base = default_solver_params(num)

            def _actor(_prompt: str, g: int, _base=base):
                # Softmax sample across engines + parameter jitter
                exps = {k: math.exp(v) for k, v in logits.items()}
                z = sum(exps.values())
                probs = {k: exps[k] / z for k in logits}
                out = []
                for idx in range(g):
                    eng = "siqs" if idx < (g - 2) else ("spsc" if idx == g - 2 else "gnfs")
                    mult = 0.70 + 0.15 * (idx % 4)
                    fb_k = max(1.0, _base["fb_size_k"] * mult)
                    out.append({
                        "action": {
                            "engine": eng,
                            **_base,
                            "fb_size_k": round(fb_k, 3),
                            "fb_size": int(round(fb_k * 1000)),
                            "budget_s": 12.0,
                        },
                        "logprob": round(math.log(max(probs.get(eng, 0.1), 1e-4)), 5),
                    })
                return out

            grp = collect_grpo_rollout_group(num, actor_fn=_actor, group_size=group_size)
            groups.append(grp)
        push = bridge.push_rollout_batch(groups, step=step_idx)
        step = grpo_policy_step(groups, logits, lr=0.15)
        logits = dict(step["logits"])
        rlvr_history.append({
            "step": step_idx,
            "groups": len(groups),
            "mean_reward": round(sum(g["mean_reward"] for g in groups) / max(1, len(groups)), 4),
            "certified_rate": round(sum(g["certified_rate"] for g in groups) / max(1, len(groups)), 4),
            "logits": logits,
            "staged_path": push.get("path") or push.get("staged_path"),
        })
        print(
            f"[stage3-rlvr] step={step_idx} mean_reward={rlvr_history[-1]['mean_reward']:+.4f} "
            f"cert_rate={rlvr_history[-1]['certified_rate']:.2f} logits={logits}",
            flush=True,
        )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bands": bit_bands,
        "counts": {"train": len(all_train), "val": len(all_val), "frozen_eval": len(all_frozen)},
        "bundle": {
            "path": bundle_report["path"],
            "bytes": bundle_report["bytes"],
            "sha256": bundle_report["sha256"],
            "verified": bundle_verify["verified"],
            "count": bundle_verify["dataset"]["count"],
        },
        "controller": ctrl_report,
        "rlvr_history": rlvr_history,
    }
    out_file = state_dir / "split-brain" / "node_a_training_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_train_lora_gpu(state_dir: Path, *, steps: int = 36, rank: int = 8,
                       lr: float = 2e-4) -> dict[str, Any]:
    """Real RTX 5090 bf16 LoRA fine-tuning of cached Qwen2.5-1.5B-Instruct on certified episodes."""
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("train-lora-gpu requires a CUDA PyTorch environment (RTX 5090)")

    snap_root = Path(r"C:\Users\natha\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct\snapshots")
    snaps = [p for p in snap_root.iterdir() if p.is_dir()] if snap_root.is_dir() else []
    if not snaps:
        raise FileNotFoundError("Cached Qwen2.5-1.5B-Instruct snapshot not found")
    model_dir = snaps[0]

    ep_dir = state_dir / "split-brain" / "episodes"
    train_path = ep_dir / "train.jsonl"
    val_path = ep_dir / "val.jsonl"
    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError("Run --task train-split-brain first to generate certified train/val episodes")

    from qwen_learning.split_brain_trainer import assign_split  # noqa: PLC0415

    train_eps = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_eps = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Strict LIVE canonical split hygiene check: refuse any stale-split, non-train, or uncertified record!
    for ep in train_eps:
        if ep.get("split") != "train" or assign_split(int(ep["n"])) != "train" or not ep.get("certified_exact"):
            raise ValueError("Refusing stale-split, non-train, or uncertified record in LoRA training")
    for ep in val_eps:
        if ep.get("split") != "val" or assign_split(int(ep["n"])) != "val" or not ep.get("certified_exact"):
            raise ValueError("Refusing stale-split, non-val, or uncertified record in LoRA validation")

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

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.bfloat16,
    ).to("cuda")
    model.requires_grad_(False)
    model.config.use_cache = False

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
            super().__init__()
            self.base = base
            self.r = r
            self.scaling = alpha / float(r)
            # fp32 master parameters preserve small gradient updates cleanly on Blackwell bf16 base!
            self.lora_A = nn.Parameter(
                torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32) * (1.0 / math.sqrt(base.in_features))
            )
            self.lora_B = nn.Parameter(
                torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a_c = self.lora_A.to(dtype=x.dtype)
            b_c = self.lora_B.to(dtype=x.dtype)
            return self.base(x) + (x @ a_c.T @ b_c.T) * self.scaling

    lora_modules: dict[str, LoRALinear] = {}
    for layer_idx, layer in enumerate(model.model.layers):
        for proj_name in ("q_proj", "v_proj"):
            orig = getattr(layer.self_attn, proj_name)
            wrapped = LoRALinear(orig, r=rank, alpha=float(rank * 2))
            setattr(layer.self_attn, proj_name, wrapped)
            lora_modules[f"layers.{layer_idx}.self_attn.{proj_name}"] = wrapped

    trainable_params = [p for m in lora_modules.values() for p in (m.lora_A, m.lora_B)]
    n_trainable = sum(p.numel() for p in trainable_params)

    def _encode_example(ep: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        prompt, answer = _format_pair(ep)
        p_ids = tokenizer(prompt, add_special_tokens=True).input_ids
        a_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False).input_ids
        ids = torch.tensor([p_ids + a_ids], dtype=torch.long, device="cuda")
        # Prompt-masked SFT: labels = -100 on prompt tokens, exact loss on JSON answer only
        labels = torch.tensor([[-100] * len(p_ids) + a_ids], dtype=torch.long, device="cuda")
        return ids, labels

    train_encoded = [_encode_example(ep) for ep in train_eps]
    val_encoded = [_encode_example(ep) for ep in val_eps]

    @torch.no_grad()
    def _eval_loss(dataset) -> float:
        model.eval()
        losses = []
        for ids, labels in dataset:
            out = model(input_ids=ids, labels=labels)
            losses.append(float(out.loss.item()))
        return float(sum(losses) / max(1, len(losses)))

    torch.cuda.reset_peak_memory_stats()
    val_loss_before = _eval_loss(val_encoded)
    train_loss_before = _eval_loss(train_encoded[: min(16, len(train_encoded))])

    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    model.train()
    step_losses: list[float] = []
    grad_accum = 4
    rng = random.Random(42)
    for step_i in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(grad_accum):
            ids, labels = train_encoded[rng.randrange(len(train_encoded))]
            out = model(input_ids=ids, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            acc_loss += float(out.loss.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        step_losses.append(round(acc_loss, 5))
        if step_i % 9 == 0 or step_i == steps:
            print(f"[lora-gpu] step={step_i}/{steps} train_loss={acc_loss:.4f}", flush=True)

    val_loss_after = _eval_loss(val_encoded)
    train_loss_after = _eval_loss(train_encoded[: min(16, len(train_encoded))])
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    elapsed_s = time.perf_counter() - t0

    # Save raw BF16 LoRA adapter + convert to ultra-compact packed int2 delta!
    out_dir = state_dir / "split-brain" / "lora-qwen25-1.5b"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_lora = {}
    for name, mod in lora_modules.items():
        raw_lora[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
        raw_lora[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.bfloat16).contiguous()
    adapter_path = out_dir / "adapter_bf16.safetensors"
    save_file(raw_lora, str(adapter_path))

    # Compress the trained LoRA adapter itself with packed int2 (and measure exact ratio vs full 1.5B fp32 base!)
    adapter_int2_path = out_dir / "adapter_int2.safetensors"
    int2_rep = convert_safetensors(
        adapter_path,
        adapter_int2_path,
        profile="int2_group",
        group_size=64,
        min_numel=1024,
        device="cuda",
    )
    # Stage checksummed compressed delta into SparkLearnerBridge + auditable delta_gate receipt (never auto-activated!)
    from qwen_learning import delta_gate
    from qwen_learning.split_brain_trainer import SparkLearnerBridge
    delta_bytes = adapter_int2_path.read_bytes()
    delta_sha = hashlib.sha256(delta_bytes).hexdigest()
    bridge = SparkLearnerBridge(state_dir)
    staged = bridge.receive_weight_delta(delta_bytes, step=steps, expected_sha256=delta_sha)
    gate_receipt = delta_gate.gate_delta(
        staged["path"],
        delta_sha,
        baseline_metric=round(-val_loss_before, 6),
        candidate_metric=round(-val_loss_after, 6),
        min_improvement=0.02,
        frozen_eval_touched=False,
        state_dir=state_dir / "split-brain" / "delta-gates",
    )

    base_fp32_bytes = 1_543_714_304 * 4
    report = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "device": torch.cuda.get_device_name(0),
        "lora_rank": rank,
        "trainable_params": n_trainable,
        "train_examples": len(train_eps),
        "val_examples": len(val_eps),
        "steps": steps,
        "grad_accum": grad_accum,
        "lr": lr,
        "train_loss_before": round(train_loss_before, 5),
        "train_loss_after": round(train_loss_after, 5),
        "val_loss_before": round(val_loss_before, 5),
        "val_loss_after": round(val_loss_after, 5),
        "val_loss_reduction_pct": round(100.0 * (val_loss_before - val_loss_after) / max(val_loss_before, 1e-8), 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_s": round(elapsed_s, 2),
        "adapter_bf16_bytes": int(adapter_path.stat().st_size),
        "adapter_int2_bytes": int(adapter_int2_path.stat().st_size),
        "adapter_int2_compression_vs_bf16": int2_rep["vram_reduction_vs_source"],
        "adapter_int2_compression_vs_fp32": int2_rep["vram_reduction_vs_fp32"],
        "adapter_int2_cosine": int2_rep["mean_cosine"],
        "delta_compression_vs_full_1.5b_fp32": round(base_fp32_bytes / max(1, len(delta_bytes)), 1),
        "staged_delta": staged,
        "delta_gate": gate_receipt,
        "step_losses": step_losses,
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[lora-gpu] DONE in {elapsed_s:.1f}s peak_vram={peak_vram_gb:.2f}GB "
        f"val_loss: {val_loss_before:.4f} -> {val_loss_after:.4f} (-{report['val_loss_reduction_pct']}%) "
        f"adapter: {adapter_path.stat().st_size/1e3:.1f}KB bf16 -> {adapter_int2_path.stat().st_size/1e3:.1f}KB int2 "
        f"(cos={int2_rep['mean_cosine']:.4f})",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", default="state")
    parser.add_argument("--task", choices=["gpu-bench", "convert-media", "train-split-brain", "train-lora-gpu", "all"], default="gpu-bench")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--profiles", nargs="*", default=None)
    parser.add_argument("--target-ratio", type=float, default=130.0)
    parser.add_argument("--per-band", type=int, default=16)
    parser.add_argument("--lora-steps", type=int, default=36)
    args = parser.parse_args(argv)
    state_dir = Path(args.state)

    if args.task in ("gpu-bench", "all"):
        res = run_gpu_bench()
        print("=== GPU BENCH ===")
        print(json.dumps(res, indent=2, sort_keys=True))
    if args.task in ("train-split-brain", "all"):
        res = run_train_split_brain(state_dir, per_band_train=args.per_band)
        print("=== SPLIT-BRAIN TRAIN ===")
        print(json.dumps(res, indent=2, sort_keys=True))
    if args.task in ("train-lora-gpu", "all"):
        res = run_train_lora_gpu(state_dir, steps=args.lora_steps)
        print("=== LORA GPU TRAIN ===")
        print(json.dumps({k: v for k, v in res.items() if k != "step_losses"}, indent=2, sort_keys=True))
    if args.task in ("convert-media", "all"):
        res = run_convert_media(state_dir, models=args.models, profiles=args.profiles, target_ratio=args.target_ratio)
        print("=== MEDIA CONVERSIONS ===")
        print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
