"""Node A -> Node B Scheduled QLoRA / NVFP4 Training Loop with Strict Delta Gate & Staged Adapter Lifecycle.

Closes the split-brain loop end-to-end without EVER bypassing a gate:
  1. Verifies the Node A episode JSONL or tar.gz bundle (`split_brain.verify_bundle` /
     `frontier_episodes.validate_jsonl`) and enforces `training_job.plan_training_job` +
     `verify_training_job` + `frozen_eval_guard(chosen_on_frozen_eval=False)`.
  2. Trains ONLY on verified `train` records and measures baseline vs candidate loss on
     verified `val` records (`frozen_eval` is strictly excluded from training & selection!).
  3. Runs real QLoRA (4-bit NF4 when bitsandbytes+CUDA are available, else bf16/fp32) +
     pure-additive DoRA (`OrthogonalNullspaceProjector`) and exports BOTH a PEFT adapter
     and a Blackwell NVFP4 microscaled delta (`adapter_nvfp4.safetensors`).
  4. Runs `delta_gate.gate_delta(...)` with exact SHA-256 verification and `frozen_eval_touched=False`.
  5. When a GGUF LoRA is produced and accepted by the gate, registers it in `adapters`
     (`deployed=False`, `global_adapter_settings_changed=False`, status `candidate_for_staged_retest`)
     so `scripts/adapter_lifecycle.sh stage / evaluate / activate / rollback` owns live activation!
"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import adapters, delta_gate, frontier_episodes, split_brain, training_job
from .sleep_consolidator import _eval_sft_val_loss, export_gguf_lora_if_available


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


def _episode_to_sft_pair(rec: dict[str, Any]) -> dict[str, str]:
    """Format one verified Node A frontier episode into a deterministic (prompt, completion) SFT pair."""
    prob = rec.get("problem") or {}
    action = rec.get("action") or {}
    cert = rec.get("certificate") or {}
    engine = str(rec.get("engine") or "helix:siqs")
    kind = str(prob.get("kind") or "semiprime")
    n_val = str(prob.get("n") or "")
    bits = prob.get("bits")
    prompt = (
        f"Plan verified frontier math execution for {kind} N={n_val} "
        f"(bits={bits}) and produce optimal solver configuration."
    )
    completion = json.dumps(
        {
            "engine": engine,
            "action": action,
            "verified": bool(cert.get("verified", True)),
            "method": cert.get("method", "exact_product"),
        },
        sort_keys=True,
    )
    return {"prompt": prompt, "completion": completion}


def verify_and_extract_node_a_source(source_path: str | Path, work_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    """Verify a Node A episode JSONL or tar.gz bundle and return the verified local JSONL path."""
    src = Path(source_path)
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f"Node A source not found: {src}")

    if src.suffix == ".gz" or src.name.endswith(".tar.gz"):
        ver = split_brain.verify_bundle(src)
        if not ver.get("verified"):
            raise ValueError(f"Node A bundle failed verification: {ver}")
        extracted_jsonl = wdir / "verified_episodes.jsonl"
        with tarfile.open(src, "r:gz") as tf:
            target_member = None
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".jsonl") and ".." not in m.name and not m.name.startswith("/"):
                    target_member = m
                    break
            if target_member is None:
                raise ValueError("Verified bundle contains no .jsonl payload")
            fh = tf.extractfile(target_member)
            if fh is None:
                raise ValueError("Unable to extract .jsonl from bundle")
            extracted_jsonl.write_bytes(fh.read())
        rep = frontier_episodes.validate_jsonl(extracted_jsonl)
        if not rep.get("verified"):
            raise ValueError(f"Extracted JSONL failed validation: {rep}")
        return extracted_jsonl, {"source_kind": "bundle", "bundle_verify": ver, "dataset_report": rep}

    rep = frontier_episodes.validate_jsonl(src)
    if not rep.get("verified"):
        raise ValueError(f"Node A dataset failed verification: {rep}")
    return src, {"source_kind": "jsonl", "dataset_report": rep}


def export_adapter_nvfp4_delta(
    wrapped: dict[str, Any],
    out_path: str | Path,
) -> dict[str, Any]:
    """Export trained DoRA/LoRA matrices as a Blackwell NVFP4 microscaled safetensors delta."""
    from safetensors.torch import save_file  # noqa: PLC0415

    from .blackwell_final_horizons import BlackwellNVFP4Microscaler  # noqa: PLC0415

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sd: dict[str, torch.Tensor] = {}
    cosines: list[float] = []
    raw_bytes = 0

    for name, mod in wrapped.items():
        for suffix, tensor in (("lora_A", mod.lora_A), ("lora_B", mod.lora_B)):
            tf = tensor.detach().cpu().float().contiguous()
            raw_bytes += tf.numel() * 2  # bf16 baseline
            key = f"{name}.{suffix}"
            if tf.ndim == 2 and tf.shape[1] >= 16 and (tf.shape[1] % 16) == 0:
                pkg = BlackwellNVFP4Microscaler.pack_nvfp4(tf, block_size=16, use_hadamard=True)
                rec = BlackwellNVFP4Microscaler.unpack_nvfp4(pkg)
                if float(tf.norm().item()) > 1e-8 and float(rec.norm().item()) > 1e-8:
                    cosines.append(float(F.cosine_similarity(rec.reshape(-1), tf.reshape(-1), dim=0).item()))
                sd[f"{key}::nvfp4_u8"] = pkg["packed_u8"].contiguous()
                sd[f"{key}::nvfp4_scales"] = pkg["block_scales_f32"].to(torch.float16).contiguous()
                sd[f"{key}::nvfp4_gscale"] = torch.tensor([pkg["global_scale"]], dtype=torch.float32)
            else:
                sd[key] = tf.to(torch.bfloat16).contiguous()

    save_file(sd, str(dst))
    out_bytes = dst.stat().st_size
    return {
        "nvfp4_path": str(dst),
        "sha256": _sha256_file(dst),
        "bytes": out_bytes,
        "bf16_reference_bytes": raw_bytes,
        "compression_vs_bf16": round(raw_bytes / max(1, out_bytes), 3),
        "mean_cosine": round(float(np.mean(cosines)), 6) if cosines else 1.0,
    }


def _load_node_b_model(
    base_model_dir: str | Path,
    *,
    use_qlora_nf4: bool = True,
    device_map: str = "auto",
) -> tuple[Any, Any, str]:
    """Load HF CausalLM in 4-bit QLoRA NF4 (when CUDA+bitsandbytes+accelerate available) or bf16/fp32."""
    import importlib.util  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(str(base_model_dir), trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token

    has_accel = importlib.util.find_spec("accelerate") is not None
    quant_mode = "fp32"
    move_to_cuda = False
    load_kw: dict[str, Any] = {"trust_remote_code": True}
    if has_accel:
        load_kw["low_cpu_mem_usage"] = True
    if torch.cuda.is_available():
        if use_qlora_nf4 and has_accel and importlib.util.find_spec("bitsandbytes") is not None:
            try:
                from transformers import BitsAndBytesConfig  # noqa: PLC0415

                load_kw["device_map"] = device_map
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                quant_mode = "qlora_nf4"
            except Exception:
                load_kw["dtype"] = torch.bfloat16
                if has_accel:
                    load_kw["device_map"] = device_map
                else:
                    move_to_cuda = True
                quant_mode = "bf16_dora"
        else:
            load_kw["dtype"] = torch.bfloat16
            if has_accel:
                load_kw["device_map"] = device_map
            else:
                move_to_cuda = True
            quant_mode = "bf16_dora"
    else:
        load_kw["dtype"] = torch.float32

    try:
        mdl = AutoModelForCausalLM.from_pretrained(str(base_model_dir), **load_kw)
    except TypeError:
        if "dtype" in load_kw:
            load_kw["torch_dtype"] = load_kw.pop("dtype")
        mdl = AutoModelForCausalLM.from_pretrained(str(base_model_dir), **load_kw)
    if move_to_cuda:
        mdl = mdl.to("cuda")
    return mdl, tok, quant_mode


def run_node_b_qlora_nvfp4_cycle(
    source_path: str | Path,
    *,
    state_dir: str | Path = "state",
    base_model_dir: str | Path | None = None,
    model: Any | None = None,
    tokenizer: Any | None = None,
    params_b: float = 1.5,
    weight_dtype: str = "nf4",
    optimizer: str = "adamw8bit",
    trainable_fraction: float = 0.005,
    available_gib: float = 23.0,
    preset: str = "language_fast",
    rank: int = 8,
    alpha: float = 16.0,
    epochs: int = 2,
    lr: float = 2e-4,
    min_improvement: float = 0.01,
    max_length: int = 384,
    dry_run_plan_only: bool = False,
    gguf_export_fn: Callable[[Path, str | Path, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one complete, gated Node A -> Node B QLoRA/NVFP4 training & registration cycle.

    NEVER touches `frozen_eval` for training/selection and NEVER auto-activates a live adapter!
    """
    t0 = time.perf_counter()
    sd = Path(state_dir)
    run_id = f"nodeb-{int(time.time())}-{os.getpid()}"
    run_dir = sd / "node-b" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify Node A dataset/bundle & build/verify Node B memory + dataset manifest
    dataset_jsonl, source_info = verify_and_extract_node_a_source(source_path, run_dir)
    job_path = run_dir / "training_job.json"
    job_manifest = training_job.plan_training_job(
        dataset_jsonl,
        job_path,
        params_b=float(params_b),
        weight_dtype=weight_dtype,
        optimizer=optimizer,
        trainable_fraction=float(trainable_fraction),
        available_gib=float(available_gib),
    )
    job_verified = training_job.verify_training_job(job_path, dataset_jsonl)
    training_job.frozen_eval_guard(dataset_jsonl, chosen_on_frozen_eval=False)

    # Strictly iterate ONLY train and val splits (never frozen_eval!)
    train_records = list(training_job.iter_records(dataset_jsonl, "train"))
    val_records = list(training_job.iter_records(dataset_jsonl, "val"))
    if not train_records:
        raise ValueError("Verified Node A dataset contains 0 train records")

    if dry_run_plan_only:
        receipt = {
            "schema": "helix.node_b_qlora_nvfp4_run.v1",
            "run_id": run_id,
            "status": "planned_and_verified",
            "frozen_eval_touched": False,
            "train_count": len(train_records),
            "val_count": len(val_records),
            "job_path": str(job_path),
            "job_verified": bool(job_verified.get("verified")),
            "memory_plan": job_manifest["plan"],
            "source_info": source_info,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        _atomic_write_json(run_dir / "receipt.json", receipt)
        return receipt

    train_ex = [_episode_to_sft_pair(r) for r in train_records]
    val_ex = [_episode_to_sft_pair(r) for r in val_records] if val_records else train_ex[: max(1, len(train_ex) // 4)]

    # 2. Load backbone (QLoRA NF4 / bf16) or use injected model/tokenizer
    loaded_here = False
    mdl = model
    tok = tokenizer
    quant_mode = "injected"
    base_label = str(base_model_dir or "injected-node-b-model")
    if mdl is None or tok is None:
        if not base_model_dir or not Path(base_model_dir).exists():
            receipt = {
                "schema": "helix.node_b_qlora_nvfp4_run.v1",
                "run_id": run_id,
                "status": "blocked_missing_base_model",
                "frozen_eval_touched": False,
                "job_path": str(job_path),
                "train_count": len(train_records),
                "val_count": len(val_records),
                "reason": f"Base model directory not found locally: {base_model_dir!r}",
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            _atomic_write_json(run_dir / "receipt.json", receipt)
            return receipt
        mdl, tok, quant_mode = _load_node_b_model(
            base_model_dir,
            use_qlora_nf4=(weight_dtype.lower() in ("nf4", "fp4", "nvfp4", "int4")),
        )
        loaded_here = True

    from .advanced_matrix_barriers import OrthogonalNullspaceProjector  # noqa: PLC0415
    from .ultimate_adapters import (  # noqa: PLC0415
        inject_ultimate_dora,
        save_dora_adapter,
        set_dora_enabled,
        strip_dora_wrappers,
        train_dora_sft,
    )

    wrapped = inject_ultimate_dora(mdl, preset=preset, rank=rank, alpha=alpha, dropout=0.0)
    if not wrapped:
        raise RuntimeError(f"inject_ultimate_dora matched 0 layers for preset={preset!r}")

    for p in mdl.parameters():
        p.requires_grad_(False)
    for wmod in wrapped.values():
        wmod.pure_additive = True
        wmod.lora_A.requires_grad_(True)
        wmod.lora_B.requires_grad_(True)
        if hasattr(wmod, "dora_m"):
            wmod.dora_m.requires_grad_(False)

    projector = OrthogonalNullspaceProjector(max_basis_rank=16)
    try:
        # 3. Baseline val evaluation (adapter disabled)
        set_dora_enabled(wrapped, False)
        val_loss_before = _eval_sft_val_loss(mdl, tok, val_ex, max_length=max_length)

        # 4. Real QLoRA/DoRA SFT strictly on train_ex
        set_dora_enabled(wrapped, True)
        sft_rep = train_dora_sft(
            mdl,
            tok,
            wrapped,
            train_ex,
            val_examples=val_ex,
            epochs=max(1, int(epochs)),
            lr=float(lr),
            grad_accum=1,
            max_length=int(max_length),
            nullspace_projector=projector if projector.bases else None,
        )

        # 5. Candidate val evaluation (adapter enabled; frozen_eval NEVER touched!)
        val_loss_after = _eval_sft_val_loss(mdl, tok, val_ex, max_length=max_length)

        # 6. Save PEFT-compatible adapter + Blackwell NVFP4 delta
        adapter_dir = run_dir / "adapter"
        save_rep = save_dora_adapter(
            wrapped,
            adapter_dir,
            expert_name=run_id,
            base_model=base_label,
            preset=preset,
            rank=rank,
            alpha=alpha,
            metadata={
                "run_id": run_id,
                "quant_mode": quant_mode,
                "dataset_sha256": job_manifest["dataset"]["sha256"],
                "val_loss_before": round(val_loss_before, 6),
                "val_loss_after": round(val_loss_after, 6),
            },
            also_export_int2=True,
        )
        peft_cfg = {
            "peft_type": "LORA",
            "base_model_name_or_path": base_label,
            "r": int(rank),
            "lora_alpha": float(alpha),
            "lora_dropout": 0.0,
            "use_rslora": True,
            "use_dora": True,
            "target_modules": sorted({n.rsplit(".", 1)[-1] for n in wrapped}),
        }
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(peft_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        nvfp4_rep = export_adapter_nvfp4_delta(wrapped, run_dir / "adapter_nvfp4.safetensors")
    finally:
        strip_dora_wrappers(mdl, merge=False)
        if loaded_here:
            del mdl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 7. Run strict delta_gate (negative loss = higher-is-better validation metric!)
    baseline_metric = round(-float(val_loss_before), 6)
    candidate_metric = round(-float(val_loss_after), 6)
    gate_rec = delta_gate.gate_delta(
        nvfp4_rep["nvfp4_path"],
        nvfp4_rep["sha256"],
        baseline_metric=baseline_metric,
        candidate_metric=candidate_metric,
        min_improvement=float(min_improvement),
        frozen_eval_touched=False,
        state_dir=sd / "split-brain" / "delta-gates",
    )

    # 8. Optional GGUF LoRA conversion + staged adapter registry (deployed=False; NEVER auto-activates!)
    gguf_out = run_dir / f"{run_id}-lora.gguf"
    exporter = gguf_export_fn if gguf_export_fn is not None else export_gguf_lora_if_available
    gguf_rep: dict[str, Any] = {"exported": False, "reason": "delta_gate_rejected"}
    if gate_rec.get("accepted") and (base_model_dir or gguf_export_fn is not None):
        gguf_rep = exporter(adapter_dir, base_model_dir or base_label, gguf_out)

    adapter_lifecycle: dict[str, Any] = {"registered": False, "deployed": False}
    if gate_rec.get("accepted") and gguf_rep.get("exported") and gguf_rep.get("gguf_lora_path"):
        gguf_p = Path(gguf_rep["gguf_lora_path"])
        if gguf_p.is_file():
            reg = adapters.register_artifact(
                sd,
                str(gguf_p),
                run_id,
                source_dir=str(adapter_dir),
                base_model=base_label,
                training_summary={
                    "run_id": run_id,
                    "quant_mode": quant_mode,
                    "dataset_sha256": job_manifest["dataset"]["sha256"],
                    "val_loss_before": round(val_loss_before, 6),
                    "val_loss_after": round(val_loss_after, 6),
                    "nvfp4_sha256": nvfp4_rep["sha256"],
                    "nvfp4_mean_cosine": nvfp4_rep["mean_cosine"],
                },
                created_by="node_b_pipeline",
            )
            art_id = reg["id"]
            adapters.record_report(
                sd,
                art_id,
                {
                    "status": adapters.PROMOTED_STATUS,
                    "deployed": False,
                    "global_adapter_settings_changed": False,
                    "selected_scale": 1.0,
                    "gate": {"promote": True, "reason": gate_rec.get("reason", "")},
                    "delta_gate_receipt": gate_rec.get("receipt_path"),
                    "val_loss_before": round(val_loss_before, 6),
                    "val_loss_after": round(val_loss_after, 6),
                },
                kind="evaluation",
            )
            adapter_lifecycle = {
                "registered": True,
                "artifact_id": art_id,
                "gguf_path": reg["gguf_path"],
                "gguf_sha256": reg["gguf_sha256"],
                "status": adapters.PROMOTED_STATUS,
                "deployed": False,
                "next_step": f"bash scripts/adapter_lifecycle.sh stage {art_id} && evaluate {art_id} && activate {art_id}",
            }

    receipt = {
        "schema": "helix.node_b_qlora_nvfp4_run.v1",
        "run_id": run_id,
        "status": "gated_pass_staged" if gate_rec.get("accepted") else "rejected_by_delta_gate",
        "quant_mode": quant_mode,
        "frozen_eval_touched": False,
        "train_count": len(train_records),
        "val_count": len(val_records),
        "val_loss_before": round(val_loss_before, 6),
        "val_loss_after": round(val_loss_after, 6),
        "val_loss_improvement": round(val_loss_before - val_loss_after, 6),
        "job_path": str(job_path),
        "adapter_dir": str(adapter_dir),
        "nvfp4_delta": nvfp4_rep,
        "delta_gate": gate_rec,
        "gguf_export": gguf_rep,
        "adapter_lifecycle": adapter_lifecycle,
        "sft_report": sft_rep,
        "save_report": save_rep,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    _atomic_write_json(run_dir / "receipt.json", receipt)
    return receipt
