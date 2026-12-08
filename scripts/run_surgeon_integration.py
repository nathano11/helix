#!/usr/bin/env python3
"""Live Integration Smoke: Round 28 64 KB int2 Sieve Surgeon + Full Cerebellar Surgeon Bank."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.sieve_surgeon_bridge import (
    CerebellarSurgeonBank,
    factor_gnfs_with_surgeon,
    ingest_surgeon_rlvr_episodes,
    select_gnfs_poly_surgeon,
    surgeon_status,
)
from qwen_learning.split_brain_trainer import generate_split_corpus


def main() -> int:
    state_dir = Path("state")
    status = surgeon_status()
    print("=== ROUND 28 SURGEON BRIDGE STATUS ===")
    print(json.dumps(status, indent=2), flush=True)

    out: dict = {"status": status}

    # 1. Live Round 28 64 KB int2 Neural Sieve Surgeon selection + 28t GNFS solve on 72-bit semiprime!
    if status["available"]:
        item = generate_split_corpus("val", bits=72, count=1, seed=28)[0]
        sel = select_gnfs_poly_surgeon(item["n"])
        print(
            f"[surgeon-select] 72b poly selected in {sel['selection_ms']}ms "
            f"skew={sel['params_override'].get('skew')} alpha={sel['murphy_alpha']:.3f} "
            f"surgeon_bytes={sel['surgeon_bytes']}",
            flush=True,
        )
        solved = factor_gnfs_with_surgeon(item["n"], budget_s=45.0)
        print(
            f"[surgeon-gnfs] 72b verified={solved['verified']} factors={solved['factors']} "
            f"sel={solved['selection_ms']}ms gnfs={solved['gnfs_s']}s total={solved['total_s']}s",
            flush=True,
        )
        out["live_72b_surgeon_gnfs"] = {k: v for k, v in solved.items() if k != "gnfs_info"}

        # 1b. Pull 3 live Round 28 ECPP-certified RLVR episodes (all 3 regimes: L1 52b, GNFS 86b, SIQS 112b)
        rlvr = ingest_surgeon_rlvr_episodes(state_dir, count=3, split_name="rlvr_stream", start_index=0)
        print(
            f"[surgeon-rlvr] ingested={rlvr['ingested']}/{rlvr['received']} "
            f"ecpp_certified={rlvr.get('ecpp_certified_count')} rejected={rlvr['rejected']} "
            f"model_bytes={rlvr.get('surgeon_model_bytes')}",
            flush=True,
        )
        out["live_rlvr_ingestion"] = rlvr

    # 2. Train ALL 3 native 64 KB/out int2 Cerebellar Surgeons (Diffusion, KV-Cache, Audio Prosody)!
    rng = np.random.default_rng(2026)
    bank = CerebellarSurgeonBank(state_dir)

    # (a) Diffusion Step / TeaCache / CFG Surgeon
    d_rec, d_y = [], []
    for _ in range(120):
        res = float(rng.choice([384, 512, 768, 1024]))
        model = str(rng.choice(["zimage_turbo", "sd15", "wan21"]))
        motion = float(rng.uniform(0.0, 1.0))
        d_rec.append({"features": {"res": res, "model": model, "motion": motion}})
        steps = 8.0 if model == "zimage_turbo" else (12.0 if model == "sd15" else 6.0)
        teacache = 0.25 - 0.14 * motion
        cfg = 1.5 if model == "zimage_turbo" else (4.5 if model == "wan21" else 6.5)
        d_y.append([steps, teacache, cfg])
    out["diffusion_step_surgeon"] = bank.train_surgeon(
        "diffusion_step_surgeon", d_rec[:96], np.array(d_y[:96], np.float32),
        d_rec[96:], np.array(d_y[96:], np.float32), device="auto",
    )

    # (b) LLM KV-Cache & MTP Speculative Draft Surgeon
    k_rec, k_y = [], []
    for _ in range(120):
        ctx_k = float(rng.choice([4, 32, 128, 512, 1024]))
        task = str(rng.choice(["code_edit", "math_proof", "chat", "json_tool"]))
        free_gb = float(rng.uniform(10.0, 96.0))
        k_rec.append({"features": {"ctx_k": ctx_k, "task": task, "free_gb": free_gb}})
        mtp_n = 3.0 if task in ("code_edit", "json_tool") else 2.0
        kv_bits = 4.0 if (ctx_k >= 256 or free_gb < 28.0) else 8.0
        max_out_k = 4.0 if task == "math_proof" else 2.0
        k_y.append([mtp_n, kv_bits, max_out_k])
    out["kv_cache_surgeon"] = bank.train_surgeon(
        "kv_cache_surgeon", k_rec[:96], np.array(k_y[:96], np.float32),
        k_rec[96:], np.array(k_y[96:], np.float32), device="auto",
    )

    # (c) Audio / MusicGen / Piper Prosody Surgeon
    a_rec, a_y = [], []
    for _ in range(120):
        mode = str(rng.choice(["ambient_music", "rhythm_music", "speech_brief", "speech_detail"]))
        bpm = float(rng.uniform(68.0, 132.0))
        urgency = float(rng.uniform(0.0, 1.0))
        a_rec.append({"features": {"mode": mode, "bpm": bpm, "urgency": urgency}})
        g_scale = 3.2 if "music" in mode else 1.0
        temp = 0.95 if mode == "ambient_music" else 1.05
        rate_sc = 0.85 + 0.30 * (1.0 - urgency)
        a_y.append([g_scale, temp, rate_sc])
    out["audio_prosody_surgeon"] = bank.train_surgeon(
        "audio_prosody_surgeon", a_rec[:96], np.array(a_y[:96], np.float32),
        a_rec[96:], np.array(a_y[96:], np.float32), device="auto",
    )

    out["bank_status"] = bank.status()
    out["sample_predictions"] = {
        "diffusion": bank.predict("diffusion_step_surgeon", d_rec[100]),
        "kv_cache": bank.predict("kv_cache_surgeon", k_rec[100]),
        "audio_prosody": bank.predict("audio_prosody_surgeon", a_rec[100]),
    }

    receipt = state_dir / "omni-brain" / "surgeon_bank_receipt.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("=== CEREBELLAR SURGEON BANK COMPLETE ===")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
