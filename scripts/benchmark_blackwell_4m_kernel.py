#!/usr/bin/env python3
"""Live CPU/Blackwell Verification Benchmark for Blackwell4MHadamardCache (Gap #2).

Verifies with ZERO GPU contention:
  1. Exact FWHT self-inverse & orthogonal inner-product invariance (2,048x transform savings)
  2. Exact Qwen4-35B-A3B 8:1 GQA (16 Q / 2 KV, head_dim=256, rotary_dim=64) byte accounting
     extrapolated to 1M & 4M context (including the 1-bit XNOR-POPCNT index!)
  3. Needle-in-a-Haystack retrieval at YaRN-4x 4,000,000-token positions with 12x RoPE spikes
     compared directly against exact dense FP32 GQA attention!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen_learning.blackwell_kv_kernel import (
    Blackwell4MConfig,
    Blackwell4MHadamardCache,
    fwht_torch,
)


def main() -> int:
    torch.manual_seed(2026)

    # 1. Orthogonality & linearity verification
    x = torch.randn(32, 256, dtype=torch.float32)
    y = torch.randn(32, 256, dtype=torch.float32)
    inv_err = float((fwht_torch(fwht_torch(x)) - x).abs().max().item())
    dot_err = float(((fwht_torch(x) * fwht_torch(y)).sum(-1) - (x * y).sum(-1)).abs().max().item())

    # 2. Exact Qwen4-35B-A3B 8:1 GQA cache with 4,096 tokens placed near YaRN pos 4,000,000!
    cfg = Blackwell4MConfig(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        partial_rotary_factor=0.25,
        n_sinks=4,
        local_window=64,
        top_b_distant=128,
        use_yarn_rope=True,
    )
    cache = Blackwell4MHadamardCache(cfg, device="cpu")
    n_tok = 4096
    base_pos = 3_995_904  # Ends right at 4,000,000!

    k_raw = torch.randn(cfg.num_kv_heads, n_tok, cfg.head_dim)
    v_raw = torch.randn(cfg.num_kv_heads, n_tok, cfg.head_dim)
    # Inject realistic 12x RoPE channel outlier spikes across all tokens!
    k_raw[:, :, :8] *= 12.0
    v_raw[:, :, :8] *= 6.0

    # Plant a distinct needle at distant index 777 (far outside sinks [0..3] & local [4032..4095])
    needle_idx = 777
    needle_pos = base_pos + needle_idx
    query_pos = base_pos + n_tok  # pos = 4,000,000!

    # Construct query matching needle's YaRN-rotated key + strong semantic content in pass-through dims
    q_raw = torch.randn(cfg.num_q_heads, 1, cfg.head_dim) * 0.25
    for qh in range(cfg.num_q_heads):
        kvh = qh // cache.gqa_group
        # Match pass-through dimensions (64..255) strongly to needle_idx
        q_raw[qh, 0, 64:] = k_raw[kvh, needle_idx, 64:] * 1.8
    # Give needle a distinctive high-signal value
    v_raw[:, needle_idx, :] = torch.randn(cfg.num_kv_heads, cfg.head_dim) * 4.0

    cache.append(k_raw, v_raw, start_pos=base_pos)
    mem = cache.memory_report(full_attn_layers=10)

    # Exact FP32 reference GQA attention (with exact same YaRN-4x RoPE)
    positions = torch.arange(base_pos, base_pos + n_tok, dtype=torch.long)
    k_ref = cache._apply_yarn_rope(k_raw, positions)
    q_ref = cache._apply_yarn_rope(q_raw, torch.tensor([query_pos], dtype=torch.long)).squeeze(1)
    kv_ids = torch.arange(cfg.num_q_heads) // cache.gqa_group
    logits_ref = torch.einsum("hd,hnd->hn", q_ref, k_ref[kv_ids]) / math.sqrt(cfg.head_dim)
    attn_ref = F.softmax(logits_ref, dim=-1)
    out_ref = torch.einsum("hn,hnd->hd", attn_ref, v_raw[kv_ids])
    ref_top1 = int(attn_ref[0].argmax().item())

    # Run our fused 2-FWHT Hadamard K4/V2 + XNOR-POPCNT sparse decode!
    out_sparse, tel_sparse = cache.attend(q_raw, position=query_pos, exact_full_scan=False)
    out_full, tel_full = cache.attend(q_raw, position=query_pos, exact_full_scan=True)

    cos_sparse = float(F.cosine_similarity(out_sparse.squeeze(1), out_ref, dim=-1).mean().item())
    cos_full = float(F.cosine_similarity(out_full.squeeze(1), out_ref, dim=-1).mean().item())

    # Verify needle recall across all 16 Q heads!
    q_rot = fwht_torch(q_ref)
    from qwen_learning.blackwell_kv_kernel import pack_sign_bits_u8
    matches = cache._xnor_match_scores(pack_sign_bits_u8(q_rot))
    _, top_b = torch.topk(matches, k=cfg.top_b_distant, dim=-1)
    needle_hits = int((top_b == needle_idx).any(dim=-1).sum().item())

    report = {
        "fwht_self_inverse_max_err": round(inv_err, 8),
        "fwht_inner_product_max_err": round(dot_err, 8),
        "yarn_query_position": query_pos,
        "needle_index": needle_idx,
        "needle_position": needle_pos,
        "ref_fp32_top1_token": ref_top1,
        "xnor_needle_recall_heads": f"{needle_hits}/{cfg.num_q_heads}",
        "xnor_needle_recall_pct": round(100.0 * needle_hits / cfg.num_q_heads, 2),
        "output_cosine_sparse_vs_fp32": round(cos_sparse, 5),
        "output_cosine_full_k4v2_vs_fp32": round(cos_full, 5),
        "telemetry_sparse": tel_sparse,
        "telemetry_full": tel_full,
        "memory_accounting": mem,
    }
    out_p = Path("state/spark-omni/blackwell_4m_kernel_receipt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
