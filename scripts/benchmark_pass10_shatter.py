#!/usr/bin/env python3
"""Live RTX 5090 Blackwell GPU + CPU Verification Benchmark for HELIX Pass-10 Shatter.

Runs all 4 Pass-10 breakthroughs on the live RTX 5090 (Blackwell sm_120) when CUDA PyTorch
and/or CuPy CUDA are present, and writes a verified cryptographic receipt to:
  state/spark-omni/pass10_shatter_receipt.json

Note: Designed to run cleanly under BOTH:
  - ComfyUI CUDA Python (`torch 2.14.1+cu130`, RTX 5090 Tensor Cores) for PyTorch GPU proofs
  - System Python 3.14 (`cupy 14.2.0` RTX 5090 RawKernel + `mpmath`) for SMEM CUDA SIQS & ECPP
Pass `--merge-receipt` to combine CUDA PyTorch + CuPy SMEM receipts into one unified proof JSON!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qwen_learning.pass10_impossible_shatter import (
    BlackwellBatchedSIQSSieve,
    HILBERT_CLASS_POLYS,
    HadamardTernaryBitNet158,
    HadamardTernaryLinear,
    HighClassHilbertECPP,
    ImplicitEquilibriumCorticalLayer,
    _ensure_cupy,
    estimate_deltanet_state_memory_bytes,
    exact_adjoint_wy_deltanet,
    serial_deltanet_reference,
    synthesize_hilbert_class_poly,
)
from qwen_learning.vendor.reimann_mpqs import is_prime


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bench_pillar1_adjoint_wy_deltanet(dev: torch.device) -> dict[str, Any]:
    """Verify exact fp64 gradient identity + live RTX 5090 memory/speed scaling at T=2048, D=128."""
    torch.manual_seed(101)
    # 1. Exact fp64 verification vs serial autograd
    t_v, d_v = 64, 16
    q1 = (torch.randn(t_v, d_v, dtype=torch.float64, device=dev) * 0.3).requires_grad_(True)
    k1 = F.normalize(torch.randn(t_v, d_v, dtype=torch.float64, device=dev), dim=-1).detach().requires_grad_(True)
    v1 = (torch.randn(t_v, d_v, dtype=torch.float64, device=dev) * 0.4).requires_grad_(True)
    a1 = (0.75 + 0.22 * torch.rand(t_v, dtype=torch.float64, device=dev)).detach().requires_grad_(True)
    b1 = (0.15 + 0.55 * torch.rand(t_v, dtype=torch.float64, device=dev)).detach().requires_grad_(True)
    s1 = (torch.randn(d_v, d_v, dtype=torch.float64, device=dev) * 0.2).requires_grad_(True)

    q2, k2, v2, a2, b2, s2 = [t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, a1, b1, s1)]
    o_ref, st_ref = serial_deltanet_reference(q1, k1, v1, a1, b1, s1)
    o_wy, st_wy = exact_adjoint_wy_deltanet(q2, k2, v2, a2, b2, s2, chunk_size=16, checkpoint_every=2)
    wo, ws = torch.randn_like(o_ref), torch.randn_like(st_ref)
    g_ref = torch.autograd.grad((o_ref * wo).sum() + (st_ref * ws).sum(), (q1, k1, v1, a1, b1, s1))
    g_wy = torch.autograd.grad((o_wy * wo).sum() + (st_wy * ws).sum(), (q2, k2, v2, a2, b2, s2))
    max_grad_err = max(float((a - b).abs().max().item()) for a, b in zip(g_ref, g_wy))
    max_fwd_err = max(float((o_ref - o_wy).abs().max().item()), float((st_ref - st_wy).abs().max().item()))

    # 2. Scale timing & VRAM comparison (T=2048, D=128, C=64 on GPU; T=512, D=64 on CPU)
    t_b, d_b = (2048, 128) if dev.type == "cuda" else (512, 64)
    qb = torch.randn(t_b, d_b, device=dev, requires_grad=True)
    kb = F.normalize(torch.randn(t_b, d_b, device=dev), dim=-1).detach().requires_grad_(True)
    vb = torch.randn(t_b, d_b, device=dev, requires_grad=True)
    ab = (0.85 + 0.14 * torch.rand(t_b, device=dev)).detach().requires_grad_(True)
    bb = (0.2 + 0.5 * torch.rand(t_b, device=dev)).detach().requires_grad_(True)
    sb = torch.zeros(d_b, d_b, device=dev, requires_grad=True)

    # Warmup
    ow, sw = exact_adjoint_wy_deltanet(qb, kb, vb, ab, bb, sb, chunk_size=64)
    (ow.sum() + sw.sum()).backward()
    _sync(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    for p in (qb, kb, vb, ab, bb, sb):
        p.grad = None
    ow, sw = exact_adjoint_wy_deltanet(qb, kb, vb, ab, bb, sb, chunk_size=64)
    (ow.sum() + sw.sum()).backward()
    _sync(dev)
    wy_ms = (time.perf_counter() - t0) * 1000.0
    wy_peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0

    # Serial fwd+bwd benchmark
    qs, ks, vs, a_s, bs, ss = [t.detach().clone().requires_grad_(True) for t in (qb, kb, vb, ab, bb, sb)]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    os_, ss_ = serial_deltanet_reference(qs, ks, vs, a_s, bs, ss)
    (os_.sum() + ss_.sum()).backward()
    _sync(dev)
    ser_ms = (time.perf_counter() - t0) * 1000.0
    ser_peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0) if dev.type == "cuda" else 0.0

    mem_proj_4k = estimate_deltanet_state_memory_bytes(4096, 128, chunk_size=64)
    return {
        "device": str(dev),
        "fp64_max_fwd_err": max_fwd_err,
        "fp64_max_grad_err": max_grad_err,
        "bench_shape": [t_b, d_b],
        "wy_adjoint_fwd_bwd_ms": round(wy_ms, 3),
        "serial_autograd_fwd_bwd_ms": round(ser_ms, 3),
        "fwd_bwd_speedup_x": round(ser_ms / max(1e-6, wy_ms), 2),
        "wy_peak_vram_mb": round(wy_peak_mb, 3),
        "serial_peak_vram_mb": round(ser_peak_mb, 3),
        "measured_vram_reduction_x": round(ser_peak_mb / max(1e-6, wy_peak_mb), 2) if wy_peak_mb > 0 else None,
        "projected_4k_state_vram_reduction_x": mem_proj_4k["vram_reduction_x"],
    }


def bench_pillar2_deq_ift(dev: torch.device) -> dict[str, Any]:
    """Verify O(1)-memory IFT gradient accuracy vs 80-layer BPTT + live VRAM savings & training."""
    torch.manual_seed(202)
    deq = ImplicitEquilibriumCorticalLayer(32, 48, max_spectral_radius=0.78, max_iters=80, tol=1e-10).double().to(dev)
    x1 = torch.randn(16, 32, dtype=torch.float64, device=dev, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    z1 = deq(x1)
    tgt = torch.randn_like(z1)
    g1 = torch.autograd.grad(F.mse_loss(z1, tgt), (x1, deq.w_rec_raw, deq.w_in, deq.bias))
    z2 = deq.forward_unrolled_bptt(x2, depth=80)
    g2 = torch.autograd.grad(F.mse_loss(z2, tgt), (x2, deq.w_rec_raw, deq.w_in, deq.bias))
    max_grad_err = max(float((a - b).abs().max().item()) for a, b in zip(g1, g2))

    # Peak activation VRAM comparison at B=512, D=512, effective depth=120!
    b_sz, dim = (512, 512) if dev.type == "cuda" else (64, 128)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        # Exact IEEE FP32 matmul so equilibrium hits 1e-5 cleanly in ~10 Anderson steps
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        deq_big = ImplicitEquilibriumCorticalLayer(dim, dim, max_spectral_radius=0.80, max_iters=60, tol=1e-5).to(dev)
        xb = torch.randn(b_sz, dim, device=dev, requires_grad=True)
        # Warmup once
        _zw = deq_big(xb)
        _zw.sum().backward()
        deq_big.zero_grad()
        xb.grad = None
        del _zw
        _sync(dev)

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            base_ift = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            base_ift = 0
        t0 = time.perf_counter()
        zb = deq_big(xb)
        zb.pow(2).mean().backward()
        _sync(dev)
        ift_ms = (time.perf_counter() - t0) * 1000.0
        ift_delta_mb = (
            max(0, torch.cuda.max_memory_allocated(dev) - base_ift) / (1024.0 * 1024.0)
            if dev.type == "cuda"
            else 0.0
        )
        fwd_iters = int(deq_big.last_stats.get("fwd_iters", 0))
        bwd_iters = int(deq_big.last_stats.get("bwd_iters", 0))
        del zb
        deq_big.zero_grad()

        xb2 = xb.detach().clone().requires_grad_(True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            base_bptt = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        else:
            base_bptt = 0
        t0 = time.perf_counter()
        zb2 = deq_big.forward_unrolled_bptt(xb2, depth=120)
        zb2.pow(2).mean().backward()
        _sync(dev)
        bptt_ms = (time.perf_counter() - t0) * 1000.0
        bptt_delta_mb = (
            max(0, torch.cuda.max_memory_allocated(dev) - base_bptt) / (1024.0 * 1024.0)
            if dev.type == "cuda"
            else 0.0
        )
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return {
        "device": str(dev),
        "ift_vs_80layer_bptt_max_grad_err": max_grad_err,
        "scale_shape": [b_sz, dim],
        "ift_fwd_iters": fwd_iters,
        "ift_bwd_iters": bwd_iters,
        "ift_fwd_bwd_ms": round(ift_ms, 3),
        "bptt_120layer_fwd_bwd_ms": round(bptt_ms, 3),
        "ift_vs_bptt_speedup_x": round(bptt_ms / max(1e-6, ift_ms), 2),
        "ift_activation_delta_vram_mb": round(ift_delta_mb, 3),
        "bptt_120layer_activation_delta_vram_mb": round(bptt_delta_mb, 3),
        "activation_vram_reduction_x": round(bptt_delta_mb / max(1e-6, ift_delta_mb), 2) if ift_delta_mb > 0 else None,
    }


def bench_pillar3a_high_class_ecpp() -> dict[str, Any]:
    """Certify 68b (strict h>=3), 128b, and 160b primes via exact HighClassHilbertECPP."""
    # Verify dynamic synthesis for cubic D=-23
    syn = None
    try:
        syn = synthesize_hilbert_class_poly(-23, dps=80, q_terms=55)
    except ImportError:
        syn = {"skipped": "mpmath_not_in_this_env"}

    # 1. Strict h>=3 68-bit prime
    cand = ((1 << 67) + 1234567) | 1
    cert_h3 = None
    for _ in range(300):
        c = HighClassHilbertECPP.prove_prime(cand, min_class_number=3, max_class_number=4, prime_limit=25_000)
        if c is not None and c["links"] and c["links"][0]["class_number"] >= 3:
            cert_h3 = c
            break
        cand += 2
    ok_h3, msg_h3 = HighClassHilbertECPP.verify_certificate(cert_h3) if cert_h3 else (False, "none")

    # 2. 128-bit prime certification
    p128 = (1 << 127) + 45  # Mersenne-adjacent unsmooth prime search
    while not is_prime(p128):
        p128 += 2
    cert_128 = HighClassHilbertECPP.prove_prime(p128, min_class_number=1, max_class_number=4, prime_limit=80_000)
    ok_128, msg_128 = HighClassHilbertECPP.verify_certificate(cert_128) if cert_128 else (False, "none")

    # 3. 160-bit prime certification
    p160 = (1 << 159) + 131
    while not is_prime(p160):
        p160 += 2
    cert_160 = HighClassHilbertECPP.prove_prime(p160, min_class_number=1, max_class_number=4, prime_limit=120_000)
    ok_160, msg_160 = HighClassHilbertECPP.verify_certificate(cert_160) if cert_160 else (False, "none")

    # 4. Curve25519 cryptographic prime (2^255 - 19 = 255-bit!) exact ECPP proof!
    p255 = (1 << 255) - 19
    cert_255 = HighClassHilbertECPP.prove_prime(p255, min_class_number=1, max_class_number=4, prime_limit=200_000)
    ok_255, msg_255 = HighClassHilbertECPP.verify_certificate(cert_255) if cert_255 else (False, "none")

    return {
        "precomputed_discriminants_total": len(HILBERT_CLASS_POLYS),
        "class_numbers_covered": sorted({len(c) - 1 for c in HILBERT_CLASS_POLYS.values()}),
        "dynamic_h3_synthesis_ok": (syn.get("coeffs") == HILBERT_CLASS_POLYS[-23]) if isinstance(syn, dict) and "coeffs" in syn else None,
        "h3_forced_68b": {
            "verified": ok_h3,
            "message": msg_h3,
            "n": cert_h3["n"] if cert_h3 else None,
            "first_link_D": cert_h3["links"][0]["D"] if cert_h3 else None,
            "first_link_h": cert_h3["links"][0]["class_number"] if cert_h3 else None,
            "elapsed_s": cert_h3["elapsed_s"] if cert_h3 else None,
        },
        "prime_128b": {
            "verified": ok_128,
            "message": msg_128,
            "n": cert_128["n"] if cert_128 else None,
            "links": len(cert_128["links"]) if cert_128 else 0,
            "class_numbers_used": [lk["class_number"] for lk in cert_128["links"]] if cert_128 else [],
            "elapsed_s": cert_128["elapsed_s"] if cert_128 else None,
        },
        "prime_160b": {
            "verified": ok_160,
            "message": msg_160,
            "n": cert_160["n"] if cert_160 else None,
            "links": len(cert_160["links"]) if cert_160 else 0,
            "class_numbers_used": [lk["class_number"] for lk in cert_160["links"]] if cert_160 else [],
            "elapsed_s": cert_160["elapsed_s"] if cert_160 else None,
        },
        "curve25519_prime_255b": {
            "verified": ok_255,
            "message": msg_255,
            "n": cert_255["n"] if cert_255 else str(p255),
            "links": len(cert_255["links"]) if cert_255 else 0,
            "class_numbers_used": [lk["class_number"] for lk in cert_255["links"]] if cert_255 else [],
            "elapsed_s": cert_255["elapsed_s"] if cert_255 else None,
        },
    }


def bench_pillar3b_batched_siqs() -> dict[str, Any]:
    """Benchmark Blackwell shared-memory batched GPU SIQS vs exact CPU reference."""
    batch = BlackwellBatchedSIQSSieve.build_synthetic_siqs_batch(
        num_polys=128, fb_bound=8000, sieve_len=65536, seed=2026
    )
    hits_cpu, t_cpu = BlackwellBatchedSIQSSieve.sieve_batch_cpu(
        batch["primes"], batch["log_p"], batch["r1"], batch["r2"], batch["sieve_len"], batch["threshold"]
    )
    out: dict[str, Any] = {
        "num_polys": 128,
        "fb_primes": int(batch["primes"].size),
        "sieve_len": 65536,
        "cpu_elapsed_s": round(t_cpu, 4),
        "cpu_ms_per_poly": round(1000.0 * t_cpu / 128.0, 4),
        "hits_found": len(hits_cpu),
    }
    # Also benchmark 140-bit-scale SIQS grid: 256 polys x B=20,000 (2,261 primes) x L=131,072!
    batch_big = BlackwellBatchedSIQSSieve.build_synthetic_siqs_batch(
        num_polys=256, fb_bound=20000, sieve_len=131072, seed=2027
    )
    hits_cpu_big, t_cpu_big = BlackwellBatchedSIQSSieve.sieve_batch_cpu(
        batch_big["primes"], batch_big["log_p"], batch_big["r1"], batch_big["r2"],
        batch_big["sieve_len"], batch_big["threshold"],
    )
    if _ensure_cupy() is not None:
        hits_gpu, t_gpu, meta = BlackwellBatchedSIQSSieve.sieve_batch_gpu_cupy(
            batch["primes"], batch["log_p"], batch["r1"], batch["r2"], batch["sieve_len"], batch["threshold"]
        )
        hits_gpu_big, t_gpu_big, meta_big = BlackwellBatchedSIQSSieve.sieve_batch_gpu_cupy(
            batch_big["primes"], batch_big["log_p"], batch_big["r1"], batch_big["r2"],
            batch_big["sieve_len"], batch_big["threshold"],
        )
        out.update(
            {
                "gpu_backend": meta["backend"],
                "gpu_elapsed_s": round(t_gpu, 4),
                "gpu_ms_per_poly": round(1000.0 * t_gpu / 128.0, 4),
                "gpu_vs_cpu_speedup_x": round(t_cpu / max(1e-9, t_gpu), 2),
                "bit_exact_match": (hits_gpu == hits_cpu),
                "grid": list(meta["grid"]),
                "tile_size": meta["tile_size"],
                "frontier_140b_scale": {
                    "num_polys": 256,
                    "fb_primes": int(batch_big["primes"].size),
                    "sieve_len": 131072,
                    "cpu_elapsed_s": round(t_cpu_big, 4),
                    "cpu_ms_per_poly": round(1000.0 * t_cpu_big / 256.0, 4),
                    "gpu_elapsed_s": round(t_gpu_big, 4),
                    "gpu_ms_per_poly": round(1000.0 * t_gpu_big / 256.0, 4),
                    "gpu_vs_cpu_speedup_x": round(t_cpu_big / max(1e-9, t_gpu_big), 2),
                    "bit_exact_match": (hits_gpu_big == hits_cpu_big),
                    "hits_found": len(hits_cpu_big),
                    "grid": list(meta_big["grid"]),
                },
            }
        )
    else:
        out["gpu_backend"] = "unavailable_in_this_env"
    return out


def bench_pillar4_bitnet158(dev: torch.device) -> dict[str, Any]:
    """Benchmark 1.58-bit Hadamard base-3 packing, zero-mul LUT-243 GEMV & live STE training."""
    torch.manual_seed(404)
    w = torch.randn(1024, 2048, device=dev)
    w[:, ::32] *= 15.0  # extreme outlier channels
    pw_had = HadamardTernaryBitNet158.quantize_pack(w, use_hadamard=True, seed=2026)
    pw_raw = HadamardTernaryBitNet158.quantize_pack(w, use_hadamard=False, seed=2026)
    w_had = HadamardTernaryBitNet158.dequantize(pw_had)
    w_raw = HadamardTernaryBitNet158.dequantize(pw_raw)
    cos_had = float(F.cosine_similarity(w.reshape(1, -1), w_had.reshape(1, -1)).item())
    cos_raw = float(F.cosine_similarity(w.reshape(1, -1), w_raw.reshape(1, -1)).item())

    x = torch.randn(2048, device=dev)
    y_lut = HadamardTernaryBitNet158.matvec_zero_mul(pw_had, x)
    y_ref = w_had @ x
    lut_err = float((y_lut - y_ref).abs().max().item())

    # Live STE training proof
    lin = HadamardTernaryLinear(256, 128, seed=77).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-2)
    x_tr = torch.randn(128, 256, device=dev)
    w_tgt = torch.randn(128, 256, device=dev) * 0.3
    y_tr = x_tr @ w_tgt.T
    loss0 = float(F.mse_loss(lin(x_tr), y_tr).item())
    t0 = time.perf_counter()
    for _ in range(80):
        opt.zero_grad()
        loss = F.mse_loss(lin(x_tr), y_tr)
        loss.backward()
        opt.step()
    _sync(dev)
    train_ms = (time.perf_counter() - t0) * 1000.0
    loss1 = float(F.mse_loss(lin(x_tr), y_tr).item())

    return {
        "device": str(dev),
        "matrix_shape": [1024, 2048],
        "bits_per_weight": pw_had.bits_per_weight,
        "compression_vs_bf16_x": pw_had.compression_vs_bf16,
        "compression_vs_fp32_x": pw_had.compression_vs_fp32,
        "zero_fraction": pw_had.zero_fraction,
        "outlier_15x_cos_hadamard": round(cos_had, 5),
        "outlier_15x_cos_naive_ternary": round(cos_raw, 5),
        "zero_mul_lut243_max_err": lut_err,
        "ste_train_loss_before": round(loss0, 5),
        "ste_train_loss_after": round(loss1, 5),
        "ste_train_reduction_pct": round(100.0 * (loss0 - loss1) / max(1e-9, loss0), 2),
        "ste_train_80steps_ms": round(train_ms, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="HELIX Pass-10 Live RTX 5090 / CPU Verification Benchmark")
    ap.add_argument("--out", default="state/spark-omni/pass10_shatter_receipt.json")
    ap.add_argument("--merge", action="store_true", help="Merge into existing receipt (useful across CUDA Torch + CuPy envs)")
    ap.add_argument("--only", choices=("all", "torch", "cupy", "ecpp"), default="all")
    args = ap.parse_args()

    out_path = ROOT / args.out
    receipt: dict[str, Any] = {}
    if args.merge and out_path.is_file():
        receipt = json.loads(out_path.read_text(encoding="utf-8"))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    receipt["schema"] = "helix-pass10-shatter-receipt-v1"
    receipt["updated_at_unix"] = int(time.time())
    if dev.type == "cuda":
        receipt["torch_cuda_hardware"] = {
            "device": torch.cuda.get_device_name(0),
            "compute_capability": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
            "torch_version": torch.__version__,
        }

    if args.only in ("all", "torch"):
        receipt["pillar1_adjoint_wy_deltanet"] = bench_pillar1_adjoint_wy_deltanet(dev)
        receipt["pillar2_deq_ift_o1_memory"] = bench_pillar2_deq_ift(dev)
        receipt["pillar4_hadamard_bitnet158"] = bench_pillar4_bitnet158(dev)
    if args.only in ("all", "ecpp"):
        receipt["pillar3a_high_class_hilbert_ecpp"] = bench_pillar3a_high_class_ecpp()
    if args.only in ("all", "cupy"):
        receipt["pillar3b_blackwell_batched_siqs"] = bench_pillar3b_batched_siqs()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    out_path.write_text(raw, encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(json.dumps({"receipt_path": str(out_path), "sha256": digest, "summary": receipt}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
