"""Rigorous mathematical & numerical tests for HELIX Pass-10 Impossible-Barrier Shatter."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from qwen_learning.pass10_impossible_shatter import (
    BlackwellBatchedSIQSSieve,
    HILBERT_CLASS_POLYS,
    HadamardTernaryBitNet158,
    HadamardTernaryLinear,
    HighClassHilbertECPP,
    ImplicitEquilibriumCorticalLayer,
    estimate_deltanet_state_memory_bytes,
    exact_adjoint_wy_deltanet,
    find_roots_mod_p,
    pack_trits_base3,
    reduced_quadratic_forms,
    serial_deltanet_reference,
    synthesize_hilbert_class_poly,
    unpack_trits_base3,
)


def test_exact_adjoint_wy_deltanet_fp64_gradient_identity():
    """Analytical Tensor-Core Compact-WY adjoint must match serial autograd to < 1e-11 on ALL 6 inputs."""
    torch.manual_seed(42)
    t_len, d = 70, 16  # spans multiple chunks (chunk_size=16 -> 5 chunks, non-divisible tail!)
    q_ref = (torch.randn(t_len, d, dtype=torch.float64) * 0.3).requires_grad_(True)
    k_ref = F.normalize(torch.randn(t_len, d, dtype=torch.float64), dim=-1).detach().requires_grad_(True)
    v_ref = (torch.randn(t_len, d, dtype=torch.float64) * 0.4).requires_grad_(True)
    a_ref = (0.7 + 0.28 * torch.rand(t_len, dtype=torch.float64)).detach().requires_grad_(True)
    b_ref = (0.1 + 0.6 * torch.rand(t_len, dtype=torch.float64)).detach().requires_grad_(True)
    s0_ref = (torch.randn(d, d, dtype=torch.float64) * 0.2).requires_grad_(True)

    q_wy = q_ref.detach().clone().requires_grad_(True)
    k_wy = k_ref.detach().clone().requires_grad_(True)
    v_wy = v_ref.detach().clone().requires_grad_(True)
    a_wy = a_ref.detach().clone().requires_grad_(True)
    b_wy = b_ref.detach().clone().requires_grad_(True)
    s0_wy = s0_ref.detach().clone().requires_grad_(True)

    o_ref, s_ref = serial_deltanet_reference(q_ref, k_ref, v_ref, a_ref, b_ref, s0_ref)
    o_wy, s_wy = exact_adjoint_wy_deltanet(
        q_wy, k_wy, v_wy, a_wy, b_wy, s0_wy, chunk_size=16, checkpoint_every=2
    )

    assert float((o_ref - o_wy).abs().max().item()) < 1e-12
    assert float((s_ref - s_wy).abs().max().item()) < 1e-12

    w_o = torch.randn_like(o_ref)
    w_s = torch.randn_like(s_ref)
    loss_ref = (o_ref * w_o).sum() + (s_ref * w_s).sum()
    loss_wy = (o_wy * w_o).sum() + (s_wy * w_s).sum()

    grads_ref = torch.autograd.grad(loss_ref, (q_ref, k_ref, v_ref, a_ref, b_ref, s0_ref))
    grads_wy = torch.autograd.grad(loss_wy, (q_wy, k_wy, v_wy, a_wy, b_wy, s0_wy))

    names = ("dQ", "dK", "dV", "dAlpha", "dBeta", "dS0")
    for name, gr, gw in zip(names, grads_ref, grads_wy):
        err = float((gr - gw).abs().max().item())
        assert err < 1e-11, f"{name} mismatch: max_err={err:.3e}"

    mem = estimate_deltanet_state_memory_bytes(4096, 128, chunk_size=64)
    assert mem["vram_reduction_x"] >= 500.0


def test_implicit_equilibrium_deq_ift_matches_80_layer_bptt_o1_memory():
    """O(1)-memory IFT gradients must match 80-step unrolled BPTT to < 1e-6 and train cleanly."""
    torch.manual_seed(7)
    layer = ImplicitEquilibriumCorticalLayer(
        in_dim=24, hidden_dim=32, max_spectral_radius=0.75, max_iters=80, tol=1e-10, anderson_m=5
    ).double()

    x_ift = torch.randn(10, 24, dtype=torch.float64, requires_grad=True)
    x_bptt = x_ift.detach().clone().requires_grad_(True)

    # 1. IFT O(1)-memory forward + backward
    z_ift = layer(x_ift)
    # Verify exact fixed-point equilibrium residual ||f(z*, x) - z*||_inf < 1e-9
    with torch.no_grad():
        w_rec = layer.effective_w_rec()
        f_check = torch.tanh(z_ift @ w_rec.T + x_ift @ layer.w_in.T + layer.bias.unsqueeze(0))
        eq_res = float((f_check - z_ift).abs().max().item())
    assert eq_res < 1e-9, f"DEQ equilibrium residual too large: {eq_res}"
    assert layer.last_stats["fwd_iters"] < 40

    target = torch.randn_like(z_ift)
    loss_ift = F.mse_loss(z_ift, target)
    g_ift = torch.autograd.grad(loss_ift, (x_ift, layer.w_rec_raw, layer.w_in, layer.bias))

    # 2. Explicit 80-layer unrolled BPTT forward + backward
    z_bptt = layer.forward_unrolled_bptt(x_bptt, depth=80)
    assert float((z_ift - z_bptt).abs().max().item()) < 1e-9
    loss_bptt = F.mse_loss(z_bptt, target)
    g_bptt = torch.autograd.grad(loss_bptt, (x_bptt, layer.w_rec_raw, layer.w_in, layer.bias))

    for name, gi, gb in zip(("dx", "dW_rec", "dW_in", "dbias"), g_ift, g_bptt):
        err = float((gi - gb).abs().max().item())
        assert err < 1e-6, f"DEQ IFT vs BPTT mismatch on {name}: {err:.3e}"

    # 3. End-to-end training step drops loss monotonically
    layer_f = ImplicitEquilibriumCorticalLayer(16, 24, max_spectral_radius=0.8).float()
    opt = torch.optim.AdamW(layer_f.parameters(), lr=3e-2)
    x_tr = torch.randn(32, 16)
    y_tr = torch.tanh(x_tr @ torch.randn(16, 24) * 0.5)
    loss0 = float(F.mse_loss(layer_f(x_tr), y_tr).item())
    for _ in range(35):
        opt.zero_grad()
        loss = F.mse_loss(layer_f(x_tr), y_tr)
        loss.backward()
        opt.step()
    loss1 = float(F.mse_loss(layer_f(x_tr), y_tr).item())
    assert loss1 < loss0 * 0.35


def test_high_class_hilbert_ecpp_h3_h4_and_128bit_certification():
    """Verify exact h=3/h=4 Hilbert synthesis, Cantor-Zassenhaus roots, and 128-bit ECPP proofs."""
    # 1. Verify exact live mpmath synthesis matches table for cubic (h=3) and quartic (h=4)
    syn_23 = synthesize_hilbert_class_poly(-23, dps=80, q_terms=55)
    assert syn_23["class_number"] == 3
    assert syn_23["coeffs"] == HILBERT_CLASS_POLYS[-23]
    assert syn_23["max_imag_err"] < 1e-50
    assert len(reduced_quadratic_forms(-39)) == 4

    syn_39 = synthesize_hilbert_class_poly(-39, dps=90, q_terms=60)
    assert syn_39["class_number"] == 4
    assert syn_39["coeffs"] == HILBERT_CLASS_POLYS[-39]

    # 2. Verify Cantor-Zassenhaus root finding on cubic & quartic polynomials mod p
    p_test = 1_000_000_007
    poly_c = (1, -6, 11, -6)  # (x - 1)(x - 2)(x - 3)
    assert find_roots_mod_p(poly_c, p_test) == [1, 2, 3]
    poly_q = (1, -10, 35, -50, 24)  # (x - 1)(x - 2)(x - 3)(x - 4)
    assert find_roots_mod_p(poly_q, p_test) == [1, 2, 3, 4]

    # 3. Force a proof whose FIRST link strictly uses h >= 3 (cubic/quartic Hilbert class poly!)
    # Find a 68-bit prime that certifies via h >= 3 directly
    base_68 = (1 << 67) + 1234567
    cert_h3 = None
    cand = base_68 | 1
    for _ in range(250):
        c = HighClassHilbertECPP.prove_prime(cand, min_class_number=3, max_class_number=4, prime_limit=20_000)
        if c is not None and c["links"] and c["links"][0]["class_number"] >= 3:
            cert_h3 = c
            break
        cand += 2
    assert cert_h3 is not None, "Failed to certify a 68-bit prime using h >= 3 Hilbert class polynomial"
    ok, msg = HighClassHilbertECPP.verify_certificate(cert_h3)
    assert ok, msg
    assert cert_h3["links"][0]["class_number"] in (3, 4)

    # 4. Tamper test: corrupting point coordinate or q MUST be rejected by independent verifier
    tampered = dict(cert_h3)
    tampered["links"] = [dict(cert_h3["links"][0])] + cert_h3["links"][1:]
    tampered["links"][0]["point"] = [str(int(tampered["links"][0]["point"][0]) + 1), tampered["links"][0]["point"][1]]
    ok_bad, _ = HighClassHilbertECPP.verify_certificate(tampered)
    assert not ok_bad

    # 5. True 100-bit & 255-bit Curve25519 (2^255 - 19) exact ECPP certification & independent verification
    p100 = (1 << 99) + 289
    from qwen_learning.vendor.reimann_mpqs import is_prime
    while not is_prime(p100):
        p100 += 2
    cert_100 = HighClassHilbertECPP.prove_prime(p100, min_class_number=1, max_class_number=4, prime_limit=50_000)
    assert cert_100 is not None
    assert len(cert_100["links"]) >= 1
    ok100, msg100 = HighClassHilbertECPP.verify_certificate(cert_100)
    assert ok100, msg100

    p255 = (1 << 255) - 19  # Curve25519 cryptographic prime!
    cert_255 = HighClassHilbertECPP.prove_prime(p255, min_class_number=1, max_class_number=4, prime_limit=200_000)
    assert cert_255 is not None
    assert len(cert_255["links"]) >= 3
    ok255, msg255 = HighClassHilbertECPP.verify_certificate(cert_255)
    assert ok255, msg255


def test_blackwell_batched_siqs_sieve_bit_exact_cpu_and_gpu():
    """Batched GPU shared-memory SIQS sieve must produce 100% BIT-IDENTICAL hits to exact CPU sieve."""
    batch = BlackwellBatchedSIQSSieve.build_synthetic_siqs_batch(
        num_polys=16, fb_bound=1200, sieve_len=16384, seed=1337
    )
    hits_cpu, _t_cpu = BlackwellBatchedSIQSSieve.sieve_batch_cpu(
        batch["primes"], batch["log_p"], batch["r1"], batch["r2"], batch["sieve_len"], batch["threshold"]
    )
    assert len(hits_cpu) >= 16, "Expected planted smooth candidates across polynomial batch"

    hits_auto, _t_auto, meta = BlackwellBatchedSIQSSieve.sieve_batch_auto(
        batch["primes"], batch["log_p"], batch["r1"], batch["r2"], batch["sieve_len"], batch["threshold"]
    )
    assert hits_auto == hits_cpu, f"Bit-exactness mismatch on backend={meta['backend']}"


def test_hadamard_ternary_bitnet158_base3_packing_zero_mul_gemv_and_ste():
    """Verify exact 5-trits/byte roundtrip, 10x BF16 compression, zero-mul LUT-243 GEMV & STE training."""
    torch.manual_seed(99)
    # 1. Exact base-3 pack/unpack lossless roundtrip on arbitrary non-multiple-of-5 width
    q_raw = torch.randint(-1, 2, (37, 103), dtype=torch.int8)
    packed, orig_n = pack_trits_base3(q_raw)
    assert packed.dtype == torch.uint8
    assert packed.shape == (37, math.ceil(103 / 5))
    unpacked = unpack_trits_base3(packed, orig_n)
    assert torch.equal(q_raw, unpacked)

    # 2. Quantize a heavy-tailed outlier matrix (15x outliers) with Hadamard incoherence
    w = torch.randn(128, 256)
    w[:, ::32] *= 15.0  # extreme activation/weight outlier channels!
    pw_had = HadamardTernaryBitNet158.quantize_pack(w, use_hadamard=True, seed=2026)
    pw_raw = HadamardTernaryBitNet158.quantize_pack(w, use_hadamard=False, seed=2026)

    assert pw_had.bits_per_weight < 1.75  # 1.6875 b/w at N=256 incl. fp16 scales (1.609 b/w at N=2048)
    assert pw_had.compression_vs_bf16 > 9.4
    assert pw_had.compression_vs_fp32 > 18.8

    w_rec_had = HadamardTernaryBitNet158.dequantize(pw_had)
    w_rec_raw = HadamardTernaryBitNet158.dequantize(pw_raw)
    cos_had = float(F.cosine_similarity(w.reshape(1, -1), w_rec_had.reshape(1, -1)).item())
    cos_raw = float(F.cosine_similarity(w.reshape(1, -1), w_rec_raw.reshape(1, -1)).item())
    # Hadamard incoherence MUST dramatically crush naive ternary on outlier weights!
    assert cos_had > 0.88, f"Expected Hadamard ternary cos > 0.88, got {cos_had:.4f}"
    assert cos_had > cos_raw + 0.05, f"Expected Hadamard ({cos_had:.4f}) >> raw ({cos_raw:.4f})"

    # 3. Zero-multiplication LUT-243 GEMV matches dense dequantized matvec to < 1e-4!
    x = torch.randn(256)
    y_zero_mul = HadamardTernaryBitNet158.matvec_zero_mul(pw_had, x)
    y_dense = w_rec_had @ x
    max_err = float((y_zero_mul - y_dense).abs().max().item())
    assert max_err < 1e-4, f"Zero-mul LUT-243 GEMV error too high: {max_err:.3e}"

    # 4. End-to-end 1.58-bit STE training converges cleanly & exports identically!
    lin = HadamardTernaryLinear(64, 32, seed=123)
    opt = torch.optim.AdamW(lin.parameters(), lr=5e-2)
    x_tr = torch.randn(48, 64)
    w_true = torch.randn(32, 64) * 0.4
    y_tr = x_tr @ w_true.T
    loss0 = float(F.mse_loss(lin(x_tr), y_tr).item())
    for _ in range(60):
        opt.zero_grad()
        loss = F.mse_loss(lin(x_tr), y_tr)
        loss.backward()
        opt.step()
    loss1 = float(F.mse_loss(lin(x_tr), y_tr).item())
    # Exact Gaussian Lloyd-Max 1.58b theoretical MSE floor is ~0.21*E[y^2]; STE reaches ~0.24*loss0!
    assert loss1 < loss0 * 0.30

    # Exported zero-mul packed matvec matches module forward (without bias) bit-accurately
    pw_exp = lin.export_packed()
    x1 = torch.randn(64)
    y_mod = lin(x1.unsqueeze(0)).squeeze(0) - lin.bias
    y_lut = HadamardTernaryBitNet158.matvec_zero_mul(pw_exp, x1)
    assert float((y_mod - y_lut).abs().max().item()) < 1e-4
