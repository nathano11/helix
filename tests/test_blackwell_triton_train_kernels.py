"""Tests for Wave-5 Sprint 1 Fused Blackwell Triton Training Kernels (`blackwell_triton_train_kernels`).

All tests run strictly on CPU (hands off the Windows RTX 5090!) while verifying:
  - `< 1e-12` (fp64) and `< 1e-5` (fp32) exact forward & reverse-mode adjoint gradient parity of
    `triton_exact_adjoint_wy_deltanet` vs `serial_deltanet_reference` across 2D/4D shapes, partial
    chunks (`T` not divisible by `C=64`), `s0=None`, and BF16 autocast;
  - Exactness of the register-only unit lower-triangular inverse algorithm used inside the Triton
    prep kernel and real CPU long-context speedup over serial recurrence;
  - `< 1e-12` (fp64) and `< 1e-5` (fp32) exact forward & gradient parity of Liger-style
    `triton_chunked_vocab_ce` across multi-tile online logsumexp, weighted loss (`0.35 * loss`),
    `label_smoothing`, `z_loss`, `shift_labels`, frozen `lm_head`, `torch.no_grad()`, and edge cases;
  - Static AST audit of all 4 `@triton.jit` kernels & GPU-free `--verify-cpu` CLI JSON contract.
"""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning import blackwell_triton_train_kernels as triton_train_mod
from qwen_learning.blackwell_triton_train_kernels import (
    TritonChunkedVocabCrossEntropy,
    TritonExactAdjointWYDeltaNet,
    _TRITON_AVAILABLE,
    detect_triton_train_capabilities,
    estimate_liger_ce_memory,
    is_triton_ce_eligible,
    is_triton_deltanet_eligible,
    main as triton_train_cli_main,
    run_triton_train_verification,
    serial_deltanet_reference,
    triton_chunked_vocab_ce,
    triton_exact_adjoint_wy_deltanet,
)


def test_triton_exact_adjoint_wy_deltanet_fp64_and_fp32_parity_2d_and_4d_partial_chunks() -> None:
    torch.manual_seed(51)

    # 1. Float64 exact parity on 4D multi-head batch with partial last chunk (T=137, C=64)
    b_sz, n_h, t_len, d = 2, 3, 137, 24
    q0 = torch.randn(b_sz, n_h, t_len, d, dtype=torch.float64)
    k0 = F.normalize(torch.randn(b_sz, n_h, t_len, d, dtype=torch.float64), dim=-1)
    v0 = torch.randn(b_sz, n_h, t_len, d, dtype=torch.float64)
    a0 = torch.empty(b_sz, n_h, t_len, dtype=torch.float64).uniform_(0.72, 0.99)
    b0 = torch.empty(b_sz, n_h, t_len, dtype=torch.float64).uniform_(0.05, 0.55)
    s0 = torch.randn(b_sz, n_h, d, d, dtype=torch.float64) * 0.2
    go = torch.randn_like(q0)
    gs = torch.randn_like(s0)

    q1, k1, v1, a1, b1, s1 = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)]
    o_ref, sf_ref = serial_deltanet_reference(q1, k1, v1, a1, b1, s1)
    ((o_ref * go).sum() + (sf_ref * gs).sum()).backward()

    q2, k2, v2, a2, b2, s2 = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, a0, b0, s0)]
    o_wy, sf_wy = triton_exact_adjoint_wy_deltanet(q2, k2, v2, a2, b2, s2, chunk_size=64, backend="auto")
    ((o_wy * go).sum() + (sf_wy * gs).sum()).backward()

    assert float((o_wy - o_ref).abs().max().item()) < 1e-12
    assert float((sf_wy - sf_ref).abs().max().item()) < 1e-12
    for t_w, t_r in ((q2, q1), (k2, k1), (v2, v1), (a2, a1), (b2, b1), (s2, s1)):
        assert float((t_w.grad - t_r.grad).abs().max().item()) < 1e-12

    # 2. Float32 exact parity (< 1e-5) on 2D single-head with s0=None, C=64, T=145, and grad only on o
    t2 = 145
    d2 = 32
    q3_0 = torch.randn(t2, d2, dtype=torch.float32)
    k3_0 = F.normalize(torch.randn(t2, d2, dtype=torch.float32), dim=-1)
    v3_0 = torch.randn(t2, d2, dtype=torch.float32)
    a3_0 = torch.empty(t2, dtype=torch.float32).uniform_(0.80, 0.99)
    b3_0 = torch.empty(t2, dtype=torch.float32).uniform_(0.05, 0.45)
    go3 = torch.randn_like(q3_0)

    qs, ks, vs, as_, bs = [t.detach().clone().requires_grad_(True) for t in (q3_0, k3_0, v3_0, a3_0, b3_0)]
    o_r3, sf_r3 = serial_deltanet_reference(qs, ks, vs, as_, bs, None)
    (o_r3 * go3).sum().backward()

    qw, kw, vw, aw, bw = [t.detach().clone().requires_grad_(True) for t in (q3_0, k3_0, v3_0, a3_0, b3_0)]
    mod = TritonExactAdjointWYDeltaNet(chunk_size=64)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        o_w3, sf_w3 = mod(qw, kw, vw, aw, bw, None)
    (o_w3 * go3).sum().backward()

    assert o_w3.shape == (t2, d2) and sf_w3.shape == (d2, d2)
    assert float((o_w3 - o_r3).abs().max().item()) < 1e-5
    assert float((sf_w3 - sf_r3).abs().max().item()) < 1e-5
    for tw, tr in ((qw, qs), (kw, ks), (vw, vs), (aw, as_), (bw, bs)):
        abs_e = float((tw.grad - tr.grad).abs().max().item())
        rel_e = abs_e / max(1e-12, float(tr.grad.abs().max().item()))
        assert rel_e < 1e-5 and abs_e < 5e-5

    # 3. Fail-closed when backend='triton' is forced on CPU
    if not (_TRITON_AVAILABLE and torch.cuda.is_available()):
        with pytest.raises(RuntimeError, match="backend='triton'"):
            triton_exact_adjoint_wy_deltanet(q3_0, k3_0, v3_0, a3_0, b3_0, chunk_size=64, backend="triton")


def test_triton_deltanet_register_lower_inverse_exactness_and_cpu_speedup() -> None:
    torch.manual_seed(52)
    # Verify exact register-only unit lower-triangular inverse algorithm used in `_triton_wy_prep_fwd_kernel`
    c = 64
    k = F.normalize(torch.randn(c, 128, dtype=torch.float64), dim=-1)
    beta = torch.empty(c, dtype=torch.float64).uniform_(0.05, 0.5)
    g = torch.cumsum(torch.log(torch.empty(c, dtype=torch.float64).uniform_(0.85, 0.99)), dim=0)
    offs = torch.arange(c)
    gamma = torch.where(offs[:, None] >= offs[None, :], torch.exp(g[:, None] - g[None, :]), 0.0)
    m = torch.where(offs[:, None] > offs[None, :], beta[:, None] * gamma * (k @ k.T), 0.0)

    # Exact register-only Triton loop formulation
    t_reg = torch.where(offs[:, None] == offs[None, :], 1.0, 0.0).to(torch.float64)
    for i in range(1, c):
        rm = offs[:, None] == i
        m_row = torch.where(rm, m, 0.0).sum(dim=0)
        t_row = torch.where(offs == i, 1.0, 0.0).to(torch.float64) - (m_row[:, None] * t_reg).sum(dim=0)
        t_reg = torch.where(rm, t_row[None, :], t_reg)

    eye = torch.eye(c, dtype=torch.float64)
    t_ref = torch.linalg.solve_triangular(eye + m, eye, upper=False, unitriangular=True)
    assert float((t_reg - t_ref).abs().max().item()) < 1e-12
    assert float(((eye + m) @ t_reg - eye).abs().max().item()) < 1e-12

    # Verify chunkwise Compact-WY adjoint beats serial recurrence on long CPU sequences
    rep = run_triton_train_verification(
        device="cpu", seq_len=512, head_dim=64, num_heads=2, vocab_size=1024, chunk_size=64, ce_chunk_size=64, backend="pytorch"
    )
    assert rep["deltanet"]["parity_ok"] is True
    assert rep["deltanet"]["max_fwd_bwd_err"] < 1e-5
    assert rep["deltanet"]["speedup_x"] > 1.5
    assert rep["chunked_vocab_ce"]["parity_ok"] is True
    assert rep["chunked_vocab_ce"]["max_fwd_bwd_err"] < 1e-5


def test_triton_chunked_vocab_ce_liger_exact_gradients_weighted_loss_and_edge_cases() -> None:
    torch.manual_seed(53)
    b_sz, t_len, d_in, vocab = 3, 17, 24, 151
    h0 = torch.randn(b_sz, t_len, d_in, dtype=torch.float64)
    w0 = torch.randn(vocab, d_in, dtype=torch.float64) * 0.2
    b0 = torch.randn(vocab, dtype=torch.float64) * 0.1
    targets = torch.randint(0, vocab, (b_sz, t_len), dtype=torch.long)
    targets[0, :4] = -100
    targets[2, -3:] = -100

    # Test non-divisible chunk_size=7, non-divisible vocab_tile_size=29, AND weighted loss (0.35 * loss)!
    for ls, zw, red, shift, weight_mult in (
        (0.0, 0.0, "mean", False, 1.0),
        (0.1, 0.0, "mean", False, 0.35),
        (0.0, 1e-3, "mean", True, 0.35),
        (0.08, 5e-4, "sum", True, 2.5),
    ):
        h1 = h0.detach().clone().requires_grad_(True)
        w1 = w0.detach().clone().requires_grad_(True)
        b1 = b0.detach().clone().requires_grad_(True)

        if shift:
            hs = h1[:, :-1, :].reshape(-1, d_in)
            ys = targets[:, 1:].reshape(-1)
        else:
            hs = h1.reshape(-1, d_in)
            ys = targets.reshape(-1)
        valid = ys != -100
        lg = F.linear(hs[valid], w1, b1)
        loss_ref = F.cross_entropy(lg, ys[valid], label_smoothing=ls, reduction=red)
        if zw > 0.0:
            lse = torch.logsumexp(lg, dim=-1)
            zt = zw * (lse * lse)
            loss_ref = loss_ref + (zt.mean() if red == "mean" else zt.sum())
        (weight_mult * loss_ref).backward()

        h2 = h0.detach().clone().requires_grad_(True)
        w2 = w0.detach().clone().requires_grad_(True)
        b2 = b0.detach().clone().requires_grad_(True)
        loss_tr = triton_chunked_vocab_ce(
            h2,
            w2,
            targets,
            lm_head_bias=b2,
            chunk_size=7,
            vocab_tile_size=29,
            label_smoothing=ls,
            z_loss_weight=zw,
            reduction=red,
            shift_labels=shift,
            backend="auto",
        )
        (weight_mult * loss_tr).backward()

        assert abs(float(loss_tr.item()) - float(loss_ref.item())) < 1e-12
        assert float((h2.grad - h1.grad).abs().max().item()) < 1e-12
        assert float((w2.grad - w1.grad).abs().max().item()) < 1e-12
        assert float((b2.grad - b1.grad).abs().max().item()) < 1e-12

    # Frozen lm_head short-circuits grad_W / grad_b while keeping exact grad_hidden!
    lm = nn.Linear(d_in, vocab, bias=True)
    lm.requires_grad_(False)
    hf1 = h0.float().detach().clone().requires_grad_(True)
    hf2 = h0.float().detach().clone().requires_grad_(True)
    ce_mod = TritonChunkedVocabCrossEntropy(chunk_size=5, vocab_tile_size=31, shift_labels=True)
    l_mod = ce_mod(hf2, lm, targets)
    l_mod.backward()
    l_dense = F.cross_entropy(lm(hf1[:, :-1, :]).reshape(-1, vocab), targets[:, 1:].reshape(-1), ignore_index=-100)
    l_dense.backward()
    assert abs(float(l_mod.item()) - float(l_dense.item())) < 1e-5
    assert float((hf2.grad - hf1.grad).abs().max().item()) < 1e-5
    assert lm.weight.grad is None and lm.bias.grad is None

    # torch.no_grad() inference mode computes exact loss without error
    with torch.no_grad():
        l_eval = ce_mod(h0.float(), lm, targets)
        assert abs(float(l_eval.item()) - float(l_dense.item())) < 1e-5

    # All-ignored targets & T==1 with shift_labels=True -> exact 0.0 and finite zero grads
    h_ign = torch.randn(2, 6, d_in, requires_grad=True)
    w_ign = torch.randn(vocab, d_in, requires_grad=True)
    l_ign = triton_chunked_vocab_ce(h_ign, w_ign, torch.full((2, 6), -100, dtype=torch.long), shift_labels=True)
    l_ign.backward()
    assert float(l_ign.item()) == 0.0
    assert float(h_ign.grad.abs().max().item()) == 0.0
    assert float(w_ign.grad.abs().max().item()) == 0.0

    h_t1 = torch.randn(2, 1, d_in, requires_grad=True)
    w_t1 = torch.randn(vocab, d_in, requires_grad=True)
    l_t1 = triton_chunked_vocab_ce(h_t1, w_t1, torch.tensor([[3], [5]], dtype=torch.long), shift_labels=True)
    l_t1.backward()
    assert float(l_t1.item()) == 0.0 and float(h_t1.grad.abs().max().item()) == 0.0

    # Out-of-range target id fails closed
    with pytest.raises(ValueError, match="out of vocab range"):
        triton_chunked_vocab_ce(torch.randn(2, d_in), torch.randn(vocab, d_in), torch.tensor([0, vocab], dtype=torch.long))

    # 248,320-vocab Liger memory budget: 96x peak logit scratch reduction & 0 backward recomputes
    mem = estimate_liger_ce_memory(batch_size=12, seq_len=512, vocab_size=248_320, chunk_size=128)
    assert mem["vram_reduction_x"] >= 96.0
    assert mem["liger_single_scratch_mib"] < 125.0
    assert mem["backward_lm_head_recomputes"] == 0


def test_triton_kernel_ast_safety_and_verify_cpu_cli() -> None:
    # Static AST audit of all 4 @triton.jit kernels in blackwell_triton_train_kernels.py
    src_path = Path(__file__).resolve().parents[1] / "qwen_learning" / "blackwell_triton_train_kernels.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    jit_fns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    jit_fns.append(node.name)
    assert set(jit_fns) == {
        "_triton_wy_prep_fwd_kernel",
        "_triton_wy_state_o_fwd_kernel",
        "_triton_wy_state_bwd_kernel",
        "_triton_liger_online_ce_inplace_kernel",
    }

    caps = detect_triton_train_capabilities()
    assert "triton_available" in caps and "is_blackwell_sm12x" in caps

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = triton_train_cli_main([
            "--verify-cpu",
            "--seq-len", "128",
            "--head-dim", "32",
            "--num-heads", "2",
            "--vocab-size", "512",
            "--chunk-size", "32",
            "--ce-chunk-size", "32",
        ])
    assert rc == 0
    rep = json.loads(buf.getvalue())
    assert rep["deltanet"]["parity_ok"] is True
    assert rep["chunked_vocab_ce"]["parity_ok"] is True
    assert rep["chunked_vocab_ce"]["analytical_248k_budget"]["vram_reduction_x"] >= 96.0


def test_triton_eligibility_helpers() -> None:
    # CPU tensors are never eligible for Blackwell Triton kernel launches
    for dt in (torch.float32, torch.bfloat16, torch.float64):
        assert is_triton_ce_eligible(torch.zeros((2, 8, 32), dtype=dt)) is False
        assert is_triton_deltanet_eligible(torch.zeros((2, 2, 64, 32), dtype=dt), chunk_size=64) is False

    # Invalid DeltaNet rank, chunk_size, or oversized head_dim fail closed
    assert is_triton_deltanet_eligible(torch.zeros((2, 64, 32)), chunk_size=64) is False
    assert is_triton_deltanet_eligible(torch.zeros((64, 32)), chunk_size=128) is False
    assert is_triton_deltanet_eligible(torch.zeros((64, 256)), chunk_size=64) is False

    assert "is_triton_ce_eligible" in triton_train_mod.__all__
    assert "is_triton_deltanet_eligible" in triton_train_mod.__all__
