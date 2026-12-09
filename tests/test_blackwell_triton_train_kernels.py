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
from qwen_learning.blackwell_kv_kernel import fwht_torch
from qwen_learning.blackwell_triton_train_kernels import (
    TritonChunkedVocabCrossEntropy,
    TritonExactAdjointWYDeltaNet,
    TritonFusedRMSNormFWHTSO8,
    _TRITON_AVAILABLE,
    _fwht_orthonormal_exact,
    detect_triton_train_capabilities,
    estimate_liger_ce_memory,
    is_triton_ce_eligible,
    is_triton_deltanet_eligible,
    is_triton_e8_bwd_eligible,
    is_triton_rmsnorm_fwht_so8_eligible,
    main as triton_train_cli_main,
    run_triton_train_verification,
    serial_deltanet_reference,
    triton_chunked_vocab_ce,
    triton_e8_compressed_matmul,
    triton_e8_transpose_gemv_bwd,
    triton_exact_adjoint_wy_deltanet,
    triton_rmsnorm_fwht_so8,
)
from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor, _fwht_sign_vector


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
        "_triton_rmsnorm_fwht_so8_fwd_kernel",
        "_triton_train_e8_d8_snap",
        "_triton_train_e8_voronoi_snap_inline",
        "_triton_e8_2bit_transpose_gemv_bwd_kernel",
        "_triton_e8_1p6bit_transpose_gemv_bwd_kernel",
        "_triton_e8_1bit_transpose_gemv_bwd_kernel",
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
    assert "is_triton_rmsnorm_fwht_so8_eligible" in triton_train_mod.__all__
    assert "is_triton_e8_bwd_eligible" in triton_train_mod.__all__

    # Sprint 4 eligibility helpers also fail closed on CPU / invalid block sizes
    assert is_triton_rmsnorm_fwht_so8_eligible(torch.zeros((2, 64)), fwht_block_size=64) is False
    assert is_triton_rmsnorm_fwht_so8_eligible(torch.zeros((2, 64)), fwht_block_size=48) is False
    pkg_cpu = ActivationWeightedE8Compressor.compress(torch.randn(16, 32) * 0.1, mode="e8_2bit")
    assert is_triton_e8_bwd_eligible(torch.zeros((2, 16)), pkg_cpu) is False


def test_triton_rmsnorm_fwht_so8_exact_fp64_fp32_autograd_parity_and_module() -> None:
    torch.manual_seed(540)

    # 0. Exact orthonormal FWHT parity vs blackwell_kv_kernel.fwht_torch
    x_fw = torch.randn(3, 64, dtype=torch.float32)
    assert float((_fwht_orthonormal_exact(x_fw) - fwht_torch(x_fw)).abs().max().item()) < 1e-6

    # 1. Exact float64 forward + backward parity (< 1e-12) across single-block, multi-block, and non-mult-8!
    for n_cols, block_h, n_pad, apply_rms, use_had in (
        (64, 64, 64, True, True),
        (192, 64, 192, True, True),
        (29, 8, 32, True, True),
        (32, 32, 32, False, False),
    ):
        b_sz = 4
        x0 = torch.randn(b_sz, n_cols, dtype=torch.float64)
        g0 = torch.randn(n_cols, dtype=torch.float64) * 0.3 + 1.0
        c0 = torch.empty(n_cols, dtype=torch.float64).uniform_(0.5, 2.0)
        signs = _fwht_sign_vector(n_pad, seed=2026, device=torch.device("cpu")) if use_had else None
        a_skew = torch.randn(8, 8, dtype=torch.float64) * 0.2
        s_mat = 0.5 * (a_skew - a_skew.T)
        q0 = torch.linalg.solve(torch.eye(8, dtype=torch.float64) - s_mat, torch.eye(8, dtype=torch.float64) + s_mat)
        go = torch.randn(b_sz, n_pad, dtype=torch.float64)

        # Reference PyTorch autograd
        x1 = x0.clone().requires_grad_(True)
        g1 = g0.clone().requires_grad_(True)
        c1 = c0.clone().requires_grad_(True)
        q1 = q0.clone().requires_grad_(True)

        v = x1 * torch.rsqrt(x1.pow(2).mean(dim=-1, keepdim=True) + 1e-6) if apply_rms else x1
        v = v * g1.unsqueeze(0) * c1.unsqueeze(0)
        if n_pad > n_cols:
            v = F.pad(v, (0, n_pad - n_cols), value=0.0)
        if use_had:
            v = v * signs.to(torch.float64).unsqueeze(0)
            v = _fwht_orthonormal_exact(v.view(b_sz, n_pad // block_h, block_h)).reshape(b_sz, n_pad)
        y_ref = (v.view(b_sz, n_pad // 8, 8) @ q1).reshape(b_sz, n_pad)
        (y_ref * go).sum().backward()

        # Fused autograd op
        x2 = x0.clone().requires_grad_(True)
        g2 = g0.clone().requires_grad_(True)
        c2 = c0.clone().requires_grad_(True)
        q2 = q0.clone().requires_grad_(True)
        y_fus = triton_rmsnorm_fwht_so8(
            x2,
            norm_weight=g2,
            eps=1e-6,
            apply_rmsnorm=apply_rms,
            col_inv_scale=c2,
            signs=signs,
            use_hadamard=use_had,
            fwht_block_size=block_h,
            padded_in_features=n_pad,
            so8_q=q2,
            backend="auto",
        )
        (y_fus * go).sum().backward()

        assert float((y_fus - y_ref).abs().max().item()) < 1e-12
        assert float((x2.grad - x1.grad).abs().max().item()) < 1e-12
        assert float((g2.grad - g1.grad).abs().max().item()) < 1e-12
        assert float((c2.grad - c1.grad).abs().max().item()) < 1e-12
        assert float((q2.grad - q1.grad).abs().max().item()) < 1e-12

    # 2. TritonFusedRMSNormFWHTSO8 nn.Module step-0 identity + BF16 autocast + finite trainable grads
    mod = TritonFusedRMSNormFWHTSO8(hidden_size=48, fwht_block_size=16, use_local_so8=True)
    assert float((mod.local_so8_matrix() - torch.eye(8)).abs().max().item()) < 1e-6
    x_bf = torch.randn(2, 5, 48, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        y_bf = mod(x_bf)
        loss_bf = (y_bf.float() * torch.randn_like(y_bf.float())).sum()
    loss_bf.backward()
    assert x_bf.grad is not None and torch.isfinite(x_bf.grad).all()
    assert mod.weight.grad is not None and float(mod.weight.grad.abs().max().item()) > 0.0
    assert mod.so8_raw is not None and mod.so8_raw.grad is not None and float(mod.so8_raw.grad.abs().max().item()) > 0.0


def test_triton_e8_transpose_gemv_bwd_and_compressed_matmul_exact_autograd_zero_dequant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(541)

    configs = [
        ("e8_2bit", 48, 64, 4, True, True, 0.04, None),
        ("e8_1p6bit", 36, 29, 2, True, False, 0.03, None),
        ("e8_1bit", 40, 64, 4, True, True, 0.0, "e8_1bit"),
    ]

    for mode, m_rows, n_cols, r_tower, use_so8, use_act, cubic_g, dual_m in configs:
        w = torch.randn(m_rows, n_cols, dtype=torch.float32) * 0.15
        acts = torch.randn(32, n_cols, dtype=torch.float32) if use_act else None
        pkg = ActivationWeightedE8Compressor.compress(
            w,
            mode=mode,
            tower_rank=r_tower,
            activations=acts,
            seed=2026,
            use_so8_alignment=use_so8,
            cubic_gamma=cubic_g,
            dual_lattice_mode=dual_m,
        )
        # Capture exact dense reference weight BEFORE forbidding dequantize()!
        w_ref_f64 = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch").to(torch.float64)

        def _forbid_dequant(*_a: object, **_kw: object) -> torch.Tensor:
            raise AssertionError("ActivationWeightedE8Compressor.dequantize must NEVER be called!")

        monkeypatch.setattr(ActivationWeightedE8Compressor, "dequantize", classmethod(_forbid_dequant))

        # 1. Exact triton_e8_transpose_gemv_bwd parity (1D, 2D, 3D) vs grad_y @ W_ref — ZERO dequantize calls!
        for gy_shape in ((m_rows,), (5, m_rows), (2, 3, m_rows)):
            gy = torch.randn(*gy_shape, dtype=torch.float32)
            gx_zero_hbm = triton_e8_transpose_gemv_bwd(gy, pkg, include_tower=True, backend="auto", chunk_rows=16)
            gx_dense = gy.to(torch.float64) @ w_ref_f64
            assert gx_zero_hbm.shape == (*gy_shape[:-1], n_cols)
            assert float((gx_zero_hbm.to(torch.float64) - gx_dense).abs().max().item()) < 2e-5

        # 2. Exact triton_e8_compressed_matmul forward + backward parity (x, norm_weight, bias) vs dense F.linear!
        x0 = torch.randn(2, 4, n_cols, dtype=torch.float32)
        nw0 = torch.randn(n_cols, dtype=torch.float32) * 0.2 + 1.0
        b0 = torch.randn(m_rows, dtype=torch.float32) * 0.1
        go = torch.randn(2, 4, m_rows, dtype=torch.float32)

        x1 = x0.clone().requires_grad_(True)
        nw1 = nw0.clone().requires_grad_(True)
        b1 = b0.clone().requires_grad_(True)
        x1_rms = x1 * torch.rsqrt(x1.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw1
        y_ref = F.linear(x1_rms, w_ref_f64.to(torch.float32), b1)
        (y_ref * go).sum().backward()

        x2 = x0.clone().requires_grad_(True)
        nw2 = nw0.clone().requires_grad_(True)
        b2 = b0.clone().requires_grad_(True)
        y_comp = triton_e8_compressed_matmul(
            x2,
            pkg,
            bias=b2,
            include_tower=True,
            norm_weight=nw2,
            apply_rmsnorm=True,
            rms_eps=1e-6,
            backend="auto",
        )
        (y_comp * go).sum().backward()

        assert float((y_comp - y_ref).abs().max().item()) < 2e-5
        assert float((x2.grad - x1.grad).abs().max().item()) < 2e-5
        assert float((nw2.grad - nw1.grad).abs().max().item()) < 2e-5
        assert float((b2.grad - b1.grad).abs().max().item()) < 2e-5

        # 3. Trainable so8_adapt_q receives exact finite non-zero gradients with ZERO dequantize!
        a_sk = torch.randn(8, 8, dtype=torch.float32) * 0.15
        s_sk = 0.5 * (a_sk - a_sk.T)
        r8_in = torch.linalg.solve(torch.eye(8) - s_sk, torch.eye(8) + s_sk).detach().requires_grad_(True)
        x3 = x0.clone().requires_grad_(True)
        y3 = triton_e8_compressed_matmul(x3, pkg, so8_adapt_q=r8_in, include_tower=False, backend="auto")
        (y3 * go).sum().backward()
        assert x3.grad is not None and torch.isfinite(x3.grad).all()
        assert r8_in.grad is not None and torch.isfinite(r8_in.grad).all()
        assert float(r8_in.grad.abs().max().item()) > 0.0

        monkeypatch.undo()
