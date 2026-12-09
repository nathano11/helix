"""Wave 10C: Falsifiable CPU Verification Suite for Quantum Many-Body MPO / Tensor-Train Projections."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.quantum_mpo_tensor_train import (
    QuantumMPOAttentionProjection,
    QuantumMPOLinear,
    _main,
    compute_mpo_macs_by_direction,
    decompose_matrix_to_mpo,
    make_iid_random_control_weight,
    make_multiscale_transformer_weight,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_1_exact_contraction_parity_both_directions_padded_dims_and_zero_dense_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove `< 1e-5` parity for BOTH sweeps, padded dims, multi-dim inputs, autograd, and ZERO dense `W`."""
    gen = torch.Generator(device="cpu").manual_seed(101)

    # Check square, tall rectangular, wide rectangular, and non-power-of-2 padded dimensions
    cases = [
        (256, 256, (4, 4, 4, 4), (4, 4, 4, 4), True),
        (2048, 1024, (16, 8, 16), (8, 16, 8), False),
        (1024, 2048, (8, 16, 8), (16, 8, 16), False),
        (130, 97, None, None, True),
    ]
    for d_out, d_in, mo, mi, with_bias in cases:
        w = torch.randn((d_out, d_in), generator=gen) / math.sqrt(float(d_in))
        bias = torch.randn((d_out,), generator=gen) * 0.1 if with_bias else None

        mpo_l2r, rep_l2r = decompose_matrix_to_mpo(
            w,
            modes_out=mo,
            modes_in=mi,
            max_bond_dim=4,
            hessian_mode="none",
            bias=bias,
            contraction_direction="left_to_right",
        )
        mpo_r2l, _ = decompose_matrix_to_mpo(
            w,
            modes_out=mo,
            modes_in=mi,
            max_bond_dim=4,
            hessian_mode="none",
            bias=bias,
            contraction_direction="right_to_left",
        )
        # Auto-direction must strictly pick the lower-MAC sweep!
        l2r_macs, r2l_macs, opt_dir = compute_mpo_macs_by_direction(
            mpo_l2r.modes_out, mpo_l2r.modes_in, mpo_l2r.bond_dims
        )
        mpo_auto, _ = decompose_matrix_to_mpo(
            w, modes_out=mo, modes_in=mi, max_bond_dim=4, hessian_mode="none", bias=bias, contraction_direction="auto"
        )
        assert mpo_auto.contraction_direction == opt_dir
        assert mpo_auto.macs_per_token() == min(l2r_macs, r2l_macs)
        assert rep_l2r.contraction_max_abs_diff < 1e-5

        # Materialize dense MPO reference BEFORE forbidding `reconstruct_dense()` during `forward`/`backward`!
        w_rec = mpo_l2r.reconstruct_dense()
        assert tuple(w_rec.shape) == (d_out, d_in)

        def _forbid_dense(self: QuantumMPOLinear) -> torch.Tensor:
            raise AssertionError("QuantumMPOLinear.forward/backward MUST NEVER call reconstruct_dense()!")

        with monkeypatch.context() as mp:
            mp.setattr(QuantumMPOLinear, "reconstruct_dense", _forbid_dense)

            for shape in ((d_in,), (4, d_in), (2, 3, d_in)):
                x = torch.randn(shape, generator=gen)
                y_ref = F.linear(x, w_rec, bias)
                y_l = mpo_l2r(x)
                y_r = mpo_r2l(x)
                y_a = mpo_auto(x)

                assert tuple(y_l.shape) == (*shape[:-1], d_out)
                assert tuple(y_r.shape) == (*shape[:-1], d_out)
                assert float((y_l - y_ref).abs().max().item()) < 1e-5
                assert float((y_r - y_ref).abs().max().item()) < 1e-5
                assert float((y_l - y_r).abs().max().item()) < 1e-5
                assert float((y_a - y_ref).abs().max().item()) < 1e-5

            # Verify full PyTorch autograd through BOTH contraction directions with zero dense materialization
            for layer in (mpo_l2r, mpo_r2l):
                layer.zero_grad(set_to_none=True)
                x_grad = torch.randn((3, d_in), generator=gen, requires_grad=True)
                loss = layer(x_grad).pow(2).mean()
                loss.backward()
                assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()
                assert float(x_grad.grad.norm().item()) > 0.0
                for core in layer.cores:
                    assert core.grad is not None and torch.isfinite(core.grad).all()
                    assert float(core.grad.norm().item()) > 0.0
                if with_bias:
                    assert layer.bias is not None and layer.bias.grad is not None
                    assert torch.isfinite(layer.bias.grad).all() and float(layer.bias.grad.norm().item()) > 0.0


def test_2_tt_svd_left_canonical_orthogonality_exact_lossless_recovery_and_hessian_whitening() -> None:
    """Verify exact left-canonical cores, lossless recovery for all Hessian modes, SNR lift, and guards."""
    # 1. Exact left-canonical orthogonality (`G_k^T G_k = I`) and exact lossless recovery (`max_bond_dim=64`)
    modes_small = (4, 4, 4)  # 64 x 64
    w_small, x_small = make_multiscale_transformer_weight(
        modes_small, modes_small, num_mpo_terms=5, global_low_rank=3, noise_std=0.05,
        anisotropic_activations=True, num_tokens=48, seed=202,
    )
    mpo_full_none, rep_full_none = decompose_matrix_to_mpo(
        w_small, modes_out=modes_small, modes_in=modes_small, max_bond_dim=64, hessian_mode="none",
    )
    # Check left-canonical orthogonality on sites `0 .. K-2`
    for k in range(mpo_full_none.num_sites - 1):
        c = mpo_full_none.cores[k].detach().to(torch.float64)
        rl, mk, nk, rr = c.shape
        mat = c.reshape(rl * mk * nk, rr)
        gram = mat.T @ mat
        ident = torch.eye(rr, dtype=torch.float64)
        assert float((gram - ident).abs().max().item()) < 1e-5

    # Exact lossless recovery across `none`, `kron`, AND `diag` proves `L_k` and `L_k^{-1}` are exact inverses!
    assert float((w_small - mpo_full_none.reconstruct_dense()).abs().max().item()) < 1e-5
    assert rep_full_none.weight_cosine > 0.999999
    for h_mode in ("kron", "diag"):
        mpo_full_h, rep_full_h = decompose_matrix_to_mpo(
            w_small, modes_out=modes_small, modes_in=modes_small, max_bond_dim=64,
            activations=x_small, hessian_mode=h_mode,
        )
        assert rep_full_h.used_activation_weighting is True
        assert rep_full_h.hessian_mode == h_mode
        assert float((w_small - mpo_full_h.reconstruct_dense()).abs().max().item()) < 1e-5
        assert rep_full_h.weight_cosine > 0.999999

    # 2. Truncated Activation-Hessian weighting (`kron`) lifts held-out SNR at 0 extra params & 0 extra FLOPs!
    modes_med = (8, 4, 4, 4)  # 512 x 512
    w_med, x_med = make_multiscale_transformer_weight(
        modes_med, modes_med, num_mpo_terms=6, global_low_rank=4, noise_std=0.004,
        anisotropic_activations=True, num_tokens=96, seed=303,
    )
    x_cal, x_val = x_med[:48], x_med[48:]
    mpo_u, _ = decompose_matrix_to_mpo(
        w_med, modes_out=modes_med, modes_in=modes_med, max_bond_dim=4, hessian_mode="none",
    )
    mpo_d, _ = decompose_matrix_to_mpo(
        w_med, modes_out=modes_med, modes_in=modes_med, max_bond_dim=4, activations=x_cal, hessian_mode="diag",
    )
    mpo_k, _ = decompose_matrix_to_mpo(
        w_med, modes_out=modes_med, modes_in=modes_med, max_bond_dim=4, activations=x_cal, hessian_mode="kron",
    )
    # Strictly identical parameter counts and MACs across unweighted, diag, and kron!
    assert mpo_k.parameter_count() == mpo_u.parameter_count() == mpo_d.parameter_count()
    assert mpo_k.macs_per_token() == mpo_u.macs_per_token() == mpo_d.macs_per_token()

    with torch.no_grad():
        y_ref = F.linear(x_val, w_med)
        err_u = float((y_ref - mpo_u(x_val)).pow(2).sum().item())
        err_d = float((y_ref - mpo_d(x_val)).pow(2).sum().item())
        err_k = float((y_ref - mpo_k(x_val)).pow(2).sum().item())
        snr_u = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(1e-15, err_u))
        snr_d = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(1e-15, err_d))
        snr_k = 10.0 * math.log10(float(y_ref.pow(2).sum().item()) / max(1e-15, err_k))
    # Full rotated Kronecker Cholesky beats BOTH unweighted TT-SVD AND diagonal scaling on held-out `x_val`!
    assert snr_k > snr_u + 0.5, f"Expected kron SNR {snr_k:.3f} > unweighted {snr_u:.3f} + 0.5 dB"
    assert snr_k > snr_d, f"Expected full kron Cholesky SNR {snr_k:.3f} > diag-only {snr_d:.3f} dB"

    # 3. Fail-closed `ValueError` validation guards
    with pytest.raises(ValueError, match="2D weight"):
        decompose_matrix_to_mpo(torch.zeros((8,)))
    w_nan = w_small.clone()
    w_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        decompose_matrix_to_mpo(w_nan)
    with pytest.raises(ValueError, match="max_bond_dim"):
        decompose_matrix_to_mpo(w_small, max_bond_dim=0)
    with pytest.raises(ValueError, match="hessian_mode"):
        decompose_matrix_to_mpo(w_small, hessian_mode="invalid")
    with pytest.raises(ValueError, match="activations last dim"):
        decompose_matrix_to_mpo(w_small, activations=torch.randn((4, 32)), hessian_mode="kron")
    with pytest.raises(ValueError, match="both modes_out and modes_in"):
        decompose_matrix_to_mpo(w_small, modes_out=(4, 4, 4))
    with pytest.raises(ValueError, match="left bond"):
        QuantumMPOLinear([torch.zeros((1, 4, 4, 3)), torch.zeros((2, 4, 4, 1))])
    with pytest.raises(ValueError, match="contraction_direction"):
        QuantumMPOLinear([torch.zeros((1, 4, 4, 2)), torch.zeros((2, 4, 4, 1))], contraction_direction="sideways")
    with pytest.raises(ValueError, match="bias length"):
        QuantumMPOLinear([torch.zeros((1, 4, 4, 2)), torch.zeros((2, 4, 4, 1))], bias=torch.zeros((7,)))
    with pytest.raises(ValueError, match="Expected last dim"):
        mpo_u(torch.randn((2, 123)))


def test_3_quantum_mpo_attention_projection_end_to_end_and_autograd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify drop-in `QuantumMPOAttentionProjection`: >=15x compression, high causal fidelity, zero dense W."""
    modes = (8, 4, 4, 4)  # 512 x 512, n_heads = 8, head_dim = 64
    d_model = 512
    n_heads = 8
    w_q, x_all = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=4, global_low_rank=2, noise_std=0.002,
        anisotropic_activations=True, num_tokens=64, seed=401,
    )
    w_k, _ = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=4, global_low_rank=2, noise_std=0.002,
        anisotropic_activations=False, num_tokens=4, seed=402,
    )
    w_v, _ = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=4, global_low_rank=2, noise_std=0.002,
        anisotropic_activations=False, num_tokens=4, seed=403,
    )
    w_o, _ = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=4, global_low_rank=2, noise_std=0.002,
        anisotropic_activations=False, num_tokens=4, seed=404,
    )
    x_cal = x_all[:32].view(2, 16, d_model)
    x_val = x_all[32:].view(2, 16, d_model)

    attn, reports = QuantumMPOAttentionProjection.from_dense_weights(
        w_q, w_k, w_v, w_o, n_heads=n_heads, max_bond_dim=4,
        modes_out=modes, modes_in=modes, activations=x_cal, hessian_mode="kron",
    )
    for key in ("q", "k", "v", "o"):
        assert reports[key].param_compression_x >= 15.0
        assert reports[key].contraction_max_abs_diff < 1e-5

    # Exact dense causal multi-head self-attention reference on held-out `x_val`
    with torch.no_grad():
        bsz, seq_len, _ = x_val.shape
        hd = d_model // n_heads
        q_r = F.linear(x_val, w_q).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        k_r = F.linear(x_val, w_k).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        v_r = F.linear(x_val, w_v).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
        sc = torch.matmul(q_r, k_r.transpose(-2, -1)) / math.sqrt(float(hd))
        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
        sc = sc.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        ctx_r = torch.matmul(F.softmax(sc, dim=-1), v_r).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        y_dense = F.linear(ctx_r, w_o)

    def _forbid_dense(self: QuantumMPOLinear) -> torch.Tensor:
        raise AssertionError("Attention forward/backward MUST NEVER call reconstruct_dense()!")

    with monkeypatch.context() as mp:
        mp.setattr(QuantumMPOLinear, "reconstruct_dense", _forbid_dense)

        with torch.no_grad():
            y_mpo = attn(x_val, causal=True)
        cos = float(F.cosine_similarity(y_dense.reshape(1, -1), y_mpo.reshape(1, -1)).item())
        assert cos >= 0.95, f"Expected held-out causal MPO attention cosine >= 0.95, got {cos:.4f}"

        # Exact causal leak check: perturbing the last token must produce 0.0 delta on all earlier positions!
        x_pert = x_val.clone()
        x_pert[:, -1, :] += 5.0
        with torch.no_grad():
            y_pert = attn(x_pert, causal=True)
        assert float((y_mpo[:, :-1, :] - y_pert[:, :-1, :]).abs().max().item()) == 0.0

        # End-to-end autograd across all 4 Q/K/V/O MPO projections
        attn.zero_grad(set_to_none=True)
        x_g = x_val.clone().requires_grad_(True)
        attn(x_g, causal=True).pow(2).mean().backward()
        assert x_g.grad is not None and torch.isfinite(x_g.grad).all()
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
            for core in proj.cores:
                assert core.grad is not None and torch.isfinite(core.grad).all()
                assert float(core.grad.norm().item()) > 0.0

    # Attention fail-closed guards
    with pytest.raises(ValueError, match="Expected 3D input"):
        attn(torch.randn((4, d_model)))
    with pytest.raises(ValueError, match="n_heads"):
        QuantumMPOAttentionProjection(attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, n_heads=0)


def test_4_wave10c_cli_verify_cpu_beats_2d_svd_15x_params_5x_flops_and_random_negative_control(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end Wave 10C CLI gate: >=15x params, >=5x fewer FLOPs, beats 2D SVD, Hessian lift, random control."""
    rc = _main(["--verify-cpu"])
    captured = capsys.readouterr()
    assert rc == 0, f"--verify-cpu failed with rc={rc}, stdout={captured.out}"
    payload = json.loads(captured.out)

    assert payload["schema"] == "helix.wave10c_quantum_mpo_tensor_train.v1"
    gates = payload["gates"]
    assert gates["all_passed"] is True
    assert all(bool(v) for v in gates.values())

    sq = payload["square_2048_mpo"]
    assert sq["param_compression_x"] >= 15.0
    assert sq["flops_reduction_x"] >= 5.0
    assert sq["contraction_max_abs_diff"] < 1e-5
    assert sq["hessian_weighted_heldout_cosine"] >= 0.95
    assert sq["hessian_snr_lift_db"] > 0.3
    assert sq["hessian_weighted_heldout_cosine"] > sq["svd_matched_param_baseline"]["output_cosine"] + 0.15
    assert sq["hessian_weighted_heldout_snr_db"] > sq["svd_matched_param_baseline"]["output_snr_db"] + 5.0
    assert sq["hessian_weighted_heldout_cosine"] > sq["svd_15x_generous_baseline"]["output_cosine"]
    assert sq["hessian_weighted_heldout_snr_db"] > sq["svd_15x_generous_baseline"]["output_snr_db"]

    rect = payload["rectangular_2048x1024_mpo"]
    assert rect["param_compression_x"] >= 15.0
    assert rect["flops_reduction_x"] >= 5.0
    assert rect["contraction_max_abs_diff"] < 1e-5
    assert rect["heldout_cosine"] >= 0.95
    assert rect["heldout_cosine"] > rect["svd_matched_param_baseline"]["output_cosine"] + 0.15

    rand = payload["random_iid_negative_control"]
    assert rand["mean_normalized_bond_entropy"] >= 0.85
    assert rand["mean_normalized_bond_entropy"] > sq["mean_normalized_bond_entropy"] + 0.25
    assert rand["weight_cosine_at_chi4"] < 0.25


def test_5_svd_rel_eps_adaptive_bond_pruning_and_entanglement_monotonicity() -> None:
    """Verify `svd_rel_eps` adaptively prunes redundant bonds and von Neumann entropy orders physics regimes."""
    modes = (4, 4, 4, 4)  # 256 x 256
    # 1. Pure rank-1 Kronecker product state -> 0 entanglement entropy across every bond cut!
    w_prod, _ = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=1, global_low_rank=0, noise_std=0.0,
        anisotropic_activations=False, num_tokens=2, seed=501,
    )
    _, rep_prod = decompose_matrix_to_mpo(
        w_prod, modes_out=modes, modes_in=modes, max_bond_dim=8, svd_rel_eps=1e-4, hessian_mode="none",
    )
    assert rep_prod.bond_dims == (1, 1, 1, 1, 1)
    assert rep_prod.mean_von_neumann_entropy < 1e-5
    assert rep_prod.weight_cosine > 0.999999

    # 2. Rank-2 structured MPO + faint noise -> `svd_rel_eps=1e-2` prunes bond_dims from 8 down to 2!
    w_r2, _ = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=2, global_low_rank=0, noise_std=1e-4,
        anisotropic_activations=False, num_tokens=2, seed=502,
    )
    _, rep_r2 = decompose_matrix_to_mpo(
        w_r2, modes_out=modes, modes_in=modes, max_bond_dim=8, svd_rel_eps=1e-2, hessian_mode="none",
    )
    assert max(rep_r2.bond_dims) <= 2
    assert rep_r2.weight_cosine > 0.999

    # 3. Entanglement ordering: Product State (0) < Area-Law Structured < Volume-Law i.i.d. Random (>= 0.85)
    w_struct, _ = make_multiscale_transformer_weight(
        modes, modes, num_mpo_terms=6, global_low_rank=2, noise_std=0.002,
        anisotropic_activations=False, num_tokens=2, seed=503,
    )
    _, rep_struct = decompose_matrix_to_mpo(
        w_struct, modes_out=modes, modes_in=modes, max_bond_dim=4, hessian_mode="none",
    )
    w_rand = make_iid_random_control_weight(256, 256, seed=504)
    _, rep_rand = decompose_matrix_to_mpo(
        w_rand, modes_out=modes, modes_in=modes, max_bond_dim=4, hessian_mode="none",
    )
    assert rep_prod.mean_normalized_bond_entropy < rep_struct.mean_normalized_bond_entropy
    assert rep_struct.mean_normalized_bond_entropy + 0.25 < rep_rand.mean_normalized_bond_entropy
    assert rep_rand.mean_normalized_bond_entropy >= 0.85


def test_6_strict_lf_and_env_token_hygiene() -> None:
    """Enforce strict LF (`\\n`, zero `\\r`) and zero unregistered `HELIX_*` env tokens on Wave 10C files."""
    targets = [
        REPO_ROOT / "qwen_learning" / "quantum_mpo_tensor_train.py",
        REPO_ROOT / "tests" / "test_quantum_mpo_tensor_train.py",
    ]
    env_pat = re.compile(r"\bHELIX_[A-Z0-9_]+\b")
    for p in targets:
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {p}"
        text = raw.decode("utf-8")
        assert env_pat.findall(text) == [], f"Unexpected env token(s) in {p}: {env_pat.findall(text)}"
