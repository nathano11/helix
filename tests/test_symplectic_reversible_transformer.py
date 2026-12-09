"""CPU-only tests & falsifiable Wave-7 Pillar #1 gates for `symplectic_reversible_transformer`.

Verifies strictly on CPU (RTX 5090 & Spark GPU 100% untouched):
  1. Exact `L = 40` Causal Attention + MoE backward gradient parity (`< 1e-4` FP32, `< 5e-3` BF16)
     with deterministic `uint64` dropout + router-jitter replay, `0` ULP fixed-point reconstruction
     error vs naive BF16 cancellation drift!
  2. True `O(1)` constant activation memory across `L = 8 -> 16 -> 32 -> 64` layers via PyTorch
     `saved_tensors_hooks` (`ratio_{64/8} <= 1.25x` vs `~8.0x` standard autograd!).
  3. Fail-closed `verify_reversibility()` detecting injected unseeded stochastic ops loudly via
     `ReversibilityViolationError`.
  4. Seamless interoperability with `TritonE8CompressedLinear` (`O(1)` activation memory + ZERO
     dense `(M, N)` weight materialization!) + `BlackwellMuonAdamWHybrid` + Liger CE + CLI JSON.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import pytest
import torch

from qwen_learning.blackwell_trainer_turbo import (
    BlackwellMuonAdamWHybrid,
    TritonE8CompressedLinear,
    chunked_cross_entropy,
)
from qwen_learning.e8_lattice_compressor import ActivationWeightedE8Compressor
from qwen_learning.symplectic_reversible_transformer import (
    ReversibilityViolationError,
    SymplecticAttentionMoEBlock,
    SymplecticReversibleBlock,
    SymplecticReversibleTransformer,
    benchmark_symplectic_40l_and_64l_scaling,
    main as symplectic_cli_main,
)


def test_40l_fp32_bf16_grad_parity_and_o1_constant_activation_memory_64l() -> None:
    assert SymplecticAttentionMoEBlock is SymplecticReversibleBlock

    rep = benchmark_symplectic_40l_and_64l_scaling(
        depths=(8, 16, 32, 64),
        parity_depth=40,
        d_model=32,
        num_heads=4,
        num_experts=2,
        batch_size=2,
        seq_len=12,
        seed=2026,
    )

    # 1. True O(1) constant activation memory scaling across L = 8..64 (ratio <= 1.25x vs ~8x linear!)
    mem = rep["memory_scaling"]
    assert mem["reversible_ratio_max_over_min"] <= 1.25, f"Expected O(1) ratio <= 1.25x, got {mem}"
    assert mem["standard_ratio_max_over_min"] >= 5.0, f"Expected linear standard growth >= 5x, got {mem}"
    row_64 = mem["rows"][-1]
    assert row_64["num_layers"] == 64
    assert row_64["memory_reduction_x"] >= 10.0

    # 2. Exact L=40 Causal Attention + MoE gradient parity (FP32 < 1e-4, BF16 < 5e-3, 0 ULP carry!)
    p32 = rep["parity_40l_fp32"]
    assert p32["checked_param_count"] >= 40 * 11
    assert p32["exact_int_ulp_diff"] == 0
    assert p32["max_recon_err"] == 0.0
    assert p32["max_input_grad_diff"] < 1e-4, f"FP32 40L input grad diff too large: {p32}"
    assert p32["max_param_grad_diff"] < 1e-4, f"FP32 40L param grad diff too large: {p32}"

    p16 = rep["parity_40l_bf16"]
    assert p16["checked_param_count"] == p32["checked_param_count"]
    assert p16["exact_int_ulp_diff"] == 0
    assert p16["max_recon_err"] == 0.0
    assert p16["max_input_grad_diff"] < 5e-3, f"BF16 40L input grad diff too large: {p16}"
    assert p16["max_param_grad_diff"] < 5e-3, f"BF16 40L param grad diff too large: {p16}"

    # 3. Contrast control: naive BF16 floating subtraction drifts significantly across 40 layers!
    naive = rep["naive_bf16_reversibility_drift"]
    assert naive["reversible"] is False and naive["max_recon_err"] > 1e-3


def test_fail_closed_verify_reversibility_catches_unseeded_stochastic_op() -> None:
    torch.manual_seed(701)
    model = SymplecticReversibleTransformer(
        num_layers=16,
        d_model=32,
        num_heads=4,
        num_experts=2,
        top_k=2,
        dropout=0.15,
        router_jitter=0.10,
    )
    model.train()
    x = torch.randn(2, 10, 32)

    # Properly uint64-reseeded dropout & router jitter achieve exact 0 ULP reconstruction!
    ok_fp32 = model.verify_reversibility(x, compute_dtype=torch.float32, tol=1e-6, fail_closed=True)
    ok_bf16 = model.verify_reversibility(x, compute_dtype=torch.bfloat16, tol=1e-6, fail_closed=True)
    assert ok_fp32["reversible"] is True and ok_fp32["exact_int_ulp_diff"] == 0
    assert ok_bf16["reversible"] is True and ok_bf16["exact_int_ulp_diff"] == 0

    # Inject a non-reseeded stochastic op on layer 7 -> verify_reversibility MUST fail closed loudly!
    model.blocks[7]._debug_perturb_hook = lambda t: t + torch.randn_like(t) * 0.05
    with pytest.raises(ReversibilityViolationError, match="Symplectic reversibility check FAILED"):
        model.verify_reversibility(x, compute_dtype=torch.bfloat16, tol=1e-5, fail_closed=True)

    rep_bad = model.verify_reversibility(x, compute_dtype=torch.bfloat16, tol=1e-5, fail_closed=False)
    assert rep_bad["reversible"] is False and rep_bad["max_recon_err"] > 1e-3

    # Removing the unseeded perturbation restores exact 0 ULP reversibility
    model.blocks[7]._debug_perturb_hook = None
    assert model.verify_reversibility(x, compute_dtype=torch.bfloat16, tol=1e-6, fail_closed=True)["exact_int_ulp_diff"] == 0


def test_triton_e8_compressed_linear_interoperability_and_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    torch.manual_seed(702)
    model = SymplecticReversibleTransformer(
        num_layers=8,
        d_model=32,
        num_heads=4,
        num_experts=2,
        top_k=2,
        ffn_mult=2.0,
        vocab_size=96,
        dropout=0.05,
        router_jitter=0.02,
    )
    n_conv = model.enable_triton_e8_compression(
        mode="e8_2bit", tower_rank=4, cayley_rank=4, use_local_so8=True, min_dim=32, seed=2026
    )
    assert n_conv == 8 * (2 + 2 * 3)  # 8 layers x (qkv+out + 2 experts x (gate+up+down))
    assert not isinstance(model.lm_head, TritonE8CompressedLinear)

    # Forbid dense E8 dequantize(): BOTH O(1) activation memory AND zero dense (M, N) weight allocation!
    def _forbid_dequant(*_a: object, **_kw: object) -> torch.Tensor:
        raise AssertionError("Dense dequantize() must NEVER be called during E8 reversible training!")

    monkeypatch.setattr(ActivationWeightedE8Compressor, "dequantize", classmethod(_forbid_dequant))

    model.train()
    x_probe = torch.randn(2, 10, 32)
    assert model.verify_reversibility(x_probe, compute_dtype=torch.bfloat16, tol=1e-6, fail_closed=True)["exact_int_ulp_diff"] == 0
    ids = torch.randint(0, 96, (2, 12))
    assert model.verify_reversibility(ids, compute_dtype=torch.bfloat16, tol=1e-6, fail_closed=True)["exact_int_ulp_diff"] == 0

    opt = BlackwellMuonAdamWHybrid.from_module(model, muon_lr=1.5e-2, adamw_lr=5e-3)
    losses: list[float] = []
    for step_i in range(4):
        opt.zero_grad(set_to_none=True)
        h_out = model(ids, compute_dtype=torch.bfloat16, reversible=True, step_seed=500 + step_i)
        assert model.lm_head is not None
        loss = chunked_cross_entropy(
            h_out,
            model.lm_head.weight,
            ids,
            chunk_size=6,
            vocab_tile_size=32,
            shift_labels=True,
            backend="liger_pytorch",
        )
        loss.backward()
        if step_i == 0:
            # Verify gradients reached BOTH first layer (0) and last layer (7) E8 adapters!
            for layer_idx in (0, 7):
                qkv_mod = model.blocks[layer_idx].attn.qkv_proj
                assert isinstance(qkv_mod, TritonE8CompressedLinear)
                assert qkv_mod.u_tower is not None and qkv_mod.u_tower.grad is not None
                assert float(qkv_mod.u_tower.grad.abs().max().item()) > 0.0
                assert qkv_mod.so8_raw is not None and qkv_mod.so8_raw.grad is not None
                assert float(qkv_mod.so8_raw.grad.abs().max().item()) > 0.0
        opt.step()
        losses.append(float(loss.detach().item()))
    assert losses[-1] < losses[0], f"Expected E8 reversible training loss drop, got {losses[0]} -> {losses[-1]}"

    monkeypatch.undo()

    # CLI --verify-cpu --output JSON contract
    out_json = tmp_path / "symplectic_verify.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = symplectic_cli_main(["--verify-cpu", "--seed", "2026", "--output", str(out_json)])
    assert rc == 0
    parsed = json.loads(buf.getvalue())
    assert json.loads(out_json.read_text(encoding="utf-8")) == parsed
    assert parsed["memory_scaling"]["reversible_ratio_max_over_min"] <= 1.25
    assert parsed["parity_40l_fp32"]["max_param_grad_diff"] < 1e-4
    assert parsed["parity_40l_bf16"]["max_param_grad_diff"] < 5e-3
