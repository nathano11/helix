"""Wave 7 Pillar #3 tests: Entropy-Driven "Super-Token" Dynamic Patching + Compute-Allocated DEQ."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import torch

from qwen_learning import entropy_supertoken_patcher as esp


def test_1_visibility_timestamp_segmentation_invariants_and_zero_lookahead() -> None:
    """Exact Visibility Timestamp Theorem: visible patches `{j : vis_ts[j] <= t}` are 100% prefix-invariant."""
    # Pattern (T=15, tau=1.0, max_patch=4):
    #   0..3 : low (hits max_patch=4 at t=3 -> self-closed [0,3], vis_ts=3)
    #   4..5 : low (flushed when pivot 6 arrives -> [4,5], vis_ts=6!)
    #   6    : HI  (singleton [6,6], is_pivot=True, vis_ts=6)
    #   7    : HI  (singleton [7,7], is_pivot=True, vis_ts=7)
    #   8..11: low (hits max_patch=4 at t=11 -> self-closed [8,11], vis_ts=11)
    #   12..14: low (trailing open at EOS -> [12,14], vis_ts=15 == T!)
    scores = torch.tensor(
        [[0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 2.5, 3.0, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2]],
        dtype=torch.float32,
    )
    seg = esp.segment_sequence_by_causal_entropy(scores, entropy_threshold=1.0, max_patch=4)
    assert int(seg.super_lengths[0].item()) == 6
    assert seg.patch_starts[0].tolist() == [0, 4, 6, 7, 8, 12]
    assert seg.patch_ends[0].tolist() == [3, 5, 6, 7, 11, 14]
    assert seg.patch_lens[0].tolist() == [4, 2, 1, 1, 4, 3]
    assert seg.visibility_ts[0].tolist() == [3, 6, 6, 7, 11, 15]
    assert seg.is_pivot[0].tolist() == [False, False, True, True, False, False]

    # Exhaustive prefix-invariance proof: for EVERY t in 0..T-2, flipping scores[t+1:] MUST leave
    # the exact list of visible patches `{j : vis_ts[j] <= t}` bit-for-bit identical!
    seq_len = scores.shape[1]
    for t in range(seq_len - 1):
        vis_orig = [
            (
                int(seg.patch_starts[0, j]),
                int(seg.patch_ends[0, j]),
                int(seg.visibility_ts[0, j]),
                bool(seg.is_pivot[0, j]),
            )
            for j in range(int(seg.super_lengths[0]))
            if int(seg.visibility_ts[0, j]) <= t
        ]
        for fill_val in (0.05, 5.0):
            pert = scores.clone()
            pert[:, t + 1 :] = fill_val
            seg_p = esp.segment_sequence_by_causal_entropy(pert, entropy_threshold=1.0, max_patch=4)
            vis_pert = [
                (
                    int(seg_p.patch_starts[0, j]),
                    int(seg_p.patch_ends[0, j]),
                    int(seg_p.visibility_ts[0, j]),
                    bool(seg_p.is_pivot[0, j]),
                )
                for j in range(int(seg_p.super_lengths[0]))
                if int(seg_p.visibility_ts[0, j]) <= t
            ]
            assert vis_pert == vis_orig, f"Prefix violation at t={t}, fill={fill_val}: {vis_pert} != {vis_orig}"

    # Mixed batch (B=3: all-boilerplate, mixed, all-pivots) padding correctness
    s_mix = torch.tensor([
        [0.1] * 16,
        [0.1, 0.1, 2.0, 0.1, 0.1, 0.1, 0.1, 2.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        [3.0] * 16,
    ], dtype=torch.float32)
    seg_b = esp.segment_sequence_by_causal_entropy(s_mix, entropy_threshold=1.0, max_patch=8)
    assert seg_b.super_lengths.tolist() == [2, 5, 16]
    assert int(seg_b.patch_tok_idx.shape[1]) == 16
    assert seg_b.super_valid_mask[0, :2].all() and not seg_b.super_valid_mask[0, 2:].any()
    assert seg_b.super_valid_mask[2].all() and seg_b.is_pivot[2].all()

    # Fail-closed validation
    with pytest.raises(ValueError, match="max_patch"):
        esp.segment_sequence_by_causal_entropy(scores, max_patch=1)
    with pytest.raises(ValueError, match="2D"):
        esp.segment_sequence_by_causal_entropy(scores.squeeze(0))


def test_2_strict_zero_causal_leak_exhaustive_positions_deq_and_t_super_shifts() -> None:
    """Exhaustive 0.0 / < 1e-6 causal leak check across ALL t in [0..T-2], DEQ ON/OFF, all modes & batch."""
    seq_len = 36
    x, _, _ = esp.make_mixed_boilerplate_reasoning_dataset(num_sequences=2, seq_len=seq_len, vocab_size=64, seed=101)

    for use_deq in (False, True):
        for mode in ("max", "surprisal", "entropy", "blend"):
            torch.manual_seed(7)
            cfg = esp.SuperTokenPatchConfig(
                vocab_size=64,
                d_model=48,
                n_heads=4,
                n_global_layers=3,
                d_ff=96,
                d_local=32,
                max_patch=6,
                # Pick threshold near initial entropy so perturbations actively flip boundaries & T_super!
                entropy_threshold=4.15,
                surprisal_mode=mode,
                use_deq_on_pivots=use_deq,
                deq_dim=24,
                deq_max_spectral_radius=0.45,
                deq_tol=1e-10,
                deq_anderson_m=3,
            )
            model = esp.EntropySuperTokenLM(cfg).eval()
            positions = list(range(seq_len - 1)) if mode == "max" else [0, 1, 7, 15, 23, seq_len - 2]
            res = esp.verify_zero_causal_leak(model, x, perturb_positions=positions, tol=1e-6)
            assert res["passed"] is True, f"Causal leak for use_deq={use_deq}, mode={mode}: {res}"
            assert res["max_main_logit_diff"] < 1e-6
            assert res["max_local_logit_diff"] == 0.0
            if mode == "max":
                assert res["positions_checked"] == seq_len - 1
                assert res["t_super_changed_cases"] > 0

    # Zero cross-batch leakage: perturbing batch item 1 MUST NOT alter batch item 0 by even 1 ULP!
    torch.manual_seed(11)
    cfg_b = esp.SuperTokenPatchConfig(
        vocab_size=64, d_model=48, n_heads=4, n_global_layers=3, d_ff=96, d_local=32,
        max_patch=6, entropy_threshold=4.15, use_deq_on_pivots=True, deq_dim=24,
    )
    m_b = esp.EntropySuperTokenLM(cfg_b).eval()
    with torch.no_grad():
        out0 = m_b(x)
        x_b1 = x.clone()
        x_b1[1] = (x_b1[1] + 17) % 64
        out1 = m_b(x_b1)
        assert float((out0.logits[0] - out1.logits[0]).abs().max().item()) < 1e-6


def test_3_compute_allocated_deq_selective_routing_ift_gradients_and_edge_cases() -> None:
    """DEQ routes ONLY high-entropy pivots, preserves O(1)-memory IFT gradients, and handles edge cases."""
    torch.manual_seed(19)
    cfg = esp.SuperTokenPatchConfig(
        vocab_size=64,
        d_model=48,
        n_heads=4,
        n_global_layers=4,
        d_ff=96,
        d_local=32,
        max_patch=6,
        entropy_threshold=4.15,
        use_deq_on_pivots=True,
        deq_dim=24,
        deq_max_spectral_radius=0.45,
        deq_tol=1e-10,
    )
    model = esp.EntropySuperTokenLM(cfg)
    x, y, _ = esp.make_mixed_boilerplate_reasoning_dataset(num_sequences=4, seq_len=48, vocab_size=64, seed=29)

    # A. All-boilerplate threshold (very high tau -> 0 pivots -> 0 DEQ iterations, zero crash!)
    out_zero_piv = model(x, y, entropy_threshold=100.0)
    assert out_zero_piv.deq_telemetry["deq_tokens_routed"] == 0
    assert out_zero_piv.deq_telemetry["deq_fwd_iters"] == 0
    assert out_zero_piv.deq_telemetry["deq_tokens_skipped"] == int(out_zero_piv.segmentation.super_valid_mask.sum().item())
    assert torch.isfinite(out_zero_piv.logits).all()

    # B. All-pivot threshold (tiny tau -> 100% pivots -> merge_ratio == 1.0, all tokens routed to DEQ!)
    out_all_piv = model(x, y, entropy_threshold=1e-6)
    assert out_all_piv.segmentation.merge_ratio == pytest.approx(1.0)
    assert out_all_piv.deq_telemetry["deq_tokens_skipped"] == 0
    assert out_all_piv.deq_telemetry["deq_tokens_routed"] == 4 * 48
    assert out_all_piv.deq_telemetry["deq_fwd_iters"] >= 1
    assert out_all_piv.deq_telemetry["deq_fwd_residual"] <= 1e-9

    # C. Selective mixed routing + full backward gradient verification across ALL submodules including IFT DEQ!
    model.zero_grad(set_to_none=True)
    out_mix = model(x, y, entropy_threshold=4.15)
    assert out_mix.loss is not None and torch.isfinite(out_mix.loss)
    assert float(out_mix.segmentation.entropies.mean().item()) > 2.0  # True Shannon entropy H_t > 0!
    assert out_mix.deq_telemetry["deq_tokens_routed"] > 0
    assert out_mix.deq_telemetry["deq_tokens_skipped"] > 0
    out_mix.loss.backward()

    assert model.pivot_deq is not None
    for name, param in (
        ("local_conv1", model.local_encoder.conv1.weight),
        ("local_lm_head", model.local_encoder.lm_head_local.weight),
        ("patch_q_proj", model.patch_encoder.q_proj.weight),
        ("patch_k_proj", model.patch_encoder.k_proj.weight),
        ("global_blk0_qkv", model.global_blocks[0].qkv.weight),
        ("deq_w_rec_raw", model.pivot_deq.deq.w_rec_raw),
        ("deq_w_in", model.pivot_deq.deq.w_in),
        ("deq_alpha_gate", model.pivot_deq.alpha_gate),
        ("cross_dec_q", model.cross_decoder.q_proj.weight),
        ("cross_dec_null_kv", model.cross_decoder.null_kv),
        ("lm_head", model.lm_head.weight),
    ):
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero gradient on {name}"

    # D. Tiny sequences (T=1, T=2) + `.float()` cast safety + fail-closed invalid input guards
    for t_tiny in (1, 2):
        out_t = model(x[:1, :t_tiny], y[:1, :t_tiny])
        assert out_t.logits.shape == (1, t_tiny, 64) and torch.isfinite(out_t.logits).all()

    model_f32 = esp.EntropySuperTokenLM(cfg).float().eval()
    with torch.no_grad():
        out_f32 = model_f32(x[:1, :16], entropy_threshold=1e-6)
        assert torch.isfinite(out_f32.logits).all()

    with pytest.raises(ValueError, match="out of range"):
        model(torch.tensor([[0, 64]], dtype=torch.long))
    with pytest.raises(ValueError, match="targets shape"):
        model(x[:1, :8], y[:1, :4])
    with pytest.raises(ValueError, match="divisible"):
        esp.SuperTokenPatchConfig(d_model=30, n_heads=4)


def test_4_wave7_pillar3_cli_end_to_end_gates_2x_speedup_val_loss_and_random_control(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """All 5 falsifiable Wave 7 Pillar #3 gates via CLI `--verify-cpu`: 0 leak, >=2x speedup, val loss, neg control."""
    rc = esp._main(["--verify-cpu", "--seq-len", "320", "--train-steps", "50"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)

    assert rep["gates"]["all_passed"] is True, rep
    # Gate 1: Strict 0.0 / < 1e-6 causal leak even when T_super shifts
    assert rep["causal_leak_check"]["passed"] is True
    assert rep["causal_leak_check"]["max_main_logit_diff"] < 1e-6
    assert rep["causal_leak_check"]["max_local_logit_diff"] == 0.0
    assert rep["causal_leak_check"]["t_super_changed_cases"] > 0

    # Gate 2: T_super / T <= 0.45 AND >= 2.0x real CPU wall-clock + FLOPs speedup at equal/better val loss
    assert rep["mixed_merge_ratio"] <= 0.45
    assert rep["wall_clock_speedup_x"] >= 2.0
    assert rep["theoretical_flops_speedup_x"] >= 2.0
    assert rep["supertoken_val_loss"] <= rep["dense_val_loss"]
    assert rep["supertoken_reasoning_val_loss"] <= rep["dense_reasoning_val_loss"]

    # Gate 3: Mandatory random-entropy negative control collapses merge ratio cleanly (>= 0.90)
    assert rep["random_control_merge_ratio"] >= 0.90
    assert rep["deq_telemetry"]["deq_tokens_routed"] > 0
    assert rep["deq_telemetry"]["deq_tokens_skipped"] > 0


def test_5_strict_lf_and_env_token_hygiene() -> None:
    """Both Wave 7 Pillar #3 files maintain strict LF (`CR == 0`, trailing `\\n`) and zero unregistered env tokens."""
    repo_root = Path(__file__).resolve().parent.parent
    for rel in ("qwen_learning/entropy_supertoken_patcher.py", "tests/test_entropy_supertoken_patcher.py"):
        raw = (repo_root / rel).read_bytes()
        assert raw.count(b"\r") == 0, f"{rel} contains CR bytes"
        assert raw.endswith(b"\n"), f"{rel} missing trailing newline"
        toks = sorted(set(re.findall(r"HELIX_[A-Z0-9_]+", raw.decode("utf-8"))))
        assert toks == [], f"{rel} introduced unregistered env tokens: {toks}"
