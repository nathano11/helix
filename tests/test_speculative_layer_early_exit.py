"""Wave 8D tests: Lossless Self-Speculative Dynamic Layer Early-Exit + Double-Buffered Async `tANS` Prefetcher."""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import torch

from qwen_learning import speculative_layer_early_exit as slee


def test_1_conformal_calibration_and_100pct_exact_greedy_parity_easy_hard_and_forced_rejections() -> None:
    """Easy speedup >=1.4x, hard negative control ~= L_full, and 100% exact parity even under forced rejections!"""
    model = slee.build_calibrated_early_exit_test_model(
        n_layers=40, d_model=64, n_heads=4, d_ff=128, vocab_size=64, converge_start_layer=22, seed=2026,
    )
    cal_prompts = [
        torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.long),
        torch.tensor([12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], dtype=torch.long),
        torch.tensor([32, 37, 45, 51, 60, 39, 44, 58, 33, 49, 55, 62], dtype=torch.long),
        torch.tensor([2, 3, 4, 38, 47, 53, 8, 9, 10, 41, 59, 61], dtype=torch.long),
    ]
    policy = slee.ConformalEarlyExitCalibrator.calibrate(
        model, cal_prompts, min_exit_layer=22, exit_stride=2, alpha=0.10,
        min_residual_cosine=0.985, min_logit_margin=1.50,
    )
    assert policy.calibrated_samples > 0
    assert policy.calibrated_empirical_agreement >= 0.90

    engine = slee.SpeculativeLayerEarlyExitEngine(model, policy, max_draft_tokens=5)

    # A. Easy / converging rollout: >= 1.4x effective layer-compute speedup & 100.0% EXACT 40L parity + KV match!
    easy_prompt = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
    base_easy, _, base_easy_kv = engine.generate_baseline_full(
        easy_prompt, max_new_tokens=28, temperature=0.0, return_kv=True,
    )
    spec_easy = engine.generate(easy_prompt, max_new_tokens=28, temperature=0.0, return_kv=True)
    assert spec_easy.tokens == base_easy
    assert spec_easy.mean_exit_layer <= 28.0
    assert spec_easy.effective_layer_compute_speedup_x >= 1.4
    assert base_easy_kv is not None and spec_easy.kv_cache is not None
    for l_idx in range(model.num_layers):
        k_ref, v_ref = base_easy_kv.k_layers[l_idx], base_easy_kv.v_layers[l_idx]
        k_sp, v_sp = spec_easy.kv_cache.k_layers[l_idx], spec_easy.kv_cache.v_layers[l_idx]
        assert k_ref is not None and k_sp is not None and v_ref is not None and v_sp is not None
        assert k_sp.shape == k_ref.shape and v_sp.shape == v_ref.shape
        assert float((k_sp - k_ref).abs().max().item()) < 1e-4
        assert float((v_sp - v_ref).abs().max().item()) < 1e-4

    # B. Mandatory Negative Control: hard non-converging prompt honestly skips early-exit (`mean_exit ~= 40`)!
    hard_prompt = torch.tensor([34, 41, 53, 60, 47], dtype=torch.long)
    base_hard, _, base_hard_kv = engine.generate_baseline_full(
        hard_prompt, max_new_tokens=16, temperature=0.0, return_kv=True,
    )
    spec_hard = engine.generate(hard_prompt, max_new_tokens=16, temperature=0.0, return_kv=True)
    assert spec_hard.tokens == base_hard
    assert spec_hard.mean_exit_layer >= 38.0
    assert spec_hard.early_exit_rate <= 0.05
    assert base_hard_kv is not None and spec_hard.kv_cache is not None
    for l_idx in range(model.num_layers):
        assert float((spec_hard.kv_cache.k_layers[l_idx] - base_hard_kv.k_layers[l_idx]).abs().max().item()) < 1e-4  # type: ignore[operator]

    # C. Forced Mid-Burst Rejection & KV Rollback Stress Proof:
    #    Intentionally miscalibrated over-aggressive policy forces early exits on the HARD prompt,
    #    causing real draft rejections -> MUST STILL match 40L baseline 100.0% identically + exact KV caches!
    aggressive_policy = slee.ConformalEarlyExitPolicy(
        min_exit_layer=22,
        exit_stride=2,
        alpha=0.50,
        min_residual_cosine=-1.0,
        min_logit_margin=0.0,
        default_max_nonconformity=10.0,
    )
    rej_engine = slee.SpeculativeLayerEarlyExitEngine(model, aggressive_policy, max_draft_tokens=4)
    spec_rej = rej_engine.generate(hard_prompt, max_new_tokens=16, temperature=0.0, return_kv=True)
    assert spec_rej.total_draft_tokens > 0
    assert spec_rej.total_accepted_tokens < spec_rej.total_draft_tokens, "Expected genuine mid-burst rejections!"
    assert spec_rej.tokens == base_hard, "Lossless contract violated under mid-burst rejections!"
    assert spec_rej.kv_cache is not None
    for l_idx in range(model.num_layers):
        assert spec_rej.kv_cache.layer_seq_len(l_idx) == base_hard_kv.layer_seq_len(l_idx)
        assert float((spec_rej.kv_cache.k_layers[l_idx] - base_hard_kv.k_layers[l_idx]).abs().max().item()) < 1e-4  # type: ignore[operator]
        assert float((spec_rej.kv_cache.v_layers[l_idx] - base_hard_kv.v_layers[l_idx]).abs().max().item()) < 1e-4  # type: ignore[operator]


def test_2_stochastic_leviathan_rejection_sampling_parity_and_fail_closed_guards() -> None:
    """Exact T>0 Leviathan rejection-sampling marginal theorem (analytical 0.0 + empirical TV < 0.03) & guards."""
    p = torch.tensor([0.38, 0.27, 0.19, 0.11, 0.05], dtype=torch.float64)
    q = torch.tensor([0.20, 0.45, 0.10, 0.18, 0.07], dtype=torch.float64)

    # Analytical proof: P(emit v) = q(v)*min(1, p(v)/q(v)) + P(rej)*normalize(max(0, p-q))[v] === p(v)
    acc_prob = torch.minimum(torch.ones_like(p), p / q)
    p_acc_total = float((q * acc_prob).sum().item())
    p_rej = 1.0 - p_acc_total
    res = (p - q).clamp_min(0.0)
    res_norm = res / res.sum()
    marginal = q * acc_prob + p_rej * res_norm
    assert float((marginal - p).abs().max().item()) < 1e-12

    # Empirical Monte Carlo proof via `verify_draft_span_lossless` (4,000 trials -> TV < 0.03)
    g = torch.Generator(device="cpu").manual_seed(31415)
    counts = torch.zeros(5, dtype=torch.float64)
    n_trials = 4000
    pf = p.float()
    qf = q.float()
    for _ in range(n_trials):
        d_tok = int(torch.multinomial(qf, num_samples=1, generator=g).item())
        emitted, _, kv_delta = slee.verify_draft_span_lossless(
            [d_tok], [qf], [pf, pf], temperature=1.0, gen=g,
        )
        assert kv_delta in (1, 2)
        counts[emitted[0]] += 1.0
    emp = counts / float(n_trials)
    tv = float(0.5 * (emp - p).abs().sum().item())
    assert tv < 0.03, f"Stochastic rejection sampling TV too high: {tv}"

    # End-to-end T > 0 stochastic generation with exact KV cache lengths across all 40 layers
    model = slee.build_calibrated_early_exit_test_model(n_layers=16, converge_start_layer=8, seed=99)
    pol = slee.ConformalEarlyExitPolicy(min_exit_layer=8, exit_stride=2, min_residual_cosine=0.95, min_logit_margin=1.0)
    eng = slee.SpeculativeLayerEarlyExitEngine(model, pol, max_draft_tokens=3)
    out_st = eng.generate(torch.tensor([1, 2, 3]), max_new_tokens=12, temperature=0.8, seed=7, return_kv=True)
    assert len(out_st.tokens) == 12
    assert out_st.kv_cache is not None
    expected_kv_len = 3 - 1 + 12  # prefill(2) + 12 generated transitions
    for l_idx in range(model.num_layers):
        assert out_st.kv_cache.layer_seq_len(l_idx) == expected_kv_len

    # Fail-closed validation guards
    with pytest.raises(ValueError, match="num_layers"):
        slee.LayerKVCache.create(0)
    with pytest.raises(ValueError, match="max_draft_tokens"):
        slee.SpeculativeLayerEarlyExitEngine(model, pol, max_draft_tokens=0)
    with pytest.raises(ValueError, match="alpha"):
        slee.ConformalEarlyExitCalibrator.calibrate(model, [torch.tensor([1, 2])], alpha=0.9)
    with pytest.raises(ValueError, match="Expected len"):
        slee.verify_draft_span_lossless([0], [qf], [pf], temperature=0.0)
    with pytest.raises(ValueError, match="out of range"):
        model.embed_tokens(torch.tensor([[0, 999]], dtype=torch.long))


def test_3_double_buffered_async_tans_prefetcher_2_slots_overlap_and_bit_exact_parity() -> None:
    """Real 2-slot async `PackedTANSStream` prefetch hides >50% latency with 0.0 bit-exact diff vs serial."""
    shards = slee.build_synthetic_tans_layer_shards(
        num_layers=16, out_features=256, in_features=256, deadzone_fraction=0.84, seed=2026,
    )
    pf = slee.DoubleBufferedLayerPrefetcher(shards, device="cpu")
    x = torch.randn((16, 256), generator=torch.Generator().manual_seed(17))

    # Warmup once, then measure overlapped async vs serial
    pf.run_double_buffered(x, compute_repeats=8, verify_vs_serial=False)
    y_async, tele = pf.run_double_buffered(x, compute_repeats=8, verify_vs_serial=True)
    assert torch.isfinite(y_async).all()
    assert 1 <= tele.peak_resident_slots <= 2
    assert tele.bit_exact_match is True
    assert tele.max_abs_diff_vs_serial == 0.0
    assert tele.tans_compression_ratio_x > 1.5
    assert tele.overlap_ratio >= 0.50, tele

    # Rapid slot-turnover stress test (32 layers, 1 compute repeat -> zero races/deadlocks, exact 0.0 diff!)
    shards_fast = slee.build_synthetic_tans_layer_shards(
        num_layers=32, out_features=64, in_features=64, deadzone_fraction=0.80, seed=55,
    )
    pf_fast = slee.DoubleBufferedLayerPrefetcher(shards_fast, device="cpu")
    x_fast = torch.randn((4, 64), generator=torch.Generator().manual_seed(56))
    _, tele_fast = pf_fast.run_double_buffered(x_fast, compute_repeats=1, verify_vs_serial=True)
    assert 1 <= tele_fast.peak_resident_slots <= 2
    assert tele_fast.bit_exact_match is True
    assert tele_fast.max_abs_diff_vs_serial == 0.0

    with pytest.raises(ValueError, match=">= 2 layers"):
        slee.DoubleBufferedLayerPrefetcher(shards[:1])


def test_4_rtx5090_32gb_ddr5_pcie_budgets_and_cli_verify_cpu_all_gates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Honest RTX 5090 (32 GB) + DDR5 PCIe 5.0 budgets for 671B/1.0T & CLI `--verify-cpu` passes all 8 gates."""
    for name in ("deepseek-v3-671b", "kimi-k2-1t"):
        b = slee.estimate_rtx5090_ddr5_pcie_budget(name, hero_experts_vram=6, early_exit_speedup_x=1.58)
        assert b["fits_rtx5090_32gb_vram"] is True
        assert b["rtx5090_vram_free_headroom_gib"] > 5.0
        assert b["fits_host_ddr5_64gb"] is True
        assert b["pcie_hidden_fraction_b1"] >= 0.50
        assert b["est_tok_s_double_buffered_plus_early_exit"] > b["est_tok_s_double_buffered"]
        assert b["est_tok_s_double_buffered"] > b["est_tok_s_serial_pcie"]

    with pytest.raises(ValueError, match="Unknown model_name"):
        slee.estimate_rtx5090_ddr5_pcie_budget("nonexistent-model")

    # End-to-end CLI `--verify-cpu` passes all 8 falsifiable Wave 8D gates!
    rc = slee._main(["--verify-cpu"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["gates"]["all_passed"] is True, rep
    assert rep["easy_regime"]["exact_match_vs_full_40L"] is True
    assert rep["easy_regime"]["effective_layer_compute_speedup_x"] >= 1.4
    assert rep["hard_negative_control"]["exact_match_vs_full_40L"] is True
    assert rep["hard_negative_control"]["mean_exit_layer"] >= 36.0
    assert rep["double_buffered_tans_prefetch"]["bit_exact_match"] is True
    assert 1 <= rep["double_buffered_tans_prefetch"]["peak_resident_slots"] <= 2
    assert rep["double_buffered_tans_prefetch"]["overlap_ratio"] >= 0.50


def test_5_strict_lf_and_env_token_hygiene() -> None:
    """Both Wave 8D files maintain strict LF (`CR == 0`, trailing `\\n`) and zero unregistered env tokens."""
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "qwen_learning/speculative_layer_early_exit.py",
        "tests/test_speculative_layer_early_exit.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert raw.count(b"\r") == 0, f"{rel} contains CR bytes"
        assert raw.endswith(b"\n"), f"{rel} missing trailing newline"
        toks = sorted(set(re.findall(r"HELIX_[A-Z0-9_]+", raw.decode("utf-8"))))
        assert toks == [], f"{rel} introduced unregistered env tokens: {toks}"
