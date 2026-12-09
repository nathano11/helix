"""Wave 17B tests: Token-Adaptive Middle-Layer Skipping (Mixture-of-Depths + 0.01%-Param E8 Router)."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning import mixture_of_depths_e8_router as mod_e8


def test_1_lazy_torch_import_and_strict_lf_and_env_token_hygiene() -> None:
    """Module import must NOT eagerly import torch; both Wave 17B files use strict LF & zero env tokens."""
    code = (
        "import sys; "
        "import qwen_learning.mixture_of_depths_e8_router as m; "
        "assert 'torch' not in sys.modules, 'torch was imported eagerly!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import failed: {proc.stderr}"

    repo_root = Path(__file__).resolve().parent.parent
    pat = re.compile(r"HELIX_" + r"[A-Z0-9_]+")
    for rel in (
        "qwen_learning/mixture_of_depths_e8_router.py",
        "tests/test_mixture_of_depths_e8_router.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert raw.count(b"\r") == 0, f"{rel} contains CR bytes"
        assert raw.endswith(b"\n"), f"{rel} missing trailing newline"
        toks = sorted(set(pat.findall(raw.decode("utf-8"))))
        assert toks == [], f"{rel} introduced unregistered env tokens: {toks}"


@pytest.mark.parametrize("e8_mode", ["e8_2bit", "e8_1p6bit", "e8_1bit"])
def test_2_e8_router_fit_accuracy_scale_equivariance_and_param_overhead(e8_mode: str) -> None:
    """E8ResidualMagnitudeRouter fits true rho_l, preserves Pre-RMSNorm scale equivariance, & stays <= 0.05% params."""
    d_model = 128
    g = torch.Generator(device="cpu").manual_seed(101)

    # Synthetic Pre-RMSNorm layer dynamics: dim 0 controls residual magnitude (low vs high energy)
    n_samples = 256
    h = torch.randn((n_samples, d_model), generator=g, dtype=torch.float32)
    is_hard = torch.arange(n_samples) >= (n_samples // 2)
    h[:, 0] = torch.where(is_hard, torch.full((n_samples,), 2.4), torch.full((n_samples,), -2.4))
    h_rms = h.pow(2).mean(dim=-1, keepdim=True).sqrt()
    scale_true = torch.where(is_hard, torch.full((n_samples,), 0.30), torch.full((n_samples,), 0.012))
    unit_dir = torch.randn((n_samples, d_model), generator=g, dtype=torch.float32)
    unit_dir = unit_dir / unit_dir.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    delta_h = unit_dir * (scale_true.unsqueeze(-1) * h_rms)

    router = mod_e8.E8ResidualMagnitudeRouter.fit(h, delta_h, layer_idx=6, e8_mode=e8_mode, seed=77)
    assert router.param_count == d_model + 1
    assert router.calibration_stats is not None
    assert router.calibration_stats.e8_weight_cosine >= 0.78
    assert router.calibration_stats.train_pearson >= 0.90

    # Parameter overhead against a realistic MoE layer MUST stay strictly <= 0.05%
    layer = mod_e8.MoETransformerLayer(
        d_model=128, n_heads=4, n_experts=8, top_k=2, d_ff_expert=384, layer_idx=6, seed=77
    )
    ov = router.overhead_vs_layer(layer.total_params, layer.active_params_per_token, layer.fp16_total_bytes)
    assert ov["passes_0p05pct_param_gate"] is True
    assert ov["router_param_overhead_pct"] <= 0.05
    assert ov["router_active_param_overhead_pct"] <= 0.05
    assert ov["router_packed_bytes"] <= 48

    # Exact Pre-RMSNorm scale equivariance: scaling h by 2x halves rho_hat = ||Delta h|| / ||h||!
    rho_1x = router.predict_rho(h[:16])
    rho_2x = router.predict_rho(2.0 * h[:16])
    assert torch.allclose(rho_2x, 0.5 * rho_1x, rtol=1e-4, atol=1e-5)

    # Easy vs hard separation cleanly around tau=0.08
    pred_all = router.predict_rho(h)
    assert float(pred_all[~is_hard].mean().item()) < 0.03
    assert float(pred_all[is_hard].mean().item()) > 0.18

    # Uncalibrated router fails closed (predicts high rho -> never skips accidentally)
    uncal = mod_e8.E8ResidualMagnitudeRouter(d_model=d_model, layer_idx=6, e8_mode=e8_mode)
    skip_uncal, _ = uncal.should_skip(h[:8], torch.zeros((8,)), tau=0.08, entropy_guard=1.25)
    assert not bool(skip_uncal.any().item())

    # Degenerate zero hidden state fails closed (never skipped)
    z_zero = torch.zeros((4, d_model), dtype=torch.float32)
    skip_zero, rho_zero = router.should_skip(z_zero, torch.zeros((4,)), tau=0.08, entropy_guard=1.25)
    assert float(rho_zero.min().item()) >= 0.5
    assert not bool(skip_zero.any().item())


def test_3_two_by_two_gate_truth_table_and_selective_execution_paths() -> None:
    """Verify both router energy gate and high-entropy safety valve independently + fast/ragged paths."""
    cfg = mod_e8.MixtureOfDepthsE8Config(seed=2026)
    model = mod_e8.build_calibrated_mod_e8_model(cfg)
    cal_prompts, _, _ = mod_e8._build_mixed_and_stress_batches(cfg.vocab_size, seed=cfg.seed)
    model.calibrate_routers(cal_prompts)

    easy_seq = torch.arange(0, 24, dtype=torch.long).unsqueeze(0)          # (1, 24) all easy
    hard_seq = torch.arange(32, 56, dtype=torch.long).unsqueeze(0)         # (1, 24) all hard

    # Case 1 (Low energy + Low entropy): skips ~100% of middle layers via zero-compute fast path!
    res_easy = model.forward_adaptive(easy_seq)
    assert res_easy.middle_layer_skip_rate >= 0.95
    assert res_easy.high_entropy_token_count == 0

    # Case 2 (High energy + High entropy): 100.0% execution (0 skips) via full-compute fast path!
    res_hard = model.forward_adaptive(hard_seq)
    assert res_hard.middle_layer_skip_rate == 0.0
    assert res_hard.high_entropy_execution_rate == 1.0
    ref_hard_logits, ref_hard_h = model.forward_full(hard_seq)
    assert float((res_hard.final_hidden - ref_hard_h).abs().max().item()) == 0.0
    assert float((res_hard.logits - ref_hard_logits).abs().max().item()) == 0.0

    # Case 3 (High energy + Artificially LOW entropy = 0.0):
    #   Proves E8ResidualMagnitudeRouter ALONE blocks >95% of skips on hard tokens even with entropy guard disabled!
    res_hard_low_ent = model.forward_adaptive(hard_seq, token_entropy=torch.zeros((1, 24)))
    assert res_hard_low_ent.middle_layer_skip_rate < 0.05, (
        f"E8 router failed to catch high-energy tokens without entropy guard: skip={res_hard_low_ent.middle_layer_skip_rate}"
    )

    # Case 4 (Low energy + Artificially HIGH entropy = 3.5 >= entropy_guard):
    #   Proves the high-entropy safety valve ALONE overrides the router and forces 100.0% exact execution!
    res_easy_high_ent = model.forward_adaptive(easy_seq, token_entropy=torch.full((1, 24), 3.5))
    assert res_easy_high_ent.middle_layer_skip_rate == 0.0
    assert res_easy_high_ent.high_entropy_skipped_token_layers == 0
    assert res_easy_high_ent.high_entropy_execution_rate == 1.0
    ref_easy_logits, ref_easy_h = model.forward_full(easy_seq)
    assert float((res_easy_high_ent.final_hidden - ref_easy_h).abs().max().item()) == 0.0
    assert float((res_easy_high_ent.logits - ref_easy_logits).abs().max().item()) == 0.0

    # Case 5 (Ragged batch active counts: row 0 all easy, row 1 mixed, row 2 all hard, plus single-token decode!)
    ragged = torch.stack(
        [
            torch.arange(0, 16, dtype=torch.long),
            torch.tensor([0, 1, 32, 33, 2, 3, 34, 4, 5, 35, 36, 6, 7, 37, 8, 9], dtype=torch.long),
            torch.arange(32, 48, dtype=torch.long),
        ],
        dim=0,
    )
    ref_rag_logits, ref_rag_h = model.forward_full(ragged)
    res_rag = model.forward_adaptive(ragged)
    cos_rag, top1_rag = mod_e8._cosine_and_agreement(ref_rag_h, ref_rag_logits, res_rag.final_hidden, res_rag.logits)
    assert res_rag.middle_layer_skip_rate >= 0.50
    assert res_rag.high_entropy_skipped_token_layers == 0
    assert cos_rag >= 0.992
    assert top1_rag >= 0.99

    # Single-token decode (T=1) works cleanly for both easy (skipped) and hard (executed) tokens
    res_1e = model.forward_adaptive(torch.tensor([[5]], dtype=torch.long))
    res_1h = model.forward_adaptive(torch.tensor([[42]], dtype=torch.long))
    assert res_1e.middle_layer_skip_rate == 1.0
    assert res_1h.middle_layer_skip_rate == 0.0

    # enable_skipping=False reproduces full-depth bit-identically
    res_disabled = model.forward_adaptive(ragged, enable_skipping=False)
    assert res_disabled.middle_layer_skip_rate == 0.0
    assert float((res_disabled.final_hidden - ref_rag_h).abs().max().item()) == 0.0


def test_4_benchmark_mixture_of_depths_e8_all_gates_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end benchmark & CLI `--verify-cpu` pass ALL Wave 17B gates (speedup, cosine, top-1, overhead, neg ctrl)."""
    rc = mod_e8._main(["--verify-cpu", "--seed", "2026"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)

    assert rep["gates"]["all_passed"] is True, rep
    # Gate 1: >= 50% middle-layer skip rate & >= 2.0x effective middle-layer FLOPs & HBM speedup
    mix = rep["mixed_sequence"]
    assert mix["middle_layer_skip_rate"] >= 0.50
    assert mix["effective_middle_flops_speedup_x"] >= 2.0
    assert mix["effective_middle_hbm_speedup_x"] >= 2.0
    assert mix["compound_middle_plus_moe_speedup_x"] >= 8.0

    # Gate 2: Final hidden-state cosine >= 0.992 & >= 99% top-1 agreement + 100.0% exact execution on hard/high-entropy
    assert mix["final_hidden_cosine"] >= 0.992
    assert mix["top1_token_agreement"] >= 0.99
    assert mix["hard_token_execution_rate"] == 1.0
    assert mix["hard_token_skip_rate"] == 0.0
    assert mix["high_entropy_execution_rate"] == 1.0
    assert mix["high_entropy_skipped_token_layers"] == 0
    assert mix["hard_token_top1_agreement"] == 1.0

    # Gate 3: Router param overhead <= 0.05% of layer parameters (and <= 0.05% of active params!)
    ov = rep["router_overhead"]
    assert ov["router_param_overhead_pct"] <= 0.05
    assert ov["router_active_param_overhead_pct"] <= 0.05
    assert ov["mean_e8_weight_cosine"] >= 0.90
    assert ov["mean_router_pearson"] >= 0.90

    # Gate 4: Fail-closed negative control on BOTH all-hard tokens AND OOD isotropic high-energy stress
    neg = rep["negative_control_high_entropy_stress"]
    assert neg["worst_skip_rate"] < 0.05
    assert neg["all_hard_tokens"]["middle_layer_skip_rate"] < 0.05
    assert neg["ood_isotropic_high_energy"]["middle_layer_skip_rate"] < 0.05
    assert neg["worst_final_hidden_cosine"] >= 0.999
    assert neg["worst_top1_agreement"] >= 0.99

    # Stacking projection cleanly composes Wave 17B + Wave 8D + MoE
    st = rep["stacked_wave8d_early_exit"]["deepseek_v3_671b_projection"]
    assert st["stacked_wave17b_plus_wave8d_depth_speedup_x"] > st["full_depth_mod_only_speedup_x"]
    assert st["compound_full_depth_plus_moe_speedup_x"] > 50.0


def test_5_fail_closed_nan_inf_and_invalid_input_rejection() -> None:
    """All public router and transformer APIs fail closed on NaN, Inf, bad shapes, and invalid configs."""
    cfg = mod_e8.MixtureOfDepthsE8Config(n_layers=8, skip_start=2, skip_end=5, d_model=64, n_heads=4, d_ff_expert=128)
    model = mod_e8.build_calibrated_mod_e8_model(cfg)
    router = model.routers[2]

    # NaN & Inf hidden states rejected in router.fit, router.predict_rho, router.should_skip
    h_ok = torch.randn((8, 64), dtype=torch.float32)
    dh_ok = torch.randn((8, 64), dtype=torch.float32) * 0.1
    h_nan = h_ok.clone()
    h_nan[3, 7] = float("nan")
    h_inf = h_ok.clone()
    h_inf[1, 0] = float("inf")
    dh_nan = dh_ok.clone()
    dh_nan[0, 0] = float("nan")

    with pytest.raises(ValueError, match="non-finite"):
        mod_e8.E8ResidualMagnitudeRouter.fit(h_nan, dh_ok)
    with pytest.raises(ValueError, match="non-finite"):
        mod_e8.E8ResidualMagnitudeRouter.fit(h_ok, dh_nan)
    with pytest.raises(ValueError, match="non-finite"):
        router.predict_rho(h_nan)
    with pytest.raises(ValueError, match="non-finite"):
        router.predict_rho(h_inf)
    with pytest.raises(ValueError, match="non-finite"):
        router.should_skip(h_ok, torch.tensor([0.5, float("nan"), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]), tau=0.08, entropy_guard=1.25)
    with pytest.raises(ValueError, match="finite"):
        router.should_skip(h_ok, torch.zeros((8,)), tau=float("nan"), entropy_guard=1.25)
    with pytest.raises(ValueError, match="finite"):
        router.should_skip(h_ok, torch.zeros((8,)), tau=0.08, entropy_guard=float("inf"))

    # NaN & Inf rejected in transformer forward_full_from_hidden, forward_adaptive_from_hidden, token_entropy, logits
    h3_nan = torch.randn((1, 8, 64), dtype=torch.float32)
    h3_nan[0, 4, 12] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        model.forward_full_from_hidden(h3_nan)
    with pytest.raises(ValueError, match="non-finite"):
        model.forward_adaptive_from_hidden(h3_nan)
    with pytest.raises(ValueError, match="non-finite"):
        model.forward_adaptive(
            torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            token_entropy=torch.tensor([[0.1, float("nan"), 0.2, 0.3]]),
        )
    with pytest.raises(ValueError, match="non-finite"):
        mod_e8.compute_token_entropy(torch.tensor([[1.0, float("nan"), 0.5, 0.2]]))

    # Invalid configs, token IDs, and shapes fail closed cleanly
    with pytest.raises(ValueError, match="skip_start"):
        mod_e8.MixtureOfDepthsE8Config(n_layers=8, skip_start=0, skip_end=5)
    with pytest.raises(ValueError, match="skip_start"):
        mod_e8.MixtureOfDepthsE8Config(n_layers=8, skip_start=2, skip_end=7)
    with pytest.raises(ValueError, match="finite"):
        mod_e8.MixtureOfDepthsE8Config(tau=float("nan"))
    with pytest.raises(ValueError, match="Unsupported e8_mode"):
        mod_e8.MixtureOfDepthsE8Config(e8_mode="invalid_mode")
    with pytest.raises(ValueError, match="out of range"):
        model.embed_tokens(torch.tensor([[0, cfg.vocab_size]], dtype=torch.long))
    with pytest.raises(ValueError, match="non-empty"):
        model.calibrate_routers([])
    with pytest.raises(ValueError, match="trailing dim"):
        router.predict_rho(torch.randn((4, 32)))
