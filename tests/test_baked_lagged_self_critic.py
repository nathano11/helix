"""Wave 27B tests: Baked In-Model Lagged Self-Critic & Orthogonal `Spin(8)` Self-Steering Head.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero top-level `torch` / ML imports (AST + fresh subprocess) and pure-Python `< 512 KB`
     footprint estimator for `d_model = 2048` and `4096` + lazy PEP 562 `nn.Module` class.
  2. Strict LF (`\\n`, zero `\\r`) endings and zero unregistered `HELIX_*` tokens.
  3. Exact algebraic equivalence between fast vector Cayley `2*(I + alpha*A)^{-1} h - h`
     and full orthogonal `Spin(8)` rotor matrices `Q = (I - alpha*A)(I + alpha*A)^{-1}`
     (`||Q^T Q - I||_F < 1e-5`, `det(Q) = +1`, `||Q h||_2 == ||h||_2`).
  4. Exact parity between O(1)-per-token streaming `forward()` and batched differentiable
     `evaluate_batch()`.
  5. All 3 native in-latent diagnostics (`drift_score`, `loop_score`, `instability_score`)
     across healthy (bit-exact `0.0` identity), drifting (incl. antipodal `-g`), period-1 &
     period-3 latent loops, and norm/entropy instability (`rewind_flag`).
  6. End-to-end differentiable training (`train_baked_self_critic_step`) collapsing multi-task
     loss with 100% finite non-zero gradients across all trainable parameter tensors.
  7. Real HELIX `E8` compression (`export_e8_baked_critic` + `.safetensors` + `load_e8_baked_critic`)
     proving `< 512 KB` (`< 0.5 MB`) even at FULL production `d_model = 2048` across all E8 modes.
  8. Fail-closed negative controls (NaN/Inf hidden states, zero-norm goal, norm explosion,
     missing/poisoned goal, invalid config bounds).
  9. Falsifiable end-to-end `benchmark_baked_lagged_self_critic` passing all 5 gates on CPU.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from qwen_learning.baked_lagged_self_critic import (
    MAX_COMPRESSED_BYTES,
    VERSION,
    BakedLaggedSelfCriticHead,
    BakedSelfCriticConfig,
    apply_spin8_cayley_vector,
    benchmark_baked_lagged_self_critic,
    estimate_baked_critic_footprint,
    export_e8_baked_critic,
    generate_self_critic_training_batch,
    get_baked_self_critic_class,
    load_e8_baked_critic,
    materialize_spin8_cayley_rotors,
    train_baked_self_critic_step,
    verify_spin8_rotor_orthogonality,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Hygiene: Zero Top-Level Heavy Imports, Strict LF & Zero Unregistered Tokens
# =============================================================================


def test_lazy_torch_import_and_pure_python_footprint_estimator() -> None:
    """Importing the module and estimating full-scale footprints must NOT eagerly import torch."""
    src = (REPO_ROOT / "qwen_learning/baked_lagged_self_critic.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"torch", "numpy", "triton", "scipy", "transformers"}
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert top_imports.isdisjoint(forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"

    code = (
        "import json, sys; "
        "import qwen_learning.baked_lagged_self_critic as mod; "
        "f2048 = mod.estimate_baked_critic_footprint(d_model=2048, e8_mode='e8_2bit'); "
        "f4096 = mod.estimate_baked_critic_footprint(d_model=4096, e8_mode='e8_2bit'); "
        "assert f2048['passes_512kb_budget'] is True and f2048['estimated_e8_total_bytes'] < 512 * 1024; "
        "assert f4096['passes_512kb_budget'] is True and f4096['estimated_e8_total_bytes'] < 512 * 1024; "
        "json.dumps(f2048, allow_nan=False); "
        "heavy = [m for m in ('torch', 'triton', 'scipy', 'transformers') if m in sys.modules]; "
        "assert heavy == [], f'Heavy modules eagerly imported: {heavy}'; "
        "assert mod.VERSION.startswith('baked-lagged-self-critic')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"

    # Verify PEP 562 lazy class is a genuine torch.nn.Module subclass
    assert BakedLaggedSelfCriticHead is get_baked_self_critic_class()
    assert issubclass(BakedLaggedSelfCriticHead, nn.Module)
    head = BakedLaggedSelfCriticHead(BakedSelfCriticConfig(d_model=64, lag_window=8))
    assert isinstance(head, nn.Module)
    assert isinstance(head, BakedLaggedSelfCriticHead)


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 27B files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/baked_lagged_self_critic.py",
        "tests/test_baked_lagged_self_critic.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / "qwen_learning/baked_lagged_self_critic.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered tokens found in module: {unregistered}"


# =============================================================================
# 2. Exact `Spin(8)` Cayley Vector Identity & Streaming/Batch Parity
# =============================================================================


def test_spin8_cayley_vector_identity_matches_full_orthogonal_matrix() -> None:
    """Verify `2*(I + alpha*A)^{-1} h - h == Q h`, exact orthogonality, and exact norm conservation."""
    gen = torch.Generator(device="cpu").manual_seed(2702)
    g_blocks = 32
    raw = torch.randn((g_blocks, 8, 8), generator=gen, dtype=torch.float32) * 0.65
    skew = 0.5 * (raw - raw.transpose(-2, -1))
    h = torch.randn((g_blocks, 8), generator=gen, dtype=torch.float32) * 3.0
    eye8 = torch.eye(8, dtype=torch.float32)

    # Exact 0.0 identity when alpha == 0.0
    y_zero = apply_spin8_cayley_vector(h, skew, 0.0, eye8)
    assert float((y_zero - h).abs().max().item()) == 0.0

    # Non-zero alpha matches full Cayley matrix Q @ h and preserves exact Euclidean norm
    alpha = 0.55
    y_vec = apply_spin8_cayley_vector(h, skew, alpha, eye8)
    q_mat = materialize_spin8_cayley_rotors(skew, alpha)
    y_mat = torch.einsum("gij,gj->gi", q_mat, h)

    orth = verify_spin8_rotor_orthogonality(q_mat, atol=1e-5)
    assert orth["is_orthogonal"] is True
    assert orth["max_orthogonality_error"] < 1e-5
    assert orth["max_spectral_norm_error"] < 1e-5
    assert orth["min_det"] > 0.9999

    assert float((y_vec - y_mat).abs().max().item()) < 1e-5
    block_norm_err = float((torch.linalg.vector_norm(y_vec, dim=-1) - torch.linalg.vector_norm(h, dim=-1)).abs().max().item())
    global_norm_err = abs(float(torch.linalg.vector_norm(y_vec).item()) - float(torch.linalg.vector_norm(h).item()))
    assert block_norm_err < 1e-5
    assert global_norm_err < 1e-5


def test_streaming_fast_path_matches_differentiable_evaluate_batch() -> None:
    """Incremental streaming `forward()` must match batched `evaluate_batch()` to `< 1e-4`."""
    d_model = 128
    lag = 8
    cfg = BakedSelfCriticConfig(d_model=d_model, lag_window=lag, critic_dim=32, steer_rank=8)
    head = BakedLaggedSelfCriticHead(cfg)
    head.eval()

    gen = torch.Generator(device="cpu").manual_seed(2703)
    g = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
    orth = torch.randn((d_model,), generator=gen)
    orth = F.normalize(orth - (orth @ g) * g, dim=-1)
    scale = math.sqrt(float(d_model))

    head.set_goal(g, reset_buffer=True)
    history: list[torch.Tensor] = []

    # Feed 12 varied steps (6 healthy + 6 drifting) and compare streaming vs evaluate_batch at every step
    with torch.no_grad():
        for step in range(12):
            rnd = torch.randn((d_model,), generator=gen)
            rnd = F.normalize(rnd - (rnd @ g) * g, dim=-1)
            if step < 6:
                h_t = F.normalize(0.86 * g + 0.51 * rnd, dim=-1) * scale
            else:
                h_t = F.normalize(-0.15 * g + 0.95 * orth + 0.15 * rnd, dim=-1) * scale

            b_norm = (
                torch.tensor([head._baseline_norm], dtype=torch.float32)
                if head._baseline_norm is not None
                else None
            )
            b_ent = (
                torch.tensor([head._baseline_entropy], dtype=torch.float32)
                if head._baseline_entropy is not None
                else None
            )
            win = torch.stack((history[-(lag - 1) :] if lag > 1 else []) + [h_t], dim=0).unsqueeze(0)
            phase = float(head._step_index + 1) * 2.39996322972865332

            batch_res = head.evaluate_batch(
                win, g.unsqueeze(0), baseline_norm=b_norm, baseline_entropy=b_ent, step_phase=phase
            )
            stream_out = head(h_t, update_buffer=True)

            assert abs(stream_out.drift_score - float(batch_res["drift_score"].item())) < 1e-4
            assert abs(stream_out.loop_score - float(batch_res["loop_score"].item())) < 1e-4
            assert abs(stream_out.instability_score - float(batch_res["instability_score"].item())) < 1e-4
            assert abs(stream_out.alpha - float(batch_res["alpha"].item())) < 1e-4
            assert float((stream_out.h_steered - batch_res["h_steered"].squeeze(0)).abs().max().item()) < 1e-4

            history.append(stream_out.h_steered.detach().clone())


# =============================================================================
# 3. Three Native In-Latent Diagnostics: Healthy, Drift, Loops, Instability
# =============================================================================


def test_diagnostics_healthy_antipodal_drift_period3_loop_and_instability_rewind() -> None:
    """Verify exact 0.0 healthy identity, antipodal drift steering, period-3 loop break, and instability rewind."""
    d_model = 128
    lag = 16
    cfg = BakedSelfCriticConfig(d_model=d_model, lag_window=lag, critic_dim=32, steer_rank=8)
    head = BakedLaggedSelfCriticHead(cfg)
    head.eval()

    gen = torch.Generator(device="cpu").manual_seed(2704)
    g = F.normalize(torch.randn((d_model,), generator=gen), dim=-1)
    scale = math.sqrt(float(d_model))

    with torch.no_grad():
        # 1. Healthy stream -> exact 0.0 identity
        head.set_goal(g, reset_buffer=True)
        for _ in range(10):
            rnd = torch.randn((d_model,), generator=gen)
            rnd = F.normalize(rnd - (rnd @ g) * g, dim=-1)
            h_ok = F.normalize(0.86 * g + 0.51 * rnd, dim=-1) * scale
            out = head(h_ok)
            assert out.alpha == 0.0
            assert out.steered is False
            assert out.rewind_flag is False
            assert out.max_perturbation == 0.0
            assert torch.equal(out.h_steered, h_ok)

        # 2. Exact antipodal drift (-g) -> antipodal safeguard rotates smoothly toward +g!
        h_anti = -g * scale
        out_anti = head(h_anti, return_skew=True)
        assert out_anti.steered is True
        assert out_anti.drift_score > cfg.drift_threshold
        assert out_anti.goal_cosine_after > out_anti.goal_cosine_before + 0.30
        assert out_anti.norm_error < 1e-5
        orth = verify_spin8_rotor_orthogonality(
            materialize_spin8_cayley_rotors(out_anti.skew_tensor, out_anti.alpha), atol=1e-5
        )
        assert orth["is_orthogonal"] is True

        # 3. Period-3 cyclic latent loop (A -> B -> C -> A -> B -> C) caught within <= 1 lag window!
        head.set_goal(g, reset_buffer=True)
        cyc = []
        for _ in range(3):
            rnd = torch.randn((d_model,), generator=gen)
            rnd = F.normalize(rnd - (rnd @ g) * g, dim=-1)
            cyc.append(F.normalize(0.75 * g + 0.66 * rnd, dim=-1) * scale)

        loop_caught = False
        for step_i in range(lag):
            target = cyc[step_i % 3]
            h_cyc = target + torch.randn((d_model,), generator=gen) * (0.01 * scale)
            out_cyc = head(h_cyc)
            if out_cyc.loop_score >= cfg.loop_threshold and out_cyc.steered:
                loop_caught = True
                cos_before = float(F.cosine_similarity(h_cyc.unsqueeze(0), target.unsqueeze(0)).item())
                cos_after = float(F.cosine_similarity(out_cyc.h_steered.unsqueeze(0), target.unsqueeze(0)).item())
                assert cos_before - cos_after > 0.15
                assert out_cyc.norm_error < 1e-5
                break
        assert loop_caught is True, "Period-3 latent loop was not detected within 1 lag window!"

        # 4. Instability ("getting dumb"): sudden 6x norm spike AND 1-channel entropy collapse -> rewind_flag!
        head.set_goal(g, reset_buffer=True)
        for _ in range(6):
            rnd = torch.randn((d_model,), generator=gen)
            rnd = F.normalize(rnd - (rnd @ g) * g, dim=-1)
            head(F.normalize(0.85 * g + 0.52 * rnd, dim=-1) * scale)

        # 4a. Sudden 6x norm jump (below max_input_abs=1000, so evaluated by instability detector)
        h_spike = F.normalize(0.80 * g + 0.60 * cyc[0] / scale, dim=-1) * (6.0 * scale)
        out_spike = head(h_spike, update_buffer=False)
        assert out_spike.rejected is False
        assert out_spike.instability_score > 0.80
        assert out_spike.rewind_flag is True
        assert out_spike.steered is True
        assert out_spike.norm_error < 1e-4

        # 4b. Representation entropy collapse onto 1 channel
        h_collapse = torch.zeros((d_model,), dtype=torch.float32)
        h_collapse[0] = scale
        out_col = head(h_collapse, update_buffer=False)
        assert out_col.rejected is False
        assert out_col.instability_score > 0.80
        assert out_col.rewind_flag is True


# =============================================================================
# 4. End-to-End Differentiable Training (`train_baked_self_critic_step`)
# =============================================================================


def test_end_to_end_differentiable_training_collapses_loss_with_finite_grads() -> None:
    """Verify full autograd backprop, finite gradients on all parameters, and real loss collapse."""
    cfg = BakedSelfCriticConfig(d_model=128, lag_window=12, critic_dim=32, steer_rank=8)
    head = BakedLaggedSelfCriticHead(cfg)
    opt = torch.optim.AdamW(head.parameters(), lr=4e-3, weight_decay=1e-4)

    batch = generate_self_critic_training_batch(batch_size=16, lag_window=12, d_model=128, seed=2705)
    m0 = train_baked_self_critic_step(head, opt, batch, step_phase=0.5)
    assert m0.all_grads_finite is True
    assert m0.nonzero_grad_params == m0.total_trainable_params
    assert m0.total_trainable_params >= 9
    json.dumps(m0.to_dict(), allow_nan=False)

    last = m0
    for i in range(1, 30):
        last = train_baked_self_critic_step(head, opt, batch, step_phase=0.5 + 0.1 * float(i))
        assert last.all_grads_finite is True

    assert last.total_loss < m0.total_loss * 0.80, f"Loss did not collapse enough: {m0.total_loss} -> {last.total_loss}"
    assert last.drift_loss < m0.drift_loss
    assert last.loop_loss < m0.loop_loss


# =============================================================================
# 5. Real `E8` Compression (`< 512 KB` at Full `d_model = 2048`) & Live Reload
# =============================================================================


def test_e8_export_under_512kb_all_modes_safetensors_and_live_reload_parity(tmp_path: Path) -> None:
    """Verify `< 512 KB` (`< 0.5 MB`) E8 weights at full `d_model = 2048` + `.safetensors` + reload parity."""
    # 1. Full production d_model=2048 across all 3 HELIX E8 modes
    prod_head = BakedLaggedSelfCriticHead(BakedSelfCriticConfig(d_model=2048, lag_window=24))
    prod_head.eval()
    mode_cos_floors = {"e8_2bit": 0.93, "e8_1p6bit": 0.88, "e8_1bit": 0.80}
    for mode, cos_floor in mode_cos_floors.items():
        out_file = tmp_path / f"baked_critic_2048_{mode}.safetensors"
        bundle = export_e8_baked_critic(prod_head, mode=mode, output_path=out_file)
        assert bundle.passes_512kb_budget is True
        assert bundle.total_compressed_bytes < MAX_COMPRESSED_BYTES, (
            f"Mode {mode} exceeded 512 KB: {bundle.total_compressed_bytes} B"
        )
        assert out_file.exists()
        assert out_file.stat().st_size < MAX_COMPRESSED_BYTES
        assert bundle.mean_weight_cosine > cos_floor
        json.dumps(bundle.summary(), allow_nan=False)

    # 2. Functional reload parity on trained d_model=256 head
    cfg = BakedSelfCriticConfig(d_model=256, lag_window=16, e8_mode="e8_2bit")
    head = BakedLaggedSelfCriticHead(cfg)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    batch = generate_self_critic_training_batch(batch_size=16, lag_window=16, d_model=256, seed=2706)
    for step_i in range(10):
        train_baked_self_critic_step(head, opt, batch, step_phase=0.5 + 0.1 * float(step_i))
    head.eval()

    bundle_256 = export_e8_baked_critic(head, mode="e8_2bit", output_path=tmp_path / "critic_256.pt")
    assert bundle_256.passes_512kb_budget is True
    reloaded = load_e8_baked_critic(bundle_256)
    assert isinstance(reloaded, nn.Module)

    gen = torch.Generator(device="cpu").manual_seed(2709)
    g = F.normalize(torch.randn((256,), generator=gen), dim=-1)
    orth = torch.randn((256,), generator=gen)
    orth = F.normalize(orth - (orth @ g) * g, dim=-1)
    scale = math.sqrt(256.0)

    reloaded.set_goal(g, reset_buffer=True)
    with torch.no_grad():
        # Healthy identity preserved after E8 compression
        for _ in range(6):
            rnd = torch.randn((256,), generator=gen)
            rnd = F.normalize(rnd - (rnd @ g) * g, dim=-1)
            h_ok = F.normalize(0.86 * g + 0.51 * rnd, dim=-1) * scale
            out_ok = reloaded(h_ok)
            assert out_ok.alpha == 0.0
            assert out_ok.max_perturbation == 0.0

        # Drifting steering preserved after E8 compression across sustained drift steps
        lifts = []
        for _ in range(4):
            h_dr = F.normalize(-0.20 * g + 0.98 * orth, dim=-1) * scale
            out_dr = reloaded(h_dr)
            assert out_dr.steered is True
            assert out_dr.norm_error < 1e-5
            lifts.append(out_dr.goal_cosine_after - out_dr.goal_cosine_before)
        assert max(lifts) >= 0.30
        assert sum(lifts) / len(lifts) >= 0.30

    st = reloaded.status()
    assert st["version"] == VERSION
    assert st["passes_512kb_budget"] is True
    json.dumps(st, allow_nan=False)


# =============================================================================
# 6. Fail-Closed Negative Controls & Config Validation
# =============================================================================


def test_fail_closed_negative_controls_and_config_validation() -> None:
    """NaN/Inf states, zero-norm goals, and norm explosions must never corrupt residual or ring buffer."""
    cfg = BakedSelfCriticConfig(d_model=64, lag_window=8, critic_dim=16, steer_rank=4)
    head = BakedLaggedSelfCriticHead(cfg)
    head.eval()

    # Goal not set yet -> rejected cleanly without crashing
    h_valid = torch.ones((64,), dtype=torch.float32)
    out_no_goal = head(h_valid)
    assert out_no_goal.rejected is True
    assert out_no_goal.rejection_reason == "goal_not_set"
    assert torch.equal(out_no_goal.h_steered, h_valid)

    # Zero-norm & NaN set_goal rejected fail-closed
    with pytest.raises(ValueError):
        head.set_goal(torch.zeros((64,)))
    with pytest.raises(ValueError):
        head.set_goal(torch.full((64,), float("nan")))

    # Set valid goal and seed 1 clean state
    g = F.normalize(torch.arange(1, 65, dtype=torch.float32), dim=-1)
    assert head.set_goal(g) is True
    assert head.set_goal(torch.zeros((64,)), strict=False) is False  # does not wipe prior valid goal
    assert head._goal_set is True

    h_seed = g * 8.0
    head(h_seed)
    buf_snap = head._ring_buf.clone()
    fill_snap = head._ring_fill

    # NaN hidden state
    h_nan = h_seed.clone()
    h_nan[3] = float("nan")
    out_nan = head(h_nan)
    assert out_nan.rejected is True and out_nan.rewind_flag is True and out_nan.alpha == 0.0
    assert out_nan.h_steered is h_nan
    assert head._ring_fill == fill_snap and torch.equal(head._ring_buf, buf_snap)
    with pytest.raises(ValueError):
        head(h_nan, raise_on_invalid=True)

    # Inf hidden state
    h_inf = h_seed.clone()
    h_inf[5] = float("inf")
    out_inf = head(h_inf)
    assert out_inf.rejected is True and out_inf.rewind_flag is True and out_inf.alpha == 0.0
    assert torch.equal(head._ring_buf, buf_snap)

    # Zero-norm inline goal
    out_zg = head(h_seed, goal=torch.zeros((64,)))
    assert out_zg.rejected is True and out_zg.rejection_reason == "zero_norm_goal" and out_zg.alpha == 0.0
    assert torch.equal(out_zg.h_steered, h_seed)
    assert torch.equal(head._ring_buf, buf_snap)

    # Adversarial norm explosion
    h_exp = h_seed * 1e5
    out_exp = head(h_exp)
    assert out_exp.rejected is True and out_exp.rewind_flag is True and out_exp.alpha == 0.0
    assert torch.equal(out_exp.h_steered, h_exp)
    assert torch.equal(head._ring_buf, buf_snap)

    # Config fail-closed bounds
    with pytest.raises(ValueError):
        BakedSelfCriticConfig(d_model=70)  # not multiple of 8
    with pytest.raises(ValueError):
        BakedSelfCriticConfig(drift_threshold=float("nan"))
    with pytest.raises(ValueError):
        BakedSelfCriticConfig(e8_mode="invalid_mode")
    with pytest.raises(ValueError):
        BakedSelfCriticConfig(lag_window=2)


# =============================================================================
# 7. Falsifiable End-to-End Benchmark (All 5 Wave 27B Gates)
# =============================================================================


def test_falsifiable_benchmark_all_five_gates_pass() -> None:
    """Run full Wave 27B CPU benchmark verifying all 5 gates and strict finite JSON output."""
    rep = benchmark_baked_lagged_self_critic(
        d_model=256,
        production_d_model=2048,
        lag_window=16,
        e8_mode="e8_2bit",
        train_steps=20,
        seed=2707,
    )
    json.dumps(rep, allow_nan=False)

    assert rep["all_gates_passed"] is True, f"Benchmark gate failed: {json.dumps(rep, indent=2)}"
    assert rep["training"]["loss_collapsed"] is True
    assert rep["training"]["all_grads_finite"] is True
    assert rep["gate1_healthy_identity"]["max_perturbation"] == 0.0
    assert rep["gate1_healthy_identity"]["max_alpha"] == 0.0
    assert rep["gate1_healthy_identity"]["mean_cpu_forward_ms"] < 0.5
    assert rep["gate2_drift_steering"]["mean_goal_cosine_lift"] >= 0.30
    assert rep["gate2_drift_steering"]["max_norm_error"] < 1e-5
    assert rep["gate2_drift_steering"]["max_orthogonality_error"] < 1e-5
    assert rep["gate3_latent_loop_break"]["detection_rate"] == 1.0
    assert rep["gate3_latent_loop_break"]["max_detection_lag_steps"] <= 16
    assert rep["gate4_e8_footprint_and_latency"]["production_2048_e8_bytes"] < MAX_COMPRESSED_BYTES
    assert rep["gate4_e8_footprint_and_latency"]["production_2048_mean_cpu_ms"] < 0.5
    assert rep["gate5_fail_closed"]["passed"] is True
