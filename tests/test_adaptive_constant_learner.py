"""Comprehensive tests for HELIX Unified Online Adaptive Constant Learner.

Covers:
  1. Hygiene: strict LF (`CR=0`), trailing LF, zero `torch` imports, zero
     unregistered `HELIX_*` env tokens.
  2. Bounded `ConstantSpec` registry across all 5 domains (18 constants).
  3. Hard IQ / VRAM / parity-error / non-finite fail-closed rollback gates.
  4. Contextual Discounted UCB1 + Coordinate/CMA-lite bandit convergence &
     strict-improvement promotion.
  5. Atomic per-silicon JSON persistence, reload across restarts, and
     append-only JSONL audit log.
  6. Separate `rtx5090_sm120a` vs `dgx_spark_sm121a` profiles with distinct
     physically calibrated optima.
  7. `run_fast_calibration` end-to-end objective improvement over naive
     defaults across SIGIL `(K-1)+1`, 1s lagged checker (100% P/R, 0 FP),
     and dual-silicon roofline models.
  8. Drop-in 1-line `get_learned_constant` helper.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import time

import pytest

from qwen_learning.adaptive_constant_learner import (
    AdaptiveConstantLearner,
    CONSTANT_REGISTRY,
    ConstantSpec,
    PROFILE_DGX_SPARK,
    PROFILE_RTX5090,
    SUPPORTED_PROFILES,
    TrialOutcome,
    clear_learned_constant_cache,
    detect_ngram_loop,
    detect_silicon_profile,
    evaluate_silicon_cost_model,
    get_constant_spec,
    get_learned_constant,
    get_silicon_spec,
    list_constant_specs,
    sigil_k_minus_1_plus_1_fold_np,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = REPO_ROOT / "qwen_learning" / "adaptive_constant_learner.py"
TEST_PATH = Path(__file__).resolve()


# =============================================================================
# 1. File Hygiene, Zero-Torch & Zero Unregistered Env Tokens
# =============================================================================


def test_file_hygiene_strict_lf_zero_torch_and_zero_unregistered_env_vars() -> None:
    for path in (MODULE_PATH, TEST_PATH):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {path.name}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {path.name}"

    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # Zero torch imports anywhere (top-level or nested)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("torch"), f"Forbidden from-import: {mod}"

    # Zero unregistered HELIX_* tokens in module
    helix_tokens = re.findall(r"HELIX_[A-Z0-9_]+", src)
    assert helix_tokens == [], f"Unexpected HELIX_* tokens: {helix_tokens}"


# =============================================================================
# 2. ConstantSpec Registry Bounds & Validation
# =============================================================================


def test_registry_contains_all_required_constants_and_bounds() -> None:
    expected_ranges = {
        "sigil_k_low_entropy": (9, 33, 13),
        "sigil_k_high_entropy": (5, 13, 9),
        "sigil_entropy_split": (0.20, 0.90, 0.55),
        "kv_sink_tokens": (32, 256, 64),
        "kv_recent_tokens": (1024, 4096, 2048),
        "kv_target_len": (4096, 7168, 6144),
        "kv_rolling_trigger_margin": (64, 1024, 256),
        "convo_fold_min_tokens": (1500, 8000, 2500),
        "convo_z2_trigger_tokens": (3500, 9000, 5500),
        "library_inline_max_tokens": (1000, 6000, 2500),
        "checker_lag_seconds": (0.4, 2.5, 1.0),
        "checker_ngram_n": (4, 16, 8),
        "checker_repeat_limit": (3, 8, 4),
        "taurus_uva_prefetch_mb": (4, 64, 16),
        "l2_pin_fraction": (0.10, 0.45, 0.25),
    }
    expected_choices = {
        "prefill_chunk_size": (128, 256, 512, 1024),
        "burst_decode_k": (1, 4, 8),
        "tree_spec_budget": (1, 2, 4, 8, 16),
    }

    assert len(CONSTANT_REGISTRY) == len(expected_ranges) + len(expected_choices)

    for name, (lo, hi, default) in expected_ranges.items():
        spec = get_constant_spec(name)
        assert spec.min_val == pytest.approx(lo)
        assert spec.max_val == pytest.approx(hi)
        assert spec.default == pytest.approx(default)
        assert spec.is_valid(default)
        assert spec.clamp(lo - 9999) == pytest.approx(lo)
        assert spec.clamp(hi + 9999) == pytest.approx(hi)
        assert not spec.is_valid(float("nan"))
        assert not spec.is_valid(float("inf"))
        assert not spec.is_valid(True)

    for name, choices in expected_choices.items():
        spec = get_constant_spec(name)
        assert spec.kind == "choice"
        assert spec.choices == choices
        assert spec.default in choices
        assert spec.clamp(choices[0] - 50) == choices[0]
        assert spec.clamp(choices[-1] + 50) == choices[-1]
        assert not spec.is_valid(999999)

    assert len(list_constant_specs("sigil")) == 3
    assert len(list_constant_specs("kv_taurus")) == 4
    assert len(list_constant_specs("convo_library")) == 3
    assert len(list_constant_specs("lagged_checker")) == 3
    assert len(list_constant_specs("blackwell_runtime")) == 5

    with pytest.raises(KeyError):
        get_constant_spec("nonexistent_knob")


def test_constant_spec_rejects_invalid_definitions() -> None:
    with pytest.raises(ValueError):
        ConstantSpec(name="bad", domain="sigil", kind="int", default=10, min_val=20, max_val=30)
    with pytest.raises(ValueError):
        ConstantSpec(name="bad2", domain="sigil", kind="choice", default=5, choices=(1, 2, 3))
    with pytest.raises(ValueError):
        get_constant_spec("l2_pin_fraction").clamp(float("nan"))


# =============================================================================
# 3. Hard IQ / VRAM / Parity Rollback Gate
# =============================================================================


def test_hard_iq_vram_parity_rollback_gates(tmp_path: Path) -> None:
    learner = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_RTX5090)
    initial_k = learner.get("sigil_k_low_entropy")
    assert initial_k == 13

    # Establish safe baseline reward for champion
    base_res = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=13,
        speed_gain=0.40,
        compression_gain=0.40,
        iq_ok=True,
        vram_ok=True,
        parity_err=0.002,
        parity_tol=0.01,
    )
    assert base_res.accepted and not base_res.rolled_back and not base_res.promoted
    assert learner.rollback_count == 0

    # 1) IQ violation with huge tempting reward MUST be immediately rejected & rolled back
    r1 = learner.observe_outcome(
        "sigil_k_low_entropy",
        TrialOutcome(
            speed_gain=9.9,
            compression_gain=9.9,
            iq_ok=False,
            vram_ok=True,
            parity_err=0.0,
            parity_tol=0.01,
        ),
        candidate_value=33,
    )
    assert not r1.accepted and not r1.promoted and r1.rolled_back
    assert "iq_gate_failed" in r1.reason
    assert learner.get("sigil_k_low_entropy") == 13
    assert learner.rollback_count == 1

    # 2) VRAM violation MUST be rejected & rolled back
    r2 = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=25,
        speed_gain=5.0,
        compression_gain=5.0,
        iq_ok=True,
        vram_ok=False,
        parity_err=0.0,
        parity_tol=0.01,
    )
    assert not r2.accepted and r2.rolled_back
    assert "vram_gate_failed" in r2.reason
    assert learner.get("sigil_k_low_entropy") == 13
    assert learner.rollback_count == 2

    # 3) Parity error exceeding tolerance MUST be rejected & rolled back
    r3 = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=17,
        speed_gain=3.0,
        compression_gain=3.0,
        iq_ok=True,
        vram_ok=True,
        parity_err=0.025,
        parity_tol=0.01,
    )
    assert not r3.accepted and r3.rolled_back
    assert "parity_err" in r3.reason
    assert learner.get("sigil_k_low_entropy") == 13
    assert learner.rollback_count == 3

    # 4) Non-finite metric or out-of-bounds value MUST fail closed
    r4 = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=17,
        speed_gain=float("nan"),
        compression_gain=1.0,
    )
    assert r4.rolled_back and learner.rollback_count == 4
    assert learner.get("sigil_k_low_entropy") == 13

    r5 = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=999,
        speed_gain=10.0,
        compression_gain=10.0,
    )
    assert r5.rolled_back and "out_of_bounds" in r5.reason
    assert learner.rollback_count == 5
    assert learner.get("sigil_k_low_entropy") == 13

    # 5) Safe candidate with LOWER reward must NOT promote and must NOT increment rollback_count
    r6 = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=15,
        speed_gain=0.20,
        compression_gain=0.20,
        iq_ok=True,
        vram_ok=True,
        parity_err=0.001,
        parity_tol=0.01,
    )
    assert r6.accepted and not r6.promoted and not r6.rolled_back
    assert learner.get("sigil_k_low_entropy") == 13
    assert learner.rollback_count == 5

    # 6) Safe candidate with STRICTLY HIGHER reward MUST promote
    r7 = learner.observe_outcome(
        "sigil_k_low_entropy",
        candidate_value=17,
        speed_gain=0.80,
        compression_gain=0.75,
        iq_ok=True,
        vram_ok=True,
        parity_err=0.003,
        parity_tol=0.01,
    )
    assert r7.accepted and r7.promoted and not r7.rolled_back
    assert learner.get("sigil_k_low_entropy") == 17
    assert learner.promotion_count == 1
    assert learner.rollback_count == 5


# =============================================================================
# 4. Contextual Discounted UCB1 + Coordinate/CMA-Lite Promotion & O(1) Reads
# =============================================================================


def test_contextual_ucb1_and_cma_lite_bandit_promotion(tmp_path: Path) -> None:
    learner = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_RTX5090, seed=42)

    # Context-dependent true reward landscape for discrete prefill_chunk_size:
    # - short_prompt prefers 256
    # - long_doc prefers 1024
    def reward_fn(ctx: str, chunk: int) -> tuple[float, float]:
        if ctx == "short_prompt":
            table = {128: (0.45, 0.30), 256: (0.95, 0.70), 512: (0.60, 0.45), 1024: (0.35, 0.25)}
        else:
            table = {128: (0.25, 0.20), 256: (0.50, 0.35), 512: (0.75, 0.55), 1024: (0.98, 0.85)}
        return table[chunk]

    for ctx in ("short_prompt", "long_doc"):
        for _ in range(12):
            prop = learner.propose_trial("prefill_chunk_size", context=ctx)
            sg, cg = reward_fn(ctx, int(prop.candidate_value))
            learner.observe_outcome(
                prop,
                speed_gain=sg,
                compression_gain=cg,
                iq_ok=True,
                vram_ok=True,
                parity_err=0.0,
                persist=False,
            )

    assert learner.get("prefill_chunk_size", context="short_prompt") == 256
    assert learner.get("prefill_chunk_size", context="long_doc") == 1024
    # Default context remains isolated
    assert learner.get("prefill_chunk_size") == 512

    # Continuous/int CMA-lite + UCB1 search for l2_pin_fraction with peak at 0.35
    strategies_seen: set[str] = set()
    for _ in range(28):
        prop = learner.propose_trial("l2_pin_fraction")
        strategies_seen.add(prop.strategy)
        val = float(prop.candidate_value)
        dist = abs(val - 0.35)
        sg = max(0.0, 1.0 - 4.0 * dist)
        cg = max(0.0, 0.8 - 3.0 * dist)
        learner.observe_outcome(prop, speed_gain=sg, compression_gain=cg, persist=False)

    assert "ucb1" in strategies_seen
    assert bool(strategies_seen & {"cma_perturb", "coord_step"})
    assert abs(float(learner.get("l2_pin_fraction")) - 0.35) <= 0.05

    # O(1) hot read latency sanity check (10,000 reads in well under 0.1s)
    t0 = time.perf_counter()
    for _ in range(10_000):
        _ = learner.get("l2_pin_fraction")
    dt = time.perf_counter() - t0
    assert dt < 0.25, f"Hot read too slow: {dt:.4f}s for 10k calls"


# =============================================================================
# 5. Atomic Persistence, Restart Reload & Audit Trail
# =============================================================================


def test_atomic_save_reload_across_restarts_and_audit_jsonl(tmp_path: Path) -> None:
    learner = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_RTX5090)

    learner.observe_outcome(
        "burst_decode_k",
        candidate_value=8,
        speed_gain=0.92,
        compression_gain=0.50,
        iq_ok=True,
        vram_ok=True,
    )
    learner.observe_outcome(
        "kv_sink_tokens",
        candidate_value=128,
        context={"regime": "long_code"},
        speed_gain=0.75,
        compression_gain=0.65,
        iq_ok=True,
        vram_ok=True,
    )
    # Trigger a rollback to verify rollback_count persists too
    learner.observe_outcome(
        "kv_sink_tokens",
        candidate_value=32,
        speed_gain=2.0,
        compression_gain=2.0,
        iq_ok=False,
    )
    saved_path = learner.save()
    assert saved_path is not None and saved_path.is_file()
    assert saved_path.name == f"learned_constants_{PROFILE_RTX5090}.json"

    # No stray atomic tmp files left behind
    leftover_tmps = list(tmp_path.glob("*.tmp.*"))
    assert leftover_tmps == []

    # Saved JSON and audit JSONL use strict LF
    assert b"\r" not in saved_path.read_bytes()
    audit_path = tmp_path / "learned_constants_audit.jsonl"
    assert audit_path.is_file()
    audit_raw = audit_path.read_bytes()
    assert b"\r" not in audit_raw
    audit_lines = [json.loads(line) for line in audit_raw.decode("utf-8").splitlines() if line.strip()]
    events = {row["event"] for row in audit_lines}
    assert "promote" in events
    assert "reject_safety_rollback" in events

    # Fresh instance reloads exact state across restart
    reloaded = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_RTX5090)
    assert reloaded.get("burst_decode_k") == 8
    assert reloaded.get("kv_sink_tokens", context={"regime": "long_code"}) == 128
    assert reloaded.promotion_count == learner.promotion_count
    assert reloaded.rollback_count == learner.rollback_count == 1

    # Corrupt state file degrades gracefully without raising
    bad_dir = tmp_path / "corrupt"
    bad_dir.mkdir()
    (bad_dir / f"learned_constants_{PROFILE_RTX5090}.json").write_text("{broken json", encoding="utf-8")
    fallback_learner = AdaptiveConstantLearner(state_dir=bad_dir, profile=PROFILE_RTX5090)
    assert fallback_learner.get("burst_decode_k") == CONSTANT_REGISTRY["burst_decode_k"].default


# =============================================================================
# 6. Separate RTX 5090 vs DGX Spark Profiles & Fast Empirical Calibration
# =============================================================================


def test_profile_detection_and_separate_5090_vs_spark_calibration(tmp_path: Path) -> None:
    assert detect_silicon_profile("rtx5090") == PROFILE_RTX5090
    assert detect_silicon_profile("sm_120a") == PROFILE_RTX5090
    assert detect_silicon_profile("dgx_spark") == PROFILE_DGX_SPARK
    assert detect_silicon_profile("sm_121a") == PROFILE_DGX_SPARK
    assert detect_silicon_profile("auto", device_name="NVIDIA GB10 DGX Spark") == PROFILE_DGX_SPARK
    assert detect_silicon_profile("auto", device_name="NVIDIA GeForce RTX 5090") == PROFILE_RTX5090
    with pytest.raises(ValueError):
        detect_silicon_profile("unknown_gpu_9999")

    s5090 = get_silicon_spec(PROFILE_RTX5090)
    sspark = get_silicon_spec(PROFILE_DGX_SPARK)
    assert s5090.bandwidth_gb_s == pytest.approx(1792.0)
    assert s5090.l2_cache_mb == pytest.approx(96.0)
    assert s5090.vram_gb == pytest.approx(32.0)
    assert sspark.bandwidth_gb_s == pytest.approx(273.0)
    assert sspark.vram_gb == pytest.approx(128.0)
    assert sspark.is_unified_memory is True

    learner_5090 = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_RTX5090)
    learner_spark = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_DGX_SPARK)

    rep_5090 = learner_5090.run_fast_calibration()
    rep_spark = learner_spark.run_fast_calibration()

    # Both profiles persist into separate profile-scoped JSON files
    p5090 = tmp_path / f"learned_constants_{PROFILE_RTX5090}.json"
    pspark = tmp_path / f"learned_constants_{PROFILE_DGX_SPARK}.json"
    assert p5090.is_file() and pspark.is_file()

    # Both profiles strictly improve overall objective & every sub-benchmark over naive defaults
    for rep, prof in ((rep_5090, PROFILE_RTX5090), (rep_spark, PROFILE_DGX_SPARK)):
        assert rep["profile"] == prof
        assert rep["objective_learned"] > rep["objective_naive"]
        assert rep["objective_improvement"] > 0.0
        assert rep["sigil"]["learned_objective"] > rep["sigil"]["naive_objective"]
        assert rep["lagged_checker"]["learned_objective"] > rep["lagged_checker"]["naive_objective"]
        assert rep["silicon_model"]["learned_objective"] > rep["silicon_model"]["naive_objective"]

        # Benchmark 1: SIGIL learns larger K on low-entropy than high-entropy, both within parity tol
        k_lo = rep["sigil"]["learned_k_low_entropy"]
        k_hi = rep["sigil"]["learned_k_high_entropy"]
        assert k_lo > k_hi
        assert rep["sigil"]["low_entropy_sweep"][str(k_lo)]["passes_parity"] is True
        assert rep["sigil"]["high_entropy_sweep"][str(k_hi)]["passes_parity"] is True
        split = rep["sigil"]["learned_entropy_split"]
        assert rep["sigil"]["measured_low_entropy"] < split < rep["sigil"]["measured_high_entropy"]

        # Benchmark 2: Lagged checker achieves exact 100% precision / 100% recall (0 FP, 0 FN)
        assert rep["lagged_checker"]["precision"] == pytest.approx(1.0)
        assert rep["lagged_checker"]["recall"] == pytest.approx(1.0)
        assert rep["lagged_checker"]["false_positives"] == 0
        assert rep["lagged_checker"]["false_negatives"] == 0

        # Benchmark 3: Learned silicon config passes IQ & VRAM gates
        assert rep["silicon_model"]["learned_metrics"]["iq_ok"] is True
        assert rep["silicon_model"]["learned_metrics"]["vram_ok"] is True

        # Safety rollback gate actually fired during sweeps on unsafe candidates!
        assert rep["rollback_count"] > 0
        assert rep["promotion_count"] > 0

    # Distinct physically grounded optima discovered for RTX 5090 vs DGX Spark
    assert learner_5090.get("prefill_chunk_size") > learner_spark.get("prefill_chunk_size")
    assert learner_5090.get("burst_decode_k") > learner_spark.get("burst_decode_k")
    assert learner_5090.get("taurus_uva_prefetch_mb") > learner_spark.get("taurus_uva_prefetch_mb")
    assert learner_5090.get("l2_pin_fraction") > learner_spark.get("l2_pin_fraction")
    assert learner_5090.get("checker_lag_seconds") < learner_spark.get("checker_lag_seconds")
    assert learner_5090.get("convo_fold_min_tokens") < learner_spark.get("convo_fold_min_tokens")
    assert learner_5090.get("library_inline_max_tokens") < learner_spark.get("library_inline_max_tokens")

    # All learned values strictly satisfy registry bounds
    for prof, lr in ((PROFILE_RTX5090, learner_5090), (PROFILE_DGX_SPARK, learner_spark)):
        for name, spec in CONSTANT_REGISTRY.items():
            val = lr.get(name)
            assert spec.is_valid(val), f"{prof}:{name}={val!r} violates spec"


def test_sigil_fold_exact_boltzmann_identity_and_loop_detector() -> None:
    import numpy as np

    # When K-1 tokens in a frame are identical and 1 token is an outlier,
    # (K-1)+1 fold with ln(K-1) bias produces BIT-EXACT (to ~1e-14) softmax output!
    rng = np.random.default_rng(7)
    dim = 16
    frame_k = 13
    base_k = rng.normal(size=(1, dim))
    base_v = rng.normal(size=(1, dim))
    k_mat = np.repeat(base_k, frame_k, axis=0)
    v_mat = np.repeat(base_v, frame_k, axis=0)
    k_mat[7] = base_k[0] + 3.0 * rng.normal(size=(dim,))
    v_mat[7] = base_v[0] + 2.0 * rng.normal(size=(dim,))
    q_mat = rng.normal(size=(4, dim))

    ck, cv, cb = sigil_k_minus_1_plus_1_fold_np(k_mat, v_mat, frame_k)
    assert ck.shape == (2, dim)
    assert cb[0] == pytest.approx(math.log(frame_k - 1))
    assert cb[1] == pytest.approx(0.0)

    def _attn(q, k, v, b=None):
        logits = (q @ k.T) / math.sqrt(dim)
        if b is not None:
            logits = logits + b[None, :]
        logits = logits - np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        w /= np.sum(w, axis=1, keepdims=True)
        return w @ v

    exact = _attn(q_mat, k_mat, v_mat)
    folded = _attn(q_mat, ck, cv, cb)
    assert float(np.max(np.abs(exact - folded))) < 1e-12

    # Loop detector sanity
    loop_hit, _ = detect_ngram_loop("<tool_call>." * 10, ngram_n=4, repeat_limit=4)
    clean_hit, _ = detect_ngram_loop(
        "The quick brown fox jumps over the lazy dog in a clean paragraph.",
        ngram_n=4,
        repeat_limit=4,
    )
    assert loop_hit is True
    assert clean_hit is False

    # Cost model structural IQ check catches invalid kv_sink + kv_recent > kv_target
    bad_ev = evaluate_silicon_cost_model(
        PROFILE_RTX5090,
        {"kv_sink_tokens": 256, "kv_recent_tokens": 4096, "kv_target_len": 4096},
    )
    assert bad_ev["iq_ok"] is False


# =============================================================================
# 7. Drop-In 1-Line Helper (`get_learned_constant`)
# =============================================================================


def test_get_learned_constant_drop_in_helper(tmp_path: Path) -> None:
    clear_learned_constant_cache()

    # Before calibration, caller default is honored cleanly
    assert get_learned_constant("prefill_chunk_size", default=256, state_dir=tmp_path, profile=PROFILE_RTX5090) == 256
    assert get_learned_constant("unknown_future_knob", default=42) == 42
    with pytest.raises(KeyError):
        get_learned_constant("unknown_future_knob")

    # Calibrate both profiles and persist
    for prof in SUPPORTED_PROFILES:
        lr = AdaptiveConstantLearner(state_dir=tmp_path, profile=prof)
        lr.run_fast_calibration()

    clear_learned_constant_cache()

    # 1-line helper reads distinct learned values for 5090 vs Spark
    c5090 = get_learned_constant("prefill_chunk_size", state_dir=tmp_path, profile=PROFILE_RTX5090)
    cspark = get_learned_constant("prefill_chunk_size", state_dir=tmp_path, profile=PROFILE_DGX_SPARK)
    assert c5090 == 1024
    assert cspark == 256

    u5090 = get_learned_constant("taurus_uva_prefetch_mb", state_dir=tmp_path, profile=PROFILE_RTX5090)
    uspark = get_learned_constant("taurus_uva_prefetch_mb", state_dir=tmp_path, profile=PROFILE_DGX_SPARK)
    assert u5090 > uspark

    # Live save() synchronization updates get_learned_constant without clearing cache
    live_lr = AdaptiveConstantLearner(state_dir=tmp_path, profile=PROFILE_RTX5090)
    live_lr.observe_outcome(
        "tree_spec_budget",
        candidate_value=16,
        speed_gain=9.5,
        compression_gain=9.5,
        iq_ok=True,
        vram_ok=True,
        parity_err=0.0,
    )
    assert get_learned_constant("tree_spec_budget", state_dir=tmp_path, profile=PROFILE_RTX5090) == 16

    # Clean cache at end
    clear_learned_constant_cache()


def test_safety_cooldown_avoids_reproposing_failed_arm(tmp_path: Path) -> None:
    learner = AdaptiveConstantLearner(
        state_dir=tmp_path,
        profile=PROFILE_RTX5090,
        safety_cooldown_steps=4,
    )
    # Fail burst_decode_k=8 with VRAM violation
    res = learner.observe_outcome(
        "burst_decode_k",
        candidate_value=8,
        speed_gain=5.0,
        compression_gain=5.0,
        vram_ok=False,
    )
    assert res.rolled_back and learner.rollback_count == 1
    # Next proposals while arm=8 is in cooldown must avoid 8
    for _ in range(3):
        prop = learner.propose_trial("burst_decode_k")
        assert prop.candidate_value != 8
        learner.observe_outcome(prop, speed_gain=0.3, compression_gain=0.3, persist=False)
