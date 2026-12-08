"""Comprehensive Round 29 Full-Stack Integration Tests for HELIX-v0.3 (Read-Only on C:\\code\\Reimann!).

Verifies every Round 29 bridge surface across:
  1. `qwen_learning/frontier_engines.py` (limits, status probes, prove_prime_fecpp, synthesize_class_poly,
     factor_gnfs nonmonic info, factor_spsc lp2_slack_bits & 64M RSA-118 polys cap)
  2. `qwen_learning/harness_tools.py` (`harness_frontier` subcommands: fecpp_prove, kleinjung_poly,
     siqs_advise, class_poly, exact string-int parsing for >53-bit integers)
  3. `qwen_learning/sieve_surgeon_bridge.py` (9/9 capabilities, Weber + Hilbert D=5 mod 8 synthesis,
     Kleinjung non-monic candidates, SIQS RSA-118 advisor, Fast-ECPP verification)
  4. `qwen_learning/omni_harness.py` & `omni_continual_learner.py` (omni_math_surgeon dispatch & R29 arms)
"""
from __future__ import annotations

from pathlib import Path

import pytest

from qwen_learning import frontier_engines
from qwen_learning.harness_tools import execute_harness_tool, harness_tools_schema
from qwen_learning.omni_continual_learner import DEFAULT_DOMAIN_ARMS
from qwen_learning.omni_harness import OmniHarnessOrchestrator
from qwen_learning.sieve_surgeon_bridge import (
    prove_prime_fast_ecpp,
    select_kleinjung_nonmonic_gnfs,
    select_siqs_params_surgeon,
    surgeon_status,
    synthesize_hilbert_poly_r29,
    synthesize_weber_poly_r29,
)


def test_round29_frontier_limits_and_schemas() -> None:
    limits = frontier_engines.frontier_limits()
    assert limits["spsc_max_polys_350b"] == 32_000_000
    assert limits["spsc_max_polys_380b"] == 64_000_000
    assert limits["fecpp_budget_max_s"] == 1800
    assert limits["mersenne_exponent_hard_cap"] == 20_000_000
    assert limits["ecm_deep_max_bits"] == 1140
    assert limits["spsc_budget_max_s"] == 3600

    # Bandit arms include Round 29 flagship arms
    assert "fecpp_bernstein_2048" in DEFAULT_DOMAIN_ARMS["frontier_math"]
    assert "spsc_gpu_rsa118_2lp34" in DEFAULT_DOMAIN_ARMS["frontier_math"]

    # harness_tools schema exposes all new Round 29 frontier subcommands
    schemas = {t["function"]["name"]: t["function"] for t in harness_tools_schema()}
    f_props = schemas["harness_frontier"]["parameters"]["properties"]
    subs = set(f_props["sub"]["enum"])
    for req in ("fecpp_prove", "kleinjung_poly", "siqs_advise", "class_poly"):
        assert req in subs
    assert "lp2_slack_bits" in f_props
    assert f_props["max_polys"]["maximum"] == 64_000_000


def test_round29_live_provider_engines_and_harness_dispatch(tmp_path: Path) -> None:
    st = frontier_engines.frontier_status()
    sg = surgeon_status()
    if not st["available"] or not sg["available"]:
        pytest.skip("Optional external Round 29 provider checkout absent")

    eng = st["engines"]
    for flag in (
        "kleinjung_nonmonic_gnfs",
        "fecpp_bernstein_2048",
        "yui_zagier_weber_synth",
        "hilbert_poly_synth",
        "neural_sieve_surgeon_r29",
        "spsc_lp2_slack",
    ):
        assert eng.get(flag) is True, f"Expected Round 29 flag {flag}=True"

    assert sg["capabilities"]["round29_hilbert_synth"] is True

    # 1. On-the-fly Yui-Zagier Weber (-71) & Hilbert (-59, D == 5 mod 8) synthesis via BOTH layers!
    w71 = synthesize_weber_poly_r29(-71)
    assert w71["ok"] is True and w71["class_number_degree"] == 7
    h59 = synthesize_hilbert_poly_r29(-59)
    assert h59["ok"] is True and h59["class_number_degree"] == 3 and h59["monic"] is True

    fe_w = frontier_engines.synthesize_class_poly(-71, kind="auto")
    assert fe_w["found"] is True and fe_w["kind"] == "weber" and fe_w["degree"] == 7
    fe_h = frontier_engines.synthesize_class_poly(-59, kind="auto")
    assert fe_h["found"] is True and fe_h["kind"] == "hilbert" and fe_h["degree"] == 3

    # 2. Round 29 Fast-ECPP on M_127 through frontier_engines AND harness_frontier (passing exact string!)
    m127 = (1 << 127) - 1
    fe_ecpp = frontier_engines.prove_prime_fecpp(m127, budget_s=20.0, b_smooth=50_000)
    assert fe_ecpp["proven"] is True
    assert fe_ecpp["certificate_verified"] is True
    assert fe_ecpp["steps"] >= 1

    # Dispatch through main harness_tools loop with string-encoded >53-bit integer!
    ht_class = execute_harness_tool(
        "harness_frontier", {"sub": "class_poly", "discriminant": -59}, state_dir=tmp_path, memory=None
    )
    assert ht_class["found"] is True and ht_class["degree"] == 3

    ht_fecpp = execute_harness_tool(
        "harness_frontier",
        {"sub": "fecpp_prove", "n": str(m127), "budget_s": 20.0, "b_smooth": 50_000},
        state_dir=tmp_path,
        memory=None,
    )
    assert ht_fecpp["proven"] is True and ht_fecpp["certificate_verified"] is True

    # 3. Round 29 Kleinjung non-monic candidates + RSA-118 SIQS neural advisor through OmniHarnessOrchestrator!
    n134 = ((1 << 66) + 5) * ((1 << 66) + 41)
    kl = select_kleinjung_nonmonic_gnfs(n134, degree=3, max_nonmonic_cd=400, top_k=8)
    assert kl["ok"] is True

    n390 = (1 << 389) + 12345678901234567
    adv = select_siqs_params_surgeon(n390)
    assert adv["ok"] is True and adv["advice"]["b_bound"] >= 4_000_000

    orch = OmniHarnessOrchestrator(tmp_path)
    om_h = orch.dispatch_tool("omni_math_surgeon", {"op": "synthesize_class_poly", "discriminant": -59})
    assert om_h["ok"] is True and om_h["result"]["kind"] == "hilbert"
    om_w = orch.dispatch_tool("omni_math_surgeon", {"op": "synthesize_class_poly", "discriminant": -71})
    assert om_w["ok"] is True and om_w["result"]["kind"] == "weber"
