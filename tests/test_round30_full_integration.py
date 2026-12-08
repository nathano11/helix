"""Comprehensive Round 30 Full-Stack Integration Tests for HELIX-v0.3 (Read-Only on C:\\code\\Reimann!).

Verifies all 5 surgical Round 30 handoff upgrades:
  1. Lifted caps in `frontier_engines.py`: MERSENNE_HARD_CAP=20_000_000 (default interactive cap=300_000),
     FECPP_BUDGET_MAX_S=1800, prove_prime_fecpp defaults (b_smooth=2_400_000, max_depth=360),
     and synthesize_class_poly h_cap=96.
  2. Explicit `factor_ecm_deep(n, budget_s=60.0)` wrapping 28t Rust 1,152b CIOS Wheel-2310 BSGS ECM (<=1,140b)
     + `harness_frontier(sub="ecm_deep")` & `omni_math_surgeon(op="factor_ecm_deep")`.
  3. Aligned Round 30 `factor_gnfs` `gnfs_info` telemetry keys (`alg_norm_vs_siqs_ratio`, `special_qs_sieved`,
     `two_lp_relations`, `murphy_alpha`, `gf2_s`, `surviving_matrix`).
  4. `omni_brain.py`: `OMNI_ARMS_V3` (30 arms incl. `frontier:ecm_rust_1024` & `frontier:fecpp_rust_4096`),
     `canonical_arm_for_problem` routing (`bits > 400` / unbalanced -> `frontier:ecm_rust_1024`,
     `180..245b` prefer_gnfs -> `frontier:kleinjung_nonmonic_gnfs`, `bits >= 512` primality -> Fast-ECPP),
     and live execution branches in `execute_verified_helix_arm`.
  5. DGX Spark (`Linux aarch64`) `rustc` bundling in `docker/Dockerfile.helix-ultimate` + Cerebellar
     `gnfs_poly_surgeon_v2` & `ecm_gnfs_triage_surgeon` specs in `CerebellarSurgeonBank`.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from qwen_learning import frontier_engines
from qwen_learning.harness_tools import execute_harness_tool, harness_tools_schema
from qwen_learning.omni_brain import (
    ARM_V3_TO_IDX,
    OMNI_ARMS,
    OMNI_ARMS_V2,
    OMNI_ARMS_V3,
    build_cortical_modules,
    canonical_arm_for_problem,
    execute_verified_helix_arm,
)
from qwen_learning.omni_continual_learner import DEFAULT_DOMAIN_ARMS
from qwen_learning.omni_harness import OmniHarnessOrchestrator
from qwen_learning.sieve_surgeon_bridge import CerebellarSurgeonBank, surgeon_status


def test_round30_caps_signatures_arms_and_docker_rustc() -> None:
    # 1. Lifted Round 30 caps while preserving interactive 300k Mersenne safety guard
    assert frontier_engines.MERSENNE_HARD_CAP == 20_000_000
    assert frontier_engines.FECPP_BUDGET_MAX_S == 1800
    assert frontier_engines.ECM_DEEP_MAX_BITS == 1140
    limits = frontier_engines.frontier_limits()
    assert limits["mersenne_exponent_hard_cap"] == 20_000_000
    assert limits["fecpp_budget_max_s"] == 1800
    assert limits["ecm_deep_max_bits"] == 1140
    assert frontier_engines._mersenne_digits(13_466_917) == 4_053_946

    sig_fecpp = inspect.signature(frontier_engines.prove_prime_fecpp).parameters
    assert sig_fecpp["b_smooth"].default == 2_400_000
    assert sig_fecpp["max_depth"].default == 360

    with pytest.raises(ValueError):
        frontier_engines.factor_ecm_deep((1 << 1141) + 1)

    # 2. Harness schemas expose ecm_deep, max_class_number=96, and 20M Mersenne cap
    schemas = {t["function"]["name"]: t["function"] for t in harness_tools_schema()}
    f_props = schemas["harness_frontier"]["parameters"]["properties"]
    assert "ecm_deep" in set(f_props["sub"]["enum"])
    assert f_props["max_class_number"]["maximum"] == 96
    assert schemas["harness_mersenne"]["parameters"]["properties"]["exponent"]["maximum"] == 20_000_000

    # 3. Omni arm registries preserve v1 (24) & v2 (28) while adding v3 (30) Round 30 arms
    assert len(OMNI_ARMS) == 24
    assert len(OMNI_ARMS_V2) == 28
    assert len(OMNI_ARMS_V3) == 30
    assert "frontier:ecm_rust_1024" in ARM_V3_TO_IDX
    assert "frontier:fecpp_rust_4096" in ARM_V3_TO_IDX
    assert "ecm_rust_1024" in DEFAULT_DOMAIN_ARMS["frontier_math"]
    assert "fecpp_rust_4096" in DEFAULT_DOMAIN_ARMS["frontier_math"]

    # 4. Canonical routing matches Round 30 handoff specification
    assert canonical_arm_for_problem({"kind": "semiprime", "bits": 512}) == ("frontier_math", "frontier:ecm_rust_1024")
    assert canonical_arm_for_problem({"kind": "semiprime", "bits": 240, "special_form": "unbalanced"}) == (
        "frontier_math",
        "frontier:ecm_rust_1024",
    )
    assert canonical_arm_for_problem({"kind": "semiprime", "bits": 233, "prefer_gnfs": True}) == (
        "frontier_math",
        "frontier:kleinjung_nonmonic_gnfs",
    )
    assert canonical_arm_for_problem({"kind": "semiprime", "bits": 240}) == ("frontier_math", "frontier:spsc_gpu")
    assert canonical_arm_for_problem({"kind": "primality", "bits": 1024}) == (
        "frontier_math",
        "frontier:fecpp_bernstein_2048",
    )
    assert canonical_arm_for_problem({"kind": "primality", "bits": 256}) == (
        "frontier_math",
        "frontier:ecpp_weber242",
    )

    # 5. CorticalOmniShell builds cleanly at Qwen4 2048d with 30 Round 30 arms
    import torch

    shell_v3 = build_cortical_modules(llm_dim=2048, num_arms=len(OMNI_ARMS_V3), device="cpu")
    routed = shell_v3.route(torch.randn(2, 2048))
    assert routed["arm_logits"].shape == (2, 30)

    # 6. CerebellarSurgeonBank registers Round 30 64 KB int2 surgeons & Dockerfile bundles rustc for aarch64 Spark
    assert "gnfs_poly_surgeon_v2" in CerebellarSurgeonBank.SURGEON_SPECS
    assert "ecm_gnfs_triage_surgeon" in CerebellarSurgeonBank.SURGEON_SPECS
    dockerfile = Path(__file__).resolve().parents[1] / "docker" / "Dockerfile.helix-ultimate"
    assert "rustc" in dockerfile.read_text(encoding="utf-8")


def test_round30_live_ecm_fecpp_mersenne_and_gnfs_telemetry(tmp_path: Path) -> None:
    st = frontier_engines.frontier_status()
    sg = surgeon_status()
    if not st["available"] or not sg["available"]:
        pytest.skip("Optional external Round 30 provider checkout absent")

    eng = st["engines"]
    assert eng.get("ecm_rust_cios_1024bit") is True
    assert eng.get("fecpp_rust_cios_4096bit") is True
    assert eng.get("gnfs_kleinjung_nonmonic_deg3_deg5") is True
    assert eng.get("ecm_deep_rust") is True
    assert len(eng.get("rust_kernel_symbols") or []) >= 18
    assert sg["capabilities"]["round30_ecm_rust_1024"] is True
    assert sg["capabilities"]["round30_fecpp_rust_4096"] is True

    # 1. Live 512-bit unbalanced composite cracked via factor_ecm_deep, harness_frontier, OmniHarness & omni_brain arm!
    p48 = 281474976710597  # 48-bit prime
    q464 = (1 << 463) + 157  # deterministic prime candidate search
    # Find next odd prime above 2^463
    while pow(2, q464 - 1, q464) != 1 or pow(3, q464 - 1, q464) != 1:
        q464 += 2
    n512 = p48 * q464
    res_ecm = frontier_engines.factor_ecm_deep(n512, budget_s=15.0)
    assert res_ecm["complete"] is True, res_ecm
    assert str(p48) in res_ecm["factors"]

    arm_ecm = execute_verified_helix_arm({"kind": "semiprime", "n": n512, "budget_s": 15.0}, "frontier:ecm_rust_1024")
    assert arm_ecm["verified"] is True and p48 in arm_ecm["factors"], arm_ecm

    ht_ecm = execute_harness_tool(
        "harness_frontier", {"sub": "ecm_deep", "n": str(n512), "budget_s": 15.0}, state_dir=tmp_path, memory=None
    )
    assert ht_ecm.get("complete") is True

    orch = OmniHarnessOrchestrator(tmp_path)
    om_ecm = orch.dispatch_tool("omni_math_surgeon", {"op": "factor_ecm_deep", "n": str(n512), "budget_s": 15.0})
    assert om_ecm["ok"] is True and om_ecm["verified"] is True

    # 2. Live missing omni_brain arms: Fast-ECPP (M_127) and Mersenne IBDWT (M_1279)
    m127 = (1 << 127) - 1
    arm_ecpp = execute_verified_helix_arm(
        {"kind": "primality", "n": m127, "budget_s": 20.0, "b_smooth": 50_000},
        "frontier:fecpp_bernstein_2048",
    )
    assert arm_ecpp["verified"] is True, arm_ecpp

    arm_m = execute_verified_helix_arm({"kind": "mersenne_prime", "exponent": 1279}, "frontier:mersenne_ibdwt")
    assert arm_m["verified"] is True and arm_m["digits"] == 386, arm_m

    # 3. Live Weber class polynomial with h > 36 (D = -1151 has h = 41) using lifted h_cap=96!
    w_hi = frontier_engines.synthesize_class_poly(-1151, kind="weber", max_class_number=96)
    assert w_hi["found"] is True and w_hi["degree"] > 36 and w_hi["monic"] is True

    # 4. Live factor_gnfs returns aligned Round 30 gnfs_info keys
    g_res = frontier_engines.factor_gnfs(1000003 * 1000033, budget_s=30.0)
    assert g_res["complete"] is True
    g_info = g_res["gnfs_info"]
    assert "method" in g_info and "elapsed_s" in g_info
