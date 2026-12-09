"""Tests for Wave 3 Rank #3: Closed Anti-Goodharting Multi-Agent Math Discovery Loop.

Verifies:
  1. Immutable SHA-256 challenge streams (`semiprime`, `ecpp_prime`, `siqs_batch`),
     determinism, hard difficulty floor, disjoint epochs, and `frozen_eval` refusal.
  2. Proposer firewall: solver heuristics only; rejects eval moduli, split, reward,
     or certificate injection and out-of-bounds parameters.
  3. Zero-trust certificate verification across semiprimes, real Pass 10
     `HighClassHilbertECPP` (72-bit multi-link proof + forgery/replay rejection),
     and real Pass 10 `BlackwellBatchedSIQSSieve` (auto vs exact CPU ref).
  4. Merkle-chained canonical-split episode ledger + tamper detection + `frozen_eval` block.
  5. Dual-split anti-Goodharting promotion gate: requires beating incumbent on BOTH
     `val_fresh` AND `val_anchor`, enforces disjoint streams, mechanical
     `build_split_lineage_proof`, and `delta_gate` (`activated=False`).
  6. Closed end-to-end loop with Team Studio mirroring and Brier-calibrated scout voting.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from qwen_learning import frontier_episodes, math_discovery_loop as mdl, team
from qwen_learning.vendor.reimann_mpqs import is_prime


def test_1_immutable_challenge_stream_determinism_difficulty_floor_and_frozen_eval_firewall() -> None:
    s1 = mdl.deterministic_challenge_stream("seed-alpha", epoch=0, kind="semiprime", count=6, bits=40, split_filter="val")
    s2 = mdl.deterministic_challenge_stream("seed-alpha", epoch=0, kind="semiprime", count=6, bits=40, split_filter="val")
    assert s1["stream_sha256"] == s2["stream_sha256"]
    assert s1["problem_hashes"] == s2["problem_hashes"]
    assert s1["count"] == 6

    # Every challenge meets split_filter="val" and hard difficulty floor (never frozen_eval!)
    for ch in s1["challenges"]:
        assert ch["split"] == "val"
        assert frontier_episodes.split_for(ch["problem"]) == "val"
        assert ch["difficulty"]["difficulty_floor_verified"] is True
        assert ch["difficulty"]["factor_ratio"] >= 0.25

    # Epoch 1 val_fresh excluding epoch 0 anchor is strictly disjoint and gets a new stream_sha256
    fresh = mdl.deterministic_challenge_stream(
        "seed-alpha",
        epoch=1,
        kind="semiprime",
        count=6,
        bits=40,
        split_filter="val",
        exclude_problem_hashes=set(s1["problem_hashes"]),
    )
    assert fresh["stream_sha256"] != s1["stream_sha256"]
    assert set(fresh["problem_hashes"]).isdisjoint(set(s1["problem_hashes"]))

    # Refuses minting frozen_eval without explicit opt-in
    with pytest.raises(PermissionError, match="frozen_eval"):
        mdl.deterministic_challenge_stream("seed-alpha", epoch=0, kind="semiprime", count=2, bits=40, split_filter="frozen_eval")

    # Default split_filter=None never leaks frozen_eval
    mixed = mdl.deterministic_challenge_stream("seed-alpha", epoch=2, kind="semiprime", count=10, bits=40, split_filter=None)
    assert all(ch["split"] != "frozen_eval" for ch in mixed["challenges"])


def test_2_proposer_firewall_rejects_eval_moduli_injection_and_out_of_bounds_params() -> None:
    good = mdl.validate_heuristic_proposal(
        mdl.HeuristicProposal(
            scout_name="scout-sieve",
            proposal_id="p-siqs-1",
            kind="semiprime",
            params={"engine": "mpqs", "fb_bound": 1200, "sieve_m": 16384, "max_polys": 12},
            confidence=0.8,
        )
    )
    assert good["params"]["fb_bound"] == 1200

    # Forbidden top-level keys (attempting to inject eval moduli or spoof rewards)
    for bad_key in ("n", "factors", "challenges", "val_fresh", "frozen_eval", "reward", "certificate"):
        with pytest.raises(ValueError, match="proposer firewall"):
            mdl.validate_heuristic_proposal({
                "scout_name": "rogue",
                "proposal_id": "bad-1",
                "kind": "semiprime",
                "params": {"fb_bound": 1000},
                bad_key: "injected",
            })

    # Forbidden param keys
    with pytest.raises(ValueError, match="proposer firewall"):
        mdl.validate_heuristic_proposal({
            "scout_name": "rogue",
            "proposal_id": "bad-2",
            "kind": "semiprime",
            "params": {"fb_bound": 1000, "n": "10403"},
        })

    # Unknown parameter or out-of-bounds parameter rejected
    with pytest.raises(ValueError, match="unknown or disallowed"):
        mdl.validate_heuristic_proposal({
            "scout_name": "rogue",
            "proposal_id": "bad-3",
            "kind": "semiprime",
            "params": {"evil_param": 1},
        })
    with pytest.raises(ValueError, match="outside allowed bounds"):
        mdl.validate_heuristic_proposal({
            "scout_name": "rogue",
            "proposal_id": "bad-4",
            "kind": "semiprime",
            "params": {"fb_bound": 99_999_999},
        })
    with pytest.raises(ValueError, match="min_class_number"):
        mdl.validate_heuristic_proposal({
            "scout_name": "rogue",
            "proposal_id": "bad-5",
            "kind": "ecpp_prime",
            "params": {"min_class_number": 4, "max_class_number": 2},
        })
    with pytest.raises(ValueError, match="proposal_id"):
        mdl.validate_heuristic_proposal({
            "scout_name": "rogue",
            "proposal_id": "../escape",
            "kind": "semiprime",
            "params": {"fb_bound": 800},
        })


def test_3_zero_trust_certificate_verifier_real_pass10_ecpp_siqs_and_forgeries() -> None:
    # A. Semiprime exact verification & forgery rejections
    prob_semi = {"kind": "semiprime", "n": str(101 * 103), "bits": (101 * 103).bit_length()}
    ok, _ = mdl.verify_discovery_certificate(prob_semi, {"factors": ["101", "103"]})
    assert ok is True
    # Trivial factor 1 * N rejected
    assert mdl.verify_discovery_certificate(prob_semi, {"factors": ["1", str(101 * 103)]})[0] is False
    # Wrong product rejected
    assert mdl.verify_discovery_certificate(prob_semi, {"factors": ["101", "107"]})[0] is False
    # Composite factor rejected (4 * 15 == 60, neither prime)
    prob_60 = {"kind": "semiprime", "n": "60", "bits": 6}
    assert mdl.verify_discovery_certificate(prob_60, {"factors": ["4", "15"]})[0] is False
    # Bool factor rejected
    assert mdl.verify_discovery_certificate(prob_semi, {"factors": [True, 10403]})[0] is False

    # B. Real Pass 10 HighClassHilbertECPP on a 72-bit prime (> 2^64 -> real EC proof links!)
    ecpp_stream = mdl.deterministic_challenge_stream("ecpp-seed", epoch=1, kind="ecpp_prime", count=2, bits=72, split_filter="train")
    ch0, ch1 = ecpp_stream["challenges"][0], ecpp_stream["challenges"][1]
    ecpp_prop = mdl.validate_heuristic_proposal({
        "scout_name": "ecpp-scout",
        "proposal_id": "ecpp-h1-4",
        "kind": "ecpp_prime",
        "params": {"min_class_number": 1, "max_class_number": 4, "prime_limit": 20000, "max_depth": 24},
        "confidence": 0.9,
    })
    out_ecpp = mdl.execute_solver_proposal(ch0, ecpp_prop)
    cert_ecpp = out_ecpp["certificate"]
    assert len(cert_ecpp["ecpp_certificate"]["links"]) >= 1
    ok_e, reason_e = mdl.verify_discovery_certificate(ch0["problem"], cert_ecpp)
    assert ok_e is True, reason_e

    # Replay attack: valid cert for ch0 replayed against ch1 MUST fail!
    ok_replay, reason_replay = mdl.verify_discovery_certificate(ch1["problem"], cert_ecpp)
    assert ok_replay is False and "replay mismatch" in reason_replay

    # Tampered curve point MUST fail!
    forged_ecpp = json.loads(json.dumps(cert_ecpp))
    forged_ecpp["ecpp_certificate"]["links"][0]["point"][0] = str(
        int(forged_ecpp["ecpp_certificate"]["links"][0]["point"][0]) + 1
    )
    assert mdl.verify_discovery_certificate(ch0["problem"], forged_ecpp)[0] is False

    # C. Real Pass 10 BlackwellBatchedSIQSSieve end-to-end exact verification
    siqs_stream = mdl.deterministic_challenge_stream("siqs-seed", epoch=1, kind="siqs_batch", count=1, bits=32, split_filter="train")
    siqs_prop = mdl.validate_heuristic_proposal({
        "scout_name": "siqs-scout",
        "proposal_id": "siqs-b1",
        "kind": "siqs_batch",
        "params": {"engine": "siqs_batched", "threshold_scale": 1.0},
        "confidence": 0.85,
    })
    out_siqs = mdl.execute_solver_proposal(siqs_stream["challenges"][0], siqs_prop)
    ok_s, reason_s = mdl.verify_discovery_certificate(siqs_stream["challenges"][0]["problem"], out_siqs["certificate"])
    assert ok_s is True, reason_s

    # Tampered SIQS hit list MUST fail (even if adversary forges BOTH candidate & reference SHA-256)!
    bad_siqs = dict(out_siqs["certificate"])
    fake_hits = [[0, 0, 1]]
    fake_sha = hashlib.sha256(json.dumps(fake_hits, separators=(",", ":")).encode("utf-8")).hexdigest()
    bad_siqs["hits"] = fake_hits
    bad_siqs["candidate_hits_sha256"] = fake_sha
    bad_siqs["reference_hits_sha256"] = fake_sha
    ok_forged_siqs, reason_forged_siqs = mdl.verify_discovery_certificate(siqs_stream["challenges"][0]["problem"], bad_siqs)
    assert ok_forged_siqs is False and "independently recomputed" in reason_forged_siqs


def test_4_merkle_episode_ledger_enforces_canonical_splits_and_tamper_detection(tmp_path: Path) -> None:
    ledger = tmp_path / "verified_episodes.jsonl"
    prop = mdl.validate_heuristic_proposal({
        "scout_name": "scout-a",
        "proposal_id": "h-1",
        "kind": "semiprime",
        "params": {"fb_bound": 800, "sieve_m": 8192},
        "confidence": 0.8,
    })

    # Find one canonical train semiprime and one canonical frozen_eval semiprime
    train_pair = None
    fe_pair = None
    primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157]
    for i in range(len(primes)):
        for j in range(i + 1, len(primes)):
            p, q = primes[i], primes[j]
            n = p * q
            prob = {"kind": "semiprime", "n": str(n), "bits": n.bit_length()}
            sp = frontier_episodes.split_for(prob)
            if sp == "train" and train_pair is None:
                train_pair = (prob, [str(p), str(q)])
            elif sp == "frozen_eval" and fe_pair is None:
                fe_pair = (prob, [str(p), str(q)])
    assert train_pair is not None and fe_pair is not None

    # Frozen_eval emission MUST raise PermissionError
    with pytest.raises(PermissionError, match="frozen_eval"):
        mdl.emit_verified_discovery_episode(
            ledger,
            problem=fe_pair[0],
            proposal=prop,
            certificate={"factors": fe_pair[1]},
            telemetry={"elapsed_s": 0.01},
            stream_sha256="a" * 64,
        )

    # Forged certificate emission MUST raise ValueError
    with pytest.raises(ValueError, match="unverified"):
        mdl.emit_verified_discovery_episode(
            ledger,
            problem=train_pair[0],
            proposal=prop,
            certificate={"factors": ["2", "3"]},
            telemetry={"elapsed_s": 0.01},
            stream_sha256="a" * 64,
        )

    # Valid emissions build a verifiable SHA-256 Merkle chain
    r1 = mdl.emit_verified_discovery_episode(
        ledger,
        problem=train_pair[0],
        proposal=prop,
        certificate={"factors": train_pair[1]},
        telemetry={"elapsed_s": 0.01},
        stream_sha256="a" * 64,
    )
    r2 = mdl.emit_verified_discovery_episode(
        ledger,
        problem=train_pair[0],
        proposal=prop,
        certificate={"factors": train_pair[1]},
        telemetry={"elapsed_s": 0.008},
        stream_sha256="b" * 64,
    )
    assert r2["prev_entry_sha256"] == r1["entry_sha256"]
    ver = mdl.verify_merkle_episode_ledger(ledger)
    assert ver["verified"] is True and ver["count"] == 2 and ver["splits"]["frozen_eval"] == 0

    # Tampering with a single telemetry value breaks Merkle verification
    lines = ledger.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["telemetry"]["elapsed_s"] = 0.0001
    lines[0] = json.dumps(tampered, sort_keys=True, separators=(",", ":"))
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ver_bad = mdl.verify_merkle_episode_ledger(ledger)
    assert ver_bad["verified"] is False and "tampered" in ver_bad["reason"]


def test_5_dual_split_anti_goodharting_gate_requires_both_val_fresh_and_val_anchor(tmp_path: Path) -> None:
    anchor = mdl.deterministic_challenge_stream("dual-seed", epoch=0, kind="semiprime", count=4, bits=36, split_filter="val")
    fresh = mdl.deterministic_challenge_stream(
        "dual-seed",
        epoch=1,
        kind="semiprime",
        count=4,
        bits=36,
        split_filter="val",
        exclude_problem_hashes=set(anchor["problem_hashes"]),
    )
    anchor_ids = set(anchor["problem_hashes"])
    inc = mdl.validate_heuristic_proposal({
        "scout_name": "incumbent",
        "proposal_id": "inc-0",
        "kind": "semiprime",
        "params": {"fb_bound": 800},
        "confidence": 0.7,
    })

    # Pre-factor the small 36-bit moduli once so our controlled score executor tests exact gate logic cleanly
    factors_map: dict[str, list[str]] = {}
    for ch in anchor["challenges"] + fresh["challenges"]:
        n = int(ch["problem"]["n"])
        res = mdl.execute_solver_proposal(ch, inc)
        factors_map[ch["problem_sha256"]] = res["certificate"]["factors"]
        assert len(factors_map[ch["problem_sha256"]]) == 2

    def _make_exec(anchor_score_cand: float, fresh_score_cand: float, *, forge_fresh: bool = False):
        def _exec(ch: dict[str, Any], prop: dict[str, Any]) -> dict[str, Any]:
            h = ch["problem_sha256"]
            is_anc = h in anchor_ids
            if prop["proposal_id"] == "inc-0":
                return {"certificate": {"factors": factors_map[h]}, "telemetry": {"elapsed_s": 0.1, "score": 1.2}}
            if forge_fresh and not is_anc:
                return {"certificate": {"factors": ["2", "3"]}, "telemetry": {"elapsed_s": 0.01, "score": 2.0}}
            sc = anchor_score_cand if is_anc else fresh_score_cand
            return {"certificate": {"factors": factors_map[h]}, "telemetry": {"elapsed_s": 0.05, "score": sc}}
        return _exec

    # 1. Beats val_fresh (+0.5) but regresses on val_anchor (-0.05) -> MUST REJECT!
    cand_fresh_only = {**inc, "scout_name": "s1", "proposal_id": "cand-fresh-only"}
    rep1 = mdl.evaluate_dual_split_promotion(
        state_dir=tmp_path / "s1",
        incumbent_proposal=inc,
        candidate_proposal=cand_fresh_only,
        val_anchor_stream=anchor,
        val_fresh_stream=fresh,
        min_improvement=0.05,
        executor=_make_exec(anchor_score_cand=1.15, fresh_score_cand=1.70),
    )
    assert rep1["accepted"] is False and rep1["delta_gate"]["accepted"] is False
    assert any("val_anchor" in r for r in rep1["reasons"])

    # 2. Beats val_anchor (+0.5) but stalls on val_fresh (+0.01 < 0.05) -> MUST REJECT!
    cand_anchor_only = {**inc, "scout_name": "s2", "proposal_id": "cand-anchor-only"}
    rep2 = mdl.evaluate_dual_split_promotion(
        state_dir=tmp_path / "s2",
        incumbent_proposal=inc,
        candidate_proposal=cand_anchor_only,
        val_anchor_stream=anchor,
        val_fresh_stream=fresh,
        min_improvement=0.05,
        executor=_make_exec(anchor_score_cand=1.70, fresh_score_cand=1.21),
    )
    assert rep2["accepted"] is False and rep2["delta_gate"]["accepted"] is False
    assert any("val_fresh" in r for r in rep2["reasons"])

    # 3. Forged certificate on val_fresh -> MUST REJECT!
    cand_forged = {**inc, "scout_name": "s3", "proposal_id": "cand-forged"}
    rep3 = mdl.evaluate_dual_split_promotion(
        state_dir=tmp_path / "s3",
        incumbent_proposal=inc,
        candidate_proposal=cand_forged,
        val_anchor_stream=anchor,
        val_fresh_stream=fresh,
        min_improvement=0.05,
        executor=_make_exec(anchor_score_cand=1.70, fresh_score_cand=1.70, forge_fresh=True),
    )
    assert rep3["accepted"] is False and rep3["candidate_fresh_certified_rate"] == 0.0

    # 4. Overlapping val_fresh == val_anchor -> MUST REJECT!
    cand_overlap = {**inc, "scout_name": "s4", "proposal_id": "cand-overlap"}
    rep4 = mdl.evaluate_dual_split_promotion(
        state_dir=tmp_path / "s4",
        incumbent_proposal=inc,
        candidate_proposal=cand_overlap,
        val_anchor_stream=anchor,
        val_fresh_stream=anchor,
        min_improvement=0.05,
        executor=_make_exec(anchor_score_cand=1.70, fresh_score_cand=1.70),
    )
    assert rep4["accepted"] is False and any("not disjoint" in r for r in rep4["reasons"])

    # 5. Beats BOTH val_fresh (+0.08 >= 0.05) AND val_anchor (+0.03 >= 0.01) -> ACCEPTED (activated=False)!
    cand_win = {**inc, "scout_name": "s5", "proposal_id": "cand-dual-win"}
    rep5 = mdl.evaluate_dual_split_promotion(
        state_dir=tmp_path / "s5",
        incumbent_proposal=inc,
        candidate_proposal=cand_win,
        val_anchor_stream=anchor,
        val_fresh_stream=fresh,
        min_improvement=0.05,
        min_anchor_improvement=0.01,
        executor=_make_exec(anchor_score_cand=1.23, fresh_score_cand=1.28),
    )
    assert rep5["accepted"] is True
    assert rep5["activated"] is False
    assert rep5["delta_gate"]["accepted"] is True
    assert rep5["delta_gate"]["activated"] is False
    assert rep5["delta_gate"]["lineage_verified"] is True
    assert rep5["lineage_proof"]["frozen_eval_touched"] is False

    # 6. Frozen_eval problem slipped into val_fresh_stream -> mechanical lineage REJECTION!
    fe_stream = mdl.deterministic_challenge_stream(
        "dual-seed", epoch=9, kind="semiprime", count=2, bits=36, split_filter="frozen_eval", allow_frozen_eval=True
    )
    tainted_fresh = dict(fresh)
    tainted_fresh["challenges"] = list(fresh["challenges"][:3]) + [fe_stream["challenges"][0]]
    tainted_fresh["problem_hashes"] = [c["problem_sha256"] for c in tainted_fresh["challenges"]]
    # Add factors for the extra challenge so certification isn't the rejection reason
    fe_h = fe_stream["challenges"][0]["problem_sha256"]
    factors_map[fe_h] = mdl.execute_solver_proposal(fe_stream["challenges"][0], inc)["certificate"]["factors"]
    rep6 = mdl.evaluate_dual_split_promotion(
        state_dir=tmp_path / "s6",
        incumbent_proposal=inc,
        candidate_proposal={**inc, "scout_name": "s6", "proposal_id": "cand-tainted"},
        val_anchor_stream=anchor,
        val_fresh_stream=tainted_fresh,
        min_improvement=0.01,
        executor=_make_exec(anchor_score_cand=1.70, fresh_score_cand=1.70),
    )
    assert rep6["accepted"] is False
    assert rep6["lineage_proof"]["frozen_eval_touched"] is True
    assert rep6["delta_gate"]["frozen_eval_touched"] is True


def test_6_end_to_end_closed_loop_with_team_studio_and_brier_scout_calibration(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    loop = mdl.AntiGoodhartMathDiscoveryLoop(
        state_dir,
        stream_seed="e2e-wave3",
        kind="semiprime",
        bits=36,
        anchor_count=3,
        fresh_count=3,
        train_count=3,
        enable_team_studio=True,
    )
    # Pre-seed Brier history: scout-calibrated is accurate, scout-bluffer is overconfident & wrong
    for _ in range(4):
        loop.scouts.record("scout-calibrated", 0.85, 1)
        loop.scouts.record("scout-bluffer", 0.98, 0)
    assert loop.scouts.voting_weight("scout-calibrated") > loop.scouts.voting_weight("scout-bluffer")

    inc = mdl.HeuristicProposal(
        scout_name="incumbent",
        proposal_id="inc-mpqs",
        kind="semiprime",
        params={"engine": "mpqs", "fb_bound": 600, "sieve_m": 8192, "max_polys": 8},
        confidence=0.7,
    )
    p_cal = mdl.HeuristicProposal(
        scout_name="scout-calibrated",
        proposal_id="cand-cal-1",
        kind="semiprime",
        params={"engine": "mpqs", "fb_bound": 900, "sieve_m": 8192, "max_polys": 12},
        confidence=0.82,
        rationale="Balanced factor base for 36b semiprimes",
    )
    p_bluff = mdl.HeuristicProposal(
        scout_name="scout-bluffer",
        proposal_id="cand-bluff-1",
        kind="semiprime",
        params={"engine": "mpqs", "fb_bound": 400, "sieve_m": 4096, "max_polys": 6},
        confidence=0.99,
        rationale="Overconfident narrow sieve",
    )

    receipt = loop.run_discovery_round(
        epoch=1,
        incumbent=inc,
        proposals=[p_bluff, p_cal],
        min_improvement=0.0,
    )
    assert receipt["schema"] == mdl.ROUND_SCHEMA
    assert receipt["selected_candidate"] == "cand-cal-1"
    assert receipt["emitted_verified_episodes"] == 6  # 2 scouts x 3 verified train semiprimes
    assert receipt["merkle_ledger"]["verified"] is True
    assert receipt["merkle_ledger"]["splits"]["frozen_eval"] == 0
    assert receipt["promotion"]["activated"] is False
    assert receipt["promotion"]["lineage_proof"]["verified"] is True
    assert receipt["team_studio"]["enabled"] is True

    # Confirm Team Studio persisted sessions, proposal, verifier vote, and message feed
    ts = team.status(state_dir)
    session_names = {s["name"] for s in ts["sessions"]}
    assert {"scout-calibrated", "scout-bluffer", "discovery-verifier"}.issubset(session_names)
    assert len(ts["proposals"]) >= 1
    assert (state_dir / "math-discovery" / "rounds" / "round-0001.json").is_file()
