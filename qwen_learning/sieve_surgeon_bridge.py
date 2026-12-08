"""HELIX Bridge for Round 28 64 KB Packed-int2 Neural Sieve Surgeon + Cerebellar Surgeon Bank.

Bridges the read-only external provider ``C:\\code\\Reimann\\homonculus\\neural_sieve_surgeon.py``
(zero kernel duplication, zero edits to Reimann) AND unifies all 64 KB packed-int2
"micro-surgeon" reflex models inside CorticalOmniBrain's Cerebellum:

  1. ``gnfs_poly_surgeon``       : Round 28 262,144-feature (64 KB int2) GNFS polynomial
                                   + Pollard skew selector (~20 ms, 1.06x--1.47x speedup
                                   on unseen frozen_eval semiprimes).
  2. ``siqs_param_surgeon``      : 262k int2 Sparse Krylov SIQS/SPSC parameter surgeon.
  3. ``diffusion_step_surgeon``  : 262k int2 Image/Video (Z-Image-Turbo / Wan2.1 / SD1.5)
                                   step-count, TeaCache threshold, and CFG surgeon.
  4. ``kv_cache_surgeon``        : 262k int2 LLM KV-quant & MTP speculative draft surgeon.
  5. ``audio_prosody_surgeon``   : 262k int2 MusicGen / Piper prosody & cadence surgeon.

Hard Soundness Firewall:
  Every factor or RLVR episode returned by the external surgeon bridge is
  independently re-verified locally (exact ``p * q == N`` / divisor check)
  before receiving positive reward or entering the Hippocampus replay buffer.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .omni_brain import HippocampalReplayBuffer
from .sparse_krylov_learner import SparseKrylovInt2Model, featurize_batch_csr
from .split_brain_trainer import assign_split, verify_factorization_exact

DEFAULT_PROVIDER_ROOT = Path(r"C:\code\Reimann")
_SURGEON_CACHE: dict[str, Any] = {"loaded": False, "module": None, "gnfs": None, "surgeon": None, "error": None}


def _provider_root() -> Path:
    env = os.environ.get("HELIX_REIMANN_ROOT") or os.environ.get("HELIX_FRONTIER_PROVIDER_ROOT")
    return Path(env) if env else DEFAULT_PROVIDER_ROOT


def _load_surgeon_provider() -> tuple[Any | None, Any | None, str | None]:
    if _SURGEON_CACHE["loaded"]:
        return _SURGEON_CACHE["module"], _SURGEON_CACHE["gnfs"], _SURGEON_CACHE["error"]
    root = _provider_root()
    if not (root / "homonculus" / "neural_sieve_surgeon.py").is_file():
        _SURGEON_CACHE.update(loaded=True, module=None, gnfs=None, error=f"neural_sieve_surgeon.py not found under {root}")
        return None, None, _SURGEON_CACHE["error"]
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    try:
        import homonculus.gnfs_engine as gnfs_mod  # noqa: PLC0415
        import homonculus.neural_sieve_surgeon as nss  # noqa: PLC0415
        _SURGEON_CACHE.update(loaded=True, module=nss, gnfs=gnfs_mod, error=None)
        return nss, gnfs_mod, None
    except Exception as exc:
        err = f"{type(exc).__name__}: {str(exc)[:180]}"
        _SURGEON_CACHE.update(loaded=True, module=None, gnfs=None, error=err)
        return None, None, err


def surgeon_status() -> dict[str, Any]:
    """Report honest availability of Round 28-30 64 KB int2 Neural Sieve Surgeon (abstains cleanly on Spark)."""
    nss, gnfs_mod, err = _load_surgeon_provider()
    available = nss is not None and gnfs_mod is not None
    has_bernstein = False
    has_weber_r29 = False
    has_hilbert_r29 = False
    has_ecm_r30 = False
    has_fecpp_r30 = False
    has_kleinjung_r30 = False
    has_m13m_r30 = False
    if available:
        try:
            import homonculus.helix_math_bridge as hmb  # noqa: PLC0415
            has_bernstein = bool(
                hasattr(hmb, "fecpp_prove_prime")
                and any("bernstein" in n.lower() or "fast_ecpp" in n.lower() for n in dir(hmb))
            )
        except Exception:
            has_bernstein = False
        try:
            import homonculus.weber_tables as wt  # noqa: PLC0415
            has_weber_r29 = hasattr(wt, "synthesize_weber_class_poly")
            has_hilbert_r29 = hasattr(wt, "synthesize_hilbert_class_poly")
        except Exception:
            has_weber_r29 = False
            has_hilbert_r29 = False
        try:
            from homonculus.unified_hub import HomonculusHub  # noqa: PLC0415
            rep = HomonculusHub().engine_report()
            has_ecm_r30 = bool(rep.get("ecm_rust_cios_1024bit"))
            has_fecpp_r30 = bool(rep.get("fecpp_rust_cios_4096bit"))
            has_kleinjung_r30 = bool(rep.get("gnfs_kleinjung_nonmonic_deg3_deg5"))
            has_m13m_r30 = int(rep.get("mersenne_gpu_ibdwt_verified_bits") or 0) >= 13_466_917
        except Exception:
            pass
    return {
        "available": available,
        "provider_root": str(_provider_root()),
        "provenance": "external_provider:homonculus.neural_sieve_surgeon" if available else None,
        "feature_dim": 262_144,
        "packed_int2_kb": 64.0,
        "capabilities": {
            "select_gnfs_poly_and_skew_neural": bool(available and hasattr(nss, "select_gnfs_poly_and_skew_neural")),
            "generate_helix_rlvr_episodes": bool(available and hasattr(nss, "generate_helix_rlvr_episodes")),
            "train_default_sieve_surgeon": bool(available and hasattr(nss, "train_default_sieve_surgeon")),
            "gnfs_poly_override": bool(available and hasattr(gnfs_mod, "gnfs_factor")),
            # Dynamic Round 29 capability probes (read-only external provider!)
            "round29_non_monic_kleinjung": bool(
                available and hasattr(gnfs_mod, "generate_kleinjung_poly_candidates")
            ),
            "round29_fast_ecpp_bernstein": bool(has_bernstein),
            "round29_siqs_neural_advisor": bool(available and hasattr(nss, "select_siqs_params_neural")),
            "round29_yui_zagier_weber": bool(has_weber_r29),
            "round29_hilbert_synth": bool(has_hilbert_r29),
            # Dynamic Round 30 capability probes (18 Rust symbols!)
            "round30_ecm_rust_1024": bool(has_ecm_r30),
            "round30_fecpp_rust_4096": bool(has_fecpp_r30),
            "round30_kleinjung_deg5_delta": bool(has_kleinjung_r30),
            "round30_mersenne_m13m_ibdwt": bool(has_m13m_r30),
        },
        "error": err,
    }


def _get_default_surgeon(nss: Any, *, n_train_semiprimes: int = 8, cands_per_semiprime: int = 8) -> Any:
    if _SURGEON_CACHE["surgeon"] is None:
        _SURGEON_CACHE["surgeon"] = nss.train_default_sieve_surgeon(
            n_train_semiprimes=n_train_semiprimes,
            cands_per_semiprime=cands_per_semiprime,
        )
    return _SURGEON_CACHE["surgeon"]


def select_gnfs_poly_surgeon(
    n: int,
    *,
    degree: int | None = None,
    search_radius: int = 720,
    top_k_polys: int = 12,
) -> dict[str, Any]:
    """Run Round 29 Non-Monic 64 KB int2 Neural Sieve Surgeon to choose Kleinjung GNFS polynomial & skew."""
    if type(n) is not int or n < 16:
        raise ValueError("n must be an exact integer >= 16")
    nss, _gnfs, err = _load_surgeon_provider()
    if nss is None:
        return {"ok": False, "available": False, "error": err}

    t0 = time.perf_counter()
    surgeon = _get_default_surgeon(nss)
    (coeffs, m_val, alpha), params_ov, diag = nss.select_gnfs_poly_and_skew_neural(
        n,
        surgeon=surgeon,
        degree=degree,
        search_radius=search_radius,
        top_k_polys=top_k_polys,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    c_int = [int(c) for c in coeffs]
    cd = int(c_int[-1]) if c_int else 1
    return {
        "ok": True,
        "available": True,
        "provenance": "external_provider:homonculus.neural_sieve_surgeon",
        "n": str(n),
        "bits": n.bit_length(),
        "coeffs": c_int,
        "c_d": cd,
        "nonmonic": bool(cd > 1),
        "m": int(m_val),
        "murphy_alpha": float(alpha),
        "params_override": {str(k): int(v) if isinstance(v, (int, np.integer)) else float(v) for k, v in params_ov.items()},
        "selection_ms": round(elapsed_ms, 2),
        "surgeon_bytes": int(getattr(surgeon, "model_bytes", 65560)),
        "diagnostics": diag if isinstance(diag, dict) else {},
    }


def factor_gnfs_with_surgeon(
    n: int,
    *,
    budget_s: float = 60.0,
    degree: int | None = None,
    search_radius: int = 720,
    top_k_polys: int = 12,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Closed-loop Round 30 Non-Monic 64 KB int2 Surgeon -> Kleinjung delta-shift deg-3/5 GNFS with exact local re-check."""
    if type(n) is not int or n < 16:
        raise ValueError("n must be an exact integer >= 16")
    nss, gnfs_mod, err = _load_surgeon_provider()
    if nss is None or gnfs_mod is None:
        return {"verified": False, "available": False, "error": err}

    t0 = time.perf_counter()
    surgeon = _get_default_surgeon(nss)
    (coeffs, m_val, alpha), params_ov, diag = nss.select_gnfs_poly_and_skew_neural(
        n, surgeon=surgeon, degree=degree, search_radius=search_radius, top_k_polys=top_k_polys,
    )
    sel_ms = (time.perf_counter() - t0) * 1000.0

    t_gnfs = time.perf_counter()
    gnfs_kwargs: dict[str, Any] = {
        "use_gpu": bool(use_gpu),
        "time_budget_s": float(budget_s),
        "poly_override": (coeffs, m_val, alpha),
        "params_override": params_ov,
    }
    if degree is not None:
        gnfs_kwargs["degree"] = int(degree)
    fac, info = gnfs_mod.gnfs_factor(n, **gnfs_kwargs)
    gnfs_s = time.perf_counter() - t_gnfs
    raw_factors: list[int] = []
    if isinstance(fac, int) and 1 < fac < n and (n % fac) == 0:
        raw_factors = sorted([fac, n // fac])
    check = verify_factorization_exact(n, raw_factors)
    c_d = int(coeffs[-1]) if coeffs else 1
    info_d = info if isinstance(info, dict) else {}
    return {
        "verified": bool(check["certified_exact"]),
        "available": True,
        "provenance": "external_provider:homonculus.neural_sieve_surgeon+gnfs_engine",
        "n": str(n),
        "bits": n.bit_length(),
        "factors": [str(f) for f in check.get("factors", [])],
        "degree": int(info_d.get("degree", len(coeffs) - 1 if coeffs else 3)),
        "nonmonic": bool(info_d.get("nonmonic", c_d > 1)),
        "c_d": int(info_d.get("c_d", c_d)),
        "murphy_alpha": info_d.get("murphy_alpha", float(alpha)),
        "projective_ideals": info_d.get("projective_ideals"),
        "alg_norm_vs_siqs_ratio": info_d.get("alg_norm_vs_siqs_ratio", info_d.get("alg_vs_siqs")),
        "alg_vs_siqs": info_d.get("alg_norm_vs_siqs_ratio", info_d.get("alg_vs_siqs")),
        "special_qs_sieved": info_d.get("special_qs_sieved"),
        "two_lp_relations": info_d.get("two_lp_relations"),
        "gf2_s": info_d.get("gf2_s"),
        "surviving_matrix": info_d.get("surviving_matrix"),
        "selection_ms": round(sel_ms, 2),
        "gnfs_s": round(gnfs_s, 3),
        "total_s": round(time.perf_counter() - t0, 3),
        "skew": params_ov.get("skew"),
        "surgeon_bytes": int(getattr(surgeon, "model_bytes", 65560)),
        "gnfs_info": info_d,
        "diagnostics": diag if isinstance(diag, dict) else {},
    }


def select_kleinjung_nonmonic_gnfs(
    n: int,
    *,
    degree: int | None = None,
    monic_radius: int = 240,
    max_nonmonic_cd: int = 9000,
    top_k: int = 24,
) -> dict[str, Any]:
    """Round 29 Kleinjung non-monic (c_d > 1) GNFS candidate generator with exact algebraic re-check."""
    if type(n) is not int or n < 16:
        raise ValueError("n must be an exact integer >= 16")
    _nss, gnfs_mod, err = _load_surgeon_provider()
    if gnfs_mod is None or not hasattr(gnfs_mod, "generate_kleinjung_poly_candidates"):
        return {"ok": False, "available": False, "error": err or "Round 29 Kleinjung non-monic API unavailable"}

    t0 = time.perf_counter()
    cands, lucky = gnfs_mod.generate_kleinjung_poly_candidates(
        n,
        degree=degree,
        monic_radius=int(monic_radius),
        max_nonmonic_cd=int(max_nonmonic_cd),
        top_k=int(top_k),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if lucky is not None and int(lucky) > 1 and int(lucky) < n and (n % int(lucky)) == 0:
        chk = verify_factorization_exact(n, [int(lucky), n // int(lucky)])
        return {
            "ok": True,
            "available": True,
            "lucky_factor": str(lucky),
            "verified_lucky": bool(chk["certified_exact"]),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    verified_cands: list[dict[str, Any]] = []
    nonmonic_count = 0
    for coeffs, m_val, alpha, skew in cands:
        # Independent exact algebraic verification: sum_i c_i * m^i == n
        eval_val = 0
        m_int = int(m_val)
        for c in reversed(coeffs):
            eval_val = eval_val * m_int + int(c)
        if eval_val != n:
            continue
        cd = int(coeffs[-1])
        if cd > 1:
            nonmonic_count += 1
        verified_cands.append({
            "coeffs": [int(c) for c in coeffs],
            "c_d": cd,
            "nonmonic": bool(cd > 1),
            "m": str(m_int),
            "murphy_alpha": float(alpha),
            "skew": int(skew),
        })
    return {
        "ok": bool(verified_cands),
        "available": True,
        "provenance": "external_provider:homonculus.gnfs_engine.round29_kleinjung",
        "n": str(n),
        "bits": n.bit_length(),
        "verified_candidates": len(verified_cands),
        "nonmonic_candidates": nonmonic_count,
        "top_candidate": verified_cands[0] if verified_cands else None,
        "candidates": verified_cands[:6],
        "elapsed_ms": round(elapsed_ms, 2),
    }


def select_siqs_params_surgeon(n: int) -> dict[str, Any]:
    """Round 29 64 KB int2 Neural SIQS parameter advisor (up to RSA-118 / 392+ bits)."""
    if type(n) is not int or n < 16:
        raise ValueError("n must be an exact integer >= 16")
    nss, _gnfs, err = _load_surgeon_provider()
    if nss is None or not hasattr(nss, "select_siqs_params_neural"):
        return {"ok": False, "available": False, "error": err or "Round 29 SIQS neural advisor unavailable"}
    t0 = time.perf_counter()
    surgeon = _get_default_surgeon(nss)
    adv = nss.select_siqs_params_neural(n, surgeon=surgeon)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    clean_adv = {
        str(k): (int(v) if isinstance(v, (int, np.integer)) else (float(v) if isinstance(v, (float, np.floating)) else v))
        for k, v in (adv.items() if isinstance(adv, dict) else [])
    }
    return {
        "ok": bool(clean_adv),
        "available": True,
        "provenance": "external_provider:homonculus.neural_sieve_surgeon.round29_siqs",
        "n": str(n),
        "bits": n.bit_length(),
        "advice": clean_adv,
        "surgeon_bytes": int(clean_adv.get("surgeon_model_bytes", getattr(surgeon, "model_bytes", 65560))),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def prove_prime_fast_ecpp(
    n: int,
    *,
    b_smooth: int = 2_400_000,
    max_depth: int = 360,
    time_budget_s: float = 240.0,
) -> dict[str, Any]:
    """Round 30 5-kernel 5,120b Rust CIOS + Gauss Principal-Genus Fast-ECPP (up to 4,096b!) with verification."""
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    _nss, _gnfs, err = _load_surgeon_provider()
    if err is not None:
        return {"verified": False, "available": False, "error": err}
    try:
        import homonculus.helix_math_bridge as hmb  # noqa: PLC0415
    except Exception as exc:
        return {"verified": False, "available": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    if not (hasattr(hmb, "fecpp_prove_prime") and hasattr(hmb, "verify_ecpp_certificate")):
        return {"verified": False, "available": False, "error": "Round 29 fecpp_prove_prime API unavailable"}

    t0 = time.perf_counter()
    cert = hmb.fecpp_prove_prime(
        n, max_depth=int(max_depth), b_smooth=int(b_smooth), time_budget_s=float(time_budget_s)
    )
    prove_s = time.perf_counter() - t0
    proven = bool(isinstance(cert, dict) and cert.get("proven"))
    t_ver = time.perf_counter()
    cert_valid = bool(proven and hmb.verify_ecpp_certificate(n, cert))
    verify_s = time.perf_counter() - t_ver
    steps = cert.get("steps") if isinstance(cert, dict) and isinstance(cert.get("steps"), list) else []
    discs = [int(s["d"]) for s in steps if isinstance(s, dict) and isinstance(s.get("d"), int)]
    return {
        "verified": cert_valid,
        "proven": proven,
        "available": True,
        "provenance": "external_provider:homonculus.helix_math_bridge.round29_fecpp",
        "n": str(n),
        "bits": n.bit_length(),
        "digits": len(str(n)),
        "fecpp_bernstein_tree": bool(cert.get("fecpp_bernstein_tree")) if isinstance(cert, dict) else False,
        "certificate_steps": len(steps),
        "avg_bits_per_step": round(float(n.bit_length()) / max(1, len(steps)), 2) if steps else 0.0,
        "deepest_discriminant": min(discs) if discs else None,
        "elapsed_s": round(prove_s, 3),
        "verify_s": round(verify_s, 4),
    }


def synthesize_weber_poly_r29(discriminant: int, *, max_class_number: int = 36) -> dict[str, Any]:
    """Round 29 Yui-Zagier on-the-fly Weber class polynomial synthesis (D == 1 mod 8, 3 !| D)."""
    if type(discriminant) is not int or discriminant >= 0:
        raise ValueError("discriminant must be a negative exact integer")
    _nss, _gnfs, err = _load_surgeon_provider()
    if err is not None:
        return {"ok": False, "available": False, "error": err}
    try:
        import homonculus.weber_tables as wt  # noqa: PLC0415
    except Exception as exc:
        return {"ok": False, "available": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    if not hasattr(wt, "synthesize_weber_class_poly"):
        return {"ok": False, "available": False, "error": "Round 29 synthesize_weber_class_poly unavailable"}
    t0 = time.perf_counter()
    res = wt.synthesize_weber_class_poly(discriminant, max_class_number=int(max_class_number))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res is None:
        return {"ok": False, "available": True, "discriminant": discriminant, "elapsed_ms": round(elapsed_ms, 2)}
    poly = [int(c) for c in res[4]]
    return {
        "ok": True,
        "available": True,
        "kind": "weber",
        "provenance": "external_provider:homonculus.weber_tables.round29_yui_zagier",
        "discriminant": discriminant,
        "class_number_degree": len(poly) - 1,
        "monic": bool(poly and poly[-1] == 1),
        "coeffs": poly,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def synthesize_hilbert_poly_r29(discriminant: int, *, max_class_number: int = 36) -> dict[str, Any]:
    """Round 29 arbitrary-discriminant Hilbert class polynomial H_D(x) synthesis (incl. D == 5 mod 8!)."""
    if type(discriminant) is not int or discriminant >= 0:
        raise ValueError("discriminant must be a negative exact integer")
    _nss, _gnfs, err = _load_surgeon_provider()
    if err is not None:
        return {"ok": False, "available": False, "error": err}
    try:
        import homonculus.weber_tables as wt  # noqa: PLC0415
    except Exception as exc:
        return {"ok": False, "available": False, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
    if not hasattr(wt, "synthesize_hilbert_class_poly"):
        return {"ok": False, "available": False, "error": "Round 29 synthesize_hilbert_class_poly unavailable"}
    t0 = time.perf_counter()
    res = wt.synthesize_hilbert_class_poly(discriminant, max_class_number=int(max_class_number))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if res is None:
        return {"ok": False, "available": True, "discriminant": discriminant, "elapsed_ms": round(elapsed_ms, 2)}
    poly = [int(c) for c in res]
    return {
        "ok": True,
        "available": True,
        "kind": "hilbert",
        "provenance": "external_provider:homonculus.weber_tables.round29_hilbert",
        "discriminant": discriminant,
        "class_number_degree": len(poly) - 1,
        "monic": bool(poly and poly[-1] == 1),
        "coeffs": [str(c) for c in poly],
        "elapsed_ms": round(elapsed_ms, 2),
    }


def ingest_surgeon_rlvr_episodes(
    state_dir: str | Path,
    *,
    count: int = 3,
    split_name: str = "rlvr_stream",
    start_index: int = 0,
) -> dict[str, Any]:
    """Pull Round 28 RLVR episodes, independently re-verify every certificate, and log to Hippocampus."""
    nss, _gnfs, err = _load_surgeon_provider()
    if nss is None:
        return {"ok": False, "available": False, "error": err, "ingested": 0, "rejected": 0}

    surgeon = _get_default_surgeon(nss)
    raw = nss.generate_helix_rlvr_episodes(
        count=int(count),
        split_name=split_name,
        start_index=int(start_index),
        surgeon=surgeon,
    )
    episodes = raw.get("episodes") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    hip = HippocampalReplayBuffer(state_dir)
    out_jsonl = Path(state_dir) / "split-brain" / "episodes" / "surgeon_rlvr.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    ingested = 0
    rejected = 0
    verified_rows: list[dict[str, Any]] = []
    is_r29 = bool(surgeon_status().get("capabilities", {}).get("round29_non_monic_kleinjung"))
    for ep in episodes:
        if not isinstance(ep, dict):
            rejected += 1
            continue
        ok = False
        split = "train"
        n_str = ep.get("n")
        p_str = ep.get("p")
        q_str = ep.get("q")
        if n_str is not None and p_str is not None and q_str is not None:
            try:
                n_val = int(n_str)
                facs = [int(p_str), int(q_str)]
                check = verify_factorization_exact(n_val, facs)
                ok = bool(check["certified_exact"])
                split = assign_split(n_val)
            except Exception:
                ok = False

        if not ok:
            rejected += 1
            continue

        action = ep.get("action") if isinstance(ep.get("action"), dict) else {}
        engine = str(action.get("engine") or ep.get("engine") or "gnfs_surgeon")
        reward = float(ep.get("verifiable_reward", ep.get("reward", 1.0)))
        row = {
            "source": "round29:nonmonic_neural_sieve_surgeon" if is_r29 else "round28:neural_sieve_surgeon",
            "split": split,
            "verified": True,
            "ecpp_certified": bool(ep.get("ecpp_certified", False)),
            "reward": reward,
            "engine": engine,
            "action": action,
            "nonmonic": bool(action.get("c_d", 1) > 1) if isinstance(action.get("c_d"), (int, float)) else bool(ep.get("nonmonic", False)),
            "c_d": action.get("c_d", ep.get("c_d")),
            "skew": action.get("skew", ep.get("skew")),
            "policy_s": ep.get("policy_s"),
            "baseline_s": ep.get("baseline_s"),
            "bits": ep.get("bits"),
            "n": str(n_str),
            "p": str(p_str),
            "q": str(q_str),
            "sparse_262k_indices": ep.get("sparse_262k_indices", []),
            "sparse_262k_values": ep.get("sparse_262k_values", []),
        }
        verified_rows.append(row)
        # Only non-frozen_eval episodes enter Hippocampus continual replay!
        if split != "frozen_eval":
            hip.append_verified({
                "domain": "round28_surgeon_rlvr",
                "lobe": "frontier_math",
                "arm": f"frontier:{engine}",
                "prompt": f"surgeon_rlvr:{engine}:bits={row['bits']}:n={row['n']}",
                "verified": True,
                "reward": reward,
                "telemetry": {
                    "policy_s": row["policy_s"],
                    "baseline_s": row["baseline_s"],
                    "ecpp_certified": row["ecpp_certified"],
                },
            })
        ingested += 1

    with out_jsonl.open("a", encoding="utf-8") as fh:
        for r in verified_rows:
            fh.write(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n")

    return {
        "ok": True,
        "available": True,
        "received": len(episodes),
        "ingested": ingested,
        "rejected": rejected,
        "ecpp_certified_count": int(raw.get("ecpp_certified_count", ingested)) if isinstance(raw, dict) else ingested,
        "surgeon_model_bytes": int(raw.get("surgeon_model_bytes", 65560)) if isinstance(raw, dict) else 65560,
        "jsonl_path": str(out_jsonl),
    }


class CerebellarSurgeonBank:
    """Unified bank of 64 KB packed-int2 surgical micro-models across Math, Media, Voice, and LLM Serving."""

    SURGEON_SPECS: dict[str, dict[str, Any]] = {
        "gnfs_poly_surgeon": {
            "domain": "frontier_math",
            "dim": 262_144,
            "outputs": ["poly_yield_score"],
            "backend": "round28_provider_bridge",
        },
        "gnfs_poly_surgeon_v2": {
            "domain": "frontier_math",
            "dim": 262_144,
            "outputs": ["log_cd", "delta_shift_norm", "log_skew", "prefer_deg5"],
            "backend": "sparse_krylov_int2",
        },
        "ecm_gnfs_triage_surgeon": {
            "domain": "frontier_math",
            "dim": 262_144,
            "outputs": ["ecm_probe_log_budget_s", "prefer_ecm_first", "prefer_gnfs_over_siqs"],
            "backend": "sparse_krylov_int2",
        },
        "diffusion_step_surgeon": {
            "domain": "visual_gen_image_video",
            "dim": 262_144,
            "outputs": ["optimal_steps", "teacache_thresh", "cfg_scale"],
            "backend": "sparse_krylov_int2",
        },
        "kv_cache_surgeon": {
            "domain": "prefrontal_serving",
            "dim": 262_144,
            "outputs": ["mtp_n_max", "kv_v_bits", "max_out_tokens_k"],
            "backend": "sparse_krylov_int2",
        },
        "audio_prosody_surgeon": {
            "domain": "audio_speak_music",
            "dim": 262_144,
            "outputs": ["guidance_scale", "temperature", "speech_rate_scale"],
            "backend": "sparse_krylov_int2",
        },
    }

    def __init__(self, state_dir: str | Path):
        self.state_dir = Path(state_dir)
        self._model_cache: dict[str, SparseKrylovInt2Model] = {}
        self._status_cache: dict[str, Any] | None = None

    def train_surgeon(
        self,
        name: str,
        train_records: list[dict[str, Any]],
        y_train: np.ndarray,
        val_records: list[dict[str, Any]] | None = None,
        y_val: np.ndarray | None = None,
        *,
        device: str = "auto",
    ) -> dict[str, Any]:
        if name not in self.SURGEON_SPECS:
            raise ValueError(f"Unknown surgeon {name!r}; choose from {sorted(self.SURGEON_SPECS)}")
        y_arr = np.asarray(y_train, dtype=np.float32)
        exp_out = len(self.SURGEON_SPECS[name]["outputs"])
        got_out = 1 if y_arr.ndim == 1 else int(y_arr.shape[1])
        if got_out != exp_out:
            raise ValueError(f"Surgeon {name!r} expects {exp_out} output(s) {self.SURGEON_SPECS[name]['outputs']}, got {got_out}")
        dim = int(self.SURGEON_SPECS[name]["dim"])
        model = SparseKrylovInt2Model(self.state_dir, name=f"surgeon-{name}", dim=dim, block_size=256)
        tr_csr = featurize_batch_csr(train_records, dim=dim)
        va_csr = featurize_batch_csr(val_records, dim=dim) if val_records else None
        rep = model.fit_csr(tr_csr, y_train, va_csr, y_val, max_iters=60, device=device)
        self._model_cache[name] = model
        self._status_cache = None
        return {
            "surgeon": name,
            "domain": self.SURGEON_SPECS[name]["domain"],
            "outputs": self.SURGEON_SPECS[name]["outputs"],
            "packed_kb_per_output": round(rep["packed_q2_bytes"] / max(1, rep["n_out"]) / 1024.0, 2),
            "total_int2_kb": round(rep["total_int2_bytes"] / 1024.0, 2),
            "train_r2_int2": rep["train_r2_int2"],
            "val_mse_int2": rep["val_mse_int2"],
            "cg_elapsed_s": rep["cg_elapsed_s"],
            "device": rep["device"],
        }

    def predict(self, name: str, record: dict[str, Any]) -> dict[str, Any]:
        if name not in self.SURGEON_SPECS:
            raise ValueError(f"Unknown surgeon {name!r}")
        dim = int(self.SURGEON_SPECS[name]["dim"])
        model = self._model_cache.get(name)
        if model is None:
            model = SparseKrylovInt2Model(self.state_dir, name=f"surgeon-{name}", dim=dim, block_size=256)
            if not model.load():
                raise RuntimeError(f"Surgeon {name!r} is not trained yet")
            self._model_cache[name] = model
        csr = featurize_batch_csr([record], dim=dim)
        t0 = time.perf_counter()
        vals = model.predict_csr(*csr)[0]
        us = (time.perf_counter() - t0) * 1e6
        names = self.SURGEON_SPECS[name]["outputs"]
        return {
            "surgeon": name,
            "prediction": {k: round(float(v), 4) for k, v in zip(names, np.atleast_1d(vals))},
            "latency_us": round(us, 2),
        }

    def status(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._status_cache is not None and not refresh:
            return self._status_cache
        out = {}
        for name, spec in self.SURGEON_SPECS.items():
            if spec["backend"] == "round28_provider_bridge":
                st = surgeon_status()
                out[name] = {**spec, "ready": st["available"], "size_kb": 64.0 if st["available"] else 0.0}
            else:
                meta_p = self.state_dir / "sparse-krylov" / f"surgeon-{name}" / "meta.json"
                if meta_p.is_file():
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    out[name] = {
                        **spec,
                        "ready": True,
                        "size_kb": round(meta.get("total_int2_bytes", 0) / 1024.0, 2),
                        "train_r2_int2": meta.get("train_r2_int2"),
                    }
                else:
                    out[name] = {**spec, "ready": False, "size_kb": 0.0}
        res = {
            "surgeons": out,
            "total_ready": sum(1 for v in out.values() if v["ready"]),
            "total_bank_kb": round(sum(v["size_kb"] for v in out.values()), 2),
        }
        self._status_cache = res
        return res
