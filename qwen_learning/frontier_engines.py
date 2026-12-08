"""Optional frontier math engines for the HELIX learner harness.

The homonculus frontier engines (242-discriminant Weber ECPP, exact Mersenne
IBDWT Lucas-Lehmer, Rust-AVX2 SIQS, packed int2 skill export) live in a separate
research checkout. This module lets the HELIX harness (and its model tools) use
them when that checkout is present, with honest abstention when it is not.

Configuration:
  HELIX_FRONTIER_ROOT  optional path to the homonculus checkout (the directory
                       containing the homonculus package). If unset, a sibling
                       checkout named "Reimann" next to the HELIX repo is used.

Provenance: results carry engine="homonculus:<module>" and the external
verifier's boolean. HELIX never silently promotes an external certificate into
its own learned-artifact ledger; callers must treat the flags as external
evidence and verify independently where their own gates require it.

When the checkout or its dependencies are missing, status() reports an honest
reason and every call raises FrontierUnavailable (a ValueError) instead of
silently falling back to weaker claims.
"""
from __future__ import annotations

import importlib
import inspect
import math
import os
from pathlib import Path
import sys
from typing import Any

_HUB_CACHE: dict[str, Any] = {"root": None, "hub": None, "report": None}
MERSENNE_HARD_CAP = 20_000_000
BATCH_GCD_MAX_KEYS = 8_192
SPSC_MAX_POLYS = 20_000_000
SPSC_MAX_POLYS_350B = 32_000_000
SPSC_MAX_POLYS_380B = 64_000_000
FECPP_BUDGET_MAX_S = 1800
SPSC_BUDGET_MAX_S = 3600
ECM_DEEP_MAX_BITS = 1140
ECM_DEEP_BUDGET_MAX_S = 600


def _mersenne_digits(exponent: int) -> int:
    """Exact decimal digit count of 2^p - 1 in O(1) (never a power of 10)."""
    return int(exponent * math.log10(2.0)) + 1


class FrontierUnavailable(ValueError):
    """The optional frontier engine checkout is absent or failed to load."""


def frontier_root() -> Path | None:
    """Locate the optional homonculus checkout, or None when it is not installed."""
    env = os.environ.get("HELIX_FRONTIER_ROOT", "").strip()
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env).expanduser())
    else:
        here = Path(__file__).resolve()
        candidates.append(here.parents[2] / "Reimann")
        candidates.append(here.parents[1] / "Reimann")
    for candidate in candidates:
        try:
            if (candidate / "homonculus" / "__init__.py").is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _mersenne_safety_cap() -> int:
    """Default 300,000 (~M216091, ~60 s); explicit override up to the hard 20,000,000 cap."""
    raw = os.environ.get("HELIX_FRONTIER_MAX_MERSENNE_EXPONENT", "").strip()
    if not raw:
        return 300_000
    try:
        value = int(raw)
    except ValueError:
        raise ValueError("HELIX_FRONTIER_MAX_MERSENNE_EXPONENT must be an integer") from None
    if not 2 <= value <= MERSENNE_HARD_CAP:
        raise ValueError(f"HELIX_FRONTIER_MAX_MERSENNE_EXPONENT must be in 2..{MERSENNE_HARD_CAP:,}")
    return value


def frontier_limits() -> dict[str, int]:
    """Bounded safety limits of the frontier adapter (Round 30 ECM-1140b, 4096b FECPP, 20M Mersenne)."""
    return {
        "mersenne_exponent_cap": _mersenne_safety_cap(),
        "mersenne_exponent_hard_cap": MERSENNE_HARD_CAP,
        "prove_budget_max_s": 300,
        "fecpp_budget_max_s": FECPP_BUDGET_MAX_S,
        "factor_budget_max_s": 1800,
        "ecm_deep_max_bits": ECM_DEEP_MAX_BITS,
        "ecm_deep_budget_max_s": ECM_DEEP_BUDGET_MAX_S,
        "spsc_budget_max_s": SPSC_BUDGET_MAX_S,
        "spsc_max_polys": SPSC_MAX_POLYS,
        "spsc_max_polys_350b": SPSC_MAX_POLYS_350B,
        "spsc_max_polys_380b": SPSC_MAX_POLYS_380B,
        "batch_gcd_max_keys": BATCH_GCD_MAX_KEYS,
    }


def _load_hub() -> Any:
    root = frontier_root()
    if root is None:
        raise FrontierUnavailable(
            "frontier engine checkout not found; set HELIX_FRONTIER_ROOT to the homonculus checkout"
        )
    cached = _HUB_CACHE.get("hub")
    if cached is not None and _HUB_CACHE.get("root") == str(root):
        return cached
    inserted = False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        inserted = True
    try:
        module = importlib.import_module("homonculus.unified_hub")
        hub = module.HomonculusHub()
    except Exception as exc:  # noqa: BLE001 - any import failure means unavailable
        raise FrontierUnavailable(
            "frontier checkout found but failed to load: " + type(exc).__name__ + ": " + str(exc)[:160]
        ) from exc
    finally:
        if inserted:
            try:
                sys.path.remove(str(root))
            except ValueError:
                pass
    _HUB_CACHE.update({"root": str(root), "hub": hub, "report": None})
    return hub


def _provider_module(name: str) -> Any:
    """Import a module from the optional homonculus checkout (or raise)."""
    root = frontier_root()
    if root is None:
        raise FrontierUnavailable("frontier engine checkout not found")
    inserted = False
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
        inserted = True
    try:
        return importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        raise FrontierUnavailable("provider module unavailable: " + type(exc).__name__
                                   + ": " + str(exc)[:160]) from exc
    finally:
        if inserted:
            try:
                sys.path.remove(str(root))
            except ValueError:
                pass


def frontier_status() -> dict[str, Any]:
    """Report availability, root and the external engine capabilities."""
    root = frontier_root()
    if root is None:
        return {
            "available": False,
            "root": None,
            "reason": "set HELIX_FRONTIER_ROOT to the homonculus checkout",
            "engines": {},
        }
    try:
        hub = _load_hub()
        report = hub.engine_report()
    except FrontierUnavailable as exc:
        return {"available": False, "root": str(root), "reason": str(exc), "engines": {}}
    extra: dict[str, Any] = {"spsc_siqs": False, "gpu_siqs": False,
                             "ecpp_verifier": False, "ibdwt_watchdog": False,
                             "gpu_ibdwt_ll": False, "gnfs": False,
                             "gpu_block_lanczos": False, "batch_gcd": False,
                             "kleinjung_nonmonic_gnfs": False,
                             "fecpp_bernstein_2048": False,
                             "yui_zagier_weber_synth": False,
                             "hilbert_poly_synth": False,
                             "neural_sieve_surgeon_r29": False,
                             "spsc_lp2_slack": False,
                             "ecm_deep_rust": False}
    try:
        siqs_mod = _provider_module("homonculus.siqs_engine")
        fn = getattr(siqs_mod, "siqs_factor_spsc", None)
        sig_p = inspect.signature(fn).parameters if callable(fn) else {}
        extra["spsc_siqs"] = callable(fn)
        extra["gpu_siqs"] = bool(callable(fn) and "use_gpu" in sig_p)
        extra["spsc_lp2_slack"] = bool(callable(fn) and "lp2_slack_bits" in sig_p)
        extra["ecm_deep_rust"] = callable(getattr(siqs_mod, "ecm_factor_deep", None))
    except FrontierUnavailable:
        pass
    try:
        bridge_mod = _provider_module("homonculus.helix_math_bridge")
        extra["ibdwt_watchdog"] = hasattr(bridge_mod, "_mersenne_ll_ibdwt_watched")
        extra["ecpp_verifier"] = hasattr(bridge_mod, "verify_ecpp_certificate")
        extra["fecpp_bernstein_2048"] = bool(
            callable(getattr(bridge_mod, "fecpp_prove_prime", None))
            and callable(getattr(bridge_mod, "verify_ecpp_certificate", None))
        )
    except FrontierUnavailable:
        pass
    try:
        gpu_ll = _provider_module("homonculus.gpu_ibdwt_ll")
        extra["gpu_ibdwt_ll"] = callable(getattr(gpu_ll, "mersenne_ll_ibdwt_gpu", None))
    except FrontierUnavailable:
        pass
    for key, module_name, symbol in (
            ("gnfs", "homonculus.gnfs_engine", "gnfs_factor"),
            ("kleinjung_nonmonic_gnfs", "homonculus.gnfs_engine", "generate_kleinjung_poly_candidates"),
            ("gpu_block_lanczos", "homonculus.gpu_block_lanczos",
             "gf2_nullspace_gpu_block_lanczos"),
            ("batch_gcd", "homonculus.complexity_lab",
             "batch_gcd_product_remainder_tree"),
            ("yui_zagier_weber_synth", "homonculus.weber_tables", "synthesize_weber_class_poly"),
            ("hilbert_poly_synth", "homonculus.weber_tables", "synthesize_hilbert_class_poly"),
            ("neural_sieve_surgeon_r29", "homonculus.neural_sieve_surgeon", "select_siqs_params_neural")):
        try:
            extra[key] = callable(getattr(_provider_module(module_name), symbol, None))
        except FrontierUnavailable:
            pass
    report.update(extra)
    return {
        "available": True,
        "root": str(root),
        "reason": None,
        "engines": report,
        "limits": frontier_limits(),
    }


def _summary(cert: dict[str, Any]) -> dict[str, Any]:
    steps = cert.get("steps") or []
    return {
        "engine": "homonculus:ecpp" if cert.get("path") == "recursive_ecpp" else "homonculus:mersenne_ll",
        "proven": bool(cert.get("proven")),
        "certificate_verified": bool(cert.get("certificate_verified")),
        "method": cert.get("method"),
        "path": cert.get("path"),
        "steps": len(steps),
        "chain": [s.get("d", s.get("step_type")) for s in steps],
        "elapsed_ms": cert.get("elapsed_ms"),
        "provenance": "external:homonculus; HELIX must not silently promote it into a learned ledger",
    }


def prove_prime(n: int, budget_s: float = 30.0) -> dict[str, Any]:
    """Prove primality with the frontier engine (Mersenne LL or Weber ECPP)."""
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    budget = min(300.0, max(1.0, float(budget_s)))
    cert = _load_hub().prove_prime(n, time_budget_s=budget)
    out = _summary(cert)
    out.update({"n": str(n), "bits": n.bit_length()})
    return out


def prove_prime_fecpp(
    n: int,
    budget_s: float = 240.0,
    *,
    b_smooth: int = 2_400_000,
    max_depth: int = 360,
) -> dict[str, Any]:
    """Round 30 5-kernel 5,120b Rust CIOS Montgomery + Gauss Principal-Genus Fast-ECPP (up to 4,096b / 1,233d!).

    Always independently verifies the returned Atkin-Morain-Goldwasser-Kilian certificate via
    `verify_ecpp_certificate(n, cert)` before setting `certificate_verified=True`.
    """
    import time as _time  # noqa: PLC0415

    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    budget = min(float(FECPP_BUDGET_MAX_S), max(1.0, float(budget_s)))
    b_sm = max(10_000, min(4_000_000, int(b_smooth)))
    depth_lim = max(16, min(512, int(max_depth)))
    bridge = _provider_module("homonculus.helix_math_bridge")
    fn = getattr(bridge, "fecpp_prove_prime", None)
    verifier = getattr(bridge, "verify_ecpp_certificate", None)
    if not callable(fn) or not callable(verifier):
        raise FrontierUnavailable("provider Round 30 fecpp_prove_prime / verify_ecpp_certificate unavailable")
    t0 = _time.perf_counter()
    cert = fn(n, max_depth=depth_lim, b_smooth=b_sm, time_budget_s=budget)
    prove_s = _time.perf_counter() - t0
    proven = bool(isinstance(cert, dict) and cert.get("proven"))
    t_ver = _time.perf_counter()
    cert_ok = bool(proven and verifier(n, cert))
    verify_s = _time.perf_counter() - t_ver
    steps = cert.get("steps") if isinstance(cert, dict) and isinstance(cert.get("steps"), list) else []
    discriminants = [int(s["d"]) for s in steps if isinstance(s, dict) and isinstance(s.get("d"), int)]
    avg_drop = round(float(n.bit_length()) / max(1, len(steps)), 2) if steps else 0.0
    return {
        "engine": "homonculus:fecpp_rust_cios_r30",
        "n": str(n),
        "bits": n.bit_length(),
        "digits": len(str(n)),
        "proven": proven,
        "certificate_verified": cert_ok,
        "fecpp_bernstein_tree": bool(cert.get("fecpp_bernstein_tree")) if isinstance(cert, dict) else False,
        "b_smooth": b_sm,
        "max_depth": depth_lim,
        "steps": len(steps),
        "avg_bits_per_step": avg_drop,
        "deepest_discriminant": min(discriminants) if discriminants else None,
        "prove_s": round(prove_s, 3),
        "verify_s": round(verify_s, 4),
        "provenance": "external:homonculus; Round 30 5-kernel 5,120b Rust CIOS + Gauss Principal-Genus Fast-ECPP independently verified",
    }


def synthesize_class_poly(
    discriminant: int,
    *,
    kind: str = "auto",
    max_class_number: int = 36,
) -> dict[str, Any]:
    """Round 30 on-the-fly Yui-Zagier Weber W_D(x) (h<=96, D=1 mod 8, 3!|D) or Hilbert H_D(x) (h<=32) synthesis."""
    if type(discriminant) is not int or discriminant >= 0:
        raise ValueError("discriminant must be a negative exact integer")
    if kind not in ("auto", "weber", "hilbert"):
        raise ValueError("kind must be 'auto', 'weber', or 'hilbert'")
    h_cap = max(1, min(96, int(max_class_number)))
    wt = _provider_module("homonculus.weber_tables")
    use_weber = (kind == "weber") or (kind == "auto" and (discriminant % 8) == 1 and (discriminant % 3) != 0)
    if use_weber:
        fn = getattr(wt, "synthesize_weber_class_poly", None)
        if not callable(fn):
            raise FrontierUnavailable("provider synthesize_weber_class_poly is unavailable")
        res = fn(discriminant, max_class_number=h_cap)
        if res is None:
            return {"engine": "homonculus:yui_zagier_weber_r29", "discriminant": discriminant, "found": False}
        coeffs = [int(c) for c in res[4]]
        return {
            "engine": "homonculus:yui_zagier_weber_r29",
            "kind": "weber",
            "discriminant": discriminant,
            "found": True,
            "degree": len(coeffs) - 1,
            "monic": bool(coeffs and coeffs[-1] == 1),
            "coeffs": [str(c) for c in coeffs],
            "provenance": "external:homonculus; Round 29 Yui-Zagier 48th-root Weber class polynomial",
        }
    fn_h = getattr(wt, "synthesize_hilbert_class_poly", None)
    if not callable(fn_h):
        raise FrontierUnavailable("provider synthesize_hilbert_class_poly is unavailable")
    coeffs_h = fn_h(discriminant, max_class_number=h_cap)
    if coeffs_h is None:
        return {"engine": "homonculus:hilbert_poly_r29", "discriminant": discriminant, "found": False}
    coeffs_list = [int(c) for c in coeffs_h]
    return {
        "engine": "homonculus:hilbert_poly_r29",
        "kind": "hilbert",
        "discriminant": discriminant,
        "found": True,
        "degree": len(coeffs_list) - 1,
        "monic": bool(coeffs_list and coeffs_list[-1] == 1),
        "coeffs": [str(c) for c in coeffs_list],
        "provenance": "external:homonculus; Round 29 arbitrary-discriminant Hilbert class polynomial",
    }


def mersenne_gpu(exponent: int, *, alt: bool = False) -> dict[str, Any]:
    """Exact RTX 5090 fp64 Bailey 4-step IBDWT Lucas-Lehmer proof, when available."""
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    cap = _mersenne_safety_cap()
    if exponent > cap:
        raise ValueError(f"exponent {exponent} exceeds the Mersenne safety cap {cap}")
    module = _provider_module("homonculus.gpu_ibdwt_ll")
    fn = getattr(module, "mersenne_ll_ibdwt_gpu", None)
    if not callable(fn):
        raise FrontierUnavailable("provider GPU IBDWT Lucas-Lehmer is unavailable")
    receipt = fn(exponent, alt=bool(alt))
    if not isinstance(receipt, dict):
        raise FrontierUnavailable("provider GPU IBDWT unavailable or its rounding guard failed")
    n_digits = _mersenne_digits(exponent)
    return {"engine": "homonculus:gpu_ibdwt_ll", "exponent": exponent,
            "bits": exponent, "digits": n_digits,
            "proven": bool(receipt.get("prime")),
            "device": receipt.get("device"),
            "fft_len": receipt.get("fft_len"),
            "max_round_err": receipt.get("max_round_err"),
            "elapsed_s": receipt.get("elapsed_s"),
            "us_per_iter": receipt.get("us_per_iter"),
            "watchdog_enabled": receipt.get("watchdog_enabled"),
            "watchdog_sweeps": receipt.get("watchdog_sweeps"),
            "watchdog_rollbacks": receipt.get("watchdog_rollbacks"),
            "provenance": "external:homonculus; RTX GPU IBDWT proof, not adopted into HELIX learned artifacts"}


def factor_gnfs(n: int, budget_s: float = 300.0, threads: int | None = None,
                use_gpu: bool = True, sieve_mode: str = "hybrid",
                *, degree: int | None = None,
                poly_override: tuple[list[int], int, float] | None = None,
                params_override: dict[str, int] | None = None) -> dict[str, Any]:
    """Factor via Round 29 Kleinjung Non-Monic Skewed Special-q Lattice-Sieving GNFS."""
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    if sieve_mode not in ("hybrid", "line", "special_q"):
        raise ValueError("sieve_mode must be hybrid, line or special_q")
    budget = min(1800.0, max(1.0, float(budget_s)))
    if threads is not None:
        threads = max(1, min(int(threads), 64))
    module = _provider_module("homonculus.gnfs_engine")
    fn = getattr(module, "gnfs_factor", None)
    if not callable(fn):
        raise FrontierUnavailable("provider gnfs_factor is unavailable")
    sig_p = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {
        "threads": threads,
        "use_gpu": bool(use_gpu),
        "sieve_mode": sieve_mode,
        "time_budget_s": budget,
    }
    if degree is not None and "degree" in sig_p:
        kwargs["degree"] = int(degree)
    if poly_override is not None and "poly_override" in sig_p:
        kwargs["poly_override"] = poly_override
    if params_override is not None and "params_override" in sig_p:
        kwargs["params_override"] = params_override
    factor_value, info = fn(n, **kwargs)
    ok = bool(factor_value is not None and 1 < factor_value < n and n % factor_value == 0)
    factors = ([str(min(factor_value, n // factor_value)),
                str(max(factor_value, n // factor_value))] if ok else [])
    return {"engine": "homonculus:gnfs", "n": str(n), "bits": n.bit_length(),
            "complete": ok, "factors": factors,
            "residuals": [] if ok else [str(n)],
            "gpu_requested": bool(use_gpu), "sieve_mode": sieve_mode,
            "gnfs_info": {k: info.get(k) for k in
                           ("method", "elapsed_s", "sieve_s", "gf2_s", "sqrt_s",
                            "deps_found", "deps_tried", "relations",
                            "two_lp_relations", "special_qs_sieved", "polys",
                            "degree", "sieve_mode", "nonmonic", "c_d",
                            "murphy_alpha", "skew", "projective_ideals",
                            "avg_alg_norm_bits", "siqs_equiv_norm_bits",
                            "alg_norm_vs_siqs_ratio", "surviving_matrix",
                            "alg_vs_siqs", "special_q_count", "merges_2lp")
                           if isinstance(info, dict) and k in info},
            "provenance": "external:homonculus; Round 30 Kleinjung delta-shift deg-3/5 non-monic GNFS factor re-checked by exact division"}


def factor_ecm_deep(
    n: int,
    budget_s: float = 60.0,
    *,
    threads: int | None = None,
) -> dict[str, Any]:
    """Round 30 28-thread native Rust 1,152-bit CIOS Montgomery Suyama + Wheel-2310 BSGS ECM."""
    if type(n) is not int or n < 4:
        raise ValueError("n must be an exact integer >= 4")
    if n.bit_length() > ECM_DEEP_MAX_BITS:
        raise ValueError(f"factor_ecm_deep supports moduli up to {ECM_DEEP_MAX_BITS:,} bits")
    budget = min(float(ECM_DEEP_BUDGET_MAX_S), max(0.2, float(budget_s)))
    if threads is not None:
        threads = max(1, min(int(threads), 64))
    hub = _load_hub()
    fn = getattr(hub, "ecm_factor_deep", None)
    if not callable(fn):
        raise FrontierUnavailable("provider Round 30 ecm_factor_deep is unavailable")
    res = fn(n, time_budget_s=budget, threads=threads)
    found = bool(isinstance(res, dict) and res.get("found"))
    fac = int(res["factor"]) if found and res.get("factor") is not None else None
    cof = int(res["cofactor"]) if found and res.get("cofactor") is not None else None
    ok = bool(fac is not None and cof is not None and 1 < fac < n and fac * cof == n)
    factors = [str(min(fac, cof)), str(max(fac, cof))] if ok else []
    return {
        "engine": "homonculus:ecm_rust_cios_1024",
        "n": str(n),
        "bits": n.bit_length(),
        "complete": ok,
        "factors": factors,
        "residuals": [] if ok else [str(n)],
        "telemetry": (res.get("telemetry") if isinstance(res, dict) else None) or {},
        "provenance": "external:homonculus; Round 30 28t Rust CIOS Wheel-2310 ECM factor re-checked by exact product",
    }


def gf2_sparse_nullspace(row_sparse_cols: list[list[int]], *, max_deps: int = 64) -> dict[str, Any]:
    """Provider RTX Block Lanczos for a sparse binary matrix; dependencies are re-verified."""
    if not isinstance(row_sparse_cols, list) or not 1 <= len(row_sparse_cols) <= 250_000:
        raise ValueError("row_sparse_cols must contain 1..250000 rows")
    rows: list[list[int]] = []
    for row in row_sparse_cols:
        if not isinstance(row, list) or len(row) > 100_000:
            raise ValueError("each row must be a list of at most 100000 column ids")
        clean = []
        for col in row:
            if type(col) is not int or col < 0:
                raise ValueError("column ids must be non-negative integers")
            clean.append(col)
        rows.append(clean)
    max_deps = max(1, min(int(max_deps), 256))
    module = _provider_module("homonculus.gpu_block_lanczos")
    fn = getattr(module, "gf2_nullspace_gpu_block_lanczos", None)
    if not callable(fn):
        raise FrontierUnavailable("provider gf2_nullspace_gpu_block_lanczos is unavailable")
    result = fn(rows, max_deps=max_deps)
    if result is None:
        raise FrontierUnavailable("provider Block Lanczos reports no OpenCL GPU")
    deps, info = result
    deps = [int(mask) for mask in deps]
    verified = bool(deps) and len(set(deps)) == len(deps)
    if verified:
        for mask in deps:
            if mask <= 0 or mask.bit_length() > len(rows):
                verified = False
                break
            parity: set[int] = set()
            remaining = mask
            while remaining:
                lsb = remaining & -remaining
                index = lsb.bit_length() - 1
                if index >= len(rows):
                    verified = False
                    break
                for col in rows[index]:
                    if col in parity:
                        parity.remove(col)
                    else:
                        parity.add(col)
                remaining ^= lsb
            if not verified or parity:
                verified = False
                break
    return {"engine": "homonculus:gpu_block_lanczos",
            "rows": len(rows), "cols": max((max(row) + 1 for row in rows if row), default=0),
            "dependencies": len(deps), "max_deps": max_deps,
            "verified": verified,
            "deps_hex": [hex(mask) for mask in deps[:64]],
            "ledger": {k: info.get(k) for k in ("method", "deps_found", "elapsed_s", "vram_bytes") if isinstance(info, dict) and k in info},
            "provenance": "external:homonculus; Block Lanczos GF(2) dependencies verified by exact XOR"}


def batch_gcd(moduli: list[int]) -> dict[str, Any]:
    """Provider Bernstein product/remainder-tree batch GCD (amortized shared factors)."""
    if not isinstance(moduli, list) or not 2 <= len(moduli) <= BATCH_GCD_MAX_KEYS:
        raise ValueError(f"moduli must be a list of 2..{BATCH_GCD_MAX_KEYS} integers")
    clean: list[int] = []
    for value in moduli:
        if type(value) is not int or value < 4:
            raise ValueError("every modulus must be an exact integer >= 4")
        clean.append(value)
    module = _provider_module("homonculus.complexity_lab")
    fn = getattr(module, "batch_gcd_product_remainder_tree", None)
    if not callable(fn):
        raise FrontierUnavailable("provider batch_gcd_product_remainder_tree is unavailable")
    factors, info = fn(clean)
    return {"engine": "homonculus:batch_gcd", "keys": len(clean),
            "factors": {str(index): str(value) for index, value in factors.items()},
            "batch_info": info,
            "provenance": "external:homonculus; batch-GCD shared-factor result"}


def verify_ecpp(n: int, certificate: dict[str, Any]) -> dict[str, Any]:
    """Independently verify a provider ECPP certificate (no certificate adoption)."""
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    if not isinstance(certificate, dict):
        raise ValueError("certificate must be a JSON object")
    bridge = _provider_module("homonculus.helix_math_bridge")
    fn = getattr(bridge, "verify_ecpp_certificate", None)
    if not callable(fn):
        raise FrontierUnavailable("provider verify_ecpp_certificate is unavailable")
    verified = bool(fn(n, certificate))
    return {"engine": "homonculus:ecpp_verifier", "n": str(n),
            "bits": n.bit_length(), "verified": verified,
            "certificate_verified": verified,
            "provenance": "external:homonculus; certificate verified by the provider, not adopted into HELIX learned artifacts"}


def mersenne_certificate(exponent: int) -> dict[str, Any]:
    """Exact Lucas-Lehmer certificate summary for M_p = 2^p - 1.

    A default safety cap of exponent 300,000 prevents an accidental marathon
    call from the model loop; set HELIX_FRONTIER_MAX_MERSENNE_EXPONENT (up to
    20,000,000) explicitly for a deliberate marathon such as M13,466,917.
    """
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    cap = _mersenne_safety_cap()
    if exponent > cap:
        raise ValueError(
            f"exponent {exponent} exceeds the Mersenne safety cap {cap}; "
            f"set HELIX_FRONTIER_MAX_MERSENNE_EXPONENT (max {MERSENNE_HARD_CAP:,}) to override"
        )
    cert = _load_hub().mersenne_certificate(exponent)
    out = _summary(cert)
    out.update({
        "exponent": exponent,
        "bits": exponent,
        "digits": _mersenne_digits(exponent),
        "proven": bool(cert.get("proven")),
        "certificate_verified": bool(cert.get("certificate_verified")),
    })
    return out


def factor_spsc(n: int, budget_s: float = 600.0, threads: int | None = None,
                use_gpu: bool = True, use_cpu_cosieve: bool = True,
                max_polys: int | None = None,
                *, lp2_slack_bits: int | None = None) -> dict[str, Any]:
    """Factor via Round 29 heterogeneous RTX 5090 + 26t AVX2 co-sieve + GPU Block Lanczos SIQS.

    Supports up to 64M polynomials & 3,600s budget for >=380-bit (RSA-118) targets and exposes
    Round 29's tuned `lp2_slack_bits` (e.g., extra_2lp=34) parameter.
    """
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    max_b = float(SPSC_BUDGET_MAX_S) if n.bit_length() >= 385 else 1800.0
    budget = min(max_b, max(1.0, float(budget_s)))
    if threads is not None:
        threads = max(1, min(int(threads), 64))
    if n.bit_length() >= 385:
        polys_cap = SPSC_MAX_POLYS_380B
    elif n.bit_length() >= 350:
        polys_cap = SPSC_MAX_POLYS_350B
    else:
        polys_cap = SPSC_MAX_POLYS
    selected_polys = (polys_cap if max_polys is None
                      else max(1, min(int(max_polys), polys_cap)))
    module = _provider_module("homonculus.siqs_engine")
    fn = getattr(module, "siqs_factor_spsc", None)
    if fn is None:
        raise FrontierUnavailable("provider siqs_factor_spsc is unavailable")
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {"threads": threads, "use_u8": True,
                              "max_polys": selected_polys, "time_budget_s": budget}
    if "use_gpu" in params:
        kwargs["use_gpu"] = bool(use_gpu)
    if "use_cpu_cosieve" in params:
        kwargs["use_cpu_cosieve"] = bool(use_cpu_cosieve) if use_gpu else False
    if lp2_slack_bits is not None and "lp2_slack_bits" in params:
        kwargs["lp2_slack_bits"] = max(16, min(48, int(lp2_slack_bits)))
    factor_value, info = fn(n, **kwargs)
    ok = bool(factor_value is not None and 1 < factor_value < n and n % factor_value == 0)
    factors = [str(min(factor_value, n // factor_value)), str(max(factor_value, n // factor_value))] if ok else []
    backend = info.get("backend") if isinstance(info, dict) else None
    engine = "homonculus:siqs_rtx_gpu" if backend == "rtx_gpu" else "homonculus:siqs_spsc"
    return {
        "engine": engine,
        "n": str(n),
        "bits": n.bit_length(),
        "complete": ok,
        "factors": factors,
        "residuals": [] if ok else [str(n)],
        "gpu_requested": bool(use_gpu),
        "cpu_cosieve_requested": bool(kwargs.get("use_cpu_cosieve", False)),
        "lp2_slack_bits": kwargs.get("lp2_slack_bits"),
        "max_polys": selected_polys,
        "hardware": info.get("gpu_device") if isinstance(info, dict) else None,
        "siqs_info": {k: info.get(k) for k in
                      ("method", "backend", "gpu_device", "threads", "sieve_dtype",
                       "fb_size", "b_bound", "half_m", "lp2_slack_bits",
                       "a_count", "polys", "cosieve_polys", "relations", "sieve_hits",
                       "merges_1lp", "merges_2lp", "deps_checked", "rust_init_s",
                       "rust_sieve_s", "py_div_s", "gf2_sge_s", "gf2_method",
                       "gf2_bl_s", "elapsed_s")
                      if isinstance(info, dict) and k in info},
        "provenance": "external:homonculus; Round 29 RTX GPU+26t AVX2 co-sieve+Block Lanczos factor re-checked by exact division",
    }


def mersenne_watched(exponent: int, *, enable_watchdog: bool = True) -> dict[str, Any]:
    """Provider CRC32C-watched IBDWT prove path; native HELIX LL remains the no-provider path."""
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    cap = _mersenne_safety_cap()
    if exponent > cap:
        raise ValueError(f"exponent {exponent} exceeds the Mersenne safety cap {cap}")
    bridge = _provider_module("homonculus.helix_math_bridge")
    choose = getattr(bridge, "_choose_ibdwt_len", None)
    watched = getattr(bridge, "_mersenne_ll_ibdwt_watched", None)
    if choose is None or watched is None:
        raise FrontierUnavailable("provider watched IBDWT is unavailable")
    n_fft = choose(exponent, alt=False)
    result = watched(exponent, n_fft, enable_watchdog=bool(enable_watchdog))
    if result is None:
        return {"engine": "homonculus:ibdwt_watched", "exponent": exponent,
                "proven": False, "reason": "rounding guard demanded exact fallback"}
    prime, max_err, info = result
    return {
        "engine": "homonculus:ibdwt_watched",
        "exponent": exponent,
        "bits": exponent,
        "digits": _mersenne_digits(exponent),
        "proven": bool(prime),
        "max_round_err": max_err,
        "watchdog": info,
        "provenance": "external:homonculus; independent dual-radix verification is separate",
    }


def factor(n: int, budget_s: float = 60.0) -> dict[str, Any]:
    """Factor with the frontier portfolio; returns an honest residual if the budget expires."""
    if type(n) is not int or n < 2:
        raise ValueError("n must be an exact integer >= 2")
    budget = min(1800.0, max(1.0, float(budget_s)))
    res = _load_hub().factor(n, time_budget_s=budget)
    return {
        "engine": "homonculus:siqs_portfolio",
        "n": str(n),
        "bits": n.bit_length(),
        "complete": bool(res["complete"]),
        "factors": [str(f) for f in res["factors"]],
        "residuals": [str(r) for r in res["residuals"]],
        "stages_used": list(res["stages_used"]),
        "elapsed_ms": res["elapsed_ms"],
        "provenance": "external:homonculus; factor product is re-verified by the external portfolio",
    }
