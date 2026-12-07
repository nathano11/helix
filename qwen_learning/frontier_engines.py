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
import os
from pathlib import Path
import sys
from typing import Any

_HUB_CACHE: dict[str, Any] = {"root": None, "hub": None, "report": None}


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
    return {
        "available": True,
        "root": str(root),
        "reason": None,
        "engines": report,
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


def mersenne_certificate(exponent: int) -> dict[str, Any]:
    """Exact Lucas-Lehmer certificate summary for M_p = 2^p - 1."""
    if type(exponent) is not int or exponent < 2:
        raise ValueError("exponent must be an exact integer >= 2")
    cert = _load_hub().mersenne_certificate(exponent)
    n = (1 << exponent) - 1
    out = _summary(cert)
    out.update({
        "exponent": exponent,
        "bits": n.bit_length(),
        "digits": len(str(n)),
        "proven": bool(cert.get("proven")),
        "certificate_verified": bool(cert.get("certificate_verified")),
    })
    return out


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
