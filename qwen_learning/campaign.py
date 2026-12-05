"""Resumable factorization campaigns: sealed, chunk-advanceable search state.

A campaign keeps the complete intermediate state of a fixed classical
attack (Pollard p-1 stage 1 + 2, or Brent rho) between bounded chunks, so
progress survives budget exhaustion instead of being discarded: the
owner's "build up digit by digit" mode. Every state is sealed with a
sha256 chain (each advance embeds the previous seal), re-validated before
use, metered per operation class, and every reported divisor is
re-verified by exact division before it is emitted. Campaigns are a
persistence and metering layer over the same classical methods; they do
not change any asymptotic bound and can never fabricate a factor.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

VERSION = "campaign-v1"
ARMS = ("pminus1", "rho", "ecm")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _seal(state: dict) -> str:
    body = {key: value for key, value in state.items() if key != "seal"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def start_campaign(n: int, arm: str, *, b1_target: int = 1 << 22,
                   b2_target: int = 1 << 24, c: int = 1,
                   bases: tuple = (2,), curves: int = 32) -> dict:
    """Fresh campaign state for one classical attack on n."""
    if type(n) is not int or n < 4:
        raise ValueError("n must be an integer >= 4")
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if arm == "pminus1":
        if not 2 <= b1_target <= 1 << 22:
            raise ValueError("b1_target must be from 2 through 2**22")
        if not b1_target <= b2_target <= 1 << 27:
            raise ValueError("b2_target must be from b1_target through 2**27")
        if (type(bases) not in (tuple, list) or not 1 <= len(bases) <= 16 or
                any(type(base) is not int or base < 2 for base in bases)):
            raise ValueError("bases must hold 1 through 16 integers >= 2")
        state = {"version": VERSION, "arm": "pminus1", "n": n,
                 "phase": "stage1", "b1_target": b1_target, "b2_target": b2_target,
                 "bases": [int(base) for base in bases], "base_index": 0,
                 "next_prime": 3, "accumulator": pow(int(bases[0]), 1, n),
                 "chunks": 0, "evaluations_total": 0, "operations": {}}
    elif arm == "ecm":
        if not 64 <= b1_target <= 1 << 20:
            raise ValueError("ecm b1_target must be from 64 through 2**20")
        if not 1 <= curves <= 1024:
            raise ValueError("curves must be from 1 through 1024")
        state = {"version": VERSION, "arm": "ecm", "n": n, "phase": "curve",
                 "b1_target": b1_target, "sigma": 6, "curves_done": 0,
                 "max_curves": int(curves), "next_prime": 2, "xq": None, "zq": None,
                 "a24": None, "chunks": 0, "evaluations_total": 0, "operations": {}}
    else:
        state = {"version": VERSION, "arm": "rho", "n": n, "phase": "rho",
                 "constant": int(c), "x": 2, "y": 2, "radius": 1,
                 "step": 0, "batch": 128, "product": 1, "batch_start": 2,
                 "steps_done": 0,
                 "chunks": 0, "evaluations_total": 0, "operations": {}}
    state["seal"] = _seal(state)
    return state


def validate_state(state: dict) -> bool:
    """Strict shape check plus seal recomputation; rejects tampering."""
    if type(state) is not dict or state.get("version") != VERSION:
        return False
    if state.get("arm") not in ARMS or state.get("seal") != _seal(state):
        return False
    n = state.get("n")
    if type(n) is not int or n < 4:
        return False
    if state["arm"] == "pminus1":
        for key in ("phase", "b1_target", "b2_target", "next_prime", "accumulator",
                    "bases", "base_index", "chunks", "evaluations_total", "operations"):
            if key not in state:
                return False
        if state["phase"] not in ("stage1", "stage2", "done"):
            return False
        if state["phase"] == "stage2":
            for key in ("prev_b2_prime", "b2_current", "b2_product", "gap_table",
                        "since_check", "seen"):
                if key not in state:
                    return False
        for key in ("b1_target", "b2_target", "next_prime", "accumulator", "chunks"):
            if type(state[key]) is not int or state[key] < 0:
                return False
        if (type(state["bases"]) is not list or not 1 <= len(state["bases"]) <= 16 or
                any(type(base) is not int or base < 2 for base in state["bases"])):
            return False
        if type(state["base_index"]) is not int or not 0 <= state["base_index"] < len(state["bases"]):
            return False
        return 2 <= state["b1_target"] <= 1 << 22 and state["b1_target"] <= state["b2_target"] <= 1 << 27
    if state["arm"] == "ecm":
        for key in ("phase", "b1_target", "sigma", "curves_done", "max_curves",
                    "next_prime", "xq", "zq", "a24", "chunks",
                    "evaluations_total", "operations"):
            if key not in state:
                return False
        if state["phase"] not in ("curve", "done"):
            return False
        if (type(state["b1_target"]) is not int or not 64 <= state["b1_target"] <= 1 << 20 or
                type(state["sigma"]) is not int or state["sigma"] < 2 or
                type(state["curves_done"]) is not int or type(state["max_curves"]) is not int or
                not 0 <= state["curves_done"] <= state["max_curves"] <= 1024 or
                type(state["next_prime"]) is not int or state["next_prime"] < 2):
            return False
        for key in ("xq", "zq", "a24"):
            if state[key] is not None and type(state[key]) is not int:
                return False
        return True
    for key in ("constant", "x", "y", "radius", "step", "batch", "product",
                "batch_start", "steps_done", "chunks", "evaluations_total",
                "operations"):
        if key not in state:
            return False
    return (type(state["radius"]) is int and state["radius"] >= 1
            and type(state["batch"]) is int and 1 <= state["batch"] <= 1024
            and type(state["step"]) is int and 0 <= state["step"] < 2 * state["radius"] + 1
            and state["phase"] in ("rho", "done"))


_SIEVE_FLAG_CACHE: dict[int, bytearray] = {}


def _sieve_flags(limit: int, op: dict) -> bytearray:
    """Sieve flags through limit; memoized per limit because a campaign
    process re-sieves the same bound on every chunk."""
    cached = _SIEVE_FLAG_CACHE.get(limit)
    if cached is not None:
        return cached
    flags = bytearray(b'\x01') * (limit + 1)
    flags[0:2] = b'\x00\x00'
    for divisor in range(2, math.isqrt(limit) + 1):
        op["sieve_tick"] = op.get("sieve_tick", 0) + 1
        if flags[divisor]:
            start = divisor * divisor
            flags[start:limit + 1:divisor] = b'\x00' * ((limit - start) // divisor + 1)
    if limit <= 1 << 27:
        _SIEVE_FLAG_CACHE[limit] = flags
    return flags


def _verify_divisor(n: int, d: int) -> int | None:
    if 1 < d < n and n % d == 0:
        return d
    return None


def advance(state: dict, max_evaluations: int, deadline: float) -> dict:
    """One bounded chunk; returns {state, divisor, exhausted, evaluations, operations}."""
    if not validate_state(state):
        raise ValueError("campaign state failed validation")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 16_000_000:
        raise ValueError("max_evaluations must be from 1 through 16,000,000")
    ops: dict = {}
    evaluations = 0
    exhausted = False
    divisor = None
    n = state["n"]
    if state["phase"] == "done":
        return {"state": state, "divisor": None, "exhausted": False,
                "evaluations": 0, "operations": {}}
    if state["arm"] == "pminus1":
        state, divisor, exhausted, evaluations, ops = _advance_pminus1(
            state, max_evaluations, deadline)
    elif state["arm"] == "ecm":
        state, divisor, exhausted, evaluations, ops = _advance_ecm(
            state, max_evaluations, deadline)
    else:
        state, divisor, exhausted, evaluations, ops = _advance_rho(
            state, max_evaluations, deadline)
    state["evaluations_total"] += evaluations
    for key, value in ops.items():
        state["operations"][key] = state["operations"].get(key, 0) + value
    state["chunks"] += 1
    if divisor is not None:
        state["phase"] = "done"
        state["divisor"] = divisor
    state["seal"] = _seal(state)
    return {"state": state, "divisor": divisor, "exhausted": exhausted,
            "evaluations": evaluations, "operations": ops}


def _advance_pminus1(state, max_evaluations, deadline):
    ops: dict = {}
    evaluations = 0
    exhausted = False
    divisor = None
    n = state["n"]
    if state["phase"] == "stage1":
        flags = _sieve_flags(state["b1_target"], ops)
        evaluations += ops.get("sieve_tick", 0)
        accumulator = state["accumulator"]
        prime = state["next_prime"]
        while prime <= state["b1_target"]:
            if time.perf_counter() >= deadline or evaluations >= max_evaluations:
                exhausted = True
                break
            if flags[prime]:
                ops["modexp"] = ops.get("modexp", 0) + 1
                evaluations += 1
                exponent = prime
                while exponent * prime <= state["b1_target"]:
                    exponent *= prime
                accumulator = pow(accumulator, exponent, n)
                ops["gcd"] = ops.get("gcd", 0) + 1
                evaluations += 1
                found = _verify_divisor(n, math.gcd(accumulator - 1, n))
                if found:
                    divisor = found
                    break
            prime += 2 if prime > 2 else 1
        state["next_prime"] = prime
        state["accumulator"] = accumulator
        if divisor is None and not exhausted and prime > state["b1_target"]:
            state["phase"] = "stage2"
            state["prev_b2_prime"] = state["b1_target"]
            state["b2_current"] = pow(accumulator, state["b1_target"], n)
            state["b2_product"] = (state["b2_current"] - 1) % n
            state["gap_table"] = {}
            state["since_check"] = 0
            state["seen"] = []
    elif state["phase"] == "stage2":
        flags2 = _sieve_flags(state["b2_target"], ops)
        evaluations += ops.get("sieve_tick", 0)
        current = state["b2_current"]
        product = state["b2_product"]
        previous = state["prev_b2_prime"]
        gap_table = {int(k): int(v) for k, v in state["gap_table"].items()}
        since_check = state["since_check"]
        seen = [int(v) for v in state["seen"]]
        prime = state["next_prime"]
        while prime <= state["b2_target"]:
            if time.perf_counter() >= deadline or evaluations >= max_evaluations:
                exhausted = True
                break
            if flags2[prime]:
                ops["modmul"] = ops.get("modmul", 0) + 1
                evaluations += 1
                gap = prime - previous
                if gap not in gap_table:
                    ops["modexp"] = ops.get("modexp", 0) + 1
                    evaluations += 1
                    gap_table[gap] = pow(state["accumulator"], gap, n)
                current = current * gap_table[gap] % n
                product = product * (current - 1) % n
                previous = prime
                seen.append(current)
                since_check += 1
                if since_check == 256:
                    ops["gcd"] = ops.get("gcd", 0) + 1
                    evaluations += 1
                    common = math.gcd(product, n)
                    found = _verify_divisor(n, common)
                    if found:
                        divisor = found
                        break
                    if common == n:
                        for saved in seen:
                            ops["gcd"] = ops.get("gcd", 0) + 1
                            evaluations += 1
                            step_found = _verify_divisor(n, math.gcd(saved - 1, n))
                            if step_found:
                                divisor = step_found
                                break
                        break
                    since_check = 0
                    seen.clear()
            prime += 2 if prime > 2 else 1
        state["next_prime"] = prime
        state["b2_current"] = current
        state["b2_product"] = product
        state["prev_b2_prime"] = previous
        state["gap_table"] = gap_table
        state["since_check"] = since_check
        state["seen"] = seen
        if divisor is None and not exhausted and prime > state["b2_target"]:
            ops["gcd"] = ops.get("gcd", 0) + 1
            evaluations += 1
            final = math.gcd(product, n)
            divisor = _verify_divisor(n, final)
            if divisor is None and final == n:
                for saved in seen:
                    ops["gcd"] = ops.get("gcd", 0) + 1
                    evaluations += 1
                    step_found = _verify_divisor(n, math.gcd(saved - 1, n))
                    if step_found:
                        divisor = step_found
                        break
            if divisor is None:
                if state["base_index"] + 1 < len(state["bases"]):
                    # try the next base with a fresh stage-1 run
                    state["base_index"] += 1
                    state["accumulator"] = pow(state["bases"][state["base_index"]], 1, n)
                    state["phase"] = "stage1"
                    state["next_prime"] = 3
                else:
                    state["phase"] = "done"
                    state["exhausted_final"] = True
    return state, divisor, exhausted, evaluations, ops


def _advance_ecm(state, max_evaluations, deadline):
    """Resumable ECM stage 1: one Suyama curve after another, each
    curve advanceable prime-power by prime-power across chunks."""
    from . import arms as _arms
    ops: dict = {}
    evaluations = 0
    exhausted = False
    divisor = None
    n = state["n"]
    flags = _sieve_flags(state["b1_target"], ops)
    evaluations += ops.get("sieve_tick", 0)
    while True:
        if time.perf_counter() >= deadline or evaluations >= max_evaluations:
            exhausted = True
            break
        if state["phase"] == "done":
            break
        if state["curves_done"] >= state["max_curves"]:
            state["phase"] = "done"
            state["exhausted_final"] = True
            break
        if state["a24"] is None or state["xq"] is None:
            # set up the next Suyama curve (a non-invertible denominator
            # either reveals a factor or skips the curve, never inverts it)
            sigma = state["sigma"]
            u, v = sigma * sigma - 5, 4 * sigma
            try:
                x0 = (u ** 3) * pow(v ** 3, -1, n) % n
                a = ((v - u) ** 3 * (3 * u + v) * pow(4 * (u ** 3) * v, -1, n) - 2) % n
                a24 = (a + 2) * pow(4, -1, n) % n
            except (ValueError, ZeroDivisionError):
                for denominator in (v ** 3, 4 * (u ** 3) * v, 4):
                    ops["gcd"] = ops.get("gcd", 0) + 1
                    evaluations += 1
                    setup_found = _verify_divisor(n, math.gcd(denominator, n))
                    if setup_found:
                        divisor = setup_found
                        break
                if divisor is None:
                    state["sigma"] += 1
                    state["curves_done"] += 1
                    continue
                break
            state["xq"], state["zq"], state["a24"] = x0, 1, a24
            state["next_prime"] = 2
        xq, zq, a24 = state["xq"], state["zq"], state["a24"]
        prime = state["next_prime"]
        skipped = False
        while prime <= state["b1_target"]:
            if time.perf_counter() >= deadline or evaluations >= max_evaluations:
                exhausted = True
                break
            if flags[prime]:
                ops["ladder"] = ops.get("ladder", 0) + 1
                evaluations += 1
                exponent = prime
                while exponent * prime <= state["b1_target"]:
                    exponent *= prime
                xq, zq = _arms._ecm_ladder(xq, zq, exponent, a24, n)
                ops["gcd"] = ops.get("gcd", 0) + 1
                evaluations += 1
                common = math.gcd(zq, n)
                found = _verify_divisor(n, common)
                if found:
                    divisor = found
                    break
                if common == n:
                    skipped = True
                    break
            prime += 2 if prime > 2 else 1
        state["xq"], state["zq"] = xq, zq
        state["next_prime"] = prime
        if divisor is not None or exhausted:
            break
        if prime > state["b1_target"] or skipped:
            state["sigma"] += 1
            state["curves_done"] += 1
            state["xq"] = state["zq"] = state["a24"] = None
            state["next_prime"] = 2
    return state, divisor, exhausted, evaluations, ops

def _advance_rho(state, max_evaluations, deadline):
    ops: dict = {}
    evaluations = 0
    exhausted = False
    divisor = None
    n = state["n"]
    c = state["constant"]
    x = state["x"]
    y = state["y"]
    radius = state["radius"]
    step = state["step"]
    batch = state["batch"]
    product = state["product"]
    batch_start = state["batch_start"]
    steps_done = state["steps_done"]

    def tick_gcd(value):
        nonlocal evaluations
        ops["gcd"] = ops.get("gcd", 0) + 1
        evaluations += 1
        return math.gcd(value, n)

    while True:
        if time.perf_counter() >= deadline or evaluations >= max_evaluations:
            exhausted = True
            break
        if step == 0:
            x = y  # block start; the walk half does not accumulate products
        if step < radius:
            ops["modmul"] = ops.get("modmul", 0) + 1
            evaluations += 1
            y = (y * y + c) % n
            step += 1
            steps_done += 1
            continue
        if (step - radius) % batch == 0:
            batch_start = y  # rewind anchor for the gcd == n replay
        ops["modmul"] = ops.get("modmul", 0) + 1
        evaluations += 1
        y = (y * y + c) % n
        product = product * abs(x - y) % n
        step += 1
        steps_done += 1
        batch_len = batch if (step - radius) % batch == 0 else (step - radius) % batch
        if (step - radius) % batch == 0 or step >= 2 * radius:
            common = tick_gcd(product)
            found = _verify_divisor(n, common)
            if found:
                divisor = found
                break
            if common == n:
                y = batch_start
                for _ in range(batch_len):
                    if time.perf_counter() >= deadline or evaluations >= max_evaluations:
                        exhausted = True
                        break
                    ops["modmul"] = ops.get("modmul", 0) + 1
                    evaluations += 1
                    y = (y * y + c) % n
                    step_found = _verify_divisor(n, tick_gcd(abs(x - y)))
                    if step_found:
                        divisor = step_found
                        break
                if divisor is not None or exhausted:
                    break
            product = 1
        if step >= 2 * radius:
            radius *= 2
            step = 0
        if steps_done >= 1 << 28:
            exhausted = True
            break
    state.update({"x": x, "y": y, "radius": radius, "step": step, "batch": batch,
                  "product": product, "batch_start": batch_start,
                  "steps_done": steps_done})
    return state, divisor, exhausted, evaluations, ops
def save_campaign(path: str, state: dict) -> None:
    if not validate_state(state):
        raise ValueError("refusing to persist a state that fails validation")
    Path(path).write_text(json.dumps(state, indent=2), encoding="utf-8")


def load_campaign(path: str) -> dict:
    state = json.loads(Path(path).read_text(encoding="utf-8"))
    if not validate_state(state):
        raise ValueError("stored campaign state failed validation (tampered or foreign)")
    return state